from __future__ import annotations

import json
import re
from html import unescape
from urllib.parse import urlparse

import httpx

from .config import Settings
from .llm import generate_answer


# SSRF guard: only fetch from the trusted study portal host.
ALLOWED_IMPORT_HOSTS = {"study.ruc.dk"}

# Cap how much page text we hand to the model. The core course fields
# (title, semester, teaching language, objectives, detailed description)
# appear early; the tail is a repetitive lecture schedule.
MAX_EXTRACT_CHARS = 9000


class CourseImportError(Exception):
    """Raised when a course page cannot be fetched or parsed."""


def validate_import_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise CourseImportError("URL must start with http:// or https://.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_IMPORT_HOSTS:
        allowed = ", ".join(sorted(ALLOWED_IMPORT_HOSTS))
        raise CourseImportError(f"Only URLs from {allowed} can be imported.")
    return parsed.geturl()


def fetch_course_page(url: str) -> str:
    try:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "RUCAI-course-import/1.0"})
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise CourseImportError(f"Could not fetch the page: {exc}") from exc
    # Guard against a redirect landing on a non-allowlisted host.
    final_host = (urlparse(str(resp.url)).hostname or "").lower()
    if final_host not in ALLOWED_IMPORT_HOSTS:
        raise CourseImportError("The page redirected off the allowed host.")
    return resp.text


def html_to_text(html: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_extraction_prompt(page_text: str) -> str:
    snippet = page_text[:MAX_EXTRACT_CHARS]
    return (
        "You extract structured course information from a university course page.\n"
        "The page comes from RUC's study portal and may be in Danish or English.\n\n"
        "From the text below, produce a JSON object with exactly these keys:\n"
        '  "title": the course title, cleaned (drop prefixes like "Elective course:").\n'
        '  "description": a coherent course background of 3-6 sentences that a teaching\n'
        "    assistant can use as context. Synthesise the academic content, aim/learning\n"
        "    objectives, and main topics. Do NOT include schedules, exam logistics,\n"
        "    registration details, or room numbers.\n"
        '  "language": the teaching language as "da" or "en".\n\n'
        'The page states the teaching language in a field labelled "Teaching language"\n'
        '(English pages) or "Undervisningssprog" (Danish pages). Use that field to set\n'
        '"language", and write BOTH the title and the description in that same language.\n'
        "If the field says English, write the description in English even if other parts\n"
        "of the page are in Danish, and vice versa.\n"
        "Respond with ONLY the JSON object, no markdown fences, no commentary.\n\n"
        "--- COURSE PAGE TEXT ---\n"
        f"{snippet}\n"
        "--- END ---"
    )


def _parse_llm_json(raw: str) -> dict:
    text = raw.strip()
    # Strip markdown code fences if the model added them.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    # Fall back to the outermost braces if there is surrounding prose.
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise CourseImportError("The model did not return usable course data.")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise CourseImportError("The model returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise CourseImportError("The model did not return a JSON object.")
    return data


# study.ruc.dk renders course pages as a two-column table:
#   <tr><td>LABEL</td><td><div class="classtext">VALUE</div></td></tr>
# with fixed Danish/English label pairs. Structured parsing is therefore the
# primary extraction path (instant, deterministic, language always correct);
# the LLM is only a fallback in case the portal's markup changes.

_ROW_RE = re.compile(
    r"<tr>\s*<td>\s*(.*?)\s*</td>\s*<td>\s*<div class=\"classtext\">(.*?)</div>",
    re.S,
)

# Known label pairs (lowercased): field name -> {da label, en label}
_FIELD_LABELS = {
    "title": {"titel", "title"},
    "translated_title": {"oversat titel", "translated title"},
    "semester": {"semester"},
    "ects": {"ects"},
    "language": {"undervisningssprog", "teaching language"},
    "objective": {"overordnet formål", "overall objective"},
    "description": {"uddybende beskrivelse", "detailed description of content"},
    "learning_outcomes": {"læringsmål", "overall learning outcomes"},
}

# Activity-type prefixes the portal prepends to titles, e.g.
# "Elective course: Political Communication ...".
_TITLE_PREFIX_RE = re.compile(
    r"^(elective course|mandatory course|course|project|projekt|valgfag|valgkursus|obligatorisk kursus)\s*:\s*",
    re.I,
)


def _clean_cell(raw_html: str) -> str:
    # Keep paragraph boundaries readable before stripping tags.
    text = re.sub(r"</p>\s*<p>", "\n", raw_html)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def parse_structured_fields(html: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for label_html, value_html in _ROW_RE.findall(html):
        label = _clean_cell(label_html).lower()
        value = _clean_cell(value_html)
        if not value:
            continue
        for field, names in _FIELD_LABELS.items():
            if label in names and field not in fields:
                fields[field] = value
    return fields


def _structured_extract(html: str) -> dict | None:
    fields = parse_structured_fields(html)
    title = _TITLE_PREFIX_RE.sub("", fields.get("title", "")).strip()
    if not title:
        return None

    lang_raw = fields.get("language", "").lower()
    if "english" in lang_raw or "engelsk" in lang_raw:
        language = "en"
    elif "dansk" in lang_raw or "danish" in lang_raw:
        language = "da"
    else:
        language = "da"

    # Compose the course background from the substantive prose fields.
    parts = [fields.get("objective", ""), fields.get("description", "")]
    outcomes = fields.get("learning_outcomes", "")
    if outcomes:
        heading = "Læringsmål:" if language == "da" else "Learning outcomes:"
        parts.append(f"{heading}\n{outcomes}")
    meta_bits = [b for b in (fields.get("semester"), f"{fields['ects']} ECTS" if fields.get("ects") else None) if b]
    if meta_bits:
        parts.append(" · ".join(meta_bits))
    description = "\n\n".join(p for p in parts if p).strip()
    if not description:
        return None

    return {"title": title, "description": description, "language": language}


def _llm_extract(page_text: str, settings: Settings) -> dict:
    prompt = _build_extraction_prompt(page_text)
    raw = generate_answer(prompt, settings)
    data = _parse_llm_json(raw)

    title = str(data.get("title") or "").strip()
    description = str(data.get("description") or "").strip()
    language = str(data.get("language") or "").strip().lower()
    if language not in {"da", "en"}:
        language = "da"
    if not title:
        raise CourseImportError("Could not determine a course title from the page.")
    return {"title": title, "description": description, "language": language}


def import_course_from_url(url: str, settings: Settings) -> dict:
    safe_url = validate_import_url(url)
    html = fetch_course_page(safe_url)

    extracted = _structured_extract(html)
    method = "structured"
    if extracted is None:
        # Portal markup changed or page is atypical: fall back to the LLM.
        page_text = html_to_text(html)
        if len(page_text) < 40:
            raise CourseImportError("The page did not contain readable course text.")
        extracted = _llm_extract(page_text, settings)
        method = "llm"

    return {**extracted, "source_url": safe_url, "method": method}
