"""Put an exercise into the teacher's own slide deck.

Plain on purpose: the deck's own layout and text placeholder, so bullets,
fonts and colours come from the template, and nothing RUCAI designs itself.
What goes on the slides is the task the students work on -- the quiz's
questions, the discussion questions, the steps of a group exercise -- not
instructions about a task that is hidden somewhere else. A quiz's answer key
follows as a hidden slide. The notes carry the guidance for the teacher, in
plain text. The deck is read, changed in memory and handed back, never stored.
"""

from __future__ import annotations

import copy
import io
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from pptx import Presentation
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# One line in the deck's titles; a longer one wraps into the lead line.
TITLE_CHARS = 45
LEAD_CHARS = 90
# The model is asked for 120; the cut only catches what runs over, and it
# cuts at a clause so a source name is not left as "Freelon &…".
STEP_CHARS = 170
STEP_PROMPT_CHARS = 120
MATERIAL_ITEM_CHARS = 320
QUESTION_CHARS = 220
MAX_ITEMS_PER_SLIDE = 5
# Tried from the top; the first that fits is used. Below the last, the
# slide is split instead of shrunk further.
FONT_SIZES = (24, 22, 20, 18)
# Questions with three full options are long. Two to a slide came out at
# 14 pt options, too small to read from the back of a room; a quiz slide
# stays at a readable size and takes one question when that is what fits.
QUIZ_SIZES = FONT_SIZES
LEAD_SIZE = 17
KEY_SIZES = (18, 16, 14)
# A deck with its pictures can be large; this is well above a normal lecture.
MAX_DECK_BYTES = 80 * 1024 * 1024

_HEADER_TYPES = {PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.SLIDE_NUMBER}
_TITLE_TYPES = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE}
_BODY_TYPES = {PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT}


class SlideDeckError(ValueError):
    """The file cannot be used as a deck; the message is shown to the teacher."""


@dataclass
class Item:
    text: str
    options: list[str] = field(default_factory=list)
    # A step's name ("Begrebsafklaring (7 min)"), shown in bold before the
    # text, the way the deck opens its own lines with a bold phrase.
    label: str = ""


@dataclass
class SlidePlan:
    """What goes on the slides, before any of it is placed."""

    title: str
    lead_bold: str = ""
    lead: str = ""
    items: list[Item] = field(default_factory=list)
    numbered: bool = True
    sizes: tuple = FONT_SIZES
    # A case: the situation itself, shown as text before the tasks.
    case_text: str = ""
    # What the steps refer to -- a scenario, the questions to choose from --
    # shown on its own slide after them, so the slides work without the
    # exercise text beside them.
    material: list[Item] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    notes: str = ""


# ---- reading the deck ------------------------------------------------------------

def _open(data: bytes) -> Presentation:
    try:
        return Presentation(io.BytesIO(data))
    except Exception as exc:  # python-pptx raises a mix of zip and XML errors
        raise SlideDeckError("Filen kunne ikke læses som en PowerPoint-fil (.pptx).") from exc


def _placeholders(shapes, types: set) -> list:
    found = []
    for shape in shapes:
        if not shape.is_placeholder:
            continue
        try:
            kind = shape.placeholder_format.type
        except Exception:
            continue
        if kind in types:
            found.append(shape)
    return found


def _title_text(slide) -> str:
    title = slide.shapes.title
    if title is not None and title.has_text_frame and title.text_frame.text.strip():
        return title.text_frame.text.strip().splitlines()[0]
    for shape in slide.shapes:
        if shape.has_text_frame and shape.text_frame.text.strip():
            return shape.text_frame.text.strip().splitlines()[0]
    return ""


def outline(data: bytes) -> list[dict[str, object]]:
    """Slide numbers and titles, for choosing where the exercise goes."""
    prs = _open(data)
    return [{"number": i + 1, "title": _title_text(s)[:120]} for i, s in enumerate(prs.slides)]


def _has_title_and_body(shapes) -> bool:
    return bool(_placeholders(shapes, _TITLE_TYPES)) and bool(_placeholders(shapes, _BODY_TYPES))


def choose_layout(prs: Presentation):
    """The layout the deck's own text slides use most; otherwise the first
    layout that has a title and a text placeholder."""
    layouts = list(prs.slide_layouts)
    positions = {id(layout.element): i for i, layout in enumerate(layouts)}
    used = Counter(
        positions[id(s.slide_layout.element)] for s in prs.slides
        if id(s.slide_layout.element) in positions
        and _has_title_and_body(s.shapes) and _has_title_and_body(s.slide_layout.placeholders)
    )
    if used:
        return layouts[used.most_common(1)[0][0]]
    for layout in prs.slide_layouts:
        if _has_title_and_body(layout.placeholders):
            return layout
    raise SlideDeckError("Skabelonen har intet layout med en titel og et tekstfelt.")


def _copy_header(prs: Presentation, layout, slide) -> None:
    """New slides do not get footer, date or slide number from the layout on
    their own. Copy them from a slide that uses the same layout, so the new
    slide's header strip matches its neighbours."""
    reference = next(
        (s for s in prs.slides if s.slide_layout.element is layout.element and s is not slide
         and _placeholders(s.shapes, _HEADER_TYPES)),
        None,
    )
    if reference is None:
        return
    have = {ph.placeholder_format.idx for ph in slide.placeholders}
    for shape in _placeholders(reference.shapes, _HEADER_TYPES):
        if shape.placeholder_format.idx not in have:
            slide.shapes._spTree.append(copy.deepcopy(shape._element))


def _remove_empty_extras(slide, keep: set) -> None:
    """A layout may carry picture or chart placeholders that would show
    'Click to add' on the new slide."""
    for shape in list(slide.placeholders):
        if shape.placeholder_format.idx in keep:
            continue
        if shape.has_text_frame and shape.text_frame.text.strip():
            continue
        try:
            if shape.placeholder_format.type in _HEADER_TYPES:
                continue
        except Exception:
            pass
        shape._element.getparent().remove(shape._element)


# ---- fitting text without measuring it ------------------------------------------

def _lines(text: str, width_in: float, size_pt: int) -> int:
    # An average character is about half the font size wide.
    per_line = max(10, int(width_in * 72 / (size_pt * 0.5)))
    return max(1, math.ceil(len(text) / per_line))


def _height_needed(items: list[Item], width_in: float, size_pt: int) -> float:
    lines = 0.0
    for item in items:
        lines += _lines((item.label + ": " if item.label else "") + item.text, width_in - 0.4, size_pt)
        for option in item.options:
            lines += _lines(option, width_in - 0.9, size_pt - 2) * 0.95
    gaps = len(items) * 0.12
    return lines * size_pt * 1.2 / 72 + gaps


def _pages(
    items: list[Item], width_in: float, height_in: float,
    max_items: int = MAX_ITEMS_PER_SLIDE, sizes: tuple = FONT_SIZES,
) -> list[list[Item]]:
    """Items split over as few slides as fit at the smallest size, at most
    max_items on each."""
    pages: list[list[Item]] = []
    current: list[Item] = []
    for item in items:
        trial = current + [item]
        if current and (
            len(trial) > max_items or _height_needed(trial, width_in, sizes[-1]) > height_in
        ):
            pages.append(current)
            current = [item]
        else:
            current = trial
    if current:
        pages.append(current)
    return pages


def _size_for(items: list[Item], width_in: float, height_in: float, sizes: tuple = FONT_SIZES) -> int:
    for size in sizes:
        if _height_needed(items, width_in, size) <= height_in:
            return size
    return sizes[-1]


# ---- building slides --------------------------------------------------------------

def _set_bullet(paragraph, kind: str, start: int = 1) -> None:
    """'number' for 1. 2. 3., 'none' for plain text. Anything else keeps the
    template's own bullet."""
    ppr = paragraph._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buAutoNum", "a:buChar", "a:buBlip"):
        for old in ppr.findall(qn(tag)):
            ppr.remove(old)
    if kind == "none":
        ppr.append(ppr.makeelement(qn("a:buNone"), {}))
    elif kind == "number":
        # The template's indent is sized for a bullet dot; "10." needs more
        # room, or the number runs into the text.
        ppr.set("marL", str(Inches(0.5)))
        ppr.set("indent", str(-Inches(0.5)))
        ppr.append(ppr.makeelement(qn("a:buAutoNum"), {"type": "arabicPeriod", "startAt": str(start)}))


def _add_run(paragraph, text: str, size: int, bold: Optional[bool] = None) -> None:
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def _body_box(layout, plan: SlidePlan) -> tuple[float, float]:
    """Width and height (inches) the text will have on a new slide, lead line
    included -- worked out from the layout, not from a trial slide."""
    title = _placeholders(layout.placeholders, _TITLE_TYPES)[0]
    body = _placeholders(layout.placeholders, _BODY_TYPES)[0]
    top, bottom = body.top, body.top + body.height
    if plan.lead_bold or plan.lead:
        top = title.top + title.height - Inches(0.08) + Inches(0.6)
    return Emu(body.width).inches, max(1.0, Emu(bottom - top).inches)


def _new_slide(prs: Presentation, layout, title: str, plan: SlidePlan):
    slide = prs.slides.add_slide(layout)
    title_shape = _placeholders(slide.shapes, _TITLE_TYPES)[0]
    title_shape.text_frame.text = title
    body = _placeholders(slide.shapes, _BODY_TYPES)[0]
    _remove_empty_extras(slide, {title_shape.placeholder_format.idx, body.placeholder_format.idx})
    _copy_header(prs, layout, slide)

    if plan.lead_bold or plan.lead:
        # The deck's own framing line: a text box under the title, a bold
        # opening and plain text, in the theme's dark text colour.
        top = title_shape.top + title_shape.height - Inches(0.08)
        box = slide.shapes.add_textbox(title_shape.left, top, title_shape.width, Inches(0.5))
        frame = box.text_frame
        frame.word_wrap = True
        paragraph = frame.paragraphs[0]
        if plan.lead_bold:
            _add_run(paragraph, plan.lead_bold + (" – " if plan.lead else ""), LEAD_SIZE, bold=True)
        if plan.lead:
            _add_run(paragraph, plan.lead, LEAD_SIZE, bold=False)
        for run in paragraph.runs:
            run.font.color.theme_color = MSO_THEME_COLOR.TEXT_2
        # All four set together: a placeholder that inherits its position
        # gets an xfrm of its own here, and any value left unset is written
        # as 0 -- a text box of width 0 shows nothing at all.
        left, width = body.left, body.width
        bottom = body.top + body.height
        new_top = top + Inches(0.6)
        body.left, body.width = left, width
        body.top, body.height = new_top, max(Inches(1), bottom - new_top)
    return slide, body


def _fill(body, items: list[Item], numbered, start: int, sizes: tuple = FONT_SIZES) -> None:
    """numbered: True for 1. 2. 3., False for the template's bullet, "none"
    for text that carries its own numbers (the answer key)."""
    width = Emu(body.width).inches
    height = Emu(body.height).inches
    size = _size_for(items, width, height, sizes)
    frame = body.text_frame
    frame.clear()
    first = True
    for n, item in enumerate(items, start=start):
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        paragraph.level = 0
        if item.label and not item.text:
            _add_run(paragraph, item.label, size, bold=True)
        elif item.label:
            _add_run(paragraph, item.label + ": ", size, bold=True)
            _add_run(paragraph, item.text, size, bold=False)
        else:
            _add_run(paragraph, item.text, size)
        _set_bullet(paragraph, "none" if numbered == "none" else ("number" if numbered else "keep"), n)
        for option in item.options:
            sub = frame.add_paragraph()
            sub.level = 1
            _add_run(sub, option, size - 2)
            _set_bullet(sub, "none")


def _fill_text(body, text: str) -> None:
    width = Emu(body.width).inches
    height = Emu(body.height).inches
    size = _size_for([Item(text)], width, height)
    frame = body.text_frame
    frame.clear()
    paragraph = frame.paragraphs[0]
    _add_run(paragraph, text, size)
    _set_bullet(paragraph, "none")


def _place(prs: Presentation, count: int, after: Optional[int]) -> None:
    """Move the `count` slides just added (at the end) to follow slide number
    `after` (1-based), keeping their order. None or past the end: stay last."""
    ids = prs.slides._sldIdLst
    entries = list(ids)
    original = len(entries) - count
    if after is None or after >= original:
        return
    new_entries = entries[-count:]
    for entry in new_entries:
        ids.remove(entry)
    position = max(0, int(after))
    for offset, entry in enumerate(new_entries):
        ids.insert(position + offset, entry)


def build_slides(data: bytes, plan: SlidePlan, after: Optional[int] = None) -> tuple[bytes, int]:
    """The deck with the exercise's slides in it, and how many were added."""
    prs = _open(data)
    layout = choose_layout(prs)
    added = 0

    if plan.case_text:
        slide, body = _new_slide(prs, layout, _title(plan.title, TITLE_CHARS), plan)
        _fill_text(body, plan.case_text)
        if plan.notes:
            slide.notes_slide.notes_text_frame.text = plan.notes
        added += 1

    width, height = _body_box(layout, plan)

    pages = _pages(plan.items, width, height, sizes=plan.sizes) if plan.items else []
    number = 1
    for i, page in enumerate(pages):
        title = _title(plan.title, TITLE_CHARS - (6 if len(pages) > 1 else 0))
        if len(pages) > 1:
            title = f"{title} ({i + 1}/{len(pages)})"
        slide, body = _new_slide(prs, layout, title, plan)
        _fill(body, page, plan.numbered, number, sizes=plan.sizes)
        number += len(page)
        if plan.notes and (i == 0 and not plan.case_text):
            slide.notes_slide.notes_text_frame.text = plan.notes
        added += 1

    if plan.material:
        base = _title(plan.title, TITLE_CHARS - 12)
        material_plan = SlidePlan(title="")
        slide, body = _new_slide(prs, layout, f"{base} – materiale", material_plan)
        _fill(body, plan.material, False, 1)
        added += 1

    if plan.answers:
        # After the questions, and hidden: it is there when the class goes
        # through the answers, and skipped while presenting the quiz.
        # Only the teacher reads it, so it may be denser than the questions.
        key_plan = SlidePlan(title="")
        key_items = [Item(a) for a in plan.answers]
        key_width, key_height = _body_box(layout, key_plan)
        key_pages = _pages(key_items, key_width, key_height, max_items=8, sizes=KEY_SIZES)
        label = "Svarnøgle"
        for i, page in enumerate(key_pages):
            title = label if len(key_pages) == 1 else f"{label} ({i + 1}/{len(key_pages)})"
            slide, body = _new_slide(prs, layout, title, key_plan)
            _fill(body, page, "none", 1, sizes=KEY_SIZES)
            slide._element.set("show", "0")
            added += 1

    if added == 0:
        raise SlideDeckError("Øvelsen havde intet indhold at lægge på et slide.")
    _place(prs, added, after)
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue(), added


# ---- from the exercise to a plan --------------------------------------------------

_FILE_LABEL = re.compile(r"\[?\s*\d{8}-\d{6}-([^\]\n]+?)\.(?:pdf|docx)\s*\]?", re.IGNORECASE)


def clean_names(text: str) -> str:
    """'[20260819-084316-Henriksen et al. 2024.pdf]' -> 'Henriksen et al. 2024'."""
    return _FILE_LABEL.sub(lambda m: m.group(1).strip(), text or "")


def plain_text(markdown: str) -> str:
    """Speaker notes are read aloud from, not rendered: no markup."""
    text = clean_names(markdown)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*-{3,}\s*$", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|`)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_DANGLING = {"&", "af", "og", "i", "på", "til", "for", "med", "om", "en", "et", "den", "det", "de", "at",
             "of", "and", "in", "on", "to", "for", "with", "the", "a", "an"}


def _title(text: str, limit: int) -> str:
    """A title cut at whole words, never with an ellipsis or a dangling 'af'."""
    words = re.sub(r"\s+", " ", clean_names(text)).strip().strip("*").split(" ")
    out: list[str] = []
    for word in words:
        if len(" ".join(out + [word])) > limit:
            break
        out.append(word)
    while len(out) > 1 and out[-1].lower().strip(",:;–-") in _DANGLING:
        out.pop()
    return " ".join(out).rstrip(",:;–-") or _shorten(text, limit)


def _clip_clause(text: str, limit: int) -> str:
    """Too long: cut at the last full stop, semicolon or comma that keeps most
    of it, rather than mid-name."""
    text = re.sub(r"\s+", " ", clean_names(text)).strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = max(head.rfind(". "), head.rfind("; "), head.rfind(", "), head.rfind(" – "))
    if cut >= limit * 0.55:
        return head[:cut].rstrip(" ,;–") + "."
    return _shorten(text, limit)


def _shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", clean_names(text)).strip().strip("*").strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:–-")
    return cut + "…"


# Long enough for any real question, option or answer; the cap only guards
# against a runaway paragraph. Cutting an option at 110 characters removed
# exactly the part that told it apart from the others.
QUIZ_TEXT_CHARS = 700


def _inline(text: str) -> str:
    """Markdown emphasis inside a line: '**A** – …' -> 'A – …'."""
    return re.sub(r"\*\*|__|(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", text).strip()


_KEY_HEADING = re.compile(r"^\s*#*\s*\**\s*(svarnøgle|answer key)\b", re.IGNORECASE | re.M)
_QUESTION = re.compile(r"^\s*\**\s*(\d{1,2})[.)]\s+(.+?)\s*\**\s*$")
_OPTION = re.compile(r"^\s*\**\s*([A-Da-d])[).]\s+(.+?)\s*\**\s*$")


def parse_questions(markdown: str) -> tuple[list[Item], list[str]]:
    """Numbered questions with their A)-D) options, and the answer key, read
    straight from the exercise. The exercise tool writes quizzes in this
    shape, so reading it is more faithful than asking a model to copy it."""
    text = clean_names(markdown or "")
    match = _KEY_HEADING.search(text)
    body, key = (text[: match.start()], text[match.end():]) if match else (text, "")
    # Numbering that starts over at 1 is a new list; an introduction may have
    # its own numbered points before the questions. The longest list is the
    # questions.
    runs: list[list[Item]] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        question = _QUESTION.match(line)
        option = _OPTION.match(line)
        if question:
            if question.group(1) == "1" or not runs:
                runs.append([])
            runs[-1].append(Item(_shorten(_inline(question.group(2)), QUIZ_TEXT_CHARS)))
        elif option and runs and runs[-1]:
            runs[-1][-1].options.append(
                f"{option.group(1).upper()}) {_shorten(_inline(option.group(2)), QUIZ_TEXT_CHARS)}"
            )
    items = max(runs, key=len) if runs else []
    answers: list[str] = []
    for line in key.splitlines():
        found = _QUESTION.match(line)
        if not found:
            continue
        if found.group(1) == "1" and answers:
            break  # a second list after the key is advice, not answers
        answers.append(f"{found.group(1)}. {_shorten(_inline(found.group(2)), QUIZ_TEXT_CHARS)}")
    return items, answers[: len(items)] if items else answers


def _section(markdown: str, *names: str) -> str:
    """The text under a '## Name' heading, up to the next heading."""
    pattern = r"^\s*#{1,3}\s*(?:" + "|".join(re.escape(n) for n in names) + r")\b[^\n]*\n(.*?)(?=^\s*#{1,3}\s|\Z)"
    found = re.search(pattern, markdown or "", flags=re.S | re.M | re.I)
    return found.group(1).strip() if found else ""


def plan_prompt(exercise_type: str, title: str, text: str, language: str = "da") -> str:
    wants_steps = exercise_type in ("group_exercise", "case")
    if language == "en":
        steps = (
            f"- steps: 3 to 5 steps the students follow, in order, each at most {STEP_PROMPT_CHARS} "
            "characters, written as 'Name (time): what they do', e.g. 'Definitions (7 min): Compare …'.\n"
            "- material: a list of what the steps refer to and the students must see – a scenario, "
            "the questions to choose from, a table – each item short and labelled, e.g. "
            "'Scenario: …' or 'Questions for the plenary: …', copied from the exercise. Do not repeat "
            "what is already in a step. An empty list if the steps stand on their own. No step may "
            "refer to something that is neither in the step nor in material.\n"
            if wants_steps else ""
        )
        return (
            "You prepare an exercise for the slides the students see while they work.\n"
            "Answer with JSON only:\n"
            '{"title": "...", "lead_bold": "...", "lead": "...", "steps": ["..."], "material": ["..."], "notes": "..."}\n'
            f"- title: what the exercise is about, at most 38 characters, no 'Quiz:' prefix.\n"
            "- lead_bold: time and working form, e.g. '15 min · in pairs'.\n"
            f"- lead: one short instruction to the students, at most 70 characters.\n"
            + steps
            + "- notes: the guidance for the teacher in plain sentences, at most 120 words: purpose, how "
            "to run it, what to listen for. No answer key, no markup, no file names.\n\n"
            f"EXERCISE: {title}\n{text}"
        )
    steps = (
        f"- steps: 3 til 5 trin, de studerende følger, i rækkefølge, hver højst {STEP_PROMPT_CHARS} tegn, "
        "skrevet som »Navn (tid): hvad de gør«, fx »Begrebsafklaring (7 min): Sammenlign …«.\n"
        "- material: en liste med det, trinnene henviser til, og som de studerende skal se – et "
        "scenarie, spørgsmålene de vælger imellem, en tabel – hvert element kort og med et navn "
        "foran, fx »Scenarie: …« eller »Spørgsmål til plenum: …«, kopieret fra øvelsen. Gentag ikke "
        "det, der allerede står i et trin. En tom liste, hvis trinnene kan stå alene. Intet trin må "
        "henvise til noget, der hverken står i trinnet eller i material.\n"
        if wants_steps else ""
    )
    return (
        "Du forbereder en øvelse til de slides, de studerende ser, mens de arbejder.\n"
        "Svar kun med JSON:\n"
        '{"title": "...", "lead_bold": "...", "lead": "...", "steps": ["..."], "material": ["..."], "notes": "..."}\n'
        f"- title: hvad øvelsen handler om, højst 38 tegn, uden »Quiz:« foran.\n"
        "- lead_bold: tid og arbejdsform, fx »15 min · to og to«.\n"
        f"- lead: én kort instruks til de studerende, højst 70 tegn.\n"
        + steps
        + "- notes: vejledningen til underviseren i almindelige sætninger, højst 120 ord: formål, "
        "afvikling og hvad man skal lytte efter. Ingen svarnøgle, ingen opmærkning, ingen filnavne.\n\n"
        f"ØVELSE: {title}\n{text}"
    )


def _json(answer: str) -> dict:
    """The model's JSON; if it will not parse -- an unescaped quotation mark
    in the notes is enough -- the fields that can still be read one by one."""
    match = re.search(r"\{.*\}", answer or "", flags=re.S)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except ValueError:
        pass
    raw = match.group(0)
    data: dict = {}
    for key in ("title", "lead_bold", "lead", "notes"):
        found = re.search(r'"%s"\s*:\s*"(.*?)"\s*(?:,\s*"\w+"\s*:|\}\s*$)' % key, raw, flags=re.S)
        if found:
            data[key] = found.group(1).replace('\\"', '"').replace("\\n", "\n")
    steps = re.search(r'"steps"\s*:\s*\[(.*?)\]', raw, flags=re.S)
    if steps:
        data["steps"] = re.findall(r'"((?:[^"\\]|\\.)*)"', steps.group(1))
    return data


def _fallback_steps(markdown: str) -> list[str]:
    tasks = _section(markdown, "Opgaver", "Tasks") or markdown
    items = [m.group(2) for m in (_QUESTION.match(l) for l in tasks.splitlines()) if m]
    if len(items) < 2:
        items = re.findall(r"^\s*[-*•]\s+(.+)$", tasks, flags=re.M)
    return items


_SCENARIO = re.compile(r"\b(scenarie|scenario|casen|case|situation)\s*:\s*(.+)$", re.IGNORECASE | re.M)
_CHOOSE = re.compile(r"\b(vælg|choose|pick)\b", re.IGNORECASE)


def extract_material(markdown: str, language: str = "da") -> list[Item]:
    """What the steps point to, read word for word from the exercise: a
    scenario, and a numbered list the students choose from. A model asked
    to copy these summarised them instead ('the options for the plenary')."""
    text = plain_text(markdown)
    items: list[Item] = []
    scenario = _SCENARIO.search(text)
    if scenario:
        label = "Scenario" if language == "en" else "Scenarie"
        items.append(Item(_shorten(_inline(scenario.group(2)), QUIZ_TEXT_CHARS), label=label))
    lines = [l.strip() for l in text.splitlines()]
    for i, line in enumerate(lines):
        if not line or not _CHOOSE.search(line) or _QUESTION.match(line):
            continue
        options = []
        for follow in lines[i + 1:]:
            if not follow:
                if options:
                    break
                continue
            found = _QUESTION.match(follow)
            if not found:
                break
            options.append(f"{found.group(1)}. {_shorten(_inline(found.group(2)), QUIZ_TEXT_CHARS)}")
        if len(options) >= 2:
            label = "Questions to choose from" if language == "en" else "Spørgsmål at vælge mellem"
            items.append(Item("", label=label, options=options[:5]))
            break
    return items


def _faithful(item: str, source: str) -> bool:
    """Most of the item's words are in the exercise: copied, not summarised."""
    words = [w for w in re.findall(r"\w{4,}", item.lower())]
    if not words:
        return False
    hits = sum(1 for w in words if w in source)
    return hits / len(words) >= 0.7


def _step(text: str, limit: int = STEP_CHARS) -> Item:
    """'Begrebsafklaring (7 min): Diskutér …' -> bold name, plain text."""
    text = re.sub(r"\s+", " ", clean_names(text)).strip().strip("*").strip()
    found = re.match(r"^\**([^:]{2,60}?)\**\s*:\s+(.+)$", text)
    if found:
        return Item(_clip_clause(found.group(2), limit), label=found.group(1).strip())
    return Item(_clip_clause(text, limit))


_TYPE_PREFIX = re.compile(
    r"^\s*\[?\s*(quiz med svarnøgle|quiz|gruppeøvelse|diskussionsspørgsmål|case-øvelse|øvelse|"
    r"group exercise|discussion questions|case exercise|exercise)\s*:\s*",
    re.IGNORECASE,
)


def own_title(markdown: str) -> str:
    """The exercise's own heading, '# [Quiz: Begrebsafklaring …]' ->
    'Begrebsafklaring …'. A better title than the one saved with it, which is
    type plus whatever the teacher typed as topic."""
    for line in (markdown or "").splitlines():
        heading = re.match(r"^\s*#\s+(.+)$", line) or re.match(r"^\s*\*\*([^*]{8,})\*\*\s*$", line)
        if heading:
            text = _inline(heading.group(1)).strip().strip("[]").strip()
            return _TYPE_PREFIX.sub("", text).strip()
    return ""


def _intro(markdown: str) -> str:
    """The text before the first section heading: how the exercise is run,
    without the questions and the key."""
    body = re.split(r"^\s*#{2,3}\s", markdown or "", maxsplit=1, flags=re.M)[0]
    lines = [l for l in body.splitlines() if not re.match(r"^\s*#\s", l)]
    return plain_text("\n".join(lines))


def _time_and_form(markdown: str) -> str:
    minutes = re.search(r"(\d{1,3})\s*min", markdown or "", flags=re.I)
    if not minutes:
        return ""
    form = ""
    lowered = (markdown or "").lower()
    for word, label in (("individuel", "individuelt"), ("to og to", "to og to"), ("gruppe", "i grupper"),
                        ("individual", "individually"), ("pairs", "in pairs"), ("groups", "in groups")):
        if word in lowered:
            form = label
            break
    return f"{minutes.group(1)} min" + (f" · {form}" if form else "")


def build_plan(exercise_type: str, title: str, markdown: str, answer: str) -> SlidePlan:
    """The slides' content: questions and key read from the exercise, the
    framing and notes from the model's answer -- and, when that answer cannot
    be used, from the exercise's own title and introduction."""
    data = _json(answer)
    chosen = str(data.get("title") or own_title(markdown) or title or "Øvelse")
    plan = SlidePlan(
        title=_title(_TYPE_PREFIX.sub("", chosen), TITLE_CHARS),
        lead_bold=_shorten(str(data.get("lead_bold") or _time_and_form(_intro(markdown))), 40),
        lead=_shorten(str(data.get("lead") or ""), LEAD_CHARS),
        notes=plain_text(str(data.get("notes") or "")) or _intro(markdown) or plain_text(markdown),
    )
    if exercise_type == "quiz":
        plan.sizes = QUIZ_SIZES
    if exercise_type in ("quiz", "discussion_questions"):
        items, answers = parse_questions(markdown)
        # A discussion's 'Til underviseren' lines are guidance, not questions.
        plan.items = [i for i in items if i.text]
        plan.answers = answers if exercise_type == "quiz" else []
    else:
        steps = [str(s) for s in (data.get("steps") or []) if str(s).strip()] or _fallback_steps(markdown)
        plan.items = [_step(s) for s in steps[:6]]
        if exercise_type != "case":
            plan.material = extract_material(markdown)
            if not plan.material:
                suggested = data.get("material") or []
                if isinstance(suggested, str):
                    suggested = [suggested]
                source = plain_text(markdown).lower()
                plan.material = [
                    _step(plain_text(str(m)), MATERIAL_ITEM_CHARS) for m in suggested
                    if str(m).strip() and _faithful(plain_text(str(m)).split(":", 1)[-1], source)
                ][:4]
        if exercise_type == "case":
            case = _section(markdown, "Casen", "The case")
            plan.case_text = _shorten(plain_text(case), 1400) if case else ""
    if not plan.items and not plan.case_text:
        # Nothing structured to read: the exercise's own lines, briefly.
        plan.items = [Item(_shorten(s, STEP_CHARS)) for s in _fallback_steps(markdown)[:5]]
    return plan
