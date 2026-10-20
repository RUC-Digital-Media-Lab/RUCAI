import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .config import Settings
from .content_roles import FUNCTION_WORDS, looks_like_reference_text, split_reference_entries
from .llm import generate_answer
from .prompts import compose_system_prompt, DEFAULT_EDITABLE_INSTRUCTIONS, recent_turns
from .search import (
    course_documents,
    list_course_representative_chunks,
    search_chunks,
    spread_document_chunks,
)

INTENT_NARROW = "narrow"
INTENT_SYNTHESIS = "synthesis"
INTENT_COMPARE = "compare"

_SYNTHESIS_MARKERS = [
    " beskriv pensum ",
    " gennemgå pensum ",
    " gennemgaa pensum ",
    " fortæl om pensum ",
    " hvordan hænger ",
    " hænger pensum ",
    " samlet overblik ",
    " på tværs ",
    " sammenhæng i pensum ",
    " hvad er der i pensum ",
    " hvad handler pensum om ",
    " overblik over pensum ",
    " tværgående ",
    " compare the curriculum ",
    " describe curriculum ",
    " describe the curriculum ",
    " how does the curriculum fit together ",
    " across the texts ",
    " overall synthesis ",
]

_COMPARE_MARKERS = [
    " sammenlign ",
    " compare ",
    " forskelle ",
    " ligheder ",
    " versus ",
    " vs ",
    " hold op imod ",
]

_RETRIEVAL_PROFILES: Dict[str, Dict[str, Any]] = {
    INTENT_NARROW: {
        "min_top_k": 5,
        "candidate_multiplier": 8,
        "diversify_by_document": False,
        "max_per_document": 2,
        "target_unique_docs": 2,
        "required_min_refs_cap": 0,
    },
    INTENT_SYNTHESIS: {
        "min_top_k": 12,
        "candidate_multiplier": 16,
        "diversify_by_document": True,
        "max_per_document": 1,
        "target_unique_docs": 5,
        "required_min_refs_cap": 5,
    },
    INTENT_COMPARE: {
        "min_top_k": 10,
        "candidate_multiplier": 14,
        "diversify_by_document": True,
        "max_per_document": 1,
        "target_unique_docs": 4,
        "required_min_refs_cap": 4,
    },
}

_ALLOWED_SOURCE_COUNTS = {1, 2, 3, 4, 5, 6, 7, 8, 10}


def auto_source_count_for_intent(intent: str) -> int:
    if intent == INTENT_SYNTHESIS:
        return 6
    if intent == INTENT_COMPARE:
        return 4
    return 3


def resolve_requested_sources(top_k: object, intent: str) -> int:
    if isinstance(top_k, str) and top_k.strip().lower() == "auto":
        return auto_source_count_for_intent(intent)
    try:
        requested = int(top_k)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return auto_source_count_for_intent(intent)
    requested = max(1, min(10, requested))
    if requested in _ALLOWED_SOURCE_COUNTS:
        return requested
    return min(_ALLOWED_SOURCE_COUNTS, key=lambda allowed: abs(allowed - requested))


def is_auto_source_count(top_k: object) -> bool:
    return isinstance(top_k, str) and top_k.strip().lower() == "auto"

_DOC_TOKEN_STOPWORDS = {
    "tekst",
    "teksten",
    "article",
    "kapitel",
    "chapter",
    "paper",
    "rapport",
    "report",
    "pdf",
    "docx",
    "pptx",
    "et",
    "al",
    "teksten",
    "tekstens",
    "siger",
    "about",
    "says",
    "hvad",
    "hvordan",
    "hvorfor",
    "what",
    "which",
    "when",
}

# Words that say a text is meant, or ask the question, rather than name it.
_DOC_TOKEN_STOPWORDS |= {
    "tekst", "tekster", "teksterne", "artikel", "artiklen", "kapitlet", "bogen", "book", "text",
    "article", "står", "staar", "handler", "skriver", "mener", "fortæller", "forklar", "opsummer",
    "sammenfat", "denne", "dette", "disse", "noget", "hvilke", "hvilken", "does", "this", "that",
    "about", "argue", "says", "summarise", "summarize", "overview", "hovedpointer",
}

_FOLLOWUP_MARKERS = [
    " andre tekster ",
    " samme spørgsmål ",
    " også ",
    "what about",
    "other texts",
    "same question",
    "do other texts",
]


# ---- a text named in the question ----------------------------------------
# Filenames spell Danish letters out ("EskjaerHelles2015") and run words
# together; people write "Eskjær", "Eskjærs" or, typing fast, "ek´kjær". The
# two sides are folded to the same spelling and a one-letter slip is allowed
# in longer names.

_APOSTROPHES = re.compile(r"[´`'’‘]")


def fold_name(text: str) -> str:
    """Lower case, æ/ø/å spelled out, accents and apostrophes dropped."""
    folded = _APOSTROPHES.sub("", str(text or "")).lower()
    folded = folded.replace("æ", "ae").replace("ø", "oe").replace("å", "aa")
    folded = unicodedata.normalize("NFKD", folded)
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


_FOLDED_STOPWORDS = {fold_name(w) for w in _DOC_TOKEN_STOPWORDS}


def _tokens(folded: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", folded) if len(t) >= 4 and t not in _FOLDED_STOPWORDS}


def _query_doc_tokens(query: str) -> set[str]:
    return _tokens(fold_name(query))


def _one_edit_apart(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    for i in range(len(long_)):
        if long_[:i] + long_[i + 1:] == short:
            return True
    return False


def _token_matches(query_token: str, doc_token: str) -> bool:
    if query_token == doc_token:
        return True
    # A slip of one letter, or a genitive s, in a name long enough that it
    # cannot then be mistaken for another word.
    return min(len(query_token), len(doc_token)) >= 6 and _one_edit_apart(query_token, doc_token)


def _tokens_match(query_tokens: set[str], doc_tokens: set[str]) -> bool:
    return any(_token_matches(q, d) for q in query_tokens for d in doc_tokens)


# A long word may sit inside a filename written as one word:
# "projektarbejde" in "Kolmos_2008_PBLogprojektarbejde".
_MIN_INSIDE_WORD = 8


def _name_score(query_tokens: set[str], doc_tokens: set[str]) -> int:
    """How many words of the question the document's name answers to."""
    score = 0
    for q in query_tokens:
        if any(_token_matches(q, d) for d in doc_tokens):
            score += 1
        elif len(q) >= _MIN_INSIDE_WORD and any(q in d for d in doc_tokens):
            score += 1
    return score


def _has_explicit_doc_hint(query: str) -> bool:
    return bool(
        re.search(
            r"\b(tekst|teksten|tekstens|text|article|artiklen|artikel|chapter|kapitel|kapitlet|"
            r"bog|bogen|book|paper)\b",
            fold_name(query),
        )
    )


# Asking what a text says, as a whole, rather than what it says about
# something: "hvad står der i X-teksten", "hvad handler X om", "opsummér".
_OVERVIEW_QUESTION = re.compile(
    r"(hvad staa?r der|hvad handler|hvad gaar .{0,60} ud paa|opsummer|sammenfat|resumer|"
    r"hovedpointe|hovedargument|hovedbudskab|centrale pointer|hvad siger|hvad skriver|"
    r"what does .{0,60} (say|argue)|what is .{0,60} about|summari[sz]e|main (point|argument|idea)|overview)"
)
_ABOUT_SOMETHING = re.compile(r"\b(om|about|angaaende|regarding|vedroerende)\b")


def is_overview_question(query: str) -> bool:
    q = fold_name(query).strip()
    # "hvad handler teksten om?" ends in "om" without naming a topic.
    q = re.sub(r"\b(om|about)\W*$", "", q)
    return bool(_OVERVIEW_QUESTION.search(q)) and not _ABOUT_SOMETHING.search(q)


def named_documents(query: str, documents: List[Tuple[int, List[str]]]) -> List[int]:
    """The documents a question refers to by name, if it plainly refers to some.

    Only when the question says it is about a text ("teksten", "artiklen",
    "bogen"): a bare word overlap is not a request, as the note in
    filter_contexts_for_explicit_doc_mention explains. Where several texts
    answer, those matching the most words of the question win; more than
    three left means the words are too common to pick out a text, and
    nothing is picked.
    """
    if not _has_explicit_doc_hint(query):
        return []
    wanted = _query_doc_tokens(query)
    if not wanted:
        return []
    scores: dict[int, int] = {}
    for doc_id, names in documents:
        doc_tokens: set[str] = set()
        for name in names:
            if name:
                doc_tokens |= _doc_tokens_from_filename(name)
        score = _name_score(wanted, doc_tokens)
        if score:
            scores[doc_id] = score
    if not scores:
        return []
    # "Nielsen og Jensenius-bogen": three texts answer to Nielsen, one to both.
    best = max(scores.values())
    hits = [doc_id for doc_id, score in scores.items() if score == best]
    return hits if len(hits) <= 3 else []


def query_document_tokens(query: str) -> set[str]:
    return _query_doc_tokens(query)


def has_explicit_document_hint(query: str) -> bool:
    return _has_explicit_doc_hint(query)


def _is_synthesis_query(query: str) -> bool:
    return bool(detect_query_intent(query)["intent"] == INTENT_SYNTHESIS)


def _normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def detect_query_intent(query: str) -> Dict[str, object]:
    q = f" {_normalize_query(query)} "
    if not q.strip():
        return {"intent": INTENT_NARROW, "confidence": 0.5, "signals": ["empty_query_default"]}

    synthesis_score = 0.0
    compare_score = 0.0
    signals: List[str] = []

    if any(marker in q for marker in _SYNTHESIS_MARKERS):
        synthesis_score += 0.8
        signals.append("synthesis_phrase_match")

    if " pensum " in q and re.search(r"\b(beskriv|gennemgå|gennemgaa|forklar|describe|explain)\b", q):
        synthesis_score += 0.8
        signals.append("curriculum_overview_verb")

    if any(marker in q for marker in _COMPARE_MARKERS):
        compare_score += 0.8
        signals.append("compare_phrase_match")

    token_count = len(re.findall(r"\w+", q))
    if token_count >= 12:
        synthesis_score += 0.1
        signals.append("long_query")

    broad_words = ["pensum", "overblik", "tværs", "samlet", "sammenhæng", "helhed", "overall"]
    broad_hits = sum(1 for w in broad_words if f" {w} " in q)
    if broad_hits >= 2:
        synthesis_score += 0.15
        signals.append("broad_terms")
    elif broad_hits == 1:
        synthesis_score += 0.08

    compare_words = ["sammenlign", "forskelle", "ligheder", "versus", "vs", "compare"]
    compare_hits = sum(1 for w in compare_words if f" {w} " in q)
    if compare_hits >= 2:
        compare_score += 0.15
        signals.append("compare_terms")
    elif compare_hits == 1:
        compare_score += 0.08

    if compare_score >= 0.8:
        return {"intent": INTENT_COMPARE, "confidence": min(1.0, compare_score), "signals": signals}
    if synthesis_score >= 0.8:
        return {"intent": INTENT_SYNTHESIS, "confidence": min(1.0, synthesis_score), "signals": signals}
    return {
        "intent": INTENT_NARROW,
        "confidence": max(0.5, min(0.79, max(synthesis_score, compare_score))),
        "signals": signals or ["default_narrow"],
    }


def _distinct_doc_count(contexts: List[Dict[str, object]]) -> int:
    keys = {_canonical_document_key(c) for c in contexts if _canonical_document_key(c)}
    return len(keys)


def _normalize_filename_for_grouping(filename: str) -> str:
    name = str(filename or "").strip()
    # Remove upload timestamp prefix, e.g. 20260221-212730-MyDoc.pdf -> MyDoc.pdf
    name = re.sub(r"^\d{8}-\d{6}-", "", name)
    return name.lower()


def _display_filename(filename: str) -> str:
    name = str(filename or "").strip()
    return re.sub(r"^\d{8}-\d{6}-", "", name)


def _doc_tokens_from_filename(filename: str) -> set[str]:
    base = _display_filename(filename)
    base = re.sub(r"\.(pdf|docx|pptx)$", "", base, flags=re.IGNORECASE)
    # "EskjaerHelles2015" -> "Eskjaer Helles 2015"
    base = re.sub(r"(?<=[a-zæøå])(?=[A-ZÆØÅ])", " ", base)
    base = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", base)
    return _tokens(fold_name(base))


def filter_contexts_for_explicit_doc_mention(
    query: str,
    contexts: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    q = f" {_normalize_query(query)} "
    if not q.strip() or not contexts:
        return contexts

    query_tokens = _query_doc_tokens(query)
    explicit_doc_hint = _has_explicit_doc_hint(query)
    if not query_tokens:
        return contexts
    # Only narrow to a named document when the reader actually referred to one
    # ("teksten", "artiklen", "kapitel"). A bare word overlap is not a request:
    # with a large shared library attached, ordinary subject terms collide with
    # academic titles — asking "hvad er connective action?" would otherwise be
    # read as a request for a paper that merely has "connective" in its name,
    # discarding the course's own text on exactly that concept.
    if not explicit_doc_hint:
        return contexts

    matched_keys: set[str] = set()
    for item in contexts:
        doc_key = _canonical_document_key(item)
        if not doc_key:
            continue
        filename = str(item.get("filename") or "")
        filename_tokens = _doc_tokens_from_filename(filename)
        if _tokens_match(query_tokens, filename_tokens):
            matched_keys.add(doc_key)

    if not matched_keys:
        # Let caller run a targeted retrieval fallback before failing hard.
        return contexts

    narrowed = [c for c in contexts if _canonical_document_key(c) in matched_keys]
    return narrowed or contexts


def contexts_match_query_document_hint(query: str, contexts: List[Dict[str, object]]) -> bool:
    tokens = _query_doc_tokens(query)
    if not tokens or not contexts:
        return False
    for item in contexts:
        filename_tokens = _doc_tokens_from_filename(str(item.get("filename") or ""))
        if _tokens_match(tokens, filename_tokens):
            return True
    return False


def _canonical_document_key(ctx: Dict[str, object]) -> str:
    filename = str(ctx.get("filename") or "").strip()
    if filename:
        return _normalize_filename_for_grouping(filename)
    path = str(ctx.get("path") or "").strip()
    if path:
        return _normalize_filename_for_grouping(path.split("/")[-1])
    return ""


def _normalize_content_for_fingerprint(text: str) -> str:
    compact = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return compact[:280]


def _is_followup_query(query: str) -> bool:
    q = f" {_normalize_query(query)} "
    if not q.strip():
        return False
    return any(marker in q for marker in _FOLLOWUP_MARKERS)


def _last_user_message(history: List[Dict[str, object]]) -> str:
    for item in reversed(history):
        if str(item.get("role") or "").lower() == "user":
            msg = str(item.get("content") or "").strip()
            if msg:
                return msg
    return ""


def _looks_like_reference_chunk(content: str) -> bool:
    return looks_like_reference_text(content)


def filter_reference_noise(contexts: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not contexts:
        return contexts
    non_ref = [
        c
        for c in contexts
        if bool(c.get("coverage_source")) or not _looks_like_reference_chunk(str(c.get("content") or ""))
    ]
    # Keep refs only if everything looks like refs.
    return non_ref or contexts


def _dedupe_contexts(contexts: List[Dict[str, object]]) -> List[Dict[str, object]]:
    seen: set[Tuple[str, int, str]] = set()
    out: List[Dict[str, object]] = []
    # Best first: by the fused score where the search gave one (meaning and
    # words together), by distance otherwise. Coverage passages lead as before.
    for item in sorted(
        contexts,
        key=lambda c: (
            0 if bool(c.get("coverage_source")) else 1,
            -float(c["score"]) if c.get("score") is not None else 0.0,
            float(c.get("distance")) if c.get("distance") is not None else 9999.0,
        ),
    ):
        doc_key = _canonical_document_key(item)
        page = int(item.get("page_start") or 0)
        fingerprint = _normalize_content_for_fingerprint(str(item.get("content") or ""))
        key = (
            doc_key,
            page,
            fingerprint,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _keep_rare_hit(selected: List[Dict[str, object]], pool: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Make sure a passage with the question's very rare word is kept.

    A word found in a handful of passages ("Hvad bruges Infomedia til?") is
    what the question is about. On rucai.dk the one passage naming Infomedia
    came fifth, from a fourth text, and the selection -- the best passage of
    each of the three best texts -- left it out.
    """
    if any(c.get("rare_hit") for c in selected):
        return selected
    rare = next((c for c in pool if c.get("rare_hit")), None)
    return selected + [rare] if rare is not None else selected


def _select_for_profile(
    contexts: List[Dict[str, object]],
    *,
    top_k: int,
    diversify_by_document: bool,
    max_per_document: int,
) -> List[Dict[str, object]]:
    if not diversify_by_document:
        return _keep_rare_hit(contexts[:top_k], contexts)

    per_doc_used: Dict[str, int] = {}
    selected: List[Dict[str, object]] = []
    for item in contexts:
        doc_key = _canonical_document_key(item)
        used = per_doc_used.get(doc_key, 0)
        if used >= max(1, max_per_document):
            continue
        selected.append(item)
        per_doc_used[doc_key] = used + 1
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        selected_ids = {id(x) for x in selected}
        for item in contexts:
            if id(item) in selected_ids:
                continue
            selected.append(item)
            if len(selected) >= top_k:
                break
    return _keep_rare_hit(selected, contexts)


def select_source_first_contexts(
    contexts: List[Dict[str, object]],
    *,
    target_sources: int,
    max_chunks_per_source: int = 3,
) -> List[Dict[str, object]]:
    target = max(1, int(target_sources))
    per_source_cap = max(1, int(max_chunks_per_source))
    deduped = _dedupe_contexts(contexts)

    selected: List[Dict[str, object]] = []
    selected_ids: set[int] = set()
    selected_sources: set[str] = set()
    per_source_count: Dict[str, int] = {}

    # Pass 1: pick best chunk from each source until source target is reached.
    for item in deduped:
        source_key = _canonical_document_key(item)
        if not source_key or source_key in selected_sources:
            continue
        selected.append(item)
        selected_ids.add(id(item))
        selected_sources.add(source_key)
        per_source_count[source_key] = 1
        if len(selected_sources) >= target:
            break

    # Pass 2: add more chunks from already selected sources.
    for item in deduped:
        if id(item) in selected_ids:
            continue
        source_key = _canonical_document_key(item)
        if not source_key or source_key not in selected_sources:
            continue
        used = per_source_count.get(source_key, 0)
        if used >= per_source_cap:
            continue
        selected.append(item)
        per_source_count[source_key] = used + 1

    if not selected:
        return _keep_rare_hit(deduped[:target], deduped)
    return _keep_rare_hit(selected, deduped)


def _build_query_variants(query: str, intent: str) -> List[str]:
    variants = [query.strip()]
    if intent == INTENT_SYNTHESIS:
        variants.append(f"{query.strip()} på tværs af alle tekster i pensum")
        variants.append("samlet overblik over pensum og centrale sammenhænge")
    elif intent == INTENT_COMPARE:
        variants.append(f"sammenlign centrale ligheder og forskelle: {query.strip()}")
        variants.append(f"{query.strip()} hold teksterne op imod hinanden")

    out: List[str] = []
    seen: set[str] = set()
    for v in variants:
        clean = " ".join(v.split())
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return out


def _run_retrieval_round(
    *,
    query_variants: List[str],
    settings: Settings,
    course_id: int,
    top_k: int,
    diversify_by_document: bool,
    max_per_document: int,
    candidate_multiplier: int,
    include_reference_chunks: bool = False,
    filename_tokens: Optional[List[str]] = None,
    document_ids: Optional[List[int]] = None,
) -> List[Dict[str, object]]:
    merged: List[Dict[str, object]] = []
    for q in query_variants:
        rows = search_chunks(
            q,
            settings,
            top_k,
            course_id,
            diversify_by_document=diversify_by_document,
            max_per_document=max_per_document,
            candidate_multiplier=candidate_multiplier,
            include_reference_chunks=include_reference_chunks,
            filename_tokens=filename_tokens,
            document_ids=document_ids,
        )
        merged.extend(rows)
    deduped = _dedupe_contexts(merged)
    return _select_for_profile(
        deduped,
        top_k=top_k,
        diversify_by_document=diversify_by_document,
        max_per_document=max_per_document,
    )


# A conversation now runs until the teacher starts a new one, so its length is
# unbounded. Only the recent turns are worth their place in the prompt, and an
# overflowing prompt makes Ollama return an empty answer rather than an error.
MAX_HISTORY_MESSAGES = 20


def _format_history(history: List[Dict[str, object]]) -> str:
    if not history:
        return "Ingen tidligere beskeder."
    lines: List[str] = []
    for item in recent_turns(history, max_messages=MAX_HISTORY_MESSAGES, alternate=False):
        role = str(item.get("role", "user")).upper()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "Ingen tidligere beskeder."


def build_prompt(
    query: str,
    contexts: List[Dict[str, object]],
    system_prompt: str,
    history: List[Dict[str, object]],
    required_min_refs: int = 0,
    language: str = "da",
    max_snippets_per_source: int = 1,
) -> str:
    grouped_sources = build_grouped_sources(contexts, max_snippets_per_source=max_snippets_per_source)
    blocks = []
    allowed_sources = []
    for source in grouped_sources:
        ref = int(source["ref"])
        allowed_sources.append(f"[{ref}] {source.get('filename', 'ukendt')}")
        snippets = source.get("snippets") or []
        for snippet in snippets:
            header = f"[{ref}] {_display_filename(str(snippet.get('filename', source.get('filename', 'ukendt'))))} p{snippet.get('page_start', '?')}"
            blocks.append(f"{header}\n{snippet.get('content', '')}")

    context_text = "\n\n".join(blocks)
    history_text = _format_history(history)
    breadth_instruction = ""
    if required_min_refs > 0:
        breadth_instruction = (
            "\n\nKRAV TIL KILDEBREDDE:\n"
            f"- Dette er et bredt/syntetisk spørgsmål. Brug mindst {required_min_refs} forskellige kilder fra KILDER-listen.\n"
            "- Marker kilder løbende med [n].\n"
            "- Hvis du ikke kan nå kravet fagligt forsvarligt, forklar kort hvorfor."
        )

    final_instruction = (
        "\n\nWrite the answer in English with clear source citations [1], [2]. "
        "If multiple excerpts come from the same document, use the same [n]. "
        "Use ONLY the allowed uploaded sources listed under ALLOWED SOURCES. "
        "Do NOT introduce external literature, author-year references, DOI citations, or a separate bibliography section."
        if language == "en"
        else "\n\nSkriv et svar med tydelige kildehenvisninger [1], [2]. "
        "Hvis flere tekstuddrag kommer fra samme dokument, brug samme [n]. "
        "Brug KUN de tilladte uploadede kilder under TILLADTE KILDER. "
        "Indfør ikke ekstern litteratur, forfatter-år referencer, DOI-citater eller en separat bibliografi."
    )

    return (
        system_prompt
        + "\n\nSAMTALEHISTORIK:\n"
        + history_text
        + "\n\nTILLADTE KILDER:\n"
        + ("\n".join(allowed_sources) if allowed_sources else "(ingen)")
        + "\n\nKILDER:\n"
        + context_text
        + "\n\nBRUGERSPØRGSMÅL:\n"
        + query
        + breadth_instruction
        + final_instruction
    )


def build_grouped_sources(
    contexts: List[Dict[str, object]],
    *,
    max_snippets_per_source: int = 3,
) -> List[Dict[str, object]]:
    refs: Dict[str, int] = {}
    next_ref = 1
    grouped: Dict[str, Dict[str, object]] = {}
    ordered: List[str] = []
    per_source_seen: Dict[str, set[Tuple[int, str]]] = {}

    for ctx in contexts:
        key = _canonical_document_key(ctx)
        if not key:
            continue
        if key not in refs:
            refs[key] = next_ref
            next_ref += 1
        if key not in grouped:
            grouped[key] = {
                "ref": refs[key],
                "source_key": key,
                "filename": _display_filename(str(ctx.get("filename") or "")),
                "path": ctx.get("path"),
                "snippets": [],
            }
            per_source_seen[key] = set()
            ordered.append(key)

        snippet_fingerprint = _normalize_content_for_fingerprint(str(ctx.get("content") or ""))
        snippet_key = (int(ctx.get("page_start") or 0), snippet_fingerprint)
        if snippet_key in per_source_seen[key]:
            continue
        per_source_seen[key].add(snippet_key)

        snippets = grouped[key]["snippets"]
        if isinstance(snippets, list) and len(snippets) < max(1, max_snippets_per_source):
            snippets.append(
                {
                    "filename": _display_filename(str(ctx.get("filename") or "")),
                    "document_id": ctx.get("document_id"),
                    "origin": ctx.get("origin") or "course",
                    "page_start": ctx.get("page_start"),
                    "page_end": ctx.get("page_end"),
                    "chunk_index": ctx.get("chunk_index"),
                    "content": ctx.get("content"),
                    "distance": ctx.get("distance"),
                }
            )

    return [grouped[key] for key in ordered]


def _citations_from_contexts(contexts: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped_sources = build_grouped_sources(contexts, max_snippets_per_source=1)
    citations: List[Dict[str, object]] = []
    for source in grouped_sources:
        first_snippet = (source.get("snippets") or [{}])[0]
        citations.append(
            {
                "ref": source.get("ref"),
                "filename": _display_filename(str(source.get("filename") or "")),
                "page_start": first_snippet.get("page_start"),
                "chunk_index": first_snippet.get("chunk_index"),
            }
        )
    return citations


# Words that say what kind of question it is, not what it is about: an entry
# matching "what" or "text" has matched nothing.
_QUESTION_WORDS = frozenset("""
what does about which would could should there their these those explain describe mean means
text texts tekst teksten teksterne tekster hvad hvordan hvilke hvilken hvorfor siger skriver
forklar betyder eksempel example examples help hjælp idea idée opgave assignment curriculum pensum
matter matters important vigtig vigtigt understand forstå forstår
""".split())


def _subject_terms(text: str) -> set[str]:
    """The words a question is about, cut to six letters so that "democracy"
    meets "democratic" and "disinformation" its plural."""
    out = set()
    for w in re.findall(r"[^\W\d_]{4,}", str(text or "")):
        w = w.lower()
        if w not in FUNCTION_WORDS and w not in _QUESTION_WORDS:
            out.add(w[:6])
    return out


def reference_mentions_for_query(
    query: str,
    contexts: List[Dict[str, object]],
    limit: int = 6,
    per_document: int = 3,
) -> List[Dict[str, object]]:
    """The works a question's texts cite that match the question, one entry
    each: "Allcott, H., & Gentzkow, M. (2017). Social media and fake news ...".

    It used to show the first 250 characters of a matching passage of a
    reference list, which was whatever entries opened it -- "References
    Achen, C. H. ..." -- and looked like a citation in the answer. An entry
    is shown only if it shares a word with the question; none, no list.
    """
    wanted = _subject_terms(query)
    if not wanted:
        return []
    scored = []
    for order, ctx in enumerate(contexts):
        for entry in split_reference_entries(str(ctx.get("content") or "")):
            score = len(wanted & _subject_terms(entry))
            if score:
                scored.append((-score, order, entry, ctx))
    scored.sort(key=lambda x: (x[0], x[1]))
    out: List[Dict[str, object]] = []
    seen: set = set()
    per_doc: Dict[object, int] = {}
    for _, _, entry, ctx in scored:
        # The same work cited by two texts, spaced and punctuated each its own way.
        key = re.sub(r"\W+", "", entry.lower())[:80]
        doc = ctx.get("document_id") or ctx.get("filename")
        if key in seen or per_doc.get(doc, 0) >= per_document:
            continue
        seen.add(key)
        per_doc[doc] = per_doc.get(doc, 0) + 1
        out.append({
            "filename": _display_filename(str(ctx.get("filename") or "")),
            "page_start": ctx.get("page_start"),
            "content": entry,
            "document_id": ctx.get("document_id"),
            "chunk_index": ctx.get("chunk_index"),
        })
        if len(out) >= limit:
            break
    return out


# Enough of a named text to say what it is about, without one text filling
# the prompt: ten passages of ~300 words, drawn from across the text.
_NAMED_PASSAGES = 10


def _named_document_contexts(
    query: str,
    variants: List[str],
    settings: Settings,
    course_id: int,
    document_ids: List[int],
) -> List[Dict[str, object]]:
    if is_overview_question(query):
        return spread_document_chunks(settings, course_id, document_ids, total=_NAMED_PASSAGES)
    found: List[Dict[str, object]] = []
    for variant in variants:
        found.extend(search_chunks(variant, settings, _NAMED_PASSAGES, course_id, document_ids=document_ids))
    return _dedupe_contexts(found)[:_NAMED_PASSAGES]


def chat_response(
    query: str,
    settings: Settings,
    top_k: object,
    course_id: int,
    editable_instructions: str = DEFAULT_EDITABLE_INSTRUCTIONS,
    course_title: str = "",
    course_description: str = "",
    history: Optional[List[Dict[str, object]]] = None,
    language: str = "da",
    document_ids: Optional[List[int]] = None,
    use_instructions: bool = True,
    audience: str = "teacher",
) -> Dict[str, object]:
    """Answer from the course's texts -- or, with `document_ids`, from those
    alone: the texts of one teaching block, chosen in "Chat med pensum".
    `use_instructions=False` answers without the teacher's instructions."""
    conversation = history or []
    scope = [int(i) for i in document_ids] if document_ids else None
    intent_info = detect_query_intent(query)
    intent = str(intent_info["intent"])
    profile = _RETRIEVAL_PROFILES.get(intent, _RETRIEVAL_PROFILES[INTENT_NARROW])
    auto_source_count = is_auto_source_count(top_k)
    requested_sources = resolve_requested_sources(top_k, intent)
    retrieval_k = max(requested_sources, int(profile["min_top_k"]))
    initial_candidate_k = max(retrieval_k, requested_sources * 3)
    variants = _build_query_variants(query, intent)
    if _is_followup_query(query):
        anchor = _last_user_message(conversation)
        if anchor:
            anchored = f"{anchor.strip()} | {query.strip()}"
            variants = [anchored] + [v for v in variants if v != anchored]
    # A text named in the question is answered from that text alone, and a
    # question about the text as a whole from across it.
    named_ids = (
        named_documents(
            query,
            [d for d in course_documents(settings, course_id) if scope is None or d[0] in scope],
        )
        if has_explicit_document_hint(query)
        else []
    )
    named_contexts = (
        _named_document_contexts(query, variants, settings, course_id, named_ids) if named_ids else []
    )
    if named_contexts:
        contexts = named_contexts
        retrieval_rounds = 1
    else:
        contexts = _run_retrieval_round(
            query_variants=variants,
            settings=settings,
            course_id=course_id,
            top_k=initial_candidate_k,
            diversify_by_document=bool(profile["diversify_by_document"]),
            max_per_document=int(profile["max_per_document"]),
            candidate_multiplier=int(profile["candidate_multiplier"]),
            include_reference_chunks=False,
            document_ids=scope,
        )
        coverage_contexts: List[Dict[str, object]] = []
        if auto_source_count and intent == INTENT_SYNTHESIS:
            coverage_contexts = list_course_representative_chunks(
            settings, course_id, limit_sources=20, document_ids=scope
        )
            coverage_contexts = filter_reference_noise(coverage_contexts)
            if coverage_contexts:
                requested_sources = max(requested_sources, _distinct_doc_count(coverage_contexts))
                contexts = _dedupe_contexts(contexts + coverage_contexts)
        per_source_chunk_cap = 3 if intent in {INTENT_SYNTHESIS, INTENT_COMPARE} else 2
        contexts = select_source_first_contexts(
            contexts,
            target_sources=requested_sources,
            max_chunks_per_source=per_source_chunk_cap,
        )
        contexts = filter_reference_noise(contexts)
        contexts = filter_contexts_for_explicit_doc_mention(query, contexts)
        explicit_doc_tokens = _query_doc_tokens(query)
        explicit_doc_hint = _has_explicit_doc_hint(query)
        if explicit_doc_hint and explicit_doc_tokens and not contexts_match_query_document_hint(query, contexts):
            targeted = _run_retrieval_round(
                query_variants=variants,
                settings=settings,
                course_id=course_id,
                top_k=max(initial_candidate_k + 6, requested_sources * 4),
                diversify_by_document=True,
                max_per_document=max(1, int(profile["max_per_document"])),
                candidate_multiplier=int(profile["candidate_multiplier"]) + 4,
                include_reference_chunks=False,
                document_ids=scope,
                filename_tokens=sorted(explicit_doc_tokens),
            )
            targeted = select_source_first_contexts(
                targeted,
                target_sources=requested_sources,
                max_chunks_per_source=per_source_chunk_cap,
            )
            targeted = filter_reference_noise(targeted)
            targeted = filter_contexts_for_explicit_doc_mention(query, targeted)
            if targeted:
                contexts = targeted
        retrieval_rounds = 1

        unique_docs = _distinct_doc_count(contexts)
        target_unique_docs = int(profile["target_unique_docs"])
        if intent in {INTENT_SYNTHESIS, INTENT_COMPARE} and unique_docs < target_unique_docs:
            fallback_variants = _build_query_variants(
                f"{query.strip()} samlet overblik på tværs",
                intent,
            )
            combined_variants = []
            for v in variants + fallback_variants:
                if v not in combined_variants:
                    combined_variants.append(v)
            round_two = _run_retrieval_round(
                query_variants=combined_variants,
                settings=settings,
                course_id=course_id,
                top_k=max(initial_candidate_k + 6, requested_sources * 4),
                diversify_by_document=True,
                max_per_document=1,
                candidate_multiplier=int(profile["candidate_multiplier"]) + 8,
                include_reference_chunks=False,
                document_ids=scope,
            )
            contexts = select_source_first_contexts(
                _dedupe_contexts(contexts + round_two + coverage_contexts),
                target_sources=requested_sources,
                max_chunks_per_source=per_source_chunk_cap,
            )
            contexts = filter_reference_noise(contexts)
            contexts = filter_contexts_for_explicit_doc_mention(query, contexts)
            retrieval_rounds = 2
            unique_docs = _distinct_doc_count(contexts)

    system_prompt = compose_system_prompt(
        editable_instructions,
        course_title=course_title,
        course_description=course_description,
        language="en" if language == "en" else "da",
        include_editable=use_instructions,
        # "student" for a role tried out before it reaches a window.
        audience="student" if audience == "student" else "teacher",
    )
    # Passages are ~300 words (they were whole pages), so a text may bring
    # up to three to the prompt instead of one.
    snippets_per_source = _NAMED_PASSAGES if named_contexts else 3
    grouped_sources = build_grouped_sources(contexts, max_snippets_per_source=max(3, snippets_per_source))
    reference_raw = _run_retrieval_round(
        query_variants=variants,
        settings=settings,
        course_id=course_id,
        top_k=min(max(requested_sources * 2, 4), 12),
        diversify_by_document=True,
        max_per_document=1,
        candidate_multiplier=max(6, int(profile["candidate_multiplier"]) // 2),
        include_reference_chunks=True,
        document_ids=scope,
    )
    reference_mentions = reference_mentions_for_query(query, reference_raw)
    source_count = len(grouped_sources)
    chunk_count = len(contexts)
    required_min_refs = 0
    required_cap = int(profile["required_min_refs_cap"])
    if required_cap > 0 and source_count > 0:
        required_min_refs = min(required_cap, source_count)
    if auto_source_count and intent == INTENT_SYNTHESIS and source_count > 0:
        required_min_refs = source_count

    if not contexts:
        answer = (
            "I cannot answer confidently from the currently available material. "
            "Please rephrase the question or upload more relevant texts."
            if language == "en"
            else "Jeg kan ikke svare fagligt sikkert ud fra det aktuelle materiale. "
            "Prøv at omformulere spørgsmålet eller upload flere relevante tekster."
        )
        prompt = build_prompt(
            query,
            contexts,
            system_prompt,
            conversation,
            required_min_refs=required_min_refs,
            language=language,
            max_snippets_per_source=snippets_per_source,
        )
    else:
        prompt = build_prompt(
            query,
            contexts,
            system_prompt,
            conversation,
            required_min_refs=required_min_refs,
            language=language,
            max_snippets_per_source=snippets_per_source,
        )
        answer = generate_answer(prompt, settings)
    return {
        "query": query,
        "k": requested_sources,
        "intent": intent,
        "intent_confidence": float(intent_info.get("confidence") or 0.0),
        "intent_signals": list(intent_info.get("signals") or []),
        "retrieval_rounds": retrieval_rounds,
        "unique_documents": source_count,
        "answer": answer,
        "contexts": contexts,
        "sources": grouped_sources,
        "citations": _citations_from_contexts(contexts),
        "source_count": source_count,
        "chunk_count": chunk_count,
        "reference_mentions": reference_mentions,
        "prompt": prompt,
        "scope_document_count": len(scope) if scope else None,
    }
