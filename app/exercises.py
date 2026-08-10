from __future__ import annotations

from typing import Any, Dict, List, Optional

from .config import Settings
from .db import get_connection
from .llm import generate_answer
from .search import search_chunks


EXERCISE_TYPES = {"group_exercise", "discussion_questions", "quiz", "case"}

_TYPE_LABELS = {
    "da": {
        "group_exercise": "en gruppeøvelse",
        "discussion_questions": "et sæt diskussionsspørgsmål",
        "quiz": "en quiz med svarnøgle",
        "case": "en case-baseret øvelse",
    },
    "en": {
        "group_exercise": "a group exercise",
        "discussion_questions": "a set of discussion questions",
        "quiz": "a quiz with an answer key",
        "case": "a case-based exercise",
    },
}

_WORK_FORMAT_LABELS = {
    "da": {"groups": "grupper", "individual": "individuelt arbejde", "plenary": "plenum"},
    "en": {"groups": "groups", "individual": "individual work", "plenary": "plenary discussion"},
}

_LEVEL_LABELS = {
    "da": {"intro": "introducerende niveau", "advanced": "øvet niveau"},
    "en": {"intro": "introductory level", "advanced": "advanced level"},
}

# How many retrieved passages ground the generation.
_CONTEXT_CHUNKS = 6
_MAX_CONTEXT_CHARS = 8000


def _representative_chunks_for_documents(
    settings: Settings,
    course_id: int,
    filenames: List[str],
    per_doc: int = 3,
) -> List[Dict[str, Any]]:
    """First substantive chunks per selected document, used when no topic is given."""
    if not filenames:
        return []
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT filename, page_start, chunk_index, content
                FROM (
                    SELECT COALESCE(NULLIF(d.display_name, ''), d.filename) AS filename,
                           c.page_start, c.chunk_index, c.content,
                           ROW_NUMBER() OVER (
                               PARTITION BY c.document_id ORDER BY c.chunk_index
                           ) AS rn
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE d.course_id = %s
                      AND (d.filename = ANY(%s) OR d.display_name = ANY(%s))
                      AND c.chunk_role = 'content'
                      AND length(trim(c.content)) > 0
                ) ranked
                WHERE rn <= %s
                ORDER BY filename, chunk_index;
                """,
                (course_id, filenames, filenames, max(1, per_doc)),
            )
            rows = cur.fetchall()
    return [
        {"filename": row[0], "page_start": row[1], "chunk_index": row[2], "content": row[3]}
        for row in rows
    ]


def gather_exercise_context(
    settings: Settings,
    course_id: int,
    filenames: List[str],
    topic: str,
) -> List[Dict[str, Any]]:
    if topic.strip():
        # Semantic search scoped to the selected documents via filename filter.
        return search_chunks(
            topic,
            settings,
            _CONTEXT_CHUNKS,
            course_id,
            diversify_by_document=True,
            filename_tokens=filenames or None,
        )
    return _representative_chunks_for_documents(settings, course_id, filenames)


def build_exercise_prompt(
    *,
    exercise_type: str,
    topic: str,
    work_format: str,
    duration_minutes: int,
    level: str,
    extra_wishes: str,
    course_title: str,
    contexts: List[Dict[str, Any]],
    language: str,
    course_knowledge: str = "",
) -> str:
    lang = "da" if language == "da" else "en"
    type_label = _TYPE_LABELS[lang].get(exercise_type, _TYPE_LABELS[lang]["group_exercise"])
    format_label = _WORK_FORMAT_LABELS[lang].get(work_format, work_format)
    level_label = _LEVEL_LABELS[lang].get(level, level)

    context_blocks = []
    used = 0
    for c in contexts:
        content = str(c.get("content") or "").strip()
        if not content:
            continue
        block = f"[{c.get('filename')} – s. {c.get('page_start')}]\n{content}"
        if used + len(block) > _MAX_CONTEXT_CHARS:
            break
        context_blocks.append(block)
        used += len(block)
    context_text = "\n\n".join(context_blocks) if context_blocks else "(ingen uddrag)" if lang == "da" else "(no excerpts)"

    if lang == "da":
        head = (
            f"Du hjælper en universitetsunderviser på kurset \"{course_title}\" med at designe {type_label}.\n"
            f"Rammer: {format_label}, ca. {duration_minutes} minutter, {level_label}.\n"
        )
        knowledge_line = (
            f"Om kurset (skrevet af underviseren – lad det styre niveau, begrebsbrug og eksempler):\n"
            f"{course_knowledge.strip()}\n"
            if course_knowledge.strip()
            else ""
        )
        topic_line = f"Emne/fokus: {topic}\n" if topic.strip() else ""
        wishes_line = f"Underviserens ønsker: {extra_wishes}\n" if extra_wishes.strip() else ""
        instructions = (
            "\nSkriv øvelsen på dansk med:\n"
            "1. En kort titel.\n"
            "2. Formål (1-2 sætninger, kobling til pensum).\n"
            "3. Trin-for-trin-instruktion til de studerende med tidsangivelser.\n"
            "4. Hvad underviseren skal forberede.\n"
            "5. Forslag til opsamling i plenum.\n"
            "Byg øvelsen på uddragene fra pensum nedenfor, og henvis til teksterne ved filnavn, hvor det er relevant.\n"
        )
    else:
        head = (
            f"You are helping a university teacher on the course \"{course_title}\" design {type_label}.\n"
            f"Constraints: {format_label}, approx. {duration_minutes} minutes, {level_label}.\n"
        )
        knowledge_line = (
            f"About the course (written by the teacher – let it govern level, terminology and examples):\n"
            f"{course_knowledge.strip()}\n"
            if course_knowledge.strip()
            else ""
        )
        topic_line = f"Topic/focus: {topic}\n" if topic.strip() else ""
        wishes_line = f"Teacher's wishes: {extra_wishes}\n" if extra_wishes.strip() else ""
        instructions = (
            "\nWrite the exercise in English with:\n"
            "1. A short title.\n"
            "2. Purpose (1-2 sentences, tied to the readings).\n"
            "3. Step-by-step student instructions with timings.\n"
            "4. What the teacher must prepare.\n"
            "5. A suggested plenary debrief.\n"
            "Ground the exercise in the curriculum excerpts below and reference the texts by filename where relevant.\n"
        )

    excerpts_header = "--- UDDRAG FRA PENSUM ---" if lang == "da" else "--- CURRICULUM EXCERPTS ---"
    end_marker = "--- SLUT ---" if lang == "da" else "--- END ---"
    return f"{head}{knowledge_line}{topic_line}{wishes_line}{instructions}\n{excerpts_header}\n{context_text}\n{end_marker}"


def generate_exercise(
    settings: Settings,
    *,
    course_id: int,
    course_title: str,
    exercise_type: str,
    topic: str,
    filenames: List[str],
    work_format: str,
    duration_minutes: int,
    level: str,
    extra_wishes: str,
    language: str,
    course_knowledge: str = "",
) -> Dict[str, Any]:
    contexts = gather_exercise_context(settings, course_id, filenames, topic)
    prompt = build_exercise_prompt(
        exercise_type=exercise_type,
        topic=topic,
        work_format=work_format,
        duration_minutes=duration_minutes,
        level=level,
        extra_wishes=extra_wishes,
        course_title=course_title,
        contexts=contexts,
        language=language,
        course_knowledge=course_knowledge,
    )
    content = generate_answer(prompt, settings)
    return {
        "content": content,
        "context_filenames": sorted({str(c.get("filename")) for c in contexts if c.get("filename")}),
        "context_count": len(contexts),
    }
