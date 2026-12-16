from __future__ import annotations

import logging
import random
import re
from typing import Any, Dict, List, Optional

import httpx

from .config import Settings
from .content_roles import looks_like_front_matter as _is_front_matter
from .db import get_connection
from .llm import LlmError, generate_answer
from .search import search_chunks, spread_evenly

logger = logging.getLogger("rucai.exercises")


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

# What the level asks of the students, said concretely: "advanced" alone
# reads to a model as "longer", not as "harder".
_LEVEL_DEMANDS = {
    "da": {
        "intro": "Spørg til forståelse af tekstens centrale begreber og pointer.",
        "advanced": "Spørg til anvendelse, sammenligning og kritisk vurdering af tekstens begreber – ikke kun gengivelse.",
    },
    "en": {
        "intro": "Ask about understanding the texts' central concepts and points.",
        "advanced": "Ask for application, comparison and critical assessment of the texts' concepts – not only recall.",
    },
}

# The excerpts shown to the model. A chunk is usually a whole book page, so
# each is trimmed to its share of the budget rather than letting the first
# two pages use it all and the rest fall off the end.
_MAX_CONTEXT_CHARS = 24000
_MIN_CHARS_PER_EXCERPT = 800
_TOPIC_CHUNKS = 10
# Without a topic, passages (~300 words each) are drawn from across the
# chosen texts.
_MIN_SLOTS = 8
_MAX_SLOTS = 12


class NoExerciseMaterial(Exception):
    """There is no course text to build on.

    Raised rather than drafting anyway: without excerpts the model wrote a
    generic exercise and told the teacher the excerpt field "was empty".
    """


def _display_filename(filename: object) -> str:
    """The name a teacher recognises: without the upload timestamp and the
    file extension. The model copies whatever label it is given, so a label
    like '20260819-084316-Henriksen et al. 2024.pdf' ended up in the questions."""
    name = re.sub(r"^\d{8}-\d{6}-", "", str(filename or ""))
    return re.sub(r"\.(pdf|docx)$", "", name, flags=re.IGNORECASE)


# ---- front matter ----------------------------------------------------------
# A quiz built on a table of contents asks which page chapter 8 starts on.
# Chunks stored before the front-matter role existed are still marked as
# content, so the check is made here as well as at ingestion.

def looks_like_front_matter(text: str) -> bool:
    """Too thin, or a table of contents, colophon or index, to build on."""
    body = str(text or "").strip()
    return len(body) < 300 or _is_front_matter(body)


# ---- which passages --------------------------------------------------------

def _course_content_chunks(
    settings: Settings, course_id: int, filenames: List[str]
) -> List[Dict[str, Any]]:
    """Every content chunk of the chosen texts -- or of the whole course when
    none are named, which is what "all texts ticked" is sent as."""
    filter_sql = ""
    params: List[object] = [course_id]
    if filenames:
        filter_sql = "AND (d.filename = ANY(%s) OR d.display_name = ANY(%s))"
        params.extend([filenames, filenames])
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT d.id, COALESCE(NULLIF(d.display_name, ''), d.filename) AS filename,
                       c.page_start, c.chunk_index, c.content, d.is_slides
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.course_id = %s
                  AND c.chunk_role = 'content'
                  AND length(trim(c.content)) > 0
                  {filter_sql}
                ORDER BY d.id, c.chunk_index;
                """,
                tuple(params),
            )
            rows = cur.fetchall()
    return [
        {
            "document_id": r[0], "filename": r[1], "page_start": r[2], "chunk_index": r[3], "content": r[4],
            "is_slides": bool(r[5]) if len(r) > 5 else False,
        }
        for r in rows
    ]


def select_spread_passages(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Passages drawn from across the chosen texts, skipping front matter.

    It used to take the first three chunks of each text -- which for a book
    chapter are the title page, the colophon and the table of contents.
    """
    by_doc: Dict[object, List[Dict[str, Any]]] = {}
    for chunk in chunks:
        if looks_like_front_matter(str(chunk.get("content") or "")):
            continue
        by_doc.setdefault(chunk.get("document_id") or chunk.get("filename"), []).append(chunk)
    docs = list(by_doc.values())
    if not docs:
        return []
    slots = min(_MAX_SLOTS, max(_MIN_SLOTS, len(docs)))
    if len(docs) >= slots:
        return [spread_evenly(doc, 1)[0] for doc in spread_evenly(docs, slots)]
    share, extra = divmod(slots, len(docs))
    picked: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs):
        picked.extend(spread_evenly(doc, share + (1 if i < extra else 0)))
    return picked


def gather_exercise_context(
    settings: Settings,
    course_id: int,
    filenames: List[str],
    topic: str,
) -> List[Dict[str, Any]]:
    if topic.strip():
        # Semantic search scoped to the selected documents via filename filter.
        found = search_chunks(
            topic,
            settings,
            _TOPIC_CHUNKS,
            course_id,
            diversify_by_document=True,
            filename_tokens=filenames or None,
        )
        return [c for c in found if not looks_like_front_matter(str(c.get("content") or ""))]
    return select_spread_passages(_course_content_chunks(settings, course_id, filenames))


# ---- what each type must look like -----------------------------------------
# One template used to serve all four types: title, purpose, step-by-step
# instructions with timings, preparation, debrief. That is a group exercise,
# so asking for a quiz produced a group exercise with a few reflection
# questions in step 3. Each type now states its own shape.

def quiz_question_count(duration_minutes: int) -> int:
    """About two and a half minutes a question, and never more than a class
    goes through together. Two minutes a question gave 13 questions for a
    15-minute slot, which nobody could answer and no slide could hold."""
    return max(3, min(10, round(duration_minutes / 2.5)))


def discussion_question_count(duration_minutes: int) -> int:
    return max(3, min(8, duration_minutes // 8))


def _type_instructions(exercise_type: str, lang: str, duration_minutes: int, format_label: str) -> str:
    n_quiz = quiz_question_count(duration_minutes)
    n_disc = discussion_question_count(duration_minutes)
    if lang == "da":
        shapes = {
            "quiz": (
                f"Lav en QUIZ – ikke en gruppeøvelse, en diskussion eller en case.\n"
                f"Skriv {n_quiz} spørgsmål med faste svarmuligheder, medmindre underviserens ønsker "
                f"angiver et andet antal eller format.\n"
                "Brug præcis denne opbygning:\n"
                "# [Titel på quizzen]\n"
                f"[1-2 sætninger om, hvordan quizzen afvikles i {format_label} på ca. {duration_minutes} minutter.]\n"
                "## Spørgsmål\n"
                "**1. [Spørgsmål]**\n"
                "A) [svarmulighed]\n"
                "B) [svarmulighed]\n"
                "C) [svarmulighed]\n"
                "(… og sådan videre for hvert spørgsmål)\n"
                "## Svarnøgle\n"
                "1. [Bogstav] – [én sætning om hvorfor, med henvisning til tekst og side]\n"
                "Regler for quizzen:\n"
                "- Præcis ét rigtigt svar pr. spørgsmål; fordel de rigtige svar på svarmulighederne.\n"
                "- Henvis til tekst og side i svarnøglen – ikke i spørgsmålene eller svarmulighederne.\n"
                "- De forkerte svar skal være troværdige – typiske misforståelser, ikke åbenlyst forkerte.\n"
                "- Hvert spørgsmål skal kunne besvares ud fra uddragene nedenfor.\n"
                "- Spørg til indhold: begreber, argumenter, eksempler og metoder. Spørg aldrig til "
                "sidetal, kapitelnumre, forfatternavne, udgivelsesår eller forlag.\n"
            ),
            "discussion_questions": (
                "Lav DISKUSSIONSSPØRGSMÅL – ikke en quiz med faste svar og ikke en trin-for-trin-øvelse.\n"
                f"Skriv {n_disc} åbne spørgsmål, medmindre underviserens ønsker angiver et andet antal.\n"
                "Brug præcis denne opbygning:\n"
                "# [Titel]\n"
                "**Formål:** [1-2 sætninger, kobling til pensum]\n"
                f"**Afvikling:** [hvordan spørgsmålene bruges i {format_label} på ca. {duration_minutes} minutter]\n"
                "## Spørgsmål\n"
                "**1. [Åbent spørgsmål, der ikke kan besvares med ja/nej?]**\n"
                "*Til underviseren:* [hvad et godt svar kommer ind på, med henvisning til tekst og side]\n"
                "(… og sådan videre)\n"
                "## Opsamling\n"
                "[forslag til, hvordan diskussionen samles op]\n"
                "Byg spørgsmålene op fra forståelse til kritisk refleksion.\n"
            ),
            "case": (
                "Lav en CASE-ØVELSE: en konkret, realistisk situation, som de studerende analyserer med "
                "begreber fra teksterne.\n"
                "Brug præcis denne opbygning:\n"
                "# [Titel]\n"
                "**Formål:** [1-2 sætninger, kobling til pensum]\n"
                "## Casen\n"
                "[150-250 ord: en konkret situation, gerne fra en dansk kontekst, med nok detaljer til at "
                "kunne analyseres]\n"
                "## Opgaver\n"
                f"[3-5 nummererede opgaver, hvor de studerende anvender tekstens begreber på casen, med "
                f"tidsangivelser, der tilsammen passer til ca. {duration_minutes} minutter i {format_label}]\n"
                "## Til underviseren\n"
                "[de pointer et godt svar bør indeholde, med henvisning til tekst og side]\n"
                "## Opsamling\n"
                "[forslag til opsamling i plenum]\n"
            ),
            "group_exercise": (
                "Lav en GRUPPEØVELSE med denne opbygning:\n"
                "1. En kort titel.\n"
                "2. Formål (1-2 sætninger, kobling til pensum).\n"
                f"3. Trin-for-trin-instruktion til de studerende med tidsangivelser, der tilsammen passer "
                f"til ca. {duration_minutes} minutter.\n"
                "4. Hvad underviseren skal forberede.\n"
                "5. Forslag til opsamling i plenum.\n"
            ),
        }
        return (
            "\nSkriv på dansk til universitetsstuderende – skriv 'de studerende', ikke 'elever'. Skriv kun "
            "selve materialet – ingen indledende bemærkninger til underviseren om denne opgave eller om "
            "uddragene.\n"
            + shapes.get(exercise_type, shapes["group_exercise"])
            + "Byg på uddragene fra pensum nedenfor, og henvis til teksterne ved navn og side. Skriv "
            "tekstens navn, som det står i uddraget, fx »Henriksen et al. 2024«, aldrig et filnavn i "
            "firkantede parenteser.\n"
        )
    shapes = {
        "quiz": (
            f"Write a QUIZ – not a group exercise, a discussion or a case.\n"
            f"Write {n_quiz} questions with fixed answer options, unless the teacher's wishes give "
            f"another number or format.\n"
            "Use exactly this structure:\n"
            "# [Quiz title]\n"
            f"[1-2 sentences on how the quiz is run in {format_label} in about {duration_minutes} minutes.]\n"
            "## Questions\n"
            "**1. [Question]**\n"
            "A) [option]\n"
            "B) [option]\n"
            "C) [option]\n"
            "(… and so on for every question)\n"
            "## Answer key\n"
            "1. [Letter] – [one sentence on why, citing text and page]\n"
            "Rules for the quiz:\n"
            "- Exactly one correct answer per question; spread the correct answers over the options.\n"
            "- Cite text and page in the answer key – not in the questions or the options.\n"
            "- Wrong options must be plausible – typical misunderstandings, not obviously wrong.\n"
            "- Every question must be answerable from the excerpts below.\n"
            "- Ask about content: concepts, arguments, examples and methods. Never ask about page "
            "numbers, chapter numbers, author names, publication years or publishers.\n"
        ),
        "discussion_questions": (
            "Write DISCUSSION QUESTIONS – not a quiz with fixed answers and not a step-by-step exercise.\n"
            f"Write {n_disc} open questions, unless the teacher's wishes give another number.\n"
            "Use exactly this structure:\n"
            "# [Title]\n"
            "**Purpose:** [1-2 sentences, tied to the readings]\n"
            f"**How to run it:** [how the questions are used in {format_label} in about {duration_minutes} minutes]\n"
            "## Questions\n"
            "**1. [Open question that cannot be answered yes/no?]**\n"
            "*For the teacher:* [what a good answer covers, citing text and page]\n"
            "(… and so on)\n"
            "## Debrief\n"
            "[how to draw the discussion together]\n"
            "Build the questions from understanding towards critical reflection.\n"
        ),
        "case": (
            "Write a CASE EXERCISE: a concrete, realistic situation the students analyse with concepts "
            "from the texts.\n"
            "Use exactly this structure:\n"
            "# [Title]\n"
            "**Purpose:** [1-2 sentences, tied to the readings]\n"
            "## The case\n"
            "[150-250 words: a concrete situation with enough detail to analyse]\n"
            "## Tasks\n"
            f"[3-5 numbered tasks applying the texts' concepts to the case, with timings adding up to "
            f"about {duration_minutes} minutes of {format_label}]\n"
            "## For the teacher\n"
            "[the points a good answer should make, citing text and page]\n"
            "## Debrief\n"
            "[a suggested plenary debrief]\n"
        ),
        "group_exercise": (
            "Write a GROUP EXERCISE with this structure:\n"
            "1. A short title.\n"
            "2. Purpose (1-2 sentences, tied to the readings).\n"
            f"3. Step-by-step student instructions with timings adding up to about {duration_minutes} minutes.\n"
            "4. What the teacher must prepare.\n"
            "5. A suggested plenary debrief.\n"
        ),
    }
    return (
        "\nWrite in English for university students. Write only the material itself – no preliminary "
        "remarks to the teacher about this request or the excerpts.\n"
        + shapes.get(exercise_type, shapes["group_exercise"])
        + "Ground it in the curriculum excerpts below and cite the texts by name and page. Write the "
        "text's name as it appears in the excerpt, e.g. 'Henriksen et al. 2024', never a file name in "
        "square brackets.\n"
    )


def _trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"


def _context_text(contexts: List[Dict[str, Any]], lang: str) -> str:
    usable = [c for c in contexts if str(c.get("content") or "").strip()]
    per_excerpt = max(_MIN_CHARS_PER_EXCERPT, _MAX_CONTEXT_CHARS // max(1, len(usable)))
    context_blocks = []
    used = 0
    for c in usable:
        content = _trim(str(c.get("content")).strip(), per_excerpt)
        # The teacher's slides are named as such: what the session covered,
        # in note form -- not literature to explain from.
        if c.get("is_slides"):
            where = "the teacher's slides, slide" if lang == "en" else "underviserens slides, slide"
        else:
            where = "p." if lang == "en" else "s."
        block = f"[{_display_filename(c.get('filename'))} – {where} {c.get('page_start')}]\n{content}"
        if used + len(block) > _MAX_CONTEXT_CHARS + _MIN_CHARS_PER_EXCERPT:
            break
        context_blocks.append(block)
        used += len(block)
    return "\n\n".join(context_blocks) if context_blocks else "(ingen uddrag)" if lang == "da" else "(no excerpts)"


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
    session_text: str = "",
) -> str:
    lang = "da" if language == "da" else "en"
    if exercise_type not in EXERCISE_TYPES:
        exercise_type = "group_exercise"
    type_label = _TYPE_LABELS[lang][exercise_type]
    format_label = _WORK_FORMAT_LABELS[lang].get(work_format, work_format)
    level_label = _LEVEL_LABELS[lang].get(level, level)
    level_demand = _LEVEL_DEMANDS[lang].get(level, "")

    context_text = _context_text(contexts, lang)
    # The page has one field for both: what the exercise is about and how.
    merged = bool(topic.strip()) and topic.strip() == extra_wishes.strip()

    if lang == "da":
        head = (
            f"Du hjælper en universitetsunderviser på kurset \"{course_title}\" med at designe {type_label}.\n"
            f"Rammer: {format_label}, ca. {duration_minutes} minutter, {level_label}. {level_demand}\n"
        )
        knowledge_line = (
            f"Om kurset (skrevet af underviseren – lad det styre niveau, begrebsbrug og eksempler):\n"
            f"{course_knowledge.strip()}\n"
            if course_knowledge.strip()
            else ""
        )
        # The teacher's own words about this session. It usually ends in a
        # reading list, so the exercise must be built on the excerpts below --
        # not on works that are only named.
        session_line = (
            f"Denne undervisningsgang (underviserens beskrivelse, kan indeholde en pensumliste "
            f"– byg kun på uddragene nedenfor, ikke på værker der blot er nævnt):\n"
            f"{session_text.strip()}\n"
            if session_text.strip()
            else ""
        )
        topic_line = f"Emne/fokus: {topic}\n" if topic.strip() and not merged else ""
        wishes_line = (
            f"Underviserens beskrivelse af øvelsen (går forud for standardformatet): {extra_wishes}\n"
            if merged
            else f"Underviserens ønsker (går forud for standardformatet): {extra_wishes}\n"
            if extra_wishes.strip()
            else ""
        )
    else:
        head = (
            f"You are helping a university teacher on the course \"{course_title}\" design {type_label}.\n"
            f"Constraints: {format_label}, approx. {duration_minutes} minutes, {level_label}. {level_demand}\n"
        )
        knowledge_line = (
            f"About the course (written by the teacher – let it govern level, terminology and examples):\n"
            f"{course_knowledge.strip()}\n"
            if course_knowledge.strip()
            else ""
        )
        session_line = (
            f"This session (the teacher's description, may include a reading list "
            f"– build only on the excerpts below, not on works merely named):\n"
            f"{session_text.strip()}\n"
            if session_text.strip()
            else ""
        )
        topic_line = f"Topic/focus: {topic}\n" if topic.strip() and not merged else ""
        wishes_line = (
            f"The teacher's description of the exercise (overrides the default format): {extra_wishes}\n"
            if merged
            else f"Teacher's wishes (these override the default format): {extra_wishes}\n"
            if extra_wishes.strip()
            else ""
        )

    instructions = _type_instructions(exercise_type, lang, duration_minutes, format_label)
    if extra_wishes.strip():
        # Said again after the template: a model follows the last and most
        # concrete instruction, and "som en tipskupon med 1, X og 2" lost to
        # the template's "A) B) C)" when it was only stated above it.
        instructions += (
            f"Underviserens ønsker går forud for skabelonen ovenfor – også for antal spørgsmål, "
            f"svarmuligheder og format: {extra_wishes.strip()}\n"
            if lang == "da"
            else f"The teacher's wishes override the template above – including the number of questions, "
            f"the answer options and the format: {extra_wishes.strip()}\n"
        )
    excerpts_header = "--- UDDRAG FRA PENSUM ---" if lang == "da" else "--- CURRICULUM EXCERPTS ---"
    end_marker = "--- SLUT ---" if lang == "da" else "--- END ---"
    return f"{head}{knowledge_line}{session_line}{topic_line}{wishes_line}{instructions}\n{excerpts_header}\n{context_text}\n{end_marker}"


# ---- did it come out as the type that was asked for? -----------------------

# Options as A) B) C), a. b. c., or a pools coupon's 1, X and 2 -- the
# teacher's wishes may ask for any of them.
_OPTION_LINE = re.compile(r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\(?(?:[A-D]|[12X])[\)\.:]\**\s+\S")
_NUMBERED_LINE = re.compile(r"(?m)^\s*(?:#+\s*)?(?:\*\*)?(?:spørgsmål\s+|question\s+)?\d{1,2}[\.\):]")
_ANSWER_KEY = re.compile(r"(?i)(svarnøgle|facit|answer key|korrekte svar|correct answers)")
_OPEN_QUESTION = re.compile(r"(?m)^\s*(?:#+\s*)?(?:\*\*)?\d{1,2}[\.\)].*\?")
_CASE_HEADING = re.compile(r"(?im)^#+\s*.*\bcase")
_TIMING = re.compile(r"(?i)\d+\s*(min\b|min\.|minutter|minutes)")


def draft_problem(exercise_type: str, content: str, language: str = "da") -> Optional[str]:
    """What is wrong with the draft's shape, or None when it is the type asked for.

    Deliberately lenient: it catches a quiz that is not a quiz, not a quiz
    with twelve questions where fifteen were suggested -- the teacher's own
    wishes may have asked for that.
    """
    text = str(content or "")
    da = language == "da"
    if exercise_type == "quiz":
        options = len(_OPTION_LINE.findall(text))
        questions = len(_NUMBERED_LINE.findall(text))
        if options < 9 or questions < 3:
            return (
                "der var ikke nummererede spørgsmål med faste svarmuligheder"
                if da else "there were no numbered questions with fixed answer options"
            )
        if not _ANSWER_KEY.search(text):
            return "svarnøglen manglede" if da else "the answer key was missing"
        return None
    if exercise_type == "discussion_questions":
        if len(_OPEN_QUESTION.findall(text)) < 3:
            return (
                "der var ikke mindst tre nummererede, åbne spørgsmål"
                if da else "there were not at least three numbered open questions"
            )
        return None
    if exercise_type == "case":
        if not _CASE_HEADING.search(text):
            return "der var ingen afsnit med selve casen" if da else "there was no section with the case itself"
        return None
    if not _TIMING.search(text):
        return "der var ingen tidsangivelser" if da else "there were no timings"
    return None


# ---- tidying the finished draft ------------------------------------------------
# Three things the model gets wrong however the prompt is worded, fixed in the
# text itself after it is written: the correct answers bunch on one letter
# (A in three of four questions, so students can guess), headings keep the
# template's square brackets, and Danish text gets English quotation marks.

_HEADING_BRACKETS = re.compile(r"(?m)^(\s*#{1,6}\s*)\[(.+?)\]\s*$")
_QUIZ_QUESTION = re.compile(r"^\s*\**\s*(\d{1,2})[.)]\s+")
_QUIZ_OPTION = re.compile(r"^(\s*\**\s*)([A-D])([).]\**)(\s+)(.*)$")
_KEY_LINE = re.compile(r"^(\s*\**\s*(\d{1,2})[.)]\s*\**\s*)([A-D])(\b\**)(.*)$")
_LETTER_MENTION = re.compile(r"\b(?:svar|option|mulighed|svarmulighed)\s+[A-D]\b|\b[A-D]\)", re.IGNORECASE)


def _strip_heading_brackets(text: str) -> str:
    return _HEADING_BRACKETS.sub(lambda m: m.group(1) + m.group(2).strip(), text)


def danish_quotes(text: str) -> str:
    """"fake news" and 'fake news' -> »fake news«. An apostrophe inside or at
    the end of a word (Monsees' tekst) is left alone."""
    text = re.sub(r'"([^"\n]{1,200}?)"', r"»\1«", text)
    return re.sub(r"(?<![\w'])'([^'\n]{1,120}?)'(?!\w)", r"»\1«", text)


def balance_answers(text: str, seed: Optional[int] = None) -> str:
    """Spread a quiz's correct answers over the letters.

    The option texts are not changed, only their order: the correct option
    swaps places with the one at its new letter, and the key follows. A
    question whose key explanation names other options by letter is left as
    it is, since moving the options would make that explanation wrong.
    """
    lines = text.split("\n")
    # The key's own heading: the last short line naming it. The title or the
    # introduction may mention it too ("Quiz med svarnøgle").
    headings = [
        i for i, l in enumerate(lines)
        if _ANSWER_KEY.search(l) and len(l.strip()) < 60 and not _QUIZ_OPTION.match(l)
    ]
    if not headings:
        return text
    key_start = headings[-1]
    options: dict[int, list[int]] = {}
    current: Optional[int] = None
    for i, line in enumerate(lines[:key_start]):
        found = _QUIZ_QUESTION.match(line)
        if found and not _QUIZ_OPTION.match(line):
            current = int(found.group(1))
            options[current] = []
        elif current is not None and _QUIZ_OPTION.match(line):
            options[current].append(i)
    key: dict[int, tuple[int, str]] = {}
    for i in range(key_start + 1, len(lines)):
        found = _KEY_LINE.match(lines[i])
        if found and int(found.group(2)) in options and int(found.group(2)) not in key:
            key[int(found.group(2))] = (i, found.group(3))
    usable = [q for q in key if len(options.get(q, [])) >= 2]
    if len(usable) < 3:
        return text
    letters = [key[q][1] for q in usable]
    top = max(letters.count(x) for x in set(letters))
    per_letter = max(len(options[q]) for q in usable)
    # A letter may be right about as often as an even spread gives it, and
    # twice in a short quiz (A, B, B is fine; A, A, A, B is not).
    allowed = max(2, -(-len(usable) // per_letter) + (1 if len(usable) >= 6 else 0))
    if top <= allowed:
        return text  # already spread out

    # A balanced set of target letters in a random-looking order, the same
    # every time for the same quiz.
    rng = random.Random(seed if seed is not None else sum(ord(c) for c in text))
    targets: list[str] = []
    for n, q in enumerate(usable):
        count = len(options[q])
        targets.append("ABCD"[n % count])
    rng.shuffle(targets)

    for q, target in zip(usable, targets):
        key_index, correct = key[q]
        explanation = _KEY_LINE.match(lines[key_index]).group(5)
        if _LETTER_MENTION.search(explanation) or target == correct:
            continue
        by_letter = {_QUIZ_OPTION.match(lines[i]).group(2): i for i in options[q]}
        if correct not in by_letter or target not in by_letter:
            continue
        a, b = by_letter[correct], by_letter[target]
        ma, mb = _QUIZ_OPTION.match(lines[a]), _QUIZ_OPTION.match(lines[b])
        lines[a] = f"{ma.group(1)}{ma.group(2)}{ma.group(3)}{ma.group(4)}{mb.group(5)}"
        lines[b] = f"{mb.group(1)}{mb.group(2)}{mb.group(3)}{mb.group(4)}{ma.group(5)}"
        k = _KEY_LINE.match(lines[key_index])
        lines[key_index] = f"{k.group(1)}{target}{k.group(4)}{k.group(5)}"
    return "\n".join(lines)


def tidy_exercise(content: str, exercise_type: str, language: str) -> str:
    text = _strip_heading_brackets(str(content or ""))
    if exercise_type == "quiz":
        text = balance_answers(text)
    if language == "da":
        text = danish_quotes(text)
    return text


def _correction(problem: str, type_label: str, language: str) -> str:
    if language == "da":
        return (
            f"\n\nVIGTIGT: Et tidligere udkast fulgte ikke formatet – {problem}. "
            f"Skriv {type_label} forfra, og følg opbygningen ovenfor præcist."
        )
    return (
        f"\n\nIMPORTANT: An earlier draft did not follow the format – {problem}. "
        f"Write {type_label} again from scratch and follow the structure above exactly."
    )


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
    session_text: str = "",
) -> Dict[str, Any]:
    contexts = gather_exercise_context(settings, course_id, filenames, topic)
    if not contexts:
        raise NoExerciseMaterial()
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
        session_text=session_text,
    )
    content = generate_answer(prompt, settings)
    lang = "da" if language == "da" else "en"
    problem = draft_problem(exercise_type, content, lang)
    retried = False
    if problem:
        # One more try with the fault named. A small local model follows a
        # named correction far better than the same instructions again.
        logger.info("Exercise draft (%s) off format: %s -- retrying once", exercise_type, problem)
        type_label = _TYPE_LABELS[lang].get(exercise_type, _TYPE_LABELS[lang]["group_exercise"])
        try:
            second = generate_answer(prompt + _correction(problem, type_label, lang), settings)
        except (LlmError, httpx.HTTPError) as exc:
            logger.warning("Exercise retry failed, keeping the first draft: %s", exc)
            second = ""
        retried = True
        if second and (draft_problem(exercise_type, second, lang) is None or not content.strip()):
            content = second
    content = tidy_exercise(content, exercise_type, lang)
    return {
        "content": content,
        "context_filenames": sorted({str(c.get("filename")) for c in contexts if c.get("filename")}),
        "context_count": len(contexts),
        "retried": retried,
    }


# ---- revising a draft in conversation ----------------------------------------
# After the first draft the teacher asks for changes ("gør den kortere"), and
# every answer is the whole exercise again: the latest answer is the version
# that is saved. Ten rounds, like the other conversations.

EXERCISE_REVISION_ROUNDS = 10


def build_revision_prompt(
    *,
    exercise_type: str,
    draft: str,
    earlier_requests: List[str],
    message: str,
    course_title: str,
    contexts: List[Dict[str, Any]],
    language: str,
    course_knowledge: str = "",
) -> str:
    lang = "da" if language == "da" else "en"
    if exercise_type not in EXERCISE_TYPES:
        exercise_type = "group_exercise"
    type_label = _TYPE_LABELS[lang][exercise_type]
    earlier = [r.strip() for r in earlier_requests if r.strip()]
    if lang == "da":
        parts = [f"Du hjælper en universitetsunderviser på kurset \"{course_title}\" med at rette {type_label}."]
        if course_knowledge.strip():
            parts.append(f"Om kurset (skrevet af underviseren):\n{course_knowledge.strip()}")
        parts.append(f"--- NUVÆRENDE UDKAST ---\n{draft.strip()}\n--- SLUT PÅ UDKAST ---")
        if earlier:
            parts.append(
                "Underviseren har allerede bedt om disse ændringer, og udkastet skal fortsat opfylde dem:\n"
                + "\n".join(f"- {r}" for r in earlier)
            )
        parts.append(f"Underviserens nye ønske: {message.strip()}")
        parts.append(
            "Skriv hele øvelsen igen med ændringen. Bevar alt det, underviseren ikke har bedt om at ændre "
            "– opbygning, tidsangivelser og kildehenvisninger. Byg kun på det nuværende udkast og uddragene "
            "nedenfor, og opfind ikke kilder eller sidetal. Svar kun med den færdige øvelse, uden indledning "
            "og uden kommentarer om, hvad du har ændret."
        )
        parts.append(f"--- UDDRAG FRA PENSUM ---\n{_context_text(contexts, lang)}\n--- SLUT ---")
    else:
        parts = [f"You are helping a university teacher on the course \"{course_title}\" revise {type_label}."]
        if course_knowledge.strip():
            parts.append(f"About the course (written by the teacher):\n{course_knowledge.strip()}")
        parts.append(f"--- CURRENT DRAFT ---\n{draft.strip()}\n--- END OF DRAFT ---")
        if earlier:
            parts.append(
                "The teacher has already asked for these changes, and the draft must still meet them:\n"
                + "\n".join(f"- {r}" for r in earlier)
            )
        parts.append(f"The teacher's new request: {message.strip()}")
        parts.append(
            "Write the whole exercise again with the change. Keep everything the teacher has not asked to "
            "change – structure, timings and source citations. Build only on the current draft and the "
            "excerpts below, and do not invent sources or page numbers. Reply with the finished exercise "
            "only, without an introduction and without comments on what you changed."
        )
        parts.append(f"--- CURRICULUM EXCERPTS ---\n{_context_text(contexts, lang)}\n--- END ---")
    return "\n\n".join(parts)


def revise_exercise(
    settings: Settings,
    *,
    course_id: int,
    course_title: str,
    exercise_type: str,
    draft: str,
    earlier_requests: List[str],
    message: str,
    topic: str,
    filenames: List[str],
    language: str,
    course_knowledge: str = "",
) -> Dict[str, Any]:
    # The same texts the draft was built on, found the same way, so its
    # citations can still be checked against them.
    contexts = gather_exercise_context(settings, course_id, filenames, topic)
    prompt = build_revision_prompt(
        exercise_type=exercise_type,
        draft=draft,
        earlier_requests=earlier_requests,
        message=message,
        course_title=course_title,
        contexts=contexts,
        language=language,
        course_knowledge=course_knowledge,
    )
    lang = "da" if language == "da" else "en"
    content = tidy_exercise(generate_answer(prompt, settings), exercise_type, lang)
    return {"content": content}
