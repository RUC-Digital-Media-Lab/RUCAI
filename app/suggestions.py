"""Three questions a freshly indexed document can actually answer.

A teacher who has just uploaded their syllabus meets an empty chat box and
has to invent a good question before the platform has shown them anything.
These suggestions remove that blank page: one click produces a real answer
with a highlighted passage, which is the moment the product explains itself.
"""

from __future__ import annotations

import logging
import re
from typing import Optional, Sequence

from .config import Settings
from .llm import generate_answer


logger = logging.getLogger("rucai.suggestions")

MAX_QUESTIONS = 3
# Local models are slow enough that prompt size is felt directly by the
# teacher waiting for the card to appear; three shorter excerpts are plenty
# to ground three questions.
MAX_EXCERPT_CHARS = 700
MAX_QUESTION_CHARS = 160


PROMPT_DA = """Du får uddrag af en tekst, der indgår i et universitetskursus.

Skriv {count} spørgsmål, som teksten selv kan besvare. Spørgsmålene skal kunne
besvares alene ud fra uddragene — opfind ikke indhold, der ikke står der.

Spørgsmålene skal handle om tekstens begreber, argumenter og skel — det, man
ville drøfte på et seminar. Ikke enkeltstående tal, procenter, årstal eller
navne; sådanne spørgsmål får platformen til at ligne en søgemaskine.

Godt: "Hvordan skelner teksten mellem misinformation og desinformation?"
Dårligt: "Hvor mange konti drev Internet Research Agency?"

Krav:
- Skriv på dansk.
- Ét spørgsmål per linje. Ingen nummerering, ingen indledning, ingen forklaring.
- Spørg til begreber, argumenter, skel eller antagelser — ikke til enkelttal.
- Ikke "Hvad handler teksten om?" — vær fagligt konkret.
- Højst 20 ord per spørgsmål.

Tekst: {title}

Uddrag:
{excerpts}
"""

PROMPT_EN = """You are given excerpts from a text used in a university course.

Write {count} questions the text itself can answer. They must be answerable
from the excerpts alone — do not invent content that is not there.

The questions must be about the text's concepts, arguments and distinctions —
what you would discuss in a seminar. Not isolated figures, percentages, years
or names; those make the platform look like a search engine.

Good: "How does the text distinguish misinformation from disinformation?"
Bad: "How many accounts did the Internet Research Agency run?"

Requirements:
- Write in English.
- One question per line. No numbering, no preamble, no explanation.
- Ask about concepts, arguments, distinctions or assumptions — not single figures.
- Not "What is this text about?" — be substantively specific.
- At most 20 words per question.

Text: {title}

Excerpts:
{excerpts}
"""


def build_prompt(title: str, excerpts: Sequence[str], language: Optional[str]) -> str:
    trimmed = [e.strip()[:MAX_EXCERPT_CHARS] for e in excerpts if e and e.strip()]
    body = "\n\n---\n\n".join(trimmed)
    template = PROMPT_EN if (language or "da").lower().startswith("en") else PROMPT_DA
    return template.format(count=MAX_QUESTIONS, title=title or "uden titel", excerpts=body)


def parse_questions(raw: str) -> list[str]:
    """Pull clean question lines out of whatever the model returned.

    Models drift towards numbering and bullets however firmly the prompt asks
    them not to, so strip that here rather than trusting instructions.
    """
    questions: list[str] = []
    for line in (raw or "").splitlines():
        text = line.strip()
        if not text:
            continue
        text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", text)
        text = text.strip().strip('"').strip()
        if "?" not in text:
            continue
        # Keep only up to the first question mark: models sometimes append
        # a justification after the question itself.
        text = text[: text.index("?") + 1].strip()
        if len(text) < 10 or len(text) > MAX_QUESTION_CHARS:
            continue
        if text.lower() in {q.lower() for q in questions}:
            continue
        questions.append(text)
        if len(questions) == MAX_QUESTIONS:
            break
    return questions


def generate_suggested_questions(
    title: str,
    excerpts: Sequence[str],
    language: Optional[str],
    settings: Settings,
) -> list[str]:
    """Never raises: no suggestions is a worse page, not a broken upload."""
    if not excerpts:
        return []
    try:
        raw = generate_answer(build_prompt(title, excerpts, language), settings)
    except Exception as exc:  # noqa: BLE001 - best effort by design
        logger.warning("Could not generate suggestions for %r: %s", title, exc)
        return []
    return parse_questions(raw)
