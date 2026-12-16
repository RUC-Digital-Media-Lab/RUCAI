"""An English course gets English prompts throughout. A Danish default used
to stand in for instructions nobody had written, so an English student
window told the model -- in Danish -- to help teachers plan."""

import re

import pytest

from app.prompts import (
    DEFAULT_EDITABLE_INSTRUCTIONS,
    compose_system_prompt,
    default_teacher_instructions,
    to_student_editable_instructions,
)

# Words that only turn up in the Danish texts.
DANISH = re.compile(r"\b(og|ikke|angivet|Undervisningskontekst|Studiekontekst|Projektkontekst|undervisere|studerende|Svar|Fokusér|Hjælp)\b")


@pytest.mark.parametrize("workspace", ["teaching", "supervision"])
@pytest.mark.parametrize("saved", ["", None, DEFAULT_EDITABLE_INSTRUCTIONS])
def test_an_english_student_window_has_no_danish_in_it(workspace, saved):
    student = to_student_editable_instructions(saved or "", language="en", workspace_type=workspace)
    prompt = compose_system_prompt(student, "DAVID_TEST", "", audience="student", language="en", workspace_type=workspace)
    assert not DANISH.search(prompt), DANISH.search(prompt).group(0)
    assert "(not specified)" in prompt


@pytest.mark.parametrize("workspace", ["teaching", "supervision"])
def test_an_english_teacher_prompt_has_no_danish_in_it(workspace):
    for saved in ("", default_teacher_instructions("da", workspace)):
        prompt = compose_system_prompt(saved, "Course", "", audience="teacher", language="en", workspace_type=workspace)
        assert not DANISH.search(prompt), DANISH.search(prompt).group(0)


def test_the_student_default_never_tells_the_model_to_help_teachers():
    for lang in ("da", "en"):
        text = to_student_editable_instructions(DEFAULT_EDITABLE_INSTRUCTIONS, language=lang)
        assert "teachers with planning" not in text and "undervisere med planlægning" not in text


def test_a_teachers_own_words_are_kept_in_the_language_they_wrote_them_in():
    own = "Undervisningskontekst:\n- Brug eksempler fra dansk politik."
    assert "dansk politik" in compose_system_prompt(own, "C", "", audience="teacher", language="en")


def test_danish_stays_danish():
    prompt = compose_system_prompt(to_student_editable_instructions("", language="da"), "", "", audience="student", language="da")
    assert "Studiekontekst" in prompt and "(ikke angivet)" in prompt


def test_a_danish_question_is_asked_for_in_danish_even_in_an_english_window():
    """DeepSeek followed an English window's "Write in English" over a Danish
    question; the turn now names Danish as plainly as it names English."""
    import app.main as main
    from app.chat import build_prompt

    messages = main._build_student_messages(
        "Hvad er et ekkokammer?", [], "You are RUCAI.\nWrite in English in a clear, supportive study-oriented tone.", [],
        language="da",
    )
    assert "Skriv svaret på dansk" in messages[-1]["content"]
    english = main._build_student_messages("What is an echo chamber?", [], "Du er RUCAI.", [], language="en")
    assert "Write the answer in English" in english[-1]["content"]
    teacher = build_prompt("Hvad er et ekkokammer?", [], "Write in English.", [], language="da")
    assert "Skriv svaret på dansk" in teacher


@pytest.mark.parametrize("saved", [
    # The Danish default before 2026-10-22, saved unchanged.
    "Undervisningskontekst:\n- Fokusér på at hjælpe undervisere med planlægning, begrebsafklaring og øvelsesdesign.\n"
    "- Svar kort og præcist først, efterfulgt af konkrete forslag.\n",
    DEFAULT_EDITABLE_INSTRUCTIONS,
    "",
])
def test_a_saved_danish_default_shows_in_english_on_the_english_page(monkeypatch, saved):
    """The editor on the English page showed a Danish default a teacher had
    once saved unchanged."""
    import app.main as main

    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: saved)
    course = {"id": 1, "workspace_type": "teaching"}
    assert main._course_instructions(None, course, "en") == default_teacher_instructions("en", "teaching")
    assert main._course_instructions(None, course, "da") == default_teacher_instructions("da", "teaching")


def test_a_teachers_own_instructions_are_left_alone(monkeypatch):
    import app.main as main

    own = "Undervisningskontekst:\n- Brug eksempler fra dansk politik."
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: own)
    assert main._course_instructions(None, {"id": 1}, "en") == own
