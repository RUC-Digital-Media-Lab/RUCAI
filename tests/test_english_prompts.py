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
