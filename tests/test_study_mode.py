"""Study mode: the student steers how they are taught, not what is true.

Adapted from the UvA AI Chat manual's "Study Mode". The point is that a
student can ask to be helped differently mid-explanation — a hint instead of
an answer, one step at a time — without the teacher's framing being loosened.
"""

import app.main as main
from app.prompts import STUDY_MODES, study_guidance


def test_every_mode_has_both_languages():
    for mode in STUDY_MODES:
        assert study_guidance(mode, "da"), mode
        assert study_guidance(mode, "en"), mode


def test_an_unknown_mode_is_ignored_rather_than_raising():
    """A client left open in a browser tab may send a mode we have retired.
    That must cost the student an unsteered answer, not their question."""
    assert study_guidance("nonsense") == ""
    assert study_guidance("") == ""


def test_the_hint_mode_withholds_the_answer():
    text = study_guidance("hint")
    assert "hint i stedet for svaret" in text
    assert "sig det ikke selv" in text


def test_the_ask_mode_turns_the_answer_into_a_question():
    assert "Svar ikke" in study_guidance("ask")
    assert "Do not answer" in study_guidance("ask", "en")


def test_the_steer_is_the_last_thing_the_model_reads():
    """It has to outrank the standing instruction about how to answer, or
    "ask me instead" is overridden by "write an answer with citations"."""
    prompt = main._build_student_prompt(
        "Hvad er problemorientering?", [], "SYSTEM", [], language="da", study_mode="ask"
    )
    assert prompt.rindex("STYRING FRA DEN STUDERENDE") > prompt.rindex("kildehenvisninger")


def test_no_mode_leaves_the_prompt_untouched():
    """The default is an ordinary answer: most questions want one."""
    plain = main._build_student_prompt("Q", [], "SYSTEM", [], language="da")
    assert "STYRING FRA DEN STUDERENDE" not in plain


def test_the_mode_does_not_reach_the_teachers_own_prompt():
    """Study mode is a student-side control. Nothing in the teacher's prompt
    builder should grow a way to switch it on."""
    import inspect

    from app import prompts

    source = inspect.getsource(prompts.compose_sparring_prompt)
    assert "study" not in source.lower()


def test_the_request_accepts_and_bounds_the_field():
    req = main.StudentChatRequest(message="hej", study_mode="hint")
    assert req.study_mode == "hint"
    assert main.StudentChatRequest(message="hej").study_mode == ""
