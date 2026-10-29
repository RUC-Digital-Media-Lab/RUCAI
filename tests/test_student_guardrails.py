"""Academic integrity and metacognition in every student window. The rules
are added when the student asks, not when the window is published, so the
windows already open get them too (their prompts are frozen snapshots)."""

import app.main as main
from app.prompts import STUDENT_GUARDRAILS_DA, STUDENT_GUARDRAILS_EN


def _system(language):
    msgs = main._build_student_messages("Skriv min opgave", [], "GAMMELT VINDUE", [], language=language)
    return msgs[0]["content"]


def test_a_window_published_before_the_rules_gets_them():
    system = _system("da")
    assert system.startswith("GAMMELT VINDUE")
    assert STUDENT_GUARDRAILS_DA.strip() in system


def test_the_rules_follow_the_window_language():
    assert STUDENT_GUARDRAILS_EN.strip() in _system("en")
    assert "Faglig integritet" not in _system("en")


def test_the_rules_cover_what_was_missing():
    da = STUDENT_GUARDRAILS_DA
    assert "modelbesvarelser" in da and "Omskriv ikke" in da
    assert "øvespørgsmål" in da and "læse- eller skrivestrategi" in da
    assert "ikke i hvert svar" in da and "egne ord" in da and "ansvaret for sin læring" in da
    en = STUDENT_GUARDRAILS_EN
    assert "model answers" in en and "not in every answer" in en and "responsible for their own learning" in en
