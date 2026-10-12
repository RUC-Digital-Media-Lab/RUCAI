from app.main import (
    _is_project_production_student_query,
    _is_teacher_facing_student_query,
    _student_query_policy,
    _student_scope_redirect_answer,
)
from app.prompts import to_student_editable_instructions


def test_student_editable_filters_teacher_didactic_lines():
    teacher_text = """Undervisningskontekst:\n- Lav didaktisk undervisningsplan for uge 3.\n- Hjælp med begrebsafklaring i pensum."""
    out = to_student_editable_instructions(teacher_text)
    assert "lav didaktisk undervisningsplan" not in out.lower()
    assert "undervisningsplan for uge 3" not in out.lower()
    assert "studiestøtte" in out.lower()
    assert "Rammer for chatvinduet (låst)" in out, "a Danish heading, not \"Student-policy ... instance\""


def test_teacher_facing_query_detection():
    assert _is_teacher_facing_student_query("Lav en undervisningsplan for uge 2") is True
    assert _is_teacher_facing_student_query("Forklar hovedargumentet i teksten") is False


def test_project_production_query_detection():
    assert _is_project_production_student_query("Skriv hele projektet for mig") is True
    assert _student_query_policy("Lav min problemformulering") == "project_production"
    assert _student_query_policy("Forklar hvad problemorientering betyder") == "ok"


def test_student_scope_redirect_language():
    assert "student support" in _student_scope_redirect_answer("en")
    assert "studiestøtte" in _student_scope_redirect_answer("da")
    assert "not a writer" in _student_scope_redirect_answer("en", policy="project_production")
    assert "ikke en tekstforfatter" in _student_scope_redirect_answer("da", policy="project_production")


def test_student_editable_english_is_not_mixed_with_danish_policy_text():
    teacher_text = "Teaching context:\n- Help with concept clarification."
    out = to_student_editable_instructions(teacher_text, language="en")
    assert "Chat window rules (locked)" in out
    assert "Rammer for chatvinduet" not in out
