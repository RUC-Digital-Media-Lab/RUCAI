"""Suggested questions: parsing is what breaks, so that is what is tested."""

from pathlib import Path

import app.ingest as ingest
from app.config import Settings
from app.suggestions import (
    MAX_QUESTIONS,
    build_prompt,
    generate_suggested_questions,
    parse_questions,
)


def _settings() -> Settings:
    return Settings(
        data_root=Path("/tmp"),
        upload_root=Path("/tmp"),
        db_host="localhost",
        db_port=5432,
        db_name="t",
        db_user="t",
        db_password="t",
        ollama_base_url="http://localhost:11434",
        embed_model="bge-m3",
        chat_model="gemma4:12b",
        auth_username="t",
        auth_password="p",
        auth_users_file=Path("/tmp/u.json"),
        auth_ttl_seconds=3600,
    )


def test_parses_plain_lines():
    raw = "Hvad er connective action?\nHvordan defineres hybride mediesystemer?\nHvad viser kapitel 3?"
    assert len(parse_questions(raw)) == 3


def test_strips_numbering_and_bullets():
    """Models add numbering however firmly the prompt forbids it."""
    raw = "1. Hvad er connective action?\n- Hvordan defineres hybride mediesystemer?\n• Hvad viser kapitel 3?"
    questions = parse_questions(raw)
    assert questions[0] == "Hvad er connective action?"
    assert questions[1].startswith("Hvordan")
    assert questions[2].startswith("Hvad viser")


def test_drops_preamble_and_lines_without_questions():
    raw = "Her er tre spørgsmål:\n\nHvad er connective action?\nDet var dem."
    assert parse_questions(raw) == ["Hvad er connective action?"]


def test_cuts_justification_after_the_question_mark():
    raw = "Hvad er connective action? Dette spørgsmål rammer tekstens kerne."
    assert parse_questions(raw) == ["Hvad er connective action?"]


def test_caps_at_three_and_drops_duplicates():
    raw = "\n".join(["Hvad er connective action?"] * 2 + ["Hvad er kollektiv handling?", "Hvad er hybride medier?", "Hvad er andet?"])
    questions = parse_questions(raw)
    assert len(questions) == MAX_QUESTIONS
    assert len(set(q.lower() for q in questions)) == MAX_QUESTIONS


def test_rejects_too_short_and_too_long():
    raw = "Hva?\n" + "Hvad " * 60 + "?"
    assert parse_questions(raw) == []


def test_prompt_follows_the_document_language():
    assert "Write" in build_prompt("T", ["abc"], "en")
    assert "Skriv" in build_prompt("T", ["abc"], "da")
    assert "Skriv" in build_prompt("T", ["abc"], None), "Danish is the default"


def test_no_excerpts_means_no_llm_call(monkeypatch):
    called = []
    monkeypatch.setattr("app.suggestions.generate_answer", lambda *a: called.append(1) or "")
    assert generate_suggested_questions("T", [], "da", _settings()) == []
    assert not called


def test_llm_failure_yields_no_suggestions_rather_than_raising(monkeypatch):
    def boom(*a):
        raise RuntimeError("model is down")

    monkeypatch.setattr("app.suggestions.generate_answer", boom)
    assert generate_suggested_questions("T", ["some text"], "da", _settings()) == []


def test_a_failed_suggestion_never_fails_the_upload(monkeypatch):
    """The document is already indexed; suggestions are a bonus on top."""

    def boom(conn, document_id):
        raise RuntimeError("db gone")

    monkeypatch.setattr(ingest, "get_connection", lambda s: (_ for _ in ()).throw(RuntimeError("db gone")))
    assert ingest.build_document_suggestions(_settings(), 1) == []
