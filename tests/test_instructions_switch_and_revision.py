"""Answering without the teacher's instructions, and revising an exercise in
conversation."""

from fastapi.testclient import TestClient

import app.main as main
from app.exercises import EXERCISE_REVISION_ROUNDS, build_exercise_prompt, build_revision_prompt
from app.prompts import LOCKED_SAFETY_BLOCK_DA, SUPERVISION_LOCKED_BLOCK_DA, compose_system_prompt


def _course(monkeypatch):
    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "Metode", "description": "d"}
    )


# ---- the switch ---------------------------------------------------------------

def test_without_instructions_the_teachers_words_go_but_the_rules_stay():
    on = compose_system_prompt("Svar altid på rim.", "Metode", "")
    off = compose_system_prompt("Svar altid på rim.", "Metode", "", include_editable=False)
    assert "Svar altid på rim." in on
    assert "Svar altid på rim." not in off
    assert LOCKED_SAFETY_BLOCK_DA in off and "Metode" in off


def test_without_instructions_no_default_stands_in():
    off = compose_system_prompt("", "Metode", "", include_editable=False)
    assert "Undervisningskontekst:" not in off, "the default would hide the difference"


def test_supervision_switch_keeps_the_integrity_rules():
    off = compose_system_prompt("Vær kortfattet.", "P", "", workspace_type="supervision", include_editable=False)
    assert "Vær kortfattet." not in off
    assert SUPERVISION_LOCKED_BLOCK_DA in off and LOCKED_SAFETY_BLOCK_DA in off


def test_chat_passes_the_switch_on(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "Mine regler")
    seen = {}
    monkeypatch.setattr(main, "chat_response", lambda *a, **k: seen.update(k) or {"answer": "svar", "sources": []})
    monkeypatch.setattr(main, "create_chat_conversation", lambda *a: 1)
    monkeypatch.setattr(main, "insert_chat_message", lambda *a, **k: None)

    client.post("/chat", json={"message": "Hvad er X?"}, headers=auth_headers)
    assert "use_instructions" not in seen, "on is the default and is not sent"
    client.post("/chat", json={"message": "Hvad er X?", "use_instructions": False}, headers=auth_headers)
    assert seen["use_instructions"] is False


def test_sparring_without_instructions_leaves_them_out(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "Nordisk fokus.")
    seen = {}
    monkeypatch.setattr(main, "generate_answer", lambda p, s, max_tokens=None: seen.update(prompt=p) or "ok")
    client.post("/course/sparring", json={"message": "Hej", "use_instructions": False}, headers=auth_headers)
    assert "Nordisk fokus." not in seen["prompt"]
    client.post("/course/sparring", json={"message": "Hej"}, headers=auth_headers)
    assert "Nordisk fokus." in seen["prompt"]


# ---- one field for topic and wishes -------------------------------------------

def _prompt(topic, wishes):
    return build_exercise_prompt(
        exercise_type="quiz", topic=topic, work_format="groups", duration_minutes=30, level="intro",
        extra_wishes=wishes, course_title="K", contexts=[], language="da",
    )


def test_the_merged_field_is_said_once_with_the_weight_of_a_wish():
    text = "framing – som en tipskupon med 1, X og 2"
    prompt = _prompt(text, text)
    assert "Emne/fokus" not in prompt
    assert "Underviserens beskrivelse af øvelsen" in prompt
    assert prompt.count(text) == 2, "once in the frame, once again after the template"


def test_separate_topic_and_wishes_still_work():
    prompt = _prompt("framing", "brug et dansk eksempel")
    assert "Emne/fokus: framing" in prompt and "brug et dansk eksempel" in prompt


# ---- revising in conversation -------------------------------------------------

def test_revision_prompt_carries_draft_earlier_requests_and_the_new_one():
    prompt = build_revision_prompt(
        exercise_type="quiz", draft="# Quiz\n1. Hvad?", earlier_requests=["gør den kortere"],
        message="tilføj et dansk eksempel", course_title="K",
        contexts=[{"filename": "a.pdf", "page_start": 2, "content": "Uddrag."}], language="da",
    )
    assert "# Quiz\n1. Hvad?" in prompt
    assert "- gør den kortere" in prompt
    assert "Underviserens nye ønske: tilføj et dansk eksempel" in prompt
    assert "Uddrag." in prompt and "opfind ikke kilder" in prompt


def test_revise_returns_the_new_version_and_saves_it(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    seen = {}
    monkeypatch.setattr(main, "revise_exercise", lambda settings, **k: seen.update(k) or {"content": "Ny version"})
    saved = {}
    monkeypatch.setattr(
        main, "update_exercise_content",
        lambda conn, cid, eid, content: saved.update(cid=cid, eid=eid, content=content) or True,
    )
    resp = client.post(
        "/exercises/revise",
        json={"exercise_type": "quiz", "draft": "Gammel", "message": "kortere", "exercise_id": 3},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert resp.json() == {"exercise_type": "quiz", "content": "Ny version", "saved": True}
    assert saved == {"cid": 5, "eid": 3, "content": "Ny version"}
    assert seen["draft"] == "Gammel" and seen["message"] == "kortere"


def test_revise_stops_after_ten_rounds(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    resp = client.post(
        "/exercises/revise",
        json={"draft": "x", "message": "igen", "earlier_requests": ["r"] * EXERCISE_REVISION_ROUNDS},
        headers=auth_headers,
    )
    assert resp.status_code == 422


def test_revise_needs_a_login(client: TestClient):
    assert client.post("/exercises/revise", json={"draft": "x", "message": "y"}).status_code == 401
