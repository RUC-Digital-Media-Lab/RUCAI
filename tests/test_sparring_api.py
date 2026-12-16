"""Sparring on course information alone: no documents, no retrieval."""

from fastapi.testclient import TestClient

import app.main as main


def _fake_course(monkeypatch):
    monkeypatch.setattr(
        main,
        "_active_course_for_request",
        lambda username: {"id": 5, "title": "Politisk kommunikation", "description": "Hybride mediesystemer."},
    )


def test_sparring_requires_auth(client: TestClient):
    assert client.post("/course/sparring", json={"message": "Hej"}).status_code == 401


def test_sparring_answers_from_course_info_alone(client: TestClient, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "Nordisk fokus.")
    seen = {}

    def fake_generate(prompt, settings, max_tokens=None):
        seen["prompt"] = prompt
        seen["max_tokens"] = max_tokens
        return "Overvej forholdet mellem platforme og redaktionelle medier."

    monkeypatch.setattr(main, "generate_answer", fake_generate)
    resp = client.post(
        "/course/sparring",
        json={"message": "Hvad bør jeg være opmærksom på?", "ui_language": "da"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("Overvej")
    # Grounded in the course information, with no retrieval anywhere.
    assert "Politisk kommunikation" in seen["prompt"]
    assert "Hybride mediesystemer." in seen["prompt"]
    assert "Nordisk fokus." in seen["prompt"]
    # No token cap: reasoning models spend it on thinking and return a
    # truncated answer. Length is asked for in the prompt instead.
    assert seen["max_tokens"] is None
    assert "150 ord" in seen["prompt"]


def test_sparring_history_is_included(client: TestClient, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    seen = {}
    monkeypatch.setattr(main, "generate_answer", lambda p, s, max_tokens=None: seen.update(prompt=p) or "ok")
    resp = client.post(
        "/course/sparring",
        json={
            "message": "Og hvad så med metode?",
            "history": [
                {"role": "user", "content": "Hvilke temaer mangler?"},
                {"role": "assistant", "content": "Overvej algoritmisk kuratering."},
            ],
        },
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert "Hvilke temaer mangler?" in seen["prompt"]
    assert "algoritmisk kuratering" in seen["prompt"]


def test_sparring_survives_missing_course_knowledge(client: TestClient, auth_headers, monkeypatch):
    """A db hiccup on the optional notes must not block the conversation."""
    _fake_course(monkeypatch)

    def boom(conn, cid):
        raise RuntimeError("db down")

    monkeypatch.setattr(main, "get_course_prompt", boom)
    monkeypatch.setattr(main, "generate_answer", lambda p, s, max_tokens=None: "ok")
    resp = client.post("/course/sparring", json={"message": "Hej"}, headers=auth_headers)
    assert resp.status_code == 200


def test_sparring_rejects_oversized_history(client: TestClient, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    from app.prompts import SPARRING_HISTORY_MESSAGES

    history = [{"role": "user", "content": "x"}] * (SPARRING_HISTORY_MESSAGES + 1)
    resp = client.post(
        "/course/sparring", json={"message": "Hej", "history": history}, headers=auth_headers
    )
    assert resp.status_code == 422


def test_sparring_saves_the_exchange_and_returns_its_conversation(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "generate_answer", lambda p, s: "Overvej afgrænsningen.")
    monkeypatch.setattr(main, "create_sparring_conversation", lambda conn, cid, title, owner_username: 77)
    saved = {}
    monkeypatch.setattr(
        main, "add_sparring_messages", lambda conn, cid, turns: saved.update(cid=cid, turns=turns)
    )

    resp = client.post("/course/sparring", json={"message": "Hvad mangler?"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["conversation_id"] == 77
    assert saved["turns"] == [("user", "Hvad mangler?"), ("assistant", "Overvej afgrænsningen.")]


def test_sparring_answer_survives_a_failed_save(client, auth_headers, monkeypatch):
    """Losing the transcript is bad; losing the answer the teacher waited for
    is worse."""
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "generate_answer", lambda p, s: "Et svar")

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(main, "create_sparring_conversation", boom)
    resp = client.post("/course/sparring", json={"message": "Hej"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Et svar"
    assert resp.json()["conversation_id"] is None


def test_writing_into_another_courses_conversation_starts_a_new_one(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "generate_answer", lambda p, s: "svar")
    monkeypatch.setattr(main, "get_sparring_conversation", lambda conn, cid, conv, owner_username: None)
    monkeypatch.setattr(main, "create_sparring_conversation", lambda conn, cid, title, owner_username: 99)
    monkeypatch.setattr(main, "add_sparring_messages", lambda *a, **k: None)

    resp = client.post(
        "/course/sparring", json={"message": "Hej", "conversation_id": 5}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert resp.json()["conversation_id"] == 99


def test_reading_a_conversation_from_another_course_is_404(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "get_sparring_conversation", lambda conn, cid, conv, owner_username: None)
    assert client.get("/course/sparring/conversations/5", headers=auth_headers).status_code == 404


def test_conversation_endpoints_require_auth(client):
    assert client.get("/course/sparring/conversations").status_code == 401
    assert client.get("/course/sparring/conversations/1").status_code == 401
    assert client.delete("/course/sparring/conversations/1").status_code == 401


def test_rename_conversation(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    saved = {}

    def fake_rename(conn, course_id, conversation_id, title, *, owner_username):
        saved.update(course_id=course_id, conversation_id=conversation_id, title=title, owner=owner_username)
        return True

    monkeypatch.setattr(main, "rename_sparring_conversation", fake_rename)
    resp = client.put(
        "/course/sparring/conversations/7/title", json={"title": "Opbygning uge 1-3"}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert saved == {"course_id": 5, "conversation_id": 7, "title": "Opbygning uge 1-3", "owner": "frede"}


def test_rename_rejects_an_empty_title(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    resp = client.put(
        "/course/sparring/conversations/7/title", json={"title": ""}, headers=auth_headers
    )
    assert resp.status_code == 422


def test_renaming_another_courses_conversation_is_404(client, auth_headers, monkeypatch):
    _fake_course(monkeypatch)
    monkeypatch.setattr(main, "rename_sparring_conversation", lambda *a, **k: False)
    resp = client.put(
        "/course/sparring/conversations/7/title", json={"title": "x"}, headers=auth_headers
    )
    assert resp.status_code == 404


def test_rename_requires_auth(client):
    assert client.put("/course/sparring/conversations/1/title", json={"title": "x"}).status_code == 401
