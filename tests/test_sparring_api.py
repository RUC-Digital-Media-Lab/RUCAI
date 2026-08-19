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
    history = [{"role": "user", "content": "x"}] * 17
    resp = client.post(
        "/course/sparring", json={"message": "Hej", "history": history}, headers=auth_headers
    )
    assert resp.status_code == 422
