"""Chat is many named conversations per course, not one running thread."""

from fastapi.testclient import TestClient

import app.main as main


def _course(monkeypatch):
    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "K", "description": ""}
    )


def test_conversation_endpoints_require_auth(client: TestClient):
    assert client.get("/chat/conversations").status_code == 401
    assert client.get("/chat/conversations/1").status_code == 401
    assert client.put("/chat/conversations/1/title", json={"title": "x"}).status_code == 401
    assert client.delete("/chat/conversations/1").status_code == 401


def test_reading_another_courses_conversation_is_404(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_chat_conversation", lambda conn, cid, conv: None)
    assert client.get("/chat/conversations/9", headers=auth_headers).status_code == 404


def test_rename_scopes_to_the_active_course(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    seen = {}

    def fake_rename(conn, course_id, conversation_id, title):
        seen.update(course_id=course_id, conversation_id=conversation_id, title=title)
        return True

    monkeypatch.setattr(main, "rename_chat_conversation", fake_rename)
    resp = client.put(
        "/chat/conversations/9/title", json={"title": "Uge 44"}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert seen == {"course_id": 5, "conversation_id": 9, "title": "Uge 44"}


def test_delete_missing_conversation_is_404(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "delete_chat_conversation", lambda conn, cid, conv: False)
    assert client.delete("/chat/conversations/9", headers=auth_headers).status_code == 404


def test_chat_files_the_exchange_into_a_conversation(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "get_chat_conversation", lambda conn, cid, conv: None)
    monkeypatch.setattr(main, "create_chat_conversation", lambda conn, cid, title: 12)
    monkeypatch.setattr(
        main, "chat_response", lambda *a, **k: {"answer": "svar", "sources": []}
    )
    saved = []
    monkeypatch.setattr(
        main,
        "insert_chat_message",
        lambda conn, cid, role, content, conversation_id=None: saved.append((role, conversation_id)),
    )

    resp = client.post("/chat", json={"message": "Hvad er X?"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["conversation_id"] == 12
    assert saved == [("user", 12), ("assistant", 12)]


def test_chat_answer_survives_a_failed_save(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "chat_response", lambda *a, **k: {"answer": "svar", "sources": []})

    def boom(*a, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(main, "get_chat_conversation", boom)
    resp = client.post("/chat", json={"message": "Hej"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["answer"] == "svar"
    assert resp.json()["conversation_id"] is None


def test_only_recent_turns_reach_the_prompt():
    """A conversation runs until the teacher starts a new one, so its length is
    unbounded; an overflowing prompt makes Ollama answer with an empty string."""
    from app.chat import MAX_HISTORY_MESSAGES, _format_history

    history = [{"role": "user", "content": f"besked {i}"} for i in range(60)]
    text = _format_history(history)
    assert text.count("\n") + 1 == MAX_HISTORY_MESSAGES
    assert "besked 59" in text, "the newest turn must survive"
    assert "besked 0" not in text, "the oldest must not"


def test_history_formatting_still_handles_a_short_conversation():
    from app.chat import _format_history

    assert _format_history([]) == "Ingen tidligere beskeder."
    assert "USER: hej" in _format_history([{"role": "user", "content": "hej"}])
