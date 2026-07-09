from fastapi.testclient import TestClient

import app.main as main


def _course(locked: bool) -> dict:
    return {
        "id": 7,
        "owner_username": "frede",
        "title": "Kursus",
        "description": "desc",
        "is_active": True,
        "is_locked": locked,
        "created_at": "2026-07-01T00:00:00+00:00",
    }


def test_lock_requires_auth(client: TestClient):
    resp = client.put("/course/lock", json={"locked": True})
    assert resp.status_code == 401


def test_lock_active_course(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(False))
    monkeypatch.setattr(
        main,
        "set_course_locked",
        lambda conn, username, course_id, locked: _course(locked),
    )

    resp = client.put("/course/lock", json={"locked": True}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["course"]["is_locked"] is True

    resp = client.put("/course/lock", json={"locked": False}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["course"]["is_locked"] is False


def test_upload_rejected_when_locked(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))

    resp = client.post(
        "/upload/document",
        files={"file": ("doc.pdf", b"%PDF-1.4 test", "application/pdf")},
        headers=auth_headers,
    )
    assert resp.status_code == 409
    assert "locked" in resp.json()["detail"].lower()


def test_prompt_update_rejected_when_locked(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))

    resp = client.put(
        "/course/prompt",
        json={"editable_instructions": "Ny instruktion"},
        headers=auth_headers,
    )
    assert resp.status_code == 409


def test_document_delete_rejected_when_locked(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))

    resp = client.delete("/documents/12", headers=auth_headers)
    assert resp.status_code == 409


def test_reingest_rejected_when_locked(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))

    resp = client.post("/documents/12/reingest", json={"scan_mode": "digital"}, headers=auth_headers)
    assert resp.status_code == 409


def test_chat_allowed_when_locked(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(
        main,
        "chat_response",
        lambda query, settings, top_k, course_id, editable_instructions=None, language="da": {
            "query": query,
            "k": top_k,
            "answer": "Svar [1]",
            "contexts": [],
            "citations": [],
            "prompt": "p",
        },
    )

    resp = client.post("/chat", json={"message": "Forklar", "k": 2}, headers=auth_headers)
    assert resp.status_code == 200


def test_instance_preview_session(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_bot_instance_for_owner",
        lambda conn, instance_id, username: {
            "id": instance_id,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "is_active": True,
        },
    )

    resp = client.post("/instances/5/preview", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["token"]
    assert body["instance"]["instance_code"] == "ABC234XY"

    # The issued token must work against student endpoints.
    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {
            "id": instance_id,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "chunk_count": 3,
            "source_course_id": 7,
            "is_active": True,
        },
    )
    student_resp = client.get(
        "/student/instance",
        headers={"Authorization": f"Bearer {body['token']}"},
    )
    assert student_resp.status_code == 200
    assert student_resp.json()["instance"]["id"] == 5


def test_instance_preview_requires_ownership(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_bot_instance_for_owner", lambda conn, instance_id, username: None)

    resp = client.post("/instances/5/preview", headers=auth_headers)
    assert resp.status_code == 404


def test_instance_preview_rejects_inactive(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_bot_instance_for_owner",
        lambda conn, instance_id, username: {
            "id": instance_id,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "is_active": False,
        },
    )

    resp = client.post("/instances/5/preview", headers=auth_headers)
    assert resp.status_code == 409
