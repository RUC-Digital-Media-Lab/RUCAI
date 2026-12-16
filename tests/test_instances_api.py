from fastapi.testclient import TestClient

import app.main as main
from app.auth import hash_password


def test_list_instances_success(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "list_bot_instances_for_owner",
        lambda _conn, owner: [
            {
                "id": 1,
                "owner_username": owner,
                "source_course_id": 2,
                "name": "Hold A",
                "instance_code": "ABC234XY",
                "is_active": True,
                "created_at": "2026-02-20T21:00:00Z",
                "published_at": "2026-02-20T21:00:00Z",
                "chunk_count": 9,
            }
        ],
    )

    resp = client.get("/instances", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["instances"]) == 1
    assert data["instances"][0]["instance_code"] == "ABC234XY"
    assert "instance_password_plain" not in data["instances"][0]


def test_publish_instance_success(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda _username: {"id": 2})
    monkeypatch.setattr(main, "get_course_prompt", lambda _conn, _cid: "Prompt")
    monkeypatch.setattr(
        main,
        "create_bot_instance",
        lambda **_kwargs: {
            "id": 7,
            "owner_username": "frede",
            "source_course_id": 2,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "is_active": True,
            "created_at": "2026-02-20T21:00:00Z",
            "published_at": "2026-02-20T21:00:00Z",
        },
    )
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda _conn, _cid, _iid, **_kw: 14)

    resp = client.post(
        "/instances",
        headers=auth_headers,
        json={"name": "Hold A", "instance_code": "ABC234XY", "instance_password": "secretpw"},
    )
    assert resp.status_code == 200
    data = resp.json()["instance"]
    assert data["id"] == 7
    assert data["chunk_count"] == 14
    assert "instance_password_plain" not in data


def test_student_login_and_chat_success(client: TestClient, monkeypatch):
    hashed = hash_password("pw1234")
    monkeypatch.setattr(
        main,
        "get_bot_instance_by_code",
        lambda _conn, _code: {
            "id": 88,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "password_hash": hashed,
            "is_active": True,
        },
    )
    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda _conn, iid: {
            "id": iid,
            "name": "Hold A",
            "instance_code": "ABC234XY",
            "effective_system_prompt_snapshot": "You are RUCAI",
            "is_active": True,
            "chunk_count": 2,
        },
    )
    monkeypatch.setattr(
        main,
        "list_bot_instance_documents",
        lambda _conn, _iid: [{"filename": "doc.pdf", "chunk_count": 4}],
    )
    monkeypatch.setattr(
        main,
        "search_instance_chunks",
        lambda _q, _settings, _k, _iid, **_kwargs: [
            {"filename": "doc.pdf", "page_start": 1, "chunk_index": 0, "content": "Test content"}
        ],
    )
    monkeypatch.setattr(main, "instance_text_labels", lambda _settings, _iid: {"doc.pdf": ""})
    monkeypatch.setattr(main, "list_student_chat_messages_for_instance", lambda _conn, _iid, limit=20, owner_key=None: [])
    monkeypatch.setattr(
        main, "insert_student_chat_message", lambda _conn, _iid, _role, _content, conversation_id=None, answer_data=None: None
    )
    # A student answer is now filed into a conversation before it is stored.
    monkeypatch.setattr(main, "get_student_conversation", lambda _conn, _iid, _cid, owner_key=None: None)
    monkeypatch.setattr(main, "create_student_conversation", lambda _conn, _iid, _title, role_id=None, owner_key=None: 1)
    # The student chat goes through generate_with_config: it pins the local
    # model rather than following the teacher's global provider choice.
    monkeypatch.setattr(main, "generate_answer", lambda _prompt, _settings: "Svar [1]")
    monkeypatch.setattr(main, "generate_with_config", lambda _p, _s, _c: "Svar [1]")
    # The student chat sends its conversation as chat messages.
    monkeypatch.setattr(main, "chat_with_config", lambda _m, _s, _c: "Svar [1]")

    login = client.post("/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"})
    assert login.status_code == 200
    token = login.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    meta = client.get("/student/instance", headers=headers)
    assert meta.status_code == 200
    assert meta.json()["instance"]["name"] == "Hold A"

    docs = client.get("/student/documents", headers=headers)
    assert docs.status_code == 200
    assert docs.json()["documents"][0]["filename"] == "doc.pdf"

    chat = client.post("/student/chat", headers=headers, json={"message": "hej", "k": 3})
    assert chat.status_code == 200
    body = chat.json()
    assert body["answer"] == "Svar [1]"
    assert body["source_count"] == 1
