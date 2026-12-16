"""A teacher can look up a chat window's password again. It is kept
encrypted beside the hash a login is checked against, and shown only to the
teacher who published the window."""

from fastapi.testclient import TestClient

import app.main as main
from app.auth import verify_password
from app.secrets_store import decrypt_secret, encrypt_secret


def test_publishing_keeps_the_password_encrypted(client: TestClient, auth_headers, monkeypatch):
    seen: dict[str, object] = {}
    monkeypatch.setattr(main, "_active_course_or_404", lambda _username: {"id": 2})
    monkeypatch.setattr(main, "get_course_prompt", lambda _conn, _cid: "Prompt")

    def fake_create(**kwargs):
        seen.update(kwargs)
        return {"id": 7, "owner_username": "frede", "source_course_id": 2, "name": "Hold A",
                "instance_code": "ABC234XY", "is_active": True}

    monkeypatch.setattr(main, "create_bot_instance", fake_create)
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda _conn, _cid, _iid, **_kw: 1)
    resp = client.post("/instances", headers=auth_headers,
                       json={"name": "Hold A", "instance_code": "ABC234XY", "instance_password": "Kyst-sti-1587"})
    assert resp.status_code == 200
    assert "password" not in resp.json()["instance"]
    assert seen["password_encrypted"] != "Kyst-sti-1587"
    assert decrypt_secret(str(seen["password_encrypted"])) == "Kyst-sti-1587"


def test_the_owner_sees_the_password(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_bot_instance_password", lambda _conn, _iid, _owner: (True, encrypt_secret("Havn-vig-2024")))
    data = client.get("/instances/7/password", headers=auth_headers).json()
    assert data == {"saved": True, "password": "Havn-vig-2024"}


def test_an_older_window_says_its_password_is_not_saved(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_bot_instance_password", lambda _conn, _iid, _owner: (True, None))
    assert client.get("/instances/7/password", headers=auth_headers).json() == {"saved": False, "password": None}


def test_someone_elses_window_is_not_found(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_bot_instance_password", lambda _conn, _iid, _owner: (False, None))
    assert client.get("/instances/7/password", headers=auth_headers).status_code == 404


def test_the_password_needs_a_login(client: TestClient):
    assert client.get("/instances/7/password").status_code == 401


def test_a_new_password_replaces_hash_and_copy(client: TestClient, auth_headers, monkeypatch):
    stored: dict[str, str] = {}

    def fake_set(_conn, _iid, _owner, password_hash, password_encrypted):
        stored.update(hash=password_hash, enc=password_encrypted)
        return True

    monkeypatch.setattr(main, "set_bot_instance_password", fake_set)
    resp = client.put("/instances/7/password", headers=auth_headers, json={"password": " Lyng-bro-4410 "})
    assert resp.status_code == 200
    assert verify_password("Lyng-bro-4410", stored["hash"])
    assert decrypt_secret(stored["enc"]) == "Lyng-bro-4410"


def test_a_too_short_password_is_refused(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "set_bot_instance_password", lambda *a: True)
    assert client.put("/instances/7/password", headers=auth_headers, json={"password": "abc"}).status_code == 422
    assert client.put("/instances/7/password", headers=auth_headers, json={"password": "  ab  "}).status_code == 400
