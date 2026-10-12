import json

from fastapi.testclient import TestClient

import app.main as main
from app.auth import (
    MIN_PASSWORD_LENGTH,
    PasswordError,
    change_password,
    create_session,
    hash_plaintext_passwords,
    verify_password,
)
from app.config import Settings


def _settings(tmp_path, users) -> Settings:
    users_file = tmp_path / "auth_users.json"
    users_file.write_text(json.dumps(users), encoding="utf-8")
    return Settings(
        data_root=tmp_path,
        upload_root=tmp_path,
        db_host="localhost",
        db_port=5432,
        db_name="t",
        db_user="t",
        db_password="t",
        ollama_base_url="http://localhost:11434",
        embed_model="bge-m3",
        chat_model="gemma4:12b",
        auth_username="fallback",
        auth_password="fallback",
        auth_users_file=users_file,
        auth_ttl_seconds=3600,
    )


def _load(settings):
    return json.loads(settings.auth_users_file.read_text(encoding="utf-8"))


def test_change_password_replaces_plaintext_with_a_hash(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Gammelkode"}])
    change_password("ida", "Gammelkode", "Et-nyt-kodeord", s)

    user = _load(s)[0]
    assert "password" not in user, "plaintext must not survive next to the hash"
    assert verify_password("Et-nyt-kodeord", user["password_hash"])
    assert not verify_password("Gammelkode", user["password_hash"])


def test_change_password_rejects_wrong_current(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Gammelkode"}])
    try:
        change_password("ida", "forkert", "Et-nyt-kodeord", s)
        raise AssertionError("should have raised")
    except PasswordError as exc:
        assert "forkert" in str(exc).lower()
    # Unchanged on failure.
    assert _load(s)[0]["password"] == "Gammelkode"


def test_change_password_enforces_minimum_length(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Gammelkode"}])
    try:
        change_password("ida", "Gammelkode", "kort", s)
        raise AssertionError("should have raised")
    except PasswordError as exc:
        assert str(MIN_PASSWORD_LENGTH) in str(exc)


def test_change_password_rejects_reusing_the_same_one(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Gammelkode"}])
    try:
        change_password("ida", "Gammelkode", "Gammelkode", s)
        raise AssertionError("should have raised")
    except PasswordError as exc:
        assert "forskellig" in str(exc).lower()


def test_login_still_works_after_change(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Gammelkode"}])
    change_password("ida", "Gammelkode", "Et-nyt-kodeord", s)

    assert create_session("ida", "Et-nyt-kodeord", s) is not None
    assert create_session("ida", "Gammelkode", s) is None


def test_migration_hashes_everyone_and_keeps_logins_working(tmp_path):
    s = _settings(
        tmp_path,
        [
            {"username": "ida", "password": "Kode-et1", "full_name": "Ida K"},
            {"username": "anja", "password": "Kode-to1", "email": "a@ruc.dk"},
        ],
    )
    migrated = hash_plaintext_passwords(s)
    assert migrated == 2

    users = _load(s)
    assert all("password" not in u for u in users)
    assert all(u["password_hash"].startswith("pbkdf2_sha256$") for u in users)
    # Other fields survive the rewrite.
    assert users[0]["full_name"] == "Ida K"
    assert users[1]["email"] == "a@ruc.dk"
    # And people log in exactly as before.
    assert create_session("ida", "Kode-et1", s) is not None
    assert create_session("anja", "Kode-to1", s) is not None


def test_migration_is_idempotent(tmp_path):
    s = _settings(tmp_path, [{"username": "ida", "password": "Kode-et1"}])
    assert hash_plaintext_passwords(s) == 1
    assert hash_plaintext_passwords(s) == 0


def test_password_endpoint_requires_auth(client: TestClient):
    resp = client.post("/auth/password", json={"current_password": "a", "new_password": "b"})
    assert resp.status_code == 401


def test_password_endpoint_maps_errors_to_400(client: TestClient, auth_headers, monkeypatch):
    def boom(username, current, new, settings):
        raise PasswordError("Den nuværende adgangskode er forkert.")

    monkeypatch.setattr(main, "change_password", boom)
    resp = client.post(
        "/auth/password",
        json={"current_password": "x", "new_password": "Et-nyt-kodeord"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "forkert" in resp.json()["detail"].lower()


def test_profile_reports_state(client: TestClient, auth_headers):
    resp = client.get("/settings/profile", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["username"] == "frede"
    assert body["min_password_length"] == MIN_PASSWORD_LENGTH
