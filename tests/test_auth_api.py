from fastapi.testclient import TestClient

from app.auth import hash_password


def test_login_success(client: TestClient):
    resp = client.post("/auth/login", json={"username": "frede", "password": "secret"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["token_type"] == "bearer"
    assert isinstance(data["token"], str)
    assert len(data["token"]) > 10


def test_login_failure(client: TestClient):
    resp = client.post("/auth/login", json={"username": "frede", "password": "wrong"})
    assert resp.status_code == 401


def test_login_accepts_hashed_auth_users_file(client: TestClient, monkeypatch, tmp_path):
    import app.main as main

    users_file = tmp_path / "auth_users.json"
    users_file.write_text(
        '[{"username": "hashed_user", "password_hash": "%s"}]' % hash_password("secret2"),
        encoding="utf-8",
    )
    current = main.load_settings()
    monkeypatch.setattr(main, "load_settings", lambda: current.__class__(**{**current.__dict__, "auth_users_file": users_file}))

    resp = client.post("/auth/login", json={"username": "hashed_user", "password": "secret2"})
    assert resp.status_code == 200
