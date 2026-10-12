"""rucai.dk/povlprebenlarsen: a named PPL supervisor with its own login.

Underneath it is an ordinary chat window; the address decides which one, and
the login takes a shared username and the window's own password.
"""

from fastapi.testclient import TestClient

import app.main as main
from app.auth import hash_password

WINDOW = {"id": 42, "name": "Preben", "is_active": True, "password_hash": hash_password("rigtig-kode")}


def _window(monkeypatch, item=WINDOW):
    seen = {}
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda conn, code: seen.setdefault("code", code) and item)
    monkeypatch.setenv("PREBEN_INSTANCE_CODE", "preben")
    monkeypatch.setenv("PREBEN_USERNAME", "ppl_user")
    return seen


def test_the_page_is_the_student_page_in_preben_mode(client: TestClient):
    resp = client.get("/povlprebenlarsen")
    assert resp.status_code == 200
    assert 'window.RUCAI_PORTAL = {"login": "/portal/povlprebenlarsen/login", "name": "Preben", "sources": "ppl"}' in resp.text
    assert 'id="portalUsername"' in resp.text


def test_the_right_username_and_password_log_in(client: TestClient, monkeypatch):
    seen = _window(monkeypatch)
    resp = client.post("/portal/povlprebenlarsen/login", json={"username": "PPL_user ", "password": "rigtig-kode"})
    assert resp.status_code == 200
    assert seen["code"] == "PREBEN", "the configured window, upper-cased like any window code"
    assert resp.json()["instance"]["id"] == 42
    assert main.STUDENT_COOKIE in resp.cookies


def test_a_wrong_password_or_username_is_refused_the_same_way(client: TestClient, monkeypatch):
    _window(monkeypatch)
    wrong_pw = client.post("/portal/povlprebenlarsen/login", json={"username": "ppl_user", "password": "forkert"})
    wrong_user = client.post("/portal/povlprebenlarsen/login", json={"username": "anden", "password": "rigtig-kode"})
    assert wrong_pw.status_code == wrong_user.status_code == 401
    assert wrong_pw.json() == wrong_user.json(), "nothing tells which half was wrong"


def test_a_deactivated_window_cannot_be_entered(client: TestClient, monkeypatch):
    _window(monkeypatch, {**WINDOW, "is_active": False})
    resp = client.post("/portal/povlprebenlarsen/login", json={"username": "ppl_user", "password": "rigtig-kode"})
    assert resp.status_code == 401
