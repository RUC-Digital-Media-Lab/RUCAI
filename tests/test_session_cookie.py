"""The session lives in a cookie JavaScript cannot read.

It used to sit in localStorage, where any script that reached the page could
read it and walk off with the session. An httpOnly cookie closes that, and
SameSite=Lax means the browser will not send it on a cross-site POST, which
is what would otherwise open the door to CSRF.

Signing out now ends the session on the server too. Before, it cleared the
browser's copy and left the session alive for another twelve hours.
"""

from fastapi.testclient import TestClient

import app.auth as auth
import app.main as main
from app.auth import SESSION_COOKIE, STUDENT_COOKIE, hash_password


def _login(client, monkeypatch):
    """Sign in without a real password, but with a real session behind it."""
    from datetime import datetime, timedelta, timezone

    def fake_create(username, password, settings, client_ip=None):
        token = "tok-123"
        now = datetime.now(timezone.utc)
        with auth._session_lock:
            auth._session_deadline[token] = now + timedelta(hours=12)
            auth._sessions[token] = (now + timedelta(minutes=30), username)
        return token

    monkeypatch.setattr(main, "create_session", fake_create)
    return client.post("/auth/login", json={"username": "frede", "password": "Hemmelig1"})


def test_login_sets_an_httponly_cookie(client: TestClient, monkeypatch):
    resp = _login(client, monkeypatch)
    assert resp.status_code == 200
    raw = resp.headers.get("set-cookie", "")
    assert SESSION_COOKIE in raw
    assert "HttpOnly" in raw, "a script must not be able to read the session"
    assert "samesite=lax" in raw.lower(), "guards against cross-site posts"


def test_the_cookie_alone_authenticates(client: TestClient, monkeypatch):
    """The browser sends no Authorization header any more."""
    _login(client, monkeypatch)
    monkeypatch.setattr(main, "summarise_user_content", lambda conn, username: {"courses": 0})
    client.headers.pop("Authorization", None)
    resp = client.get("/me/data")
    assert resp.status_code == 200


def test_a_bearer_token_still_works_for_scripts(client: TestClient, auth_headers, monkeypatch):
    """Tests, curl and the deploy checks use the header; it must keep working."""
    monkeypatch.setattr(main, "summarise_user_content", lambda conn, username: {"courses": 0})
    client.cookies.clear()
    assert client.get("/me/data", headers=auth_headers).status_code == 200


def test_no_cookie_and_no_header_is_refused(client: TestClient):
    client.cookies.clear()
    assert client.get("/me/data").status_code == 401


def test_logout_ends_the_session_on_the_server(client: TestClient, auth_headers):
    """The token must be dead afterwards, not merely forgotten by the browser."""
    token = auth_headers["Authorization"].split(" ", 1)[1]
    assert token in auth._sessions
    resp = client.post("/auth/logout", headers=auth_headers)
    assert resp.status_code == 200
    assert token not in auth._sessions
    # and the same token is refused from then on
    assert client.get("/me/data", headers=auth_headers).status_code == 401


def test_logout_clears_the_cookie(client: TestClient, monkeypatch):
    _login(client, monkeypatch)
    resp = client.post("/auth/logout")
    raw = resp.headers.get("set-cookie", "")
    assert SESSION_COOKIE in raw
    assert 'Max-Age=0' in raw or 'expires=Thu, 01 Jan 1970' in raw.lower()


def test_the_cookie_is_secure_over_https_and_not_over_plain_http(client: TestClient, monkeypatch):
    """A Secure cookie would never be sent on http://localhost, so the flag
    follows the scheme the request arrived on."""
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    resp = _login(client, monkeypatch)
    assert "Secure" not in resp.headers.get("set-cookie", ""), "test client speaks http"

    monkeypatch.setenv("COOKIE_SECURE", "on")
    resp = _login(client, monkeypatch)
    assert "Secure" in resp.headers.get("set-cookie", "")


def test_students_get_their_own_cookie(client: TestClient, monkeypatch):
    hashed = hash_password("pw1234")
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: {
        "id": 88, "name": "Hold A", "instance_code": "ABC234XY",
        "password_hash": hashed, "is_active": True,
    })
    resp = client.post("/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"})
    assert resp.status_code == 200
    raw = resp.headers.get("set-cookie", "")
    assert STUDENT_COOKIE in raw and "HttpOnly" in raw
    # and it is a different cookie from the teacher's, so both can be open
    assert SESSION_COOKIE not in raw


def test_a_student_logout_ends_that_session(client: TestClient, monkeypatch):
    hashed = hash_password("pw1234")
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: {
        "id": 88, "name": "Hold A", "instance_code": "ABC234XY",
        "password_hash": hashed, "is_active": True,
    })
    token = client.post(
        "/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"}
    ).json()["token"]
    assert token in auth._student_sessions
    client.post("/student/logout")
    assert token not in auth._student_sessions


# ---- the API map is not published -------------------------------------------

def test_the_api_documentation_is_closed_by_default(client: TestClient):
    """It lists every endpoint and its schema, including the one that deletes
    an account's material, and crawlers were already fetching it."""
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


def test_it_can_be_reopened_for_local_work(monkeypatch):
    """Closed in production, but a developer should not have to edit code to
    read their own API."""
    monkeypatch.setenv("API_DOCS", "on")
    assert main._docs_urls()["docs_url"] == "/docs"
    monkeypatch.setenv("API_DOCS", "off")
    assert main._docs_urls()["docs_url"] is None
    monkeypatch.delenv("API_DOCS", raising=False)
    assert main._docs_urls()["openapi_url"] is None
