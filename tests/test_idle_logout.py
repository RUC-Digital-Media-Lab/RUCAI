"""A session dies of inactivity, and cannot be kept alive for ever.

Until now a login lasted twelve hours whatever you did, so RUCAI on a shared
or unattended machine stayed open all day. Two clocks now run: an idle one
that every request pushes forward, and a hard one that it cannot pass.

The server decides. The browser has its own timer for the sake of the
message, but a client that never fires it still gets 401 on its next request.
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

import app.auth as auth
from app.config import Settings


def _settings(idle=1800, hard=43200, tmp_path=None):
    from pathlib import Path

    return Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="frede",
        auth_password="secret", auth_users_file=Path("/tmp/nope.json"),
        auth_ttl_seconds=hard, auth_idle_seconds=idle,
    )


def _creds(token):
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


@pytest.fixture(autouse=True)
def clean_sessions():
    with auth._session_lock:
        auth._sessions.clear()
        auth._student_sessions.clear()
        auth._session_deadline.clear()
        auth._preview_tokens.clear()
        auth._login_failures.clear()
    yield


def _login(monkeypatch, settings):
    monkeypatch.setattr(auth, "load_settings", lambda: settings)
    return auth.create_session("frede", "secret", settings)


def test_a_fresh_session_is_accepted(monkeypatch):
    settings = _settings()
    token = _login(monkeypatch, settings)
    assert auth.require_auth(credentials=_creds(token)) == "frede"


def test_the_session_expires_after_the_idle_time(monkeypatch):
    """Thirty minutes with no request and the session is gone."""
    settings = _settings(idle=1800)
    token = _login(monkeypatch, settings)
    with auth._session_lock:
        expires, username = auth._sessions[token]
        auth._sessions[token] = (datetime.now(timezone.utc) - timedelta(seconds=1), username)
    with pytest.raises(HTTPException) as exc:
        auth.require_auth(credentials=_creds(token))
    assert exc.value.status_code == 401
    assert token not in auth._sessions


def test_activity_pushes_the_idle_deadline_forward(monkeypatch):
    """The point of an idle timeout: working keeps you signed in."""
    settings = _settings(idle=1800)
    token = _login(monkeypatch, settings)
    with auth._session_lock:
        near = datetime.now(timezone.utc) + timedelta(seconds=30)
        auth._sessions[token] = (near, "frede")
    auth.require_auth(credentials=_creds(token))
    with auth._session_lock:
        renewed, _ = auth._sessions[token]
    assert renewed > near + timedelta(seconds=1000), "the request did not renew the session"


def test_the_hard_deadline_cannot_be_pushed(monkeypatch):
    """Otherwise a tab polling every minute would stay signed in for ever."""
    settings = _settings(idle=1800, hard=43200)
    token = _login(monkeypatch, settings)
    with auth._session_lock:
        auth._session_deadline[token] = datetime.now(timezone.utc) + timedelta(seconds=60)
    auth.require_auth(credentials=_creds(token))
    with auth._session_lock:
        renewed, _ = auth._sessions[token]
        hard = auth._session_deadline[token]
    assert renewed == hard, "renewal must stop at the hard deadline"


def test_a_session_past_its_hard_deadline_is_refused(monkeypatch):
    settings = _settings()
    token = _login(monkeypatch, settings)
    with auth._session_lock:
        auth._session_deadline[token] = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(HTTPException) as exc:
        auth.require_auth(credentials=_creds(token))
    assert exc.value.status_code == 401
    assert token not in auth._sessions
    assert token not in auth._session_deadline


def test_students_get_the_same_two_clocks(monkeypatch):
    settings = _settings(idle=1800)
    monkeypatch.setattr(auth, "load_settings", lambda: settings)
    token = auth.create_student_session(7, settings)
    assert auth.require_student_auth(credentials=_creds(token)) == 7
    with auth._session_lock:
        auth._student_sessions[token] = (datetime.now(timezone.utc) - timedelta(seconds=1), 7)
    with pytest.raises(HTTPException):
        auth.require_student_auth(credentials=_creds(token))
    assert token not in auth._student_sessions


def test_a_preview_session_is_forgotten_with_its_token(monkeypatch):
    """A teacher's preview must not leave its preview flag behind, or a later
    token could inherit it."""
    settings = _settings()
    monkeypatch.setattr(auth, "load_settings", lambda: settings)
    token = auth.create_student_session(7, settings, preview=True)
    assert auth.is_preview_token(token)
    with auth._session_lock:
        auth._session_deadline[token] = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(HTTPException):
        auth.require_student_auth(credentials=_creds(token))
    assert not auth.is_preview_token(token)


def test_the_idle_time_is_configurable(monkeypatch):
    """Thirty minutes is a default, not a law; a class may want longer."""
    settings = _settings(idle=60)
    token = _login(monkeypatch, settings)
    with auth._session_lock:
        expires, _ = auth._sessions[token]
    assert expires <= datetime.now(timezone.utc) + timedelta(seconds=61)
