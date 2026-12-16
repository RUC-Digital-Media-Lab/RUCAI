from __future__ import annotations

from datetime import datetime, timedelta, timezone
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings, load_settings


_bearer = HTTPBearer(auto_error=False)

# Sessions travel in httpOnly cookies, which JavaScript cannot read, so a
# script that gets onto the page cannot walk off with someone's session. The
# bearer header still works for scripts and tests.
SESSION_COOKIE = "rucai_session"
STUDENT_COOKIE = "rucai_student"


def token_from_request(
    request: Optional[Request],
    credentials: Optional[HTTPAuthorizationCredentials],
    cookie_name: str,
) -> str:
    """The session token: the cookie first, then an Authorization header."""
    if request is not None:
        cookie = request.cookies.get(cookie_name)
        if cookie:
            return cookie
    if credentials is not None and credentials.scheme.lower() == "bearer":
        return credentials.credentials or ""
    return ""


def end_session(token: str) -> None:
    """Drop a session on logout, so the token is dead and not merely forgotten."""
    if not token:
        return
    with _session_lock:
        _sessions.pop(token, None)
        _student_sessions.pop(token, None)
        _session_deadline.pop(token, None)
        _preview_tokens.discard(token)
_session_lock = Lock()
_sessions: dict[str, tuple[datetime, str]] = {}
_student_sessions: dict[str, tuple[datetime, int]] = {}
# Sessions a teacher opened to preview their own window. They behave like a
# student's in every way but one: opening hours do not apply, because the
# teacher preparing on a Sunday evening is exactly who must be able to test a
# window that only opens on Monday morning.
_preview_tokens: set[str] = set()
_login_failures: dict[str, list[datetime]] = {}
# The moment a session must end no matter how busy it has been. The tuples in
# _sessions carry the *idle* deadline, which every request pushes forward;
# this dict is the ceiling that pushing cannot pass. Kept separate so the
# session tuples keep their shape.
_session_deadline: dict[str, datetime] = {}


def _renew(store: dict, token: str, value, settings: Settings, now: datetime) -> bool:
    """Slide a session's idle deadline forward, unless its hard one has passed.

    Returns False when the session is over; the caller has already checked
    that it exists and has not idled out.
    """
    hard = _session_deadline.get(token)
    if hard is not None and hard <= now:
        store.pop(token, None)
        _session_deadline.pop(token, None)
        _preview_tokens.discard(token)
        return False
    idle_until = now + timedelta(seconds=settings.auth_idle_seconds)
    store[token] = (min(idle_until, hard) if hard else idle_until, value)
    return True

_LOGIN_FAILURE_WINDOW_SECONDS = int(os.getenv("LOGIN_FAILURE_WINDOW_SECONDS", "300"))
_LOGIN_FAILURE_LIMIT = int(os.getenv("LOGIN_FAILURE_LIMIT", "8"))
# Counting only per account lets an attacker try one password against every
# username without ever meeting a limit. These cap what one address may do.
# The teacher ceiling is low -- there are a handful of accounts. The student
# one is high on purpose: a whole class logs in from one room, behind one
# address, in the same minute.
_LOGIN_IP_LIMIT = int(os.getenv("LOGIN_IP_FAILURE_LIMIT", "20"))
_LOGIN_IP_LIMIT_STUDENT = int(os.getenv("LOGIN_IP_FAILURE_LIMIT_STUDENT", "60"))


def limit_for_key(key: str) -> int:
    if key.startswith("ip-student:"):
        return _LOGIN_IP_LIMIT_STUDENT
    if key.startswith("ip:"):
        return _LOGIN_IP_LIMIT
    return _LOGIN_FAILURE_LIMIT


def login_keys(kind: str, identity: str, client_ip: Optional[str]) -> list[str]:
    """The buckets one login attempt counts against.

    Both the account and the address, so neither a targeted attack on one
    teacher nor a spray across many usernames goes unnoticed.
    """
    keys = [f"{kind}:{identity}"]
    if client_ip:
        keys.append(f"ip-student:{client_ip}" if kind == "student" else f"ip:{client_ip}")
    return keys


def any_login_rate_limited(keys: list[str]) -> bool:
    return any(is_login_rate_limited(k) for k in keys)


def record_login_failures(keys: list[str]) -> None:
    for key in keys:
        record_login_failure(key)


def clear_login_failures_for(keys: list[str]) -> None:
    for key in keys:
        clear_login_failures(key)


def create_session(
    username: str, password: str, settings: Settings, client_ip: Optional[str] = None
) -> Optional[str]:
    keys = login_keys("teacher", username, client_ip)
    if any_login_rate_limited(keys):
        return None

    if not _is_valid_credential(username=username, password=password, settings=settings):
        record_login_failures(keys)
        return None

    clear_login_failures_for(keys)
    token = token_urlsafe(32)
    now = datetime.now(timezone.utc)
    with _session_lock:
        _session_deadline[token] = now + timedelta(seconds=settings.auth_ttl_seconds)
        _sessions[token] = (
            min(now + timedelta(seconds=settings.auth_idle_seconds), _session_deadline[token]),
            username,
        )
    return token


def _is_valid_credential(username: str, password: str, settings: Settings) -> bool:
    users_file = settings.auth_users_file
    if users_file.exists():
        try:
            raw = json.loads(users_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    if item.get("username") != username:
                        continue
                    stored_hash = item.get("password_hash")
                    if isinstance(stored_hash, str) and verify_password(password, stored_hash):
                        return True
                    stored_plain = item.get("password")
                    if isinstance(stored_plain, str) and hmac.compare_digest(stored_plain, password):
                        return True
                return False
        except Exception:
            return False

    return (
        settings.auth_password.strip() not in {"", "change-me", "__SET_STRONG_PASSWORD__"}
        and username == settings.auth_username
        and password == settings.auth_password
    )


def verify_credentials(username: str, password: str, settings: Settings) -> bool:
    """A RUCAI user's own username and password, checked without opening a
    teacher session -- for pages with a login of their own, like the
    interview test."""
    return _is_valid_credential(username=username, password=password, settings=settings)


def is_login_rate_limited(key: str) -> bool:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=_LOGIN_FAILURE_WINDOW_SECONDS)
    with _session_lock:
        failures = [ts for ts in _login_failures.get(key, []) if ts > cutoff]
        _login_failures[key] = failures
        return len(failures) >= limit_for_key(key)


def record_login_failure(key: str) -> None:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=_LOGIN_FAILURE_WINDOW_SECONDS)
    with _session_lock:
        failures = [ts for ts in _login_failures.get(key, []) if ts > cutoff]
        failures.append(now)
        _login_failures[key] = failures


def clear_login_failures(key: str) -> None:
    with _session_lock:
        _login_failures.pop(key, None)


def require_auth(
    request: Request = None,
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> str:
    token = token_from_request(request, credentials, SESSION_COOKIE)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header.",
        )
    now = datetime.now(timezone.utc)
    with _session_lock:
        session = _sessions.get(token)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired or invalid.",
            )
        expires, username = session
        if expires <= now:
            _sessions.pop(token, None)
            _session_deadline.pop(token, None)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired or invalid.",
            )
        # Every request is a sign of life, so the idle clock starts over.
        if not _renew(_sessions, token, username, load_settings(), now):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired or invalid.",
            )

    return username


def student_key_for_token(token: str) -> Optional[str]:
    """An accounting key for a student session. Never raises.

    Keyed by the session rather than the chat window, so the bar reports what
    this student used and not what their whole class did.
    """
    if not token:
        return None
    with _session_lock:
        session = _student_sessions.get(token)
    if not session:
        return None
    expires, instance_id = session
    if expires <= datetime.now(timezone.utc):
        return None
    return f"student:{instance_id}:{token[:12]}"


def username_for_token(token: str) -> Optional[str]:
    """Who a bearer token belongs to, or None. Never raises.

    Used by the usage middleware, which must not turn an accounting concern
    into a failed request.
    """
    if not token:
        return None
    with _session_lock:
        session = _sessions.get(token)
    if not session:
        return None
    expires, username = session
    return username if expires > datetime.now(timezone.utc) else None


def hash_password(password: str) -> str:
    iterations = 200_000
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${iterations}${salt_b64}${digest_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_text, salt_b64, digest_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_text)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(digest_b64.encode("ascii"))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_student_session(instance_id: int, settings: Settings, preview: bool = False) -> str:
    token = token_urlsafe(32)
    now = datetime.now(timezone.utc)
    with _session_lock:
        _session_deadline[token] = now + timedelta(seconds=settings.auth_ttl_seconds)
        _student_sessions[token] = (
            min(now + timedelta(seconds=settings.auth_idle_seconds), _session_deadline[token]),
            instance_id,
        )
        if preview:
            _preview_tokens.add(token)
    return token


def is_preview_token(token: str) -> bool:
    with _session_lock:
        return token in _preview_tokens and token in _student_sessions


def require_student_auth(
    request: Request = None,
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> int:
    token = token_from_request(request, credentials, STUDENT_COOKIE)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header.",
        )
    now = datetime.now(timezone.utc)
    with _session_lock:
        session = _student_sessions.get(token)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Student session expired or invalid.",
            )
        expires, instance_id = session
        if expires <= now:
            _student_sessions.pop(token, None)
            _session_deadline.pop(token, None)
            _preview_tokens.discard(token)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Student session expired or invalid.",
            )
        if not _renew(_student_sessions, token, instance_id, load_settings(), now):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Student session expired or invalid.",
            )
    return instance_id


class PasswordError(Exception):
    """Raised when a password cannot be changed."""


MIN_PASSWORD_LENGTH = 8


def password_problem(password: str) -> Optional[str]:
    """Why this password is not good enough, or None if it is.

    Deliberately modest: length plus both letter cases. Longer rule sets push
    people towards "Password1!" and a sticky note, and the accounts that
    prompted this -- RUCAI_123, Mark-test -- are caught by these two.
    Returns Danish, because that is what the teacher reads.
    """
    if len(password or "") < MIN_PASSWORD_LENGTH:
        return f"Adgangskoden skal være mindst {MIN_PASSWORD_LENGTH} tegn."
    if not any(c.islower() for c in password):
        return "Adgangskoden skal indeholde mindst ét lille bogstav."
    if not any(c.isupper() for c in password):
        return "Adgangskoden skal indeholde mindst ét stort bogstav."
    return None


def _write_users_atomically(users_file: Path, users: list[dict]) -> None:
    """Write via a temp file in the same directory, then replace.

    A half-written user file would lock every teacher out, so the file is only
    ever swapped in once it is complete on disk.
    """
    tmp = users_file.with_suffix(users_file.suffix + ".tmp")
    tmp.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    os.replace(tmp, users_file)


def change_password(
    username: str,
    current_password: str,
    new_password: str,
    settings: Settings,
) -> None:
    problem = password_problem(new_password)
    if problem:
        raise PasswordError(problem)
    if new_password == current_password:
        raise PasswordError("Den nye adgangskode skal være forskellig fra den nuværende.")
    if not _is_valid_credential(username=username, password=current_password, settings=settings):
        raise PasswordError("Den nuværende adgangskode er forkert.")

    users_file = settings.auth_users_file
    if not users_file.exists():
        raise PasswordError(
            "Adgangskoder styres via serverens konfiguration og kan ikke ændres her."
        )
    try:
        users = json.loads(users_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PasswordError(f"Kunne ikke læse brugerfilen: {exc}") from exc
    if not isinstance(users, list):
        raise PasswordError("Brugerfilen har et uventet format.")

    found = False
    for item in users:
        if isinstance(item, dict) and item.get("username") == username:
            item["password_hash"] = hash_password(new_password)
            # Never leave the old plaintext behind next to the new hash.
            item.pop("password", None)
            found = True
            break
    if not found:
        raise PasswordError("Brugeren blev ikke fundet.")

    _write_users_atomically(users_file, users)


def hash_plaintext_passwords(settings: Settings) -> int:
    """One-off migration: replace plaintext passwords with hashes.

    Logins keep working because _is_valid_credential already prefers a stored
    hash and only falls back to plaintext.
    """
    users_file = settings.auth_users_file
    if not users_file.exists():
        return 0
    users = json.loads(users_file.read_text(encoding="utf-8"))
    if not isinstance(users, list):
        return 0
    migrated = 0
    for item in users:
        if not isinstance(item, dict):
            continue
        plain = item.get("password")
        if isinstance(plain, str) and plain and not item.get("password_hash"):
            item["password_hash"] = hash_password(plain)
            item.pop("password", None)
            migrated += 1
    if migrated:
        _write_users_atomically(users_file, users)
    return migrated
