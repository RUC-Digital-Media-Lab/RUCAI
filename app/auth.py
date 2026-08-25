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

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings


_bearer = HTTPBearer(auto_error=False)
_session_lock = Lock()
_sessions: dict[str, tuple[datetime, str]] = {}
_student_sessions: dict[str, tuple[datetime, int]] = {}
_login_failures: dict[str, list[datetime]] = {}

_LOGIN_FAILURE_WINDOW_SECONDS = int(os.getenv("LOGIN_FAILURE_WINDOW_SECONDS", "300"))
_LOGIN_FAILURE_LIMIT = int(os.getenv("LOGIN_FAILURE_LIMIT", "8"))


def create_session(username: str, password: str, settings: Settings) -> Optional[str]:
    key = f"teacher:{username}"
    if is_login_rate_limited(key):
        return None

    if not _is_valid_credential(username=username, password=password, settings=settings):
        record_login_failure(key)
        return None

    clear_login_failures(key)
    token = token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(seconds=settings.auth_ttl_seconds)
    with _session_lock:
        _sessions[token] = (expires, username)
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

    return username == settings.auth_username and password == settings.auth_password


def is_login_rate_limited(key: str) -> bool:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=_LOGIN_FAILURE_WINDOW_SECONDS)
    with _session_lock:
        failures = [ts for ts in _login_failures.get(key, []) if ts > cutoff]
        _login_failures[key] = failures
        return len(failures) >= _LOGIN_FAILURE_LIMIT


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
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header.",
        )

    token = credentials.credentials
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


def create_student_session(instance_id: int, settings: Settings) -> str:
    token = token_urlsafe(32)
    expires = datetime.now(timezone.utc) + timedelta(seconds=settings.auth_ttl_seconds)
    with _session_lock:
        _student_sessions[token] = (expires, instance_id)
    return token


def require_student_auth(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
) -> int:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header.",
        )

    token = credentials.credentials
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
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Student session expired or invalid.",
            )
    return instance_id


class PasswordError(Exception):
    """Raised when a password cannot be changed."""


MIN_PASSWORD_LENGTH = 8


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
    if len(new_password) < MIN_PASSWORD_LENGTH:
        raise PasswordError(
            f"Den nye adgangskode skal være mindst {MIN_PASSWORD_LENGTH} tegn."
        )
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
