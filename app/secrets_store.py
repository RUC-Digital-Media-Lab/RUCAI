from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

from cryptography.fernet import Fernet, InvalidToken

from .config import ROOT_DIR


_fernet_lock = Lock()
_fernet: Fernet | None = None


class SecretsError(Exception):
    """Raised when a stored secret cannot be encrypted or decrypted."""


def _secret_key_path() -> Path:
    data_root = Path(os.getenv("DATA_ROOT", str(ROOT_DIR / "data")))
    return data_root / "secret.key"


def _load_or_create_key() -> bytes:
    env_key = os.getenv("RUCAI_SECRET_KEY", "").strip()
    if env_key:
        return env_key.encode("utf-8")

    key_path = _secret_key_path()
    if key_path.exists():
        return key_path.read_bytes().strip()

    # First run: generate a key and persist it with owner-only permissions so
    # stored provider keys survive restarts without manual configuration.
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    key_path.write_bytes(key)
    try:
        key_path.chmod(0o600)
    except OSError:
        pass
    return key


def get_fernet() -> Fernet:
    global _fernet
    with _fernet_lock:
        if _fernet is None:
            try:
                _fernet = Fernet(_load_or_create_key())
            except Exception as exc:
                raise SecretsError(f"Could not initialise secret key: {exc}") from exc
        return _fernet


def reset_fernet_cache() -> None:
    """Test hook: force the key to be re-read on next use."""
    global _fernet
    with _fernet_lock:
        _fernet = None


def encrypt_secret(plaintext: str) -> str:
    if not plaintext:
        raise SecretsError("Refusing to encrypt an empty secret.")
    return get_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(token: str) -> str:
    if not token:
        raise SecretsError("No stored secret to decrypt.")
    try:
        return get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise SecretsError(
            "Stored API key could not be decrypted. The secret key changed — re-enter the key."
        ) from exc


def mask_secret(plaintext: str) -> str:
    """Return a display-safe hint, never the usable key."""
    value = (plaintext or "").strip()
    if not value:
        return ""
    if len(value) <= 8:
        return "…" + value[-2:]
    return f"{value[:7]}…{value[-4:]}"
