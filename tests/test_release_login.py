import pytest

from app.auth import verify_credentials
from app.config import load_settings


@pytest.mark.parametrize("value", [None, "", "change-me", "__SET_STRONG_PASSWORD__"])
def test_unconfigured_login_is_disabled(monkeypatch, tmp_path, value):
    monkeypatch.setenv("AUTH_USERS_FILE", str(tmp_path / "missing.json"))
    if value is None:
        monkeypatch.delenv("AUTH_PASSWORD", raising=False)
        monkeypatch.setattr("app.config.load_dotenv", lambda *args, **kwargs: None)
    else:
        monkeypatch.setenv("AUTH_PASSWORD", value)
    settings = load_settings()
    assert not verify_credentials(settings.auth_username, settings.auth_password, settings)
