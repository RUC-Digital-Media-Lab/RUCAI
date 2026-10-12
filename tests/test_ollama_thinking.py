"""Gemma 4's hidden reasoning block is off by default.

It cost most of every answer's wall time while producing nothing the reader
ever saw. The measurements are in the comment beside the flag; these tests
guard that it stays off, and that there is still a way back.
"""

import json

import httpx
import pytest

import app.llm as llm


class _Resp:
    status_code = 200

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return b""

    def raise_for_status(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture(monkeypatch):
    """Run a generation against a fake Ollama and return the payload sent."""
    seen = {}

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url, json=None, **kw):
            seen["payload"] = json
            return _Resp([
                json_line({"response": "svar"}),
                json_line({"done": True, "eval_count": 2, "prompt_eval_count": 3}),
            ])

    monkeypatch.setattr(httpx, "Client", Client)
    return seen


def json_line(obj):
    return json.dumps(obj)


@pytest.fixture
def settings():
    from pathlib import Path

    from app.config import Settings

    return Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="a",
        auth_password="b", auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=1,
    )


def test_thinking_is_off_by_default(monkeypatch, settings):
    monkeypatch.delenv("CHAT_THINKING", raising=False)
    seen = _capture(monkeypatch)
    llm._generate_ollama("spørgsmål", settings, "gemma4:12b")
    assert seen["payload"]["think"] is False


def test_thinking_can_be_turned_back_on(monkeypatch, settings):
    """A future model may earn its reasoning block; that must not need a
    code change and a deploy."""
    monkeypatch.setenv("CHAT_THINKING", "on")
    seen = _capture(monkeypatch)
    llm._generate_ollama("spørgsmål", settings, "gemma4:12b")
    assert seen["payload"]["think"] is True


def test_an_unrecognised_value_leaves_thinking_off(monkeypatch, settings):
    """A typo in the env must fail towards the fast, measured default."""
    monkeypatch.setenv("CHAT_THINKING", "yes-please")
    seen = _capture(monkeypatch)
    llm._generate_ollama("spørgsmål", settings, "gemma4:12b")
    assert seen["payload"]["think"] is False


def test_the_flag_does_not_reach_openrouter(monkeypatch):
    """`think` is an Ollama field; OpenRouter has its own `reasoning` switch,
    driven by the same CHAT_THINKING setting."""
    import inspect

    source = inspect.getsource(llm._generate_openrouter)
    assert '"think"' not in source
