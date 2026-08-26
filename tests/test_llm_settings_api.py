import pytest
from fastapi.testclient import TestClient

import app.llm as llm
import app.main as main
from app.config import Settings
from app.secrets_store import (
    SecretsError,
    decrypt_secret,
    encrypt_secret,
    mask_secret,
    reset_fernet_cache,
)


REAL_KEY = "sk-or-v1-abcdef0123456789abcdef0123456789"


@pytest.fixture(autouse=True)
def _isolated_secret_key(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("RUCAI_SECRET_KEY", raising=False)
    reset_fernet_cache()
    yield
    reset_fernet_cache()


def test_encrypt_roundtrip_and_masking():
    token = encrypt_secret(REAL_KEY)
    assert token != REAL_KEY
    assert REAL_KEY not in token
    assert decrypt_secret(token) == REAL_KEY

    masked = mask_secret(REAL_KEY)
    assert masked.startswith("sk-or-v")
    assert masked.endswith(REAL_KEY[-4:])
    assert REAL_KEY not in masked


def test_encrypt_rejects_empty():
    with pytest.raises(SecretsError):
        encrypt_secret("")


def test_secret_key_file_is_owner_only(tmp_path):
    encrypt_secret("x")
    key_file = tmp_path / "secret.key"
    assert key_file.exists()
    assert oct(key_file.stat().st_mode)[-3:] == "600"


def test_llm_settings_requires_auth(client: TestClient):
    assert client.get("/settings/llm").status_code == 401
    assert client.put("/settings/llm", json={"provider": "ollama"}).status_code == 401
    assert client.post("/settings/llm/test").status_code == 401
    assert client.delete("/settings/llm/key").status_code == 401


def test_get_settings_defaults_to_ollama(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)

    resp = client.get("/settings/llm", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "ollama"
    assert body["has_api_key"] is False
    assert any(m["id"] == "deepseek/deepseek-v4-flash-0731" for m in body["openrouter_models"])


def test_save_openrouter_key_encrypts_and_never_returns_it(client: TestClient, auth_headers, monkeypatch):
    saved = {}

    def fake_upsert(conn, provider, chat_model, updated_by, api_key_encrypted=None, api_key_hint=None, replace_key=False):
        saved.update(
            provider=provider,
            chat_model=chat_model,
            api_key_encrypted=api_key_encrypted,
            api_key_hint=api_key_hint,
            replace_key=replace_key,
        )
        return {"provider": provider, "chat_model": chat_model, "api_key_hint": api_key_hint}

    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)
    monkeypatch.setattr(main, "upsert_llm_settings", fake_upsert)

    resp = client.put(
        "/settings/llm",
        json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-flash-0731", "api_key": REAL_KEY},
        headers=auth_headers,
    )
    assert resp.status_code == 200

    # Stored ciphertext must not contain the raw key, and the response must not leak it.
    assert saved["replace_key"] is True
    assert REAL_KEY not in saved["api_key_encrypted"]
    assert decrypt_secret(saved["api_key_encrypted"]) == REAL_KEY
    assert REAL_KEY not in resp.text
    assert saved["api_key_hint"] == mask_secret(REAL_KEY)


def test_openrouter_without_key_is_rejected(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)
    monkeypatch.setattr(main, "upsert_llm_settings", lambda *a, **k: {})

    resp = client.put("/settings/llm", json={"provider": "openrouter"}, headers=auth_headers)
    assert resp.status_code == 400
    assert "api-nøgle" in resp.json()["detail"].lower()


def test_saving_model_only_keeps_existing_key(client: TestClient, auth_headers, monkeypatch):
    saved = {}

    def fake_upsert(conn, provider, chat_model, updated_by, api_key_encrypted=None, api_key_hint=None, replace_key=False):
        saved.update(replace_key=replace_key, chat_model=chat_model)
        return {}

    monkeypatch.setattr(
        main, "get_llm_settings", lambda conn: {"provider": "openrouter", "api_key_encrypted": "existing-token"}
    )
    monkeypatch.setattr(main, "upsert_llm_settings", fake_upsert)

    resp = client.put(
        "/settings/llm",
        json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-pro"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert saved["replace_key"] is False
    assert saved["chat_model"] == "deepseek/deepseek-v4-pro"


def _settings() -> Settings:
    from pathlib import Path

    return Settings(
        data_root=Path("/tmp"),
        upload_root=Path("/tmp"),
        db_host="localhost",
        db_port=5432,
        db_name="test",
        db_user="test",
        db_password="test",
        ollama_base_url="http://localhost:11434",
        embed_model="bge-m3",
        chat_model="gemma4:12b",
        auth_username="t",
        auth_password="p",
        auth_users_file=Path("/tmp/u.json"),
        auth_ttl_seconds=3600,
    )


def test_resolve_config_falls_back_to_ollama_when_db_unavailable(monkeypatch):
    def boom(_settings):
        raise RuntimeError("db down")

    monkeypatch.setattr("app.db.get_connection", boom)
    config = llm.resolve_llm_config(_settings())
    assert config.provider == "ollama"
    assert config.model == "gemma4:12b"


def test_openrouter_dispatch_sends_bearer_and_parses_content(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "  Hello from DeepSeek  "}}]}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    out = llm._generate_openrouter("Hi", "deepseek/deepseek-v4-flash-0731", REAL_KEY)

    assert out == "Hello from DeepSeek"
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == f"Bearer {REAL_KEY}"
    assert captured["json"]["model"] == "deepseek/deepseek-v4-flash-0731"
    assert captured["json"]["messages"][0]["content"] == "Hi"


@pytest.mark.parametrize(
    "code,fragment",
    [(401, "rejected the API key"), (402, "insufficient credit"), (429, "rate limit")],
)
def test_openrouter_error_codes_map_to_readable_messages(monkeypatch, code, fragment):
    class FakeResponse:
        status_code = code

        def json(self):
            return {"error": {"message": "boom"}}

        text = "boom"

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_openrouter("Hi", "m", REAL_KEY)
    assert fragment in str(exc.value)


def test_test_endpoint_uses_draft_key_before_saving(client: TestClient, auth_headers, monkeypatch):
    """The teacher must be able to validate a pasted key that is not stored yet."""
    seen = {}

    def fake_generate(prompt, settings, config):
        seen["provider"] = config.provider
        seen["model"] = config.model
        seen["api_key"] = config.api_key
        return "OK"

    monkeypatch.setattr(main, "generate_with_config", fake_generate)
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)

    resp = client.post(
        "/settings/llm/test",
        json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-flash-0731", "api_key": REAL_KEY},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert seen["provider"] == "openrouter"
    assert seen["api_key"] == REAL_KEY
    assert REAL_KEY not in resp.text


def test_test_endpoint_without_draft_key_requires_stored_key(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)

    resp = client.post(
        "/settings/llm/test",
        json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-flash-0731"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "api-nøgle" in resp.json()["detail"].lower()


def test_ollama_unknown_model_gives_actionable_error(monkeypatch):
    """Regression: provider=ollama with an OpenRouter model id must not report
    'could not reach Ollama' — it must name the missing model."""

    class FakeStream:
        status_code = 404

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

        def iter_lines(self):
            return iter(())

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, *a, **k):
            return FakeStream()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_ollama("hi", _settings(), "deepseek/deepseek-v4-flash-0731")
    assert "deepseek/deepseek-v4-flash-0731" in str(exc.value)
    assert "Ollama" in str(exc.value)


def test_sanitize_api_key_strips_paste_artifacts():
    assert llm.sanitize_api_key("  sk-or-v1-abc\n") == "sk-or-v1-abc"
    assert llm.sanitize_api_key("sk-or-v1-abc​") == "sk-or-v1-abc"


def test_sanitize_api_key_rejects_non_ascii_with_readable_message():
    """Regression: a Danish character in the key raised UnicodeEncodeError deep
    inside httpx and surfaced as a 500 Internal Server Error."""
    with pytest.raises(llm.LlmError) as exc:
        llm.sanitize_api_key("sk-or-v1-påkode")
    msg = str(exc.value)
    assert "ugyldige tegn" in msg
    assert "openrouter.ai/keys" in msg


def test_save_rejects_non_ascii_key_with_400(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)
    monkeypatch.setattr(main, "upsert_llm_settings", lambda *a, **k: {})

    resp = client.put(
        "/settings/llm",
        json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-flash-0731", "api_key": "sk-or-v1-påkode"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "ugyldige tegn" in resp.json()["detail"]


def test_draft_test_rejects_non_ascii_key_with_400(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn: None)

    resp = client.post(
        "/settings/llm/test",
        json={"provider": "openrouter", "chat_model": "m", "api_key": "sk-or-v1-påkode"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "ugyldige tegn" in resp.json()["detail"]


def test_truncated_reasoning_answer_explains_itself(monkeypatch):
    """A cap eaten by reasoning returns content=None; the error must say why."""

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_openrouter("Hi", "deepseek/deepseek-v4-flash-0731", REAL_KEY, max_tokens=400)
    message = str(exc.value)
    assert "svarlængde" in message
    assert "deepseek/deepseek-v4-flash-0731" in message


def test_max_tokens_is_only_sent_when_asked_for(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            captured.update(json or {})
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    llm._generate_openrouter("Hi", "m", REAL_KEY)
    assert "max_tokens" not in captured
    llm._generate_openrouter("Hi", "m", REAL_KEY, max_tokens=1234)
    assert captured["max_tokens"] == 1234


def test_installed_models_are_offered_without_embedding_models(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "gemma4:12b"}, {"name": "bge-m3:latest"}, {"name": "qwen2.5:3b"}]}

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    names = llm.list_installed_ollama_models(_settings())
    assert "gemma4:12b" in names
    assert "qwen2.5:3b" in names
    assert not any(n.startswith("bge-") for n in names), "an embedding model cannot answer"


def test_unreachable_ollama_does_not_break_the_model_menu(monkeypatch):
    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url):
            raise RuntimeError("connection refused")

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    assert llm.list_installed_ollama_models(_settings()) == []


def test_unreachable_ollama_names_the_host(monkeypatch):
    """With a configurable host, "could not reach Ollama" must say which one."""

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, *a, **k):
            raise llm.httpx.ConnectError("connection refused")

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    settings = _settings()
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_ollama("Hi", settings, "gemma4:12b")
    assert settings.ollama_base_url in str(exc.value)


def test_menu_offers_only_curated_models(monkeypatch):
    """A server may carry thirty models; the menu must not ask the teacher
    to judge ones we have never evaluated."""
    monkeypatch.setattr(
        main,
        "list_installed_ollama_models",
        lambda s: ["gemma4:12b", "gpt-oss:120b", "llama2:latest", "mistral:7b"],
    )
    monkeypatch.setattr(main, "_runtime_model_options", lambda s: ["gemma4:12b"])
    assert [m["id"] for m in main._chat_model_choices(_settings())] == ["gemma4:12b"]


def test_menu_keeps_a_configured_model_that_is_not_curated(monkeypatch):
    """Never drop the model actually in use from the menu that shows it."""
    monkeypatch.setattr(main, "list_installed_ollama_models", lambda s: ["gemma4:12b"])
    monkeypatch.setattr(main, "_runtime_model_options", lambda s: ["qwen3.6:27b"])
    options = {m["id"]: m["label"] for m in main._chat_model_choices(_settings())}
    assert "gemma4:12b" in options
    assert "qwen3.6:27b" in options
    # No curated label exists for it, so show the id rather than invent one.
    assert options["qwen3.6:27b"] == "qwen3.6:27b"


def test_menu_survives_an_unreachable_ollama(monkeypatch):
    """With no way to ask what is installed, offer the curated list anyway."""
    monkeypatch.setattr(main, "list_installed_ollama_models", lambda s: [])
    monkeypatch.setattr(main, "_runtime_model_options", lambda s: [])
    assert main._chat_model_choices(_settings()) == [
        {"id": m["id"], "label": m["label"]} for m in llm.OLLAMA_RECOMMENDED_MODELS
    ]


def test_every_curated_local_model_carries_a_description():
    """The menu shows these next to labelled OpenRouter models; a bare id
    reads as an oversight."""
    for model in llm.OLLAMA_RECOMMENDED_MODELS:
        assert model["label"] != model["id"]
        assert "(" in model["label"] and ")" in model["label"]


def test_the_menu_offers_exactly_two_models():
    """One local, one hosted. Every entry here is one a teacher has to judge,
    so the list stays at what we can vouch for."""
    assert len(llm.OLLAMA_RECOMMENDED_MODELS) == 1
    assert len(llm.OPENROUTER_RECOMMENDED_MODELS) == 1
    assert llm.OLLAMA_RECOMMENDED_MODELS[0]["id"] == "gemma4:12b"
    assert llm.OPENROUTER_RECOMMENDED_MODELS[0]["id"] == "deepseek/deepseek-v4-flash-0731"


def test_the_labels_say_where_the_computation_happens():
    """Where a question is processed is the distinction that matters between
    these two, so each label names it rather than only describing quality."""
    local = llm.OLLAMA_RECOMMENDED_MODELS[0]["label"]
    hosted = llm.OPENROUTER_RECOMMENDED_MODELS[0]["label"]
    assert "Digital Media Lab" in local
    assert "OpenRouter" in hosted
    # "lokalt" invites the reading that it runs on the teacher's own machine.
    assert "lokal" not in local.lower()


def test_a_reasoning_turn_with_no_answer_is_retried(monkeypatch):
    """DeepSeek occasionally spends a turn thinking and writes nothing. That is
    a hiccup, not a failure -- asking again is cheap."""
    calls = []

    def fake_once(prompt, model, api_key, max_tokens=None):
        calls.append(1)
        if len(calls) == 1:
            raise llm.EmptyAnswer("tænkte men skrev intet")
        return "Et rigtigt svar"

    monkeypatch.setattr(llm, "_generate_openrouter", fake_once)
    config = llm.LlmConfig(provider="openrouter", model="deepseek/x", api_key=REAL_KEY)
    assert llm.generate_with_config("Hej", _settings(), config) == "Et rigtigt svar"
    assert len(calls) == 2


def test_two_empty_turns_become_a_readable_error(monkeypatch):
    def always_empty(prompt, model, api_key, max_tokens=None):
        raise llm.EmptyAnswer("tænkte men skrev intet")

    monkeypatch.setattr(llm, "_generate_openrouter", always_empty)
    config = llm.LlmConfig(provider="openrouter", model="deepseek/x", api_key=REAL_KEY)
    with pytest.raises(llm.LlmError) as exc:
        llm.generate_with_config("Hej", _settings(), config)
    message = str(exc.value)
    assert "to gange" in message
    assert "Indstillinger" in message


def _fake_openrouter(monkeypatch, payload):
    class FakeResponse:
        status_code = 200

        def json(self):
            return payload

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)


@pytest.mark.parametrize(
    "choice",
    [
        {"message": {"content": "", "reasoning": "Jeg overvejer …"}, "finish_reason": "stop"},
        {"message": {"content": ""}, "finish_reason": "stop"},
        {"message": {"content": None}, "finish_reason": "error"},
        {"message": {}, "finish_reason": None},
    ],
    ids=["reasoning-stop", "no-reasoning", "content-none", "empty-message"],
)
def test_every_shape_of_empty_answer_is_retryable(monkeypatch, choice):
    """Regression: the retry required finish_reason 'stop' AND a reasoning
    field. A student hit an empty answer matching neither and got the error on
    the first attempt instead of a second try."""
    _fake_openrouter(monkeypatch, {"choices": [choice]})
    with pytest.raises(llm.EmptyAnswer):
        llm._generate_openrouter("Hi", "deepseek/x", REAL_KEY)


def test_running_out_of_room_is_reported_not_retried(monkeypatch):
    """Asking again would hit the same ceiling."""
    _fake_openrouter(
        monkeypatch, {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    )
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_openrouter("Hi", "deepseek/x", REAL_KEY)
    assert not isinstance(exc.value, llm.EmptyAnswer)
    assert "svarlængde" in str(exc.value)


def test_an_empty_content_with_reasoning_raises_the_retryable_error(monkeypatch):
    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "choices": [
                    {
                        "message": {"content": "", "reasoning": "Jeg overvejer sagen …"},
                        "finish_reason": "stop",
                    }
                ]
            }

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            return FakeResponse()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(llm.EmptyAnswer):
        llm._generate_openrouter("Hi", "deepseek/x", REAL_KEY)


def test_llm_errors_reach_the_client_as_502_not_500(client, auth_headers, monkeypatch):
    """Regression: the sparring chat let LlmError escape and the teacher saw
    'Internal Server Error'."""
    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "K", "description": ""}
    )
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")

    def boom(prompt, settings, max_tokens=None):
        raise llm.LlmError("Modellen svarede ikke.")

    monkeypatch.setattr(main, "generate_answer", boom)
    resp = client.post("/course/sparring", json={"message": "Hej"}, headers=auth_headers)
    assert resp.status_code == 502
    assert "Modellen svarede ikke." in resp.json()["detail"]
