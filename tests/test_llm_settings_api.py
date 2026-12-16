import json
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


class _StreamFromPost:
    """SDU's service answers RUCAI as a stream of server-sent events. The
    tests below describe a reply as one JSON object, as the API returns it
    unstreamed; this turns that object into the events it would arrive as."""

    def stream(self, method, url, json=None, headers=None):
        resp = self.post(url, json=json, headers=headers)
        return _StreamedResponse(resp)


class _StreamedResponse:
    def __init__(self, resp):
        self._resp = resp
        self.status_code = getattr(resp, "status_code", 200)
        self.text = getattr(resp, "text", "")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.text

    def json(self):
        return self._resp.json()

    def iter_lines(self):
        import json as _json

        body = self._resp.json()
        for choice in body.get("choices") or []:
            message = choice.get("message") or {}
            delta = {}
            if message.get("reasoning"):
                yield "data: " + _json.dumps({"choices": [{"delta": {"reasoning": message["reasoning"]}}]})
            if message.get("content"):
                delta["content"] = message["content"]
            yield "data: " + _json.dumps({"choices": [{"delta": delta, "finish_reason": choice.get("finish_reason")}]})
        if body.get("usage"):
            yield "data: " + _json.dumps({"choices": [], "usage": body["usage"]})
        yield "data: [DONE]"


@pytest.fixture(autouse=True)
def _isolated_secret_key(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("RUCAI_SECRET_KEY", raising=False)
    # The test user is RUCAI's administrator, as on the live server.
    monkeypatch.setenv("RUCAI_ADMINS", "frede")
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


def test_get_settings_defaults_to_ollama(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda conn, username=None: None)

    resp = client.get("/settings/llm", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "ollama"
    assert "openrouter_models" not in body and "has_api_key" not in body, "OpenRouter is gone"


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

    class FakeClient(_StreamFromPost):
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


def test_truncated_reasoning_answer_explains_itself(monkeypatch):
    """A cap eaten by reasoning returns content=None; the error must say why."""

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}

    class FakeClient(_StreamFromPost):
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
        llm._generate_sdu("Hi", "deepseek/deepseek-v4-flash-0731", REAL_KEY, max_tokens=400)
    message = str(exc.value)
    assert "svarlængde" in message
    assert "deepseek/deepseek-v4-flash-0731" in message


def test_max_tokens_is_only_sent_when_asked_for(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    class FakeClient(_StreamFromPost):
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
    llm._generate_sdu("Hi", "m", REAL_KEY)
    assert "max_tokens" not in captured
    llm._generate_sdu("Hi", "m", REAL_KEY, max_tokens=1234)
    assert captured["max_tokens"] == 1234


def test_installed_models_are_offered_without_embedding_models(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "gemma4:12b"}, {"name": "bge-m3:latest"}, {"name": "qwen2.5:3b"}]}

    class FakeClient(_StreamFromPost):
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
    class FakeClient(_StreamFromPost):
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

    class FakeClient(_StreamFromPost):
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
    """One local, one hosted. The 26B was taken out: next to the 12B the
    students run, it cost a model reload per switch and confused people."""
    assert [m["id"] for m in llm.OLLAMA_RECOMMENDED_MODELS] == ["gemma4:12b"]


def test_a_stored_model_no_longer_offered_falls_back_to_the_default(monkeypatch):
    import app.db as db

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.delenv("CHAT_MODEL_OPTIONS", raising=False)
    monkeypatch.setattr(db, "get_connection", lambda s: Conn())
    monkeypatch.setattr(db, "get_llm_settings", lambda c, username=None: {"provider": "ollama", "chat_model": "gemma4:26b-a4b-it-q4_K_M"})
    assert llm.resolve_llm_config(_settings()).model == _settings().chat_model

    monkeypatch.setattr(db, "get_llm_settings", lambda c, username=None: {"provider": "ollama", "chat_model": "gemma4:12b"})
    assert llm.resolve_llm_config(_settings()).model == "gemma4:12b"


def test_a_model_that_refuses_the_reasoning_switch_is_asked_again(monkeypatch):
    sent = []

    class Resp:
        def __init__(self, code):
            self.status_code = code
            self.text = '{"error":{"message":"Reasoning is mandatory for this endpoint"}}'

        def json(self):
            return {"choices": [{"message": {"content": "svar"}}]}

    class FakeClient(_StreamFromPost):
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, json=None, headers=None):
            sent.append(dict(json))
            return Resp(400 if "reasoning_effort" in json else 200)

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    monkeypatch.delenv("CHAT_THINKING", raising=False)
    assert llm._generate_sdu("Hi", "x/y", REAL_KEY) == "svar"
    assert len(sent) == 2 and "reasoning_effort" not in sent[1]


def test_a_stuck_remote_model_gives_a_clear_error(monkeypatch):
    class FakeClient(_StreamFromPost):
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **k):
            raise llm.httpx.ReadTimeout("slow")

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_sdu("Hi", "x/y", REAL_KEY)
    assert "svarede ikke inden for" in str(exc.value)


def test_the_danish_mangling_quant_stays_out_of_the_menu():
    """12b-it-qat is faster and smaller than both, which makes it a standing
    temptation. It invents Danish words; the menu must not offer it."""
    assert not any(
        m["id"] == "gemma4:12b-it-qat" for m in llm.OLLAMA_RECOMMENDED_MODELS
    )


def test_the_labels_say_where_the_computation_happens():
    """Where a question is processed is the distinction that matters most, so
    every label names it rather than only describing quality."""
    for model in llm.OLLAMA_RECOMMENDED_MODELS:
        assert "Digital Media Lab" in model["label"]
        # "lokalt" invites the reading that it runs on the teacher's machine.
        assert "lokal" not in model["label"].lower()


def _fake_remote(monkeypatch, payload):
    class FakeResponse:
        status_code = 200

        def json(self):
            return payload

    class FakeClient(_StreamFromPost):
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
    _fake_remote(monkeypatch, {"choices": [choice]})
    with pytest.raises(llm.EmptyAnswer):
        llm._generate_sdu("Hi", "deepseek/x", REAL_KEY)


def test_running_out_of_room_is_reported_not_retried(monkeypatch):
    """Asking again would hit the same ceiling."""
    _fake_remote(
        monkeypatch, {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
    )
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_sdu("Hi", "deepseek/x", REAL_KEY)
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

    class FakeClient(_StreamFromPost):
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
        llm._generate_sdu("Hi", "deepseek/x", REAL_KEY)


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


def _capture_remote(monkeypatch, events):
    """A fake remote service that sends the given server-sent events."""
    captured = {}

    class Resp:
        status_code = 200
        text = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self):
            for e in events:
                if isinstance(e, str):
                    yield e
                else:
                    yield "data: " + json.dumps(e)

    class Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, json=None, headers=None):
            captured["json"] = json
            return Resp()

    monkeypatch.setattr(llm.httpx, "Client", Client)
    return captured


def test_the_answer_so_far_is_shared_while_it_streams(monkeypatch):
    """The page shows the text as it is written; the usage record ends up
    with the provider's own token count and cost."""
    from app import usage as usage_meter

    seen = []
    real_tick = usage_meter.tick
    monkeypatch.setattr(usage_meter, "tick", lambda who, n, text=None: seen.append(text) or real_tick(who, n, text))
    recorded = {}
    monkeypatch.setattr(usage_meter, "record", lambda provider, i, o, cost=0.0, **k: recorded.update(i=i, o=o, cost=cost))
    _capture_remote(monkeypatch, [
        ": PROCESSING",
        {"choices": [{"delta": {"content": "Reliabilitet "}}]},
        {"choices": [{"delta": {"content": "er gentagelighed."}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 7, "cost": 0.0004}},
        "data: [DONE]",
    ])
    out = llm._generate_sdu("Hi", "m", REAL_KEY)
    assert out == "Reliabilitet er gentagelighed."
    assert seen == ["Reliabilitet ", "Reliabilitet er gentagelighed."]
    assert recorded == {"i": 900, "o": 7, "cost": 0.0004}


def test_an_error_inside_the_stream_is_reported(monkeypatch):
    _capture_remote(monkeypatch, [{"error": {"message": "Provider overloaded"}}])
    with pytest.raises(llm.LlmError) as exc:
        llm._generate_sdu("Hi", "m", REAL_KEY)
    assert "Provider overloaded" in str(exc.value)


def test_the_live_poll_carries_the_text_so_far():
    from app import usage as usage_meter

    usage_meter.begin("frede-live")
    usage_meter.tick("frede-live", 3, "Første ord")
    assert usage_meter.progress("frede-live")["text"] == "Første ord"
    usage_meter.end("frede-live")


def test_openrouter_is_gone_from_the_platform():
    """Taken out on 2026-10-23: no provider, no key, no endpoint."""
    assert "openrouter" not in llm.VALID_PROVIDERS
    assert not hasattr(llm, "_generate_openrouter") and not hasattr(llm, "OPENROUTER_RECOMMENDED_MODELS")
    routes = {getattr(r, "path", "") for r in main.app.routes}
    assert "/settings/llm/key" not in routes


def test_a_stored_openrouter_choice_gets_the_servers_default(monkeypatch):
    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("app.db.get_connection", lambda settings: Conn())
    monkeypatch.setattr("app.db.get_llm_settings", lambda conn, who: {"provider": "openrouter", "chat_model": "deepseek/x"})
    config = llm.resolve_llm_config(_settings(), username="t")
    assert config.provider != "openrouter"
    assert config == llm.default_llm_config(_settings(), "teacher")


def test_choosing_openrouter_is_refused(client: TestClient, auth_headers):
    r = client.put("/settings/llm", json={"provider": "openrouter", "chat_model": "deepseek/x"}, headers=auth_headers)
    assert r.status_code == 422
