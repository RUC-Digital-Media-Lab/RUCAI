"""SDU's AI service as a provider: which parts of RUCAI use
it, what is sent, and that a class keeps getting answers when it is down."""

import json as _json

import pytest

import app.llm as llm
import app.main as main
import app.usage as usage_meter
from tests.test_llm_settings_api import _settings

KEY = "uci-test-key"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_PROVIDER_STUDENT", "LLM_PROVIDER_INTERVIEWTEST", "LLM_PROVIDER_ARTIKELTEST",
                 "SDU_AI_API_KEY", "SDU_AI_MODEL", "SDU_AI_FALLBACK", "SDU_AI_REASONING_EFFORT", "STUDENT_CHAT_MODEL",
                 "CHAT_THINKING"):
        monkeypatch.setenv(name, "")


# ---- which part uses which model -------------------------------------------------

def test_without_settings_everything_stays_on_the_local_model():
    for purpose in ("teacher", "student", "interviewtest", "artikeltest"):
        assert llm.default_llm_config(_settings(), purpose).provider == "ollama"


def test_the_switch_moves_teachers_and_students_but_never_interviews_or_articles(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "sdu")
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    assert llm.default_llm_config(_settings(), "teacher").provider == "sdu"
    assert llm.default_llm_config(_settings(), "student").provider == "sdu"
    assert llm.default_llm_config(_settings(), "interviewtest").provider == "ollama", "personal data: its own decision"
    assert llm.default_llm_config(_settings(), "artikeltest").provider == "ollama"
    monkeypatch.setenv("LLM_PROVIDER_INTERVIEWTEST", "sdu")
    assert llm.default_llm_config(_settings(), "interviewtest").provider == "sdu"


def test_students_can_be_moved_alone(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER_STUDENT", "sdu")
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    assert llm.default_llm_config(_settings(), "teacher").provider == "ollama"
    assert llm.default_llm_config(_settings(), "student").provider == "sdu"


def test_without_a_key_the_switch_falls_back_to_the_local_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "sdu")
    config = llm.default_llm_config(_settings(), "teacher")
    assert config.provider == "ollama" and config.model == "gemma4:12b"


def test_a_teacher_who_chose_gemma_keeps_it_and_one_who_did_not_follows_the_switch(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "sdu")
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    stored = {}
    monkeypatch.setattr("app.db.get_connection", lambda settings: Conn())
    monkeypatch.setattr("app.db.get_llm_settings", lambda conn, who: stored or None)
    assert llm.resolve_llm_config(_settings(), username="t").provider == "sdu", "nothing stored"
    stored.update(provider="ollama", chat_model=None)
    assert llm.resolve_llm_config(_settings(), username="t").provider == "sdu", "no model of their own"
    stored.update(provider="ollama", chat_model="gemma4:12b")
    assert llm.resolve_llm_config(_settings(), username="t").model == "gemma4:12b", "an explicit choice stands"
    stored.update(provider="sdu", chat_model=None)
    assert llm.resolve_llm_config(_settings(), username="t").provider == "sdu"


def test_the_student_switch_wins_over_a_pinned_local_model(monkeypatch):
    monkeypatch.setenv("STUDENT_CHAT_MODEL", "gemma4:12b")
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    assert main._student_llm_config(_settings()).provider == "ollama"
    monkeypatch.setenv("LLM_PROVIDER_STUDENT", "sdu")
    assert main._student_llm_config(_settings()).provider == "sdu"


# ---- what is sent, and what comes back ---------------------------------------------

class _Resp:
    def __init__(self, status=200, events=None, text=""):
        self.status_code = status
        self._events = events or []
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.text

    def iter_lines(self):
        for e in self._events:
            yield "data: " + _json.dumps(e)
        yield "data: [DONE]"


def _fake_client(monkeypatch, responses, captured):
    class Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, json=None, headers=None):
            captured.append({"url": url, "json": _json.loads(_json.dumps(json)), "headers": headers})
            return responses.pop(0)

    monkeypatch.setattr(llm.httpx, "Client", Client)


OK = [
    {"choices": [{"delta": {"content": "Hej "}}]},
    {"choices": [{"delta": {"content": "verden"}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"prompt_tokens": 46, "completion_tokens": 3}},
]


def test_a_request_streams_with_low_reasoning_and_pictures_as_content_parts(monkeypatch):
    captured, recorded = [], []
    _fake_client(monkeypatch, [_Resp(events=OK)], captured)
    monkeypatch.setattr(usage_meter, "record", lambda provider, i, o, *a, **k: recorded.append((provider, i, o)))
    out = llm._generate_sdu("", "zai-org/GLM-5.3-Flash", KEY, messages=[
        {"role": "system", "content": "Svar kort."},
        {"role": "user", "content": "Beskriv billedet.", "images": ["/9j/AAAA"]},
    ])
    assert out == "Hej verden"
    sent = captured[0]
    assert sent["url"] == "https://ai.cloud.sdu.dk/v1/chat/completions"
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert sent["json"]["reasoning_effort"] == "low" and sent["json"]["stream"] is True
    assert sent["json"]["messages"][0] == {"role": "system", "content": "Svar kort."}
    parts = sent["json"]["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "Beskriv billedet."}
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
    assert recorded == [("sdu", 46, 3)]


def test_sdu_tokens_count_as_remote_without_using_gemma_energy(monkeypatch):
    usage_meter.reset("sdu-user")
    usage_meter.record("sdu", 1000, 200, username="sdu-user", persist=False)
    u = usage_meter.get("sdu-user")
    assert u.remote_tokens == 1200 and u.local_tokens == 0 and u.local_wh == 0


def test_missing_sdu_usage_is_not_replaced_by_stream_chunk_counts(monkeypatch):
    recorded = []
    _fake_client(monkeypatch, [_Resp(events=OK[:2])], [])
    monkeypatch.setattr(usage_meter, "record", lambda *a, **k: recorded.append(a))
    assert llm._generate_sdu("Hi", "deepseek-test", KEY) == "Hej verden"
    assert recorded == []


def test_reported_zero_sdu_tokens_are_not_replaced_by_stream_chunk_counts(monkeypatch):
    recorded = []
    events = OK[:2] + [{"usage": {"prompt_tokens": 46, "completion_tokens": 0}}]
    _fake_client(monkeypatch, [_Resp(events=events)], [])
    monkeypatch.setattr(usage_meter, "record", lambda p, i, o, *a, **k: recorded.append((p, i, o)))
    assert llm._generate_sdu("Hi", "deepseek-test", KEY) == "Hej verden"
    assert recorded == [("sdu", 46, 0)]


def test_when_sdu_is_down_the_local_model_answers(monkeypatch):
    captured = []
    _fake_client(monkeypatch, [_Resp(status=503, text="unavailable")], captured)
    local = []
    monkeypatch.setattr(llm, "_generate_ollama", lambda prompt, settings, model, max_tokens=None, messages=None:
                        local.append(model) or "lokalt svar")
    config = llm.LlmConfig(provider="sdu", model="zai-org/GLM-5.3-Flash", api_key=KEY)
    assert llm.chat_with_config([{"role": "user", "content": "Hej"}], _settings(), config) == "lokalt svar"
    assert local == ["gemma4:12b"]


def test_without_fallback_an_outage_is_reported(monkeypatch):
    monkeypatch.setenv("SDU_AI_FALLBACK", "off")
    _fake_client(monkeypatch, [_Resp(status=402, text="no credits")], [])
    config = llm.LlmConfig(provider="sdu", model="m", api_key=KEY)
    with pytest.raises(llm.LlmError, match="credits"):
        llm.chat_with_config([{"role": "user", "content": "Hej"}], _settings(), config)


def test_an_empty_answer_is_asked_again_before_falling_back(monkeypatch):
    empty = [{"choices": [{"delta": {"reasoning": "..."}, "finish_reason": "stop"}]}]
    captured = []
    _fake_client(monkeypatch, [_Resp(events=empty), _Resp(events=OK)], captured)
    monkeypatch.setattr(llm, "_generate_ollama", lambda *a, **k: pytest.fail("no fallback needed"))
    config = llm.LlmConfig(provider="sdu", model="m", api_key=KEY)
    assert llm.chat_with_config([{"role": "user", "content": "Hej"}], _settings(), config) == "Hej verden"
    assert len(captured) == 2


def test_deepseek_is_the_default_sdu_model(monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    assert llm.sdu_llm_config().model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def test_settings_offer_sdu_and_show_the_effective_teacher_and_student_models(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    monkeypatch.setenv("LLM_PROVIDER", "sdu")
    monkeypatch.setattr(main, "get_llm_settings", lambda *a: None)
    monkeypatch.setattr(llm, "resolve_llm_config", lambda *a, **k: llm.sdu_llm_config())
    monkeypatch.setattr(main, "resolve_llm_config", lambda *a, **k: llm.sdu_llm_config())
    response = client.get("/settings/llm", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "sdu"
    assert data["chat_model"] == llm.SDU_DEFAULT_MODEL
    assert data["active"] == data["student_model"] == {"provider": "sdu", "model": llm.SDU_DEFAULT_MODEL}
    assert data["sdu_models"][0]["id"] == llm.SDU_DEFAULT_MODEL
    assert KEY not in response.text


def test_unconfigured_sdu_is_not_offered_and_cannot_be_saved(client, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_llm_settings", lambda *a: None)
    assert client.get("/settings/llm", headers=auth_headers).json()["sdu_models"] == []
    response = client.put("/settings/llm", headers=auth_headers, json={"provider": "sdu"})
    assert response.status_code == 400


def test_saving_sdu_uses_the_server_model(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    monkeypatch.setattr(main, "get_llm_settings", lambda *a: None)
    saved = {}
    monkeypatch.setattr(main, "upsert_llm_settings", lambda *a, **kw: saved.update(kw))
    response = client.put("/settings/llm", headers=auth_headers, json={"provider": "sdu"})
    assert response.status_code == 200
    assert saved["provider"] == "sdu" and saved["chat_model"] == llm.SDU_DEFAULT_MODEL
    assert KEY not in response.text


def test_sdu_settings_do_not_override_the_server_model(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    body = {"provider": "sdu", "chat_model": "arbitrary-model"}
    assert client.put("/settings/llm", headers=auth_headers, json=body).status_code == 400


def test_a_key_sent_from_the_browser_is_never_stored(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    monkeypatch.setattr(main, "get_llm_settings", lambda *a: None)
    saved = {}
    monkeypatch.setattr(main, "upsert_llm_settings", lambda *a, **kw: saved.update(kw))
    client.put("/settings/llm", headers=auth_headers, json={"provider": "sdu", "api_key": "key-from-browser"})
    assert "key-from-browser" not in str(saved)


def test_sdu_connection_test_never_succeeds_using_a_local_fallback(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    _fake_client(monkeypatch, [_Resp(status=503, text="unavailable")], [])
    monkeypatch.setattr(llm, "_generate_ollama", lambda *a, **kw: pytest.fail("connection test must contact SDU"))
    response = client.post("/settings/llm/test", headers=auth_headers, json={"provider": "sdu"})
    assert response.status_code == 502


def test_sdu_connection_test_reports_deepseek_and_uses_server_key(client, auth_headers, monkeypatch):
    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    captured = []
    _fake_client(monkeypatch, [_Resp(events=OK)], captured)
    response = client.post("/settings/llm/test", headers=auth_headers, json={"provider": "sdu"})
    assert response.status_code == 200
    assert response.json()["model"] == llm.SDU_DEFAULT_MODEL
    assert captured[0]["headers"]["Authorization"] == f"Bearer {KEY}"
    assert KEY not in response.text


def test_teacher_using_sdu_does_not_get_an_unrelated_local_gpu_alarm(client, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "resolve_llm_config", lambda *a, **kw: llm.LlmConfig("sdu", llm.SDU_DEFAULT_MODEL, KEY))
    monkeypatch.setattr(main.gpu_health, "check", lambda *a: pytest.fail("SDU does not use our GPU"))
    response = client.get("/runtime/health", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == {"status": "remote", "degraded": False}


def test_students_using_sdu_do_not_get_an_unrelated_local_gpu_alarm(client, monkeypatch):
    from app.auth import create_student_session

    monkeypatch.setenv("SDU_AI_API_KEY", KEY)
    monkeypatch.setenv("LLM_PROVIDER_STUDENT", "sdu")
    monkeypatch.setattr(main.gpu_health, "check", lambda *a: pytest.fail("SDU does not use our GPU"))
    token = create_student_session(88, _settings())
    response = client.get("/student/runtime/health", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json() == {"status": "remote", "degraded": False}
