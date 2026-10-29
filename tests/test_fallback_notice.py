"""When SDU is down, Gemma answers -- and the page says so. On 2026-10-22 SDU
returned 503 for an evening and a teacher only learned that the answers came
from Gemma by asking."""

import pytest

import app.llm as llm
import app.main as main
from tests.test_student_privacy import _student, _window

SDU = llm.LlmConfig(provider="sdu", model="deepseek-ai/DeepSeek-V4.1-Flash-1017", api_key="uci-test")


@pytest.fixture(autouse=True)
def _fallback_on(monkeypatch):
    monkeypatch.setenv("SDU_AI_FALLBACK", "on")


def _sdu_down(monkeypatch):
    def down(*a, **k):
        raise llm.RemoteUnavailable("SDU's AI service is unavailable (503).")
    monkeypatch.setattr(llm, "_generate_sdu", down)
    monkeypatch.setattr(llm, "_generate_ollama", lambda *a, **k: "Svar fra Gemma [1]")


def test_a_student_answer_from_the_stand_in_is_marked(monkeypatch):
    _window(monkeypatch)
    monkeypatch.setattr(main, "chat_with_config", llm.chat_with_config)
    monkeypatch.setattr(main, "_student_llm_config", lambda *a, **k: SDU)
    _sdu_down(monkeypatch)
    r = _student().post("/student/chat", json={"message": "Hvad er framing?"})
    assert r.status_code == 200 and r.json()["answer"] == "Svar fra Gemma [1]"
    assert r.headers["X-RUCAI-Answered-By"] == "fallback"


def test_an_answer_from_sdu_is_marked_so_the_notice_goes_away(monkeypatch):
    _window(monkeypatch)
    monkeypatch.setattr(main, "chat_with_config", llm.chat_with_config)
    monkeypatch.setattr(main, "_student_llm_config", lambda *a, **k: SDU)
    monkeypatch.setattr(llm, "_generate_sdu", lambda *a, **k: "Svar fra DeepSeek [1]")
    r = _student().post("/student/chat", json={"message": "Hvad er framing?"})
    assert r.headers["X-RUCAI-Answered-By"] == "sdu"


def test_someone_who_chose_gemma_is_not_told_it_is_a_stand_in(monkeypatch):
    _window(monkeypatch)
    monkeypatch.setattr(main, "chat_with_config", llm.chat_with_config)
    monkeypatch.setattr(main, "_student_llm_config", lambda *a, **k: llm.LlmConfig(provider="ollama", model="gemma4:12b"))
    monkeypatch.setattr(llm, "_generate_ollama", lambda *a, **k: "Svar [1]")
    r = _student().post("/student/chat", json={"message": "Hvad er framing?"})
    assert "X-RUCAI-Answered-By" not in r.headers


def test_both_pages_show_the_notice_in_both_languages():
    from pathlib import Path

    for page in ("teacher", "student"):
        html = Path(f"app/web/{page}.html").read_text(encoding="utf-8")
        assert 'id="fallbackNotice"' in html and "X-RUCAI-Answered-By" in html
        assert "DeepSeek-modellen hos SDU er desværre utilgængelig" in html
        assert "the DeepSeek model at SDU is unfortunately unavailable" in html


def test_pages_are_never_served_from_a_stale_cache(client):
    r = client.get("/")
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["cache-control"] == "no-cache"
