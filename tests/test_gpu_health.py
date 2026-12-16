"""RUCAI says so when the model has fallen off the graphics card.

After a driver update Ollama ran on the CPU for days without a word, and an
answer took five minutes. These tests hold the two ways we notice now: what
Ollama says about where each model sits, and how fast the last answer came.
"""

import pytest
from fastapi.testclient import TestClient

import app.gpu_health as gpu
import app.main as main


@pytest.fixture(autouse=True)
def fresh():
    gpu.reset()
    yield
    gpu.reset()


def _ollama_reports(monkeypatch, models):
    monkeypatch.setattr(gpu, "_loaded_models", lambda base_url: models)


def _model(name, size, vram):
    return {"name": name, "size": size, "size_vram": vram}


def test_a_model_in_video_memory_is_fine(monkeypatch):
    _ollama_reports(monkeypatch, [_model("gemma4:12b", 9_000, 9_000), _model("bge-m3", 600, 600)])
    result = gpu.check("http://x")
    assert result["status"] == "ok"
    assert result["degraded"] is False


def test_a_model_with_nothing_in_video_memory_is_on_the_cpu(monkeypatch):
    """This is what the driver mismatch looked like."""
    _ollama_reports(monkeypatch, [_model("gemma4:12b", 9_000, 0)])
    result = gpu.check("http://x")
    assert result["status"] == "cpu"
    assert result["degraded"] is True
    assert result["models_off_gpu"] == ["gemma4:12b"]


def test_a_model_half_in_video_memory_runs_at_cpu_pace(monkeypatch):
    _ollama_reports(monkeypatch, [_model("gemma4:26b", 18_000, 9_000)])
    assert gpu.check("http://x")["status"] == "partial"


def test_cpu_outranks_partial(monkeypatch):
    _ollama_reports(monkeypatch, [_model("a", 100, 50), _model("b", 100, 0)])
    assert gpu.check("http://x")["status"] == "cpu"


def test_a_slow_answer_is_noticed_even_when_ollama_looks_fine(monkeypatch):
    """A cold server has nothing loaded, and other faults are slow too."""
    _ollama_reports(monkeypatch, [])
    gpu.record_generation(300, 120 * 1e9)  # 2.5 tokens per second
    result = gpu.check("http://x")
    assert result["status"] == "slow"
    assert result["tokens_per_second"] == 2.5


def test_a_normal_answer_is_not_slow(monkeypatch):
    _ollama_reports(monkeypatch, [])
    gpu.record_generation(400, 4.5 * 1e9)  # about 90 per second, as on the 4090
    assert gpu.check("http://x")["status"] == "ok"


def test_a_fast_answer_clears_an_earlier_slow_one(monkeypatch):
    """Once the server is fixed the notice must go, not linger."""
    _ollama_reports(monkeypatch, [])
    gpu.record_generation(300, 120 * 1e9)
    gpu.record_generation(400, 4.5 * 1e9)
    assert gpu.check("http://x")["status"] == "ok"


def test_a_very_short_answer_says_nothing_about_speed(monkeypatch):
    _ollama_reports(monkeypatch, [])
    gpu.record_generation(5, 3 * 1e9)
    assert gpu.check("http://x")["tokens_per_second"] is None


def test_an_old_slow_measurement_is_forgotten(monkeypatch):
    _ollama_reports(monkeypatch, [])
    gpu.record_generation(300, 120 * 1e9)
    real = gpu.time.monotonic
    monkeypatch.setattr(gpu.time, "monotonic", lambda: real() + 21 * 60)
    assert gpu.check("http://x")["status"] == "ok"


def test_ollama_out_of_reach_is_unknown_not_an_alarm(monkeypatch):
    """The chat reports a dead connection itself; this must not guess."""
    _ollama_reports(monkeypatch, None)
    result = gpu.check("http://x")
    assert result["status"] == "unknown"
    assert result["degraded"] is False


def test_the_real_ollama_call_survives_a_dead_server():
    assert gpu._loaded_models("http://127.0.0.1:9") is None


def test_the_teacher_page_can_ask(client: TestClient, auth_headers, monkeypatch):
    _ollama_reports(monkeypatch, [_model("gemma4:12b", 9_000, 0)])
    resp = client.get("/runtime/health", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "cpu"


def test_it_is_not_public(client: TestClient):
    client.cookies.clear()
    assert client.get("/runtime/health").status_code == 401
    assert client.get("/student/runtime/health").status_code == 401


def test_a_student_window_can_ask(client: TestClient, monkeypatch):
    from app.auth import hash_password

    hashed = hash_password("pw1234")
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: {
        "id": 88, "name": "Hold A", "instance_code": "ABC234XY",
        "password_hash": hashed, "is_active": True,
    })
    login = client.post("/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"})
    assert login.status_code == 200
    _ollama_reports(monkeypatch, [_model("gemma4:12b", 9_000, 0)])
    # Production enforces HTTPS cookies; this HTTP test uses the supported
    # bearer token so its result is independent of the server's .env.
    resp = client.get("/student/runtime/health", headers={"Authorization": f"Bearer {login.json()['token']}"})
    assert resp.status_code == 200
    assert resp.json()["degraded"] is True
