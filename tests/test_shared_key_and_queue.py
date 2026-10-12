"""Only an administrator changes the shared OpenRouter key; and a student
waiting for the model is told their place in line."""

from fastapi.testclient import TestClient

import app.main as main
from app import usage


def _not_admin(monkeypatch):
    monkeypatch.setenv("RUCAI_ADMINS", "someone_else")
    monkeypatch.setattr(main, "get_llm_settings", lambda conn, username=None: {"api_key_encrypted": "x", "api_key_hint": "sk-…b73e"})
    saved = {}
    monkeypatch.setattr(main, "upsert_llm_settings", lambda *a, **k: saved.update(k) or {})
    monkeypatch.setattr(main, "clear_llm_api_key", lambda conn: saved.update(cleared=True))
    return saved


def test_a_teacher_can_choose_a_model_without_touching_the_key(client: TestClient, auth_headers, monkeypatch):
    saved = _not_admin(monkeypatch)
    resp = client.put("/settings/llm", headers=auth_headers, json={"provider": "openrouter", "chat_model": "deepseek/deepseek-v4-flash-0731"})
    assert resp.status_code == 200
    assert not saved.get("replace_key")


def test_only_an_administrator_can_replace_the_shared_key(client: TestClient, auth_headers, monkeypatch):
    saved = _not_admin(monkeypatch)
    resp = client.put("/settings/llm", headers=auth_headers, json={"provider": "openrouter", "chat_model": "x", "api_key": "sk-or-v1-abc"})
    assert resp.status_code == 403
    assert "replace_key" not in saved


def test_only_an_administrator_can_remove_the_shared_key(client: TestClient, auth_headers, monkeypatch):
    saved = _not_admin(monkeypatch)
    assert client.delete("/settings/llm/key", headers=auth_headers).status_code == 403
    assert "cleared" not in saved


def test_the_page_is_told_who_may_manage_the_key(client: TestClient, auth_headers, monkeypatch):
    _not_admin(monkeypatch)
    assert client.get("/settings/llm", headers=auth_headers).json()["can_manage_key"] is False
    monkeypatch.setenv("RUCAI_ADMINS", "frede, anden")
    assert client.get("/settings/llm", headers=auth_headers).json()["can_manage_key"] is True


def test_no_administrators_configured_means_no_one_changes_the_key(monkeypatch):
    monkeypatch.delenv("RUCAI_ADMINS", raising=False)
    assert main._is_admin("frede") is False


# ---- the queue ----------------------------------------------------------------

def _clear_queue():
    with usage._lock:
        usage._queue.clear()
        usage._progress.clear()


def test_place_in_line_counts_the_questions_ahead(monkeypatch):
    _clear_queue()
    monkeypatch.delenv("RUCAI_OLLAMA_SLOTS", raising=False)
    first = usage.enqueue_local("student:1:a")
    usage.begin("student:1:a")
    usage.tick("student:1:a", 3)  # its answer is arriving
    usage.enqueue_local("frede")
    usage.enqueue_local("student:1:b")
    usage.enqueue_local("student:2:c")
    assert usage.queue_position("student:2:c") == {"waiting": True, "ahead": 3, "answering": False}
    assert usage.queue_position("student:1:a")["answering"] is True
    usage.dequeue_local(first)
    assert usage.queue_position("student:2:c")["ahead"] == 2
    _clear_queue()


def test_questions_answered_at_the_same_time_are_not_counted_as_waiting(monkeypatch):
    _clear_queue()
    monkeypatch.setenv("RUCAI_OLLAMA_SLOTS", "4")
    for who in ("a", "b", "c", "d", "e"):
        usage.enqueue_local(who)
    assert usage.queue_position("d")["ahead"] == 0, "the fourth is among the four being answered"
    assert usage.queue_position("e")["ahead"] == 1
    _clear_queue()


def test_someone_not_in_line_is_not_waiting():
    _clear_queue()
    assert usage.queue_position("student:9:z") == {"waiting": False, "ahead": 0, "answering": False}


def test_the_queue_endpoint_needs_a_student_login(client: TestClient):
    assert client.get("/student/queue").status_code == 401


def test_a_finished_or_failed_generation_leaves_the_line(monkeypatch):
    """The ticket is given back in a finally, so a model error cannot leave a
    ghost in the line that every later student would count."""
    from app import llm
    from app.config import Settings
    import httpx

    _clear_queue()

    class Broken:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, *a, **k):
            raise httpx.ConnectError("down")

    monkeypatch.setattr(llm.httpx, "Client", Broken)
    settings = Settings(
        data_root=None, upload_root=None, db_host="", db_port=0, db_name="", db_user="", db_password="",
        ollama_base_url="http://x", embed_model="", chat_model="m", auth_username="", auth_password="",
        auth_users_file=None, auth_ttl_seconds=1,
    )
    try:
        llm.generate_with_config("P", settings, llm.LlmConfig(provider="ollama", model="m"))
    except llm.LlmError:
        pass
    assert usage._queue == []
