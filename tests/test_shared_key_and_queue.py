"""A student waiting for the model is told their place in line. (The shared
OpenRouter key and its administrators went with OpenRouter, 2026-10-23.)"""

from fastapi.testclient import TestClient

import app.main as main
from app import usage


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


# ---- the answer as it is written ----------------------------------------------

def test_a_student_sees_their_own_answer_appear_and_no_one_elses(client: TestClient):
    """The page shows the answer while the model writes it. Keyed by session:
    two students in the same window never see each other's text."""
    from datetime import datetime, timedelta, timezone

    from app.auth import _session_lock, _student_sessions, student_key_for_token

    _clear_queue()
    later = datetime.now(timezone.utc) + timedelta(hours=1)
    with _session_lock:
        _student_sessions["liveAAAAAAAAAAAA"] = (later, 7)
        _student_sessions["liveBBBBBBBBBBBB"] = (later, 7)
    a = student_key_for_token("liveAAAAAAAAAAAA")
    usage.begin(a)
    usage.tick(a, 4, "Kort sagt handler det om")

    mine = client.get("/student/live", headers={"Authorization": "Bearer liveAAAAAAAAAAAA"}).json()
    other = client.get("/student/live", headers={"Authorization": "Bearer liveBBBBBBBBBBBB"}).json()
    assert mine == {"active": True, "text": "Kort sagt handler det om"}
    assert other == {"active": False, "text": ""}
    assert client.get("/student/live").status_code == 401
    usage.end(a)
    _clear_queue()
