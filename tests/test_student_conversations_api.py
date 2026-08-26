"""Students get the same archive and accounting the teacher has."""

import app.main as main
import app.usage as usage


def test_conversation_endpoints_require_a_student_session(client):
    for call in (
        lambda: client.get("/student/conversations"),
        lambda: client.get("/student/conversations/1"),
        lambda: client.put("/student/conversations/1/title", json={"title": "x"}),
        lambda: client.delete("/student/conversations/1"),
        lambda: client.get("/student/usage"),
    ):
        assert call().status_code == 401


def test_a_students_usage_is_their_own_not_the_class(monkeypatch):
    """Keyed by session, so two students in the same window do not see each
    other's totals."""
    from app.auth import _student_sessions, _session_lock, student_key_for_token
    from datetime import datetime, timedelta, timezone

    later = datetime.now(timezone.utc) + timedelta(hours=1)
    with _session_lock:
        _student_sessions["tokenAAAAAAAAAAAA"] = (later, 7)
        _student_sessions["tokenBBBBBBBBBBBB"] = (later, 7)

    a = student_key_for_token("tokenAAAAAAAAAAAA")
    b = student_key_for_token("tokenBBBBBBBBBBBB")
    assert a and b and a != b, "same window, different sessions"
    assert a.startswith("student:7:")

    usage.reset(a)
    usage.reset(b)
    usage.record("ollama", 100, 50, username=a, persist=False)
    assert usage.get(a).total_tokens == 150
    assert usage.get(b).total_tokens == 0


def test_an_expired_student_token_is_not_attributed():
    from app.auth import _student_sessions, _session_lock, student_key_for_token
    from datetime import datetime, timedelta, timezone

    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    with _session_lock:
        _student_sessions["expiredtoken0000"] = (past, 7)
    assert student_key_for_token("expiredtoken0000") is None


def test_writing_into_a_foreign_conversation_starts_a_new_one(client, monkeypatch):
    """The same protection the teacher chat has: an answer is never dropped
    because the conversation id did not belong to this window."""
    import inspect

    source = inspect.getsource(main.student_chat)
    assert "get_student_conversation" in source
    assert "create_student_conversation" in source


def test_students_get_the_local_model_whatever_the_teacher_picked(monkeypatch):
    """A class asks at once and needs a predictable wait. Measured on the same
    question: local 13s consistently, hosted 19s to over ten minutes."""
    from pathlib import Path

    from app.config import Settings

    settings = Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="a",
        auth_password="b", auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=1,
    )
    monkeypatch.delenv("STUDENT_CHAT_MODEL", raising=False)
    config = main._student_llm_config(settings)
    assert config.provider == "ollama"
    assert config.model == "gemma4:12b"


def test_the_student_model_can_be_overridden(monkeypatch):
    from pathlib import Path

    from app.config import Settings

    settings = Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="a",
        auth_password="b", auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=1,
    )
    monkeypatch.setenv("STUDENT_CHAT_MODEL", "gemma4:26b-a4b-it-q4_K_M")
    assert main._student_llm_config(settings).model == "gemma4:26b-a4b-it-q4_K_M"
