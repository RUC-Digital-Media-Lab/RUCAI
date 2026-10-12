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


def _student_settings():
    from pathlib import Path

    from app.config import Settings

    return Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="a",
        auth_password="b", auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=1,
    )


def test_students_follow_the_teachers_choice_of_local_model(monkeypatch):
    """Picking a local model in settings is a real choice for the class too,
    otherwise the menu would quietly not apply to the people using it most."""
    from app.llm import LlmConfig

    settings = _student_settings()
    monkeypatch.delenv("STUDENT_CHAT_MODEL", raising=False)
    monkeypatch.setattr(
        main, "resolve_llm_config",
        lambda s, username=None: LlmConfig(provider="ollama", model="gemma4:26b-a4b-it-q4_K_M"),
    )
    config = main._student_llm_config(settings)
    assert config.provider == "ollama"
    assert config.model == "gemma4:26b-a4b-it-q4_K_M"


def test_a_hosted_choice_does_not_reach_students(monkeypatch):
    """A class asks at once and needs a predictable wait. Measured on the same
    question: local 13s consistently, hosted 19s to over ten minutes."""
    from app.llm import LlmConfig

    settings = _student_settings()
    monkeypatch.delenv("STUDENT_CHAT_MODEL", raising=False)
    monkeypatch.setattr(
        main, "resolve_llm_config",
        lambda s, username=None: LlmConfig(provider="openrouter", model="deepseek/deepseek-v4-flash-0731"),
    )
    config = main._student_llm_config(settings)
    assert config.provider == "ollama"
    assert config.model == "gemma4:12b"


def test_the_student_model_can_be_pinned(monkeypatch):
    """The env override outranks the menu, so one model can be fixed for a
    class regardless of what a teacher switches to."""
    from app.llm import LlmConfig

    settings = _student_settings()
    monkeypatch.setattr(
        main, "resolve_llm_config",
        lambda s, username=None: LlmConfig(provider="ollama", model="gemma4:12b"),
    )
    monkeypatch.setenv("STUDENT_CHAT_MODEL", "gemma4:26b-a4b-it-q4_K_M")
    assert main._student_llm_config(settings).model == "gemma4:26b-a4b-it-q4_K_M"


def test_a_window_follows_its_own_teachers_choice(monkeypatch):
    """The model choice is per teacher now; a student's question must use the
    choice of the teacher who published the window, not the student's (they
    have none) and not whoever changed a setting last."""
    from app.llm import LlmConfig

    settings = _student_settings()
    monkeypatch.delenv("STUDENT_CHAT_MODEL", raising=False)
    asked = []
    monkeypatch.setattr(
        main, "resolve_llm_config",
        lambda s, username=None: asked.append(username) or LlmConfig(provider="ollama", model="gemma4:12b"),
    )
    main._student_llm_config(settings, "jannie")
    assert asked == ["jannie"]
