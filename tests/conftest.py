from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings


@pytest.fixture(autouse=True)
def _isolate_model_provider_from_local_dotenv(monkeypatch):
    # Auth and accounting can load .env independently of main.load_settings.
    # A developer's active SDU connection must never affect offline tests.
    for name in ("LLM_PROVIDER", "LLM_PROVIDER_STUDENT", "LLM_PROVIDER_INTERVIEWTEST",
                 "LLM_PROVIDER_ARTIKELTEST", "SDU_AI_API_KEY", "SDU_AI_MODEL",
                 "SDU_AI_BASE_URL", "SDU_AI_REASONING_EFFORT", "SDU_AI_FALLBACK"):
        monkeypatch.setenv(name, "")


@pytest.fixture(autouse=True)
def _no_usage_rows_in_a_real_database(monkeypatch):
    """Token accounting writes a row per generation through its own database
    connection. Run on the server, the test suite used to leave its fake
    tokens in the live usage figures."""
    from app import usage

    monkeypatch.setattr(usage, "_persist", lambda *a, **k: None)


class DummyConn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def commit(self):
        return None


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    settings = Settings(
        data_root=tmp_path / "data",
        upload_root=tmp_path / "uploads",
        db_host="localhost",
        db_port=5432,
        db_name="test",
        db_user="test",
        db_password="test",
        ollama_base_url="http://localhost:11434",
        embed_model="bge-m3",
        chat_model="gemma3",
        auth_username="frede",
        auth_password="secret",
        auth_users_file=tmp_path / "auth_users.json",
        auth_ttl_seconds=3600,
    )

    monkeypatch.setattr(main, "load_settings", lambda: settings)
    monkeypatch.setattr(main, "ensure_data_dirs", lambda _settings: None)
    monkeypatch.setattr(main, "ensure_schema", lambda _settings: None)
    monkeypatch.setattr(main, "get_connection", lambda _settings: DummyConn())
    # Every window is always open unless a test says otherwise -- the same
    # default a real window has before its teacher sets opening hours.
    monkeypatch.setattr(main, "get_instance_opening_hours", lambda conn, instance_id: None)
    monkeypatch.setattr(main, "opening_hours_for_owner", lambda conn, owner: {})
    # A window has no bots of its own unless a test gives it some: the plain
    # course chat every window was before roles.
    monkeypatch.setattr(main, "list_instance_roles", lambda conn, instance_id: [])
    # Nothing switched off in the students' system prompt, and not locked.
    monkeypatch.setattr(main, "get_course_prompt_settings", lambda conn, course_id: {"parts_off": [], "approved_prompt": None})
    monkeypatch.setattr(main, "set_course_prompt_settings", lambda conn, course_id, **kw: None)
    # An empty library with nothing on its way in, unless a test fills it:
    # every upload has room.
    monkeypatch.setattr(main, "library_documents", lambda conn, owner: [])
    monkeypatch.setattr(main, "count_pending_ingest_jobs", lambda conn, owner: 0)
    monkeypatch.setattr(main, "role_names_for_owner", lambda conn, owner: {})
    monkeypatch.setattr(main, "instance_ids_with_saved_password", lambda conn, owner: set())
    # A course is the teacher's own and shared with nobody, unless a test
    # says otherwise.
    monkeypatch.setattr(main, "course_access_role", lambda conn, course_id, username: None)
    monkeypatch.setattr(main, "shared_courses_owned", lambda conn, username: [])
    monkeypatch.setattr(main, "get_instance_role", lambda conn, instance_id, role_id: None)
    monkeypatch.setattr(main, "get_student_conversation_role", lambda conn, instance_id, conversation_id: None)
    monkeypatch.setattr(main, "create_instance_roles", lambda conn, instance_id, roles: [])
    # No session description unless a test supplies one, which is what a block
    # looks like before its teacher pastes anything into it.
    monkeypatch.setattr(main, "get_block", lambda conn, block_id, course_id: None)
    # A supervision project starts with no saved starter packages or feedback.
    monkeypatch.setattr(main, "list_supervision_notes", lambda conn, course_id, kind=None: [])
    monkeypatch.setattr(main, "create_supervision_note", lambda conn, course_id, kind, content, **kw: {"id": 1, "kind": kind})

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers(client: TestClient):
    resp = client.post("/auth/login", json={"username": "frede", "password": "secret"})
    assert resp.status_code == 200
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}
