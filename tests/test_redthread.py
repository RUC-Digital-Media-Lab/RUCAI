"""Rød tråd (beta): the teacher checks the reading before anything is analysed,
and the whole analysis runs on SDU's model."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import redthread


BLOCKS = [
    {"id": 1, "name": "09/11: Introduktion", "description": "Hvad er nyhedsinfluencere?", "document_ids": [10]},
    {"id": 2, "name": "12/11: Læseferie", "description": "", "document_ids": []},
    {"id": 3, "name": "23/11: Epistemisk autoritet", "description": "Influencere som autoriteter.", "document_ids": [11]},
    {"id": 4, "name": "Portfolioeksamen", "description": "Aflevering af portfolio.", "document_ids": []},
]

PROPOSAL = {
    "goals": ["Viden om nyhedsinfluencere", "Analysere epistemisk autoritet"],
    "goals_explicit": True,
    "exam": "Portfolio med tre opgaver.",
    "sessions": [
        {"id": 1, "kind": "teaching", "reason": "undervisning"},
        {"id": 2, "kind": "reading_break", "reason": "læseferie"},
        {"id": 3, "kind": "teaching", "reason": "undervisning"},
        {"id": 4, "kind": "exam", "reason": "eksamen"},
    ],
}


def test_proposal_leaves_out_reading_break_and_exam():
    setup = redthread.propose_setup(None, {"title": "K", "description": "d"}, BLOCKS, "da",
                                    ask=lambda p, s: json.dumps(PROPOSAL))
    included = {s["id"]: s["include"] for s in setup["sessions"]}
    assert included == {1: True, 2: False, 3: True, 4: False}
    assert setup["approved"] is False
    assert setup["goals"] == PROPOSAL["goals"]


def test_a_new_session_takes_the_approval_back():
    setup = redthread.clean_setup(PROPOSAL, BLOCKS, "da", approved=True)
    blocks = BLOCKS + [{"id": 5, "name": "Ny kursusgang", "description": "", "document_ids": []}]
    merged = redthread.merge_with_blocks(setup, blocks)
    assert merged["approved"] is False
    assert merged["sessions"][-1] == {"id": 5, "name": "Ny kursusgang", "kind": "teaching",
                                      "include": True, "reason": "", "new": True}
    # A deleted session simply goes; a renamed one takes its new name.
    renamed = [dict(BLOCKS[0], name="Intro (ny titel)")]
    merged = redthread.merge_with_blocks(setup, renamed)
    assert [s["name"] for s in merged["sessions"]] == ["Intro (ny titel)"]
    assert merged["approved"] is True


def test_json_is_found_in_fenced_or_chatty_answers():
    assert redthread.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert redthread.parse_json('Her er svaret: {"a": 2} Håber det hjælper') == {"a": 2}
    with pytest.raises(ValueError):
        redthread.parse_json("ingen json")


def test_ask_json_retries_once_then_gives_up():
    answers = iter(["vrøvl", '{"ok": true}'])
    assert redthread.ask_json("p", None, ask=lambda p, s: next(answers)) == {"ok": True}
    with pytest.raises(redthread.RedThreadError):
        redthread.ask_json("p", None, ask=lambda p, s: "vrøvl")


def test_session_result_drops_unknown_goals_and_levels():
    raw = {"goals": [{"goal": "G1", "level": "clear", "evidence": "slides"},
                     {"goal": "G9", "level": "clear"},
                     {"goal": "G2", "level": "great"},
                     {"goal": "G1", "level": "partial"}],
           "concepts": ["framing"], "description_vs_material": [], "summary": "s"}
    result = redthread.clean_session_result(raw, goal_count=2, names=["Slides 1"])
    assert result["goals"] == [{"goal": 1, "level": "clear", "evidence": "slides"},
                               {"goal": 2, "level": "partial", "evidence": ""}]
    assert result["material"] == ["Slides 1"]


def test_material_reads_slides_whole_and_samples_readings():
    docs = {10: {"filename": "Slides_uge1.pdf", "is_slides": True},
            11: {"filename": "Tekst.pdf", "is_slides": False}}
    block = {"description": "Beskrivelse", "document_ids": [10, 11]}
    plan = {"items": [{"label": "Kapitel 3", "role": "litteratur"}]}
    text, names = redthread.session_material(
        block, docs, plan,
        read_text=lambda doc_id, limit: "SLIDETEKST",
        sample=lambda doc_id: ["uddrag a", "uddrag b"],
    )
    assert "SLIDES «Slides_uge1.pdf»:\nSLIDETEKST" in text
    assert "READING «Tekst.pdf» (excerpts):\nuddrag a" in text
    assert "[litteratur] Kapitel 3" in text
    assert names == ["Slides_uge1.pdf", "Tekst.pdf"]


def test_analyse_runs_one_call_per_session_and_one_for_the_course():
    setup = redthread.clean_setup(PROPOSAL, BLOCKS, "da", approved=True)
    prompts = []

    def ask(prompt, settings):
        prompts.append(prompt)
        if "SESSIONS IN ORDER" in prompt:
            return json.dumps({"overview": "o", "goal_gaps": [{"goal": "G2", "note": "n"}],
                               "bridges": [{"session": 3, "sentence": "Vi bygger videre på uge 1."},
                                           {"session": 99, "sentence": "ukendt"}]})
        return json.dumps({"summary": "s", "goals": [{"goal": "G1", "level": "clear", "evidence": "e"}]})

    progress = []
    sessions = [b for b in BLOCKS if b["id"] in (1, 3)]
    result = redthread.analyse(None, setup, sessions, lambda b: ("materiale", []), progress.append, ask=ask)
    assert len(prompts) == 3
    assert "Earlier sessions: 09/11: Introduktion" in prompts[1]
    assert result["course"]["goal_gaps"] == [{"goal": 2, "note": "n"}]
    assert result["course"]["bridges"] == [{"session": 3, "sentence": "Vi bygger videre på uge 1."}]
    assert progress[-1] == {"done": 2, "total": 3, "current": "course"}


def test_stale_run_is_reported_as_stopped():
    old = datetime.now(timezone.utc) - timedelta(hours=1)
    assert redthread.is_stale({"status": "running", "updated_at": old})
    assert not redthread.is_stale({"status": "done", "updated_at": old})


def test_sdu_failure_never_falls_back_to_the_local_model(monkeypatch):
    seen = {}

    def fake_generate(prompt, settings, config, max_tokens=None, messages=None, *, allow_fallback=True):
        seen["allow_fallback"] = allow_fallback
        seen["provider"] = config.provider
        return "{}"

    monkeypatch.setenv("SDU_AI_API_KEY", "k")
    monkeypatch.setattr(redthread, "generate_with_config", fake_generate)
    redthread._ask("p", None)
    assert seen == {"allow_fallback": False, "provider": "sdu"}


# ---- API ---------------------------------------------------------------------------

def _course(workspace_type: str = "teaching") -> dict:
    return {"id": 46, "owner_username": "frede", "title": "Nyhedsinfluencere", "description": "Læringsmål: ...",
            "is_active": True, "is_locked": False, "created_at": "2026-11-01T00:00:00+00:00",
            "workspace_type": workspace_type}


@pytest.fixture
def store(monkeypatch):
    state = {"setup": None, "status": "none", "progress": None, "result": None, "error": None, "updated_at": None}
    monkeypatch.setenv("REDTHREAD_BETA", "on")
    monkeypatch.setenv("SDU_AI_API_KEY", "k")
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: BLOCKS)
    monkeypatch.setattr(main, "get_redthread", lambda conn, course_id, **kwargs: dict(state))
    monkeypatch.setattr(main, "save_redthread_setup", lambda conn, course_id, setup: state.update(setup=setup))

    def set_state(conn, course_id, status, *, progress=None, result=None, error=None, keep_result=True):
        state.update(status=status, progress=progress, error=error)
        if result is not None:
            state["result"] = result

    monkeypatch.setattr(main, "set_redthread_state", set_state)
    return state


def test_off_without_the_flag(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.delenv("REDTHREAD_BETA", raising=False)
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    assert client.get("/redthread", headers=auth_headers).json() == {"enabled": False}
    assert client.post("/redthread/prepare", json={}, headers=auth_headers).status_code == 404


def test_not_for_supervision(client: TestClient, auth_headers, store, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course("supervision"))
    assert client.get("/redthread", headers=auth_headers).json() == {"enabled": False}
    assert client.post("/redthread/run", headers=auth_headers).status_code == 400


def test_run_needs_an_approved_setup(client: TestClient, auth_headers, store, monkeypatch):
    monkeypatch.setattr(redthread, "_ask", lambda p, s: json.dumps(PROPOSAL))
    resp = client.post("/redthread/prepare", json={"language": "da"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["setup"]["approved"] is False
    assert client.post("/redthread/run", headers=auth_headers).status_code == 409


def test_teacher_approves_and_the_run_starts(client: TestClient, auth_headers, store, monkeypatch):
    started = {}
    monkeypatch.setattr(main, "Thread", lambda target, args, daemon: type(
        "T", (), {"start": lambda self: started.update(args=args)})())
    body = {"goals": ["Mål 1", " "], "exam": "Portfolio", "language": "da",
            "sessions": [{"id": 1, "include": True}, {"id": 2, "include": False, "kind": "reading_break"},
                         {"id": 3, "include": True}, {"id": 4, "include": False, "kind": "exam"}]}
    resp = client.put("/redthread/setup", json=body, headers=auth_headers)
    assert resp.status_code == 200
    setup = resp.json()["setup"]
    assert setup["approved"] is True and setup["goals"] == ["Mål 1"]
    resp = client.post("/redthread/run", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "running"
    assert resp.json()["progress"] == {"done": 0, "total": 3, "current": ""}
    assert started["args"][1] == "frede" and started["args"][2] == 46


def test_setup_without_goals_is_refused(client: TestClient, auth_headers, store):
    body = {"goals": [], "sessions": [{"id": 1, "include": True}]}
    assert client.put("/redthread/setup", json=body, headers=auth_headers).status_code == 400


def test_running_analysis_blocks_setup_changes(client: TestClient, auth_headers, store):
    store.update(status="running", updated_at=datetime.now(timezone.utc))
    body = {"goals": ["Nyt mål"], "sessions": [{"id": 1, "include": True}]}
    assert client.put("/redthread/setup", json=body, headers=auth_headers).status_code == 409
    assert store["setup"] is None


def test_preparation_does_not_overwrite_a_run_started_while_waiting_for_sdu(
    client: TestClient, auth_headers, store, monkeypatch,
):
    def propose(settings, course, blocks, language):
        store.update(status="running", updated_at=datetime.now(timezone.utc))
        return redthread.clean_setup(PROPOSAL, blocks, language, approved=False)

    monkeypatch.setattr(redthread, "propose_setup", propose)
    assert client.post("/redthread/prepare", json={}, headers=auth_headers).status_code == 409
    assert store["setup"] is None


def test_running_analysis_cannot_start_twice(client: TestClient, auth_headers, store):
    store.update(setup=redthread.clean_setup(PROPOSAL, BLOCKS, "da", approved=True),
                 status="running", updated_at=datetime.now(timezone.utc))
    assert client.post("/redthread/run", headers=auth_headers).status_code == 409


def test_deleted_selected_sessions_require_a_new_selection(client: TestClient, auth_headers, store, monkeypatch):
    store["setup"] = redthread.clean_setup(PROPOSAL, BLOCKS, "da", approved=True)
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: [BLOCKS[1], BLOCKS[3]])
    assert client.post("/redthread/run", headers=auth_headers).status_code == 400
    assert store["status"] == "none"


def test_thread_start_failure_does_not_leave_the_analysis_running(
    client: TestClient, auth_headers, store, monkeypatch,
):
    store["setup"] = redthread.clean_setup(PROPOSAL, BLOCKS, "da", approved=True)

    class BrokenThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("no worker available")

    monkeypatch.setattr(main, "Thread", BrokenThread)
    assert client.post("/redthread/run", headers=auth_headers).status_code == 503
    assert store["status"] == "failed"


def test_background_failure_preserves_result_and_restores_usage_context(client, store, monkeypatch):
    store["result"] = {"overview": "Tidligere resultat"}
    monkeypatch.setattr(main, "list_documents_for_course", lambda conn, course_id: [])
    monkeypatch.setattr(main, "list_course_plan", lambda conn, course_id: {})

    def fail(*args, **kwargs):
        assert main.usage_meter.current_user.get() == "teacher"
        raise redthread.RedThreadError("SDU unavailable")

    monkeypatch.setattr(redthread, "analyse", fail)
    token = main.usage_meter.current_user.set("previous")
    try:
        main._run_redthread(None, "teacher", 46, PROPOSAL, _course())
        assert main.usage_meter.current_user.get() == "previous"
    finally:
        main.usage_meter.current_user.reset(token)
    assert store["status"] == "failed"
    assert store["error"] == "SDU unavailable"
    assert store["result"] == {"overview": "Tidligere resultat"}


def test_state_lock_uses_the_course_even_before_an_analysis_exists():
    from app.db import get_redthread

    class Cursor:
        def __init__(self):
            self.statements = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params):
            self.statements.append((query, params))

        def fetchone(self):
            return None

    cursor = Cursor()
    connection = type("Connection", (), {"cursor": lambda self: cursor})()
    assert get_redthread(connection, 46, for_update=True)["status"] == "none"
    assert "FROM courses" in cursor.statements[0][0]
    assert "FOR UPDATE" in cursor.statements[0][0]
    assert cursor.statements[0][1] == (46,)
