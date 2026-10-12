"""The supervisor's PPL feedback tool.

This is the first thing in RUCAI that only exists in supervision, so the tests
guard the boundary as much as the behaviour: it must not appear in a teaching
workspace, and it must not turn into a service that writes the group's text.
"""

from fastapi.testclient import TestClient

import app.main as main
from app.prompts import compose_supervision_feedback_prompt

SOURCES = [
    {"ref": 1, "filename": "ppl.pdf",
     "snippets": [{"filename": "ppl.pdf", "page_start": 4, "content": "Problemorientering betyder …"}]},
]


def _supervision(monkeypatch, workspace_type="supervision"):
    monkeypatch.setattr(
        main, "_active_course_for_request",
        lambda username: {"id": 3, "title": "Projekt", "workspace_type": workspace_type},
    )


def test_it_requires_auth(client: TestClient):
    assert client.post("/supervision/feedback", json={"document_id": 1}).status_code == 401


def test_a_teaching_workspace_has_no_such_tool(client: TestClient, auth_headers, monkeypatch):
    """Feedback on a group's draft is supervision work. Offering it on a taught
    course would be the same category error the vocabulary swap already makes."""
    _supervision(monkeypatch, workspace_type="teaching")
    resp = client.post("/supervision/feedback", json={"document_id": 1}, headers=auth_headers)
    assert resp.status_code == 400
    assert "vejledningsforløb" in resp.json()["detail"]


def test_a_document_from_another_course_is_not_found(client: TestClient, auth_headers, monkeypatch):
    _supervision(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: False)
    resp = client.post("/supervision/feedback", json={"document_id": 99}, headers=auth_headers)
    assert resp.status_code == 404


def test_an_unindexed_draft_says_so_rather_than_guessing(client: TestClient, auth_headers, monkeypatch):
    """Feedback on an empty string would be confident nonsense."""
    _supervision(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: True)
    monkeypatch.setattr(main, "get_document", lambda conn, doc: {"filename": "udkast.pdf"})
    monkeypatch.setattr(main, "read_document_text", lambda conn, doc, **kw: "")
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    resp = client.post("/supervision/feedback", json={"document_id": 1}, headers=auth_headers)
    assert resp.status_code == 409
    assert "indekseret" in resp.json()["detail"]


def test_feedback_is_grounded_in_the_library_not_the_course(client: TestClient, auth_headers, monkeypatch):
    """The retrieval must hit the shared PPL library. Searching the project's
    own documents would feed the group's draft back to them as authority."""
    _supervision(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: True)
    monkeypatch.setattr(main, "get_document", lambda conn, doc: {"display_name": "Problemformulering"})
    monkeypatch.setattr(main, "read_document_text", lambda conn, doc, **kw: "Vores projekt handler om …")
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    searched = {}
    monkeypatch.setattr(
        main, "search_chunks",
        lambda q, s, k, course_id, **kw: (searched.setdefault("course_id", course_id), [{"x": 1}])[1],
    )
    monkeypatch.setattr(main, "select_source_first_contexts", lambda c, **kw: c)
    monkeypatch.setattr(main, "build_grouped_sources", lambda c, **kw: SOURCES)
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: "STYRKER …")

    resp = client.post(
        "/supervision/feedback", json={"document_id": 1}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert searched["course_id"] == 7, "retrieval went somewhere other than the library"
    assert resp.json()["feedback"] == "STYRKER …"
    assert resp.json()["document"]["name"] == "Problemformulering"


def test_the_prompt_forbids_writing_the_students_text():
    """The ban on replacement text is the whole point of the tool, and it has
    to survive anyone editing the prompt later."""
    prompt = compose_supervision_feedback_prompt(
        "Udkast", "Vores problemformulering er …", SOURCES, language="da"
    )
    assert "ALDRIG" in prompt
    assert "omskriver ikke" in prompt
    assert "ingen erstatningstekst" in prompt.lower()
    # The instruction has to come after the draft, or a long document buries it.
    assert prompt.rindex("erstatningstekst") > prompt.rindex("Vores problemformulering")


def test_the_english_prompt_carries_the_same_ban():
    prompt = compose_supervision_feedback_prompt(
        "Draft", "Our problem formulation is …", SOURCES, language="en"
    )
    assert "NEVER" in prompt
    assert "do not rewrite" in prompt
    assert "no replacement text" in prompt


def test_the_supervisors_note_steers_the_reading():
    prompt = compose_supervision_feedback_prompt(
        "Udkast", "tekst", SOURCES, language="da", supervisor_note="Se på tværfagligheden"
    )
    assert "Se på tværfagligheden" in prompt


def _grounded(monkeypatch, searched=None):
    _supervision(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: True)
    monkeypatch.setattr(main, "get_document", lambda conn, doc: {"display_name": "Udkast 2"})
    monkeypatch.setattr(main, "read_document_text", lambda conn, doc, **kw: "Vores analyse …")
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    monkeypatch.setattr(
        main, "search_chunks",
        lambda q, s, k, course_id, **kw: (searched.append(course_id) if searched is not None else None) or [{"x": 1}],
    )
    monkeypatch.setattr(main, "select_source_first_contexts", lambda c, **kw: c)
    monkeypatch.setattr(main, "build_grouped_sources", lambda c, **kw: SOURCES)


def test_feedback_also_reads_the_projects_own_literature(client: TestClient, auth_headers, monkeypatch):
    """Subject feedback needs the project's texts; drafts cannot come back as
    sources because their passages carry the role 'draft'."""
    searched = []
    _grounded(monkeypatch, searched)
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: "UDSPIL")
    resp = client.post("/supervision/feedback", json={"document_id": 1}, headers=auth_headers)
    assert resp.status_code == 200
    assert searched == [7, 3], "the PPL library first, then the project"


def test_the_meeting_and_the_last_feedback_go_into_the_prompt(client: TestClient, auth_headers, monkeypatch):
    _grounded(monkeypatch)
    monkeypatch.setattr(
        main, "get_block",
        lambda conn, block_id, course_id: {"name": "Møde 3: Analyse", "description": "Første analyseafsnit"},
    )
    monkeypatch.setattr(
        main, "list_supervision_notes",
        lambda conn, course_id, kind=None: [
            {"created_at": "2026-09-20T10:00:00", "input_text": "Udkast 1", "content": "Start på teorien."}
        ],
    )
    prompts, saved = [], {}
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: prompts.append(p) or "UDSPIL")
    monkeypatch.setattr(
        main, "create_supervision_note",
        lambda conn, course_id, kind, content, **kw: saved.update(kind=kind, **kw) or {"id": 2},
    )
    resp = client.post("/supervision/feedback", json={"document_id": 1, "block_id": 3}, headers=auth_headers)
    assert resp.status_code == 200
    prompt = prompts[0]
    assert "Feedbacken er til dette møde:\nMøde 3: Analyse\nFørste analyseafsnit" in prompt
    assert "TIDLIGERE FEEDBACK" in prompt and "Start på teorien." in prompt
    assert prompt.index("TIDLIGERE FEEDBACK") < prompt.index("GRUPPENS UDKAST")
    assert saved["kind"] == "feedback" and saved["block_id"] == 3 and saved["document_id"] == 1


def test_a_meeting_from_another_project_is_refused(client: TestClient, auth_headers, monkeypatch):
    _grounded(monkeypatch)
    resp = client.post("/supervision/feedback", json={"document_id": 1, "block_id": 99}, headers=auth_headers)
    assert resp.status_code == 404


def test_overall_advice_comes_first_and_the_supervisor_decides():
    prompt = compose_supervision_feedback_prompt("Udkast", "tekst", SOURCES)
    order = ["Det vigtigste lige nu", "Styrker", "Faglig feedback", "PPL-feedback",
             "Spørgsmål til mødet", "Det kan jeg ikke vurdere"]
    positions = [prompt.index(h) for h in order]
    assert positions == sorted(positions)
    assert "ikke en bedømmelse" in prompt and "ingen karakter" in prompt
    en = compose_supervision_feedback_prompt("Draft", "text", SOURCES, language="en")
    assert "not an assessment" in en and "What matters most now" in en


def test_only_a_supervision_project_can_hold_drafts(client: TestClient, auth_headers, monkeypatch):
    _supervision(monkeypatch, workspace_type="teaching")
    resp = client.put("/documents/1/kind", json={"kind": "draft"}, headers=auth_headers)
    assert resp.status_code == 400


def test_an_old_draft_can_be_moved_out_of_the_literature(client: TestClient, auth_headers, monkeypatch):
    _supervision(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: True)
    moved = {}
    monkeypatch.setattr(main, "set_document_kind", lambda conn, doc, kind: moved.update(doc=doc, kind=kind))
    resp = client.put("/documents/4/kind", json={"kind": "draft"}, headers=auth_headers)
    assert resp.status_code == 200 and moved == {"doc": 4, "kind": "draft"}
