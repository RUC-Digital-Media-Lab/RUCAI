"""Sending a group off to a good start.

Before the first supervision meeting a group rarely has more than a topic or
a tentative problem formulation. The starter package is for the supervisor:
a PPL reading of the starting point, problem angles as questions, a plan to
the next meeting, first reading and questions to ask. It must never become a
problem formulation handed to the group.
"""

from fastapi.testclient import TestClient

import app.main as main
from app.prompts import compose_supervision_kickoff_prompt

SOURCES = [
    {"ref": 1, "filename": "ppl.pdf",
     "snippets": [{"filename": "ppl.pdf", "origin": "library", "page_start": 4, "content": "Problemorientering …"}]},
    {"ref": 2, "filename": "tiktok.pdf",
     "snippets": [{"filename": "tiktok.pdf", "origin": "course", "page_start": 2, "content": "Platforme …"}]},
]


def _project(monkeypatch, workspace_type="supervision", description=""):
    monkeypatch.setattr(
        main, "_active_course_for_request",
        lambda username: {"id": 3, "title": "Gruppe 4", "description": description, "workspace_type": workspace_type},
    )


def _ground(monkeypatch, searched=None):
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    monkeypatch.setattr(
        main, "search_chunks",
        lambda q, s, k, course_id, **kw: (searched.append((course_id, q)) if searched is not None else None)
        or [{"document_id": 5 if course_id == 3 else 90, "content": "x"}],
    )
    monkeypatch.setattr(main, "select_source_first_contexts", lambda c, **kw: c)
    monkeypatch.setattr(main, "build_grouped_sources", lambda c, **kw: SOURCES)
    saved = {}
    monkeypatch.setattr(
        main, "create_supervision_note",
        lambda conn, course_id, kind, content, **kw: saved.update(kind=kind, content=content, **kw)
        or {"id": 1, "kind": kind, "content": content},
    )
    return saved


def test_only_a_supervision_project_has_it(client: TestClient, auth_headers, monkeypatch):
    _project(monkeypatch, workspace_type="teaching")
    resp = client.post("/supervision/kickoff", json={"starting_point": "x"}, headers=auth_headers)
    assert resp.status_code == 400


def test_nothing_to_start_from_says_what_is_missing(client: TestClient, auth_headers, monkeypatch):
    _project(monkeypatch)
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    resp = client.post("/supervision/kickoff", json={}, headers=auth_headers)
    assert resp.status_code == 422
    assert "udgangspunkt" in resp.json()["detail"]


def test_the_project_description_is_used_when_the_field_is_empty(client: TestClient, auth_headers, monkeypatch):
    """The tentative problem formulation often already sits under 'Om projektet'."""
    _project(monkeypatch, description="Klimabevægelser på TikTok")
    saved = _ground(monkeypatch)
    prompts = []
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: prompts.append(p) or "UDSPIL")
    resp = client.post("/supervision/kickoff", json={}, headers=auth_headers)
    assert resp.status_code == 200
    assert "GRUPPENS UDGANGSPUNKT:\nKlimabevægelser på TikTok" in prompts[0]
    assert saved["kind"] == "kickoff" and saved["content"] == "UDSPIL"


def test_it_draws_on_both_the_ppl_library_and_the_project(client: TestClient, auth_headers, monkeypatch):
    _project(monkeypatch)
    searched = []
    saved = _ground(monkeypatch, searched)
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: "UDSPIL")
    resp = client.post(
        "/supervision/kickoff",
        json={"starting_point": "Hvordan bruger klimabevægelser TikTok?", "note": "metode"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert {course for course, _ in searched} == {7, 3}
    assert all(q.startswith("metode\n") for _, q in searched), "the supervisor's focus steers the search"
    assert saved["note"] == "metode"
    assert saved["sources"][0]["snippets"][0]["origin"] == "library"


def test_a_text_the_group_sent_is_read_but_not_cited_back_to_them(client: TestClient, auth_headers, monkeypatch):
    _project(monkeypatch)
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc, course: True)
    monkeypatch.setattr(main, "read_document_text", lambda conn, doc, **kw: "Vores idé er …")
    kept = []
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 7)
    monkeypatch.setattr(
        main, "search_chunks",
        lambda q, s, k, course_id, **kw: [{"document_id": 5, "content": "own"}, {"document_id": 6, "content": "lit"}]
        if course_id == 3 else [],
    )
    monkeypatch.setattr(main, "select_source_first_contexts", lambda c, **kw: kept.extend(c) or c)
    monkeypatch.setattr(main, "build_grouped_sources", lambda c, **kw: SOURCES)
    monkeypatch.setattr(main, "create_supervision_note", lambda *a, **kw: {"id": 1})
    prompts = []
    monkeypatch.setattr(main, "generate_with_config", lambda p, s, c: prompts.append(p) or "UDSPIL")
    resp = client.post("/supervision/kickoff", json={"document_id": 5}, headers=auth_headers)
    assert resp.status_code == 200
    assert "Vores idé er …" in prompts[0]
    assert all(c["document_id"] != 5 for c in kept)


def test_the_prompt_forbids_a_finished_problem_formulation():
    out = compose_supervision_kickoff_prompt("Gruppe 4", "", "TikTok og klima", SOURCES)
    assert "ALDRIG en færdig problemformulering" in out
    assert "(PPL) ppl.pdf" in out and "(projektets litteratur) tiktok.pdf" in out
    assert out.rstrip().endswith("Husk: ingen færdig problemformulering.")
    assert out.index("KILDER:") < out.index("GRUPPENS UDGANGSPUNKT:")
    en = compose_supervision_kickoff_prompt("G", "", "x", SOURCES, language="en")
    assert "NEVER write a finished problem formulation" in en


def test_saved_packages_are_listed_for_the_project(client: TestClient, auth_headers, monkeypatch):
    _project(monkeypatch)
    monkeypatch.setattr(main, "list_supervision_notes", lambda conn, course_id, kind: [{"id": 1, "kind": kind}])
    resp = client.get("/supervision/notes?kind=kickoff", headers=auth_headers)
    assert resp.status_code == 200 and resp.json()["notes"][0]["kind"] == "kickoff"
