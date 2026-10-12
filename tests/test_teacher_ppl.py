"""The teacher's "Chat med pensum" can draw on the shared PPL literature, as
the students' windows can: the course, both, or the literature alone."""

from fastapi.testclient import TestClient

import app.main as main
from app import search


def _chat(monkeypatch, library=99, scope=None):
    monkeypatch.setattr(main, "_active_course_for_request", lambda u: {"id": 5, "title": "Metode", "description": ""})
    monkeypatch.setattr(main, "get_course_prompt", lambda c, cid: "")
    monkeypatch.setattr(main, "get_shared_library_id", lambda c: library)
    monkeypatch.setattr(main, "block_scope_document_ids", lambda c, cid, bid: scope)
    monkeypatch.setattr(main, "list_documents_for_course", lambda c, cid: [{"id": 501}, {"id": 502}] if cid == 99 else [])
    monkeypatch.setattr(main, "create_chat_conversation", lambda *a: 1)
    monkeypatch.setattr(main, "insert_chat_message", lambda *a, **k: None)
    seen = {}
    monkeypatch.setattr(
        main, "chat_response",
        lambda q, s, k, course, **kw: seen.update(course=course, scope=kw.get("document_ids")) or {"answer": "svar", "sources": []},
    )
    return seen


def test_the_default_is_the_course_alone(client: TestClient, auth_headers, monkeypatch):
    seen = _chat(monkeypatch)
    resp = client.post("/chat", headers=auth_headers, json={"message": "Hvad er PPL?"})
    assert resp.status_code == 200 and seen["course"] == 5


def test_both_searches_the_course_and_the_literature(client: TestClient, auth_headers, monkeypatch):
    seen = _chat(monkeypatch)
    client.post("/chat", headers=auth_headers, json={"message": "Hvad er PPL?", "sources": "both"})
    assert seen["course"] == [5, 99]


def test_ppl_alone_searches_only_the_literature_and_ignores_the_session(client: TestClient, auth_headers, monkeypatch):
    seen = _chat(monkeypatch, scope=[7, 8])
    client.post("/chat", headers=auth_headers, json={"message": "Hvad er PPL?", "sources": "ppl", "block_id": 3})
    assert seen["course"] == 99 and seen["scope"] is None


def test_a_session_with_the_literature_keeps_all_of_the_literature(client: TestClient, auth_headers, monkeypatch):
    seen = _chat(monkeypatch, scope=[7, 8])
    client.post("/chat", headers=auth_headers, json={"message": "Hvad er PPL?", "sources": "both", "block_id": 3})
    assert seen["course"] == [5, 99] and seen["scope"] == [7, 8, 501, 502]


def test_no_literature_on_the_server_says_so(client: TestClient, auth_headers, monkeypatch):
    _chat(monkeypatch, library=None)
    resp = client.post("/chat", headers=auth_headers, json={"message": "Hvad er PPL?", "sources": "ppl"})
    assert resp.status_code == 422 and "PPL" in resp.json()["detail"]


def test_one_course_or_several_reach_the_search_as_a_list():
    assert search._course_ids(5) == [5]
    assert search._course_ids([5, 99]) == [5, 99]
