"""Giving a published window new texts, or taking texts away, without
publishing it again."""

from fastapi.testclient import TestClient

import app.main as main

WINDOW = {"id": 7, "source_course_id": 2, "name": "Gruppe 3"}
COURSE_TEXTS = [
    {"id": 10, "filename": "a.pdf", "display_name": "Eskjær 2015", "chunk_count": 12, "kind": "material"},
    {"id": 11, "filename": "b.pdf", "display_name": "", "chunk_count": 8, "kind": "material"},
    {"id": 12, "filename": "udkast.docx", "display_name": "", "chunk_count": 5, "kind": "draft"},
    {"id": 13, "filename": "tom.pdf", "display_name": "", "chunk_count": 0, "kind": "material"},
]


def _setup(monkeypatch, held=None, owned=True):
    monkeypatch.setattr(main, "get_bot_instance_for_owner", lambda c, iid, u: WINDOW if owned and iid == 7 else None)
    monkeypatch.setattr(main, "list_documents_for_course", lambda c, cid: COURSE_TEXTS if cid == 2 else [])
    state = {"held": dict(held or {10: 12})}
    monkeypatch.setattr(main, "window_document_ids", lambda c, iid: dict(state["held"]))
    calls = {}

    def add(c, iid, cid, ids):
        calls["add"] = (iid, cid, ids)
        state["held"].update({i: 1 for i in ids})
        return 8 * len(ids)

    def remove(c, iid, ids):
        calls["remove"] = (iid, ids)
        for i in ids:
            state["held"].pop(i, None)
        return 12 * len(ids)

    monkeypatch.setattr(main, "add_documents_to_instance", add)
    monkeypatch.setattr(main, "remove_documents_from_instance", remove)
    return calls


def test_the_window_lists_its_courses_texts_and_which_it_holds(client: TestClient, auth_headers, monkeypatch):
    _setup(monkeypatch)
    texts = client.get("/instances/7/documents", headers=auth_headers).json()["texts"]
    assert [(t["id"], t["name"], t["in_window"]) for t in texts] == [(10, "Eskjær 2015", True), (11, "b.pdf", False)]
    # A group's draft and a text with nothing readable in it are not offered.


def test_ticking_adds_and_unticking_removes(client: TestClient, auth_headers, monkeypatch):
    calls = _setup(monkeypatch, held={10: 12})
    resp = client.put("/instances/7/documents", headers=auth_headers, json={"document_ids": [11]})
    assert resp.status_code == 200
    assert calls["add"] == (7, 2, [11]), "copied from the window's own course"
    assert calls["remove"] == (7, [10])
    body = resp.json()
    assert body["added_chunks"] == 8 and body["removed_chunks"] == 12
    assert [t["in_window"] for t in body["texts"]] == [False, True]


def test_saving_the_same_selection_changes_nothing(client: TestClient, auth_headers, monkeypatch):
    calls = _setup(monkeypatch, held={10: 12})
    client.put("/instances/7/documents", headers=auth_headers, json={"document_ids": [10]})
    assert calls["add"][2] == [] and calls["remove"][1] == []


def test_someone_elses_window_is_404(client: TestClient, auth_headers, monkeypatch):
    _setup(monkeypatch, owned=False)
    assert client.get("/instances/7/documents", headers=auth_headers).status_code == 404
    assert client.put("/instances/7/documents", headers=auth_headers, json={"document_ids": [10]}).status_code == 404


def test_window_texts_need_a_login(client: TestClient):
    assert client.get("/instances/7/documents").status_code == 401
