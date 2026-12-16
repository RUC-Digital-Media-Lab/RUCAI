from fastapi.testclient import TestClient

import app.main as main


def _course(locked: bool = False) -> dict:
    return {
        "id": 3,
        "owner_username": "frede",
        "title": "Kursus",
        "description": "d",
        "is_active": True,
        "is_locked": locked,
        "created_at": "2026-07-01T00:00:00+00:00",
    }


def test_blocks_require_auth(client: TestClient):
    assert client.get("/blocks").status_code == 401
    assert client.post("/blocks", json={"name": "Blok 1"}).status_code == 401
    assert client.delete("/blocks/1").status_code == 401


def test_list_blocks(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        main,
        "list_blocks_for_course",
        lambda conn, course_id: [
            {"id": 1, "name": "Kursusgang 1", "goal": None, "position": 0, "document_ids": [10, 11]}
        ],
    )

    resp = client.get("/blocks", headers=auth_headers)
    assert resp.status_code == 200
    blocks = resp.json()["blocks"]
    assert blocks[0]["name"] == "Kursusgang 1"
    assert blocks[0]["document_ids"] == [10, 11]


def test_create_block(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        main,
        "create_block",
        lambda conn, course_id, name, goal, description=None: {
            "id": 5, "name": name, "goal": goal, "description": description,
            "position": 0, "document_ids": [],
        },
    )

    resp = client.post(
        "/blocks",
        json={"name": "Kursusgang 2", "goal": "Forstå X", "description": "Vi gennemgår kvantitativ indholdsanalyse."},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["block"]["name"] == "Kursusgang 2"
    assert resp.json()["block"]["goal"] == "Forstå X"
    assert resp.json()["block"]["description"] == "Vi gennemgår kvantitativ indholdsanalyse."


def test_set_block_documents_returns_attached(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        main, "set_block_documents", lambda conn, block_id, course_id, ids: [i for i in ids if i != 999]
    )

    resp = client.put(
        "/blocks/1/documents", json={"document_ids": [10, 11, 999]}, headers=auth_headers
    )
    assert resp.status_code == 200
    # A document from another course is silently dropped by the query.
    assert resp.json()["document_ids"] == [10, 11]


def test_set_block_documents_unknown_block_404(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "set_block_documents", lambda conn, b, c, ids: None)

    resp = client.put("/blocks/99/documents", json={"document_ids": []}, headers=auth_headers)
    assert resp.status_code == 404


def test_toggle_document_applies_to_all(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    seen = {}
    monkeypatch.setattr(
        main,
        "set_document_applies_to_all",
        lambda conn, doc_id, course_id, applies: seen.update(doc=doc_id, applies=applies) or True,
    )

    resp = client.put(
        "/documents/7/all-blocks", json={"applies_to_all_blocks": True}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert seen == {"doc": 7, "applies": True}


def test_publish_without_block_copies_whole_course(client: TestClient, auth_headers, monkeypatch):
    calls = {}
    _patch_publish(monkeypatch, calls)

    resp = client.post(
        "/instances",
        json={"name": "Hele pensum", "instance_password": "pw1234"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert calls["whole_course"] is True
    assert "block" not in calls
    # Slides stay out of a new window unless the teacher puts them in.
    assert calls["include_slides"] is False


def test_publish_with_block_copies_only_that_block(client: TestClient, auth_headers, monkeypatch):
    calls = {}
    _patch_publish(monkeypatch, calls)

    resp = client.post(
        "/instances",
        json={"name": "Kursusgang 3", "block_id": 12, "instance_password": "pw1234"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert calls["block"] == 12
    assert "whole_course" not in calls
    assert calls["include_slides"] is False


def test_publish_can_give_the_students_the_slides(client: TestClient, auth_headers, monkeypatch):
    calls = {}
    _patch_publish(monkeypatch, calls)
    resp = client.post(
        "/instances",
        json={"name": "Kursusgang 3", "block_id": 12, "instance_password": "pw1234", "include_slides": True},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert calls["include_slides"] is True


def test_a_text_can_be_marked_as_slides(client: TestClient, auth_headers, monkeypatch):
    seen = {}
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())

    def mark(conn, document_id, course_id, is_slides):
        seen.update(doc=document_id, course=course_id, slides=is_slides)
        return True

    monkeypatch.setattr(main, "set_document_slides", mark)
    resp = client.put("/documents/7/slides", json={"is_slides": True}, headers=auth_headers)
    assert resp.status_code == 200
    assert seen["doc"] == 7 and seen["slides"] is True and seen["course"] is not None


def _patch_publish(monkeypatch, calls):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(
        main,
        "create_bot_instance",
        lambda **kwargs: {"id": 1, "name": kwargs.get("name"), "instance_code": "ABC234XY"},
    )

    def whole(conn, course_id, instance_id, include_slides=False):
        calls["whole_course"] = True
        calls["include_slides"] = include_slides
        return 50

    def per_block(conn, course_id, instance_id, block_id, include_slides=False):
        calls["block"] = block_id
        calls["include_slides"] = include_slides
        return 12

    monkeypatch.setattr(main, "copy_course_chunks_to_instance", whole)
    monkeypatch.setattr(main, "copy_block_chunks_to_instance", per_block)
