"""The course lock is gone.

Nothing in the interface could lock or unlock a course any more, and none of
the 22 courses on rucai.dk were locked. What it was meant to protect --
students' view not shifting under them -- a published chat window already
guarantees by keeping its own copy of the texts and instructions. Left in, it
could only block an edit with no way out.
"""

from fastapi.testclient import TestClient

import app.main as main


def _course(locked: bool) -> dict:
    return {
        "id": 7,
        "owner_username": "frede",
        "title": "Kursus",
        "description": "desc",
        "is_active": True,
        "is_locked": locked,
        "created_at": "2026-07-01T00:00:00+00:00",
    }


def test_the_lock_endpoint_is_gone(client: TestClient, auth_headers):
    resp = client.put("/course/lock", json={"locked": True}, headers=auth_headers)
    assert resp.status_code in (404, 405)


def test_a_course_still_marked_locked_can_be_edited(client: TestClient, auth_headers, monkeypatch):
    """The column stays in the database; it must no longer stop anything."""
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course(True))
    monkeypatch.setattr(main, "update_document_display_name", lambda *a: True)
    resp = client.put("/documents/3/name", json={"display_name": "X"}, headers=auth_headers)
    assert resp.status_code == 200
