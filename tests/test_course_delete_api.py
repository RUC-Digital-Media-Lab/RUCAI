from fastapi.testclient import TestClient

import app.main as main


def test_delete_requires_auth(client: TestClient):
    resp = client.delete("/course/3")
    assert resp.status_code == 401


def test_delete_course_success(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "course_belongs_to_owner", lambda conn, course_id, username: True)
    monkeypatch.setattr(main, "count_active_instances_for_course", lambda conn, course_id: 0)
    deleted = {}
    monkeypatch.setattr(
        main,
        "delete_course",
        lambda conn, username, course_id: deleted.setdefault("id", course_id) or True,
    )

    resp = client.delete("/course/3", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "course_id": 3}
    assert deleted["id"] == 3


def test_delete_course_not_owned(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "course_belongs_to_owner", lambda conn, course_id, username: False)

    resp = client.delete("/course/99", headers=auth_headers)
    assert resp.status_code == 404


def test_delete_course_blocked_by_active_instances(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "course_belongs_to_owner", lambda conn, course_id, username: True)
    monkeypatch.setattr(main, "count_active_instances_for_course", lambda conn, course_id: 2)
    called = {"deleted": False}
    monkeypatch.setattr(
        main,
        "delete_course",
        lambda conn, username, course_id: called.__setitem__("deleted", True) or True,
    )

    resp = client.delete("/course/3", headers=auth_headers)
    assert resp.status_code == 409
    assert "active student window" in resp.json()["detail"].lower()
    assert called["deleted"] is False
