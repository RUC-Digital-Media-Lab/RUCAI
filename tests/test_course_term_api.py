"""Semester and kind of a course — the two things the overview is filed by."""

from fastapi.testclient import TestClient

import app.main as main


def test_meta_requires_auth(client: TestClient):
    assert client.put("/course/1/meta", json={"term_year": 2026, "term_season": "autumn"}).status_code == 401


def test_meta_saves_term_and_type(client: TestClient, auth_headers, monkeypatch):
    saved = {}

    def fake_update(conn, owner, course_id, term_year, term_season, workspace_type=None, **kw):
        saved.update(
            owner=owner,
            course_id=course_id,
            term_year=term_year,
            term_season=term_season,
            workspace_type=workspace_type,
        )
        return {"id": course_id, "term_year": term_year, "term_season": term_season}

    monkeypatch.setattr(main, "update_course_meta", fake_update)
    resp = client.put(
        "/course/7/meta",
        json={"term_year": 2026, "term_season": "autumn", "workspace_type": "supervision"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert saved == {
        "owner": "frede",
        "course_id": 7,
        "term_year": 2026,
        "term_season": "autumn",
        "workspace_type": "supervision",
    }


def test_meta_accepts_clearing_the_term(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "update_course_meta",
        lambda conn, owner, cid, y, s, wt=None, **kw: {"id": cid, "term_year": y, "term_season": s},
    )
    resp = client.put("/course/7/meta", json={"term_year": None, "term_season": None}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["course"]["term_year"] is None


def test_meta_rejects_half_a_term(client: TestClient, auth_headers, monkeypatch):
    """A year without a season cannot be rendered as a heading, so refuse it."""
    monkeypatch.setattr(main, "update_course_meta", lambda *a, **k: {})
    resp = client.put("/course/7/meta", json={"term_year": 2026}, headers=auth_headers)
    assert resp.status_code == 400
    assert "semester" in resp.json()["detail"].lower()


def test_meta_rejects_unknown_season(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "update_course_meta", lambda *a, **k: {})
    resp = client.put(
        "/course/7/meta", json={"term_year": 2026, "term_season": "summer"}, headers=auth_headers
    )
    assert resp.status_code == 422


def test_meta_on_someone_elses_course_is_404(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "update_course_meta", lambda *a, **k: None)
    resp = client.put(
        "/course/7/meta", json={"term_year": 2026, "term_season": "autumn"}, headers=auth_headers
    )
    assert resp.status_code == 404


def test_new_course_carries_the_term_through(client: TestClient, auth_headers, monkeypatch):
    seen = {}

    def fake_create(conn, owner, title, description, workspace_type, term_year=None, term_season=None):
        seen.update(term_year=term_year, term_season=term_season, workspace_type=workspace_type)
        return {"id": 1, "title": title}

    monkeypatch.setattr(main, "create_or_activate_course", fake_create)
    resp = client.post(
        "/course",
        json={"title": "Politisk kommunikation", "term_year": 2026, "term_season": "autumn"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert seen == {"term_year": 2026, "term_season": "autumn", "workspace_type": "teaching"}


def test_course_info_updates_in_place_instead_of_creating(client: TestClient, auth_headers, monkeypatch):
    """Autosave through POST /course would create a duplicate on every save."""
    saved = {}
    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 9, "is_locked": False}
    )

    def fake_update(conn, owner, course_id, title, description):
        saved.update(owner=owner, course_id=course_id, title=title, description=description)
        return {"id": course_id, "title": title, "description": description}

    monkeypatch.setattr(main, "update_course_info", fake_update)
    created = []
    monkeypatch.setattr(main, "create_or_activate_course", lambda *a, **k: created.append(1))

    resp = client.put(
        "/course/info", json={"title": "Nyt navn", "description": "Ny tekst"}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert saved == {"owner": "frede", "course_id": 9, "title": "Nyt navn", "description": "Ny tekst"}
    assert not created, "saving must never create a second course"


def test_course_info_requires_a_title(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 9, "is_locked": False}
    )
    resp = client.put("/course/info", json={"title": ""}, headers=auth_headers)
    assert resp.status_code == 422


def test_course_info_requires_auth(client: TestClient):
    assert client.put("/course/info", json={"title": "x"}).status_code == 401


def test_the_title_can_be_changed_from_the_overview(client: TestClient, auth_headers, monkeypatch):
    """The overview's edit box had semester and type but not the name."""
    saved = {}
    monkeypatch.setattr(
        main, "update_course_meta",
        lambda conn, owner, cid, y, s, wt=None, **kw: saved.update(kw) or {"id": cid, "title": kw.get("title")},
    )
    resp = client.put(
        "/course/7/meta", json={"title": "  Gruppe 4: Klima  ", "term_year": None, "term_season": None},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert saved["title"] == "Gruppe 4: Klima"


def test_a_blank_title_is_refused(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "update_course_meta", lambda *a, **k: {})
    resp = client.put("/course/7/meta", json={"title": "   "}, headers=auth_headers)
    assert resp.status_code == 400


def test_leaving_the_title_out_keeps_it(client: TestClient, auth_headers, monkeypatch):
    saved = {}
    monkeypatch.setattr(
        main, "update_course_meta",
        lambda conn, owner, cid, y, s, wt=None, **kw: saved.update(kw) or {"id": cid},
    )
    client.put("/course/7/meta", json={"term_year": None, "term_season": None}, headers=auth_headers)
    assert saved["title"] is None
