"""A window's login page may say which course it is for -- and nothing more."""

import app.main as main


def test_the_login_page_learns_the_course_but_not_the_windows_own_name(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main, "get_window_course_title", lambda conn, code: seen.append(code) or "Politisk kommunikation")
    r = client.get("/student/window/sfpdfnxg")
    assert r.status_code == 200
    assert r.json() == {"course_title": "Politisk kommunikation"}
    assert seen == ["SFPDFNXG"], "codes are case-insensitive, as at login"


def test_an_unknown_or_malformed_code_says_nothing(client, monkeypatch):
    monkeypatch.setattr(main, "get_window_course_title", lambda conn, code: None)
    assert client.get("/student/window/ABCDEFGH").status_code == 404
    assert client.get("/student/window/ab'cd").status_code == 404
