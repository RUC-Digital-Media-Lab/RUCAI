import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import course_import
from app.course_import import (
    CourseImportError,
    _parse_llm_json,
    html_to_text,
    validate_import_url,
)


def test_validate_url_allows_study_ruc():
    url = validate_import_url("https://study.ruc.dk/class/view/37314")
    assert url == "https://study.ruc.dk/class/view/37314"


def test_validate_url_rejects_other_hosts():
    for bad in [
        "https://evil.example.com/x",
        "http://localhost:8011/course/active",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
    ]:
        with pytest.raises(CourseImportError):
            validate_import_url(bad)


def test_html_to_text_strips_scripts_and_tags():
    html = "<html><head><style>x{}</style></head><body><script>bad()</script>" \
        "<h1>Kursus</h1><p>Beskrivelse&amp;mere</p></body></html>"
    text = html_to_text(html)
    assert "bad()" not in text
    assert "x{}" not in text
    assert "Kursus" in text
    assert "Beskrivelse&mere" in text


def test_parse_llm_json_handles_code_fences():
    raw = '```json\n{"title": "A", "description": "B", "language": "en"}\n```'
    data = _parse_llm_json(raw)
    assert data["title"] == "A"
    assert data["language"] == "en"


def test_parse_llm_json_handles_surrounding_prose():
    raw = 'Here is the result: {"title": "A", "description": "B", "language": "da"} Done.'
    data = _parse_llm_json(raw)
    assert data["description"] == "B"


def test_parse_llm_json_rejects_garbage():
    with pytest.raises(CourseImportError):
        _parse_llm_json("no json here")


def test_import_endpoint_requires_auth(client: TestClient):
    resp = client.post("/course/import", json={"url": "https://study.ruc.dk/class/view/1"})
    assert resp.status_code == 401


def test_import_endpoint_happy_path(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        course_import,
        "fetch_course_page",
        lambda url: "<h1>Kursus i AI</h1><p>Dette kursus handler om kunstig intelligens i undervisning og læring.</p>",
    )
    monkeypatch.setattr(
        course_import,
        "generate_answer",
        lambda prompt, settings: '{"title": "Kursus i AI", "description": "Et kursus om AI i undervisning.", "language": "da"}',
    )

    resp = client.post(
        "/course/import",
        json={"url": "https://study.ruc.dk/class/view/37314"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    course = resp.json()["course"]
    assert course["title"] == "Kursus i AI"
    assert course["language"] == "da"
    assert course["source_url"] == "https://study.ruc.dk/class/view/37314"


def test_import_endpoint_rejects_bad_host(client: TestClient, auth_headers):
    resp = client.post(
        "/course/import",
        json={"url": "https://evil.example.com/x"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
    assert "study.ruc.dk" in resp.json()["detail"]


def test_import_endpoint_reports_llm_bad_json(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(course_import, "fetch_course_page", lambda url: "<h1>Course</h1><p>Some real course text here.</p>")
    monkeypatch.setattr(course_import, "generate_answer", lambda prompt, settings: "not json at all")

    resp = client.post(
        "/course/import",
        json={"url": "https://study.ruc.dk/class/view/37314"},
        headers=auth_headers,
    )
    assert resp.status_code == 400
