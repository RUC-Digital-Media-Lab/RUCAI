import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.pdf_highlight import HighlightError, _normalize, _trim_outliers, render_highlighted_page


def test_normalize_collapses_whitespace():
    assert _normalize("  a\n b \t c ") == "a b c"


def test_trim_outliers_drops_stray_header_match():
    # A cluster of body matches plus one far-away match (e.g. a running header).
    spans = [(1000, 40), (1050, 40), (1100, 40), (1150, 40), (5, 20)]
    kept = _trim_outliers(spans)
    assert (5, 20) not in kept
    assert len(kept) == 4


def test_trim_outliers_keeps_small_sets_untouched():
    spans = [(10, 5), (900, 5)]
    assert _trim_outliers(spans) == spans


def test_render_missing_file_raises():
    with pytest.raises(HighlightError):
        render_highlighted_page("/nonexistent/file.pdf", 1, "some passage")


def test_highlight_requires_auth(client: TestClient):
    assert client.get("/documents/1/highlight?page=1&chunk_index=0").status_code == 401
    assert client.get("/student/highlight?document_id=1&page=1&chunk_index=0").status_code == 401


def test_teacher_highlight_rejects_foreign_document(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main, "get_active_course", lambda conn, username: {"id": 1, "is_locked": False, "title": "c"}
    )
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc_id, course_id: False)

    resp = client.get("/documents/99/highlight?page=1&chunk_index=0", headers=auth_headers)
    assert resp.status_code == 404


def test_teacher_highlight_rejects_non_pdf(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main, "get_active_course", lambda conn, username: {"id": 1, "is_locked": False, "title": "c"}
    )
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc_id, course_id: True)
    monkeypatch.setattr(main, "get_document", lambda conn, doc_id: {"path": "/tmp/notes.docx"})
    monkeypatch.setattr(main, "get_chunk_content", lambda conn, doc_id, idx: "passage text")

    resp = client.get("/documents/1/highlight?page=1&chunk_index=0", headers=auth_headers)
    assert resp.status_code == 415


def test_student_highlight_scoped_to_own_instance(client: TestClient, monkeypatch):
    """A student must not be able to render a page from another instance's corpus."""
    from app.auth import create_student_session
    from app.config import load_settings

    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "Hold A"},
    )
    # No matching row in this instance's frozen corpus.
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=7&page=1&chunk_index=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 404
    assert "not found in this chat window" in resp.json()["detail"].lower()
