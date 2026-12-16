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


def test_a_word_document_is_shown_as_the_passage_in_its_context(client: TestClient, auth_headers, monkeypatch):
    """A Word file has no pages to render. It used to be refused with 415;
    "Vis i teksten" is now the only way to see a source, so it shows the
    passage between the text before and after it."""
    monkeypatch.setattr(
        main, "get_active_course", lambda conn, username: {"id": 1, "is_locked": False, "title": "c"}
    )
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc_id, course_id: True)
    monkeypatch.setattr(main, "get_document", lambda conn, doc_id: {"path": "/tmp/notes.docx"})
    texts = {0: "the opening", 1: "passage text", 2: "what follows"}
    monkeypatch.setattr(main, "get_chunk_content", lambda conn, doc_id, idx: texts.get(idx))

    resp = client.get("/documents/1/highlight?page=1&chunk_index=1", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json() == {"kind": "text", "before": "the opening", "passage": "passage text", "after": "what follows"}


def test_scanned_lines_are_matched_to_the_passage():
    """No text layer: the page is read by OCR and the matching lines marked.
    The OCR model may read å as a; both sides are folded before comparing."""
    from app.pdf_highlight import ocr_passage_rects

    lines = [
        ((0, 0, 100, 10), "KAPITEL 9 ANALYSE AF MEDIEINDHOLD"),
        ((0, 20, 100, 30), "Systematisk analyse af store mængder medieindhold"),
        ((0, 40, 100, 50), "er ikke blot en af grundstenene i forskningen"),
        ((0, 60, 100, 70), "i journalistik og politisk kommunikation, det er ogsa"),
        ((0, 80, 100, 90), "Tekstboks 9.2: Eksempler pa danske studier"),
    ]
    passage = ("Systematisk analyse af store mængder medieindhold er ikke blot en af grundstenene i "
               "forskningen i journalistik og politisk kommunikation, det er også centralt")
    assert ocr_passage_rects(lines, passage) == [(0, 20, 100, 30), (0, 40, 100, 50), (0, 60, 100, 70)]


def test_student_highlight_scoped_to_own_instance(client: TestClient, monkeypatch):
    """A student must not be able to render a page from another instance's corpus."""
    from app.auth import create_student_session
    from app.config import load_settings

    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "Hold A"},
    )
    # No matching row in this instance's frozen corpus, and no collection to
    # fall back to -- neither the window's own nor a shared one.
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)
    monkeypatch.setattr(main, "get_instance_library_id", lambda conn, inst: None)
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: None)

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=7&page=1&chunk_index=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 404
    assert "not found in this chat window" in resp.json()["detail"].lower()


def test_student_highlight_allows_attached_library_document(client: TestClient, monkeypatch):
    """A passage from the shared library attached to this window must render,
    even though it is not part of the frozen course corpus."""
    from app.auth import create_student_session
    from app.config import load_settings

    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "Hold A"},
    )
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)
    monkeypatch.setattr(main, "get_instance_library_id", lambda conn, inst: 99)
    monkeypatch.setattr(main, "document_in_library", lambda conn, doc, lib: True)
    monkeypatch.setattr(main, "get_chunk_content", lambda conn, doc, idx: "library passage")
    monkeypatch.setattr(main, "get_document", lambda conn, doc: {"path": "/tmp/library.pdf"})
    monkeypatch.setattr(
        main, "render_highlighted_page", lambda path, page, passage: b"\xff\xd8jpeg"
    )

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=7&page=1&chunk_index=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"


def test_student_highlight_rejects_document_outside_attached_library(client: TestClient, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "Hold A"},
    )
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)
    monkeypatch.setattr(main, "get_instance_library_id", lambda conn, inst: 99)
    monkeypatch.setattr(main, "document_in_library", lambda conn, doc, lib: False)

    from app.auth import create_student_session
    from app.config import load_settings

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=123&page=1&chunk_index=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 404


def test_student_highlight_reaches_the_shared_library(client: TestClient, monkeypatch):
    """Regression: the source list offered a passage the viewer then refused.

    The chat resolves the collection as "this window's own library, or the
    shared one"; the highlight endpoint only looked at the window's own, which
    is never set since the teacher-side selector was removed. Every PPL source
    a student was shown answered "Passage not found in this chat window."
    """
    from app.auth import create_student_session
    from app.config import load_settings

    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "grp1"},
    )
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)
    # No library attached to the window -- exactly the production state.
    monkeypatch.setattr(main, "get_instance_library_id", lambda conn, inst: None)
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 13)
    monkeypatch.setattr(main, "document_in_library", lambda conn, doc, lib: lib == 13)
    monkeypatch.setattr(main, "get_chunk_content", lambda conn, doc, idx: "PPL-passage")
    monkeypatch.setattr(main, "get_document", lambda conn, doc: {"path": "/tmp/ppl.pdf"})
    monkeypatch.setattr(main, "render_highlighted_page", lambda path, page, passage: b"\xff\xd8jpeg")

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=7&page=231&chunk_index=3",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"


def test_a_document_in_no_library_is_still_refused(client: TestClient, monkeypatch):
    """The fallback must widen access to the collection, not to everything."""
    from app.auth import create_student_session
    from app.config import load_settings

    monkeypatch.setattr(
        main,
        "get_bot_instance_by_id",
        lambda conn, instance_id: {"id": instance_id, "is_active": True, "name": "grp1"},
    )
    monkeypatch.setattr(main, "get_instance_chunk_content", lambda conn, inst, doc, idx: None)
    monkeypatch.setattr(main, "get_instance_library_id", lambda conn, inst: None)
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 13)
    monkeypatch.setattr(main, "document_in_library", lambda conn, doc, lib: False)

    token = create_student_session(42, load_settings())
    resp = client.get(
        "/student/highlight?document_id=999&page=1&chunk_index=0",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 404
