"""The reader beside the chat opens a course's PDF in the browser's own
viewer. It must only ever hand out a PDF from the open course, from inside
the data folder."""

from fastapi.testclient import TestClient

import app.main as main


def _course(monkeypatch, belongs=True, path="x.pdf", data_root=None):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: {"id": 1, "is_locked": False, "title": "c"})
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, doc_id, course_id: belongs)
    monkeypatch.setattr(main, "get_document", lambda conn, doc_id: {"path": str(path), "filename": "Tekst.pdf"})


def test_the_reader_needs_a_login(client: TestClient):
    assert client.get("/documents/1/file").status_code == 401


def test_a_pdf_in_the_open_course_is_served_inline(client: TestClient, auth_headers, monkeypatch):
    pdf = main.load_settings().upload_root / "course-1" / "tekst.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(b"%PDF-1.4 test")
    _course(monkeypatch, path=pdf)
    r = client.get("/documents/1/file", headers=auth_headers)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline")
    assert r.content == b"%PDF-1.4 test"


def test_a_text_from_another_course_is_not_served(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch, belongs=False)
    assert client.get("/documents/99/file", headers=auth_headers).status_code == 404


def test_a_word_file_is_refused(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch, path=main.load_settings().upload_root / "notes.docx")
    assert client.get("/documents/1/file", headers=auth_headers).status_code == 415


def test_a_path_outside_the_data_folder_is_not_served(client: TestClient, auth_headers, monkeypatch, tmp_path):
    outside = tmp_path / "elsewhere" / "secret.pdf"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"%PDF-1.4 secret")
    _course(monkeypatch, path=outside)
    assert client.get("/documents/1/file", headers=auth_headers).status_code == 404


def test_the_page_has_the_reader_and_the_source_button():
    from pathlib import Path

    html = Path("app/web/teacher.html").read_text(encoding="utf-8")
    assert 'id="readerFrame"' in html and 'id="readerToggleBtn"' in html and 'data-rail="reader"' not in html
    assert "open-in-reader" in html and "/file" in html



def test_students_cannot_open_whole_pdfs(client: TestClient):
    """Only teachers have the reader. Students see passages and single pages
    ("Vis i teksten"), never the whole file: the texts are under copyright."""
    from pathlib import Path

    assert client.get("/student/documents/7/file").status_code in (401, 404, 405)
    html = Path("app/web/student.html").read_text(encoding="utf-8")
    assert "studentReader" not in html and "/file" not in html
