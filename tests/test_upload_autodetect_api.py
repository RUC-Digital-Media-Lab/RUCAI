from pathlib import Path

from fastapi.testclient import TestClient
from pypdf import PdfWriter

import app.main as main
from app.ingest import detect_scan_mode


from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _course(locked: bool = False) -> dict:
    return {
        "id": 7,
        "owner_username": "frede",
        "title": "Kursus",
        "description": "desc",
        "is_active": True,
        "is_locked": locked,
        "created_at": "2026-07-01T00:00:00+00:00",
    }


def _blank_pdf(path: Path, pages: int = 3) -> Path:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=595, height=842)
    with path.open("wb") as f:
        writer.write(f)
    return path


def test_detect_digital_pdf_high_confidence(tmp_path: Path):
    writer = PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    font = DictionaryObject({NameObject(key): NameObject(value) for key, value in (
        ("/Type", "/Font"), ("/Subtype", "/Type1"), ("/BaseFont", "/Helvetica")
    )})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 40 800 Td 16 TL " + b"(A reading about political communication.) Tj T* " * 10 + b"ET")
    page.replace_contents(stream)
    document = tmp_path / "digital.pdf"
    writer.write(document)
    mode, confidence = detect_scan_mode(document)
    assert mode == "digital"
    assert confidence == "high"


def test_detect_blank_pdf_as_hand_scanned(tmp_path: Path):
    pdf = _blank_pdf(tmp_path / "scan.pdf")
    mode, confidence = detect_scan_mode(pdf)
    assert mode == "hand_scanned"
    assert confidence == "high"


def test_detect_docx_is_digital(tmp_path: Path):
    from docx import Document

    path = tmp_path / "notes.docx"
    doc = Document()
    doc.add_paragraph("Kursusnoter")
    doc.save(str(path))
    assert detect_scan_mode(path) == ("digital", "high")


def test_detect_unreadable_file_low_confidence(tmp_path: Path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf at all")
    mode, confidence = detect_scan_mode(path)
    assert mode == "hand_scanned"
    assert confidence == "low"


def test_upload_auto_confident_queues_job(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "detect_scan_mode", lambda path: ("digital", "high"))
    monkeypatch.setattr(main, "create_ingest_job", lambda conn, course_id, path, scan_mode, **kw: 42)
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: None)

    resp = client.post(
        "/upload/document",
        data={"scan_mode": "auto"},
        files={"file": ("doc.pdf", b"%PDF-1.4 x", "application/pdf")},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "queued"
    assert body["scan_mode"] == "digital"
    assert body["detection_confidence"] == "high"
    assert body["job_id"] == 42


def test_upload_auto_uncertain_needs_confirmation(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "detect_scan_mode", lambda path: ("hand_scanned", "low"))
    called = {"job": False}
    monkeypatch.setattr(
        main, "create_ingest_job", lambda *a, **k: called.__setitem__("job", True) or 1
    )

    resp = client.post(
        "/upload/document",
        data={"scan_mode": "auto"},
        files={"file": ("scan.pdf", b"%PDF-1.4 x", "application/pdf")},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "needs_confirmation"
    assert body["detected_scan_mode"] == "hand_scanned"
    assert body["job_id"] is None
    assert called["job"] is False


def test_upload_confirm_queues_saved_file(client: TestClient, auth_headers, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "create_ingest_job", lambda conn, course_id, path, scan_mode, **kw: 7)
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: None)

    settings = main.load_settings()
    course_dir = settings.upload_root / "course-7"
    course_dir.mkdir(parents=True, exist_ok=True)
    saved = course_dir / "20260718-000000-scan.pdf"
    saved.write_bytes(b"%PDF-1.4 x")

    resp = client.post(
        "/upload/confirm",
        json={"path": str(saved), "scan_mode": "hand_scanned"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "queued"
    assert body["scan_mode"] == "hand_scanned"
    assert body["job_id"] == 7


def test_upload_confirm_rejects_foreign_path(client: TestClient, auth_headers, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())

    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF-1.4 x")

    resp = client.post(
        "/upload/confirm",
        json={"path": str(outside), "scan_mode": "digital"},
        headers=auth_headers,
    )
    assert resp.status_code == 404


def test_upload_confirm_rejects_auto(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())

    resp = client.post(
        "/upload/confirm",
        json={"path": "/tmp/x.pdf", "scan_mode": "auto"},
        headers=auth_headers,
    )
    assert resp.status_code == 400


def test_rename_document(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    captured = {}

    def fake_update(conn, course_id, document_id, display_name):
        captured.update(course_id=course_id, document_id=document_id, display_name=display_name)
        return True

    monkeypatch.setattr(main, "update_document_display_name", fake_update)

    resp = client.put(
        "/documents/3/name",
        json={"display_name": "Bennett & Segerberg (2022)"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert captured == {"course_id": 7, "document_id": 3, "display_name": "Bennett & Segerberg (2022)"}


def test_rename_document_not_found(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "update_document_display_name", lambda *a: False)

    resp = client.put("/documents/99/name", json={"display_name": "X"}, headers=auth_headers)
    assert resp.status_code == 404
