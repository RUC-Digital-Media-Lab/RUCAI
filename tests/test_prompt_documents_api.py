from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main


def test_get_course_prompt_default(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)

    resp = client.get("/course/prompt", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "editable_instructions" in data
    assert "locked_safety_block" in data



def test_course_prompt_comes_in_named_parts(client: TestClient, auth_headers, monkeypatch):
    """The page that explains the prompt shows it part by part; the parts
    must add up to the very prompt the preview shows."""
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: "Svar kort.")

    data = client.get("/course/prompt", headers=auth_headers).json()
    teacher = data["teacher_prompt_parts"]
    student = data["student_prompt_parts"]
    assert [p["kind"] for p in teacher] == ["base", "context", "instructions", "rules"]
    assert [p["kind"] for p in student] == ["base", "context", "instructions", "rules"]
    assert "\n\n".join(p["text"] for p in teacher) == data["teacher_prompt_preview"]
    joined = "\n\n".join(p["text"].rstrip() for p in student)
    assert joined.split() == data["student_prompt_preview"].split()


def test_a_part_switched_off_stays_on_the_page_but_not_in_the_prompt(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5, "title": "Politisk kommunikation"})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: "Svar kort.")
    monkeypatch.setattr(
        main, "get_course_prompt_settings",
        lambda conn, course_id: {"parts_off": ["length", "context", "rules"], "approved_prompt": None},
    )

    data = client.get("/course/prompt", headers=auth_headers).json()
    off = {p["kind"]: p["off"] for p in data["student_prompt_parts"]}
    assert off["context"]
    # The locked box -- length, grounding and integrity -- cannot be switched
    # off, and a "length" saved off before 2026-11-30 no longer counts.
    assert not off["rules"]
    assert data["parts_off"] == ["context"]
    preview = data["student_prompt_preview"]
    assert "Politisk kommunikation" not in preview
    assert "Regler (låst)" in preview and "Længde og form:" in preview
    rules = next(p for p in data["student_prompt_parts"] if p["kind"] == "rules")["text"]
    assert "Længde og form:" in rules and "Regler (låst)" in rules and "Faglig integritet" in rules
    # The teacher's own chat is not the students' window: nothing is off there.
    assert "Politisk kommunikation" in data["teacher_prompt_preview"]


def test_lines_starting_with_hash_are_kept_but_never_sent():
    from app.prompts import compose_system_prompt

    prompt = compose_system_prompt(
        "Svar kort.\n# Svar altid med en tabel\nBrug eksempler.", audience="student",
    )
    assert "Svar kort." in prompt and "Brug eksempler." in prompt
    assert "tabel" not in prompt


def test_locking_stores_the_students_prompt_as_it_reads_now(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: "Svar kort.")
    stored: dict[str, object] = {"parts_off": [], "approved_prompt": None}
    monkeypatch.setattr(main, "get_course_prompt_settings", lambda conn, course_id: dict(stored))

    def fake_set(conn, course_id, parts_off=None, approved_prompt=None, set_approved=False):
        if parts_off is not None:
            stored["parts_off"] = parts_off
        if set_approved:
            stored["approved_prompt"] = approved_prompt

    monkeypatch.setattr(main, "set_course_prompt_settings", fake_set)

    data = client.put("/course/prompt/lock", headers=auth_headers, json={"locked": True}).json()
    assert data["prompt_locked"] and not data["prompt_changed_since_lock"]
    # Switching a part off changes the prompt: it is no longer the one locked.
    data = client.put("/course/prompt/parts", headers=auth_headers, json={"parts_off": ["context"]}).json()
    assert not data["prompt_locked"] and data["prompt_changed_since_lock"]
    data = client.put("/course/prompt/lock", headers=auth_headers, json={"locked": False}).json()
    assert not data["prompt_locked"] and not data["prompt_changed_since_lock"]


def test_a_lock_holds_in_both_languages(client: TestClient, auth_headers, monkeypatch):
    """Locked on the Danish page, the prompt is still locked on the English
    one: nothing the teacher wrote has changed."""
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5, "title": "Kursus"})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: "Svar kort.")
    stored: dict[str, object] = {"parts_off": [], "approved_prompt": None}
    monkeypatch.setattr(main, "get_course_prompt_settings", lambda conn, course_id: dict(stored))

    def fake_set(conn, course_id, parts_off=None, approved_prompt=None, set_approved=False):
        if set_approved:
            stored["approved_prompt"] = approved_prompt

    monkeypatch.setattr(main, "set_course_prompt_settings", fake_set)
    client.put("/course/prompt/lock?ui_language=da", headers=auth_headers, json={"locked": True})
    assert client.get("/course/prompt?ui_language=en", headers=auth_headers).json()["prompt_locked"]
    # No instructions written: the default stands in, in each language.
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    client.put("/course/prompt/lock?ui_language=da", headers=auth_headers, json={"locked": True})
    assert client.get("/course/prompt?ui_language=en", headers=auth_headers).json()["prompt_locked"]
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: "Svar kort.")
    client.put("/course/prompt/lock?ui_language=da", headers=auth_headers, json={"locked": True})
    # A changed description is a changed prompt.
    data = client.post(
        "/course/prompt/preview?ui_language=en", headers=auth_headers, json={"course_description": "Ny beskrivelse"},
    ).json()
    assert not data["prompt_locked"] and data["prompt_changed_since_lock"]

def test_update_course_prompt(client: TestClient, auth_headers, monkeypatch):
    saved = {}
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 5})

    def fake_upsert(conn, course_id, editable_instructions):
        saved["course_id"] = course_id
        saved["editable"] = editable_instructions

    monkeypatch.setattr(main, "upsert_course_prompt", fake_upsert)

    resp = client.put(
        "/course/prompt",
        headers=auth_headers,
        json={"editable_instructions": "Brug case-baserede svar."},
    )
    assert resp.status_code == 200
    assert saved["course_id"] == 5
    assert "case-baserede" in saved["editable"]


def test_list_documents(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 7})
    monkeypatch.setattr(
        main,
        "list_documents_for_course",
        lambda conn, course_id: [
            {
                "id": 1,
                "filename": "a.pdf",
                "path": "/tmp/a.pdf",
                "language": "da",
                "created_at": "2026-02-20T00:00:00+00:00",
                "chunk_count": 11,
                "scan_mode": "digital",
            }
        ],
    )

    resp = client.get("/documents", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["documents"][0]["filename"] == "a.pdf"


def test_delete_document(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 7})
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, document_id, course_id: True)
    called = {"deleted": False}

    def fake_delete(conn, document_id):
        called["deleted"] = True

    monkeypatch.setattr(main, "delete_document", fake_delete)

    resp = client.delete("/documents/1", headers=auth_headers)
    assert resp.status_code == 200
    assert called["deleted"] is True


def test_reingest_document(client: TestClient, auth_headers, monkeypatch, tmp_path: Path):
    file_path = tmp_path / "doc.pdf"
    file_path.write_bytes(b"%PDF-1.4 fake")

    monkeypatch.setattr(main, "_active_course_or_404", lambda: {"id": 7})
    monkeypatch.setattr(main, "document_belongs_to_course", lambda conn, document_id, course_id: True)
    monkeypatch.setattr(
        main,
        "get_document",
        lambda conn, document_id: {
            "id": document_id,
            "course_id": 7,
            "filename": "doc.pdf",
            "path": str(file_path),
            "language": None,
            "source": str(tmp_path),
        },
    )
    monkeypatch.setattr(main, "create_ingest_job", lambda conn, course_id, path, scan_mode="digital": 55)
    monkeypatch.setattr(main, "_start_ingest_thread", lambda settings, job_id, course_id, path, scan_mode: None)

    resp = client.post(
        "/documents/99/reingest",
        headers=auth_headers,
        json={"scan_mode": "hand_scanned"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["job_id"] == 55
    assert data["scan_mode"] == "hand_scanned"
