"""A student's draft read from .docx or .pdf into the chat, and not kept."""

import io

import pytest
from docx import Document

import app.main as main
from app import draft_reader
from app.auth import require_student_auth


def _docx(paragraphs) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _pdf(text: str) -> bytes:
    """The smallest PDF with a text layer, written by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


def test_a_docx_draft_keeps_its_paragraphs():
    text = draft_reader.read_draft("opgave.docx", _docx(["Indledning om   problemet.", "", "Andet afsnit."]))
    assert text == "Indledning om problemet.\n\nAndet afsnit."


def test_a_pdf_draft_is_read_from_its_text_layer():
    assert "Min problemformulering" in draft_reader.read_draft("opgave.pdf", _pdf("Min problemformulering"))


def test_other_files_and_empty_ones_are_refused_in_words_a_student_can_use():
    with pytest.raises(draft_reader.DraftError, match="docx"):
        draft_reader.read_draft("opgave.pages", b"x")
    with pytest.raises(draft_reader.DraftError, match="ingen tekst"):
        draft_reader.read_draft("tom.docx", _docx([]))
    with pytest.raises(draft_reader.DraftError, match="kunne ikke læses"):
        draft_reader.read_draft("rod.pdf", b"not a pdf at all")


@pytest.fixture
def student(client):
    main.app.dependency_overrides[require_student_auth] = lambda: 7
    yield client
    main.app.dependency_overrides.pop(require_student_auth, None)


def test_the_draft_comes_back_as_text_and_nothing_is_kept(student, tmp_path):
    before = sorted(p for p in tmp_path.rglob("*"))
    r = student.post("/student/draft", files={"file": ("opgave.docx", _docx(["Et afsnit."]), "application/octet-stream")})
    assert r.status_code == 200, r.text
    assert r.json() == {"filename": "opgave.docx", "text": "Et afsnit.", "chars": 10}
    assert sorted(p for p in tmp_path.rglob("*")) == before, "no file written to data or uploads"


def test_a_draft_longer_than_the_chat_takes_is_refused(student):
    long = ["x" * 900] * 9
    r = student.post("/student/draft", files={"file": ("lang.docx", _docx(long), "application/octet-stream")})
    assert r.status_code == 400 and "7.000" in r.json()["detail"]


def test_the_draft_needs_a_student_session(client):
    assert client.post("/student/draft", files={"file": ("a.docx", b"x", "application/octet-stream")}).status_code == 401


def test_words_in_the_draft_do_not_trip_the_guards_meant_for_the_question():
    """An assignment about teaching says "didaktisk"; that used to get the
    canned "this chat is for students" reply instead of feedback."""
    draft = "Spørgsmål om feedback\n\n--- Udkast: opgave.docx ---\nEn didaktisk analyse af en færdig analyse."
    assert main._student_query_policy(main._students_own_words(draft)) == "ok"
    assert main._student_query_policy(main._students_own_words("Lav en didaktisk undervisningsplan")) == "teacher_facing"


def test_a_conversation_is_named_after_the_question_not_the_draft():
    message = "Giv mig feedback på mit udkast.\n\n--- Udkast: opgave.docx ---\nFeedback er vigtigt …"
    assert main._students_own_words(message) == "Giv mig feedback på mit udkast."


def _window(client, monkeypatch, searched):
    from app.auth import hash_password

    instance = {"id": 89, "name": "Workshop", "instance_code": "DRAFT234", "password_hash": hash_password("pw1234"),
                "is_active": True, "effective_system_prompt_snapshot": "You help students."}
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: instance)
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, _id: instance)
    monkeypatch.setattr(main, "_window_slots", lambda conn, iid: [])
    monkeypatch.setattr(main, "list_instance_roles", lambda *a, **k: [])
    monkeypatch.setattr(main, "create_student_conversation", lambda *a, **k: 1)
    monkeypatch.setattr(main, "insert_student_chat_message", lambda *a, **k: None)
    monkeypatch.setattr(main, "get_student_conversation", lambda *a, **k: None)
    monkeypatch.setattr(main, "instance_documents", lambda settings, iid: [(1, ["text.pdf"])])
    passage = {"filename": "text.pdf", "document_id": 1, "page_start": 3, "chunk_index": 3,
               "content": "A passage.", "origin": "course", "chunk_role": "content"}
    monkeypatch.setattr(main, "search_instance_chunks",
                        lambda *a, **k: searched.append(k.get("include_reference_chunks", False)) or [passage])
    prompts = []
    monkeypatch.setattr(main, "chat_with_config", lambda messages, s, c: prompts.append(messages) or "Feedback [1]")
    client.post("/student/login", json={"instance_code": "DRAFT234", "password": "pw1234"})
    return prompts


DANISH_DRAFT = ("\n\n--- Draft: opgave.docx ---\nPrivilegier og digital indignation. Jeg vil undersøge, hvordan "
                "det er, at folk deler og reagerer på det, de ser, og hvad det betyder for den offentlige debat.")


def test_with_a_draft_no_reference_lists_are_searched_or_shown(client, monkeypatch):
    """Searched with a whole draft, the reference lists gave the opening of
    some list ("References Achen, C. H. ...") under feedback that never used it."""
    searched = []
    _window(client, monkeypatch, searched)
    resp = client.post("/student/chat", json={"message": "How can the texts help me?" + DANISH_DRAFT})
    assert resp.status_code == 200, resp.text
    assert resp.json()["reference_mentions"] == []
    assert True not in searched, "the reference lists were not searched at all"


def test_no_question_searches_the_reference_lists_any_more(client, monkeypatch):
    """One box under the answer -- the sources it used. "Literature the texts
    refer to" is gone, and with it the search that fed it."""
    searched = []
    _window(client, monkeypatch, searched)
    resp = client.post("/student/chat", json={"message": "What is disinformation?"})
    assert resp.json()["reference_mentions"] == []
    assert searched and True not in searched


def test_an_english_question_about_a_danish_draft_is_answered_in_english(client, monkeypatch):
    prompts = _window(client, monkeypatch, [])
    client.post("/student/chat", json={"message": "How can the texts help me understand my idea?" + DANISH_DRAFT})
    rendered = main._render_messages(prompts[0])
    assert "Answer in English" in rendered or "in English" in rendered, rendered[-600:]
