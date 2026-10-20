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
