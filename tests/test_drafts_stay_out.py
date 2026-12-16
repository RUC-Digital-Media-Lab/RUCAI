"""A group's draft is read by the feedback tool and by nothing else.

Before drafts had their own place, a supervisor uploaded them among the
literature, and the chat and the students' chat window could cite the group's
own text back to them as a source.
"""

from pathlib import Path
from types import SimpleNamespace

import app.ingest as ingest

DB = Path("app/db.py").read_text(encoding="utf-8")


def test_every_copy_into_a_chat_window_leaves_drafts_out():
    start = DB.index("def copy_course_chunks_to_instance")
    whole = DB[start:DB.index("\ndef ", start + 10)]
    start = DB.index("def copy_block_chunks_to_instance")
    block = DB[start:DB.index("\ndef ", start + 10)]
    assert "chunk_role <> 'draft'" in whole
    assert "chunk_role <> 'draft'" in block
    # Slides are left out too, unless the teacher chose to include them.
    assert "(%s OR NOT d.is_slides)" in whole and "(%s OR NOT d.is_slides)" in block


def test_slides_are_recognised_by_their_name_even_as_pdf():
    from app.db import looks_like_slides
    assert looks_like_slides("20261130-192538-Slides_25-11.pdf")
    assert looks_like_slides("Lecture slides week 3.pdf") and looks_like_slides("deck.pptx")
    assert not looks_like_slides("20261130-192538-Nyhedsinfluencere_Intro.pdf")
    assert not looks_like_slides("Slideshow-studier.pdf")
    assert not looks_like_slides("Goffman_Erving_The_Presentation_of_Self_in_Everyday_Life.pdf")


def test_the_feedback_tool_still_reads_the_draft():
    start = DB.index("def read_document_text")
    assert "chunk_role IN ('content', 'draft')" in DB[start:start + 1500]


def test_re_reading_a_document_keeps_it_a_draft():
    start = DB.index("def get_or_create_document")
    assert "COALESCE(%s, documents.kind)" in DB[start:start + 1500]


def test_a_drafts_passages_are_all_stored_as_draft(monkeypatch, tmp_path):
    """Whatever the classifier thinks of a passage, a draft is not literature."""
    docx = tmp_path / "udkast.docx"
    docx.write_bytes(b"x")
    inserted = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def commit(self):
            pass

    monkeypatch.setattr(ingest, "get_connection", lambda s: Conn())
    monkeypatch.setattr(ingest, "get_or_create_document", lambda conn, **kw: 9)
    monkeypatch.setattr(ingest, "get_document_kind", lambda conn, doc: "draft")
    monkeypatch.setattr(ingest, "clear_chunks", lambda conn, doc: None)
    monkeypatch.setattr(ingest, "embed_text", lambda text, settings: [0.0])
    monkeypatch.setattr(ingest, "insert_chunk", lambda conn, **kw: inserted.append(kw["chunk_role"]))
    monkeypatch.setattr(
        ingest, "Document",
        lambda path: SimpleNamespace(paragraphs=[SimpleNamespace(text="Litteraturliste"), SimpleNamespace(text="Vores analyse")]),
    )
    monkeypatch.setattr(
        ingest, "group_paragraphs",
        lambda paras: [("Litteraturliste\nHansen, A. (2020). Bog. København: Forlag.", 1, 1), ("Vores analyse viser …", 2, 2)],
    )
    try:
        ingest.ingest_docx(docx, settings=None, course_id=1, kind="draft")
    except Exception:
        pass
    assert inserted and set(inserted) == {"draft"}
