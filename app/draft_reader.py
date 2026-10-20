"""A student's own draft, read from a file into the chat -- and not kept.

The text goes into the conversation the way pasted text would; the file itself
is read from memory and dropped. Nothing is written to the uploads folder or
the documents table, so a draft never becomes course material and never
shows up in anyone's search.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pypdfium2 as pdfium
from docx import Document
from pypdf import PdfReader

# A one-page assignment is a few kilobytes of text; a PDF with pictures in it
# can still be a few megabytes. Past this it is not a one-page draft.
MAX_DRAFT_BYTES = 10 * 1024 * 1024
SUFFIXES = {".pdf", ".docx"}


class DraftError(ValueError):
    """Said to the student as it stands, so it is written for them."""


def _tidy(text: str) -> str:
    """Paragraphs kept, everything else about whitespace evened out."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _read_docx(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    # A table in an assignment is usually part of the argument.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(p for p in parts if p.strip())


def _read_pdf(data: bytes) -> str:
    pages = []
    try:
        pdf = pdfium.PdfDocument(data)
        try:
            for i in range(len(pdf)):
                pages.append(pdf[i].get_textpage().get_text_range() or "")
        finally:
            pdf.close()
    except Exception:
        pages = []
    # pdfium keeps the spaces some typesetting loses; pypdf reads what it cannot.
    if not "".join(pages).strip():
        reader = PdfReader(io.BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages]
    return "\n\n".join(pages)


def read_draft(filename: str, data: bytes, language: str = "da") -> str:
    en = language == "en"
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUFFIXES:
        raise DraftError("Only .docx and .pdf files can be read." if en else "Kun .docx- og .pdf-filer kan læses ind.")
    if len(data) > MAX_DRAFT_BYTES:
        raise DraftError(
            "The file is larger than 10 MB – is it really a one-page draft?"
            if en else "Filen er over 10 MB – er det virkelig et udkast på én side?"
        )
    try:
        text = _read_docx(data) if suffix == ".docx" else _read_pdf(data)
    except Exception:
        raise DraftError(
            "The file could not be read. Save it again as .docx or .pdf and try once more."
            if en else "Filen kunne ikke læses. Gem den igen som .docx eller .pdf, og prøv en gang til."
        ) from None
    text = _tidy(text)
    if not text:
        raise DraftError(
            "There is no text in the file. If it is a scan or a photo, save the draft from Word as .docx instead."
            if en else "Der er ingen tekst i filen. Er det en scanning eller et billede, så gem udkastet fra Word som .docx i stedet."
        )
    return text
