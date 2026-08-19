from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import re

import pypdfium2 as pdfium
from docling.document_converter import DocumentConverter
from docx import Document
from pypdf import PdfReader

from .chunking import chunk_text, iter_nonempty, normalize_text
from .config import Settings
from .content_roles import classify_chunk_role
from .db import (
    clear_chunks,
    course_has_suggestions,
    get_connection,
    get_document,
    get_or_create_document,
    insert_chunk,
    sample_document_chunks,
    set_document_language,
    set_document_questions,
    update_ingest_job,
)
from .suggestions import generate_suggested_questions
from .embeddings import embed_text


logger = logging.getLogger("rucai.ingest")


def extract_page_text_pypdf(reader: PdfReader, page_number: int) -> str:
    page = reader.pages[page_number - 1]
    return page.extract_text() or ""


def extract_page_text_pdfium(pdf_document, page_number: int) -> str:
    """Second opinion on text extraction.

    Some PDFs (notably certain academic typesetting) make pypdf drop the
    spaces between words, which wrecks embeddings and retrieval. pdfium reads
    the same text layer but reconstructs word breaks correctly.
    """
    page = pdf_document[page_number - 1]
    return page.get_textpage().get_text_range() or ""


def run_together_ratio(text: str) -> float:
    """Share of tokens long enough to be several words stuck together.

    Clean text sits around 0.2-0.5%; extraction that has lost its spaces runs
    several percent and upwards. The floor is deliberately low: badly extracted
    pages have *fewer* tokens precisely because words are glued together, so a
    high floor would hide exactly the pages that need the fallback. A false
    positive is harmless — the alternative extraction is only kept when it
    scores better.
    """
    tokens = re.findall(r"\S+", text or "")
    if len(tokens) < 8:
        return 0.0
    return sum(1 for token in tokens if len(token) > 20) / len(tokens)


# Above this share of run-together tokens, retry the page with pdfium.
RUN_TOGETHER_THRESHOLD = 0.02


def detect_scan_mode(path: Path) -> tuple[str, str]:
    """Guess whether a document is digitally produced or hand-scanned.

    Returns (mode, confidence) where mode is 'digital' or 'hand_scanned' and
    confidence is 'high' or 'low'. Digital PDFs carry an embedded text layer
    (hundreds of characters per page); hand-scanned PDFs are images with
    little or no extractable text. The ambiguous middle band (e.g. partially
    OCR'd scans) is returned with low confidence so the teacher can confirm.
    """
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return "digital", "high"

    try:
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        if page_count == 0:
            return "hand_scanned", "low"
        sample_pages = min(page_count, 5)
        char_counts = []
        for page_number in range(1, sample_pages + 1):
            try:
                text = extract_page_text_pypdf(reader, page_number)
            except Exception:
                text = ""
            char_counts.append(len("".join(text.split())))
        avg_chars = sum(char_counts) / len(char_counts)
        pages_with_text = sum(1 for c in char_counts if c >= 100)
    except Exception:
        # Unreadable with pypdf: treat as a scan, but let the teacher confirm.
        return "hand_scanned", "low"

    if avg_chars >= 200 and pages_with_text >= max(1, len(char_counts) - 1):
        return "digital", "high"
    if avg_chars <= 20:
        return "hand_scanned", "high"
    return ("digital" if avg_chars >= 100 else "hand_scanned"), "low"


def extract_page_text_docling(
    converter: DocumentConverter, pdf_path: Path, page_number: int
) -> str:
    result = converter.convert(str(pdf_path), page_range=(page_number, page_number))
    if result.document is None:
        return ""
    return result.document.export_to_text()


def is_ocr_noise(text: str, min_chars: int, min_alpha_ratio: float) -> bool:
    nonspace = [c for c in text if not c.isspace()]
    if len(nonspace) < min_chars:
        return False
    alpha = sum(1 for c in nonspace if c.isalpha())
    ratio = alpha / len(nonspace) if nonspace else 0.0
    return ratio < min_alpha_ratio


def extract_text_mineru(pdf_path: Path) -> str:
    mineru_cmd = shutil.which("mineru")
    if not mineru_cmd:
        raise RuntimeError(
            "MinerU fallback unavailable. Install with: uv pip install -U \"mineru[all]\" "
            "and ensure 'mineru' is available in PATH."
        )

    with tempfile.TemporaryDirectory(prefix="rucai-mineru-") as tmpdir:
        cmd = [mineru_cmd, "-p", str(pdf_path), "-o", tmpdir, "-b", "pipeline"]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=900,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"MinerU failed: {err[-800:]}")

        md_files = sorted(Path(tmpdir).rglob("*.md"))
        if not md_files:
            return ""

        texts = []
        for md in md_files:
            try:
                content = md.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            cleaned = normalize_text(content)
            if cleaned:
                texts.append(cleaned)
        return "\n\n".join(texts)


def detect_language(text: str) -> str:
    lowered = text.lower()
    danish_markers = [" og ", " det ", " der ", " ikke ", " med ", " til ", " en ", " et "]
    english_markers = [" the ", " and ", " is ", " are ", " with ", " for ", " to ", " of "]

    da_score = sum(lowered.count(m) for m in danish_markers)
    en_score = sum(lowered.count(m) for m in english_markers)
    da_score += lowered.count("æ") + lowered.count("ø") + lowered.count("å")

    if da_score == 0 and en_score == 0:
        return "unknown"
    if da_score >= en_score:
        return "da"
    return "en"


def ingest_pdf(
    pdf_path: Path,
    settings: Settings,
    course_id: int,
    scan_mode: str = "digital",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    min_chars: int = 200,
    max_words: int = 800,
    overlap: int = 100,
    min_ocr_chars: int = 80,
    min_alpha_ratio: float = 0.5,
) -> tuple[int, int]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    converter: Optional[DocumentConverter] = None
    pdfium_document = None
    pdfium_pages_used = 0
    chunks_inserted = 0
    prefer_docling = scan_mode == "hand_scanned"
    effective_min_alpha_ratio = 0.35 if prefer_docling else min_alpha_ratio

    with get_connection(settings) as conn:
        doc_id = get_or_create_document(
            conn,
            course_id=course_id,
            path=str(pdf_path),
            filename=pdf_path.name,
            source=str(pdf_path.parent),
        )
        clear_chunks(conn, doc_id)

        chunk_index = 0
        language_samples: list[str] = []
        for page_number in range(1, total_pages + 1):
            raw_text = extract_page_text_pypdf(reader, page_number)
            cleaned = normalize_text(raw_text)

            # pypdf sometimes returns text with the word spacing stripped.
            # Retry with pdfium and keep whichever reads more like real words.
            if run_together_ratio(cleaned) > RUN_TOGETHER_THRESHOLD:
                if pdfium_document is None:
                    try:
                        pdfium_document = pdfium.PdfDocument(str(pdf_path))
                    except Exception as exc:
                        logger.warning("pdfium could not open %s: %s", pdf_path, exc)
                        pdfium_document = False
                if pdfium_document:
                    try:
                        alt_cleaned = normalize_text(
                            extract_page_text_pdfium(pdfium_document, page_number)
                        )
                        if alt_cleaned and run_together_ratio(alt_cleaned) < run_together_ratio(cleaned):
                            cleaned = alt_cleaned
                            pdfium_pages_used += 1
                    except Exception as exc:
                        logger.warning(
                            "pdfium failed on %s page %s: %s", pdf_path, page_number, exc
                        )

            use_docling = prefer_docling or len(cleaned) < min_chars
            if use_docling:
                if converter is None:
                    converter = DocumentConverter()
                try:
                    docling_text = extract_page_text_docling(
                        converter, pdf_path, page_number
                    )
                    cleaned = normalize_text(docling_text)
                except Exception as exc:
                    logger.warning(
                        "Docling failed on %s page %s: %s", pdf_path, page_number, exc
                    )

            if not cleaned:
                if progress_cb:
                    progress_cb(page_number, total_pages)
                continue
            if len(language_samples) < 6:
                language_samples.append(cleaned[:1500])

            for chunk in iter_nonempty(chunk_text(cleaned, max_words, overlap)):
                if is_ocr_noise(chunk, min_ocr_chars, effective_min_alpha_ratio):
                    continue

                embedding = embed_text(chunk, settings)
                insert_chunk(
                    conn,
                    document_id=doc_id,
                    chunk_index=chunk_index,
                    page_start=page_number,
                    page_end=page_number,
                    section_title=None,
                    chunk_role=classify_chunk_role(chunk),
                    content=chunk,
                    embedding=embedding,
                )
                chunk_index += 1
                chunks_inserted += 1

            if progress_cb:
                progress_cb(page_number, total_pages)

        if pdfium_pages_used:
            logger.info(
                "Used pdfium text extraction on %s of %s pages of %s (pypdf lost word spacing)",
                pdfium_pages_used,
                total_pages,
                pdf_path.name,
            )

        if language_samples:
            detected = detect_language(" ".join(language_samples))
            set_document_language(conn, doc_id, detected)

        if chunks_inserted == 0 and scan_mode == "hand_scanned":
            mineru_text = extract_text_mineru(pdf_path)
            mineru_cleaned = normalize_text(mineru_text)
            if mineru_cleaned:
                if len(language_samples) < 3:
                    language_samples.append(mineru_cleaned[:3000])
                for chunk in iter_nonempty(chunk_text(mineru_cleaned, max_words, overlap)):
                    embedding = embed_text(chunk, settings)
                    insert_chunk(
                        conn,
                        document_id=doc_id,
                        chunk_index=chunk_index,
                        page_start=1,
                        page_end=1,
                        section_title="mineru_fallback",
                        chunk_role=classify_chunk_role(chunk),
                        content=chunk,
                        embedding=embedding,
                    )
                    chunk_index += 1
                    chunks_inserted += 1
                detected = detect_language(" ".join(language_samples))
                set_document_language(conn, doc_id, detected)

        if chunks_inserted == 0:
            raise RuntimeError(
                "No extractable text found. "
                "For scanned PDFs: choose hand_scanned and ensure OCR fallback dependencies are installed."
            )

        conn.commit()

    return doc_id, chunks_inserted


def ingest_docx(
    docx_path: Path,
    settings: Settings,
    course_id: int,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    max_words: int = 800,
    overlap: int = 100,
) -> tuple[int, int]:
    if not docx_path.exists():
        raise FileNotFoundError(f"Missing DOCX: {docx_path}")

    document = Document(str(docx_path))
    paragraphs = [normalize_text(p.text) for p in document.paragraphs]
    nonempty = [p for p in paragraphs if p]
    total_units = max(1, len(nonempty))

    with get_connection(settings) as conn:
        doc_id = get_or_create_document(
            conn,
            course_id=course_id,
            path=str(docx_path),
            filename=docx_path.name,
            source=str(docx_path.parent),
        )
        clear_chunks(conn, doc_id)

        chunk_index = 0
        chunks_inserted = 0
        language_samples: list[str] = []
        for idx, text in enumerate(nonempty, start=1):
            if len(language_samples) < 12:
                language_samples.append(text[:1500])
            for chunk in iter_nonempty(chunk_text(text, max_words, overlap)):
                embedding = embed_text(chunk, settings)
                insert_chunk(
                    conn,
                    document_id=doc_id,
                    chunk_index=chunk_index,
                    page_start=idx,
                    page_end=idx,
                    section_title=None,
                    chunk_role=classify_chunk_role(chunk),
                    content=chunk,
                    embedding=embedding,
                )
                chunk_index += 1
                chunks_inserted += 1

            if progress_cb:
                progress_cb(idx, total_units)

        if language_samples:
            detected = detect_language(" ".join(language_samples))
            set_document_language(conn, doc_id, detected)

        conn.commit()

    return doc_id, chunks_inserted


def ingest_document(
    input_path: Path,
    settings: Settings,
    course_id: int,
    scan_mode: str = "digital",
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> tuple[int, int]:
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return ingest_pdf(
            pdf_path=input_path,
            settings=settings,
            course_id=course_id,
            scan_mode=scan_mode,
            progress_cb=progress_cb,
        )
    if suffix == ".docx":
        return ingest_docx(
            docx_path=input_path,
            settings=settings,
            course_id=course_id,
            progress_cb=progress_cb,
        )
    raise ValueError(f"Unsupported file type: {input_path.name}")


def build_document_suggestions(settings: Settings, document_id: int) -> list[str]:
    """Ask the model for three questions this document can answer."""
    try:
        with get_connection(settings) as conn:
            document = get_document(conn, document_id) or {}
            # One document's worth of questions is enough to show what the
            # platform does. Generating them for every file in a bulk upload
            # would mean dozens of sequential model calls for no extra gain.
            if document.get("course_id") and course_has_suggestions(conn, int(document["course_id"])):
                return []
            excerpts = sample_document_chunks(conn, document_id)
        if not excerpts:
            return []
        title = document.get("display_name") or document.get("filename") or ""
        questions = generate_suggested_questions(
            title, excerpts, document.get("language"), settings
        )
        if questions:
            with get_connection(settings) as conn:
                set_document_questions(conn, document_id, questions)
                conn.commit()
        return questions
    except Exception:
        logger.warning("Could not build suggestions for document %s", document_id, exc_info=True)
        return []


def process_ingest_job(
    settings: Settings,
    job_id: int,
    course_id: int,
    input_path: Path,
    scan_mode: str = "digital",
) -> None:
    try:
        with get_connection(settings) as conn:
            update_ingest_job(conn, job_id, status="running", progress=0, error=None)
            conn.commit()

        def progress(page: int, total: int) -> None:
            pct = min(99, int((page / max(total, 1)) * 100))
            with get_connection(settings) as conn:
                update_ingest_job(conn, job_id, status="running", progress=pct, error=None)
                conn.commit()

        doc_id, _ = ingest_document(
            input_path=input_path,
            settings=settings,
            course_id=course_id,
            scan_mode=scan_mode,
            progress_cb=progress,
        )

        with get_connection(settings) as conn:
            update_ingest_job(
                conn,
                job_id,
                status="done",
                progress=100,
                error=None,
                document_id=doc_id,
            )
            conn.commit()

        # The upload is complete at this point. Suggestions are a bonus on top,
        # so they run afterwards and can never turn a good ingest into a failed
        # one.
        build_document_suggestions(settings, doc_id)
    except Exception as exc:
        logger.exception("Ingest job %s failed", job_id)
        with get_connection(settings) as conn:
            update_ingest_job(
                conn,
                job_id,
                status="failed",
                progress=100,
                error=str(exc),
            )
            conn.commit()
