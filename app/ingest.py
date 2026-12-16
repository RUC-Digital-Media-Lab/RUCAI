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
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pypdf import PdfReader

from .chunking import chunk_passages, group_paragraphs, iter_nonempty, normalize_text
from .config import Settings
from .content_roles import (
    CHUNK_ROLE_CONTENT,
    CHUNK_ROLE_FRONT_MATTER,
    CHUNK_ROLE_REFERENCE,
    CHUNK_ROLE_UNREADABLE,
    CHUNK_ROLES,
    classify_chunk_role,
    is_reference_heading,
    reference_list_start,
    unreadable_reason,
)
from .db import (
    add_block_document,
    clear_chunks,
    course_has_suggestions,
    get_connection,
    get_document,
    get_document_kind,
    get_or_create_document,
    insert_chunk,
    sample_document_chunks,
    set_document_ingest_report,
    set_document_language,
    set_document_questions,
    update_ingest_job,
)
from .moodle_import import match_plan
from .suggestions import generate_suggested_questions
from .embeddings import embed_text
from .orientation import fix_orientation
from .page_cleanup import restore_danish_letters, strip_running_lines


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
    if suffix in {".docx", ".pptx"}:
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


def _ocr_converter(settings: Settings) -> DocumentConverter:
    """Docling that reads every page from its image.

    For pages whose text layer is missing or gibberish. The Latin recognition
    model reads æ, ø and å; the one RapidOCR ships with reads only Chinese and
    plain Latin letters, and wrote "pa" for "på". It lives in data/models/ocr,
    and without it (or without onnxruntime) the shipped model is used.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import PdfFormatOption

    latin = Path(settings.data_root) / "models" / "ocr" / LATIN_OCR_MODEL
    try:
        import onnxruntime  # noqa: F401

        have_onnx = True
    except ImportError:
        have_onnx = False
    if latin.exists() and have_onnx:
        from rapidocr import LangRec, OCRVersion

        ocr = RapidOcrOptions(
            backend="onnxruntime",
            force_full_page_ocr=True,
            rec_model_path=str(latin),
            rapidocr_params={"Rec.lang_type": LangRec.LATIN, "Rec.ocr_version": OCRVersion.PPOCRV5},
        )
    else:
        logger.warning("Latin OCR model not available (%s); Danish letters will be read as plain a/o", latin)
        ocr = RapidOcrOptions(backend="torch", force_full_page_ocr=True)
    options = PdfPipelineOptions(do_ocr=True, ocr_options=ocr)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


LATIN_OCR_MODEL = "latin_PP-OCRv5_rec_mobile_infer.onnx"


def _page_kind(roles: list[str]) -> str:
    """What a page amounts to, for the report: read if any of it can answer."""
    if not roles:
        return "empty"
    if CHUNK_ROLE_CONTENT in roles:
        return "read"
    for role in (CHUNK_ROLE_UNREADABLE, CHUNK_ROLE_FRONT_MATTER, CHUNK_ROLE_REFERENCE):
        if role in roles:
            return role
    return "read"


def new_ingest_report(pages: int) -> dict:
    return {
        "pages": pages,
        "pages_read": 0,
        "pages_front_matter": 0,
        "pages_reference": 0,
        "pages_unreadable": 0,
        "pages_empty": 0,
        "pages_turned": 0,
        "pages_ocr": 0,
        "passages": {role: 0 for role in sorted(CHUNK_ROLES)},
    }


def _count_page(report: dict, roles: list[str]) -> None:
    kind = _page_kind(roles)
    key = {"read": "pages_read", "empty": "pages_empty"}.get(kind, f"pages_{kind}")
    report[key] += 1
    for role in roles:
        report["passages"][role] = report["passages"].get(role, 0) + 1


def read_pdf_pages(
    pdf_path: Path,
    settings: Settings,
    scan_mode: str = "digital",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    min_chars: int = 200,
) -> tuple[list[str], dict]:
    """The text of every page, and a report on how it was read.

    From the text layer, or by OCR where there is none or where it is
    gibberish -- after turning those pages upright, which corrects the file's
    rotation flags in place. Running heads are removed across the pages.
    Progress covers the first half of an ingest.
    """
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    steps = max(1, 2 * total_pages)
    report = new_ingest_report(total_pages)
    prefer_docling = scan_mode == "hand_scanned"

    # No text layer, or one a scanner produced from a page lying on its side.
    layers: list[str] = []
    for page_number in range(1, total_pages + 1):
        try:
            layers.append(normalize_text(extract_page_text_pypdf(reader, page_number)))
        except Exception:
            layers.append("")
    image_pages = [
        n for n, layer in enumerate(layers, start=1)
        if len(layer) < min_chars or unreadable_reason(layer)
    ]
    if image_pages:
        try:
            turned = fix_orientation(pdf_path, image_pages)
        except Exception:
            logger.warning("Could not check page orientation of %s", pdf_path.name, exc_info=True)
            turned = {}
        report["pages_turned"] = len(turned)
        if turned:
            reader = PdfReader(str(pdf_path))

    converter: Optional[DocumentConverter] = None
    ocr_converter: Optional[DocumentConverter] = None
    pdfium_document = None
    pdfium_pages_used = 0
    raw_pages: list[str] = []
    for page_number in range(1, total_pages + 1):
        raw_text = ""
        if page_number in image_pages:
            if ocr_converter is None:
                ocr_converter = _ocr_converter(settings)
            try:
                raw_text = extract_page_text_docling(ocr_converter, pdf_path, page_number)
                report["pages_ocr"] += 1
                if detect_language(raw_text) == "da":
                    raw_text = restore_danish_letters(raw_text)
            except Exception as exc:
                logger.warning("OCR failed on %s page %s: %s", pdf_path, page_number, exc)
        else:
            try:
                raw_text = extract_page_text_pypdf(reader, page_number)
            except Exception:
                raw_text = ""
            # pypdf sometimes returns text with the word spacing stripped.
            # Retry with pdfium and keep whichever reads more like real words.
            if run_together_ratio(normalize_text(raw_text)) > RUN_TOGETHER_THRESHOLD:
                if pdfium_document is None:
                    try:
                        pdfium_document = pdfium.PdfDocument(str(pdf_path))
                    except Exception as exc:
                        logger.warning("pdfium could not open %s: %s", pdf_path, exc)
                        pdfium_document = False
                if pdfium_document:
                    try:
                        alt = extract_page_text_pdfium(pdfium_document, page_number)
                        if normalize_text(alt) and run_together_ratio(normalize_text(alt)) < run_together_ratio(
                            normalize_text(raw_text)
                        ):
                            raw_text = alt
                            pdfium_pages_used += 1
                    except Exception as exc:
                        logger.warning("pdfium failed on %s page %s: %s", pdf_path, page_number, exc)
            if prefer_docling:
                if converter is None:
                    converter = DocumentConverter()
                try:
                    raw_text = extract_page_text_docling(converter, pdf_path, page_number)
                except Exception as exc:
                    logger.warning("Docling failed on %s page %s: %s", pdf_path, page_number, exc)
        raw_pages.append(raw_text or "")
        if progress_cb:
            progress_cb(page_number, steps)

    if pdfium_document:
        pdfium_document.close()
    if pdfium_pages_used:
        logger.info(
            "Used pdfium text extraction on %s of %s pages of %s (pypdf lost word spacing)",
            pdfium_pages_used,
            total_pages,
            pdf_path.name,
        )
    return strip_running_lines(raw_pages), report


def page_passages(
    raw_text: str,
    scan_mode: str = "digital",
    min_ocr_chars: int = 80,
    min_alpha_ratio: float = 0.5,
) -> list[tuple[str, str]]:
    """One page's passages with their roles, noise dropped.

    A page holding both the end of the text and the start of its reference
    list is split there first, so no passage straddles the two.
    """
    effective_min_alpha_ratio = 0.35 if scan_mode == "hand_scanned" else min_alpha_ratio
    text = normalize_text(raw_text)
    start = reference_list_start(text)
    parts = [text[:start], text[start:]] if start else [text]
    out = []
    for part in parts:
        for chunk in iter_nonempty(chunk_passages(part)):
            if is_ocr_noise(chunk, min_ocr_chars, effective_min_alpha_ratio):
                continue
            out.append((chunk, classify_chunk_role(chunk)))
    return out


# A group's own text, uploaded for supervision feedback. Searches read only
# 'content', so a draft is read by the feedback tool and by nothing else.
DRAFT_ROLE = "draft"


def ingest_pdf(
    pdf_path: Path,
    settings: Settings,
    course_id: int,
    scan_mode: str = "digital",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    kind: Optional[str] = None,
) -> tuple[int, int]:
    """Read a PDF into passages of about 300 words, one page at a time."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    raw_pages, report = read_pdf_pages(pdf_path, settings, scan_mode, progress_cb)
    total_pages = len(raw_pages)
    steps = max(1, 2 * total_pages)
    chunks_inserted = 0
    with get_connection(settings) as conn:
        doc_id = get_or_create_document(
            conn,
            course_id=course_id,
            path=str(pdf_path),
            filename=pdf_path.name,
            source=str(pdf_path.parent),
            kind=kind,
        )
        clear_chunks(conn, doc_id)
        is_draft = get_document_kind(conn, doc_id) == "draft"

        chunk_index = 0
        language_samples: list[str] = []
        for page_number, raw_text in enumerate(raw_pages, start=1):
            cleaned = normalize_text(raw_text)
            if cleaned and len(language_samples) < 6:
                language_samples.append(cleaned[:1500])
            roles: list[str] = []
            for chunk, role in page_passages(raw_text, scan_mode):
                role = DRAFT_ROLE if is_draft else role
                insert_chunk(
                    conn,
                    document_id=doc_id,
                    chunk_index=chunk_index,
                    page_start=page_number,
                    page_end=page_number,
                    section_title=None,
                    chunk_role=role,
                    content=chunk,
                    embedding=embed_text(chunk, settings),
                )
                roles.append(role)
                chunk_index += 1
                chunks_inserted += 1
            _count_page(report, roles)
            if progress_cb:
                progress_cb(total_pages + page_number, steps)

        if chunks_inserted == 0 and scan_mode == "hand_scanned":
            mineru_text = extract_text_mineru(pdf_path)
            mineru_cleaned = normalize_text(mineru_text)
            if mineru_cleaned:
                language_samples.append(mineru_cleaned[:3000])
                for chunk in iter_nonempty(chunk_passages(mineru_cleaned)):
                    role = DRAFT_ROLE if is_draft else classify_chunk_role(chunk)
                    insert_chunk(
                        conn,
                        document_id=doc_id,
                        chunk_index=chunk_index,
                        page_start=1,
                        page_end=1,
                        section_title="mineru_fallback",
                        chunk_role=role,
                        content=chunk,
                        embedding=embed_text(chunk, settings),
                    )
                    report["passages"][role] = report["passages"].get(role, 0) + 1
                    chunk_index += 1
                    chunks_inserted += 1

        if language_samples:
            set_document_language(conn, doc_id, detect_language(" ".join(language_samples)))

        if chunks_inserted == 0:
            raise RuntimeError(
                "No extractable text found. "
                "For scanned PDFs: choose hand_scanned and ensure OCR fallback dependencies are installed."
            )

        set_document_ingest_report(conn, doc_id, report)
        conn.commit()

    return doc_id, chunks_inserted


def ingest_docx(
    docx_path: Path,
    settings: Settings,
    course_id: int,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    kind: Optional[str] = None,
) -> tuple[int, int]:
    """Read a Word document into passages of joined paragraphs.

    A document has no pages, so a passage's "page" is the number of its first
    paragraph, as before.
    """
    if not docx_path.exists():
        raise FileNotFoundError(f"Missing DOCX: {docx_path}")

    document = Document(str(docx_path))
    paragraphs = [normalize_text(p.text) for p in document.paragraphs]
    nonempty = [p for p in paragraphs if p]
    # A reference list's heading starts a new group, so the last paragraphs
    # of the text and the first entries are never joined into one passage.
    cut = next((i for i, p in enumerate(nonempty) if i > 0 and is_reference_heading(p)), None)
    if cut is None:
        passages = group_paragraphs(nonempty)
    else:
        passages = group_paragraphs(nonempty[:cut]) + [
            (text, first + cut, last + cut) for text, first, last in group_paragraphs(nonempty[cut:])
        ]
    total_units = max(1, len(passages))
    report = new_ingest_report(0)

    with get_connection(settings) as conn:
        doc_id = get_or_create_document(
            conn,
            course_id=course_id,
            path=str(docx_path),
            filename=docx_path.name,
            source=str(docx_path.parent),
            kind=kind,
        )
        clear_chunks(conn, doc_id)
        is_draft = get_document_kind(conn, doc_id) == "draft"

        chunks_inserted = 0
        for chunk_index, (text, first, last) in enumerate(passages):
            role = DRAFT_ROLE if is_draft else classify_chunk_role(text)
            insert_chunk(
                conn,
                document_id=doc_id,
                chunk_index=chunk_index,
                page_start=first,
                page_end=last,
                section_title=None,
                chunk_role=role,
                content=text,
                embedding=embed_text(text, settings),
            )
            report["passages"][role] = report["passages"].get(role, 0) + 1
            chunks_inserted += 1
            if progress_cb:
                progress_cb(chunk_index + 1, total_units)

        if nonempty:
            set_document_language(conn, doc_id, detect_language(" ".join(p[:1500] for p in nonempty[:12])))

        set_document_ingest_report(conn, doc_id, report)
        conn.commit()

    return doc_id, chunks_inserted


def _shape_lines(shape) -> list[str]:
    """The text a shape shows, a line per paragraph or table row. Groups are
    opened, so text inside a grouped diagram is not lost."""
    lines: list[str] = []
    if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
        for inner in shape.shapes:
            lines.extend(_shape_lines(inner))
        return lines
    if getattr(shape, "has_table", False) and shape.has_table:
        for row in shape.table.rows:
            cells = [normalize_text(cell.text) for cell in row.cells]
            line = " | ".join(c for c in cells if c)
            if line:
                lines.append(line)
        return lines
    if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
        for paragraph in shape.text_frame.paragraphs:
            line = normalize_text("".join(run.text for run in paragraph.runs))
            if line:
                lines.append(line)
    return lines


def read_pptx_slides(pptx_path: Path) -> list[tuple[int, str]]:
    """(slide number, text) for every slide that has text, title first.

    The speaker notes are left out on purpose: they are the teacher's own
    reminders, and the slides may be published to students.
    """
    deck = Presentation(str(pptx_path))
    slides: list[tuple[int, str]] = []
    for number, slide in enumerate(deck.slides, start=1):
        title_shape = slide.shapes.title
        lines = _shape_lines(title_shape) if title_shape is not None else []
        for shape in slide.shapes:
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            lines.extend(_shape_lines(shape))
        text = normalize_text(" ".join(lines))
        if text:
            slides.append((number, text))
    return slides


def ingest_pptx(
    pptx_path: Path,
    settings: Settings,
    course_id: int,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    kind: Optional[str] = None,
) -> tuple[int, int]:
    """Read a slide deck into passages of neighbouring slides.

    A slide holds a few lines, so slides are joined like a Word document's
    paragraphs, and a passage's "page" is the number of its first slide --
    what a citation should point the reader to.
    """
    if not pptx_path.exists():
        raise FileNotFoundError(f"Missing PPTX: {pptx_path}")

    slides = read_pptx_slides(pptx_path)
    numbers = [number for number, _ in slides]
    passages = [
        (text, numbers[first - 1], numbers[last - 1])
        for text, first, last in group_paragraphs([text for _, text in slides])
    ]
    total_units = max(1, len(passages))
    # Counted in slides, not pages: every slide with text is read, and a
    # slide that is only a picture has nothing to read.
    report = new_ingest_report(len(Presentation(str(pptx_path)).slides))
    report["unit"] = "slides"
    report["pages_read"] = len(numbers)

    with get_connection(settings) as conn:
        doc_id = get_or_create_document(
            conn,
            course_id=course_id,
            path=str(pptx_path),
            filename=pptx_path.name,
            source=str(pptx_path.parent),
            kind=kind,
        )
        clear_chunks(conn, doc_id)
        is_draft = get_document_kind(conn, doc_id) == "draft"

        chunks_inserted = 0
        for chunk_index, (text, first, last) in enumerate(passages):
            role = DRAFT_ROLE if is_draft else classify_chunk_role(text)
            insert_chunk(
                conn,
                document_id=doc_id,
                chunk_index=chunk_index,
                page_start=first,
                page_end=last,
                section_title=None,
                chunk_role=role,
                content=text,
                embedding=embed_text(text, settings),
            )
            report["passages"][role] = report["passages"].get(role, 0) + 1
            chunks_inserted += 1
            if progress_cb:
                progress_cb(chunk_index + 1, total_units)

        if chunks_inserted == 0:
            raise RuntimeError("No text found on the slides. Slides that are only pictures cannot be read.")

        set_document_language(conn, doc_id, detect_language(" ".join(t[:1500] for _, t in slides[:12])))
        set_document_ingest_report(conn, doc_id, report)
        conn.commit()

    return doc_id, chunks_inserted


def ingest_document(
    input_path: Path,
    settings: Settings,
    course_id: int,
    scan_mode: str = "digital",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    kind: Optional[str] = None,
) -> tuple[int, int]:
    suffix = input_path.suffix.lower()
    if suffix == ".pdf":
        return ingest_pdf(
            pdf_path=input_path,
            settings=settings,
            course_id=course_id,
            scan_mode=scan_mode,
            progress_cb=progress_cb,
            kind=kind,
        )
    if suffix == ".docx":
        return ingest_docx(
            docx_path=input_path,
            settings=settings,
            course_id=course_id,
            progress_cb=progress_cb,
            kind=kind,
        )
    if suffix == ".pptx":
        return ingest_pptx(
            pptx_path=input_path,
            settings=settings,
            course_id=course_id,
            progress_cb=progress_cb,
            kind=kind,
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


def place_in_plan(settings: Settings, course_id: int, doc_id: int, block_id: Optional[int] = None) -> None:
    """Put a newly read text where it belongs: in the kursusgang it was
    dropped on, and against the plan's missing texts it answers to.
    The text is read in either way, so a failure here only logs."""
    try:
        with get_connection(settings) as conn:
            if block_id is not None:
                add_block_document(conn, block_id, course_id, doc_id)
            match_plan(conn, course_id, document_id=doc_id)
            conn.commit()
    except Exception:
        logger.warning("Could not place document %s in the course plan", doc_id, exc_info=True)


def process_ingest_job(
    settings: Settings,
    job_id: int,
    course_id: int,
    input_path: Path,
    scan_mode: str = "digital",
    kind: Optional[str] = None,
    block_id: Optional[int] = None,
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
            kind=kind,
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
        if kind != "draft":
            place_in_plan(settings, course_id, doc_id, block_id)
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
