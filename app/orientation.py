"""Turning scanned pages the right way up before they are read.

A scanner stores a page as an image and a rotation flag. When the flag is
wrong -- the Elmelund chapter was flagged 270 degrees and lay on its side --
every reader of the file sees the page turned, and OCR reads it anyway:
"jeuawepuny" is "fundamental" upside down. The answers were built on that.

Which way is up is found by reading: each candidate rotation is OCR'd and
the one with the most small words ("og", "the", "och") wins, weighted by
how sure the OCR was. Sideways text yields almost none; upside-down text
yields a few, less surely. The file's rotation flag is then corrected in
place, which changes no pixels, so "Vis i teksten" shows the page upright too.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from statistics import mean
from typing import Dict, List, NamedTuple

from .content_roles import count_function_words

logger = logging.getLogger("rucai.orientation")

ROTATIONS = (0, 90, 180, 270)
# Small enough to be quick, large enough for OCR to read body text.
_RENDER_SCALE = 0.8
# Below this many small words there is too little text to judge (a figure,
# a blank page), and the page is left as it is.
_MIN_SMALL_WORDS = 8
# How much better a rotation must read than the page as it is. Upside-down
# text still yields some words, so the winner must win clearly.
_MARGIN = 1.25
# A page reading this well as it is needs no other rotation tried.
_UPRIGHT_SHARE = 0.18
_UPRIGHT_SMALL_WORDS = 15

_engine = None


class Reading(NamedTuple):
    score: float
    small_words: int
    share: float


def _ocr():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR

        try:
            _engine = RapidOCR()
        except Exception:
            # Without onnxruntime the torch models shipped with RapidOCR work.
            from rapidocr import EngineType

            _engine = RapidOCR(params={
                "Det.engine_type": EngineType.TORCH,
                "Cls.engine_type": EngineType.TORCH,
                "Rec.engine_type": EngineType.TORCH,
            })
    return _engine


def read_image(image) -> Reading:
    import numpy as np

    out = _ocr()(np.array(image.convert("RGB")))
    text = " ".join(out.txts or [])
    words = len(text.split())
    small = count_function_words(text)
    confidence = mean(out.scores) if out.scores else 0.0
    return Reading(small * confidence, small, small / words if words else 0.0)


def upright_rotation(image, previous: int = 0, reader=read_image) -> int:
    """Degrees clockwise that turn this page image upright; 0 when unsure.

    `previous` is what the last page needed: a book scanned sideways is
    usually sideways throughout, so it is tried first and, if it clearly
    reads, the other rotations are not.
    """
    def turned(angle: int):
        return image.rotate(-angle, expand=True) if angle else image

    as_is = reader(turned(0))
    if previous == 0:
        if as_is.share >= _UPRIGHT_SHARE and as_is.small_words >= _UPRIGHT_SMALL_WORDS:
            return 0
    else:
        guess = reader(turned(previous))
        if guess.small_words >= _MIN_SMALL_WORDS and guess.score >= _MARGIN * max(as_is.score, 1e-9):
            return previous

    readings: Dict[int, Reading] = {0: as_is}
    for angle in ROTATIONS[1:]:
        readings[angle] = reader(turned(angle))
    best = max(readings, key=lambda a: readings[a].score)
    if best == 0 or readings[best].small_words < _MIN_SMALL_WORDS:
        return 0
    if readings[best].score < _MARGIN * max(as_is.score, 1e-9):
        return 0
    return best


def fix_orientation(pdf_path: Path, page_numbers: List[int]) -> Dict[int, int]:
    """Correct the rotation flag of those pages that read better turned.

    Returns {page number: degrees added clockwise}. Pages that need nothing
    are left out, and the file is only rewritten when something changed.
    """
    import pypdfium2 as pdfium

    changes: Dict[int, int] = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        previous = 0
        for number in page_numbers:
            image = pdf[number - 1].render(scale=_RENDER_SCALE).to_pil()
            angle = upright_rotation(image, previous)
            if angle:
                changes[number] = angle
            previous = angle
    finally:
        pdf.close()
    if changes:
        _rotate_pages(pdf_path, changes)
        logger.info("Turned %s of %s scanned pages upright in %s", len(changes), len(page_numbers), pdf_path.name)
    return changes


def _rotate_pages(pdf_path: Path, changes: Dict[int, int]) -> None:
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, NumberObject

    writer = PdfWriter(clone_from=str(pdf_path))
    for number, angle in changes.items():
        page = writer.pages[number - 1]
        current = int(page.get("/Rotate", 0) or 0)
        page[NameObject("/Rotate")] = NumberObject((current + angle) % 360)
    # Written beside the original and swapped in, so a failure halfway
    # never leaves a half-written file where the upload was.
    fd, tmp = tempfile.mkstemp(dir=str(pdf_path.parent), suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as fh:
            writer.write(fh)
        os.chmod(tmp, os.stat(pdf_path).st_mode & 0o777)
        os.replace(tmp, pdf_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
