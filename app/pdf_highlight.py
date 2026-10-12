from __future__ import annotations

import io
import re
import statistics
import threading
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

import pypdfium2 as pdfium
from PIL import Image, ImageDraw


class HighlightError(Exception):
    """Raised when a page cannot be rendered or the passage cannot be located."""


RENDER_SCALE = 2.0
JPEG_QUALITY = 80
# Word window used to re-locate the stored passage inside the page text.
MATCH_WINDOW = 6
HIGHLIGHT_RGBA = (255, 214, 10, 105)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _match_spans(textpage, passage: str) -> List[Tuple[int, int]]:
    """Find character ranges on the page that belong to the passage.

    The stored chunk is normalised at ingest time, so an exact whole-chunk
    search fails. Sliding short word windows re-anchors it reliably.
    """
    words = _normalize(passage).split()
    if len(words) <= MATCH_WINDOW:
        words = words or [""]
    spans: List[Tuple[int, int]] = []
    i = 0
    while i <= max(0, len(words) - MATCH_WINDOW):
        fragment = " ".join(words[i : i + MATCH_WINDOW])
        if not fragment.strip():
            i += 1
            continue
        try:
            found = textpage.search(fragment, match_case=False, match_whole_word=False).get_next()
        except Exception:
            found = None
        if found:
            spans.append(found)
            i += MATCH_WINDOW
        else:
            i += 1
    return spans


def _trim_outliers(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Drop stray matches (running headers, footers) far from the main body."""
    if len(spans) < 3:
        return spans
    starts = [s for s, _ in spans]
    median = statistics.median(starts)
    deviation = statistics.median([abs(s - median) for s in starts]) or 1
    return [sp for sp in spans if abs(sp[0] - median) <= 6 * deviation]


def _line_rects(textpage, first_char: int, last_char: int) -> List[Tuple[float, float, float, float]]:
    """Merge character boxes into one rectangle per text line."""
    total = textpage.count_chars()
    lines: dict[int, Tuple[float, float, float, float]] = {}
    for index in range(max(0, first_char), min(last_char, total)):
        try:
            left, bottom, right, top = textpage.get_charbox(index)
        except Exception:
            continue
        if left == right or bottom == top:
            continue
        key = int(round(bottom))
        if key in lines:
            l0, b0, r0, t0 = lines[key]
            lines[key] = (min(l0, left), min(b0, bottom), max(r0, right), max(t0, top))
        else:
            lines[key] = (left, bottom, right, top)
    rects = sorted(lines.values(), key=lambda r: -r[1])  # top of page first
    return _drop_isolated_lines(rects)


def _drop_isolated_lines(
    rects: List[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float]]:
    """Remove a running header/footer that got swept into the span.

    Body lines sit a consistent distance apart, so a header shows up as an
    unusually large vertical gap near the top (or bottom) of the block. Only
    the outermost few gaps are considered, so ordinary paragraph breaks in the
    middle of the passage are never treated as boundaries.
    """
    if len(rects) < 6:
        return rects
    gaps = [rects[i][1] - rects[i + 1][1] for i in range(len(rects) - 1)]
    typical = statistics.median(gaps) or 1
    limit = max(typical * 4, 12.0)
    edge = 3

    start = 0
    for i in range(min(edge, len(gaps))):
        if gaps[i] > limit:
            start = i + 1
    end = len(rects)
    for i in range(len(gaps) - 1, max(len(gaps) - 1 - edge, -1), -1):
        if gaps[i] > limit:
            end = i + 1
    return rects[start:end] if start < end else rects


# ---- pages without a text layer ---------------------------------------------
# A scanned page has no text to search, so the highlight used to be missing
# and "Vis i teksten" showed the page bare. The page is read by OCR when the
# passage is asked for, and the lines whose words are the passage's words are
# marked. OCR takes a few seconds, so a page's reading is kept for the next
# click.

_OCR_CACHE: "OrderedDict[tuple, List[Tuple[Tuple[float, float, float, float], str]]]" = OrderedDict()
_OCR_CACHE_MAX = 48
_OCR_LOCK = threading.Lock()
# A line is part of the passage when this share of its word pairs is.
_LINE_MATCH_SHARE = 0.5


def _fold_words(text: str) -> List[str]:
    """Words for matching OCR against stored text: the OCR model that marks
    the page may read å as a and ø as o, so both sides are folded."""
    folded = str(text or "").lower().replace("æ", "ae").replace("ø", "o")
    folded = unicodedata.normalize("NFKD", folded)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return [w for w in re.findall(r"[a-z0-9]+", folded) if len(w) >= 4]


def _ocr_lines(cache_key: tuple, image) -> List[Tuple[Tuple[float, float, float, float], str]]:
    with _OCR_LOCK:
        if cache_key in _OCR_CACHE:
            _OCR_CACHE.move_to_end(cache_key)
            return _OCR_CACHE[cache_key]
        import numpy as np

        from .orientation import _ocr

        out = _ocr()(np.array(image.convert("RGB")))
        lines = []
        for box, text in zip(out.boxes if out.boxes is not None else [], out.txts or []):
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
            lines.append(((min(xs), min(ys), max(xs), max(ys)), str(text)))
        _OCR_CACHE[cache_key] = lines
        while len(_OCR_CACHE) > _OCR_CACHE_MAX:
            _OCR_CACHE.popitem(last=False)
        return lines


def ocr_passage_rects(
    lines: List[Tuple[Tuple[float, float, float, float], str]], passage: str
) -> List[Tuple[float, float, float, float]]:
    """Pixel boxes of the OCR lines that belong to the passage."""
    # Word pairs in order, not single words: a running head such as
    # "KAPITEL 9 ANALYSE AF MEDIEINDHOLD" shares words with the passage, but
    # not their order.
    passage_words = _fold_words(passage)
    wanted = set(zip(passage_words, passage_words[1:]))
    marked = []
    for i, (_, text) in enumerate(lines):
        words = _fold_words(text)
        pairs = list(zip(words, words[1:]))
        if pairs and sum(p in wanted for p in pairs) / len(pairs) >= _LINE_MATCH_SHARE:
            marked.append(i)
    # A lone line elsewhere on the page that happens to share words (a
    # running head, a caption) is not part of the passage.
    if len(marked) > 2:
        keep = set(marked)
        marked = [i for i in marked if (i - 1 in keep or i + 1 in keep or i - 2 in keep or i + 2 in keep)]
    return [lines[i][0] for i in _fill_gaps(lines, marked)]


def _fill_gaps(lines, marked: List[int]) -> List[int]:
    """Mark a line that sits in the same column between two marked lines.

    OCR reads a line here and there slightly differently from the stored
    text, which left unmarked stripes inside the passage. Column is judged by
    position, not by order: OCR orders the lines of a two-page spread across
    both pages, so neighbours in the list may be on the other page.
    """
    chosen = set(marked)

    def overlaps(a, b) -> bool:
        width = max(1.0, min(a[2] - a[0], b[2] - b[0]))
        return min(a[2], b[2]) - max(a[0], b[0]) > 0.5 * width

    for i, (box, _) in enumerate(lines):
        if i in chosen:
            continue
        height = max(1.0, box[3] - box[1])
        above = [lines[j][0] for j in marked if lines[j][0][3] <= box[1] + 2 and overlaps(lines[j][0], box)]
        below = [lines[j][0] for j in marked if lines[j][0][1] >= box[3] - 2 and overlaps(lines[j][0], box)]
        if not above or not below:
            continue
        gap = min(b[1] for b in below) - max(a[3] for a in above)
        if gap <= 5 * height:
            chosen.add(i)
    return sorted(chosen)


def render_highlighted_page(
    pdf_path: str | Path,
    page_number: int,
    passage: str,
    scale: float = RENDER_SCALE,
) -> bytes:
    """Render a PDF page as JPEG with the passage highlighted like a marker pen."""
    path = Path(pdf_path)
    if not path.exists():
        raise HighlightError("Kildefilen findes ikke længere på serveren.")

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise HighlightError(f"Kunne ikke åbne PDF'en: {exc}") from exc

    index = max(1, int(page_number or 1)) - 1
    if index >= len(pdf):
        raise HighlightError("Siden findes ikke i dokumentet.")

    page = pdf[index]
    textpage = page.get_textpage()
    _, page_height = page.get_size()

    spans = _trim_outliers(_match_spans(textpage, passage))
    rects: List[Tuple[float, float, float, float]] = []
    if spans:
        first_char = min(s for s, _ in spans)
        last_char = max(s + c for s, c in spans)
        rects = _line_rects(textpage, first_char, last_char)

    image = page.render(scale=scale).to_pil().convert("RGBA")
    pixel_rects: List[Tuple[float, float, float, float]] = []
    if not rects:
        # No text layer to search, or one the passage is not in (a scanner's
        # own OCR, often gibberish): read the page as it looks.
        try:
            cache_key = (str(path), path.stat().st_mtime, index, scale)
            pixel_rects = ocr_passage_rects(_ocr_lines(cache_key, image), passage)
        except Exception:
            pixel_rects = []
    if pixel_rects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for left, top, right, bottom in pixel_rects:
            draw.rectangle([left - 2, top - 1, right + 2, bottom + 1], fill=HIGHLIGHT_RGBA)
        image = Image.alpha_composite(image, overlay)
    if rects:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for left, bottom, right, top in rects:
            draw.rectangle(
                [left * scale, (page_height - top) * scale - 1, right * scale, (page_height - bottom) * scale + 1],
                fill=HIGHLIGHT_RGBA,
            )
        image = Image.alpha_composite(image, overlay)

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return buffer.getvalue()
