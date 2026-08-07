from __future__ import annotations

import io
import re
import statistics
from pathlib import Path
from typing import List, Tuple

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
