"""Tidying page text before it is cut into passages.

Two things a reader skips without noticing, and a model does not:

- Running heads and page numbers. "14 KAPITEL 1" and "HVAD ER KVANTITATIV
  INDHOLDSANALYSE? 13" open every page of a chapter. They were stored with
  every passage, so each looked like it was about the chapter title, and a
  question using its words matched every page equally.
- The Latin OCR model reads Danish å as â, ã, à or ä ("pã forhånd",
  "spørgsmäl"). None of those letters belongs in Danish, so on a Danish page
  read by OCR they are put back.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List

# How many lines at the top and bottom of a page are looked at for heads and
# footers: a head can be two lines (chapter number, then title).
_EDGE_LINES = 2
# A line counts as a running head when it opens or closes this share of pages.
_RUNNING_SHARE = 0.3
_MIN_RUNNING_PAGES = 3
_MAX_HEAD_WORDS = 12

_PAGE_NUMBER = re.compile(r"^\W*(?:\d{1,4}|[ivxlcdm]{1,6})\W*$", re.IGNORECASE)


def _key(line: str) -> str:
    """A line with its page number and punctuation taken out, so "14 KAPITEL 1"
    and "18 KAPITEL 1" are the same head."""
    key = re.sub(r"\d+", "#", line.lower())
    key = re.sub(r"[^\w#]+", " ", key)
    return " ".join(key.split())


def _edges(lines: List[str]) -> List[int]:
    top = list(range(min(_EDGE_LINES, len(lines))))
    bottom = list(range(max(len(top), len(lines) - _EDGE_LINES), len(lines)))
    return top + bottom


def strip_running_lines(pages: List[str]) -> List[str]:
    """Remove running heads, footers and bare page numbers from page texts.

    Only lines at the top or bottom of a page are candidates, and only lines
    that recur there on several pages -- a heading that happens to open one
    page stays.
    """
    split = [[line for line in page.splitlines() if line.strip()] for page in pages]
    counts: Counter = Counter()
    for lines in split:
        counts.update({_key(lines[i]) for i in _edges(lines)})
    threshold = max(_MIN_RUNNING_PAGES, _RUNNING_SHARE * len(pages))
    running = {
        key for key, n in counts.items()
        # "#" alone is a page number, handled below; a key must have words.
        if n >= threshold and re.search(r"[^\W\d_]{2,}", key)
    }

    cleaned: List[str] = []
    for lines in split:
        drop = set()
        for i in _edges(lines):
            line = lines[i].strip()
            if _PAGE_NUMBER.match(line):
                drop.add(i)
            # Heads are short; a long line that recurs is text, e.g. a
            # repeated quotation, and stays.
            elif running and _key(line) in running and len(line.split()) <= _MAX_HEAD_WORDS:
                drop.add(i)
        cleaned.append("\n".join(line for i, line in enumerate(lines) if i not in drop))
    return cleaned


_WRONG_AA = str.maketrans({"â": "å", "ã": "å", "à": "å", "ä": "å", "Â": "Å", "Ã": "Å", "À": "Å", "Ä": "Å"})


def restore_danish_letters(text: str) -> str:
    """Put å back where the OCR model wrote â, ã, à or ä. For Danish pages only:
    ä is a letter in Swedish and German."""
    return str(text or "").translate(_WRONG_AA)
