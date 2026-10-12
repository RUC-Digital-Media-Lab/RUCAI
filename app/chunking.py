import re
from typing import Iterable, List


def chunk_text(text: str, max_words: int, overlap: int) -> List[str]:
    words = text.split()
    if not words:
        return []

    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")

    chunks: List[str] = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        end = start + max_words
        chunk_words = words[start:end]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
    return chunks


def normalize_text(text: str) -> str:
    # PostgreSQL text fields cannot contain NUL bytes.
    # Strip them early so all ingest paths are safe.
    sanitized = text.replace("\x00", " ")
    return " ".join(sanitized.split())


def iter_nonempty(chunks: Iterable[str]) -> Iterable[str]:
    for chunk in chunks:
        cleaned = chunk.strip()
        if cleaned:
            yield cleaned


# ---- passages ---------------------------------------------------------------
# A chunk used to be a whole page -- about 700 words, cut at 800. Retrieval
# then matched a page for one sentence on it, the answer cited "s. 12" for
# anything on that page, and one page filled the room meant for several.
# Passages of about 300 words, cut between sentences, point more precisely.
# They never cross a page, so every citation keeps its page number.

PASSAGE_TARGET_WORDS = 300
PASSAGE_MAX_WORDS = 380
PASSAGE_MIN_WORDS = 80
# The last sentence of a passage is repeated at the start of the next, so an
# argument cut at a boundary can still be found from either side.
_OVERLAP_MAX_WORDS = 60

_SENTENCE_END = re.compile(r"(?<=[.!?…:;])\s+(?=[\"“„«(\[]?[A-ZÆØÅÄÖÉ0-9])")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def chunk_passages(
    text: str,
    target_words: int = PASSAGE_TARGET_WORDS,
    max_words: int = PASSAGE_MAX_WORDS,
    min_words: int = PASSAGE_MIN_WORDS,
) -> List[str]:
    """Split one page's text into passages of about `target_words`."""
    pieces: List[List[str]] = []
    for sentence in _sentences(normalize_text(text)):
        words = sentence.split()
        # OCR of a table or a list has no full stops; cut it by length.
        while len(words) > max_words:
            pieces.append(words[:target_words])
            words = words[target_words:]
        if words:
            pieces.append(words)

    passages: List[List[str]] = []
    current: List[str] = []
    carried = 0  # leading words of `current` repeated from the passage before
    for piece in pieces:
        if len(current) > carried and len(current) + len(piece) > max_words:
            passages.append(current)
            current, carried = [], 0
        current.extend(piece)
        if len(current) >= target_words:
            passages.append(current)
            if len(piece) <= _OVERLAP_MAX_WORDS and len(piece) < len(current):
                current, carried = list(piece), len(piece)
            else:
                current, carried = [], 0
    new_words = current[carried:]
    if new_words:
        # A short remainder joins the passage before rather than standing
        # alone as a scrap too small to be found or understood.
        if passages and len(new_words) < min_words:
            passages[-1] = passages[-1] + new_words
        else:
            passages.append(current)
    return [" ".join(p) for p in passages]


def group_paragraphs(
    paragraphs: List[str],
    target_words: int = PASSAGE_TARGET_WORDS,
    max_words: int = PASSAGE_MAX_WORDS,
) -> List[tuple]:
    """Join short paragraphs into passages: (text, first index, last index).

    A Word document arrives as paragraphs, and each used to be its own chunk
    -- a heading alone, "1.", a one-line quote. Indexes are 1-based, and a
    paragraph longer than a passage is split like a page.
    """
    out: List[tuple] = []
    buffer: List[str] = []
    first = 0
    words = 0
    for index, paragraph in enumerate(paragraphs, start=1):
        size = len(paragraph.split())
        if size > max_words:
            if buffer:
                out.append((" ".join(buffer), first, index - 1))
                buffer, words = [], 0
            for passage in chunk_passages(paragraph, target_words, max_words):
                out.append((passage, index, index))
            continue
        if buffer and words + size > max_words:
            out.append((" ".join(buffer), first, index - 1))
            buffer, words = [], 0
        if not buffer:
            first = index
        buffer.append(paragraph)
        words += size
        if words >= target_words:
            out.append((" ".join(buffer), first, index))
            buffer, words = [], 0
    if buffer:
        out.append((" ".join(buffer), first, len(paragraphs)))
    return out
