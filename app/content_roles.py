"""What kind of page a chunk is: running text, a reference list, or front matter.

Only running text is used to answer. Reference lists feed "Litteratur, som
teksterne henviser til" -- works the texts cite, which are not themselves sources.
Front matter (tables of contents, colophons, indexes) is used for neither: a
table of contents names every chapter of a book, so it resembles any question
about the book, and it kept turning up as the source of answers.

The earlier rule marked a chunk as a reference list if the word "litteratur"
appeared anywhere, and so caught the publisher "Samfundslitteratur" and any
sentence about "den klassiske litteratur". On rucai.dk that hid 11 of the 19
pages of one set text from the model. A reference list is now recognised by
its entries -- "Holsti, O. R. (1969)" -- not by a word.

Unreadable text -- what OCR makes of a page scanned sideways or upside down,
"pelbjepipueh" for "håndbog" -- is used for nothing; its role records that the
page was there but could not be read.

Chunks are stored with their line breaks collapsed, so nothing here can rely
on a heading standing on its own line.
"""

from __future__ import annotations

import re
from typing import Optional

CHUNK_ROLE_CONTENT = "content"
CHUNK_ROLE_REFERENCE = "reference"
CHUNK_ROLE_FRONT_MATTER = "front_matter"
CHUNK_ROLE_UNREADABLE = "unreadable"

CHUNK_ROLES = {CHUNK_ROLE_CONTENT, CHUNK_ROLE_REFERENCE, CHUNK_ROLE_FRONT_MATTER, CHUNK_ROLE_UNREADABLE}


# ---- unreadable text -----------------------------------------------------------
# Running text in the languages of the course texts is about a third small
# words ("og", "the", "och", "und"); on rucai.dk nearly all passages sit between
# 25 and 45 per cent. OCR of an upside-down page has almost none, and is full
# of words no language has: digits inside words ("øfejuob6"), capitals in
# the middle ("sqøTazoJj"), no vowels. Tables and indexes also have few small
# words, but their words are real -- so both signals are required.

FUNCTION_WORDS = frozenset("""
og i at det en til er som på de med for af den ikke der var han sig et har om vi men hun jeg så kan
skal vil fra eller også når hvor hvad blev være ved efter over under mellem denne dette disse sin sit
sine man meget kun dem deres
the and of to in is that for it as was with be on not this are by from or an at which have has but
their they can also these its more such been were other than into how
och att som är av för inte med ett till från blir vara hur vad hva hvordan
und die das ist nicht mit von zu des im ein eine auf für sich auch als wie
""".split())

_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_LATIN_VOWELS = set("aeiouyæøåäöéèêáàâãüíóú")


def _is_latin(token: str) -> bool:
    return all(ord(c) < 0x250 for c in token if c.isalpha())


def _impossible_word(token: str) -> bool:
    letters = [c for c in token if c.isalpha()]
    if len(token) < 3 or len(letters) < 2:
        return False
    if any(c.isdigit() for c in token):
        return True
    if any(c.isupper() for c in token[1:]) and not token.isupper():
        return True
    # Only Latin script is judged by its vowels; Cyrillic or Greek text is
    # simply not in a language this check knows.
    return _is_latin(token) and not any(c.lower() in _LATIN_VOWELS for c in letters)


def count_function_words(text: str) -> int:
    return sum(1 for w in _WORD.findall(str(text or "").lower()) if w in FUNCTION_WORDS)


def _readability(text: str) -> tuple[float, float, int]:
    words = [w for w in _WORD.findall(str(text or "")) if any(c.isalpha() for c in w)]
    if not words:
        return 0.0, 0.0, 0
    small = sum(1 for w in words if w.lower() in FUNCTION_WORDS) / len(words)
    impossible = sum(1 for w in words if _impossible_word(w)) / len(words)
    return small, impossible, len(words)


def unreadable_reason(content: str) -> Optional[str]:
    """Why this text is OCR gibberish, or None. Too short to judge is None."""
    small, impossible, words = _readability(content)
    if words < 40:
        return None
    if (small < 0.08 and impossible > 0.12) or (small < 0.03 and impossible > 0.06):
        return f"gibberish ({small:.0%} small words, {impossible:.0%} impossible words)"
    return None


# ---- reference lists ---------------------------------------------------------

_YEAR = r"\(?(?:1[89]\d{2}|20\d{2})[a-z]?\)?"
_SURNAME = r"[A-ZÆØÅ][\w'’\-]+"
# The styles met in the course texts, OCR spacing included:
# "Holsti, O. R. (1969)", "Andersen, L.B. & A.S. Binderkrantz (2011)",
# "Slastenin, V .A., and L.S. Podymova. 1997."
_ENTRY_INITIALS = re.compile(
    _SURNAME + r"\s?,\s+(?:[A-ZÆØÅ]\s?\.\s*-?\s*){1,3}[^()]{0,100}?" + _YEAR
)
# "Hjarvard, Stig (2008)": a full first name directly followed by the year.
_ENTRY_FULL_NAME = re.compile(_SURNAME + r",\s+[A-ZÆØÅ][a-zæøåé]+\s*\((?:1[89]\d{2}|20\d{2})")
# Vancouver, "Mursid R, Saragih AH, Hartono R (2022)", and capitals,
# "OAKLEY K. (2011)".
_ENTRY_VANCOUVER = re.compile(_SURNAME + r"\s+[A-Z]{1,3},[^()]{0,80}?\((?:1[89]\d{2}|20\d{2})\)")
_ENTRY_CAPITALS = re.compile(r"\b[A-ZÆØÅ]{2,}[\w'’\-]*,?\s+(?:[A-Z]\.\s*){1,3}\s*\((?:1[89]\d{2}|20\d{2})")
_REFERENCE_HEADING = re.compile(
    r"\b(?:Litteratur|LITTERATUR|Litteraturliste|LITTERATURLISTE|Referencer|REFERENCER|"
    r"Referenceliste|Kildeliste|KILDELISTE|References|REFERENCES|Bibliography|BIBLIOGRAPHY|"
    r"Works [Cc]ited|Literature|LITERATURE)\b\s*:?\s+(?:\[?\d{1,3}[.\]]\s+)?(?=" + _SURNAME + ")"
)
_DOI = re.compile(r"10\.\d{4,9}/[^\s,;)]+")
# Where a page holds the end of the text and the start of its reference
# list, the running text is what answers need; the page counts as a
# reference list only when the heading comes early on it.
_HEADING_EARLY_SHARE = 0.4


_ENTRY_PATTERNS = (_ENTRY_INITIALS, _ENTRY_FULL_NAME, _ENTRY_VANCOUVER, _ENTRY_CAPITALS)


def _reference_entries(text: str) -> int:
    return sum(len(p.findall(text)) for p in _ENTRY_PATTERNS)


def _entry_starts_at(text: str) -> bool:
    return any(p.match(text) for p in _ENTRY_PATTERNS)


def reference_reason(content: str) -> Optional[str]:
    """Why this chunk is a reference list, or None when it is not one."""
    text = str(content or "").strip()
    if not text:
        return None
    heading = _REFERENCE_HEADING.search(text)
    if heading and heading.start() < _HEADING_EARLY_SHARE * len(text):
        # The heading must be followed by an entry, not by more prose:
        # "Literature Review The purpose of this review ..." is a section of
        # the text itself.
        rest = text[heading.end():]
        if _entry_starts_at(rest) or _reference_entries(rest) >= 2:
            return "heading followed by entries"
    entries = _reference_entries(text)
    if entries >= 5 and entries * 1000 / len(text) >= 1.2:
        return f"{entries} reference entries"
    # The last few entries of a list, cut off into a short passage of their
    # own: few, but packed the way only a list is. Zhao (2025) ended in a
    # 763-character passage of four entries that answers used as a source.
    if entries >= 3 and entries * 1000 / len(text) >= 3.0:
        return f"{entries} closely packed reference entries"
    # Distinct DOIs: a journal prints the article's own DOI on every page.
    if len({d.rstrip(".") for d in _DOI.findall(text)}) >= 3:
        return "several DOIs"
    return None


# Running text before the heading must be at least this long to be worth a
# passage of its own; less is a stray line such as a running head.
_SPLIT_MIN_WORDS = 25


def reference_list_start(text: str) -> Optional[int]:
    """Where a reference list begins inside a page, or None.

    A passage used to run on from the end of the text into its reference
    list and got one role for both: the text's last paragraphs were filed as
    references and left out of every answer (Preston 2025, s. 180), or the
    list was filed as text and quoted as a source. Splitting here keeps each
    part in the role it has.
    """
    text = str(text or "")
    for heading in _REFERENCE_HEADING.finditer(text):
        rest = text[heading.end():]
        if not (_entry_starts_at(rest) or _reference_entries(rest[:600]) >= 2):
            continue
        if len(text[: heading.start()].split()) < _SPLIT_MIN_WORDS:
            return None  # the page opens with the list: nothing to split off
        return heading.start()
    return None


# Where one entry of a list ends and the next begins: a surname, a comma and
# initials or a first name. An entry can end in a full stop, a bracket or a
# DOI ("... 211-236. doi: 10.1257/jep.31.2.211 Altheide, D. L."), so any space
# will do -- except the ones inside an author list: "C. H., & Bartels, L. M."
# and "Swire, B., and Lazer, D." stay in their entry.
_PARTICLE = r"(?:(?:[Vv]an|[Vv]on|[Dd]e|[Dd]er|[Dd]en|[Dd]u|[Ll]a|[Ll]e)\s)?"  # "Van Dijck, J."
_ENTRY_START = re.compile(
    r"(?:^|(?<=\s))(?<![,&;]\s)(?<!\band\s)(?<!\bog\s)" + _PARTICLE + r"(?:"
    + _SURNAME + r"\s?,\s+(?:(?:[A-ZÆØÅ]\s?\.\s*-?\s*){1,3}"
    # A full first name only with the year right after it, "Hjarvard, Stig
    # (2008)": a title's "Social Media, Political Polarization" is not an entry.
    r"|[A-ZÆØÅ][a-zæøåé]+(?:\s[A-ZÆØÅ]\.)?\s*\(\s?(?:1[89]|20)\d{2})"
    # Vancouver, "Ahmed W, Vidal-Alaball J, ...", and capitals, "BANKS M. (2007)".
    r"|" + _SURNAME + r"\s[A-Z]{1,3},\s"
    r"|[A-ZÆØÅ]{2,}[\w'’\-]*\s(?:[A-Z]\.\s?){1,3}"
    r")"
)
_MAX_ENTRY_CHARS = 400


def split_reference_entries(text: str) -> list[str]:
    """The single entries of a reference-list passage, each one work.

    A passage of a list is a run of a dozen entries; shown as it stands, its
    first 250 characters are whatever entries happen to open it -- often
    "References Achen, C. H. ..." -- not the one that matched the question.
    """
    text = " ".join(str(text or "").split())
    heading = _REFERENCE_HEADING.search(text)
    if heading and heading.start() < 40:
        text = text[heading.end():]
    starts = [m.start() for m in _ENTRY_START.finditer(text)]
    entries = []
    for a, b in zip(starts, starts[1:] + [len(text)]):
        entry = text[a:b].strip()
        if len(entry) >= 25 and re.search(_YEAR, entry):
            entries.append(entry if len(entry) <= _MAX_ENTRY_CHARS else entry[:_MAX_ENTRY_CHARS].rsplit(" ", 1)[0] + " …")
    return entries


def is_reference_heading(paragraph: str) -> bool:
    """A paragraph that is only a reference-list heading ("References",
    "Litteratur:"), as a Word document gives it."""
    return bool(re.fullmatch(
        r"\s*(?:Litteratur|Litteraturliste|Referencer|Referenceliste|Kildeliste|References|"
        r"Bibliography|Works [Cc]ited|Literature)\s*:?\s*",
        str(paragraph or ""),
        flags=re.IGNORECASE,
    ))


def looks_like_reference_text(content: str) -> bool:
    return reference_reason(content) is not None


# ---- front matter -------------------------------------------------------------

_DOT_LEADER = re.compile(r"(?:[.·。…]\s?){5,}")
_CONTENTS_OPENING = re.compile(
    r"^\W*(?:\w+\s+){0,2}(indhold|indholdsfortegnelse|contents|table of contents)\b", re.IGNORECASE
)
_COLOPHON_MARKER = re.compile(
    r"(isbn|©|\b\d\.\s*udgave\b|\b\d\.\s*oplag\b|omslag:|tryk:|sats:|printed in\b|"
    r"first published|all rights reserved|alle rettigheder|forlagsredaktør|manuskriptredaktør|"
    r"typografisk tilrettelægning|copy-dan)",
    re.IGNORECASE,
)
# An e-book stamps "Copyright © 2020 ... All rights reserved." on every page,
# so those two alone say nothing about the page they sit on.
_FOOTER_MARKERS = {"©", "all rights reserved", "alle rettigheder"}
_CHAPTER_ENTRY = re.compile(r"\b(kapitel|chapter|del|part)\s+[0-9IVX]+\b", re.IGNORECASE)


def _punctuation_per_100_words(text: str, words: int) -> float:
    return 100 * len(re.findall(r"[.,;:?!](?:\s|$)", text)) / max(1, words)


def front_matter_reason(content: str) -> Optional[str]:
    """Why this chunk is a table of contents, colophon or index, or None."""
    text = str(content or "").strip()
    if not text:
        return None
    tokens = text.split()
    punctuation = _punctuation_per_100_words(text, len(tokens))
    if len(_DOT_LEADER.findall(text)) >= 3:
        return "dotted contents lines"
    # Low punctuation, because a PDF reader can print "INDHOLDSFORTEGNELSE
    # REGISTER" as a toolbar at the top of every page of running text.
    if _CONTENTS_OPENING.search(text[:200]) and punctuation < 3:
        return "opens as a table of contents"
    markers = {m.lower() for m in _COLOPHON_MARKER.findall(text)}
    if ("isbn" in markers and len(markers) >= 2) or len(markers - _FOOTER_MARKERS) >= 3:
        return "colophon"
    numbers = [t for t in tokens if re.fullmatch(r"\d{1,4}[.,;]?", t)]
    # Contents lines carry little punctuation, but a scan adds its own ("Fase
    # I:", "Sg."), so many page numbers or many chapter entries count too. A
    # book's overview of its chapters is written in sentences and stays text.
    chapters = len(_CHAPTER_ENTRY.findall(text))
    number_share = len(numbers) / max(1, len(tokens))
    if chapters >= 4 and len(numbers) >= 6 and (
        punctuation < 3 or number_share > 0.15 or (chapters >= 8 and punctuation < 6)
    ):
        return "chapter titles with page numbers"
    # A table of contents without dots: titles, each followed by a page
    # number, the numbers rising in jumps (201, 204, 207). Numbers rising one
    # at a time are something else -- numbered rows in a table, or the line
    # numbers some PDFs print down the margin -- and years are left out.
    pages = [int(t.rstrip(".,;")) for t in numbers if not re.fullmatch(r"(?:1[89]|20)\d{2}[.,;]?", t)]
    enough = len(pages) >= 8 or (len(pages) >= 4 and len(tokens) < 60)
    if enough and punctuation < 3:
        steps = sorted(b - a for a, b in zip(pages, pages[1:]) if b > a)
        if len(steps) >= 0.8 * (len(pages) - 1) and steps[len(steps) // 2] >= 2:
            return "page numbers in rising order"
    # An index: "games and simulations 30, 54, 66, 72–4". Page lists, not just
    # many numbers -- a table of results is many numbers too.
    page_lists = len(re.findall(r"\d+\s*[,–-]\s*\d+", text))
    index_opening = re.match(
        r"^\W*(?:\w+\s+){0,2}(register|index|stikord|personregister|illustrations|figures|figurer|tabeller|list of)\b",
        text,
        re.IGNORECASE,
    )
    # Endnotes are full of numbers too, but theirs are mostly years.
    years = len(numbers) - len(pages)
    if (
        len(tokens) >= 40
        and len(numbers) / len(tokens) > 0.3
        and years < 0.2 * len(numbers)
        and (page_lists >= 5 or index_opening)
    ):
        return "index"
    return None


def looks_like_front_matter(content: str) -> bool:
    return front_matter_reason(content) is not None


def classify_chunk_role(content: str) -> str:
    if unreadable_reason(content):
        return CHUNK_ROLE_UNREADABLE
    # A reference list is checked before front matter: it is still worth
    # showing under "Litteratur, som teksterne henviser til", which front matter is not.
    if looks_like_reference_text(content):
        return CHUNK_ROLE_REFERENCE
    if looks_like_front_matter(content):
        return CHUNK_ROLE_FRONT_MATTER
    return CHUNK_ROLE_CONTENT
