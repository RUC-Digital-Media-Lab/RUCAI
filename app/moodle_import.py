"""Read a course plan copied from a Moodle course page.

RUC's Moodle gives a teacher no export and no web service key, so the plan
arrives the one way that always works: the teacher selects the course page
and pastes it. From that RUCAI makes a kursusgang per Moodle section -- the
section's own text as its description, the teachers named in its title --
and a list of the texts the section asks for, so the teacher can see which
are already read in and which are still missing.

Nothing here fetches anything. Files in Moodle sit behind the university
login, and so do most library links; the teacher downloads them and drops
them in, and the filenames are matched to the list afterwards.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import urlparse

from .chat import fold_name

# A pasted Moodle page is a few hundred kilobytes of HTML at most.
MAX_PASTE_CHARS = 2_000_000
MAX_LABEL_CHARS = 300
# What one kursusgang may hold. A plan that runs over is cut, never refused:
# a teacher who pasted a long page should get the start of it, not an error.
MAX_NAME_CHARS = 200
MAX_DESCRIPTION_CHARS = 20000
MAX_URL_CHARS = 2000
MAX_ITEMS = 150
MAX_COVERS = 20
MAX_TEACHERS = 10
MAX_SESSIONS = 60

ROLE_PENSUM = "pensum"
ROLE_SUPPLEMENTARY = "supplerende"
ROLE_SLIDES = "slides"
ROLE_OTHER = "andet"
ROLES = (ROLE_PENSUM, ROLE_SUPPLEMENTARY, ROLE_SLIDES, ROLE_OTHER)

# Where a text can be had from, which decides what the teacher is told.
KIND_MOODLE_FILE = "moodle_file"      # download it from Moodle and drop it in
KIND_LIBRARY = "library_link"         # behind the library's login
KIND_DOI = "doi"                      # a DOI: open access or behind a paywall
KIND_WEB = "web_link"                 # an ordinary open address
KIND_NONE = "no_link"                 # only a reference
KINDS = (KIND_MOODLE_FILE, KIND_LIBRARY, KIND_DOI, KIND_WEB, KIND_NONE)

READABLE_EXTENSIONS = {"pdf", "docx", "pptx"}

# Link text may hold brackets of its own: "2. [i. e. ny] udgave".
_LINK = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(([^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s)\]>]+")
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)[a-z]?\b")
_DATE_START = re.compile(r"^(\d{1,2}/\d{1,2})(?:[/.-]\d{2,4})?\b")
_EXTENSION_TAG = re.compile(r"\b(PDF|DOCX?|PPTX?|XLSX?|HTML?|ZIP|MP4|MP3|TXT|CSV)\b")
_BULLET = re.compile(r"^\s*(?:[*\-•·]|\d+[.)])\s+")
# A reference with no "Pensum" heading above it still starts like one:
# "Bryman, A. (2016)" or "Alan Bryman (2016)".
_REFERENCE_START = re.compile(
    r"^(?:[A-ZÆØÅ][\w'’-]+,\s|[A-ZÆØÅ][\w'’-]+(?:\s[A-ZÆØÅ][\w'’.-]*){1,3}\s\((?:19|20)\d\d)"
)
# "Søg i bibliotekets database her: https://..." is a pointer, not a text.
_INSTRUCTION = re.compile(r"^(?:søg|search|klik|click|se |see |find |log ind|login)|\b(?:her|here)\s*$", re.I)
_EXTENSION_ONLY = re.compile(r"^(PDF|DOCX?|PPTX?|XLSX?|HTML?|ZIP|MP4|MP3|TXT|CSV)$")

# A heading starts with one of these. "Reading" alone is a heading, but
# "Reading data into Python" is a topic, so the bare words must stand alone.
_PENSUM_HEADINGS = (
    "pensum", "obligatorisk", "litteratur", "læsning", "readings", "reading list", "required reading",
    "mandatory", "compulsory", "core reading", "essential reading", "literature",
)
_PENSUM_WORDS = {"reading", "tekster", "texts"}
_SUPPLEMENTARY_HEADINGS = (
    "supplerende", "supplementary", "inspiration", "yderligere", "frivillig", "valgfri", "anbefalet",
    "further reading", "additional reading", "additional literature", "optional", "voluntary", "recommended",
)
# "Monday, February 2, 13.15-17.00 (Teacher: Jens, Room: 46.1-049)"
_TEACHER_FIELD = re.compile(
    r"\b(?:Teachers?|Lecturers?|Undervisere?|Forelæsere?)\s*:\s*([^,;()\n]+)", re.I
)
# A first name: "Jens", "Anne-Marie" -- not "MLOps", "AI" or "obligatorisk".
_NAME = re.compile(r"^[A-ZÆØÅ][a-zæøåäöüéè'’]+(?:-[A-ZÆØÅa-zæøå][a-zæøåäöüéè'’]+)?$")
_LIBRARY_HOSTS = ("kb.dk", "fjernadgang", "idm.oclc.org", "ebookcentral", "proquest", "primo")
_SLIDE_WORDS = ("slides", "slide", "præsentation", "presentation", "powerpoint")

# Words that are not a name in a reference: "Kap 9", "The SAGE handbook".
_NOT_NAMES = {
    "kap", "kapitel", "chapter", "chap", "the", "and", "og", "in", "i", "red", "eds", "ed",
    "journal", "handbook", "press", "university", "forlag", "fil", "mappe", "supplerende",
    "slides", "pensum", "uddrag", "udtraek", "del", "part", "vol", "pp", "side", "sider",
    "tilgaengelig", "via", "dansk", "oversaettelse", "from", "with", "som", "pdf", "docx", "pptx",
}


# ---- HTML to lines --------------------------------------------------------

class _PlanHTML(HTMLParser):
    """Moodle's HTML as lines of text, links kept as [text](href).

    Block elements end a line, list items start one with "* ". Links are
    kept because a link says what an item is: a section, a file, a folder.
    """

    _BLOCKS = {
        "p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
        "tr", "table", "section", "article", "header", "footer", "blockquote",
    }
    _SKIP = {"script", "style", "noscript", "template", "svg", "button"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._line: list[str] = []
        self._skip = 0
        self._links: list[tuple[str, int]] = []

    def _end_line(self) -> None:
        text = " ".join("".join(self._line).split())
        if text and text != "*":
            self.lines.append(text)
        self._line = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "br":
            self._end_line()
        elif tag in self._BLOCKS:
            self._end_line()
            if tag == "li":
                self._line.append("* ")
        elif tag == "a":
            href = dict(attrs).get("href") or ""
            self._links.append((href, len(self._line)))

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "a" and self._links:
            href, start = self._links.pop()
            if href.startswith(("http://", "https://")) and start <= len(self._line):
                text = " ".join("".join(self._line[start:]).split())
                self._line[start:] = [f"[{text}]({href})" if text else ""]
        elif tag in self._BLOCKS:
            self._end_line()

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._line.append(data)

    def close(self) -> None:
        super().close()
        self._end_line()


def html_to_lines(html: str) -> list[str]:
    parser = _PlanHTML()
    parser.feed(html)
    parser.close()
    return parser.lines


# ---- small readers ----------------------------------------------------------

def _plain(line: str) -> str:
    """A line as a reader sees it: link text kept, addresses and bullets gone."""
    text = _LINK.sub(lambda m: m.group(1), line)
    text = _BARE_URL.sub("", text)
    text = _BULLET.sub("", text)
    return " ".join(text.split()).strip(" :")


def _urls(line: str) -> list[str]:
    found = [m.group(2) for m in _LINK.finditer(line)]
    rest = _LINK.sub(" ", line)
    found.extend(m.group(0).rstrip(".,;") for m in _BARE_URL.finditer(rest))
    return found


def _is_section_link(url: str) -> bool:
    return "/course/section.php" in url


def _moodle_activity(url: str) -> Optional[str]:
    """'resource', 'folder', 'url', 'page' ... for a link to a Moodle activity."""
    m = re.search(r"/mod/([a-z]+)/view\.php", url)
    return m.group(1) if m else None


def _is_moodle_file(url: str) -> bool:
    return "/pluginfile.php/" in url or _moodle_activity(url) == "resource"


def link_kind(url: Optional[str]) -> str:
    if not url:
        return KIND_NONE
    if _is_moodle_file(url):
        return KIND_MOODLE_FILE
    host = (urlparse(url).hostname or "").lower()
    if any(h in host for h in _LIBRARY_HOSTS):
        return KIND_LIBRARY
    if host.endswith("doi.org"):
        return KIND_DOI
    return KIND_WEB


def _heading_role(text: str) -> Optional[str]:
    """The role a short heading line starts, or None for an ordinary line."""
    low = text.lower().strip(" :*")
    if not low or len(low) > 90 or _YEAR.search(low):
        return None
    if low.startswith(_SUPPLEMENTARY_HEADINGS):
        return ROLE_SUPPLEMENTARY
    if low.startswith(_PENSUM_HEADINGS) or low in _PENSUM_WORDS:
        return ROLE_PENSUM
    return None


def _looks_like_reference(text: str) -> bool:
    return len(text) >= 25 and bool(_YEAR.search(text))


def split_teachers(text: str) -> tuple[str, list[str]]:
    """A title and the teachers named in brackets at its end:
    "Kvalitativ tekstanalyse (Leif og Eva)" -> ("Kvalitativ tekstanalyse", ["Leif", "Eva"])."""
    m = re.search(r"\(([^()]{2,80})\)\s*$", text)
    if not m:
        return text.strip(), []
    names = _names(m.group(1))
    if not names:
        return text.strip(), []
    return text[: m.start()].strip(), names


def _names(text: str) -> list[str]:
    """'Leif og Eva', 'Jakub/Jens' -> the names; [] unless every part is a name."""
    parts = [p.strip() for p in re.split(r",|/|&|\bog\b|\band\b|\+", text) if p.strip()]
    if not parts or not all(1 <= len(p.split()) <= 3 and all(_NAME.match(w) for w in p.split()) for p in parts):
        return []
    return parts


def teachers_in_line(line: str) -> list[str]:
    """Teachers named in a field: '(Teacher: Jens, Room: 46.1-049)'."""
    m = _TEACHER_FIELD.search(line)
    return _names(m.group(1)) if m else []


def parse_session_title(title: str) -> dict[str, Any]:
    """'22/9, kl. 12:15-16:00 i 46.3-042: Indholdsanalyse (Frederik)' ->
    name '22/9: Indholdsanalyse', date '22/9', teachers ['Frederik']."""
    rest, teachers = split_teachers(_plain(title))
    date_match = _DATE_START.match(rest)
    date = date_match.group(1) if date_match else None
    # "kl. 12:15" has no space after its colon; the title's own colon has.
    topic = rest.split(": ", 1)[1].strip() if ": " in rest else rest
    name = f"{date}: {topic}" if date and topic != rest else topic
    return {"name": name[:200], "date": date, "teachers": teachers}


def name_terms(text: str) -> dict[str, Any]:
    """What a reference or a filename can be recognised by: the names before
    its year, and the year. 'Jann, B., & Hinz, T. (2016). Kap 9 ...' ->
    names {'jann', 'hinz'}, year '2016'."""
    plain = _plain(text)
    year_match = _YEAR.search(plain)
    head = plain[: year_match.start()] if year_match else plain
    names = []
    for word in re.findall(r"[^\W\d_][^\W\d_'’-]*", head):
        folded = fold_name(word)
        if len(folded) >= 3 and folded not in _NOT_NAMES and folded not in names:
            names.append(folded)
    # Authors come first. When the year comes late -- "Vreese, Claes H. “News
    # Framing ...” 2005" -- the words after the first few are the title's.
    return {
        "names": set(names[:5]),
        "words": _label_words(plain),
        "year": year_match.group(1) if year_match else None,
    }


def _same_name(a: str, b: str) -> bool:
    """The same name, or one letter apart in a long one: 'Brinkman' and 'Brinkmann'."""
    if a == b:
        return True
    if min(len(a), len(b)) < 6 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _same_text_other_year(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """A journal article first online and later in print carries two years:
    'cotter-2018-playing-the-visibility-game.pdf' is 'Cotter, K. (2019).
    Playing the visibility game ...'. The same author, a year or three apart,
    and three of the title's words in common."""
    try:
        apart = abs(int(a["year"][:4]) - int(b["year"][:4]))
    except (TypeError, ValueError):
        return False
    if apart > 3:
        return False
    if not any(_same_name(x, y) for x in a["names"] if len(x) >= 4 for y in b["names"]):
        return False
    names = a["names"] | b["names"]
    shared = {w for w in a.get("words", set()) & b.get("words", set()) if not w.isdigit() and w not in names}
    return len(shared) >= 3


def _terms_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two labels name the same text: a shared author's name, or --
    for a file named after its title, 'Storytelling with Data - 2015 chap2' --
    two shared words. Two years that differ part them, unless the author and
    the title are the same (online first, then in print)."""
    if a["year"] and b["year"] and a["year"] != b["year"]:
        return _same_text_other_year(a, b)
    if any(_same_name(x, y) for x in a["names"] if len(x) >= 4 for y in b["names"]):
        return True
    return len(a.get("words", set()) & b.get("words", set())) >= 2


def _file_extension(line: str, label: str) -> Optional[str]:
    after = _LINK.sub(" ", line)
    m = _EXTENSION_TAG.search(after) or re.search(r"\.(pdf|docx|pptx|xlsx|html?)\b", label, re.I)
    if not m:
        return None
    ext = m.group(1).lower()
    return {"doc": "docx", "ppt": "pptx", "xls": "xlsx", "htm": "html"}.get(ext, ext)


def _clean_activity_label(text: str) -> str:
    # Moodle's hidden "Fil"/"Mappe" comes along in a copy, sometimes glued
    # to the name: "Awilda-ChromeMappe".
    text = re.sub(r"(?:\s+(?:Fil|File|URL|Side|Page)|\s*(?:Mappe|Folder))\s*$", "", _plain(text))
    return text.strip()


# ---- the parse --------------------------------------------------------------

def _new_session(title: Optional[str], first_line: str = "") -> dict[str, Any]:
    if title:
        parsed = parse_session_title(title)
    else:
        # The part of the page above the first section heading. It becomes a
        # kursusgang only if it holds texts, and is named after its first line.
        lead = _plain(first_line)
        lead = re.split(r"(?<=[.!?])\s", lead, maxsplit=1)[0]
        parsed = {"name": lead[:120] or "Kursusgang", "date": None, "teachers": []}
    return {**parsed, "lines": [], "files": [], "references": [], "skipped": []}


def _read_line(session: dict[str, Any], line: str, mode: Optional[str]) -> Optional[str]:
    """File the line under the session and return the reading mode after it."""
    plain = _plain(line)
    if not plain:
        return mode
    urls = _urls(line)
    activity_url = next((u for u in urls if _moodle_activity(u)), None)

    # A Moodle activity on a line of its own: a file, a folder, a link.
    if activity_url and len(_LINK.findall(line)) == 1 and _LINK.search(line):
        label = _clean_activity_label(_LINK.search(line).group(1))
        activity = _moodle_activity(activity_url)
        ext = _file_extension(line, label)
        if activity == "resource" and (ext is None or ext in READABLE_EXTENSIONS):
            session["files"].append({"label": label, "url": activity_url, "ext": ext})
        else:
            what = ext.upper() if ext else {"folder": "mappe", "url": "link", "page": "side"}.get(activity, activity)
            session["skipped"].append({"label": label, "why": what})
        return mode

    heading = _heading_role(plain)
    if heading:
        session["lines"].append(plain)
        return heading

    if not session["teachers"] and len(session["lines"]) < 3:
        session["teachers"] = teachers_in_line(plain)

    role = mode or (ROLE_PENSUM if _REFERENCE_START.match(plain) else None)
    # Under a reading heading a linked line is a text even without a year:
    # "A Gentle Introduction to MLOps | Towards Data Science".
    linked_text = mode and urls and len(plain) >= 15 and not _INSTRUCTION.search(plain)
    if role and (_looks_like_reference(plain) or linked_text):
        url = urls[0] if urls else None
        session["references"].append({
            "label": plain[:MAX_LABEL_CHARS],
            "role": role,
            "url": url,
            "kind": link_kind(url),
        })
    session["lines"].append(plain)
    return mode


def _merge(session: dict[str, Any]) -> list[dict[str, Any]]:
    """One list of texts: each Moodle file, carrying the role of the
    references it is the file for, then the references with no file."""
    items: list[dict[str, Any]] = []
    claimed: set[int] = set()
    for f in session["files"]:
        low = f["label"].lower()
        is_slides = f["ext"] == "pptx" or any(w in low for w in _SLIDE_WORDS)
        terms = name_terms(f["label"])
        # Slides share the session's topic words with its readings, not their authors.
        matched = [] if is_slides else [
            i for i, r in enumerate(session["references"]) if _terms_match(terms, name_terms(r["label"]))
        ]
        claimed.update(matched)
        roles = {session["references"][i]["role"] for i in matched}
        if is_slides:
            role = ROLE_SLIDES
        elif ROLE_PENSUM in roles:
            role = ROLE_PENSUM
        elif roles or low.startswith(("supplerende", "supplementary")):
            role = ROLE_SUPPLEMENTARY
        else:
            role = ROLE_OTHER
        items.append({
            "label": f["label"][:MAX_LABEL_CHARS],
            "role": role,
            "kind": KIND_MOODLE_FILE,
            "url": f["url"],
            "ext": f["ext"],
            "covers": [session["references"][i]["label"] for i in matched],
        })
    for i, r in enumerate(session["references"]):
        if i not in claimed:
            items.append({**r, "ext": None, "covers": []})
    order = {ROLE_PENSUM: 0, ROLE_SUPPLEMENTARY: 1, ROLE_SLIDES: 2, ROLE_OTHER: 3}
    return sorted(items, key=lambda it: order[it["role"]])


def _description(session: dict[str, Any]) -> str:
    lines = list(session["lines"])
    named = any(teachers_in_line(line) for line in lines[:3])
    if session["teachers"] and not named:
        label = "Underviser" if len(session["teachers"]) == 1 else "Undervisere"
        lines.insert(0, f"{label}: {', '.join(session['teachers'])}")
    return "\n".join(lines).strip()


def _merge_same_name(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One session per name. A whole-page copy holds Moodle's course index
    as well as the course itself, so each section can come twice."""
    merged: dict[str, dict[str, Any]] = {}
    for s in sessions:
        key = s["name"].casefold()
        if key not in merged:
            merged[key] = s
            continue
        into = merged[key]
        into["lines"].extend(l for l in s["lines"] if l not in into["lines"])
        seen = {f["url"] for f in into["files"]}
        into["files"].extend(f for f in s["files"] if f["url"] not in seen)
        seen = {r["label"] for r in into["references"]}
        into["references"].extend(r for r in s["references"] if r["label"] not in seen)
        seen = {k["label"] for k in into["skipped"]}
        into["skipped"].extend(k for k in s["skipped"] if k["label"] not in seen)
    return list(merged.values())


def parse_course_plan(html: str = "", text: str = "") -> list[dict[str, Any]]:
    """The kursusgange in a pasted Moodle page, each with its texts.

    HTML is read when there is any -- a copy from the browser carries it, and
    with it the links that tell a section from a file. Plain text works too;
    a section is then a line that starts with a date.
    """
    lines = html_to_lines(html) if html.strip() else [l.strip() for l in text.splitlines()]
    sessions: list[dict[str, Any]] = []
    current: Optional[dict[str, Any]] = None
    mode: Optional[str] = None
    for line in lines:
        if not line.strip():
            continue
        urls = _urls(line)
        plain = _plain(line)
        is_heading = any(_is_section_link(u) for u in urls) and len(plain) <= 200
        if not is_heading and not urls and _DATE_START.match(plain) and len(plain) <= 160:
            is_heading = True
        if is_heading:
            current = _new_session(plain)
            sessions.append(current)
            mode = None
            continue
        if current is None:
            current = _new_session(None, line)
            current["preamble"] = True
            sessions.append(current)
        tag = _EXTENSION_ONLY.match(plain)
        if tag and current["files"] and current["files"][-1]["ext"] is None:
            # The file type on a line of its own, under the file it belongs to.
            last = current["files"][-1]
            last["ext"] = _file_extension(tag.group(1), "")
            if last["ext"] not in READABLE_EXTENSIONS:
                current["files"].pop()
                current["skipped"].append({"label": last["label"], "why": last["ext"].upper()})
            continue
        mode = _read_line(current, line, mode)

    result = []
    for s in _merge_same_name(sessions):
        items = _merge(s)
        if s.get("preamble") and not items:
            continue
        result.append(fit_session({**s, "description": _description(s), "items": items}))
    return result[:MAX_SESSIONS]


def fit_item(item: dict[str, Any]) -> Optional[dict[str, Any]]:
    """An item within the limits a kursusgang keeps, or None if it has no name."""
    label = " ".join(str(item.get("label") or "").split())[:MAX_LABEL_CHARS]
    if not label:
        return None
    url = item.get("url")
    url = url if isinstance(url, str) and url.startswith(("http://", "https://")) and len(url) <= MAX_URL_CHARS else None
    ext = item.get("ext")
    role = item.get("role") if item.get("role") in ROLES else ROLE_OTHER
    kind = item.get("kind") if item.get("kind") in KINDS else link_kind(url)
    return {
        "label": label,
        "role": role,
        "kind": kind,
        "url": url,
        "ext": ext if isinstance(ext, str) and len(ext) <= 10 else None,
        "covers": [str(c)[:MAX_LABEL_CHARS] for c in (item.get("covers") or [])][:MAX_COVERS],
    }


def fit_session(session: dict[str, Any]) -> dict[str, Any]:
    """A session within the limits, so what the preview shows can be saved."""
    items = [fitted for fitted in (fit_item(i) for i in session.get("items") or []) if fitted]
    return {
        "name": (" ".join(str(session.get("name") or "").split()) or "Kursusgang")[:MAX_NAME_CHARS],
        "date": session.get("date"),
        "teachers": [str(t).strip()[:80] for t in (session.get("teachers") or []) if str(t).strip()][:MAX_TEACHERS],
        "description": str(session.get("description") or "")[:MAX_DESCRIPTION_CHARS],
        "items": items[:MAX_ITEMS],
        "skipped": session.get("skipped") or [],
    }


# ---- matching uploaded texts to the plan -----------------------------------

def filename_terms(filename: str) -> dict[str, Any]:
    """A filename read like a reference: 'Jann_Hinz_2016_kap9.pdf' ->
    names {'jann', 'hinz'}, year '2016'. The upload's timestamp is dropped."""
    base = re.sub(r"^\d{8}-\d{6}-", "", str(filename or ""))
    base = re.sub(r"\.(pdf|docx|pptx)$", "", base, flags=re.I)
    base = re.sub(r"(?<=[a-zæøå])(?=[A-ZÆØÅ])", " ", base)
    base = re.sub(r"[_+]", " ", base)
    base = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", base)
    year_match = _YEAR.search(base)
    names = {
        fold_name(w) for w in re.findall(r"[^\W\d_]+", base)
        if len(fold_name(w)) >= 3 and fold_name(w) not in _NOT_NAMES
    }
    return {"names": names, "year": year_match.group(1) if year_match else None}


def item_terms(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Every way an item can be recognised: its own label and each reference it covers."""
    labels = [item.get("label") or ""] + list(item.get("covers") or [])
    return [name_terms(label) for label in labels if label]


def _label_words(label: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", fold_name(_plain(label))) if len(w) >= 4 and w not in _NOT_NAMES}


def match_score(item: dict[str, Any], filename: str) -> int:
    """How well a file answers to an item; 0 is no match.

    A reference is recognised by an author's name, and a year when both have
    one. A label with no year and no names -- 'Slides Intro' -- must share
    two words with the filename, or be it.
    """
    file_terms = filename_terms(filename)
    label_terms = name_terms(item.get("label") or "")
    label_year = label_terms["year"]
    if label_year and file_terms["year"] and label_year != file_terms["year"]:
        stem = re.sub(r"\.(pdf|docx|pptx)$", "", re.sub(r"^\d{8}-\d{6}-", "", str(filename or "")), flags=re.I)
        if not _same_text_other_year(label_terms, name_terms(stem.replace("-", " ").replace("_", " "))):
            return 0
        return 2 * len({n for n in label_terms["names"] if len(n) >= 4} & file_terms["names"])
    best = 0
    for terms in item_terms(item):
        if _terms_match(terms, file_terms):
            shared = len({n for n in terms["names"] if len(n) >= 4} & file_terms["names"])
            year_bonus = 1 if terms["year"] and terms["year"] == file_terms["year"] else 0
            best = max(best, 2 * shared + year_bonus)
    words = _label_words(item.get("label") or "")
    stem = fold_name(re.sub(r"\.(pdf|docx|pptx)$", "", re.sub(r"^\d{8}-\d{6}-", "", filename), flags=re.I))
    if words and fold_name(_plain(item.get("label") or "")).strip() == stem.replace("_", " ").strip():
        best = max(best, 10)
    elif len(words & file_terms["names"]) >= 2:
        best = max(best, len(words & file_terms["names"]))
    return best


def short_reference(label: str) -> Optional[str]:
    """A reference as a short name for the text: 'Hagar, N., & Diakopoulos,
    N. (2025). Algorithmic indifference: The dearth of ...' -> 'Hagar &
    Diakopoulos (2025): Algorithmic indifference'. None when the label is not
    a reference with authors, a year and a title."""
    plain = " ".join(_plain(label or "").split())
    year = _YEAR.search(plain)
    if not year or year.start() == 0:
        return None
    in_brackets = plain[year.start() - 1: year.start()] == "("
    head = plain[: year.start()].rstrip(" (,.")
    # A reference names its authors 'Cotter, K.' or puts the year in
    # brackets; 'Johansen 2025 Kap 14' is a filename and keeps its name.
    if not in_brackets and "," not in head:
        return None
    title = plain[year.end():].lstrip(" ).,:")
    title = re.split(r"(?<=[^\s.]{3})[.:?!]\s|[.:?!]$", title, maxsplit=1)[0].strip(" .,:")
    # "Cotter, K." / "Hagar, N., & Diakopoulos, N." / "Jann, B., Hinz, T. og X, Y."
    authors = [a.strip() for a in re.split(r"\s*(?:&|\bog\b|\band\b)\s*|,\s*(?=[^\W\d_][^\W\d_'’-]+,)", head) if a.strip()]
    surnames = []
    for a in authors:
        word = re.match(r"([^\W\d_][^\W\d_'’-]+)", a.strip(" ,."))
        if word and len(word.group(1)) >= 2 and fold_name(word.group(1)) not in _NOT_NAMES:
            surnames.append(word.group(1))
    if not surnames or not re.search(r"[^\W\d_]{3,}", title):
        return None
    if len(surnames) == 1 and "et al" in head.lower():
        who = f"{surnames[0]} et al."
    elif len(surnames) == 1:
        who = surnames[0]
    elif len(surnames) == 2:
        who = f"{surnames[0]} & {surnames[1]}"
    else:
        who = f"{surnames[0]} et al."
    if len(title) > 80:
        title = title[:78].rsplit(" ", 1)[0] + " …"
    return f"{who} ({year.group(0)}): {title}"


def _numbers(text: str) -> set[str]:
    """Chapter and part numbers -- 'kap 4', 'ch3' -- but not years."""
    spaced = re.sub(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])", " ", str(text or ""))
    return {n for n in re.findall(r"\b\d{1,3}\b", spaced)}


def match_plan(
    conn: Any,
    course_id: int,
    document_id: Optional[int] = None,
) -> int:
    """Find the uploaded texts for the plan's missing items, and put each
    text in its kursusgang. Returns how many items were found.

    Two files for one reference -- chapter 4 and chapter 6 of the same book
    -- are told apart by their chapter numbers, and within a kursusgang a
    file answers to one item only: two items are two files in Moodle.
    """
    from .db import (
        add_block_document, list_course_plan, list_documents_for_course, set_document_slides, set_plan_item_document,
    )

    plans = list_course_plan(conn, course_id)
    documents = [d for d in list_documents_for_course(conn, course_id) if d.get("kind") != "draft"]
    if document_id is not None:
        documents = [d for d in documents if int(d["id"]) == int(document_id)]
    if not documents:
        return 0
    found = 0
    for block_id, plan in plans.items():
        used = {int(i["document_id"]) for i in plan["items"] if i.get("document_id")}
        for item in plan["items"]:
            if item.get("document_id"):
                continue
            wanted = _numbers(item.get("label") or "")
            scored = []
            for doc in documents:
                if int(doc["id"]) in used:
                    continue
                names = [str(doc.get("filename") or "")] + ([str(doc["display_name"])] if doc.get("display_name") else [])
                score = max(match_score(item, n) for n in names)
                if not score:
                    continue
                numbers = set().union(*(_numbers(n) for n in names))
                if wanted and numbers and not wanted & numbers:
                    continue  # "kap 6" is not the file named "kap4"
                scored.append((score + len(wanted & numbers), -int(doc["id"]), int(doc["id"])))
            if not scored:
                continue
            best = max(scored)[2]
            set_plan_item_document(conn, int(item["id"]), best)
            add_block_document(conn, block_id, course_id, best)
            # The plan lists it as slides: a PDF of slides is slides too.
            if item.get("role") == ROLE_SLIDES:
                set_document_slides(conn, best, None, True)
            used.add(best)
            item["document_id"] = best
            found += 1
    return found
