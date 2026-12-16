"""rucai.dk/artikeltest: the interview test's idea, with news articles as the
material instead of interviews.

Students put in articles -- a pdf, or a link the server fetches -- and the
texts they read them with (a framing theory, say), and describe how each text
is to be used. The analysis and the chat follow those descriptions.

What is analysed, and what is cited: framing is coded per article (Entman's
four functions, the generic frames of Semetko & Valkenburg), so the article is
the unit of analysis. Within it, the parts where framing is done are kept
apart as units the answer must point to: the headline [O], the standfirst [R],
subheadings, the paragraphs [¶1], [¶2] ... and the pictures [B1], [B2] ...

Pictures: the server's own model can see, so each picture gets a plain
description -- what is shown, how it is shot, any text in it -- written once
when the article is read in, kept apart from the caption, and open to
correction like a transcript. The analysis reads the caption and the
description, never the picture itself, so what it says about a picture can
always be checked against what the students see.

Everything runs locally, and every RUCAI user has a room of their own.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import logging
import json
import re
import secrets
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import usage as usage_meter
from .auth import (
    clear_login_failures_for,
    is_login_rate_limited,
    login_keys,
    record_login_failures,
    verify_credentials,
)
from .config import load_settings
from .db import (
    clear_chunks,
    create_or_activate_course,
    delete_document,
    get_connection,
    get_or_create_document,
    insert_chunk,
    list_documents_for_course,
    summarise_usage,
    update_document_display_name,
)
from .embeddings import embed_text
from .ingest import ingest_document
from .interviewtest import _cookie_secure, _norm, quote_found
from .llm import LlmConfig, chat_with_config, default_llm_config
from .prompts import recent_turns
from .search import search_chunks, spread_document_chunks

router = APIRouter()

COOKIE = "rucai_atest"
OWNER = "artikeltest"
COURSE_TITLE = "Artikeltest (proof of concept)"
SESSION_HOURS = 12
# The test version's limits, said on the page as well.
MAX_ARTICLES = 10
MAX_OWN_TEXTS = 4
MAX_PDF_BYTES = 60 * 1024 * 1024
MAX_PAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGES = 8
# Smaller than this is a logo, an icon or an avatar, not a news picture.
MIN_IMAGE_SIDE = 200
MIN_IMAGE_AREA = 60_000
# Under this many words, a fetched page has most likely stopped at a paywall.
SHORT_ARTICLE_WORDS = 150
# Articles analysed together are read whole; more than this does not fit.
MAX_ANALYSIS_CHARS = 45_000
FETCH_TIMEOUT = 15.0
USER_AGENT = "Mozilla/5.0 (compatible; RUCAI-artikeltest/0.1; +https://rucai.dk)"

KINDS = {
    "overskrift": "Overskrift",
    "underrubrik": "Underrubrik",
    "mellemrubrik": "Mellemrubrik",
    "afsnit": "Afsnit",
    "billede": "Billede",
}

_sessions: Dict[str, Tuple[datetime, str]] = {}
_lock = threading.Lock()


# ---- storage -----------------------------------------------------------------

def _root() -> Path:
    root = Path(load_settings().data_root) / "artikeltest"
    for sub in ("articles", "images", "texts", "pdfs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _meta_path() -> Path:
    return _root() / "meta.json"


def _load_meta() -> Dict[str, Any]:
    path = _meta_path()
    if not path.exists():
        return {"courses": {}, "articles": {}, "texts": {}, "text_uploads": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_meta(meta: Dict[str, Any]) -> None:
    path = _meta_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _update_article(art_id: str, **changes: Any) -> None:
    with _lock:
        meta = _load_meta()
        art = meta.setdefault("articles", {}).get(art_id)
        if art is not None:
            art.update(changes)
            _save_meta(meta)


def _article_path(art_id: str) -> Path:
    return _root() / "articles" / f"{art_id}.json"


def _read_units(art_id: str) -> Dict[str, Any]:
    path = _article_path(art_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artiklen er ikke indlæst endnu.")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_units(art_id: str, data: Dict[str, Any]) -> None:
    path = _article_path(art_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


# ---- login -------------------------------------------------------------------

def require_atest(request: Request) -> str:
    """The RUCAI user the session belongs to."""
    token = request.cookies.get(COOKIE) or ""
    with _lock:
        session = _sessions.get(token)
    if not token or not session or session[0] < datetime.now(timezone.utc):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Log ind for at bruge artikeltesten.")
    return session[1]


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=200)


@router.post("/artikeltest/api/login")
def atest_login(req: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
    username = req.username.strip()
    client = getattr(getattr(request, "client", None), "host", "") or ""
    keys = login_keys("atest", username.lower(), client)
    if any(is_login_rate_limited(k) for k in keys):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="For mange forsøg. Vent lidt, og prøv igen.")
    if not verify_credentials(username, req.password, load_settings()):
        record_login_failures(keys)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Forkert brugernavn eller adgangskode.")
    clear_login_failures_for(keys)
    token = secrets.token_urlsafe(32)
    with _lock:
        _sessions[token] = (datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS), username)
    response.set_cookie(
        COOKIE, token, httponly=True, samesite="lax", secure=_cookie_secure(request),
        max_age=SESSION_HOURS * 3600, path="/artikeltest",
    )
    return {"ok": True}


@router.post("/artikeltest/api/logout")
def atest_logout(request: Request, response: Response, user: str = Depends(require_atest)) -> Dict[str, Any]:
    with _lock:
        _sessions.pop(request.cookies.get(COOKIE) or "", None)
    response.delete_cookie(COOKIE, path="/artikeltest")
    return {"ok": True}


@router.get("/artikeltest", response_class=HTMLResponse)
def atest_page() -> str:
    return (Path(__file__).resolve().parent / "web" / "artikeltest.html").read_text(encoding="utf-8")


# ---- the user's room ---------------------------------------------------------------

def _course_id(user: str) -> int:
    """The user's own course, made on first use. Owned by OWNER, so it never
    turns up among a teacher's courses."""
    with _lock:
        meta = _load_meta()
        course_id = (meta.get("courses") or {}).get(user)
        if not course_id:
            with get_connection(load_settings()) as conn:
                course = create_or_activate_course(
                    conn, OWNER, f"{COURSE_TITLE} – {user}",
                    "Proof of concept: nyhedsartikler analyseret med teoritekster.",
                )
                conn.commit()
            course_id = int(course["id"])
            meta.setdefault("courses", {})[user] = course_id
            _save_meta(meta)
    return int(course_id)


def _documents(course_id: int) -> List[Dict[str, Any]]:
    with get_connection(load_settings()) as conn:
        return list_documents_for_course(conn, course_id)


def _owner(item: Dict[str, Any]) -> str:
    return str(item.get("owner") or "")


def _articles(user: str) -> List[Dict[str, Any]]:
    meta = _load_meta()
    mine = [a for a in (meta.get("articles") or {}).values() if _owner(a) == user]
    return sorted(mine, key=lambda a: a.get("created_at", ""), reverse=True)


def _article(art_id: str, user: str) -> Dict[str, Any]:
    art = (_load_meta().get("articles") or {}).get(art_id)
    # Another user's article does not exist, as far as this user can tell.
    if not art or _owner(art) != user:
        raise HTTPException(status_code=404, detail="Artiklen findes ikke.")
    return art


def _texts(course_id: int) -> List[Dict[str, Any]]:
    """The theory texts in the room, with how each is to be used. A text still
    being read in is left out until it is done."""
    meta = _load_meta()
    usages = meta.get("texts") or {}
    pending = {u.get("path") for u in (meta.get("text_uploads") or {}).values()}
    out = []
    for d in _documents(course_id):
        if d.get("kind") == "empiri" or d.get("path") in pending:
            continue
        out.append({
            "id": int(d["id"]),
            "name": d.get("display_name") or d.get("filename"),
            "chunks": int(d.get("chunk_count") or 0),
            "usage": (usages.get(str(d["id"])) or {}).get("usage") or "",
        })
    return sorted(out, key=lambda t: t["name"].lower())


@router.get("/artikeltest/api/state")
def atest_state(user: str = Depends(require_atest)) -> Dict[str, Any]:
    course_id = _course_id(user)
    meta = _load_meta()
    uploads = sorted(
        (u for u in (meta.get("text_uploads") or {}).values() if _owner(u) == user),
        key=lambda u: u.get("created_at", ""),
    )
    return {
        "user": user,
        "articles": _articles(user),
        "texts": _texts(course_id),
        "text_uploads": [{k: u.get(k) for k in ("id", "filename", "status", "message")} for u in uploads],
        "max_articles": MAX_ARTICLES,
        "max_texts": MAX_OWN_TEXTS,
        "max_whole_chars": MAX_ANALYSIS_CHARS,
        "kinds": KINDS,
    }


# ---- fetching a link safely ----------------------------------------------------------

def _public_address(host: str) -> bool:
    """Whether every address the name resolves to is out on the internet: a
    link must never make the server call itself, its database or its model."""
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return False
    if not infos:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified or not ip.is_global):
            return False
    return True


class FetchError(Exception):
    """Said to the user as it is."""


def safe_get(url: str, max_bytes: int = MAX_PAGE_BYTES, accept: str = "text/html,*/*") -> Tuple[str, str, bytes]:
    """The final address, the content type and the body. Only http(s), only
    public addresses -- checked again at every redirect -- and only so much."""
    import httpx

    for _ in range(6):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise FetchError("Kun almindelige web-adresser (http eller https) kan indlæses.")
        if not _public_address(parsed.hostname):
            raise FetchError(f"Adressen »{parsed.hostname}« kan ikke indlæses herfra.")
        with httpx.Client(follow_redirects=False, timeout=FETCH_TIMEOUT,
                          headers={"User-Agent": USER_AGENT, "Accept": accept, "Accept-Language": "da,en;q=0.5"}) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    url = urljoin(url, resp.headers["location"])
                    continue
                if resp.status_code >= 400:
                    raise FetchError(f"Siden svarede med fejl {resp.status_code}.")
                body = bytearray()
                for block in resp.iter_bytes():
                    body.extend(block)
                    if len(body) > max_bytes:
                        raise FetchError("Siden er for stor til at blive indlæst.")
                return url, resp.headers.get("content-type", ""), bytes(body)
    raise FetchError("Siden sendte videre for mange gange.")


# ---- an article into units ----------------------------------------------------------

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _paragraphs(body: str) -> List[str]:
    parts = [_clean(p) for p in re.split(r"\n\s*\n|\n", body or "")]
    return [p for p in parts if p]


BOILERPLATE = re.compile(
    r"^(læs også|læs mere|del artiklen|del på|annonce|abonnér|tilmeld dig|cookie|accepter|"
    r"foto:|grafik:|se også|relaterede|mest læste|følg med|copyright|©)",
    re.IGNORECASE,
)


def _jsonld_article(soup) -> Optional[Dict[str, Any]]:
    """News sites mostly describe the article for search engines: headline,
    standfirst, the whole text, date, authors and the main picture."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or script.get_text() or "")
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop(0)
            if not isinstance(item, dict):
                continue
            stack.extend(item.get("@graph") or [])
            kind = item.get("@type")
            kinds = kind if isinstance(kind, list) else [kind]
            if any(k in ("NewsArticle", "Article", "ReportageNewsArticle", "AnalysisNewsArticle", "OpinionNewsArticle")
                   for k in kinds) and item.get("articleBody"):
                return item
    return None


def _image_url(node, base: str) -> Optional[str]:
    """The largest version a picture offers."""
    if node is None:
        return None
    srcset = node.get("srcset") or node.get("data-srcset") or ""
    best, width = None, -1
    for part in srcset.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        w = int(re.sub(r"\D", "", bits[1]) or 0) if len(bits) > 1 else 0
        if w > width:
            best, width = bits[0], w
    src = best or node.get("data-src") or node.get("src")
    if not src or src.startswith("data:"):
        return None
    return urljoin(base, src)


def parse_html(html: str, url: str) -> Dict[str, Any]:
    """Headline, standfirst, subheadings, paragraphs and pictures with their
    captions, from a news page."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")

    def meta_content(*names: str) -> str:
        for n in names:
            tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if tag and tag.get("content"):
                return _clean(tag["content"])
        return ""

    ld = _jsonld_article(soup)
    container = soup.find("article") or soup.find("main") or soup.body or soup
    for junk in container.find_all(["script", "style", "nav", "footer", "aside", "form", "noscript", "button"]):
        junk.decompose()

    title = _clean((ld or {}).get("headline") or meta_content("og:title") or (soup.h1.get_text() if soup.h1 else "")
                   or (soup.title.get_text() if soup.title else ""))
    lead = ""
    lead_node = container.find(attrs={"class": re.compile(r"lead|manchet|standfirst|summary|subtitle|teaser|intro|excerpt", re.I)})
    if lead_node is not None and lead_node.name not in ("img", "figure"):
        lead = _clean(lead_node.get_text(" "))
    lead = lead or _clean((ld or {}).get("description") or meta_content("og:description", "description"))

    page_units: List[Dict[str, Any]] = []
    for node in container.find_all(["p", "h2", "h3"]):
        if node.find_parent("figure") is not None:
            continue
        text = _clean(node.get_text(" "))
        if not text or text == lead or text == title or BOILERPLATE.match(text):
            continue
        if node.name in ("h2", "h3"):
            if len(text) <= 160:
                page_units.append({"kind": "mellemrubrik", "text": text})
            continue
        # A line under forty characters that does not end a sentence is a
        # byline, a date or a button, not a paragraph.
        if len(text) < 40 and not re.search(r"[.!?:»”\"]$", text):
            continue
        page_units.append({"kind": "afsnit", "text": text})
    # The structured text is the whole article, but some sites give it as one
    # block without paragraphs; then the page's own paragraphs are better, as
    # long as they hold most of the words.
    ld_units = [{"kind": "afsnit", "text": p} for p in _paragraphs(str((ld or {}).get("articleBody") or ""))]
    count = lambda us: sum(len(u["text"].split()) for u in us)  # noqa: E731
    if ld_units and (len(ld_units) >= 3 or count(page_units) < 0.6 * count(ld_units)):
        units = ld_units
    else:
        units = page_units

    pictures: List[Dict[str, str]] = []
    seen: set = set()

    def add_picture(src: Optional[str], caption: str) -> None:
        if src and src not in seen and len(pictures) < MAX_IMAGES * 2:
            seen.add(src)
            pictures.append({"url": src, "caption": _clean(caption)})

    hero = meta_content("og:image")
    ld_image = (ld or {}).get("image")
    if isinstance(ld_image, list) and ld_image:
        ld_image = ld_image[0]
    if isinstance(ld_image, dict):
        add_picture(urljoin(url, ld_image.get("url") or ""), ld_image.get("caption") or "")
    elif isinstance(ld_image, str):
        add_picture(urljoin(url, ld_image), "")
    for fig in container.find_all("figure"):
        img = fig.find("img") or fig.find("source")
        cap = fig.find("figcaption")
        add_picture(_image_url(img, url), cap.get_text(" ") if cap else (img.get("alt") if img else "") or "")
    if hero:
        add_picture(urljoin(url, hero), "")

    published = _clean(str((ld or {}).get("datePublished") or meta_content("article:published_time") or ""))
    authors = (ld or {}).get("author")
    if isinstance(authors, dict):
        authors = [authors]
    byline = ", ".join(_clean(a.get("name", "")) for a in authors or [] if isinstance(a, dict) and a.get("name"))
    outlet = meta_content("og:site_name") or (urlparse(url).hostname or "")
    return {"title": title, "lead": lead, "units": units, "pictures": pictures,
            "published": published[:25], "byline": byline, "outlet": outlet}


def join_lines(lines: List[str]) -> List[str]:
    """Lines into paragraphs: a paragraph ends at a blank line, or where a
    sentence ends well short of the usual line length."""
    widths = sorted(len(l.strip()) for l in lines if l.strip())
    full = widths[int(len(widths) * 0.8)] if widths else 80
    paragraphs: List[str] = []
    current = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue
        # A word broken at the end of a line is joined again.
        if current.endswith("-") and line[:1].islower():
            current = current[:-1] + line
        else:
            current = f"{current} {line}".strip() if current else line
        if re.search(r"[.!?:»”\"]$", line) and len(line) < 0.8 * full:
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return [_clean(p) for p in paragraphs if _clean(p)]


def parse_pdf(path: Path) -> Dict[str, Any]:
    """Paragraphs and pictures from a pdf. A pdf keeps no headings or
    paragraphs as such, so lines are joined into paragraphs where a sentence
    ends short of the margin; the students correct the rest by hand."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    lines: List[str] = []
    images: List[bytes] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        lines.extend(text.splitlines())
        lines.append("")
        try:
            for img in page.images:
                if len(images) < MAX_IMAGES * 2:
                    images.append(img.data)
        except Exception:
            continue  # a picture that cannot be read costs that picture only
    paragraphs = join_lines(lines)
    title = _clean((reader.metadata or {}).get("/Title") or "") if reader.metadata else ""
    if not title and paragraphs and len(paragraphs[0]) <= 160:
        title = paragraphs.pop(0)
    lead = ""
    if paragraphs and len(paragraphs[0]) <= 400 and len(paragraphs) > 2:
        lead = paragraphs.pop(0)
    return {
        "title": title, "lead": lead, "units": [{"kind": "afsnit", "text": p} for p in paragraphs],
        "pictures": [{"data": d, "caption": ""} for d in images], "published": "", "byline": "", "outlet": "",
    }


def _look(img) -> int:
    """A 64-bit fingerprint of how a picture looks, the same at any size: the
    page's main picture is often there twice, large and small."""
    small = img.convert("L").resize((8, 8))
    px = list(small.tobytes())
    mean = sum(px) / len(px)
    return sum(1 << i for i, v in enumerate(px) if v > mean)


def _save_image(data: bytes, art_id: str, n: int, seen: List[int]) -> Optional[str]:
    """A picture as a jpeg of at most 1600 px; "" for a picture already kept,
    None for a logo, an icon or something that is not a picture."""
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return None
    w, h = img.size
    if min(w, h) < MIN_IMAGE_SIDE or w * h < MIN_IMAGE_AREA:
        return None
    img = img.convert("RGB")
    look = _look(img)
    if any(bin(look ^ other).count("1") <= 6 for other in seen):
        return ""
    seen.append(look)
    img.thumbnail((1600, 1600))
    name = f"{art_id}-{n}.jpg"
    img.save(_root() / "images" / name, "JPEG", quality=85)
    return name


def number_units(title: str, lead: str, units: List[Dict[str, Any]], pictures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The article's parts in order, each with the id the analysis cites it by:
    O for the headline, R for the standfirst, ¶1, ¶2 ... for paragraphs and
    subheadings in turn, B1, B2 ... for pictures."""
    out: List[Dict[str, Any]] = []
    if title:
        out.append({"id": "O", "kind": "overskrift", "text": title})
    if lead:
        out.append({"id": "R", "kind": "underrubrik", "text": lead})
    for n, u in enumerate(units, 1):
        out.append({"id": f"¶{n}", "kind": u["kind"], "text": u["text"]})
    for n, p in enumerate(pictures, 1):
        out.append({"id": f"B{n}", "kind": "billede", "file": p["file"], "caption": p.get("caption", ""),
                    "description": p.get("description", ""), "text": ""})
    return out


def renumber(units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ids again after an edit, so ¶ and B always count from one."""
    para = pic = 0
    for u in units:
        if u["kind"] == "overskrift":
            u["id"] = "O"
        elif u["kind"] == "underrubrik":
            u["id"] = "R"
        elif u["kind"] == "billede":
            pic += 1
            u["id"] = f"B{pic}"
        else:
            para += 1
            u["id"] = f"¶{para}"
    return units


def article_text(data: Dict[str, Any]) -> str:
    """The article as the model reads it: every unit on a line of its own,
    marked with its id; a picture by its caption and its description."""
    lines = []
    head = " · ".join(x for x in (data.get("outlet"), data.get("published"), data.get("byline")) if x)
    if head:
        lines.append(f"({head})")
    for u in data.get("units") or []:
        if u["kind"] == "billede":
            cap = u.get("caption") or "(ingen billedtekst)"
            desc = u.get("description") or "(ikke beskrevet)"
            lines.append(f"[{u['id']}] Billede. Billedtekst: {cap} Beskrivelse (RUCAI): {desc}")
        else:
            label = {"overskrift": "Overskrift", "underrubrik": "Underrubrik", "mellemrubrik": "Mellemrubrik"}.get(u["kind"])
            lines.append(f"[{u['id']}] {label + ': ' if label else ''}{u['text']}")
    return "\n".join(lines)


def _words(data: Dict[str, Any]) -> int:
    return sum(len((u.get("text") or "").split()) for u in data.get("units") or [] if u["kind"] != "billede")


# ---- describing pictures with the server's own model --------------------------------

DESCRIBE_PICTURE = """Du beskriver et pressefoto til studerende, der laver framinganalyse af nyhedsartikler.
Beskriv kun, hvad der ses – ikke hvad det betyder. Skriv på dansk, 3–6 sætninger:
- Hvem og hvad ses: personer (køn, alder, påklædning, udtryk, hvad de gør), sted, genstande.
- Hvordan er det taget: afstand (nærbillede, halvtotal, total), vinkel (oppefra, nedefra, i øjenhøjde), hvor personerne ser hen, lys og farver.
- Tekst i billedet, skrevet ordret.
Gæt ikke på navne på personer, medmindre navnet står i billedet. Er du i tvivl, så sig det."""


def describe_picture(path: Path, caption: str) -> str:
    settings = load_settings()
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    note = f"Billedteksten i artiklen lyder: »{caption}«" if caption else "Billedet har ingen billedtekst."
    messages = [
        {"role": "system", "content": DESCRIBE_PICTURE},
        {"role": "user", "content": f"{note}\nBeskriv billedet.", "images": [b64]},
    ]
    return chat_with_config(messages, settings, _local(), max_tokens=400).strip()


def _local() -> LlmConfig:
    # Articles and pictures are read by the server's own model, unless
    # LLM_PROVIDER_ARTIKELTEST is set to "sdu" -- a decision of its own.
    return default_llm_config(load_settings(), "artikeltest")


# ---- reading an article in -------------------------------------------------------------

def _read_in(art_id: str, user: str, source: Dict[str, Any]) -> None:
    """Fetch or open, split into units, keep the pictures, describe them."""
    # A thread starts with empty context, so the picture descriptions would
    # otherwise go uncounted in the user's usage bar.
    usage_meter.current_user.set(f"atest:{user}")
    try:
        if source["type"] == "url":
            _update_article(art_id, status="running", message="Indlæser siden")
            final, ctype, body = safe_get(source["url"])
            if "pdf" in ctype.lower():
                pdf = _root() / "pdfs" / f"{art_id}.pdf"
                pdf.write_bytes(body)
                parsed = parse_pdf(pdf)
            else:
                parsed = parse_html(body.decode("utf-8", errors="replace"), final)
            source_label = final
        else:
            _update_article(art_id, status="running", message="Indlæser pdf'en")
            parsed = parse_pdf(Path(source["path"]))
            source_label = source["filename"]

        _update_article(art_id, message="Indlæser billederne")
        pictures: List[Dict[str, Any]] = []
        looks: List[int] = []
        for pic in parsed["pictures"]:
            if len(pictures) >= MAX_IMAGES:
                break
            data = pic.get("data")
            if data is None:
                try:
                    _, _, data = safe_get(pic["url"], max_bytes=MAX_IMAGE_BYTES, accept="image/*")
                except FetchError:
                    continue
            name = _save_image(data, art_id, len(pictures) + 1, looks)
            if name:
                pictures.append({"file": name, "caption": pic.get("caption", "")})
            elif name == "" and pic.get("caption") and pictures and not pictures[-1]["caption"]:
                # The same picture again, with the caption the first lacked.
                pictures[-1]["caption"] = pic["caption"]

        units = number_units(parsed["title"], parsed["lead"], parsed["units"], pictures)
        data = {
            "title": parsed["title"] or source_label, "source": source_label, "outlet": parsed["outlet"],
            "published": parsed["published"], "byline": parsed["byline"], "units": units,
        }
        _write_units(art_id, data)
        words = _words(data)
        warning = ""
        if words == 0:
            warning = "Der blev ikke fundet nogen tekst. Er det en scannet pdf, eller kræver siden login?"
        elif source["type"] == "url" and words < SHORT_ARTICLE_WORDS:
            warning = (f"Kun {words} ord blev fundet – artiklen stopper måske ved en betalingsmur. "
                       "Har I adgang, så gem den som pdf og læg pdf'en op i stedet.")
        _update_article(art_id, title=data["title"], source=source_label, outlet=parsed["outlet"],
                        words=words, pictures=len(pictures), warning=warning)

        for n, u in enumerate([u for u in units if u["kind"] == "billede"], 1):
            _update_article(art_id, message=f"Beskriver billede {n} af {len(pictures)}")
            try:
                desc = describe_picture(_root() / "images" / u["file"], u.get("caption", ""))
            except Exception as exc:  # one picture failing leaves the rest
                desc = ""
                _update_article(art_id, warning=(warning + f" Billede {n} kunne ikke beskrives: {exc}").strip())
            current = _read_units(art_id)
            for cu in current["units"]:
                if cu.get("file") == u["file"]:
                    cu["description"] = desc
            _write_units(art_id, current)
        _update_article(art_id, status="done", message="Færdig")
    except FetchError as exc:
        _update_article(art_id, status="failed", message=str(exc))
    except Exception as exc:  # the job reports, never raises into nowhere
        _update_article(art_id, status="failed", message=f"Artiklen kunne ikke indlæses: {exc}"[:400])


def _article_count(user: str, meta: Dict[str, Any]) -> int:
    """Articles that hold a place: all but the failed ones."""
    return sum(1 for a in (meta.get("articles") or {}).values()
               if _owner(a) == user and a.get("status") != "failed")


def _register(user: str, title: str, source: Dict[str, Any]) -> str:
    art_id = uuid.uuid4().hex[:12]
    with _lock:
        meta = _load_meta()
        if _article_count(user, meta) >= MAX_ARTICLES:
            raise HTTPException(status_code=400, detail=(
                f"I testversionen kan du have op til {MAX_ARTICLES} artikler. Slet en for at lægge en ny op."))
        meta.setdefault("articles", {})[art_id] = {
            "id": art_id, "owner": user, "title": title, "source": source.get("url") or source.get("filename"),
            "status": "queued", "message": "I kø", "created_at": datetime.now(timezone.utc).isoformat(),
            "document_id": None,
        }
        _save_meta(meta)
    threading.Thread(target=_read_in, args=(art_id, user, source), daemon=True).start()
    return art_id


class LinksRequest(BaseModel):
    links: List[str] = Field(min_length=1, max_length=MAX_ARTICLES)


@router.post("/artikeltest/api/articles/links")
def atest_links(req: LinksRequest, user: str = Depends(require_atest)) -> Dict[str, Any]:
    _course_id(user)
    ids, refused = [], []
    for raw in req.links:
        url = raw.strip()
        if not url:
            continue
        if not re.match(r"^https?://", url, re.I):
            url = "https://" + url
        if urlparse(url).scheme not in ("http", "https") or not urlparse(url).hostname:
            refused.append(f"»{raw.strip()}« er ikke en web-adresse.")
            continue
        try:
            ids.append(_register(user, url, {"type": "url", "url": url}))
        except HTTPException as exc:
            refused.append(str(exc.detail))
            break
    return {"ids": ids, "refused": refused}


@router.post("/artikeltest/api/articles/pdf")
def atest_pdf(file: UploadFile = File(...), user: str = Depends(require_atest)) -> Dict[str, Any]:
    _course_id(user)
    filename = Path(file.filename or "artikel.pdf").name
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail=f"»{filename}« er ikke en pdf. Gem artiklen som pdf, eller indsæt linket.")
    path = _root() / "pdfs" / f"{uuid.uuid4().hex[:12]}.pdf"
    size = 0
    with path.open("wb") as f:
        while True:
            block = file.file.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_PDF_BYTES:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Filen er for stor (højst 60 MB).")
            f.write(block)
    try:
        art_id = _register(user, filename, {"type": "pdf", "path": str(path), "filename": filename})
    except HTTPException:
        path.unlink(missing_ok=True)
        raise
    return {"id": art_id}


@router.get("/artikeltest/api/articles/{art_id}")
def atest_article(art_id: str, user: str = Depends(require_atest)) -> Dict[str, Any]:
    art = _article(art_id, user)
    data = _read_units(art_id) if _article_path(art_id).exists() else None
    return {"article": art, "data": data}


@router.get("/artikeltest/api/articles/{art_id}/images/{name}")
def atest_image(art_id: str, name: str, user: str = Depends(require_atest)) -> FileResponse:
    _article(art_id, user)
    if not re.fullmatch(rf"{re.escape(art_id)}-\d+\.jpg", name):
        raise HTTPException(status_code=404, detail="Billedet findes ikke.")
    path = _root() / "images" / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Billedet findes ikke.")
    return FileResponse(path, media_type="image/jpeg")


class Unit(BaseModel):
    id: str = Field(default="", max_length=10)
    kind: str = Field(pattern="^(overskrift|underrubrik|mellemrubrik|afsnit|billede)$")
    text: str = Field(default="", max_length=20000)
    file: Optional[str] = Field(default=None, max_length=80)
    caption: str = Field(default="", max_length=3000)
    description: str = Field(default="", max_length=5000)


class ArticleEdit(BaseModel):
    title: str = Field(default="", max_length=400)
    outlet: str = Field(default="", max_length=200)
    published: str = Field(default="", max_length=40)
    byline: str = Field(default="", max_length=300)
    units: List[Unit] = Field(default_factory=list, max_length=2000)


@router.put("/artikeltest/api/articles/{art_id}")
def atest_save(art_id: str, req: ArticleEdit, user: str = Depends(require_atest)) -> Dict[str, Any]:
    """Corrections: the parts' text and kind, pictures' captions and
    descriptions, parts removed. Pictures can be removed, not added."""
    art = _article(art_id, user)
    if art.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Vent, til artiklen er indlæst.")
    data = _read_units(art_id)
    files = {u.get("file") for u in data["units"] if u["kind"] == "billede"}
    units = []
    for u in req.units:
        unit = u.model_dump()
        if unit["kind"] == "billede":
            if unit.get("file") not in files:
                continue
        else:
            unit.pop("file", None)
            unit.pop("caption", None)
            unit.pop("description", None)
            if not unit["text"].strip():
                continue
        units.append(unit)
    data.update(title=req.title.strip() or data["title"], outlet=req.outlet.strip(),
                published=req.published.strip(), byline=req.byline.strip(), units=renumber(units))
    data["edited_at"] = datetime.now(timezone.utc).isoformat()
    _write_units(art_id, data)
    _update_article(art_id, title=data["title"], words=_words(data),
                    pictures=sum(1 for u in units if u["kind"] == "billede"))
    return {"ok": True, "units": data["units"]}


@router.delete("/artikeltest/api/articles/{art_id}")
def atest_delete(art_id: str, user: str = Depends(require_atest)) -> Dict[str, Any]:
    """The article, its pictures, its pdf and its indexed text, all of it."""
    art = _article(art_id, user)
    if art.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Vent, til artiklen er indlæst.")
    if art.get("document_id"):
        with get_connection(load_settings()) as conn:
            delete_document(conn, int(art["document_id"]))
            conn.commit()
    for img in (_root() / "images").glob(f"{art_id}-*.jpg"):
        img.unlink(missing_ok=True)
    _article_path(art_id).unlink(missing_ok=True)
    (_root() / "pdfs" / f"{art_id}.pdf").unlink(missing_ok=True)
    with _lock:
        meta = _load_meta()
        meta.get("articles", {}).pop(art_id, None)
        _save_meta(meta)
    return {"ok": True}


def _index(art_id: str, user: str) -> int:
    """The article as a text in the user's course, type 'empiri': passages of
    whole units, each line marked with its id, embedded locally."""
    art = _article(art_id, user)
    data = _read_units(art_id)
    settings = load_settings()
    course_id = _course_id(user)
    lines = article_text(data).split("\n")
    passages: List[str] = []
    for line in lines:
        if passages and len(passages[-1]) + len(line) < 1400:
            passages[-1] += "\n" + line
        else:
            passages.append(line)
    with get_connection(settings) as conn:
        if art.get("document_id"):
            delete_document(conn, int(art["document_id"]))
        doc_id = get_or_create_document(
            conn, course_id=course_id, path=str(_article_path(art_id)),
            filename=data["title"][:200], source="artikeltest", kind="empiri",
        )
        clear_chunks(conn, doc_id)
        for i, p in enumerate(passages):
            insert_chunk(conn, document_id=doc_id, chunk_index=i, page_start=i + 1, page_end=i + 1,
                         section_title=None, chunk_role="content", content=p, embedding=embed_text(p, settings))
        update_document_display_name(conn, course_id, doc_id, f"Artikel: {data['title'][:180]}")
        conn.commit()
    _update_article(art_id, document_id=doc_id, indexed_at=datetime.now(timezone.utc).isoformat())
    return doc_id


def _fresh_index(art: Dict[str, Any], user: str) -> Optional[int]:
    """The article's index, made again if the article has changed since."""
    if art.get("status") != "done":
        return None
    data = _read_units(art["id"])
    if not art.get("document_id") or (data.get("edited_at") or "") > (art.get("indexed_at") or ""):
        return _index(art["id"], user)
    return int(art["document_id"])


# ---- theory texts ---------------------------------------------------------------------

TOO_MANY_TEXTS = (
    f"I testversionen kan du lægge op til {MAX_OWN_TEXTS} tekster op. Slet en tekst for at lægge en ny op."
)


def _own_text_count(course_id: int, meta: Dict[str, Any], user: str) -> int:
    done = len(_texts(course_id))
    running = sum(1 for u in (meta.get("text_uploads") or {}).values()
                  if u.get("status") == "running" and _owner(u) == user)
    return done + running


def _run_text_ingest(upload_id: str, path: Path, course_id: int, name: str, usage: str) -> None:
    settings = load_settings()
    try:
        doc_id, _ = ingest_document(path, settings, course_id)
        with get_connection(settings) as conn:
            update_document_display_name(conn, course_id, doc_id, name)
            conn.commit()
        with _lock:
            meta = _load_meta()
            meta.setdefault("texts", {})[str(doc_id)] = {"usage": usage}
            meta.setdefault("text_uploads", {}).pop(upload_id, None)
            _save_meta(meta)
    except Exception as exc:
        with _lock:
            meta = _load_meta()
            up = meta.setdefault("text_uploads", {}).get(upload_id)
            if up is not None:
                up.update(status="failed", message=f"Teksten kunne ikke indlæses: {exc}"[:400])
                _save_meta(meta)


@router.post("/artikeltest/api/texts")
def atest_text_upload(
    file: UploadFile = File(...),
    usage: str = Form(default=""),
    user: str = Depends(require_atest),
) -> Dict[str, Any]:
    course_id = _course_id(user)
    filename = Path(file.filename or "tekst").name
    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".docx"):
        raise HTTPException(status_code=400, detail=f"»{filename}« er hverken en pdf eller en docx.")
    if _own_text_count(course_id, _load_meta(), user) >= MAX_OWN_TEXTS:
        raise HTTPException(status_code=400, detail=TOO_MANY_TEXTS)
    upload_id = uuid.uuid4().hex[:12]
    path = _root() / "texts" / f"{upload_id}{suffix}"
    size = 0
    with path.open("wb") as f:
        while True:
            block = file.file.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_PDF_BYTES:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Teksten er for stor (højst 60 MB).")
            f.write(block)
    with _lock:
        meta = _load_meta()
        if _own_text_count(course_id, meta, user) >= MAX_OWN_TEXTS:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=TOO_MANY_TEXTS)
        meta.setdefault("text_uploads", {})[upload_id] = {
            "id": upload_id, "owner": user, "filename": filename, "path": str(path), "status": "running",
            "message": "Indlæses", "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_meta(meta)
    name = Path(filename).stem.replace("_", " ")[:200]
    threading.Thread(
        target=_run_text_ingest, args=(upload_id, path, course_id, name, usage.strip()[:3000]), daemon=True
    ).start()
    return {"id": upload_id}


@router.delete("/artikeltest/api/text-uploads/{upload_id}")
def atest_text_upload_dismiss(upload_id: str, user: str = Depends(require_atest)) -> Dict[str, Any]:
    with _lock:
        meta = _load_meta()
        up = (meta.get("text_uploads") or {}).get(upload_id)
        if not up or up.get("status") != "failed" or _owner(up) != user:
            raise HTTPException(status_code=404, detail="Findes ikke.")
        meta["text_uploads"].pop(upload_id)
        _save_meta(meta)
    Path(up["path"]).unlink(missing_ok=True)
    return {"ok": True}


def _text(doc_id: int, user: str) -> Dict[str, Any]:
    text = next((t for t in _texts(_course_id(user)) if t["id"] == doc_id), None)
    if not text:
        raise HTTPException(status_code=404, detail="Teksten findes ikke.")
    return text


class TextEdit(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    usage: str = Field(default="", max_length=3000)


@router.put("/artikeltest/api/texts/{doc_id}")
def atest_text_edit(doc_id: int, req: TextEdit, user: str = Depends(require_atest)) -> Dict[str, Any]:
    _text(doc_id, user)
    with get_connection(load_settings()) as conn:
        update_document_display_name(conn, _course_id(user), doc_id, req.name.strip())
        conn.commit()
    with _lock:
        meta = _load_meta()
        meta.setdefault("texts", {})[str(doc_id)] = {"usage": req.usage.strip()}
        _save_meta(meta)
    return {"ok": True}


@router.delete("/artikeltest/api/texts/{doc_id}")
def atest_text_delete(doc_id: int, user: str = Depends(require_atest)) -> Dict[str, Any]:
    _text(doc_id, user)
    course_id = _course_id(user)
    doc = next((d for d in _documents(course_id) if int(d["id"]) == doc_id), {})
    with get_connection(load_settings()) as conn:
        delete_document(conn, doc_id)
        conn.commit()
    path = Path(str(doc.get("path") or ""))
    if path.parent == _root() / "texts":
        path.unlink(missing_ok=True)
    with _lock:
        meta = _load_meta()
        (meta.get("texts") or {}).pop(str(doc_id), None)
        _save_meta(meta)
    return {"ok": True}


# ---- analysis and chat ------------------------------------------------------------------

# Quotes in »…«, «…», „…“, “…” or "…": the model is asked for »…« but does not
# always keep to it, and an unchecked quote must not pass for a checked one.
# A quote never runs over a line: an odd mark must not join two quotes.
QUOTE = re.compile(r"»([^«\n]{8,400})«|«([^»\n]{8,400})»|„([^“”\n]{8,400})[“”]|“([^”\n]{8,400})”|\"([^\"\n]{8,400})\"")


def check_quotes(answer: str, source: str) -> Tuple[List[str], int]:
    """The quotes that are not word for word in the source, and how many
    quotes there were to check."""
    body = _norm(source)
    found = [next(g for g in m.groups() if g) for m in QUOTE.finditer(answer)]
    missing = [q for q in found if _norm(q) and not quote_found(q, body)]
    return missing, len(found)

class AnalyseRequest(BaseModel):
    article_ids: List[str] = Field(min_length=1, max_length=MAX_ARTICLES)
    text_ids: List[int] = Field(default_factory=list, max_length=MAX_OWN_TEXTS)
    task: str = Field(default="", max_length=2000)


ANALYSIS_TASK = """Du hjælper studerende med at analysere nyhedsartikler – fx framinganalyse – {basis}.

Analyseenheden er artiklen. Inden for den henviser du til de dele, framingen sker i, med deres mærker: [O] overskriften, [R] underrubrikken, [¶3] et afsnit eller en mellemrubrik, [B1] et billede – ét mærke ad gangen. Ved flere artikler sætter du artiklens nummer foran: [A2 ¶3].
{texts}{task}

Gør sådan, medmindre {follow} siger andet:
1. {concepts}
2. For hver artikel: Hvilken framing ses, og hvor? Peg på de konkrete dele med deres mærker, og citér ordret i »…« (kopieret præcis som i artiklen). Læg mærke til, hvad der står i overskrift og underrubrik, hvem der får ordet, og hvilke ord der bruges.
3. Billeder: Brug billedteksten og RUCAI's beskrivelse af billedet, og sig tydeligt, at det bygger på en beskrivelse, de studerende bør tjekke mod billedet selv.
4. Er der flere artikler: Sammenlign dem til sidst i en kort tabel.
5. Skriv til sidst, hvad teksterne ikke kan forklare, eller hvor en del kan læses på flere måder.

Krav, som altid gælder: Brug kun {only} nedenfor. Det er bedre at skrive »Ingen tegn på det i artiklen« end at strække et eksempel: Modeller har en tendens til at få materiale til at passe ind i den teori, de får, og det skal du modstå. Citater skal være ordrette. Skriv på dansk med overskrifter."""


def _text_block(settings: Any, course_id: int, texts: List[Dict[str, Any]]) -> str:
    per_text = max(3, 12 // max(1, len(texts)))
    blocks = []
    for n, t in enumerate(texts, 1):
        chunks = spread_document_chunks(settings, course_id, [t["id"]], total=per_text)
        excerpt = "\n\n".join(f"[T{n}, s. {c.get('page_start')}] {str(c.get('content'))[:1500]}" for c in chunks)
        usage = t["usage"].strip() or "(ingen beskrivelse – brug teksten, som du finder rimeligt, og sig det)"
        blocks.append(f"[T{n}] {t['name']}\nSådan skal teksten bruges: {usage}\nUddrag:\n{excerpt}")
    return "\n\n---\n\n".join(blocks)


@router.post("/artikeltest/api/analyse")
def atest_analyse(req: AnalyseRequest, user: str = Depends(require_atest)) -> Dict[str, Any]:
    settings = load_settings()
    course_id = _course_id(user)
    arts = [_article(a, user) for a in dict.fromkeys(req.article_ids)]
    if any(a.get("status") != "done" for a in arts):
        raise HTTPException(status_code=409, detail="Vent, til artiklerne er indlæst.")
    available = {t["id"]: t for t in _texts(course_id) if t["chunks"]}
    texts = [available[i] for i in req.text_ids if i in available]
    if not texts and not req.task.strip():
        raise HTTPException(status_code=422, detail="Vælg mindst én tekst, eller skriv, hvad RUCAI skal kigge efter.")
    bodies = []
    for n, a in enumerate(arts, 1):
        data = _read_units(a["id"])
        prefix = f"ARTIKEL A{n}: {data['title']}\n" if len(arts) > 1 else f"ARTIKEL: {data['title']}\n"
        bodies.append(prefix + article_text(data))
    corpus = "\n\n===\n\n".join(bodies)
    if len(corpus) > MAX_ANALYSIS_CHARS:
        raise HTTPException(status_code=422, detail=(
            "Artiklerne er for lange til at blive læst sammen. Vælg færre artikler ad gangen."))
    if texts:
        system = ANALYSIS_TASK.format(
            basis="med de tekster, de har valgt",
            texts="\nUnder TEKSTER står for hver tekst, hvordan den skal bruges. Beskrivelserne er skrevet af de studerende – følg dem.",
            task=f"\n\nOpgaven for denne gang: {req.task.strip()}" if req.task.strip() else "",
            follow="beskrivelserne",
            concepts="Forklar kort de begreber fra teksterne, du bruger, med henvisning til tekst og side, fx [T1, s. 4].",
            only="teksterne og artiklerne",
        )
    else:
        # No texts: the students' own task is the frame, and there is no
        # page to cite -- an answer citing "[T1, s. X]" is worse than none.
        system = ANALYSIS_TASK.format(
            basis="ud fra den opgave, de har skrevet",
            texts="\nDer er ingen teoritekster med denne gang, så henvis ikke til tekster eller sider.",
            task=f"\n\nOpgaven: {req.task.strip()}",
            follow="opgaven",
            concepts="Forklar kort de begreber, opgaven nævner, med dine egne ord, og sig, at de ikke er hentet fra en tekst.",
            only="artiklerne",
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": (
            (f"TEKSTER:\n{_text_block(settings, course_id, texts)}\n\n" if texts else "") + f"ARTIKLER:\n{corpus}"
        )},
    ]
    usage_meter.current_user.set(f"atest:{user}")
    started = time.time()
    answer = chat_with_config(messages, settings, _local())
    missing, checked = check_quotes(answer, corpus)
    return {"answer": answer, "unverified_quotes": missing, "checked_quotes": checked,
            "seconds": round(time.time() - started, 1)}


@router.get("/artikeltest/api/live")
def atest_live(user: str = Depends(require_atest)) -> Dict[str, Any]:
    live = usage_meter.progress(f"atest:{user}")
    return {"active": live is not None, **(live or {})}


@router.get("/artikeltest/api/usage")
def atest_usage(user: str = Depends(require_atest)) -> Dict[str, Any]:
    """What the bar at the bottom shows: everything this user has had the
    model do here -- picture descriptions, analyses and chat -- since usage
    was first recorded, so the figure survives a restart."""
    key = f"atest:{user}"
    try:
        with get_connection(load_settings()) as conn:
            row = summarise_usage(conn, key)
        # Everything here runs on the local model, so all of it costs power.
        local = int(row.get("local_tokens") or 0)
        requests = int(row.get("requests") or 0)
    except Exception:
        logging.getLogger("rucai.artikeltest").warning("Could not read the stored usage totals", exc_info=True)
        session = usage_meter.get(key)
        local, requests = session.local_tokens, session.requests
    wh = local * usage_meter.WH_PER_TOKEN_LOCAL
    return {
        "requests": requests,
        "total_tokens": local,
        "local_wh": round(wh, 4),
        "phone_charges": round(wh / usage_meter.WH_PER_PHONE_CHARGE, 4),
        "wh_per_phone_charge": usage_meter.WH_PER_PHONE_CHARGE,
    }


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=20000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=20)
    scope: str = Field(default="both", pattern="^(articles|texts|both)$")
    article_id: Optional[str] = Field(default=None, max_length=40)
    # The articles ticked to be read whole; the rest are searched. None from a
    # page that predates the ticks, which read the open article whole.
    article_ids: Optional[List[str]] = Field(default=None, max_length=MAX_ARTICLES)


CHAT_SYSTEM = """Du er en sparringspartner for studerende, der analyserer nyhedsartikler med teoritekster.
Svar kun ud fra kilderne nedenfor. Hver artikel er én kilde med sit eget nummer, A1, A2 ..., og hver tekst er én kilde, T1, T2 ...
Henvis sådan og kun sådan: til en del af en artikel med artiklens nummer og delens mærke – [A1 O] overskriften, [A1 R] underrubrikken, [A2 ¶3] et afsnit, [A1 B1] et billede – og til en tekst med side: [T1, s. 4]. Sæt ordrette citater i »…«, kopieret præcis som i kilden.
Et billede kender du kun fra billedteksten og RUCAI's beskrivelse; sig det, når du bruger et billede.
Hvis kilderne ikke rækker, så sig det. Hjælp dem med at tænke selv: stil gerne et opfølgende spørgsmål tilbage."""


def _article_sources(req: "ChatRequest", user: str, settings: Any, course_id: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    """One source per article, numbered A1, A2 ... in the order of the list
    on the page: the ticked articles whole, the others with the passages a
    search found in them, in their own order. Search hits used to be sources
    each, so one article showed up as five and the model took it for five
    articles."""
    done = [a for a in _articles(user) if a.get("status") == "done"]
    if not done:
        raise HTTPException(status_code=422, detail="Læg en artikel op i trin 1 først.")
    order = [a["id"] for a in done]
    wanted = req.article_ids if req.article_ids is not None else [req.article_id] if req.article_id else []
    whole = {a: article_text(_read_units(a)) for a in dict.fromkeys(wanted) if a in order}
    # The same ceiling as an analysis: past it the model loses track.
    if sum(len(t) for t in whole.values()) > MAX_ANALYSIS_CHARS:
        raise HTTPException(status_code=422, detail=(
            "De valgte artikler er for lange til at blive læst hele sammen. "
            "Fjern et flueben – i de artikler, der ikke er valgt, søger RUCAI i stedet."))
    by_doc: Dict[int, str] = {}
    for a in done:
        if a["id"] in whole:
            continue
        doc_id = _fresh_index(a, user)
        if doc_id:
            by_doc[doc_id] = a["id"]
    found: Dict[str, List[Tuple[int, str]]] = {}
    if by_doc:
        for h in search_chunks(req.message, settings, 6, course_id, document_ids=list(by_doc)):
            art_id = by_doc.get(int(h.get("document_id") or 0))
            if art_id:
                found.setdefault(art_id, []).append((int(h.get("page_start") or 0), str(h.get("content"))))
    sources = []
    for n, art_id in enumerate(order, 1):
        if art_id not in whole and art_id not in found:
            continue
        title = _read_units(art_id)["title"]
        if art_id in whole:
            text, where = whole[art_id], "hele artiklen"
        else:
            parts = sorted(set(found[art_id]))
            text, where = "\n…\n".join(p for _, p in parts), "uddrag"
        sources.append({"ref": f"A{n}", "kind": "artikel", "name": f"Artikel: {title}", "where": where, "text": text})
    return sources, order


def _text_sources(req: "ChatRequest", texts: List[Dict[str, Any]], settings: Any, course_id: int) -> List[Dict[str, Any]]:
    """One source per text, T1, T2 ..., its passages in page order, the same
    passage never twice."""
    k = 6 if req.scope == "texts" else 4
    names = {t["id"]: t["name"] for t in texts}
    found: Dict[int, List[Tuple[int, str]]] = {}
    for h in search_chunks(req.message, settings, k, course_id, document_ids=list(names)):
        doc_id = int(h.get("document_id") or 0)
        found.setdefault(doc_id, []).append((int(h.get("page_start") or 0), str(h.get("content"))[:1500]))
    sources = []
    for n, t in enumerate(texts, 1):
        if t["id"] not in found:
            continue
        parts = sorted(set(found[t["id"]]))
        pages = sorted({p for p, _ in parts})
        sources.append({
            "ref": f"T{n}", "kind": "tekst", "name": t["name"],
            "where": "s. " + ", ".join(str(p) for p in pages),
            "text": "\n\n".join(f"[T{n}, s. {p}] {c}" for p, c in parts),
        })
    return sources


@router.post("/artikeltest/api/chat")
def atest_chat(req: ChatRequest, user: str = Depends(require_atest)) -> Dict[str, Any]:
    settings = load_settings()
    course_id = _course_id(user)
    sources: List[Dict[str, Any]] = []
    order: List[str] = []
    if req.scope in ("articles", "both"):
        sources, order = _article_sources(req, user, settings, course_id)
    texts = _texts(course_id) if req.scope in ("texts", "both") else []
    if texts:
        sources += _text_sources(req, texts, settings, course_id)
    source_text = "\n\n".join(f"[{s['ref']}] {s['name']} ({s['where']}):\n{s['text']}" for s in sources) or "(ingen kilder)"
    usages = "\n".join(f"- {t['name']}: {t['usage'].strip()}" for t in texts if t["usage"].strip())
    system = CHAT_SYSTEM + (f"\n\nSådan skal teksterne bruges:\n{usages}" if usages else "")
    messages = (
        [{"role": "system", "content": system}]
        + recent_turns([t.model_dump() for t in req.history])
        + [{"role": "user", "content": f"KILDER:\n{source_text}\n\nSPØRGSMÅL:\n{req.message}"}]
    )
    usage_meter.current_user.set(f"atest:{user}")
    answer = chat_with_config(messages, settings, _local())
    missing, checked = check_quotes(answer, "\n".join(s["text"] for s in sources)) if sources else ([], 0)
    return {
        "answer": answer,
        "sources": [{k: s[k] for k in ("ref", "kind", "name", "where")} for s in sources],
        # [A2 ¶3] in the answer means the second article in this order.
        "article_order": order,
        "unverified_quotes": missing,
        "checked_quotes": checked,
    }
