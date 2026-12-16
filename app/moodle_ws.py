"""Moodle through its own web service: the course plan and its files, fetched.

RUC's Moodle has the Moodle app's web service switched on, and the app logs
in through the browser with the university login. RUCAI uses the same door:
the teacher opens Moodle's app-login page, logs in as usual, and copies the
link Moodle then offers to "open the app" with. That link holds a key for the
teacher's own Moodle account, which RUCAI keeps in memory for a short while
and never writes down.

With the key RUCAI asks Moodle for the course's sections -- each becomes a
kursusgang -- and fetches the PDF, Word and PowerPoint files in them, which are
read in like any upload and put in their kursusgang.

Only Moodle's own documented calls are used (core_webservice_get_site_info,
core_enrol_get_users_courses, core_course_get_contents) and files are fetched
through webservice/pluginfile.php, the way the Moodle app fetches them.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import html as html_lib
import json
import os
import re
import secrets
import time
from pathlib import Path
from threading import Lock
from typing import Any, Optional
from urllib.parse import parse_qs, quote, urlparse

import httpx

from . import moodle_import as mi

DEFAULT_MOODLE_URL = "https://moodle.ruc.dk"
SERVICE = "moodle_mobile_app"
# How long RUCAI remembers a teacher's Moodle key. Long enough to look
# through a course and fetch its files; short enough that a forgotten login
# does not linger.
SESSION_SECONDS = 2 * 60 * 60
MAX_FILE_BYTES = 150 * 1024 * 1024
# Files fetched in one import. A course's texts, not a whole archive: every
# file costs GPU time the students share.
MAX_FILES = 80
TIMEOUT = 60.0

_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_LAUNCH_RE = re.compile(r"token=([A-Za-z0-9+/=_-]+)")
_COURSE_ID_RE = re.compile(r"^\d{1,10}$")


class MoodleError(Exception):
    """Moodle said no, or could not be reached. The message is for the teacher."""

    def __init__(self, message: str, status_code: int = 502, relogin: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.relogin = relogin


def moodle_url() -> str:
    return (os.getenv("MOODLE_URL") or DEFAULT_MOODLE_URL).rstrip("/")


def enabled() -> bool:
    """Off unless the server's .env turns it on: a test feature stays on
    localhost until it is approved for rucai.dk."""
    return (os.getenv("MOODLE_LOGIN") or "").strip().lower() in {"1", "true", "on", "yes"}


# ---- logging in -------------------------------------------------------------

def new_passport() -> str:
    return secrets.token_hex(12)


def launch_url(passport: str, base: Optional[str] = None) -> str:
    """Moodle's app-login page. 'confirmed=1' makes Moodle show a page with
    the link instead of only redirecting to it, so the link can be copied."""
    base = (base or moodle_url()).rstrip("/")
    return (
        f"{base}/admin/tool/mobile/launch.php?service={SERVICE}"
        f"&passport={quote(passport)}&urlscheme=moodlemobile&confirmed=1"
    )


def token_from_link(link: str, passport: Optional[str] = None, base: Optional[str] = None) -> str:
    """The key in the link Moodle offers after login:
    'moodlemobile://token=BASE64' where BASE64 is 'siteid:::token[:::private]'
    and siteid is md5(wwwroot + passport). A bare 32-letter key works too,
    for a Moodle that hands keys out on its security keys page."""
    raw = "".join(str(link or "").split())
    if _TOKEN_RE.match(raw.lower()):
        return raw.lower()
    if "/admin/tool/mobile/launch.php" in raw:
        # The page's own address, copied from the address bar or as a
        # "link to highlight": the key is only in the blue link on the page.
        raise MoodleError(
            "Det er adressen på Moodle-siden, ikke linket. Højreklik på det blå link "
            "»Klik her hvis ikke appen åbner automatisk«, vælg »Kopiér link«, og sæt det ind igen.",
            400,
        )
    m = _LAUNCH_RE.search(raw)
    if not m:
        raise MoodleError(
            "Det ligner ikke linket fra Moodle. Det starter med 'moodlemobile://token='.", 400
        )
    encoded = m.group(1).replace("-", "+").replace("_", "/")
    encoded += "=" * (-len(encoded) % 4)
    try:
        decoded = base64.b64decode(encoded).decode("ascii")
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        raise MoodleError("Linket fra Moodle kunne ikke læses. Kopiér det igen.", 400) from exc
    parts = decoded.split(":::")
    if len(parts) < 2 or not _TOKEN_RE.match(parts[1]):
        raise MoodleError("Linket fra Moodle kunne ikke læses. Kopiér det igen.", 400)
    if passport:
        base = (base or moodle_url()).rstrip("/")
        expected = hashlib.md5(f"{base}{passport}".encode("utf-8")).hexdigest()
        if parts[0] != expected:
            raise MoodleError(
                "Linket hører til et andet login. Klik på 'Log ind på Moodle' igen og brug det nye link.", 400
            )
    return parts[1]


# ---- the key, kept in memory ------------------------------------------------

_sessions: dict[str, dict[str, Any]] = {}
_sessions_lock = Lock()


def remember(username: str, token: str, info: dict[str, Any]) -> dict[str, Any]:
    session = {
        "token": token,
        "userid": int(info.get("userid") or 0),
        "fullname": str(info.get("fullname") or ""),
        "sitename": str(info.get("sitename") or ""),
        "base": moodle_url(),
        "expires": time.time() + SESSION_SECONDS,
    }
    with _sessions_lock:
        _sessions[username] = session
    return public_session(session)


def forget(username: str) -> None:
    with _sessions_lock:
        _sessions.pop(username, None)


def session_for(username: str) -> Optional[dict[str, Any]]:
    with _sessions_lock:
        session = _sessions.get(username)
        if session and session["expires"] < time.time():
            _sessions.pop(username, None)
            session = None
        return dict(session) if session else None


def public_session(session: Optional[dict[str, Any]]) -> dict[str, Any]:
    """What the browser may see: who is logged in, never the key."""
    if not session:
        return {"connected": False}
    return {
        "connected": True,
        "fullname": session["fullname"],
        "sitename": session["sitename"],
        "expires_in": max(0, int(session["expires"] - time.time())),
    }


# ---- calling Moodle ---------------------------------------------------------

def _flatten(params: dict[str, Any]) -> dict[str, str]:
    """Moodle's REST form wants lists as name[0]=..., dicts as name[key]=..."""
    flat: dict[str, str] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}[{k}]", v)
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                walk(f"{prefix}[{i}]", v)
        elif isinstance(value, bool):
            flat[prefix] = "1" if value else "0"
        elif value is not None:
            flat[prefix] = str(value)

    for key, value in params.items():
        walk(key, value)
    return flat


def call(base: str, token: str, function: str, transport: Optional[httpx.BaseTransport] = None, **params: Any) -> Any:
    data = {"wstoken": token, "wsfunction": function, "moodlewsrestformat": "json", **_flatten(params)}
    try:
        with httpx.Client(timeout=TIMEOUT, transport=transport, follow_redirects=False) as client:
            resp = client.post(f"{base}/webservice/rest/server.php", data=data)
    except httpx.HTTPError as exc:
        raise MoodleError("Moodle svarer ikke lige nu. Prøv igen om lidt.") from exc
    if resp.status_code != 200:
        raise MoodleError(f"Moodle svarede med fejl {resp.status_code}.")
    try:
        body = resp.json()
    except ValueError as exc:
        raise MoodleError("Moodle svarede med noget, RUCAI ikke kan læse.") from exc
    if isinstance(body, dict) and body.get("exception"):
        raise _ws_error(body)
    if isinstance(body, dict) and body.get("errorcode"):
        raise _ws_error(body)
    return body


def _ws_error(body: dict[str, Any]) -> MoodleError:
    code = str(body.get("errorcode") or "")
    if code == "invalidtoken":
        return MoodleError("Moodle-adgangen er udløbet. Log ind på Moodle igen.", 401, relogin=True)
    if code in {"requireloginerror", "errorcoursecontextnotvalid", "nopermissions", "accessexception", "invalidrecord"}:
        return MoodleError("Du har ikke adgang til det kursus i Moodle.", 403)
    if code == "servicenotavailable" or code == "webservicesnotenabled":
        return MoodleError("Moodle tillader ikke den slags adgang.", 403)
    message = str(body.get("message") or body.get("error") or code or "ukendt fejl")
    return MoodleError(f"Moodle sagde nej: {message}", 502)


def site_info(base: str, token: str, transport: Optional[httpx.BaseTransport] = None) -> dict[str, Any]:
    info = call(base, token, "core_webservice_get_site_info", transport=transport)
    if not isinstance(info, dict) or not info.get("userid"):
        raise MoodleError("Moodle svarede ikke, som det skulle.")
    return info


def my_courses(base: str, token: str, userid: int, transport: Optional[httpx.BaseTransport] = None) -> list[dict[str, Any]]:
    rows = call(base, token, "core_enrol_get_users_courses", transport=transport, userid=userid)
    courses = []
    for c in rows if isinstance(rows, list) else []:
        courses.append({
            "id": int(c.get("id") or 0),
            "name": html_lib.unescape(str(c.get("fullname") or c.get("shortname") or "")),
            "shortname": html_lib.unescape(str(c.get("shortname") or "")),
            "url": f"{base}/course/view.php?id={int(c.get('id') or 0)}",
            "lastaccess": int(c.get("lastaccess") or 0),
            "hidden": not bool(c.get("visible", 1)),
        })
    # The course last opened first: the one the teacher is planning.
    courses.sort(key=lambda c: (-c["lastaccess"], c["name"].casefold()))
    return [c for c in courses if c["id"]]


def course_id_from(text: str, base: Optional[str] = None) -> int:
    """A course's id from what the teacher pastes: the id, or the course's
    address in Moodle, 'https://moodle.ruc.dk/course/view.php?id=1234'."""
    raw = str(text or "").strip()
    if _COURSE_ID_RE.match(raw):
        return int(raw)
    parsed = urlparse(raw)
    base_host = urlparse(base or moodle_url()).hostname
    if parsed.hostname and parsed.hostname == base_host and parsed.path.endswith("/course/view.php"):
        ids = parse_qs(parsed.query).get("id") or []
        if ids and _COURSE_ID_RE.match(ids[0]):
            return int(ids[0])
    raise MoodleError("Indsæt kursets adresse fra Moodle, fx https://moodle.ruc.dk/course/view.php?id=1234.", 400)


def course_contents(base: str, token: str, course_id: int, transport: Optional[httpx.BaseTransport] = None) -> list[dict[str, Any]]:
    sections = call(base, token, "core_course_get_contents", transport=transport, courseid=int(course_id))
    if not isinstance(sections, list):
        raise MoodleError("Moodle svarede ikke, som det skulle.")
    return sections


# ---- from Moodle's sections to kursusgange ----------------------------------

def _ext(filename: str, mimetype: str = "") -> Optional[str]:
    m = re.search(r"\.([A-Za-z0-9]{2,5})$", filename or "")
    if m:
        ext = m.group(1).lower()
        return {"doc": "docx", "ppt": "pptx", "htm": "html"}.get(ext, ext)
    return {
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    }.get(mimetype or "")


def _display_url(url: str) -> str:
    """A file's address as the teacher opens it in the browser, without the
    web-service part: Moodle's own login then lets it through."""
    url = url.replace("/webservice/pluginfile.php/", "/pluginfile.php/")
    return re.sub(r"[?&]token=[^&]*", "", url)


def _is_own_file(url: str, base: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == "https" or base.startswith("http://")
    ) and parsed.hostname == urlparse(base).hostname and "/pluginfile.php/" in parsed.path


def _module_text(module: dict[str, Any]) -> str:
    return str(module.get("description") or "")


def _section_files(module: dict[str, Any], base: str) -> list[dict[str, Any]]:
    """The readable files of a file or folder activity."""
    files = []
    for f in module.get("contents") or []:
        if f.get("type") != "file":
            continue
        url = str(f.get("fileurl") or "")
        if not _is_own_file(url, base):
            continue
        files.append({
            "filename": str(f.get("filename") or ""),
            "filepath": str(f.get("filepath") or "/"),
            "url": url,
            "size": int(f.get("filesize") or 0),
            "ext": _ext(str(f.get("filename") or ""), str(f.get("mimetype") or "")),
        })
    return files


def _label(text: str) -> str:
    return " ".join(html_lib.unescape(str(text or "")).split())


def sessions_from_contents(sections: list[dict[str, Any]], base: Optional[str] = None) -> list[dict[str, Any]]:
    """A kursusgang per Moodle section, shaped like the pasted plan's, and
    each readable file with where to fetch it ('download').

    A section's own text and its text areas (labels) become the description,
    and the reading list in them is read as in a pasted plan. A file takes
    the role of the heading it sits under -- 'Pensum', 'Supplerende' -- when
    no reference in the text names it.
    """
    base = (base or moodle_url()).rstrip("/")
    # Moodle 5's subsections are sections of their own, shown inside the
    # section that holds them; their content belongs to that section.
    by_id = {int(s.get("id") or 0): s for s in sections}
    parent_of: dict[int, int] = {}
    for s in sections:
        for m in s.get("modules") or []:
            if m.get("modname") == "subsection":
                try:
                    child = int(json.loads(m.get("customdata") or "{}").get("sectionid") or 0)
                except (ValueError, AttributeError):
                    child = 0
                if child in by_id:
                    parent_of[child] = int(s.get("id") or 0)

    def modules_of(section: dict[str, Any], seen: set[int]) -> list[dict[str, Any]]:
        out = []
        for m in section.get("modules") or []:
            if m.get("modname") == "subsection":
                try:
                    child = int(json.loads(m.get("customdata") or "{}").get("sectionid") or 0)
                except (ValueError, AttributeError):
                    child = 0
                if child in by_id and child not in seen:
                    seen.add(child)
                    sub = by_id[child]
                    out.append({"modname": "_subsection"})
                    out.append({"modname": "label", "description": f"<p>{html_lib.escape(_label(sub.get('name')))}</p>"})
                    out.append({"modname": "label", "description": sub.get("summary") or ""})
                    out.extend(modules_of(sub, seen))
                continue
            out.append(m)
        return out

    result = []
    for section in sections:
        sid = int(section.get("id") or 0)
        if sid in parent_of or section.get("component") == "mod_subsection":
            continue
        name = _label(section.get("name")) or f"Sektion {section.get('section')}"
        session = mi._new_session(name)
        session["moodle_section_id"] = sid
        session["moodle_section"] = int(section.get("section") or 0)
        session["hidden"] = not bool(section.get("visible", 1))
        mode: Optional[str] = None
        hints: dict[str, str] = {}
        downloads: dict[str, dict[str, Any]] = {}

        def read_html(html: str) -> None:
            nonlocal mode
            for line in mi.html_to_lines(html):
                mode = mi._read_line(session, line, mode)

        read_html(str(section.get("summary") or ""))
        for module in modules_of(section, {sid}):
            modname = module.get("modname")
            title = _label(module.get("name"))
            if modname == "_subsection":
                mode = None  # a subsection starts its own reading list
                continue
            if modname == "label":
                read_html(_module_text(module))
                continue
            if modname in {"resource", "folder"}:
                files = [f for f in _section_files(module, base)]
                if modname == "resource":
                    files = files[:1]  # a file activity shows its main file
                for f in files:
                    label = title if modname == "resource" else f"{title}: {f['filename']}"
                    if f["ext"] in mi.READABLE_EXTENSIONS:
                        shown = str(module.get("url") or "") if modname == "resource" else _display_url(f["url"])
                        session["files"].append({"label": label, "url": shown, "ext": f["ext"]})
                        downloads[shown] = {"url": f["url"], "filename": f["filename"], "size": f["size"]}
                        if mode:
                            hints[shown] = mode
                    else:
                        session["skipped"].append({"label": label, "why": (f["ext"] or "fil").upper()})
                if modname == "folder" and not files:
                    session["skipped"].append({"label": title, "why": "tom mappe"})
                continue
            if modname == "url":
                target = next((str(c.get("fileurl") or "") for c in module.get("contents") or [] if c.get("type") == "url"), "")
                if target and (mode or mi._looks_like_reference(title)):
                    session["references"].append({
                        "label": title[: mi.MAX_LABEL_CHARS],
                        "role": mode or mi.ROLE_PENSUM,
                        "url": target,
                        "kind": mi.link_kind(target),
                    })
                elif title:
                    session["skipped"].append({"label": title, "why": "link"})
                continue
            # Forums, assignments, quizzes, pages: named in the description,
            # so the kursusgang shows what happens in it.
            if title and modname not in {"qbank"}:
                session["lines"].append(title)

        # Files linked inside the section's text, e.g. a PDF in the reading list.
        for ref in list(session["references"]):
            url = str(ref.get("url") or "")
            ext = mi._file_extension("", urlparse(url).path)
            if url and _is_own_file(url, base) and ext in mi.READABLE_EXTENSIONS:
                session["references"].remove(ref)
                shown = _display_url(url)
                fname = Path(urlparse(url).path).name
                session["files"].append({"label": ref["label"], "url": shown, "ext": ext})
                downloads[shown] = {"url": url, "filename": html_lib.unescape(fname), "size": 0}
                hints[shown] = ref["role"]

        items = mi._merge(session)
        for item in items:
            # A file that is one reference in the reading list -- the PDF of
            # 'Cotter, K. (2019). Playing ...' -- is shown as that reference:
            # one line for the text, not a filename and a link below it.
            covers = item.get("covers") or []
            if item["kind"] == mi.KIND_MOODLE_FILE and len(covers) == 1:
                item["label"] = covers[0][: mi.MAX_LABEL_CHARS]
            if item["kind"] == mi.KIND_MOODLE_FILE and item["role"] == mi.ROLE_OTHER and hints.get(item["url"]):
                item["role"] = hints[item["url"]]
            item["download"] = downloads.get(item.get("url") or "")
        # The course's general section is a kursusgang only if it holds texts.
        if session["moodle_section"] == 0 and not items:
            continue
        fitted = mi.fit_session({**session, "description": mi._description(session), "items": items})
        # fit_item keeps only the plan's own fields; the download goes along.
        for fitted_item, item in zip(fitted["items"], [i for i in items if mi.fit_item(i)]):
            fitted_item["download"] = item.get("download")
        fitted.update({
            "moodle_section_id": sid,
            "hidden": session["hidden"],
        })
        result.append(fitted)
    return result[: mi.MAX_SESSIONS]


def files_to_fetch(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for s in sessions:
        for item in s.get("items") or []:
            if item.get("download"):
                out.append({"session": s["name"], "item_url": item["url"], "label": item["label"], **item["download"]})
    return out


# ---- fetching a file --------------------------------------------------------

def safe_filename(name: str, ext: Optional[str]) -> str:
    stem = re.sub(r"[^\w.\- ]+", "_", Path(str(name or "fil")).stem, flags=re.UNICODE).strip(" ._") or "fil"
    suffix = (ext or Path(str(name or "")).suffix.lstrip(".") or "pdf").lower()
    return f"{stem[:120]}.{suffix}"


def download_file(base: str, token: str, url: str, target: Path, transport: Optional[httpx.BaseTransport] = None) -> None:
    """Fetch one of the course's files with the teacher's key. Only from the
    teacher's own Moodle, and only up to MAX_FILE_BYTES."""
    if not _is_own_file(url, base):
        raise MoodleError("Filen ligger ikke i Moodle.", 400)
    url = url.replace("/pluginfile.php/", "/webservice/pluginfile.php/").replace(
        "/webservice/webservice/", "/webservice/"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with httpx.Client(timeout=TIMEOUT, transport=transport, follow_redirects=False) as client:
            # The key goes in the body, not the address: addresses end up in logs.
            with client.stream("POST", url, data={"token": token}) as resp:
                if resp.status_code != 200:
                    raise MoodleError(f"Moodle svarede med fejl {resp.status_code} for filen.")
                ctype = resp.headers.get("content-type", "")
                if ctype.startswith("application/json"):
                    resp.read()
                    try:
                        raise _ws_error(resp.json())
                    except ValueError:
                        raise MoodleError("Moodle sendte ikke filen.")
                size = 0
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_FILE_BYTES:
                            raise MoodleError("Filen er for stor til RUCAI (over 150 MB).", 413)
                        fh.write(chunk)
        tmp.replace(target)
    except httpx.HTTPError as exc:
        raise MoodleError("Filen kunne ikke hentes fra Moodle.") from exc
    finally:
        tmp.unlink(missing_ok=True)
