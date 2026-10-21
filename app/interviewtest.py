"""rucai.dk/interviewtest: a proof of concept for interviews in RUCAI.

A recording is transcribed on our own server (syv.ai's hviske-v5.3, for
non-commercial use only), its speakers told apart, corrected by hand, and indexed beside texts that
students and teachers upload themselves. Each text says in its own words how
it is to be used on the recording, and the analysis follows that. One
recording and one text are examples that cannot be deleted: a samråd and
Gabrielsen, Jønch-Clausen & Pontoppidan (2011) on how a minister shifts the
premise of a question.

Kept apart from the rest of RUCAI: its own login page and its own courses,
and the transcription runs in a separate Python environment as a subprocess,
so a fault here cannot take the teacher or student pages down. Everything
runs locally; the model is always the server's own, never a hosted one.

Every RUCAI user can log in with their own username and password, beside the
test's original shared login. Each has a room of their own: recordings,
transcripts and texts are theirs alone, since interviews hold personal data.
Each also gets a copy of the examples, so correcting names and speakers in
the samråd changes it for nobody else.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import logging
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from . import splice_check
from . import usage as usage_meter
from .auth import (
    clear_login_failures_for,
    is_login_rate_limited,
    login_keys,
    record_login_failures,
    verify_credentials,
    verify_password,
)
from .config import load_settings
from .db import (
    clear_chunks,
    copy_document_to_course,
    create_or_activate_course,
    delete_document,
    get_connection,
    get_or_create_document,
    insert_chunk,
    list_documents_for_course,
    set_document_reference,
    summarise_usage,
    update_document_display_name,
)
from .embeddings import embed_text
from .ingest import ingest_document
from .llm import LlmConfig, chat_with_config, default_llm_config
from .prompts import recent_turns
from .search import search_chunks, spread_document_chunks

router = APIRouter()
logger = logging.getLogger("rucai.interviewtest")

COOKIE = "rucai_itest"
OWNER = "interviewtest"
COURSE_TITLE = "Interviewtest (proof of concept)"
SESSION_HOURS = 12
MAX_AUDIO_BYTES = 500 * 1024 * 1024
# Said on the page and in the refusal. The file itself decides, though:
# anything ffmpeg can read sound from is taken, whatever its name ends in.
FORMATS_TEXT = (
    "mp3, mp2, m4a, aac, wav, flac, ogg, opus, wma og aiff – "
    "og video med lyd, fx mp4, mov, mkv og webm"
)
# The bundled theory text, ingested into the course on first use.
THEORY_FILE = "Gabrielsen_Jonch-Clausen_Pontoppidan_2011_Forskydninger.pdf"
THEORY_REF = {
    "title": "Forskydninger: Mellem svar og ikke-svar. En retorisk analyse af Lars Løkke Rasmussens svar på tirsdagspressemøderne",
    "authors": "Gabrielsen, J., Jønch-Clausen, H. & Pontoppidan, C.",
    "year": "2011",
    "display": "Gabrielsen, Jønch-Clausen & Pontoppidan (2011): Forskydninger",
}

# How the example text is used, until someone writes otherwise; and the
# pattern for the ones people upload themselves.
EXAMPLE_USAGE = (
    "Teksten beskriver tre måder at forskyde et spørgsmål på – at svare uden at svare på det, "
    "der blev spurgt om: tidsforskydning, aktørforskydning og niveauforskydning. Find steder, hvor den, "
    "der svarer, forskyder et spørgsmål. Et sted tæller kun, hvis en anden taler faktisk stiller et "
    "spørgsmål i optagelsen. Citér både spørgsmålet og svaret ordret, og foreslå ét opfølgende spørgsmål, "
    "en journalist kunne stille for at få et egentligt svar. Skriv også, hvor der faktisk svares direkte."
)
TEXT_SUFFIXES = {".pdf", ".docx"}
MAX_TEXT_BYTES = 60 * 1024 * 1024
# Texts of one's own per user in this test version; the example does not count.
MAX_OWN_TEXTS = 4
TOO_MANY_TEXTS = (
    f"I testversionen kan du lægge op til {MAX_OWN_TEXTS} tekster op (eksemplet tæller ikke med). "
    "Slet en tekst for at lægge en ny op."
)


def splices_enabled() -> bool:
    """The search for possible cuts is a prototype: on only where this is set,
    so syncing the code to rucai.dk does not switch it on there."""
    return os.getenv("INTERVIEWTEST_SPLICES", "").strip().lower() in ("1", "on", "true", "yes")


# token -> (expires, user). The user is OWNER for the shared login, or the
# RUCAI username.
_sessions: Dict[str, tuple] = {}
_lock = threading.Lock()


# ---- storage ---------------------------------------------------------------

def _root() -> Path:
    root = Path(load_settings().data_root) / "interviewtest"
    for sub in ("audio", "transcripts", "theory", "texts"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _meta_path() -> Path:
    return _root() / "recordings.json"


def _load_meta() -> Dict[str, Any]:
    path = _meta_path()
    if not path.exists():
        return {"recordings": {}, "course_id": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_meta(meta: Dict[str, Any]) -> None:
    path = _meta_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _update_recording(rec_id: str, **changes: Any) -> None:
    with _lock:
        meta = _load_meta()
        rec = meta["recordings"].get(rec_id)
        if rec is not None:
            rec.update(changes)
            _save_meta(meta)


# ---- login --------------------------------------------------------------------

def _cookie_secure(request: Request) -> bool:
    forced = os.getenv("COOKIE_SECURE", "").strip().lower()
    if forced in {"1", "true", "on"}:
        return True
    if forced in {"0", "false", "off"}:
        return False
    return request.url.scheme == "https"


def require_itest(request: Request) -> str:
    """The user the session belongs to."""
    token = request.cookies.get(COOKIE) or ""
    with _lock:
        session = _sessions.get(token)
    if not token or not session or session[0] < datetime.now(timezone.utc):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Log ind for at bruge interviewtesten.")
    return session[1]


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=200)


def _login_config() -> tuple[str, str]:
    """Username and password hash: from the environment, or from
    data/interviewtest/login.json -- a file, because a hash full of "$" is
    easily mangled on its way through an environment file."""
    user = os.getenv("INTERVIEWTEST_USERNAME", "").strip()
    stored = os.getenv("INTERVIEWTEST_PASSWORD_HASH", "").strip()
    if not stored:
        path = _root() / "login.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            user = user or str(data.get("username") or "")
            stored = str(data.get("password_hash") or "")
    return (user or OWNER), stored


def _who(username: str, password: str) -> Optional[str]:
    """The shared login, or any RUCAI user with their own password."""
    expected_user, stored_hash = _login_config()
    if stored_hash and hmac.compare_digest(username.lower(), expected_user.lower()) and verify_password(password, stored_hash):
        return OWNER
    if verify_credentials(username, password, load_settings()):
        return username
    return None


@router.post("/interviewtest/api/login")
def itest_login(req: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
    username = req.username.strip()
    client = getattr(getattr(request, "client", None), "host", "") or ""
    keys = login_keys("itest", username.lower(), client)
    if any(is_login_rate_limited(k) for k in keys):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="For mange forsøg. Vent lidt, og prøv igen.")
    user = _who(username, req.password)
    if not user:
        record_login_failures(keys)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Forkert brugernavn eller adgangskode.")
    clear_login_failures_for(keys)
    token = secrets.token_urlsafe(32)
    with _lock:
        _sessions[token] = (datetime.now(timezone.utc) + timedelta(hours=SESSION_HOURS), user)
    response.set_cookie(
        COOKIE, token, httponly=True, samesite="lax", secure=_cookie_secure(request),
        max_age=SESSION_HOURS * 3600, path="/interviewtest",
    )
    return {"ok": True}


@router.post("/interviewtest/api/logout")
def itest_logout(request: Request, response: Response, user: str = Depends(require_itest)) -> Dict[str, Any]:
    with _lock:
        _sessions.pop(request.cookies.get(COOKIE) or "", None)
    response.delete_cookie(COOKIE, path="/interviewtest")
    return {"ok": True}


@router.get("/interviewtest", response_class=HTMLResponse)
def itest_page() -> str:
    return (Path(__file__).resolve().parent / "web" / "interviewtest.html").read_text(encoding="utf-8")


# ---- the course and its theory text --------------------------------------------

def _course_id(user: str) -> int:
    """The user's own course, made on first use, with the theory text in it.
    The shared login keeps the course the test began with. Every course is
    owned by OWNER, so none of them turns up among a teacher's courses."""
    settings = load_settings()
    with _lock:
        meta = _load_meta()
        course_id = meta.get("course_id") if user == OWNER else (meta.get("courses") or {}).get(user)
        if not course_id:
            with get_connection(settings) as conn:
                course = create_or_activate_course(
                    conn, OWNER, COURSE_TITLE if user == OWNER else f"{COURSE_TITLE} – {user}",
                    "Proof of concept: transskriberede interviews analyseret med en teoritekst.",
                )
                conn.commit()
            course_id = int(course["id"])
            if user == OWNER:
                meta["course_id"] = course_id
            else:
                meta.setdefault("courses", {})[user] = course_id
            _save_meta(meta)
    # The examples are a help, not the room itself: a fault setting them up
    # is logged, and the room opens without them.
    try:
        _ensure_theory(int(course_id))
    except Exception:
        logger.exception("Interviewtest: could not put the theory text in course %s", course_id)
    try:
        _ensure_examples(user)
    except Exception:
        logger.exception("Interviewtest: could not copy the examples for %s", user)
    return int(course_id)


def _all_course_ids() -> List[int]:
    meta = _load_meta()
    return [int(c) for c in [meta.get("course_id"), *(meta.get("courses") or {}).values()] if c]


_theory_started: set = set()


def _theory_link(src: Path, course_id: int) -> Path:
    """The room's own path to the theory text, without a second copy of the
    file: a hard link beside it, or a copy where the disk cannot link."""
    target = src.with_name(f"course-{course_id}-{src.name}")
    if not target.exists():
        try:
            os.link(src, target)
        except OSError:
            shutil.copy2(src, target)
    return target


def _ensure_theory(course_id: int) -> None:
    src = _root() / "theory" / THEORY_FILE
    if course_id in _theory_started or not src.exists():
        return
    settings = load_settings()
    with get_connection(settings) as conn:
        docs = list_documents_for_course(conn, course_id)
        if any(str(d.get("filename")) == THEORY_FILE for d in docs):
            _theory_started.add(course_id)
            return
        # Read in once: another room's copy is copied, passages and all.
        for other in _all_course_ids():
            if other == course_id:
                continue
            found = next(
                (d for d in list_documents_for_course(conn, other)
                 if str(d.get("filename")) == THEORY_FILE and int(d.get("chunk_count") or 0) > 0),
                None,
            )
            if found:
                # A path of its own: a document's path is unique, and the
                # first new room failed when the copy kept the original's.
                copy_document_to_course(conn, int(found["id"]), course_id, str(_theory_link(src, course_id)))
                conn.commit()
                _theory_started.add(course_id)
                return
    _theory_started.add(course_id)

    def run() -> None:
        doc_id, _ = ingest_document(src, settings, course_id)
        with get_connection(settings) as conn:
            update_document_display_name(conn, course_id, doc_id, THEORY_REF["display"])
            set_document_reference(conn, [doc_id], THEORY_REF["title"], THEORY_REF["authors"], THEORY_REF["year"], "teacher")
            conn.commit()

    threading.Thread(target=run, daemon=True).start()


def _documents(course_id: int) -> List[Dict[str, Any]]:
    with get_connection(load_settings()) as conn:
        return list_documents_for_course(conn, course_id)


def _is_example_text(doc: Dict[str, Any]) -> bool:
    return str(doc.get("filename")) == THEORY_FILE


def _owner(item: Dict[str, Any]) -> str:
    # Everything from before there were several users is the shared login's.
    return str(item.get("owner") or OWNER)


def _texts(course_id: int) -> List[Dict[str, Any]]:
    """The texts in the course, with how each is to be used, example first.
    A text still being read in is left out until it is done."""
    meta = _load_meta()
    usages = meta.get("texts") or {}
    pending = {u.get("path") for u in (meta.get("text_uploads") or {}).values()}
    out = []
    for d in _documents(course_id):
        if d.get("kind") == "empiri" or d.get("path") in pending:
            continue
        example = _is_example_text(d)
        usage = (usages.get(str(d["id"])) or {}).get("usage")
        out.append({
            "id": int(d["id"]),
            "name": d.get("display_name") or d.get("filename"),
            "chunks": int(d.get("chunk_count") or 0),
            "usage": usage if usage is not None else (EXAMPLE_USAGE if example else ""),
            "example": example,
        })
    return sorted(out, key=lambda t: (not t["example"], t["name"].lower()))


# ---- recordings ----------------------------------------------------------------

def _fmt(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


@router.get("/interviewtest/api/state")
def itest_state(user: str = Depends(require_itest)) -> Dict[str, Any]:
    course_id = _course_id(user)
    meta = _load_meta()
    texts = _texts(course_id)
    uploads = sorted(
        (u for u in (meta.get("text_uploads") or {}).values() if _owner(u) == user),
        key=lambda u: u.get("created_at", ""),
    )
    # Examples first, then the newest.
    mine = [r for r in meta["recordings"].values() if _owner(r) == user]
    recordings = sorted(mine, key=lambda r: r.get("created_at", ""), reverse=True)
    recordings.sort(key=lambda r: not r.get("example"))
    return {
        "user": "" if user == OWNER else user,
        "recordings": recordings,
        "texts": texts,
        "max_texts": MAX_OWN_TEXTS,
        "splices": splices_enabled(),
        "text_uploads": [{k: u.get(k) for k in ("id", "filename", "status", "message")} for u in uploads],
    }


def audio_duration(path: Path) -> Optional[float]:
    """Seconds of sound in the file, or None when ffmpeg finds no sound in it."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        info = json.loads(out.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not info.get("streams"):
        return None
    try:
        return float((info.get("format") or {}).get("duration") or 0.0)
    except ValueError:
        return 0.0


# What Chrome and Safari both play as it is. Anything else becomes one mp3
# that replaces the original, so a recording is always a single file.
PLAYABLE = {
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "audio/mp4",
    ".aac": "audio/aac", ".wav": "audio/wav", ".flac": "audio/flac",
}


def _playback_path(rec: Dict[str, Any]) -> Path:
    """The copy the first version kept beside every original."""
    return _root() / "audio" / f"{rec['id']}.play.mp3"


def make_playable(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a format the browser cannot play -- an mp2 from Folketinget
    transcribed fine, but its ▶ buttons did nothing -- to mp3 in its place."""
    original = _root() / "audio" / rec["audio"]
    # A copy of an example plays the example's own file; it is not its to replace.
    if original.suffix.lower() in PLAYABLE or rec.get("example_of"):
        return rec
    out = original.with_suffix(".mp3")
    tmp = original.with_suffix(".tmp.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(original),
         "-vn", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k", str(tmp)],
        check=True, timeout=1800,
    )
    tmp.replace(out)
    _update_recording(rec["id"], audio=out.name)
    original.unlink(missing_ok=True)
    _playback_path(rec).unlink(missing_ok=True)
    return {**rec, "audio": out.name}


def _run_transcription(rec_id: str, audio_path: Path, speakers: int, rediarize: bool = False) -> None:
    out = _root() / "transcripts" / f"{rec_id}.json"
    python = os.getenv("INTERVIEWTEST_ASR_PYTHON", str(Path.home() / "rucai-asr" / ".venv" / "bin" / "python"))
    script = Path(__file__).resolve().parent.parent / "tools" / "asr" / "transcribe.py"
    cmd = [python, str(script), "--audio", str(audio_path), "--out", str(out)]
    if speakers:
        cmd += ["--speakers", str(speakers)]
    if rediarize:
        cmd += ["--rediarize"]
    _update_recording(rec_id, status="running", progress=1, message="Skelner talerne" if rediarize else "Starter")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout or []:
            if line.startswith("PROGRESS "):
                parts = line.strip().split(" ", 2)
                _update_recording(rec_id, progress=int(parts[1]), message=parts[2] if len(parts) > 2 else "")
        err = (proc.stderr.read() if proc.stderr else "")[-1500:]
        proc.wait()
        if proc.returncode != 0 or not out.exists():
            _update_recording(rec_id, status="failed", message="Transskriberingen fejlede.", error=err)
            return
        data = json.loads(out.read_text(encoding="utf-8"))
        if not rediarize and splices_enabled():
            # Now, while the file is still the one uploaded: a .mov is about
            # to become an mp3, and its metadata and finer traces with it.
            _update_recording(rec_id, message="Lytter efter mulige klip")
            try:
                run_splice_check(rec_id, audio_path, original=True)
            except Exception:
                logger.warning("The search for possible cuts failed", exc_info=True)
        if not rediarize:
            _update_recording(rec_id, message="Gør lyden klar til afspilning")
            with _convert_lock:
                try:
                    make_playable(_load_meta()["recordings"][rec_id])
                except Exception:
                    pass  # playing is a convenience; the transcript stands
        _update_recording(
            rec_id, status="done", progress=100, message="Færdig",
            duration=data.get("duration_seconds"), timing=data.get("timing"),
            speaker_count=len(data.get("speakers") or {}),
        )
    except Exception as exc:  # the job reports, never raises into nowhere
        _update_recording(rec_id, status="failed", message=f"Transskriberingen fejlede: {exc}")


def _splices_path(rec_id: str) -> Path:
    return _root() / "splices" / f"{rec_id}.json"


def run_splice_check(rec_id: str, path: Path, original: bool) -> Dict[str, Any]:
    result = {
        "file": splice_check.probe_file(path),
        "sound": splice_check.analyse(path),
        "original": original,
        "analysed_suffix": path.suffix.lower(),
        "at": datetime.now(timezone.utc).isoformat(),
    }
    out = _splices_path(rec_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


@router.post("/interviewtest/api/recordings")
def itest_upload(
    file: UploadFile = File(...),
    speakers: int = Form(default=0),
    user: str = Depends(require_itest),
) -> Dict[str, Any]:
    _course_id(user)
    suffix = re.sub(r"[^a-z0-9.]", "", Path(file.filename or "").suffix.lower())[:6] or ".bin"
    rec_id = uuid.uuid4().hex[:12]
    path = _root() / "audio" / f"{rec_id}{suffix}"
    size = 0
    with path.open("wb") as f:
        while True:
            block = file.file.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_AUDIO_BYTES:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Lydfilen er for stor (højst 500 MB).")
            f.write(block)
    duration = audio_duration(path)
    if duration is None:
        path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Filen »{Path(file.filename or '').name}« indeholder ikke lyd, som RUCAI kan læse. Brug fx {FORMATS_TEXT}.",
        )
    with _lock:
        meta = _load_meta()
        meta["recordings"][rec_id] = {
            "id": rec_id,
            "owner": user,
            "filename": Path(file.filename or "lyd").name,
            "audio": path.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "queued",
            "progress": 0,
            "message": "I kø",
            "speakers_hint": int(speakers or 0),
            "duration": duration,
            "document_id": None,
        }
        _save_meta(meta)
    threading.Thread(target=_run_transcription, args=(rec_id, path, int(speakers or 0)), daemon=True).start()
    return {"id": rec_id}


_convert_lock = threading.Lock()


def _recording(rec_id: str, user: str) -> Dict[str, Any]:
    """The user's own recording; someone else's is as good as not there."""
    rec = _load_meta()["recordings"].get(rec_id)
    if not rec or _owner(rec) != user:
        raise HTTPException(status_code=404, detail="Optagelsen findes ikke.")
    return rec


def _ensure_examples(user: str) -> None:
    """Each user's own copy of every example, made the first time they come:
    the transcript as the example was set up, the sound shared."""
    if user == OWNER:
        return
    with _lock:
        meta = _load_meta()
        recs = meta["recordings"]
        changed = False
        for master in [r for r in recs.values() if r.get("example") and not r.get("example_of")]:
            if any(r.get("example_of") == master["id"] and r.get("owner") == user for r in recs.values()):
                continue
            src = _original_path(master["id"])
            if not src.exists():
                src = _root() / "transcripts" / f"{master['id']}.json"
            if not src.exists():
                continue
            new_id = uuid.uuid4().hex[:12]
            text = src.read_text(encoding="utf-8")
            (_root() / "transcripts" / f"{new_id}.json").write_text(text, encoding="utf-8")
            _original_path(new_id).write_text(text, encoding="utf-8")
            copy = {k: v for k, v in master.items() if k not in ("document_id", "indexed_at")}
            copy.update(id=new_id, owner=user, example_of=master["id"], document_id=None)
            recs[new_id] = copy
            changed = True
        if changed:
            _save_meta(meta)


def _transcript(rec_id: str) -> Dict[str, Any]:
    path = _root() / "transcripts" / f"{rec_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Transskriptionen er ikke klar endnu.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/interviewtest/api/recordings/{rec_id}")
def itest_recording(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    rec = _recording(rec_id, user)
    data = _transcript(rec_id) if rec.get("status") == "done" else None
    return {"recording": rec, "transcript": data}


@router.get("/interviewtest/api/recordings/{rec_id}/audio")
def itest_audio(rec_id: str, user: str = Depends(require_itest)) -> FileResponse:
    rec = _recording(rec_id, user)
    # Never swap the file while the transcription is reading it.
    if rec.get("status") not in ("queued", "running"):
        with _convert_lock:
            try:
                rec = make_playable(_recording(rec_id, user))
            except Exception:
                pass  # the original is still worth offering
    path = _root() / "audio" / rec["audio"]
    return FileResponse(path, media_type=PLAYABLE.get(path.suffix.lower()))


class Turn(BaseModel):
    start: float
    end: float
    speaker: str = Field(max_length=60)
    text: str = Field(max_length=20000)


class TranscriptEdit(BaseModel):
    speakers: Dict[str, str] = Field(default_factory=dict)
    turns: List[Turn] = Field(default_factory=list, max_length=5000)
    answerer: Optional[str] = Field(default=None, max_length=60)


def _original_path(rec_id: str) -> Path:
    return _root() / "transcripts" / f"{rec_id}.original.json"


def _keep_original(rec: Dict[str, Any]) -> None:
    """The example as it was first set up, so it can always be had back."""
    if rec.get("example") and not _original_path(rec["id"]).exists():
        src = _root() / "transcripts" / f"{rec['id']}.json"
        if src.exists():
            _original_path(rec["id"]).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


@router.put("/interviewtest/api/recordings/{rec_id}/transcript")
def itest_save(rec_id: str, req: TranscriptEdit, user: str = Depends(require_itest)) -> Dict[str, Any]:
    rec = _recording(rec_id, user)
    data = _transcript(rec_id)
    _keep_original(rec)
    turns = [t.model_dump() for t in req.turns]
    # A speaker whose every line has gone to someone else is gone too.
    used = {t["speaker"] for t in turns}
    data["speakers"] = {k: (v.strip() or k)[:60] for k, v in req.speakers.items() if k in used}
    data["turns"] = turns
    data["answerer"] = req.answerer if req.answerer in data["speakers"] else None
    data["edited_at"] = datetime.now(timezone.utc).isoformat()
    (_root() / "transcripts" / f"{rec_id}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True, "speakers": data["speakers"], "answerer": data["answerer"]}


@router.post("/interviewtest/api/recordings/{rec_id}/reset")
def itest_reset(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """The example back as it was set up: names, speakers and text."""
    rec = _recording(rec_id, user)
    original = _original_path(rec_id)
    if not rec.get("example") or not original.exists():
        raise HTTPException(status_code=404, detail="Der er ikke noget at nulstille til.")
    (_root() / "transcripts" / f"{rec_id}.json").write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
    _index(rec_id, user)
    return {"ok": True}


class SpeakersRequest(BaseModel):
    speakers: int = Field(default=0, ge=0, le=20)


@router.post("/interviewtest/api/recordings/{rec_id}/speakers")
def itest_rediarize(rec_id: str, req: SpeakersRequest, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """Tell the speakers apart again with another number, keeping the
    transcription. Names, speaker changes and text edits start over."""
    rec = _recording(rec_id, user)
    if rec.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Vent, til den forrige kørsel er færdig.")
    _transcript(rec_id)
    _keep_original(rec)
    # The indexed text carries the old names; it is redone after the rerun.
    if rec.get("document_id"):
        with get_connection(load_settings()) as conn:
            delete_document(conn, int(rec["document_id"]))
            conn.commit()
    _update_recording(rec_id, status="queued", progress=0, message="I kø", speakers_hint=req.speakers, document_id=None)
    threading.Thread(
        target=_run_transcription, args=(rec_id, _root() / "audio" / rec["audio"], req.speakers, True), daemon=True
    ).start()
    return {"ok": True}


@router.get("/interviewtest/api/formats")
def itest_formats() -> Dict[str, Any]:
    return {"formats": FORMATS_TEXT, "max_mb": MAX_AUDIO_BYTES // (1024 * 1024)}


@router.get("/interviewtest/api/recordings/{rec_id}/splices")
def itest_splices(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """Possible cuts found earlier, if the search has run."""
    if not splices_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    _recording(rec_id, user)
    path = _splices_path(rec_id)
    if not path.exists():
        return {"status": "none"}
    return {"status": "done", **json.loads(path.read_text(encoding="utf-8"))}


@router.post("/interviewtest/api/recordings/{rec_id}/splices")
def itest_splices_run(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """Search now, on the file as it is: for a recording from before the
    search existed. A file that has been converted since upload has lost
    its metadata, and the page says so."""
    if not splices_enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    rec = _recording(rec_id, user)
    if rec.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Vent, til transskriberingen er færdig.")
    with _convert_lock:  # never while the file is being swapped for an mp3
        rec = _recording(rec_id, user)
        path = _root() / "audio" / rec["audio"]
        original = Path(rec.get("filename") or "").suffix.lower() == path.suffix.lower()
        result = run_splice_check(rec_id, path, original=original)
    return {"status": "done", **result}


@router.delete("/interviewtest/api/recordings/{rec_id}")
def itest_delete(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """The recording, its transcript and its indexed text, all of it."""
    rec = _recording(rec_id, user)
    if rec.get("example"):
        raise HTTPException(status_code=403, detail="Eksemplet kan ikke slettes, så alle altid har noget at prøve med.")
    if rec.get("status") in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Vent, til transskriberingen er færdig.")
    if rec.get("document_id"):
        with get_connection(load_settings()) as conn:
            delete_document(conn, int(rec["document_id"]))
            conn.commit()
    (_root() / "audio" / rec["audio"]).unlink(missing_ok=True)
    _playback_path(rec).unlink(missing_ok=True)
    (_root() / "transcripts" / f"{rec_id}.json").unlink(missing_ok=True)
    _splices_path(rec_id).unlink(missing_ok=True)
    with _lock:
        meta = _load_meta()
        meta["recordings"].pop(rec_id, None)
        _save_meta(meta)
    return {"ok": True}


def _passages(data: Dict[str, Any], limit: int = 1400) -> List[Dict[str, Any]]:
    """Turns grouped into passages for search, never cutting inside a turn
    unless one turn alone is longer than a passage."""
    names = data.get("speakers") or {}
    out: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for t in data.get("turns") or []:
        line = f"[{_fmt(t['start'])}] {names.get(t['speaker'], t['speaker'])}: {t['text'].strip()}"
        if cur and len(cur["text"]) + len(line) + 1 <= limit:
            cur["text"] += "\n" + line
            cur["end"] = t["end"]
        else:
            cur = {"start": t["start"], "end": t["end"], "text": line}
            out.append(cur)
    return out


@router.post("/interviewtest/api/recordings/{rec_id}/index")
def itest_index(rec_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    return _index(rec_id, user)


def _index(rec_id: str, user: str) -> Dict[str, Any]:
    """The corrected transcript as a text in the user's course, type
    'empiri': passages of whole turns, each with its timestamp, embedded
    locally."""
    rec = _recording(rec_id, user)
    data = _transcript(rec_id)
    settings = load_settings()
    course_id = _course_id(user)
    passages = _passages(data)
    with get_connection(settings) as conn:
        if rec.get("document_id"):
            delete_document(conn, int(rec["document_id"]))
        doc_id = get_or_create_document(
            conn, course_id=course_id, path=str(_root() / "transcripts" / f"{rec_id}.json"),
            filename=rec["filename"], source="interviewtest", kind="empiri",
        )
        clear_chunks(conn, doc_id)
        for i, p in enumerate(passages):
            insert_chunk(
                conn, document_id=doc_id, chunk_index=i,
                # Seconds, not pages: a transcript is cited by time.
                page_start=int(p["start"]), page_end=int(p["end"]),
                section_title=None, chunk_role="content", content=p["text"],
                embedding=embed_text(p["text"], settings),
            )
        update_document_display_name(conn, course_id, doc_id, f"Interview: {rec['filename']}")
        conn.commit()
    _update_recording(rec_id, document_id=doc_id, indexed_at=datetime.now(timezone.utc).isoformat())
    return {"document_id": doc_id, "passages": len(passages)}


# ---- analysis and chat ------------------------------------------------------------

def _local() -> LlmConfig:
    # Interviews hold personal data: the server's own model, unless
    # LLM_PROVIDER_INTERVIEWTEST is set to "sdu" -- a decision of its own,
    # never inherited from the rest of RUCAI.
    return default_llm_config(load_settings(), "interviewtest")


def _transcript_text(data: Dict[str, Any], max_chars: int = 60000) -> tuple[str, bool]:
    names = data.get("speakers") or {}
    lines = [f"[{_fmt(t['start'])}] {names.get(t['speaker'], t['speaker'])}: {t['text'].strip()}" for t in data.get("turns") or []]
    text = "\n".join(lines)
    return (text[:max_chars], True) if len(text) > max_chars else (text, False)


# Hesitations the transcript keeps word for word and a quote may leave out.
FILLERS = re.compile(r"\b(?:øh+m?|æh+m?|eh+m?|hm+|mm+)\b")


def _norm(s: str) -> str:
    s = FILLERS.sub(" ", s.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\wæøå]+", " ", s)).strip()


# Where a quote leaves words out: "…", "...", "[…]" or "(...)".
ELLIPSIS = re.compile(r"[\[(]?(?:…|\.{3})[\])]?")


def quote_found(quote: str, body: str) -> bool:
    """Word for word in the normalised body -- a quote that marks what it
    leaves out with an ellipsis counts when each part is there, in order."""
    at = 0
    for part in (_norm(p) for p in ELLIPSIS.split(quote)):
        if not part:
            continue
        i = body.find(part, at)
        if i < 0:
            return False
        at = i + len(part)
    return True


def check_quotes(answer: str, transcript: str) -> List[str]:
    """Quotes in »...« that are not word for word in the transcript."""
    body = _norm(transcript)
    missing = []
    for q in re.findall(r"»([^«]{8,400})«", answer):
        if _norm(q) and not quote_found(q, body):
            missing.append(q)
    return missing


class AnalyseRequest(BaseModel):
    recording_id: str = Field(max_length=40)
    # All of one's own texts and the example.
    text_ids: List[int] = Field(default_factory=list, max_length=MAX_OWN_TEXTS + 1)
    task: str = Field(default="", max_length=2000)


ANALYSIS_TASK = """Du hjælper studerende og undervisere med at bruge en eller flere tekster på en transskriberet optagelse.

Under TEKSTER står for hver tekst, hvordan den skal bruges på optagelsen. Beskrivelserne er skrevet af dem, der har lagt teksterne op – følg dem.{task}{focus}

Gør sådan, medmindre beskrivelserne siger andet:
1. Forklar kort de begreber eller pointer fra teksterne, du bruger, med henvisning til tekst og side, fx [T1, s. 4].
2. Find de steder i optagelsen, hvor de kan ses. For hvert sted: tidskoden i formen [mm:ss], et ordret citat i »…« (højst to sætninger, kopieret præcis som i transskriptionen) og én sætning om, hvorfor stedet hører til.
3. Skriv til sidst kort, hvad i optagelsen teksterne ikke kan forklare, eller hvor et sted kan læses på flere måder.

Krav, som altid gælder: Brug kun teksterne og transskriptionen nedenfor. Det er bedre at skrive »Ingen eksempler i optagelsen« end at strække et eksempel: Modeller har en tendens til at få materiale til at passe ind i den teori, de får, og det skal du modstå. Citater skal være ordrette. Skriv på dansk med overskrifter."""


def _text_block(settings: Any, course_id: int, texts: List[Dict[str, Any]]) -> str:
    # About twelve passages in all, so five texts still leave room for the transcript.
    per_text = max(3, 12 // max(1, len(texts)))
    blocks = []
    for n, t in enumerate(texts, 1):
        chunks = spread_document_chunks(settings, course_id, [t["id"]], total=per_text)
        excerpt = "\n\n".join(f"[T{n}, s. {c.get('page_start')}] {str(c.get('content'))[:1500]}" for c in chunks)
        usage = t["usage"].strip() or "(ingen beskrivelse – brug teksten, som du finder rimeligt, og sig det)"
        blocks.append(f"[T{n}] {t['name']}\nSådan skal teksten bruges: {usage}\nUddrag:\n{excerpt}")
    return "\n\n---\n\n".join(blocks)


@router.post("/interviewtest/api/analyse")
def itest_analyse(req: AnalyseRequest, user: str = Depends(require_itest)) -> Dict[str, Any]:
    _recording(req.recording_id, user)
    data = _transcript(req.recording_id)
    settings = load_settings()
    course_id = _course_id(user)
    available = {t["id"]: t for t in _texts(course_id) if t["chunks"]}
    texts = [available[i] for i in req.text_ids if i in available]
    if not texts:
        raise HTTPException(status_code=422, detail="Vælg mindst én tekst, der er indlæst.")
    names = data.get("speakers") or {}
    focus = names.get(data.get("answerer") or "")
    transcript, cut = _transcript_text(data)
    system = ANALYSIS_TASK.format(
        task=f"\n\nOpgaven for denne gang: {req.task.strip()}" if req.task.strip() else "",
        focus=f"\n\nAnalysen skal især handle om {focus}." if focus else "",
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": (
            f"TEKSTER:\n{_text_block(settings, course_id, texts)}\n\n"
            f"TRANSSKRIPTION{' (forkortet)' if cut else ''}:\n{transcript}"
        )},
    ]
    usage_meter.current_user.set(f"itest:{user}")
    started = time.time()
    answer = chat_with_config(messages, settings, _local())
    return {
        "answer": answer,
        "unverified_quotes": check_quotes(answer, transcript),
        "seconds": round(time.time() - started, 1),
        "transcript_cut": cut,
    }


@router.get("/interviewtest/api/live")
def itest_live(user: str = Depends(require_itest)) -> Dict[str, Any]:
    """The answer as far as it has been written, for the page to show."""
    live = usage_meter.progress(f"itest:{user}")
    return {"active": live is not None, **(live or {})}


@router.get("/interviewtest/api/usage")
def itest_usage(user: str = Depends(require_itest)) -> Dict[str, Any]:
    """What the bar at the bottom shows: everything this user has had the
    language model do here -- analyses and chat -- since usage was first
    recorded, so the figure survives a restart. Transcription is not in it:
    it runs on its own model and counts no tokens."""
    key = f"itest:{user}"
    try:
        with get_connection(load_settings()) as conn:
            row = summarise_usage(conn, key)
        # Interviews only ever go to the local model, so all of it costs power.
        local = int(row.get("local_tokens") or 0)
        requests = int(row.get("requests") or 0)
    except Exception:
        logger.warning("Could not read the stored usage totals", exc_info=True)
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
    # What the answer may draw on: the open recording, the texts, or both.
    scope: str = Field(default="both", pattern="^(transcript|texts|both)$")
    recording_id: Optional[str] = Field(default=None, max_length=40)


# A transcript this long or shorter is read whole (about 25 minutes of talk);
# a longer one is searched.
FULL_TRANSCRIPT_CHARS = 24000

CHAT_SYSTEM = """Du er en sparringspartner for studerende og undervisere, der arbejder med transskriberede optagelser og tekster.
Svar kun ud fra kilderne nedenfor, og henvis til dem med [1], [2] osv.
Transskriptionen har en tidskode og et navn ud for hver replik. Nævn tidskoden i formen [mm:ss], når du bruger optagelsen, og sæt ordrette citater i »…«, kopieret præcis som i transskriptionen.
Hvis kilderne ikke rækker, så sig det. Hjælp dem med at tænke selv: stil gerne et opfølgende spørgsmål tilbage."""


def _transcript_sources(rec_id: str, message: str, settings: Any, course_id: int, user: str) -> tuple[List[Dict[str, Any]], str]:
    """The open recording as sources, and its full text for checking quotes.
    Whole when it fits; otherwise the passages a search finds, indexed anew
    first if the transcript has changed since it was last indexed."""
    rec = _recording(rec_id, user)
    data = _transcript(rec_id)
    full, _ = _transcript_text(data, max_chars=10 ** 7)
    if len(full) <= FULL_TRANSCRIPT_CHARS:
        where = f"00:00–{_fmt(data.get('duration_seconds') or 0)}"
        return [{"kind": "empiri", "name": f"Transskription: {rec['filename']}", "where": where, "text": full}], full
    if not rec.get("document_id") or (data.get("edited_at") or "") > (rec.get("indexed_at") or ""):
        _index(rec_id, user)
        rec = _recording(rec_id, user)
    hits = search_chunks(message, settings, 8, course_id, document_ids=[int(rec["document_id"])])
    hits.sort(key=lambda h: h.get("page_start") or 0)
    return [
        {"kind": "empiri", "name": f"Transskription: {rec['filename']}",
         "where": f"{_fmt(h.get('page_start') or 0)}–{_fmt(h.get('page_end') or 0)}", "text": str(h.get("content"))}
        for h in hits
    ], full


@router.post("/interviewtest/api/chat")
def itest_chat(req: ChatRequest, user: str = Depends(require_itest)) -> Dict[str, Any]:
    settings = load_settings()
    course_id = _course_id(user)
    sources: List[Dict[str, Any]] = []
    full = ""
    if req.scope in ("transcript", "both"):
        if not req.recording_id:
            raise HTTPException(status_code=422, detail="Åbn en optagelse i trin 2 først – det er den, chatten læser.")
        sources, full = _transcript_sources(req.recording_id, req.message, settings, course_id, user)
    texts = _texts(course_id) if req.scope in ("texts", "both") else []
    if texts:
        k = 6 if req.scope == "texts" else 4
        for h in search_chunks(req.message, settings, k, course_id, document_ids=[t["id"] for t in texts]):
            sources.append({"kind": "tekst", "name": h.get("filename"), "where": f"s. {h.get('page_start')}", "text": str(h.get("content"))[:1500]})
    for i, src in enumerate(sources, 1):
        src["ref"] = i
    source_text = "\n\n".join(f"[{s['ref']}] {s['name']} ({s['where']}):\n{s['text']}" for s in sources) or "(ingen kilder)"
    usages = "\n".join(f"- {t['name']}: {t['usage'].strip()}" for t in texts if t["usage"].strip())
    system = CHAT_SYSTEM + (f"\n\nSådan skal teksterne bruges sammen med optagelserne:\n{usages}" if usages else "")
    messages = (
        [{"role": "system", "content": system}]
        + recent_turns([t.model_dump() for t in req.history])
        + [{"role": "user", "content": f"KILDER:\n{source_text}\n\nSPØRGSMÅL:\n{req.message}"}]
    )
    usage_meter.current_user.set(f"itest:{user}")
    answer = chat_with_config(messages, settings, _local())
    return {
        "answer": answer,
        "sources": [{k: s[k] for k in ("ref", "kind", "name", "where")} for s in sources],
        # Checked against everything the answer was given, texts included.
        "unverified_quotes": check_quotes(answer, "\n".join([full] + [s["text"] for s in sources if s["kind"] == "tekst"])) if full else [],
    }


# ---- texts people upload themselves ----------------------------------------------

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
    except Exception as exc:  # reported on the page, never lost
        with _lock:
            meta = _load_meta()
            up = meta.setdefault("text_uploads", {}).get(upload_id)
            if up is not None:
                up.update(status="failed", message=f"Teksten kunne ikke indlæses: {exc}"[:400])
                _save_meta(meta)


def _own_text_count(course_id: int, meta: Dict[str, Any], user: str) -> int:
    """The user's texts read in or being read in, the example not counted; a
    failed upload holds no place."""
    done = sum(1 for t in _texts(course_id) if not t["example"])
    running = sum(
        1 for u in (meta.get("text_uploads") or {}).values()
        if u.get("status") == "running" and _owner(u) == user
    )
    return done + running


@router.post("/interviewtest/api/texts")
def itest_text_upload(
    file: UploadFile = File(...),
    usage: str = Form(default=""),
    user: str = Depends(require_itest),
) -> Dict[str, Any]:
    course_id = _course_id(user)
    filename = Path(file.filename or "tekst").name
    suffix = Path(filename).suffix.lower()
    if suffix not in TEXT_SUFFIXES:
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
            if size > MAX_TEXT_BYTES:
                f.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="Teksten er for stor (højst 60 MB).")
            f.write(block)
    with _lock:
        meta = _load_meta()
        # Counted again: two uploads at once must not both take the last place.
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


@router.delete("/interviewtest/api/text-uploads/{upload_id}")
def itest_text_upload_dismiss(upload_id: str, user: str = Depends(require_itest)) -> Dict[str, Any]:
    """A failed upload, cleared from the list."""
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
    """A text in the user's own course."""
    text = next((t for t in _texts(_course_id(user)) if t["id"] == doc_id), None)
    if not text:
        raise HTTPException(status_code=404, detail="Teksten findes ikke.")
    return text


class TextEdit(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    usage: str = Field(default="", max_length=3000)


@router.put("/interviewtest/api/texts/{doc_id}")
def itest_text_edit(doc_id: int, req: TextEdit, user: str = Depends(require_itest)) -> Dict[str, Any]:
    text = _text(doc_id, user)
    if not text["example"]:
        with get_connection(load_settings()) as conn:
            update_document_display_name(conn, _course_id(user), doc_id, req.name.strip())
            conn.commit()
    with _lock:
        meta = _load_meta()
        if text["example"] and not req.usage.strip():
            # An emptied example goes back to how it was described at first.
            meta.setdefault("texts", {}).pop(str(doc_id), None)
        else:
            meta.setdefault("texts", {})[str(doc_id)] = {"usage": req.usage.strip()}
        _save_meta(meta)
    return {"ok": True}


@router.delete("/interviewtest/api/texts/{doc_id}")
def itest_text_delete(doc_id: int, user: str = Depends(require_itest)) -> Dict[str, Any]:
    text = _text(doc_id, user)
    if text["example"]:
        raise HTTPException(status_code=403, detail="Eksemplet kan ikke slettes, så alle altid har noget at prøve med.")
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
