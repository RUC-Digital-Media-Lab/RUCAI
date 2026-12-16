"""Rød tråd (beta): does the course hang together?

The teacher's course description is read against the sessions -- their
descriptions from Moodle, their texts and slides -- to show which learning
goals each session works on, where the description of a session and its
material part ways, and where a sentence could tie a session to the rest.

It runs in three steps, each one the teacher can see:

1. prepare:  SDU's model reads the course description and the list of
             sessions and proposes the learning goals, the exam form, and
             which sessions are real teaching (a reading week or the exam
             page imported from Moodle is not).
2. approve:  the teacher corrects that proposal. Nothing is analysed on a
             reading the teacher has not seen.
3. analyse:  one call per session, then one that reads the sessions together.
             Runs as a background job; the result is kept per course.

Everything runs on SDU's model, never the local one: the analysis needs the
larger model, and a silent fall-back to the 12B would give a weaker report
that looks the same.

The report describes, it does not grade. "Not found" means not visible in
what the model was given, and every finding says where it was seen.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from .config import Settings
from .llm import LlmError, generate_with_config, sdu_llm_config

logger = logging.getLogger("rucai.redthread")

MAX_DESCRIPTION_CHARS = 15000
MAX_SESSION_DESCRIPTION_CHARS = 6000
MAX_SLIDES_CHARS = 9000
MAX_READING_SAMPLE_CHARS = 1500
MAX_SESSION_MATERIAL_CHARS = 26000
MAX_GOALS = 20
MAX_SESSIONS = 40
# A run that has not moved for this long died with the server.
STALE_AFTER = timedelta(minutes=20)

SESSION_KINDS = ("teaching", "workshop", "guest", "reading_break", "exam", "other")
# Kinds that are left out unless the teacher puts them back in.
SKIPPED_KINDS = {"reading_break", "exam", "other"}
LEVELS = ("clear", "partial")


class RedThreadError(Exception):
    """Something the teacher should be told in plain words."""


def enabled() -> bool:
    return (os.getenv("REDTHREAD_BETA") or "").strip().lower() in {"1", "true", "on", "yes"}


def sdu_ready() -> bool:
    return sdu_llm_config() is not None


def is_stale(state: dict[str, Any], now: Optional[datetime] = None) -> bool:
    if state.get("status") not in ("running",):
        return False
    updated = state.get("updated_at")
    if not isinstance(updated, datetime):
        return False
    now = now or datetime.now(timezone.utc)
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    return now - updated > STALE_AFTER


# ---- Talking to SDU -------------------------------------------------------------

def _ask(prompt: str, settings: Settings) -> str:
    config = sdu_llm_config()
    if config is None:
        raise RedThreadError("SDU's model is not set up on this server.")
    try:
        return generate_with_config(prompt, settings, config, allow_fallback=False)
    except LlmError as exc:
        raise RedThreadError(f"SDU's model did not answer: {exc}") from exc


def parse_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def ask_json(prompt: str, settings: Settings, ask: Optional[Callable[[str, Settings], str]] = None) -> dict[str, Any]:
    """One retry: a reasoning model now and then wraps the JSON in prose
    that breaks it, and the second try is nearly always clean."""
    ask = ask or _ask
    last: Exception = ValueError("no answer")
    for _ in range(2):
        raw = ask(prompt, settings)
        try:
            return parse_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            last = exc
            logger.warning("redthread: unusable JSON from SDU (%s): %.200s", exc, raw)
    raise RedThreadError(f"SDU's model did not return a usable answer ({last}).")


def _lang_line(language: str) -> str:
    return "Write all text in English." if language == "en" else "Skriv al tekst på dansk."


def _clip(text: Optional[str], limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " […]"


def _s(value: Any, limit: int = 600) -> str:
    return _clip(str(value or ""), limit) if value is not None else ""


# ---- Step 1: the proposal the teacher checks ------------------------------------

def build_prepare_prompt(course: dict[str, Any], blocks: list[dict[str, Any]], language: str) -> str:
    sessions = "\n".join(
        f"- id {b['id']}: {b['name']}\n  {_clip(b.get('description'), 400) or '(no description)'}"
        for b in blocks[:MAX_SESSIONS]
    )
    return (
        "You help a university teacher check the coherence (the 'red thread') of a course.\n"
        "Below are the course description and the course's sessions as imported, often from Moodle.\n"
        "Before any analysis the teacher will check your reading, so be accurate and do not invent.\n\n"
        "Return ONLY a JSON object with these keys:\n"
        '  "goals": the course\'s learning goals/outcomes, one string per goal, in the description\'s\n'
        "     own words and language (the teacher checks them against it). At most 15. Split a long\n"
        "     list of knowledge, skills and competences into single goals.\n"
        '  "goals_explicit": true if the description states the goals itself, false if you had to\n'
        "     derive them from its aims (then give 3-8).\n"
        '  "exam": the exam form and what it asks of the students, in 1-3 sentences, or "" if the\n'
        "     description does not say.\n"
        '  "sessions": one object per session, in the order given:\n'
        '     {"id": <id>, "kind": one of "teaching", "workshop", "guest", "reading_break", "exam", "other",\n'
        '      "reason": a few words on why}.\n'
        '     "reading_break" is a reading week, holiday or self-study; "exam" is information about\n'
        '     or the hand-in of the exam; "other" is practical information or a page with no teaching.\n\n'
        f"{_lang_line(language)} Only the goals keep the description's language.\n\n"
        f"--- COURSE: {course.get('title') or ''} ---\n"
        f"{_clip(course.get('description'), MAX_DESCRIPTION_CHARS) or '(no course description)'}\n\n"
        f"--- SESSIONS ---\n{sessions or '(none)'}\n--- END ---"
    )


def clean_setup(data: dict[str, Any], blocks: list[dict[str, Any]], language: str, approved: bool) -> dict[str, Any]:
    """The setup in one shape whether it came from the model or the teacher.
    Every current session gets a line; one the proposal did not mention is
    taken in as teaching and marked new, so the teacher sees it."""
    goals = [str(g).strip()[:600] for g in (data.get("goals") or []) if str(g or "").strip()][:MAX_GOALS]
    given = {}
    for raw in data.get("sessions") or []:
        if not isinstance(raw, dict):
            continue
        try:
            given[int(raw.get("id"))] = raw
        except (TypeError, ValueError):
            continue
    sessions = []
    for b in blocks[:MAX_SESSIONS]:
        raw = given.get(int(b["id"]))
        kind = str((raw or {}).get("kind") or "teaching")
        if kind not in SESSION_KINDS:
            kind = "other"
        include = (raw or {}).get("include")
        if not isinstance(include, bool):
            include = kind not in SKIPPED_KINDS
        sessions.append({
            "id": int(b["id"]),
            "name": str(b["name"]),
            "kind": kind,
            "include": include,
            "reason": _s((raw or {}).get("reason"), 200),
            "new": raw is None,
        })
    return {
        "goals": goals,
        "goals_explicit": bool(data.get("goals_explicit", True)),
        "exam": _s(data.get("exam"), 1500),
        "sessions": sessions,
        "language": "en" if language == "en" else "da",
        "approved": approved,
    }


def merge_with_blocks(setup: Optional[dict[str, Any]], blocks: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """A stored setup against the sessions as they are now: renamed ones
    take the new name, deleted ones go, and a new one shows up marked new --
    which takes the approval back, so the teacher looks at it first."""
    if not setup:
        return None
    known = {}
    for s in setup.get("sessions") or []:
        try:
            known[int(s["id"])] = s
        except (KeyError, TypeError, ValueError):
            continue
    sessions = []
    for b in blocks[:MAX_SESSIONS]:
        s = known.get(int(b["id"]))
        if s:
            sessions.append({**s, "name": str(b["name"])})
        else:
            sessions.append({"id": int(b["id"]), "name": str(b["name"]), "kind": "teaching",
                             "include": True, "reason": "", "new": True})
    approved = bool(setup.get("approved")) and not any(s.get("new") for s in sessions)
    return {**setup, "sessions": sessions, "approved": approved}


def propose_setup(
    settings: Settings, course: dict[str, Any], blocks: list[dict[str, Any]], language: str,
    ask: Optional[Callable[[str, Settings], str]] = None,
) -> dict[str, Any]:
    if not blocks:
        raise RedThreadError("The course has no sessions yet.")
    data = ask_json(build_prepare_prompt(course, blocks, language), settings, ask)
    setup = clean_setup(data, blocks, language, approved=False)
    for s in setup["sessions"]:
        s["new"] = False
    return setup


# ---- Step 3: the analysis --------------------------------------------------------

def session_material(
    block: dict[str, Any],
    documents: dict[int, dict[str, Any]],
    plan: Optional[dict[str, Any]],
    read_text: Callable[[int, int], str],
    sample: Callable[[int], list[str]],
) -> tuple[str, list[str]]:
    """What the model reads for one session, and the names it may cite.
    Slides are read whole (to a cap): they are what is taught. Readings are
    sampled: the session's choice of text says more than all of its pages."""
    parts: list[str] = []
    names: list[str] = []
    desc = _clip(block.get("description"), MAX_SESSION_DESCRIPTION_CHARS)
    parts.append(f"SESSION DESCRIPTION (as the teacher wrote it, e.g. in Moodle):\n{desc or '(none)'}")
    items = (plan or {}).get("items") or []
    listed = [f"- [{i.get('role') or 'item'}] {_clip(i.get('label'), 300)}" for i in items if i.get("label")]
    if listed:
        parts.append("ITEMS LISTED FOR THE SESSION:\n" + "\n".join(listed[:40]))
    used = sum(len(p) for p in parts)
    for doc_id in block.get("document_ids") or []:
        doc = documents.get(int(doc_id))
        if not doc:
            continue
        name = str(doc.get("display_name") or doc.get("filename") or f"text {doc_id}")
        if doc.get("is_slides"):
            body = read_text(int(doc_id), MAX_SLIDES_CHARS)
            head = f"SLIDES «{name}»"
        else:
            body = "\n[…]\n".join(_clip(c, MAX_READING_SAMPLE_CHARS) for c in sample(int(doc_id)))
            head = f"READING «{name}» (excerpts)"
        if not body.strip():
            continue
        room = MAX_SESSION_MATERIAL_CHARS - used
        if room < 500:
            break
        text = f"{head}:\n{_clip(body, room)}"
        parts.append(text)
        names.append(name)
        used += len(text)
    return "\n\n".join(parts), names


def _goal_lines(goals: list[str]) -> str:
    return "\n".join(f"G{n}: {g}" for n, g in enumerate(goals, start=1))


def build_session_prompt(
    setup: dict[str, Any], session: dict[str, Any], position: int, total: int,
    earlier: list[str], material: str,
) -> str:
    language = setup.get("language") or "da"
    before = "; ".join(earlier[-12:]) or "(this is the first)"
    return (
        "You help a university teacher see how one session fits the course. Describe; do not grade\n"
        "the teaching. Only say a goal is worked on if the session description or the material\n"
        "shows it, and say where. Material you were not given is not missing, only not seen.\n\n"
        "Return ONLY a JSON object with these keys:\n"
        '  "summary": 2-3 sentences on what the session is about, judged from its material.\n'
        '  "goals": the learning goals the session works on, as\n'
        '     [{"goal": "G1", "level": "clear" or "partial", "evidence": where it shows, e.g. the\n'
        '       session description or «file name», in one short sentence}]. [] if none.\n'
        '  "concepts": up to 8 key concepts, theories or methods the session introduces or uses.\n'
        '  "description_vs_material": where the session description and the material part ways:\n'
        "     what the description promises that the material does not show, or what the material\n"
        "     spends much room on that the description does not mention. Short sentences. [] if they fit.\n"
        '  "exam_link": one sentence on how the session prepares for the exam, or "".\n\n'
        f"{_lang_line(language)}\n\n"
        f"--- LEARNING GOALS ---\n{_goal_lines(setup.get('goals') or [])}\n\n"
        f"--- EXAM ---\n{setup.get('exam') or '(not described)'}\n\n"
        f"--- SESSION {position} OF {total}: {session['name']} ---\n"
        f"Earlier sessions: {before}\n\n{material}\n--- END ---"
    )


def clean_session_result(data: dict[str, Any], goal_count: int, names: list[str]) -> dict[str, Any]:
    goals = []
    seen = set()
    for raw in data.get("goals") or []:
        if not isinstance(raw, dict):
            continue
        m = re.search(r"\d+", str(raw.get("goal") or ""))
        if not m:
            continue
        n = int(m.group())
        if not 1 <= n <= goal_count or n in seen:
            continue
        seen.add(n)
        level = str(raw.get("level") or "partial").lower()
        goals.append({"goal": n, "level": level if level in LEVELS else "partial", "evidence": _s(raw.get("evidence"), 300)})
    return {
        "summary": _s(data.get("summary"), 800),
        "goals": sorted(goals, key=lambda g: g["goal"]),
        "concepts": [_s(c, 80) for c in (data.get("concepts") or []) if str(c or "").strip()][:8],
        "description_vs_material": [_s(c, 300) for c in (data.get("description_vs_material") or []) if str(c or "").strip()][:6],
        "exam_link": _s(data.get("exam_link"), 300),
        "material": names,
    }


def build_course_prompt(
    setup: dict[str, Any], sessions: list[dict[str, Any]], course: Optional[dict[str, Any]] = None,
) -> str:
    language = setup.get("language") or "da"
    lines = []
    for n, s in enumerate(sessions, start=1):
        r = s["analysis"]
        goals = ", ".join(f"G{g['goal']}({g['level']})" for g in r["goals"]) or "none"
        lines.append(
            f"[{n}] id {s['id']}: {s['name']}\n"
            f"  summary: {r['summary']}\n  goals: {goals}\n"
            f"  concepts: {', '.join(r['concepts']) or '-'}\n"
            f"  exam: {r['exam_link'] or '-'}"
        )
    return (
        "You help a university teacher see the red thread of a whole course: how the sessions\n"
        "build on each other and on the learning goals. You get each session's analysis in order.\n"
        "Describe and suggest; do not grade the teaching. Be concrete and short.\n\n"
        "Return ONLY a JSON object with these keys:\n"
        '  "overview": 3-5 sentences on how the course hangs together. If the sessions as a whole\n'
        "     cover a different subject than the course description promises, say so plainly first.\n"
        '  "goal_gaps": goals no session works on clearly, as [{"goal": "G3", "note": "..."}].\n'
        '  "loose_sessions": sessions that do not visibly connect to the goals or to the sessions\n'
        '     around them, as [{"session": <id>, "note": "..."}].\n'
        '  "progression": observations on the order: a concept used before it is introduced, a\n'
        "     theme that returns without being tied to where it began, a jump in level. As\n"
        '     [{"note": "...", "sessions": [<id>, ...]}]. At most 6.\n'
        '  "bridges": for each session where it helps, one or two sentences the teacher could add\n'
        "     to the session's description (e.g. in Moodle) that tie it to earlier or later sessions\n"
        '     or to a goal, written to the students. As [{"session": <id>, "sentence": "..."}].\n'
        '  "exam": 1-3 sentences on how the course as a whole prepares for the exam, or "".\n\n'
        f"{_lang_line(language)}\n\n"
        f"--- COURSE: {(course or {}).get('title') or ''} ---\n"
        f"{_clip((course or {}).get('description'), 4000) or '(no description)'}\n\n"
        f"--- LEARNING GOALS ---\n{_goal_lines(setup.get('goals') or [])}\n\n"
        f"--- EXAM ---\n{setup.get('exam') or '(not described)'}\n\n"
        f"--- SESSIONS IN ORDER ---\n" + "\n".join(lines) + "\n--- END ---"
    )


def clean_course_result(data: dict[str, Any], goal_count: int, session_ids: set[int]) -> dict[str, Any]:
    def goal_no(value: Any) -> Optional[int]:
        m = re.search(r"\d+", str(value or ""))
        n = int(m.group()) if m else 0
        return n if 1 <= n <= goal_count else None

    def session_id(value: Any) -> Optional[int]:
        try:
            n = int(value)
        except (TypeError, ValueError):
            return None
        return n if n in session_ids else None

    gaps = [{"goal": g, "note": _s(r.get("note"), 400)} for r in data.get("goal_gaps") or []
            if isinstance(r, dict) and (g := goal_no(r.get("goal")))]
    loose = [{"session": s, "note": _s(r.get("note"), 400)} for r in data.get("loose_sessions") or []
             if isinstance(r, dict) and (s := session_id(r.get("session")))]
    progression = []
    for r in data.get("progression") or []:
        if isinstance(r, dict) and str(r.get("note") or "").strip():
            ids = [i for i in (session_id(x) for x in r.get("sessions") or []) if i]
            progression.append({"note": _s(r.get("note"), 400), "sessions": ids})
    bridges = [{"session": s, "sentence": _s(r.get("sentence"), 500)} for r in data.get("bridges") or []
               if isinstance(r, dict) and (s := session_id(r.get("session"))) and str(r.get("sentence") or "").strip()]
    return {
        "overview": _s(data.get("overview"), 1500),
        "goal_gaps": gaps,
        "loose_sessions": loose,
        "progression": progression[:6],
        "bridges": bridges,
        "exam": _s(data.get("exam"), 800),
    }


def analyse(
    settings: Settings,
    setup: dict[str, Any],
    sessions: list[dict[str, Any]],
    material_for: Callable[[dict[str, Any]], tuple[str, list[str]]],
    report: Callable[[dict[str, Any]], None],
    ask: Optional[Callable[[str, Settings], str]] = None,
    course: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the analysis on the approved setup. sessions are the included
    blocks in course order; report is told how far it has come."""
    goals = setup.get("goals") or []
    if not goals:
        raise RedThreadError("No learning goals were approved.")
    if not sessions:
        raise RedThreadError("No sessions are included in the analysis.")
    total = len(sessions)
    done: list[dict[str, Any]] = []
    for n, block in enumerate(sessions, start=1):
        report({"done": n - 1, "total": total + 1, "current": block["name"]})
        material, names = material_for(block)
        prompt = build_session_prompt(setup, block, n, total, [s["name"] for s in done], material)
        result = clean_session_result(ask_json(prompt, settings, ask), len(goals), names)
        done.append({"id": int(block["id"]), "name": block["name"], "analysis": result})
    report({"done": total, "total": total + 1, "current": "course"})
    course = clean_course_result(
        ask_json(build_course_prompt(setup, done, course), settings, ask), len(goals), {s["id"] for s in done},
    )
    return {
        "goals": goals,
        "exam": setup.get("exam") or "",
        "sessions": done,
        "course": course,
        "language": setup.get("language") or "da",
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
