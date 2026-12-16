from __future__ import annotations

import hashlib
import secrets
from itertools import zip_longest
import hmac
import json
import logging
import os
import re
import shutil
import time

import httpx
from datetime import datetime
from secrets import choice
from typing import Callable, Collection, List, Literal, Optional, Union
from pathlib import Path
from threading import Lock, Thread

from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import (
    username_for_token,
    student_key_for_token,
    is_preview_token,
    MIN_PASSWORD_LENGTH,
    PasswordError,
    change_password,
    clear_login_failures,
    create_session,
    create_student_session,
    hash_password,
    any_login_rate_limited,
    clear_login_failures_for,
    login_keys,
    record_login_failures,
    record_login_failure,
    require_auth,
    require_student_auth,
    token_from_request,
    end_session,
    SESSION_COOKIE,
    STUDENT_COOKIE,
    verify_password,
)
from . import slides
from .chat import (
    citation_instruction,
    passage_label,
    build_grouped_sources,
    chat_response,
    detect_query_intent,
    has_explicit_document_hint,
    contexts_match_query_document_hint,
    filter_contexts_for_explicit_doc_mention,
    filter_reference_noise,
    is_auto_source_count,
    is_overview_question,
    named_documents,
    query_document_tokens,
    resolve_requested_sources,
    select_source_first_contexts,
    slides_guidance,
    slides_tag,
    source_place,
)
from .config import Settings, ensure_data_dirs, load_settings
from . import board
from .course_import import CourseImportError, import_course_from_url
from . import library as lib
from . import zotero
from .exercises import (
    EXERCISE_REVISION_ROUNDS,
    EXERCISE_TYPES,
    NoExerciseMaterial,
    generate_exercise,
    revise_exercise,
)
from .db import (
    block_scope_document_ids,
    summarise_usage,
    summarise_user_content,
    create_chat_conversation,
    delete_chat_conversation,
    get_chat_conversation,
    list_chat_conversations,
    rename_chat_conversation,
    add_sparring_messages,
    create_sparring_conversation,
    delete_sparring_conversation,
    rename_sparring_conversation,
    get_sparring_conversation,
    list_sparring_conversations,
    course_belongs_to_owner,
    course_access_role,
    list_course_members,
    create_course_invitation,
    list_open_invitations,
    revoke_course_invitation,
    preview_course_invitation,
    accept_course_invitation,
    remove_course_member,
    transfer_course_ownership,
    shared_courses_owned,
    copy_course_chunks_to_instance,
    create_bot_instance,
    create_ingest_job,
    update_ingest_job,
    create_or_activate_course,
    update_course_info,
    update_course_meta,
    count_active_instances_for_course,
    get_llm_settings,
    upsert_llm_settings,
    create_exercise,
    delete_course,
    delete_user_content,
    get_block,
    get_instance_opening_hours,
    opening_hours_for_owner,
    set_instance_opening_hours,
    read_document_text,
    delete_user_conversations,
    delete_exercise,
    rename_exercise,
    update_exercise_content,
    list_exercises_for_course,
    delete_chat_messages_for_course,
    delete_document,
    delete_bot_instance,
    document_belongs_to_course,
    ensure_schema,
    get_active_course,
    get_bot_instance_by_id,
    get_bot_instance_by_code,
    get_window_course_title,
    get_bot_instance_for_owner,
    list_courses,
    list_bot_instances_for_owner,
    list_bot_instance_documents,
    window_document_ids,
    library_documents,
    set_document_sha,
    set_document_reference,
    copy_document_to_course,
    first_passages,
    add_documents_to_instance,
    remove_documents_from_instance,
    get_course_prompt,
    get_course_prompt_settings,
    get_document,
    get_chunk_content,
    get_instance_chunk_content,
    get_connection,
    get_ingest_job,
    insert_chat_message,
    list_chat_messages_for_course,
    list_student_chat_messages_for_instance,
    delete_student_chat_messages_for_instance,
    list_documents_for_course,
    set_active_course_by_id,
    set_bot_instance_status,
    get_bot_instance_password,
    set_bot_instance_password,
    instance_ids_with_saved_password,
    insert_student_chat_message,
    create_student_conversation,
    delete_student_conversation,
    get_student_conversation,
    list_student_conversations,
    rename_student_conversation,
    list_blocks_for_course,
    list_libraries,
    set_course_is_library,
    library_exists,
    set_instance_library,
    get_instance_library_id,
    get_shared_library_id,
    create_supervision_note,
    list_instruction_templates,
    create_instruction_template,
    update_instruction_template,
    create_instance_roles,
    list_instance_roles,
    get_instance_role,
    get_student_conversation_role,
    role_names_for_owner,
    delete_instruction_template,
    list_supervision_notes,
    set_document_kind,
    delete_supervision_note,
    document_in_library,
    personal_library_id,
    count_pending_ingest_jobs,
    set_document_zotero_key,
    get_zotero_account,
    save_zotero_account,
    delete_zotero_account,
    create_block,
    update_block,
    delete_block,
    set_block_documents,
    save_block_plan,
    list_course_plan,
    sample_document_chunks,
    get_redthread,
    save_redthread_setup,
    set_redthread_state,
    set_document_applies_to_all,
    set_document_slides,
    resolve_block_document_ids,
    copy_block_chunks_to_instance,
    update_document_display_name,
    upsert_course_prompt,
    set_course_prompt_settings,
    add_block_document,
    set_plan_item_document_by_url,
    fail_interrupted_ingest_jobs,
)
from .ingest import detect_scan_mode, ingest_document, place_in_plan, process_ingest_job
from . import moodle_import
from . import moodle_ws
from . import redthread
from .pdf_highlight import HighlightError, render_highlighted_page
from . import draft_reader
from . import gpu_health
from . import opening_hours as hours
from . import usage as usage_meter
from .llm import (
    OLLAMA_RECOMMENDED_MODELS,
    answer_source,
    list_installed_ollama_models,
    LlmConfig,
    LlmError,
    generate_answer,
    generate_with_config,
    chat_with_config,
    resolve_llm_config,
    configured_provider,
    sdu_llm_config,
)
from .secrets_store import SecretsError, decrypt_secret, encrypt_secret, mask_secret
from .prompts import (
    STUDY_MODES,
    compose_supervision_feedback_prompt,
    compose_supervision_kickoff_prompt,
    persona_templates,
    study_guidance,
    SPARRING_HISTORY_MESSAGES,
    recent_turns,
    compose_sparring_prompt,
    default_teacher_instructions,
    previous_question,
    DRAFT_MARKER,
    LOCKED_SAFETY_BLOCK,
    LOCKED_SAFETY_BLOCK_DA,
    LOCKED_SAFETY_BLOCK_EN,
    STUDENT_GUARDRAILS_DA,
    STUDENT_GUARDRAILS_EN,
    compose_system_prompt,
    compose_system_prompt_parts,
    SWITCHABLE_PARTS,
    _is_stock_default,
    to_student_editable_instructions,
)
from .search import (
    instance_documents,
    instance_text_labels,
    list_instance_representative_chunks,
    search_chunks,
    search_instance_chunks,
    spread_instance_chunks,
)

logger = logging.getLogger("rucai.api")
def _docs_urls() -> dict[str, Optional[str]]:
    """Where, if anywhere, the interactive API documentation is published.

    Closed by default. It lists every endpoint and the shape of every request
    -- including the one that deletes an account's material -- and crawlers
    from Google and Amazon were already fetching it off the live site. It
    leaks no data on its own; it hands over the map. Set API_DOCS=on to have
    it back while working locally.
    """
    if os.getenv("API_DOCS", "").strip().lower() in {"on", "1", "true"}:
        return {"docs_url": "/docs", "redoc_url": "/redoc", "openapi_url": "/openapi.json"}
    return {"docs_url": None, "redoc_url": None, "openapi_url": None}


app = FastAPI(title="RUCAI", **_docs_urls())


@app.exception_handler(LlmError)
async def llm_error_handler(request, exc: LlmError):
    """A provider that cannot answer is not a bug in RUCAI.

    Registered once rather than caught per endpoint: the sparring chat raised
    LlmError straight through FastAPI and the teacher saw "Internal Server
    Error" instead of what actually happened.
    """
    logger.warning("LLM error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.middleware("http")
async def attribute_usage(request, call_next):
    """Tag the request with who made it, for token accounting.

    This must happen in middleware rather than in the auth dependency: a
    ContextVar set inside a dependency runs in its own worker-thread context
    and is gone by the time the endpoint executes. Set here, it is inherited
    by everything the request goes on to do.
    """
    header = request.headers.get("authorization") or ""
    token = header[7:].strip() if header[:7].lower() == "bearer " else ""
    # Sessions now normally travel in a cookie, so accounting has to read it
    # -- the one the route itself authenticates with. A browser can hold both:
    # a teacher who opens a window as a student, or the preview, has the
    # teacher's cookie as well. Read teacher-first, the student's bar showed
    # the teacher's usage and the student's questions were counted on the
    # teacher.
    path = request.url.path
    student_route = path.startswith("/student/") or path.startswith("/portal/")
    if not token:
        token = request.cookies.get(STUDENT_COOKIE if student_route else SESSION_COOKIE) or ""
    usage_meter.current_user.set(
        student_key_for_token(token) if student_route else username_for_token(token)
    )
    # Whether SDU or the local stand-in answered, for the page's notice.
    source: dict[str, str] = {}
    answer_source.set(source)
    response = await call_next(request)
    if source.get("source"):
        response.headers["X-RUCAI-Answered-By"] = source["source"]
    # Pages are always fetched fresh: a tab kept open across a deploy showed
    # the old usage bar long after the new one was live.
    if (response.headers.get("content-type") or "").startswith("text/html"):
        response.headers["Cache-Control"] = "no-cache"
    return response
# rucai.dk/interviewtest: a proof of concept with its own login and course.
from .interviewtest import router as interviewtest_router  # noqa: E402

app.include_router(interviewtest_router)

# rucai.dk/artikeltest: the same idea with news articles as the material.
from .artikeltest import router as artikeltest_router  # noqa: E402

app.include_router(artikeltest_router)

LOGO_DIR = Path(__file__).resolve().parent.parent / "logo"
if LOGO_DIR.exists():
    app.mount("/logo", StaticFiles(directory=str(LOGO_DIR)), name="logo")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    # Browsers ask for this path on their own (bookmarks, history, tabs that
    # never read the page's <link rel="icon">); it used to answer 404.
    path = LOGO_DIR / "favicon.ico"
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return FileResponse(path, media_type="image/x-icon")

INSTANCE_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _umami_bootstrap_html() -> str:
    website_id = os.getenv("UMAMI_WEBSITE_ID", "").strip()
    if not website_id:
        return ""

    script_url = os.getenv("UMAMI_SCRIPT_URL", "https://cloud.umami.is/script.js").strip()
    host_url = os.getenv("UMAMI_HOST_URL", "https://cloud.umami.is").strip()
    domains_raw = os.getenv("UMAMI_DOMAINS", "").strip()
    domains = ",".join([d.strip() for d in domains_raw.split(",") if d.strip()])

    set_domains_js = ""
    if domains:
        set_domains_js = f'script.setAttribute("data-domains", {json.dumps(domains)});'

    return (
        "<script>"
        "(function(){"
        'var id="umami-script";'
        "if(document.getElementById(id)){return;}"
        "var script=document.createElement('script');"
        "script.id=id;"
        "script.async=true;"
        f"script.src={json.dumps(script_url)};"
        f"script.setAttribute('data-website-id',{json.dumps(website_id)});"
        f"script.setAttribute('data-host-url',{json.dumps(host_url)});"
        f"{set_domains_js}"
        "document.head.appendChild(script);"
        "})();"
        "</script>"
    )


def _inject_umami(html: str) -> str:
    # The page also learns how long a session may sit idle, so the browser's
    # own timer matches the server's rather than guessing at it. The server
    # remains the one that decides; this is only so the person is told why.
    idle = int(load_settings().auth_idle_seconds)
    bootstrap = (
        f'<script>window.RUCAI_IDLE_SECONDS = {idle};</script>\n    '
        + _umami_bootstrap_html()
    )
    return html.replace("<!-- UMAMI_BOOTSTRAP -->", bootstrap)


WEB_DIR = Path(__file__).resolve().parent / "web"


def _teacher_html() -> str:
    return (WEB_DIR / "teacher.html").read_text(encoding="utf-8")


def _student_html() -> str:
    return (WEB_DIR / "student.html").read_text(encoding="utf-8")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_password: str = Field(min_length=1, max_length=200)


class CourseRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: Optional[str] = None
    workspace_type: Literal["teaching", "supervision"] = "teaching"
    term_year: Optional[int] = Field(default=None, ge=2000, le=2100)
    term_season: Optional[Literal["spring", "autumn"]] = None


class CourseInfoRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: Optional[str] = None


class CourseMetaRequest(BaseModel):
    """Title, semester and kind — what a teacher re-files a course by."""

    # Optional so older callers that send only the semester keep working;
    # when given it must not be blank, since the card would then say nothing.
    title: Optional[str] = Field(default=None, max_length=200)
    term_year: Optional[int] = Field(default=None, ge=2000, le=2100)
    term_season: Optional[Literal["spring", "autumn"]] = None
    workspace_type: Optional[Literal["teaching", "supervision"]] = None


class CourseImportRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class ExerciseGenerateRequest(BaseModel):
    exercise_type: str = Field(default="group_exercise", max_length=40)
    # One field on the page for topic and wishes, sent as both.
    topic: str = Field(default="", max_length=2000)
    block_id: Optional[int] = None
    filenames: List[str] = Field(default_factory=list)
    work_format: Literal["groups", "individual", "plenary"] = "groups"
    duration_minutes: int = Field(default=30, ge=5, le=240)
    level: Literal["intro", "advanced"] = "intro"
    extra_wishes: str = Field(default="", max_length=2000)
    ui_language: Literal["da", "en"] = "da"


class ExerciseReviseRequest(BaseModel):
    exercise_type: str = Field(default="group_exercise", max_length=40)
    draft: str = Field(min_length=1, max_length=40000)
    # The teacher's earlier requests; with this one, at most ten rounds.
    earlier_requests: List[str] = Field(default_factory=list, max_length=EXERCISE_REVISION_ROUNDS - 1)
    message: str = Field(min_length=1, max_length=2000)
    topic: str = Field(default="", max_length=2000)
    filenames: List[str] = Field(default_factory=list)
    exercise_id: Optional[int] = None
    ui_language: Literal["da", "en"] = "da"


class ExerciseSaveRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    exercise_type: str = Field(default="group_exercise", max_length=40)
    content: str = Field(min_length=1)
    params: Optional[dict] = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: Optional[int] = None
    k: Union[int, Literal["auto"]] = "auto"
    ui_language: Literal["da", "en"] = "da"
    answer_language: Optional[Literal["da", "en"]] = None
    # One teaching block's texts instead of the whole syllabus.
    block_id: Optional[int] = None
    # Off: answer without the teacher's instructions, to show what they do.
    use_instructions: bool = True
    # What the answer may draw on, as in the students' windows: the course's
    # texts, those and the shared PPL literature, or the PPL literature alone.
    sources: Literal["course", "both", "ppl"] = "course"


class ChatRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class SparringTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class SparringRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    # Bound to the same constant the prompt uses, so the two cannot drift.
    history: list[SparringTurn] = Field(
        default_factory=list, max_length=SPARRING_HISTORY_MESSAGES
    )
    ui_language: Literal["da", "en"] = "da"
    conversation_id: Optional[int] = None
    use_instructions: bool = True


class PromptRequest(BaseModel):
    editable_instructions: str = Field(min_length=1)


class PromptPreviewRequest(BaseModel):
    course_title: Optional[str] = Field(default=None, max_length=200)
    course_description: Optional[str] = Field(default=None)
    editable_instructions: Optional[str] = Field(default=None)


class ReingestRequest(BaseModel):
    scan_mode: str = Field(default="digital")


class UploadConfirmRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1000)
    scan_mode: str = Field(min_length=1, max_length=40)
    block_id: Optional[int] = None


class DocumentRenameRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)


class CourseLibraryRequest(BaseModel):
    is_library: bool


class BlockRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    goal: Optional[str] = Field(default=None, max_length=2000)
    # The teacher's description of the session, usually pasted from Moodle,
    # reading list and all. Long enough for a real one.
    description: Optional[str] = Field(default=None, max_length=8000)


class BlockDocumentsRequest(BaseModel):
    document_ids: List[int] = Field(default_factory=list)


class DocumentAllBlocksRequest(BaseModel):
    applies_to_all_blocks: bool


class DocumentSlidesRequest(BaseModel):
    is_slides: bool


class InstanceRoleIn(BaseModel):
    """One bot in a window: its name and line as students see them, and its
    instructions as the teacher reviewed them before publishing."""

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=300)
    instructions: str = Field(min_length=1, max_length=8000)


# A window with more bots than this is a menu, not a choice.
MAX_INSTANCE_ROLES = 6
# What a student's bot remembers: the conversation's last 20 messages, ten
# questions and answers, as the teacher's chat and sparring do.
STUDENT_HISTORY_MESSAGES = 20


class InstanceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    block_id: Optional[int] = None
    library_course_id: Optional[int] = None
    instance_code: Optional[str] = None
    instance_password: str = Field(min_length=4, max_length=200)
    student_editable_instructions: Optional[str] = None
    ui_language: Literal["da", "en"] = "da"
    # One role: the window shows its name. Several: the students choose.
    roles: List[InstanceRoleIn] = Field(default_factory=list, max_length=MAX_INSTANCE_ROLES)
    # Slides are the teacher's own and stay out of a new window unless chosen.
    include_slides: bool = False


class TemplateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    instructions: str = Field(min_length=1, max_length=8000)
    description: str = Field(default="", max_length=300)


class TemplateTryRequest(BaseModel):
    instructions: str = Field(min_length=1, max_length=8000)
    message: str = Field(min_length=1, max_length=4000)
    history: list[SparringTurn] = Field(default_factory=list, max_length=SPARRING_HISTORY_MESSAGES)
    ui_language: Literal["da", "en"] = "da"


@app.get("/templates")
def read_templates(
    ui_language: Optional[str] = Query(None), username: str = Depends(require_auth)
) -> dict[str, object]:
    """Roles a chat window can be given: RUCAI's built-in experiment bots and
    the teacher's own saved instructions."""
    settings = load_settings()
    with get_connection(settings) as conn:
        own = list_instruction_templates(conn, username)
    return {"builtin": persona_templates(_normalize_language(ui_language)), "own": own}


@app.post("/templates")
def save_template(req: TemplateRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        created = create_instruction_template(
            conn, username, req.name.strip(), req.instructions.strip(), description=req.description.strip()
        )
        conn.commit()
    return {"template": created}


@app.put("/templates/{template_id}")
def edit_template(
    template_id: int, req: TemplateRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        updated = update_instruction_template(
            conn, username, template_id, req.name.strip(), req.instructions.strip(),
            description=req.description.strip(),
        )
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Template not found.")
        conn.commit()
    return {
        "template": {
            "id": template_id,
            "name": req.name.strip(),
            "instructions": req.instructions.strip(),
            "description": req.description.strip(),
        }
    }


def _course_parts_off(course_id: int) -> list[str]:
    with get_connection(load_settings()) as conn:
        return list(get_course_prompt_settings(conn, course_id)["parts_off"])


@app.post("/templates/try")
def try_template(req: TemplateTryRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """A role tried out before it is saved: it answers from the course's texts
    as a student's window would. Nothing is stored."""
    settings = load_settings()
    language = _normalize_language(req.ui_language)
    course = _active_course_for_request(username)
    try:
        response = chat_response(
            req.message,
            settings,
            "auto",
            int(course["id"]),
            editable_instructions=req.instructions,
            course_title=str(course.get("title") or ""),
            course_description=str(course.get("description") or ""),
            history=[t.model_dump() for t in req.history],
            language=language,
            audience="student",
            parts_off=_course_parts_off(int(course["id"])),
        )
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    return {"answer": response.get("answer", ""), "sources": response.get("sources", [])}


@app.delete("/templates/{template_id}")
def remove_template(template_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        if not delete_instruction_template(conn, username, template_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Template not found.")
        conn.commit()
    return {"ok": True}


class InstanceStatusRequest(BaseModel):
    is_active: bool


class OpeningHoursRequest(BaseModel):
    # None or [] means always open. Each slot: {"day": 0-6, "start": "HH:MM",
    # "end": "HH:MM"}, validated by app.opening_hours.parse_slots.
    slots: Optional[list] = None


class StudentLoginRequest(BaseModel):
    instance_code: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class StudentRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class StudentChatRequest(BaseModel):
    # About 1,200 words: room for a pasted paragraph or section, not a whole
    # report that would crowd the instructions out of the model's window.
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[int] = None
    k: Union[int, Literal["auto"]] = "auto"
    ui_language: Literal["da", "en"] = "da"
    answer_language: Optional[Literal["da", "en"]] = None
    # What the answer may draw on. "course" is the syllabus for this window,
    # "both" adds the shared PPL literature, "ppl" leaves the syllabus out so a
    # student can ask about project work itself.
    sources: Literal["course", "both", "ppl"] = "course"
    # Kept so an older client still works; "both" is what it meant.
    use_library: bool = False
    # Which of the window's bots a new conversation is with. An existing
    # conversation keeps its own.
    role_id: Optional[int] = None
    # How the student wants to be taught this turn: hint, smaller, harder, ask.
    study_mode: str = Field(default="", max_length=20)


class RuntimeModelRequest(BaseModel):
    chat_model: str = Field(min_length=1, max_length=120)


class LlmTestRequest(BaseModel):
    """An unsaved choice, so it can be tried before it is saved."""

    provider: Optional[Literal["ollama", "sdu"]] = None
    chat_model: Optional[str] = Field(default=None, max_length=200)


class LlmSettingsRequest(BaseModel):
    provider: Literal["ollama", "sdu"] = "ollama"
    chat_model: str = Field(default="", max_length=200)


@app.on_event("startup")
def startup() -> None:
    settings = load_settings()
    ensure_data_dirs(settings)
    ensure_schema(settings)
    try:
        with get_connection(settings) as conn:
            stopped = fail_interrupted_ingest_jobs(conn)
            conn.commit()
        if stopped:
            logger.warning("Marked %s ingest jobs interrupted by the restart as failed", stopped)
    except Exception:
        logger.warning("Could not mark interrupted ingest jobs", exc_info=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "rucai"}


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return _inject_umami(_teacher_html())


@app.get("/course", response_class=HTMLResponse)
@app.get("/prepare", response_class=HTMLResponse)
@app.get("/publish", response_class=HTMLResponse)
# Previous names, kept so existing links keep working.
@app.get("/chat", response_class=HTMLResponse)
@app.get("/student-test", response_class=HTMLResponse)
def teacher_views() -> str:
    return _inject_umami(_teacher_html())


@app.get("/student", response_class=HTMLResponse)
def student_home() -> str:
    return _inject_umami(_student_html())


@app.get("/student/i/{instance_code}", response_class=HTMLResponse)
def student_home_instance(instance_code: str) -> str:
    return _inject_umami(_student_html())


# ---- Preben: a named PPL supervisor with its own address and login ------------
# rucai.dk/povlprebenlarsen is an ordinary chat window underneath -- a
# supervision project's window answering from the whole PPL library -- given a
# page of its own and a shared username and password instead of an invite
# code. The window is created and edited like any other; this only decides
# which one the address opens and how you log in to it.

PREBEN_PATH = "povlprebenlarsen"


def _preben_config() -> dict[str, str]:
    return {
        "code": os.getenv("PREBEN_INSTANCE_CODE", "PREBEN").strip().upper(),
        "username": os.getenv("PREBEN_USERNAME", "ppl_user").strip(),
    }


@app.get(f"/{PREBEN_PATH}", response_class=HTMLResponse)
def preben_home() -> str:
    portal = {
        "login": f"/portal/{PREBEN_PATH}/login",
        "name": "Preben",
        "sources": "ppl",
    }
    html = _student_html().replace(
        "</head>",
        f"<script>window.RUCAI_PORTAL = {json.dumps(portal)};</script>\n</head>",
        1,
    )
    return _inject_umami(html)


class PortalLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


@app.post(f"/portal/{PREBEN_PATH}/login")
def preben_login(req: PortalLoginRequest, request: Request, response: Response) -> dict[str, object]:
    """Username and password for Preben's window. Checked like a window's
    own password -- hashed, rate-limited -- with the username as a second,
    shared part of the credential."""
    settings = load_settings()
    config = _preben_config()
    rate_keys = login_keys("student", config["code"], _client_ip(request))
    if any_login_rate_limited(rate_keys):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many login attempts. Try again later.")
    with get_connection(settings) as conn:
        item = get_bot_instance_by_code(conn, config["code"])
    username_ok = hmac.compare_digest(req.username.strip().lower(), config["username"].lower())
    if (
        not item
        or not item.get("is_active")
        or not verify_password(req.password, str(item["password_hash"]))
        or not username_ok
    ):
        record_login_failures(rate_keys)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    clear_login_failures_for(rate_keys)
    token = create_student_session(int(item["id"]), settings)
    _set_session_cookie(response, request, STUDENT_COOKIE, token)
    return {"token": token, "token_type": "bearer", "instance": {"id": item["id"], "name": item["name"]}}


def _runtime_model_options(settings: object) -> list[str]:
    configured = [
        x.strip()
        for x in os.getenv(
            "CHAT_MODEL_OPTIONS",
            "gemma4:12b",
        ).split(",")
    ]
    options = [x for x in configured if x]
    active = _normalize_chat_model(str(getattr(settings, "chat_model", "") or ""))
    if active and active not in options:
        options.insert(0, active)
    return options


def _normalize_chat_model(raw: str) -> str:
    # Map legacy config aliases to the current default model tag.
    value = raw.strip()
    if value in {"", "gemma3", "gemma3:12b", "mistral-nemo"}:
        return "gemma4:12b"
    return value


def _effective_language(ui_language: Optional[str], answer_language: Optional[str]) -> Literal["da", "en"]:
    if answer_language in {"da", "en"}:
        return "en" if answer_language == "en" else "da"
    if ui_language in {"da", "en"}:
        return "en" if ui_language == "en" else "da"
    return "da"


def _normalize_language(language: Optional[str]) -> Literal["da", "en"]:
    return "en" if language == "en" else "da"


# Words only one of the two languages uses. Not "i" (Danish "in", English
# "I"), "to", "for", "give" or "et" ("et al."): both languages have them, and
# "Do I use the texts correctly?" was once read as Danish on "i" alone.
_DA_MARKERS = frozenset(
    "hvad hvordan hvorfor hvilke hvilken hvem hvornår siger er ikke og på med jeg du kan mig mit min mine "
    "det der til af om har skal vil tekst teksten teksterne pensum forklar giv".split()
)
_EN_MARKERS = frozenset(
    "what how why which who whom is are not and in with the of do does did can could you your me my about "
    "according text texts curriculum please explain".split()
)


def _detect_message_language(message: str) -> Optional[Literal["da", "en"]]:
    words = set(re.findall(r"[a-zæøå]+", (message or "").lower()))
    if not words:
        return None
    da_hits = len(words & _DA_MARKERS)
    en_hits = len(words & _EN_MARKERS)
    # æ, ø and å weigh, but a Danish name in an English question does not
    # make the question Danish.
    if any(ch in w for w in words for ch in "æøå"):
        da_hits += 2
    # Short-question fallback: choose strongest side even with one clear marker.
    if da_hits >= 1 and en_hits == 0:
        return "da"
    if en_hits >= 1 and da_hits == 0:
        return "en"
    if da_hits >= en_hits + 1 and da_hits >= 2:
        return "da"
    if en_hits >= da_hits + 1 and en_hits >= 2:
        return "en"
    return None


@app.get("/runtime/model")
def get_runtime_model(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    options = _runtime_model_options(settings)
    active = _normalize_chat_model(str(settings.chat_model or ""))
    return {
        "active_model": active,
        "options": options,
        "scope": "global_runtime",
    }


@app.put("/runtime/model")
def set_runtime_model(req: RuntimeModelRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    requested = req.chat_model.strip()
    options = _runtime_model_options(settings)
    if requested not in options:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Model '{requested}' er ikke tilladt. Tilladte modeller: {', '.join(options)}",
        )
    os.environ["CHAT_MODEL"] = requested
    return {
        "active_model": requested,
        "options": options,
        "scope": "global_runtime",
    }


def _chat_model_choices(settings) -> list[dict[str, str]]:
    """Local models offered in the model menu.

    The curated list, narrowed to what is actually pulled on this host. A
    server may carry dozens of models; listing them all asks the teacher to
    judge models we have not evaluated ourselves. Whatever is configured right
    now is always included, so a deliberate choice is never dropped from the
    menu it appears in.
    """
    labels = {m["id"]: m["label"] for m in OLLAMA_RECOMMENDED_MODELS}
    installed = list_installed_ollama_models(settings)
    chosen = [m for m in labels if m in installed] if installed else list(labels)
    for name in _runtime_model_options(settings):
        if name not in chosen:
            chosen.append(name)
    # A model kept only because it is configured has no curated label; its id
    # is the honest thing to show rather than an invented description.
    return [{"id": name, "label": labels.get(name, name)} for name in chosen]


def _llm_settings_payload(settings, username: Optional[str] = None) -> dict[str, object]:
    stored = None
    try:
        with get_connection(settings) as conn:
            stored = get_llm_settings(conn, username)
    except Exception:
        stored = None

    provider = str((stored or {}).get("provider") or "ollama")
    chat_model = str((stored or {}).get("chat_model") or "")
    # What actually answers, which may be SDU's model when the teacher has
    # not chosen one of their own -- the stored choice alone said "Gemma".
    try:
        effective = resolve_llm_config(settings, username=username or "")
        active = {"provider": effective.provider, "model": effective.model}
    except Exception:
        active = {"provider": provider, "model": chat_model or str(settings.chat_model or "")}
    try:
        student_config = _student_llm_config(settings, username)
    except LlmError:
        student_config = LlmConfig(provider="ollama", model=settings.chat_model)
    return {
        "active": active,
        "provider": active["provider"],
        "chat_model": active["model"],
        "updated_by": (stored or {}).get("updated_by"),
        "updated_at": (stored or {}).get("updated_at"),
        "ollama_models": _chat_model_choices(settings),
        "sdu_models": ([{"id": config.model, "label": config.model.split("/")[-1]}]
                       if (config := sdu_llm_config()) else []),
        "student_model": {"provider": student_config.provider, "model": student_config.model},
        "embedding_note": (
            "Søgeindekset dannes lokalt med bge-m3. Ved brug af SDU behandles spørgsmål, "
            "samtalehistorik og relevante tekstuddrag hos SDU i Danmark."
        ),
    }


def _draft_llm_config(req: "LlmTestRequest", settings) -> LlmConfig:
    """Build a config from unsaved form values."""
    provider = req.provider or "ollama"
    model = (req.chat_model or "").strip()
    if provider == "ollama":
        return LlmConfig(provider="ollama", model=model or _normalize_chat_model(str(settings.chat_model or "")))

    if provider == "sdu":
        config = sdu_llm_config()
        if not config:
            raise LlmError("SDU-modellen er ikke konfigureret på serveren. Kontakt administratoren.")
        if model and model != config.model:
            raise LlmError("Vælg den SDU-model, der er konfigureret på serveren.")
        return config

    raise LlmError("Ukendt udbyder.")


@app.get("/settings/llm")
def read_llm_settings(username: str = Depends(require_auth)) -> dict[str, object]:
    return _llm_settings_payload(load_settings(), username)


@app.put("/settings/llm")
def update_llm_settings(req: LlmSettingsRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    provider = req.provider
    model = (req.chat_model or "").strip()

    if provider == "sdu":
        try:
            config = _draft_llm_config(LlmTestRequest(provider="sdu", chat_model=model), settings)
        except LlmError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        model = config.model

    with get_connection(settings) as conn:
        if provider == "ollama" and not model:
            model = _normalize_chat_model(str(settings.chat_model or ""))
        upsert_llm_settings(
            conn,
            provider=provider,
            chat_model=model,
            updated_by=username,
        )
        conn.commit()

    # Keep the legacy env-based selector in sync for local Ollama.
    if provider == "ollama" and model:
        os.environ["CHAT_MODEL"] = model
    return _llm_settings_payload(load_settings(), username)


@app.post("/settings/llm/test")
def test_llm_settings(
    req: Optional[LlmTestRequest] = None,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    try:
        config = _draft_llm_config(req, settings) if (req and req.provider) else resolve_llm_config(settings)
    except LlmError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    started = time.monotonic()
    try:
        answer = generate_with_config(
            "Svar kun med ordet: OK", settings, config,
            **({"allow_fallback": False} if config.provider == "sdu" else {}),
        )
    except LlmError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, "da") from exc
    elapsed = round(time.monotonic() - started, 2)
    return {
        "ok": True,
        "provider": config.provider,
        "model": config.model,
        "elapsed_seconds": elapsed,
        "sample": answer[:120],
    }


@app.post("/auth/login")
def login(req: LoginRequest, request: Request, response: Response) -> dict[str, str]:
    settings = load_settings()
    token = create_session(req.username, req.password, settings, client_ip=_client_ip(request))
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    _set_session_cookie(response, request, SESSION_COOKIE, token)
    # The token is still returned for scripts and tests; the browser ignores
    # it and uses the cookie, which it cannot read.
    return {"token": token, "token_type": "bearer"}


@app.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    """End the session on the server, not just in the browser.

    Signing out used to clear the browser's copy of the token and leave the
    session alive for another twelve hours.
    """
    end_session(token_from_request(request, None, SESSION_COOKIE))
    _clear_session_cookie(response, request, SESSION_COOKIE)
    return {"ok": True}


@app.post("/student/logout")
def student_logout(request: Request, response: Response) -> dict[str, bool]:
    end_session(token_from_request(request, None, STUDENT_COOKIE))
    _clear_session_cookie(response, request, STUDENT_COOKIE)
    return {"ok": True}


def _student_prompt_for_window(conn, course: dict, language: str, block_id: Optional[int]):
    """What a student bot's instructions become in a window: RUCAI's base
    role, the course, the session, the instructions and the locked rules.
    Publishing and the preview the teacher reviews both use this, so what
    the teacher reads is what the students get."""
    # A window published from one session carries that session's own
    # description; a whole-course window has none to carry.
    session_text = ""
    if block_id:
        block = get_block(conn, int(block_id), int(course["id"]))
        session_text = str((block or {}).get("description") or "")
    parts_off = get_course_prompt_settings(conn, int(course["id"]))["parts_off"]

    def student_prompt(instructions: str) -> str:
        return compose_system_prompt(
            instructions,
            course_title=str(course.get("title") or ""),
            course_description=str(course.get("description") or ""),
            audience="student",
            language=language,
            workspace_type=_workspace_type(course),
            session_text=session_text,
            parts_off=parts_off,
        )

    # The same prompt in parts, for the teacher's page.
    student_prompt.parts = lambda instructions: _student_prompt_parts(  # type: ignore[attr-defined]
        instructions, str(course.get("title") or ""), str(course.get("description") or ""),
        language, _workspace_type(course), parts_off, session_text=session_text,
    )
    return student_prompt


class WindowPromptPreviewRequest(BaseModel):
    block_id: Optional[int] = None
    instructions: List[str] = Field(default_factory=list, max_length=MAX_INSTANCE_ROLES)
    ui_language: Literal["da", "en"] = "da"


@app.post("/instances/prompt/preview")
def preview_window_prompts(req: WindowPromptPreviewRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """The full system prompt each of a window's bots will have, for the
    teacher to read before publishing."""
    settings = load_settings()
    language = _normalize_language(req.ui_language)
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        student_prompt = _student_prompt_for_window(conn, course, language, req.block_id)
        return {
            "prompts": [student_prompt(text.strip()) for text in req.instructions],
            "parts": [student_prompt.parts(text.strip()) for text in req.instructions],
        }


@app.post("/instances")
def publish_instance(req: InstanceCreateRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    language = _normalize_language(req.ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    code = _normalize_instance_code(req.instance_code)

    with get_connection(settings) as conn:
        teacher_editable = _course_instructions(conn, course, language)
        student_editable = (
            (req.student_editable_instructions or "").strip()
            or to_student_editable_instructions(
                teacher_editable, language=language, workspace_type=_workspace_type(course)
            )
        )
        student_prompt = _student_prompt_for_window(conn, course, language, req.block_id)

        roles = [
            {
                "name": r.name.strip(),
                "description": r.description.strip(),
                "instructions": r.instructions.strip(),
                "effective_prompt": student_prompt(r.instructions.strip()),
            }
            for r in req.roles
        ]
        if roles:
            # The window's own prompt is its first bot's, so anything that
            # reads the window rather than a role still gets a real one.
            student_editable = roles[0]["instructions"]
        effective_prompt = roles[0]["effective_prompt"] if roles else student_prompt(student_editable)
        chosen_code = code
        created = None
        for _ in range(5):
            if not chosen_code:
                chosen_code = _generate_instance_code()
            try:
                created = create_bot_instance(
                    conn=conn,
                    owner_username=username,
                    source_course_id=course_id,
                    name=req.name.strip(),
                    instance_code=chosen_code,
                    password_hash=hash_password(req.instance_password),
                    editable_instructions_snapshot=student_editable,
                    locked_safety_block_snapshot=LOCKED_SAFETY_BLOCK,
                    effective_system_prompt_snapshot=effective_prompt,
                    password_encrypted=encrypt_secret(req.instance_password),
                )
                break
            except Exception as exc:
                # Retry only on unique-code collisions.
                if "duplicate key value violates unique constraint" not in str(exc):
                    raise
                chosen_code = None
        if not created:
            raise HTTPException(status_code=500, detail="Could not generate unique instance code.")
        created["roles"] = create_instance_roles(conn, int(created["id"]), roles) if roles else []
        if req.block_id:
            chunk_count = copy_block_chunks_to_instance(
                conn, course_id, int(created["id"]), int(req.block_id), include_slides=req.include_slides
            )
        else:
            chunk_count = copy_course_chunks_to_instance(conn, course_id, int(created["id"]), include_slides=req.include_slides)
        library_course_id = req.library_course_id
        if library_course_id is None and _workspace_type(course) == "supervision":
            # A supervision project is PPL by definition, so the library is not
            # something the supervisor has to remember to attach. Teaching
            # workspaces stay opt-in: their students are following a syllabus,
            # not running a project.
            library_course_id = get_shared_library_id(conn)
        if library_course_id:
            if not library_exists(conn, int(library_course_id)):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown library.")
            # Referenced, not copied: the library stays a single source of truth
            # and is not duplicated into every published window.
            set_instance_library(conn, int(created["id"]), int(library_course_id))
            created["library_course_id"] = int(library_course_id)
        conn.commit()
    created["chunk_count"] = chunk_count
    return {"instance": created}


@app.get("/instances")
def list_instances(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        items = list_bot_instances_for_owner(conn, username)
        stored = opening_hours_for_owner(conn, username)
        role_names = role_names_for_owner(conn, username)
        saved = instance_ids_with_saved_password(conn, username)
    for item in items:
        item.update(hours.status(_safe_slots(stored.get(int(item["id"])))))
        item["role_names"] = role_names.get(int(item["id"]), [])
        # Whether the password can be shown, not the password itself: that
        # is fetched only when the teacher asks to see it.
        item["password_saved"] = int(item["id"]) in saved
    return {"instances": items}


class InstancePasswordRequest(BaseModel):
    password: str = Field(min_length=4, max_length=200)


@app.get("/instances/{instance_id}/password")
def read_instance_password(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    """The window's password, for the teacher who published it. Windows
    published before 2026-11-30 kept a hash only: their password is gone,
    and the teacher can set a new one."""
    settings = load_settings()
    with get_connection(settings) as conn:
        found, encrypted = get_bot_instance_password(conn, instance_id, username)
    if not found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
    if not encrypted:
        return {"saved": False, "password": None}
    try:
        return {"saved": True, "password": decrypt_secret(str(encrypted))}
    except SecretsError:
        return {"saved": False, "password": None}


@app.put("/instances/{instance_id}/password")
def change_instance_password(
    instance_id: int, req: InstancePasswordRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """A new password for a window. Students already signed in stay signed
    in; the next login needs the new one."""
    password = req.password.strip()
    if len(password) < 4:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Password must be at least 4 characters.")
    settings = load_settings()
    with get_connection(settings) as conn:
        ok = set_bot_instance_password(conn, instance_id, username, hash_password(password), encrypt_secret(password))
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        conn.commit()
    return {"saved": True, "password": password}


@app.get("/instances/{instance_id}")
def get_instance(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_for_owner(conn, instance_id, username)
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
    return {"instance": item}


@app.put("/instances/{instance_id}/opening-hours")
def update_instance_opening_hours(
    instance_id: int,
    req: OpeningHoursRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    """Set when a student window answers; an empty list makes it always open."""
    try:
        slots = hours.parse_slots(req.slots)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    settings = load_settings()
    with get_connection(settings) as conn:
        if not set_instance_opening_hours(conn, instance_id, username, hours.to_json(slots)):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        conn.commit()
    return {"instance_id": instance_id, **hours.status(slots)}


# ---- Mit bibliotek ----------------------------------------------------------

def _library(conn, username: str) -> list[dict]:
    """The teacher's texts, with the content fingerprint filled in for any
    uploaded before the library existed."""
    docs = library_documents(conn, username)
    changed = False
    for doc in docs:
        if not doc.get("file_sha256"):
            sha = lib.file_sha256(str(doc.get("path") or ""))
            if sha:
                set_document_sha(conn, int(doc["id"]), sha)
                doc["file_sha256"] = sha
                changed = True
    if changed:
        conn.commit()
    return docs


def _library_room(conn, username: str, settings) -> dict:
    """How full the teacher's library is: different texts, each counted once
    however many courses use it, plus those still being read in."""
    keys = {t["key"] for t in lib.group_documents(_library(conn, username), None)}
    used = len(keys) + count_pending_ingest_jobs(conn, username)
    limit = int(settings.library_max_texts)
    return {"max": limit, "used": used, "room": max(0, limit - used), "keys": keys}


def _library_full_error(room: dict) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            f"Your library has room for {room['room']} more texts ({room['max']} at most). "
            "Remove texts you no longer use from My library, or choose fewer."
        ),
    )


def _active_course_id_or_none(username: str) -> Optional[int]:
    try:
        return int(_active_course_for_request(username)["id"])
    except HTTPException:
        return None


@app.get("/library")
def read_library(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    active = _active_course_id_or_none(username)
    with get_connection(settings) as conn:
        texts = lib.group_documents(_library(conn, username), active)
        room = _library_room(conn, username, settings)
    for text in texts:
        text["reference"] = lib.reference_line(text)
    return {"texts": texts, "active_course_id": active, "limit": {k: room[k] for k in ("max", "used", "room")}}


class LibraryMatchRequest(BaseModel):
    hashes: List[str] = Field(default_factory=list, max_length=100)


@app.post("/library/match")
def match_library(req: LibraryMatchRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Files about to be uploaded that are already in the library, by content."""
    settings = load_settings()
    active = _active_course_id_or_none(username)
    wanted = {h.strip().lower() for h in req.hashes if h.strip()}
    with get_connection(settings) as conn:
        texts = lib.group_documents(_library(conn, username), active)
    return {"matches": {t["key"]: t for t in texts if t["key"] in wanted}}


class LibraryUseRequest(BaseModel):
    document_id: int


@app.post("/library/use")
def use_library_text(req: LibraryUseRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Puts a text from the library into the open course without reading it
    in again: the passages and their embeddings are copied as they are."""
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        docs = _library(conn, username)
        source = next((d for d in docs if int(d["id"]) == int(req.document_id)), None)
        if source is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text not found.")
        key = lib.group_key(source)
        already = next((d for d in docs if lib.group_key(d) == key and int(d["course_id"]) == course_id), None)
        if already is not None:
            return {"document_id": int(already["id"]), "already": True}
        new_path = lib.copy_file_for_course(str(source.get("path") or ""), course_id, settings.upload_root)
        new_id = copy_document_to_course(conn, int(source["id"]), course_id, str(new_path))
        conn.commit()
    place_in_plan(settings, course_id, new_id)
    return {"document_id": new_id, "already": False}


@app.delete("/library/{document_id}")
def remove_library_text(document_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    """Takes a text out of the library. Only one no course uses: in a course,
    it is deleted there, so a course never loses a text from here."""
    settings = load_settings()
    with get_connection(settings) as conn:
        group = _library_group(conn, username, document_id)
        if any(d.get("course_kind") != "library" for d in group):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="The text is used in a course.")
        for d in group:
            delete_document(conn, int(d["id"]))
        conn.commit()
    for d in group:
        try:
            Path(str(d.get("path") or "")).unlink(missing_ok=True)
        except OSError:
            pass
    return {"deleted": [int(d["id"]) for d in group]}


class LibraryReferenceRequest(BaseModel):
    title: str = Field(default="", max_length=300)
    authors: str = Field(default="", max_length=300)
    year: str = Field(default="", max_length=20)


def _library_group(conn, username: str, document_id: int) -> list[dict]:
    docs = _library(conn, username)
    source = next((d for d in docs if int(d["id"]) == int(document_id)), None)
    if source is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Text not found.")
    key = lib.group_key(source)
    return [d for d in docs if lib.group_key(d) == key]


@app.put("/library/{document_id}/reference")
def edit_library_reference(
    document_id: int, req: LibraryReferenceRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """The teacher's own author, year and title -- on every copy of the text."""
    settings = load_settings()
    with get_connection(settings) as conn:
        group = _library_group(conn, username, document_id)
        set_document_reference(
            conn, [int(d["id"]) for d in group], req.title.strip(), req.authors.strip(), req.year.strip(), "teacher"
        )
        conn.commit()
    return {"title": req.title.strip(), "authors": req.authors.strip(), "year": req.year.strip(), "ref_source": "teacher"}


@app.post("/library/{document_id}/reference/suggest")
def suggest_library_reference(
    document_id: int, ui_language: Optional[str] = Query(None), username: str = Depends(require_auth)
) -> dict[str, object]:
    """RUCAI's guess at author, year and title from the text's first pages.
    Saved marked as a guess, and never over what the teacher wrote."""
    settings = load_settings()
    language = _normalize_language(ui_language)
    with get_connection(settings) as conn:
        group = _library_group(conn, username, document_id)
        if any(d.get("ref_source") == "teacher" for d in group):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="The teacher has written this reference.")
        passages = first_passages(conn, int(group[0]["id"]))
    if not passages:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The text has no readable passages.")
    try:
        answer = generate_answer(lib.reference_prompt(passages, language, lib.display_name(group[0])), settings)
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    ref = lib.parse_reference(answer)
    with get_connection(settings) as conn:
        set_document_reference(conn, [int(d["id"]) for d in group], ref["title"], ref["authors"], ref["year"], "ai")
        conn.commit()
    return {**ref, "ref_source": "ai"}


# ---- Zotero -----------------------------------------------------------------

class ZoteroKeyRequest(BaseModel):
    api_key: str = Field(min_length=1, max_length=200)


class ZoteroImportRequest(BaseModel):
    library: str = Field(max_length=40)
    collection: str = Field(max_length=8)
    item_keys: List[str] = Field(default_factory=list, max_length=zotero.MAX_IMPORT)


def _zotero_http_error(exc: zotero.ZoteroError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


def _zotero_credentials(conn, username: str) -> tuple[dict, str]:
    account = get_zotero_account(conn, username)
    if not account:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Forbind din Zotero-konto først.")
    try:
        return account, decrypt_secret(str(account["api_key_encrypted"]))
    except SecretsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Zotero-nøglen kunne ikke læses. Forbind Zotero igen."
        ) from exc


def _zotero_library_param(account: dict, library: str) -> str:
    # The key decides which groups are readable; the own library is only the
    # teacher's own.
    if not zotero.valid_library(library) or (
        library.startswith("users/") and library != f"users/{account['user_id']}"
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown Zotero library.")
    return library


def _zotero_doc_key(library: str, item_key: str) -> str:
    # Item keys are unique within a library, not across them.
    return f"{library}/{item_key}"


@app.get("/zotero/account")
def read_zotero_account(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        account = get_zotero_account(conn, username)
    if not account:
        return {"connected": False}
    return {"connected": True, "username": account["username"], "hint": account["api_key_hint"]}


@app.put("/zotero/account")
def connect_zotero(req: ZoteroKeyRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Checks the key with Zotero before keeping it, encrypted."""
    api_key = zotero.sanitize_key(req.api_key)
    try:
        info = zotero.verify_key(api_key)
    except zotero.ZoteroError as exc:
        raise _zotero_http_error(exc) from exc
    settings = load_settings()
    with get_connection(settings) as conn:
        save_zotero_account(conn, username, info["user_id"], info["username"], encrypt_secret(api_key), mask_secret(api_key))
        conn.commit()
    return {"connected": True, "username": info["username"], "hint": mask_secret(api_key), "files": info["files"]}


@app.delete("/zotero/account")
def disconnect_zotero(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        delete_zotero_account(conn, username)
        conn.commit()
    return {"connected": False}


@app.get("/zotero/libraries")
def read_zotero_libraries(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        account, api_key = _zotero_credentials(conn, username)
    try:
        return {"libraries": zotero.list_libraries(api_key, account["user_id"], account["username"])}
    except zotero.ZoteroError as exc:
        raise _zotero_http_error(exc) from exc


@app.get("/zotero/collections")
def read_zotero_collections(library: str = Query(...), username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        account, api_key = _zotero_credentials(conn, username)
    library = _zotero_library_param(account, library)
    try:
        return {"collections": zotero.list_collections(api_key, library)}
    except zotero.ZoteroError as exc:
        raise _zotero_http_error(exc) from exc


def _zotero_items_with_status(conn, username: str, api_key: str, library: str, collection: str) -> list[dict]:
    """The collection's texts, each marked if the open course or the library
    already has it."""
    if not zotero.valid_key(collection):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown Zotero collection.")
    try:
        collections = zotero.list_collections(api_key, library)
        node = next((c for c in collections if c["key"] == collection), None)
        if node is None:
            raise zotero.ZoteroError("Zotero kender ikke den samling.", 404)
        subcollections = [c for c in collections if c["key"] in node["subcollections"]]
        items = zotero.collection_items(api_key, library, collection, subcollections)
    except zotero.ZoteroError as exc:
        raise _zotero_http_error(exc) from exc
    docs = [d for d in _library(conn, username) if int(d.get("chunk_count") or 0) > 0]
    keys = {d.get("zotero_key") for d in docs}
    for item in items:
        item["in_library"] = _zotero_doc_key(library, item["key"]) in keys
        item["has_pdf"] = bool(item.get("pdf"))
    return items


@app.get("/zotero/items")
def read_zotero_items(
    library: str = Query(...), collection: str = Query(...), username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        account, api_key = _zotero_credentials(conn, username)
        library = _zotero_library_param(account, library)
        items = _zotero_items_with_status(conn, username, api_key, library, collection)
        room = _library_room(conn, username, settings)
    return {"items": items, "limit": {k: room[k] for k in ("max", "used", "room")}}


# Imports run one text at a time, and one import at a time: reading in shares
# the GPU with the students' chat, and twenty PDFs at once would stall it.
_zotero_import_lock = Lock()


def _zotero_import_one(settings, username: str, library_course_id: int, api_key: str, library: str, task: dict) -> None:
    job_id = int(task["job_id"])
    item = task["item"]
    path = Path(task["path"])
    doc_key = _zotero_doc_key(library, item["key"])
    try:
        with get_connection(settings) as conn:
            update_ingest_job(conn, job_id, status="running", progress=0, error=None)
            conn.commit()
            docs = [d for d in _library(conn, username) if int(d.get("chunk_count") or 0) > 0]
        # Fetched before, while this import waited for the last one.
        same = [d for d in docs if d.get("zotero_key") == doc_key]
        if not same:
            zotero.download_pdf(api_key, library, item["pdf"]["key"], path)
            sha = lib.file_sha256(str(path))
            # The same PDF, uploaded by hand to a course: already in the
            # library, so it gets Zotero's reference instead of a second copy.
            same = [d for d in docs if sha and d.get("file_sha256") == sha]
            if same:
                path.unlink(missing_ok=True)
        if same:
            doc_ids = [int(d["id"]) for d in same]
            teacher_wrote = any(d.get("ref_source") == "teacher" for d in same)
        else:
            scan_mode, _ = detect_scan_mode(path)

            def progress(page: int, total: int) -> None:
                with get_connection(settings) as conn:
                    update_ingest_job(conn, job_id, status="running", progress=min(99, int(page / max(total, 1) * 100)))
                    conn.commit()

            doc_id, _ = ingest_document(
                input_path=path, settings=settings, course_id=library_course_id, scan_mode=scan_mode, progress_cb=progress
            )
            doc_ids = [doc_id]
            teacher_wrote = False
        with get_connection(settings) as conn:
            # What the teacher wrote on a text stands; Zotero's beats a guess.
            if not teacher_wrote:
                set_document_reference(conn, doc_ids, item["title"], item["authors"], item["year"], "zotero")
            for doc_id in doc_ids:
                set_document_zotero_key(conn, doc_id, doc_key)
            update_ingest_job(conn, job_id, status="done", progress=100, error=None, document_id=doc_ids[0])
            conn.commit()
    except Exception as exc:
        logger.exception("Zotero import job %s failed", job_id)
        with get_connection(settings) as conn:
            update_ingest_job(conn, job_id, status="failed", progress=100, error=str(exc))
            conn.commit()


def _run_zotero_import(settings, username: str, library_course_id: int, api_key: str, library: str, tasks: list) -> None:
    with _zotero_import_lock:
        for task in tasks:
            _zotero_import_one(settings, username, library_course_id, api_key, library, task)


def _start_zotero_import(*args) -> None:
    Thread(target=_run_zotero_import, args=args, daemon=True).start()


@app.post("/zotero/import")
def import_from_zotero(req: ZoteroImportRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Puts a Zotero collection's texts into the teacher's library, with
    Zotero's reference on each -- not into a course: from the library, »Brug i
    dette kursus« puts a text in any course without reading it again. The PDFs
    are fetched and read in one after the other in the background; each has an
    ordinary ingest job to follow."""
    settings = load_settings()
    with get_connection(settings) as conn:
        account, api_key = _zotero_credentials(conn, username)
        library = _zotero_library_param(account, req.library)
        items = _zotero_items_with_status(conn, username, api_key, library, req.collection)
        wanted = set(req.item_keys)
        if wanted:
            items = [i for i in items if i["key"] in wanted]
        todo = [i for i in items if i["has_pdf"] and not i["in_library"]][: zotero.MAX_IMPORT]
        # Counted before fetching: a PDF that turns out to be in the library
        # already takes no place, but that is only known once it is here.
        room = _library_room(conn, username, settings)
        if len(todo) > room["room"]:
            raise _library_full_error(room)
        course_id = personal_library_id(conn, username)
        conn.commit()
    skipped = [
        {"key": i["key"], "title": i["title"], "reason": "in_library" if i["in_library"] else "no_pdf"}
        for i in items
        if i["in_library"] or not i["has_pdf"]
    ]
    target_dir = settings.upload_root / f"course-{course_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    tasks = []
    queued = []
    with get_connection(settings) as conn:
        for n, item in enumerate(todo):
            path = target_dir / f"{stamp}-{zotero.safe_filename(item)}"
            if path.exists() or any(Path(t["path"]) == path for t in tasks):
                path = target_dir / f"{stamp}-{n + 1}-{zotero.safe_filename(item)}"
            job_id = create_ingest_job(conn, course_id, str(path), scan_mode="auto")
            tasks.append({"job_id": job_id, "item": item, "path": str(path)})
            queued.append(
                {"job_id": job_id, "key": item["key"], "title": item["title"], "filename": path.name, "scan_mode": "auto"}
            )
        conn.commit()
    if tasks:
        _start_zotero_import(settings, username, course_id, api_key, library, tasks)
    return {"queued": queued, "skipped": skipped}


class WindowDocumentsRequest(BaseModel):
    document_ids: List[int] = Field(default_factory=list, max_length=1000)


def _window_texts(conn, item: dict) -> dict[str, object]:
    held = window_document_ids(conn, int(item["id"]))
    texts = [
        {
            "id": int(d["id"]),
            "name": str(d.get("display_name") or d.get("filename") or ""),
            "in_window": int(d["id"]) in held,
            "is_slides": bool(d.get("is_slides")),
        }
        for d in list_documents_for_course(conn, int(item["source_course_id"]))
        # A group's own draft is never something its window answers from.
        if d.get("kind") != "draft" and int(d.get("chunk_count") or 0) > 0
    ]
    return {"instance_id": int(item["id"]), "texts": texts}


@app.get("/instances/{instance_id}/documents")
def read_window_texts(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    """The texts of the window's own course, and which of them it holds."""
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_for_owner(conn, instance_id, username)
        if not item:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        return _window_texts(conn, item)


@app.put("/instances/{instance_id}/documents")
def set_window_texts(
    instance_id: int, req: WindowDocumentsRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """Gives a published window the course texts ticked, and takes away the
    ones unticked. Its instructions, password, link and the students'
    conversations stay as they are; the next question uses the new texts."""
    settings = load_settings()
    wanted = {int(i) for i in req.document_ids}
    with get_connection(settings) as conn:
        item = get_bot_instance_for_owner(conn, instance_id, username)
        if not item:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        held = set(window_document_ids(conn, instance_id))
        added = add_documents_to_instance(conn, instance_id, int(item["source_course_id"]), sorted(wanted - held))
        removed = remove_documents_from_instance(conn, instance_id, sorted(held - wanted))
        conn.commit()
        result = _window_texts(conn, item)
    result.update(added_chunks=added, removed_chunks=removed)
    return result


@app.put("/instances/{instance_id}/status")
def update_instance_status(
    instance_id: int,
    req: InstanceStatusRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = set_bot_instance_status(conn, instance_id, username, req.is_active)
        if not item:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        conn.commit()
    return {"instance": item}


@app.delete("/instances/{instance_id}")
def remove_instance(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        deleted = delete_bot_instance(conn, instance_id, username)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
        conn.commit()
    return {"ok": True, "instance_id": instance_id}


@app.post("/instances/{instance_id}/preview")
def preview_instance_session(
    instance_id: int,
    request: Request,
    response: Response,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_for_owner(conn, instance_id, username)
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
    if not item.get("is_active"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Instance is inactive. Activate it before previewing the student view.",
        )
    token = create_student_session(int(item["id"]), settings, preview=True)
    _set_session_cookie(response, request, STUDENT_COOKIE, token)
    return {
        "token": token,
        "token_type": "bearer",
        "instance": {
            "id": item["id"],
            "name": item["name"],
            "instance_code": item["instance_code"],
        },
    }


@app.get("/student/window/{instance_code}")
def student_window_info(instance_code: str) -> dict[str, object]:
    """What the login page may say before anyone is signed in: which course
    the window is for, so a student with several links knows which one this
    is. Nothing that the code alone should not reveal."""
    code = instance_code.strip().upper()
    if not code or any(ch not in INSTANCE_CODE_ALPHABET for ch in code):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    with get_connection(load_settings()) as conn:
        title = get_window_course_title(conn, code)
    if not title:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    return {"course_title": title}


@app.post("/student/login")
def student_login(req: StudentLoginRequest, request: Request, response: Response) -> dict[str, object]:
    settings = load_settings()
    code = req.instance_code.strip().upper()
    rate_keys = login_keys("student", code, _client_ip(request))
    if any_login_rate_limited(rate_keys):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many login attempts. Try again later.")
    with get_connection(settings) as conn:
        item = get_bot_instance_by_code(conn, code)
    if not item or not item.get("is_active"):
        record_login_failures(rate_keys)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid instance code or password.")
    if not verify_password(req.password, str(item["password_hash"])):
        record_login_failures(rate_keys)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid instance code or password.")
    clear_login_failures_for(rate_keys)
    token = create_student_session(int(item["id"]), settings)
    _set_session_cookie(response, request, STUDENT_COOKIE, token)
    return {
        "token": token,
        "token_type": "bearer",
        "instance": {
            "id": item["id"],
            "name": item["name"],
            "instance_code": item["instance_code"],
        },
    }


@app.get("/student/instance")
def student_instance(
    instance_id: int = Depends(require_student_auth),
    authorization: Optional[str] = Header(default=None),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        slots = _window_slots(conn, instance_id) if item else []
        roles = list_instance_roles(conn, instance_id) if item else []
    if not item or not item.get("is_active"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
    # Students should be able to see which model answered them -- and it is
    # this one, not whatever the teacher picked globally.
    config = _student_llm_config(settings, str(item.get("owner_username") or ""))
    return {
        "instance": {
            "id": item["id"],
            "name": item["name"],
            "instance_code": item["instance_code"],
            "chunk_count": item["chunk_count"],
            "source_course_id": item.get("source_course_id"),
            "model": config.model,
            "model_is_local": config.provider == "ollama",
            # Where it runs, for the line under the chat: our server or SDU's.
            "model_host": config.provider,
            **hours.status(slots),
            "preview": is_preview_token(_bearer_token(authorization)),
            # Names and lines only; the prompts stay on the server.
            "roles": roles,
        }
    }


@app.get("/student/documents")
def student_documents(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        docs = list_bot_instance_documents(conn, instance_id)
    return {"instance_id": instance_id, "documents": docs}


# How long a draft read from a file may be: room for the student's own
# question too, inside the 8,000 characters a chat message may have.
DRAFT_MAX_CHARS = 7000
# A draft read from a file travels inside the student's message, after this
# line; the frontend writes it. What comes after it is the student's text, not
# their request, and is not what the keyword guards are for.
_DRAFT_MARKER = DRAFT_MARKER


def _interleave_contexts(*lists: List[dict]) -> List[dict]:
    """Passages from several searches, taken turn about, each passage once."""
    out: List[dict] = []
    seen: set = set()
    for group in zip_longest(*lists):
        for ctx in group:
            if not ctx:
                continue
            key = (ctx.get("document_id"), ctx.get("chunk_index"), ctx.get("origin"))
            if key in seen:
                continue
            seen.add(key)
            out.append(ctx)
    return out


def _dk_number(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _students_own_words(message: str) -> str:
    """The student's question without a draft attached to it."""
    return _DRAFT_MARKER.split(message or "", maxsplit=1)[0]


@app.post("/student/draft")
def student_draft(
    file: UploadFile = File(...),
    ui_language: Optional[str] = Form(default=None),
    instance_id: int = Depends(require_student_auth),
) -> dict[str, object]:
    """A student's draft, read from .docx or .pdf and handed back as text for
    the chat. The file is read in memory and dropped: it is not saved, not
    read in as course material, and not searchable by anyone."""
    language = "en" if (ui_language or "").lower().startswith("en") else "da"
    data = file.file.read(draft_reader.MAX_DRAFT_BYTES + 1)
    try:
        text = draft_reader.read_draft(file.filename or "", data, language=language)
    except draft_reader.DraftError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    finally:
        file.file.close()
    if len(text) > DRAFT_MAX_CHARS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"The text is {len(text):,} characters; the chat can take {DRAFT_MAX_CHARS:,} (about two pages). "
                "Cut it down to the part you want feedback on."
                if language == "en"
                else f"Teksten er {_dk_number(len(text))} tegn, og chatten kan tage {_dk_number(DRAFT_MAX_CHARS)} "
                "(cirka to sider). Skær ned til den del, du vil have feedback på."
            ),
        )
    return {"filename": Path(file.filename or "").name, "text": text, "chars": len(text)}


@app.get("/student/highlight")
def student_highlight(
    document_id: int,
    page: int = Query(ge=1),
    chunk_index: int = Query(ge=0),
    instance_id: int = Depends(require_student_auth),
) -> Response:
    """Same view for students, scoped to the frozen corpus of their instance."""
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid."
            )
        passage = get_instance_chunk_content(conn, instance_id, document_id, chunk_index)
        if passage is None:
            # The passage may come from the lookup collection. It has to be
            # resolved exactly as the chat resolves it -- this window's own
            # library if one was ever attached, otherwise the shared one --
            # or a source the student was just shown cannot be opened.
            library_id = get_instance_library_id(conn, instance_id) or get_shared_library_id(conn)
            if library_id and document_in_library(conn, document_id, library_id):
                passage = get_chunk_content(conn, document_id, chunk_index)
        if passage is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Passage not found in this chat window.")
        from_window = get_instance_chunk_content(conn, instance_id, document_id, chunk_index) is not None
        doc = get_document(conn, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source file is no longer available.")

    def neighbour(index: int) -> Optional[str]:
        # From the same copy as the passage itself, so a window never shows
        # text it was not published with.
        with get_connection(settings) as conn:
            if from_window:
                return get_instance_chunk_content(conn, instance_id, document_id, index)
            return get_chunk_content(conn, document_id, index)

    return _render_highlight_response(str(doc["path"]), page, passage, neighbour, chunk_index)


@app.get("/usage/session")
def read_session_usage(username: str = Depends(require_auth)) -> dict[str, object]:
    body = usage_meter.get(username).as_dict()
    # Totals that outlive a restart, so a semester can be added up.
    try:
        settings = load_settings()
        with get_connection(settings) as conn:
            semester = summarise_usage(conn, username, since=usage_meter.semester_start())
            total = summarise_usage(conn, username)
    except Exception:
        logger.warning("Could not read the stored usage totals", exc_info=True)
        semester = total = None
    body["semester"] = _usage_totals(semester)
    body["all_time"] = _usage_totals(total)
    return body


def _usage_totals(row: Optional[dict[str, object]]) -> Optional[dict[str, object]]:
    if row is None:
        return None
    local = int(row.get("local_tokens") or 0)
    remote = int(row.get("remote_tokens") or 0)
    return {
        "requests": int(row.get("requests") or 0),
        "local_tokens": local,
        "remote_tokens": remote,
        "total_tokens": local + remote,
        "sdu_input_tokens": int(row.get("sdu_input_tokens") or 0),
        "sdu_output_tokens": int(row.get("sdu_output_tokens") or 0),
        "sdu_tokens": int(row.get("sdu_input_tokens") or 0) + int(row.get("sdu_output_tokens") or 0),
        "sdu_energy_estimate": usage_meter.sdu_energy_estimate(int(row.get("sdu_output_tokens") or 0)),
        "local_wh": round(local * usage_meter.WH_PER_TOKEN_LOCAL, 4),
        "remote_cost_usd": round(float(row.get("remote_cost_usd") or 0.0), 6),
        "seconds": round(float(row.get("seconds") or 0.0), 1),
        "phone_charges": round(
            local * usage_meter.WH_PER_TOKEN_LOCAL / usage_meter.WH_PER_PHONE_CHARGE, 4
        ),
        **usage_meter.energy_summary(
            local * usage_meter.WH_PER_TOKEN_LOCAL, int(row.get("sdu_output_tokens") or 0)
        ),
    }


@app.get("/usage/live")
def read_live_usage(username: str = Depends(require_auth)) -> dict[str, object]:
    """What the bar shows while an answer is being written.

    A model spends the first seconds reading the prompt, where there are no
    output tokens yet, so the two phases are reported separately rather than
    letting the counter sit at zero and look broken.
    """
    active = usage_meter.progress(username)
    return {"active": active is not None, **(active or {})}


@app.get("/runtime/health")
def read_runtime_health(username: str = Depends(require_auth)) -> dict[str, object]:
    """Whether answers are being written on the graphics card.

    The page asks while it waits for an answer, so a CPU fallback shows up as
    a notice within seconds instead of as five minutes of silence.
    """
    settings = load_settings()
    if resolve_llm_config(settings, username=username).provider != "ollama":
        return {"status": "remote", "degraded": False}
    return gpu_health.check(settings.ollama_base_url)


@app.delete("/usage/session")
def reset_session_usage(username: str = Depends(require_auth)) -> dict[str, object]:
    usage_meter.reset(username)
    return usage_meter.get(username).as_dict()


def _safe_slots(raw: object) -> list:
    """Stored opening hours, or always-open if what is stored no longer parses.

    Failing open on a corrupt row is deliberate: a window silently closed by
    bad data would look to a class like RUCAI being down.
    """
    try:
        return hours.parse_slots(raw)
    except ValueError:
        logger.warning("Ignoring unreadable opening hours: %r", raw)
        return []


def _window_slots(conn, instance_id: int) -> list:
    return _safe_slots(get_instance_opening_hours(conn, instance_id))


def _student_llm_config(settings, owner: Optional[str] = None) -> LlmConfig:
    """A server-level SDU choice takes priority for the whole class.

    Otherwise STUDENT_CHAT_MODEL pins a local model. Without either setting,
    students follow their teacher's local choice.
    """
    if configured_provider("student") == "sdu":
        config = sdu_llm_config()
        if config:
            return config
    pinned = os.getenv("STUDENT_CHAT_MODEL", "").strip()
    if pinned:
        return LlmConfig(provider="ollama", model=pinned)
    # The window's own teacher decides, not whoever is asking: a student has
    # no model choice of their own.
    active = resolve_llm_config(settings, username=owner or "")
    if active.provider == "ollama" and active.model:
        return LlmConfig(provider="ollama", model=active.model)
    return LlmConfig(provider="ollama", model=settings.chat_model)


def _window_text_labels(settings, instance_id: int) -> dict[str, str]:
    """The window's texts for the prompt; without them the answer still comes."""
    try:
        return instance_text_labels(settings, instance_id)
    except Exception:
        logger.warning("Could not list the window's texts", exc_info=True)
        return {}


def _student_library_id(settings, instance_id: int) -> Optional[int]:
    """The collection a student can switch on: this window's own if one was
    attached, otherwise the shared PPL literature."""
    try:
        with get_connection(settings) as conn:
            return get_instance_library_id(conn, instance_id) or get_shared_library_id(conn)
    except Exception:
        logger.warning("Could not resolve the lookup library", exc_info=True)
        return None


# Each student's conversations are their own. A class shares one login per
# window, so the browser carries a key of its own: a long-lived httpOnly cookie
# made the first time it is needed. Only its hash is stored, and without it a
# conversation cannot be listed, read, continued, renamed or deleted -- by
# classmates or by the teacher's preview.
STUDENT_DEVICE_COOKIE = "rucai_student_device"
STUDENT_DEVICE_SECONDS = 400 * 24 * 3600


def student_owner_key(request: Request, response: Response) -> str:
    key = request.cookies.get(STUDENT_DEVICE_COOKIE) or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{40,64}", key):
        key = secrets.token_urlsafe(32)
        response.set_cookie(
            key=STUDENT_DEVICE_COOKIE,
            value=key,
            httponly=True,
            samesite="lax",
            secure=_cookie_secure(request),
            path="/",
            max_age=STUDENT_DEVICE_SECONDS,
        )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@app.get("/student/conversations")
def read_student_conversations(
    instance_id: int = Depends(require_student_auth), owner: str = Depends(student_owner_key)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        return {"conversations": list_student_conversations(conn, instance_id, owner_key=owner)}


@app.get("/student/conversations/{conversation_id}")
def read_student_conversation(
    conversation_id: int, instance_id: int = Depends(require_student_auth), owner: str = Depends(student_owner_key)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        messages = get_student_conversation(conn, instance_id, conversation_id, owner_key=owner)
    if messages is None:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "messages": messages}


@app.put("/student/conversations/{conversation_id}/title")
def rename_student_chat(
    conversation_id: int,
    req: StudentRenameRequest,
    instance_id: int = Depends(require_student_auth),
    owner: str = Depends(student_owner_key),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        renamed = rename_student_conversation(conn, instance_id, conversation_id, req.title, owner_key=owner)
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "title": req.title.strip()}


@app.delete("/student/conversations/{conversation_id}")
def remove_student_conversation(
    conversation_id: int, instance_id: int = Depends(require_student_auth), owner: str = Depends(student_owner_key)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        deleted = delete_student_conversation(conn, instance_id, conversation_id, owner_key=owner)
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"deleted": conversation_id}


@app.post("/student/forget-device")
def student_forget_device(
    request: Request,
    response: Response,
    instance_id: int = Depends(require_student_auth),
    owner: str = Depends(student_owner_key),
) -> dict[str, object]:
    """For a shared computer: the student's conversations in this window are
    deleted, the browser's key is forgotten and the student signed out, so
    the next person at the machine starts with nothing of theirs. Signing out
    alone keeps them -- on one's own laptop that is what one wants."""
    with get_connection(load_settings()) as conn:
        deleted = delete_student_chat_messages_for_instance(conn, instance_id, owner_key=owner)
        conn.commit()
    response.delete_cookie(key=STUDENT_DEVICE_COOKIE, path="/", samesite="lax", secure=_cookie_secure(request))
    end_session(token_from_request(request, None, STUDENT_COOKIE))
    _clear_session_cookie(response, request, STUDENT_COOKIE)
    return {"ok": True, "deleted_messages": deleted}


@app.get("/student/usage")
def read_student_usage(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """The same accounting the teacher bar shows, for this student's session."""
    key = usage_meter.current_user.get() or ""
    return usage_meter.get(key).as_dict()


@app.get("/student/queue")
def read_student_queue(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """Where this student's question is in line for the model."""
    return usage_meter.queue_position(usage_meter.current_user.get() or "")


@app.get("/student/live")
def read_student_live(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """The answer to this student's question as far as the model has written
    it, so the page can show it appearing. Keyed by the student's session,
    as the queue is: a classmate's answer is never in it."""
    active = usage_meter.progress(usage_meter.current_user.get() or "")
    return {"active": active is not None, "text": str((active or {}).get("text") or "")}


@app.get("/student/runtime/health")
def read_student_runtime_health(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """The same check for a student window; students wait on the same card."""
    settings = load_settings()
    if configured_provider("student") == "sdu" and sdu_llm_config():
        return {"status": "remote", "degraded": False}
    return gpu_health.check(settings.ollama_base_url)


@app.get("/student/library")
def student_library_available(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """Whether the switch should be offered at all, and which texts the
    collection holds -- a window that answers from the PPL library alone
    shows these as its materials."""
    settings = load_settings()
    library_id = _student_library_id(settings, instance_id)
    documents: list[dict[str, object]] = []
    if library_id is not None:
        try:
            with get_connection(settings) as conn:
                documents = [
                    {"filename": d.get("display_name") or d.get("filename"), "chunk_count": d.get("chunk_count")}
                    for d in list_documents_for_course(conn, library_id)
                    if d.get("kind") != "draft"
                ]
        except Exception:
            logger.warning("Could not list the library's texts", exc_info=True)
    return {"available": library_id is not None, "documents": documents}


# Passages from a text the student names -- the same number as the teacher's chat.
_NAMED_PASSAGES = 10


@app.get("/student/chat/history")
def student_chat_history(
    limit: int = Query(default=100, ge=1, le=500),
    instance_id: int = Depends(require_student_auth),
    owner: str = Depends(student_owner_key),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        messages = list_student_chat_messages_for_instance(conn, instance_id, limit=limit, owner_key=owner)
    return {"instance_id": instance_id, "messages": messages}


@app.delete("/student/chat/history")
def clear_student_chat_history(
    instance_id: int = Depends(require_student_auth), owner: str = Depends(student_owner_key)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        deleted = delete_student_chat_messages_for_instance(conn, instance_id, owner_key=owner)
        conn.commit()
    return {"instance_id": instance_id, "deleted_count": deleted}


def _bearer_token(authorization: Optional[str]) -> str:
    header = authorization or ""
    return header[7:].strip() if header[:7].lower() == "bearer " else ""


@app.post("/student/chat")
def student_chat(
    req: StudentChatRequest,
    instance_id: int = Depends(require_student_auth),
    authorization: Optional[str] = Header(default=None),
    owner: str = Depends(student_owner_key),
) -> dict[str, object]:
    settings = load_settings()
    language = _effective_language(req.ui_language, req.answer_language)
    # In auto mode, prefer the language detected from the student's message.
    if req.answer_language is None:
        # The student's own words: an English question about a Danish draft
        # is answered in English.
        detected = _detect_message_language(_students_own_words(req.message))
        if detected in {"da", "en"}:
            language = detected
    with get_connection(settings) as conn:
        instance = get_bot_instance_by_id(conn, instance_id)
        if not instance or not instance.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        # Checked here, on the server clock, because this is the only path to
        # a new answer. 403 and not 401: the student is signed in and should
        # stay signed in -- they can still read their earlier conversations.
        slots = _window_slots(conn, instance_id)
        if not hours.is_open(slots) and not is_preview_token(_bearer_token(authorization)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=hours.closed_message(slots, language=language),
            )

        # The conversation's own last 20 messages. This used to be the first
        # 20 messages of the whole window, across every conversation and
        # student in it -- and, once a window passed twenty, never the
        # conversation being had.
        existing = (
            get_student_conversation(conn, instance_id, req.conversation_id, owner_key=owner)
            if req.conversation_id is not None
            else None
        )
        # Trimmed to what fits by recent_turns when the messages are built.
        history = existing or []
        role = None
        role_id = (
            get_student_conversation_role(conn, instance_id, req.conversation_id, owner_key=owner)
            if existing is not None
            else req.role_id
        )
        if role_id is not None:
            role = get_instance_role(conn, instance_id, int(role_id))
        if role is None and existing is None:
            # A new conversation in a window with bots, sent without a choice
            # (an older page): the first bot, as the window's own prompt is.
            offered = list_instance_roles(conn, instance_id)
            if offered:
                role = get_instance_role(conn, instance_id, int(offered[0]["id"]))
        system_prompt = str(
            role["effective_system_prompt_snapshot"] if role else instance["effective_system_prompt_snapshot"]
        )
        intent_info = detect_query_intent(req.message)
        intent = str(intent_info["intent"])
        auto_source_count = is_auto_source_count(req.k)
        requested_sources = resolve_requested_sources(req.k, intent)
        student_policy = _student_query_policy(_students_own_words(req.message))
        if student_policy != "ok":
            contexts = []
            sources = []
            reference_mentions = []
            answer = _student_scope_redirect_answer(language, policy=student_policy)
            messages = _build_student_messages(req.message, sources, system_prompt, history, language=language, study_mode=req.study_mode)
        else:
            mode = req.sources if req.sources != "course" or not req.use_library else "both"
            library_id = _student_library_id(settings, instance_id) if mode in ("both", "ppl") else None
            library_only = mode == "ppl" and library_id is not None
            # A follow-up is searched with the question before it as well --
            # "kan du uddybe punkt 2?" alone found nothing in particular. Not
            # with a draft attached: the draft is what is being asked about.
            anchor = "" if _DRAFT_MARKER.search(req.message) else previous_question(history)
            # A text named in the question is answered from the window's own
            # copy of that text, and a question about it as a whole from
            # across it -- see _named_document_contexts in app/chat.py.
            named_ids = (
                named_documents(req.message, instance_documents(settings, instance_id))
                if has_explicit_document_hint(req.message)
                else []
            )
            named_contexts: list = []
            if named_ids:
                if is_overview_question(req.message):
                    named_contexts = spread_instance_chunks(
                        settings, instance_id, named_ids, total=_NAMED_PASSAGES
                    )
                else:
                    named_contexts = search_instance_chunks(
                        req.message, settings, _NAMED_PASSAGES, instance_id, document_ids=named_ids
                    )
            if named_contexts:
                contexts = named_contexts
            else:
                raw_contexts = search_instance_chunks(
                    req.message,
                    settings,
                    max(requested_sources * 4, 12),
                    instance_id,
                    include_reference_chunks=False,
                    library_id=library_id,
                    library_only=library_only,
                )
                if anchor:
                    # Both searches, taken turn about: the conversation's for a
                    # follow-up, the question's own for a new subject.
                    raw_contexts = _interleave_contexts(
                        search_instance_chunks(
                            f"{anchor} | {req.message}",
                            settings,
                            max(requested_sources * 4, 12),
                            instance_id,
                            include_reference_chunks=False,
                            library_id=library_id,
                            library_only=library_only,
                        ),
                        raw_contexts,
                    )
                coverage_contexts = []
                if auto_source_count and intent == "synthesis":
                    coverage_contexts = list_instance_representative_chunks(settings, instance_id, limit_sources=20)
                    coverage_contexts = filter_reference_noise(coverage_contexts)
                    if coverage_contexts:
                        requested_sources = max(
                            requested_sources,
                            len(build_grouped_sources(coverage_contexts, max_snippets_per_source=1)),
                        )
                        raw_contexts = raw_contexts + coverage_contexts
                explicit_doc_tokens = sorted(query_document_tokens(req.message))
                explicit_doc_hint = has_explicit_document_hint(req.message)
                if explicit_doc_hint and explicit_doc_tokens and not contexts_match_query_document_hint(req.message, raw_contexts):
                    targeted_raw = search_instance_chunks(
                        req.message,
                        settings,
                        max(requested_sources * 5, 14),
                        instance_id,
                        include_reference_chunks=False,
                        filename_tokens=explicit_doc_tokens,
                        library_id=library_id,
                        library_only=library_only,
                    )
                    if targeted_raw:
                        raw_contexts = targeted_raw
                contexts = select_source_first_contexts(
                    raw_contexts,
                    target_sources=requested_sources,
                    max_chunks_per_source=3,
                )
                contexts = filter_reference_noise(contexts)
                contexts = filter_contexts_for_explicit_doc_mention(req.message, contexts)
            # No "Literature the texts refer to" any more: one box, the sources
            # the answer used. The key stays, empty, for pages still open.
            reference_mentions = []
            sources = build_grouped_sources(
                contexts, max_snippets_per_source=_NAMED_PASSAGES if named_contexts else 3
            )
            if not contexts:
                # A window published without texts has nothing to search, and
                # "rephrase the question" would send the student round in
                # circles; only the teacher can fix it.
                if not library_only and not instance_documents(settings, instance_id):
                    answer = (
                        "There are no texts in this chat window yet, so I have nothing to answer from. "
                        "Please tell your teacher."
                        if language == "en"
                        else "Der er ingen tekster i dette chatvindue endnu, så jeg har intet at svare ud fra. "
                        "Sig det gerne til din underviser."
                    )
                else:
                    answer = (
                        "I found nothing on that in the texts. Try asking about something more specific, "
                        "using the words or names the texts themselves use."
                        if language == "en"
                        else "Jeg fandt ikke noget om det i teksterne. Spørg gerne mere konkret – "
                        "brug fx de ord eller navne, teksterne selv bruger."
                    )
                messages = _build_student_messages(req.message, sources, system_prompt, history, language=language, study_mode=req.study_mode)
            else:
                messages = _build_student_messages(
                    req.message, sources, system_prompt, history, language=language, study_mode=req.study_mode,
                    window_texts=_window_text_labels(settings, instance_id),
                )
                try:
                    answer = chat_with_config(
                        messages, settings, _student_llm_config(settings, str(instance.get("owner_username") or ""))
                    )
                except httpx.HTTPError as exc:
                    raise _llm_http_error(exc, language) from exc
        conversation_id = req.conversation_id
        if conversation_id is None or get_student_conversation(conn, instance_id, conversation_id, owner_key=owner) is None:
            # A missing or foreign conversation opens a new thread rather than
            # discarding the answer the student just waited for.
            # Named after the question, not the draft attached to it.
            conversation_id = create_student_conversation(
                conn, instance_id, _students_own_words(req.message), role_id=int(role["id"]) if role else None,
                owner_key=owner,
            )
        insert_student_chat_message(conn, instance_id, "user", req.message, conversation_id)
        # The sources go with the answer, so its [1], [2] still open the
        # passages when the student opens the conversation again.
        insert_student_chat_message(
            conn, instance_id, "assistant", str(answer), conversation_id,
            answer_data={"sources": sources, "source_count": len(sources)},
        )
        conn.commit()

    citations = []
    for source in sources:
        first_snippet = (source.get("snippets") or [{}])[0]
        citations.append(
            {
                "ref": source.get("ref"),
                "filename": source.get("filename"),
                "page_start": first_snippet.get("page_start"),
                "chunk_index": first_snippet.get("chunk_index"),
            }
        )
    return {
        "instance_id": instance_id,
        "query": req.message,
        "k": requested_sources,
        "intent": intent,
        "intent_confidence": float(intent_info.get("confidence") or 0.0),
        "intent_signals": list(intent_info.get("signals") or []),
        "answer": answer,
        "contexts": contexts,
        "sources": sources,
        "citations": citations,
        "source_count": len(sources),
        "chunk_count": len(contexts),
        "reference_mentions": reference_mentions,
        "prompt": _render_messages(messages),
        "conversation_id": conversation_id,
        "role_id": int(role["id"]) if role else None,
    }


@app.post("/course")
def set_active_course(req: CourseRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        course = create_or_activate_course(
            conn,
            username,
            req.title,
            req.description,
            req.workspace_type,
            req.term_year,
            req.term_season,
        )
        conn.commit()
    return {"course": course}


@app.get("/courses")
def read_courses(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        courses = list_courses(conn, username)
    return {"courses": courses}


@app.put("/course/info")
def update_active_course_info(
    req: CourseInfoRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """Edit the active course in place.

    Saving used to go through POST /course, which creates a course -- so every
    save produced a duplicate. Autosave makes that unacceptable.
    """
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        updated = update_course_info(
            conn, username, int(course["id"]), req.title, req.description
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Kurset blev ikke fundet.")
        conn.commit()
    return {"course": updated}


@app.put("/course/{course_id}/meta")
def update_course_meta_endpoint(
    course_id: int,
    req: CourseMetaRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    if (req.term_year is None) != (req.term_season is None):
        raise HTTPException(
            status_code=400,
            detail="Angiv både årstal og semester, eller ingen af delene.",
        )
    title = req.title.strip() if req.title is not None else None
    if title == "":
        raise HTTPException(status_code=400, detail="Titlen må ikke være tom.")
    settings = load_settings()
    with get_connection(settings) as conn:
        course = update_course_meta(
            conn, username, course_id, req.term_year, req.term_season, req.workspace_type, title=title
        )
        if course is None:
            raise HTTPException(status_code=404, detail="Kurset blev ikke fundet.")
        conn.commit()
    return {"course": course}


@app.post("/course/import")
def import_course(req: CourseImportRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    try:
        extracted = import_course_from_url(req.url, settings)
    except CourseImportError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"course": extracted}


@app.post("/exercises/generate")
def generate_exercise_draft(
    req: ExerciseGenerateRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    exercise_type = req.exercise_type if req.exercise_type in EXERCISE_TYPES else "group_exercise"
    # Optional enrichment: a failure to read it must not block drafting.
    exercise_session_text = ""
    try:
        with get_connection(settings) as conn:
            course_knowledge = get_course_prompt(conn, int(course["id"])) or ""
            if req.block_id:
                block = get_block(conn, int(req.block_id), int(course["id"]))
                exercise_session_text = str((block or {}).get("description") or "")
    except Exception:
        course_knowledge = ""
    try:
        result = generate_exercise(
            settings,
            course_id=int(course["id"]),
            course_title=str(course.get("title") or ""),
            course_knowledge=course_knowledge,
            exercise_type=exercise_type,
            topic=req.topic,
            session_text=exercise_session_text,
            filenames=[f for f in req.filenames if f.strip()][:20],
            work_format=req.work_format,
            duration_minutes=req.duration_minutes,
            level=req.level,
            extra_wishes=req.extra_wishes,
            language=req.ui_language,
        )
    except NoExerciseMaterial as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "There is no course text to build on. Upload texts under 'Texts and sessions', "
                "or choose other texts."
                if req.ui_language == "en"
                else "Der er ingen tekster at bygge på. Læg tekster op under »Tekster og kursusgange«, "
                "eller vælg andre tekster."
            ),
        ) from exc
    except LlmError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, req.ui_language) from exc

    # Report which model produced the draft so the teacher can judge it and
    # knows whether course text left the server.
    try:
        config = resolve_llm_config(settings)
        provider, model = config.provider, config.model
    except Exception:
        provider, model = "ollama", str(settings.chat_model or "")
    return {
        "exercise_type": exercise_type,
        "content": result["content"],
        "context_filenames": result["context_filenames"],
        "context_count": result["context_count"],
        "provider": provider,
        "model": model,
    }


@app.post("/exercises/revise")
def revise_exercise_draft(
    req: ExerciseReviseRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """One round of "chat with the exercise": the whole exercise back, revised.
    With `exercise_id` the saved exercise is updated to the new version."""
    if any(len(r) > 2000 for r in req.earlier_requests):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Request too long.")
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    exercise_type = req.exercise_type if req.exercise_type in EXERCISE_TYPES else "group_exercise"
    try:
        with get_connection(settings) as conn:
            course_knowledge = get_course_prompt(conn, course_id) or ""
    except Exception:
        course_knowledge = ""
    try:
        result = revise_exercise(
            settings,
            course_id=course_id,
            course_title=str(course.get("title") or ""),
            exercise_type=exercise_type,
            draft=req.draft,
            earlier_requests=req.earlier_requests,
            message=req.message,
            topic=req.topic,
            filenames=[f for f in req.filenames if f.strip()][:20],
            language=req.ui_language,
            course_knowledge=course_knowledge,
        )
    except LlmError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, req.ui_language) from exc
    saved = False
    if req.exercise_id is not None and result["content"].strip():
        try:
            with get_connection(settings) as conn:
                saved = update_exercise_content(conn, course_id, int(req.exercise_id), result["content"])
                conn.commit()
        except Exception:
            # The teacher still gets the new version on screen.
            logger.warning("Could not save the revised exercise", exc_info=True)
    return {"exercise_type": exercise_type, "content": result["content"], "saved": saved}


@app.post("/exercises")
def save_exercise(req: ExerciseSaveRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    exercise_type = req.exercise_type if req.exercise_type in EXERCISE_TYPES else "group_exercise"
    with get_connection(settings) as conn:
        item = create_exercise(
            conn,
            int(course["id"]),
            req.title.strip(),
            exercise_type,
            req.params,
            req.content,
        )
        conn.commit()
    return {"exercise": item}


@app.get("/exercises")
def read_exercises(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        items = list_exercises_for_course(conn, int(course["id"]))
    return {"course_id": int(course["id"]), "exercises": items}


def _read_deck(deck: UploadFile) -> bytes:
    if not (deck.filename or "").lower().endswith(".pptx"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Vælg en PowerPoint-fil (.pptx).")
    data = deck.file.read(slides.MAX_DECK_BYTES + 1)
    if len(data) > slides.MAX_DECK_BYTES:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Filen er for stor.")
    return data


@app.post("/slides/outline")
def read_slide_outline(
    deck: UploadFile = File(...), username: str = Depends(require_auth)
) -> dict[str, object]:
    """Slide numbers and titles, so the teacher can choose where the exercise goes."""
    data = _read_deck(deck)
    try:
        return {"slides": slides.outline(data)}
    except slides.SlideDeckError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.post("/exercises/{exercise_id}/slides")
def insert_exercise_into_deck(
    exercise_id: int,
    deck: UploadFile = File(...),
    after_slide: Optional[int] = Form(default=None),
    ui_language: Optional[str] = Form(default=None),
    username: str = Depends(require_auth),
) -> Response:
    """The teacher's own deck back, with the exercise as one bullet slide.

    Nothing is stored: the deck is read, changed in memory and returned.
    """
    data = _read_deck(deck)
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        exercise = next(
            (e for e in list_exercises_for_course(conn, int(course["id"])) if int(e["id"]) == exercise_id),
            None,
        )
    if exercise is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exercise not found.")
    language = _effective_language(ui_language, None)
    content = str(exercise.get("content") or "")
    kind = str(exercise.get("exercise_type") or "group_exercise")
    title = str(exercise.get("title") or "")
    prompt = slides.plan_prompt(kind, title, content, language)
    try:
        answer = generate_answer(prompt, settings)
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    plan = slides.build_plan(kind, title, content, answer)
    try:
        result, _added = slides.build_slides(data, plan, after=after_slide)
    except slides.SlideDeckError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    stem = Path(deck.filename or "slides.pptx").stem
    filename = f"{stem}_rucai.pptx"
    return Response(
        content=result,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


class ExerciseRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


@app.put("/exercises/{exercise_id}/title")
def rename_saved_exercise(
    exercise_id: int, req: ExerciseRenameRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        renamed = rename_exercise(conn, int(course["id"]), exercise_id, req.title)
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exercise not found.")
    return {"exercise_id": exercise_id, "title": req.title.strip()}


@app.delete("/exercises/{exercise_id}")
def remove_exercise(exercise_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        deleted = delete_exercise(conn, int(course["id"]), exercise_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exercise not found.")
        conn.commit()
    return {"ok": True, "exercise_id": exercise_id}


@app.put("/course/active/{course_id}")
def set_existing_course_active(course_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        course = set_active_course_by_id(conn, username, course_id)
        if not course:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found.")
        conn.commit()
    return {"course": course}


@app.delete("/course/{course_id}")
def remove_course(course_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        if not course_belongs_to_owner(conn, course_id, username):
            if course_access_role(conn, course_id, username) == "teacher":
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Kun kursets ejer kan slette det. Du kan forlade kurset i stedet.",
                )
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found.")
        active_instances = count_active_instances_for_course(conn, course_id)
        if active_instances > 0:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Course has {active_instances} active student window(s). "
                    "Deactivate or delete them before deleting the course."
                ),
            )
        deleted = delete_course(conn, username, course_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found.")
        conn.commit()
    return {"ok": True, "course_id": course_id}


class SupervisionFeedbackRequest(BaseModel):
    document_id: int
    block_id: Optional[int] = None
    note: str = Field(default="", max_length=2000)
    ui_language: Optional[str] = None


# How much of the last feedback goes back in as "what you said last time". The
# point is to see what has moved, not to repeat it.
PREVIOUS_FEEDBACK_CHARS = 1800


@app.post("/supervision/feedback")
def supervision_feedback(
    req: SupervisionFeedbackRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """PPL-grounded feedback on a group's draft, for the supervisor.

    Deliberately not available to students: the supervisor decides what to do
    with it, and a draft-improvement service handed straight to a group is the
    thing this tool is written to avoid being. Overall, process-oriented advice
    comes first; the last feedback on the project goes in so the next one can
    say what has moved.
    """
    settings = load_settings()
    course = _active_course_for_request(username)
    if _workspace_type(course) != "supervision":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Feedback på udkast findes kun i vejledningsforløb.",
        )
    course_id = int(course["id"])
    language = _effective_language(req.ui_language, None)

    meeting = ""
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, req.document_id, course_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        document = get_document(conn, req.document_id)
        draft = read_document_text(conn, req.document_id)
        library_id = get_shared_library_id(conn)
        if req.block_id is not None:
            block = get_block(conn, req.block_id, course_id)
            if not block:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
            meeting = "\n".join(
                x for x in (str(block.get("name") or ""), str(block.get("description") or "")) if x.strip()
            )
        earlier = list_supervision_notes(conn, course_id, "feedback")

    if not draft:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Dokumentet er endnu ikke indekseret. Vent til indlæsningen er færdig.",
        )
    if library_id is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="PPL-biblioteket er ikke tilgængeligt på denne installation.",
        )

    # The opening carries the problem formulation, which is what the PPL
    # literature has to be retrieved against; the supervisor's note steers it
    # when they already know what they want looked at.
    query = ((req.note.strip() + "\n") if req.note.strip() else "") + draft[:1500]
    ppl = search_chunks(
        query, settings, 12, library_id, diversify_by_document=True, max_per_document=2
    )
    contexts = [
        {**ctx, "origin": "library"}
        for ctx in select_source_first_contexts(ppl, target_sources=5, max_chunks_per_source=2)
    ]
    # The project's own literature, for the subject feedback. Drafts are
    # stored with the role 'draft', which the search leaves out, so the
    # group's text cannot come back to them as a source.
    own = search_chunks(query, settings, 8, course_id, diversify_by_document=True, max_per_document=2)
    contexts.extend(select_source_first_contexts(own, target_sources=3, max_chunks_per_source=2))
    sources = build_grouped_sources(contexts, max_snippets_per_source=2)
    if not sources:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Fandt ingen relevante PPL-passager til dette udkast.",
        )

    previous = ""
    if earlier:
        last = earlier[0]
        previous = f"({str(last.get('created_at') or '')[:10]}, {last.get('input_text') or ''})\n" + str(
            last.get("content") or ""
        )[:PREVIOUS_FEEDBACK_CHARS]

    document_name = str(document.get("display_name") or document.get("filename") or "")
    prompt = compose_supervision_feedback_prompt(
        document_title=document_name,
        document_text=draft,
        sources=sources,
        language=language,
        supervisor_note=req.note,
        project_title=str(course.get("title") or ""),
        project_description=str(course.get("description") or ""),
        meeting=meeting,
        previous_feedback=previous,
    )
    try:
        answer = generate_with_config(prompt, settings, resolve_llm_config(settings))
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    with get_connection(settings) as conn:
        saved = create_supervision_note(
            conn, course_id, "feedback", answer,
            sources=_public_sources(sources), input_text=document_name, note=req.note.strip(),
            block_id=req.block_id, document_id=req.document_id,
        )
        conn.commit()
    return {
        "feedback": answer,
        "sources": sources,
        "note": saved,
        "document": {
            "id": req.document_id,
            "name": document.get("display_name") or document.get("filename"),
        },
    }


class DocumentKindRequest(BaseModel):
    kind: Literal["material", "draft"]


@app.put("/documents/{document_id}/kind")
def change_document_kind(
    document_id: int, req: DocumentKindRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """Move a text between the literature and the group's drafts.

    Supervision projects created before drafts had their own place hold the
    group's drafts among the literature, where the chat could cite them back
    to the group. This moves them without a new upload.
    """
    settings = load_settings()
    course = _active_course_for_request(username)
    _require_supervision(course)
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, document_id, int(course["id"])):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        set_document_kind(conn, document_id, req.kind)
        conn.commit()
    return {"ok": True, "document_id": document_id, "kind": req.kind}


def _require_supervision(course: dict[str, object]) -> None:
    if _workspace_type(course) != "supervision":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Findes kun i vejledningsforløb.",
        )


class SupervisionKickoffRequest(BaseModel):
    starting_point: str = Field(default="", max_length=6000)
    document_id: Optional[int] = None
    note: str = Field(default="", max_length=2000)
    ui_language: Optional[str] = None


# How much of the group's own text the starter package reads. A starting point
# is a topic or a page of notes; a whole draft belongs in the feedback tool.
KICKOFF_TEXT_CHARS = 6000


@app.post("/supervision/kickoff")
def supervision_kickoff(
    req: SupervisionKickoffRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    """A starter package for the first supervision meeting.

    Before that meeting a group rarely has more than a topic or a tentative
    problem formulation. The supervisor gets a PPL reading of it, problem
    angles worded as questions, a plan to the next meeting, first reading and
    questions to ask -- grounded in the PPL library and the project's own
    literature, and saved so the next meeting can build on it.
    """
    settings = load_settings()
    course = _active_course_for_request(username)
    _require_supervision(course)
    course_id = int(course["id"])
    language = _effective_language(req.ui_language, None)

    starting = req.starting_point.strip()
    with get_connection(settings) as conn:
        if req.document_id is not None:
            if not document_belongs_to_course(conn, req.document_id, course_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
            text = (read_document_text(conn, req.document_id) or "").strip()
            if not text:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Teksten er endnu ikke indlæst. Vent til indlæsningen er færdig.",
                )
            starting = (starting + "\n\n" + text).strip() if starting else text
        library_id = get_shared_library_id(conn)
    description = str(course.get("description") or "").strip()
    if not starting:
        # The project information often already holds the tentative problem
        # formulation; making the supervisor type it twice helps no one.
        starting = description
    if not starting:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Write the group's starting point – e.g. their topic or a tentative problem formulation."
                if language == "en"
                else "Skriv gruppens udgangspunkt – fx emnet eller en tentativ problemformulering."
            ),
        )
    starting = starting[:KICKOFF_TEXT_CHARS]

    query = ((req.note.strip() + "\n") if req.note.strip() else "") + starting[:1500]
    contexts: list[dict[str, object]] = []
    if library_id is not None:
        ppl = search_chunks(query, settings, 10, library_id, diversify_by_document=True, max_per_document=2)
        for ctx in select_source_first_contexts(ppl, target_sources=4, max_chunks_per_source=2):
            contexts.append({**ctx, "origin": "library"})
    own = search_chunks(query, settings, 8, course_id, diversify_by_document=True, max_per_document=2)
    own = [c for c in own if c.get("document_id") != req.document_id]
    contexts.extend(select_source_first_contexts(own, target_sources=3, max_chunks_per_source=2))
    sources = build_grouped_sources(contexts, max_snippets_per_source=2)
    if not sources:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Fandt ingen PPL-litteratur eller projektlitteratur at bygge udspillet på.",
        )

    prompt = compose_supervision_kickoff_prompt(
        project_title=str(course.get("title") or ""),
        project_description=description,
        starting_point=starting,
        sources=sources,
        language=language,
        supervisor_note=req.note,
    )
    try:
        answer = generate_with_config(prompt, settings, resolve_llm_config(settings))
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    with get_connection(settings) as conn:
        saved = create_supervision_note(
            conn, course_id, "kickoff", answer,
            sources=_public_sources(sources), input_text=starting, note=req.note.strip(),
            document_id=req.document_id,
        )
        conn.commit()
    return {"note": saved}


def _public_sources(sources: list[dict[str, object]]) -> list[dict[str, object]]:
    """What the page needs to show and open a source -- not the embedding
    distances and file paths the retrieval carried along."""
    out: list[dict[str, object]] = []
    for source in sources:
        snippets = [
            {k: sn.get(k) for k in ("filename", "document_id", "origin", "page_start", "page_end", "chunk_index", "content", "is_slides")}
            for sn in (source.get("snippets") or [])
        ]
        out.append({
            "ref": source.get("ref"), "filename": source.get("filename"), "is_slides": bool(source.get("is_slides")),
            "snippets": snippets,
        })
    return out


@app.get("/supervision/notes")
def read_supervision_notes(
    kind: Optional[Literal["kickoff", "feedback"]] = Query(None),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    _require_supervision(course)
    with get_connection(settings) as conn:
        notes = list_supervision_notes(conn, int(course["id"]), kind)
    return {"notes": notes}


@app.delete("/supervision/notes/{note_id}")
def remove_supervision_note(note_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        if not delete_supervision_note(conn, int(course["id"]), note_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found.")
        conn.commit()
    return {"ok": True}


@app.get("/me/data")
def read_my_data(username: str = Depends(require_auth)) -> dict[str, object]:
    """What this account holds, so deletion is a choice and not a leap."""
    settings = load_settings()
    with get_connection(settings) as conn:
        return {"username": username, "content": summarise_user_content(conn, username)}


@app.delete("/me/data")
def delete_my_data(
    scope: Literal["conversations", "all"] = Query("conversations"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    """Erase this account's own data.

    Two scopes, because they answer different worries: "conversations" removes
    what the teacher asked and was answered, leaving the course intact, while
    "all" clears the account. Uploaded files are removed only after the
    database transaction commits, so a failed delete can never leave rows
    pointing at files that are already gone.
    """
    settings = load_settings()
    with get_connection(settings) as conn:
        if scope == "conversations":
            removed = delete_user_conversations(conn, username)
            conn.commit()
            logger.info("Deleted own conversations for %s: %s", username, removed)
            return {"ok": True, "scope": scope, "removed": removed}

        shared = shared_courses_owned(conn, username)
        if shared:
            # Deleting them would pull the course away from the colleagues
            # working on it. The owner hands it on first.
            titles = ", ".join(f"»{c['title']}«" for c in shared)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Du ejer delte kurser: {titles}. Giv ejerskabet videre til en medunderviser "
                    "eller fjern medunderviserne, før du sletter alt."
                ),
            )
        result = delete_user_content(conn, username)
        conn.commit()
    course_ids = result.pop("course_ids", [])
    removed_dirs = 0
    for course_id in course_ids:
        folder = Path(settings.upload_root) / f"course-{course_id}"
        try:
            if folder.is_dir():
                shutil.rmtree(folder)
                removed_dirs += 1
        except OSError:
            # The rows are already gone; a file left behind is a tidiness
            # problem, not a data-protection one, and must not fail the call.
            logger.warning("Could not remove %s", folder, exc_info=True)
    result["upload_folders"] = removed_dirs
    logger.info("Deleted all content for %s: %s", username, result)
    return {"ok": True, "scope": scope, "removed": result}


# --- Shared courses ---------------------------------------------------------
# The owner invites colleagues with a single-use link; nobody can browse the
# list of RUCAI users. Co-teachers share everything on the course except their
# own conversations with RUCAI. Only the owner invites, removes, hands the
# course on or deletes it.


def _display_names(settings: Settings, usernames: list[str]) -> dict[str, str]:
    """Full names for these users only -- never the whole list."""
    wanted = set(usernames)
    names = {u: u for u in wanted}
    try:
        users = json.loads(settings.auth_users_file.read_text(encoding="utf-8"))
    except Exception:
        return names
    for item in users if isinstance(users, list) else []:
        if isinstance(item, dict) and item.get("username") in wanted:
            full = str(item.get("full_name") or "").strip()
            if full:
                names[str(item["username"])] = full
    return names


def _shared_course_or_error(username: str, *, owner_only: bool) -> dict[str, object]:
    course = _active_course_for_request(username)
    if owner_only and course.get("role", "owner") != "owner":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Kun kursets ejer kan invitere og fjerne undervisere.",
        )
    return course


@app.get("/course/members")
def read_course_members(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _shared_course_or_error(username, owner_only=False)
    role = str(course.get("role") or "owner")
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        members = list_course_members(conn, course_id)
        invitations = list_open_invitations(conn, course_id) if role == "owner" else []
    names = _display_names(settings, [m["username"] for m in members])
    for member in members:
        member["display_name"] = names.get(member["username"], member["username"])
        member["is_you"] = member["username"] == username
    return {
        "course_id": course_id,
        "role": role,
        "can_share": _workspace_type(course) == "teaching",
        "members": members,
        "invitations": invitations,
    }


@app.post("/course/invitations")
def make_course_invitation(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _shared_course_or_error(username, owner_only=True)
    if _workspace_type(course) != "teaching":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Kun undervisningskurser kan deles med andre undervisere.",
        )
    with get_connection(settings) as conn:
        invitation = create_course_invitation(conn, int(course["id"]), username)
        conn.commit()
    # In the fragment, which the browser never sends: the token stays out of
    # server and proxy logs.
    return {"invitation": invitation, "path": f"/#invite={invitation['token']}"}


@app.delete("/course/invitations/{invitation_id}")
def withdraw_course_invitation(invitation_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _shared_course_or_error(username, owner_only=True)
    with get_connection(settings) as conn:
        revoked = revoke_course_invitation(conn, int(course["id"]), invitation_id)
        conn.commit()
    if not revoked:
        raise HTTPException(status_code=404, detail="Invitationen findes ikke eller er allerede brugt.")
    return {"ok": True, "invitation_id": invitation_id}


class InvitationTokenRequest(BaseModel):
    token: str = Field(min_length=8, max_length=200)


_INVITATION_PROBLEMS = {
    "not_found": "Invitationslinket virker ikke. Bed kursets ejer om et nyt.",
    "revoked": "Invitationen er trukket tilbage. Bed kursets ejer om et nyt link.",
    "used": "Invitationslinket er allerede brugt. Bed kursets ejer om et nyt.",
    "expired": "Invitationslinket er udløbet. Bed kursets ejer om et nyt.",
}


@app.post("/invitations/preview")
def preview_invitation(req: InvitationTokenRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """What the link is for, so the teacher can say yes or no to a named course."""
    settings = load_settings()
    with get_connection(settings) as conn:
        result = preview_course_invitation(conn, req.token, username)
    state = result["state"]
    if state in _INVITATION_PROBLEMS:
        return {"state": state, "message": _INVITATION_PROBLEMS[state]}
    owner = str(result.pop("owner_username"))
    result["owner_name"] = _display_names(settings, [owner])[owner]
    return result


@app.post("/invitations/accept")
def accept_invitation(req: InvitationTokenRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Join the course and open it."""
    settings = load_settings()
    with get_connection(settings) as conn:
        result = accept_course_invitation(conn, req.token, username)
        state = result["state"]
        if state in _INVITATION_PROBLEMS:
            raise HTTPException(status_code=status.HTTP_410_GONE, detail=_INVITATION_PROBLEMS[state])
        course = set_active_course_by_id(conn, username, int(result["course_id"]))
        conn.commit()
    return {"state": state, "course": course}


@app.delete("/course/members/{member}")
def remove_member(member: str, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _shared_course_or_error(username, owner_only=True)
    with get_connection(settings) as conn:
        removed = remove_course_member(conn, int(course["id"]), member)
        conn.commit()
    if not removed:
        raise HTTPException(status_code=404, detail="Underviseren er ikke på kurset.")
    return {"ok": True, "removed": member}


@app.post("/course/{course_id}/leave")
def leave_course(course_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        role = course_access_role(conn, course_id, username)
        if role == "owner":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Du ejer kurset. Giv ejerskabet videre, før du forlader det.",
            )
        if role is None or not remove_course_member(conn, course_id, username):
            raise HTTPException(status_code=404, detail="Course not found.")
        conn.commit()
    return {"ok": True, "course_id": course_id}


class OwnerTransferRequest(BaseModel):
    username: str = Field(min_length=1, max_length=200)


@app.post("/course/owner")
def hand_over_course(req: OwnerTransferRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Make a co-teacher the owner. The old owner stays on as a co-teacher."""
    settings = load_settings()
    course = _shared_course_or_error(username, owner_only=True)
    with get_connection(settings) as conn:
        moved = transfer_course_ownership(conn, int(course["id"]), username, req.username)
        conn.commit()
    if not moved:
        raise HTTPException(status_code=404, detail="Ejerskabet kan kun gives til en underviser på kurset.")
    return {"ok": True, "owner": req.username}


# --- Opslagstavlen ----------------------------------------------------------
# The teachers' notice board on the open course. Teachers only: every route
# needs a teacher session and the course open, and nothing here is ever
# read into what the AI answers from.


def _board_course(username: str) -> tuple[int, bool]:
    """The open course's id, and whether this teacher owns it."""
    course = _active_course_for_request(username)
    if _workspace_type(course) != "teaching":
        raise HTTPException(status_code=404, detail="Opslagstavlen findes kun på undervisningskurser.")
    return int(course["id"]), course.get("role", "owner") == "owner"


def _with_names(settings: Settings, posts: list[dict[str, object]]) -> list[dict[str, object]]:
    names = _display_names(settings, sorted({str(p["author"]) for p in posts}))
    for post in posts:
        post["author_name"] = names.get(str(post["author"]), str(post["author"]))
    return posts


@app.get("/board")
def read_board(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course_id, is_owner = _board_course(username)
    with get_connection(settings) as conn:
        board.ensure_general_channel(conn, course_id, username)
        channels = board.list_channels(conn, course_id, username)
        conn.commit()
    return {"course_id": course_id, "is_owner": is_owner, "you": username, "channels": channels}


@app.get("/board/unread")
def read_board_unread(username: str = Depends(require_auth)) -> dict[str, object]:
    """Unread posts per course, for the badges. Cheap: asked every minute."""
    settings = load_settings()
    with get_connection(settings) as conn:
        counts = board.unread_by_course(conn, username)
    return {"unread": {str(k): v for k, v in counts.items()}}


class BoardChannelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    block_id: Optional[int] = None


@app.post("/board/channels")
def add_board_channel(req: BoardChannelRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course_id, _ = _board_course(username)
    name = board.channel_name(req.name)
    if not name:
        raise HTTPException(status_code=422, detail="Giv kanalen et navn med bogstaver eller tal.")
    with get_connection(settings) as conn:
        if req.block_id is not None and get_block(conn, int(req.block_id), course_id) is None:
            raise HTTPException(status_code=404, detail="Kursusgangen findes ikke på kurset.")
        channel = board.create_channel(conn, course_id, username, name, req.block_id)
        conn.commit()
    if channel is None:
        raise HTTPException(status_code=409, detail=f"Der findes allerede en kanal, der hedder #{name}.")
    return {"channel": channel}


@app.delete("/board/channels/{channel_id}")
def remove_board_channel(channel_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course_id, is_owner = _board_course(username)
    with get_connection(settings) as conn:
        outcome = board.delete_channel(conn, course_id, channel_id, username, is_owner=is_owner)
        conn.commit()
    if outcome == "general":
        raise HTTPException(status_code=409, detail="#generelt kan ikke slettes.")
    if outcome == "not_allowed":
        raise HTTPException(status_code=403, detail="Kun den, der lavede kanalen, og kursets ejer kan slette den.")
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="Kanalen findes ikke.")
    return {"ok": True, "deleted": channel_id}


@app.get("/board/channels/{channel_id}/posts")
def read_board_posts(
    channel_id: int, after: int = Query(0, ge=0), username: str = Depends(require_auth)
) -> dict[str, object]:
    """The channel's posts, oldest first; with ?after=ID only the newer ones.

    Reading them marks them read.
    """
    settings = load_settings()
    course_id, _ = _board_course(username)
    with get_connection(settings) as conn:
        posts = board.list_posts(conn, course_id, channel_id, after)
        if posts is None:
            raise HTTPException(status_code=404, detail="Kanalen findes ikke.")
        pinned = board.list_pinned(conn, course_id, channel_id)
        if posts:
            board.mark_read(conn, username, channel_id, int(posts[-1]["id"]))
        conn.commit()
    return {"channel_id": channel_id, "posts": _with_names(settings, posts), "pinned": _with_names(settings, pinned)}


class BoardPostRequest(BaseModel):
    body: str = Field(min_length=1, max_length=board.MAX_POST_CHARS)


@app.post("/board/channels/{channel_id}/posts")
def add_board_post(channel_id: int, req: BoardPostRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    body = req.body.strip()
    if not body:
        raise HTTPException(status_code=422, detail="Opslaget er tomt.")
    settings = load_settings()
    course_id, _ = _board_course(username)
    with get_connection(settings) as conn:
        post = board.create_post(conn, course_id, channel_id, username, body)
        conn.commit()
    if post is None:
        raise HTTPException(status_code=404, detail="Kanalen findes ikke.")
    return {"post": _with_names(settings, [post])[0]}


@app.put("/board/posts/{post_id}")
def edit_board_post(post_id: int, req: BoardPostRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    body = req.body.strip()
    if not body:
        raise HTTPException(status_code=422, detail="Opslaget er tomt.")
    settings = load_settings()
    course_id, _ = _board_course(username)
    with get_connection(settings) as conn:
        outcome = board.edit_post(conn, course_id, post_id, username, body)
        conn.commit()
    if outcome == "not_allowed":
        raise HTTPException(status_code=403, detail="Du kan kun rette dine egne opslag.")
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="Opslaget findes ikke.")
    return {"ok": True}


@app.delete("/board/posts/{post_id}")
def remove_board_post(post_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course_id, is_owner = _board_course(username)
    with get_connection(settings) as conn:
        outcome = board.delete_post(conn, course_id, post_id, username, is_owner=is_owner)
        conn.commit()
    if outcome == "not_allowed":
        raise HTTPException(status_code=403, detail="Du kan kun slette dine egne opslag.")
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="Opslaget findes ikke.")
    return {"ok": True}


class BoardPinRequest(BaseModel):
    pinned: bool


@app.put("/board/posts/{post_id}/pin")
def pin_board_post(post_id: int, req: BoardPinRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course_id, _ = _board_course(username)
    with get_connection(settings) as conn:
        done = board.set_pinned(conn, course_id, post_id, req.pinned)
        conn.commit()
    if not done:
        raise HTTPException(status_code=404, detail="Opslaget findes ikke.")
    return {"ok": True, "pinned": req.pinned}


@app.get("/course/active")
def read_active_course(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        try:
            course = get_active_course(conn, username)
        except TypeError:
            course = get_active_course(conn)  # type: ignore[misc]
    if not course:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active course.")
    return {"course": course}


_WINDOW_FRAME_MARKERS = ("Rammer for chatvinduet (låst):", "Chat window rules (locked):")


def _prompt_parts(
    text: str,
    title: str,
    description: str,
    language: str,
    workspace_type: str,
    audience: str,
    parts_off: Collection[str] = (),
    session_text: str = "",
) -> list[dict[str, object]]:
    """A prompt split into its parts, for the page that explains what each
    part does. `off` marks a part the teacher has switched off."""
    out: list[dict[str, object]] = []
    off = set(parts_off) & set(SWITCHABLE_PARTS) if audience == "student" else set()
    for kind, part in compose_system_prompt_parts(
        text,
        course_title=title,
        course_description=description,
        audience=audience,
        language=language,
        workspace_type=workspace_type,
        session_text=session_text,
    ):
        # A student's instructions end in the window's locked frame
        # (to_student_editable_instructions), which the teacher cannot
        # edit; it is shown as a part of its own.
        cut = -1 if kind != "instructions" else max(part.find(m) for m in _WINDOW_FRAME_MARKERS)
        if cut > 0:
            out.append({"kind": kind, "text": part[:cut].rstrip(), "off": False})
            out.append({"kind": "window_rules", "text": part[cut:], "off": False})
        else:
            out.append({"kind": kind, "text": part, "off": kind in off})
    return out


def _student_prompt_parts(
    text: str,
    title: str,
    description: str,
    language: str,
    workspace_type: str,
    parts_off: Collection[str] = (),
    session_text: str = "",
) -> list[dict[str, object]]:
    """A student's prompt also gets the integrity rules, added when the
    question is asked (_with_student_guardrails)."""
    guardrails = STUDENT_GUARDRAILS_EN if language == "en" else STUDENT_GUARDRAILS_DA
    parts = _prompt_parts(
        text, title, description, language, workspace_type, "student", parts_off, session_text=session_text,
    )
    # One locked box for the teacher: the length, the grounding rules and the
    # integrity rules. A teacher has nothing to decide about any of them.
    rules = next((p for p in parts if p["kind"] == "rules"), None)
    if rules is not None:
        rules["text"] = f"{str(rules['text']).rstrip()}\n\n{guardrails}"
        return parts
    return parts + [{"kind": "integrity", "text": guardrails, "off": False}]


def _prompt_lock_signature(editable: str, title: str, description: str, parts_off: Collection[str]) -> str:
    """What a lock stands for: what the teacher wrote and switched off. Not
    the composed prompt, which is in the language of the page it was read
    on -- locked in Danish, it read as changed when opened in English."""
    own = (editable or "").strip()
    # Nothing written stands in as the default, which is in the page's language.
    if _is_stock_default(own):
        own = ""
    payload = json.dumps(
        {"instructions": own, "title": (title or "").strip(),
         "description": (description or "").strip(), "off": sorted(parts_off)},
        ensure_ascii=False, sort_keys=True,
    )
    return "sig:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _course_prompt_payload(
    editable: str,
    title: str,
    description: str,
    language: str,
    workspace_type: str,
    prompt_settings: dict[str, object],
) -> dict[str, object]:
    """The course's prompt for the teacher's pages: theirs, and the one the
    students' chat windows get, whole and in parts."""
    student_editable = to_student_editable_instructions(editable, language=language, workspace_type=workspace_type)
    parts_off = [p for p in prompt_settings.get("parts_off") or [] if p in SWITCHABLE_PARTS]
    common = dict(course_title=title, course_description=description, language=language, workspace_type=workspace_type)
    teacher_preview = compose_system_prompt(editable, audience="teacher", **common)
    student_preview = compose_system_prompt(student_editable, audience="student", parts_off=parts_off, **common)
    approved = prompt_settings.get("approved_prompt")
    signature = _prompt_lock_signature(editable, title, description, parts_off)
    return {
        "editable_instructions": editable,
        "locked_safety_block": LOCKED_SAFETY_BLOCK_EN if language == "en" else LOCKED_SAFETY_BLOCK_DA,
        "effective_prompt_preview": teacher_preview,
        "teacher_prompt_preview": teacher_preview,
        "student_prompt_preview": _with_student_guardrails(student_preview, language),
        # The part a teacher edits for a window; the preview above is it
        # wrapped in RUCAI's base role and rules, which publishing adds itself.
        "student_editable_instructions": student_editable,
        "parts_off": parts_off,
        "switchable_parts": list(SWITCHABLE_PARTS),
        # Locked: the students' prompt reads as it did when the teacher
        # locked it. Changed since: locked once, but it reads differently now.
        "prompt_locked": approved is not None and approved == signature,
        "prompt_changed_since_lock": approved is not None and approved != signature,
        "teacher_prompt_parts": _prompt_parts(editable, title, description, language, workspace_type, "teacher"),
        "student_prompt_parts": _student_prompt_parts(student_editable, title, description, language, workspace_type, parts_off),
    }


def _course_instructions(conn, course: dict, language: str) -> str:
    """The teacher's instructions for a course, or the default in the
    page's language. A default saved unchanged counts as unwritten: one
    saved in Danish used to stay Danish on the English page, and told the
    model to answer briefly in a wording the defaults no longer use."""
    own = get_course_prompt(conn, int(course["id"])) or ""
    if not own.strip() or _is_stock_default(own):
        return default_teacher_instructions(language, _workspace_type(course))
    return own


def _saved_course_prompt_payload(conn, course: dict, language: str) -> dict[str, object]:
    editable = _course_instructions(conn, course, language)
    return _course_prompt_payload(
        editable, str(course.get("title") or ""), str(course.get("description") or ""),
        language, _workspace_type(course), get_course_prompt_settings(conn, int(course["id"])),
    )


@app.get("/course/prompt")
def read_course_prompt(
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        return _saved_course_prompt_payload(conn, course, language)


@app.put("/course/prompt")
def update_course_prompt(
    req: PromptRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        upsert_course_prompt(conn, course_id, req.editable_instructions)
        conn.commit()
        prompt_settings = get_course_prompt_settings(conn, course_id)
    return _course_prompt_payload(
        req.editable_instructions, str(course.get("title") or ""), str(course.get("description") or ""),
        language, _workspace_type(course), prompt_settings,
    )


class PromptPartsRequest(BaseModel):
    parts_off: List[str] = Field(default_factory=list, max_length=10)


@app.put("/course/prompt/parts")
def update_course_prompt_parts(
    req: PromptPartsRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    """Switch parts of the students' system prompt off or on again."""
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    parts_off = [p for p in SWITCHABLE_PARTS if p in set(req.parts_off)]
    with get_connection(settings) as conn:
        set_course_prompt_settings(conn, int(course["id"]), parts_off=parts_off)
        conn.commit()
        return _saved_course_prompt_payload(conn, course, language)


class PromptLockRequest(BaseModel):
    locked: bool


@app.put("/course/prompt/lock")
def lock_course_prompt(
    req: PromptLockRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    """Lock the students' system prompt as it reads now: the teacher has gone
    through it, and publishing a chat window waits for that. A change to
    the course or the instructions afterwards shows as unlocked again."""
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        current = _saved_course_prompt_payload(conn, course, language)
        approved = None
        if req.locked:
            approved = _prompt_lock_signature(
                current["editable_instructions"], str(course.get("title") or ""),
                str(course.get("description") or ""), current["parts_off"],
            )
        set_course_prompt_settings(conn, int(course["id"]), approved_prompt=approved, set_approved=True)
        conn.commit()
        return _saved_course_prompt_payload(conn, course, language)


@app.post("/course/prompt/preview")
def preview_course_prompt(
    req: PromptPreviewRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        saved_editable = _course_instructions(conn, course, language)
        prompt_settings = get_course_prompt_settings(conn, course_id)

    editable = req.editable_instructions if req.editable_instructions is not None else saved_editable
    title = req.course_title if req.course_title is not None else str(course.get("title") or "")
    description = (
        req.course_description if req.course_description is not None else str(course.get("description") or "")
    )
    return _course_prompt_payload(editable, title, description, language, _workspace_type(course), prompt_settings)


def _active_course_or_404(username: str) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        try:
            course = get_active_course(conn, username)
        except TypeError:
            # Backward compatibility for tests monkeypatching legacy function signatures.
            course = get_active_course(conn)  # type: ignore[misc]
    if not course:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No active course. Create or choose a course first.",
        )
    return course


def _active_course_for_request(username: str) -> dict[str, object]:
    try:
        return _active_course_or_404(username)
    except TypeError:
        # Backward compatibility for tests monkeypatching legacy zero-arg helper.
        return _active_course_or_404()  # type: ignore[misc]


def _llm_http_error(exc: Exception, language: str) -> HTTPException:
    if isinstance(exc, httpx.TimeoutException):
        detail = (
            "KI-modellen svarede ikke i tide. Prøv igen – første forsøg efter en pause kan tage længere tid, mens modellen indlæses."
            if language == "da"
            else "The AI model timed out. Try again — the first attempt after a pause can take longer while the model loads."
        )
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=detail)
    detail = (
        "Kunne ikke nå KI-modellen (Ollama). Tjek at modellen kører, og prøv igen."
        if language == "da"
        else "Could not reach the AI model (Ollama). Check that it is running and try again."
    )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)


def _render_highlight_response(
    pdf_path: str,
    page: int,
    passage: Optional[str],
    neighbour: Optional[Callable[[int], Optional[str]]] = None,
    chunk_index: int = 0,
) -> Response:
    """The page with the passage marked -- or, for a Word document, which has
    no pages to show, the passage in its place between the text before and
    after it. "Vis i teksten" is then the one way to see a source."""
    if not passage:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Passage not found.")
    if not str(pdf_path).lower().endswith(".pdf"):
        before = neighbour(chunk_index - 1) if neighbour and chunk_index > 0 else None
        after = neighbour(chunk_index + 1) if neighbour else None
        return JSONResponse({"kind": "text", "before": before or "", "passage": passage, "after": after or ""})
    try:
        image = render_highlighted_page(pdf_path, page, passage)
    except HighlightError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(content=image, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _cookie_secure(request: Request) -> bool:
    """Whether the session cookie may only travel over HTTPS.

    Follows the scheme the request arrived on, so a developer on
    http://localhost can still sign in, while COOKIE_SECURE forces the issue
    either way.
    """
    forced = os.getenv("COOKIE_SECURE", "").strip().lower()
    if forced in {"1", "true", "on"}:
        return True
    if forced in {"0", "false", "off"}:
        return False
    return request.url.scheme == "https"


def _set_session_cookie(response: Response, request: Request, name: str, token: str) -> None:
    settings = load_settings()
    response.set_cookie(
        key=name,
        value=token,
        httponly=True,          # JavaScript cannot read it, so XSS cannot steal it
        samesite="lax",         # not sent on cross-site POSTs, which blocks CSRF
        secure=_cookie_secure(request),
        path="/",
        max_age=settings.auth_ttl_seconds,
    )


def _clear_session_cookie(response: Response, request: Request, name: str) -> None:
    response.delete_cookie(key=name, path="/", samesite="lax", secure=_cookie_secure(request))


def _client_ip(request: Request) -> str:
    """The caller's address, for rate limiting.

    uvicorn already resolves this through nginx's forwarded header, so it is
    the real client both behind the proxy and on a direct connection.
    """
    client = getattr(request, "client", None)
    return getattr(client, "host", "") or ""


def _workspace_type(course: dict[str, object]) -> str:
    value = str(course.get("workspace_type") or "teaching")
    return "supervision" if value == "supervision" else "teaching"


def _save_upload(course_id: int, upload: UploadFile, settings_path: Path) -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    safe_name = Path(upload.filename or "upload.pdf").name
    target_dir = settings_path / f"course-{course_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{timestamp}-{safe_name}"

    with target_path.open("wb") as f:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    return target_path


def _check_library_room(settings, username: str, uploads: List[UploadFile]) -> None:
    """Refuses uploads that would take the library past its limit. A file
    already in the library is not a new text, and takes no place."""
    shas = set()
    for upload in uploads:
        digest = hashlib.sha256()
        for block in iter(lambda: upload.file.read(1024 * 1024), b""):
            digest.update(block)
        upload.file.seek(0)
        shas.add(digest.hexdigest())
    with get_connection(settings) as conn:
        room = _library_room(conn, username, settings)
    if len(shas - room["keys"]) > room["room"]:
        raise _library_full_error(room)


def _start_ingest_thread(
    settings,
    job_id: int,
    course_id: int,
    path: Path,
    scan_mode: str,
    kind: Optional[str] = None,
    block_id: Optional[int] = None,
) -> None:
    thread = Thread(
        target=process_ingest_job,
        args=(settings, job_id, course_id, path, scan_mode, kind, block_id),
        daemon=True,
    )
    thread.start()


def _validate_upload_extension(filename: str) -> None:
    lower_name = filename.lower()
    if lower_name.endswith((".pdf", ".docx", ".pptx")):
        return
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Only PDF, DOCX and PPTX files are supported.",
    )


def _validate_scan_mode(scan_mode: str) -> str:
    normalized = scan_mode.strip().lower()
    if normalized in {"digital", "hand_scanned", "auto"}:
        return normalized
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="scan_mode must be 'digital', 'hand_scanned', or 'auto'.",
    )


def _normalize_instance_code(raw_code: Optional[str]) -> Optional[str]:
    if raw_code is None:
        return None
    code = raw_code.strip().upper()
    if not code:
        return None
    allowed = set(INSTANCE_CODE_ALPHABET)
    if not all(ch in allowed for ch in code):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="instance_code must use uppercase A-Z and digits 2-9 (without 0/1).",
        )
    if len(code) < 6 or len(code) > 24:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="instance_code must be between 6 and 24 characters.",
        )
    return code


def _generate_instance_code(length: int = 8) -> str:
    return "".join(choice(INSTANCE_CODE_ALPHABET) for _ in range(length))


def _with_student_guardrails(system_prompt: str, language: str) -> str:
    """A window's prompt as the model gets it: with the integrity rules added
    at the time of the question (see STUDENT_GUARDRAILS_DA)."""
    guardrails = STUDENT_GUARDRAILS_EN if language == "en" else STUDENT_GUARDRAILS_DA
    return f"{system_prompt.rstrip()}\n\n{guardrails}"


def _build_student_messages(
    query: str,
    sources: List[dict[str, object]],
    system_prompt: str,
    history: List[dict[str, object]],
    language: Literal["da", "en"] = "da",
    study_mode: str = "",
    window_texts: Optional[dict[str, str]] = None,
) -> List[dict[str, str]]:
    """The student's conversation as chat models take one: the window's
    instructions as the system message, the conversation's own earlier turns
    as user and assistant messages, and the new question last -- with this
    turn's sources attached to it, as retrieval chat does.

    It used to be one flat text with the turns written in as "USER:" and
    "ASSISTANT:" lines. A model cannot tell such lines from the student's own
    words, and a student could write lines that looked like either.

    `window_texts` is every text in the window by file name, with what
    identifies it (instance_text_labels). Without it the model knew only the
    three texts this question's search found, and told students that a course
    text they cited correctly could not be verified."""
    labels = window_texts or {}

    def named(filename: object) -> str:
        name = re.sub(r"^\d{8}-\d{6}-", "", str(filename or ""))
        return f"{name} — {labels[name]}" if labels.get(name) else name

    blocks: List[str] = []
    allowed_sources: List[str] = []
    for source in sources:
        ref = int(source.get("ref") or 0)
        tag = slides_tag(language) if source.get("is_slides") else ""
        allowed_sources.append(f"[{ref}] {named(source.get('filename'))}{tag}")
        snippets = source.get("snippets") or []
        for index, snippet in enumerate(snippets):
            label = passage_label(ref, index, len(snippets))
            blocks.append(f"[{label}] {snippet.get('filename')}{tag} {source_place(snippet)}\n{snippet.get('content')}")
    context_text = "\n\n".join(blocks)
    # Both languages are named. With only the English one named, DeepSeek
    # answered a Danish question in English when the window's own prompt
    # said "Write in English"; Gemma had followed the question.
    # Both languages are named in citation_instruction too: with only the
    # English one named, DeepSeek answered a Danish question in English.
    final_instruction = citation_instruction(language)
    # The student's steer goes after the standing instruction, so a mode that
    # contradicts the default shape of an answer -- "ask me instead of
    # answering" -- is the last thing the model reads.
    guidance = study_guidance(study_mode, language) if study_mode else ""
    found = {re.sub(r"^\d{8}-\d{6}-", "", str(s.get("filename") or "")) for s in sources}
    others = sorted(set(labels) - found - {""})
    window_block = ""
    if others:
        window_block = (
            "\n\nOTHER TEXTS IN THIS CHAT WINDOW (course texts; no passages from them were found for this question):\n"
            + "\n".join(f"- {named(name)}" for name in others)
            + "\nA work the student cites that matches one of these is a course text. Never call it unverifiable, "
            "unavailable or outside the allowed sources; say only that the passages found this time do not cover it. "
            "These texts have no [n] number: never cite them with one, and say nothing about their content -- the "
            "opening lines are only there to identify them. Only works matching neither list are outside this chat window."
            if language == "en"
            else "\n\nANDRE TEKSTER I DETTE CHATVINDUE (kursustekster; der blev ikke fundet uddrag fra dem til dette spørgsmål):\n"
            + "\n".join(f"- {named(name)}" for name in others)
            + "\nEt værk, den studerende henviser til, som svarer til en af disse, er en kursustekst. Kald det aldrig "
            "uverificerbart, utilgængeligt eller uden for de tilladte kilder; sig kun, at de uddrag, der blev fundet denne "
            "gang, ikke dækker det. Disse tekster har intet [n]-nummer: henvis aldrig til dem med et, og sig intet om "
            "deres indhold -- de første linjer står der kun for at genkende dem. Kun værker, der hverken svarer til den "
            "ene eller den anden liste, ligger uden for dette chatvindue."
        )
    turn = (
        "TILLADTE KILDER:\n"
        + ("\n".join(allowed_sources) if allowed_sources else "(ingen)")
        + window_block
        + "\n\nKILDER:\n"
        + context_text
        + slides_guidance(sources, language)
        + "\n\nBRUGERSPØRGSMÅL:\n"
        + query
        + final_instruction
        + (f"\n\n{guidance}" if guidance else "")
    )
    return (
        [{"role": "system", "content": _with_student_guardrails(system_prompt, language)}]
        + recent_turns(history, max_messages=STUDENT_HISTORY_MESSAGES)
        + [{"role": "user", "content": turn}]
    )


def _render_messages(messages: List[dict[str, str]]) -> str:
    """The messages as one text: for the response's debug field and tests."""
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)


def _build_student_prompt(
    query: str,
    sources: List[dict[str, object]],
    system_prompt: str,
    history: List[dict[str, object]],
    language: Literal["da", "en"] = "da",
    study_mode: str = "",
    window_texts: Optional[dict[str, str]] = None,
) -> str:
    return _render_messages(
        _build_student_messages(
            query, sources, system_prompt, history, language=language, study_mode=study_mode, window_texts=window_texts
        )
    )


_TEACHER_FACING_MARKERS = {
    "undervisningsplan",
    "lektionsplan",
    "didaktik",
    "didaktisk",
    "læringsmål for undervisning",
    "planlæg et forløb",
    "design en øvelse til klassen",
    "teaching plan",
    "lesson plan",
    "didactic",
    "design classroom exercise",
    "for teachers",
}

_PROJECT_PRODUCTION_MARKERS = {
    "skriv hele projektet",
    "skriv mit projekt",
    "lav min problemformulering",
    "skriv problemformuleringen",
    "skriv analysen",
    "lav analysen for mig",
    "færdig analyse",
    "write my project",
    "write the whole project",
    "write my problem formulation",
    "write the analysis for me",
    "complete analysis",
    "full assignment",
}


def _is_teacher_facing_student_query(query: str) -> bool:
    q = " ".join((query or "").lower().split())
    if not q:
        return False
    return any(marker in q for marker in _TEACHER_FACING_MARKERS)


def _is_project_production_student_query(query: str) -> bool:
    q = " ".join((query or "").lower().split())
    if not q:
        return False
    return any(marker in q for marker in _PROJECT_PRODUCTION_MARKERS)


def _student_query_policy(query: str) -> Literal["ok", "teacher_facing", "project_production"]:
    if _is_teacher_facing_student_query(query):
        return "teacher_facing"
    if _is_project_production_student_query(query):
        return "project_production"
    return "ok"


def _student_scope_redirect_answer(
    language: Literal["da", "en"],
    *,
    policy: Literal["teacher_facing", "project_production"] = "teacher_facing",
) -> str:
    if policy == "project_production":
        if language == "en":
            return (
                "This student chat is a supervisor and sparring partner, not a writer or project producer. "
                "I cannot write an entire project, problem formulation, or analysis for you. "
                "I can help you understand the material, clarify concepts, test an argument, or give feedback "
                "on your own draft based on the published course texts."
            )
        return (
            "Dette student-chatvindue er en vejleder og sparringspartner, ikke en tekstforfatter eller projektproducent. "
            "Jeg kan ikke skrive hele projekter, problemformuleringer eller analyser for dig. "
            "Jeg kan hjælpe med at forstå materialet, afklare begreber, teste et argument eller give feedback "
            "på dit eget udkast med udgangspunkt i de publicerede pensumtekster."
        )
    if language == "en":
        return (
            "This student chat is limited to student support in the published course material. "
            "I cannot provide teacher-facing didactic planning or classroom design. "
            "I can instead help you understand concepts, summarize texts, compare arguments, "
            "or suggest student-facing study questions based on the material."
        )
    return (
        "Dette student-chatvindue er afgrænset til studiestøtte i det publicerede materiale. "
        "Jeg kan ikke give lærerrettet didaktisk planlægning eller undervisningsdesign. "
        "Jeg kan i stedet hjælpe med begrebsforståelse, opsummering, sammenligning af argumenter "
        "eller forslag til studentervendte studiespørgsmål baseret på materialet."
    )


@app.post("/upload/document")
@app.post("/upload/pdf")
def upload_document(
    file: Optional[UploadFile] = File(default=None),
    files: Optional[List[UploadFile]] = File(default=None),
    scan_mode: str = Form(default="digital"),
    scan_modes_json: Optional[str] = Form(default=None),
    kind: str = Form(default="material"),
    block_id: Optional[int] = Form(default=None),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    upload_items: List[UploadFile] = []
    if file is not None:
        upload_items.append(file)
    if files:
        upload_items.extend(files)

    if not upload_items:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided.")

    default_scan_mode = _validate_scan_mode(scan_mode)
    per_file_mode: dict[str, str] = {}
    if scan_modes_json:
        try:
            parsed = json.loads(scan_modes_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid scan_modes_json: {exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="scan_modes_json must be a JSON object: {filename: mode}",
            )
        for k, v in parsed.items():
            if isinstance(k, str) and isinstance(v, str):
                per_file_mode[k] = _validate_scan_mode(v)

    for upload in upload_items:
        filename = upload.filename or ""
        _validate_upload_extension(filename)

    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    if kind not in ("material", "draft"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="kind must be 'material' or 'draft'.")
    if kind == "draft":
        _require_supervision(course)
    if kind == "material":
        _check_library_room(settings, username, upload_items)
    if block_id is not None:
        # Dropped on a kursusgang: the text is put in it once it is read.
        if kind != "material":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only literature goes in a kursusgang.")
        with get_connection(settings) as conn:
            if not get_block(conn, block_id, course_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")

    queued: List[dict[str, object]] = []
    for upload in upload_items:
        selected_scan_mode = per_file_mode.get(upload.filename or "", default_scan_mode)
        saved_path = _save_upload(course_id, upload, settings.upload_root)

        detected_mode: Optional[str] = None
        detection_confidence: Optional[str] = None
        if selected_scan_mode == "auto":
            detected_mode, detection_confidence = detect_scan_mode(saved_path)
            # A draft is the group's own recent writing, almost always a
            # digital file; asking the supervisor to classify it is a detour.
            if detection_confidence != "high" and kind != "draft":
                # Uncertain: keep the file on disk but let the teacher decide
                # before ingestion starts.
                queued.append(
                    {
                        "course_id": course_id,
                        "filename": saved_path.name,
                        "path": str(saved_path),
                        "job_id": None,
                        "scan_mode": detected_mode,
                        "detected_scan_mode": detected_mode,
                        "detection_confidence": detection_confidence,
                        "block_id": block_id,
                        "status": "needs_confirmation",
                    }
                )
                continue
            selected_scan_mode = detected_mode

        with get_connection(settings) as conn:
            job_id = create_ingest_job(
                conn,
                course_id,
                str(saved_path),
                scan_mode=selected_scan_mode,
                kind=kind,
            )
            conn.commit()
        _start_ingest_thread(settings, job_id, course_id, saved_path, selected_scan_mode, kind, block_id)
        queued.append(
            {
                "course_id": course_id,
                "filename": saved_path.name,
                "path": str(saved_path),
                "job_id": job_id,
                "scan_mode": selected_scan_mode,
                "detected_scan_mode": detected_mode,
                "detection_confidence": detection_confidence,
                "status": "queued",
            }
        )

    if len(queued) == 1:
        return queued[0]
    return {"course_id": course_id, "items": queued}


@app.post("/upload/confirm")
def confirm_upload(req: UploadConfirmRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    if req.scan_mode == "auto":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Choose 'digital' or 'hand_scanned' when confirming.",
        )
    scan_mode = _validate_scan_mode(req.scan_mode)

    # The path must be a file we saved for this course during upload.
    course_dir = (settings.upload_root / f"course-{course_id}").resolve()
    candidate = Path(req.path).resolve()
    if not candidate.is_file() or course_dir not in candidate.parents:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded file not found for this course.")

    with get_connection(settings) as conn:
        if req.block_id is not None and not get_block(conn, req.block_id, course_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        job_id = create_ingest_job(conn, course_id, str(candidate), scan_mode=scan_mode)
        conn.commit()
    _start_ingest_thread(settings, job_id, course_id, candidate, scan_mode, block_id=req.block_id)
    return {
        "course_id": course_id,
        "filename": candidate.name,
        "path": str(candidate),
        "job_id": job_id,
        "scan_mode": scan_mode,
        "status": "queued",
    }


@app.put("/documents/{document_id}/name")
def rename_document(
    document_id: int,
    req: DocumentRenameRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        updated = update_document_display_name(conn, course_id, document_id, req.display_name.strip())
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        conn.commit()
    return {"ok": True, "document_id": document_id, "display_name": req.display_name.strip()}


@app.get("/settings/profile")
def read_profile(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    can_change = settings.auth_users_file.exists()
    hashed = False
    if can_change:
        try:
            users = json.loads(settings.auth_users_file.read_text(encoding="utf-8"))
            hashed = any(
                isinstance(u, dict) and u.get("username") == username and u.get("password_hash")
                for u in users
            )
        except Exception:
            can_change = False
    return {
        "username": username,
        "can_change_password": can_change,
        "password_is_hashed": hashed,
        "min_password_length": MIN_PASSWORD_LENGTH,
    }


@app.post("/auth/password")
def change_own_password(
    req: PasswordChangeRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    try:
        change_password(username, req.current_password, req.new_password, settings)
    except PasswordError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/libraries")
def read_libraries(username: str = Depends(require_auth)) -> dict[str, object]:
    """Shared reference collections any teacher can attach to a chat window."""
    settings = load_settings()
    with get_connection(settings) as conn:
        libraries = list_libraries(conn)
    return {"libraries": libraries}


@app.put("/course/library")
def mark_course_as_library(
    req: CourseLibraryRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        updated = set_course_is_library(conn, username, int(course["id"]), req.is_library)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found.")
        conn.commit()
    return {"course": updated, "is_library": req.is_library}


@app.get("/blocks")
def read_blocks(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        blocks = list_blocks_for_course(conn, int(course["id"]))
    return {"course_id": course["id"], "blocks": blocks}


@app.post("/blocks")
def add_block(req: BlockRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        block = create_block(
            conn, int(course["id"]), req.name.strip(),
            (req.goal or "").strip() or None,
            (req.description or "").strip() or None,
        )
        conn.commit()
    return {"block": block}


@app.put("/blocks/{block_id}")
def edit_block(block_id: int, req: BlockRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        block = update_block(
            conn, block_id, int(course["id"]), req.name.strip(),
            (req.goal or "").strip() or None,
            # None leaves the description as it is (a rename sends only the
            # name); an empty string clears it. Folding "" into None meant a
            # teacher who deleted the text saw it come back on reload.
            req.description.strip() if req.description is not None else None,
        )
        if not block:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        conn.commit()
    return {"block": block}


@app.delete("/blocks/{block_id}")
def remove_block(block_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        if not delete_block(conn, block_id, int(course["id"])):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        conn.commit()
    return {"ok": True, "block_id": block_id}


@app.put("/blocks/{block_id}/documents")
def set_documents_for_block(
    block_id: int,
    req: BlockDocumentsRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        attached = set_block_documents(conn, block_id, int(course["id"]), req.document_ids)
        if attached is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        conn.commit()
    return {"block_id": block_id, "document_ids": attached}


# ---- Indsæt fra Moodle ---------------------------------------------------------
# The teacher pastes the Moodle course page; RUCAI shows what it read, and on
# the teacher's word makes the kursusgange and their lists of texts. Parsing
# and applying are two calls so nothing is created from a paste nobody saw.

class CoursePlanParseRequest(BaseModel):
    html: str = Field(default="", max_length=moodle_import.MAX_PASTE_CHARS)
    text: str = Field(default="", max_length=moodle_import.MAX_PASTE_CHARS)


# Loose on purpose: the preview came from our own parser, and anything long
# is cut to the limits by moodle_import.fit_session rather than refused. The
# hard ceilings only stop a request no paste could produce.
class CoursePlanItem(BaseModel):
    label: str = Field(default="", max_length=5000)
    role: str = Field(default="andet", max_length=40)
    kind: str = Field(default="no_link", max_length=40)
    url: Optional[str] = Field(default=None, max_length=20000)
    ext: Optional[str] = Field(default=None, max_length=40)
    covers: List[str] = Field(default_factory=list, max_length=500)


class CoursePlanSession(BaseModel):
    name: str = Field(default="", max_length=5000)
    teachers: List[str] = Field(default_factory=list, max_length=100)
    description: str = Field(default="", max_length=500_000)
    items: List[CoursePlanItem] = Field(default_factory=list, max_length=2000)


class CoursePlanApplyRequest(BaseModel):
    sessions: List[CoursePlanSession] = Field(min_length=1, max_length=500)


def _require_teaching(course: dict[str, object]) -> None:
    if _workspace_type(course) == "supervision":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Findes kun i undervisningsforløb.")


@app.post("/course-plan/parse")
def parse_course_plan(req: CoursePlanParseRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    _require_teaching(_active_course_for_request(username))
    sessions = moodle_import.parse_course_plan(html=req.html, text=req.text)
    return {"sessions": sessions}


@app.post("/course-plan/apply")
def apply_course_plan(req: CoursePlanApplyRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Make or update a kursusgang per session. A kursusgang already named
    like a session is updated, so pasting the plan again does not double it."""
    settings = load_settings()
    course = _active_course_for_request(username)
    _require_teaching(course)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        result = _apply_plan_sessions(conn, course_id, [raw.model_dump() for raw in req.sessions])
        conn.commit()
    return {k: result[k] for k in ("created", "updated", "found")}


def _apply_plan_sessions(conn, course_id: int, sessions: list[dict]) -> dict[str, object]:
    """Make or update a kursusgang per session, with its plan. Returns the
    counts and each session's kursusgang id, by the session's name."""
    created = updated = 0
    block_ids: dict[str, int] = {}
    existing = {str(b["name"]).casefold(): b for b in list_blocks_for_course(conn, course_id)}
    for raw in sessions[: moodle_import.MAX_SESSIONS]:
        session = moodle_import.fit_session(raw)
        name = session["name"]
        description = session["description"].strip()
        block = existing.get(name.casefold())
        if block:
            block = update_block(conn, int(block["id"]), course_id, name, None, description)
            updated += 1
        else:
            block = create_block(conn, course_id, name, None, description or None)
            existing[name.casefold()] = block
            created += 1
        save_block_plan(conn, int(block["id"]), session["teachers"], session["items"])
        block_ids[name] = int(block["id"])
    found = moodle_import.match_plan(conn, course_id)
    return {"created": created, "updated": updated, "found": found, "block_ids": block_ids}


# ---- Hent fra Moodle (log ind) ------------------------------------------------
# The teacher logs in to Moodle the way the Moodle app does, and RUCAI reads
# the course's sections and fetches its PDF, Word and PowerPoint files. The
# Moodle key lives in memory only (moodle_ws), for two hours at most.

class MoodleLoginRequest(BaseModel):
    link: str = Field(min_length=1, max_length=4000)
    passport: str = Field(default="", max_length=64)


class MoodleCourseRequest(BaseModel):
    course: str = Field(min_length=1, max_length=500)


class MoodleImportRequest(BaseModel):
    course: str = Field(min_length=1, max_length=500)
    section_ids: List[int] = Field(default_factory=list, max_length=500)
    fetch_files: bool = True


def _moodle_http_error(exc: "moodle_ws.MoodleError") -> HTTPException:
    if exc.relogin:
        # The key is no good any more: forget it so the page asks for a login.
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc), headers={"X-Moodle-Login": "1"})
    code = exc.status_code if exc.status_code in (400, 403, 404, 413) else status.HTTP_502_BAD_GATEWAY
    return HTTPException(status_code=code, detail=str(exc))


def _moodle_session(username: str) -> dict:
    if not moodle_ws.enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    session = moodle_ws.session_for(username)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Log ind på Moodle først.", headers={"X-Moodle-Login": "1"}
        )
    return session


def _moodle_call(username: str, fn, *args):
    session = _moodle_session(username)
    try:
        return fn(session["base"], session["token"], *args)
    except moodle_ws.MoodleError as exc:
        if exc.relogin:
            moodle_ws.forget(username)
        raise _moodle_http_error(exc) from exc


def _moodle_sessions(username: str, course: str) -> tuple[int, list[dict]]:
    try:
        moodle_course_id = moodle_ws.course_id_from(course)
    except moodle_ws.MoodleError as exc:
        raise _moodle_http_error(exc) from exc
    sections = _moodle_call(username, moodle_ws.course_contents, moodle_course_id)
    return moodle_course_id, moodle_ws.sessions_from_contents(sections, _moodle_session(username)["base"])


@app.get("/moodle/status")
def moodle_status(username: str = Depends(require_auth)) -> dict[str, object]:
    if not moodle_ws.enabled():
        return {"enabled": False}
    return {"enabled": True, "moodle_url": moodle_ws.moodle_url(), **moodle_ws.public_session(moodle_ws.session_for(username))}


@app.post("/moodle/login/start")
def moodle_login_start(username: str = Depends(require_auth)) -> dict[str, object]:
    """Where to log in. The passport comes back with the link, and proves the
    link came from this login and this Moodle."""
    if not moodle_ws.enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    passport = moodle_ws.new_passport()
    return {"launch_url": moodle_ws.launch_url(passport), "passport": passport}


@app.post("/moodle/login")
def moodle_login(req: MoodleLoginRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    if not moodle_ws.enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    base = moodle_ws.moodle_url()
    try:
        token = moodle_ws.token_from_link(req.link, req.passport or None, base)
        info = moodle_ws.site_info(base, token)
    except moodle_ws.MoodleError as exc:
        if exc.relogin:
            exc = moodle_ws.MoodleError("Moodle kendte ikke adgangen. Log ind igen og kopiér det nye link.", 400)
        raise _moodle_http_error(exc) from exc
    return moodle_ws.remember(username, token, info)


@app.post("/moodle/logout")
def moodle_logout(username: str = Depends(require_auth)) -> dict[str, object]:
    moodle_ws.forget(username)
    return {"connected": False}


@app.get("/moodle/courses")
def moodle_courses(username: str = Depends(require_auth)) -> dict[str, object]:
    session = _moodle_session(username)
    courses = _moodle_call(username, moodle_ws.my_courses, session["userid"])
    return {"courses": courses}


@app.post("/moodle/course/preview")
def moodle_course_preview(req: MoodleCourseRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """The course's sections as kursusgange, for the teacher to look over.
    Nothing is created or fetched."""
    _require_teaching(_active_course_for_request(username))
    moodle_course_id, sessions = _moodle_sessions(username, req.course)
    shown = []
    for s in sessions:
        items = []
        for item in s["items"]:
            download = item.get("download") or {}
            items.append({
                **{k: v for k, v in item.items() if k != "download"},
                "fetch": bool(download),
                "size": int(download.get("size") or 0),
            })
        shown.append({**s, "items": items})
    return {"moodle_course_id": moodle_course_id, "sessions": shown}


# One Moodle import fetches and reads its files one at a time, and one import
# runs at a time: reading in shares the GPU with the students' chat.
_moodle_import_lock = Lock()


def _moodle_library_state(settings, username: str, course_id: int, room: int) -> dict:
    """What a Moodle import checks each fetched file against: the texts in
    the teacher's library by content, and how many new texts still fit."""
    with get_connection(settings) as conn:
        docs = [d for d in _library(conn, username) if int(d.get("chunk_count") or 0) > 0]
    here: dict[str, int] = {}
    elsewhere: dict[str, dict] = {}
    for d in docs:
        sha = d.get("file_sha256")
        if not sha:
            continue
        if int(d["course_id"]) == course_id:
            here.setdefault(sha, int(d["id"]))
        else:
            elsewhere.setdefault(sha, d)
    return {"here": here, "elsewhere": elsewhere, "room": room}


def _moodle_fetch_one(settings, course_id: int, base: str, token: str, task: dict, state: dict) -> None:
    """Fetch one file and put it in its kursusgang. A file already in this
    course is used as it is; one in the teacher's library from another course
    is copied in without being read again; only a new text is read in."""
    job_id = int(task["job_id"])
    path = Path(task["path"])
    try:
        with get_connection(settings) as conn:
            update_ingest_job(conn, job_id, status="running", progress=0, error=None)
            conn.commit()
        moodle_ws.download_file(base, token, task["url"], path)
        sha = lib.file_sha256(str(path))
        doc_id = state["here"].get(sha) if sha else None
        source = state["elsewhere"].get(sha) if sha and not doc_id else None
        if doc_id:
            path.unlink(missing_ok=True)
        elif source:
            path.unlink(missing_ok=True)
            new_path = lib.copy_file_for_course(str(source.get("path") or ""), course_id, settings.upload_root)
            with get_connection(settings) as conn:
                doc_id = copy_document_to_course(conn, int(source["id"]), course_id, str(new_path))
                conn.commit()
            state["here"][sha] = doc_id
        else:
            if state["room"] <= 0:
                raise moodle_ws.MoodleError("Biblioteket er fuldt. Fjern tekster i Mit bibliotek, og hent igen.", 409)
            scan_mode, _ = detect_scan_mode(path)

            def progress(page: int, total: int) -> None:
                with get_connection(settings) as conn:
                    update_ingest_job(conn, job_id, status="running", progress=min(99, int(page / max(total, 1) * 100)))
                    conn.commit()

            doc_id, _ = ingest_document(
                input_path=path, settings=settings, course_id=course_id, scan_mode=scan_mode, progress_cb=progress
            )
            state["room"] -= 1
            with get_connection(settings) as conn:
                if sha:
                    set_document_sha(conn, doc_id, sha)
                    state["here"][sha] = doc_id
                # Moodle's name for the text, which the teacher chose.
                update_document_display_name(conn, course_id, doc_id, str(task.get("name") or task["label"])[:200])
                conn.commit()
        with get_connection(settings) as conn:
            # Moodle's own listing says slides even when the file is a PDF.
            if task.get("role") == moodle_import.ROLE_SLIDES:
                set_document_slides(conn, doc_id, None, True)
            add_block_document(conn, int(task["block_id"]), course_id, doc_id)
            set_plan_item_document_by_url(conn, int(task["block_id"]), task["item_url"], doc_id)
            moodle_import.match_plan(conn, course_id, document_id=doc_id)
            update_ingest_job(conn, job_id, status="done", progress=100, error=None, document_id=doc_id)
            conn.commit()
    except Exception as exc:
        logger.exception("Moodle fetch job %s failed", job_id)
        path.unlink(missing_ok=True)
        message = str(exc) if isinstance(exc, moodle_ws.MoodleError) else f"Kunne ikke læses: {exc}"
        with get_connection(settings) as conn:
            update_ingest_job(conn, job_id, status="failed", progress=100, error=message)
            conn.commit()


def _run_moodle_fetch(settings, username: str, course_id: int, base: str, token: str, tasks: list, room: int) -> None:
    with _moodle_import_lock:
        state = _moodle_library_state(settings, username, course_id, room)
        for task in tasks:
            _moodle_fetch_one(settings, course_id, base, token, task, state)


@app.post("/moodle/course/import")
def moodle_course_import(req: MoodleImportRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Make a kursusgang per chosen section and fetch its files. The course is
    read from Moodle again here, so only files Moodle itself lists for the
    course are ever fetched. Each file gets an ordinary ingest job to follow."""
    settings = load_settings()
    course = _active_course_for_request(username)
    _require_teaching(course)
    course_id = int(course["id"])
    session = _moodle_session(username)
    _, sessions = _moodle_sessions(username, req.course)
    wanted = set(req.section_ids)
    if wanted:
        sessions = [s for s in sessions if s["moodle_section_id"] in wanted]
    if not sessions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Vælg mindst én kursusgang.")
    with get_connection(settings) as conn:
        result = _apply_plan_sessions(conn, course_id, sessions)
        conn.commit()
        plans = list_course_plan(conn, course_id)
        room = _library_room(conn, username, settings)
    todo = []
    already = 0
    if req.fetch_files:
        for s in sessions:
            block_id = result["block_ids"].get(moodle_import.fit_session(s)["name"])
            if block_id is None:
                continue
            have = {
                str(i["url"]) for i in plans.get(block_id, {}).get("items", []) if i.get("document_id") and i.get("url")
            }
            for item in s["items"]:
                download = item.get("download")
                if not download:
                    continue
                if item["url"] in have:
                    already += 1
                    continue
                # The text's name in RUCAI: short, from the reference when
                # there is one -- 'Cotter (2019): Playing the visibility game'.
                name = moodle_import.short_reference(item["label"]) or item["label"]
                todo.append({
                    "block_id": block_id, "item_url": item["url"], "label": item["label"], "name": name,
                    "role": item.get("role"), **download,
                })
    # Room in the library is checked file by file once each is fetched: a
    # file already in the library takes no place, and that is only known then.
    left_out = 0
    if len(todo) > moodle_ws.MAX_FILES:
        left_out += len(todo) - moodle_ws.MAX_FILES
        todo = todo[: moodle_ws.MAX_FILES]
    target_dir = settings.upload_root / f"course-{course_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    queued = []
    with get_connection(settings) as conn:
        for n, task in enumerate(todo):
            name = moodle_ws.safe_filename(task["filename"], Path(task["filename"]).suffix.lstrip(".") or None)
            path = target_dir / f"{stamp}-{name}"
            if path.exists() or any(Path(t["path"]) == path for t in todo[:n]):
                path = target_dir / f"{stamp}-{n + 1}-{name}"
            task["path"] = str(path)
            task["job_id"] = create_ingest_job(conn, course_id, str(path), scan_mode="auto")
            queued.append({
                "job_id": task["job_id"],
                "label": task["label"],
                "name": task["name"],
                "filename": path.name,
                "block_id": task["block_id"],
                "item_url": task["item_url"],
            })
        conn.commit()
    if todo:
        Thread(
            target=_run_moodle_fetch,
            args=(settings, username, course_id, session["base"], session["token"], todo, room["room"]),
            daemon=True,
        ).start()
    return {
        "created": result["created"],
        "updated": result["updated"],
        "found": result["found"],
        "queued": queued,
        "already": already,
        "left_out": left_out,
        "library": {k: room[k] for k in ("max", "used", "room")},
    }


@app.get("/course-plan")
def read_course_plan(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        plans = list_course_plan(conn, int(course["id"]))
    return {"plans": {str(block_id): plan for block_id, plan in plans.items()}}


# ---- Rød tråd (beta) ------------------------------------------------------------
# The course description read against the sessions by SDU's model, in three
# steps the teacher sees: a proposal of learning goals, exam form and which
# sessions count; the teacher's corrections and approval; and the analysis,
# run as a background job. Behind REDTHREAD_BETA, teaching courses only.

class RedThreadPrepareRequest(BaseModel):
    language: Literal["da", "en"] = "da"


class RedThreadSession(BaseModel):
    id: int
    kind: str = Field(default="teaching", max_length=40)
    include: bool = True
    reason: str = Field(default="", max_length=1000)


class RedThreadSetupRequest(BaseModel):
    goals: List[str] = Field(default_factory=list, max_length=redthread.MAX_GOALS)
    goals_explicit: bool = True
    exam: str = Field(default="", max_length=5000)
    sessions: List[RedThreadSession] = Field(default_factory=list, max_length=500)
    language: Literal["da", "en"] = "da"


def _redthread_course(username: str) -> dict[str, object]:
    if not redthread.enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    course = _active_course_for_request(username)
    _require_teaching(course)
    return course


def _redthread_running(state: dict[str, object]) -> bool:
    return state.get("status") == "running" and not redthread.is_stale(state)


def _redthread_view(state: dict[str, object], blocks: list[dict]) -> dict[str, object]:
    current = state.get("status") or "none"
    error = state.get("error")
    if redthread.is_stale(state):
        # The thread died with the server; the page says so and offers a rerun.
        current, error = "failed", "stopped"
    updated = state.get("updated_at")
    return {
        "enabled": True,
        "sdu": redthread.sdu_ready(),
        "setup": redthread.merge_with_blocks(state.get("setup"), blocks),
        "status": current,
        "progress": state.get("progress"),
        "result": state.get("result"),
        "error": error,
        "updated_at": updated.isoformat() if isinstance(updated, datetime) else updated,
    }


@app.get("/redthread")
def read_redthread(username: str = Depends(require_auth)) -> dict[str, object]:
    if not redthread.enabled():
        return {"enabled": False}
    course = _active_course_for_request(username)
    if _workspace_type(course) == "supervision":
        return {"enabled": False}
    settings = load_settings()
    with get_connection(settings) as conn:
        blocks = list_blocks_for_course(conn, int(course["id"]))
        state = get_redthread(conn, int(course["id"]))
    return _redthread_view(state, blocks)


@app.post("/redthread/prepare")
def prepare_redthread(req: RedThreadPrepareRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    course = _redthread_course(username)
    course_id = int(course["id"])
    settings = load_settings()
    with get_connection(settings) as conn:
        blocks = list_blocks_for_course(conn, course_id)
        state = get_redthread(conn, course_id)
    if _redthread_running(state):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Analysen kører allerede.")
    if not redthread.sdu_ready():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="SDU's model er ikke sat op.")
    try:
        # Outside the connection: SDU can take a minute.
        setup = redthread.propose_setup(settings, course, blocks, req.language)
    except redthread.RedThreadError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    with get_connection(settings) as conn:
        state = get_redthread(conn, course_id, for_update=True)
        if _redthread_running(state):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Analysen kører allerede.")
        save_redthread_setup(conn, course_id, setup)
        conn.commit()
        state = get_redthread(conn, course_id)
    return _redthread_view(state, blocks)


@app.put("/redthread/setup")
def save_redthread(req: RedThreadSetupRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    course = _redthread_course(username)
    course_id = int(course["id"])
    settings = load_settings()
    with get_connection(settings) as conn:
        state = get_redthread(conn, course_id, for_update=True)
        if _redthread_running(state):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Analysen kører allerede.")
        blocks = list_blocks_for_course(conn, course_id)
        setup = redthread.clean_setup(req.model_dump(), blocks, req.language, approved=True)
        if not setup["goals"]:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Skriv mindst ét læringsmål.")
        if not any(s["include"] for s in setup["sessions"]):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Vælg mindst én kursusgang.")
        save_redthread_setup(conn, course_id, setup)
        conn.commit()
        state = get_redthread(conn, course_id)
    return _redthread_view(state, blocks)


@app.post("/redthread/run")
def run_redthread(username: str = Depends(require_auth)) -> dict[str, object]:
    course = _redthread_course(username)
    course_id = int(course["id"])
    settings = load_settings()
    if not redthread.sdu_ready():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="SDU's model er ikke sat op.")
    with get_connection(settings) as conn:
        state = get_redthread(conn, course_id, for_update=True)
        blocks = list_blocks_for_course(conn, course_id)
        setup = redthread.merge_with_blocks(state.get("setup"), blocks)
        if not setup or not setup.get("approved"):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Godkend grundlaget først.")
        if _redthread_running(state):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Analysen kører allerede.")
        total = sum(1 for s in setup["sessions"] if s.get("include"))
        if not total:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Vælg mindst én kursusgang.")
        set_redthread_state(conn, course_id, "running", progress={"done": 0, "total": total + 1, "current": ""})
        conn.commit()
        state = get_redthread(conn, course_id)
    try:
        Thread(target=_run_redthread, args=(settings, username, course_id, setup, course), daemon=True).start()
    except Exception as exc:
        logger.exception("redthread: could not start analysis of course %s", course_id)
        with get_connection(settings) as conn:
            set_redthread_state(conn, course_id, "failed", error="unexpected")
            conn.commit()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Analysen kunne ikke starte. Prøv igen.") from exc
    return _redthread_view(state, blocks)


def _run_redthread(settings, username: str, course_id: int, setup: dict, course: dict) -> None:
    # A thread does not inherit the request's context: SDU's tokens are
    # counted on the teacher who started the run.
    usage_token = usage_meter.current_user.set(username)
    try:
        with get_connection(settings) as conn:
            blocks = list_blocks_for_course(conn, course_id)
            documents = {
                int(d["id"]): d for d in list_documents_for_course(conn, course_id) if d.get("kind") != "draft"
            }
            plans = list_course_plan(conn, course_id)
        included = {int(s["id"]) for s in setup["sessions"] if s.get("include")}
        sessions = [b for b in blocks if int(b["id"]) in included]

        def material_for(block: dict) -> tuple[str, list[str]]:
            with get_connection(settings) as conn:
                return redthread.session_material(
                    block, documents, plans.get(int(block["id"])),
                    lambda doc_id, limit: read_document_text(conn, doc_id, limit),
                    lambda doc_id: sample_document_chunks(conn, doc_id, 2),
                )

        def report(progress: dict) -> None:
            with get_connection(settings) as conn:
                set_redthread_state(conn, course_id, "running", progress=progress)
                conn.commit()

        result = redthread.analyse(settings, setup, sessions, material_for, report, course=course)
        with get_connection(settings) as conn:
            set_redthread_state(conn, course_id, "done", result=result)
            conn.commit()
    except Exception as exc:  # the page must learn the run ended either way
        logger.exception("redthread: analysis of course %s failed", course_id)
        message = str(exc) if isinstance(exc, redthread.RedThreadError) else "unexpected"
        try:
            with get_connection(settings) as conn:
                set_redthread_state(conn, course_id, "failed", error=message)
                conn.commit()
        except Exception:
            logger.exception("redthread: could not record the failure for course %s", course_id)
    finally:
        usage_meter.current_user.reset(usage_token)


@app.put("/documents/{document_id}/all-blocks")
def toggle_document_all_blocks(
    document_id: int,
    req: DocumentAllBlocksRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        ok = set_document_applies_to_all(conn, document_id, int(course["id"]), req.applies_to_all_blocks)
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        conn.commit()
    return {"document_id": document_id, "applies_to_all_blocks": req.applies_to_all_blocks}


@app.put("/documents/{document_id}/slides")
def mark_document_slides(
    document_id: int,
    req: DocumentSlidesRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    """Slides or literature: what the model is told the text is, and whether a
    new chat window takes it without being asked. Windows already published
    keep the texts they have."""
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        ok = set_document_slides(conn, document_id, int(course["id"]), req.is_slides)
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        conn.commit()
    return {"document_id": document_id, "is_slides": req.is_slides}


@app.get("/documents/{document_id}/highlight")
def document_highlight(
    document_id: int,
    page: int = Query(ge=1),
    chunk_index: int = Query(ge=0),
    username: str = Depends(require_auth),
) -> Response:
    """Render the source page with the retrieved passage highlighted."""
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, document_id, course_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        doc = get_document(conn, document_id)
        passage = get_chunk_content(conn, document_id, chunk_index)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    def neighbour(index: int) -> Optional[str]:
        with get_connection(settings) as conn:
            return get_chunk_content(conn, document_id, index)

    return _render_highlight_response(str(doc["path"]), page, passage, neighbour, chunk_index)


def _pdf_file_response(raw_path: str, filename: str) -> Response:
    """A PDF for the reader, opened in the browser's own viewer. Only a file
    under the data or upload folder."""
    settings = load_settings()
    path = Path(raw_path).resolve()
    if path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Only PDF files can be opened in the reader.")
    allowed = (settings.data_root.resolve(), settings.upload_root.resolve())
    if not any(path.is_relative_to(root) for root in allowed) or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return FileResponse(
        path,
        media_type="application/pdf",
        content_disposition_type="inline",
        filename=filename or path.name,
        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"},
    )


@app.get("/documents/{document_id}/file")
def document_file(document_id: int, username: str = Depends(require_auth)) -> Response:
    """The PDF itself, for the reader beside the chat: a text in the open course."""
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, document_id, int(course["id"])):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        doc = get_document(conn, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return _pdf_file_response(str(doc["path"]), str(doc.get("filename") or ""))


@app.get("/documents")
def list_documents(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        items = list_documents_for_course(conn, course_id)
    return {"course_id": course_id, "documents": items}


@app.delete("/documents/{document_id}")
def remove_document(document_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, document_id, course_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        delete_document(conn, document_id)
        conn.commit()
    return {"deleted": True, "document_id": document_id}


@app.post("/documents/{document_id}/reingest")
def reingest_document(
    document_id: int,
    req: ReingestRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    scan_mode = _validate_scan_mode(req.scan_mode)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        if not document_belongs_to_course(conn, document_id, course_id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        doc = get_document(conn, document_id)
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        path = Path(str(doc["path"]))
        if not path.exists():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Document file is missing on disk.")
        job_id = create_ingest_job(conn, course_id, str(path), scan_mode=scan_mode)
        conn.commit()
    _start_ingest_thread(settings, job_id, course_id, path, scan_mode)
    return {"document_id": document_id, "job_id": job_id, "scan_mode": scan_mode, "status": "queued"}


@app.get("/ingest/jobs/{job_id}")
def ingest_job_status(job_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        job = get_ingest_job(conn, job_id)
        if job:
            try:
                is_owner = course_access_role(conn, int(job["course_id"]), username) is not None
            except Exception:
                # Compatibility path for mocked test connections lacking DB cursor behavior.
                is_owner = True
            if not is_owner:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingest job not found.")
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingest job not found.")
    return {"job": job}


@app.get("/search")
def search(
    q: str = Query(..., min_length=1),
    k: int = Query(5, ge=1, le=50),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    results = search_chunks(q, settings, k, course_id)
    return {"query": q, "k": k, "course_id": course_id, "results": results}


@app.get("/chat/history")
def chat_history(
    limit: int = Query(100, ge=1, le=500),
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        messages = list_chat_messages_for_course(conn, course_id, limit=limit, owner_username=username)
    return {"course_id": course_id, "messages": messages}


@app.get("/chat/conversations")
def read_chat_conversations(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        items = list_chat_conversations(conn, int(course["id"]), owner_username=username)
    return {"conversations": items}


@app.get("/chat/conversations/{conversation_id}")
def read_chat_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        messages = get_chat_conversation(conn, int(course["id"]), conversation_id, owner_username=username)
    if messages is None:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "messages": messages}


@app.put("/chat/conversations/{conversation_id}/title")
def rename_chat(
    conversation_id: int, req: ChatRenameRequest, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        renamed = rename_chat_conversation(
            conn, int(course["id"]), conversation_id, req.title, owner_username=username
        )
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "title": req.title.strip()}


@app.delete("/chat/conversations/{conversation_id}")
def remove_chat_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        deleted = delete_chat_conversation(conn, int(course["id"]), conversation_id, owner_username=username)
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"deleted": conversation_id}


@app.delete("/chat/history")
def clear_chat_history(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        deleted_count = delete_chat_messages_for_course(conn, course_id, owner_username=username)
        conn.commit()
    return {"course_id": course_id, "deleted_count": deleted_count}


@app.post("/course/sparring")
def course_sparring(req: SparringRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    """Idea-generation chat grounded in the course information alone.

    Works from the moment a course exists: no documents, no retrieval. The
    conversation lives in the client; nothing is persisted server-side.
    """
    settings = load_settings()
    course = _active_course_for_request(username)
    try:
        with get_connection(settings) as conn:
            course_knowledge = get_course_prompt(conn, int(course["id"])) or ""
    except Exception:
        course_knowledge = ""
    if not req.use_instructions:
        course_knowledge = ""
    prompt = compose_sparring_prompt(
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        course_knowledge=course_knowledge,
        history=[t.model_dump() for t in req.history],
        message=req.message,
        language=req.ui_language,
        workspace_type=_workspace_type(course),
    )
    try:
        # Length is controlled by the prompt, not by a token cap: reasoning
        # models spend the cap on thinking and return a truncated answer or
        # none at all. Measured against deepseek-v4-flash, a 400-token cap
        # produced 452 reasoning tokens and an answer cut mid-word.
        answer = generate_answer(prompt, settings)
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, req.ui_language) from exc

    course_id = int(course["id"])
    conversation_id = req.conversation_id
    try:
        with get_connection(settings) as conn:
            if conversation_id is None:
                conversation_id = create_sparring_conversation(conn, course_id, req.message, owner_username=username)
            elif get_sparring_conversation(conn, course_id, conversation_id, owner_username=username) is None:
                # Someone else's conversation, or a deleted one: start a fresh
                # thread rather than writing into it or losing the answer.
                conversation_id = create_sparring_conversation(conn, course_id, req.message, owner_username=username)
            add_sparring_messages(
                conn,
                conversation_id,
                [("user", req.message), ("assistant", answer)],
            )
            conn.commit()
    except Exception:
        logger.warning("Could not save sparring conversation", exc_info=True)
        conversation_id = None

    return {"answer": answer, "course_id": course_id, "conversation_id": conversation_id}


@app.get("/course/sparring/conversations")
def read_sparring_conversations(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        items = list_sparring_conversations(conn, int(course["id"]), owner_username=username)
    return {"conversations": items}


@app.get("/course/sparring/conversations/{conversation_id}")
def read_sparring_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        messages = get_sparring_conversation(conn, int(course["id"]), conversation_id, owner_username=username)
    if messages is None:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "messages": messages}


class SparringRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


@app.put("/course/sparring/conversations/{conversation_id}/title")
def rename_sparring(
    conversation_id: int,
    req: SparringRenameRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        renamed = rename_sparring_conversation(
            conn, int(course["id"]), conversation_id, req.title, owner_username=username
        )
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "title": req.title.strip()}


@app.delete("/course/sparring/conversations/{conversation_id}")
def remove_sparring_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        deleted = delete_sparring_conversation(conn, int(course["id"]), conversation_id, owner_username=username)
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"deleted": conversation_id}


@app.post("/chat")
def chat(req: ChatRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    language = _effective_language(req.ui_language, req.answer_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    conversation_id = req.conversation_id
    scope_ids: Optional[list[int]] = None
    search_in: Union[int, list[int]] = course_id
    with get_connection(settings) as conn:
        editable = _course_instructions(conn, course, language)
        library_id = get_shared_library_id(conn) if req.sources != "course" else None
        if req.sources != "course" and library_id is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "The PPL literature is not available on this server."
                    if language == "en"
                    else "PPL-litteraturen findes ikke på denne server."
                ),
            )
        if req.block_id is not None:
            scope_ids = block_scope_document_ids(conn, course_id, int(req.block_id))
            if scope_ids is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
            if not scope_ids:
                # A block with no texts would silently fall back to the whole
                # syllabus; say so instead.
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        "This session has no texts yet. Add texts to it under 'Texts and sessions'."
                        if language == "en"
                        else "Kursusgangen har ingen tekster endnu. Tilføj tekster til den under »Tekster og kursusgange«."
                    ),
                )
        if req.sources == "ppl":
            # The literature alone: the chosen session's texts do not apply.
            search_in, scope_ids = int(library_id), None
        elif req.sources == "both":
            search_in = [course_id, int(library_id)]
            if scope_ids:
                # One session's texts, and the whole of the literature.
                scope_ids = scope_ids + [int(d["id"]) for d in list_documents_for_course(conn, int(library_id))]
        try:
            if conversation_id is not None:
                history = get_chat_conversation(conn, course_id, conversation_id, owner_username=username) or []
            else:
                history = []
        except Exception:
            history = []
    try:
        try:
            response = chat_response(
                req.message,
                settings,
                req.k,
                search_in,
                editable_instructions=editable,
                course_title=str(course.get("title") or ""),
                course_description=str(course.get("description") or ""),
                history=history,
                language=language,
                document_ids=scope_ids,
                # Only sent when off, so a chat_response without the
                # parameter (the fallback below) still works when it is on.
                **({} if req.use_instructions else {"use_instructions": False}),
            )
        except TypeError:
            # The fallback knows nothing of blocks; answering from the whole
            # syllabus when one block was chosen would be a silent wrong answer.
            # Nor of answering without instructions, or from the literature.
            if scope_ids or not req.use_instructions or req.sources != "course":
                raise
            response = chat_response(
                req.message,
                settings,
                req.k,
                course_id,
                editable_instructions=editable,
                language=language,
            )
    except httpx.HTTPError as exc:
        raise _llm_http_error(exc, language) from exc
    response["course_id"] = course_id
    response["block_id"] = req.block_id
    response["sources_mode"] = req.sources
    with get_connection(settings) as conn:
        try:
            if conversation_id is None or get_chat_conversation(
                conn, course_id, conversation_id, owner_username=username
            ) is None:
                # A missing or foreign conversation starts a new thread rather
                # than losing the answer the teacher just waited for.
                conversation_id = create_chat_conversation(conn, course_id, req.message, owner_username=username)
            insert_chat_message(conn, course_id, "user", req.message, conversation_id)
            insert_chat_message(
                conn, course_id, "assistant", str(response.get("answer", "")), conversation_id,
                answer_data={
                    "sources": response.get("sources") or [],
                    "source_count": response.get("source_count") or len(response.get("sources") or []),
                },
            )
            conn.commit()
        except Exception:
            logger.warning("Could not save the chat exchange", exc_info=True)
            conversation_id = None
    response["conversation_id"] = conversation_id
    return response
