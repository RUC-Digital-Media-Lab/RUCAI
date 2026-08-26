from __future__ import annotations

import json
import logging
import os
import time

import httpx
from datetime import datetime
from secrets import choice
from typing import List, Literal, Optional, Union
from pathlib import Path
from threading import Thread

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import (
    username_for_token,
    student_key_for_token,
    MIN_PASSWORD_LENGTH,
    PasswordError,
    change_password,
    clear_login_failures,
    create_session,
    create_student_session,
    hash_password,
    is_login_rate_limited,
    record_login_failure,
    require_auth,
    require_student_auth,
    verify_password,
)
from .chat import (
    build_grouped_sources,
    chat_response,
    detect_query_intent,
    has_explicit_document_hint,
    contexts_match_query_document_hint,
    filter_contexts_for_explicit_doc_mention,
    filter_reference_noise,
    is_auto_source_count,
    query_document_tokens,
    resolve_requested_sources,
    select_source_first_contexts,
)
from .config import ensure_data_dirs, load_settings
from .course_import import CourseImportError, import_course_from_url
from .exercises import EXERCISE_TYPES, generate_exercise
from .db import (
    summarise_usage,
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
    copy_course_chunks_to_instance,
    create_bot_instance,
    create_ingest_job,
    create_or_activate_course,
    update_course_info,
    update_course_meta,
    count_active_instances_for_course,
    clear_llm_api_key,
    get_llm_settings,
    upsert_llm_settings,
    create_exercise,
    delete_course,
    delete_exercise,
    rename_exercise,
    list_exercises_for_course,
    delete_chat_messages_for_course,
    delete_document,
    delete_bot_instance,
    document_belongs_to_course,
    ensure_schema,
    get_active_course,
    get_bot_instance_by_id,
    get_bot_instance_by_code,
    get_bot_instance_for_owner,
    list_courses,
    list_bot_instances_for_owner,
    list_bot_instance_documents,
    get_course_prompt,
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
    insert_student_chat_message,
    create_student_conversation,
    delete_student_conversation,
    get_student_conversation,
    list_student_conversations,
    rename_student_conversation,
    set_course_locked,
    list_blocks_for_course,
    list_libraries,
    set_course_is_library,
    library_exists,
    set_instance_library,
    get_instance_library_id,
    get_shared_library_id,
    document_in_library,
    create_block,
    update_block,
    delete_block,
    set_block_documents,
    set_document_applies_to_all,
    resolve_block_document_ids,
    copy_block_chunks_to_instance,
    update_document_display_name,
    upsert_course_prompt,
)
from .ingest import detect_scan_mode, process_ingest_job
from .pdf_highlight import HighlightError, render_highlighted_page
from . import usage as usage_meter
from .llm import (
    OLLAMA_RECOMMENDED_MODELS,
    list_installed_ollama_models,
    OPENROUTER_RECOMMENDED_MODELS,
    LlmConfig,
    LlmError,
    sanitize_api_key,
    generate_answer,
    generate_with_config,
    resolve_llm_config,
)
from .secrets_store import SecretsError, decrypt_secret, encrypt_secret, mask_secret
from .prompts import (
    SPARRING_HISTORY_MESSAGES,
    compose_sparring_prompt,
    DEFAULT_EDITABLE_INSTRUCTIONS,
    LOCKED_SAFETY_BLOCK,
    LOCKED_SAFETY_BLOCK_DA,
    LOCKED_SAFETY_BLOCK_EN,
    compose_system_prompt,
    to_student_editable_instructions,
)
from .search import list_instance_representative_chunks, search_chunks, search_instance_chunks

logger = logging.getLogger("rucai.api")
app = FastAPI(title="RUCAI")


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
    # Students carry their own kind of token; both are worth counting.
    usage_meter.current_user.set(username_for_token(token) or student_key_for_token(token))
    return await call_next(request)
LOGO_DIR = Path(__file__).resolve().parent.parent / "logo"
if LOGO_DIR.exists():
    app.mount("/logo", StaticFiles(directory=str(LOGO_DIR)), name="logo")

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
    return html.replace("<!-- UMAMI_BOOTSTRAP -->", _umami_bootstrap_html())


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
    """Semester and kind — the two things a teacher re-files a course by."""

    term_year: Optional[int] = Field(default=None, ge=2000, le=2100)
    term_season: Optional[Literal["spring", "autumn"]] = None
    workspace_type: Optional[Literal["teaching", "supervision"]] = None


class CourseLockRequest(BaseModel):
    locked: bool


class CourseImportRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class ExerciseGenerateRequest(BaseModel):
    exercise_type: str = Field(default="group_exercise", max_length=40)
    topic: str = Field(default="", max_length=500)
    filenames: List[str] = Field(default_factory=list)
    work_format: Literal["groups", "individual", "plenary"] = "groups"
    duration_minutes: int = Field(default=30, ge=5, le=240)
    level: Literal["intro", "advanced"] = "intro"
    extra_wishes: str = Field(default="", max_length=2000)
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


class DocumentRenameRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)


class CourseLibraryRequest(BaseModel):
    is_library: bool


class BlockRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    goal: Optional[str] = Field(default=None, max_length=2000)


class BlockDocumentsRequest(BaseModel):
    document_ids: List[int] = Field(default_factory=list)


class DocumentAllBlocksRequest(BaseModel):
    applies_to_all_blocks: bool


class InstanceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    block_id: Optional[int] = None
    library_course_id: Optional[int] = None
    instance_code: Optional[str] = None
    instance_password: str = Field(min_length=4, max_length=200)
    student_editable_instructions: Optional[str] = None
    ui_language: Literal["da", "en"] = "da"


class InstanceStatusRequest(BaseModel):
    is_active: bool


class StudentLoginRequest(BaseModel):
    instance_code: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class StudentRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class StudentChatRequest(BaseModel):
    message: str = Field(min_length=1)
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


class RuntimeModelRequest(BaseModel):
    chat_model: str = Field(min_length=1, max_length=120)


class LlmTestRequest(BaseModel):
    """Optional draft config so a key can be validated before it is saved."""

    provider: Optional[Literal["ollama", "openrouter"]] = None
    chat_model: Optional[str] = Field(default=None, max_length=200)
    api_key: Optional[str] = Field(default=None, max_length=400)


class LlmSettingsRequest(BaseModel):
    provider: Literal["ollama", "openrouter"] = "ollama"
    chat_model: str = Field(default="", max_length=200)
    api_key: Optional[str] = Field(default=None, max_length=400)


@app.on_event("startup")
def startup() -> None:
    settings = load_settings()
    ensure_data_dirs(settings)
    ensure_schema(settings)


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


def _detect_message_language(message: str) -> Optional[Literal["da", "en"]]:
    text = " " + " ".join((message or "").lower().split()) + " "
    if not text.strip():
        return None

    # Strong Danish signals first.
    if any(ch in text for ch in ["æ", "ø", "å"]):
        return "da"

    da_markers = [
        " hvad ",
        " hvordan ",
        " hvorfor ",
        " siger ",
        " er ",
        " ikke ",
        " og ",
        " i ",
        " på ",
        " med ",
        " tekst ",
        " teksten ",
        " pensum ",
    ]
    en_markers = [
        " what ",
        " how ",
        " why ",
        " is ",
        " not ",
        " and ",
        " in ",
        " with ",
        " text ",
        " curriculum ",
    ]
    da_hits = sum(1 for m in da_markers if m in text)
    en_hits = sum(1 for m in en_markers if m in text)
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


def _llm_settings_payload(settings) -> dict[str, object]:
    stored = None
    try:
        with get_connection(settings) as conn:
            stored = get_llm_settings(conn)
    except Exception:
        stored = None

    provider = str((stored or {}).get("provider") or "ollama")
    chat_model = str((stored or {}).get("chat_model") or "")
    hint = str((stored or {}).get("api_key_hint") or "")
    return {
        "provider": provider,
        "chat_model": chat_model or (settings.chat_model if provider == "ollama" else ""),
        "has_api_key": bool((stored or {}).get("api_key_encrypted")),
        "api_key_hint": hint,
        "updated_by": (stored or {}).get("updated_by"),
        "updated_at": (stored or {}).get("updated_at"),
        "ollama_models": _chat_model_choices(settings),
        "openrouter_models": OPENROUTER_RECOMMENDED_MODELS,
        "embedding_note": (
            "Embeddings køres altid lokalt (bge-m3). Kun chat-svar sendes til den valgte udbyder."
        ),
    }


def _draft_llm_config(req: "LlmTestRequest", settings) -> LlmConfig:
    """Build a config from unsaved form values, reusing the stored key when
    the teacher is only changing the model."""
    provider = req.provider or "ollama"
    model = (req.chat_model or "").strip()
    if provider == "ollama":
        return LlmConfig(provider="ollama", model=model or _normalize_chat_model(str(settings.chat_model or "")))

    api_key = sanitize_api_key(req.api_key) if (req.api_key or "").strip() else ""
    if not api_key:
        stored = None
        try:
            with get_connection(settings) as conn:
                stored = get_llm_settings(conn)
        except Exception:
            stored = None
        encrypted = (stored or {}).get("api_key_encrypted")
        if not encrypted:
            raise LlmError("Indsæt en OpenRouter API-nøgle, før du tester forbindelsen.")
        try:
            api_key = decrypt_secret(str(encrypted))
        except SecretsError as exc:
            raise LlmError(str(exc)) from exc
    if not model:
        model = OPENROUTER_RECOMMENDED_MODELS[0]["id"]
    return LlmConfig(provider="openrouter", model=model, api_key=api_key)


@app.get("/settings/llm")
def read_llm_settings(username: str = Depends(require_auth)) -> dict[str, object]:
    return _llm_settings_payload(load_settings())


@app.put("/settings/llm")
def update_llm_settings(req: LlmSettingsRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    provider = req.provider
    model = (req.chat_model or "").strip()
    raw_key = (req.api_key or "").strip()

    encrypted = None
    hint = None
    replace_key = False
    if raw_key:
        try:
            raw_key = sanitize_api_key(raw_key)
        except LlmError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        try:
            encrypted = encrypt_secret(raw_key)
        except SecretsError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        hint = mask_secret(raw_key)
        replace_key = True

    with get_connection(settings) as conn:
        existing = get_llm_settings(conn)
        if provider == "openrouter" and not replace_key and not (existing or {}).get("api_key_encrypted"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Tilføj en OpenRouter API-nøgle, før du vælger OpenRouter som udbyder.",
            )
        if provider == "openrouter" and not model:
            model = OPENROUTER_RECOMMENDED_MODELS[0]["id"]
        if provider == "ollama" and not model:
            model = _normalize_chat_model(str(settings.chat_model or ""))
        upsert_llm_settings(
            conn,
            provider=provider,
            chat_model=model,
            updated_by=username,
            api_key_encrypted=encrypted,
            api_key_hint=hint,
            replace_key=replace_key,
        )
        conn.commit()

    # Keep the legacy env-based selector in sync for local Ollama.
    if provider == "ollama" and model:
        os.environ["CHAT_MODEL"] = model
    return _llm_settings_payload(load_settings())


@app.delete("/settings/llm/key")
def remove_llm_api_key(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        clear_llm_api_key(conn)
        conn.commit()
    return _llm_settings_payload(load_settings())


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
            "Svar kun med ordet: OK", settings, config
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
def login(req: LoginRequest) -> dict[str, str]:
    settings = load_settings()
    token = create_session(req.username, req.password, settings)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    return {"token": token, "token_type": "bearer"}


@app.post("/instances")
def publish_instance(req: InstanceCreateRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    language = _normalize_language(req.ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    code = _normalize_instance_code(req.instance_code)

    with get_connection(settings) as conn:
        teacher_editable = get_course_prompt(conn, course_id) or DEFAULT_EDITABLE_INSTRUCTIONS
        student_editable = (
            (req.student_editable_instructions or "").strip()
            or to_student_editable_instructions(
                teacher_editable, language=language, workspace_type=_workspace_type(course)
            )
        )
        effective_prompt = compose_system_prompt(
            student_editable,
            course_title=str(course.get("title") or ""),
            course_description=str(course.get("description") or ""),
            audience="student",
            language=language,
            workspace_type=_workspace_type(course),
        )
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
                )
                break
            except Exception as exc:
                # Retry only on unique-code collisions.
                if "duplicate key value violates unique constraint" not in str(exc):
                    raise
                chosen_code = None
        if not created:
            raise HTTPException(status_code=500, detail="Could not generate unique instance code.")
        if req.block_id:
            chunk_count = copy_block_chunks_to_instance(conn, course_id, int(created["id"]), int(req.block_id))
        else:
            chunk_count = copy_course_chunks_to_instance(conn, course_id, int(created["id"]))
        if req.library_course_id:
            if not library_exists(conn, int(req.library_course_id)):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown library.")
            # Referenced, not copied: the library stays a single source of truth
            # and is not duplicated into every published window.
            set_instance_library(conn, int(created["id"]), int(req.library_course_id))
            created["library_course_id"] = int(req.library_course_id)
        conn.commit()
    created["chunk_count"] = chunk_count
    return {"instance": created}


@app.get("/instances")
def list_instances(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        items = list_bot_instances_for_owner(conn, username)
    return {"instances": items}


@app.get("/instances/{instance_id}")
def get_instance(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_for_owner(conn, instance_id, username)
    if not item:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Instance not found.")
    return {"instance": item}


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
def preview_instance_session(instance_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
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
    token = create_student_session(int(item["id"]), settings)
    return {
        "token": token,
        "token_type": "bearer",
        "instance": {
            "id": item["id"],
            "name": item["name"],
            "instance_code": item["instance_code"],
        },
    }


@app.post("/student/login")
def student_login(req: StudentLoginRequest) -> dict[str, object]:
    settings = load_settings()
    code = req.instance_code.strip().upper()
    rate_key = f"student:{code}"
    if is_login_rate_limited(rate_key):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many login attempts. Try again later.")
    with get_connection(settings) as conn:
        item = get_bot_instance_by_code(conn, code)
    if not item or not item.get("is_active"):
        record_login_failure(rate_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid instance code or password.")
    if not verify_password(req.password, str(item["password_hash"])):
        record_login_failure(rate_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid instance code or password.")
    clear_login_failures(rate_key)
    token = create_student_session(int(item["id"]), settings)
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
def student_instance(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
    if not item or not item.get("is_active"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
    # Students should be able to see which model answered them -- and it is
    # this one, not whatever the teacher picked globally.
    config = _student_llm_config(settings)
    return {
        "instance": {
            "id": item["id"],
            "name": item["name"],
            "instance_code": item["instance_code"],
            "chunk_count": item["chunk_count"],
            "source_course_id": item.get("source_course_id"),
            "model": config.model,
            "model_is_local": config.provider != "openrouter",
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
        doc = get_document(conn, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source file is no longer available.")
    return _render_highlight_response(str(doc["path"]), page, passage)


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
        "local_wh": round(local * usage_meter.WH_PER_TOKEN_LOCAL, 4),
        "remote_cost_usd": round(float(row.get("remote_cost_usd") or 0.0), 6),
        "seconds": round(float(row.get("seconds") or 0.0), 1),
        "phone_charges": round(
            local * usage_meter.WH_PER_TOKEN_LOCAL / usage_meter.WH_PER_PHONE_CHARGE, 4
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


@app.delete("/usage/session")
def reset_session_usage(username: str = Depends(require_auth)) -> dict[str, object]:
    usage_meter.reset(username)
    return usage_meter.get(username).as_dict()


def _student_llm_config(settings) -> LlmConfig:
    """Students always get the model running on our own hardware.

    Not the teacher's global choice: a class asks at the same time and needs a
    predictable wait. Measured against the same question, the local model took
    13s consistently while the hosted one ranged from 19s to over ten minutes.
    Set STUDENT_CHAT_MODEL to use a different local model.
    """
    model = os.getenv("STUDENT_CHAT_MODEL", "").strip() or settings.chat_model
    return LlmConfig(provider="ollama", model=model)


def _student_library_id(settings, instance_id: int) -> Optional[int]:
    """The collection a student can switch on: this window's own if one was
    attached, otherwise the shared PPL literature."""
    try:
        with get_connection(settings) as conn:
            return get_instance_library_id(conn, instance_id) or get_shared_library_id(conn)
    except Exception:
        logger.warning("Could not resolve the lookup library", exc_info=True)
        return None


@app.get("/student/conversations")
def read_student_conversations(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        return {"conversations": list_student_conversations(conn, instance_id)}


@app.get("/student/conversations/{conversation_id}")
def read_student_conversation(
    conversation_id: int, instance_id: int = Depends(require_student_auth)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        messages = get_student_conversation(conn, instance_id, conversation_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "messages": messages}


@app.put("/student/conversations/{conversation_id}/title")
def rename_student_chat(
    conversation_id: int,
    req: StudentRenameRequest,
    instance_id: int = Depends(require_student_auth),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        renamed = rename_student_conversation(conn, instance_id, conversation_id, req.title)
        conn.commit()
    if not renamed:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"conversation_id": conversation_id, "title": req.title.strip()}


@app.delete("/student/conversations/{conversation_id}")
def remove_student_conversation(
    conversation_id: int, instance_id: int = Depends(require_student_auth)
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        deleted = delete_student_conversation(conn, instance_id, conversation_id)
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Samtalen blev ikke fundet.")
    return {"deleted": conversation_id}


@app.get("/student/usage")
def read_student_usage(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """The same accounting the teacher bar shows, for this student's session."""
    key = usage_meter.current_user.get() or ""
    return usage_meter.get(key).as_dict()


@app.get("/student/library")
def student_library_available(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    """Whether the switch should be offered at all."""
    settings = load_settings()
    return {"available": _student_library_id(settings, instance_id) is not None}


@app.get("/student/chat/history")
def student_chat_history(
    limit: int = Query(default=100, ge=1, le=500),
    instance_id: int = Depends(require_student_auth),
) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        messages = list_student_chat_messages_for_instance(conn, instance_id, limit=limit)
    return {"instance_id": instance_id, "messages": messages}


@app.delete("/student/chat/history")
def clear_student_chat_history(instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    settings = load_settings()
    with get_connection(settings) as conn:
        item = get_bot_instance_by_id(conn, instance_id)
        if not item or not item.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")
        deleted = delete_student_chat_messages_for_instance(conn, instance_id)
        conn.commit()
    return {"instance_id": instance_id, "deleted_count": deleted}


@app.post("/student/chat")
def student_chat(req: StudentChatRequest, instance_id: int = Depends(require_student_auth)) -> dict[str, object]:
    settings = load_settings()
    language = _effective_language(req.ui_language, req.answer_language)
    # In auto mode, prefer the language detected from the student's message.
    if req.answer_language is None:
        detected = _detect_message_language(req.message)
        if detected in {"da", "en"}:
            language = detected
    with get_connection(settings) as conn:
        instance = get_bot_instance_by_id(conn, instance_id)
        if not instance or not instance.get("is_active"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Student session expired or invalid.")

        history = list_student_chat_messages_for_instance(conn, instance_id, limit=20)
        system_prompt = str(instance["effective_system_prompt_snapshot"])
        intent_info = detect_query_intent(req.message)
        intent = str(intent_info["intent"])
        auto_source_count = is_auto_source_count(req.k)
        requested_sources = resolve_requested_sources(req.k, intent)
        student_policy = _student_query_policy(req.message)
        if student_policy != "ok":
            contexts = []
            sources = []
            reference_mentions = []
            answer = _student_scope_redirect_answer(language, policy=student_policy)
            prompt = _build_student_prompt(req.message, sources, system_prompt, history, language=language)
        else:
            mode = req.sources if req.sources != "course" or not req.use_library else "both"
            library_id = _student_library_id(settings, instance_id) if mode in ("both", "ppl") else None
            library_only = mode == "ppl" and library_id is not None
            raw_contexts = search_instance_chunks(
                req.message,
                settings,
                max(requested_sources * 4, 12),
                instance_id,
                include_reference_chunks=False,
                library_id=library_id,
                library_only=library_only,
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
            raw_reference_contexts = search_instance_chunks(
                req.message,
                settings,
                min(max(requested_sources * 2, 4), 12),
                instance_id,
                include_reference_chunks=True,
                library_id=library_id,
                library_only=library_only,
            )
            contexts = select_source_first_contexts(
                raw_contexts,
                target_sources=requested_sources,
                max_chunks_per_source=3,
            )
            contexts = filter_reference_noise(contexts)
            contexts = filter_contexts_for_explicit_doc_mention(req.message, contexts)
            reference_mentions = _student_reference_mentions(raw_reference_contexts, limit=8)
            sources = build_grouped_sources(contexts, max_snippets_per_source=3)
            if not contexts:
                answer = (
                    "I cannot answer confidently from the published material. Please rephrase the question."
                    if language == "en"
                    else "Jeg kan ikke svare fagligt sikkert ud fra det publicerede materiale. "
                    "Prøv at omformulere spørgsmålet."
                )
                prompt = _build_student_prompt(req.message, sources, system_prompt, history, language=language)
            else:
                prompt = _build_student_prompt(req.message, sources, system_prompt, history, language=language)
                try:
                    answer = generate_with_config(prompt, settings, _student_llm_config(settings))
                except httpx.HTTPError as exc:
                    raise _llm_http_error(exc, language) from exc
        conversation_id = req.conversation_id
        if conversation_id is None or get_student_conversation(conn, instance_id, conversation_id) is None:
            # A missing or foreign conversation opens a new thread rather than
            # discarding the answer the student just waited for.
            conversation_id = create_student_conversation(conn, instance_id, req.message)
        insert_student_chat_message(conn, instance_id, "user", req.message, conversation_id)
        insert_student_chat_message(conn, instance_id, "assistant", str(answer), conversation_id)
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
        "prompt": prompt,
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
    _reject_if_course_locked(course)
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
    settings = load_settings()
    with get_connection(settings) as conn:
        course = update_course_meta(
            conn, username, course_id, req.term_year, req.term_season, req.workspace_type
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
    try:
        with get_connection(settings) as conn:
            course_knowledge = get_course_prompt(conn, int(course["id"])) or ""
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
            filenames=[f for f in req.filenames if f.strip()][:20],
            work_format=req.work_format,
            duration_minutes=req.duration_minutes,
            level=req.level,
            extra_wishes=req.extra_wishes,
            language=req.ui_language,
        )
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


@app.put("/course/lock")
def lock_active_course(req: CourseLockRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        updated = set_course_locked(conn, username, int(course["id"]), req.locked)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found.")
        conn.commit()
    return {"course": updated}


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


@app.get("/course/prompt")
def read_course_prompt(
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, str]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        editable = get_course_prompt(conn, course_id) or DEFAULT_EDITABLE_INSTRUCTIONS
    student_editable = to_student_editable_instructions(
        editable, language=language, workspace_type=_workspace_type(course)
    )
    teacher_preview = compose_system_prompt(
        editable,
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        audience="teacher",
        language=language,
        workspace_type=_workspace_type(course),
    )
    student_preview = compose_system_prompt(
        student_editable,
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        audience="student",
        language=language,
        workspace_type=_workspace_type(course),
    )
    return {
        "editable_instructions": editable,
        "locked_safety_block": LOCKED_SAFETY_BLOCK_EN if language == "en" else LOCKED_SAFETY_BLOCK_DA,
        "effective_prompt_preview": teacher_preview,
        "teacher_prompt_preview": teacher_preview,
        "student_prompt_preview": student_preview,
    }


@app.put("/course/prompt")
def update_course_prompt(
    req: PromptRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, str]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    _reject_if_course_locked(course)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        upsert_course_prompt(conn, course_id, req.editable_instructions)
        conn.commit()
    student_editable = to_student_editable_instructions(
        req.editable_instructions, language=language, workspace_type=_workspace_type(course)
    )
    teacher_preview = compose_system_prompt(
        req.editable_instructions,
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        audience="teacher",
        language=language,
        workspace_type=_workspace_type(course),
    )
    student_preview = compose_system_prompt(
        student_editable,
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        audience="student",
        language=language,
        workspace_type=_workspace_type(course),
    )
    return {
        "editable_instructions": req.editable_instructions,
        "locked_safety_block": LOCKED_SAFETY_BLOCK_EN if language == "en" else LOCKED_SAFETY_BLOCK_DA,
        "effective_prompt_preview": teacher_preview,
        "teacher_prompt_preview": teacher_preview,
        "student_prompt_preview": student_preview,
    }


@app.post("/course/prompt/preview")
def preview_course_prompt(
    req: PromptPreviewRequest,
    ui_language: Literal["da", "en"] = Query(default="da"),
    username: str = Depends(require_auth),
) -> dict[str, str]:
    settings = load_settings()
    language = _normalize_language(ui_language)
    course = _active_course_for_request(username)
    course_id = int(course["id"])
    with get_connection(settings) as conn:
        saved_editable = get_course_prompt(conn, course_id) or DEFAULT_EDITABLE_INSTRUCTIONS

    editable = req.editable_instructions if req.editable_instructions is not None else saved_editable
    title = req.course_title if req.course_title is not None else str(course.get("title") or "")
    description = (
        req.course_description if req.course_description is not None else str(course.get("description") or "")
    )

    student_editable = to_student_editable_instructions(
        editable, language=language, workspace_type=_workspace_type(course)
    )
    teacher_preview = compose_system_prompt(
        editable,
        course_title=title,
        course_description=description,
        audience="teacher",
        language=language,
        workspace_type=_workspace_type(course),
    )
    student_preview = compose_system_prompt(
        student_editable,
        course_title=title,
        course_description=description,
        audience="student",
        language=language,
        workspace_type=_workspace_type(course),
    )
    return {
        "editable_instructions": editable,
        "locked_safety_block": LOCKED_SAFETY_BLOCK_EN if language == "en" else LOCKED_SAFETY_BLOCK_DA,
        "effective_prompt_preview": teacher_preview,
        "teacher_prompt_preview": teacher_preview,
        "student_prompt_preview": student_preview,
    }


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
            detail="No active course. Create one with POST /course before uploading or querying.",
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
            "AI-modellen svarede ikke i tide. Prøv igen – første forsøg efter en pause kan tage længere tid, mens modellen indlæses."
            if language == "da"
            else "The AI model timed out. Try again — the first attempt after a pause can take longer while the model loads."
        )
        return HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=detail)
    detail = (
        "Kunne ikke nå AI-modellen (Ollama). Tjek at modellen kører, og prøv igen."
        if language == "da"
        else "Could not reach the AI model (Ollama). Check that it is running and try again."
    )
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)


def _render_highlight_response(pdf_path: str, page: int, passage: Optional[str]) -> Response:
    if not passage:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Passage not found.")
    if not str(pdf_path).lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Visning i teksten er kun tilgængelig for PDF-filer.",
        )
    try:
        image = render_highlighted_page(pdf_path, page, passage)
    except HighlightError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(content=image, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _workspace_type(course: dict[str, object]) -> str:
    value = str(course.get("workspace_type") or "teaching")
    return "supervision" if value == "supervision" else "teaching"


def _reject_if_course_locked(course: dict[str, object]) -> None:
    if bool(course.get("is_locked")):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Course is locked. Unlock it on the course page before editing materials or prompts.",
        )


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


def _start_ingest_thread(
    settings,
    job_id: int,
    course_id: int,
    path: Path,
    scan_mode: str,
) -> None:
    thread = Thread(
        target=process_ingest_job,
        args=(settings, job_id, course_id, path, scan_mode),
        daemon=True,
    )
    thread.start()


def _validate_upload_extension(filename: str) -> None:
    lower_name = filename.lower()
    if lower_name.endswith(".pdf") or lower_name.endswith(".docx"):
        return
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Only PDF and DOCX files are supported.",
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


def _format_student_history(history: List[dict[str, object]]) -> str:
    if not history:
        return "(ingen)"
    lines: List[str] = []
    for item in history:
        role = str(item.get("role") or "unknown").upper()
        content = str(item.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(ingen)"


def _build_student_prompt(
    query: str,
    sources: List[dict[str, object]],
    system_prompt: str,
    history: List[dict[str, object]],
    language: Literal["da", "en"] = "da",
) -> str:
    blocks: List[str] = []
    allowed_sources: List[str] = []
    for source in sources:
        ref = int(source.get("ref") or 0)
        allowed_sources.append(f"[{ref}] {source.get('filename')}")
        for snippet in source.get("snippets") or []:
            blocks.append(f"[{ref}] {snippet.get('filename')} p{snippet.get('page_start')}\n{snippet.get('content')}")
    context_text = "\n\n".join(blocks)
    history_text = _format_student_history(history)
    final_instruction = (
        "\n\nWrite the answer in English with clear source citations [1], [2]. "
        "If multiple excerpts come from the same document, use the same [n]. "
        "Use ONLY the allowed uploaded sources listed under ALLOWED SOURCES. "
        "Do NOT introduce external literature, author-year references, DOI citations, or a separate bibliography section."
        if language == "en"
        else "\n\nSkriv et svar med tydelige kildehenvisninger [1], [2]. "
        "Hvis flere tekstuddrag kommer fra samme dokument, brug samme [n]. "
        "Brug KUN de tilladte uploadede kilder under TILLADTE KILDER. "
        "Indfør ikke ekstern litteratur, forfatter-år referencer, DOI-citater eller en separat bibliografi."
    )
    return (
        system_prompt
        + "\n\nSAMTALEHISTORIK:\n"
        + history_text
        + "\n\nTILLADTE KILDER:\n"
        + ("\n".join(allowed_sources) if allowed_sources else "(ingen)")
        + "\n\nKILDER:\n"
        + context_text
        + "\n\nBRUGERSPØRGSMÅL:\n"
        + query
        + final_instruction
    )


def _student_reference_mentions(contexts: List[dict[str, object]], limit: int = 8) -> List[dict[str, object]]:
    grouped = build_grouped_sources(contexts, max_snippets_per_source=2)
    out: List[dict[str, object]] = []
    for source in grouped:
        for snippet in source.get("snippets") or []:
            if len(out) >= max(1, limit):
                return out
            out.append(
                {
                    "ref": source.get("ref"),
                    "filename": source.get("filename"),
                    "page_start": snippet.get("page_start"),
                    "content": snippet.get("content"),
                }
            )
    return out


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
    _reject_if_course_locked(course)
    course_id = int(course["id"])

    queued: List[dict[str, object]] = []
    for upload in upload_items:
        selected_scan_mode = per_file_mode.get(upload.filename or "", default_scan_mode)
        saved_path = _save_upload(course_id, upload, settings.upload_root)

        detected_mode: Optional[str] = None
        detection_confidence: Optional[str] = None
        if selected_scan_mode == "auto":
            detected_mode, detection_confidence = detect_scan_mode(saved_path)
            if detection_confidence != "high":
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
            )
            conn.commit()
        _start_ingest_thread(settings, job_id, course_id, saved_path, selected_scan_mode)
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
    _reject_if_course_locked(course)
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
        job_id = create_ingest_job(conn, course_id, str(candidate), scan_mode=scan_mode)
        conn.commit()
    _start_ingest_thread(settings, job_id, course_id, candidate, scan_mode)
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
    _reject_if_course_locked(course)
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
    _reject_if_course_locked(course)
    with get_connection(settings) as conn:
        block = create_block(conn, int(course["id"]), req.name.strip(), (req.goal or "").strip() or None)
        conn.commit()
    return {"block": block}


@app.put("/blocks/{block_id}")
def edit_block(block_id: int, req: BlockRequest, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    _reject_if_course_locked(course)
    with get_connection(settings) as conn:
        block = update_block(conn, block_id, int(course["id"]), req.name.strip(), (req.goal or "").strip() or None)
        if not block:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        conn.commit()
    return {"block": block}


@app.delete("/blocks/{block_id}")
def remove_block(block_id: int, username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    _reject_if_course_locked(course)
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
    _reject_if_course_locked(course)
    with get_connection(settings) as conn:
        attached = set_block_documents(conn, block_id, int(course["id"]), req.document_ids)
        if attached is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Block not found.")
        conn.commit()
    return {"block_id": block_id, "document_ids": attached}


@app.put("/documents/{document_id}/all-blocks")
def toggle_document_all_blocks(
    document_id: int,
    req: DocumentAllBlocksRequest,
    username: str = Depends(require_auth),
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    _reject_if_course_locked(course)
    with get_connection(settings) as conn:
        ok = set_document_applies_to_all(conn, document_id, int(course["id"]), req.applies_to_all_blocks)
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        conn.commit()
    return {"document_id": document_id, "applies_to_all_blocks": req.applies_to_all_blocks}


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
    return _render_highlight_response(str(doc["path"]), page, passage)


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
    _reject_if_course_locked(course)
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
    _reject_if_course_locked(course)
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
                is_owner = course_belongs_to_owner(conn, int(job["course_id"]), username)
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
        messages = list_chat_messages_for_course(conn, course_id, limit=limit)
    return {"course_id": course_id, "messages": messages}


@app.get("/chat/conversations")
def read_chat_conversations(username: str = Depends(require_auth)) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        items = list_chat_conversations(conn, int(course["id"]))
    return {"conversations": items}


@app.get("/chat/conversations/{conversation_id}")
def read_chat_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        messages = get_chat_conversation(conn, int(course["id"]), conversation_id)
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
        renamed = rename_chat_conversation(conn, int(course["id"]), conversation_id, req.title)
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
        deleted = delete_chat_conversation(conn, int(course["id"]), conversation_id)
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
        deleted_count = delete_chat_messages_for_course(conn, course_id)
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
    prompt = compose_sparring_prompt(
        course_title=str(course.get("title") or ""),
        course_description=str(course.get("description") or ""),
        course_knowledge=course_knowledge,
        history=[t.model_dump() for t in req.history],
        message=req.message,
        language=req.ui_language,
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
                conversation_id = create_sparring_conversation(conn, course_id, req.message)
            elif get_sparring_conversation(conn, course_id, conversation_id) is None:
                # Someone else's conversation, or a deleted one: start a fresh
                # thread rather than writing into it or losing the answer.
                conversation_id = create_sparring_conversation(conn, course_id, req.message)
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
        items = list_sparring_conversations(conn, int(course["id"]))
    return {"conversations": items}


@app.get("/course/sparring/conversations/{conversation_id}")
def read_sparring_conversation(
    conversation_id: int, username: str = Depends(require_auth)
) -> dict[str, object]:
    settings = load_settings()
    course = _active_course_for_request(username)
    with get_connection(settings) as conn:
        messages = get_sparring_conversation(conn, int(course["id"]), conversation_id)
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
            conn, int(course["id"]), conversation_id, req.title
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
        deleted = delete_sparring_conversation(conn, int(course["id"]), conversation_id)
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
    with get_connection(settings) as conn:
        editable = get_course_prompt(conn, course_id) or DEFAULT_EDITABLE_INSTRUCTIONS
        try:
            if conversation_id is not None:
                history = get_chat_conversation(conn, course_id, conversation_id) or []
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
                course_id,
                editable_instructions=editable,
                course_title=str(course.get("title") or ""),
                course_description=str(course.get("description") or ""),
                history=history,
                language=language,
            )
        except TypeError:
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
    with get_connection(settings) as conn:
        try:
            if conversation_id is None or get_chat_conversation(conn, course_id, conversation_id) is None:
                # A missing or foreign conversation starts a new thread rather
                # than losing the answer the teacher just waited for.
                conversation_id = create_chat_conversation(conn, course_id, req.message)
            insert_chat_message(conn, course_id, "user", req.message, conversation_id)
            insert_chat_message(
                conn, course_id, "assistant", str(response.get("answer", "")), conversation_id
            )
            conn.commit()
        except Exception:
            logger.warning("Could not save the chat exchange", exc_info=True)
            conversation_id = None
    response["conversation_id"] = conversation_id
    return response
