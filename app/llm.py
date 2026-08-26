from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Optional

import httpx

from . import usage as usage_meter
from .config import Settings


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Curated shortlist shown in the teacher UI. Prices are per million tokens and
# are only labels for the dropdown; OpenRouter remains the source of truth.
# Curated rather than discovered: a machine may have thirty models pulled on
# it, but a teacher choosing between them has no way to tell which are any
# good. Only models we have actually evaluated belong in the menu.
OLLAMA_RECOMMENDED_MODELS: list[dict[str, str]] = [
    {
        "id": "gemma4:12b",
        # Says whose hardware rather than "local": the model runs on Digital
        # Media Lab's server, not on the teacher's machine, and that is the
        # claim that carries the privacy meaning.
        "label": "Gemma 4 12B (god all-round model, kører på Digital Media Labs server)",
    },
]

OPENROUTER_RECOMMENDED_MODELS: list[dict[str, str]] = [
    # Prices verified against OpenRouter's /models endpoint 2026-08-19. They
    # drift, and a stale hint here is worse than none: the previous figures
    # made Pro look three times cheaper than it is.
    {
        "id": "deepseek/deepseek-v4-flash-0731",
        "label": "DeepSeek V4 Flash (high-end model, kører via API-kald til OpenRouter)",
        "price_hint": "~$0.14 / $0.28 pr. mio. tokens",
    },
]

VALID_PROVIDERS = {"ollama", "openrouter"}


logger = logging.getLogger("rucai.llm")


class LlmError(Exception):
    """Raised when the configured provider cannot produce an answer."""


class EmptyAnswer(LlmError):
    """The provider replied successfully but with no answer text.

    Separate from LlmError so it can be retried rather than surfaced: a
    reasoning model occasionally spends a turn thinking and writes nothing.
    """


def sanitize_api_key(raw: str) -> str:
    """Clean a pasted key and reject values HTTP headers cannot carry.

    Copying from a browser easily picks up surrounding text, newlines, or
    zero-width characters; without this an invalid key raised a 500 from
    httpx deep inside the request instead of a readable message.
    """
    key = (raw or "").strip()
    for ch in ("\r", "\n", "\t", "\u200b", "\u200c", "\u200d", "\ufeff"):
        key = key.replace(ch, "")
    key = key.strip()
    if not key:
        raise LlmError("API-nøglen er tom.")
    if not key.isascii() or not key.isprintable():
        offenders = sorted({ch for ch in key if not ch.isascii() or not ch.isprintable()})
        shown = " ".join(repr(ch) for ch in offenders[:5])
        raise LlmError(
            f"API-nøglen indeholder ugyldige tegn ({shown}). "
            "Kopiér nøglen igen fra openrouter.ai/keys — den må kun indeholde almindelige bogstaver og tal."
        )
    return key


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    model: str
    api_key: Optional[str] = None


def _chat_num_ctx() -> int:
    # 8192 is too small in practice: a course prompt plus retrieved passages
    # reached 8404 tokens in real use, and Ollama silently returns an empty
    # answer when the prompt overflows the window. 32768 is the largest window
    # both curated local models support.
    raw = os.getenv("CHAT_NUM_CTX", "32768").strip()
    try:
        value = int(raw)
    except ValueError:
        return 8192
    return value if value > 0 else 8192


def _chat_timeout_seconds() -> int:
    # Long-form generation (e.g. exercise drafting) with a 12B local model can
    # exceed two minutes, especially when Ollama must first load the model.
    raw = os.getenv("CHAT_TIMEOUT_SECONDS", "480").strip()
    try:
        value = int(raw)
    except ValueError:
        return 480
    return value if value > 0 else 480


def resolve_llm_config(settings: Settings) -> LlmConfig:
    """Resolve the active provider from the database, falling back to env.

    The database is the runtime source of truth so a teacher can switch
    provider without a restart; env values remain the bootstrap default.
    """
    # Imported lazily to avoid a circular import (db -> config -> llm).
    from .db import get_connection, get_llm_settings
    from .secrets_store import SecretsError, decrypt_secret

    stored = None
    try:
        with get_connection(settings) as conn:
            stored = get_llm_settings(conn)
    except Exception:
        # A database hiccup must not take chat down: fall back to local Ollama.
        stored = None

    if not stored:
        return LlmConfig(provider="ollama", model=settings.chat_model)

    provider = str(stored.get("provider") or "ollama").strip().lower()
    if provider not in VALID_PROVIDERS:
        provider = "ollama"
    model = str(stored.get("chat_model") or "").strip()

    if provider == "ollama":
        return LlmConfig(provider="ollama", model=model or settings.chat_model)

    encrypted = stored.get("api_key_encrypted")
    if not encrypted:
        raise LlmError(
            "OpenRouter is selected but no API key is stored. Add a key under AI-model settings."
        )
    try:
        api_key = decrypt_secret(str(encrypted))
    except SecretsError as exc:
        raise LlmError(str(exc)) from exc
    if not model:
        model = OPENROUTER_RECOMMENDED_MODELS[0]["id"]
    return LlmConfig(provider="openrouter", model=model, api_key=api_key)


def list_installed_ollama_models(settings: Settings) -> list[str]:
    """Chat models actually pulled on this machine.

    Never raises: the model menu is more useful with a short list than with an
    error, and Ollama being unreachable is not a reason to break settings.
    """
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            names = [str(m.get("name") or "") for m in resp.json().get("models") or []]
    except Exception:
        return []
    # bge-m3 embeds; it cannot answer, so it must not appear as a chat choice.
    return sorted(n for n in names if n and not n.startswith("bge-"))


def _generate_ollama(
    prompt: str, settings: Settings, model: str, max_tokens: Optional[int] = None
) -> str:
    url = f"{settings.ollama_base_url}/api/generate"
    keep_alive = os.getenv("CHAT_KEEP_ALIVE", "60s").strip() or "60s"
    # Streamed so the token count can be reported while the answer is being
    # written; the text is still assembled here and returned whole.
    payload: Dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": _chat_num_ctx(),
        },
    }
    if max_tokens:
        # A ceiling, not the target -- the prompt asks for brevity first.
        payload["options"]["num_predict"] = max_tokens  # type: ignore[index]
    who = usage_meter.begin()
    started = time.monotonic()
    pieces: list[str] = []
    data: Dict[str, object] = {}
    try:
        with httpx.Client(timeout=_chat_timeout_seconds()) as client:
            try:
                with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code == 404:
                        raise LlmError(
                            f"Modellen '{model}' findes ikke i Ollama. "
                            "Vælg en lokal model, eller skift udbyder til OpenRouter."
                        )
                    if resp.status_code >= 400:
                        resp.read()
                        resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except ValueError:
                            continue
                        piece = chunk.get("response")
                        if piece:
                            pieces.append(piece)
                            usage_meter.tick(who, len(pieces))
                        if chunk.get("done"):
                            data = chunk
            except httpx.ConnectError as exc:
                # The host is configurable (a laptop's own Ollama, or the lab's
                # GPU server through a tunnel), so the error has to say which
                # one failed -- a dropped tunnel looks like a broken model.
                raise LlmError(
                    f"Kunne ikke nå Ollama på {settings.ollama_base_url}. "
                    "Kører serveren, og er forbindelsen til den åben?"
                ) from exc
    finally:
        usage_meter.end(who)

    usage_meter.record(
        "ollama",
        seconds=time.monotonic() - started,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        # The final chunk carries the real count; the streamed pieces were only
        # ever an approximation for the live display.
        output_tokens=int(data.get("eval_count") or len(pieces)),
    )
    response = "".join(pieces) if pieces else data.get("response")
    if not isinstance(response, str):
        raise LlmError("Ollama response missing response.")
    if not response.strip():
        # An overlong prompt makes Ollama return an empty string rather than an
        # error, which would otherwise surface as a blank answer.
        raise LlmError(
            "Modellen returnerede et tomt svar. Prompten er sandsynligvis længere end "
            "modellens kontekstvindue (CHAT_NUM_CTX). Prøv færre kilder pr. svar, "
            "eller hæv CHAT_NUM_CTX."
        )
    return response.strip()


def _openrouter_headers(api_key: str) -> Dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    # Optional attribution headers used by OpenRouter's dashboard.
    referer = os.getenv("PUBLIC_BASE_URL", "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    headers["X-Title"] = os.getenv("OPENROUTER_APP_TITLE", "RUCAI").strip() or "RUCAI"
    return headers


def _generate_openrouter(
    prompt: str, model: str, api_key: str, max_tokens: Optional[int] = None
) -> str:
    started = time.monotonic()
    api_key = sanitize_api_key(api_key)
    payload: Dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens
    with httpx.Client(timeout=_chat_timeout_seconds()) as client:
        resp = client.post(
            f"{OPENROUTER_BASE_URL}/chat/completions",
            json=payload,
            headers=_openrouter_headers(api_key),
        )
    if resp.status_code == 401:
        raise LlmError("OpenRouter rejected the API key (401). Check the key under AI-model settings.")
    if resp.status_code == 402:
        raise LlmError("OpenRouter reports insufficient credit (402). Top up the account balance.")
    if resp.status_code == 429:
        raise LlmError("OpenRouter rate limit reached (429). Wait a moment and try again.")
    if resp.status_code >= 400:
        detail = ""
        try:
            body = resp.json()
            detail = str(body.get("error", {}).get("message") or "")[:300]
        except Exception:
            detail = resp.text[:200]
        raise LlmError(f"OpenRouter error {resp.status_code}: {detail}")

    data = resp.json()
    reported = data.get("usage") or {}
    usage_meter.record(
        "openrouter",
        int(reported.get("prompt_tokens") or 0),
        int(reported.get("completion_tokens") or 0),
        float(reported.get("cost") or 0.0),
        seconds=time.monotonic() - started,
    )
    choices = data.get("choices") or []
    if not choices:
        raise LlmError("OpenRouter returned no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        finish = choices[0].get("finish_reason")
        # Running out of room is a configuration problem, not a hiccup: asking
        # again would hit the same ceiling, so it is reported rather than
        # retried.
        if finish == "length":
            raise LlmError(
                f"Modellen '{model}' nåede sin grænse for svarlængde, før den skrev et svar. "
                "Ræsonnerende modeller bruger budgettet på at tænke først — hæv eller fjern grænsen."
            )
        # Anything else empty is treated as retryable. An earlier version asked
        # for finish_reason 'stop' *and* a reasoning field before retrying, and
        # a student hit an empty answer that matched neither, so the request
        # failed on the first try instead of the second.
        logger.info(
            "Empty answer from %s (finish_reason=%r, reasoning=%s)",
            model, finish, bool(message.get("reasoning")),
        )
        raise EmptyAnswer(f"Modellen '{model}' svarede uden indhold.")
    return content.strip()


def generate_with_config(
    prompt: str, settings: Settings, config: LlmConfig, max_tokens: Optional[int] = None
) -> str:
    if config.provider != "openrouter":
        return _generate_ollama(prompt, settings, config.model, max_tokens)
    if not config.api_key:
        raise LlmError("Missing OpenRouter API key.")
    for attempt in (1, 2):
        try:
            return _generate_openrouter(prompt, config.model, config.api_key, max_tokens)
        except EmptyAnswer:
            # Asking again is cheap, and a turn that produced only reasoning is
            # not a state the model stays stuck in.
            if attempt == 2:
                raise LlmError(
                    f"Modellen '{config.model}' svarede ikke to gange i træk. "
                    "Prøv igen, eller skift model under Indstillinger."
                )
            logger.info("Empty answer from %s; retrying once", config.model)
    raise LlmError("unreachable")


def generate_answer(prompt: str, settings: Settings, max_tokens: Optional[int] = None) -> str:
    """Single entry point used by chat, exercises, and course import.

    max_tokens caps the answer where a long one would cost more in waiting
    than it adds in substance; omitted everywhere else.
    """
    config = resolve_llm_config(settings)
    return generate_with_config(prompt, settings, config, max_tokens)
