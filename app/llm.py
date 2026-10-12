from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from . import gpu_health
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
    # Gemma 4 26B MoE was here until 2026-09-25. It measured faster (158 tok/s
    # against 86) and cited more sources, but the students are pinned to the
    # 12B and the GPU holds only one of them: a teacher on the 26B made every
    # switch between the two reload a model, and its Danish prose read worse.
    # Two local choices that looked alike only confused people.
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

# gemma4:12b-it-qat is deliberately absent. It is the fastest local build we
# measured and the smallest, but it mangles long compound and inflected Danish
# words -- "delingsstyret" for deltagerstyret, "vejderen" for vejlederen,
# "Tredjejl" for Tredje, in three separate sessions. Quantisation blurs the
# low-probability final tokens of long Danish words; English barely suffers.
# Neither the dense 12B nor the MoE did this. Not a candidate for Danish
# teaching use, however tempting the throughput looks.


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


def _thinking_on() -> bool:
    return os.getenv("CHAT_THINKING", "").strip().lower() in {"on", "1", "true"}


def _openrouter_timeout_seconds() -> int:
    # Shorter than the local ceiling: a remote model that has not answered in
    # three minutes is stuck, not busy, and the teacher is better served by a
    # clear error than by a spinner that never ends.
    raw = os.getenv("OPENROUTER_TIMEOUT_SECONDS", "180").strip()
    try:
        value = int(raw)
    except ValueError:
        return 180
    return value if value > 0 else 180


def _offered_ollama_models(settings: Settings) -> set[str]:
    offered = {m["id"] for m in OLLAMA_RECOMMENDED_MODELS}
    offered.update(x.strip() for x in os.getenv("CHAT_MODEL_OPTIONS", "").split(",") if x.strip())
    offered.add(str(settings.chat_model or "").strip())
    return offered


def resolve_llm_config(settings: Settings, username: Optional[str] = None) -> LlmConfig:
    """Resolve the provider this user has chosen, falling back to env.

    The database is the runtime source of truth so a teacher can switch
    provider without a restart; env values remain the bootstrap default. The
    choice is per user: without an explicit username it is the one making the
    current request, which the middleware records for the usage meter.
    """
    # Imported lazily to avoid a circular import (db -> config -> llm).
    from .db import get_connection, get_llm_settings
    from .secrets_store import SecretsError, decrypt_secret

    who = username if username is not None else (usage_meter.current_user.get() or None)
    stored = None
    try:
        with get_connection(settings) as conn:
            stored = get_llm_settings(conn, who)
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
        # A model taken out of the menu stays stored for whoever chose it; it
        # must not keep running where no one can see or change the choice.
        if model and model not in _offered_ollama_models(settings):
            logger.info("Stored model %s is no longer offered; using %s", model, settings.chat_model)
            model = ""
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
    prompt: str,
    settings: Settings,
    model: str,
    max_tokens: Optional[int] = None,
    messages: Optional[List[Dict[str, str]]] = None,
) -> str:
    # A conversation goes to /api/chat as messages, so the model's own chat
    # template marks the system prompt and who said what; a single prompt
    # goes to /api/generate as before.
    url = f"{settings.ollama_base_url}/api/chat" if messages else f"{settings.ollama_base_url}/api/generate"
    keep_alive = os.getenv("CHAT_KEEP_ALIVE", "60s").strip() or "60s"
    # Streamed so the token count can be reported while the answer is being
    # written; the text is still assembled here and returned whole.
    payload: Dict[str, object] = {
        "model": model,
        "stream": True,
        "keep_alive": keep_alive,
        # Gemma 4 spends most of a turn on a reasoning block that Ollama
        # filters out of the answer, so the reader waits for text they never
        # see. Measured on our own server against the same question:
        # 12B 12.9s -> 6.8s, 26B MoE 18.7s -> 3.7s, and the answer came back
        # LONGER both times. First visible character: 8-16s -> 0.4s.
        # Models with no thinking capability accept the flag and ignore it.
        # Set CHAT_THINKING=on to get it back for a model that needs it.
        "think": _thinking_on(),
        "options": {
            "num_ctx": _chat_num_ctx(),
        },
    }
    if messages:
        payload["messages"] = messages
    else:
        payload["prompt"] = prompt
    if max_tokens:
        # A ceiling, not the target -- the prompt asks for brevity first.
        payload["options"]["num_predict"] = max_tokens  # type: ignore[index]
    who = usage_meter.begin()
    # A place in line for the local model, so waiting students can be told.
    ticket = usage_meter.enqueue_local(who)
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
                        piece = chunk.get("response") or (chunk.get("message") or {}).get("content")
                        if piece:
                            pieces.append(piece)
                            usage_meter.tick(who, len(pieces), "".join(pieces))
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
        usage_meter.dequeue_local(ticket)
        usage_meter.end(who)

    usage_meter.record(
        "ollama",
        seconds=time.monotonic() - started,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        # The final chunk carries the real count; the streamed pieces were only
        # ever an approximation for the live display.
        output_tokens=int(data.get("eval_count") or len(pieces)),
    )
    gpu_health.record_generation(data.get("eval_count"), data.get("eval_duration"))
    response = "".join(pieces) if pieces else (data.get("response") or (data.get("message") or {}).get("content"))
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


def _openrouter_provider_sort() -> Optional[str]:
    """Which hosts OpenRouter should prefer for a model. DeepSeek is served by
    several, at very different speeds; 'throughput' asks for the fastest.
    Set OPENROUTER_PROVIDER_SORT to 'price', 'latency' or 'none'."""
    value = os.getenv("OPENROUTER_PROVIDER_SORT", "throughput").strip().lower()
    return value if value in ("throughput", "price", "latency") else None


def _openrouter_error(resp: httpx.Response, model: str) -> LlmError:
    if resp.status_code == 401:
        return LlmError("OpenRouter rejected the API key (401). Check the key under AI-model settings.")
    if resp.status_code == 402:
        return LlmError("OpenRouter reports insufficient credit (402). Top up the account balance.")
    if resp.status_code == 429:
        return LlmError("OpenRouter rate limit reached (429). Wait a moment and try again.")
    detail = ""
    try:
        body = resp.json()
        detail = str(body.get("error", {}).get("message") or "")[:300]
    except Exception:
        detail = resp.text[:200]
    return LlmError(f"OpenRouter error {resp.status_code}: {detail}")


def _generate_openrouter(
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: Optional[int] = None,
    messages: Optional[List[Dict[str, str]]] = None,
) -> str:
    started = time.monotonic()
    api_key = sanitize_api_key(api_key)
    payload: Dict[str, object] = {
        "model": model,
        "messages": messages or [{"role": "user", "content": prompt}],
        # Streamed, so the teacher sees the answer as it is written instead
        # of a spinner for the minute or more a hosted model can take; the
        # text is still assembled here and returned whole.
        "stream": True,
        "usage": {"include": True},
    }
    sort = _openrouter_provider_sort()
    if sort:
        payload["provider"] = {"sort": sort}
    if not _thinking_on():
        # DeepSeek V4 Flash on rucai.dk: one question spent 6,073 output tokens
        # and 269s, nearly all of it hidden reasoning, and the teacher saw only
        # a spinner. Without reasoning the same RUCAI prompt answered in ~23s.
        # Same switch as the local models: CHAT_THINKING=on brings it back.
        payload["reasoning"] = {"enabled": False}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    ceiling = _openrouter_timeout_seconds()
    # Registered so the usage bar shows the seconds ticking while the remote
    # model works; without it a slow answer looked like nothing was happening.
    who = usage_meter.begin()
    pieces: list[str] = []
    usage: Dict[str, object] = {}
    finish = None
    saw_reasoning = False
    try:
        with httpx.Client(timeout=httpx.Timeout(ceiling, connect=30)) as client:
            for attempt in (1, 2):
                with client.stream(
                    "POST", f"{OPENROUTER_BASE_URL}/chat/completions", json=payload, headers=_openrouter_headers(api_key)
                ) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        if attempt == 1 and resp.status_code == 400 and "reasoning" in payload and "reason" in resp.text.lower():
                            # A model that cannot switch reasoning off refuses the
                            # field; ask again the plain way rather than fail.
                            payload.pop("reasoning")
                            continue
                        raise _openrouter_error(resp, model)
                    for line in resp.iter_lines():
                        if time.monotonic() - started > ceiling:
                            raise httpx.ReadTimeout("OpenRouter answer took too long")
                        # Server-sent events: "data: {...}", comments start with ":".
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        if chunk.get("error"):
                            message = str((chunk["error"] or {}).get("message") or chunk["error"])[:300]
                            raise LlmError(f"OpenRouter error: {message}")
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if delta.get("reasoning"):
                                saw_reasoning = True
                            piece = delta.get("content")
                            if piece:
                                pieces.append(piece)
                                usage_meter.tick(who, len(pieces), "".join(pieces))
                            if choice.get("finish_reason"):
                                finish = choice.get("finish_reason")
                break
    except httpx.TimeoutException as exc:
        raise LlmError(
            f"Modellen '{model}' svarede ikke inden for {ceiling} sekunder. "
            "Prøv igen, eller skift model under Indstillinger."
        ) from exc
    finally:
        usage_meter.end(who)
    usage_meter.record(
        "openrouter",
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or len(pieces)),
        float(usage.get("cost") or 0.0),
        seconds=time.monotonic() - started,
    )
    content = "".join(pieces)
    if not content.strip():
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
        logger.info("Empty answer from %s (finish_reason=%r, reasoning=%s)", model, finish, saw_reasoning)
        raise EmptyAnswer(f"Modellen '{model}' svarede uden indhold.")
    return content.strip()


def generate_with_config(
    prompt: str,
    settings: Settings,
    config: LlmConfig,
    max_tokens: Optional[int] = None,
    messages: Optional[List[Dict[str, str]]] = None,
) -> str:
    if config.provider != "openrouter":
        if messages:
            return _generate_ollama(prompt, settings, config.model, max_tokens, messages=messages)
        return _generate_ollama(prompt, settings, config.model, max_tokens)
    if not config.api_key:
        raise LlmError("Missing OpenRouter API key.")
    for attempt in (1, 2):
        try:
            if messages:
                return _generate_openrouter(prompt, config.model, config.api_key, max_tokens, messages=messages)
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


def chat_with_config(
    messages: List[Dict[str, str]], settings: Settings, config: LlmConfig, max_tokens: Optional[int] = None
) -> str:
    """A conversation, as the chat APIs take one: a system message, the turns
    so far, and the new question last."""
    return generate_with_config("", settings, config, max_tokens, messages=messages)


def generate_answer(prompt: str, settings: Settings, max_tokens: Optional[int] = None) -> str:
    """Single entry point used by chat, exercises, and course import.

    max_tokens caps the answer where a long one would cost more in waiting
    than it adds in substance; omitted everywhere else.
    """
    config = resolve_llm_config(settings)
    return generate_with_config(prompt, settings, config, max_tokens)
