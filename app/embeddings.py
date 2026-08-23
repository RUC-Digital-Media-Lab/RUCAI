import logging
import os
from typing import List

import httpx

from .config import Settings


logger = logging.getLogger("rucai.embeddings")

# bge-m3 accepts 8192 tokens, but dense academic prose -- citations, DOIs,
# hyphenation -- tokenises far above the usual ratio, so an 800-word chunk can
# still overflow. Measured identically against two hosts: the ceiling sits near
# 6100 characters for that kind of text.
# Measured 2026-08-23: the ceiling is the model's, not a setting we can raise.
# /api/embeddings rejects input above ~6,100 characters of dense academic text
# whether num_ctx is 4096, 8192 or absent. /api/embed accepts the same input
# only because it truncates by default -- with truncate=False it returns the
# same error at the same size. Switching to it would therefore not embed more
# text; it would silently drop the overflow instead of shrinking it visibly.
EMBED_OVERFLOW_MARKER = "exceeds the context length"
EMBED_SHRINK_FACTOR = 0.8
EMBED_MIN_CHARS = 500
EMBED_MAX_ATTEMPTS = 6


def embed_text(text: str, settings: Settings) -> List[float]:
    """Embed a chunk, shrinking it if the model refuses its length.

    A chunk too long for the embedder used to fail the whole document. The
    stored text is unaffected -- only the vector is built from a prefix, which
    costs some retrieval precision on that one chunk and saves the upload.
    """
    attempt = text
    for _ in range(EMBED_MAX_ATTEMPTS):
        try:
            return _embed_once(attempt, settings)
        except httpx.HTTPStatusError as exc:
            body = ""
            try:
                body = exc.response.text
            except Exception:
                body = ""
            too_long = EMBED_OVERFLOW_MARKER in body
            if not too_long or len(attempt) <= EMBED_MIN_CHARS:
                raise
            shortened = max(EMBED_MIN_CHARS, int(len(attempt) * EMBED_SHRINK_FACTOR))
            logger.warning(
                "Embedding input too long (%s chars); retrying with %s.",
                len(attempt),
                shortened,
            )
            attempt = attempt[:shortened]
    raise RuntimeError("Could not embed the text even after shortening it.")


def _embed_once(text: str, settings: Settings) -> List[float]:
    keep_alive = os.getenv("EMBED_KEEP_ALIVE", "45s").strip() or "45s"
    legacy_url = f"{settings.ollama_base_url}/api/embeddings"
    legacy_payload = {
        "model": settings.embed_model,
        "prompt": text,
        "keep_alive": keep_alive,
    }
    embed_url = f"{settings.ollama_base_url}/api/embed"
    embed_payload = {
        "model": settings.embed_model,
        "input": text,
        "keep_alive": keep_alive,
    }

    with httpx.Client(timeout=60) as client:
        try:
            resp = client.post(legacy_url, json=legacy_payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            # Newer Ollama uses /api/embed instead of /api/embeddings.
            if exc.response.status_code != 404:
                raise
            resp = client.post(embed_url, json=embed_payload)
            resp.raise_for_status()
            data = resp.json()

    embedding = data.get("embedding")
    if isinstance(embedding, list):
        return embedding

    embeddings = data.get("embeddings")
    if isinstance(embeddings, list) and embeddings:
        first = embeddings[0]
        if isinstance(first, list):
            return first

    raise RuntimeError("Ollama embedding response missing embedding vector.")
