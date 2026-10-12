"""Is the model actually running on the graphics card?

An NVIDIA driver update once left the kernel module and the userspace library
at different versions. Ollama could no longer reach the GPU, fell back to the
CPU without a word, and answers that take a few seconds took five minutes.
Nothing told anyone: teachers and students simply waited, and assumed RUCAI
was slow.

Two signals, because neither is enough alone:

- Ollama's /api/ps says, for every loaded model, how much of it sits in
  video memory. A model with nothing there runs on the CPU. But it only knows
  about models that are loaded, so on a cold server it has nothing to say.
- The last answer's own speed. Ollama reports how many tokens it wrote and
  how long that took. A 12B model on the 4090 writes about 90 per second; on
  the CPU it wrote two or three. This catches a slowdown whatever its cause.

The check never blocks an answer and never raises. If Ollama cannot be
reached the status is "unknown", and the chat itself will say what failed.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Dict, List, Optional

import httpx

logger = logging.getLogger("rucai.gpu")

STATUS_OK = "ok"
STATUS_CPU = "cpu"
STATUS_PARTIAL = "partial"
STATUS_SLOW = "slow"
STATUS_UNKNOWN = "unknown"

# Below this share of a model in video memory, the rest runs on the CPU and
# the whole model runs at the CPU's pace.
_PARTIAL_VRAM_SHARE = 0.9
# A short answer's speed is dominated by start-up cost, so it says nothing.
_MIN_TOKENS_FOR_SPEED = 20
# A measurement this old no longer describes the server.
_SPEED_MAX_AGE_SECONDS = 20 * 60
_PS_CACHE_SECONDS = 10.0

_lock = threading.Lock()
_last_speed: Optional[tuple[float, float]] = None  # (monotonic time, tokens per second)
_ps_cache: Optional[tuple[float, Optional[List[Dict[str, object]]]]] = None
_last_status: str = STATUS_OK


def slow_threshold() -> float:
    """Tokens per second below which an answer counts as slow.

    Fifteen is far below what any model we run manages on the GPU and far
    above what the CPU managed, so it does not need tuning per model.
    """
    try:
        return float(os.getenv("GPU_SLOW_TOKENS_PER_SECOND", "15"))
    except ValueError:
        return 15.0


def record_generation(eval_count: object, eval_duration_ns: object) -> None:
    """Remember how fast the last local answer was written."""
    global _last_speed
    try:
        tokens = int(eval_count or 0)
        seconds = int(eval_duration_ns or 0) / 1e9
    except (TypeError, ValueError):
        return
    if tokens < _MIN_TOKENS_FOR_SPEED or seconds <= 0:
        return
    with _lock:
        _last_speed = (time.monotonic(), tokens / seconds)


def _recent_speed() -> Optional[float]:
    with _lock:
        if _last_speed is None:
            return None
        at, speed = _last_speed
    if time.monotonic() - at > _SPEED_MAX_AGE_SECONDS:
        return None
    return speed


def _loaded_models(base_url: str) -> Optional[List[Dict[str, object]]]:
    """What Ollama has loaded, or None when it cannot be asked."""
    global _ps_cache
    now = time.monotonic()
    with _lock:
        if _ps_cache is not None and now - _ps_cache[0] < _PS_CACHE_SECONDS:
            return _ps_cache[1]
    models: Optional[List[Dict[str, object]]]
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url}/api/ps")
            resp.raise_for_status()
            raw = resp.json().get("models") or []
        models = [
            {
                "name": str(m.get("name") or m.get("model") or ""),
                "size": int(m.get("size") or 0),
                "size_vram": int(m.get("size_vram") or 0),
            }
            for m in raw
            if isinstance(m, dict)
        ]
    except (httpx.HTTPError, ValueError, TypeError):
        models = None
    with _lock:
        _ps_cache = (now, models)
    return models


def check(base_url: str) -> Dict[str, object]:
    """The server's state as the interface should describe it."""
    global _last_status
    models = _loaded_models(base_url)
    speed = _recent_speed()

    status = STATUS_OK if models is not None else STATUS_UNKNOWN
    on_cpu = []
    for m in models or []:
        size = int(m["size"])
        vram = int(m["size_vram"])
        if size <= 0:
            continue
        if vram == 0:
            status = STATUS_CPU
            on_cpu.append(m["name"])
        elif vram < size * _PARTIAL_VRAM_SHARE and status != STATUS_CPU:
            status = STATUS_PARTIAL
            on_cpu.append(m["name"])
    if status in {STATUS_OK, STATUS_UNKNOWN} and speed is not None and speed < slow_threshold():
        status = STATUS_SLOW

    degraded = status in {STATUS_CPU, STATUS_PARTIAL, STATUS_SLOW}
    with _lock:
        changed = status != _last_status
        _last_status = status
    if changed and degraded:
        # Once per change, so the journal shows when it started without a
        # line for every page that asks.
        logger.warning(
            "GPU check: %s (models off the GPU: %s, last speed: %s tok/s)",
            status,
            ", ".join(on_cpu) or "none",
            f"{speed:.1f}" if speed is not None else "n/a",
        )
    elif changed and status == STATUS_OK:
        logger.info("GPU check: back to normal")

    return {
        "status": status,
        "degraded": degraded,
        "tokens_per_second": round(speed, 1) if speed is not None else None,
        "models_off_gpu": on_cpu,
    }


def reset() -> None:
    """For tests: forget every measurement."""
    global _last_speed, _ps_cache, _last_status
    with _lock:
        _last_speed = None
        _ps_cache = None
        _last_status = STATUS_OK
