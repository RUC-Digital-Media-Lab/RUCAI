"""Token and energy accounting for a login session.

The counts are measured, not estimated: Ollama reports prompt_eval_count and
eval_count, OpenRouter reports a usage block. Only the energy figure is an
estimate, and only for local generation.
"""

from __future__ import annotations

import logging
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Dict, Optional


# Whole-computer electricity per token processed, measured on HumanEval against
# Gemma-4-26B-A4B-Q4: 70.583 Wh over 70,545 input+output tokens. It covers the
# machine during request execution and excludes model loading and idle time.
# It describes one local machine, so it must never be applied to tokens a
# hosted provider generated on hardware we did not measure.
WH_PER_TOKEN_LOCAL = 70.583 / 70545

# A full smartphone charge, used to make the electricity figure imaginable.
# A round number for a typical handset battery -- current phones sit roughly
# between 12 and 20 Wh -- and stated in the interface as the assumption it is.
WH_PER_PHONE_CHARGE = 15.0

logger = logging.getLogger("rucai.usage")


def semester_start(now: Optional[datetime] = None) -> datetime:
    """Start of the current teaching semester: spring runs Jan-Jun, autumn
    Jul-Dec, matching how courses are filed."""
    moment = now or datetime.now(timezone.utc)
    month = 1 if moment.month <= 6 else 7
    return moment.replace(month=month, day=1, hour=0, minute=0, second=0, microsecond=0)


# Set by the auth dependency so generation deep in the call stack can be
# attributed without threading a username through every signature.
current_user: ContextVar[Optional[str]] = ContextVar("rucai_current_user", default=None)


@dataclass
class Usage:
    local_input_tokens: int = 0
    local_output_tokens: int = 0
    remote_input_tokens: int = 0
    remote_output_tokens: int = 0
    remote_cost_usd: float = 0.0
    requests: int = 0
    seconds: float = 0.0

    @property
    def local_tokens(self) -> int:
        return self.local_input_tokens + self.local_output_tokens

    @property
    def remote_tokens(self) -> int:
        return self.remote_input_tokens + self.remote_output_tokens

    @property
    def total_tokens(self) -> int:
        return self.local_tokens + self.remote_tokens

    @property
    def local_wh(self) -> float:
        return self.local_tokens * WH_PER_TOKEN_LOCAL

    @property
    def phone_charges(self) -> float:
        return self.local_wh / WH_PER_PHONE_CHARGE

    def as_dict(self) -> Dict[str, object]:
        return {
            "requests": self.requests,
            "total_tokens": self.total_tokens,
            "local_tokens": self.local_tokens,
            "remote_tokens": self.remote_tokens,
            "local_wh": round(self.local_wh, 4),
            "local_kwh": round(self.local_wh / 1000, 7),
            "remote_cost_usd": round(self.remote_cost_usd, 6),
            "seconds": round(self.seconds, 1),
            "phone_charges": round(self.phone_charges, 4),
            "wh_per_token": WH_PER_TOKEN_LOCAL,
            "wh_per_phone_charge": WH_PER_PHONE_CHARGE,
        }


_lock = threading.Lock()
_sessions: Dict[str, Usage] = {}


def record(
    provider: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float = 0.0,
    username: Optional[str] = None,
    persist: bool = True,
    seconds: float = 0.0,
) -> None:
    """Never raises: accounting must not be able to fail a real answer."""
    try:
        who = username or current_user.get() or ""
        if not who:
            return
        if persist:
            _persist(
                who,
                provider,
                int(input_tokens or 0),
                int(output_tokens or 0),
                float(cost_usd or 0.0),
                float(seconds or 0.0),
            )
        with _lock:
            usage = _sessions.setdefault(who, Usage())
            usage.requests += 1
            usage.seconds += max(0.0, float(seconds or 0.0))
            if provider == "openrouter":
                usage.remote_input_tokens += max(0, int(input_tokens))
                usage.remote_output_tokens += max(0, int(output_tokens))
                usage.remote_cost_usd += max(0.0, float(cost_usd or 0.0))
            else:
                usage.local_input_tokens += max(0, int(input_tokens))
                usage.local_output_tokens += max(0, int(output_tokens))
    except Exception:
        return


def get(username: str) -> Usage:
    with _lock:
        return _sessions.get(username, Usage())


def reset(username: str) -> None:
    with _lock:
        _sessions.pop(username, None)


def _persist(username: str, provider: str, inp: int, out: int, cost: float, seconds: float = 0.0) -> None:
    """A row per generation, so the totals survive a restart.

    Failure is logged and swallowed: an unrecorded token is a worse outcome
    than a failed answer only in a spreadsheet.
    """
    try:
        from .config import load_settings
        from .db import get_connection, insert_usage_event

        with get_connection(load_settings()) as conn:
            insert_usage_event(conn, username, provider, inp, out, cost, seconds)
            conn.commit()
    except Exception:
        logger.warning("Could not store the usage event", exc_info=True)


# --- Live progress ---------------------------------------------------------
# What the bar shows while an answer is being written. Kept in memory only:
# it describes a request that is still in flight.

@dataclass
class Progress:
    started_at: float = 0.0
    output_tokens: int = 0
    streaming: bool = False


_progress: Dict[str, Progress] = {}


def begin(username: Optional[str] = None) -> Optional[str]:
    who = username or current_user.get() or ""
    if not who:
        return None
    with _lock:
        _progress[who] = Progress(started_at=time.monotonic(), streaming=False)
    return who


def tick(who: Optional[str], output_tokens: int) -> None:
    if not who:
        return
    with _lock:
        item = _progress.get(who)
        if item:
            item.output_tokens = max(item.output_tokens, int(output_tokens))
            item.streaming = True


def end(who: Optional[str]) -> None:
    if not who:
        return
    with _lock:
        _progress.pop(who, None)


def progress(username: str) -> Optional[Dict[str, object]]:
    with _lock:
        item = _progress.get(username)
        if not item:
            return None
        return {
            "seconds": round(time.monotonic() - item.started_at, 1),
            "output_tokens": item.output_tokens,
            # False for providers that only report tokens at the end, so the
            # bar can show time without implying a count it does not have.
            "counting": item.streaming,
        }
