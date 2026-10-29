"""Token and energy accounting for a login session.

The counts are measured, not estimated: Ollama reports prompt_eval_count and
eval_count, hosted providers report a usage block. Energy figures are
estimates; SDU uses a separately labelled benchmark proxy, never Gemma's factor.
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

# ML.ENERGY v3, lm-arena-chat, DeepSeek V3.1 FP8 on 8 B200 GPUs:
# min/max of all 11 published configurations (max_num_seqs 8..3072).
# GPU energy is normalized by OUTPUT tokens, including the benchmark's
# prefill workload. Do not also multiply input tokens or scale by GPU count.
# This is a reference scenario for V4.1 at SDU, NOT a measured SDU footprint
# or a confidence interval. See docs/model-tests/sdu-energy-method-2026-10-21.md.
# All 11 runs, J per output token. The interface shows their average: a range
# from the least to the most efficient run spans fourteen times, and a teacher
# asked for one figure to hold on to. It is stated as an average.
SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN = (
    8.565539030815744, 6.066418282288274, 4.389352963025634, 2.9196806888839,
    1.9363851610857714, 1.3090927025194032, 0.9634798672299785, 0.904697738474797,
    0.7720661413385848, 0.630142091962096, 0.6063442759413469,
)
SDU_REFERENCE_J_PER_OUTPUT_TOKEN = (min(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN), max(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN))
SDU_AVERAGE_J_PER_OUTPUT_TOKEN = sum(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN) / len(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN)
SDU_ENERGY_SOURCE = "https://ml.energy/leaderboard/"


def sdu_energy_estimate(output_tokens: int) -> Optional[dict[str, object]]:
    if output_tokens <= 0:
        return None
    low, high = SDU_REFERENCE_J_PER_OUTPUT_TOKEN
    return {
        "low_wh": output_tokens * low / 3600,
        "high_wh": output_tokens * high / 3600,
        "average_wh": output_tokens * SDU_AVERAGE_J_PER_OUTPUT_TOKEN / 3600,
        "method": "deepseek-v3.1-b200-chat-reference-v1",
        "scope": "gpu_only",
        "measured_at_sdu": False,
        "source_url": SDU_ENERGY_SOURCE,
    }

def energy_summary(local_wh: float, sdu_output_tokens: int) -> dict[str, float]:
    """One figure for the bar: what the local model measured plus SDU's
    average estimate, and how much of a phone charge that is."""
    wh = float(local_wh) + max(0, int(sdu_output_tokens)) * SDU_AVERAGE_J_PER_OUTPUT_TOKEN / 3600
    return {"average_wh": round(wh, 4), "average_phone_charges": round(wh / WH_PER_PHONE_CHARGE, 4)}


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
    # SDU remains a subset of remote; OpenRouter must not inherit its proxy.
    sdu_input_tokens: int = 0
    sdu_output_tokens: int = 0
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
            "sdu_input_tokens": self.sdu_input_tokens,
            "sdu_output_tokens": self.sdu_output_tokens,
            "sdu_tokens": self.sdu_input_tokens + self.sdu_output_tokens,
            "sdu_energy_estimate": sdu_energy_estimate(self.sdu_output_tokens),
            "local_wh": round(self.local_wh, 4),
            "local_kwh": round(self.local_wh / 1000, 7),
            "remote_cost_usd": round(self.remote_cost_usd, 6),
            "seconds": round(self.seconds, 1),
            "phone_charges": round(self.phone_charges, 4),
            "wh_per_token": WH_PER_TOKEN_LOCAL,
            "wh_per_phone_charge": WH_PER_PHONE_CHARGE,
            **energy_summary(self.local_wh, self.sdu_output_tokens),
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
            # Only generation on our own GPU has a measured electricity figure.
            if provider in ("openrouter", "sdu"):
                usage.remote_input_tokens += max(0, int(input_tokens))
                usage.remote_output_tokens += max(0, int(output_tokens))
                usage.remote_cost_usd += max(0.0, float(cost_usd or 0.0))
                if provider == "sdu":
                    usage.sdu_input_tokens += max(0, int(input_tokens))
                    usage.sdu_output_tokens += max(0, int(output_tokens))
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
    # The answer as far as it has been written, so the page can show it
    # appearing instead of a spinner.
    text: str = ""


_progress: Dict[str, Progress] = {}


def begin(username: Optional[str] = None) -> Optional[str]:
    who = username or current_user.get() or ""
    if not who:
        return None
    with _lock:
        _progress[who] = Progress(started_at=time.monotonic(), streaming=False)
    return who


def tick(who: Optional[str], output_tokens: int, text: Optional[str] = None) -> None:
    if not who:
        return
    with _lock:
        item = _progress.get(who)
        if item:
            item.output_tokens = max(item.output_tokens, int(output_tokens))
            item.streaming = True
            if text is not None:
                item.text = text[-40000:]


def end(who: Optional[str]) -> None:
    if not who:
        return
    with _lock:
        _progress.pop(who, None)


# ---- The queue for the local model ------------------------------------------
# The GPU answers a few questions at a time and the rest wait in Ollama's own
# queue, in the order they arrived. A class asking at once can wait minutes,
# and a student who sees only "Tænker ..." thinks RUCAI has stopped. Each local
# generation takes a ticket here, so a student can be told how many are ahead.

_queue: list = []
_queue_counter = 0


def _slots() -> int:
    """How many questions Ollama answers at once (OLLAMA_NUM_PARALLEL on the
    model server); those are being answered, not waiting."""
    import os

    try:
        return max(1, int(os.getenv("RUCAI_OLLAMA_SLOTS", "1")))
    except ValueError:
        return 1


def enqueue_local(who: Optional[str]) -> int:
    global _queue_counter
    with _lock:
        _queue_counter += 1
        ticket = _queue_counter
        _queue.append((ticket, who or ""))
    return ticket


def dequeue_local(ticket: int) -> None:
    with _lock:
        for i, (t, _who) in enumerate(_queue):
            if t == ticket:
                del _queue[i]
                break


def queue_position(who: str) -> Dict[str, object]:
    """How many local questions are ahead of this user's oldest one, and
    whether its answer has started to arrive."""
    with _lock:
        mine = next((i for i, (_t, w) in enumerate(_queue) if w and w == who), None)
        item = _progress.get(who)
        answering = bool(item and item.streaming)
        if mine is None:
            return {"waiting": False, "ahead": 0, "answering": answering}
        ahead = max(0, mine - (_slots() - 1))
        return {"waiting": not answering, "ahead": 0 if answering else ahead, "answering": answering}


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
            "text": item.text,
        }
