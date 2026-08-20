"""Token and energy accounting for a login session.

The counts are measured, not estimated: Ollama reports prompt_eval_count and
eval_count, OpenRouter reports a usage block. Only the energy figure is an
estimate, and only for local generation.
"""

from __future__ import annotations

import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, Optional


# Whole-computer electricity per token processed, measured on HumanEval against
# Gemma-4-26B-A4B-Q4: 70.583 Wh over 70,545 input+output tokens. It covers the
# machine during request execution and excludes model loading and idle time.
# It describes one local machine, so it must never be applied to tokens a
# hosted provider generated on hardware we did not measure.
WH_PER_TOKEN_LOCAL = 70.583 / 70545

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

    def as_dict(self) -> Dict[str, object]:
        return {
            "requests": self.requests,
            "total_tokens": self.total_tokens,
            "local_tokens": self.local_tokens,
            "remote_tokens": self.remote_tokens,
            "local_wh": round(self.local_wh, 4),
            "local_kwh": round(self.local_wh / 1000, 7),
            "remote_cost_usd": round(self.remote_cost_usd, 6),
            "wh_per_token": WH_PER_TOKEN_LOCAL,
        }


_lock = threading.Lock()
_sessions: Dict[str, Usage] = {}


def record(
    provider: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float = 0.0,
    username: Optional[str] = None,
) -> None:
    """Never raises: accounting must not be able to fail a real answer."""
    try:
        who = username or current_user.get() or ""
        if not who:
            return
        with _lock:
            usage = _sessions.setdefault(who, Usage())
            usage.requests += 1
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
