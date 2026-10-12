"""Opening hours for a student window.

A window with no opening hours is always open. That is the default, and the
right one for supervision, where project work happens in group rooms and in
the evening rather than in class.

With opening hours, a window answers only inside them. The check runs on the
server against Copenhagen time, so a student cannot get round it from the
browser, and "Monday 10-12" means Danish Monday 10-12 in summer and winter
time alike -- not whatever the server's own clock happens to be set to.

The point is pedagogical, not a restriction on AI as such: a window that is
open only during the session is used in the room, in groups, with the
teacher there (IKH's draft principles, section 4 and 7.B.9).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Copenhagen")

# A week of three sessions a day is already far beyond any timetable; the cap
# only stops a malformed client from storing something absurd.
MAX_SLOTS = 21

_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")

_DAYS = {
    "da": ["mandag", "tirsdag", "onsdag", "torsdag", "fredag", "lørdag", "søndag"],
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
}


@dataclass(frozen=True)
class Slot:
    day: int  # 0 = Monday, as datetime.weekday()
    start: time
    end: time


def _parse_time(value: Any) -> time:
    if not isinstance(value, str) or not _TIME.match(value):
        raise ValueError("Tidspunkter skal skrives som TT:MM, fx 10:00.")
    hours, minutes = value.split(":")
    return time(int(hours), int(minutes))


def parse_slots(raw: Any) -> list[Slot]:
    """Validate stored or submitted opening hours.

    None and an empty list both mean "always open". Anything malformed raises
    ValueError with a message fit to show a teacher.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("Åbningstider skal være en liste af tidsrum.")
    if len(raw) > MAX_SLOTS:
        raise ValueError(f"Højst {MAX_SLOTS} tidsrum pr. vindue.")
    slots: list[Slot] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Hvert tidsrum skal have en dag, et start- og et sluttidspunkt.")
        day = item.get("day")
        # bool is an int in Python; True must not quietly mean Tuesday.
        if isinstance(day, bool) or not isinstance(day, int) or not 0 <= day <= 6:
            raise ValueError("Ugedagen er ugyldig.")
        start = _parse_time(item.get("start"))
        end = _parse_time(item.get("end"))
        if end <= start:
            # Overnight slots are refused rather than guessed at: a teaching
            # window that runs past midnight is almost certainly a typo.
            raise ValueError("Et tidsrum skal slutte, efter det begynder.")
        slots.append(Slot(day, start, end))
    return sorted(slots, key=lambda s: (s.day, s.start))


def to_json(slots: list[Slot]) -> list[dict[str, Any]]:
    return [
        {"day": s.day, "start": s.start.strftime("%H:%M"), "end": s.end.strftime("%H:%M")}
        for s in slots
    ]


def _local(now: Optional[datetime]) -> datetime:
    if now is None:
        return datetime.now(TZ)
    if now.tzinfo is None:
        # A naive time would be read as whatever the server's zone is, which
        # is exactly the ambiguity this module exists to remove.
        raise ValueError("now must be timezone-aware")
    return now.astimezone(TZ)


def is_open(slots: list[Slot], now: Optional[datetime] = None) -> bool:
    """True inside a slot (start inclusive, end exclusive) or with no slots."""
    if not slots:
        return True
    local = _local(now)
    moment = local.time()
    return any(s.day == local.weekday() and s.start <= moment < s.end for s in slots)


def closes_at(slots: list[Slot], now: Optional[datetime] = None) -> Optional[datetime]:
    """When the slot the window is open in ends, or None if it is not in one."""
    if not slots:
        return None
    local = _local(now)
    moment = local.time()
    for s in slots:
        if s.day == local.weekday() and s.start <= moment < s.end:
            return datetime.combine(local.date(), s.end, tzinfo=TZ)
    return None


def next_opening(slots: list[Slot], now: Optional[datetime] = None) -> Optional[datetime]:
    """The next time a slot starts, looking up to a week ahead."""
    if not slots:
        return None
    local = _local(now)
    for offset in range(0, 8):
        day = (local + timedelta(days=offset)).date()
        for s in slots:
            if s.day != day.weekday():
                continue
            start = datetime.combine(day, s.start, tzinfo=TZ)
            if start > local:
                return start
    return None


def describe_moment(moment: datetime, language: str = "da") -> str:
    """'torsdag kl. 13:00' / 'Thursday at 13:00'."""
    lang = "en" if (language or "da").lower().startswith("en") else "da"
    local = moment.astimezone(TZ)
    day = _DAYS[lang][local.weekday()]
    clock = local.strftime("%H:%M")
    return f"{day} at {clock}" if lang == "en" else f"{day} kl. {clock}"


def closed_message(slots: list[Slot], now: Optional[datetime] = None, language: str = "da") -> str:
    """What a student is told when they ask outside the opening hours."""
    upcoming = next_opening(slots, now)
    if language.lower().startswith("en"):
        base = "This chat window is closed right now."
        return f"{base} It opens again {describe_moment(upcoming, 'en')}." if upcoming else base
    base = "Chatvinduet er lukket lige nu."
    return f"{base} Det åbner igen {describe_moment(upcoming, 'da')}." if upcoming else base


def status(slots: list[Slot], now: Optional[datetime] = None) -> dict[str, Any]:
    """Everything a client needs to show the window's state."""
    local = _local(now)
    upcoming = next_opening(slots, local)
    closing = closes_at(slots, local)
    return {
        "opening_hours": to_json(slots),
        "open_now": is_open(slots, local),
        "next_open": upcoming.isoformat() if upcoming else None,
        "closes_at": closing.isoformat() if closing else None,
    }
