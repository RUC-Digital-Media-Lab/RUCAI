"""Opening hours for student windows.

A window that is open only during the session is used in the room, in
groups, with the teacher there. The check runs on the server against
Copenhagen time, so these tests pin the three things that matter most: it
follows Danish wall-clock time through summer and winter time, it cannot be
fooled by malformed input, and a closed window says so without signing the
student out.
"""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import opening_hours as hours
from app.auth import hash_password

# Monday 10-12 and Thursday 13-15: a course that meets twice a week.
WEEK = [
    {"day": 0, "start": "10:00", "end": "12:00"},
    {"day": 3, "start": "13:00", "end": "15:00"},
]


def cph(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=hours.TZ)


# ---- the rule itself -------------------------------------------------------

def test_no_hours_means_always_open():
    """The default. Every existing window must keep working untouched."""
    assert hours.is_open(hours.parse_slots(None), cph(2026, 9, 12, 3, 0))
    assert hours.is_open(hours.parse_slots([]), cph(2026, 9, 12, 3, 0))


def test_open_inside_a_slot_and_closed_outside():
    slots = hours.parse_slots(WEEK)
    assert hours.is_open(slots, cph(2026, 9, 7, 10, 30))       # Monday 10:30
    assert not hours.is_open(slots, cph(2026, 9, 7, 13, 30))   # Monday 13:30
    assert not hours.is_open(slots, cph(2026, 9, 8, 10, 30))   # Tuesday 10:30
    assert hours.is_open(slots, cph(2026, 9, 10, 14, 59))      # Thursday 14:59


def test_the_start_is_inside_and_the_end_is_not():
    """A session that ends at 12:00 is over at 12:00, not at 12:01."""
    slots = hours.parse_slots(WEEK)
    assert hours.is_open(slots, cph(2026, 9, 7, 10, 0))
    assert not hours.is_open(slots, cph(2026, 9, 7, 12, 0))


def test_it_follows_danish_time_in_summer_and_winter():
    """The server may keep UTC. "Monday 10-12" must still mean the Danish
    Monday morning, which is 08:00 UTC in summer and 09:00 UTC in winter."""
    slots = hours.parse_slots(WEEK)
    # Summer (CEST, UTC+2): Monday 7 September 2026, 10:30 in Roskilde.
    assert hours.is_open(slots, datetime(2026, 9, 7, 8, 30, tzinfo=timezone.utc))
    # Winter (CET, UTC+1): the same UTC clock is 09:30 in Roskilde -- closed.
    assert not hours.is_open(slots, datetime(2026, 12, 7, 8, 30, tzinfo=timezone.utc))
    assert hours.is_open(slots, datetime(2026, 12, 7, 9, 30, tzinfo=timezone.utc))


def test_a_naive_time_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        hours.is_open(hours.parse_slots(WEEK), datetime(2026, 9, 7, 10, 30))


def test_the_next_opening_looks_ahead_and_wraps_the_week():
    slots = hours.parse_slots(WEEK)
    assert hours.next_opening(slots, cph(2026, 9, 7, 13, 0)) == cph(2026, 9, 10, 13, 0)
    # After Thursday's session the next one is the following Monday.
    assert hours.next_opening(slots, cph(2026, 9, 10, 16, 0)) == cph(2026, 9, 14, 10, 0)


def test_closes_at_is_the_end_of_the_current_session():
    slots = hours.parse_slots(WEEK)
    assert hours.closes_at(slots, cph(2026, 9, 7, 11, 0)) == cph(2026, 9, 7, 12, 0)
    assert hours.closes_at(slots, cph(2026, 9, 7, 13, 0)) is None


def test_the_closed_message_names_the_next_session_in_both_languages():
    slots = hours.parse_slots(WEEK)
    da = hours.closed_message(slots, cph(2026, 9, 7, 13, 0), "da")
    en = hours.closed_message(slots, cph(2026, 9, 7, 13, 0), "en")
    assert "lukket" in da and "torsdag kl. 13:00" in da
    assert "closed" in en and "Thursday at 13:00" in en


@pytest.mark.parametrize("bad", [
    [{"day": 7, "start": "10:00", "end": "12:00"}],
    [{"day": -1, "start": "10:00", "end": "12:00"}],
    [{"day": True, "start": "10:00", "end": "12:00"}],   # True is an int in Python
    [{"day": "1", "start": "10:00", "end": "12:00"}],
    [{"day": 0, "start": "9:00", "end": "12:00"}],
    [{"day": 0, "start": "10:00", "end": "24:00"}],
    [{"day": 0, "start": "10:60", "end": "12:00"}],
    [{"day": 0, "start": "12:00", "end": "10:00"}],      # overnight or reversed
    [{"day": 0, "start": "10:00", "end": "10:00"}],
    [{"day": 0, "start": "10:00"}],
    ["mandag 10-12"],
    {"day": 0, "start": "10:00", "end": "12:00"},
])
def test_malformed_hours_are_refused(bad):
    with pytest.raises(ValueError):
        hours.parse_slots(bad)


def test_too_many_slots_are_refused():
    many = [{"day": d % 7, "start": "08:00", "end": "09:00"} for d in range(hours.MAX_SLOTS + 1)]
    with pytest.raises(ValueError):
        hours.parse_slots(many)


def test_slots_come_back_sorted_by_week():
    unsorted = [WEEK[1], WEEK[0]]
    assert hours.to_json(hours.parse_slots(unsorted)) == WEEK


def test_an_unreadable_stored_value_fails_open():
    """A corrupt row closing a window would look to a class like RUCAI being
    down; it is logged and ignored instead."""
    assert main._safe_slots([{"day": 99}]) == []


# ---- the teacher sets them ------------------------------------------------------

def test_setting_hours_requires_auth(client: TestClient):
    assert client.put("/instances/1/opening-hours", json={"slots": WEEK}).status_code == 401


def test_valid_hours_are_stored_and_echoed(client: TestClient, auth_headers, monkeypatch):
    stored = {}
    monkeypatch.setattr(
        main, "set_instance_opening_hours",
        lambda conn, iid, user, hrs: stored.update(iid=iid, hours=hrs) or True,
    )
    resp = client.put("/instances/5/opening-hours", json={"slots": WEEK}, headers=auth_headers)
    assert resp.status_code == 200
    assert stored == {"iid": 5, "hours": WEEK}
    assert resp.json()["opening_hours"] == WEEK
    assert "open_now" in resp.json()


def test_an_empty_list_makes_the_window_always_open(client: TestClient, auth_headers, monkeypatch):
    stored = {}
    monkeypatch.setattr(
        main, "set_instance_opening_hours",
        lambda conn, iid, user, hrs: stored.update(hours=hrs) or True,
    )
    resp = client.put("/instances/5/opening-hours", json={"slots": []}, headers=auth_headers)
    assert resp.status_code == 200
    assert stored["hours"] == []
    assert resp.json()["open_now"] is True


def test_invalid_hours_are_refused_with_a_readable_reason(client: TestClient, auth_headers):
    resp = client.put(
        "/instances/5/opening-hours",
        json={"slots": [{"day": 0, "start": "12:00", "end": "10:00"}]},
        headers=auth_headers,
    )
    assert resp.status_code == 422
    assert "slutte" in resp.json()["detail"]


def test_another_teachers_window_is_not_found(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "set_instance_opening_hours", lambda conn, iid, user, hrs: False)
    resp = client.put("/instances/5/opening-hours", json={"slots": WEEK}, headers=auth_headers)
    assert resp.status_code == 404


# ---- the student meets them -----------------------------------------------------

def _student(client, monkeypatch, stored_hours):
    hashed = hash_password("pw1234")
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: {
        "id": 88, "name": "Hold A", "instance_code": "ABC234XY", "password_hash": hashed, "is_active": True,
    })
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, iid: {
        "id": iid, "name": "Hold A", "instance_code": "ABC234XY",
        "effective_system_prompt_snapshot": "You are RUCAI", "is_active": True, "chunk_count": 2,
    })
    monkeypatch.setattr(main, "get_instance_opening_hours", lambda _c, _iid: stored_hours)
    login = client.post("/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['token']}"}


def _closed_all_week_but_today_and_tomorrow():
    """A slot on a weekday that is neither today nor tomorrow in Copenhagen,
    so the window is certainly closed whenever the test runs."""
    today = datetime.now(hours.TZ).weekday()
    return [{"day": (today + 3) % 7, "start": "10:00", "end": "12:00"}]


def test_a_closed_window_refuses_a_question_without_signing_the_student_out(client: TestClient, monkeypatch):
    """403, not 401: the student client treats 401 as an expired session and
    would throw them back to the login screen, taking their notes with it."""
    headers = _student(client, monkeypatch, _closed_all_week_but_today_and_tomorrow())
    called = {"model": False}
    monkeypatch.setattr(main, "chat_with_config", lambda *a, **k: called.update(model=True) or "svar")
    resp = client.post("/student/chat", json={"message": "Hvad er PPL?"}, headers=headers)
    assert resp.status_code == 403
    assert "lukket" in resp.json()["detail"]
    assert called["model"] is False, "a closed window must not reach the model"


def test_the_closed_message_follows_the_students_language(client: TestClient, monkeypatch):
    headers = _student(client, monkeypatch, _closed_all_week_but_today_and_tomorrow())
    resp = client.post(
        "/student/chat", json={"message": "What is PPL?", "ui_language": "en", "answer_language": "en"},
        headers=headers,
    )
    assert resp.status_code == 403
    assert "closed" in resp.json()["detail"]


def test_the_student_page_is_told_the_state(client: TestClient, monkeypatch):
    headers = _student(client, monkeypatch, _closed_all_week_but_today_and_tomorrow())
    meta = client.get("/student/instance", headers=headers).json()["instance"]
    assert meta["open_now"] is False
    assert meta["next_open"] is not None
    assert len(meta["opening_hours"]) == 1


def test_a_window_without_hours_tells_the_student_it_is_open(client: TestClient, monkeypatch):
    headers = _student(client, monkeypatch, None)
    meta = client.get("/student/instance", headers=headers).json()["instance"]
    assert meta["open_now"] is True
    assert meta["opening_hours"] == []


# ---- the teacher's preview is not held to the hours -----------------------------

class _PastTheGate(Exception):
    """Raised by the first step after the opening-hours check, so a test can
    prove a request got through without mocking the whole answer pipeline."""


def _preview(client, auth_headers, monkeypatch, stored_hours):
    monkeypatch.setattr(main, "get_bot_instance_for_owner", lambda _c, iid, _u: {
        "id": iid, "name": "Hold A", "instance_code": "ABC234XY", "is_active": True,
    })
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, iid: {
        "id": iid, "name": "Hold A", "instance_code": "ABC234XY",
        "effective_system_prompt_snapshot": "You are RUCAI", "is_active": True, "chunk_count": 2,
    })
    monkeypatch.setattr(main, "get_instance_opening_hours", lambda _c, _iid: stored_hours)
    token = client.post("/instances/88/preview", headers=auth_headers).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_a_teachers_preview_can_ask_outside_the_hours(client: TestClient, auth_headers, monkeypatch):
    """A teacher who set Monday 10-12 must still be able to test the window
    while preparing on a Sunday evening."""
    headers = _preview(client, auth_headers, monkeypatch, _closed_all_week_but_today_and_tomorrow())

    def past_the_gate(*_a, **_k):
        raise _PastTheGate

    # The first thing after the gate: which bot a new conversation is with.
    monkeypatch.setattr(main, "list_instance_roles", past_the_gate)
    with pytest.raises(_PastTheGate):
        client.post("/student/chat", json={"message": "Hvad er PPL?"}, headers=headers)


def test_the_preview_is_told_it_is_a_preview(client: TestClient, auth_headers, monkeypatch):
    headers = _preview(client, auth_headers, monkeypatch, _closed_all_week_but_today_and_tomorrow())
    meta = client.get("/student/instance", headers=headers).json()["instance"]
    assert meta["preview"] is True
    assert meta["open_now"] is False, "the preview still sees the real state"


def test_a_student_is_not_mistaken_for_a_preview(client: TestClient, monkeypatch):
    headers = _student(client, monkeypatch, _closed_all_week_but_today_and_tomorrow())
    meta = client.get("/student/instance", headers=headers).json()["instance"]
    assert meta["preview"] is False
