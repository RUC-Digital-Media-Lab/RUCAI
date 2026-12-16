"""The teacher's description of one session follows that session.

Teachers already have this text: it sits in Moodle and describes what the
session covers, ending in a reading list. The list is the dangerous part --
several of its works will not be uploaded, and a model that sees
"Eskjær & Helles (2015), s. 41-47" will happily say what that chapter argues,
from the title alone. These tests hold the line between description and
source.
"""

from fastapi.testclient import TestClient

import app.main as main
from app.exercises import build_exercise_prompt
from app.prompts import compose_system_prompt

MOODLE = (
    "Vi gennemgår kvantitativ indholdsanalyse som metode.\n\n"
    "Pensum\n"
    "Eskjær og Helles (2015): 'Design af indholdsanalyser', s. 41-47.\n"
    "MacNamara (2018): 'Content analysis' i Mediated Communication, s. 191-211."
)


# ---- the prompt ------------------------------------------------------------

def test_the_description_reaches_the_students_prompt():
    prompt = compose_system_prompt("", "Kursus", "Beskrivelse", audience="student", session_text=MOODLE)
    assert "DENNE UNDERVISNINGSGANG" in prompt
    assert "kvantitativ indholdsanalyse" in prompt


def test_a_reading_list_is_named_as_not_a_source():
    """Without this the window would quietly start answering from titles."""
    prompt = compose_system_prompt("", "Kursus", "", audience="student", session_text=MOODLE)
    assert "En litteraturliste er ikke en kilde" in prompt
    assert "aldrig gengive, opsummere eller citere et værk" in prompt


def test_the_student_is_told_when_a_listed_text_is_not_in_the_window():
    """Better than "I cannot find it": the text is on the reading list, it is
    just not among the excerpts."""
    prompt = compose_system_prompt("", "Kursus", "", audience="student", session_text=MOODLE)
    assert "ikke ligger i dette chatvindue" in prompt


def test_the_rule_travels_with_the_description_in_english_too():
    prompt = compose_system_prompt("", "Course", "", audience="student", language="en", session_text=MOODLE)
    assert "A reading list is not a source" in prompt
    assert "not in this chat window" in prompt


def test_no_description_changes_nothing():
    """Most windows cover a whole course and have no session to describe."""
    plain = compose_system_prompt("", "Kursus", "Beskrivelse", audience="student")
    assert plain == compose_system_prompt("", "Kursus", "Beskrivelse", audience="student", session_text="   ")
    assert "DENNE UNDERVISNINGSGANG" not in plain


def test_supervision_carries_it_too_without_losing_its_own_rules():
    prompt = compose_system_prompt(
        "", "Gruppe 4", "", audience="student", workspace_type="supervision", session_text=MOODLE
    )
    assert "DENNE UNDERVISNINGSGANG" in prompt
    assert "må ikke skrive tekst, der kan indgå i rapporten" in prompt


def test_the_locked_rules_still_come_last():
    """The session description must not push the standing rules out of the
    position where the model reads them last."""
    prompt = compose_system_prompt("", "Kursus", "", audience="student", session_text=MOODLE)
    assert prompt.rindex("Regler (låst") > prompt.rindex("DENNE UNDERVISNINGSGANG")


def test_the_exercise_prompt_gets_it_with_the_same_warning():
    prompt = build_exercise_prompt(
        exercise_type="group_exercise", topic="", work_format="groups", duration_minutes=30,
        level="intro", extra_wishes="", course_title="Kursus", contexts=[], language="da",
        session_text=MOODLE,
    )
    assert "Denne undervisningsgang" in prompt
    assert "ikke på værker der blot er nævnt" in prompt


# ---- it is stored and carried ----------------------------------------------

def test_a_block_can_be_given_a_description(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: {
        "id": 3, "title": "Kursus", "description": "", "is_active": True, "is_locked": False,
        "workspace_type": "teaching",
    })
    stored = {}
    monkeypatch.setattr(main, "update_block", lambda conn, bid, cid, name, goal, description=None:
                        stored.update(description=description) or {"id": bid, "name": name})
    resp = client.put("/blocks/4", json={"name": "Kursusgang 2", "description": MOODLE}, headers=auth_headers)
    assert resp.status_code == 200
    assert stored["description"] == MOODLE


def test_publishing_from_a_session_freezes_its_description_into_the_window(
    client: TestClient, auth_headers, monkeypatch
):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: {
        "id": 3, "title": "Kursus", "description": "", "is_active": True, "is_locked": False,
        "workspace_type": "teaching",
    })
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(main, "get_block", lambda conn, bid, cid: {"id": bid, "description": MOODLE})
    monkeypatch.setattr(main, "copy_block_chunks_to_instance", lambda conn, c, i, b, **_kw: 5)
    snapshots = {}
    monkeypatch.setattr(main, "create_bot_instance", lambda **kw: snapshots.update(
        prompt=kw.get("effective_system_prompt_snapshot")) or {
            "id": 1, "name": kw.get("name"), "instance_code": "ABC234XY"})

    resp = client.post(
        "/instances",
        json={"name": "Hold A", "instance_password": "pw1234", "block_id": 4},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert "kvantitativ indholdsanalyse" in snapshots["prompt"]
    assert "En litteraturliste er ikke en kilde" in snapshots["prompt"]


def test_a_whole_course_window_gets_no_session_text(client: TestClient, auth_headers, monkeypatch):
    """Published without a block there is no session, and nothing to add."""
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: {
        "id": 3, "title": "Kursus", "description": "", "is_active": True, "is_locked": False,
        "workspace_type": "teaching",
    })
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda conn, c, i, **_kw: 5)
    looked_up = {"called": False}
    monkeypatch.setattr(main, "get_block", lambda conn, bid, cid: looked_up.update(called=True) or None)
    snapshots = {}
    monkeypatch.setattr(main, "create_bot_instance", lambda **kw: snapshots.update(
        prompt=kw.get("effective_system_prompt_snapshot")) or {
            "id": 1, "name": kw.get("name"), "instance_code": "ABC234XY"})

    resp = client.post("/instances", json={"name": "Hold A", "instance_password": "pw1234"},
                       headers=auth_headers)
    assert resp.status_code == 200
    assert looked_up["called"] is False
    assert "DENNE UNDERVISNINGSGANG" not in snapshots["prompt"]
