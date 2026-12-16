"""The teacher reads each bot's full system prompt before publishing a
window -- one bot or several -- and reads what the students will get."""

from fastapi.testclient import TestClient

import app.main as main
from app.prompts import STUDENT_BASE_SYSTEM_PROMPT_DA

BASE_START = STUDENT_BASE_SYSTEM_PROMPT_DA.splitlines()[0]


def _course(monkeypatch):
    course = {"id": 5, "title": "Politisk kommunikation", "description": "Om medier", "workspace_type": "teaching"}
    monkeypatch.setattr(main, "_active_course_for_request", lambda u: course)
    monkeypatch.setattr(main, "_active_course_or_404", lambda: course)
    monkeypatch.setattr(main, "get_block", lambda conn, block_id, course_id: {"description": "Uge 3: framing"})
    return course


def test_every_bot_gets_its_full_prompt(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    resp = client.post("/instances/prompt/preview", headers=auth_headers,
                       json={"instructions": ["Svar kort.", "Vær skeptisk over for alt."], "block_id": 3})
    prompts = resp.json()["prompts"]
    assert len(prompts) == 2
    assert "Svar kort." in prompts[0] and "Vær skeptisk over for alt." in prompts[1]
    for prompt in prompts:
        assert prompt.count(BASE_START) == 1
        assert "Politisk kommunikation" in prompt and "Uge 3: framing" in prompt


def test_the_preview_is_what_publishing_stores(client: TestClient, auth_headers, monkeypatch):
    _course(monkeypatch)
    preview = client.post("/instances/prompt/preview", headers=auth_headers,
                          json={"instructions": ["Svar kort."]}).json()["prompts"][0]
    built = main._student_prompt_for_window(None, main._active_course_for_request("x"), "da", None)("Svar kort.")
    assert preview == built


def test_the_course_bot_box_holds_only_what_the_teacher_edits(client: TestClient, auth_headers, monkeypatch):
    """The box used to hold the whole composed prompt, and publishing wrapped
    it in the base role and rules a second time."""
    _course(monkeypatch)
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    data = client.get("/course/prompt", headers=auth_headers).json()
    editable = data["student_editable_instructions"]
    assert BASE_START not in editable
    assert data["student_prompt_preview"].count(BASE_START) == 1
