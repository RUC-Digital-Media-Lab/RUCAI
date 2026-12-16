from fastapi.testclient import TestClient

import app.main as main
from app import exercises as exercises_module
from app.exercises import build_exercise_prompt


# Drafting with no text at all is refused now, so tests about other things
# need something to build on.
_ONE_EXCERPT = [{"filename": "a.pdf", "page_start": 1, "content": "Uddrag om framing."}]


def _course():
    return {
        "id": 7,
        "owner_username": "frede",
        "title": "Politisk kommunikation",
        "description": "desc",
        "is_active": True,
        "is_locked": False,
        "created_at": "2026-07-01T00:00:00+00:00",
    }


def test_build_exercise_prompt_danish_contains_frame_and_context():
    prompt = build_exercise_prompt(
        exercise_type="group_exercise",
        topic="framing",
        work_format="groups",
        duration_minutes=45,
        level="intro",
        extra_wishes="brug et dansk eksempel",
        course_title="Politisk kommunikation",
        contexts=[{"filename": "tekst.pdf", "page_start": 3, "content": "Framing betyder indramning."}],
        language="da",
    )
    assert "en gruppeøvelse" in prompt
    assert "45 minutter" in prompt
    assert "Framing betyder indramning." in prompt
    assert "brug et dansk eksempel" in prompt
    assert "UDDRAG FRA PENSUM" in prompt


def test_build_exercise_prompt_english_quiz():
    prompt = build_exercise_prompt(
        exercise_type="quiz",
        topic="",
        work_format="individual",
        duration_minutes=20,
        level="advanced",
        extra_wishes="",
        course_title="Political Communication",
        contexts=[],
        language="en",
    )
    assert "a quiz with an answer key" in prompt
    assert "individual work" in prompt
    assert "CURRICULUM EXCERPTS" in prompt


def test_generate_requires_auth(client: TestClient):
    resp = client.post("/exercises/generate", json={})
    assert resp.status_code == 401


def test_generate_exercise_draft(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        exercises_module,
        "gather_exercise_context",
        lambda settings, course_id, filenames, topic: [
            {"filename": "a.pdf", "page_start": 1, "content": "Uddrag om framing."}
        ],
    )
    captured = {}

    def fake_generate(prompt, settings):
        captured["prompt"] = prompt
        return "## Øvelse\nGør sådan her."

    monkeypatch.setattr(exercises_module, "generate_answer", fake_generate)

    resp = client.post(
        "/exercises/generate",
        json={
            "exercise_type": "group_exercise",
            "topic": "framing",
            "filenames": ["a.pdf"],
            "work_format": "groups",
            "duration_minutes": 45,
            "level": "intro",
            "ui_language": "da",
        },
        headers=auth_headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["content"].startswith("## Øvelse")
    assert body["context_filenames"] == ["a.pdf"]
    assert "Uddrag om framing." in captured["prompt"]


def test_generate_unknown_type_falls_back(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        exercises_module, "gather_exercise_context", lambda settings, course_id, filenames, topic: _ONE_EXCERPT
    )
    monkeypatch.setattr(exercises_module, "generate_answer", lambda prompt, settings: "x")

    resp = client.post(
        "/exercises/generate",
        json={"exercise_type": "evil_type", "ui_language": "en"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["exercise_type"] == "group_exercise"


def test_save_list_delete_exercise(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    store = {}

    def fake_create(conn, course_id, title, exercise_type, params, content):
        item = {
            "id": 1,
            "course_id": course_id,
            "title": title,
            "exercise_type": exercise_type,
            "content": content,
            "created_at": "2026-07-17T00:00:00+00:00",
        }
        store[1] = item
        return item

    monkeypatch.setattr(main, "create_exercise", fake_create)
    monkeypatch.setattr(main, "list_exercises_for_course", lambda conn, course_id: list(store.values()))
    monkeypatch.setattr(
        main,
        "delete_exercise",
        lambda conn, course_id, exercise_id: store.pop(exercise_id, None) is not None,
    )

    resp = client.post(
        "/exercises",
        json={"title": "Uge 46: Framing", "exercise_type": "group_exercise", "content": "Gør sådan."},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["exercise"]["title"] == "Uge 46: Framing"

    resp = client.get("/exercises", headers=auth_headers)
    assert resp.status_code == 200
    assert len(resp.json()["exercises"]) == 1

    resp = client.delete("/exercises/1", headers=auth_headers)
    assert resp.status_code == 200

    resp = client.delete("/exercises/1", headers=auth_headers)
    assert resp.status_code == 404


def test_generate_maps_llm_timeout_to_504(client: TestClient, auth_headers, monkeypatch):
    import httpx

    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        exercises_module, "gather_exercise_context", lambda settings, course_id, filenames, topic: _ONE_EXCERPT
    )

    def timeout_generate(prompt, settings):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(exercises_module, "generate_answer", timeout_generate)

    resp = client.post(
        "/exercises/generate",
        json={"exercise_type": "quiz", "ui_language": "da"},
        headers=auth_headers,
    )
    assert resp.status_code == 504
    assert "svarede ikke i tide" in resp.json()["detail"]


def test_generate_maps_llm_connect_error_to_502(client: TestClient, auth_headers, monkeypatch):
    import httpx

    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(
        exercises_module, "gather_exercise_context", lambda settings, course_id, filenames, topic: _ONE_EXCERPT
    )

    def broken_generate(prompt, settings):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(exercises_module, "generate_answer", broken_generate)

    resp = client.post(
        "/exercises/generate",
        json={"exercise_type": "quiz", "ui_language": "en"},
        headers=auth_headers,
    )
    assert resp.status_code == 502
    assert "Could not reach" in resp.json()["detail"]


def test_course_knowledge_reaches_the_exercise_prompt():
    """The 'what should the AI know about your course' text promises to shape
    every answer in the course; exercise drafting ignored it entirely."""
    from app.exercises import build_exercise_prompt

    prompt = build_exercise_prompt(
        exercise_type="group_exercise",
        topic="framing",
        work_format="groups",
        duration_minutes=30,
        level="intro",
        extra_wishes="",
        course_title="Politisk kommunikation",
        contexts=[{"filename": "tekst.pdf", "page_start": 1, "content": "indhold"}],
        language="da",
        course_knowledge="Studerende er på 2. semester og har ikke haft kvantitativ metode.",
    )
    assert "2. semester" in prompt
    assert "lad det styre niveau" in prompt
    # It must come before the topic so it frames everything that follows.
    assert prompt.index("2. semester") < prompt.index("Emne/fokus")


def test_exercise_prompt_unchanged_without_course_knowledge():
    from app.exercises import build_exercise_prompt

    prompt = build_exercise_prompt(
        exercise_type="group_exercise",
        topic="framing",
        work_format="groups",
        duration_minutes=30,
        level="intro",
        extra_wishes="",
        course_title="Politisk kommunikation",
        contexts=[{"filename": "tekst.pdf", "page_start": 1, "content": "indhold"}],
        language="da",
    )
    assert "Om kurset" not in prompt


def test_english_exercise_prompt_carries_course_knowledge():
    from app.exercises import build_exercise_prompt

    prompt = build_exercise_prompt(
        exercise_type="group_exercise",
        topic="framing",
        work_format="groups",
        duration_minutes=30,
        level="intro",
        extra_wishes="",
        course_title="Political Communication",
        contexts=[{"filename": "text.pdf", "page_start": 1, "content": "content"}],
        language="en",
        course_knowledge="Students are second-semester and have not had quantitative methods.",
    )
    assert "second-semester" in prompt
    assert "About the course" in prompt


def test_rename_saved_exercise(client, auth_headers, monkeypatch):
    import app.main as main

    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "K"}
    )
    seen = {}

    def fake_rename(conn, course_id, exercise_id, title):
        seen.update(course_id=course_id, exercise_id=exercise_id, title=title)
        return True

    monkeypatch.setattr(main, "rename_exercise", fake_rename)
    resp = client.put(
        "/exercises/4/title", json={"title": "Uge 46: Framing"}, headers=auth_headers
    )
    assert resp.status_code == 200
    assert seen == {"course_id": 5, "exercise_id": 4, "title": "Uge 46: Framing"}


def test_renaming_another_courses_exercise_is_404(client, auth_headers, monkeypatch):
    import app.main as main

    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "K"}
    )
    monkeypatch.setattr(main, "rename_exercise", lambda *a: False)
    resp = client.put("/exercises/4/title", json={"title": "x"}, headers=auth_headers)
    assert resp.status_code == 404


def test_exercise_rename_requires_auth(client):
    assert client.put("/exercises/1/title", json={"title": "x"}).status_code == 401
