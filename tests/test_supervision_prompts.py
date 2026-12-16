from fastapi.testclient import TestClient

import app.main as main
from app.prompts import (
    LOCKED_SAFETY_BLOCK_DA,
    SUPERVISION_LOCKED_BLOCK_DA,
    SUPERVISION_LOCKED_BLOCK_EN,
    compose_system_prompt,
)


def _supervision(audience="student", language="da", title="Gruppe 4", desc="Bachelorprojekt"):
    return compose_system_prompt(
        "",
        course_title=title,
        course_description=desc,
        audience=audience,
        language=language,
        workspace_type="supervision",
    )


def test_teaching_prompt_has_no_supervision_rules():
    """The integrity block must not leak into ordinary teaching windows."""
    prompt = compose_system_prompt("", "Kursus", "Beskrivelse", audience="student", workspace_type="teaching")
    assert "må ikke skrive tekst, der kan indgå i rapporten" not in prompt
    assert LOCKED_SAFETY_BLOCK_DA.strip() in prompt


def test_supervision_student_prompt_forbids_writing_the_report():
    prompt = _supervision(audience="student")
    for rule in [
        "må ikke skrive tekst, der kan indgå i rapporten",
        "problemformulering",
        "konklusion",
        "må ikke omskrive",
        "må ikke udføre analysen for dem",
        "25 ord",
    ]:
        assert rule in prompt, f"mangler regel: {rule}"


def test_supervision_student_prompt_requires_refuse_and_redirect():
    prompt = _supervision(audience="student")
    assert "afvis kort og venligt" in prompt
    assert "stil i stedet ét spørgsmål" in prompt


def test_supervision_student_prompt_probes_problem_orientation():
    """The specific PPL failure mode: a topic dressed up as a problem."""
    prompt = _supervision(audience="student")
    assert "problemorienteret og ikke blot emneorienteret" in prompt
    assert "Hvad ville tælle som et svar?" in prompt


def test_supervision_keeps_grounding_rules_on_top_of_integrity_rules():
    prompt = _supervision(audience="student")
    assert LOCKED_SAFETY_BLOCK_DA.strip() in prompt
    assert SUPERVISION_LOCKED_BLOCK_DA.strip() in prompt


def test_supervisor_prompt_is_for_the_supervisor_not_the_students():
    prompt = _supervision(audience="teacher")
    assert "sparringspartner for en universitetsvejleder" in prompt
    assert "Foreslå konkrete spørgsmål, vejlederen kan stille" in prompt
    # The supervisor is bound by the same integrity rules about writing the report.
    assert SUPERVISION_LOCKED_BLOCK_DA.strip() in prompt


def test_supervision_prompt_english():
    prompt = _supervision(audience="student", language="en")
    assert "Do not write text that could go into the report" in prompt
    assert SUPERVISION_LOCKED_BLOCK_EN.strip() in prompt


def test_supervision_uses_project_vocabulary():
    prompt = _supervision(title="Gruppe 4: Klimabevægelser", desc="60 sider, aflevering 15. maj")
    assert "Projektkontekst:" in prompt
    assert "Gruppe 4: Klimabevægelser" in prompt
    assert "Rammer og krav: 60 sider" in prompt


def test_create_supervision_workspace(client: TestClient, auth_headers, monkeypatch):
    captured = {}

    def fake_create(conn, username, title, description, workspace_type="teaching", term_year=None, term_season=None):
        captured["workspace_type"] = workspace_type
        return {
            "id": 1,
            "title": title,
            "description": description,
            "is_active": True,
            "is_locked": False,
            "workspace_type": workspace_type,
            "created_at": "2026-08-10T00:00:00+00:00",
        }

    monkeypatch.setattr(main, "create_or_activate_course", fake_create)

    resp = client.post(
        "/course",
        json={"title": "Gruppe 4", "description": "Bachelorprojekt", "workspace_type": "supervision"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert captured["workspace_type"] == "supervision"
    assert resp.json()["course"]["workspace_type"] == "supervision"


def test_course_defaults_to_teaching(client: TestClient, auth_headers, monkeypatch):
    captured = {}

    def fake_create(conn, username, title, description, workspace_type="teaching", term_year=None, term_season=None):
        captured["workspace_type"] = workspace_type
        return {"id": 1, "title": title, "description": description, "is_active": True,
                "is_locked": False, "workspace_type": workspace_type, "created_at": "x"}

    monkeypatch.setattr(main, "create_or_activate_course", fake_create)
    resp = client.post("/course", json={"title": "Kursus"}, headers=auth_headers)
    assert resp.status_code == 200
    assert captured["workspace_type"] == "teaching"


def test_published_supervision_instance_gets_integrity_rules(client: TestClient, auth_headers, monkeypatch):
    """A window published from a supervision project must carry the locked
    integrity rules in its frozen prompt snapshot."""
    snapshots = {}

    monkeypatch.setattr(
        main,
        "get_active_course",
        lambda conn, username: {
            "id": 3, "title": "Gruppe 4", "description": "Bachelorprojekt",
            "is_active": True, "is_locked": False, "workspace_type": "supervision",
        },
    )
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    # Publishing a supervision window now looks the shared PPL library up so it
    # can attach it without being asked.
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: None)

    def fake_create_instance(**kwargs):
        snapshots["prompt"] = kwargs.get("effective_system_prompt_snapshot", "")
        return {"id": 1, "name": kwargs.get("name"), "instance_code": "ABC234XY"}

    monkeypatch.setattr(main, "create_bot_instance", fake_create_instance)
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda conn, c, i, **_kw: 5)

    resp = client.post(
        "/instances",
        json={"name": "Gruppe 4 sparring", "instance_password": "pw1234"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert "må ikke skrive tekst, der kan indgå i rapporten" in snapshots["prompt"]
    assert "procesvejleder" in snapshots["prompt"]


def test_ppl_principles_only_reach_supervision_students():
    """A taught elective is not a project course: instructing its chat window to
    explore problem orientation and group process steers students into a
    pedagogy they are not doing."""
    from app.prompts import compose_system_prompt, to_student_editable_instructions

    def student_prompt(workspace):
        own = to_student_editable_instructions("x", "da", workspace)
        return compose_system_prompt(own, "P", "", audience="student", language="da", workspace_type=workspace)

    assert "PPL-principperne" not in student_prompt("teaching")
    assert "PPL-principperne" in student_prompt("supervision")


def test_the_window_frame_is_gone_and_its_rules_live_elsewhere():
    """The old "Chat window rules" repeated the integrity rules. New windows
    get the instructions alone; the role line sits in the base role and the
    rules against writing the students' work in the integrity rules."""
    from app.prompts import STUDENT_GUARDRAILS_DA, STUDENT_BASE_SYSTEM_PROMPT_DA, to_student_editable_instructions

    for workspace in ("teaching", "supervision"):
        text = to_student_editable_instructions("x", "da", workspace)
        assert "Rammer for chatvinduet" not in text
        assert "projektproducent" not in text
    assert "hører til underviseren" in STUDENT_BASE_SYSTEM_PROMPT_DA
    assert "problemformuleringer" in STUDENT_GUARDRAILS_DA


def test_teaching_is_the_default_so_ppl_is_not_added_by_accident():
    from app.prompts import to_student_editable_instructions

    assert "PPL" not in to_student_editable_instructions("x", "da")
    assert "PPL" not in to_student_editable_instructions("x", "en")


def test_neither_student_base_prompt_pushes_ppl():
    """The English base prompt kept its own hardcoded PPL block after the
    policy suffix was made conditional -- so an English course still steered
    students into project pedagogy."""
    from app.prompts import STUDENT_BASE_SYSTEM_PROMPT_DA, STUDENT_BASE_SYSTEM_PROMPT_EN

    assert "PPL" not in STUDENT_BASE_SYSTEM_PROMPT_DA
    assert "PPL" not in STUDENT_BASE_SYSTEM_PROMPT_EN


def test_both_student_prompts_set_the_same_length():
    """Up to 500 words in both languages: with 250 and "a short answer gets
    read", DeepSeek's answers read as dry. Bots asking for less still win,
    and nothing runs past 800."""
    from app.prompts import STUDENT_LENGTH_DA, STUDENT_LENGTH_EN

    assert "op til 500 ord" in STUDENT_LENGTH_DA and "højst 800 ord" in STUDENT_LENGTH_DA
    assert "up to 500 words" in STUDENT_LENGTH_EN and "800 words" in STUDENT_LENGTH_EN
    assert "250" not in STUDENT_LENGTH_DA + STUDENT_LENGTH_EN


def test_a_default_saved_before_the_change_still_counts_as_the_default():
    from app.prompts import _is_stock_default, compose_system_prompt

    old = """Undervisningskontekst:
- Fokusér på at hjælpe undervisere med planlægning, begrebsafklaring og øvelsesdesign.
- Svar kort og præcist først, efterfulgt af konkrete forslag.
"""
    assert _is_stock_default(old)
    prompt = compose_system_prompt(old, "Kursus", "", audience="teacher", language="da")
    assert "Begynd med kernen" in prompt and "Svar kort og præcist først" not in prompt


def test_a_supervision_window_gets_the_ppl_library_without_being_asked(
    client: TestClient, auth_headers, monkeypatch
):
    """A supervision project is PPL by definition, so attaching the library
    must not depend on the supervisor remembering to tick something."""
    monkeypatch.setattr(
        main, "get_active_course",
        lambda conn, username: {"id": 3, "title": "Gruppe 4", "description": "",
                                "is_active": True, "is_locked": False,
                                "workspace_type": "supervision"},
    )
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(main, "get_shared_library_id", lambda conn: 42)
    monkeypatch.setattr(main, "library_exists", lambda conn, lib: True)
    monkeypatch.setattr(main, "create_bot_instance",
                        lambda **kw: {"id": 1, "name": kw.get("name"), "instance_code": "ABC234XY"})
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda conn, c, i, **_kw: 5)
    attached = {}
    monkeypatch.setattr(main, "set_instance_library",
                        lambda conn, instance, lib: attached.setdefault("lib", lib))

    resp = client.post("/instances", json={"name": "Gruppe 4", "instance_password": "pw1234"},
                       headers=auth_headers)
    assert resp.status_code == 200
    assert attached["lib"] == 42
    assert resp.json()["instance"]["library_course_id"] == 42


def test_a_teaching_window_stays_opt_in(client: TestClient, auth_headers, monkeypatch):
    """Students on a taught course are following a syllabus, not running a
    project; PPL literature would be noise they did not ask for."""
    monkeypatch.setattr(
        main, "get_active_course",
        lambda conn, username: {"id": 3, "title": "Kursus", "description": "",
                                "is_active": True, "is_locked": False,
                                "workspace_type": "teaching"},
    )
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, course_id: None)
    monkeypatch.setattr(main, "create_bot_instance",
                        lambda **kw: {"id": 1, "name": kw.get("name"), "instance_code": "ABC234XY"})
    monkeypatch.setattr(main, "copy_course_chunks_to_instance", lambda conn, c, i, **_kw: 5)
    looked_up = {"called": False}
    monkeypatch.setattr(
        main, "get_shared_library_id",
        lambda conn: looked_up.update(called=True) or 42,
    )

    resp = client.post("/instances", json={"name": "Hold 1", "instance_password": "pw1234"},
                       headers=auth_headers)
    assert resp.status_code == 200
    assert looked_up["called"] is False
    assert "library_course_id" not in resp.json()["instance"]


def test_sparring_names_the_instructions_for_what_they_are():
    """Called "notes", neither the model nor the teacher could tell that the
    sparring reads the instructions written for the students' chat."""
    from app.prompts import compose_sparring_prompt

    out = compose_sparring_prompt("K", "", "Svar højst 200 ord.", [], "Hvordan starter jeg?")
    assert "instruktioner til de studerendes chat" in out
    assert "ikke som regler for dine svar her" in out
    assert "Svar højst 200 ord." in out
    en = compose_sparring_prompt("K", "", "Answer in 200 words.", [], "How do I start?", language="en")
    assert "instructions for the students' chat" in en


def test_supervision_sparring_speaks_of_a_project_group():
    """It used to tell the model a teacher was planning a course."""
    from app.prompts import compose_sparring_prompt

    out = compose_sparring_prompt(
        "Gruppe 4", "Klimabevægelser på TikTok", "Svar kort.", [{"role": "user", "content": "Hej"}],
        "Hvordan får jeg dem fra emne til problem?", workspace_type="supervision",
    )
    assert "vejleder" in out and "PPL" in out
    assert "planlægge et kursus" not in out
    assert "Projektets titel: Gruppe 4" in out and "Om projektet:" in out
    assert "Vejleder: Hvordan får jeg dem" in out
    assert "instruktioner til gruppens chat" in out
    teaching = compose_sparring_prompt("K", "", "", [], "Hej")
    assert "planlægge et kursus" in teaching and "Underviser: Hej" in teaching


def test_every_supervision_override_exists_in_both_languages():
    import re
    from pathlib import Path

    html = Path(__file__).resolve().parent.parent.joinpath("app/web/teacher.html").read_text(encoding="utf-8")
    block = html[html.index("const SUPERVISION_I18N"):html.index("function t(key)")]
    da = block[block.index("da: {"):block.index("en: {")]
    en = block[block.index("en: {"):]
    keys = lambda part: set(re.findall(r"^\s{10}(\w+):", part, re.M))
    assert keys(da) == keys(en)
    assert not re.search(r"[Kk]ursus|[Uu]ndervisning", da), "a supervision text still speaks of a course"
