"""Roles for a chat window: the three experiment bots and a teacher's own.

The experiment lets students talk to three bots built on the same model and
the same texts -- one that affirms, one that challenges, one that resists --
and notice how the conversation depends on the role. A role replaces only the
editable instructions; RUCAI's locked rules still apply on top.
"""

from fastapi.testclient import TestClient

import app.main as main
from app.prompts import compose_system_prompt, persona_templates


def test_three_builtin_roles_in_both_languages():
    da, en = persona_templates("da"), persona_templates("en")
    assert [t["id"] for t in da] == ["friendo", "tutor", "skeptic"] == [t["id"] for t in en]
    for tpl in da:
        text = tpl["instructions"]
        # RUCAI's own guide: context, instruction, criteria, a checkable length.
        assert text.startswith("Kontekst:") and "\nInstruktion:" in text and "\nKriterier:" in text
        assert "ord" in text and "undgå" not in text.lower()


def test_a_role_keeps_the_locked_rules():
    friendo = persona_templates("da")[0]["instructions"]
    prompt = compose_system_prompt(friendo, "Metode", "", audience="student", language="da")
    assert "FriendoGPT" in prompt
    assert "Brug kun de givne kilder" in prompt, "the grounding rules are not part of what a role replaces"


def test_the_skeptic_challenges_the_argument_not_the_person():
    assert "ikke personen" in persona_templates("da")[2]["instructions"]


def test_templates_list_builtin_and_own(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "list_instruction_templates", lambda conn, owner: [{"id": 3, "name": "Min", "instructions": "x"}])
    resp = client.get("/templates?ui_language=en", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["builtin"][1]["name"] == "TutorGPT (challenging)"
    assert data["own"] == [{"id": 3, "name": "Min", "instructions": "x"}]


def test_a_template_is_saved_for_its_owner(client: TestClient, auth_headers, monkeypatch):
    saved = {}
    monkeypatch.setattr(
        main, "create_instruction_template",
        lambda conn, owner, name, text, description="": saved.update(owner=owner, name=name, text=text) or {"id": 9, "name": name, "instructions": text},
    )
    resp = client.post("/templates", json={"name": " Djævelens advokat ", "instructions": "Kontekst: …"}, headers=auth_headers)
    assert resp.status_code == 200 and resp.json()["template"]["id"] == 9
    assert saved["name"] == "Djævelens advokat"


def test_someone_elses_template_cannot_be_deleted(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "delete_instruction_template", lambda conn, owner, template_id: False)
    assert client.delete("/templates/5", headers=auth_headers).status_code == 404


def test_templates_need_a_login(client: TestClient):
    assert client.get("/templates").status_code == 401
