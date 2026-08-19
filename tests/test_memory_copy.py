"""The interface states the history limits as numbers, so they must match the
code that enforces them. This is the drift a reader cannot check for himself."""

import re
from pathlib import Path

from app.chat import MAX_HISTORY_MESSAGES
from app.prompts import SPARRING_HISTORY_MESSAGES

TEACHER_HTML = Path("app/web/teacher.html").read_text(encoding="utf-8")


def _strings(key: str) -> list[str]:
    return re.findall(rf'^\s*{key}: "(.*?)",$', TEACHER_HTML, flags=re.M)


def test_sparring_note_states_the_real_limit():
    notes = _strings("sparringMemoryNote")
    assert len(notes) == 2, "one per language"
    for note in notes:
        assert str(SPARRING_HISTORY_MESSAGES) in note


def test_chat_note_states_the_real_limit():
    notes = _strings("chatMemoryNote")
    assert len(notes) == 2, "one per language"
    for note in notes:
        assert str(MAX_HISTORY_MESSAGES) in note


def test_settings_explanation_states_both_limits():
    bodies = _strings("settingsMemoryBody")
    assert len(bodies) == 2, "one per language"
    for body in bodies:
        assert str(SPARRING_HISTORY_MESSAGES) in body
        assert str(MAX_HISTORY_MESSAGES) in body


def test_the_two_limits_are_actually_different():
    """If they are ever unified, the copy that explains the difference is wrong
    and this test should be the thing that says so."""
    assert SPARRING_HISTORY_MESSAGES != MAX_HISTORY_MESSAGES


def test_the_api_cap_follows_the_prompt_limit():
    """The endpoint used to hardcode its own ceiling; raising one without the
    other silently truncates the conversation the interface promises."""
    from app.main import SparringRequest

    field = SparringRequest.model_fields["history"]
    caps = [m for m in field.metadata if getattr(m, "max_length", None) is not None]
    assert caps and caps[0].max_length == SPARRING_HISTORY_MESSAGES


def test_no_duplicate_translation_keys():
    """A key defined twice is silently overwritten by the later one, so editing
    the first has no effect. This has now bitten twice: renamePrompt and
    instancesSub."""
    block = TEACHER_HTML[TEACHER_HTML.index("const I18N = {") : TEACHER_HTML.index("function applyI18n")]
    for lang in ("da", "en"):
        start = block.index(f"        {lang}: {{")
        end = block.index("\n        },", start)
        keys = re.findall(r"^\s{10}([A-Za-z_][\w]*):", block[start:end], flags=re.M)
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        assert not duplicates, f"{lang}: {duplicates}"


def test_no_element_is_translated_twice():
    table = TEACHER_HTML[TEACHER_HTML.index("const byIdText = ["):]
    table = table[: table.index("];")]
    ids = [a for a, _ in re.findall(r'\["([^"]+)", "([^"]+)"\]', table)]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not duplicates, duplicates
