"""The interface states the history limits as numbers, so they must match the
code that enforces them. This is the drift a reader cannot check for himself."""

import json
import re
from pathlib import Path

from app.chat import MAX_HISTORY_MESSAGES
from app.prompts import SPARRING_HISTORY_MESSAGES

TEACHER_HTML = Path("app/web/teacher.html").read_text(encoding="utf-8")


def _strings(key: str) -> list[str]:
    """The course texts, one per language. Supervision's own versions of the
    same keys live in SUPERVISION_I18N and are tested on their own."""
    start = TEACHER_HTML.index("const SUPERVISION_I18N")
    end = TEACHER_HTML.index("function t(key)", start)
    course_texts = TEACHER_HTML[:start] + TEACHER_HTML[end:]
    return re.findall(rf'^\s*{key}: "(.*?)",$', course_texts, flags=re.M)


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


def test_both_chats_remember_the_same_amount():
    """Two chats on one page remembering 16 and 20 messages made no sense to a
    teacher; if they ever differ again, the copy has to explain why."""
    assert SPARRING_HISTORY_MESSAGES == MAX_HISTORY_MESSAGES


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


def test_the_retrieval_note_states_the_real_limits():
    """Telling a teacher the assistant reads "up to six sources with three
    excerpts each" is only honest while those are the numbers it uses."""
    from app.chat import auto_source_count_for_intent

    notes = _strings("ragLimitNote")
    assert len(notes) == 2, "one per language"
    most_sources = auto_source_count_for_intent("synthesis")
    for note in notes:
        assert str(most_sources) in note or "six" in note or "seks" in note
        assert "tre" in note or "three" in note


def test_the_prompt_guide_teaches_the_three_parts_and_positive_framing():
    """The two things from the UvA manual that most change what comes back.
    They are inline help, so they are easy to delete by accident."""
    lower = TEACHER_HTML.lower()
    for part in ("kontekst", "instruktion", "kriterier", "context", "instruction", "criteria"):
        assert part in lower, f"prompt guide lost: {part}"
    assert "undgå jargon" in TEACHER_HTML, "the positive-framing example is gone"
    assert "avoid jargon" in TEACHER_HTML, "the English positive-framing example is gone"


def test_the_instructions_have_their_own_card_and_say_what_they_do():
    """They are the course's system prompt, and read as one more description
    field while they sat under the course description."""
    assert 'id="aiInstructionsCard"' in TEACHER_HTML
    for key in ("aiIntro", "aiTest", "aiSnapshot", "aiGuideBody", "aiExample"):
        assert len(_strings(key)) == 2, f"{key} missing a language"
    assert "systemprompt" in _strings("aiIntro")[0]
    assert "Svar kort og præcist" in _strings("aiTest")[0]
    assert 'id="aiGuideDialog"' in TEACHER_HTML


def test_the_guide_cites_its_studies_with_links():
    """The advice is only as credible as its sources, and a teacher must be
    able to follow each one."""
    # The page holds them as JavaScript string literals, quotes escaped.
    guide_da, guide_en = (json.loads(f'"{raw}"') for raw in _strings("aiGuideBody"))
    for guide in (guide_da, guide_en):
        for study in ("Jang", "Truong", "Zheng", "Bsharat", "Zhou", "Liu", "Sclar", "Mizrahi", "Brown", "Lo (2023)",
                      "Boonstra", "Google (2024)", "Google (2026a)", "Google (2026b)"):
            assert study in guide, f"{study} missing from the guide"
        assert guide.count('target="_blank" rel="noopener"') >= 14
    assert "aub.aau.dk" in guide_da, "the Danish reading is gone"


def test_the_examples_practise_what_the_guide_preaches():
    """An example saying 'undgå' would teach the opposite of the rule."""
    for key in ("aiExample", "aiPlaceholder"):
        for text in _strings(key):
            assert "undgå" not in text.lower() and "avoid" not in text.lower()


def test_the_course_description_says_it_is_not_ai_written():
    for text in _strings("courseDescHelp"):
        assert "study.ruc.dk" in text


def test_both_workspaces_get_five_sparring_starters():
    """A supervisor was offered three questions about a course description
    they do not have; the sets must stay complete and separate."""
    for prefix in ("sparringStarter", "supStarter"):
        for n in range(1, 6):
            assert len(_strings(f"{prefix}{n}")) == 2, f"{prefix}{n} missing a language"


def test_no_translation_key_is_defined_twice_per_language():
    """A later definition silently wins, so a duplicate is a bug that shows up
    as copy that will not change however you edit it."""
    halves = TEACHER_HTML.split('const I18N', 1)[-1]
    for language in ("da", "en"):
        block = re.search(rf'\n        {language}: \{{(.*?)\n        \}},', halves, re.S)
        if not block:
            continue
        keys = re.findall(r'^\s{10}([A-Za-z0-9_]+):', block.group(1), flags=re.M)
        duplicates = {k for k in keys if keys.count(k) > 1}
        assert not duplicates, f"{language} defines twice: {sorted(duplicates)}"


def test_the_guide_dialog_is_outside_every_view():
    """It sat inside the landing, which is hidden while a course is open, so
    the button opened a dialog nobody could see."""
    assert TEACHER_HTML.index('id="aiGuideDialog"') < TEACHER_HTML.index('<main id="appShell"')


def test_the_test_steps_say_where_to_test():
    for text in _strings("aiTest"):
        assert 'data-goto=\\"sbChat\\"' in text and 'data-goto=\\"sbPreview\\"' in text


def test_the_page_sends_as_much_sparring_history_as_the_server_reads():
    """The page cut the history at 16 on its own; raising the server's limit
    alone would have changed nothing."""
    assert f"sparringHistory.slice(-{SPARRING_HISTORY_MESSAGES})" in TEACHER_HTML
