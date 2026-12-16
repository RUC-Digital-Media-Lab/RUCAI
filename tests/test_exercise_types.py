import re
"""Choosing "Quiz" gives a quiz.

A colleague asked for a quiz and got a group exercise with two reflection
questions in step 3. One template had served all four types -- title,
purpose, step-by-step with timings, preparation, debrief -- and that template
is a group exercise. Worse, with every text ticked and no topic the model got
no excerpts at all, and said so in the draft.

These tests go through every type, language, work format and level, and the
two ways of choosing material.
"""

import itertools

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import exercises as ex
from app.exercises import (
    build_exercise_prompt,
    draft_problem,
    looks_like_front_matter,
    quiz_question_count,
    select_spread_passages,
)

TYPES = ["group_exercise", "discussion_questions", "quiz", "case"]
FORMATS = ["groups", "individual", "plenary"]
LEVELS = ["intro", "advanced"]
LANGS = ["da", "en"]

EXCERPT = [{"filename": "20260919-210909-2-EskjaerHelles2015.pdf", "page_start": 13,
            "content": "Kvantitativ indholdsanalyse er en systematisk analyse af kommunikation. " * 20}]


def _prompt(exercise_type, work_format="groups", level="intro", language="da", minutes=30, wishes=""):
    return build_exercise_prompt(
        exercise_type=exercise_type, topic="", work_format=work_format, duration_minutes=minutes,
        level=level, extra_wishes=wishes, course_title="Kursus", contexts=EXCERPT, language=language,
    )


# ---- every combination asks for its own shape -------------------------------

@pytest.mark.parametrize("exercise_type,work_format,level,language",
                         list(itertools.product(TYPES, FORMATS, LEVELS, LANGS)))
def test_every_combination_asks_for_its_own_type(exercise_type, work_format, level, language):
    prompt = _prompt(exercise_type, work_format, level, language)
    marker = {
        ("quiz", "da"): "Lav en QUIZ", ("quiz", "en"): "Write a QUIZ",
        ("discussion_questions", "da"): "Lav DISKUSSIONSSPØRGSMÅL",
        ("discussion_questions", "en"): "Write DISCUSSION QUESTIONS",
        ("case", "da"): "Lav en CASE-ØVELSE", ("case", "en"): "Write a CASE EXERCISE",
        ("group_exercise", "da"): "Lav en GRUPPEØVELSE", ("group_exercise", "en"): "Write a GROUP EXERCISE",
    }[(exercise_type, language)]
    assert marker in prompt
    # and none of the other three shapes
    others = {"Lav en QUIZ", "Write a QUIZ", "Lav DISKUSSIONSSPØRGSMÅL", "Write DISCUSSION QUESTIONS",
              "Lav en CASE-ØVELSE", "Write a CASE EXERCISE", "Lav en GRUPPEØVELSE", "Write a GROUP EXERCISE"} - {marker}
    assert not any(o in prompt for o in others)
    # the frame the teacher chose is carried whatever the type
    assert ex._WORK_FORMAT_LABELS[language][work_format] in prompt
    assert ex._LEVEL_DEMANDS[language][level] in prompt


def test_a_quiz_is_no_longer_a_group_exercise():
    """The bug itself: the quiz prompt carried the group-exercise template."""
    prompt = _prompt("quiz")
    assert "Trin-for-trin" not in prompt
    assert "## Svarnøgle" in prompt
    assert "A) [svarmulighed]" in prompt


def test_quiz_rules_keep_it_about_content_not_the_book():
    prompt = _prompt("quiz")
    assert "Præcis ét rigtigt svar" in prompt
    assert "aldrig til sidetal, kapitelnumre, forfatternavne" in prompt


def test_the_number_of_questions_follows_the_time():
    assert quiz_question_count(15) == 6, "a 15-minute quiz fits one or two slides"
    assert quiz_question_count(30) == 10
    assert quiz_question_count(5) == 3
    assert quiz_question_count(240) == 10
    assert "Skriv 10 spørgsmål" in _prompt("quiz", minutes=30)
    assert "Skriv 8 spørgsmål" in _prompt("quiz", minutes=20)


def test_the_teachers_wishes_outrank_the_default_format():
    """'Lav den som en tipskupon med 13 spørgsmål' must win over 15 A/B/C."""
    prompt = _prompt("quiz", wishes="som en tipskupon med 13 spørgsmål og 1-X-2")
    assert "tipskupon" in prompt
    assert "medmindre underviserens ønsker" in prompt
    assert "går forud for standardformatet" in prompt


def test_citations_use_the_name_a_teacher_recognises():
    prompt = _prompt("quiz")
    assert "[2-EskjaerHelles2015 – s. 13]" in prompt
    assert "20260919-210909" not in prompt
    assert ".pdf –" not in prompt, "a file extension invites the model to cite the file"


def test_no_preamble_about_the_request():
    """The broken draft opened by telling the teacher the excerpts were missing."""
    assert "ingen indledende bemærkninger" in _prompt("quiz")
    assert "no preliminary remarks" in _prompt("quiz", language="en")


# ---- checking the draft's shape ---------------------------------------------

GOOD_QUIZ = """# Quiz om indholdsanalyse
Grupperne svarer sammen.
## Spørgsmål
**1. Hvad er kvantitativ indholdsanalyse?**
A) En systematisk metode
B) En interviewform
C) En diskursanalyse
**2. Hvad betyder reliabilitet?**
A) Gyldighed
B) Pålidelighed
C) Repræsentativitet
**3. Hvad er en kodebog?**
A) En ordbog
B) En instruks til kodning
C) En litteraturliste
## Svarnøgle
1. A – fordi ...
2. B – fordi ...
3. B – fordi ...
"""

GROUP_EXERCISE_CALLED_A_QUIZ = """# Øvelse: Fra tekst til data
**Trin 1 (8 minutter):** Læs teksten.
**Trin 2 (10 minutter):** Diskuter i grupper.
**Trin 3: Hurtig quiz / refleksion**
1. Hvilken kategori var sværest?
2. Hvordan sikrer I reliabilitet?
"""


def test_a_real_quiz_passes():
    assert draft_problem("quiz", GOOD_QUIZ) is None


def test_the_draft_the_colleague_got_is_caught():
    assert draft_problem("quiz", GROUP_EXERCISE_CALLED_A_QUIZ) is not None


def test_a_quiz_without_its_answer_key_is_caught():
    no_key = GOOD_QUIZ.split("## Svarnøgle")[0]
    assert "svarnøglen" in draft_problem("quiz", no_key)


def test_a_pools_coupon_quiz_passes_too():
    """Checked against A/B/C only, a 1-X-2 quiz would be sent back to be
    rewritten as A/B/C -- undoing exactly what the teacher asked for."""
    coupon = """# Tipskupon
**1. Hvad er reliabilitet?**
1) Pålidelighed
X) Gyldighed
2) Repræsentativitet
**2. Hvad er en kodebog?**
1) En ordbog
X) En instruks til kodning
2) En litteraturliste
**3. Hvad er manifest indhold?**
1) Det skjulte
X) Tonen
2) Det entydigt identificerbare
## Svarnøgle
1. 1 – ...
2. X – ...
3. 2 – ...
"""
    assert draft_problem("quiz", coupon) is None


def test_wishes_are_repeated_after_the_template():
    prompt = _prompt("quiz", wishes="som en tipskupon med 1, X og 2")
    template = prompt.index("## Svarnøgle")
    assert prompt.rindex("som en tipskupon med 1, X og 2") > template
    assert "går forud for skabelonen" in prompt


def test_citations_belong_in_the_answer_key():
    assert "Henvis til tekst og side i svarnøglen" in _prompt("quiz")


def test_other_types_are_checked_too():
    assert draft_problem("discussion_questions", "1. Hvorfor?\n2. Hvordan?\n3. Hvad så?") is None
    assert draft_problem("discussion_questions", "Diskutér teksten i grupper.") is not None
    assert draft_problem("case", "# Titel\n## Casen\nEn kommune ...") is None
    assert draft_problem("case", "# Titel\nDiskutér.") is not None
    assert draft_problem("group_exercise", "Trin 1 (10 minutter): læs") is None
    assert draft_problem("group_exercise", "Læs og diskutér.") is not None


# ---- one retry, with the fault named ----------------------------------------

def _generate(monkeypatch, replies, contexts=EXCERPT, exercise_type="quiz"):
    prompts = []

    def fake(prompt, settings):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    monkeypatch.setattr(ex, "generate_answer", fake)
    monkeypatch.setattr(ex, "gather_exercise_context", lambda *a, **k: contexts)
    result = ex.generate_exercise(
        None, course_id=1, course_title="K", exercise_type=exercise_type, topic="", filenames=[],
        work_format="groups", duration_minutes=30, level="intro", extra_wishes="", language="da",
    )
    return result, prompts


def test_an_off_format_quiz_is_retried_once_with_the_fault_named(monkeypatch):
    result, prompts = _generate(monkeypatch, [GROUP_EXERCISE_CALLED_A_QUIZ, GOOD_QUIZ])
    assert len(prompts) == 2
    assert "fulgte ikke formatet" in prompts[1]
    assert result["content"] == GOOD_QUIZ
    assert result["retried"] is True


def test_a_good_quiz_is_not_retried(monkeypatch):
    result, prompts = _generate(monkeypatch, [GOOD_QUIZ])
    assert len(prompts) == 1
    assert result["retried"] is False


def test_if_the_retry_is_no_better_the_first_draft_stays(monkeypatch):
    result, prompts = _generate(monkeypatch, [GROUP_EXERCISE_CALLED_A_QUIZ, "stadig ingen quiz"])
    assert len(prompts) == 2
    assert result["content"] == GROUP_EXERCISE_CALLED_A_QUIZ


def test_a_failed_retry_keeps_the_first_draft(monkeypatch):
    from app.llm import LlmError

    calls = []

    def fake(prompt, settings):
        calls.append(prompt)
        if len(calls) == 2:
            raise LlmError("tom")
        return GROUP_EXERCISE_CALLED_A_QUIZ

    monkeypatch.setattr(ex, "generate_answer", fake)
    monkeypatch.setattr(ex, "gather_exercise_context", lambda *a, **k: EXCERPT)
    result = ex.generate_exercise(
        None, course_id=1, course_title="K", exercise_type="quiz", topic="", filenames=[],
        work_format="groups", duration_minutes=30, level="intro", extra_wishes="", language="da",
    )
    assert result["content"] == GROUP_EXERCISE_CALLED_A_QUIZ


# ---- the material ------------------------------------------------------------

def test_no_material_is_refused_rather_than_drafted(monkeypatch):
    with pytest.raises(ex.NoExerciseMaterial):
        _generate(monkeypatch, ["x"], contexts=[])


def test_the_endpoint_says_what_to_do(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: {
        "id": 7, "title": "K", "description": "", "is_active": True, "is_locked": False})
    monkeypatch.setattr(ex, "gather_exercise_context", lambda *a, **k: [])
    resp = client.post("/exercises/generate", json={"exercise_type": "quiz"}, headers=auth_headers)
    assert resp.status_code == 422
    assert "Tekster og kursusgange" in resp.json()["detail"]


def test_all_texts_ticked_and_no_topic_means_the_whole_course(monkeypatch):
    """The page sends "all ticked" as an empty list. That used to mean none."""
    asked = {}

    def fake_chunks(settings, course_id, filenames):
        asked["filenames"] = filenames
        return [{"document_id": 1, "filename": "a.pdf", "page_start": 5, "chunk_index": 0,
                 "content": "Løbende tekst om framing og dagsordensfastsættelse. " * 20}]

    monkeypatch.setattr(ex, "_course_content_chunks", fake_chunks)
    picked = ex.gather_exercise_context(None, 1, [], "")
    assert asked["filenames"] == []
    assert len(picked) == 1


def _chunks(doc, n, filename=None):
    return [{"document_id": doc, "filename": filename or f"d{doc}.pdf", "page_start": i + 1, "chunk_index": i,
             "content": f"Side {i + 1}. " + "Løbende akademisk tekst om metode og analyse. " * 20}
            for i in range(n)]


def test_passages_come_from_across_a_text_not_its_first_pages():
    picked = select_spread_passages(_chunks(1, 20))
    pages = [p["page_start"] for p in picked]
    assert len(pages) == ex._MIN_SLOTS
    assert min(pages) > 1 and max(pages) >= 15, pages


def test_every_chosen_text_gets_a_share():
    picked = select_spread_passages(_chunks(1, 10) + _chunks(2, 10) + _chunks(3, 10))
    assert {p["document_id"] for p in picked} == {1, 2, 3}


def test_a_large_course_is_sampled_not_truncated_alphabetically():
    chunks = [c for d in range(1, 21) for c in _chunks(d, 5)]
    picked = select_spread_passages(chunks)
    docs = sorted({p["document_id"] for p in picked})
    assert len(docs) == 12
    assert docs[-1] >= 19, "the last texts must not fall off the end"


def test_every_passage_gets_room_in_the_prompt():
    """A chunk is a whole page; eight of them used to stop after two."""
    contexts = [{"filename": f"t{i}.pdf", "page_start": i, "content": f"TEKST{i} " + "ord " * 2000}
                for i in range(8)]
    prompt = _prompt_with(contexts)
    assert all(f"TEKST{i}" in prompt for i in range(8))


def _prompt_with(contexts):
    return build_exercise_prompt(
        exercise_type="quiz", topic="", work_format="groups", duration_minutes=30, level="intro",
        extra_wishes="", course_title="K", contexts=contexts, language="da",
    )


# ---- front matter ------------------------------------------------------------
# The real pages from the course where the quiz failed.

def test_a_table_of_contents_is_front_matter():
    toc = ("Teori 42 Kapitel 8 Problemformulering og undersøgelsesspørgsmål 44 NOGLE GRUNDBEGREBER I "
           "KVANTITATIV ANALYSE 112 Planlægning 48 Centraltendens 114 Fordelinger og spredningsmål 117 "
           "Kapitel 5 SAMPLING 50 Kapitel 9 Sampling af kommunikationsindhold 52 Kapitel 6 KODNING 60 "
           "Kapitel 7 DATABEHANDLING 80 Validitet 82 Reliabilitet 90 Kapitel 10 Afrapportering 120 "
           "Litteratur 125 Register 130 Om forfatterne 135")
    assert looks_like_front_matter(toc)


def test_a_colophon_is_front_matter():
    colophon = ("Indhold 1. udgave, 1. oplag forfatterne og Hans Reitzels Forlag 2014 Manuskriptredaktør: "
                "Kamma Lund Jensen Forlagsredaktør: Martin Laurberg Omslag: Zoe Naylor Typografisk "
                "tilrettelægning: Lymi DTP-Service og trykt hos Ednas Print Sat med Swift ISBN 978-87-412-5555-1 "
                "Kopiering fra denne bog må kun finde sted på institutioner eller virksomheder, der har "
                "indgået aftale med Copy-Dan Tekst & Node.")
    assert looks_like_front_matter(colophon)


def test_dotted_contents_lines_are_front_matter():
    ocr = ("Del IV At kombinere datakilder og metoder Kapitel 16 Kombinationsdesign ............ 319 "
           "Kapitel 17 Kombination af indholdsanalyse og spørgeskemadata ............ 339 Kapitel 18 "
           "Kombination af medie- og politikdata ............ 357 Bogens bidragydere ........... 375 "
           "Register ............ 377") + " x" * 60
    assert looks_like_front_matter(ocr)


def test_ordinary_running_text_is_not():
    page = ("Kvantitativ indholdsanalyse er med Ole R. Holstis ord en multipurpose research method, "
            "developed specifically for investigating any problem in which the content of communication "
            "serves as the basis of inference. I kapitel 3 og kapitel 4 viser vi, hvordan metoden bygger "
            "på entydige principper for udvælgelse, kodning og analyse (Holsti 1969: 14; Neuendorf 2002: 1). "
            "Med formuleringen systematisk analyse sigter vi på, at undersøgelsen kan gentages af andre "
            "forskere, og at resultaterne derfor kan efterprøves. ") * 2
    assert not looks_like_front_matter(page)


# ---- tidying the finished draft ----------------------------------------------

from app.exercises import balance_answers, danish_quotes, tidy_exercise  # noqa: E402

BUNCHED = """# [Quiz: Misinformation]

## Spørgsmål
**1. Første?**
A) rigtig et
B) forkert
C) forkert
**2. Andet?**
A) rigtig to
B) forkert
C) forkert
**3. Tredje?**
A) rigtig tre
B) forkert
C) forkert
**4. Fjerde?**
A) rigtig fire
B) forkert
C) forkert

## Svarnøgle
1. **A** – fordi et.
2. **A** – fordi to.
3. **A** – fordi tre.
4. **A** – fordi fire.
"""


def _correct_texts(text):
    lines = text.splitlines()
    key = {int(l[0]): l.split("**")[1] for l in lines if re.match(r"^\d\. \*\*[A-D]\*\*", l)}
    found, q = {}, None
    for l in lines:
        m = re.match(r"^\*\*(\d)\.", l)
        if m:
            q = int(m.group(1))
        m = re.match(r"^([A-D])\) (.*)$", l)
        if m and q and m.group(1) == key.get(q):
            found[q] = m.group(2)
    return key, found


def test_correct_answers_are_spread_over_the_letters():
    """The model put the right answer at A in three of four questions however
    the prompt was worded, so students could guess."""
    out = balance_answers(BUNCHED, seed=1)
    key, texts = _correct_texts(out)
    assert max(list(key.values()).count(x) for x in "ABC") <= 2
    assert texts == {1: "rigtig et", 2: "rigtig to", 3: "rigtig tre", 4: "rigtig fire"}, "the right text moves with its letter"


def test_an_explanation_naming_other_options_is_left_alone():
    text = BUNCHED.replace("1. **A** – fordi et.", "1. **A** – fordi et, ikke B) som mange tror.")
    out = balance_answers(text, seed=1)
    assert "1. **A** – fordi et, ikke B)" in out


def test_a_spread_key_is_not_touched():
    spread = BUNCHED.replace("2. **A**", "2. **B**").replace("3. **A**", "3. **C**")
    assert balance_answers(spread, seed=1) == spread


def test_headings_lose_the_templates_brackets_and_danish_gets_danish_quotes():
    out = tidy_exercise(BUNCHED + '\nOm "fake news" og \'hybrid warfare\' i Monsees\' tekst.', "quiz", "da")
    assert out.startswith("# Quiz: Misinformation")
    assert "»fake news«" in out and "»hybrid warfare«" in out and "Monsees' tekst" in out


def test_english_keeps_its_quotation_marks():
    assert tidy_exercise('About "fake news".', "group_exercise", "en") == 'About "fake news".'
    assert danish_quotes('"a" og "b"') == "»a« og »b«"
