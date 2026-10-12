"""An exercise as plain slides in the teacher's own deck.

The deck's own layout and text placeholder; the task itself on the slides (a
quiz's questions, a group exercise's steps), the answer key as a hidden slide
after them, and plain guidance in the notes. Nothing is stored.
"""

import io

from fastapi.testclient import TestClient
from pptx import Presentation

import app.main as main
from app import slides

QUIZ = """Her er et oplæg til quizzen.

### Rådgivning til underviseren
1. **Strategisk segmentering:** noget om Henriksen.
2. **Sekuritisering:** noget om Monsees.

## Spørgsmål
**1. Hvad dominerer det tyske segment i [20260819-084316-Henriksen et al. 2024.pdf]?**
A) Covid-19
B) Ukraine
C) Klima
**2. Hvad betyder sekuritisering?**
A) At gøre noget til et sikkerhedsspørgsmål
B) At kryptere data
**3. Hvem skriver om affekt?**
A) Monsees
B) Henriksen

## Svarnøgle
1. A – Henriksen et al. 2024, s. 7.
2. A – Monsees, s. 3.
3. A – Monsees, s. 9.

Tips:
1. Tag svarene i plenum.
"""

MODEL = '{"title": "Quiz: Informationslandskaber i hybride mediesystemer", "lead_bold": "15 min · alene", "lead": "Svar kort", "notes": "**Formål:** at teste analyse."}'


def _deck(n=3) -> bytes:
    prs = Presentation()
    for i in range(n):
        s = prs.slides.add_slide(prs.slide_layouts[1])  # "Title and Content"
        s.shapes.title.text = f"Slide {i + 1}"
        s.placeholders[1].text_frame.text = "tekst"
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def _open(data):
    return Presentation(io.BytesIO(data))


def test_the_outline_lists_titles_in_order():
    assert [s["title"] for s in slides.outline(_deck())] == ["Slide 1", "Slide 2", "Slide 3"]


def test_the_questions_and_key_are_read_from_the_exercise():
    items, answers = slides.parse_questions(QUIZ)
    assert [i.text for i in items][0] == "Hvad dominerer det tyske segment i Henriksen et al. 2024?"
    assert len(items) == 3, "the numbered advice in the introduction is not a question"
    assert items[0].options == ["A) Covid-19", "B) Ukraine", "C) Klima"]
    assert answers == ["1. A – Henriksen et al. 2024, s. 7.", "2. A – Monsees, s. 3.", "3. A – Monsees, s. 9."]


def test_a_quiz_puts_the_questions_on_slides_and_hides_the_key():
    plan = slides.build_plan("quiz", "x", QUIZ, MODEL)
    out, added = slides.build_slides(_deck(), plan, after=1)
    prs = _open(out)
    titles = [s.shapes.title.text for s in prs.slides]
    assert titles[0] == "Slide 1" and titles[-2:] == ["Slide 2", "Slide 3"]
    quiz, key = prs.slides[1], prs.slides[1 + added - 1]
    body = [sh for sh in quiz.placeholders if sh.placeholder_format.idx == 1][0]
    assert "Hvad dominerer" in body.text_frame.text and "A) Covid-19" in body.text_frame.text
    assert body.width > 0, "a moved placeholder once got width 0 and showed nothing"
    assert key.shapes.title.text == "Svarnøgle" and key._element.get("show") == "0"
    assert quiz._element.get("show") is None


def test_the_title_is_short_whole_words_and_without_a_prefix():
    plan = slides.build_plan("quiz", "x", QUIZ, MODEL)
    assert not plan.title.lower().startswith("quiz")
    assert len(plan.title) <= slides.TITLE_CHARS and not plan.title.endswith(("…", " i", " af"))


def test_the_lead_line_is_the_decks_own_kind_of_text_box():
    plan = slides.build_plan("quiz", "x", QUIZ, MODEL)
    out, _ = slides.build_slides(_deck(), plan)
    new = _open(out).slides[3]
    boxes = [sh for sh in new.shapes if not sh.is_placeholder and sh.has_text_frame]
    assert boxes and boxes[0].text_frame.text == "15 min · alene – Svar kort"
    assert boxes[0].text_frame.paragraphs[0].runs[0].font.bold is True


def test_the_notes_are_plain_text_without_file_names():
    plan = slides.build_plan("quiz", "x", QUIZ, '{"title": "T"}')  # no notes from the model
    assert "**" not in plan.notes and "###" not in plan.notes
    assert "20260819" not in plan.notes and ".pdf" not in plan.notes


def test_many_questions_are_spread_over_slides():
    many = "\n".join(f"**{n}. Spørgsmål nummer {n} om et begreb i teksten?**" for n in range(1, 13))
    plan = slides.build_plan("discussion_questions", "Diskussion", many, '{"title": "Diskussion"}')
    out, added = slides.build_slides(_deck(), plan)
    prs = _open(out)
    new_titles = [s.shapes.title.text for s in list(prs.slides)[3:]]
    assert added >= 3 and all(t.startswith("Diskussion (") for t in new_titles)
    assert not plan.answers, "discussion questions have no answer key"


def test_a_group_exercise_gets_the_models_steps():
    answer = '{"title": "Kodebog", "lead_bold": "25 min · grupper", "lead": "Byg en kodebog", "steps": ["Læs casen (5 min)", "Definér tre kategorier (10 min)", "Test på to artikler (10 min)"]}'
    plan = slides.build_plan("group_exercise", "Kodebog", "Formål: noget", answer)
    assert [i.text for i in plan.items] == ["Læs casen (5 min)", "Definér tre kategorier (10 min)", "Test på to artikler (10 min)"]


def test_a_case_shows_the_situation_before_the_tasks():
    case = "# Case\n## Casen\nEn lokalavis har brugt AI til at skrive nyheder.\n## Opgaver\n1. Hvad er problemet?\n2. Hvad ville I gøre?\n## Til underviseren\nPointer."
    plan = slides.build_plan("case", "Case", case, '{"title": "AI i lokalavisen"}')
    out, added = slides.build_slides(_deck(), plan)
    prs = _open(out)
    assert added == 2
    assert "lokalavis har brugt AI" in prs.slides[3].placeholders[1].text_frame.text
    assert "Hvad er problemet?" in prs.slides[4].placeholders[1].text_frame.text


def test_something_that_is_not_a_deck_is_refused():
    try:
        slides.outline(b"not a zip")
    except slides.SlideDeckError as exc:
        assert ".pptx" in str(exc)
    else:
        raise AssertionError("a broken file was accepted")


def _exercise(monkeypatch):
    monkeypatch.setattr(main, "_active_course_for_request", lambda username: {"id": 3, "title": "K"})
    monkeypatch.setattr(
        main, "list_exercises_for_course",
        lambda conn, course_id: [{"id": 5, "title": "Quiz", "exercise_type": "quiz", "content": QUIZ}],
    )


def test_the_endpoint_returns_the_deck_with_the_slides(client: TestClient, auth_headers, monkeypatch):
    _exercise(monkeypatch)
    monkeypatch.setattr(main, "generate_answer", lambda prompt, settings, **kw: MODEL)
    resp = client.post(
        "/exercises/5/slides",
        files={"deck": ("forelæsning.pptx", _deck(), "application/octet-stream")},
        data={"after_slide": "2"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    assert "forel%C3%A6sning_rucai.pptx" in resp.headers["content-disposition"]
    prs = _open(resp.content)
    titles = [s.shapes.title.text for s in prs.slides]
    assert titles[:2] == ["Slide 1", "Slide 2"] and titles[-1] == "Slide 3"
    assert "Svarnøgle" in titles


def test_only_pptx_files_are_accepted(client: TestClient, auth_headers, monkeypatch):
    _exercise(monkeypatch)
    resp = client.post("/slides/outline", files={"deck": ("noter.pdf", b"%PDF", "application/pdf")}, headers=auth_headers)
    assert resp.status_code == 400


def test_an_exercise_from_another_course_is_not_found(client: TestClient, auth_headers, monkeypatch):
    _exercise(monkeypatch)
    resp = client.post(
        "/exercises/99/slides", files={"deck": ("a.pptx", _deck(), "application/octet-stream")}, headers=auth_headers,
    )
    assert resp.status_code == 404


GROUP = """**Trin 3: Syntese (8 minutter)**
Overvej følgende scenarie: En statslig aktør deler en artikel med en faktuel fejl.

**Trin 4: Plenum (5 minutter)**
Vælg ét af følgende spørgsmål, som gruppen skal præsentere:
1.  Hvorfor er det vigtigt at skelne mellem fejl og vildledning?
2.  Hvordan ændrer debatten sig med security politics?

**Hvad underviseren skal forberede**
* En tidsstyring.
"""


def test_what_the_steps_refer_to_is_read_word_for_word():
    """Asked to copy the scenario and the questions, the model summarised them
    ('the options for the plenary'), leaving the slide pointing at nothing."""
    material = slides.extract_material(GROUP)
    assert material[0].label == "Scenarie"
    assert material[0].text == "En statslig aktør deler en artikel med en faktuel fejl."
    assert material[1].label == "Spørgsmål at vælge mellem"
    assert material[1].options[0].startswith("1. Hvorfor er det vigtigt")


def test_a_group_exercise_gets_a_material_slide_after_its_steps():
    answer = '{"title": "Propaganda, misinformation & disinformation", "steps": ["Syntese (8 min): Vurdér scenariet.", "Plenum (5 min): Vælg ét spørgsmål."]}'
    plan = slides.build_plan("group_exercise", "x", GROUP, answer)
    out, added = slides.build_slides(_deck(), plan)
    prs = _open(out)
    assert added == 2
    material = prs.slides[4]
    assert material.shapes.title.text.endswith("– materiale")
    assert "&" not in material.shapes.title.text, "no dangling '&' when the title is shortened"
    assert "faktuel fejl" in material.placeholders[1].text_frame.text


def test_a_step_opens_with_its_name_in_bold():
    item = slides._step("Begrebsafklaring (7 min): Diskutér forskellene.")
    assert item.label == "Begrebsafklaring (7 min)" and item.text == "Diskutér forskellene."
    plan = slides.SlidePlan(title="T", items=[item])
    out, _ = slides.build_slides(_deck(), plan)
    runs = _open(out).slides[3].placeholders[1].text_frame.paragraphs[0].runs
    assert runs[0].text == "Begrebsafklaring (7 min): " and runs[0].font.bold is True
    assert runs[1].font.bold is False


def test_a_long_step_is_cut_at_a_clause_not_mid_name():
    long = ("Diskutér forskellene på misinformation, disinformation og propaganda, "
            "baseret på Guess & Lyons samt Freelon & Welsh og deres diskussion af eksponering og effekter i praksis")
    cut = slides._clip_clause(long, 120)
    assert cut.endswith(".") and "Freelon &" not in cut


LONG_QUIZ = """# [Quiz: Begrebsafklaring og metodisk kritik]

Denne quiz er en individuel opgave. Tidsforbrug: ca. 10 minutter.

## Spørgsmål

**1. Hvordan adskiller disinformation sig fra misinformation?**
A) Misinformation er karakteriseret ved at være faktuelt forkert, mens disinformation specifikt betegner den del af misinformationen, der bevidst formidles med henblik på at vildlede.
B) Misinformation er information, der ikke kan verificeres videnskabeligt, mens disinformation er faktuelt korrekt.

## Svarnøgle
1. **A** – Disinformation er bevidst formidlet (Guess and Lyons 2021, s. 2).
"""


def test_quiz_options_and_answers_are_never_cut():
    """Cutting an option at 110 characters removed exactly the part that told
    it apart from the others, and the quiz could not be answered."""
    items, answers = slides.parse_questions(LONG_QUIZ)
    assert items[0].options[0].endswith("med henblik på at vildlede.")
    assert "…" not in " ".join(items[0].options)
    assert answers == ["1. A – Disinformation er bevidst formidlet (Guess and Lyons 2021, s. 2)."]


def test_an_unusable_model_answer_still_gives_a_real_title_and_lead():
    plan = slides.build_plan("quiz", "Quiz med svarnøgle: Du skal quizze dem i pensum", LONG_QUIZ, "ikke JSON")
    assert plan.title == "Begrebsafklaring og metodisk kritik"
    assert plan.lead_bold == "10 min · individuelt"
    assert "Spørgsmål" not in plan.notes and "Svarnøgle" not in plan.notes


def test_json_with_an_unescaped_quote_is_still_read():
    raw = '{"title": "Begrebsafklaring", "lead_bold": "10 min", "notes": "Lyt efter "skurk"-pointen"}'
    data = slides._json(raw)
    assert data["title"] == "Begrebsafklaring" and data["lead_bold"] == "10 min"
