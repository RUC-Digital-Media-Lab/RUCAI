"""Indsæt fra Moodle: a pasted course page becomes kursusgange with their texts."""

from fastapi.testclient import TestClient

import app.main as main
from app import moodle_import as mi

# Shaped like a real RUC course page as the browser copies it (links kept),
# shortened, with made-up teachers.
PLAN = """
* A) Introduktion til kurset. Journalistik som forskningsfelt.
Pensum:
Barbie Zelizer (2008): "Going beyond Disciplinary Boundaries" i Löffelholz og Weaver (red.): Global Journalism Research. Wiley-Blackwell, s. 253-266.
   * [Zelizer 2008 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=1)
* [22/9, kl. 12:15-16:00 i 46.3-042: Indholdsanalyse (Anna)](https://moodle.ruc.dk/course/section.php?id=11)
Vi gennemgår kvantitativ indholdsanalyse som metode.
Pensum
Mikkel Fugl Eskjær og Rasmus Helles (2015): "Hvad er kvantitativ indholdsanalyse" i Kvantitativ Indholdsanalyse. Samfundslitteratur, s. 9-19.
Jim MacNamara (2018): "Content analysis" i Napoli (red.): Mediated Communication. Tilgængelig via KB: https://ebookcentral-proquest-com.ep.fjernadgang.kb.dk/lib/kbdk/detail.action?docID=5156188
Supplerende litteratur
   * Franziska Oehmer-Pedrazzi et al. (2023): Standardized Content Analysis in Communication Research. Springer. https://link.springer.com/book/10.1007/978-3-658-36179-2
   * [Eskjær og Helles (2015) Fil](https://moodle.ruc.dk/mod/resource/view.php?id=2)PDF
   * [runde1 kodning Fil](https://moodle.ruc.dk/mod/resource/view.php?id=3)XLSX
   * [Awilda-ChromeMappe](https://moodle.ruc.dk/mod/folder/view.php?id=4)
   * [indholdsanalyse slides Fil](https://moodle.ruc.dk/mod/resource/view.php?id=5)PPTX
* [24/9 kl. 12:15-16:00 i 46.3-042: Kvalitativ tekstanalyse (Bo og Carla)](https://moodle.ruc.dk/course/section.php?id=12)
Pensum (links via RUB, DOI eller som PDF):
[Willig, C. (2014). Discourses and discourse analysis. SAGE.](https://moodle.ruc.dk/pluginfile.php/9/course/section/12/willig.pdf)
Farkas, J. (2023). Discourse analysis in journalism studies. Journalistica, 17(1). https://doi.org/10.7146/journalistica.v17i1.138573
[Becker Jensen, Leif. Indføring i tekstanalyse. 2. [i. e. ny] udgave, Samfundslitteratur, 2013.](https://moodle.ruc.dk/pluginfile.php/9/course/section/12/jensen.pdf)
* [29/9: Kvantitative data (Anna)](https://moodle.ruc.dk/course/section.php?id=13)
Pensum:
Madsen, B. S. (2022), kap. 4: "Stikprøver", s. 65-91.
Madsen, B. S. (2022), kap. 6: "Analyse af kvalitative data", s. 149–161.
Knaflic, C. N. (2015). Kap 2 in Storytelling with data. Wiley.
   * [Madsen (2022) kap 4 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=6)PDF
   * [Madsen (2022) kap 6 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=7)PDF
   * [Storytelling with Data - 2015 chap2 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=8)PDF
* [29/10 kl. 08:15-12: Forskningsdesign (Dorte)](https://moodle.ruc.dk/course/section.php?id=14)
Alan Bryman (2016): "Chapter 3: Research Design". I Social Research Methods. Oxford University Press.
   * [Bryman 2016 - ch3 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=9)
"""


def _by_name(sessions):
    return {s["name"]: s for s in sessions}


def test_sections_become_kursusgange_with_teachers():
    sessions = mi.parse_course_plan(text=PLAN)
    names = [s["name"] for s in sessions]
    assert names == [
        "A) Introduktion til kurset.",
        "22/9: Indholdsanalyse",
        "24/9: Kvalitativ tekstanalyse",
        "29/9: Kvantitative data",
        "29/10: Forskningsdesign",
    ]
    by = _by_name(sessions)
    assert by["22/9: Indholdsanalyse"]["teachers"] == ["Anna"]
    assert by["24/9: Kvalitativ tekstanalyse"]["teachers"] == ["Bo", "Carla"]
    desc = by["22/9: Indholdsanalyse"]["description"]
    assert desc.startswith("Underviser: Anna\nVi gennemgår kvantitativ indholdsanalyse")
    # The reading list stays in the description; the prompt has a rule for it.
    assert "Jim MacNamara (2018)" in desc
    # File lines are listed as texts, not repeated in the description.
    assert "runde1" not in desc


def test_a_moodle_file_takes_the_role_of_the_reference_it_is():
    session = _by_name(mi.parse_course_plan(text=PLAN))["22/9: Indholdsanalyse"]
    items = {i["label"]: i for i in session["items"]}
    eskjaer = items["Eskjær og Helles (2015)"]
    assert eskjaer["role"] == "pensum" and eskjaer["kind"] == "moodle_file" and eskjaer["ext"] == "pdf"
    assert len(eskjaer["covers"]) == 1
    macnamara = next(i for i in session["items"] if i["label"].startswith("Jim MacNamara"))
    assert macnamara["kind"] == "library_link"
    springer = next(i for i in session["items"] if i["label"].startswith("Franziska"))
    assert springer["role"] == "supplerende" and springer["kind"] == "web_link"
    slides = items["indholdsanalyse slides"]
    assert slides["role"] == "slides" and slides["ext"] == "pptx"
    # A spreadsheet and a folder of software are not readings.
    assert {k["label"] for k in session["skipped"]} == {"runde1 kodning", "Awilda-Chrome"}


def test_files_sitting_in_the_section_text_and_dois():
    session = _by_name(mi.parse_course_plan(text=PLAN))["24/9: Kvalitativ tekstanalyse"]
    kinds = {i["label"].split(".")[0]: i["kind"] for i in session["items"]}
    assert kinds["Willig, C"] == "moodle_file"
    assert kinds["Farkas, J"] == "doi"
    # Brackets inside the link text do not break the link.
    assert kinds["Becker Jensen, Leif"] == "moodle_file"


def test_files_named_after_their_title_and_two_chapters_of_one_book():
    session = _by_name(mi.parse_course_plan(text=PLAN))["29/9: Kvantitative data"]
    labels = [i["label"] for i in session["items"]]
    # The Knaflic reference is the Storytelling file, so it is not listed twice.
    assert not any(label.startswith("Knaflic") for label in labels)
    assert "Storytelling with Data - 2015 chap2" in labels
    assert all(i["role"] == "pensum" for i in session["items"])


def test_references_without_a_pensum_heading():
    session = _by_name(mi.parse_course_plan(text=PLAN))["29/10: Forskningsdesign"]
    [bryman] = session["items"]
    assert bryman["label"] == "Bryman 2016 - ch3" and bryman["role"] == "pensum"


def test_html_from_the_browser():
    html = """
    <ul>
      <li class="section"><h3><a href="https://moodle.ruc.dk/course/section.php?id=11">22/9: Indholdsanalyse (Anna)</a></h3>
        <div class="summary"><p>Vi gennemgår indholdsanalyse.</p><p>Pensum</p>
          <p>Jann, B., &amp; Hinz, T. (2016). Kap 9. The SAGE handbook of survey methodology.</p></div>
        <ul>
          <li class="activity"><a href="https://moodle.ruc.dk/mod/resource/view.php?id=2"><span>Jann Hinz 2016<span class="accesshide"> Fil</span></span></a><div>PDF</div></li>
          <li class="activity"><a href="https://moodle.ruc.dk/mod/resource/view.php?id=3"><span>kodning<span> Fil</span></span></a><div>XLSX</div></li>
        </ul>
      </li>
    </ul>
    <script>alert(1)</script>
    """
    [session] = mi.parse_course_plan(html=html)
    assert session["name"] == "22/9: Indholdsanalyse" and session["teachers"] == ["Anna"]
    [item] = session["items"]
    assert item["label"] == "Jann Hinz 2016" and item["ext"] == "pdf" and item["role"] == "pensum"
    assert session["skipped"] == [{"label": "kodning", "why": "XLSX"}]
    assert "alert" not in session["description"]


def test_a_whole_page_copy_with_the_course_index_gives_each_section_once():
    index = (
        "* [22/9: Indholdsanalyse (Anna)](https://moodle.ruc.dk/course/section.php?id=11)\n"
        "* [Eskjær og Helles (2015) Fil](https://moodle.ruc.dk/mod/resource/view.php?id=2)\n"
    )
    page = (
        "* [22/9: Indholdsanalyse (Anna)](https://moodle.ruc.dk/course/section.php?id=11)\n"
        "Pensum\n"
        "Eskjær og Helles (2015): Kvantitativ Indholdsanalyse. Samfundslitteratur.\n"
        "* [Eskjær og Helles (2015) Fil](https://moodle.ruc.dk/mod/resource/view.php?id=2)PDF\n"
    )
    [session] = mi.parse_course_plan(text=index + page)
    assert len(session["items"]) == 1


def test_plain_text_without_links_finds_sections_by_their_date():
    text = "22/9 kl. 12:15: Indholdsanalyse (Anna)\nVi gennemgår metoden.\n29/9: Statistik (Bo)\nPensum\nMadsen, B. S. (2022), kap. 4."
    sessions = mi.parse_course_plan(text=text)
    assert [s["name"] for s in sessions] == ["22/9: Indholdsanalyse", "29/9: Statistik"]
    assert sessions[1]["items"][0]["kind"] == "no_link"


def test_split_teachers():
    assert mi.split_teachers("Tekstanalyse (Leif og Eva)") == ("Tekstanalyse", ["Leif", "Eva"])
    assert mi.split_teachers("Tekstanalyse (Leif, Eva & Bo)") == ("Tekstanalyse", ["Leif", "Eva", "Bo"])
    # Not names: brackets that say something else stay in the title.
    assert mi.split_teachers("Workshop (obligatorisk)") == ("Workshop (obligatorisk)", [])
    assert mi.split_teachers("Bryman (2016)") == ("Bryman (2016)", [])


def test_uploaded_filenames_answer_to_their_items():
    eskjaer = {"label": "Eskjær og Helles (2015)", "covers": []}
    assert mi.match_score(eskjaer, "20261009-120000-EskjaerHelles2015.pdf")
    assert not mi.match_score(eskjaer, "Eskjaer_Helles_2019.pdf")
    sjorslev = {"label": "Sjørslev, I. 2015: Hvordan er noget sandt?", "covers": []}
    assert mi.match_score(sjorslev, "Sjoerslev.pdf")
    slides = {"label": "Slides Intro", "covers": []}
    assert mi.match_score(slides, "Slides Intro.pdf")
    assert not mi.match_score(slides, "Program.pdf")


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def commit(self):
        pass


def test_match_plan_tells_two_chapters_apart(monkeypatch):
    from app import db

    items = [
        {"id": 1, "label": "Madsen (2022) kap 4", "covers": [], "document_id": None},
        {"id": 2, "label": "Madsen (2022) kap 6", "covers": [], "document_id": None},
    ]
    monkeypatch.setattr(db, "list_course_plan", lambda conn, course_id: {5: {"teachers": [], "items": items}})
    monkeypatch.setattr(db, "list_documents_for_course", lambda conn, course_id: [
        {"id": 10, "filename": "Madsen_2022_kap6.pdf", "kind": "material"},
        {"id": 11, "filename": "Madsen_2022_kap4.pdf", "kind": "material"},
        {"id": 12, "filename": "gruppens_udkast.pdf", "kind": "draft"},
    ])
    found, placed = {}, []
    monkeypatch.setattr(db, "set_plan_item_document", lambda conn, item_id, doc_id: found.__setitem__(item_id, doc_id))
    monkeypatch.setattr(db, "add_block_document", lambda conn, block_id, course_id, doc_id: placed.append((block_id, doc_id)))
    assert mi.match_plan(_Conn(), 3) == 2
    assert found == {1: 11, 2: 10}
    assert sorted(placed) == [(5, 10), (5, 11)]


# ---- the API -------------------------------------------------------------------

def _course(workspace_type: str = "teaching") -> dict:
    return {
        "id": 3, "owner_username": "frede", "title": "Kursus", "description": "d",
        "is_active": True, "workspace_type": workspace_type, "created_at": "2026-07-01T00:00:00+00:00",
    }


def test_course_plan_requires_auth(client: TestClient):
    assert client.post("/course-plan/parse", json={"text": "x"}).status_code == 401
    assert client.post("/course-plan/apply", json={"sessions": []}).status_code == 401
    assert client.get("/course-plan").status_code == 401


def test_parse_endpoint_creates_nothing(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "create_block", lambda *a, **k: (_ for _ in ()).throw(AssertionError("created")))
    resp = client.post("/course-plan/parse", json={"text": PLAN}, headers=auth_headers)
    assert resp.status_code == 200
    assert len(resp.json()["sessions"]) == 5


def test_apply_creates_new_and_updates_existing_kursusgange(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: [{"id": 1, "name": "22/9: Indholdsanalyse"}])
    created, updated, plans = [], [], {}
    monkeypatch.setattr(main, "create_block", lambda conn, course_id, name, goal, description=None: (
        created.append((name, description)) or {"id": 2, "name": name}
    ))
    monkeypatch.setattr(main, "update_block", lambda conn, block_id, course_id, name, goal, description: (
        updated.append((block_id, description)) or {"id": block_id, "name": name}
    ))
    monkeypatch.setattr(main, "save_block_plan", lambda conn, block_id, teachers, items: plans.__setitem__(block_id, (teachers, items)))
    monkeypatch.setattr(main.moodle_import, "match_plan", lambda conn, course_id: 4)
    sessions = [
        {"name": "22/9: Indholdsanalyse", "teachers": ["Anna"], "description": "Underviser: Anna", "items": [
            {"label": "Eskjær og Helles (2015)", "role": "pensum", "kind": "moodle_file", "url": None, "ext": "pdf", "covers": []},
        ]},
        {"name": "24/9: Tekstanalyse", "teachers": ["Bo", "Carla"], "description": "", "items": []},
    ]
    resp = client.post("/course-plan/apply", json={"sessions": sessions}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json() == {"created": 1, "updated": 1, "found": 4}
    assert updated == [(1, "Underviser: Anna")]
    assert created == [("24/9: Tekstanalyse", None)]
    assert plans[1][0] == ["Anna"] and plans[1][1][0]["role"] == "pensum"
    assert plans[2][0] == ["Bo", "Carla"]


def test_apply_cuts_what_runs_over_instead_of_refusing(client: TestClient, auth_headers, monkeypatch):
    """A long Moodle page once gave a 422 and saved nothing, with no sign of it."""
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: [])
    created, plans = [], {}
    monkeypatch.setattr(main, "create_block", lambda conn, course_id, name, goal, description=None: (
        created.append((name, description)) or {"id": len(created), "name": name}
    ))
    monkeypatch.setattr(main, "save_block_plan", lambda conn, block_id, teachers, items: plans.__setitem__(block_id, items))
    monkeypatch.setattr(main.moodle_import, "match_plan", lambda conn, course_id: 0)
    session = {
        "name": "  ", "description": "x" * 30000, "teachers": [],
        "items": [
            {"label": "", "role": "pensum", "kind": "no_link"},
            {"label": "Y" * 400, "role": "hemmelig", "kind": "ukendt", "url": "javascript:alert(1)"},
        ],
    }
    resp = client.post("/course-plan/apply", json={"sessions": [session]}, headers=auth_headers)
    assert resp.status_code == 200
    [(name, description)] = created
    assert name == "Kursusgang" and len(description) == mi.MAX_DESCRIPTION_CHARS
    [item] = plans[1]
    assert len(item["label"]) == mi.MAX_LABEL_CHARS
    assert (item["role"], item["kind"], item["url"]) == ("andet", "no_link", None)


def test_supervision_projects_have_no_moodle_plan(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course("supervision"))
    resp = client.post("/course-plan/parse", json={"text": PLAN}, headers=auth_headers)
    assert resp.status_code == 400


def test_upload_to_a_kursusgang_of_another_course_is_refused(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: None)
    files = {"file": ("slides.pptx", b"PK\x03\x04fake", "application/octet-stream")}
    resp = client.post("/upload/document", headers=auth_headers, files=files, data={"block_id": "99"})
    assert resp.status_code == 404


def test_upload_to_a_kursusgang_carries_the_block_to_the_ingest(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "get_block", lambda conn, block_id, course_id: {"id": block_id})
    monkeypatch.setattr(main, "create_ingest_job", lambda conn, course_id, path, scan_mode="digital", **kw: 77)
    started = []
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: started.append(a))
    files = {"file": ("slides.pptx", b"PK\x03\x04fake", "application/octet-stream")}
    resp = client.post("/upload/document", headers=auth_headers, files=files, data={"block_id": "5", "scan_mode": "auto"})
    assert resp.status_code == 200 and resp.json()["job_id"] == 77
    assert started[0][-1] == 5


def test_one_chapter_file_does_not_answer_for_the_other_chapter(monkeypatch):
    from app import db

    items = [
        {"id": 1, "label": "Madsen (2022) kap 4", "covers": [], "document_id": None},
        {"id": 2, "label": "Madsen (2022) kap 6 (149-161)", "covers": [], "document_id": None},
    ]
    monkeypatch.setattr(db, "list_course_plan", lambda conn, course_id: {5: {"teachers": [], "items": items}})
    monkeypatch.setattr(db, "list_documents_for_course", lambda conn, course_id: [
        {"id": 11, "filename": "20261009-120000-Madsen_2022_kap4.docx", "kind": "material"},
    ])
    found = {}
    monkeypatch.setattr(db, "set_plan_item_document", lambda conn, item_id, doc_id: found.__setitem__(item_id, doc_id))
    monkeypatch.setattr(db, "add_block_document", lambda *a: None)
    assert mi.match_plan(_Conn(), 3, document_id=11) == 1
    assert found == {1: 11}


# An English course page: the date and teacher sit in the first line of the
# section, and the readings are "Mandatory" and "Supplementary".
ENGLISH = """
* [Statistics](https://moodle.ruc.dk/course/section.php?id=21)
Friday, February 6, 13.15-17.00 (Teacher: Jens, Room: 46.1-049)
Topics of today
Reading data into Python
Hypothesis testing
Mandatory reading
D. Sculley, et. al. (2015). Hidden technical debt in machine learning systems. Advances in neural information processing systems, 28.
[A Gentle Introduction to MLOps | Towards Data Science](https://towardsdatascience.com/a-gentle-introduction-to-mlops)
Supplementary reading
Haslwanter, T. (2022). An Introduction to Statistics with Python. Springer, Cham.
   * [Slides 2026-02-06 Fil](https://moodle.ruc.dk/mod/resource/view.php?id=31)PDF
* [Machine Learning Operations (MLOps)](https://moodle.ruc.dk/course/section.php?id=22)
Monday, February 23, 12.15-16.00 (Teacher: Shabab/Jens, Room: 46.2-042)
"""


def test_an_english_page_with_teachers_in_the_first_line():
    stats, mlops = mi.parse_course_plan(text=ENGLISH)
    assert stats["teachers"] == ["Jens"]
    # The teacher is already named in the description; not twice.
    assert stats["description"].startswith("Friday, February 6")
    roles = [(i["role"], i["label"][:12]) for i in stats["items"]]
    assert roles == [
        ("pensum", "D. Sculley, "),
        ("pensum", "A Gentle Int"),
        ("supplerende", "Haslwanter, "),
        ("slides", "Slides 2026-"),
    ]
    # An acronym in brackets is part of the title, not a teacher.
    assert mlops["name"] == "Machine Learning Operations (MLOps)"
    assert mlops["teachers"] == ["Shabab", "Jens"]


def test_a_topic_that_starts_with_reading_is_not_a_reading_list():
    text = (
        "* [Intro](https://moodle.ruc.dk/course/section.php?id=1)\n"
        "Reading data into Python\n"
        "Wickham, H. (2017). R for Data Science. O'Reilly.\n"
    )
    [session] = mi.parse_course_plan(text=text)
    # Still found: a reference starting with a name and a year needs no heading.
    assert session["items"][0]["role"] == "pensum"
    assert mi._heading_role("Reading data into Python") is None
    assert mi._heading_role("Reading") == "pensum"
    assert mi._heading_role("Mandatory reading") == "pensum"
