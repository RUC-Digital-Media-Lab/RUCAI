"""Asking about one text gets that text -- not its table of contents.

A teacher asked "hvad står der i ek´kjær teksten" and was answered from
tables of contents. Four things went wrong together, one test group each:

1. The text was not recognised: the file is "EskjaerHelles2015", the question
   said "Eskjær" (with a typo), and æ never met ae.
2. Most of the text was hidden: 11 of its 19 pages were marked as a reference
   list because they contained the word "litteratur" -- as in the publisher,
   Samfundslitteratur.
3. Tables of contents and colophons counted as running text.
4. The answer drew on whatever mentioned the author's name, rather than on
   the text itself from beginning to end.

The page texts below are the real ones from rucai.dk, shortened.
"""

from fastapi.testclient import TestClient

import app.chat as chat
import app.main as main
from app.chat import is_overview_question, named_documents
from app.content_roles import classify_chunk_role, front_matter_reason, reference_reason
from app.search import spread_evenly

DOCS = [
    (208, ["20260919-210909-2-EskjaerHelles2015.pdf", ""]),
    (209, ["20260919-210910-Elmelund2014-Indholdsanalyse.pdf", ""]),
    (211, ["Mediated_Communication_----_(11._Content_Analysis).pdf", ""]),
]


# ---- 1. the name ---------------------------------------------------------------

def test_the_question_that_failed_now_finds_the_text():
    assert named_documents("hvad står der i ek´kjær teksten", DOCS) == [208]


def test_danish_letters_meet_their_spelled_out_form():
    assert named_documents("hvad står der i eskjær teksten", DOCS) == [208]
    assert named_documents("hvad står der i Eskjærs tekst?", DOCS) == [208]


def test_words_run_together_in_a_filename_are_separated():
    """"EskjaerHelles2015" is found by "Helles" too."""
    assert named_documents("hvad siger Helles-teksten", DOCS) == [208]


def test_a_short_word_must_match_exactly():
    """One-letter slips are only forgiven in names of six letters or more."""
    docs = [(1, ["Kant.pdf"]), (2, ["Hall 1980.pdf"])]
    assert named_documents("hvad står der i Kent-teksten", docs) == []


def test_without_saying_it_is_about_a_text_nothing_is_narrowed():
    """A subject word colliding with a title is not a request for that title."""
    assert named_documents("hvad er indholdsanalyse?", DOCS) == []


def test_too_many_matches_narrow_nothing():
    docs = [(i, [f"Learning theory {i}.pdf"]) for i in range(5)]
    assert named_documents("hvad står der i teksten om learning", docs) == []


def test_the_text_matching_most_words_wins():
    """Found on rucai.dk: "Nielsen" matched three texts, only one "Jensenius"."""
    docs = [(148, ["Nielsn_Jensenius_1996.pdf"]), (150, ["Nielsen - 2020 - Problem-Oriented Project Work.pdf"]),
            (151, ["Nielsen and Lars Birch Andreasen - 2013.pdf"])]
    assert named_documents("hvad handler Nielsen og Jensenius-bogen om?", docs) == [148]


def test_a_long_word_is_found_inside_a_run_together_filename():
    docs = [(140, ["Kolmos_2008_PBLogprojektarbejde_kap1.pdf"]),
            (158, ["Servant-Miklos and Kolmos - 2022 - Student conceptions of PBL.pdf"])]
    assert named_documents("hvad står der i Kolmos-teksten om PBL og projektarbejde", docs) == [140]


def test_overview_questions_are_told_from_questions_about_something():
    assert is_overview_question("hvad står der i ek´kjær teksten")
    assert is_overview_question("Hvad handler Eskjærs tekst om?")
    assert is_overview_question("opsummér Elmelund-kapitlet")
    assert is_overview_question("what does the Macnamara chapter say?")
    assert not is_overview_question("hvad siger Eskjær-teksten om reliabilitet?")
    assert not is_overview_question("what does the chapter say about coding?")


# ---- 2. reference lists --------------------------------------------------------

ESKJAER_P2 = (
    "INDHOLD Mikkel Fugl Eskjær og Rasmus Helles Kvantitativ indholdsanalyse Udgivet i serien Kort og "
    "præcist om medier og kommunikation Serien redigeres af Stig Hjarvard, Simon Møberg Torp og Henrik "
    "Schjerning 1. udgave 2015 © Samfundslitteratur 2015 Omslag: Imperiet Sats: Samfundslitteratur "
    "ISBN 978-87-593-2016-3 Samfundslitteratur Rosenørns Allé 9 1970 Frederiksberg C"
)
ESKJAER_P7 = (
    "14 KAPITEL 1 kontekst, og der typisk ikke hersker samme grad af intersubjektiv enighed om. Set i "
    "dette lys er kvantitative analyser overvejende rettet mod denotative aspekter af teksten, men disse "
    "kan være både manifeste og latente. Når den klassiske litteratur om indholdsanalyse taler om "
    "manifest indhold, sigter den til det, der står eksplicit (Berelson 1952: 18; Holsti 1969: 12). "
) * 3
REFERENCE_PAGE = (
    "Referencer Andersen, L.B. & A.S. Binderkrantz (2011). Guide til NVivo 9. København: Hans Reitzels "
    "Forlag. Binderkrantz, A.S. & C. Green-Pedersen (2009). Policy or processes in focus? The "
    "International Journal of Press/Politics, 14(2): 166-185. Holsti, O. R. (1969). Content Analysis "
    "for the Social Sciences and Humanities. Reading: Addison-Wesley."
)


def test_the_word_litteratur_no_longer_hides_a_page():
    """Page 7 of Eskjær & Helles: running text that mentions 'litteratur'."""
    assert classify_chunk_role(ESKJAER_P7) == "content"


def test_a_real_reference_list_is_still_one():
    assert reference_reason(REFERENCE_PAGE) is not None
    assert classify_chunk_role(REFERENCE_PAGE) == "reference"


def test_a_literature_review_section_is_text():
    page = ("Literature Review The purpose of this literature review is to cover what has been written "
            "about the differences between project work and PBL as described by Barrows. ") * 4
    assert classify_chunk_role(page) == "content"


def test_the_end_of_a_text_is_kept_when_its_reference_list_starts_late_on_the_page():
    page = ("The conclusion follows from the analysis above, and it has consequences for how "
            "universities organise supervision. ") * 12 + REFERENCE_PAGE.replace("Referencer", "References")
    assert classify_chunk_role(page) == "content"


def test_a_doi_in_every_page_header_is_not_a_reference_list():
    """PLOS One prints the article's own DOI at the top of each page."""
    page = ("PLOS One | https://doi.org/10.1371/journal.pone.0321592 May 7, 2025 11 / 18 "
            "The higher the interest in politics, the likelier it is for participants to share. ") * 3
    assert classify_chunk_role(page) == "content"


# ---- 3. front matter -----------------------------------------------------------

def test_a_colophon_is_front_matter():
    assert front_matter_reason(ESKJAER_P2) == "colophon"
    assert classify_chunk_role(ESKJAER_P2) == "front_matter"


def test_a_scanned_table_of_contents_is_front_matter():
    toc = ("Teori 42 Kapitel 8 Prob!emformulering og undersøgelsesspørgsmål 44 NOGLE GRUNDBEGREBER I "
           "KVANTITATIV ANALYSE 112 Planlægning 48 Centrater dens 114 Fordelinger og spredningsmå 117 "
           "Kapitel 5 SAMPLING 50 Kapitel 9 Sampling af komrnLnikationsrdhod: vilkår og udfordringer Sl "
           "METODEPLURALISME 124 Sandsynlighedsbaseret udvælgelse 53 For og imod metodekombination 125 "
           "Kapitel 6 KODNING 67 LITTERATUR 33 Kodeskema 71 INDEKS 37 Datakategoler 72 Kapitel 7 "
           "DATABEHANDLING OG ANALYSE 83 Fase I: Deskriptiv analyse 84 Indledende valg 84 Datarapporten 86")
    assert classify_chunk_role(toc) == "front_matter"


def test_an_index_is_front_matter():
    index = ("games and simulations 30, 54, 66, 71, 72–4, 86, 88, 97–103, 109, 110, 115 gaps in "
             "knowledge 8 Generation C 37–8, 95 assessment design 3–4, 19, 52, 63–6, 78–80, 85, "
             "119–24, 133; peer 19, 29, 85; self 19, 29, 85 avatars 70, 71, 76, 91 blogs 12, 44–6")
    assert classify_chunk_role(index) == "front_matter"


def test_an_ebook_footer_does_not_make_a_page_a_colophon():
    page = ("Attachment Devices My line of argument should not be confused with attachment theory, "
            "the school of psychology associated with John Bowlby. Copyright © 2023. University of "
            "Chicago Press. All rights reserved. ") * 3
    assert classify_chunk_role(page) == "content"


def test_a_reader_toolbar_saying_indholdsfortegnelse_is_not_a_contents_page():
    page = ("INDHOLDSFORTEGNELSE REGISTER Dette materiale er ophavsretsligt beskyttet og må ikke "
            "videregives. Begrebet ikonicitet henviser til den egenskab ved et tegn, at det ligner "
            "det, det står for. Peirce skelner mellem tre slags ikoner, og forskellen er vigtig. ") * 2
    assert classify_chunk_role(page) == "content"


def test_a_table_of_results_is_not_an_index():
    page = ("Tabell 5.2. Talande aktörer i Kobra (procent) 2001 2005 2011 2016 Akademiker 6 7 5 9 "
            "Arkitekt 4 3 0 1 Formgivare 2 2 1 3 Journalist 12 14 11 15 Konstnär 20 18 22 19 ") * 2
    assert classify_chunk_role(page) == "content"


# ---- 4. the whole text ---------------------------------------------------------

def test_passages_come_from_beginning_middle_and_end():
    assert spread_evenly(list(range(1, 20)), 6) == [2, 5, 8, 12, 15, 18]
    assert spread_evenly([1, 2], 6) == [1, 2]
    assert spread_evenly([1, 2, 3], 0) == []


def _course():
    return {"id": 20, "title": "K", "description": "", "is_active": True, "is_locked": False}


def test_an_overview_question_uses_the_spread_not_a_search(monkeypatch):
    spread = [{"filename": "2-EskjaerHelles2015.pdf", "document_id": 208, "page_start": p,
               "chunk_index": p, "content": f"Side {p} om kvantitativ indholdsanalyse."} for p in (5, 8, 11, 14, 17, 19)]
    monkeypatch.setattr(chat, "course_documents", lambda settings, course_id: DOCS)
    monkeypatch.setattr(chat, "spread_document_chunks", lambda s, c, ids, total: spread if ids == [208] else [])
    searched = []
    monkeypatch.setattr(chat, "search_chunks", lambda *a, **k: searched.append(k) or [])
    captured = {}
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: captured.setdefault("prompt", prompt) and "svar")

    result = chat.chat_response("hvad står der i ek´kjær teksten", None, "auto", 20)
    assert [c["page_start"] for c in result["contexts"]] == [5, 8, 11, 14, 17, 19]
    # all six pages reach the model, not just the first one per text
    for p in (5, 8, 11, 14, 17, 19):
        assert f"Side {p} om" in captured["prompt"]
    # the only searches left are for "Nævnt i pensumtekster"
    assert all(k.get("include_reference_chunks") for k in searched)


def test_a_question_about_something_in_the_text_searches_within_it(monkeypatch):
    monkeypatch.setattr(chat, "course_documents", lambda settings, course_id: DOCS)
    calls = []

    def fake_search(query, settings, top_k, course_id, **kw):
        calls.append(kw)
        if kw.get("document_ids") == [208]:
            return [{"filename": "2-EskjaerHelles2015.pdf", "document_id": 208, "page_start": 30,
                     "chunk_index": 30, "content": "Reliabilitet handler om ...", "distance": 0.2}]
        return []

    monkeypatch.setattr(chat, "search_chunks", fake_search)
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: "svar")
    result = chat.chat_response("hvad siger Eskjær-teksten om reliabilitet?", None, "auto", 20)
    assert [c["page_start"] for c in result["contexts"]] == [30]
    assert any(k.get("document_ids") == [208] for k in calls)


def test_an_unnamed_question_takes_the_usual_path(monkeypatch):
    monkeypatch.setattr(chat, "course_documents", lambda settings, course_id: DOCS)
    monkeypatch.setattr(chat, "spread_document_chunks", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no")))
    calls = []
    monkeypatch.setattr(chat, "search_chunks", lambda *a, **k: calls.append(k) or [])
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: "svar")
    chat.chat_response("hvad er indholdsanalyse?", None, "auto", 20)
    assert calls and not any(k.get("document_ids") for k in calls)


def test_a_student_window_does_the_same(client: TestClient, monkeypatch):
    from app.auth import hash_password

    hashed = hash_password("pw1234")
    instance = {"id": 88, "name": "Hold A", "instance_code": "ABC234XY", "password_hash": hashed,
                "is_active": True, "effective_system_prompt_snapshot": "Du er en hjælper."}
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: instance)
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, _id: instance)
    monkeypatch.setattr(main, "_window_slots", lambda conn, iid: [])
    monkeypatch.setattr(main, "list_student_chat_messages_for_instance", lambda *a, **k: [])
    monkeypatch.setattr(main, "create_student_conversation", lambda *a, **k: 1)
    monkeypatch.setattr(main, "insert_student_chat_message", lambda *a, **k: None)
    monkeypatch.setattr(main, "get_student_conversation", lambda *a, **k: None)
    monkeypatch.setattr(main, "instance_documents", lambda settings, iid: [(208, ["2-EskjaerHelles2015.pdf"])])
    spread = [{"filename": "2-EskjaerHelles2015.pdf", "document_id": 208, "page_start": p, "chunk_index": p,
               "content": f"Side {p}.", "origin": "course"} for p in (5, 11, 17)]
    monkeypatch.setattr(main, "spread_instance_chunks", lambda s, iid, ids, total: spread if ids == [208] else [])
    monkeypatch.setattr(main, "search_instance_chunks", lambda *a, **k: [])
    prompts = []
    monkeypatch.setattr(main, "chat_with_config", lambda messages, s, c: prompts.append(main._render_messages(messages)) or "svar")

    client.post("/student/login", json={"instance_code": "ABC234XY", "password": "pw1234"})
    resp = client.post("/student/chat", json={"message": "hvad står der i eskjær teksten"})
    assert resp.status_code == 200, resp.text
    for p in (5, 11, 17):
        assert f"Side {p}." in prompts[0]
