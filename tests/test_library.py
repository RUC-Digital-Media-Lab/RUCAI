"""Mit bibliotek: a teacher's texts across courses, each once, reused without
being read in again, with an author, year and title the teacher can edit."""

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main
from app import library as lib


def _doc(id, course, sha="aaa", **kw):
    base = {
        "id": id, "course_id": course, "course_title": f"Kursus {course}", "filename": f"20261004-124947-tekst{id}.pdf",
        "display_name": "", "path": f"/x/{id}.pdf", "created_at": f"2026-10-0{id}", "file_sha256": sha,
        "ref_title": "", "ref_authors": "", "ref_year": "", "ref_source": "", "chunk_count": 5,
    }
    base.update(kw)
    return base


# ---- grouping -------------------------------------------------------------------

def test_the_same_file_in_three_courses_is_one_text():
    texts = lib.group_documents([_doc(1, 10), _doc(2, 11), _doc(3, 12)], active_course_id=11)
    assert len(texts) == 1
    t = texts[0]
    assert [c["id"] for c in t["courses"]] == [10, 11, 12]
    assert t["in_active_course"] is True
    assert t["document_id"] == 3, "the newest copy stands for the text"
    assert t["name"] == "tekst3.pdf", "our upload stamp is not part of the name"


def test_different_files_are_different_texts_and_unreadable_ones_are_left_out():
    texts = lib.group_documents([_doc(1, 10, "a"), _doc(2, 10, "b"), _doc(3, 10, "c", chunk_count=0)], None)
    assert sorted(t["key"] for t in texts) == ["a", "b"]


def test_the_teachers_reference_wins_over_a_guess():
    texts = lib.group_documents(
        [_doc(1, 10, ref_authors="Gæt", ref_source="ai"), _doc(2, 11, ref_authors="Eskjær, M.", ref_source="teacher")], None
    )
    assert texts[0]["authors"] == "Eskjær, M." and texts[0]["ref_source"] == "teacher"


def test_a_file_that_is_gone_stands_alone():
    texts = lib.group_documents([_doc(1, 10, sha=None), _doc(2, 11, sha=None)], None)
    assert len(texts) == 2


# ---- references ----------------------------------------------------------------------

def test_the_models_reference_is_read_leniently():
    ref = lib.parse_reference('Her er den:\n```json\n{"title": "Hybride medier", "authors": "Eskjær, M.", "year": "udgivet 2015"}\n```')
    assert ref == {"title": "Hybride medier", "authors": "Eskjær, M.", "year": "2015"}


def test_no_year_is_better_than_a_wrong_one():
    assert lib.parse_reference('{"title": "X", "authors": "", "year": "ukendt"}')["year"] == ""
    assert lib.parse_reference("ingen json her") == {"title": "", "authors": "", "year": ""}


def test_a_reading_list_line():
    assert lib.reference_line({"authors": "Eskjær, M.", "year": "2015", "title": "Hybride medier"}) == "Eskjær, M. (2015). Hybride medier"
    assert lib.reference_line({"authors": "", "year": "", "title": "", "name": "noter.pdf"}) == "(u.å.). noter.pdf"


def test_a_copied_file_gets_its_own_path(tmp_path: Path):
    src = tmp_path / "20261004-124947-tekst.pdf"
    src.write_bytes(b"%PDF data")
    one = lib.copy_file_for_course(str(src), 7, tmp_path)
    two = lib.copy_file_for_course(str(src), 7, tmp_path)
    assert one != two and one.read_bytes() == b"%PDF data"
    assert one.parent.name == "course-7" and one.name.endswith("-tekst.pdf")
    assert lib.file_sha256(str(one)) == lib.file_sha256(str(src))


# ---- the API --------------------------------------------------------------------------

def _api(monkeypatch, docs, active=20):
    monkeypatch.setattr(main, "library_documents", lambda c, owner: [dict(d) for d in docs])
    monkeypatch.setattr(main, "set_document_sha", lambda *a: None)
    monkeypatch.setattr(main, "_active_course_for_request", lambda u: {"id": active, "title": "Aktivt"})
    calls = {}
    monkeypatch.setattr(main, "copy_document_to_course", lambda c, doc_id, course, path: calls.update(copy=(doc_id, course)) or 99)
    monkeypatch.setattr(main.lib, "copy_file_for_course", lambda src, course, root: Path(f"/up/course-{course}/kopi.pdf"))
    monkeypatch.setattr(main, "set_document_reference", lambda c, ids, title, authors, year, source: calls.update(ref=(sorted(ids), title, authors, year, source)))
    return calls


def test_the_library_lists_texts_and_whether_they_are_in_the_open_course(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, [_doc(1, 10), _doc(2, 20, sha="b")])
    data = client.get("/library", headers=auth_headers).json()
    assert data["active_course_id"] == 20
    assert {t["key"]: t["in_active_course"] for t in data["texts"]} == {"aaa": False, "b": True}


def test_using_a_text_copies_it_without_reading_it_again(client: TestClient, auth_headers, monkeypatch):
    calls = _api(monkeypatch, [_doc(1, 10)])
    resp = client.post("/library/use", headers=auth_headers, json={"document_id": 1})
    assert resp.json() == {"document_id": 99, "already": False}
    assert calls["copy"] == (1, 20)


def test_a_text_already_in_the_course_is_not_copied_twice(client: TestClient, auth_headers, monkeypatch):
    calls = _api(monkeypatch, [_doc(1, 10), _doc(2, 20)])
    resp = client.post("/library/use", headers=auth_headers, json={"document_id": 1})
    assert resp.json() == {"document_id": 2, "already": True} and "copy" not in calls


def test_someone_elses_text_cannot_be_used(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, [_doc(1, 10)])
    assert client.post("/library/use", headers=auth_headers, json={"document_id": 555}).status_code == 404


def test_upload_check_finds_files_already_in_the_library(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, [_doc(1, 10)])
    matches = client.post("/library/match", headers=auth_headers, json={"hashes": ["AAA", "zzz"]}).json()["matches"]
    assert list(matches) == ["aaa"]


def test_an_edited_reference_is_kept_on_every_copy(client: TestClient, auth_headers, monkeypatch):
    calls = _api(monkeypatch, [_doc(1, 10), _doc(2, 11), _doc(3, 12, sha="other")])
    client.put("/library/1/reference", headers=auth_headers, json={"authors": " Eskjær, M. ", "year": "2015", "title": "Hybride medier"})
    assert calls["ref"] == ([1, 2], "Hybride medier", "Eskjær, M.", "2015", "teacher")


def test_rucai_does_not_guess_over_what_the_teacher_wrote(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, [_doc(1, 10, ref_authors="Eskjær, M.", ref_source="teacher")])
    assert client.post("/library/1/reference/suggest", headers=auth_headers).status_code == 409


def test_a_guess_is_saved_marked_as_a_guess(client: TestClient, auth_headers, monkeypatch):
    calls = _api(monkeypatch, [_doc(1, 10)])
    monkeypatch.setattr(main, "first_passages", lambda c, doc_id: ["Hybride medier\nMark Eskjær\n2015"])
    monkeypatch.setattr(main, "generate_answer", lambda p, s: '{"title": "Hybride medier", "authors": "Eskjær, M.", "year": "2015"}')
    resp = client.post("/library/1/reference/suggest", headers=auth_headers)
    assert resp.json()["ref_source"] == "ai"
    assert calls["ref"] == ([1], "Hybride medier", "Eskjær, M.", "2015", "ai")


def test_the_file_name_is_given_as_a_clue():
    prompt = lib.reference_prompt(["Kapitel 6"], "da", "Madsen (2022) Statistik for ikke-statistikere - kap 6.pdf")
    assert "Filen hedder: Madsen (2022) Statistik for ikke-statistikere - kap 6." in prompt
    assert "Filen hedder" not in lib.reference_prompt(["Kapitel 6"], "da", "")
