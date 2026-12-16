"""Zotero: a teacher puts a course's texts in a Zotero collection, and RUCAI
fetches the collection -- the reference from Zotero, the PDF from Zotero's
storage -- into the open course."""

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

import app.main as main
from app import zotero

PDF = b"%PDF-1.7 a text"


def _item(key, title, creators=None, date="", item_type="journalArticle", children=0):
    return {
        "key": key,
        "data": {"itemType": item_type, "title": title, "creators": creators or [], "date": date},
        "meta": {"numChildren": children},
    }


def _pdf_child(key, link_mode="imported_file", filename="tekst.pdf"):
    return {
        "key": key,
        "data": {"itemType": "attachment", "contentType": "application/pdf", "linkMode": link_mode, "filename": filename},
    }


ROUTES = {
    "/keys/current": {"userID": 42, "username": "frede", "access": {"user": {"library": True, "files": True}}},
    "/users/42/groups": [],
    "/users/42/collections": [
        {"key": "CHILD001", "data": {"name": "Uge 1", "parentCollection": "PARENT01"}, "meta": {"numItems": 2}},
        {"key": "PARENT01", "data": {"name": "Politisk kommunikation F26", "parentCollection": False}, "meta": {"numItems": 0}},
        {"key": "ANDEN001", "data": {"name": "Andet", "parentCollection": False}, "meta": {"numItems": 1}},
    ],
    "/users/42/collections/PARENT01/items/top": [],
    "/users/42/collections/CHILD001/items/top": [
        _item("ITEMAAAA", "Hybride medier", [{"creatorType": "author", "lastName": "Eskjær", "firstName": "Mikkel Fugl"}], "2015-03", children=1),
        _item("ITEMBBBB", "Kun et link", [{"creatorType": "author", "name": "Folketinget"}], "May 2020", children=1),
        _item("NOTECCCC", "", item_type="note"),
        {"key": "LOOSEPDF", "data": {"itemType": "attachment", "title": "Noter.pdf", "contentType": "application/pdf",
                                     "linkMode": "imported_file", "filename": "Noter.pdf"}, "meta": {}},
    ],
    "/users/42/items/ITEMAAAA/children": [_pdf_child("ATTAAAAA", filename="Eskjær 2015.pdf")],
    "/users/42/items/ITEMBBBB/children": [_pdf_child("ATTBBBBB", link_mode="linked_file")],
}


def _fake_zotero(monkeypatch, routes=None, files=None):
    routes = routes if routes is not None else ROUTES
    files = files if files is not None else {"ATTAAAAA": PDF, "LOOSEPDF": PDF}
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/file"):
            key = path.split("/")[-2]
            return httpx.Response(200, content=files[key]) if key in files else httpx.Response(404)
        if path not in routes:
            return httpx.Response(404)
        body = routes[path]
        return httpx.Response(200, json=body, headers={"Total-Results": str(len(body) if isinstance(body, list) else 1)})

    def client(api_key, timeout=30.0):
        return httpx.Client(base_url=zotero.API_BASE, headers={"Zotero-API-Key": api_key},
                            transport=httpx.MockTransport(handler))

    monkeypatch.setattr(zotero, "_client", client)
    return seen


# ---- reading Zotero -------------------------------------------------------------

def test_authors_are_written_as_the_library_writes_them():
    creators = [
        {"creatorType": "author", "lastName": "Eskjær", "firstName": "Mikkel Fugl"},
        {"creatorType": "editor", "lastName": "Hjarvard", "firstName": "Stig"},
        {"creatorType": "author", "name": "Folketinget"},
    ]
    assert zotero.format_authors(creators) == "Eskjær, M. F. & Folketinget"
    assert zotero.format_authors([creators[1]]) == "Hjarvard, S.", "an editor stands in when there is no author"


def test_a_year_is_found_in_any_date_zotero_holds():
    assert zotero.year_of("2015-03-01") == "2015"
    assert zotero.year_of("May 2020") == "2020"
    assert zotero.year_of("") == ""


def test_collections_come_as_a_tree_each_after_its_parent(monkeypatch):
    _fake_zotero(monkeypatch)
    names = [(c["name"], c["depth"]) for c in zotero.list_collections("k", "users/42")]
    assert names == [("Andet", 0), ("Politisk kommunikation F26", 0), ("Uge 1", 1)]


def test_a_course_collection_brings_its_weeks_along(monkeypatch):
    _fake_zotero(monkeypatch)
    collections = zotero.list_collections("k", "users/42")
    parent = next(c for c in collections if c["key"] == "PARENT01")
    assert parent["subcollections"] == ["CHILD001"] and parent["total"] == 2
    subs = [c for c in collections if c["key"] in parent["subcollections"]]
    items = zotero.collection_items("k", "users/42", "PARENT01", subs)
    assert {i["key"]: i["collection"] for i in items} == {"ITEMAAAA": "Uge 1", "ITEMBBBB": "Uge 1", "LOOSEPDF": "Uge 1"}


def test_a_collections_texts_with_their_pdfs(monkeypatch):
    _fake_zotero(monkeypatch)
    items = {i["key"]: i for i in zotero.collection_items("k", "users/42", "CHILD001")}
    assert "NOTECCCC" not in items, "a note is not a text"
    a = items["ITEMAAAA"]
    assert (a["authors"], a["year"], a["title"]) == ("Eskjær, M. F.", "2015", "Hybride medier")
    assert a["pdf"] == {"key": "ATTAAAAA", "filename": "Eskjær 2015.pdf"}
    assert items["ITEMBBBB"]["pdf"] is None, "a linked file is on the teacher's disk, not in Zotero"
    assert items["LOOSEPDF"]["pdf"]["key"] == "LOOSEPDF" and items["LOOSEPDF"]["title"] == "Noter"


def test_only_a_pdf_is_kept(monkeypatch, tmp_path: Path):
    _fake_zotero(monkeypatch, files={"ATTAAAAA": b"<html>login</html>"})
    try:
        zotero.download_pdf("k", "users/42", "ATTAAAAA", tmp_path / "x.pdf")
    except zotero.ZoteroError as exc:
        assert exc.status_code == 422
    else:
        raise AssertionError("an HTML page is not a PDF")


def test_a_pdf_zotero_does_not_have_says_why(monkeypatch, tmp_path: Path):
    _fake_zotero(monkeypatch, files={})
    try:
        zotero.download_pdf("k", "users/42", "ATTAAAAA", tmp_path / "x.pdf")
    except zotero.ZoteroError as exc:
        assert "synkroniseret" in str(exc)


def test_file_names_are_safe_and_readable():
    assert zotero.safe_filename({"key": "K", "pdf": {"filename": "a/b:c.pdf"}}) == "a b c.pdf"
    assert zotero.safe_filename({"key": "K", "authors": "Eskjær, M.", "year": "2015", "title": "Hybride medier", "pdf": {}}) == "Eskjær (2015) Hybride medier.pdf"


def test_only_zotero_shaped_libraries_and_keys_pass():
    assert zotero.valid_library("users/42") and zotero.valid_library("groups/7")
    assert not zotero.valid_library("users/42/../../keys") and not zotero.valid_library("http://x")
    assert zotero.valid_key("CHILD001") and not zotero.valid_key("child001") and not zotero.valid_key("../x")


# ---- the API --------------------------------------------------------------------------

def _api(monkeypatch, docs=None, account=True, active=20):
    store = {"account": {"user_id": "42", "username": "frede", "api_key_encrypted": "enc", "api_key_hint": "abc…wxyz"} if account else None}
    calls = {"jobs": {}, "refs": [], "keys": [], "copies": [], "ingested": []}
    monkeypatch.setattr(main, "get_zotero_account", lambda c, u: store["account"])
    monkeypatch.setattr(main, "save_zotero_account", lambda c, u, uid, name, enc, hint: store.update(account={"user_id": uid, "username": name, "api_key_encrypted": enc, "api_key_hint": hint}))
    monkeypatch.setattr(main, "delete_zotero_account", lambda c, u: store.update(account=None))
    monkeypatch.setattr(main, "decrypt_secret", lambda token: "the-key")
    monkeypatch.setattr(main, "encrypt_secret", lambda plain: "enc")
    monkeypatch.setattr(main, "library_documents", lambda c, owner: [dict(d) for d in (docs or [])])
    monkeypatch.setattr(main, "set_document_sha", lambda *a: None)
    monkeypatch.setattr(main, "_active_course_for_request", lambda u: {"id": active, "title": "Aktivt"})
    monkeypatch.setattr(main, "personal_library_id", lambda c, owner: 77)
    counter = iter(range(100, 200))
    monkeypatch.setattr(main, "create_ingest_job", lambda c, course, path, scan_mode="digital", kind=None: next(counter))
    monkeypatch.setattr(main, "update_ingest_job", lambda c, job_id, **kw: calls["jobs"].__setitem__(job_id, kw))
    monkeypatch.setattr(main, "detect_scan_mode", lambda p: ("digital", "high"))

    def ingest(input_path, settings, course_id, scan_mode, progress_cb=None, kind=None):
        calls["ingested"].append(Path(input_path).read_bytes())
        calls.setdefault("courses", []).append(course_id)
        return 500 + len(calls["ingested"]), 3

    monkeypatch.setattr(main, "ingest_document", ingest)
    monkeypatch.setattr(main, "copy_document_to_course", lambda c, doc_id, course, path: calls["copies"].append(doc_id) or 900)
    monkeypatch.setattr(main.lib, "copy_file_for_course", lambda src, course, root: Path(f"/up/course-{course}/kopi.pdf"))
    monkeypatch.setattr(main, "set_document_reference", lambda c, ids, title, authors, year, source: calls["refs"].append((ids, title, authors, year, source)))
    monkeypatch.setattr(main, "set_document_zotero_key", lambda c, doc_id, key: calls["keys"].append((doc_id, key)))
    # The background thread, run where the test can see it.
    monkeypatch.setattr(main, "_start_zotero_import", lambda *args: main._run_zotero_import(*args))
    return store, calls


def _doc(id, course, **kw):
    base = {"id": id, "course_id": course, "course_title": f"Kursus {course}", "filename": f"t{id}.pdf", "display_name": "",
            "path": f"/x/{id}.pdf", "created_at": "2026-10-01", "file_sha256": f"sha{id}", "ref_title": "", "ref_authors": "",
            "ref_year": "", "ref_source": "", "zotero_key": "", "chunk_count": 5}
    base.update(kw)
    return base


def test_a_key_is_checked_with_zotero_before_it_is_kept(client: TestClient, auth_headers, monkeypatch):
    store, _ = _api(monkeypatch, account=False)
    _fake_zotero(monkeypatch)
    assert client.get("/zotero/account", headers=auth_headers).json() == {"connected": False}
    resp = client.put("/zotero/account", headers=auth_headers, json={"api_key": "  abcdefghijklmnopqrstuvwx \n"})
    assert resp.json()["connected"] is True and resp.json()["username"] == "frede"
    assert store["account"]["user_id"] == "42" and store["account"]["api_key_encrypted"] == "enc"
    assert "abcdefghijklmnopqrstuvwx" not in resp.text, "the key is never sent back"


def test_a_key_without_library_access_is_refused(client: TestClient, auth_headers, monkeypatch):
    store, _ = _api(monkeypatch, account=False)
    _fake_zotero(monkeypatch, routes={"/keys/current": {"userID": 42, "access": {"user": {}}}})
    resp = client.put("/zotero/account", headers=auth_headers, json={"api_key": "abc"})
    assert resp.status_code == 400 and store["account"] is None


def test_someone_elses_user_library_is_not_ours_to_open(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch)
    _fake_zotero(monkeypatch)
    assert client.get("/zotero/collections", headers=auth_headers, params={"library": "users/43"}).status_code == 400
    assert client.get("/zotero/collections", headers=auth_headers, params={"library": "users/42"}).status_code == 200


def test_without_a_connection_zotero_asks_for_one(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, account=False)
    assert client.get("/zotero/libraries", headers=auth_headers).status_code == 404


def test_an_unknown_collection_is_refused(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch)
    _fake_zotero(monkeypatch)
    resp = client.get("/zotero/items", headers=auth_headers, params={"library": "users/42", "collection": "NOSUCH01"})
    assert resp.status_code == 404


def test_items_say_whether_the_library_already_has_them(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, docs=[_doc(1, 20, zotero_key="users/42/ITEMAAAA")])
    _fake_zotero(monkeypatch)
    items = client.get("/zotero/items", headers=auth_headers, params={"library": "users/42", "collection": "CHILD001"}).json()["items"]
    status = {i["key"]: (i["in_library"], i["has_pdf"]) for i in items}
    assert status == {"ITEMAAAA": (True, True), "ITEMBBBB": (False, False), "LOOSEPDF": (False, True)}


def test_a_collection_is_fetched_read_in_and_keeps_zoteros_reference(client: TestClient, auth_headers, monkeypatch, tmp_path):
    _, calls = _api(monkeypatch)
    _fake_zotero(monkeypatch)
    data = client.post("/zotero/import", headers=auth_headers, json={"library": "users/42", "collection": "CHILD001"}).json()
    assert [q["key"] for q in data["queued"]] == ["ITEMAAAA", "LOOSEPDF"]
    assert data["skipped"] == [{"key": "ITEMBBBB", "title": "Kun et link", "reason": "no_pdf"}]
    assert data["queued"][0]["filename"].endswith("-Eskjær 2015.pdf")
    assert calls["ingested"] == [PDF, PDF]
    assert calls["refs"][0] == ([501], "Hybride medier", "Eskjær, M. F.", "2015", "zotero")
    assert calls["keys"] == [(501, "users/42/ITEMAAAA"), (502, "users/42/LOOSEPDF")]
    assert all(job["status"] == "done" for job in [calls["jobs"][100], calls["jobs"][101]])
    assert calls["courses"] == [77, 77], "read into the teacher's library, not the open course"


def test_the_teacher_can_pick_which_texts(client: TestClient, auth_headers, monkeypatch):
    _, calls = _api(monkeypatch)
    _fake_zotero(monkeypatch)
    data = client.post("/zotero/import", headers=auth_headers,
                       json={"library": "users/42", "collection": "CHILD001", "item_keys": ["LOOSEPDF"]}).json()
    assert [q["key"] for q in data["queued"]] == ["LOOSEPDF"] and len(calls["ingested"]) == 1


def test_a_text_already_fetched_is_not_fetched_again(client: TestClient, auth_headers, monkeypatch):
    _, calls = _api(monkeypatch, docs=[_doc(7, 11, zotero_key="users/42/ITEMAAAA")])
    seen = _fake_zotero(monkeypatch)
    data = client.post("/zotero/import", headers=auth_headers,
                       json={"library": "users/42", "collection": "CHILD001", "item_keys": ["ITEMAAAA"]}).json()
    assert data["queued"] == [] and data["skipped"][0]["reason"] == "in_library"
    assert not any(r.url.path.endswith("/file") for r in seen), "nothing is downloaded"


def test_the_same_pdf_uploaded_by_hand_gets_zoteros_reference_not_a_copy(client: TestClient, auth_headers, monkeypatch):
    import hashlib

    sha = hashlib.sha256(PDF).hexdigest()
    _, calls = _api(monkeypatch, docs=[_doc(8, 11, file_sha256=sha, ref_source="ai", ref_authors="Gæt"),
                                       _doc(9, 12, file_sha256=sha, ref_source="ai", ref_authors="Gæt")])
    _fake_zotero(monkeypatch)
    client.post("/zotero/import", headers=auth_headers, json={"library": "users/42", "collection": "CHILD001", "item_keys": ["ITEMAAAA"]})
    assert calls["copies"] == [] and calls["ingested"] == []
    assert calls["refs"] == [([8, 9], "Hybride medier", "Eskjær, M. F.", "2015", "zotero")]
    assert calls["keys"] == [(8, "users/42/ITEMAAAA"), (9, "users/42/ITEMAAAA")]


def test_what_the_teacher_wrote_stands(client: TestClient, auth_headers, monkeypatch):
    import hashlib

    sha = hashlib.sha256(PDF).hexdigest()
    _, calls = _api(monkeypatch, docs=[_doc(8, 11, file_sha256=sha, ref_source="teacher", ref_authors="Eskjær, M.")])
    _fake_zotero(monkeypatch)
    client.post("/zotero/import", headers=auth_headers, json={"library": "users/42", "collection": "CHILD001", "item_keys": ["ITEMAAAA"]})
    assert calls["refs"] == [] and calls["keys"] == [(8, "users/42/ITEMAAAA")]


def test_a_pdf_that_cannot_be_fetched_fails_its_own_job_only(client: TestClient, auth_headers, monkeypatch):
    _, calls = _api(monkeypatch)
    _fake_zotero(monkeypatch, files={"LOOSEPDF": PDF})
    client.post("/zotero/import", headers=auth_headers, json={"library": "users/42", "collection": "CHILD001"})
    assert calls["jobs"][100]["status"] == "failed" and "synkroniseret" in calls["jobs"][100]["error"]
    assert calls["jobs"][101]["status"] == "done"


def test_zoteros_reference_ranks_between_the_teachers_and_a_guess():
    from app import library as lib

    texts = lib.group_documents([_doc(1, 10, file_sha256="s", ref_authors="Gæt", ref_source="ai"),
                                 _doc(2, 11, file_sha256="s", ref_authors="Eskjær, M. F.", ref_source="zotero")], None)
    assert texts[0]["ref_source"] == "zotero"


def test_a_text_only_in_the_library_can_be_removed_but_not_one_a_course_uses(client: TestClient, auth_headers, monkeypatch):
    deleted = []
    _api(monkeypatch, docs=[_doc(1, 77, course_kind="library", file_sha256="a"),
                            _doc(2, 77, course_kind="library", file_sha256="b"), _doc(3, 20, file_sha256="b")])
    monkeypatch.setattr(main, "delete_document", lambda c, doc_id: deleted.append(doc_id))
    assert client.delete("/library/1", headers=auth_headers).json() == {"deleted": [1]}
    assert client.delete("/library/2", headers=auth_headers).status_code == 409
    assert deleted == [1]


def test_the_library_is_not_a_course_using_the_text():
    from app import library as lib

    texts = lib.group_documents([_doc(1, 77, course_kind="library", file_sha256="s"), _doc(2, 20, file_sha256="s")], 20)
    assert [c["id"] for c in texts[0]["courses"]] == [20]


# ---- the library's limit --------------------------------------------------------------

def _full_library(n, **kw):
    return [_doc(i, 20 + i % 3, file_sha256=f"sha{i}", **kw) for i in range(1, n + 1)]


def test_the_library_says_how_full_it_is(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, docs=_full_library(3) + [_doc(50, 30, file_sha256="sha1")])
    monkeypatch.setattr(main, "count_pending_ingest_jobs", lambda c, owner: 2)
    limit = client.get("/library", headers=auth_headers).json()["limit"]
    assert limit == {"max": 99, "used": 5, "room": 94}, "a text in two courses counts once; texts being read in count"


def test_zotero_refuses_more_than_there_is_room_for(client: TestClient, auth_headers, monkeypatch):
    _, calls = _api(monkeypatch, docs=_full_library(98))
    _fake_zotero(monkeypatch)
    resp = client.post("/zotero/import", headers=auth_headers, json={"library": "users/42", "collection": "CHILD001"})
    assert resp.status_code == 409 and resp.json()["detail"].startswith("Your library has room for 1 more texts (99 at most).")
    assert calls["jobs"] == {} and calls["ingested"] == []
    one = client.post("/zotero/import", headers=auth_headers,
                      json={"library": "users/42", "collection": "CHILD001", "item_keys": ["LOOSEPDF"]})
    assert len(one.json()["queued"]) == 1


def test_an_upload_past_the_limit_is_refused(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, docs=_full_library(99))
    started = []
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: started.append(a))
    resp = client.post("/upload/document", headers=auth_headers, files={"file": ("ny.pdf", PDF, "application/pdf")})
    assert resp.status_code == 409 and started == []


def test_a_file_already_in_the_library_takes_no_place(client: TestClient, auth_headers, monkeypatch):
    import hashlib

    docs = _full_library(98) + [_doc(99, 20, file_sha256=hashlib.sha256(PDF).hexdigest())]
    _api(monkeypatch, docs=docs)
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: None)
    resp = client.post("/upload/document", headers=auth_headers, files={"file": ("igen.pdf", PDF, "application/pdf")})
    assert resp.status_code == 200


def test_a_groups_draft_is_not_held_to_the_limit(client: TestClient, auth_headers, monkeypatch):
    _api(monkeypatch, docs=_full_library(99))
    monkeypatch.setattr(main, "_require_supervision", lambda course: None)
    monkeypatch.setattr(main, "_start_ingest_thread", lambda *a, **k: None)
    resp = client.post("/upload/document", headers=auth_headers, data={"kind": "draft"},
                       files={"file": ("udkast.pdf", PDF, "application/pdf")})
    assert resp.status_code == 200
