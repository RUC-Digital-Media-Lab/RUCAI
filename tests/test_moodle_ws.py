"""Hent fra Moodle: logging in as the Moodle app does, reading a course's
sections as kursusgange and fetching their files."""

import base64
import hashlib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import moodle_ws as mw

BASE = "https://moodle.example.dk"
TOKEN = "0123456789abcdef0123456789abcdef"


def _launch_link(passport: str, token: str = TOKEN, base: str = BASE) -> str:
    site = hashlib.md5(f"{base}{passport}".encode()).hexdigest()
    return "moodlemobile://token=" + base64.b64encode(f"{site}:::{token}:::privatepart".encode()).decode()


# ---- the login link ---------------------------------------------------------

def test_token_from_the_link_moodle_offers():
    assert mw.token_from_link(_launch_link("abc"), "abc", BASE) == TOKEN


def test_link_from_another_login_is_refused():
    with pytest.raises(mw.MoodleError) as exc:
        mw.token_from_link(_launch_link("abc"), "other", BASE)
    assert exc.value.status_code == 400


def test_link_pasted_with_line_breaks_and_without_passport():
    link = _launch_link("abc")
    assert mw.token_from_link(f"  {link[:30]}\n{link[30:]} ", None, BASE) == TOKEN


def test_bare_key_and_garbage():
    assert mw.token_from_link(TOKEN.upper()) == TOKEN
    for bad in ("hej", "moodlemobile://token=!!!", "moodlemobile://token=" + base64.b64encode(b"x:::y").decode()):
        with pytest.raises(mw.MoodleError):
            mw.token_from_link(bad)


def test_the_pages_own_address_gets_its_own_explanation():
    """A teacher copied the address bar, with Chrome's text fragment, instead of the link."""
    pasted = mw.launch_url("abc", BASE) + "#:~:text=Klik%20her%20hvis%20ikke%20appen"
    with pytest.raises(mw.MoodleError) as exc:
        mw.token_from_link(pasted, "abc", BASE)
    assert "blå link" in str(exc.value)


def test_launch_url_asks_for_the_page_with_the_link():
    url = mw.launch_url("p1", BASE)
    assert url.startswith(f"{BASE}/admin/tool/mobile/launch.php?")
    assert "service=moodle_mobile_app" in url and "passport=p1" in url and "confirmed=1" in url


def test_course_id_from_id_or_address():
    assert mw.course_id_from("1234", BASE) == 1234
    assert mw.course_id_from(f"{BASE}/course/view.php?id=77#section-2", BASE) == 77
    for bad in ("https://evil.example/course/view.php?id=1", f"{BASE}/mod/resource/view.php?id=5", ""):
        with pytest.raises(mw.MoodleError):
            mw.course_id_from(bad, BASE)


def test_key_is_kept_in_memory_and_never_shown(monkeypatch):
    monkeypatch.setenv("MOODLE_URL", BASE)
    shown = mw.remember("frede", TOKEN, {"userid": 5, "fullname": "Frede", "sitename": "RUC Moodle"})
    assert TOKEN not in str(shown) and shown["connected"]
    assert mw.session_for("frede")["token"] == TOKEN
    mw.forget("frede")
    assert mw.session_for("frede") is None


def test_key_expires(monkeypatch):
    mw.remember("frede", TOKEN, {"userid": 5})
    monkeypatch.setattr(mw.time, "time", lambda: 10**12)
    assert mw.session_for("frede") is None


# ---- sections to kursusgange ------------------------------------------------

def _file(name: str, mimetype: str = "application/pdf", ctx: int = 1, size: int = 1000) -> dict:
    return {
        "type": "file", "filename": name, "filepath": "/", "filesize": size, "mimetype": mimetype,
        "fileurl": f"{BASE}/webservice/pluginfile.php/{ctx}/mod_resource/content/1/{name}?forcedownload=1",
    }


SECTIONS = [
    {"id": 10, "section": 0, "name": "Generelt", "summary": "", "visible": 1, "modules": [
        {"modname": "forum", "name": "Meddelelser"},
    ]},
    {"id": 11, "section": 1, "visible": 1,
     "name": "22/9, kl. 12:15-16:00 i 46.3-042: Indholdsanalyse (Frederik)",
     "summary": "<p>Vi ser på kodning.</p><p><strong>Pensum:</strong></p><ul>"
                "<li>Krippendorff, K. (2018). Content Analysis, kap. 5.</li>"
                f'<li>Neuendorf (2017). <a href="{BASE}/webservice/pluginfile.php/9/course/section/11/Neuendorf_2017.pdf">The Content Analysis Guidebook</a></li>'
                "</ul>",
     "modules": [
         {"modname": "resource", "name": "Krippendorff 2018 kap 5", "url": f"{BASE}/mod/resource/view.php?id=101",
          "contents": [_file("Krippendorff_2018.pdf", ctx=101)]},
         {"modname": "resource", "name": "Slides kursusgang 1", "url": f"{BASE}/mod/resource/view.php?id=102",
          "contents": [_file("slides1.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", ctx=102)]},
         {"modname": "resource", "name": "Data", "url": f"{BASE}/mod/resource/view.php?id=103",
          "contents": [_file("data.xlsx", "application/vnd.ms-excel", ctx=103)]},
         {"modname": "label", "description": "<p>Supplerende litteratur</p>"},
         {"modname": "folder", "name": "Ekstra", "url": f"{BASE}/mod/folder/view.php?id=104",
          "contents": [_file("Riffe_2019.pdf", ctx=104)]},
         {"modname": "url", "name": "Bryman (2016) Social Research Methods",
          "contents": [{"type": "url", "fileurl": "https://soeg.kb.dk/permalink/abc"}]},
         {"modname": "resource", "name": "Fremmed fil", "url": f"{BASE}/mod/resource/view.php?id=105",
          "contents": [{**_file("x.pdf"), "fileurl": "https://evil.example/webservice/pluginfile.php/1/x.pdf"}]},
         {"modname": "subsection", "name": "Øvelse", "customdata": '{"sectionid":"12"}'},
         {"modname": "assign", "name": "Aflevering 1"},
     ]},
    {"id": 12, "section": 2, "name": "Øvelse", "summary": "<p>Kod tre artikler.</p>", "visible": 1,
     "component": "mod_subsection", "modules": [
         {"modname": "resource", "name": "Kodebog", "url": f"{BASE}/mod/resource/view.php?id=106",
          "contents": [_file("kodebog.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ctx=106)]},
     ]},
    {"id": 13, "section": 3, "name": "Skjult kursusgang", "summary": "<p>Senere.</p>", "visible": 0, "modules": []},
]


def test_a_kursusgang_per_section_with_its_files():
    sessions = mw.sessions_from_contents(SECTIONS, BASE)
    names = [s["name"] for s in sessions]
    # The empty general section and the subsection do not stand on their own.
    assert names == ["22/9: Indholdsanalyse", "Skjult kursusgang"]
    s = sessions[0]
    assert s["teachers"] == ["Frederik"] and s["moodle_section_id"] == 11
    assert "Vi ser på kodning." in s["description"] and "Kod tre artikler." in s["description"]
    assert "Aflevering 1" in s["description"]
    items = {i["label"]: i for i in s["items"]}
    # The file named like the reading list's reference takes its role, and
    # is shown as that reference: one line, not a filename and a reference.
    krip = items["Krippendorff, K. (2018). Content Analysis, kap. 5."]
    assert krip["role"] == "pensum" and krip["covers"] and krip["download"]["filename"] == "Krippendorff_2018.pdf"
    assert "Krippendorff 2018 kap 5" not in items
    assert items["Slides kursusgang 1"]["role"] == "slides" and items["Slides kursusgang 1"]["download"]
    # A file under the "Supplerende" heading, with no reference naming it.
    assert items["Ekstra: Riffe_2019.pdf"]["role"] == "supplerende"
    assert items["Ekstra: Riffe_2019.pdf"]["url"].startswith(f"{BASE}/pluginfile.php/")
    # The PDF linked in the section's own text is fetched too.
    neu = items["Neuendorf (2017). The Content Analysis Guidebook"]
    assert neu["download"]["url"].startswith(f"{BASE}/webservice/pluginfile.php/9/")
    # A subsection's file belongs to the section that holds it.
    assert items["Kodebog"]["download"]["filename"] == "kodebog.docx" and items["Kodebog"]["role"] == "andet"
    # A library link is listed but not fetched.
    bryman = items["Bryman (2016) Social Research Methods"]
    assert bryman["kind"] == "library_link" and not bryman.get("download")
    assert "Fremmed fil" not in items
    assert {"label": "Data", "why": "XLSX"} in s["skipped"]
    assert sessions[1]["hidden"] is True
    files = mw.files_to_fetch(sessions)
    assert len(files) == 5
    assert all(f["url"].startswith(BASE) for f in files)


# ---- fetching a file --------------------------------------------------------

def test_download_adds_the_key_and_writes_the_file(tmp_path: Path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.content.decode()))
        return httpx.Response(200, content=b"%PDF-1.4 hello", headers={"content-type": "application/pdf"})

    target = tmp_path / "a.pdf"
    mw.download_file(BASE, TOKEN, f"{BASE}/pluginfile.php/9/x/a.pdf?forcedownload=1", target, httpx.MockTransport(handler))
    assert target.read_bytes() == b"%PDF-1.4 hello"
    assert seen == [("POST", f"{BASE}/webservice/pluginfile.php/9/x/a.pdf?forcedownload=1", f"token={TOKEN}")]


def test_download_only_from_the_teachers_moodle(tmp_path: Path):
    with pytest.raises(mw.MoodleError):
        mw.download_file(BASE, TOKEN, "https://evil.example/pluginfile.php/1/a.pdf", tmp_path / "a.pdf")
    with pytest.raises(mw.MoodleError):
        mw.download_file(BASE, TOKEN, f"{BASE}/login/index.php", tmp_path / "a.pdf")


def test_download_with_an_expired_key(tmp_path: Path):
    def handler(request):
        return httpx.Response(200, json={"error": "Invalid token", "errorcode": "invalidtoken"})

    with pytest.raises(mw.MoodleError) as exc:
        mw.download_file(BASE, TOKEN, f"{BASE}/pluginfile.php/1/a.pdf", tmp_path / "a.pdf", httpx.MockTransport(handler))
    assert exc.value.relogin
    assert not (tmp_path / "a.pdf").exists()


def test_download_stops_at_the_size_limit(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(mw, "MAX_FILE_BYTES", 10)

    def handler(request):
        return httpx.Response(200, content=b"x" * 100, headers={"content-type": "application/pdf"})

    with pytest.raises(mw.MoodleError):
        mw.download_file(BASE, TOKEN, f"{BASE}/pluginfile.php/1/a.pdf", tmp_path / "a.pdf", httpx.MockTransport(handler))
    assert not list(tmp_path.iterdir())


def test_web_service_call_flattens_lists():
    sent = {}

    def handler(request):
        sent.update(dict(httpx.QueryParams(request.content.decode())))
        return httpx.Response(200, json=[])

    mw.call(BASE, TOKEN, "core_x", transport=httpx.MockTransport(handler), ids=[3, 4], options={"a": True})
    assert sent["ids[0]"] == "3" and sent["ids[1]"] == "4" and sent["options[a]"] == "1"
    assert sent["wsfunction"] == "core_x" and sent["wstoken"] == TOKEN


# ---- the endpoints ----------------------------------------------------------

def _course() -> dict:
    return {
        "id": 3, "owner_username": "frede", "title": "Kursus", "description": "d",
        "is_active": True, "workspace_type": "teaching", "created_at": "2026-07-01T00:00:00+00:00",
    }


@pytest.fixture
def moodle_on(monkeypatch):
    monkeypatch.setenv("MOODLE_LOGIN", "1")
    monkeypatch.setenv("MOODLE_URL", BASE)
    yield
    mw.forget("frede")


def test_off_unless_the_server_turns_it_on(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setenv("MOODLE_LOGIN", "")
    assert client.get("/moodle/status", headers=auth_headers).json() == {"enabled": False}
    assert client.post("/moodle/login/start", headers=auth_headers).status_code == 404
    assert client.get("/moodle/courses", headers=auth_headers).status_code == 404


def test_login_flow(client: TestClient, auth_headers, moodle_on, monkeypatch):
    start = client.post("/moodle/login/start", headers=auth_headers).json()
    assert start["launch_url"].startswith(f"{BASE}/admin/tool/mobile/launch.php")
    monkeypatch.setattr(main.moodle_ws, "site_info", lambda base, token: {"userid": 7, "fullname": "Frede H", "sitename": "RUC Moodle"})
    resp = client.post("/moodle/login", json={"link": _launch_link(start["passport"]), "passport": start["passport"]}, headers=auth_headers)
    assert resp.status_code == 200 and resp.json()["fullname"] == "Frede H"
    assert TOKEN not in resp.text
    status = client.get("/moodle/status", headers=auth_headers).json()
    assert status["connected"] and TOKEN not in str(status)
    client.post("/moodle/logout", headers=auth_headers)
    assert client.get("/moodle/courses", headers=auth_headers).status_code == 409


def test_expired_key_asks_for_login_again(client: TestClient, auth_headers, moodle_on, monkeypatch):
    mw.remember("frede", TOKEN, {"userid": 7})

    def expired(base, token, userid):
        raise mw.MoodleError("udløbet", 401, relogin=True)

    monkeypatch.setattr(main.moodle_ws, "my_courses", expired)
    resp = client.get("/moodle/courses", headers=auth_headers)
    assert resp.status_code == 409
    assert mw.session_for("frede") is None


def test_preview_creates_nothing_and_hides_download_addresses(client: TestClient, auth_headers, moodle_on, monkeypatch):
    mw.remember("frede", TOKEN, {"userid": 7})
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main.moodle_ws, "course_contents", lambda base, token, cid: SECTIONS)
    monkeypatch.setattr(main, "create_block", lambda *a, **k: (_ for _ in ()).throw(AssertionError("created")))
    resp = client.post("/moodle/course/preview", json={"course": f"{BASE}/course/view.php?id=55"}, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["moodle_course_id"] == 55
    assert "webservice" not in resp.text and TOKEN not in resp.text
    assert sum(1 for s in data["sessions"] for i in s["items"] if i["fetch"]) == 5


def test_import_makes_kursusgange_and_queues_the_files(client: TestClient, auth_headers, moodle_on, monkeypatch, tmp_path):
    mw.remember("frede", TOKEN, {"userid": 7})
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main.moodle_ws, "course_contents", lambda base, token, cid: SECTIONS)
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: [])
    monkeypatch.setattr(main, "create_block", lambda conn, course_id, name, goal, description=None: {"id": 40, "name": name})
    plans = {}
    monkeypatch.setattr(main, "save_block_plan", lambda conn, block_id, teachers, items: plans.__setitem__(block_id, items))
    monkeypatch.setattr(main.moodle_import, "match_plan", lambda conn, course_id: 0)
    # The Krippendorff file was fetched by an earlier import.
    krip_url = f"{BASE}/mod/resource/view.php?id=101"
    monkeypatch.setattr(main, "list_course_plan", lambda conn, course_id: {
        40: {"teachers": [], "items": [{"url": krip_url, "document_id": 9}]}
    })
    jobs = iter(range(100, 200))
    monkeypatch.setattr(main, "create_ingest_job", lambda conn, course_id, path, scan_mode="auto": next(jobs))
    started = []
    monkeypatch.setattr(main, "_run_moodle_fetch", lambda *args: started.append(args))
    monkeypatch.setattr(main, "Thread", lambda target, args, daemon: type("T", (), {"start": lambda self: target(*args)})())
    resp = client.post("/moodle/course/import", json={"course": "55", "section_ids": [11], "fetch_files": True}, headers=auth_headers)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["created"] == 1 and data["already"] == 1
    assert sorted(q["label"] for q in data["queued"]) == sorted([
        "Slides kursusgang 1", "Neuendorf (2017). The Content Analysis Guidebook", "Ekstra: Riffe_2019.pdf", "Kodebog",
    ])
    # Each queued file says where it goes, so the page can show it there.
    assert all(q["block_id"] == 40 and q["item_url"] and q["name"] for q in data["queued"])
    neu = next(q for q in data["queued"] if q["label"].startswith("Neuendorf"))
    assert neu["name"] == "Neuendorf (2017): The Content Analysis Guidebook"
    assert "webservice" not in str(plans[40]) and "'download'" not in str(plans[40])
    [(settings, username, course_id, base, token, tasks, room)] = started
    assert username == "frede" and course_id == 3 and token == TOKEN and base == BASE and room > 0
    assert all(t["block_id"] == 40 and t["url"].startswith(BASE) for t in tasks)


def test_import_without_files_fetches_nothing(client: TestClient, auth_headers, moodle_on, monkeypatch):
    mw.remember("frede", TOKEN, {"userid": 7})
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main.moodle_ws, "course_contents", lambda base, token, cid: SECTIONS)
    monkeypatch.setattr(main, "list_blocks_for_course", lambda conn, course_id: [])
    monkeypatch.setattr(main, "create_block", lambda conn, course_id, name, goal, description=None: {"id": 41, "name": name})
    monkeypatch.setattr(main, "save_block_plan", lambda *a: None)
    monkeypatch.setattr(main.moodle_import, "match_plan", lambda conn, course_id: 0)
    monkeypatch.setattr(main, "list_course_plan", lambda conn, course_id: {})
    monkeypatch.setattr(main, "create_ingest_job", lambda *a, **k: (_ for _ in ()).throw(AssertionError("job")))
    resp = client.post("/moodle/course/import", json={"course": "55", "fetch_files": False}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["created"] == 2 and resp.json()["queued"] == []


def _worker(monkeypatch, calls):
    monkeypatch.setattr(main, "get_connection", lambda s: __import__("tests.conftest", fromlist=["DummyConn"]).DummyConn())
    monkeypatch.setattr(main, "set_document_sha", lambda conn, did, sha: calls.append(("sha", did)))
    monkeypatch.setattr(main, "update_ingest_job", lambda conn, job_id, **kw: calls.append(("job", kw.get("status"), kw.get("document_id"))))
    monkeypatch.setattr(main.moodle_ws, "download_file", lambda base, token, url, path: path.write_bytes(b"%PDF new"))
    monkeypatch.setattr(main, "detect_scan_mode", lambda path: ("digital", "high"))
    monkeypatch.setattr(main, "ingest_document", lambda **kw: (77, None))
    monkeypatch.setattr(main, "update_document_display_name", lambda conn, cid, did, name: calls.append(("name", name)))
    monkeypatch.setattr(main, "add_block_document", lambda conn, bid, cid, did: calls.append(("block", bid, did)))
    monkeypatch.setattr(main, "set_plan_item_document_by_url", lambda conn, bid, url, did: calls.append(("item", url, did)))
    monkeypatch.setattr(main.moodle_import, "match_plan", lambda conn, cid, document_id=None: 0)


def test_fetch_worker_reads_in_and_links_the_item(monkeypatch, tmp_path):
    calls = []
    _worker(monkeypatch, calls)
    task = {"job_id": 5, "path": str(tmp_path / "a.pdf"), "url": f"{BASE}/pluginfile.php/1/a.pdf",
            "block_id": 40, "item_url": "U", "label": "Krippendorff, K. (2018). Content Analysis.",
            "name": "Krippendorff (2018): Content Analysis"}
    state = {"here": {}, "elsewhere": {}, "room": 5}
    main._moodle_fetch_one(None, 3, BASE, TOKEN, task, state)
    assert state["room"] == 4 and ("sha", 77) in calls
    assert ("name", "Krippendorff (2018): Content Analysis") in calls and ("block", 40, 77) in calls and ("item", "U", 77) in calls
    assert calls[-1] == ("job", "done", 77)
    # The same file again is not read in a second time.
    calls.clear()
    monkeypatch.setattr(main, "ingest_document", lambda **kw: (_ for _ in ()).throw(AssertionError("again")))
    main._moodle_fetch_one(None, 3, BASE, TOKEN, {**task, "job_id": 6, "path": str(tmp_path / "b.pdf")}, state)
    assert ("item", "U", 77) in calls and calls[-1] == ("job", "done", 77)
    assert not (tmp_path / "b.pdf").exists()
    assert state["room"] == 4


def test_a_file_in_another_course_is_copied_not_read_again(monkeypatch, tmp_path):
    calls = []
    _worker(monkeypatch, calls)
    monkeypatch.setattr(main, "ingest_document", lambda **kw: (_ for _ in ()).throw(AssertionError("read again")))
    old = tmp_path / "old.pdf"
    old.write_bytes(b"%PDF same")
    sha = hashlib.sha256(b"%PDF same").hexdigest()
    monkeypatch.setattr(main.moodle_ws, "download_file", lambda base, token, url, path: path.write_bytes(b"%PDF same"))
    monkeypatch.setattr(main.lib, "copy_file_for_course", lambda src, cid, root: tmp_path / "copy.pdf")
    monkeypatch.setattr(main, "copy_document_to_course", lambda conn, did, cid, path: calls.append(("copy", did, cid)) or 88)
    state = {"here": {}, "elsewhere": {sha: {"id": 12, "course_id": 9, "path": str(old)}}, "room": 0}
    task = {"job_id": 7, "path": str(tmp_path / "new.pdf"), "url": f"{BASE}/pluginfile.php/1/a.pdf",
            "block_id": 40, "item_url": "U", "label": "Samme tekst"}
    main._moodle_fetch_one(type("S", (), {"upload_root": tmp_path})(), 3, BASE, TOKEN, task, state)
    # Copied even with a full library: a text already there takes no place.
    assert ("copy", 12, 3) in calls and ("item", "U", 88) in calls and calls[-1] == ("job", "done", 88)
    assert state["here"][sha] == 88 and not (tmp_path / "new.pdf").exists()


def test_a_new_text_when_the_library_is_full(monkeypatch, tmp_path):
    calls = []
    _worker(monkeypatch, calls)
    monkeypatch.setattr(main.moodle_ws, "download_file", lambda base, token, url, path: path.write_bytes(b"%PDF new"))
    monkeypatch.setattr(main, "ingest_document", lambda **kw: (_ for _ in ()).throw(AssertionError("read")))
    errors = []
    monkeypatch.setattr(main, "update_ingest_job", lambda conn, job_id, **kw: errors.append(kw.get("error")))
    task = {"job_id": 8, "path": str(tmp_path / "n.pdf"), "url": f"{BASE}/pluginfile.php/1/n.pdf",
            "block_id": 40, "item_url": "U", "label": "Ny"}
    main._moodle_fetch_one(None, 3, BASE, TOKEN, task, {"here": {}, "elsewhere": {}, "room": 0})
    assert "fuldt" in (errors[-1] or "") and not (tmp_path / "n.pdf").exists()


def test_jobs_cut_off_by_a_restart_are_marked_failed(monkeypatch):
    """A Moodle import stopped halfway left its files "i kø" for ever."""
    marked = []
    monkeypatch.setattr(main, "load_settings", lambda: None)
    monkeypatch.setattr(main, "ensure_data_dirs", lambda s: None)
    monkeypatch.setattr(main, "ensure_schema", lambda s: None)
    monkeypatch.setattr(main, "get_connection", lambda s: __import__("tests.conftest", fromlist=["DummyConn"]).DummyConn())
    monkeypatch.setattr(main, "fail_interrupted_ingest_jobs", lambda conn: marked.append(1) or 3)
    main.startup()
    assert marked == [1]
    # A database that cannot be reached must not stop RUCAI from starting.
    monkeypatch.setattr(main, "fail_interrupted_ingest_jobs", lambda conn: (_ for _ in ()).throw(RuntimeError("db")))
    main.startup()


def test_an_article_online_first_is_the_reference_printed_a_year_later():
    from app import moodle_import as mi
    ref = "Cotter, K. (2019). Playing the visibility game: How digital influencers and algorithms negotiate influence on Instagram."
    file = "cotter-2018-playing-the-visibility-game-how-digital-influencers-and-algorithms-negotiate-influence-on-instagram"
    assert mi._terms_match(mi.name_terms(file), mi.name_terms(ref))
    assert mi.match_score({"label": ref}, f"20261130-192538-{file}.pdf")
    # The same author's other book from another year is another text.
    assert not mi._terms_match(mi.name_terms("Cotter 2024 Instagram influencers"), mi.name_terms(ref))
    assert not mi.match_score({"label": "Eskjær, M. (2015). Medieanalyse."}, "Eskjaer_2019_metode.pdf")


def test_a_reference_gives_the_text_a_short_name():
    from app import moodle_import as mi
    assert mi.short_reference(
        "Hagar, N., & Diakopoulos, N. (2025). Algorithmic indifference: The dearth of news recommendations on TikTok."
    ) == "Hagar & Diakopoulos (2025): Algorithmic indifference"
    assert mi.short_reference("Cotter, K. (2019). Playing the visibility game: How …") == "Cotter (2019): Playing the visibility game"
    assert mi.short_reference("Jann, B., Hinz, T. og Larsen, K. (2016). Kap 9 Om surveys. I: Metode.") == "Jann et al. (2016): Kap 9 Om surveys"
    # Filenames and slides keep their own names.
    for label in ("Slides Intro", "Ibrahim et al. 2026", "Bucher-2017 1369118x.2016.1154086", "Johansen 2025 Kap 14 Klimaforandringer"):
        assert mi.short_reference(label) is None
