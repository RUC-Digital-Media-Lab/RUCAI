"""rucai.dk/interviewtest: its own login, transcripts cited by time, quotes
checked word for word, and interviews only ever sent to the local model."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.interviewtest as it
import app.main as main
from app.auth import hash_password


@pytest.fixture
def itest(client: TestClient, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("INTERVIEWTEST_USERNAME", "interviewtest")
    monkeypatch.setenv("INTERVIEWTEST_PASSWORD_HASH", hash_password("rigtig-kode"))
    monkeypatch.setattr(it, "load_settings", main.load_settings)
    # The test client's stand-in database, never a real one.
    monkeypatch.setattr(it, "get_connection", main.get_connection)
    monkeypatch.setattr(it, "_course_id", lambda user: 7)
    monkeypatch.setattr(it, "_documents", lambda course_id: [
        {"id": 1, "kind": "material", "filename": it.THEORY_FILE, "display_name": "Gabrielsen m.fl. (2011)", "chunk_count": 30, "path": "/t/g.pdf"},
        {"id": 2, "kind": "empiri", "display_name": "Interview: samraad.mp3", "chunk_count": 12, "path": "/t/s.json"},
        {"id": 3, "kind": "material", "filename": "x.pdf", "display_name": "Kvale (2015)", "chunk_count": 20, "path": "/t/k.pdf"},
    ])
    monkeypatch.setattr(it, "_load_meta", lambda: {"recordings": {}, "course_id": 7, "texts": {"3": {"usage": "Brug Kvales spørgetyper."}}})
    it._sessions.clear()
    return client


def _login(client):
    return client.post("/interviewtest/api/login", json={"username": "interviewtest", "password": "rigtig-kode"})


TRANSCRIPT = {
    "duration_seconds": 95.0,
    "speakers": {"Taler 1": "Spørger", "Taler 2": "Ministeren"},
    "answerer": "Taler 2",
    "turns": [
        {"start": 1.0, "end": 9.5, "speaker": "Taler 1", "text": "Hvorfor har ministeren ikke grebet ind?"},
        {"start": 10.0, "end": 40.0, "speaker": "Taler 2", "text": "Det er et vigtigt spørgsmål. Vi har sat en arbejdsgruppe i gang, og den kommer med sine anbefalinger til foråret."},
        {"start": 75.0, "end": 94.0, "speaker": "Taler 1", "text": "Men hvad gør De nu?"},
    ],
}


def test_everything_needs_the_tests_own_login(itest):
    assert itest.get("/interviewtest/api/state").status_code == 401
    assert itest.post("/interviewtest/api/chat", json={"message": "Hej"}).status_code == 401


def test_a_teacher_login_does_not_open_the_test(itest, auth_headers):
    assert itest.get("/interviewtest/api/state", headers=auth_headers).status_code == 401


def test_wrong_password_is_refused_without_saying_which_half(itest):
    wrong = itest.post("/interviewtest/api/login", json={"username": "interviewtest", "password": "forkert"})
    other = itest.post("/interviewtest/api/login", json={"username": "andre", "password": "rigtig-kode"})
    assert wrong.status_code == other.status_code == 401
    assert wrong.json() == other.json()


def test_without_the_shared_password_only_rucai_users_get_in(itest, monkeypatch):
    monkeypatch.delenv("INTERVIEWTEST_PASSWORD_HASH")
    assert _login(itest).status_code == 401
    assert itest.post("/interviewtest/api/login", json={"username": "frede", "password": "secret"}).status_code == 200


def test_the_right_login_opens_the_page(itest, monkeypatch):
    assert _login(itest).status_code == 200
    state = itest.get("/interviewtest/api/state").json()
    assert [t["name"] for t in state["texts"]] == ["Gabrielsen m.fl. (2011)", "Kvale (2015)"], "example first, no transcripts"
    assert state["texts"][0]["example"] and state["texts"][0]["usage"] == it.EXAMPLE_USAGE
    assert state["texts"][1]["usage"] == "Brug Kvales spørgetyper."


def test_passages_keep_whole_turns_with_timestamps_and_names():
    passages = it._passages(TRANSCRIPT, limit=200)
    assert passages[0]["text"].startswith("[00:01] Spørger: Hvorfor")
    assert "[00:10] Ministeren: Det er et vigtigt spørgsmål." in passages[0]["text"] + passages[1]["text"]
    assert all(p["start"] < p["end"] for p in passages)
    # No turn is cut in two.
    joined = "\n".join(p["text"] for p in passages)
    assert joined.count("Ministeren:") == 1


def test_quotes_not_in_the_transcript_are_flagged():
    text, _ = it._transcript_text(TRANSCRIPT)
    answer = "Ministeren siger »Vi har sat en arbejdsgruppe i gang« [00:10] men også »Vi gør alt, hvad vi kan«."
    assert it.check_quotes(answer, text) == ["Vi gør alt, hvad vi kan"]


def test_the_analysis_follows_each_texts_own_description(itest, monkeypatch, tmp_path):
    _login(itest)
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id})
    monkeypatch.setattr(it, "_transcript", lambda rec_id: TRANSCRIPT)
    monkeypatch.setattr(it, "spread_document_chunks", lambda s, cid, ids, total: [{"page_start": 3, "content": f"Uddrag af {ids[0]}"}])
    seen = {}
    monkeypatch.setattr(it, "chat_with_config", lambda messages, s, config: seen.update(messages=messages, config=config) or "## Spørgsmål\n»Vi har sat en arbejdsgruppe i gang« [00:10]")
    resp = itest.post("/interviewtest/api/analyse", json={"recording_id": "abc", "text_ids": [3, 1], "task": "Kun de første minutter."})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["unverified_quotes"] == []
    assert seen["config"].provider == "ollama", "interviews never leave the server"
    system, user = seen["messages"][0]["content"], seen["messages"][1]["content"]
    assert "Ministeren" in system and "Kun de første minutter." in system
    assert "[T1] Kvale (2015)\nSådan skal teksten bruges: Brug Kvales spørgetyper." in user
    assert "[T2] Gabrielsen m.fl. (2011)" in user and "tidsforskydning" in user
    assert "[00:10] Ministeren:" in user


def test_the_analysis_needs_a_text(itest, monkeypatch):
    _login(itest)
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id})
    monkeypatch.setattr(it, "_transcript", lambda rec_id: TRANSCRIPT)
    assert itest.post("/interviewtest/api/analyse", json={"recording_id": "abc", "text_ids": [2]}).status_code == 422


def _chat_stubs(monkeypatch, transcript=TRANSCRIPT):
    calls, seen = [], {}
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "filename": "samraad.mp3", "document_id": 2, "indexed_at": "2026"})
    monkeypatch.setattr(it, "_transcript", lambda rec_id: transcript)

    def fake_search(q, s, k, course_id, document_ids=None):
        calls.append(document_ids)
        if document_ids == [2]:
            return [{"document_id": 2, "filename": "Interview: samraad.mp3", "page_start": 10, "page_end": 40, "content": "[00:10] Ministeren: ..."}]
        return [{"document_id": 1, "filename": "Gabrielsen m.fl. (2011)", "page_start": 5, "content": "Aktørforskydning ..."}]

    monkeypatch.setattr(it, "search_chunks", fake_search)
    monkeypatch.setattr(it, "chat_with_config", lambda m, s, c: seen.update(m=m, c=c) or "Svar [1] »Hvorfor har ministeren ikke grebet ind?« og »Aktørforskydning«")
    monkeypatch.setattr(it, "recent_turns", lambda h: [])
    return calls, seen


def test_chat_reads_a_short_transcript_whole_beside_the_texts(itest, monkeypatch):
    """Asked about the minister and krisecentrene, the chat had only the
    theory to go on: the transcript's index had gone with a speaker rerun."""
    _login(itest)
    calls, seen = _chat_stubs(monkeypatch)
    resp = itest.post("/interviewtest/api/chat", json={"message": "Hvad svarer ministeren?", "scope": "both", "recording_id": "abc"})
    assert resp.status_code == 200, resp.text
    assert calls == [[1, 3]], "only the texts are searched; the transcript is read whole"
    sources = resp.json()["sources"]
    assert sources[0] == {"ref": 1, "kind": "empiri", "name": "Transskription: samraad.mp3", "where": "00:00–01:35"}
    assert sources[1]["where"] == "s. 5"
    prompt = seen["m"][-1]["content"]
    assert "[00:01] Spørger: Hvorfor har ministeren ikke grebet ind?" in prompt and "[00:75]" not in prompt
    assert seen["c"].provider == "ollama"
    assert "Kvale (2015): Brug Kvales spørgetyper." in seen["m"][0]["content"]
    assert resp.json()["unverified_quotes"] == [], "quotes from the transcript and the texts both count"


def test_chat_with_only_the_transcript_or_only_the_texts(itest, monkeypatch):
    _login(itest)
    calls, seen = _chat_stubs(monkeypatch)
    only = itest.post("/interviewtest/api/chat", json={"message": "Hvad svarer hun?", "scope": "transcript", "recording_id": "abc"}).json()
    assert calls == [] and [s["kind"] for s in only["sources"]] == ["empiri"]
    texts = itest.post("/interviewtest/api/chat", json={"message": "Hvad er aktørforskydning?", "scope": "texts"}).json()
    assert calls == [[1, 3]] and {s["kind"] for s in texts["sources"]} == {"tekst"}
    assert itest.post("/interviewtest/api/chat", json={"message": "Hej", "scope": "transcript"}).status_code == 422


def test_a_long_transcript_is_searched_and_indexed_again_after_edits(itest, monkeypatch):
    _login(itest)
    long = {**TRANSCRIPT, "edited_at": "2027", "turns": [
        {"start": float(i * 10), "end": float(i * 10 + 9), "speaker": "Taler 2", "text": "Det er et vigtigt spørgsmål. " * 12} for i in range(80)]}
    calls, seen = _chat_stubs(monkeypatch, long)
    indexed = []
    monkeypatch.setattr(it, "_index", lambda rec_id, user: indexed.append(rec_id))
    resp = itest.post("/interviewtest/api/chat", json={"message": "Hvad svarer hun?", "scope": "transcript", "recording_id": "abc"})
    assert resp.status_code == 200
    assert indexed == ["abc"], "edited since it was indexed"
    assert calls == [[2]] and resp.json()["sources"][0]["where"] == "00:10–00:40"


def test_a_file_without_sound_is_refused_with_the_formats_named(itest, monkeypatch, tmp_path):
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "audio").mkdir()
    monkeypatch.setattr(it, "audio_duration", lambda path: None)
    resp = itest.post("/interviewtest/api/recordings", files={"file": ("noter.pdf", b"%PDF", "application/pdf")})
    assert resp.status_code == 400
    assert "noter.pdf" in resp.json()["detail"] and "mp2" in resp.json()["detail"]
    assert not list((tmp_path / "audio").iterdir()), "a refused file is not kept"


def test_an_mp2_is_taken_because_its_sound_can_be_read(itest, monkeypatch, tmp_path):
    """The file decides, not its name: an mp2 from Folketinget was refused
    when only eight endings were allowed."""
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "audio").mkdir()
    monkeypatch.setattr(it, "audio_duration", lambda path: 1800.0)
    saved = {}
    monkeypatch.setattr(it, "_load_meta", lambda: saved.get("meta", {"recordings": {}, "course_id": 7}))
    monkeypatch.setattr(it, "_save_meta", lambda meta: saved.update(meta=meta))
    started = []
    monkeypatch.setattr(it.threading, "Thread", lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    resp = itest.post("/interviewtest/api/recordings", files={"file": ("samraad.mp2", b"\xff\xfd" * 100, "audio/mpeg")}, data={"speakers": "0"})
    assert resp.status_code == 200, resp.text
    rec = next(iter(saved["meta"]["recordings"].values()))
    assert rec["audio"].endswith(".mp2") and rec["duration"] == 1800.0
    assert started, "transcription starts"


def test_the_speakers_can_be_told_apart_again_without_transcribing(itest, monkeypatch, tmp_path):
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "audio": "a.mp3", "status": "done", "document_id": 44})
    monkeypatch.setattr(it, "_transcript", lambda rec_id: TRANSCRIPT)
    deleted = []
    monkeypatch.setattr(it, "delete_document", lambda conn, doc_id: deleted.append(doc_id))
    updates = {}
    monkeypatch.setattr(it, "_update_recording", lambda rec_id, **kw: updates.update(kw))
    started = []
    monkeypatch.setattr(it.threading, "Thread", lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    resp = itest.post("/interviewtest/api/recordings/abc/speakers", json={"speakers": 5})
    assert resp.status_code == 200
    assert started[0][2:] == (5, True), "five speakers, speakers only"
    assert deleted == [44] and updates["document_id"] is None, "the index with the old names goes"


def test_a_rerun_waits_for_the_one_before(itest, monkeypatch):
    _login(itest)
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "audio": "a.mp3", "status": "running"})
    assert itest.post("/interviewtest/api/recordings/abc/speakers", json={"speakers": 3}).status_code == 409


def test_a_format_the_browser_plays_is_served_as_it_is(itest, monkeypatch, tmp_path):
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "abc.m4a").write_bytes(b"fake")
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "audio": "abc.m4a", "status": "done"})
    monkeypatch.setattr(it.subprocess, "run", lambda *a, **k: pytest.fail("no conversion for an m4a"))
    resp = itest.get("/interviewtest/api/recordings/abc/audio")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mp4"
    assert resp.headers.get("accept-ranges") == "bytes", "seeking to a timestamp needs ranges"


def test_an_mp2_becomes_one_mp3_in_its_place(itest, monkeypatch, tmp_path):
    """An mp2 transcribed fine but would not play in Chrome or Safari; the
    mp3 replaces it rather than doubling the files."""
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    audio = tmp_path / "audio"
    audio.mkdir()
    (audio / "abc.mp2").write_bytes(b"\xff\xfd")
    (audio / "abc.play.mp3").write_bytes(b"old copy")
    rec = {"id": "abc", "audio": "abc.mp2", "status": "done"}
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: dict(rec))
    monkeypatch.setattr(it, "_update_recording", lambda rec_id, **kw: rec.update(kw))
    monkeypatch.setattr(it.subprocess, "run", lambda cmd, **k: Path(cmd[-1]).write_bytes(b"ID3fake"))
    resp = itest.get("/interviewtest/api/recordings/abc/audio")
    assert resp.status_code == 200 and resp.content == b"ID3fake"
    assert resp.headers["content-type"] == "audio/mpeg"
    assert rec["audio"] == "abc.mp3"
    assert sorted(p.name for p in audio.iterdir()) == ["abc.mp3"]


def test_the_file_is_not_swapped_while_it_is_being_transcribed(itest, monkeypatch, tmp_path):
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "abc.mp2").write_bytes(b"\xff\xfd")
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "audio": "abc.mp2", "status": "running"})
    monkeypatch.setattr(it.subprocess, "run", lambda *a, **k: pytest.fail("converted mid-transcription"))
    assert itest.get("/interviewtest/api/recordings/abc/audio").status_code == 200


def test_the_examples_cannot_be_deleted(itest, monkeypatch):
    _login(itest)
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "audio": "a.mp3", "status": "done", "example": True})
    assert itest.delete("/interviewtest/api/recordings/abc").status_code == 403
    assert itest.delete("/interviewtest/api/texts/1").status_code == 403


def test_only_pdf_and_docx_texts_are_taken(itest):
    _login(itest)
    resp = itest.post("/interviewtest/api/texts", files={"file": ("noter.txt", b"hej", "text/plain")})
    assert resp.status_code == 400 and "noter.txt" in resp.json()["detail"]


def test_a_texts_description_is_saved_and_an_emptied_example_falls_back(itest, monkeypatch):
    _login(itest)
    meta = {"recordings": {}, "course_id": 7, "texts": {"1": {"usage": "Min egen"}}}
    monkeypatch.setattr(it, "_load_meta", lambda: meta)
    monkeypatch.setattr(it, "_save_meta", lambda m: None)
    renamed = []
    monkeypatch.setattr(it, "update_document_display_name", lambda conn, cid, doc_id, name: renamed.append(name))
    assert itest.put("/interviewtest/api/texts/3", json={"name": "Kvale 2015", "usage": "Ny brug"}).status_code == 200
    assert meta["texts"]["3"] == {"usage": "Ny brug"} and renamed == ["Kvale 2015"]
    assert itest.put("/interviewtest/api/texts/1", json={"name": "Andet navn", "usage": " "}).status_code == 200
    assert "1" not in meta["texts"] and renamed == ["Kvale 2015"], "the example keeps its name and description"


def test_moving_the_last_line_of_a_speaker_drops_the_speaker(itest, monkeypatch, tmp_path):
    """»Altså« was put on a speaker of its own; moved back, the speaker goes."""
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "transcripts" / "abc.json").write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: {"id": rec_id, "status": "done", "example": True})
    turns = [dict(t) for t in TRANSCRIPT["turns"]] + [{"start": 95.0, "end": 96.0, "speaker": "Taler 2", "text": "Altså"}]
    speakers = {**TRANSCRIPT["speakers"], "Taler 3": "Taler 3"}
    resp = itest.put("/interviewtest/api/recordings/abc/transcript", json={"speakers": speakers, "turns": turns, "answerer": "Taler 3"})
    assert resp.status_code == 200
    assert set(resp.json()["speakers"]) == {"Taler 1", "Taler 2"} and resp.json()["answerer"] is None
    assert (tmp_path / "transcripts" / "abc.original.json").exists(), "the example as it was is kept"
    monkeypatch.setattr(it, "_index", lambda rec_id, user: {})
    assert itest.post("/interviewtest/api/recordings/abc/reset").status_code == 200
    saved = json.loads((tmp_path / "transcripts" / "abc.json").read_text(encoding="utf-8"))
    assert saved == TRANSCRIPT


def test_a_quote_without_the_hesitations_still_counts_as_word_for_word():
    """hviske-v5.3 writes every »øh«; a quote that leaves them out is still
    the speaker's words, while one with other words is not."""
    transcript = "[02:05] Ministeren: Og det har øh vi gjort øh ved at lave en æh meget bred aftale"
    answer = "Hun siger »Og det har vi gjort ved at lave en meget bred aftale« men også »vi har gjort alt«."
    assert it.check_quotes(answer, transcript) == ["vi har gjort alt"]
    assert it._norm("Øh, høhø og mms hm") == "høhø og mms"


# ---- every RUCAI user, each in a room of their own ---------------------------------

def _rooms(monkeypatch, tmp_path):
    """Real recordings.json and transcripts, in a folder of the test's own."""
    for sub in ("audio", "transcripts", "theory", "texts"):
        (tmp_path / sub).mkdir(exist_ok=True)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    monkeypatch.setattr(it, "_load_meta", lambda: json.loads((tmp_path / "recordings.json").read_text(encoding="utf-8")))
    monkeypatch.setattr(it, "_save_meta", lambda meta: (tmp_path / "recordings.json").write_text(json.dumps(meta), encoding="utf-8"))
    example = {"id": "example00001", "filename": "samraad.mp3", "audio": "example00001.mp3", "status": "done",
               "example": True, "document_id": 9, "created_at": "2026-10-01"}
    mine = {"id": "fredes000001", "owner": "frede", "filename": "fredes-interview.mp3", "audio": "f.mp3", "status": "done",
            "created_at": "2026-10-05"}
    shared = {"id": "shared000001", "filename": "gammelt.mp3", "audio": "g.mp3", "status": "done", "created_at": "2026-10-02"}
    meta = {"recordings": {r["id"]: r for r in (example, mine, shared)}, "course_id": 7}
    (tmp_path / "recordings.json").write_text(json.dumps(meta), encoding="utf-8")
    for rec_id in meta["recordings"]:
        (tmp_path / "transcripts" / f"{rec_id}.json").write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    return tmp_path


def test_a_rucai_user_logs_in_with_their_own_password(itest):
    resp = itest.post("/interviewtest/api/login", json={"username": "frede", "password": "secret"})
    assert resp.status_code == 200
    assert itest.get("/interviewtest/api/state").json()["user"] == "frede"
    assert itest.post("/interviewtest/api/login", json={"username": "frede", "password": "forkert"}).status_code == 401


def test_each_user_sees_only_their_own_recordings(itest, monkeypatch, tmp_path):
    _rooms(monkeypatch, tmp_path)
    itest.post("/interviewtest/api/login", json={"username": "frede", "password": "secret"})
    ids = [r["id"] for r in itest.get("/interviewtest/api/state").json()["recordings"]]
    assert ids == ["fredes000001"], "not the shared login's recordings"
    assert itest.get("/interviewtest/api/recordings/shared000001").status_code == 404
    assert itest.delete("/interviewtest/api/recordings/shared000001").status_code == 404
    assert itest.post("/interviewtest/api/analyse", json={"recording_id": "shared000001", "text_ids": [3]}).status_code == 404

    it._sessions.clear()
    _login(itest)
    ids = {r["id"] for r in itest.get("/interviewtest/api/state").json()["recordings"]}
    assert ids == {"example00001", "shared000001"}, "the shared login keeps what it had, and not frede's"


def test_every_user_gets_a_copy_of_the_example_to_edit_as_they_like(itest, monkeypatch, tmp_path):
    root = _rooms(monkeypatch, tmp_path)
    it._ensure_examples("frede")
    it._ensure_examples("frede")
    copies = [r for r in it._load_meta()["recordings"].values() if r.get("example_of") == "example00001"]
    assert len(copies) == 1, "one copy per user, however often they come"
    copy = copies[0]
    assert copy["owner"] == "frede" and copy["example"] and copy["audio"] == "example00001.mp3"
    assert copy["document_id"] is None, "indexed into frede's own course, not the example's"
    assert (root / "transcripts" / f"{copy['id']}.original.json").exists(), "so frede can reset it"

    itest.post("/interviewtest/api/login", json={"username": "frede", "password": "secret"})
    edited = {"speakers": {"Taler 1": "Journalisten", "Taler 2": "Ministeren"}, "turns": TRANSCRIPT["turns"]}
    assert itest.put(f"/interviewtest/api/recordings/{copy['id']}/transcript", json=edited).status_code == 200
    master = json.loads((root / "transcripts" / "example00001.json").read_text(encoding="utf-8"))
    assert master["speakers"]["Taler 1"] == "Spørger", "the example is unchanged for everyone else"
    assert itest.delete(f"/interviewtest/api/recordings/{copy['id']}").status_code == 403


def test_the_shared_login_gets_no_copies(itest, monkeypatch, tmp_path):
    _rooms(monkeypatch, tmp_path)
    it._ensure_examples(it.OWNER)
    assert not any(r.get("example_of") for r in it._load_meta()["recordings"].values())


def test_a_copy_of_the_example_never_replaces_its_sound(monkeypatch, tmp_path):
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    rec = {"id": "c", "audio": "example.mp2", "example_of": "example00001"}
    assert it.make_playable(rec) is rec


def test_four_texts_of_ones_own_and_no_more(itest, monkeypatch, tmp_path):
    """The test version takes up to four texts per user; the example does not
    count, a text still being read in does, and a failed one or another
    user's does not."""
    _login(itest)
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "texts").mkdir()
    own = [{"id": i, "example": False} for i in (3, 4, 5)]
    monkeypatch.setattr(it, "_texts", lambda course_id: [{"id": 1, "example": True}] + own)
    meta = {"recordings": {}, "course_id": 7, "text_uploads": {
        "f": {"status": "failed", "owner": "interviewtest"},
        "o": {"status": "running", "owner": "Anden_X"},
    }}
    monkeypatch.setattr(it, "_load_meta", lambda: meta)
    monkeypatch.setattr(it, "_save_meta", lambda m: None)
    monkeypatch.setattr(it.threading, "Thread", lambda target, args, daemon: type("T", (), {"start": lambda self: None})())
    pdf = {"file": ("kvale.pdf", b"%PDF-1.4", "application/pdf")}
    assert itest.post("/interviewtest/api/texts", files=pdf).status_code == 200, "three of one's own: room for a fourth"
    refused = itest.post("/interviewtest/api/texts", files=pdf)
    assert refused.status_code == 400 and "op til 4 tekster" in refused.json()["detail"], "the fourth is being read in"
    assert len(list((tmp_path / "texts").iterdir())) == 1, "the refused file is not kept"
    assert itest.get("/interviewtest/api/state").json()["max_texts"] == 4


def test_a_new_room_gets_the_example_text_under_a_path_of_its_own(monkeypatch, tmp_path):
    """documents.path is unique: copying the example with the original's path
    gave every new RUCAI user a 500 on their first login."""
    theory = tmp_path / "theory"
    theory.mkdir()
    (theory / it.THEORY_FILE).write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    monkeypatch.setattr(it, "load_settings", lambda: type("S", (), {"upload_root": tmp_path / "uploads"})())
    monkeypatch.setattr(it, "_all_course_ids", lambda: [35, 90])
    original = str(theory / it.THEORY_FILE)
    docs = {35: [{"id": 461, "filename": it.THEORY_FILE, "chunk_count": 27, "path": original}], 90: []}
    monkeypatch.setattr(it, "list_documents_for_course", lambda conn, cid: docs[cid])
    conn = type("C", (), {"commit": lambda self: None, "__enter__": lambda self: self, "__exit__": lambda self, *a: False})()
    monkeypatch.setattr(it, "get_connection", lambda settings: conn)
    copied = []
    monkeypatch.setattr(it, "copy_document_to_course", lambda c, doc_id, course_id, path: copied.append((doc_id, course_id, path)) or 999)
    it._theory_started.discard(90)
    it._ensure_theory(90)
    assert len(copied) == 1 and copied[0][:2] == (461, 90)
    assert copied[0][2] != original and Path(copied[0][2]).read_bytes() == b"%PDF-1.4"


def test_a_rooms_theory_text_is_a_link_not_a_second_file(monkeypatch, tmp_path):
    src = tmp_path / it.THEORY_FILE
    src.write_bytes(b"%PDF theory")
    one = it._theory_link(src, 41)
    assert one != src, "a document's path is unique"
    assert one.read_bytes() == b"%PDF theory" and one.stat().st_ino == src.stat().st_ino, "the same file on disk"
    assert it._theory_link(src, 41) == one


def test_a_fault_with_the_examples_does_not_close_the_room(monkeypatch, tmp_path):
    monkeypatch.setattr(it, "_load_meta", lambda: {"recordings": {}, "course_id": 7, "courses": {"frede": 12}})
    monkeypatch.setattr(it, "_ensure_theory", lambda course_id: (_ for _ in ()).throw(RuntimeError("duplicate key")))
    monkeypatch.setattr(it, "_ensure_examples", lambda user: (_ for _ in ()).throw(RuntimeError("no transcript")))
    assert it._course_id("frede") == 12


def test_the_usage_bar_counts_only_this_users_work_here(monkeypatch):
    import app.interviewtest as it
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    seen = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(it, "get_connection", lambda settings: Conn())
    monkeypatch.setattr(it, "summarise_usage", lambda conn, username, since=None: seen.append(username)
                        or {"local_tokens": 15000, "remote_tokens": 0, "requests": 3})
    app = FastAPI()
    app.include_router(it.router)
    app.dependency_overrides[it.require_itest] = lambda: "Mette_RK"
    body = TestClient(app).get("/interviewtest/api/usage").json()
    assert seen == ["itest:Mette_RK"], "the same key the analysis and chat are counted under"
    assert body["total_tokens"] == 15000 and body["requests"] == 3
    assert body["phone_charges"] == round(body["local_wh"] / 15.0, 4)


def _splice_stubs(monkeypatch, tmp_path, rec):
    # The server's .env says COOKIE_SECURE=on; the test client speaks plain
    # http and would not send a secure cookie back.
    monkeypatch.setenv("COOKIE_SECURE", "off")
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "audio").mkdir(exist_ok=True)
    (tmp_path / "audio" / rec["audio"]).write_bytes(b"fake")
    monkeypatch.setattr(it, "_recording", lambda rec_id, user: dict(rec))
    monkeypatch.setattr(it.splice_check, "probe_file", lambda path: {"notes": [], "seen": path.name})
    monkeypatch.setattr(it.splice_check, "analyse", lambda path: {"candidates": [{"t": 12.0, "clock": "00:12"}], "notes": []})


def test_the_search_for_cuts_is_off_unless_switched_on(itest, monkeypatch, tmp_path):
    monkeypatch.delenv("INTERVIEWTEST_SPLICES", raising=False)
    _splice_stubs(monkeypatch, tmp_path, {"id": "abc", "audio": "abc.mp3", "filename": "x.mp3", "status": "done"})
    _login(itest)
    assert itest.get("/interviewtest/api/recordings/abc/splices").status_code == 404
    assert itest.post("/interviewtest/api/recordings/abc/splices").status_code == 404
    monkeypatch.setattr(it, "_texts", lambda course_id: [])
    assert itest.get("/interviewtest/api/state").json()["splices"] is False


def test_a_search_on_a_converted_file_says_it_is_not_the_original(itest, monkeypatch, tmp_path):
    monkeypatch.setenv("INTERVIEWTEST_SPLICES", "on")
    _splice_stubs(monkeypatch, tmp_path, {"id": "abc", "audio": "abc.mp3", "filename": "interview.mov", "status": "done"})
    _login(itest)
    assert itest.get("/interviewtest/api/recordings/abc/splices").json() == {"status": "none"}
    r = itest.post("/interviewtest/api/recordings/abc/splices").json()
    assert r["status"] == "done" and r["original"] is False and r["sound"]["candidates"][0]["clock"] == "00:12"
    assert itest.get("/interviewtest/api/recordings/abc/splices").json()["file"] == {"notes": [], "seen": "abc.mp3"}


def test_after_transcription_the_cuts_are_looked_for_before_a_mov_becomes_an_mp3(monkeypatch, tmp_path):
    monkeypatch.setenv("INTERVIEWTEST_SPLICES", "on")
    monkeypatch.setattr(it, "_root", lambda: tmp_path)
    (tmp_path / "transcripts").mkdir()
    order = []

    class Proc:
        def __init__(self, cmd, **kw):
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
            self.stdout, self.stderr, self.returncode = iter([]), None, 0

        def wait(self):
            return 0

    monkeypatch.setattr(it.subprocess, "Popen", Proc)
    monkeypatch.setattr(it, "_update_recording", lambda rec_id, **kw: None)
    monkeypatch.setattr(it, "_load_meta", lambda: {"recordings": {"abc": {"id": "abc", "audio": "abc.mov"}}})
    monkeypatch.setattr(it, "run_splice_check", lambda rec_id, path, original: order.append(("splices", path.name, original)))
    monkeypatch.setattr(it, "make_playable", lambda rec: order.append(("mp3", rec["audio"])))
    it._run_transcription("abc", tmp_path / "abc.mov", 0)
    assert order == [("splices", "abc.mov", True), ("mp3", "abc.mov")]


def test_a_quote_that_marks_what_it_leaves_out_counts_when_each_part_is_there():
    """»Deres rødkalkede landejendom … stod i vejen« was flagged although both
    parts are in the source; the parts must still come in the source's order."""
    transcript = "[01:55] Ministeren: Det er en konkret vurdering i hvert enkelt tilfælde, og der er også muligheder for krisecentre"
    answer = ("Han siger »Det er en konkret vurdering … der er også muligheder« og »en konkret vurdering [...] krisecentre«, "
              "men ikke »der er også muligheder … Det er en konkret vurdering«.")
    assert it.check_quotes(answer, transcript) == ["der er også muligheder … Det er en konkret vurdering"]
