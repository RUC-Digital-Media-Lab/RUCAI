"""rucai.dk/artikeltest: articles from links or pdfs, split into the units a
framing analysis points to, pictures described by the server's own model,
links fetched without ever reaching the server's own network."""

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.artikeltest as at


@pytest.fixture
def atest(client: TestClient, monkeypatch, tmp_path: Path):
    # The server's .env says COOKIE_SECURE=on, as rucai.dk must; the test
    # client speaks plain http and would not send a secure cookie back.
    monkeypatch.setenv("COOKIE_SECURE", "off")
    monkeypatch.setattr(at, "verify_credentials", lambda u, p, s: (u, p) in {("Mette_RK", "rigtig"), ("Anden_X", "rigtig")})
    monkeypatch.setattr(at, "_root", lambda: _rooted(tmp_path))
    monkeypatch.setattr(at, "_course_id", lambda user: 7)
    monkeypatch.setattr(at, "_documents", lambda course_id: [
        {"id": 3, "kind": "material", "filename": "entman.pdf", "display_name": "Entman (1993)", "chunk_count": 20, "path": "/t/e.pdf"},
        {"id": 9, "kind": "empiri", "display_name": "Artikel: x", "chunk_count": 2, "path": "/t/x.json"},
    ])
    started = []
    monkeypatch.setattr(at.threading, "Thread", lambda target, args, daemon: type("T", (), {"start": lambda self: started.append(args)})())
    at._sessions.clear()
    client.started = started
    return client


def _rooted(tmp_path: Path) -> Path:
    for sub in ("articles", "images", "texts", "pdfs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return tmp_path


def _login(client, user="Mette_RK"):
    return client.post("/artikeltest/api/login", json={"username": user, "password": "rigtig"})


ARTICLE = {
    "title": "Ministeren afviser kritik af krisecentre",
    "source": "https://example.dk/a", "outlet": "Eksempel", "published": "2026-10-01", "byline": "A. Journalist",
    "units": [
        {"id": "O", "kind": "overskrift", "text": "Ministeren afviser kritik af krisecentre"},
        {"id": "R", "kind": "underrubrik", "text": "Ofre for menneskehandel bliver sat i fængsel, siger kritikere."},
        {"id": "¶1", "kind": "afsnit", "text": "Det er en konkret vurdering i hvert enkelt tilfælde, siger ministeren."},
        {"id": "¶2", "kind": "afsnit", "text": "Kritikerne mener, at tilliden brydes."},
        {"id": "B1", "kind": "billede", "file": "abc-1.jpg", "caption": "Ministeren på vej ind til samrådet.",
         "description": "En kvinde i mørkt jakkesæt går gennem en gang, fotograferet i halvtotal.", "text": ""},
    ],
}


def _put_article(tmp_path: Path, art_id="abc", owner="Mette_RK", status="done", data=ARTICLE):
    root = _rooted(tmp_path)
    (root / "articles" / f"{art_id}.json").write_text(json.dumps(data), encoding="utf-8")
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"courses": {}, "articles": {}, "texts": {}, "text_uploads": {}}
    meta["articles"][art_id] = {"id": art_id, "owner": owner, "title": data["title"], "status": status, "created_at": "2026", "document_id": None}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


# ---- fetching links safely -------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434/api/tags",      # the model
    "http://localhost:8011/admin",          # the app itself
    "http://10.0.0.5/", "http://192.168.1.1/", "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/", "file:///etc/passwd", "ftp://example.com/x",
])
def test_a_link_never_reaches_the_servers_own_network(url):
    with pytest.raises(at.FetchError):
        at.safe_get(url)


def test_a_redirect_into_the_servers_own_network_is_refused(monkeypatch):
    """Checked again at every hop: a public page may send the fetch inward."""
    monkeypatch.setattr(at, "_public_address", lambda host: host == "public.example")

    class Resp:
        status_code = 302
        headers = {"location": "http://127.0.0.1:11434/api/tags"}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class Client:
        def __init__(self, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def stream(self, method, url): return Resp()

    import httpx
    monkeypatch.setattr(httpx, "Client", Client)
    with pytest.raises(at.FetchError, match="127.0.0.1"):
        at.safe_get("http://public.example/artikel")


# ---- an article into units ------------------------------------------------------------------

JSONLD_PAGE = """<html><head>
<meta property="og:site_name" content="Avisen" />
<script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"NewsArticle",
 "headline":"Ministeren afviser kritik","description":"Kritikere: Ofre sættes i fængsel.",
 "articleBody":"Første afsnit om sagen.\\nAndet afsnit med et citat.\\nTredje afsnit slutter.",
 "datePublished":"2026-10-01T08:00:00+02:00","author":[{"@type":"Person","name":"Anne Avis"}],
 "image":{"url":"/billeder/minister.jpg","caption":"Ministeren i Folketinget."}}]}</script>
</head><body><article><h1>Ministeren afviser kritik</h1><p>Første afsnit om sagen.</p></article></body></html>"""


def test_a_news_page_described_for_search_engines_gives_headline_standfirst_and_paragraphs():
    parsed = at.parse_html(JSONLD_PAGE, "https://avisen.dk/sag")
    assert parsed["title"] == "Ministeren afviser kritik"
    assert parsed["lead"] == "Kritikere: Ofre sættes i fængsel."
    assert [u["text"] for u in parsed["units"]] == ["Første afsnit om sagen.", "Andet afsnit med et citat.", "Tredje afsnit slutter."]
    assert parsed["pictures"][0] == {"url": "https://avisen.dk/billeder/minister.jpg", "caption": "Ministeren i Folketinget."}
    assert parsed["outlet"] == "Avisen" and parsed["byline"] == "Anne Avis" and parsed["published"].startswith("2026-10-01")


PLAIN_PAGE = """<html><head><title>Sag | Avisen</title><meta property="og:image" content="https://cdn.avisen.dk/hero.jpg"></head>
<body><nav><p>Forside Nyheder Sport og meget andet i menuen her</p></nav><article>
<h1>Stor strid om krisecentre</h1><p class="article-lead">Partierne er uenige om, hvor ofrene skal bo.</p>
<p>Af Anne Avis</p>
<p>Det første afsnit fortæller, hvad sagen drejer sig om, og hvem der er uenige.</p>
<h2>Kritik fra oppositionen</h2>
<figure><img src="/small.jpg" srcset="/small.jpg 400w, /big.jpg 1600w" alt="alt-tekst"><figcaption>Ministeren svarer på spørgsmål.</figcaption></figure>
<p>Læs også: En anden artikel om noget helt andet end krisecentre</p>
<p>»Det er en konkret vurdering,« siger ministeren til avisen om sagen.</p>
</article><footer><p>Copyright Avisen og alle rettigheder forbeholdes os selv.</p></footer></body></html>"""


def test_a_page_without_structured_text_is_read_from_its_own_paragraphs():
    parsed = at.parse_html(PLAIN_PAGE, "https://avisen.dk/sag")
    assert parsed["title"] == "Sag | Avisen" or parsed["title"] == "Stor strid om krisecentre"
    assert parsed["lead"] == "Partierne er uenige om, hvor ofrene skal bo."
    kinds = [(u["kind"], u["text"][:20]) for u in parsed["units"]]
    assert kinds == [
        ("afsnit", "Det første afsnit fo"),
        ("mellemrubrik", "Kritik fra oppositio"),
        ("afsnit", "»Det er en konkret v"),
    ], "menu, byline, »Læs også«, the caption and the footer stay out"
    assert parsed["pictures"][0] == {"url": "https://avisen.dk/big.jpg", "caption": "Ministeren svarer på spørgsmål."}
    assert parsed["pictures"][1]["url"] == "https://cdn.avisen.dk/hero.jpg"


def test_one_block_of_structured_text_gives_way_to_the_pages_paragraphs():
    page = JSONLD_PAGE.replace(
        "Første afsnit om sagen.\\nAndet afsnit med et citat.\\nTredje afsnit slutter.",
        "Første afsnit om sagen. Andet afsnit med et citat.",
    ).replace("<p>Første afsnit om sagen.</p>", "<p>Første afsnit om sagen, skrevet ud på siden.</p><p>Andet afsnit med et citat, også på siden.</p>")
    units = at.parse_html(page, "https://avisen.dk/sag")["units"]
    assert len(units) == 2 and units[1]["text"].startswith("Andet afsnit med et citat, også")


def test_lines_from_a_pdf_become_paragraphs_and_broken_words_are_mended():
    lines = ["Regeringen vil nu se nærmere på reglerne for de", "krisecentre, som kritikerne har peget på.",
             "Det er et pro-", "blem, mener hun, og det vil hun gøre noget ved snart.", "", "Kort."]
    paras = at.join_lines(lines)
    assert paras[-1] == "Kort."
    assert any("problem, mener hun" in p for p in paras)


def test_units_get_ids_the_analysis_cites_and_keep_them_in_order_after_edits():
    units = at.number_units("Overskrift", "Underrubrik", [{"kind": "afsnit", "text": "a"}, {"kind": "mellemrubrik", "text": "b"}],
                            [{"file": "x-1.jpg", "caption": "c"}])
    assert [u["id"] for u in units] == ["O", "R", "¶1", "¶2", "B1"]
    del units[2]
    assert [u["id"] for u in at.renumber(units)] == ["O", "R", "¶1", "B1"]


def test_the_model_reads_every_part_marked_and_a_picture_by_caption_and_description():
    text = at.article_text(ARTICLE)
    assert "(Eksempel · 2026-10-01 · A. Journalist)" in text
    assert "[O] Overskrift: Ministeren afviser kritik af krisecentre" in text
    assert "[¶2] Kritikerne mener, at tilliden brydes." in text
    assert "[B1] Billede. Billedtekst: Ministeren på vej ind til samrådet. Beskrivelse (RUCAI): En kvinde" in text


def _jpeg(w, h, colour=(200, 30, 30)) -> bytes:
    img = Image.new("RGB", (w, h), (240, 240, 240))
    for x in range(w // 2):
        for y in range(0, h, 4):
            img.putpixel((x, y), colour)
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def test_logos_are_left_out_and_the_same_picture_twice_is_kept_once(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "_root", lambda: _rooted(tmp_path))
    seen = []
    assert at._save_image(_jpeg(120, 60), "a", 1, seen) is None, "a logo"
    assert at._save_image(_jpeg(800, 500), "a", 1, seen) == "a-1.jpg"
    assert at._save_image(_jpeg(400, 250), "a", 2, seen) == "", "the same picture, smaller"
    assert at._save_image(b"not a picture", "a", 2, seen) is None


# ---- the pages and their limits ----------------------------------------------------------------

def test_only_rucai_users_get_in_and_only_to_their_own_articles(atest, tmp_path):
    assert atest.get("/artikeltest/api/state").status_code == 401
    assert atest.post("/artikeltest/api/login", json={"username": "Mette_RK", "password": "forkert"}).status_code == 401
    _put_article(tmp_path, "abc", owner="Anden_X")
    assert _login(atest).status_code == 200
    assert atest.get("/artikeltest/api/state").json()["articles"] == []
    assert atest.get("/artikeltest/api/articles/abc").status_code == 404, "another user's article does not exist"
    assert atest.get("/artikeltest/api/articles/abc/images/abc-1.jpg").status_code == 404


def test_ten_articles_and_no_more(atest, tmp_path):
    _login(atest)
    for i in range(9):
        _put_article(tmp_path, f"a{i}")
    _put_article(tmp_path, "failed", status="failed")
    r = atest.post("/artikeltest/api/articles/links", json={"links": ["avisen.dk/en", "https://avisen.dk/to"]})
    assert r.status_code == 200
    assert len(r.json()["ids"]) == 1 and "op til 10 artikler" in r.json()["refused"][0], "a failed one holds no place"
    assert atest.started[0][2] == {"type": "url", "url": "https://avisen.dk/en"}


def test_only_pdfs_are_taken_as_files(atest):
    _login(atest)
    r = atest.post("/artikeltest/api/articles/pdf", files={"file": ("artikel.docx", b"PK", "application/octet-stream")})
    assert r.status_code == 400 and "ikke en pdf" in r.json()["detail"]


def test_corrections_renumber_the_parts_and_cannot_add_pictures(atest, tmp_path):
    _login(atest)
    _put_article(tmp_path)
    units = [u for u in ARTICLE["units"] if u["id"] != "¶1"]
    units.append({"kind": "billede", "file": "andet-1.jpg", "caption": "smuglet ind", "description": ""})
    units.append({"kind": "afsnit", "text": "   "})
    r = atest.put("/artikeltest/api/articles/abc", json={"title": "Ny titel", "units": units})
    assert r.status_code == 200
    assert [u["id"] for u in r.json()["units"]] == ["O", "R", "¶1", "B1"]
    saved = json.loads((tmp_path / "articles" / "abc.json").read_text(encoding="utf-8"))
    assert saved["title"] == "Ny titel" and saved["units"][2]["text"] == "Kritikerne mener, at tilliden brydes."
    assert saved["edited_at"], "the index is made again before the chat uses it"


# ---- pictures, analysis and chat: always the server's own model -----------------------------------

def test_a_picture_is_described_by_the_local_model_with_the_picture_attached(monkeypatch, tmp_path):
    pic = tmp_path / "p.jpg"
    pic.write_bytes(_jpeg(400, 300))
    seen = {}
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c, max_tokens=None: seen.update(m=m, c=c) or " En kvinde ses. ")
    monkeypatch.setattr(at, "load_settings", lambda: type("S", (), {"chat_model": "gemma4:12b"})())
    assert at.describe_picture(pic, "Ministeren i salen.") == "En kvinde ses."
    assert seen["c"].provider == "ollama"
    assert seen["m"][1]["images"] and "Ministeren i salen." in seen["m"][1]["content"]
    assert "ikke hvad det betyder" in seen["m"][0]["content"]


def test_the_analysis_cites_the_parts_and_follows_the_texts_descriptions(atest, monkeypatch, tmp_path):
    _login(atest)
    _put_article(tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    meta["texts"] = {"3": {"usage": "Find Entmans fire framingfunktioner."}}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(at, "spread_document_chunks", lambda s, cid, ids, total: [{"page_start": 52, "content": "Framing er at udvælge ..."}])
    seen = {}
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c: seen.update(m=m, c=c)
                        or "Problemdefinition i [O] og [R]: »Ofre for menneskehandel bliver sat i fængsel« og »Ministeren siger nej«.")
    r = atest.post("/artikeltest/api/analyse", json={"article_ids": ["abc"], "text_ids": [3], "task": "Kig på billederne."})
    assert r.status_code == 200, r.text
    assert r.json()["unverified_quotes"] == ["Ministeren siger nej"]
    assert seen["c"].provider == "ollama"
    system, user = seen["m"][0]["content"], seen["m"][1]["content"]
    assert "Analyseenheden er artiklen" in system and "Kig på billederne." in system
    assert "Sådan skal teksten bruges: Find Entmans fire framingfunktioner." in user
    assert "[R] Underrubrik: Ofre for menneskehandel" in user and "[B1] Billede." in user


def test_the_analysis_needs_a_text_or_a_task_and_articles_that_fit(atest, monkeypatch, tmp_path):
    _login(atest)
    _put_article(tmp_path)
    assert atest.post("/artikeltest/api/analyse", json={"article_ids": ["abc"]}).status_code == 422
    long = {**ARTICLE, "units": [{"id": f"¶{i}", "kind": "afsnit", "text": "ord " * 2000} for i in range(1, 8)]}
    _put_article(tmp_path, "lang", data=long)
    r = atest.post("/artikeltest/api/analyse", json={"article_ids": ["lang"], "task": "Framing"})
    assert r.status_code == 422 and "færre artikler" in r.json()["detail"]


def test_chat_reads_the_open_article_whole_and_the_texts(atest, monkeypatch, tmp_path):
    _login(atest)
    _put_article(tmp_path)
    calls = []
    monkeypatch.setattr(at, "search_chunks", lambda q, s, k, cid, document_ids=None: calls.append(document_ids)
                        or [{"filename": "Entman (1993)", "page_start": 52, "content": "Framing er at udvælge"}])
    seen = {}
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c: seen.update(m=m, c=c) or "I [¶2] står »Kritikerne mener, at tilliden brydes«.")
    monkeypatch.setattr(at, "recent_turns", lambda h: [])
    r = atest.post("/artikeltest/api/chat", json={"message": "Hvem kritiserer?", "scope": "both", "article_id": "abc"})
    assert r.status_code == 200, r.text
    assert calls == [[3]], "only the texts are searched; the open article is read whole"
    assert r.json()["sources"][0] == {"ref": "A1", "kind": "artikel", "name": "Artikel: Ministeren afviser kritik af krisecentre", "where": "hele artiklen"}
    assert r.json()["article_order"] == ["abc"]
    assert r.json()["unverified_quotes"] == []
    assert seen["c"].provider == "ollama"


def test_quotes_in_any_kind_of_quotation_marks_are_checked_and_counted():
    """The model was asked for »…« and wrote "…"; the page then said every
    quote was checked when none had been."""
    source = at.article_text(ARTICLE)
    missing, checked = at.check_quotes(
        'Ministeren siger "Det er en konkret vurdering i hvert enkelt tilfælde" og “tilliden brydes helt og aldeles”.', source)
    assert checked == 2 and missing == ["tilliden brydes helt og aldeles"]
    assert at.check_quotes("Ingen citater her.", source) == ([], 0)


def test_without_texts_the_task_is_the_frame_and_no_page_is_cited(atest, monkeypatch, tmp_path):
    """With no texts the model wrote »[T1, s. X]«: there was nothing to cite."""
    _login(atest)
    _put_article(tmp_path)
    seen = {}
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c: seen.update(m=m) or "Svar")
    r = atest.post("/artikeltest/api/analyse", json={"article_ids": ["abc"], "task": "Brug Entmans fire framingfunktioner."})
    assert r.status_code == 200 and r.json()["checked_quotes"] == 0
    system, user = seen["m"][0]["content"], seen["m"][1]["content"]
    assert "Opgaven: Brug Entmans fire framingfunktioner." in system
    assert "henvis ikke til tekster eller sider" in system and "[T1, s. 4]" not in system
    assert "TEKSTER:" not in user


def test_german_quotation_marks_do_not_join_two_quotes_into_one():
    """„fuldstændig tåbelig“ ends in the mark “…” opens with, and joined the
    next quotes into one long false one."""
    source = "[O] Overskrift: Det er en 'fuldstændig tåbelig' situation\n[R] Underrubrik: De kan bygge både billigst og hurtigst."
    answer = ('Overskriften kalder det en „fuldstændig tåbelig“ situation.\n'
              'Underrubrikken siger, de kan bygge "både billigst og hurtigst", ikke "både dyrest og langsomst".')
    assert at.check_quotes(answer, source) == (["både dyrest og langsomst"], 3)


def test_an_article_is_one_source_however_many_passages_the_search_finds(atest, monkeypatch, tmp_path):
    """Five passages from one article were five sources, and the model wrote
    about »the articles about the frigates« when there was one."""
    _login(atest)
    _put_article(tmp_path, "en")
    _put_article(tmp_path, "to", data={**ARTICLE, "title": "Fregatterne"})
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    meta["articles"]["en"]["created_at"] = "2026-01"
    meta["articles"]["to"]["created_at"] = "2026-02"
    meta["articles"]["to"].update(document_id=55, indexed_at="2099")
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def fake_search(q, s, k, cid, document_ids=None):
        if document_ids == [55]:
            return [{"document_id": 55, "page_start": p, "content": f"[¶{p}] passage {p}"} for p in (3, 1, 3, 2)]
        return [{"document_id": 3, "page_start": 4, "content": "Framing er at udvælge"},
                {"document_id": 3, "page_start": 4, "content": "Framing er at udvælge"},
                {"document_id": 3, "page_start": 2, "content": "Entmans definition"}]

    monkeypatch.setattr(at, "search_chunks", fake_search)
    seen = {}
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c: seen.update(m=m) or "Svar")
    monkeypatch.setattr(at, "recent_turns", lambda h: [])
    r = atest.post("/artikeltest/api/chat", json={"message": "Framing?", "scope": "both", "article_id": "en"})
    assert r.status_code == 200, r.text
    refs = [(s["ref"], s["where"]) for s in r.json()["sources"]]
    assert refs == [("A1", "uddrag"), ("A2", "hele artiklen"), ("T1", "s. 2, 4")], "the newest first, as on the page"
    prompt = seen["m"][-1]["content"]
    assert prompt.count("passage 3") == 1 and prompt.index("passage 1") < prompt.index("passage 2") < prompt.index("passage 3")
    assert prompt.count("Framing er at udvælge") == 1
    assert "[A2 ¶3]" in seen["m"][0]["content"] and "[T1, s. 4]" in seen["m"][0]["content"]


def test_quotes_in_french_guillemets_are_checked_too():
    missing, checked = at.check_quotes("Entman: «udvælge nogle aspekter af virkeligheden» og «noget helt opdigtet her».",
                                       "at udvælge nogle aspekter af virkeligheden og fremhæve dem")
    assert checked == 2 and missing == ["noget helt opdigtet her"]


def test_the_usage_bar_counts_only_this_users_work_here(atest, monkeypatch):
    seen = []

    def fake_summary(conn, username, since=None):
        seen.append(username)
        return {"local_tokens": 15000, "remote_tokens": 0, "requests": 3}

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(at, "get_connection", lambda settings: Conn())
    monkeypatch.setattr(at, "summarise_usage", fake_summary)
    assert atest.get("/artikeltest/api/usage").status_code == 401
    _login(atest)
    body = atest.get("/artikeltest/api/usage").json()
    assert seen == ["atest:Mette_RK"], "the same key the analysis and chat are counted under"
    assert body["total_tokens"] == 15000 and body["requests"] == 3
    assert body["local_wh"] > 0 and body["phone_charges"] == round(body["local_wh"] / 15.0, 4)


def test_chat_reads_every_ticked_article_whole_and_searches_the_rest(atest, monkeypatch, tmp_path):
    _login(atest)
    for art_id, month in (("en", "01"), ("to", "02"), ("tre", "03")):
        _put_article(tmp_path, art_id, data={**ARTICLE, "title": f"Artikel {art_id}"})
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    for art_id, month in (("en", "01"), ("to", "02"), ("tre", "03")):
        meta["articles"][art_id].update(created_at=f"2026-{month}", document_id={"en": 51, "to": 52, "tre": 53}[art_id], indexed_at="2099")
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    searched = []
    monkeypatch.setattr(at, "search_chunks", lambda q, s, k, cid, document_ids=None: searched.append(document_ids) or [])
    monkeypatch.setattr(at, "chat_with_config", lambda m, s, c: "Svar")
    monkeypatch.setattr(at, "recent_turns", lambda h: [])

    r = atest.post("/artikeltest/api/chat", json={"message": "Framing?", "scope": "articles", "article_ids": ["en", "tre"], "article_id": "to"})
    assert r.status_code == 200, r.text
    wholes = {s["name"] for s in r.json()["sources"] if s["where"] == "hele artiklen"}
    assert wholes == {"Artikel: Artikel en", "Artikel: Artikel tre"}, "the ticks decide, not which article is open"
    assert searched == [[52]], "only the article left unticked is searched"

    searched.clear()
    r = atest.post("/artikeltest/api/chat", json={"message": "Framing?", "scope": "articles", "article_ids": [], "article_id": "to"})
    assert r.status_code == 200 and sorted(searched[0]) == [51, 52, 53], "no ticks: every article is searched"

    monkeypatch.setattr(at, "MAX_ANALYSIS_CHARS", 300)
    r = atest.post("/artikeltest/api/chat", json={"message": "Framing?", "scope": "articles", "article_ids": ["en", "to", "tre"]})
    assert r.status_code == 422 and "for lange" in r.json()["detail"]
