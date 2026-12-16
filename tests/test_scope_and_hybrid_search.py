"""Which texts the chat asks, and how it finds the passages in them.

1. A teacher made two blocks of four texts each and could not tell which of
   them "Chat med pensum" drew on. The chat now asks the whole syllabus or
   one block, chosen in a menu, and the server searches only those texts.
2. Passages were found by meaning alone, which misses the exact words a
   question turns on. On rucai.dk "Hvad bruges Infomedia til?" came back
   without the passage that names Infomedia. The search now also looks for
   the question's rare words, and merges the two rankings.
"""

from fastapi.testclient import TestClient

import app.chat as chat
import app.main as main
from app.search import contains_term, fuse_rankings, keyword_terms


# ---- 1. the block chosen in the menu ---------------------------------------------

def _course():
    return {"id": 20, "title": "K", "description": "", "is_active": True, "is_locked": False}


def _fake_chat(monkeypatch, captured):
    def fake_chat_response(message, settings, k, course_id, **kw):
        captured.update(kw)
        return {"answer": "svar", "contexts": [], "sources": []}

    monkeypatch.setattr(main, "chat_response", fake_chat_response)
    monkeypatch.setattr(main, "get_active_course", lambda conn, username: _course())
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: None)
    monkeypatch.setattr(main, "create_chat_conversation", lambda *a, **k: 1)
    monkeypatch.setattr(main, "insert_chat_message", lambda *a, **k: None)
    monkeypatch.setattr(main, "get_chat_conversation", lambda *a, **k: None)


def test_a_chosen_block_limits_the_search_to_its_texts(client: TestClient, auth_headers, monkeypatch):
    captured = {}
    _fake_chat(monkeypatch, captured)
    monkeypatch.setattr(main, "block_scope_document_ids", lambda conn, cid, bid: [208, 209, 210, 215])
    resp = client.post("/chat", json={"message": "Hvad er en kodebog?", "block_id": 1}, headers=auth_headers)
    assert resp.status_code == 200
    assert captured["document_ids"] == [208, 209, 210, 215]
    assert resp.json()["block_id"] == 1


def test_no_block_means_the_whole_syllabus(client: TestClient, auth_headers, monkeypatch):
    captured = {}
    _fake_chat(monkeypatch, captured)
    resp = client.post("/chat", json={"message": "Hvad er en kodebog?"}, headers=auth_headers)
    assert resp.status_code == 200
    assert captured["document_ids"] is None


def test_a_block_from_another_course_is_refused(client: TestClient, auth_headers, monkeypatch):
    _fake_chat(monkeypatch, {})
    monkeypatch.setattr(main, "block_scope_document_ids", lambda conn, cid, bid: None)
    resp = client.post("/chat", json={"message": "x", "block_id": 99}, headers=auth_headers)
    assert resp.status_code == 404


def test_an_empty_block_says_so_instead_of_searching_everything(client: TestClient, auth_headers, monkeypatch):
    _fake_chat(monkeypatch, {})
    monkeypatch.setattr(main, "block_scope_document_ids", lambda conn, cid, bid: [])
    resp = client.post("/chat", json={"message": "x", "block_id": 3}, headers=auth_headers)
    assert resp.status_code == 422
    assert "Tekster og kursusgange" in resp.json()["detail"]


def test_every_search_in_the_chat_keeps_to_the_block(monkeypatch):
    """Meaning search, the reference mentions and a named text alike."""
    calls = []

    def fake_search(query, settings, top_k, course_id, **kw):
        calls.append(kw.get("document_ids"))
        return []

    monkeypatch.setattr(chat, "search_chunks", fake_search)
    monkeypatch.setattr(chat, "course_documents", lambda s, c: [(208, ["2-EskjaerHelles2015.pdf"]), (300, ["Other.pdf"])])
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: "svar")
    chat.chat_response("hvad er reliabilitet?", None, "auto", 20, document_ids=[208, 209])
    assert calls and all(ids == [208, 209] for ids in calls)


def test_a_named_text_outside_the_block_is_not_picked(monkeypatch):
    monkeypatch.setattr(chat, "course_documents", lambda s, c: [(208, ["2-EskjaerHelles2015.pdf"]), (300, ["Other.pdf"])])
    spread = []
    monkeypatch.setattr(chat, "spread_document_chunks", lambda s, c, ids, total: spread.append(ids) or [])
    monkeypatch.setattr(chat, "search_chunks", lambda *a, **k: [])
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: "svar")
    chat.chat_response("hvad står der i eskjær teksten", None, "auto", 20, document_ids=[300])
    assert spread == [], "Eskjær is not in this block"


# ---- 2. the search -----------------------------------------------------------------

def test_the_words_searched_are_what_the_question_is_about():
    assert keyword_terms("Hvad bruges Infomedia til i projektarbejdet?") == ["infomedia", "projektarbejdet"]
    assert keyword_terms("What is Method52?") == ["method52"]
    assert keyword_terms("Hvad er det?") == []


def test_rank_fusion_rewards_agreement_between_the_two_searches():
    fused = fuse_rankings([("a", "A"), ("b", "B")], [("b", "B"), ("c", "C")])
    order = [item for item, _ in fused]
    assert order[0] == "B", "on both lists beats first on one"
    assert set(order) == {"A", "B", "C"}


def test_a_term_is_matched_at_the_start_of_a_word():
    assert contains_term("Databaser som Infomedia rummer", ["infomedia"])
    assert contains_term("reliabiliteten er høj", ["reliabilitet"])
    assert not contains_term("mikroinfomedia", ["infomedia"])


def test_a_passage_with_the_questions_rare_word_is_kept():
    """Three texts' best passages would have left the Infomedia passage out."""
    pool = [
        {"filename": "a.pdf", "page_start": 1, "content": "a", "score": 0.03},
        {"filename": "b.pdf", "page_start": 1, "content": "b", "score": 0.02},
        {"filename": "c.pdf", "page_start": 1, "content": "c", "score": 0.019},
        {"filename": "d.pdf", "page_start": 271, "content": "Infomedia", "score": 0.016, "rare_hit": True},
    ]
    picked = chat.select_source_first_contexts(pool, target_sources=3, max_chunks_per_source=2)
    assert any(c.get("rare_hit") for c in picked)


def test_nothing_is_added_when_the_rare_word_is_already_there():
    pool = [{"filename": "a.pdf", "page_start": 1, "content": "Infomedia", "score": 0.03, "rare_hit": True},
            {"filename": "b.pdf", "page_start": 1, "content": "b", "score": 0.02}]
    picked = chat.select_source_first_contexts(pool, target_sources=2, max_chunks_per_source=1)
    assert len(picked) == 2


def test_passages_are_ordered_by_the_fused_score():
    items = [{"filename": "a.pdf", "page_start": 1, "content": "a", "distance": 0.2, "score": 0.01},
             {"filename": "b.pdf", "page_start": 1, "content": "b", "distance": 0.5, "score": 0.03}]
    assert [c["filename"] for c in chat._dedupe_contexts(items)] == ["b.pdf", "a.pdf"]
