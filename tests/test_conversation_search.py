"""A follow-up is searched with the question before it: "can you elaborate
on the second point?" alone found passages about nothing in particular."""

import app.chat as chat
import app.main as main
from app.prompts import previous_question, recent_turns

DRAFT = "\n\n--- Udkast: opgave.docx ---\n" + "Mit udkast handler om misinformation. " * 150  # ~5,600 chars


def test_the_previous_question_is_found_without_its_draft():
    history = [
        {"role": "user", "content": "Giv mig feedback." + DRAFT},
        {"role": "assistant", "content": "Svar."},
    ]
    assert previous_question(history) == "Giv mig feedback."
    assert previous_question([]) == ""
    long = [{"role": "user", "content": "x" * 900}]
    assert len(previous_question(long)) == 500


def test_a_draft_stays_whole_in_the_history_and_other_long_messages_do_not():
    draft_msg = "Giv mig feedback." + DRAFT
    pasted = "y" * 5600
    turns = recent_turns([
        {"role": "user", "content": draft_msg}, {"role": "assistant", "content": "a"},
        {"role": "user", "content": pasted}, {"role": "assistant", "content": "b"},
    ])
    assert turns[0]["content"] == draft_msg.strip(), "the draft reached the model whole"
    assert turns[2]["content"].endswith("[…]") and len(turns[2]["content"]) < 4100


def _student(client, monkeypatch, history):
    from app.auth import hash_password

    instance = {"id": 90, "name": "W", "instance_code": "CONV2345", "password_hash": hash_password("pw1234"),
                "is_active": True, "effective_system_prompt_snapshot": "You help."}
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: instance)
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, _id: instance)
    monkeypatch.setattr(main, "_window_slots", lambda conn, iid: [])
    monkeypatch.setattr(main, "list_instance_roles", lambda *a, **k: [])
    monkeypatch.setattr(main, "get_student_conversation", lambda *a, **k: history)
    monkeypatch.setattr(main, "get_student_conversation_role", lambda *a, **k: None)
    monkeypatch.setattr(main, "insert_student_chat_message", lambda *a, **k: None)
    monkeypatch.setattr(main, "create_student_conversation", lambda *a, **k: 7)
    monkeypatch.setattr(main, "instance_documents", lambda settings, iid: [(1, ["text.pdf"])])
    queries = []

    def search(query, *a, **k):
        queries.append(query)
        n = len(queries)
        return [{"filename": "text.pdf", "document_id": 1, "page_start": n, "chunk_index": n,
                 "content": f"Passage {n}.", "origin": "course", "chunk_role": "content"}]

    monkeypatch.setattr(main, "search_instance_chunks", search)
    monkeypatch.setattr(main, "chat_with_config", lambda messages, s, c: "Answer [1]")
    client.post("/student/login", json={"instance_code": "CONV2345", "password": "pw1234"})
    return queries


HISTORY = [{"role": "user", "content": "Why do people believe misinformation?"}, {"role": "assistant", "content": "Because [1]."}]


def test_a_student_follow_up_is_searched_with_the_question_before_it(client, monkeypatch):
    queries = _student(client, monkeypatch, HISTORY)
    r = client.post("/student/chat", json={"message": "Can you elaborate on the second point?", "conversation_id": 7})
    assert r.status_code == 200, r.text
    assert "Why do people believe misinformation? | Can you elaborate on the second point?" in queries
    assert "Can you elaborate on the second point?" in queries, "the question alone too, for a new subject"
    assert len(r.json()["sources"][0]["snippets"]) == 2, "both searches' passages are used"


def test_a_first_question_and_a_draft_are_searched_as_they_are(client, monkeypatch):
    queries = _student(client, monkeypatch, [])
    client.post("/student/chat", json={"message": "Why do people believe misinformation?"})
    assert queries == ["Why do people believe misinformation?"]

    queries = _student(client, monkeypatch, HISTORY)
    client.post("/student/chat", json={"message": "Feedback please." + DRAFT, "conversation_id": 7})
    assert not any(" | " in q for q in queries), "the draft is what is asked about; no anchor"


def test_the_teachers_chat_searches_with_the_question_before_without_marker_words(monkeypatch):
    monkeypatch.setattr(chat, "course_documents", lambda settings, course_id: [])
    searched = []
    monkeypatch.setattr(chat, "search_chunks", lambda q, *a, **k: searched.append(q) or [])
    monkeypatch.setattr(chat, "generate_answer", lambda prompt, settings: "svar")
    chat.chat_response("Giv et eksempel", None, "auto", 20, history=[
        {"role": "user", "content": "Hvad er framing?"}, {"role": "assistant", "content": "Framing er [1]."},
    ])
    assert any(q.startswith("Hvad er framing? | Giv et eksempel") for q in searched)
    assert any(q == "Giv et eksempel" or q.startswith("Giv et eksempel") for q in searched)
