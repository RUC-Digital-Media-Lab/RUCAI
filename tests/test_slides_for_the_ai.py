"""Slides are the teacher's own frame for the teaching, not literature: the
model is told which sources are slides and how to use them, a passage is
cited by its slide number, and a search marks the passages that come from
slides."""

from app import chat, search
from app import main


def _contexts():
    return [
        {"filename": "Bucher 2017.pdf", "document_id": 1, "page_start": 4, "content": "Algoritmisk imaginær ...",
         "path": "/a", "chunk_index": 0},
        {"filename": "Slides Intro.pdf", "document_id": 2, "page_start": 3, "content": "Nyhedsinfluencere – tre typer",
         "path": "/b", "chunk_index": 0, "is_slides": True},
    ]


def test_the_teachers_chat_names_the_slides_and_says_how_to_use_them():
    prompt = chat.build_prompt("Hvad er en nyhedsinfluencer?", _contexts(), "SYSTEM", [], language="da",
                               max_snippets_per_source=2)
    assert "Slides Intro.pdf (underviserens slides) slide 3" in prompt
    assert "Bucher 2017.pdf p4" in prompt and "Bucher 2017.pdf (underviserens" not in prompt
    assert "OM UNDERVISERENS SLIDES" in prompt


def test_no_word_about_slides_when_there_are_none():
    prompt = chat.build_prompt("Hvad?", _contexts()[:1], "SYSTEM", [], language="en")
    assert "SLIDES" not in prompt and "slide " not in prompt


def test_a_students_window_names_the_slides_too():
    sources = chat.build_grouped_sources(_contexts())
    messages = main._build_student_messages("What is a news influencer?", sources, "SYSTEM", [], language="en")
    turn = messages[-1]["content"]
    assert "(the teacher's slides)" in turn and "ABOUT THE TEACHER'S SLIDES" in turn
    assert "slide 3" in turn


def test_a_search_marks_the_passages_from_slides(monkeypatch):
    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params): self.ids = params[0]
        def fetchall(self): return [(2,)]

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def cursor(self): return Cur()

    monkeypatch.setattr(search, "get_connection", lambda s: Conn())
    rows = search.mark_slides(None, [
        {"document_id": 1}, {"document_id": 2}, {"document_id": 2, "origin": "library"},
    ])
    assert [r["is_slides"] for r in rows] == [False, True, False]


def test_a_failed_lookup_still_gives_the_passages(monkeypatch):
    def broken(_s):
        raise RuntimeError("db down")
    monkeypatch.setattr(search, "get_connection", broken)
    rows = search.mark_slides(None, [{"document_id": 1}])
    assert rows == [{"document_id": 1, "is_slides": False}]
