"""[2b] points at one passage: the prompt labels each passage of a text that
brought several, with the same letters the page shows."""
from app.chat import build_prompt, citation_instruction, passage_label
from app.main import _build_student_messages


def _ctx(doc, page, text):
    return {"document_id": doc, "filename": f"tekst{doc}.pdf", "path": f"/x/tekst{doc}.pdf",
            "page_start": page, "page_end": page, "chunk_index": page, "content": text}


CONTEXTS = [_ctx(1, 7, "første uddrag om synlighed"), _ctx(1, 1, "andet uddrag om spillet"),
            _ctx(2, 8, "eneste uddrag om algoritmer")]


def test_labels_only_get_letters_when_a_text_has_several_passages():
    assert passage_label(2, 0, 1) == "2"
    assert [passage_label(2, i, 3) for i in range(3)] == ["2a", "2b", "2c"]


def test_teacher_prompt_labels_each_passage():
    prompt = build_prompt("spørgsmål", CONTEXTS, "system", [], max_snippets_per_source=3)
    assert "[1a] tekst1.pdf" in prompt and "[1b] tekst1.pdf" in prompt
    assert "[2] tekst2.pdf" in prompt and "[2a] tekst2.pdf" not in prompt
    assert "brug samme [n]" not in prompt


def test_student_prompt_labels_each_passage():
    from app.chat import build_grouped_sources
    sources = build_grouped_sources(CONTEXTS)
    turn = _build_student_messages("spørgsmål", sources, "system", [], language="en")[-1]["content"]
    assert "[1a] tekst1.pdf" in turn and "[1b] tekst1.pdf" in turn and "[2] tekst2.pdf" in turn
    assert "[2a], [2b]" in turn


def test_instruction_in_both_languages():
    assert "[2a], [2b]" in citation_instruction("da") and "dansk" in citation_instruction("da")
    assert "English" in citation_instruction("en")
