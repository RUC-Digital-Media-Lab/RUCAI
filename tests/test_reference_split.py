"""A passage never straddles the end of a text and its reference list.

Passages of about 300 words ran on from the text's last paragraphs into the
list and got one role for both. Preston (2025, s. 180) lost its closing
paragraphs to 'reference' -- out of every answer, and shown to students as
"literature the texts refer to" -- while the tail of Zhao's (2025) list was
filed as text and could be cited as a source.
"""

from types import SimpleNamespace

import app.ingest as ingest
from app.content_roles import classify_chunk_role, is_reference_heading, reference_list_start, reference_reason

BODY = ("This is where your good ideas begin to materialize, moving from concept to concrete action. "
        "In the next chapter we return to the project itself and build on the prototyping work you started. ") * 2
LIST = ("References Bhatia, V. (1993). Analyzing genre: Language use in professional settings. Longman. "
        "Bonnel, W. E., & Smith, K. V. (2017). Proposal writing for clinical nursing. Springer. "
        "Henson, K. T. (2003). Grant writing in higher education. Allyn & Bacon. "
        "Penrod, J. (2003). Getting funded. Qualitative Health Research, 13, 821–832. "
        "Shenhar, A. J., Levy, O., & Dvir, D. (1997). Mapping the dimensions of project success. PMJ, 28(2), 5–13.")


def test_the_split_point_is_the_heading_before_the_entries():
    text = BODY + LIST
    assert text[reference_list_start(text):].startswith("References Bhatia")


def test_a_page_that_opens_with_the_list_is_not_split():
    assert reference_list_start(LIST) is None


def test_a_literature_review_heading_is_not_a_list():
    text = BODY + "Literature Review The purpose of this review is to show what the field already knows."
    assert reference_list_start(text) is None


def test_a_page_becomes_one_text_passage_and_one_list_passage():
    passages = ingest.page_passages(BODY + LIST)
    roles = [role for _, role in passages]
    assert roles == ["content", "reference"]
    assert passages[0][0].startswith("This is where") and "Bhatia" not in passages[0][0]


def test_the_short_tail_of_a_list_is_a_list():
    tail = ("The search for methods of group instruction. Educational Researcher, 13(6), 4–16. "
            "Bray, B., & McClaskey, K. (2014). Make learning personal. Corwin Press. "
            "Burkitt, L., & Mahtani, S. (2012). Why East Asian students are superior. Washington Post. "
            "Candy, P. C. (1991). Self-direction for lifelong learning. Jossey-Bass. "
            "Choo, S., & Wong, M. (2006). Entrepreneurial intention. Singapore Management Review, 28(2), 47–64.")
    assert classify_chunk_role(tail) == "reference"
    assert "closely packed" in reference_reason(tail)


def test_running_text_with_a_citation_or_two_stays_text():
    text = ("As Hansen, J. (2020) argues, project work changes how students read. Later work by "
            "Olsen, K. (2021) found the same, and the pattern holds across the programmes we studied "
            "over several years of teaching and supervision at the university.")
    assert classify_chunk_role(text) == "content"


def test_a_word_documents_reference_heading_starts_a_new_passage(monkeypatch, tmp_path):
    docx = tmp_path / "a.docx"
    docx.write_bytes(b"x")
    paragraphs = ["Afslutning", "Sidste afsnit af selve teksten.", "Litteratur", "Hansen, J. (2020). Bog. Forlag.",
                  "Olsen, K. (2021). Artikel. Tidsskrift, 3, 1–9."]
    monkeypatch.setattr(ingest, "Document", lambda p: SimpleNamespace(paragraphs=[SimpleNamespace(text=t) for t in paragraphs]))
    inserted = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def commit(self):
            pass

    monkeypatch.setattr(ingest, "get_connection", lambda s: Conn())
    monkeypatch.setattr(ingest, "get_or_create_document", lambda conn, **kw: 1)
    monkeypatch.setattr(ingest, "get_document_kind", lambda conn, doc: "material")
    monkeypatch.setattr(ingest, "clear_chunks", lambda conn, doc: None)
    monkeypatch.setattr(ingest, "embed_text", lambda text, settings: [0.0])
    monkeypatch.setattr(ingest, "insert_chunk", lambda conn, **kw: inserted.append((kw["content"], kw["page_start"])))
    try:
        ingest.ingest_docx(docx, settings=None, course_id=1)
    except Exception:
        pass
    assert inserted[0][0] == "Afslutning Sidste afsnit af selve teksten."
    assert inserted[1][0].startswith("Litteratur Hansen") and inserted[1][1] == 3
    assert is_reference_heading("References") and not is_reference_heading("Literature review of X")
