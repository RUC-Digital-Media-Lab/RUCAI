"""The course's own material must not be crowded out by a large shared library.

Observed on staging: with an 85-chunk course corpus and a 2,093-chunk PPL
library attached, asking about a concept covered by the course's own key text
returned only a library hit, and the assistant reported the concept was absent
from the sources.
"""

import math


def _select(course_rows, library_rows, top_k):
    """Mirror of the slot reservation in search_instance_chunks."""
    course_quota = max(1, math.ceil(top_k * 2 / 3))
    chosen = course_rows[:course_quota]
    chosen += library_rows[: max(0, top_k - len(chosen))]
    if len(chosen) < top_k:
        chosen += course_rows[course_quota : course_quota + (top_k - len(chosen))]
    return sorted(chosen, key=lambda r: r["distance"])[:top_k]


def _rows(origin, n, start_distance):
    return [
        {"origin": origin, "distance": start_distance + i * 0.001, "id": f"{origin}{i}"}
        for i in range(n)
    ]


def test_course_material_survives_a_much_larger_library():
    # Every library chunk scores better than every course chunk.
    course = _rows("course", 20, start_distance=0.50)
    library = _rows("library", 200, start_distance=0.10)

    chosen = _select(course, library, top_k=6)
    origins = [r["origin"] for r in chosen]
    assert origins.count("course") >= 4, origins
    assert "library" in origins, "the library must still contribute"


def test_library_fills_the_gap_when_the_course_has_little():
    course = _rows("course", 1, start_distance=0.20)
    library = _rows("library", 50, start_distance=0.30)

    chosen = _select(course, library, top_k=6)
    assert len(chosen) == 6
    assert sum(1 for r in chosen if r["origin"] == "course") == 1
    assert sum(1 for r in chosen if r["origin"] == "library") == 5


def test_course_only_when_no_library_results():
    chosen = _select(_rows("course", 10, 0.2), [], top_k=5)
    assert len(chosen) == 5
    assert all(r["origin"] == "course" for r in chosen)


def test_results_stay_ordered_by_distance():
    chosen = _select(_rows("course", 10, 0.5), _rows("library", 10, 0.1), top_k=6)
    distances = [r["distance"] for r in chosen]
    assert distances == sorted(distances)


def test_small_top_k_still_reserves_a_course_slot():
    chosen = _select(_rows("course", 5, 0.9), _rows("library", 5, 0.1), top_k=1)
    assert [r["origin"] for r in chosen] == ["course"]


def test_bare_topic_word_does_not_hijack_retrieval():
    """Regression: 'Hvad er connective action?' matched a library paper titled
    'Developing Connective Pedagogy' and discarded the course's own text on the
    concept. A shared word is not a request for that document."""
    from app.chat import filter_contexts_for_explicit_doc_mention

    contexts = [
        {"filename": "Bennett and Segerberg 2022.pdf", "content": "connective action ..."},
        {"filename": "Kumpulainen - Developing Connective Pedagogy.pdf", "content": "..."},
    ]
    kept = filter_contexts_for_explicit_doc_mention("Hvad er connective action?", contexts)
    assert len(kept) == 2, "course material must survive a bare topic question"


def test_explicit_document_reference_still_narrows():
    from app.chat import filter_contexts_for_explicit_doc_mention

    contexts = [
        {"filename": "Bennett and Segerberg 2022.pdf", "content": "..."},
        {"filename": "Kumpulainen - Developing Connective Pedagogy.pdf", "content": "..."},
    ]
    kept = filter_contexts_for_explicit_doc_mention(
        "Hvad siger teksten om connective pedagogy?", contexts
    )
    assert len(kept) == 1
    assert "Kumpulainen" in kept[0]["filename"]


def test_student_library_endpoint_requires_a_session(client):
    assert client.get("/student/library").status_code == 401


def test_library_defaults_to_off_for_a_student_question():
    """The switch is the student's to flip; a question without it must not
    quietly pull in the shared collection."""
    from app.main import StudentChatRequest

    assert StudentChatRequest(message="Hvad er X?").use_library is False


def test_search_takes_the_library_from_its_caller():
    """It used to read the instance's fixed library itself, which made a
    per-question switch impossible."""
    import inspect

    from app.search import search_instance_chunks

    params = inspect.signature(search_instance_chunks).parameters
    assert "library_id" in params
    assert params["library_id"].default is None
