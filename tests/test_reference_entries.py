""""Literature the texts refer to" shows the cited works that match the
question, one entry each -- not the opening of whichever passage of a
reference list matched, which looked like a citation in the answer."""

import pytest

from app.chat import reference_mentions_for_query
from app.content_roles import split_reference_entries

FREELON_P10 = (
    "References Achen, C. H., & Bartels, L. M. ( 2016). Democracy for realists: Why elections do not produce "
    "responsive government . Princeton, NJ: Princeton University Press. Allcott, H., & Gentzkow, M. ( 2017). "
    "Social media and fake news in the 2016 Election. Journal of Economic Perspectives , 31(2), 211 –236. "
    "doi: 10.1257/jep.31.2.211 Altheide, D. L., & Grimes, J. N. ( 2005). War programming: The propaganda project "
    "and the Iraq war. The Sociological Quarterly , 46(4), 617 –643. Nyhan, B. (2018). Social Media, Political "
    "Polarization, and Political Disinformation: A Review of the Scientific Literature. Hewlett Foundation report."
)


@pytest.mark.parametrize("text, first_words", [
    (FREELON_P10, ["Achen, C. H.", "Allcott, H.", "Altheide, D. L.", "Nyhan, B."]),
    ("Ahmed W, Vidal-Alaball J, Downing J, et al. (2020) COVID-19 and 5G. J Med Internet Res. "
     "Allington D, Duffy B, Wessely S (2020) Health-protective behaviour. Psychol Med.", ["Ahmed W,", "Allington D,"]),
    ("REFERENCES BANKS M. (2007) The Politics of Cultural Work. Palgrave. "
     "BANKS M. and O’CONNOR J. (2009) Introduction. IJCP 15. CAVES R. (2000) Creative Industries.",
     ["BANKS M. (2007)", "BANKS M. and", "CAVES R."]),
    ("Litteratur Hjarvard, Stig (2008): En verden af medier. Samfundslitteratur. "
     "Andersen, L.B. & A.S. Binderkrantz (2011): Organisationer. Hans Reitzel.", ["Hjarvard, Stig", "Andersen, L.B."]),
    ("Dijck, A. (2010). Old. Press. Van Dijck, J. (2013). The Culture of Connectivity. Oxford.", ["Dijck, A.", "Van Dijck, J."]),
])
def test_a_passage_splits_into_one_entry_per_work(text, first_words):
    entries = split_reference_entries(text)
    assert [e[: len(w)] for e, w in zip(entries, first_words)] == first_words
    assert len(entries) == len(first_words)


def test_an_author_list_and_a_title_with_commas_stay_in_their_entry():
    entries = split_reference_entries(FREELON_P10)
    assert entries[0].startswith("Achen, C. H., & Bartels, L. M.")
    assert "Social Media, Political Polarization, and Political Disinformation" in entries[-1]


def _ctx(text, doc=10, page=10):
    return {"content": text, "filename": "20260819-084316-Freelon and Welsh 2020.pdf", "page_start": page,
            "document_id": doc, "chunk_index": 3}


def test_only_entries_that_share_a_word_with_the_question_are_shown():
    shown = reference_mentions_for_query("What is disinformation?", [_ctx(FREELON_P10)])
    assert [m["content"][:9] for m in shown] == ["Nyhan, B."]
    assert shown[0]["filename"] == "Freelon and Welsh 2020.pdf" and shown[0]["page_start"] == 10


def test_a_question_about_nothing_in_particular_gets_no_list():
    assert reference_mentions_for_query("How can the curriculum texts help me?", [_ctx(FREELON_P10)]) == []


def test_the_same_work_cited_by_two_texts_is_shown_once():
    a = "Guess, A., Nagler, J., & Tucker, J. (2019). Less than you think: fake news on Facebook. Science Advances, 5(1)."
    b = "Guess, A., Nagler, J., & Tucker, J. ( 2019). Less than you think: fake news on Facebook. Science Advances , 5(1)."
    shown = reference_mentions_for_query("fake news", [_ctx(a, doc=1), _ctx(b, doc=2)])
    assert len(shown) == 1


def test_no_more_than_three_from_one_text():
    many = " ".join(f"Smith{i}, J. (20{10 + i}). Fake news study {i}. Journal." for i in range(8))
    assert len(reference_mentions_for_query("fake news", [_ctx(many)])) == 3
