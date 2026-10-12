"""Reading a file well: upright pages, real words, no running heads, passages.

The Elmelund chapter was scanned with a wrong rotation flag, so every page
lay on its side and OCR produced "jeuawepuny" for "fundamental". Two more
scans on rucai.dk had text layers made the same way. Every page carried its
running head into the answer, and a chunk was a whole page. These tests hold
each of the fixes.
"""

from pathlib import Path

from PIL import Image

from app.chunking import PASSAGE_MAX_WORDS, chunk_passages, group_paragraphs
from app.content_roles import classify_chunk_role, unreadable_reason
from app.ingest import _count_page, _page_kind, new_ingest_report
from app.orientation import Reading, _rotate_pages, upright_rotation
from app.page_cleanup import restore_danish_letters, strip_running_lines


# ---- which way is up -------------------------------------------------------------

def _marked_page():
    """A page with a red dot in its top-left corner: where the dot ends up
    tells a fake OCR which way the page was turned."""
    image = Image.new("RGB", (40, 60), "white")
    image.putpixel((1, 1), (255, 0, 0))
    return image


def _where_is_the_dot(image) -> int:
    """The clockwise turn that put the dot where it is."""
    w, h = image.size
    corners = {(1, 1): 0, (w - 2, 1): 90, (w - 2, h - 2): 180, (1, h - 2): 270}
    for (x, y), angle in corners.items():
        if image.getpixel((x, y))[0] > 200 and image.getpixel((x, y))[1] < 50:
            return angle
    raise AssertionError("dot lost")


def _reader_upright_at(correct: int, calls=None):
    """A fake OCR that reads well only when the page is turned `correct`."""
    def read(image):
        angle = _where_is_the_dot(image)
        if calls is not None:
            calls.append(angle)
        if angle == correct:
            return Reading(score=150.0, small_words=157, share=0.28)
        if (angle - correct) % 360 == 180:
            # Upside down still yields some words, less surely.
            return Reading(score=40.0, small_words=50, share=0.09)
        return Reading(score=5.0, small_words=6, share=0.05)
    return read


def test_a_sideways_page_is_turned_the_right_way():
    assert upright_rotation(_marked_page(), reader=_reader_upright_at(90)) == 90
    assert upright_rotation(_marked_page(), reader=_reader_upright_at(270)) == 270
    assert upright_rotation(_marked_page(), reader=_reader_upright_at(180)) == 180


def test_an_upright_page_is_read_once_and_left_alone():
    calls = []
    assert upright_rotation(_marked_page(), reader=_reader_upright_at(0, calls)) == 0
    assert calls == [0], "an upright page needs no other rotation tried"


def test_the_previous_pages_answer_is_tried_first():
    """A book scanned sideways is sideways throughout."""
    calls = []
    assert upright_rotation(_marked_page(), previous=90, reader=_reader_upright_at(90, calls)) == 90
    assert calls == [0, 90]


def test_a_page_with_too_little_text_is_left_as_it_is():
    blank = lambda image: Reading(score=2.0, small_words=2, share=0.1)  # noqa: E731
    assert upright_rotation(_marked_page(), reader=blank) == 0


def test_the_rotation_flag_is_corrected_in_the_file(tmp_path: Path):
    from pypdf import PdfReader, PdfWriter

    path = tmp_path / "scan.pdf"
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=842, height=596)
    writer.pages[1].rotate(270)
    with open(path, "wb") as fh:
        writer.write(fh)

    _rotate_pages(path, {2: 90})
    rotations = [int(p.get("/Rotate", 0) or 0) for p in PdfReader(str(path)).pages]
    assert rotations == [0, 0, 0], "270 + 90 must come out as 0, not 360"
    assert not [p for p in tmp_path.iterdir() if p.name != "scan.pdf"], "no temp file left behind"


# ---- unreadable text --------------------------------------------------------------

UPSIDE_DOWN_OCR = (
    '"115 49194) PeAU "Je -øfejuob6 je pan pelbjepipueh > MØD BJ YSUINEJ UEN UB IN "you ,06 MeyS 19 '
    "Uop ep wnipnys sqøTazoJj 4STboObepæd 38 T ,uweTqold, Ja wo I6es IS Isp pesy je bSutujejuowues "
) * 3


def test_upside_down_ocr_is_unreadable():
    assert unreadable_reason(UPSIDE_DOWN_OCR)
    assert classify_chunk_role(UPSIDE_DOWN_OCR) == "unreadable"


def test_cyrillic_text_is_not_mistaken_for_gibberish():
    page = ("Будник Олена. (Без) критична педагогіка: сучасні пріоритети та перспективи розвитку "
            "освіти в Україні та світі ") * 5
    assert unreadable_reason(page) is None


def test_a_table_of_real_words_is_not_gibberish():
    table = ("Study Pbl-institute Level of expertise Outcome Knowledge Skills Effect size Barrows "
             "Southern Illinois Medical students Positive Negative Neutral ") * 5
    assert unreadable_reason(table) is None


def test_ordinary_danish_is_readable():
    page = ("Kvantitativ indholdsanalyse er en metode, der bygger på systematisk udvælgelse og kodning af "
            "kommunikation, så resultaterne kan efterprøves af andre. ") * 5
    assert unreadable_reason(page) is None


# ---- running heads ------------------------------------------------------------------

_BODIES = [
    "Kvantitativ indholdsanalyse bygger på entydige principper.\nDen kan gentages af andre forskere.",
    "Manifest indhold kan identificeres entydigt.\nLatent indhold står mellem linjerne.",
    "En kodebog beskriver hver variabel.\nKoderne trænes, før de går i gang.",
    "Reliabilitet handler om, hvorvidt koderne er enige.\nValiditet handler om, hvad man måler.",
    "Sampling afgør, hvilke tekster der indgår.\nEn stikprøve kan være repræsentativ.",
    "Metoden har rødder i en positivistisk tradition.\nDen er i dag mere pluralistisk.",
]


def _chapter():
    pages = []
    for i, body in enumerate(_BODIES):
        number = 12 + i
        if i % 2 == 0:
            pages.append(f"{number} KAPITEL 1\n{body}")
        else:
            pages.append(f"HVAD ER KVANTITATIV INDHOLDSANALYSE? {number}\n{body}\n{number}")
    return pages


def test_running_heads_and_page_numbers_are_removed():
    cleaned = strip_running_lines(_chapter())
    for page, body in zip(cleaned, _BODIES):
        assert page == body


def test_a_heading_on_one_page_stays():
    pages = _chapter()
    pages[2] = "Metodens styrker og logik\n" + pages[2]
    assert strip_running_lines(pages)[2].startswith("Metodens styrker og logik")


def test_a_short_document_is_left_alone():
    """Two pages cannot show that a line repeats."""
    pages = ["Indledning\nTeksten begynder her.", "Indledning\nTeksten fortsætter her."]
    assert strip_running_lines(pages) == pages


def test_ocr_a_is_turned_back_into_aa():
    assert restore_danish_letters("pã forhånd, spørgsmäl, nedenstâende, Pà RUC") == \
        "på forhånd, spørgsmål, nedenstående, På RUC"


# ---- passages -------------------------------------------------------------------------

def _page(sentences: int) -> str:
    return " ".join(f"Dette er sætning nummer {i} om kvantitativ indholdsanalyse og kodning." for i in range(sentences))


def test_a_page_becomes_passages_of_about_300_words():
    passages = chunk_passages(_page(90))
    sizes = [len(p.split()) for p in passages]
    assert len(passages) >= 3
    assert all(size <= PASSAGE_MAX_WORDS + 80 for size in sizes)
    assert all(size >= 80 for size in sizes)


def test_passages_are_cut_between_sentences_and_overlap_by_one():
    passages = chunk_passages(_page(90))
    assert all(p.endswith(".") for p in passages)
    last_sentence = passages[0].split(". ")[-1]
    assert passages[1].startswith(last_sentence.rstrip("."))


def test_a_short_page_is_one_passage():
    assert chunk_passages("Kort side med få ord.") == ["Kort side med få ord."]


def test_a_short_remainder_joins_the_passage_before():
    passages = chunk_passages(_page(40))
    assert len(passages) == 1 or len(passages[-1].split()) >= 80


def test_text_without_full_stops_is_cut_by_length():
    """OCR of a table: no sentences at all."""
    passages = chunk_passages(" ".join(f"ord{i}" for i in range(1000)))
    assert len(passages) >= 3
    assert all(len(p.split()) <= PASSAGE_MAX_WORDS + 80 for p in passages)


def test_word_paragraphs_are_joined_and_keep_their_numbers():
    paragraphs = ["Overskrift", "Et kort afsnit. " * 10] + ["Et langt afsnit om noget. " * 30] * 3
    grouped = group_paragraphs(paragraphs)
    assert grouped[0][1] == 1, "a heading no longer stands alone"
    assert all(first <= last for _, first, last in grouped)
    assert sum(len(t.split()) for t, _, _ in grouped) == sum(len(p.split()) for p in paragraphs)


# ---- the report -------------------------------------------------------------------------

def test_the_report_counts_pages_by_what_they_amounted_to():
    report = new_ingest_report(5)
    _count_page(report, ["content", "reference"])
    _count_page(report, ["front_matter"])
    _count_page(report, ["unreadable", "unreadable"])
    _count_page(report, ["reference"])
    _count_page(report, [])
    assert report["pages_read"] == 1
    assert report["pages_front_matter"] == 1
    assert report["pages_unreadable"] == 1
    assert report["pages_reference"] == 1
    assert report["pages_empty"] == 1
    assert report["passages"]["unreadable"] == 2


def test_a_page_with_any_text_counts_as_read():
    assert _page_kind(["front_matter", "content"]) == "read"
