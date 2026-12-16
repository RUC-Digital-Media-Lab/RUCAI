"""Slides are read in like any other text: passages of neighbouring slides,
cited by slide number, with the speaker notes left out."""

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

from app import ingest


def _deck(path: Path) -> Path:
    deck = Presentation()
    title_only = deck.slide_layouts[5]
    bullets = deck.slide_layouts[1]

    s1 = deck.slides.add_slide(bullets)
    s1.shapes.title.text = "Kvantitativ indholdsanalyse"
    s1.placeholders[1].text = "Definition og funktion\nKodeskema og reliabilitet"
    s1.notes_slide.notes_text_frame.text = "Husk at nævne eksamen"

    deck.slides.add_slide(title_only)  # a slide with an empty title: nothing to read

    s3 = deck.slides.add_slide(title_only)
    s3.shapes.title.text = "Krippendorffs alpha"
    table = s3.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "Kodere"
    table.cell(0, 1).text = "Alpha"
    table.cell(1, 0).text = "2"
    table.cell(1, 1).text = "0,81"
    deck.save(str(path))
    return path


def test_read_pptx_slides_keeps_slide_numbers_and_skips_notes(tmp_path: Path):
    slides = ingest.read_pptx_slides(_deck(tmp_path / "deck.pptx"))
    assert [n for n, _ in slides] == [1, 3]
    assert slides[0][1] == "Kvantitativ indholdsanalyse Definition og funktion Kodeskema og reliabilitet"
    assert slides[1][1] == "Krippendorffs alpha Kodere | Alpha 2 | 0,81"
    assert all("eksamen" not in text for _, text in slides)


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def commit(self):
        pass


def test_ingest_pptx_cites_the_first_slide_of_a_passage(tmp_path: Path, monkeypatch):
    inserted = []
    monkeypatch.setattr(ingest, "get_connection", lambda s: _Conn())
    monkeypatch.setattr(ingest, "get_or_create_document", lambda conn, **kw: 1)
    monkeypatch.setattr(ingest, "get_document_kind", lambda conn, doc: "material")
    monkeypatch.setattr(ingest, "clear_chunks", lambda conn, doc: None)
    monkeypatch.setattr(ingest, "embed_text", lambda text, settings: [0.0])
    monkeypatch.setattr(ingest, "set_document_language", lambda conn, doc, lang: None)
    reports = []
    monkeypatch.setattr(ingest, "set_document_ingest_report", lambda conn, doc, report: reports.append(report))
    monkeypatch.setattr(ingest, "insert_chunk", lambda conn, **kw: inserted.append(kw))

    doc_id, count = ingest.ingest_document(_deck(tmp_path / "deck.pptx"), settings=None, course_id=1)
    assert (doc_id, count) == (1, 1)
    # Two short slides make one passage, from slide 1 to slide 3.
    assert inserted[0]["page_start"] == 1 and inserted[0]["page_end"] == 3
    assert "Krippendorffs alpha" in inserted[0]["content"]
    # The report counts slides: two of the deck's three have text to read.
    assert reports[0]["unit"] == "slides" and reports[0]["pages"] == 3 and reports[0]["pages_read"] == 2


def test_a_deck_is_digital_and_needs_no_scan_question(tmp_path: Path):
    assert ingest.detect_scan_mode(tmp_path / "x.pptx") == ("digital", "high")
