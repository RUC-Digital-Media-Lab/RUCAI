import re
from pathlib import Path

import pytest


WEB = Path(__file__).resolve().parent.parent / "app" / "web"
TEACHER = (WEB / "teacher.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "element_id, name, target",
    [
        ("developmentTranscriptionTitle", "Lydia", "/interviewtest"),
        ("developmentInterviewTitle", "Brian", "/artikeltest"),
    ],
)
def test_module_cards_link_to_their_own_tool(element_id, name, target):
    anchor = re.search(rf'<a\b([^>]*\bid="{element_id}"[^>]*)>([^<]+)</a>', TEACHER)
    assert anchor is not None
    assert f'href="{target}"' in anchor.group(1)
    assert anchor.group(2) == name
    translations = re.findall(rf'^\s*{element_id}: "(.*?)",$', TEACHER, re.M)
    assert translations == [name, name]


@pytest.mark.parametrize(
    "filename, name",
    [("interviewtest.html", "Lydia"), ("artikeltest.html", "Brian")],
)
def test_tool_pages_use_the_same_names_as_the_cards(filename, name):
    html = (WEB / filename).read_text(encoding="utf-8")
    assert f"<title>{name} · RUCAI</title>" in html
    assert re.search(rf'<h2\b[^>]*>{name}</h2>', html)
    assert re.search(rf'<h1>(?:RUCAI / )?{name}\b', html)


@pytest.mark.parametrize("filename", ["artikeltest.html", "interviewtest.html"])
def test_tools_use_local_gaudi_branding_and_accessible_decoration(filename):
    html = (WEB / filename).read_text(encoding="utf-8")
    assert 'class="tool-header"' in html
    assert 'class="gate-logo" src="/logo/rucai-logo.svg"' in html
    assert '--g-serif: "Iowan Old Style"' in html
    assert '@media (prefers-reduced-motion: reduce)' in html
    assert ':focus-visible' in html
    decorations = re.findall(r'<svg\b[^>]*class="(?:mosaic|tool-wave)"[^>]*>', html)
    assert decorations
    assert all('aria-hidden="true"' in decoration for decoration in decorations)


def test_tekstprisme_analysis_guide_is_collapsed_without_hiding_the_controls():
    html = (WEB / "artikeltest.html").read_text(encoding="utf-8")
    guide = re.search(r'<details class="analysis-guide">(.*?)</details>', html, re.S)
    assert guide is not None
    assert '<summary>Sådan læses artiklerne</summary>' in guide.group(1)
    assert not re.search(r'<(?:input|textarea|button|select)\b', guide.group(1))


def test_article_upload_guidance_uses_retriever_name():
    html = (WEB / "artikeltest.html").read_text(encoding="utf-8")
    assert "gemt fra browseren eller Retriever" in html
    assert "Infomedia" not in html
