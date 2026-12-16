import re
from pathlib import Path


TEACHER = (Path(__file__).resolve().parents[1] / "app/web/teacher.html").read_text(encoding="utf-8")


def test_library_is_in_the_shared_footer_above_the_model():
    sidebar = re.search(r'<aside\b[^>]*id="appSidebar"[^>]*>(.*?)</aside>', TEACHER, re.S).group(1)
    navigation, footer = sidebar.split('<div class="sidebar-foot">', 1)
    assert "data-open-library" not in navigation
    assert sidebar.count("data-open-library") == 1
    assert footer.index('id="sbLibrary"') < footer.index('class="sidebar-model"')
    assert 'id="sbLibraryCourse"' not in sidebar


def test_shared_library_button_keeps_both_translations_and_its_handler():
    assert re.findall(r'^\s*sbLibrary: "(.*?)",$', TEACHER, re.M) == ["Mit bibliotek", "My library"]
    assert '["sbLibrary", "sbLibrary"]' in TEACHER
    assert 'querySelectorAll("[data-open-library]")' in TEACHER
