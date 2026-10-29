"""RUCAI on a phone.

The three panes cannot stand side by side below 1100px. They used to stack,
so a phone opened on a screen of menu with the content somewhere below it,
and a student's chat sat under the list of texts. These tests hold the
pieces the mobile layout rests on; the layout itself was checked in a
browser at 375x812.
"""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "app" / "web"
TEACHER = (WEB / "teacher.html").read_text(encoding="utf-8")
STUDENT = (WEB / "student.html").read_text(encoding="utf-8")


def _media_block(html: str, query: str) -> str:
    """The CSS inside the last @media rule with this query."""
    start = html.rindex(f"@media ({query})")
    depth, i = 0, html.index("{", start)
    for j in range(i, len(html)):
        depth += {"{": 1, "}": -1}.get(html[j], 0)
        if depth == 0:
            return html[i:j]
    raise AssertionError("unclosed @media block")


def test_both_pages_scale_to_the_device():
    for html in (TEACHER, STUDENT):
        assert 'name="viewport" content="width=device-width, initial-scale=1"' in html


def test_the_teacher_sidebar_is_a_drawer_behind_a_bar():
    assert 'id="mobileBar"' in TEACHER and 'id="mobileMenuBtn"' in TEACHER
    block = _media_block(TEACHER, "max-width: 1100px")
    assert "translateX(-105%)" in block, "the drawer starts off screen"
    assert "body.menu-open .sidebar-pane" in block


def test_the_drawer_closes_when_something_in_it_is_chosen():
    assert "setMobileMenu(false)" in TEACHER
    assert 'ev.key === "Escape"' in TEACHER


def test_help_and_account_slide_in_above_the_bar():
    block = _media_block(TEACHER, "max-width: 1100px")
    bar_z = int(re.search(r"\.mobile-bar \{[^}]*z-index: (\d+)", block).group(1))
    panel_z = int(re.search(r"\.side-panel \{[^}]*z-index: (\d+)", block).group(1))
    assert panel_z > bar_z, "the bar hid the panels' own heading and close button"


def test_fields_are_16px_so_iphone_does_not_zoom():
    for html in (TEACHER, STUDENT):
        block = _media_block(html, "max-width: 700px")
        assert re.search(r"input, textarea, select \{ font-size: 16px; \}", block)


def test_the_student_sidebar_is_a_drawer_on_phones():
    """The chat fills the phone; conversations and texts slide in from the left."""
    block = _media_block(STUDENT, "max-width: 820px")
    assert "translateX(-105%)" in block, "the drawer starts off screen"
    assert "body.side-open .chat-side" in block
    assert 'id="sideOpenBtn"' in STUDENT
