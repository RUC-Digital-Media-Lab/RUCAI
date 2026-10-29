"""A course text the search did not find this time is still a course text.

On 2026-10-26 a class got draft feedback saying Adams & van Manen and
Schrøder et al. "could not be verified": both were in the window, but the
model was only told about the three texts the search returned for that
question, by file name.
"""

import app.main as main

SOURCES = [
    {"ref": 1, "filename": "20261022-111108-Lomborg & Kapsch 2020.pdf", "snippets": []},
]
WINDOW = {
    "Lomborg & Kapsch 2020.pdf": 'opens: "Media, Culture & Society Decoding algorithms Stine Lomborg"',
    "researching audiences.pdf": "",
    "Phenomenology.pdf": 'opens: "The SAGE Encyclopedia of Qualitative Research Methods Phenomenology"',
}


def _other_texts(prompt: str, heading: str) -> str:
    return prompt.split(heading, 1)[1].split("KILDER:", 1)[0]


def test_the_model_is_told_the_other_texts_in_the_window():
    prompt = main._build_student_prompt("Q", SOURCES, "SYSTEM", [], language="en", window_texts=WINDOW)
    block = _other_texts(prompt, "OTHER TEXTS IN THIS CHAT WINDOW")
    assert "- researching audiences.pdf\n" in block
    assert '- Phenomenology.pdf — opens: "The SAGE Encyclopedia' in block
    assert "Never call it unverifiable" in block


def test_a_text_found_this_time_is_named_with_what_identifies_it_once():
    prompt = main._build_student_prompt("Q", SOURCES, "SYSTEM", [], language="da", window_texts=WINDOW)
    assert '[1] Lomborg & Kapsch 2020.pdf — opens: "Media, Culture' in prompt
    assert "Lomborg" not in _other_texts(prompt, "ANDRE TEKSTER I DETTE CHATVINDUE").split("Et værk", 1)[0]


def test_no_block_when_every_text_was_found():
    only = {"Lomborg & Kapsch 2020.pdf": ""}
    prompt = main._build_student_prompt("Q", SOURCES, "SYSTEM", [], language="en", window_texts=only)
    assert "OTHER TEXTS IN THIS CHAT WINDOW" not in prompt
