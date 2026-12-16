from app.main import _detect_message_language, _effective_language, _normalize_language


def test_effective_language_prefers_answer_override():
    assert _effective_language("da", "en") == "en"
    assert _effective_language("en", "da") == "da"


def test_effective_language_falls_back_to_ui_language():
    assert _effective_language("en", None) == "en"
    assert _effective_language("da", None) == "da"


def test_effective_language_default_is_danish():
    assert _effective_language(None, None) == "da"
    assert _effective_language("xx", "yy") == "da"  # type: ignore[arg-type]


def test_normalize_language():
    assert _normalize_language("en") == "en"
    assert _normalize_language("da") == "da"
    assert _normalize_language(None) == "da"


def test_detect_message_language_short_danish_query():
    assert _detect_message_language("Hvad siger Henriksen teksten?") == "da"


def test_an_english_question_with_i_in_it_is_english():
    # " i " is Danish "in" and English "I"; it once made this one Danish.
    assert _detect_message_language("Can you give me feedback on my argument? Do I use the texts correctly?") == "en"
    assert _detect_message_language("Why do people share misinformation, according to the texts?") == "en"
    assert _detect_message_language("What do Altay et al. argue?") == "en"
    assert _detect_message_language("Feedback please") == "en"


def test_danish_questions_stay_danish():
    assert _detect_message_language("Hvad er forskellen på misinformation og disinformation ifølge teksterne?") == "da"
    assert _detect_message_language("Kan du give mig feedback?") == "da"
    assert _detect_message_language("Giv mig et eksempel") == "da"
    assert _detect_message_language("Hvordan måler Guess og Lyons eksponering?") == "da"


def test_a_danish_name_does_not_make_an_english_question_danish():
    assert _detect_message_language("What does Bjørnstad argue about the texts?") == "en"
    assert _detect_message_language("") is None
