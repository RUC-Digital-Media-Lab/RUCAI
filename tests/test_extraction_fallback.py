from app.ingest import RUN_TOGETHER_THRESHOLD, run_together_ratio


def _make_text(long_tokens: int, normal_tokens: int) -> str:
    parts = ["ThisIsAVeryLongRunTogetherToken" for _ in range(long_tokens)]
    parts += ["word" for _ in range(normal_tokens)]
    return " ".join(parts)


def test_clean_text_scores_near_zero():
    clean = (
        "Digital media have fundamentally changed how political, media and civil "
        "society actors communicate to their stakeholders in the hybrid media system "
        "described by the authors of this particular article."
    )
    assert run_together_ratio(clean) == 0.0


def test_run_together_text_scores_high():
    mangled = (
        "2 Ying-HsiangHuangandBenjaminCharlesGermainLee "
        "Figure1. AnoverviewoftheDigitalCollectionsExplorer,showingthecentralcomponents "
    ) * 10
    assert run_together_ratio(mangled) > RUN_TOGETHER_THRESHOLD


def test_very_short_text_is_not_judged():
    """A couple of tokens is too little signal to act on."""
    assert run_together_ratio("AnoverviewoftheDigitalCollectionsExplorer") == 0.0


def test_short_but_mangled_page_still_detected():
    """Regression: a figure-heavy page had only 16 tokens because the words were
    glued together, so a 20-token floor hid exactly the page needing the fix."""
    page = (
        "10 Ying-HsiangHuangandBenjaminCharlesGermainLee "
        "Figure7.Searchresultsfortwodifferentqueries against the collection shown here"
    )
    assert 8 <= len(page.split()) < 20
    assert run_together_ratio(page) > RUN_TOGETHER_THRESHOLD


def test_ratio_is_a_fraction_of_tokens():
    assert run_together_ratio(_make_text(long_tokens=5, normal_tokens=95)) == 0.05
    assert run_together_ratio(_make_text(long_tokens=0, normal_tokens=100)) == 0.0


def test_threshold_separates_observed_real_documents():
    """Measured on real uploads: pypdf gave 4.8% on the Cambridge PDF while the
    same page via pdfium, and every other document, sat at 0.2-0.5%."""
    assert run_together_ratio(_make_text(2, 998)) < RUN_TOGETHER_THRESHOLD  # 0.2% clean
    assert run_together_ratio(_make_text(5, 995)) < RUN_TOGETHER_THRESHOLD  # 0.5% clean
    assert run_together_ratio(_make_text(48, 952)) > RUN_TOGETHER_THRESHOLD  # 4.8% broken
