import pytest

from pathlib import Path

from app.config import Settings
from app.ingest import RUN_TOGETHER_THRESHOLD, run_together_ratio


def _settings() -> Settings:
    return Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="localhost", db_port=5432,
        db_name="t", db_user="t", db_password="t", ollama_base_url="http://localhost:11434",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="t", auth_password="p",
        auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=3600,
    )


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


def test_embedding_shrinks_instead_of_failing_the_document(monkeypatch):
    """One over-long chunk used to fail the whole upload of Altay et al. 2023."""
    import httpx

    from app.embeddings import EMBED_OVERFLOW_MARKER, embed_text

    attempts = []

    def fake_once(text, settings):
        attempts.append(len(text))
        if len(text) > 6000:
            response = httpx.Response(
                500,
                text='{"error":"the input length ' + EMBED_OVERFLOW_MARKER + '"}',
                request=httpx.Request("POST", "http://x/api/embeddings"),
            )
            raise httpx.HTTPStatusError("boom", request=response.request, response=response)
        return [0.1, 0.2]

    monkeypatch.setattr("app.embeddings._embed_once", fake_once)
    vector = embed_text("x" * 6713, _settings())
    assert vector == [0.1, 0.2]
    assert attempts[0] == 6713, "the full chunk is tried first"
    assert attempts[-1] <= 6000, "and it shrinks until the model accepts it"


def test_embedding_still_raises_other_errors(monkeypatch):
    """Only the length error is worth retrying; hiding the rest hides outages."""
    import httpx

    from app.embeddings import embed_text

    def fake_once(text, settings):
        response = httpx.Response(
            500, text="internal error", request=httpx.Request("POST", "http://x")
        )
        raise httpx.HTTPStatusError("boom", request=response.request, response=response)

    monkeypatch.setattr("app.embeddings._embed_once", fake_once)
    with pytest.raises(httpx.HTTPStatusError):
        embed_text("short text", _settings())


def test_the_newer_embed_endpoint_is_only_a_compatibility_fallback():
    """It must never be used to get around the length limit: it accepts longer
    input only by truncating it, which loses text without saying so."""
    from pathlib import Path

    source = Path("app/embeddings.py").read_text(encoding="utf-8")
    fallback = source[source.index("except httpx.HTTPStatusError"):]
    assert "status_code != 404" in fallback, "the fallback is for the old/new API split alone"
    # The word appears in the comment explaining why; what must not appear is
    # the payload key that would ask for it.
    assert '"truncate"' not in source, "truncation must not be requested in a payload"
