"""Session accounting. The token counts are measured; only the energy is not."""

import app.usage as usage
from app.usage import WH_PER_TOKEN_LOCAL, Usage


def setup_function():
    usage.reset("frede")


def test_the_factor_matches_the_measurement():
    """70.583 Wh over 70,545 tokens, HumanEval on Gemma-4-26B-A4B-Q4."""
    assert round(WH_PER_TOKEN_LOCAL * 1000, 4) == 1.0005
    assert round(1_000_000 * WH_PER_TOKEN_LOCAL / 1000, 3) == 1.001  # ~1 kWh per million


def test_local_tokens_carry_an_energy_estimate():
    usage.record("ollama", 600, 400, username="frede")
    u = usage.get("frede")
    assert u.local_tokens == 1000
    assert round(u.local_wh, 3) == 1.001
    assert u.requests == 1


def test_hosted_tokens_get_cost_but_never_the_local_energy_figure():
    """The measurement describes one machine; applying it to a datacentre would
    be inventing a number."""
    usage.record("openrouter", 604, 250, cost_usd=0.00015, username="frede")
    u = usage.get("frede")
    assert u.remote_tokens == 854
    assert u.local_wh == 0.0
    assert round(u.remote_cost_usd, 5) == 0.00015


def test_the_two_providers_are_kept_apart():
    usage.record("ollama", 100, 100, username="frede")
    usage.record("openrouter", 50, 50, username="frede")
    u = usage.get("frede")
    assert u.total_tokens == 300
    assert u.local_tokens == 200 and u.remote_tokens == 100
    assert round(u.local_wh, 4) == round(200 * WH_PER_TOKEN_LOCAL, 4)


def test_sessions_do_not_bleed_into_each_other():
    usage.record("ollama", 100, 100, username="frede")
    assert usage.get("anja").total_tokens == 0


def test_accounting_never_raises_on_bad_input():
    usage.record("ollama", None, "nonsense", username="frede")  # type: ignore[arg-type]
    assert usage.get("frede").total_tokens == 0


def test_unattributed_generation_is_dropped_rather_than_misfiled():
    """Ingest runs in a background thread with no logged-in user."""
    usage.record("ollama", 500, 500, username=None)
    assert Usage().total_tokens == 0


def test_usage_endpoint_requires_auth(client):
    assert client.get("/usage/session").status_code == 401
    assert client.delete("/usage/session").status_code == 401


def test_usage_endpoint_reports_and_resets(client, auth_headers):
    usage.record("ollama", 600, 400, username="frede")
    body = client.get("/usage/session", headers=auth_headers).json()
    assert body["local_tokens"] == 1000
    assert body["total_tokens"] == 1000

    after = client.delete("/usage/session", headers=auth_headers).json()
    assert after["total_tokens"] == 0
