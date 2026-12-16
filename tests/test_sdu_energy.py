"""The benchmark proxy must preserve counts and never become a measured total."""
import pytest

from app import usage
from app.db import summarise_usage
from app.main import _usage_totals


def test_reference_uses_output_tokens_and_joules_to_wh():
    energy = usage.sdu_energy_estimate(1000)
    assert energy['low_wh'] == pytest.approx(0.16842896553926302)
    assert energy['high_wh'] == pytest.approx(2.379316397448818)
    assert energy['measured_at_sdu'] is False
    assert energy['scope'] == 'gpu_only'
    assert usage.sdu_energy_estimate(0) is None


def test_mixed_providers_preserve_totals_without_applying_proxy_to_other_tokens():
    who = 'energy-test'
    usage.reset(who)
    try:
        usage.record('sdu', 9000, 1000, username=who, persist=False)
        usage.record('openrouter', 500, 500, username=who, persist=False)
        usage.record('ollama', 100, 100, username=who, persist=False)
        body = usage.get(who).as_dict()
        assert body['total_tokens'] == 11200
        assert body['remote_tokens'] == 11000
        assert body['sdu_input_tokens'] == 9000
        assert body['sdu_output_tokens'] == 1000
        assert body['sdu_tokens'] == 10000
        assert body['local_tokens'] == 200
        assert body['sdu_energy_estimate'] == usage.sdu_energy_estimate(1000)
        # More course input remains counted, but cannot be assigned fabricated
        # prefill energy using a benchmark's per-output-token normalization.
        usage.record('sdu', 10000, 0, username=who, persist=False)
        assert usage.get(who).as_dict()['sdu_energy_estimate'] == body['sdu_energy_estimate']
    finally:
        usage.reset(who)


def test_openrouter_alone_has_no_sdu_energy_estimate():
    assert usage.Usage(remote_input_tokens=200, remote_output_tokens=300).as_dict()['sdu_energy_estimate'] is None


def test_persistent_totals_preserve_sdu_input_and_output_after_restart():
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execute(self, *args): pass
        def fetchall(self):
            return [('sdu', 9000, 1000, 0, 2, 9), ('openrouter', 500, 500, 0.1, 1, 3), ('ollama', 100, 100, 0, 1, 2)]
    class Conn:
        def cursor(self): return Cursor()
    body = _usage_totals(summarise_usage(Conn(), 'teacher'))
    assert body['total_tokens'] == 11200
    assert body['remote_tokens'] == 11000
    assert body['sdu_input_tokens'] == 9000
    assert body['sdu_output_tokens'] == 1000
    assert body['sdu_energy_estimate'] == usage.sdu_energy_estimate(1000)
    assert body['remote_cost_usd'] == 0.1
    assert body['requests'] == 4


def test_legacy_summary_without_sdu_breakdown_is_not_guessed():
    body = _usage_totals({'remote_tokens': 1200})
    assert body['sdu_energy_estimate'] is None
    assert body['total_tokens'] == 1200
