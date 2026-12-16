import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def restart_check(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "deploy/scripts/check_restart_ready.py"
    spec = importlib.util.spec_from_file_location("restart_ready", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_settings", lambda: SimpleNamespace(data_root=tmp_path))
    monkeypatch.setattr(module.subprocess, "check_output",
                        lambda args, **kwargs: "12345" if args[0] == "systemctl" else "")
    return module


def stub_database(monkeypatch, module, *, ingests=0, analyses=0, table_exists=True):
    queries = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params=None):
            queries.append(query)
            if "to_regclass" in query:
                value = "redthread_analyses" if table_exists else None
            elif "redthread_analyses" in query:
                value = analyses
            else:
                value = ingests
            return SimpleNamespace(fetchone=lambda: (value,))

    monkeypatch.setattr(module, "get_connection", lambda settings: Connection())
    return queries


def test_active_redthread_analysis_prevents_restart(restart_check, monkeypatch, capsys):
    queries = stub_database(monkeypatch, restart_check, analyses=1)
    assert restart_check.main() == 1
    assert "1 rød-tråd-analyser" in capsys.readouterr().out
    assert any("INTERVAL '20 minutes'" in query for query in queries)


def test_restart_check_supports_servers_without_the_beta_table(restart_check, monkeypatch):
    queries = stub_database(monkeypatch, restart_check, table_exists=False)
    assert restart_check.main() == 0
    assert not any("FROM redthread_analyses" in query for query in queries)


def test_ingestion_still_prevents_restart(restart_check, monkeypatch):
    stub_database(monkeypatch, restart_check, ingests=1)
    assert restart_check.main() == 1


def test_invalid_service_pid_does_not_allow_restart(restart_check, monkeypatch):
    stub_database(monkeypatch, restart_check)
    monkeypatch.setattr(restart_check.subprocess, "check_output", lambda args, **kwargs: "0")
    assert restart_check.main() == 1
