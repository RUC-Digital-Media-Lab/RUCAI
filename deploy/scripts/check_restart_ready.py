"""Read-only check before manually restarting RUCAI. Never restarts it."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.config import load_settings
from app.db import get_connection


def main():
    settings = load_settings()
    with get_connection(settings) as conn:
        ingests = conn.execute(
            'SELECT count(*) FROM ingest_jobs WHERE status = ANY(%s)',
            (['queued', 'running'],),
        ).fetchone()[0]
        # Rød tråd (beta): a running analysis is lost on restart. The table
        # is only there once the beta has been deployed; one that stalled for
        # 20 minutes is already dead and does not hold a restart back.
        analyses = conn.execute(
            """
            SELECT count(*) FROM redthread_analyses
            WHERE status = 'running' AND updated_at > NOW() - INTERVAL '20 minutes'
            """
        ).fetchone()[0] if conn.execute("SELECT to_regclass('redthread_analyses')").fetchone()[0] else 0
    active = 0
    # Count states only; never print uploaded filenames or personal data.
    for rel in ['interviewtest/recordings.json', 'artikeltest/meta.json']:
        path = settings.data_root / rel
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        def count(value):
            if isinstance(value, dict):
                return int(value.get('status') in ('queued', 'running')) + sum(count(v) for v in value.values())
            if isinstance(value, list):
                return sum(count(v) for v in value)
            return 0
        active += count(data)
    processes = subprocess.check_output(['ps', '-eo', 'args='], text=True)
    transcribers = sum('/tools/asr/transcribe.py' in line for line in processes.splitlines())
    pid = int(subprocess.check_output(
        ['systemctl', 'show', 'rucai-api', '-p', 'MainPID', '--value'], text=True).strip())
    if pid <= 1:
        print('Ingen gyldig rucai-api-proces. Undersøg service-status før genstart.')
        return 1
    if ingests or active or transcribers or analyses:
        print(f'VENT: {ingests} indlæsninger, {active} artikel-/interviewjob, {transcribers} transskriptionsprocesser '
              f'og {analyses} rød-tråd-analyser er aktive.')
        return 1
    print(f'Klar til manuel genstart: ingen aktive indlæsninger eller transskriberinger. Proces {pid}.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'Kontrollen kunne ikke gennemføres ({type(exc).__name__}). Genstart er ikke frigivet.')
        raise SystemExit(1)
