"""Read stored documents again with the current ingestion.

    .venv/bin/python tools/reingest_documents.py --doc 209           # dry run of one document
    .venv/bin/python tools/reingest_documents.py --all               # dry run of everything
    .venv/bin/python tools/reingest_documents.py --all --apply       # do it

A dry run reads a copy of each file and prints what the new ingestion would
make of it -- pages turned, pages read by OCR, passages by role -- without
touching the file or the database. Nothing is embedded.

--apply re-reads each document in place. Scanned pages lying on their side
have their rotation flag corrected in the file itself; the flags before are
saved to data/page_rotations_before_<time>.csv so they can be put back. The
document's passages are replaced in one transaction, so a reader sees the
old ones until the new ones are complete, and published student windows
that hold the document get the new passages too.
"""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.db import get_connection, refresh_instance_document_chunks  # noqa: E402
from app.ingest import (  # noqa: E402
    _count_page,
    detect_scan_mode,
    ingest_document,
    page_passages,
    read_pdf_pages,
)


def documents(cur, ids, course):
    sql = """
        SELECT d.id, d.course_id, d.path, d.filename,
               (SELECT scan_mode FROM ingest_jobs j WHERE j.path = d.path ORDER BY j.id DESC LIMIT 1)
        FROM documents d
    """
    if ids:
        cur.execute(sql + " WHERE d.id = ANY(%s) ORDER BY d.id", (ids,))
    elif course:
        cur.execute(sql + " WHERE d.course_id = %s ORDER BY d.id", (course,))
    else:
        cur.execute(sql + " ORDER BY d.id")
    return cur.fetchall()


def rotations(path: Path) -> list[int]:
    from pypdf import PdfReader

    return [int(p.get("/Rotate", 0) or 0) for p in PdfReader(str(path)).pages]


def dry_run(settings, doc_id, path: Path, scan_mode: str, show: int) -> dict:
    if path.suffix.lower() != ".pdf":
        return {"skipped": "not a PDF (Word documents are only regrouped)"}
    with tempfile.TemporaryDirectory(prefix="rucai-reingest-") as tmp:
        copy = Path(tmp) / path.name
        shutil.copy2(path, copy)
        raw_pages, report = read_pdf_pages(copy, settings, scan_mode)
    samples = []
    for number, raw in enumerate(raw_pages, start=1):
        passages = page_passages(raw, scan_mode)
        _count_page(report, [role for _, role in passages])
        for text, role in passages[:1]:
            if len(samples) < show:
                samples.append(f"    s.{number:<3} {role:12} {' '.join(text.split())[:150]}")
    report["samples"] = samples
    return report


def main() -> None:
    args = sys.argv[1:]
    apply = "--apply" in args
    ids = [int(a) for a in args[args.index("--doc") + 1:] if a.isdigit()] if "--doc" in args else []
    course = int(args[args.index("--course") + 1]) if "--course" in args else None
    if not (ids or course or "--all" in args):
        print(__doc__)
        return
    show = int(args[args.index("--show") + 1]) if "--show" in args else 4
    settings = load_settings()
    with get_connection(settings) as conn, conn.cursor() as cur:
        docs = documents(cur, ids, course)

    log_path = Path(settings.data_root) / f"page_rotations_before_{datetime.now():%Y%m%d-%H%M%S}.csv"
    totals = Counter()
    for doc_id, course_id, path_str, filename, scan_mode in docs:
        path = Path(path_str)
        if not path.exists():
            print(f"[{doc_id}] {filename}: file missing, skipped")
            totals["missing"] += 1
            continue
        mode = scan_mode or detect_scan_mode(path)[0]
        started = time.time()
        try:
            if not apply:
                report = dry_run(settings, doc_id, path, mode, show)
                print(f"[{doc_id}] {filename} ({mode}) {time.time() - started:.0f}s {summary(report)}")
                for line in report.get("samples", []):
                    print(line)
                continue
            before = rotations(path) if path.suffix.lower() == ".pdf" else []
            _, chunks = ingest_document(path, settings, course_id, scan_mode=mode)
            after = rotations(path) if before else []
            changed = [(i + 1, a, b) for i, (a, b) in enumerate(zip(before, after)) if a != b]
            if changed:
                new_file = not log_path.exists()
                with open(log_path, "a", newline="") as fh:
                    out = csv.writer(fh)
                    if new_file:
                        out.writerow(["document_id", "path", "page", "rotate_before", "rotate_after"])
                    out.writerows([doc_id, path_str, page, a, b] for page, a, b in changed)
            with get_connection(settings) as conn:
                windows = refresh_instance_document_chunks(conn, doc_id)
                cur = conn.cursor()
                cur.execute("SELECT ingest_report FROM documents WHERE id = %s", (doc_id,))
                stored = cur.fetchone()[0]
                conn.commit()
            totals["done"] += 1
            totals["turned"] += len(changed)
            print(f"[{doc_id}] {filename} ({mode}) {time.time() - started:.0f}s {chunks} passages, "
                  f"{len(changed)} pages turned, {windows} windows updated | {stored}")
        except Exception as exc:
            totals["failed"] += 1
            print(f"[{doc_id}] {filename} FAILED: {exc!r}")
        sys.stdout.flush()
    print("Totals:", dict(totals))
    if apply and log_path.exists():
        print(f"Rotation flags before the change: {log_path}")


def summary(report: dict) -> str:
    if "skipped" in report:
        return report["skipped"]
    return (
        f"pages={report['pages']} read={report['pages_read']} front={report['pages_front_matter']} "
        f"ref={report['pages_reference']} unreadable={report['pages_unreadable']} empty={report['pages_empty']} "
        f"turned={report['pages_turned']} ocr={report['pages_ocr']} passages={report['passages']}"
    )


if __name__ == "__main__":
    main()
