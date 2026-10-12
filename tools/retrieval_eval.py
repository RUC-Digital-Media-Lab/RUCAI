"""Ask the questions in tools/eval/retrieval_cases.json and check the sources.

    .venv/bin/python tools/retrieval_eval.py            # all cases
    .venv/bin/python tools/retrieval_eval.py --verbose  # with the sources of each

Runs the teacher chat's retrieval exactly as a question would, without asking
the model -- so it is quick, costs nothing and changes nothing -- and checks
the sources against what each case expects. Every case is also checked for
sources that should never reach an answer: tables of contents, colophons and
OCR gibberish. Run it before and after a change to ingestion or retrieval.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app.chat as chat  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.content_roles import looks_like_front_matter, unreadable_reason  # noqa: E402
from app.db import get_connection  # noqa: E402

CASES = Path(__file__).resolve().parent / "eval" / "retrieval_cases.json"


def _pages_of(settings, document_id) -> int:
    with get_connection(settings) as conn, conn.cursor() as cur:
        cur.execute("SELECT COALESCE(MAX(page_start), 0) FROM chunks WHERE document_id = %s", (document_id,))
        return int(cur.fetchone()[0] or 0)


def check(case: dict, contexts: list, settings) -> list[str]:
    problems = []
    if not contexts:
        return ["no sources at all"]
    names = [chat.fold_name(str(c.get("filename") or "")) for c in contexts]
    wanted = chat.fold_name(case.get("document", ""))
    if wanted:
        hits = [wanted in n for n in names]
        if case.get("only") and not all(hits):
            others = sorted({str(c.get("filename"))[:40] for c, h in zip(contexts, hits) if not h})
            problems.append(f"sources from other texts: {others}")
        if not any(hits):
            problems.append(f"no source from '{case['document']}'")
    words = case.get("words") or []
    if words and not any(w.lower() in str(c.get("content") or "").lower() for c in contexts for w in words):
        problems.append(f"none of {words} in the sources")
    if case.get("spread") and contexts:
        doc_id = contexts[0].get("document_id")
        pages = _pages_of(settings, doc_id) if doc_id else 0
        seen = [int(c.get("page_start") or 0) for c in contexts if c.get("document_id") == doc_id]
        if pages and seen:
            covered = (max(seen) - min(seen) + 1) / pages
            if covered < case["spread"]:
                problems.append(f"sources cover {covered:.0%} of the text, want {case['spread']:.0%}")
    for c in contexts:
        text = str(c.get("content") or "")
        if unreadable_reason(text):
            problems.append(f"gibberish source: {c.get('filename', '')[:30]} p{c.get('page_start')}")
        elif looks_like_front_matter(text):
            problems.append(f"front-matter source: {c.get('filename', '')[:30]} p{c.get('page_start')}")
    return problems


def main() -> None:
    verbose = "--verbose" in sys.argv
    settings = load_settings()
    chat.generate_answer = lambda prompt, settings: ""  # retrieval only
    cases = json.loads(CASES.read_text())["cases"]
    passed = 0
    for case in cases:
        result = chat.chat_response(case["q"], settings, "auto", int(case["course"]))
        problems = check(case, result["contexts"], settings)
        passed += not problems
        print(f"{'PASS' if not problems else 'FAIL'}  [{case['course']}] {case['q']}")
        for p in problems:
            print(f"        - {p}")
        if verbose:
            for c in result["contexts"]:
                print(f"          {str(c.get('filename'))[16:56]:40} p{c.get('page_start'):<4} {' '.join(str(c.get('content')).split())[:80]}")
    print(f"\n{passed} of {len(cases)} passed")


if __name__ == "__main__":
    main()
