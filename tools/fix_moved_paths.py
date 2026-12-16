"""Point documents at their files after RUCAI moved from UCloud.

    .venv/bin/python tools/fix_moved_paths.py            # dry run
    .venv/bin/python tools/fix_moved_paths.py --apply

The earliest uploads still carry their UCloud paths
(/work/.../RUCAI/data/uploads/course-6/...), although the files moved with
the rest of data/uploads. Their text was read at the time and answers kept
working, but "Vis i teksten" could not open the page, and nothing could read
them again. A path is changed only when the file exists in the new place;
the old paths are saved to data/document_paths_before_<time>.csv.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.db import get_connection  # noqa: E402

MARKER = "/data/uploads/"


def main() -> None:
    apply = "--apply" in sys.argv
    settings = load_settings()
    uploads = Path(settings.upload_root)
    changes, unresolved = [], []
    with get_connection(settings) as conn, conn.cursor() as cur:
        cur.execute("SELECT id, path FROM documents ORDER BY id")
        for doc_id, path in cur.fetchall():
            if Path(path).exists():
                continue
            candidate = uploads / path.split(MARKER, 1)[1] if MARKER in path else None
            if candidate and candidate.exists():
                changes.append((doc_id, path, str(candidate)))
            else:
                unresolved.append((doc_id, path))
        for doc_id, old, new in changes:
            print(f"[{doc_id}] {old}\n      -> {new}")
        for doc_id, old in unresolved:
            print(f"[{doc_id}] NOT FOUND: {old}")
        print(f"{len(changes)} paths {'changed' if apply else 'would change'}, {len(unresolved)} files not found")
        if not apply or not changes:
            return
        backup = Path(settings.data_root) / f"document_paths_before_{datetime.now():%Y%m%d-%H%M%S}.csv"
        with open(backup, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["id", "old_path", "new_path"])
            out.writerows(changes)
        cur.executemany("UPDATE documents SET path = %s WHERE id = %s", [(new, i) for i, _, new in changes])
        conn.commit()
        print(f"Old paths saved to {backup}")


if __name__ == "__main__":
    main()
