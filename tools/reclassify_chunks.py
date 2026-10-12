"""Re-mark every stored chunk with the current rules in app/content_roles.py.

    .venv/bin/python tools/reclassify_chunks.py            # dry run: counts and examples
    .venv/bin/python tools/reclassify_chunks.py --apply    # write the new roles
    .venv/bin/python tools/reclassify_chunks.py --undo FILE

Both the course chunks and the frozen copies in published student windows
(bot_instance_chunks) are updated: a window keeps its own copy of the texts,
so fixing the course alone would leave the students with the old roles.

No re-upload and no new embeddings: only the role column changes. Before
writing, every changed row's old role is saved to a CSV in data/, which
--undo puts back.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.content_roles import CHUNK_ROLES, classify_chunk_role  # noqa: E402
from app.db import get_connection  # noqa: E402

TABLES = ("chunks", "bot_instance_chunks")


def plan(cur) -> list[tuple[str, int, str, str]]:
    changes = []
    for table in TABLES:
        cur.execute(f"SELECT id, chunk_role, content FROM {table}")
        for row_id, old, content in cur.fetchall():
            # A group's draft is not literature, whatever its passages look
            # like; reclassifying it would put it back into every search.
            if old == "draft":
                continue
            new = classify_chunk_role(content or "")
            if new != old:
                changes.append((table, int(row_id), str(old), new))
    return changes


def write(cur, changes: list[tuple[str, int, str, str]]) -> None:
    for table in TABLES:
        rows = [(new, row_id) for t, row_id, _old, new in changes if t == table]
        cur.executemany(f"UPDATE {table} SET chunk_role = %s WHERE id = %s", rows)


def main() -> None:
    args = sys.argv[1:]
    settings = load_settings()
    with get_connection(settings) as conn, conn.cursor() as cur:
        if args[:1] == ["--undo"]:
            with open(args[1], newline="") as fh:
                rows = list(csv.DictReader(fh))
            restore = [(r["table"], int(r["id"]), r["new_role"], r["old_role"]) for r in rows]
            assert all(r[0] in TABLES and r[3] in CHUNK_ROLES for r in restore)
            write(cur, restore)
            conn.commit()
            print(f"Restored {len(restore)} roles from {args[1]}")
            return

        changes = plan(cur)
        summary = Counter((t, old, new) for t, _id, old, new in changes)
        for (table, old, new), n in sorted(summary.items()):
            print(f"{table:20} {old:>12} -> {new:<12} {n}")
        print(f"{len(changes)} rows would change" if "--apply" not in args else f"{len(changes)} rows change")
        if "--apply" not in args or not changes:
            return

        backup = Path(settings.data_root) / f"chunk_roles_before_{datetime.now():%Y%m%d-%H%M%S}.csv"
        with open(backup, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["table", "id", "old_role", "new_role"])
            out.writerows(changes)
        write(cur, changes)
        conn.commit()
        print(f"Written. Old roles saved to {backup}")


if __name__ == "__main__":
    main()
