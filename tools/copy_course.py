"""Give a user their own copy of another user's course.

    .venv/bin/python tools/copy_course.py <source_course_id> <target_username>

Everything in the database is duplicated, because each person must be free to
edit and publish without touching the others. The uploaded files are copied
too: documents.path is UNIQUE, so a copy cannot point at the original's files.

Student chats inside a published window are deliberately NOT copied: those
belong to the students who wrote them, not to the course.

Idempotent: a target who already owns a course with the same title is skipped.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.main import _generate_instance_code  # noqa: E402


def cols(cur, table, drop):
    """Column names of a table, minus the ones the caller supplies itself."""
    cur.execute(
        "select column_name from information_schema.columns"
        " where table_name = %s order by ordinal_position",
        (table,),
    )
    return [r[0] for r in cur.fetchall() if r[0] not in drop]


def copy_children(cur, table, where_col, old_val, overrides):
    """Bulk-copy child rows with INSERT ... SELECT, overriding some columns.

    Kept in SQL rather than round-tripping through Python so the pgvector
    embeddings are never converted on the client.
    """
    names = cols(cur, table, {"id"})
    selected = ", ".join("%s" if n in overrides else n for n in names)
    values = [overrides[n] for n in names if n in overrides]
    cur.execute(
        "insert into {t} ({cols}) select {sel} from {t} where {w} = %s".format(
            t=table, cols=", ".join(names), sel=selected, w=where_col
        ),
        values + [old_val],
    )
    return cur.rowcount


def copy_parent(cur, table, old_id, overrides):
    """Copy a single row, returning the new id."""
    names = cols(cur, table, {"id"} | set(overrides))
    given = list(overrides)
    cur.execute(
        "insert into {t} ({given}, {cols}) select {ph}, {cols} from {t}"
        " where id = %s returning id".format(
            t=table,
            given=", ".join(given),
            cols=", ".join(names),
            ph=", ".join(["%s"] * len(given)),
        ),
        [overrides[g] for g in given] + [old_id],
    )
    return cur.fetchone()[0]


def copy_course(cur, settings, source_course, target):
    cur.execute(
        "select id from courses where owner_username = %s and title ="
        " (select title from courses where id = %s)",
        (target, source_course),
    )
    if cur.fetchone():
        print(f"{target} har allerede kurset - springer over")
        return

    # created_at is copied as-is: these are clones, and the original date is
    # the honest one.
    new_course = copy_parent(cur, "courses", source_course, {"owner_username": target})

    new_dir = Path(settings.upload_root) / f"course-{new_course}"
    new_dir.mkdir(parents=True, exist_ok=True)
    cur.execute(
        "select id, path from documents where course_id = %s order by id", (source_course,)
    )
    docmap, n_chunks, missing = {}, 0, []
    for old_doc, old_path in cur.fetchall():
        src = Path(old_path)
        dst = new_dir / src.name
        if src.exists():
            shutil.copy2(src, dst)
        else:
            # The row survives without the file; highlighting will fail for it,
            # so name it rather than hide it.
            missing.append(src.name)
        new_doc = copy_parent(
            cur, "documents", old_doc, {"course_id": new_course, "path": str(dst)}
        )
        docmap[old_doc] = new_doc
        n_chunks += copy_children(cur, "chunks", "document_id", old_doc,
                                  {"document_id": new_doc})

    cur.execute(
        "select id from course_blocks where course_id = %s order by id", (source_course,)
    )
    blockmap = {}
    for (old_b,) in cur.fetchall():
        blockmap[old_b] = copy_parent(cur, "course_blocks", old_b, {"course_id": new_course})
    n_links = 0
    for old_b, new_b in blockmap.items():
        cur.execute("select document_id from block_documents where block_id = %s", (old_b,))
        for (old_d,) in cur.fetchall():
            if old_d in docmap:
                cur.execute(
                    "insert into block_documents (block_id, document_id) values (%s, %s)",
                    (new_b, docmap[old_d]),
                )
                n_links += 1

    n_ex = copy_children(cur, "exercises", "course_id", source_course,
                         {"course_id": new_course})
    n_pr = copy_children(cur, "course_prompts", "course_id", source_course,
                         {"course_id": new_course})

    n_msg = 0
    for conv_t, msg_t, msg_has_course in (
        ("chat_conversations", "chat_messages", True),
        ("sparring_conversations", "sparring_messages", False),
    ):
        cur.execute(f"select id from {conv_t} where course_id = %s order by id",
                    (source_course,))
        for (old_c,) in cur.fetchall():
            new_c = copy_parent(cur, conv_t, old_c, {"course_id": new_course})
            overrides = {"conversation_id": new_c}
            if msg_has_course:
                overrides["course_id"] = new_course
            n_msg += copy_children(cur, msg_t, "conversation_id", old_c, overrides)

    cur.execute(
        "select id, source_block_id from bot_instances where source_course_id = %s order by id",
        (source_course,),
    )
    n_inst = n_frozen = 0
    codes = []
    for old_i, old_blk in cur.fetchall():
        code = _generate_instance_code()
        new_i = copy_parent(
            cur, "bot_instances", old_i,
            {
                "owner_username": target,
                "source_course_id": new_course,
                "instance_code": code,
                "source_block_id": blockmap.get(old_blk),
            },
        )
        n_inst += 1
        codes.append(code)
        # The frozen chunks point back at the document they came from; that
        # pointer has to follow the copy, not the original.
        case = " ".join(f"when {o} then {n}" for o, n in docmap.items())
        names = cols(cur, "bot_instance_chunks", {"id", "instance_id", "source_document_id"})
        cur.execute(
            "insert into bot_instance_chunks (instance_id, source_document_id, {cols})"
            " select %s, case source_document_id {case} else source_document_id end,"
            " {cols} from bot_instance_chunks where instance_id = %s".format(
                cols=", ".join(names), case=case or "when -1 then -1"
            ),
            (new_i, old_i),
        )
        n_frozen += cur.rowcount

    print(
        f"{target} -> kursus {new_course} | {len(docmap)} dok, {n_chunks} chunks,"
        f" {len(blockmap)} blokke, {n_links} links, {n_ex} øvelser, {n_pr} prompts,"
        f" {n_msg} beskeder, {n_inst} vinduer ({n_frozen} frosne chunks)"
    )
    for c in codes:
        print(f"    studentervindue kode: {c}")
    if missing:
        print("    ADVARSEL, filer manglede på disken: " + ", ".join(missing))


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    source_course = int(sys.argv[1])
    target = sys.argv[2]

    settings = load_settings()
    with get_connection(settings) as conn:
        with conn.cursor() as cur:
            copy_course(cur, settings, source_course, target)
        conn.commit()
    print("færdig")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
