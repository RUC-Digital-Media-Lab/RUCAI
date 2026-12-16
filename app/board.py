"""Opslagstavlen: the teachers' notice board on a shared course.

A course has the channel 'generelt' and any channels its teachers add. Posts
are plain text. Every function takes the course the teacher has open and
checks that the channel or post belongs to it, so the course scope is the
authorisation check -- the caller has already checked that the teacher may
open the course.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

import psycopg

from .db import ACCESSIBLE_COURSES_SQL

GENERAL_CHANNEL = "generelt"
MAX_CHANNEL_NAME = 40
MAX_POST_CHARS = 4000
MAX_POSTS = 300


def _iso(value: object) -> object:
    return value.isoformat() if isinstance(value, datetime) else value


def channel_name(raw: str) -> str:
    """'Eksamen, juni' -> 'eksamen-juni': short, lower case, no spaces."""
    name = re.sub(r"[^\w-]+", "-", (raw or "").strip().lower().lstrip("#"), flags=re.UNICODE)
    return re.sub(r"-{2,}", "-", name).strip("-_")[:MAX_CHANNEL_NAME]


def ensure_general_channel(conn: psycopg.Connection, course_id: int, username: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO board_channels (course_id, name, is_general, created_by)
            VALUES (%s, %s, TRUE, %s)
            ON CONFLICT DO NOTHING;
            """,
            (course_id, GENERAL_CHANNEL, username),
        )


def list_channels(conn: psycopg.Connection, course_id: int, username: str) -> list[dict[str, Any]]:
    """The course's channels, 'generelt' first, each with what this teacher has not read."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT ch.id, ch.name, ch.is_general, ch.block_id, ch.created_by,
                   (SELECT count(*) FROM board_posts p
                     WHERE p.channel_id = ch.id AND p.author <> %(u)s
                       AND p.id > COALESCE(r.last_read_post_id, 0)),
                   (SELECT max(p.created_at) FROM board_posts p WHERE p.channel_id = ch.id)
            FROM board_channels ch
            LEFT JOIN board_reads r ON r.channel_id = ch.id AND r.username = %(u)s
            WHERE ch.course_id = %(c)s
            ORDER BY ch.is_general DESC, lower(ch.name);
            """,
            {"u": username, "c": course_id},
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "name": r[1],
            "is_general": r[2],
            "block_id": r[3],
            "created_by": r[4],
            "unread": int(r[5]),
            "last_post_at": _iso(r[6]),
        }
        for r in rows
    ]


def create_channel(
    conn: psycopg.Connection, course_id: int, username: str, name: str, block_id: Optional[int] = None
) -> Optional[dict[str, Any]]:
    """None when the course already has a channel by that name."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO board_channels (course_id, name, created_by, block_id)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            RETURNING id, name;
            """,
            (course_id, name, username, block_id),
        )
        row = cur.fetchone()
    return {"id": row[0], "name": row[1]} if row else None


def delete_channel(
    conn: psycopg.Connection, course_id: int, channel_id: int, username: str, *, is_owner: bool
) -> str:
    """'deleted', 'not_found', 'general' or 'not_allowed'.

    The teacher who made a channel may delete it, and so may the course's
    owner. 'generelt' stays.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT is_general, created_by FROM board_channels WHERE id = %s AND course_id = %s;",
            (channel_id, course_id),
        )
        row = cur.fetchone()
        if row is None:
            return "not_found"
        if row[0]:
            return "general"
        if not is_owner and row[1] != username:
            return "not_allowed"
        cur.execute("DELETE FROM board_channels WHERE id = %s;", (channel_id,))
    return "deleted"


def _post_row(r: tuple) -> dict[str, Any]:
    return {
        "id": r[0],
        "channel_id": r[1],
        "author": r[2],
        "body": r[3],
        "pinned": r[4],
        "created_at": _iso(r[5]),
        "edited_at": _iso(r[6]),
    }


_POST_COLUMNS = "p.id, p.channel_id, p.author, p.body, p.pinned, p.created_at, p.edited_at"


def channel_on_course(conn: psycopg.Connection, course_id: int, channel_id: int) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM board_channels WHERE id = %s AND course_id = %s;", (channel_id, course_id))
        return cur.fetchone() is not None


def list_posts(
    conn: psycopg.Connection, course_id: int, channel_id: int, after_id: int = 0
) -> Optional[list[dict[str, Any]]]:
    """The channel's latest posts, oldest first; only newer than after_id if given.

    None when the channel is not on the course.
    """
    if not channel_on_course(conn, course_id, channel_id):
        return None
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT * FROM (
                SELECT {_POST_COLUMNS} FROM board_posts p
                WHERE p.channel_id = %s AND p.id > %s
                ORDER BY p.id DESC LIMIT %s
            ) latest ORDER BY id;
            """,
            (channel_id, after_id, MAX_POSTS),
        )
        return [_post_row(r) for r in cur.fetchall()]


def list_pinned(conn: psycopg.Connection, course_id: int, channel_id: int) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT {_POST_COLUMNS} FROM board_posts p
            JOIN board_channels ch ON ch.id = p.channel_id
            WHERE p.channel_id = %s AND ch.course_id = %s AND p.pinned
            ORDER BY p.id;
            """,
            (channel_id, course_id),
        )
        return [_post_row(r) for r in cur.fetchall()]


def mark_read(conn: psycopg.Connection, username: str, channel_id: int, post_id: int) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO board_reads (username, channel_id, last_read_post_id)
            VALUES (%s, %s, %s)
            ON CONFLICT (username, channel_id)
            DO UPDATE SET last_read_post_id = GREATEST(board_reads.last_read_post_id, EXCLUDED.last_read_post_id);
            """,
            (username, channel_id, post_id),
        )


def create_post(
    conn: psycopg.Connection, course_id: int, channel_id: int, author: str, body: str
) -> Optional[dict[str, Any]]:
    if not channel_on_course(conn, course_id, channel_id):
        return None
    with conn.cursor() as cur:
        cur.execute(
            f"""
            INSERT INTO board_posts AS p (channel_id, author, body) VALUES (%s, %s, %s)
            RETURNING {_POST_COLUMNS};
            """,
            (channel_id, author, body),
        )
        post = _post_row(cur.fetchone())
    # Your own post is read.
    mark_read(conn, author, channel_id, int(post["id"]))
    return post


def _post_scope(cur, course_id: int, post_id: int) -> Optional[tuple]:
    cur.execute(
        """
        SELECT p.author FROM board_posts p
        JOIN board_channels ch ON ch.id = p.channel_id
        WHERE p.id = %s AND ch.course_id = %s;
        """,
        (post_id, course_id),
    )
    return cur.fetchone()


def edit_post(conn: psycopg.Connection, course_id: int, post_id: int, username: str, body: str) -> str:
    """'edited', 'not_found' or 'not_allowed': only the author edits a post."""
    with conn.cursor() as cur:
        row = _post_scope(cur, course_id, post_id)
        if row is None:
            return "not_found"
        if row[0] != username:
            return "not_allowed"
        cur.execute("UPDATE board_posts SET body = %s, edited_at = NOW() WHERE id = %s;", (body, post_id))
    return "edited"


def delete_post(
    conn: psycopg.Connection, course_id: int, post_id: int, username: str, *, is_owner: bool
) -> str:
    """'deleted', 'not_found' or 'not_allowed': the author, or the course's owner."""
    with conn.cursor() as cur:
        row = _post_scope(cur, course_id, post_id)
        if row is None:
            return "not_found"
        if row[0] != username and not is_owner:
            return "not_allowed"
        cur.execute("DELETE FROM board_posts WHERE id = %s;", (post_id,))
    return "deleted"


def set_pinned(conn: psycopg.Connection, course_id: int, post_id: int, pinned: bool) -> bool:
    """Any teacher on the course pins and unpins: a pin is for all of them."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE board_posts p SET pinned = %s
            FROM board_channels ch
            WHERE ch.id = p.channel_id AND p.id = %s AND ch.course_id = %s;
            """,
            (pinned, post_id, course_id),
        )
        return cur.rowcount > 0


def unread_by_course(conn: psycopg.Connection, username: str) -> dict[int, int]:
    """Posts by colleagues this teacher has not read, per course they may open."""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT ch.course_id, count(p.id)
            FROM board_channels ch
            JOIN board_posts p ON p.channel_id = ch.id
            LEFT JOIN board_reads r ON r.channel_id = ch.id AND r.username = %(u)s
            WHERE ch.course_id IN {ACCESSIBLE_COURSES_SQL}
              AND p.author <> %(u)s
              AND p.id > COALESCE(r.last_read_post_id, 0)
            GROUP BY ch.course_id;
            """,
            {"u": username},
        )
        return {int(r[0]): int(r[1]) for r in cur.fetchall()}
