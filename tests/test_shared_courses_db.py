"""Shared courses against a real PostgreSQL: the access rules live in SQL.

Each test run gets a throwaway database, made and dropped here. Skipped where
no local PostgreSQL with pgvector is reachable (the endpoint tests elsewhere
run without a database).
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import psycopg
import pytest

from app import db
from app.config import Settings

PG_HOST = os.getenv("TEST_PG_HOST", "localhost")
PG_PORT = int(os.getenv("TEST_PG_PORT", "5432"))
PG_USER = os.getenv("TEST_PG_USER", os.getenv("USER", "postgres"))
PG_PASSWORD = os.getenv("TEST_PG_PASSWORD", "")


def _admin_connect():
    return psycopg.connect(
        host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname="postgres", autocommit=True
    )


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    try:
        admin = _admin_connect()
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"No local PostgreSQL: {exc}")
    name = f"rucai_test_{uuid.uuid4().hex[:10]}"
    try:
        admin.execute(f"CREATE DATABASE {name};")
    except Exception as exc:  # pragma: no cover - no right to make databases here
        admin.close()
        pytest.skip(f"Cannot create a test database: {exc}")
    try:
        with psycopg.connect(
            host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname=name, autocommit=True
        ) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    except Exception as exc:  # pragma: no cover
        admin.execute(f"DROP DATABASE IF EXISTS {name};")
        admin.close()
        pytest.skip(f"No pgvector: {exc}")
    tmp = Path(tmp_path_factory.mktemp("shared"))
    s = Settings(
        data_root=tmp / "data",
        upload_root=tmp / "uploads",
        db_host=PG_HOST,
        db_port=PG_PORT,
        db_name=name,
        db_user=PG_USER,
        db_password=PG_PASSWORD,
        ollama_base_url="http://localhost:11434",
        embed_model="bge-m3",
        chat_model="gemma3",
        auth_username="legacy",
        auth_password="x",
        auth_users_file=tmp / "auth_users.json",
        auth_ttl_seconds=3600,
    )
    db.ensure_schema(s)
    # Twice: every migration must be safe to run on each start.
    db.ensure_schema(s)
    yield s
    admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE);")
    admin.close()


@pytest.fixture
def conn(settings):
    with db.get_connection(settings) as c:
        yield c
        c.rollback()


def _course(conn, owner, title="Medier og magt", kind="teaching"):
    return db.create_or_activate_course(conn, owner, title, None, kind)


def _invite_and_join(conn, course_id, owner, teacher):
    inv = db.create_course_invitation(conn, course_id, owner)
    assert db.accept_course_invitation(conn, inv["token"], teacher)["state"] == "joined"
    return inv


def _window(conn, owner, course_id, code=None):
    return db.create_bot_instance(
        conn, owner, course_id, "Vindue", code or uuid.uuid4().hex[:8], "hash", "ed", "lock", "eff",
        password_encrypted="secret",
    )


def test_a_stranger_cannot_open_the_course(conn):
    course = _course(conn, "anna")
    assert db.course_access_role(conn, course["id"], "anna") == "owner"
    assert db.course_access_role(conn, course["id"], "bo") is None
    assert db.set_active_course_by_id(conn, "bo", course["id"]) is None
    assert db.update_course_info(conn, "bo", course["id"], "Kapret", None) is None
    assert all(c["id"] != course["id"] for c in db.list_courses(conn, "bo"))


def test_an_accepted_invitation_shares_the_course(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")

    assert db.course_access_role(conn, course["id"], "bo") == "teacher"
    listed = {c["id"]: c for c in db.list_courses(conn, "bo")}
    assert listed[course["id"]]["role"] == "teacher"
    assert listed[course["id"]]["member_count"] == 1
    assert {m["username"]: m["role"] for m in db.list_course_members(conn, course["id"])} == {
        "anna": "owner",
        "bo": "teacher",
    }
    # Both may edit it.
    assert db.update_course_info(conn, "bo", course["id"], "Medier og magt E26", "ny")["title"] == "Medier og magt E26"


def test_each_teacher_has_their_own_active_course(conn):
    shared = _course(conn, "anna", "Delt")
    _invite_and_join(conn, shared["id"], "anna", "bo")
    own = _course(conn, "bo", "Bos eget")  # bo now has their own course open

    assert db.get_active_course(conn, "bo")["id"] == own["id"]
    opened = db.set_active_course_by_id(conn, "bo", shared["id"])
    assert opened["id"] == shared["id"] and opened["role"] == "teacher"
    assert db.get_active_course(conn, "bo")["id"] == shared["id"]
    # Anna's choice is untouched by Bo's.
    assert db.get_active_course(conn, "anna")["id"] == shared["id"]
    db.set_active_course_by_id(conn, "anna", _course(conn, "anna", "Annas andet")["id"])
    assert db.get_active_course(conn, "bo")["id"] == shared["id"]
    # Back to their own: the shared one is no longer open for Bo.
    db.set_active_course_by_id(conn, "bo", own["id"])
    assert db.get_active_course(conn, "bo")["id"] == own["id"]
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM course_members WHERE username = 'bo' AND is_active;")
        assert cur.fetchone()[0] == 0


def test_an_invitation_works_once_and_not_after_it_is_withdrawn(conn):
    course = _course(conn, "anna")
    inv = _invite_and_join(conn, course["id"], "anna", "bo")
    assert db.accept_course_invitation(conn, inv["token"], "carl")["state"] == "used"
    assert db.course_access_role(conn, course["id"], "carl") is None

    other = db.create_course_invitation(conn, course["id"], "anna")
    assert [i["id"] for i in db.list_open_invitations(conn, course["id"])] == [other["id"]]
    assert db.revoke_course_invitation(conn, course["id"], other["id"])
    assert db.accept_course_invitation(conn, other["token"], "carl")["state"] == "revoked"
    assert db.list_open_invitations(conn, course["id"]) == []


def test_an_expired_or_unknown_link_says_nothing_about_the_course(conn):
    course = _course(conn, "anna", "Hemmeligt kursus")
    inv = db.create_course_invitation(conn, course["id"], "anna")
    with conn.cursor() as cur:
        cur.execute("UPDATE course_invitations SET expires_at = NOW() - INTERVAL '1 minute' WHERE id = %s;", (inv["id"],))
    assert db.preview_course_invitation(conn, inv["token"], "bo") == {"state": "expired"}
    assert db.preview_course_invitation(conn, "nonsense-token", "bo") == {"state": "not_found"}
    assert db.accept_course_invitation(conn, inv["token"], "bo")["state"] == "expired"


def test_the_owner_cannot_join_their_own_course_and_a_member_not_twice(conn):
    course = _course(conn, "anna")
    inv = db.create_course_invitation(conn, course["id"], "anna")
    assert db.accept_course_invitation(conn, inv["token"], "anna")["state"] == "own_course"
    _invite_and_join(conn, course["id"], "anna", "bo")
    again = db.create_course_invitation(conn, course["id"], "anna")
    assert db.accept_course_invitation(conn, again["token"], "bo")["state"] == "already_member"
    # Not used up: it can still bring someone else in.
    assert db.accept_course_invitation(conn, again["token"], "carl")["state"] == "joined"


def test_co_teachers_reach_the_windows_and_their_passwords(conn):
    course = _course(conn, "anna")
    window = _window(conn, "anna", course["id"])
    assert db.get_bot_instance_for_owner(conn, window["id"], "bo") is None
    assert db.get_bot_instance_password(conn, window["id"], "bo") == (False, None)

    _invite_and_join(conn, course["id"], "anna", "bo")
    assert db.get_bot_instance_for_owner(conn, window["id"], "bo")["id"] == window["id"]
    assert db.get_bot_instance_password(conn, window["id"], "bo") == (True, "secret")
    assert window["id"] in {w["id"] for w in db.list_bot_instances_for_owner(conn, "bo")}
    assert window["id"] in db.instance_ids_with_saved_password(conn, "bo")
    assert db.set_bot_instance_status(conn, window["id"], "bo", False)["is_active"] is False
    assert db.set_instance_opening_hours(conn, window["id"], "bo", None)

    # A window Bo publishes is the course's: Anna sees it too.
    bos = _window(conn, "bo", course["id"])
    assert bos["id"] in {w["id"] for w in db.list_bot_instances_for_owner(conn, "anna")}

    db.remove_course_member(conn, course["id"], "bo")
    assert db.get_bot_instance_for_owner(conn, window["id"], "bo") is None
    assert db.get_bot_instance_for_owner(conn, bos["id"], "anna") is not None
    assert not db.delete_bot_instance(conn, bos["id"], "bo")


def test_teacher_conversations_stay_private_on_a_shared_course(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    cid = course["id"]
    annas = db.create_chat_conversation(conn, cid, "Annas spørgsmål", owner_username="anna")
    db.insert_chat_message(conn, cid, "user", "hemmeligt", annas)
    bos = db.create_sparring_conversation(conn, cid, "Bos idé", owner_username="bo")

    assert [c["id"] for c in db.list_chat_conversations(conn, cid, owner_username="bo")] == []
    assert db.get_chat_conversation(conn, cid, annas, owner_username="bo") is None
    assert not db.rename_chat_conversation(conn, cid, annas, "x", owner_username="bo")
    assert not db.delete_chat_conversation(conn, cid, annas, owner_username="bo")
    assert db.list_chat_messages_for_course(conn, cid, owner_username="bo") == []
    assert db.delete_chat_messages_for_course(conn, cid, owner_username="bo") == 0
    assert [m["content"] for m in db.list_chat_messages_for_course(conn, cid, owner_username="anna")] == ["hemmeligt"]
    assert db.get_sparring_conversation(conn, cid, bos, owner_username="anna") is None
    assert [c["id"] for c in db.list_sparring_conversations(conn, cid, owner_username="bo")] == [bos]

    # Leaving the course takes Bo's own conversations with them.
    db.remove_course_member(conn, cid, "bo")
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM sparring_conversations WHERE id = %s;", (bos,))
        assert cur.fetchone()[0] == 0


def test_existing_conversations_are_given_to_the_course_owner(settings):
    with db.get_connection(settings) as conn:
        course = _course(conn, "dora")
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_conversations (course_id, title) VALUES (%s, 'gammel') RETURNING id;",
                (course["id"],),
            )
            old = cur.fetchone()[0]
        conn.commit()
    db.ensure_schema(settings)
    with db.get_connection(settings) as conn:
        assert db.get_chat_conversation(conn, course["id"], old, owner_username="dora") == []
        with conn.cursor() as cur:
            cur.execute("DELETE FROM courses WHERE id = %s;", (course["id"],))
        conn.commit()


def test_handing_over_keeps_both_teachers_on_the_course(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    db.set_active_course_by_id(conn, "bo", course["id"])
    assert not db.transfer_course_ownership(conn, course["id"], "anna", "carl")
    assert not db.transfer_course_ownership(conn, course["id"], "bo", "anna")

    assert db.transfer_course_ownership(conn, course["id"], "anna", "bo")
    assert db.course_access_role(conn, course["id"], "bo") == "owner"
    assert db.course_access_role(conn, course["id"], "anna") == "teacher"
    # Both still have it open.
    assert db.get_active_course(conn, "bo")["role"] == "owner"
    assert db.get_active_course(conn, "anna")["id"] == course["id"]
    assert db.get_active_course(conn, "anna")["role"] == "teacher"
    assert db.shared_courses_owned(conn, "bo")[0]["id"] == course["id"]
    assert db.shared_courses_owned(conn, "anna") == []


def test_a_shared_course_keeps_its_kind(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    updated = db.update_course_meta(conn, "anna", course["id"], 2026, "autumn", "supervision")
    assert updated["workspace_type"] == "teaching"
    assert updated["term_year"] == 2026


def test_deleting_my_data_spares_colleagues(conn):
    annas = _course(conn, "anna", "Annas")
    _invite_and_join(conn, annas["id"], "anna", "bo")
    bos_window = _window(conn, "bo", annas["id"])
    annas_chat = db.create_chat_conversation(conn, annas["id"], "a", owner_username="anna")
    bos_chat = db.create_chat_conversation(conn, annas["id"], "b", owner_username="bo")

    # Bo wipes their conversations: Anna's stay.
    db.delete_user_conversations(conn, "bo")
    assert db.get_chat_conversation(conn, annas["id"], annas_chat, owner_username="anna") == []
    assert db.get_chat_conversation(conn, annas["id"], bos_chat, owner_username="bo") is None

    # Bo deletes everything: Anna's course and the window Bo made on it stay.
    db.delete_user_content(conn, "bo")
    assert db.course_access_role(conn, annas["id"], "anna") == "owner"
    assert db.course_access_role(conn, annas["id"], "bo") is None
    assert db.get_bot_instance_for_owner(conn, bos_window["id"], "anna") is not None
    counts = db.summarise_user_content(conn, "anna")
    assert counts["courses"] >= 1 and counts["chat_conversations"] == 1


# --- Opslagstavlen ----------------------------------------------------------

from app import board  # noqa: E402


def test_the_board_starts_with_general_and_takes_new_channels(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    board.ensure_general_channel(conn, course["id"], "anna")
    board.ensure_general_channel(conn, course["id"], "bo")  # twice is still one
    assert [c["name"] for c in board.list_channels(conn, course["id"], "bo")] == ["generelt"]

    assert board.channel_name("  #Eksamen, juni ") == "eksamen-juni"
    made = board.create_channel(conn, course["id"], "bo", board.channel_name("Eksamen juni"))
    assert made["name"] == "eksamen-juni"
    assert board.create_channel(conn, course["id"], "anna", "Eksamen-Juni") is None
    assert [c["name"] for c in board.list_channels(conn, course["id"], "anna")] == ["generelt", "eksamen-juni"]

    general = board.list_channels(conn, course["id"], "anna")[0]["id"]
    assert board.delete_channel(conn, course["id"], general, "anna", is_owner=True) == "general"
    # Bo made it, so Bo or the owner may delete it; another co-teacher not.
    _invite_and_join(conn, course["id"], "anna", "carl")
    assert board.delete_channel(conn, course["id"], made["id"], "carl", is_owner=False) == "not_allowed"
    assert board.delete_channel(conn, course["id"], made["id"], "anna", is_owner=True) == "deleted"


def test_posts_unread_and_read(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    board.ensure_general_channel(conn, course["id"], "anna")
    ch = board.list_channels(conn, course["id"], "anna")[0]["id"]

    first = board.create_post(conn, course["id"], ch, "anna", "Husk at kursusgang 3 er flyttet.")
    second = board.create_post(conn, course["id"], ch, "anna", "Og lokalet er 43.2-07.")
    # Anna's own posts are read by Anna, unread for Bo.
    assert board.list_channels(conn, course["id"], "anna")[0]["unread"] == 0
    assert board.list_channels(conn, course["id"], "bo")[0]["unread"] == 2
    assert board.unread_by_course(conn, "bo") == {course["id"]: 2}

    posts = board.list_posts(conn, course["id"], ch)
    assert [p["id"] for p in posts] == [first["id"], second["id"]]
    assert [p["id"] for p in board.list_posts(conn, course["id"], ch, after_id=first["id"])] == [second["id"]]
    board.mark_read(conn, "bo", ch, second["id"])
    board.mark_read(conn, "bo", ch, first["id"])  # never moves back
    assert board.unread_by_course(conn, "bo") == {}


def test_only_the_author_edits_and_the_owner_may_also_delete(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    _invite_and_join(conn, course["id"], "anna", "carl")
    board.ensure_general_channel(conn, course["id"], "anna")
    ch = board.list_channels(conn, course["id"], "anna")[0]["id"]
    post = board.create_post(conn, course["id"], ch, "bo", "Bos note")

    assert board.edit_post(conn, course["id"], post["id"], "anna", "kapret") == "not_allowed"
    assert board.edit_post(conn, course["id"], post["id"], "bo", "Bos rettede note") == "edited"
    assert board.list_posts(conn, course["id"], ch)[0]["edited_at"] is not None
    assert board.set_pinned(conn, course["id"], post["id"], True)
    assert [p["id"] for p in board.list_pinned(conn, course["id"], ch)] == [post["id"]]
    assert board.delete_post(conn, course["id"], post["id"], "carl", is_owner=False) == "not_allowed"
    assert board.delete_post(conn, course["id"], post["id"], "anna", is_owner=True) == "deleted"


def test_another_course_cannot_reach_the_board(conn):
    annas = _course(conn, "anna")
    other = _course(conn, "dora", "Doras kursus")
    board.ensure_general_channel(conn, annas["id"], "anna")
    ch = board.list_channels(conn, annas["id"], "anna")[0]["id"]
    post = board.create_post(conn, annas["id"], ch, "anna", "kun for os")

    # Dora, with her own course open, asks for Anna's channel and post.
    assert board.list_posts(conn, other["id"], ch) is None
    assert board.create_post(conn, other["id"], ch, "dora", "hej") is None
    assert board.edit_post(conn, other["id"], post["id"], "anna", "x") == "not_found"
    assert board.delete_post(conn, other["id"], post["id"], "dora", is_owner=True) == "not_found"
    assert not board.set_pinned(conn, other["id"], post["id"], True)
    assert board.list_pinned(conn, other["id"], ch) == []
    assert board.unread_by_course(conn, "dora") == {}


def test_deleting_all_my_data_takes_my_posts_but_not_colleagues(conn):
    course = _course(conn, "anna")
    _invite_and_join(conn, course["id"], "anna", "bo")
    board.ensure_general_channel(conn, course["id"], "anna")
    ch = board.list_channels(conn, course["id"], "anna")[0]["id"]
    board.create_post(conn, course["id"], ch, "anna", "Annas")
    board.create_post(conn, course["id"], ch, "bo", "Bos")
    db.delete_user_content(conn, "bo")
    assert [p["body"] for p in board.list_posts(conn, course["id"], ch)] == ["Annas"]
