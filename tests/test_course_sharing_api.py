"""The shared-course endpoints: who may do what, and what is said.

The SQL behind them is tested against a real database in
test_shared_courses_db.py; here the database functions are stand-ins.
"""
import json

from fastapi.testclient import TestClient

import app.main as main


def _active(monkeypatch, role="owner", kind="teaching"):
    monkeypatch.setattr(
        main,
        "_active_course_for_request",
        lambda username: {"id": 5, "title": "Medier og magt", "description": "", "role": role, "workspace_type": kind},
    )


def test_only_the_owner_makes_invitations(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    made = []
    monkeypatch.setattr(main, "create_course_invitation", lambda conn, cid, by: made.append(cid))
    resp = client.post("/course/invitations", headers=auth_headers)
    assert resp.status_code == 403
    assert made == []


def test_an_invitation_link_keeps_its_token_out_of_the_server_logs(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch)
    monkeypatch.setattr(
        main,
        "create_course_invitation",
        lambda conn, cid, by: {"id": 1, "token": "abcdefghijkl", "created_at": "x", "expires_at": "y"},
    )
    resp = client.post("/course/invitations", headers=auth_headers)
    assert resp.status_code == 200
    # In the fragment, which browsers never send to the server.
    assert resp.json()["path"] == "/#invite=abcdefghijkl"


def test_supervision_projects_are_not_shared(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, kind="supervision")
    resp = client.post("/course/invitations", headers=auth_headers)
    assert resp.status_code == 422


def test_members_are_named_but_nobody_else_is(client: TestClient, auth_headers, monkeypatch, tmp_path):
    _active(monkeypatch)
    users = [
        {"username": "frede", "full_name": "Frede Ejer"},
        {"username": "bo", "full_name": "Bo Medunderviser"},
        {"username": "carl", "full_name": "Carl Udenfor"},
    ]
    users_file = main.load_settings().auth_users_file
    users_file.write_text(json.dumps(users), encoding="utf-8")
    monkeypatch.setattr(
        main,
        "list_course_members",
        lambda conn, cid: [
            {"username": "frede", "role": "owner", "joined_at": "a"},
            {"username": "bo", "role": "teacher", "joined_at": "b"},
        ],
    )
    monkeypatch.setattr(main, "list_open_invitations", lambda conn, cid: [{"id": 3}])
    resp = client.get("/course/members", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert [m["display_name"] for m in body["members"]] == ["Frede Ejer", "Bo Medunderviser"]
    assert body["members"][0]["is_you"] is True
    assert body["invitations"] == [{"id": 3}]
    assert "Carl" not in resp.text


def test_a_co_teacher_does_not_see_the_open_invitations(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    monkeypatch.setattr(main, "list_course_members", lambda conn, cid: [])
    monkeypatch.setattr(main, "list_open_invitations", lambda conn, cid: [{"id": 3}])
    body = client.get("/course/members", headers=auth_headers).json()
    assert body["invitations"] == []
    assert body["role"] == "teacher"


def test_a_dead_link_tells_nothing_about_the_course(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "preview_course_invitation", lambda conn, token, user: {"state": "expired"})
    resp = client.post("/invitations/preview", json={"token": "abcdefghijkl"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["state"] == "expired"
    assert "course_title" not in resp.json()


def test_a_preview_names_the_course_and_its_owner(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "preview_course_invitation",
        lambda conn, token, user: {"state": "valid", "course_id": 5, "course_title": "Medier og magt", "owner_username": "anna"},
    )
    body = client.post("/invitations/preview", json={"token": "abcdefghijkl"}, headers=auth_headers).json()
    assert body == {"state": "valid", "course_id": 5, "course_title": "Medier og magt", "owner_name": "anna"}


def test_accepting_opens_the_course(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "accept_course_invitation", lambda conn, token, user: {"state": "joined", "course_id": 5})
    opened = []
    monkeypatch.setattr(
        main, "set_active_course_by_id", lambda conn, user, cid: opened.append((user, cid)) or {"id": cid, "role": "teacher"}
    )
    resp = client.post("/invitations/accept", json={"token": "abcdefghijkl"}, headers=auth_headers)
    assert resp.status_code == 200
    assert opened == [("frede", 5)]
    assert resp.json()["course"]["role"] == "teacher"


def test_a_used_link_cannot_be_accepted(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "accept_course_invitation", lambda conn, token, user: {"state": "used"})
    resp = client.post("/invitations/accept", json={"token": "abcdefghijkl"}, headers=auth_headers)
    assert resp.status_code == 410
    assert "allerede brugt" in resp.json()["detail"]


def test_only_the_owner_removes_a_co_teacher(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    assert client.delete("/course/members/bo", headers=auth_headers).status_code == 403
    _active(monkeypatch)
    removed = []
    monkeypatch.setattr(main, "remove_course_member", lambda conn, cid, user: removed.append((cid, user)) or True)
    assert client.delete("/course/members/bo", headers=auth_headers).status_code == 200
    assert removed == [(5, "bo")]


def test_the_owner_hands_over_before_leaving(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "course_access_role", lambda conn, cid, user: "owner")
    assert client.post("/course/5/leave", headers=auth_headers).status_code == 409
    monkeypatch.setattr(main, "course_access_role", lambda conn, cid, user: "teacher")
    monkeypatch.setattr(main, "remove_course_member", lambda conn, cid, user: True)
    assert client.post("/course/5/leave", headers=auth_headers).status_code == 200


def test_a_co_teacher_cannot_delete_the_course(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "course_belongs_to_owner", lambda conn, cid, user: False)
    monkeypatch.setattr(main, "course_access_role", lambda conn, cid, user: "teacher")
    resp = client.delete("/course/5", headers=auth_headers)
    assert resp.status_code == 403
    assert "ejer" in resp.json()["detail"]


def test_deleting_everything_waits_for_shared_courses_to_be_handed_on(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(main, "shared_courses_owned", lambda conn, user: [{"id": 5, "title": "Medier og magt", "member_count": 1}])
    deleted = []
    monkeypatch.setattr(main, "delete_user_content", lambda conn, user: deleted.append(user))
    resp = client.delete("/me/data?scope=all", headers=auth_headers)
    assert resp.status_code == 409
    assert "Medier og magt" in resp.json()["detail"]
    assert deleted == []


def test_handing_over_is_for_the_owner(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    assert client.post("/course/owner", json={"username": "bo"}, headers=auth_headers).status_code == 403
    _active(monkeypatch)
    monkeypatch.setattr(main, "transfer_course_ownership", lambda conn, cid, owner, new: new == "bo")
    assert client.post("/course/owner", json={"username": "bo"}, headers=auth_headers).status_code == 200
    assert client.post("/course/owner", json={"username": "carl"}, headers=auth_headers).status_code == 404


# --- Opslagstavlen ----------------------------------------------------------


def test_the_board_is_for_teaching_courses(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, kind="supervision")
    assert client.get("/board", headers=auth_headers).status_code == 404


def test_the_board_needs_a_teacher_session(client: TestClient):
    assert client.get("/board").status_code == 401
    assert client.get("/board/unread").status_code == 401
    assert client.post("/board/channels/1/posts", json={"body": "x"}).status_code == 401


def test_a_post_carries_its_authors_name(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    main.load_settings().auth_users_file.write_text(
        json.dumps([{"username": "frede", "full_name": "Frede Underviser"}]), encoding="utf-8"
    )
    seen = {}

    def fake_create(conn, course_id, channel_id, author, body):
        seen.update(course_id=course_id, channel_id=channel_id, author=author, body=body)
        return {"id": 1, "channel_id": channel_id, "author": author, "body": body, "pinned": False,
                "created_at": "x", "edited_at": None}

    monkeypatch.setattr(main.board, "create_post", fake_create)
    resp = client.post("/board/channels/4/posts", json={"body": "  Husk lokalet  "}, headers=auth_headers)
    assert resp.status_code == 200
    assert seen == {"course_id": 5, "channel_id": 4, "author": "frede", "body": "Husk lokalet"}
    assert resp.json()["post"]["author_name"] == "Frede Underviser"


def test_a_blank_post_is_refused(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch)
    assert client.post("/board/channels/4/posts", json={"body": "   "}, headers=auth_headers).status_code == 422


def test_a_co_teacher_cannot_delete_someone_elses_post(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch, role="teacher")
    seen = {}

    def fake_delete(conn, course_id, post_id, username, *, is_owner):
        seen["is_owner"] = is_owner
        return "not_allowed"

    monkeypatch.setattr(main.board, "delete_post", fake_delete)
    assert client.delete("/board/posts/9", headers=auth_headers).status_code == 403
    assert seen == {"is_owner": False}


def test_a_channel_name_is_tidied(client: TestClient, auth_headers, monkeypatch):
    _active(monkeypatch)
    made = {}
    monkeypatch.setattr(main.board, "create_channel", lambda conn, cid, user, name, block_id=None: made.update(name=name) or {"id": 2, "name": name})
    resp = client.post("/board/channels", json={"name": "#Eksamen juni"}, headers=auth_headers)
    assert resp.status_code == 200
    assert made == {"name": "eksamen-juni"}
    assert client.post("/board/channels", json={"name": "!!!"}, headers=auth_headers).status_code == 422
