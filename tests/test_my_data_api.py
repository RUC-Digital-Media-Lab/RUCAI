"""A user can see what their account holds, and erase it.

The intro page tells people their conversations can be deleted; these tests
are what makes that sentence true rather than aspirational.
"""

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main


def test_both_endpoints_require_auth(client: TestClient):
    assert client.get("/me/data").status_code == 401
    assert client.delete("/me/data").status_code == 401


def test_the_summary_reports_what_the_account_holds(client: TestClient, auth_headers, monkeypatch):
    monkeypatch.setattr(
        main, "summarise_user_content",
        lambda conn, username: {"courses": 2, "documents": 9, "instances": 1,
                                "chat_conversations": 3, "sparring_conversations": 4,
                                "student_conversations": 7},
    )
    body = client.get("/me/data", headers=auth_headers).json()
    assert body["content"]["documents"] == 9
    assert body["content"]["student_conversations"] == 7


def test_deleting_conversations_leaves_the_course_alone(client: TestClient, auth_headers, monkeypatch):
    """The lighter scope is the default: someone who wants their questions
    gone should not lose the course they spent an afternoon building."""
    touched = {}
    monkeypatch.setattr(
        main, "delete_user_conversations",
        lambda conn, username: touched.setdefault("conversations", username) and None
        or {"chat_conversations": 3, "sparring_conversations": 4, "loose_messages": 0},
    )
    monkeypatch.setattr(
        main, "delete_user_content",
        lambda conn, username: pytest_fail("courses must not be touched"),
    )

    resp = client.delete("/me/data", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["scope"] == "conversations"
    assert resp.json()["removed"]["sparring_conversations"] == 4


def pytest_fail(message):
    raise AssertionError(message)


def test_deleting_everything_also_removes_the_uploaded_files(
    client: TestClient, auth_headers, monkeypatch
):
    """Rows without files would still be a privacy failure: the PDFs are the
    material the account holder asked us to erase."""
    uploads = Path(main.load_settings().upload_root)
    for course_id in (4, 5):
        (uploads / f"course-{course_id}").mkdir(parents=True, exist_ok=True)
        (uploads / f"course-{course_id}" / "pensum.pdf").write_text("x")

    monkeypatch.setattr(
        main, "delete_user_content",
        lambda conn, username: {"courses": 2, "instances": 1, "usage_events": 12,
                                "course_ids": [4, 5]},
    )

    resp = client.delete("/me/data?scope=all", headers=auth_headers)
    assert resp.status_code == 200
    removed = resp.json()["removed"]
    assert removed["courses"] == 2
    assert removed["upload_folders"] == 2
    assert not (uploads / "course-4").exists()
    assert not (uploads / "course-5").exists()
    # course_ids is an internal detail of the delete; it must not leak out.
    assert "course_ids" not in removed


def test_a_missing_upload_folder_does_not_fail_the_delete(
    client: TestClient, auth_headers, monkeypatch
):
    """The rows are already gone by then. Reporting failure would tell the
    user their data survived, which would be the wrong kind of wrong."""
    monkeypatch.setattr(
        main, "delete_user_content",
        lambda conn, username: {"courses": 1, "instances": 0, "usage_events": 0,
                                "course_ids": [99]},
    )

    resp = client.delete("/me/data?scope=all", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["removed"]["upload_folders"] == 0


def test_an_unknown_scope_is_rejected(client: TestClient, auth_headers):
    """Anything but the two known words must not fall through to a delete."""
    assert client.delete("/me/data?scope=everything", headers=auth_headers).status_code == 422
