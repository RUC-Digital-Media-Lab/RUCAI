"""Two students in one window share its login, but not their conversations.

A colleague trying a window with last year's assignments could see every
conversation in it -- and so could every student: conversations belonged to
the window. Now each browser carries a key of its own, and a conversation is
only there for the browser that started it."""

from fastapi.testclient import TestClient

import app.main as main
from app.auth import hash_password

INSTANCE = {"id": 90, "name": "W", "instance_code": "PRIV2345", "password_hash": hash_password("pw1234"),
            "is_active": True, "effective_system_prompt_snapshot": "You help."}


class Store:
    """The conversation tables, honouring the owner as the database does."""

    def __init__(self):
        self.conversations = {}   # id -> {"owner", "title", "messages"}

    def create(self, _conn, iid, title, role_id=None, *, owner_key):
        cid = len(self.conversations) + 1
        self.conversations[cid] = {"owner": owner_key, "title": title, "messages": []}
        return cid

    def _mine(self, cid, owner_key):
        c = self.conversations.get(cid)
        return c if c and c["owner"] == owner_key else None

    def get(self, _conn, iid, cid, *, owner_key):
        c = self._mine(cid, owner_key)
        return None if c is None else list(c["messages"])

    def role(self, _conn, iid, cid, *, owner_key):
        return None

    def listing(self, _conn, iid, *, owner_key):
        return [{"id": k, "title": c["title"], "updated_at": None, "message_count": len(c["messages"]), "role_id": None}
                for k, c in self.conversations.items() if c["owner"] == owner_key]

    def rename(self, _conn, iid, cid, title, *, owner_key):
        c = self._mine(cid, owner_key)
        if c:
            c["title"] = title
        return bool(c)

    def delete(self, _conn, iid, cid, *, owner_key):
        return self.conversations.pop(cid) is not None if self._mine(cid, owner_key) else False

    def insert(self, _conn, iid, role, content, cid=None, answer_data=None):
        self.conversations[cid]["messages"].append(
            {"role": role, "content": content, **({"answer_data": answer_data} if answer_data else {})}
        )

    def history(self, _conn, iid, limit=100, *, owner_key):
        return [m for c in self.conversations.values() if c["owner"] == owner_key for m in c["messages"]]

    def clear(self, _conn, iid, *, owner_key):
        mine = [k for k, c in self.conversations.items() if c["owner"] == owner_key]
        n = sum(len(self.conversations[k]["messages"]) for k in mine)
        for k in mine:
            del self.conversations[k]
        return n


def _window(monkeypatch):
    store = Store()
    monkeypatch.setattr(main, "get_bot_instance_by_code", lambda _c, _code: INSTANCE)
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda _c, _id: INSTANCE)
    monkeypatch.setattr(main, "_window_slots", lambda conn, iid: [])
    monkeypatch.setattr(main, "list_instance_roles", lambda *a, **k: [])
    monkeypatch.setattr(main, "instance_documents", lambda settings, iid: [(1, ["text.pdf"])])
    monkeypatch.setattr(main, "search_instance_chunks", lambda *a, **k: [
        {"filename": "text.pdf", "document_id": 1, "page_start": 1, "chunk_index": 1,
         "content": "Passage.", "origin": "course", "chunk_role": "content"}])
    monkeypatch.setattr(main, "chat_with_config", lambda messages, s, c: "Answer [1]")
    for name, fn in (("create_student_conversation", store.create), ("get_student_conversation", store.get),
                     ("get_student_conversation_role", store.role), ("list_student_conversations", store.listing),
                     ("rename_student_conversation", store.rename), ("delete_student_conversation", store.delete),
                     ("insert_student_chat_message", store.insert),
                     ("list_student_chat_messages_for_instance", store.history),
                     ("delete_student_chat_messages_for_instance", store.clear)):
        monkeypatch.setattr(main, name, fn)
    return store


def _student():
    """A browser of its own: its own cookie jar, so its own key."""
    c = TestClient(main.app)
    assert c.post("/student/login", json={"instance_code": "PRIV2345", "password": "pw1234"}).status_code == 200
    return c


def test_a_classmate_cannot_see_read_continue_rename_or_delete_another_students_conversation(monkeypatch):
    store = _window(monkeypatch)
    a, b = _student(), _student()
    r = a.post("/student/chat", json={"message": "Feedback please.\n\n--- Udkast: opgave.docx ---\nMy own draft text."})
    assert r.status_code == 200, r.text
    cid = r.json()["conversation_id"]

    assert [c["id"] for c in a.get("/student/conversations").json()["conversations"]] == [cid]
    assert b.get("/student/conversations").json()["conversations"] == [], "B sees no list"
    assert b.get(f"/student/conversations/{cid}").status_code == 404, "B cannot read it"
    assert b.put(f"/student/conversations/{cid}/title", json={"title": "x"}).status_code == 404
    assert b.delete(f"/student/conversations/{cid}").status_code == 404, "B cannot delete it"
    assert b.get("/student/chat/history").json()["messages"] == [], "nor through the old history endpoint"
    assert b.delete("/student/chat/history").json()["deleted_count"] == 0

    # Writing into A's conversation id starts B's own instead of joining A's.
    r = b.post("/student/chat", json={"message": "Hello?", "conversation_id": cid})
    assert r.json()["conversation_id"] != cid
    assert len(store.conversations[cid]["messages"]) == 2, "A's conversation is untouched"
    assert "My own draft text." in a.get(f"/student/conversations/{cid}").json()["messages"][0]["content"]


def test_the_key_is_an_httponly_cookie_and_only_its_hash_is_stored(monkeypatch):
    store = _window(monkeypatch)
    a = _student()
    r = a.post("/student/chat", json={"message": "What is framing?"})
    cookie = a.cookies.get(main.STUDENT_DEVICE_COOKIE)
    assert cookie and len(cookie) >= 40
    set_cookie = [h for h in r.headers.get_list("set-cookie") if h.startswith(main.STUDENT_DEVICE_COOKIE)]
    assert set_cookie and "httponly" in set_cookie[0].lower(), "JavaScript on the page cannot read it"
    stored = store.conversations[r.json()["conversation_id"]]["owner"]
    assert stored != cookie and len(stored) == 64, "a sha256, not the key itself"


def test_the_same_browser_keeps_its_conversations_after_logging_in_again(monkeypatch):
    _window(monkeypatch)
    a = _student()
    cid = a.post("/student/chat", json={"message": "What is framing?"}).json()["conversation_id"]
    a.post("/student/logout")
    assert a.post("/student/login", json={"instance_code": "PRIV2345", "password": "pw1234"}).status_code == 200
    assert [c["id"] for c in a.get("/student/conversations").json()["conversations"]] == [cid]


def test_every_conversation_query_is_scoped_to_its_owner():
    """The database functions cannot be called without an owner, and filter on it."""
    import inspect

    import app.db as db

    for name in ("create_student_conversation", "get_student_conversation", "get_student_conversation_role",
                 "list_student_conversations", "rename_student_conversation", "delete_student_conversation",
                 "list_student_chat_messages_for_instance", "delete_student_chat_messages_for_instance"):
        fn = getattr(db, name)
        param = inspect.signature(fn).parameters["owner_key"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY and param.default is inspect.Parameter.empty, name
        assert "owner_key" in inspect.getsource(fn).split('"""')[-1], name


def test_on_a_shared_computer_a_student_can_delete_their_conversations_and_be_forgotten(monkeypatch):
    store = _window(monkeypatch)
    a, b = _student(), _student()
    mine = a.post("/student/chat", json={"message": "My question"}).json()["conversation_id"]
    theirs = b.post("/student/chat", json={"message": "Their question"}).json()["conversation_id"]
    r = a.post("/student/forget-device")
    assert r.status_code == 200 and r.json()["deleted_messages"] == 2
    assert mine not in store.conversations and theirs in store.conversations, "only A's own"
    assert a.get("/student/conversations").status_code == 401, "signed out"
    assert main.STUDENT_DEVICE_COOKIE not in a.cookies, "the next person gets a new key"


def test_a_reopened_conversation_keeps_the_links_to_its_sources(monkeypatch):
    """Reopened, an answer used to come back as bare text: its [1] no longer
    opened the passage it cites."""
    _window(monkeypatch)
    a = _student()
    cid = a.post("/student/chat", json={"message": "What is framing?"}).json()["conversation_id"]
    answer = a.get(f"/student/conversations/{cid}").json()["messages"][1]
    assert answer["role"] == "assistant"
    sources = answer["answer_data"]["sources"]
    assert answer["answer_data"]["source_count"] == len(sources) == 1
    assert sources[0]["ref"] == 1 and sources[0]["filename"] == "text.pdf"
