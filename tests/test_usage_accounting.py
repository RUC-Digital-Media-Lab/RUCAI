"""Session accounting. The token counts are measured; only the energy is not."""

import app.usage as usage
from app.usage import WH_PER_TOKEN_LOCAL, Usage


def setup_function():
    usage.reset("frede")


def test_the_factor_matches_the_measurement():
    """70.583 Wh over 70,545 tokens, HumanEval on Gemma-4-26B-A4B-Q4."""
    assert round(WH_PER_TOKEN_LOCAL * 1000, 4) == 1.0005
    assert round(1_000_000 * WH_PER_TOKEN_LOCAL / 1000, 3) == 1.001  # ~1 kWh per million


def test_local_tokens_carry_an_energy_estimate():
    usage.record("ollama", 600, 400, username="frede")
    u = usage.get("frede")
    assert u.local_tokens == 1000
    assert round(u.local_wh, 3) == 1.001
    assert u.requests == 1


def test_hosted_tokens_get_cost_but_never_the_local_energy_figure():
    """The measurement describes one machine; applying it to a datacentre would
    be inventing a number."""
    usage.record("openrouter", 604, 250, cost_usd=0.00015, username="frede")
    u = usage.get("frede")
    assert u.remote_tokens == 854
    assert u.local_wh == 0.0
    assert round(u.remote_cost_usd, 5) == 0.00015


def test_the_two_providers_are_kept_apart():
    usage.record("ollama", 100, 100, username="frede")
    usage.record("openrouter", 50, 50, username="frede")
    u = usage.get("frede")
    assert u.total_tokens == 300
    assert u.local_tokens == 200 and u.remote_tokens == 100
    assert round(u.local_wh, 4) == round(200 * WH_PER_TOKEN_LOCAL, 4)


def test_sessions_do_not_bleed_into_each_other():
    usage.record("ollama", 100, 100, username="frede")
    assert usage.get("anja").total_tokens == 0


def test_accounting_never_raises_on_bad_input():
    usage.record("ollama", None, "nonsense", username="frede")  # type: ignore[arg-type]
    assert usage.get("frede").total_tokens == 0


def test_unattributed_generation_is_dropped_rather_than_misfiled():
    """Ingest runs in a background thread with no logged-in user."""
    usage.record("ollama", 500, 500, username=None)
    assert Usage().total_tokens == 0


def test_usage_endpoint_requires_auth(client):
    assert client.get("/usage/session").status_code == 401
    assert client.delete("/usage/session").status_code == 401


def test_usage_endpoint_reports_and_resets(client, auth_headers):
    usage.record("ollama", 600, 400, username="frede")
    body = client.get("/usage/session", headers=auth_headers).json()
    assert body["local_tokens"] == 1000
    assert body["total_tokens"] == 1000

    after = client.delete("/usage/session", headers=auth_headers).json()
    assert after["total_tokens"] == 0


def test_the_request_is_attributed_without_an_explicit_username(client, auth_headers, monkeypatch):
    """Regression: attribution used to be set in the auth dependency, where a
    ContextVar lives in its own worker-thread context and is gone by the time
    the endpoint runs. Every generation was then recorded against nobody."""
    import app.main as main

    monkeypatch.setattr(
        main, "_active_course_for_request", lambda username: {"id": 5, "title": "K", "description": ""}
    )
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")

    def fake_generate(prompt, settings, max_tokens=None):
        # Exactly as llm.py does it: no username in hand, only the context.
        usage.record("ollama", 100, 50)
        return "svar"

    monkeypatch.setattr(main, "generate_answer", fake_generate)
    monkeypatch.setattr(main, "create_sparring_conversation", lambda *a, **k: 1)
    monkeypatch.setattr(main, "add_sparring_messages", lambda *a, **k: None)
    monkeypatch.setattr(main, "get_sparring_conversation", lambda *a, **k: [])

    resp = client.post("/course/sparring", json={"message": "Hej"}, headers=auth_headers)
    assert resp.status_code == 200
    assert usage.get("frede").local_tokens == 150, "the tokens must land on the logged-in user"


def test_an_unauthenticated_request_attributes_to_nobody(client):
    client.get("/health")
    usage.record("ollama", 999, 999)
    assert usage.get("").total_tokens == 0


def test_ollama_streams_and_reports_the_models_own_count(monkeypatch):
    """The streamed pieces drive the live counter; the final chunk carries the
    real token count, which is what gets recorded."""
    import json as _json

    import app.llm as llm

    chunks = [
        _json.dumps({"response": "Hej"}),
        _json.dumps({"response": " med"}),
        _json.dumps({"response": " dig"}),
        _json.dumps({"done": True, "prompt_eval_count": 40, "eval_count": 3}),
    ]

    class FakeStream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self):
            return iter(chunks)

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, *a, **k):
            return FakeStream()

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    usage.current_user.set("frede")
    monkeypatch.setattr(usage, "_persist", lambda *a, **k: None)

    from app.config import Settings
    from pathlib import Path

    settings = Settings(
        data_root=Path("/tmp"), upload_root=Path("/tmp"), db_host="h", db_port=5432,
        db_name="d", db_user="u", db_password="p", ollama_base_url="http://x",
        embed_model="bge-m3", chat_model="gemma4:12b", auth_username="a",
        auth_password="b", auth_users_file=Path("/tmp/u.json"), auth_ttl_seconds=1,
    )
    text = llm._generate_ollama("Hej", settings, "gemma4:12b")
    assert text == "Hej med dig"
    u = usage.get("frede")
    assert u.local_input_tokens == 40
    assert u.local_output_tokens == 3, "the model's count, not the chunk count"


def test_progress_clears_when_generation_ends():
    who = usage.begin("frede")
    usage.tick(who, 12)
    assert usage.progress("frede")["output_tokens"] == 12
    usage.end(who)
    assert usage.progress("frede") is None


def test_runtime_and_phone_equivalent_accumulate():
    usage.record("ollama", 2000, 1285, username="frede", seconds=12.4, persist=False)
    u = usage.get("frede")
    d = u.as_dict()
    assert d["seconds"] == 12.4
    assert d["local_wh"] == round(3285 * WH_PER_TOKEN_LOCAL, 4)
    # 3.29 Wh against a 15 Wh battery is a fifth of a charge.
    assert round(d["phone_charges"] * 100) == 22


def test_the_bar_shows_one_average_as_a_share_of_a_phone_charge():
    """A range from the least to the most efficient benchmark run spans
    fourteen times; a teacher asked for one figure, said to be an average."""
    from pathlib import Path

    for page, words in (("teacher", "gennemsnitsværdier"), ("student", "gennemsnitsværdier")):
        html = Path(f"app/web/{page}.html").read_text(encoding="utf-8")
        assert 'href="https://ml.energy/leaderboard/"' in html
        assert "average_phone_charges" in html, "the figure combines the local model and SDU"
        assert words in html and "The figures are averages" in html
        assert "u.phone_charges" not in html, "not the old local-only figure"


def test_the_average_adds_sdus_benchmark_mean_to_the_local_measurement():
    from app.usage import SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN, energy_summary

    assert len(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN) == 11
    mean = sum(SDU_REFERENCE_RUNS_J_PER_OUTPUT_TOKEN) / 11
    e = energy_summary(1.5, 3600)
    assert e["average_wh"] == round(1.5 + mean, 4)
    assert e["average_phone_charges"] == round((1.5 + mean) / 15, 4)
    assert energy_summary(0, 0) == {"average_wh": 0.0, "average_phone_charges": 0.0}


def test_two_generations_add_their_seconds_together():
    usage.record("ollama", 10, 10, username="frede", seconds=3.0, persist=False)
    usage.record("openrouter", 10, 10, username="frede", seconds=1.5, persist=False)
    assert usage.get("frede").as_dict()["seconds"] == 4.5


def test_a_student_page_counts_on_the_student_even_beside_a_teacher_login(client, auth_headers, monkeypatch):
    """A teacher who opens a window as a student, or in the preview, has both
    cookies in the browser. The student's questions and bar belong to the
    student session, not to the teacher."""
    import app.main as main
    from app.auth import create_student_session, load_settings

    teacher_cookie = client.post("/auth/login", json={"username": "frede", "password": "secret"}).cookies.get(main.SESSION_COOKIE)
    student_token = create_student_session(88, load_settings())
    usage.record("ollama", 500, 500, username="frede")

    client.cookies.set(main.SESSION_COOKIE, teacher_cookie)
    client.cookies.set(main.STUDENT_COOKIE, student_token)
    monkeypatch.setattr(main, "get_bot_instance_by_id", lambda c, iid: {"id": iid, "is_active": True})

    bar = client.get("/student/usage").json()
    assert bar["total_tokens"] == 0, "the student's bar must not show the teacher's usage"
    # And the teacher's own bar is still the teacher's.
    assert client.get("/usage/session").json()["total_tokens"] == 1000


def test_a_teacher_page_counts_on_the_teacher_beside_a_student_cookie(client, monkeypatch):
    import app.main as main
    from app.auth import create_student_session, load_settings

    teacher_cookie = client.post("/auth/login", json={"username": "frede", "password": "secret"}).cookies.get(main.SESSION_COOKIE)
    client.cookies.set(main.SESSION_COOKIE, teacher_cookie)
    client.cookies.set(main.STUDENT_COOKIE, create_student_session(88, load_settings()))
    monkeypatch.setattr(main, "_active_course_for_request", lambda u: {"id": 5, "title": "K", "description": ""})
    monkeypatch.setattr(main, "get_course_prompt", lambda conn, cid: "")
    monkeypatch.setattr(main, "generate_answer", lambda p, s, max_tokens=None: usage.record("ollama", 70, 30) or "svar")
    monkeypatch.setattr(main, "create_sparring_conversation", lambda *a, **k: 1)
    monkeypatch.setattr(main, "add_sparring_messages", lambda *a, **k: None)

    before = usage.get("frede").local_tokens
    assert client.post("/course/sparring", json={"message": "Hej"}).status_code == 200
    assert usage.get("frede").local_tokens == before + 100
