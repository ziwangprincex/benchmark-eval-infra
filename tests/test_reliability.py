import asyncio
from contextlib import contextmanager
from copy import deepcopy
import json
import sqlite3

import httpx
import pytest

from benchmark_eval_infra.core.benchmarks import runtime_manifest
from benchmark_eval_infra.core.config import Grader, Model, RunRequest
from benchmark_eval_infra.core.engine import request_pause, run_worker, validate_frozen_job
from benchmark_eval_infra.core.executors import parse_judge_response
from benchmark_eval_infra.core.providers import InfraError, classify_http_error, call_model
from benchmark_eval_infra.core.service import create_runs, create_grading, dispatch, summary
from benchmark_eval_infra.core.store import Store


def make_run(store, **kwargs):
    return create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False, **kwargs))["ids"][0]


@pytest.mark.parametrize("status,error,scope", [
    (400, {"code": "content_policy_violation"}, "model_failure"),
    (422, {"code": "context_length_exceeded"}, "model_failure"),
    (400, {"type": "invalid_request_error", "message": "prompt is too long: 220000 > 200000"}, "model_failure"),
    (400, {"code": "unsupported_parameter", "message": "temperature unsupported"}, "fatal"),
    (400, {"type": "invalid_request_error", "message": "Unsupported parameter: temperature"}, "fatal"),
    (400, {"type": "invalid_request_error", "message": "unclassified input"}, "item_error"),
    (422, {}, "item_error"), (401, {}, "fatal"), (403, {}, "fatal"), (404, {}, "fatal"), (402, {}, "fatal"),
    (429, {"code": "insufficient_quota"}, "fatal"), (429, {}, "retry"), (503, {}, "retry"), (302, {}, "fatal"),
])
def test_error_scope_uses_status_and_explicit_error_type(status, error, scope):
    assert classify_http_error(httpx.Response(status, json={"error": error}))[0] == scope


async def test_unknown_400_is_not_retried_and_not_fatal(store):
    model = Model(id="api", model="m", base_url="https://gateway.test/v1", api_key_env="KEY")
    store.set_key("KEY", "test-only-key")
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "unknown request error"}})
    with pytest.raises(InfraError) as exc:
        await call_model(store, model, [{"role": "user", "content": "q"}], "job", "item", transport=httpx.MockTransport(handler))
    assert not exc.value.fatal and not exc.value.retryable
    assert len(calls) == 1


@pytest.mark.parametrize("code", ["context_length_exceeded", "content_policy_violation"])
async def test_one_rejected_sample_does_not_stop_other_samples(demo, no_launch, monkeypatch, code):
    model = Model(id="api", model="m", base_url="https://gateway.test/v1", api_key_env="KEY")
    demo.register("models", model.model_dump())
    demo.set_key("KEY", "test-only-key")
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["api"], concurrency=1, auto_score=False))["ids"][0]
    calls = []
    def handler(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        calls.append(prompt)
        if prompt == "ADD 2 3":
            return httpx.Response(400, json={"error": {"code": code}})
        _, a, b = prompt.split()
        return httpx.Response(200, json={"choices": [{"message": {"content": str(int(a)+int(b))}, "finish_reason": "stop"}]})
    async def local_call(*args, **kwargs):
        return await call_model(*args, **kwargs, transport=httpx.MockTransport(handler))
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", local_call)
    await run_worker(demo, run_id)
    assert len(calls) == 3 and demo.job(run_id)["status"] == "generated"
    assert demo.items(run_id)[0]["result"]["outcome"] == "model_failure"
    grading = create_grading(demo, run_id)
    await run_worker(demo, grading["id"])
    result = summary(demo, demo.job(grading["id"]))
    assert result["mean_score"] == pytest.approx(2/3) and not result["provisional"]
    assert len(calls) == 3


def test_query_plans_use_compound_indexes(store):
    with store.db() as db:
        queries = [
            ("SELECT seq,details FROM attempts WHERE job_id=? AND item_id=? ORDER BY seq DESC LIMIT 1", ("j", "i"), "attempts_item_seq"),
            ("SELECT * FROM attempts WHERE job_id=? ORDER BY seq DESC LIMIT 100", ("j",), "attempts_job_seq"),
            ("SELECT * FROM events WHERE job_id=? ORDER BY seq DESC LIMIT 100", ("j",), "events_job_seq"),
        ]
        for query, args, index in queries:
            plan = " ".join(str(r[3]) for r in db.execute("EXPLAIN QUERY PLAN " + query, args))
            assert index in plan and "SCAN attempts" not in plan and "TEMP B-TREE" not in plan


def test_old_database_migration_backfills_usage_once(tmp_path):
    root = tmp_path / "legacy"
    root.mkdir()
    with sqlite3.connect(root / "state.sqlite3") as db:
        db.executescript("""CREATE TABLE jobs(id TEXT PRIMARY KEY,kind TEXT,parent_id TEXT,status TEXT,config TEXT,created REAL,updated REAL,heartbeat REAL,pid INTEGER,error TEXT);
            CREATE TABLE attempts(seq INTEGER PRIMARY KEY AUTOINCREMENT,job_id TEXT,item_id TEXT,created REAL,details TEXT);""")
        db.execute("INSERT INTO attempts(job_id,item_id,created,details) VALUES('old','1',0,?)", (json.dumps({"input_tokens": 13, "output_tokens": 7}),))
    store = Store(root)
    assert store.usage("old") == {"input_tokens": 13, "output_tokens": 7, "attempts": 1}
    store.attempt("old", "2", {"input_tokens": 2, "output_tokens": 3})
    store = Store(root)
    assert store.usage("old") == {"input_tokens": 15, "output_tokens": 10, "attempts": 2}
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 2
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_overview_query_count_is_bounded_and_does_not_rescan_attempts(demo, no_launch, monkeypatch):
    for _ in range(15):
        id = make_run(demo, limit=1)
        item = demo.items(id)[0]
        demo.attempt(id, item["id"], {"input_tokens": 3, "output_tokens": 2})
    original, queries = demo.db, []
    @contextmanager
    def counted():
        with original() as db:
            db.set_trace_callback(queries.append)
            yield db
    monkeypatch.setattr(demo, "db", counted)
    result = dispatch(demo, "overview", {})
    selects = [q for q in queries if q.lstrip().upper().startswith("SELECT")]
    assert len(selects) <= 8, selects
    assert not any("FROM ATTEMPTS" in q.upper() for q in selects)
    assert len(result["jobs"]) == 15
    assert all(j["usage"]["input_tokens"] == 3 for j in result["jobs"])


def test_ui_audit_change_does_not_block_resume_and_does_not_rewrite_snapshot(demo, no_launch, monkeypatch):
    id = make_run(demo, limit=1)
    job = demo.job(id)
    original = deepcopy(job["config"])
    changed = deepcopy(runtime_manifest())
    changed["audit"]["app/streamlit_app.py"] = "changed-ui-text"
    monkeypatch.setattr("benchmark_eval_infra.core.engine.runtime_manifest", lambda: changed)
    validate_frozen_job(demo, job)
    assert demo.job(id)["config"] == original
    legacy = deepcopy(job)
    legacy["config"]["runtime"]["core"].update(legacy["config"]["runtime"].pop("audit"))
    validate_frozen_job(demo, legacy)
    changed["core"]["core/providers.py"] = "changed-request-semantics"
    with pytest.raises(ValueError, match="core"):
        validate_frozen_job(demo, legacy)


@pytest.mark.parametrize("text", [
    '{"score":0.25,"reason":"ok"}',
    'Explanation first. {"score":0.25,"reason":"ok"} End.',
    '\x60\x60\x60json\n{"score":0.25,"reason":"literal { brace }"}\n\x60\x60\x60',
])
def test_judge_extracts_unique_valid_score(text):
    assert parse_judge_response(text, Grader(type="llm_judge", model_id="judge", instructions="score"))["score"] == .25


@pytest.mark.parametrize("text", [
    'text without json', '{"score":1} then {"score":0}', '[{"score":1}]',
    '{"score":true}', '{"score":2}', '{"score":NaN}', '{"nested":{"score":1}}',
])
def test_ambiguous_or_invalid_judge_score_is_not_guessed(text):
    with pytest.raises(InfraError):
        parse_judge_response(text, Grader(type="llm_judge", model_id="judge", instructions="score"))


async def test_judge_invalid_cached_response_is_replaced_but_candidate_never_recalled(demo, no_launch, monkeypatch):
    id = make_run(demo, limit=1)
    await run_worker(demo, id)
    generation_attempts = len(demo.history(id)["attempts"])
    job = create_grading(demo, id, {"type": "llm_judge", "model_id": "mock", "instructions": "grade", "max_response_attempts": 2})
    item = demo.items(job["id"])[0]
    original = {"text": "bad JSON", "truncated": False}
    seq = demo.attempt(job["id"], item["id"], {"status": "ok", "response": original})
    calls = []
    async def judge_call(store, model, messages, job_id, item_id, stop):
        calls.append(item_id)
        response = {"text": 'Here is the result: {"score":0.2,"reason":"low but valid"}', "truncated": False}
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", judge_call)
    await run_worker(demo, job["id"])
    assert demo.items(job["id"])[0]["result"]["score"] == .2
    assert calls == [item["id"]]
    assert len(demo.history(id)["attempts"]) == generation_attempts
    with demo.db() as db:
        assert json.loads(db.execute("SELECT details FROM attempts WHERE seq=?", (seq,)).fetchone()[0])["response"] == original
        assert db.execute("SELECT count(*) FROM judge_rejections WHERE attempt_seq=?", (seq,)).fetchone()[0] == 1


async def test_judge_budget_survives_resume_and_does_not_loop_forever(demo, no_launch, monkeypatch):
    id = make_run(demo, limit=1)
    await run_worker(demo, id)
    job = create_grading(demo, id, {"type": "llm_judge", "model_id": "mock", "instructions": "grade", "max_response_attempts": 2})
    calls = []
    async def broken(store, model, messages, job_id, item_id, stop):
        calls.append(item_id)
        response = {"text": "still invalid", "truncated": False}
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", broken)
    await run_worker(demo, job["id"])
    assert len(calls) == 2 and demo.job(job["id"])["status"] == "failed"
    await run_worker(demo, job["id"])
    assert len(calls) == 2
    assert "预算已耗尽" in demo.items(job["id"])[0]["error"]


async def test_pause_last_generation_prevents_automatic_grading(demo, no_launch, monkeypatch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=True))["ids"][0]
    async def last(store, job, task, stop):
        request_pause(store, id)
        return {"text": "5", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", last)
    await run_worker(demo, id)
    assert demo.job(id)["counts"] == {"done": 1}
    assert demo.job(id)["status"] == "paused" and len(demo.jobs()) == 1
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    assert len(demo.jobs()) == 2


async def test_pause_request_is_idempotent_and_remains_durable(demo, no_launch):
    id = make_run(demo, limit=1)
    demo.update(id, status="queued")
    request_pause(demo, id)
    request_pause(demo, id)
    assert Store(demo.root).status(id) == "pause_requested"
    await run_worker(demo, id)
    assert demo.status(id) == "paused" and demo.job(id)["counts"] == {"pending": 1}


async def test_exhausted_quota_wait_does_not_issue_write_transactions(store, monkeypatch):
    from benchmark_eval_infra.core.providers import Quota, Paused
    model = Model(id="quota", provider="mock", model="mock", concurrency=1)
    original, statements = store.db, []
    @contextmanager
    def traced():
        with original() as db:
            db.set_trace_callback(statements.append)
            yield db
    async with Quota(store, model).slot():
        monkeypatch.setattr(store, "db", traced)
        stopped = False
        async def waiter():
            async with Quota(store, model).slot(lambda: stopped):
                pytest.fail("A second slot cannot fit")
        waiting = asyncio.create_task(waiter())
        await asyncio.sleep(.35)
        stopped = True
        with pytest.raises(Paused):
            await waiting
        assert not any(q.upper().startswith(("BEGIN IMMEDIATE", "DELETE", "INSERT")) for q in statements)


async def test_unknown_request_error_keeps_other_items_running_but_result_provisional(demo, no_launch, monkeypatch):
    model = Model(id="api", model="m", base_url="https://gateway.test/v1", api_key_env="KEY")
    demo.register("models", model.model_dump())
    demo.set_key("KEY", "test-only-key")
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["api"], concurrency=1, auto_score=False))["ids"][0]
    def handler(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        if prompt == "ADD 2 3":
            return httpx.Response(422, json={"detail": "unknown validation failure"})
        _, a, b = prompt.split()
        return httpx.Response(200, json={"choices": [{"message": {"content": str(int(a)+int(b))}, "finish_reason": "stop"}]})
    async def local_call(*args, **kwargs):
        return await call_model(*args, **kwargs, transport=httpx.MockTransport(handler))
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", local_call)
    await run_worker(demo, id)
    assert demo.job(id)["counts"] == {"done": 2, "error": 1}
    assert demo.items(id)[0]["result"] is None
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    result = summary(demo, demo.job(grading["id"]))
    assert result["mean_score"] == 1 and result["provisional"] and result["expected_total"] == 3
