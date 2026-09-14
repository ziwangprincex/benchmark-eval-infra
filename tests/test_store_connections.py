"""Connection reuse must not weaken durability or correctness under concurrency."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_same_thread_reuses_one_connection(store):
    with store.db() as first:
        pass
    with store.db() as second:
        pass
    assert first is second


def test_different_threads_get_independent_connections(store):
    seen = {}

    def touch(name):
        with store.db() as db:
            db.execute("SELECT 1")
            seen[name] = db

    threads = [threading.Thread(target=touch, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(id(con) for con in seen.values())) == 4


def test_durability_pragmas_are_set_on_the_reused_connection(store):
    with store.db() as db:
        synchronous = db.execute("PRAGMA synchronous").fetchone()[0]
        journal_mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        foreign_keys = db.execute("PRAGMA foreign_keys").fetchone()[0]
    assert synchronous == 2  # FULL, not reduced to NORMAL (1) or OFF (0).
    assert journal_mode == "wal"
    assert foreign_keys == 1


def test_broken_connection_self_heals_instead_of_staying_stuck(store):
    with store.db() as db:
        db.execute("SELECT 1")
    broken = store._local.con
    broken.close()  # Simulate the connection dying underneath the Store.
    with pytest.raises(sqlite3.ProgrammingError):
        with store.db() as db:
            db.execute("SELECT 1")
    # The next call must transparently reconnect, not repeat the same failure.
    with store.db() as db:
        assert db.execute("SELECT 1").fetchone()[0] == 1
    assert store._local.con is not broken


def test_application_level_exception_rolls_back_without_discarding_connection(store):
    store.register("registry_probe", {"id": "keep-this"}) if False else None
    with store.db() as db:
        db.execute("INSERT INTO events(job_id,created,message) VALUES('probe',0,'will be rolled back')")
    kept = store._local.con
    with pytest.raises(ValueError):
        with store.db() as db:
            db.execute("INSERT INTO events(job_id,created,message) VALUES('probe',1,'also rolled back')")
            raise ValueError("application bug, not a database problem")
    assert store._local.con is kept  # Rollback succeeded; no need to reconnect.
    with store.db() as db:
        rows = db.execute("SELECT message FROM events WHERE job_id='probe'").fetchall()
    assert [r[0] for r in rows] == ["will be rolled back"]


def test_close_releases_connections_from_multiple_threads(store):
    def touch():
        with store.db() as db:
            db.execute("SELECT 1")

    threads = [threading.Thread(target=touch) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with store.db() as db:
        db.execute("SELECT 1")
    assert len(store._connections) == 4  # Main thread + three worker threads.
    store.close()
    assert store._connections == []
    assert getattr(store._local, "con", None) is None
    # Store keeps working afterwards; it just reconnects lazily.
    with store.db() as db:
        assert db.execute("SELECT 1").fetchone()[0] == 1


def test_concurrent_writers_from_many_threads_lose_no_attempts(store):
    def write_batch(worker_id):
        for i in range(50):
            store.attempt(f"job-{worker_id}", str(i), {"input_tokens": 1, "output_tokens": 1})

    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(write_batch, range(20)))
    with store.db() as db:
        total = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    assert total == 1000


def test_no_nested_or_reentrant_transaction_corruption(store):
    # Guards against a regression where reusing one connection made an
    # inner "with store.db()" silently commit an outer call's pending write
    # before the outer block had finished.
    with store.db() as outer:
        outer.execute("INSERT INTO events(job_id,created,message) VALUES('nested',0,'outer write')")
        with store.db() as inner:
            assert inner is outer
            inner.execute("SELECT 1")
    with store.db() as db:
        rows = db.execute("SELECT message FROM events WHERE job_id='nested'").fetchall()
    assert [r[0] for r in rows] == ["outer write"]


def test_swallowed_inner_failure_still_rolls_back_the_outer_write(store):
    # If an inner "with store.db()" block raises but the caller catches that
    # error instead of letting it propagate out of the outer block, the
    # outer block must still roll back rather than committing a transaction
    # that included a failed step.
    with pytest.raises(RuntimeError, match="rolled back"):
        with store.db() as outer:
            outer.execute("INSERT INTO events(job_id,created,message) VALUES('swallowed',0,'outer write')")
            try:
                with store.db() as inner:
                    inner.execute("INSERT INTO events(job_id,created,message) VALUES('swallowed',0,'inner write')")
                    raise ValueError("boom")
            except ValueError:
                pass  # swallowed on purpose: outer block still looks "successful" to itself
    with store.db() as db:
        rows = db.execute("SELECT message FROM events WHERE job_id='swallowed'").fetchall()
    assert rows == []


def test_commit_constraint_failure_rolls_back_before_connection_reuse(store):
    kept = store._local.con
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        with store.db() as db:
            db.execute("PRAGMA defer_foreign_keys=ON")
            db.execute("INSERT INTO items(job_id,id,ordinal,input) VALUES('missing','item',0,'{}')")
            db.execute("INSERT INTO events(job_id,created,message) VALUES('probe',0,'unsaved')")
    assert not kept.in_transaction
    assert store._local.con is kept
    store.event("probe", "saved later")
    assert [event["message"] for event in store.history("probe")["events"]] == ["saved later"]
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM items").fetchone()[0] == 0


@pytest.mark.parametrize("failure", [sqlite3.OperationalError("commit failed"), asyncio.CancelledError()])
@pytest.mark.parametrize("rollback_fails", [False, True])
def test_commit_failure_preserves_original_error_and_recovers(store, monkeypatch, failure, rollback_fails):
    original = store._local.con

    class FailingCommit:
        rolled_back = False

        def __getattr__(self, name):
            return getattr(original, name)

        def commit(self):
            raise failure

        def rollback(self):
            self.rolled_back = True
            if rollback_fails:
                raise sqlite3.OperationalError("rollback failed")
            original.rollback()

    broken = FailingCommit()
    store._local.con = broken
    store._connections.append(broken)
    with pytest.raises(type(failure)) as caught:
        with store.db() as db:
            db.execute("INSERT INTO events(job_id,created,message) VALUES('probe',0,'unsaved')")
    assert caught.value is failure
    assert broken.rolled_back
    assert store._local.depth == 0
    if rollback_fails:
        assert store._local.con is None
        assert broken not in store._connections
    else:
        assert store._local.con is broken
        monkeypatch.setattr(broken, "commit", original.commit)
    store.event("probe", "saved later")
    assert [event["message"] for event in store.history("probe")["events"]] == ["saved later"]


def test_saved_response_keeps_original_while_history_is_redacted(store):
    from benchmark_eval_infra.core.executors import response_record
    from benchmark_eval_infra.core.store import Store

    secret = 'sk-original-"quoted"-secret'
    store.set_key("RESPONSE_KEY", secret)
    response = {"text": secret, "tool_calls": [{"arguments": secret}], "truncated": False}
    seq = store.attempt("probe", "item", {"status": "ok", "response": response, "input_tokens": 7})
    assert secret not in json.dumps(store.history("probe"), ensure_ascii=False)
    assert store.history("probe")["attempts"][0]["details"]["response"]["text"] == "[REDACTED]"
    store.close()
    reopened = Store(store.root)
    try:
        assert response_record(reopened, "probe", "item") == {"seq": seq, "response": response}
        assert reopened.usage("probe")["attempts"] == 1
        assert reopened.usage("probe")["input_tokens"] == 7
    finally:
        reopened.close()


def test_response_and_attempt_are_saved_in_one_transaction(store):
    with store.db() as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='parsed_responses'").fetchone()
        db.execute("""CREATE TRIGGER reject_parsed_response BEFORE INSERT ON parsed_responses
            BEGIN SELECT RAISE(ABORT, 'response insert failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="response insert failed"):
        store.attempt("probe", "item", {"status": "ok", "response": {"text": "answer"}, "input_tokens": 7})
    assert store.history("probe")["attempts"] == []
    assert store.usage("probe") == {"input_tokens": 0, "output_tokens": 0, "attempts": 0}
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM parsed_responses").fetchone()[0] == 0


def test_unredacted_legacy_response_can_still_be_recovered(store):
    from benchmark_eval_infra.core.executors import response_record

    response = {"text": "original legacy answer", "truncated": False}
    with store.db() as db:
        cursor = db.execute("INSERT INTO attempts(job_id,item_id,created,details) VALUES(?,?,0,?)",
                            ("probe", "item", json.dumps({"status": "ok", "response": response})))
        seq = cursor.lastrowid
    assert response_record(store, "probe", "item") == {"seq": seq, "response": response}


@pytest.mark.parametrize("details", [
    {"status": "ok", "response": {"text": "[REDACTED] original lost"}},
    {"status": "ok", "response": {"text": "safe", "tool_calls": [{"arguments": "[REDACTED]"}]}},
    {"status": "ok", "response": {"text": "safe"}, "response_storage": "parsed_responses"},
])
async def test_unrecoverable_response_fails_without_resampling(store, monkeypatch, details):
    from benchmark_eval_infra.core.config import Grader, Model
    from benchmark_eval_infra.core.executors import judge_text, response_record
    from benchmark_eval_infra.core.providers import InfraError

    with store.db() as db:
        db.execute("INSERT INTO attempts(job_id,item_id,created,details) VALUES(?,?,0,?)",
                   ("probe", "item", json.dumps(details)))

    async def must_not_call(*args, **kwargs):
        pytest.fail("an unrecoverable persisted response must not trigger another request")

    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", must_not_call)
    with pytest.raises(InfraError) as caught:
        response_record(store, "probe", "item")
    assert caught.value.retryable is False
    with pytest.raises(InfraError):
        await judge_text(store, {"id": "probe"}, {"id": "item"},
                         Grader(type="llm_judge", model_id="judge", instructions="score"),
                         Model(id="judge", provider="mock", model="offline"), [], None)


def test_original_response_with_literal_redacted_text_remains_recoverable(store):
    from benchmark_eval_infra.core.executors import response_record

    response = {"text": "The literal marker is [REDACTED]"}
    seq = store.attempt("probe", "item", {"status": "ok", "response": response})
    assert response_record(store, "probe", "item") == {"seq": seq, "response": response}


def test_response_recovery_still_skips_rejected_judge_attempts(store):
    from benchmark_eval_infra.core.executors import response_record

    accepted = {"text": "accepted"}
    seq = store.attempt("probe", "item", {"status": "ok", "response": accepted})
    rejected = store.attempt("probe", "item", {"status": "ok", "response": {"text": "rejected"}})
    with store.db() as db:
        db.execute("INSERT INTO judge_rejections VALUES(?,?,?,?,0)", (rejected, "probe", "item", "bad JSON"))
    assert response_record(store, "probe", "item") == {"seq": seq, "response": accepted}


@pytest.mark.parametrize("secret", ["sk-generation-secret", "ok", "k"])
async def test_generation_recovery_matches_first_result_without_another_request(demo, monkeypatch, secret):
    from benchmark_eval_infra.core.executors import generate
    from benchmark_eval_infra.core.store import Store

    demo.set_key("GENERATION_KEY", secret)
    response = {"text": secret, "truncated": False, "tool_calls": [{"arguments": secret}]}
    calls = []

    async def call(store, model, messages, job_id, item_id, stop):
        calls.append(item_id)
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response

    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", call)
    job = {"id": "probe", "config": {"benchmark": demo.get_config("benchmarks", "demo-chat"),
                                     "model": demo.get_config("models", "mock")}}
    task = {"id": "item", "messages": [{"role": "user", "content": "answer"}]}
    first = await generate(demo, job, task, None)
    demo.close()
    resumed = Store(demo.root)
    try:
        recovered = await generate(resumed, job, task, None)
    finally:
        resumed.close()
    assert first == recovered == {**response, "outcome": "completed", "artifacts": []}
    assert calls == ["item"]


@pytest.mark.parametrize("secret", ["sk-judge-secret", "ok", "k"])
async def test_judge_reads_original_response_on_first_call_and_recovery(store, monkeypatch, secret):
    from benchmark_eval_infra.core.config import Grader, Model
    from benchmark_eval_infra.core.executors import judge_text
    from benchmark_eval_infra.core.store import Store

    store.set_key("JUDGE_KEY", secret)
    response = {"text": json.dumps({"score": 0.5, "reason": secret}), "truncated": False}
    calls = []

    async def call(store, model, messages, job_id, item_id, stop):
        calls.append(item_id)
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response

    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", call)
    grader = Grader(type="llm_judge", model_id="judge", instructions="score")
    model = Model(id="judge", provider="mock", model="offline")
    args = ({"id": "probe"}, {"id": "item"}, grader, model, [], None)
    first = await judge_text(store, *args)
    store.close()
    resumed = Store(store.root)
    try:
        recovered = await judge_text(resumed, *args)
    finally:
        resumed.close()
    assert first == recovered
    assert first["reason"] == secret
    assert first["judge_response"] == response
    assert calls == ["item"]


async def test_short_secret_judge_budget_survives_restart(store, monkeypatch):
    from benchmark_eval_infra.core.config import Grader, Model
    from benchmark_eval_infra.core.executors import judge_text
    from benchmark_eval_infra.core.providers import InfraError
    from benchmark_eval_infra.core.store import Store
    store.set_key("SHORT_KEY", "ok")
    calls = []

    async def call(store, model, messages, job_id, item_id, stop):
        calls.append(item_id)
        response = {"text": "not a score", "truncated": False}
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response

    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", call)
    args = ({"id": "probe"}, {"id": "item", "task_id": "item"},
            Grader(type="llm_judge", model_id="judge", instructions="score", max_response_attempts=1),
            Model(id="judge", provider="mock", model="offline"), [], None)
    with pytest.raises(InfraError, match="预算已耗尽"):
        await judge_text(store, *args)
    store.close()
    resumed = Store(store.root)
    try:
        with pytest.raises(InfraError, match="预算已耗尽"):
            await judge_text(resumed, *args)
    finally:
        resumed.close()
    assert calls == ["item"]


def test_redacted_legacy_status_can_recover_an_intact_response(store):
    from benchmark_eval_infra.core.executors import response_record
    response = {"text": "answer"}
    with store.db() as db:
        seq = db.execute("INSERT INTO attempts(job_id,item_id,created,details) VALUES(?,?,0,?)",
                         ("probe", "item", json.dumps({"status": "[REDACTED]", "response": response}))).lastrowid
    assert response_record(store, "probe", "item") == {"seq": seq, "response": response}


def test_numeric_secret_does_not_corrupt_attempt_numbers_or_original_response(store):
    from benchmark_eval_infra.core.executors import response_record

    store.set_key("ZERO_KEY", "0")
    response = {"text": "0", "usage": {"input_tokens": 10}, "truncated": False}
    seq = store.attempt("probe", "item", {"status": "ok", "response": response, "input_tokens": 10, "output_tokens": 0})
    details = store.history("probe")["attempts"][0]["details"]
    assert details["input_tokens"] == 10
    assert details["output_tokens"] == 0
    assert details["response"]["text"] == "[REDACTED]"
    assert details["response"]["usage"]["input_tokens"] == 10
    assert store.usage("probe") == {"input_tokens": 10, "output_tokens": 0, "attempts": 1}
    assert response_record(store, "probe", "item") == {"seq": seq, "response": response}


def test_redact_registry_read_does_not_commit_outer_transaction(store):
    store.set_key("REDACT_KEY", "sk-nested-secret")
    with pytest.raises(ValueError, match="outer failed"):
        with store.db() as db:
            db.execute("INSERT INTO events(job_id,created,message) VALUES('probe',0,'unsaved')")
            assert store.redact("sk-nested-secret") == "[REDACTED]"
            assert store.redact_data({"text": "sk-nested-secret"}) == {"text": "[REDACTED]"}
            assert db.in_transaction
            with sqlite3.connect(store.db_path) as observer:
                assert observer.execute("SELECT count(*) FROM events").fetchone()[0] == 0
            raise ValueError("outer failed")
    assert store.history("probe")["events"] == []
