"""Partial generation is a usable, incomplete result, not a successful full run."""
import asyncio
from copy import deepcopy
import json
import sys

import pytest

from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import request_pause, run_worker
from benchmark_eval_infra.core.providers import InfraError
from benchmark_eval_infra.core.service import create_grading, create_runs, summary


def children(store, run_id):
    return [j for j in store.jobs() if j["parent_id"] == run_id]


async def partial_run(store, monkeypatch, *, auto_score=True, retryable=False):
    state = {"reject": True, "calls": []}
    async def generate(store, job, task, stop):
        state["calls"].append(task["id"])
        if task["index"] == 0 and state["reject"]:
            raise InfraError("unknown per-item HTTP 422", retryable=retryable)
        _, a, b = task["prompt"].split()
        return {"text": str(int(a) + int(b)), "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    id = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["mock"], concurrency=1, auto_score=auto_score))["ids"][0]
    await run_worker(store, id)
    return id, state


@pytest.mark.parametrize("retryable", [False, True])
async def test_partial_generation_automatically_scores_only_saved_answers(demo, no_launch, monkeypatch, retryable):
    id, state = await partial_run(demo, monkeypatch, retryable=retryable)
    run = demo.job(id)
    assert run["status"] == "generated_with_errors"
    assert run["counts"] == {"done": 2, "error": 1}
    assert "2/3" in run["error"] and "1 项待补测" in run["error"]
    assert demo.items(id)[0]["result"] is None
    assert len(state["calls"]) == 3
    assert len(children(demo, id)) == 1
    grading = children(demo, id)[0]
    await run_worker(demo, grading["id"])
    result = summary(demo, demo.job(grading["id"]))
    assert result["status"] == "completed"
    assert result["mean_score"] == 1 and result["scored"] == 2
    assert result["expected_total"] == 3 and result["provisional"]
    assert len(children(demo, id)) == 1


async def test_no_progress_resume_does_not_repeat_generation_or_judging_of_completed_items(demo, no_launch, monkeypatch):
    id, state = await partial_run(demo, monkeypatch)
    grading = children(demo, id)[0]
    await run_worker(demo, grading["id"])
    prior_job = deepcopy(demo.job(grading["id"]))
    prior_scores = deepcopy(demo.items(grading["id"]))
    done_ids = {row["id"] for row in demo.items(id, "done")}
    first_calls = len(state["calls"])
    await run_worker(demo, id)
    assert demo.status(id) == "generated_with_errors"
    assert len(state["calls"]) == first_calls + 1
    assert state["calls"][-1] not in done_ids
    assert demo.job(grading["id"]) == prior_job and demo.items(grading["id"]) == prior_scores
    assert len(children(demo, id)) == 1


async def test_environment_dependent_grader_requires_explicit_new_snapshot(demo, no_launch, monkeypatch, tmp_path):
    code = tmp_path / "env-grader"
    code.mkdir()
    (code / "grade.py").write_text(
        "import json,os,sys\n"
        "with open(sys.argv[1], 'w') as f:\n"
        "    json.dump({'score':float(os.environ['TEST_SCORE'])}, f)\n")
    benchmark = demo.get_config("benchmarks", "demo-chat")
    benchmark["grader"] = {"type": "command", "command": {
        "argv": ["{python}", "{code}/grade.py", "{result}"],
        "code_dir": str(code), "trusted": True, "pass_env": ["TEST_SCORE"]}}
    demo.register("benchmarks", benchmark)
    monkeypatch.setenv("TEST_SCORE", "0")
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=2, auto_score=False))["ids"][0]
    rows = demo.items(run_id)
    response = {"text": "answer", "outcome": "completed", "artifacts": []}
    demo.finish_item(run_id, rows[0]["id"], response)
    first = create_grading(demo, run_id, automatic=True)
    await run_worker(demo, first["id"])
    assert demo.items(first["id"])[0]["result"]["score"] == 0
    # An unchanged snapshot stays idempotent, even if the environment changes.
    monkeypatch.setenv("TEST_SCORE", "1")
    assert create_grading(demo, run_id, automatic=True)["id"] == first["id"]
    demo.finish_item(run_id, rows[1]["id"], response)
    with pytest.raises(ValueError, match="pass_env"):
        create_grading(demo, run_id, automatic=True)
    assert len(children(demo, run_id)) == 1
    fresh = create_grading(demo, run_id)
    assert fresh["config"]["reused_score_count"] == 0
    await run_worker(demo, fresh["id"])
    assert [row["result"]["score"] for row in demo.items(fresh["id"])] == [1, 1]
    assert demo.items(first["id"])[0]["result"]["score"] == 0


async def test_repaired_sample_creates_full_snapshot_and_reuses_prior_scores(demo, no_launch, monkeypatch):
    from benchmark_eval_infra.core.executors import grade
    score_calls = []
    async def tracked_grade(store, job, task, stop):
        score_calls.append(task["id"])
        return await grade(store, job, task, stop)
    monkeypatch.setattr("benchmark_eval_infra.core.engine.grade", tracked_grade)
    id, state = await partial_run(demo, monkeypatch)
    first = children(demo, id)[0]
    await run_worker(demo, first["id"])
    frozen_job = deepcopy(demo.job(first["id"]))
    frozen_items = deepcopy(demo.items(first["id"]))
    assert len(score_calls) == 2
    state["reject"] = False
    await run_worker(demo, id)
    assert demo.status(id) == "generated" and demo.job(id)["error"] is None
    versions = children(demo, id)
    assert len(versions) == 2
    latest = versions[0]
    assert latest["id"] != first["id"]
    assert latest["counts"] == {"done": 2, "pending": 1}
    assert latest["config"]["reused_score_count"] == 2
    assert latest["config"]["generation_snapshot"] != first["config"]["generation_snapshot"]
    await run_worker(demo, latest["id"])
    assert len(score_calls) == 3 and len(state["calls"]) == 4
    result = summary(demo, demo.job(latest["id"]))
    assert result["scored"] == result["expected_total"] == 3 and not result["provisional"]
    assert demo.job(first["id"]) == frozen_job and demo.items(first["id"]) == frozen_items
    reused = [row["result"]["reused_from"] for row in demo.items(latest["id"]) if "reused_from" in row["result"]]
    assert len(reused) == 2 and all(r["job_id"] == first["id"] for r in reused)
    assert len(children(demo, id)) == 2


async def test_running_grader_finishes_before_new_coverage_is_scored(demo, no_launch, monkeypatch):
    from benchmark_eval_infra.core.executors import grade
    id, state = await partial_run(demo, monkeypatch)
    first = children(demo, id)[0]
    entered, release = asyncio.Event(), asyncio.Event()
    async def slow_grade(store, job, task, stop):
        entered.set()
        await release.wait()
        return await grade(store, job, task, stop)
    monkeypatch.setattr("benchmark_eval_infra.core.engine.grade", slow_grade)
    grading_worker = asyncio.create_task(run_worker(demo, first["id"]))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        state["reject"] = False
        await run_worker(demo, id)
        assert demo.status(id) == "generated"
        assert demo.status(first["id"]) == "running" and len(children(demo, id)) == 1
    finally:
        release.set()
        await asyncio.wait_for(grading_worker, 5)
    assert len(children(demo, id)) == 2
    latest = children(demo, id)[0]
    assert latest["counts"] == {"done": 2, "pending": 1}
    await run_worker(demo, latest["id"])
    assert not summary(demo, demo.job(latest["id"]))["provisional"]


@pytest.mark.parametrize("status", ["paused", "pause_requested", "interrupted", "orphaned"])
async def test_existing_suspended_grader_is_not_bypassed(demo, no_launch, monkeypatch, status):
    id, state = await partial_run(demo, monkeypatch)
    prior = children(demo, id)[0]
    demo.update(prior["id"], status=status)
    state["reject"] = False
    await run_worker(demo, id)
    assert demo.status(id) == "generated"
    assert len(children(demo, id)) == 1 and demo.status(prior["id"]) == status


async def test_explicit_resume_of_paused_grader_catches_up_afterwards(demo, no_launch, monkeypatch):
    id, state = await partial_run(demo, monkeypatch)
    prior = children(demo, id)[0]
    demo.update(prior["id"], status="paused")
    state["reject"] = False
    await run_worker(demo, id)
    assert len(children(demo, id)) == 1
    await run_worker(demo, prior["id"])
    assert len(children(demo, id)) == 2
    assert children(demo, id)[0]["counts"] == {"done": 2, "pending": 1}


@pytest.mark.parametrize("error", [InfraError("auth", fatal=True), ValueError("unexpected implementation failure")])
async def test_fatal_or_unexpected_failure_does_not_trigger_partial_autoscore(demo, no_launch, monkeypatch, error):
    async def generate(store, job, task, stop):
        if task["index"] == 1:
            raise error
        return {"text": "x", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], concurrency=1, auto_score=True))["ids"][0]
    await run_worker(demo, id)
    assert demo.status(id) == "failed" and demo.job(id)["counts"]["done"] > 0
    assert not children(demo, id)


async def test_no_saved_answers_stays_failed_and_no_empty_grader_is_created(demo, no_launch, monkeypatch):
    async def fail(*args):
        raise InfraError("request rejected", retryable=False)
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", fail)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=True))["ids"][0]
    await run_worker(demo, id)
    assert demo.status(id) == "failed" and demo.job(id)["counts"] == {"error": 3}
    assert not children(demo, id)


async def test_partial_generation_respects_disabled_auto_score(demo, no_launch, monkeypatch):
    id, _ = await partial_run(demo, monkeypatch, auto_score=False)
    assert demo.status(id) == "generated_with_errors" and not children(demo, id)


async def test_pause_during_partial_generation_still_prevents_scoring(demo, no_launch, monkeypatch):
    async def generate(store, job, task, stop):
        if task["index"] == 0:
            raise InfraError("bad request", retryable=False)
        if task["index"] == 2:
            request_pause(store, job["id"])
        return {"text": "x", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], concurrency=1, auto_score=True))["ids"][0]
    await run_worker(demo, id)
    assert demo.status(id) == "paused"
    assert demo.job(id)["counts"] == {"done": 2, "error": 1}
    assert not children(demo, id)


async def test_manual_regrade_is_new_evaluation_not_cached_automatic_scores(demo, no_launch, monkeypatch):
    id, _ = await partial_run(demo, monkeypatch)
    prior = children(demo, id)[0]
    await run_worker(demo, prior["id"])
    new = create_grading(demo, id)
    assert new["id"] != prior["id"]
    assert new["counts"] == {"pending": 2} and new["config"]["reused_score_count"] == 0


async def test_changed_grader_protocol_does_not_reuse_previous_scores(demo, no_launch, monkeypatch):
    id, state = await partial_run(demo, monkeypatch)
    prior = children(demo, id)[0]
    await run_worker(demo, prior["id"])
    state["reject"] = False
    # An explicitly different protocol must not silently reuse old judging.
    new = create_grading(demo, id, {"type": "exact_match", "case_sensitive": False}, automatic=True)
    assert new["counts"] == {"pending": 2}
    assert new["config"]["reused_score_count"] == 0


def test_cli_wait_exits_nonzero_for_incomplete_generation(tmp_path, monkeypatch, capsys):
    from benchmark_eval_infra.app.cli import main
    monkeypatch.setattr(sys, "argv", ["benchmark-eval-infra", "--workspace", str(tmp_path), "run", "bench", "--models", "model", "--wait"])
    monkeypatch.setattr("benchmark_eval_infra.app.cli.time.sleep", lambda *_: None)
    job = {"id": "run_partial", "parent_id": None, "status": "generated_with_errors"}
    def dispatch(store, action, payload):
        return {"ids": [job["id"]]} if action == "run.create" else {"jobs": [job]}
    monkeypatch.setattr("benchmark_eval_infra.app.cli.dispatch", dispatch)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "generated_with_errors" in json.loads(capsys.readouterr().out)["jobs"][0]["status"]


def test_detached_workers_recover_one_422_and_do_not_repeat_paid_judging(demo):
    """Actual HTTP and detached processes; both endpoints are local fixtures."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import os
    import signal
    import threading
    import time
    from benchmark_eval_infra.core.config import Model
    from benchmark_eval_infra.core.engine import launch, lock_available
    from benchmark_eval_infra.core.processes import process_identity

    state = {"reject": True, "candidate_requests": 0, "judge_requests": 0}
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] == "candidate":
                state["candidate_requests"] += 1
                prompt = body["messages"][-1]["content"]
                if prompt == "ADD 2 3" and state["reject"]:
                    status, result = 422, {"detail": "unclassified request failure"}
                else:
                    _, a, b = prompt.split()
                    status, result = 200, {"choices": [{"message": {"content": str(int(a) + int(b))}, "finish_reason": "stop"}]}
            else:
                state["judge_requests"] += 1
                evidence = json.loads(body["messages"][-1]["content"])
                score = float(evidence["response"]["text"] == evidence["reference"]["answer"])
                status, result = 200, {"choices": [{"message": {"content": json.dumps({"score": score})}, "finish_reason": "stop"}]}
            raw = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    demo.set_key("TEST_ONLY", "loopback-only-key")
    for name in ("candidate", "judge"):
        model = Model(id=name, model=name, base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", api_key_env="TEST_ONLY", concurrency=2, timeout=5, allow_internal_gateway=True)
        demo.register("models", model.model_dump())
    bench = demo.get_config("benchmarks", "demo-chat")
    bench["grader"] = {"type": "llm_judge", "model_id": "judge", "instructions": "Compare text and reference; return score."}
    demo.register("benchmarks", bench)

    def wait_done(run_id, expected_state, expected_versions):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = demo.job(run_id)
            versions = children(demo, run_id)
            if run["status"] == expected_state and len(versions) == expected_versions and all(j["status"] == "completed" for j in versions):
                if all(lock_available(demo, j["id"]) for j in [run, *versions]):
                    return versions
            time.sleep(.05)
        pytest.fail(str([(j["id"], j["status"], j["error"]) for j in demo.jobs()]))

    try:
        id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["candidate"], auto_score=True))["ids"][0]
        prior = wait_done(id, "generated_with_errors", 1)[0]
        assert state["candidate_requests"] == 3 and state["judge_requests"] == 2
        assert summary(demo, prior)["provisional"]
        launch(demo, id)
        wait_done(id, "generated_with_errors", 1)
        assert state["candidate_requests"] == 4 and state["judge_requests"] == 2
        state["reject"] = False
        launch(demo, id)
        full = wait_done(id, "generated", 2)[0]
        assert state["candidate_requests"] == 5 and state["judge_requests"] == 3
        assert full["config"]["reused_score_count"] == 2
        assert summary(demo, full)["mean_score"] == 1 and not summary(demo, full)["provisional"]
    finally:
        for job in demo.jobs():
            identity = job.get("worker_identity")
            if identity and process_identity(job.get("pid")) == identity:
                os.kill(job["pid"], signal.SIGTERM)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_external_grading_snapshots_do_not_copy_platform_aggregate_scores(demo, no_launch, monkeypatch):
    from benchmark_eval_infra.core.service import dispatch
    benchmark = demo.get_config("benchmarks", "demo-chat")
    benchmark["grader"] = {"type": "external", "metric": "official"}
    demo.register("benchmarks", benchmark)
    id, state = await partial_run(demo, monkeypatch)
    first = children(demo, id)[0]
    assert first["status"] == "awaiting_external" and first["total"] == 2
    assert first["config"]["expected_total"] == 3
    dispatch(demo, "external.import", {"id": first["id"], "source": "test-submission", "metrics": {"official": 75}})
    state["reject"] = False
    await run_worker(demo, id)
    latest = children(demo, id)[0]
    assert latest["id"] != first["id"] and latest["total"] == 3
    assert latest["status"] == "awaiting_external"
    assert "external" not in summary(demo, latest)
    assert summary(demo, demo.job(first["id"]))["external"]["metrics"]["official"] == 75


async def test_changed_generation_input_cannot_reuse_stale_score(demo, no_launch, monkeypatch):
    id, _ = await partial_run(demo, monkeypatch)
    prior = children(demo, id)[0]
    await run_worker(demo, prior["id"])
    row = demo.items(id, "done")[0]
    demo.finish_item(id, row["id"], {**row["result"], "text": "different answer"})
    latest = create_grading(demo, id, automatic=True)
    assert latest["counts"] == {"done": 1, "pending": 1}
    assert latest["config"]["reused_score_count"] == 1
    await run_worker(demo, latest["id"])
    assert summary(demo, demo.job(latest["id"]))["mean_score"] == .5
