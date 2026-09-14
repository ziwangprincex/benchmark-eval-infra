import asyncio
import json
import time
from pathlib import Path

import pytest

from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import launch, reconcile, run_worker
from benchmark_eval_infra.core.providers import InfraError
from benchmark_eval_infra.core.service import create_grading, create_runs, dispatch, export_run, summary


async def test_chat_generation_scoring_and_independent_regrade(demo, no_launch):
    ids = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"]
    id = ids[0]
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    assert demo.job(id)["counts"] == {"done": 3}
    assert len(demo.history(id)["attempts"]) == 3
    first = create_grading(demo, id)
    await run_worker(demo, first["id"])
    assert summary(demo, demo.job(first["id"]))["mean_score"] == 1
    second = create_grading(demo, id, {"type": "exact_match", "metric": "second_version"})
    await run_worker(demo, second["id"])
    assert first["id"] != second["id"]
    assert len(demo.history(id)["attempts"]) == 3
    assert summary(demo, demo.job(second["id"]))["mean_score"] == 1


async def test_command_artifacts_and_separate_grading(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    rows = demo.items(id)
    assert all(r["result"]["artifacts"][0]["name"] == "answer.txt" for r in rows)
    for path in demo.job_dir(id).glob("tasks/*/*/input/task.json"):
        task = json.loads(path.read_text())
        assert "gold" not in task and "judge_files" not in task
    grade = create_grading(demo, id)
    await run_worker(demo, grade["id"])
    assert summary(demo, demo.job(grade["id"]))["mean_score"] == 1
    import zipfile
    with zipfile.ZipFile(export_run(demo, id)) as bundle:
        assert any(n.endswith("answer.txt") for n in bundle.namelist())
        assert not any("credentials" in n or n.endswith("task.json") for n in bundle.namelist())


async def test_failed_task_resume_does_not_regenerate_completed(demo, no_launch, monkeypatch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], concurrency=1, auto_score=False))["ids"][0]
    attempts = []
    async def failing(store, job, task, stop):
        attempts.append(task["id"])
        if task["index"] == 1:
            raise InfraError("temporary outage")
        return {"text": "bad answer", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", failing)
    await run_worker(demo, id)
    assert demo.job(id)["counts"] == {"done": 2, "error": 1}
    assert demo.job(id)["status"] == "generated_with_errors"
    completed_ids = {r["id"] for r in demo.items(id, "done")}
    calls_on_resume = []
    async def recovered(store, job, task, stop):
        calls_on_resume.append(task["id"])
        return {"text": "6", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", recovered)
    await run_worker(demo, id)
    assert len(calls_on_resume) == 1 and calls_on_resume[0] not in completed_ids
    grade = create_grading(demo, id)
    await run_worker(demo, grade["id"])
    assert summary(demo, demo.job(grade["id"]))["mean_score"] == pytest.approx(1 / 3)


async def test_pause_drains_inflight_and_leaves_pending(demo, no_launch, monkeypatch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], concurrency=1, auto_score=False))["ids"][0]
    async def first(store, job, task, stop):
        store.update(id, status="pause_requested")
        await asyncio.sleep(.01)
        return {"text": "5", "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", first)
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "paused"
    assert demo.job(id)["counts"] == {"done": 1, "pending": 2}


async def test_partial_grading_is_explicitly_provisional(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    first = demo.items(id)[0]
    demo.finish_item(id, first["id"], {"text": "5", "outcome": "completed"})
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    result = summary(demo, demo.job(grading["id"]))
    assert result["mean_score"] == 1 and result["provisional"]
    assert result["scored"] == 1 and result["expected_total"] == 3


def test_resume_refuses_changed_data_or_runtime(demo, no_launch, tmp_path):
    config = demo.get_config("benchmarks", "demo-chat")
    source = Path(config["data_path"])
    copied = tmp_path / "tasks.jsonl"
    copied.write_text(source.read_text())
    config["data_path"] = str(copied)
    demo.register("benchmarks", config)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    copied.write_text(source.read_text() + '\n')
    with pytest.raises(ValueError, match="数据文件已变化"):
        launch(demo, id)
    copied.write_text(source.read_text())
    with demo.db() as db:
        job = demo.job(id)
        job["config"]["runtime"]["python"] = "different"
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), id))
    with pytest.raises(ValueError, match="版本已变化"):
        launch(demo, id)


def test_reconcile_does_not_trust_stale_pid(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    with demo.db() as db:
        db.execute("UPDATE jobs SET status='running',updated=?,pid=1 WHERE id=?", (time.time()-60,id))
    assert reconcile(demo, demo.job(id))["status"] == "interrupted"


async def test_external_aggregate_is_not_invented_per_item_scores(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    grading = create_grading(demo, id, {"type": "external", "metric": "official"})
    assert grading["status"] == "awaiting_external"
    dispatch(demo, "external.import", {"id": grading["id"], "source": "submission-001", "metrics": {"official": 87.5}})
    result = summary(demo, demo.job(grading["id"]))
    assert result["mean_score"] is None and result["scored"] == 0
    assert result["external"]["metrics"]["official"] == 87.5
    with pytest.raises(ValueError, match="不可覆盖"):
        dispatch(demo, "external.import", {"id": grading["id"], "source": "later", "metrics": {"official": 99}})


@pytest.mark.parametrize("policy", [None, "grade", "floor"])
def test_external_failure_policy_is_explicit_and_import_is_atomic(demo, no_launch, policy):
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    inputs = demo.items(run_id)
    for i, row in enumerate(inputs):
        demo.finish_item(run_id, row["id"], {"text": "answer" if i == 0 else "", "artifacts": [],
            "outcome": "completed" if i == 0 else "model_failure", "failure_reason": None if i == 0 else "task_timeout"})
    config = {"type": "external", "min_score": -1, "max_score": 1, "metric": "official"}
    if policy is not None:
        config["failure_policy"] = policy
    grading = create_grading(demo, run_id, config)
    assert grading["config"]["grader"]["failure_policy"] == (policy or "grade")
    records = [{"id": row["id"], "score": 0.75, "reason": "official result"} for row in inputs]
    payload = {"id": grading["id"], "source": "test-submission", "records": records}
    if policy == "floor":
        before = demo.items(grading["id"])
        # The completed item is first: rejecting the later failed item must not
        # commit an earlier row, its source, or the completed status.
        with pytest.raises(ValueError, match="failure_policy=floor"):
            dispatch(demo, "external.import", payload)
        assert demo.items(grading["id"]) == before
        assert demo.status(grading["id"]) == "awaiting_external"
        assert not demo.registry("external")
        records = [records[0], *[{**r, "score": -1} for r in records[1:]]]
        payload["records"] = records
    dispatch(demo, "external.import", payload)
    saved = demo.items(grading["id"])
    assert [r["result"]["score"] for r in saved] == [r["score"] for r in records]
    assert all(r["result"]["reason"] == "official result" for r in saved)
    assert not summary(demo, demo.job(grading["id"]))["provisional"]
    assert demo.job(grading["id"])["config"] == grading["config"]


def test_old_external_floor_config_is_not_relabelled(demo, no_launch):
    from benchmark_eval_infra.core.config import Grader
    from benchmark_eval_infra.core.service import grading_protocol
    legacy = {"grader": {"type": "external", "failure_policy": "floor"}, "semantics_version": 3}
    before = grading_protocol(legacy)
    assert Grader.model_validate(legacy["grader"]).failure_policy == "floor"
    assert grading_protocol(legacy) == before


async def test_changed_artifact_blocks_regrading(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    row = demo.items(id)[0]
    (Path(row["result"]["artifact_dir"]) / "answer.txt").write_text("tampered")
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    assert demo.job(grading["id"])["counts"]["error"] == 1
    assert "校验失败" in demo.items(grading["id"])[0]["error"]


async def test_recovery_reuses_successful_http_attempt_before_item_commit(demo, no_launch, monkeypatch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    row = demo.items(id)[0]
    response = {"text": "5", "finish_reason": "stop", "truncated": False, "artifacts": [], "input_tokens": 1, "output_tokens": 1}
    demo.attempt(id, row["id"], {"status": "ok", "response": response})
    demo.item_status(id, row["id"], "running")
    demo.update(id, status="interrupted")
    async def must_not_call(*args, **kwargs):
        pytest.fail("Durably saved response should be replayed without another paid request")
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", must_not_call)
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    assert demo.items(id)[0]["result"]["text"] == "5"
    assert len(demo.history(id)["attempts"]) == 1


async def test_direct_worker_cannot_bypass_changed_data(demo, no_launch, tmp_path):
    config = demo.get_config("benchmarks", "demo-chat")
    source = Path(config["data_path"])
    local = tmp_path / "changed.jsonl"
    local.write_text(source.read_text())
    config["data_path"] = str(local)
    demo.register("benchmarks", config)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    local.write_text(source.read_text() + "\n")
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "failed"
    assert "数据文件已变化" in demo.job(id)["error"]
    assert demo.job(id)["counts"] == {"pending": 3}


async def test_file_artifacts_reject_text_only_judge_at_creation(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    with pytest.raises(ValueError, match="只处理文本"):
        create_grading(demo, id, {"type": "llm_judge", "model_id": "mock", "instructions": "Check correctness"})


def test_detailed_task_list_is_paginated(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], repeats=30, auto_score=False))["ids"][0]
    first = dispatch(demo, "job.get", {"id": id})
    second = dispatch(demo, "job.get", {"id": id, "offset": 50})
    assert first["job"]["total"] == 90 and len(first["items"]) == 50 and len(second["items"]) == 40
    assert not {i["id"] for i in first["items"]}.intersection(i["id"] for i in second["items"])


async def test_export_contains_grader_provenance_and_checksums(demo, no_launch):
    import hashlib
    import zipfile
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    with zipfile.ZipFile(export_run(demo, id)) as archive:
        config = json.loads(archive.read(grading["id"] + "/manifest.json"))
        assert config["config"]["grader"]["type"] == "exact_match"
        for line in archive.read("SHA256SUMS").decode().splitlines():
            checksum, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == checksum


async def test_failed_export_preserves_previous_valid_archive(demo, no_launch):
    import hashlib
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    target = export_run(demo, id)
    prior = target.read_bytes()
    row = demo.items(id)[0]
    result = row["result"]
    output = Path(result["artifact_dir"]) / "answer.txt"
    secret = "test-sensitive-artifact-content"
    output.write_text(secret)
    result["artifacts"][0]["sha256"] = hashlib.sha256(secret.encode()).hexdigest()
    demo.finish_item(id, row["id"], result)
    demo.set_key("SECRET", secret)
    with pytest.raises(ValueError, match="已知凭据"):
        export_run(demo, id)
    assert target.read_bytes() == prior
