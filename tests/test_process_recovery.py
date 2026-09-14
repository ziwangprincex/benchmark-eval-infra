import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import lock_available, reconcile, recover_orphan, run_worker
from benchmark_eval_infra.core.processes import process_identity, terminate_execution
from benchmark_eval_infra.core.service import create_runs


def new_run(store):
    return create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=False))["ids"][0]


async def test_worker_waits_out_a_transient_lock_probe(demo, no_launch):
    id = new_run(demo)
    with (demo.job_dir(id) / "worker.lock").open("a") as probe:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker = asyncio.create_task(run_worker(demo, id))
        await asyncio.sleep(.15)
        assert not worker.done()
        fcntl.flock(probe, fcntl.LOCK_UN)
        await worker
    assert demo.status(id) == "generated"


@pytest.mark.parametrize("pause_requested", [False, True])
async def test_worker_never_finishes_or_autoscores_with_active_execution(demo, no_launch, monkeypatch, pause_requested):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=True))["ids"][0]

    async def generate(store, job, task, stop):
        store.execution("unconfirmed", id, {"runtime": "docker", "container": "fake-container", "pid": None, "identity": None})
        if pause_requested:
            store.update(id, status="pause_requested")
        return {"text": "saved output", "outcome": "completed"}

    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    monkeypatch.setattr("benchmark_eval_infra.core.service.create_grading", lambda *a, **kw: pytest.fail("active execution must block automatic grading"))
    await run_worker(demo, id)
    assert demo.status(id) == "orphaned"
    assert demo.items(id)[0]["result"]["text"] == "saved output"
    assert demo.executions(id)


def test_read_only_reconcile_does_not_take_a_live_worker_lock(demo, no_launch, monkeypatch):
    id = new_run(demo)
    demo.update(id, status="running", pid=os.getpid(), worker_identity=process_identity(os.getpid()))
    with demo.db() as db:
        db.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time()-60, id))
    monkeypatch.setattr("benchmark_eval_infra.core.engine.lock_available", lambda *_: pytest.fail("UI must not probe a live worker lock"))
    assert reconcile(demo, demo.job(id))["status"] == "running"
    with pytest.raises(ValueError, match="仍存活"):
        recover_orphan(demo, id, confirm=True)


def test_verified_orphan_recovery_kills_only_owned_child_and_preserves_results(demo, no_launch):
    id = new_run(demo)
    row = demo.items(id)[0]
    demo.finish_item(id, row["id"], {"text": "already saved", "outcome": "completed"})
    lock = (demo.job_dir(id) / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True, pass_fds=(lock.fileno(),))
    # This child deliberately inherits the worker's open-file-description lock.
    lock.close()
    try:
        identity = process_identity(child.pid)
        assert identity is not None
        demo.execution("test-child", id, {"pid": child.pid, "identity": identity, "runtime": "host", "container": None})
        demo.update(id, status="running", pid=999999999)
        with demo.db() as db:
            db.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time()-60, id))
        assert not lock_available(demo, id)
        assert reconcile(demo, demo.job(id))["status"] == "orphaned"
        with pytest.raises(ValueError, match="明确确认"):
            recover_orphan(demo, id)
        assert child.poll() is None
        recovered = recover_orphan(demo, id, confirm=True)
        child.wait(timeout=5)
        assert recovered["status"] == "paused" and lock_available(demo, id)
        assert demo.items(id)[0]["result"]["text"] == "already saved"
        assert not demo.executions(id)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)


def test_reused_pid_is_not_signaled(demo, no_launch):
    id = new_run(demo)
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        identity = process_identity(sentinel.pid)
        identity["started"] = "wrong-old-start-time"
        demo.execution("stale", id, {"runtime": "host", "container": None, "pid": sentinel.pid, "identity": identity})
        demo.update(id, status="orphaned", pid=None)
        with pytest.raises(ValueError, match="复用"):
            recover_orphan(demo, id, confirm=True)
        assert sentinel.poll() is None and demo.status(id) == "orphaned"
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=5)


def test_unknown_inherited_lock_never_gets_unlinked_or_reset(demo, no_launch):
    id = new_run(demo)
    demo.update(id, status="orphaned", pid=None)
    path = demo.job_dir(id) / "worker.lock"
    with path.open("a") as unrelated:
        fcntl.flock(unrelated, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inode = path.stat().st_ino
        with pytest.raises(ValueError, match="未确认"):
            recover_orphan(demo, id, confirm=True)
        assert path.stat().st_ino == inode
        assert demo.status(id) == "orphaned"


@pytest.mark.parametrize("matches", [False, True])
def test_docker_recovery_verifies_labels_before_removal(monkeypatch, matches):
    calls = []
    monkeypatch.setattr("benchmark_eval_infra.core.processes.process_identity", lambda *_: None)
    def run(argv, **kwargs):
        calls.append(argv)
        if argv[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps([{"Id": "immutable-container-id", "Config": {"Labels": {
                "benchmark-eval-infra.execution": "exec-1" if matches else "somebody-else", "benchmark-eval-infra.job": "job-1"}}}]), stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr("benchmark_eval_infra.core.processes.subprocess.run", run)
    record = {"id": "exec-1", "job_id": "job-1", "metadata": {"runtime": "docker", "container": "test-container", "pid": None, "identity": None}}
    if matches:
        terminate_execution(record)
        assert calls[-1] == ["docker", "rm", "--force", "immutable-container-id"]
    else:
        with pytest.raises(ValueError, match="标签不匹配"):
            terminate_execution(record)
        assert len(calls) == 1


def test_recover_subcommand_requires_explicit_confirmation(tmp_path):
    result = subprocess.run([sys.executable, "-m", "benchmark_eval_infra", "--workspace", str(tmp_path), "recover", "nonexistent"], capture_output=True, text=True)
    assert result.returncode == 1 and "明确确认" in result.stderr


def test_real_worker_kill9_leaves_detectable_recoverable_child(store, tmp_path):
    from benchmark_eval_infra.core.config import Benchmark, Model
    from benchmark_eval_infra.core.engine import launch
    code = tmp_path / "code"
    code.mkdir()
    (code / "run.py").write_text("import time\ntime.sleep(30)\n")
    data = tmp_path / "tasks.jsonl"
    data.write_text('{"prompt":"offline process test"}\n')
    bench = Benchmark(id="process-test", kind="agent", adapter="command", data_path=str(data), command={
        "code_dir": str(code), "argv": ["{python}", "{code}/run.py"], "trusted": True, "timeout": 60})
    store.register("benchmarks", bench.model_dump())
    store.register("models", Model(id="mock", provider="mock", model="offline").model_dump())
    id = create_runs(store, RunRequest(benchmarks=["process-test"], models=["mock"], auto_score=False))["ids"][0]
    worker_pid = None
    try:
        for _ in range(150):
            job = store.job(id)
            records = store.executions(id)
            if records and records[0]["metadata"].get("identity") and job.get("worker_identity"):
                worker_pid = job["pid"]
                break
            if job["status"] == "failed":
                pytest.fail(job["error"])
            time.sleep(.05)
        assert worker_pid, "Worker did not register its child"
        assert process_identity(worker_pid) == job["worker_identity"]
        os.kill(worker_pid, signal.SIGKILL)  # This test's own freshly launched worker only.
        for _ in range(100):
            if process_identity(worker_pid) is None:
                break
            time.sleep(.02)
        # The worker.lock is intentionally NOT inherited by the child: a child
        # holding that fd could flock(LOCK_UN) and release it, letting a second
        # worker start on the same job. Orphan detection relies on the
        # `executions` row instead, which covers a strictly wider window.
        assert store.executions(id), "Surviving child must remain detectable"
        assert lock_available(store, id), "Dead worker's lock must be released"
        with store.db() as db:
            db.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time()-60, id))
        assert reconcile(store, store.job(id))["status"] == "orphaned"
        with pytest.raises(ValueError, match="遗留"):
            launch(store, id)
        recovered = recover_orphan(store, id, confirm=True)
        assert recovered["status"] == "paused"
        assert recovered["counts"] == {"pending": 1}
        assert lock_available(store, id)
    finally:
        if worker_pid and process_identity(worker_pid) is not None:
            os.kill(worker_pid, signal.SIGTERM)
        for record in store.executions(id):
            terminate_execution(record)
