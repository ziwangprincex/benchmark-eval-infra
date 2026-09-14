"""Docker-runtime command execution: resource limits and OOM classification.

Uses a fake docker CLI on PATH instead of a real daemon, since the sandbox
this runs in has no Docker daemon available. The fake script only needs to
behave like real Docker for the handful of subcommands the executor calls:
run / inspect / rm.
"""
from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from pathlib import Path

import pytest

from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import recover_orphan, run_worker
from benchmark_eval_infra.core.service import create_runs

FIXTURES = Path(__file__).parent / "fixtures"


def _docker_bin(tmp_path: Path, script: Path) -> Path:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    target = bin_dir / "docker"
    target.write_text(script.read_text())
    target.chmod(target.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def _docker_agent_benchmark(demo, **command):
    agent = demo.get_config("benchmarks", "demo-agent")
    agent["id"] = "demo-agent-docker"
    agent["command"]["runtime"] = "docker"
    agent["command"]["image"] = "fake:test"
    agent["command"]["memory"] = "256m"
    agent["command"].update(command)
    demo.register("benchmarks", agent)


def _bounded_cleanup(monkeypatch):
    from benchmark_eval_infra.core import processes
    real_run = processes.subprocess.run

    def run(argv, **kwargs):
        if argv[0] == "docker":
            assert kwargs["timeout"] in {10, 15}
            kwargs["timeout"] = .5
        return real_run(argv, **kwargs)

    monkeypatch.setattr(processes.subprocess, "run", run)


async def _wait_for_marker(path):
    async with asyncio.timeout(5):
        while not path.exists():
            await asyncio.sleep(.01)


def test_fake_docker_removal_does_not_read_concurrently_deleted_siblings(tmp_path, monkeypatch):
    import runpy
    import sys
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    target = bin_dir / "evalinfra-target.json"
    sibling = bin_dir / "evalinfra-sibling.json"
    target.write_text(json.dumps({"Id": "immutable-evalinfra-target"}))
    sibling.write_text(json.dumps({"Id": "immutable-evalinfra-sibling"}))

    def concurrently_removed(self, pattern):
        sibling.unlink()
        return iter([sibling, target])

    monkeypatch.setattr(Path, "glob", concurrently_removed)
    monkeypatch.setattr(sys, "argv", [str(bin_dir / "docker"), "rm", "--force", "immutable-evalinfra-target"])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(bin_dir / "docker"), run_name="__main__")
    assert exited.value.code == 0 and not target.exists()


async def test_docker_run_drops_rm_and_sets_user_and_memory(demo, no_launch, monkeypatch, tmp_path):
    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    seen = []
    import asyncio
    real_exec = asyncio.create_subprocess_exec

    async def spy(*argv, **kwargs):
        if argv and argv[0] == "docker" and argv[1:2] == ("run",):
            seen.append(argv)
        return await real_exec(*argv, **kwargs)

    monkeypatch.setattr("benchmark_eval_infra.core.executors.asyncio.create_subprocess_exec", spy)
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    assert seen, "docker run was never invoked"
    argv = seen[0]
    assert "--rm" not in argv
    assert "--memory" in argv and argv[argv.index("--memory") + 1] == "256m"
    assert "--user" in argv
    assert argv[argv.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert not demo.executions(id)
    assert not list(bin_dir.glob("evalinfra-*.json"))
    removed = json.loads((bin_dir / "rm-args").read_text())
    assert removed[:2] == ["rm", "--force"] and removed[-1].startswith("immutable-evalinfra-")


async def test_docker_oom_kill_is_reported_distinctly_from_a_generic_crash(demo, no_launch, monkeypatch, tmp_path):
    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_oom.sh")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], concurrency=1, auto_score=False))["ids"][0]
    await run_worker(demo, id)
    job = demo.job(id)
    # Every task in this run hits the same fake OOM-killed container, so
    # nothing completes and the job is "failed" rather than partial - the
    # point of this test is the *message*, not the partial-completion path
    # (that's covered separately in test_partial_completion.py).
    assert job["status"] == "failed"
    assert "内存限制" in job["error"] and "256m" in job["error"]
    errors = [i["error"] for i in demo.items(id) if i["status"] == "error"]
    assert errors and all("内存限制" in e and "256m" in e for e in errors)
    assert not demo.executions(id)
    assert not list(bin_dir.glob("evalinfra-*.json"))


@pytest.mark.parametrize("mode", ["rm-fails", "inspect-fails", "rm-hangs", "inspect-hangs", "labels-mismatch"])
async def test_docker_cleanup_failure_keeps_active_and_blocks_autoscore(demo, no_launch, monkeypatch, tmp_path, mode):
    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    (bin_dir / "mode").write_text(mode)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    _bounded_cleanup(monkeypatch)
    monkeypatch.setattr("benchmark_eval_infra.core.service.create_grading", lambda *a, **kw: pytest.fail("cleanup failure must block automatic grading"))
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], concurrency=1, auto_score=True))["ids"][0]
    await asyncio.wait_for(run_worker(demo, id), timeout=5)
    job = demo.job(id)
    assert job["status"] == "orphaned" and "Docker 清理未完成" in job["error"]
    assert len(demo.executions(id)) == 1
    assert job["counts"].get("error") == 1 and job["counts"].get("pending", 0) > 0
    assert not job["counts"].get("done", 0)
    assert list(bin_dir.glob("evalinfra-*.json"))
    if mode in {"inspect-fails", "inspect-hangs", "labels-mismatch"}:
        assert not (bin_dir / "rm-args").exists()
    demo.update(id, pid=None, worker_identity=None)
    with pytest.raises(ValueError):
        recover_orphan(demo, id, confirm=True)
    assert demo.status(id) == "orphaned" and demo.executions(id)
    if mode != "labels-mismatch":
        (bin_dir / "mode").write_text("normal")
        assert recover_orphan(demo, id, confirm=True)["status"] == "paused"
        assert not demo.executions(id)
        assert not list(bin_dir.glob("evalinfra-*.json"))


@pytest.mark.parametrize("mode", ["normal", "rm-fails"])
async def test_docker_task_timeout_checks_cleanup_before_finishing(demo, no_launch, monkeypatch, tmp_path, mode):
    _docker_agent_benchmark(demo, timeout=.5)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    (bin_dir / "mode").write_text(mode)
    (bin_dir / "slow-run").touch()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    await asyncio.wait_for(run_worker(demo, id), timeout=5)
    if mode == "normal":
        assert demo.job(id)["status"] == "generated"
        assert demo.items(id)[0]["result"]["failure_reason"] == "task_timeout"
        assert not demo.executions(id)
        assert not list(bin_dir.glob("evalinfra-*.json"))
    else:
        assert demo.job(id)["status"] == "orphaned"
        assert demo.executions(id)
        assert demo.items(id)[0]["result"] is None


@pytest.mark.parametrize("mode", ["normal", "rm-fails"])
async def test_docker_cancel_finishes_cleanup_before_worker_returns(demo, no_launch, monkeypatch, tmp_path, mode):
    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    (bin_dir / "mode").write_text(mode)
    (bin_dir / "slow-run").touch()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr("benchmark_eval_infra.core.service.create_grading", lambda *a, **kw: pytest.fail("cancelled work must not start grading"))
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], limit=1, auto_score=True))["ids"][0]
    worker = asyncio.create_task(run_worker(demo, id))
    await _wait_for_marker(bin_dir / "started")
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, timeout=5)
    assert demo.job(id)["status"] == ("paused" if mode == "normal" else "orphaned")
    assert bool(demo.executions(id)) == (mode != "normal")
    assert bool(list(bin_dir.glob("evalinfra-*.json"))) == (mode != "normal")


async def test_docker_cancel_during_cleanup_keeps_failed_execution_active(demo, no_launch, monkeypatch, tmp_path):
    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    (bin_dir / "mode").write_text("inspect-hangs")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    _bounded_cleanup(monkeypatch)
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    worker = asyncio.create_task(run_worker(demo, id))
    await _wait_for_marker(bin_dir / "inspect-started")
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, timeout=5)
    assert demo.job(id)["status"] == "orphaned"
    assert demo.executions(id)
    assert not (bin_dir / "rm-args").exists()


@pytest.mark.parametrize("cancel_again", [False, True])
async def test_docker_cancel_waits_for_cleanup_without_late_finished_writes(demo, no_launch, monkeypatch, tmp_path, cancel_again):
    from benchmark_eval_infra.core import executors

    _docker_agent_benchmark(demo)
    bin_dir = _docker_bin(tmp_path, FIXTURES / "fake_docker_normal.sh")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr("benchmark_eval_infra.core.service.create_grading", lambda *a, **kw: pytest.fail("cancelled work must not start grading"))
    started, waiting_after_cancel, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    real_cleanup, real_shield = executors.remove_docker_container, asyncio.shield
    shields = 0

    def cleanup(record):
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5), "test did not release cleanup"
            return real_cleanup(record)
        finally:
            loop.call_soon_threadsafe(finished.set)

    def shield(task):
        nonlocal shields
        shields += 1
        if shields == 2:
            waiting_after_cancel.set()
        return real_shield(task)

    monkeypatch.setattr(executors, "remove_docker_container", cleanup)
    monkeypatch.setattr(asyncio, "shield", shield)
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent-docker"], models=["mock"], limit=1, auto_score=True))["ids"][0]
    worker = asyncio.create_task(run_worker(demo, id))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        worker.cancel()
        await asyncio.wait_for(waiting_after_cancel.wait(), timeout=5)
        assert not worker.done()
        assert demo.status(id) == "running" and demo.executions(id)
        if cancel_again:
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker, timeout=5)
            assert demo.status(id) == "orphaned" and demo.executions(id)
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=5)
        if not cancel_again:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(worker, timeout=5)
        assert demo.status(id) == ("orphaned" if cancel_again else "paused")
        assert bool(demo.executions(id)) == cancel_again
        assert not list(bin_dir.glob("evalinfra-*.json"))
    finally:
        release.set()

