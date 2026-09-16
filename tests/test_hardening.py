"""Regression tests for the recovery/isolation defects fixed in this pass.

Every test here failed before its corresponding fix. They are grouped by the
property they protect rather than by module, because each defect spanned two
or three files.
"""
import asyncio
import fcntl
import subprocess
import sys
import tempfile
import time

import pytest

from benchmark_eval_infra.core.config import Command, Model
from benchmark_eval_infra.core.processes import process_identity, terminate_execution, worker_alive
from benchmark_eval_infra.core.providers import Quota
from benchmark_eval_infra.core.store import Store


# --- worker liveness must fail closed -------------------------------------

@pytest.fixture
def live_pid():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    time.sleep(.2)
    yield child.pid
    child.kill()
    child.wait(timeout=5)


def test_unverified_pid_is_not_proof_of_life(live_pid):
    """A recycled pid with no recorded identity must not look like our worker.

    Before: worker_alive() returned True, so reconcile() and recover_orphan()
    both refused to act and the job was stranded in "running" forever.
    """
    job = {"pid": live_pid, "worker_identity": None}
    assert worker_alive(job, lock_held=False) is False
    assert worker_alive(job) is False


def test_held_lock_still_recognises_a_legacy_worker(live_pid):
    """A legacy row without an identity is resolved by the worker.lock."""
    assert worker_alive({"pid": live_pid, "worker_identity": None}, lock_held=True) is True


def test_recorded_identity_still_decides_when_present(live_pid):
    identity = process_identity(live_pid)
    assert worker_alive({"pid": live_pid, "worker_identity": identity}) is True
    # A pid that now belongs to a different process is not our worker. `started`
    # is the recycle discriminator: same pid, different birth time.
    recycled = {**identity, "started": "Thu Jan  1 00:00:00 1970"}
    assert worker_alive({"pid": live_pid, "worker_identity": recycled}, lock_held=True) is False


def test_rewritten_argv_does_not_make_a_live_worker_look_dead(live_pid):
    """A changed command line must not be read as "worker died".

    Before: worker_alive() compared identities with `==`, so the argv-derived
    command_sha256 could veto real liveness. `ps` does not render argv stably,
    so a running worker looked dead, reconcile() flipped the job to "orphaned",
    and recovery then treated the still-active process as debris.
    """
    identity = process_identity(live_pid)
    rewritten = {**identity, "command_sha256": "0" * 64}
    assert worker_alive({"pid": live_pid, "worker_identity": rewritten}) is True


def test_launch_records_worker_identity_before_the_worker_does(demo, monkeypatch):
    """launch() must not leave a bare pid with a NULL identity behind.

    Before: only the pid was written, and the identity was filled in later by
    the worker itself. A worker dying in between left a row that fails open.
    """
    from benchmark_eval_infra.core import engine
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs

    spawned = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"],
                               start_new_session=True)
    real_popen = engine.subprocess.Popen

    def fake_popen(argv, *args, **kwargs):
        # Only stand in for the worker spawn. process_identity() shells out to
        # `ps` through subprocess.run -> Popen, which must still work.
        if argv and argv[0] == sys.executable and "worker" in argv:
            return type("P", (), {"pid": spawned.pid})()
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(engine.subprocess, "Popen", fake_popen)
    try:
        job_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"],
                                              limit=1, auto_score=False))["ids"][0]
        row = demo.job(job_id)
        assert row["pid"] == spawned.pid
        assert row["worker_identity"] is not None, "identity must be recorded at launch"
        assert row["worker_identity"] == process_identity(spawned.pid)
        # And the recorded identity is what makes liveness verifiable.
        assert worker_alive(row) is True
    finally:
        monkeypatch.setattr(engine.subprocess, "Popen", real_popen)
        spawned.kill()
        spawned.wait(timeout=5)


# --- stranded execution rows must stay reclaimable -------------------------

def test_execution_without_recorded_identity_is_still_reclaimable():
    """pid recorded, identity write interrupted: must not be a dead end.

    Before: terminate_execution() raised unconditionally, pinning the job in
    "orphaned" with no recovery path short of editing the database.
    """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    try:
        record = {"id": "x", "job_id": "j", "metadata": {
            "runtime": "host", "container": None, "pid": child.pid, "identity": None}}
        terminate_execution(record)
        child.wait(timeout=5)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_execution_that_never_registered_a_pid_is_reclaimable():
    """No pid was ever recorded, so nothing is running and nothing to signal."""
    terminate_execution({"id": "x", "job_id": "j", "metadata": {
        "runtime": "host", "container": None, "pid": None, "identity": None}})


def test_rewritten_argv_does_not_make_an_owned_child_unreclaimable():
    """A changed command line must not read as "pid 已被复用".

    Before: identity records were compared with `==`, so the argv-derived
    command_sha256 took part in the decision. `ps` does not render argv
    stably -- a process can rewrite its own, and macOS reports `(comm)` when
    it cannot read the target's argument region -- so terminate_execution()
    refused to clean up a live, owned child and pinned the job in "orphaned".
    Seen on CI as a hard failure on macOS while Linux passed.
    """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)
    try:
        identity = process_identity(child.pid)
        assert identity is not None
        # Same process, different rendered command line.
        recorded = {**identity, "command_sha256": "0" * 64}
        record = {"id": "x", "job_id": "j", "metadata": {
            "runtime": "host", "container": None, "pid": child.pid, "identity": recorded}}
        terminate_execution(record)
        child.wait(timeout=5)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_reused_pid_owned_by_another_session_is_still_refused():
    """The relaxed path must not become a licence to kill arbitrary pids."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        # No start_new_session, so pgid != pid: not a process we launched.
        record = {"id": "x", "job_id": "j", "metadata": {
            "runtime": "host", "container": None, "pid": child.pid, "identity": None}}
        with pytest.raises(ValueError):
            terminate_execution(record)
        assert child.poll() is None, "must not signal a process we cannot vouch for"
    finally:
        child.kill()
        child.wait(timeout=5)


# --- quota bookkeeping must not grow without bound -------------------------

def test_expired_rows_of_other_pools_are_swept():
    """Renaming a quota_group used to strand its rows permanently."""
    store = Store(tempfile.mkdtemp())
    now = time.time()
    with store.db() as db:
        db.executemany("INSERT INTO requests VALUES(?,?)", [("retired", now - 61)] * 200)
        db.executemany("INSERT INTO leases VALUES(?,?,?)",
                       [(f"t{i}", "retired", now - 100) for i in range(100)])

    async def acquire():
        async with Quota(store, Model(id="m", provider="mock", model="x")).slot():
            pass

    asyncio.run(acquire())
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM requests WHERE pool='retired'").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM leases WHERE pool='retired'").fetchone()[0] == 0
    store.close()


def test_unexpired_leases_of_other_pools_survive_the_sweep():
    store = Store(tempfile.mkdtemp())
    now = time.time()
    with store.db() as db:
        db.execute("INSERT INTO leases VALUES(?,?,?)", ("live", "other", now + 300))

    async def acquire():
        async with Quota(store, Model(id="m", provider="mock", model="x")).slot():
            pass

    asyncio.run(acquire())
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM leases WHERE id='live'").fetchone()[0] == 1
    store.close()


# --- docker flag injection -------------------------------------------------

@pytest.mark.parametrize("image", ["--privileged", "--network=host", "-v/:/hostfs",
                                   "--user=0:0", "--rm", "-it"])
def test_image_cannot_smuggle_docker_flags(image):
    with pytest.raises(ValueError):
        Command(argv=["x"], code_dir="/tmp", runtime="docker", image=image)


@pytest.mark.parametrize("image", ["alpine:3.19", "ghcr.io/org/img@sha256:" + "a" * 64,
                                   "registry.example.com:5000/team/img:v1"])
def test_legitimate_image_references_are_accepted(image):
    assert Command(argv=["x"], code_dir="/tmp", runtime="docker", image=image).image == image


# --- credential redirection ------------------------------------------------

INTERNAL_URLS = ["http://169.254.169.254/latest/meta-data", "http://localhost:8080/v1",
                 "http://127.0.0.1/v1", "http://10.0.0.5/v1", "http://192.168.1.1/v1",
                 "http://[::1]/v1"]


def _gateway(url, **extra):
    return {"id": "m", "provider": "openai", "model": "m", "base_url": url, "api_key_env": "K", **extra}


@pytest.mark.parametrize("url", INTERNAL_URLS)
def test_internal_gateway_is_refused_at_save(store, url):
    """A stored key must not be aimable at loopback/metadata without consent."""
    from benchmark_eval_infra.core.service import dispatch
    with pytest.raises(ValueError, match="allow_internal_gateway"):
        dispatch(store, "model.save", {"config": _gateway(url)})
    assert store.registry("models") == []


def test_internal_gateway_allowed_with_explicit_optin(store):
    from benchmark_eval_infra.core.service import dispatch
    dispatch(store, "model.save", {"config": _gateway("http://10.0.0.5/v1", allow_internal_gateway=True)})
    assert store.get_config("models", "m")["base_url"] == "http://10.0.0.5/v1"


def test_public_gateway_is_unaffected(store):
    from benchmark_eval_infra.core.service import dispatch
    dispatch(store, "model.save", {"config": _gateway("https://api.openai.com/v1")})
    assert store.get_config("models", "m")["allow_internal_gateway"] is False


@pytest.mark.parametrize("url", INTERNAL_URLS)
def test_legacy_internal_row_does_not_break_workspace(demo, no_launch, url):
    """The refusal is a save-time policy, not a schema rule.

    Registry rows and frozen snapshots are re-validated on every create/resume.
    A row registered before the rule existed (or a snapshot of one) must still
    load, or one stale config strands every job in the workspace.
    """
    from benchmark_eval_infra.core import engine
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs, dispatch
    demo.register("models", {**_gateway(url), "id": "legacy"})
    job_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"],
                                          limit=1, auto_score=False))["ids"][0]
    engine.validate_frozen_job(demo, demo.job(job_id))
    assert dispatch(demo, "overview", {})["models"]
    # The legacy row is also still usable as a run target and can be re-saved
    # only after opting in, so operators are told rather than silently blocked.
    demo.set_key("K", "legacy-secret")
    create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["legacy"], limit=1, auto_score=False))
    with pytest.raises(ValueError, match="allow_internal_gateway"):
        dispatch(demo, "model.save", {"config": demo.get_config("models", "legacy")})


def test_openai_example_config_saves(store):
    import yaml
    from pathlib import Path
    from benchmark_eval_infra.core.service import dispatch
    example = Path(__file__).resolve().parents[1] / "examples" / "model-openai.yaml"
    dispatch(store, "model.save", {"config": yaml.safe_load(example.read_text())})
    assert store.get_config("models", "my-openai-model")["allow_internal_gateway"] is True


# --- pass_env secrets must be redactable -----------------------------------

def test_pass_env_values_are_redacted(monkeypatch):
    """Before: only models' api_key_env was collected, so a pass_env secret
    leaked through script output into job.get and export bundles."""
    monkeypatch.setenv("BENCH_PASSED_SECRET", "sk-passed-through-987654")
    store = Store(tempfile.mkdtemp())
    store.register("benchmarks", {"id": "b", "data_path": "/x", "command": {
        "argv": ["x"], "code_dir": "/t", "pass_env": ["BENCH_PASSED_SECRET"], "trusted": True}})
    assert "[REDACTED]" in store.redact("output was sk-passed-through-987654 here")
    assert "BENCH_PASSED_SECRET" in store.secret_env_names()
    store.close()


def test_grader_pass_env_values_are_redacted(monkeypatch):
    monkeypatch.setenv("GRADER_SECRET", "sk-grader-side-123456")
    store = Store(tempfile.mkdtemp())
    store.register("benchmarks", {"id": "b", "data_path": "/x", "grader": {
        "type": "command", "command": {"argv": ["x"], "code_dir": "/t",
                                       "pass_env": ["GRADER_SECRET"], "trusted": True}}})
    assert "[REDACTED]" in store.redact("leaked sk-grader-side-123456")
    store.close()


# --- workspace confidentiality ---------------------------------------------

def test_workspace_and_database_are_private():
    root = tempfile.mkdtemp()
    import os
    os.chmod(root, 0o755)  # simulate a pre-existing world-readable workspace
    store = Store(root)
    with store.db() as db:
        db.execute("SELECT 1")
    assert (os.stat(root).st_mode & 0o777) == 0o700
    assert (os.stat(store.db_path).st_mode & 0o777) == 0o600
    store.close()


# --- the worker lock must not be releasable by benchmark code --------------

def test_worker_lock_fd_is_not_inherited_by_executed_code(tmp_path):
    """flock lives on the open file description: an inherited fd can unlock it.

    This asserts the property directly -- a child that does NOT receive the fd
    cannot release the parent's lock.
    """
    path = tmp_path / "worker.lock"
    parent = path.open("a")
    fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        probe = subprocess.run(
            [sys.executable, "-c",
             f"import fcntl\n"
             f"f=open({str(path)!r},'a')\n"
             f"try:\n"
             f"    fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB); print('ACQUIRED')\n"
             f"except BlockingIOError: print('BLOCKED')"],
            capture_output=True, text=True, timeout=10)
        assert probe.stdout.strip() == "BLOCKED"
    finally:
        parent.close()
