"""Verified process ownership and serialized lifecycle operations."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time


@contextmanager
def storage_lock(store, exclusive: bool = False):
    """Workers/reference creation share the lock; confirmed cleanup is exclusive."""
    with (store.root / "storage.lock").open("a") as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("工作区正在运行任务或清理文件，请稍后再试") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


@contextmanager
def control_lock(store, job_id: str):
    with (store.job_dir(job_id) / "control.lock").open("a") as lock:
        deadline = time.monotonic() + 10
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ValueError("该实验正在处理另一项生命周期操作，请稍后重试") from None
                time.sleep(.025)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


# Fields that are invariant for the lifetime of a pid, so two `ps` reads of the
# same live process always agree on them. `command_sha256` is deliberately NOT
# among them: a process can rewrite its own argv, and `ps` falls back to a
# parenthesised `(comm)` form when it cannot read the target's argument region,
# so the rendered command is not a stable function of the process. It is still
# recorded for auditing, but it must never decide whether a pid still refers to
# the process we recorded -- gating on it turned a live, owned child into
# "PID 已被复用" and left the job unrecoverable.
#
# Dropping it costs almost nothing: for a recycled pid to pass, a new process
# would have to reuse the pid under our uid, as its own session leader, and
# start within the same second as the original. `started` is the standard
# recycle discriminator and is what actually carries this guarantee.
IDENTITY_KEYS = ("pid", "uid", "pgid", "started")


def same_process(a: dict | None, b: dict | None):
    """Whether two identity records describe the same running process."""
    if a is None or b is None:
        return a is b
    return all(a.get(key) == b.get(key) for key in IDENTITY_KEYS)


def process_identity(pid: int | None):
    if not pid or pid <= 1:
        return None
    result = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "uid=,pgid=,lstart=,stat=,command="],
                            text=True, capture_output=True, timeout=3, env={**os.environ, "LC_ALL": "C"})
    if result.returncode == 1 and not result.stdout.strip():
        return None
    if result.returncode:
        raise ValueError("无法核验进程身份，拒绝猜测或终止进程")
    fields = result.stdout.strip().split(maxsplit=8)
    if len(fields) != 9:
        raise ValueError("进程身份信息格式异常，拒绝恢复")
    if fields[7].startswith("Z"):
        return None
    return {"pid": pid, "uid": int(fields[0]), "pgid": int(fields[1]), "started": " ".join(fields[2:7]),
            "command_sha256": hashlib.sha256(fields[8].encode()).hexdigest()}


def worker_alive(job: dict, lock_held: bool | None = None):
    """Whether the job's recorded worker process is still the one running.

    An unverified pid is NOT accepted as proof of life. Historically a job with
    a pid but no recorded identity was treated as alive, which fails *open*:
    once the OS recycles that pid, reconcile() and recover_orphan() both see a
    "live worker" and refuse to act, stranding the job forever. launch() now
    records the identity up front, so a missing one means either a legacy row
    or a failed `ps`. In that case fall back to the worker.lock, which is real
    liveness evidence (the kernel drops it when the holder dies); if the caller
    could not check it, fail closed and let recovery proceed.

    The recorded identity is compared on its invariant fields only (see
    same_process). Including the argv-derived command_sha256 here fails *open*
    in the opposite direction: an unstable `ps` rendering makes a live worker
    look dead, so reconcile() flips a running job to "orphaned" and recovery
    starts treating its still-active process as debris to clean up.
    """
    current = process_identity(job.get("pid"))
    if current is None:
        return False
    recorded = job.get("worker_identity")
    if recorded is not None:
        return same_process(recorded, current)
    return bool(lock_held)


def group_alive(pgid: int):
    result = subprocess.run(["ps", "-axo", "pgid=,stat="], text=True, capture_output=True, timeout=3)
    if result.returncode:
        raise ValueError("无法核验进程组是否结束")
    return any(len(parts := line.split()) == 2 and parts[0] == str(pgid) and not parts[1].startswith("Z")
               for line in result.stdout.splitlines())


def remove_docker_container(record: dict):
    try:
        inspection = subprocess.run(["docker", "inspect", record["metadata"]["container"]],
                                    capture_output=True, text=True, timeout=10)
        if inspection.returncode:
            if "no such" not in inspection.stderr.lower():
                raise ValueError("Docker 无法确认容器状态，未完成清理")
            return None
        container = json.loads(inspection.stdout)[0]
        labels = container.get("Config", {}).get("Labels") or {}
        if labels.get("benchmark-eval-infra.execution") != record["id"] or labels.get("benchmark-eval-infra.job") != record["job_id"]:
            raise ValueError("容器归属标签不匹配，拒绝终止")
        removed = subprocess.run(["docker", "rm", "--force", container["Id"]],
                                 capture_output=True, text=True, timeout=15)
        if removed.returncode:
            raise ValueError("容器终止失败，未完成清理")
        return container
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Docker 容器清理失败或超时，尚未确认结束") from exc


def terminate_execution(record: dict):
    meta = record["metadata"]
    identity = meta.get("identity")
    current = process_identity(meta.get("pid"))
    if identity is None and current is not None:
        # The identity write can be interrupted between recording the pid and
        # verifying it, leaving a row that nothing could ever reclaim. Rather
        # than trusting the bare pid, re-derive the identity now and accept it
        # only if it still satisfies everything we guarantee about processes we
        # started: our uid, and a session leader (pgid == pid, from
        # start_new_session). A recycled pid almost never matches both, and a
        # mismatch still refuses below.
        if current["uid"] == os.getuid() and current["pgid"] == current["pid"]:
            identity = current
    if current is not None and (identity is None or not same_process(current, identity)):
        raise ValueError("遗留 PID 已被复用或身份未记录，拒绝终止；请人工核对")
    if identity and (identity["uid"] != os.getuid() or identity["pgid"] != identity["pid"]):
        raise ValueError("遗留进程的用户或进程组不匹配，拒绝终止")
    if meta["runtime"] == "docker":
        remove_docker_container(record)
    if current is not None:
        # Recheck immediately before signaling; never kill by a name pattern or
        # an unverified stale PID. Only our start_new_session process group.
        if not same_process(process_identity(identity["pid"]), identity):
            raise ValueError("终止前进程身份发生变化，请重试核验")
        try:
            os.killpg(identity["pgid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 3
        while group_alive(identity["pgid"]) and time.monotonic() < deadline:
            time.sleep(.05)
        if group_alive(identity["pgid"]):
            if not same_process(process_identity(identity["pid"]), identity):
                raise ValueError("父进程已退出但仍有未确认的子进程，请人工处理，未重置实验")
            os.killpg(identity["pgid"], signal.SIGKILL)
            deadline = time.monotonic() + 3
            while group_alive(identity["pgid"]) and time.monotonic() < deadline:
                time.sleep(.05)
    if identity and group_alive(identity["pgid"]):
        raise ValueError("遗留进程组尚未结束，未重置实验")
    if meta.get("pid") is None and meta["runtime"] == "host":
        # No pid was ever recorded, so the process died before or during
        # registration and there is nothing verifiable left to signal. If the
        # pid is genuinely absent there is also nothing running: treat it as
        # reclaimable so the job is not pinned in "orphaned" forever. A pid
        # that *was* recorded but is now gone already falls through above.
        return
