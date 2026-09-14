from __future__ import annotations

import asyncio
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .benchmarks import command_manifest, verify_manifest, runtime_manifest, resume_runtime
from .config import Grader, Model
from .executors import generate, grade, write_json
from .processes import control_lock, process_identity, worker_alive, terminate_execution, storage_lock
from .providers import InfraError, Paused
from .store import Store, encode


ACTIVE = {"queued", "running", "pause_requested"}


def lock_available(store: Store, job_id: str):
    with (store.job_dir(job_id) / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False


def reconcile(store: Store, job: dict):
    if job["status"] not in ACTIVE or time.time() - job["updated"] <= 10:
        return job
    # Never take a live worker's lock merely to display its status. A legacy
    # row without a recorded identity is resolved with the lock, which the
    # kernel releases automatically when the holder dies.
    if worker_alive(job, lock_held=not lock_available(store, job["id"]) if job.get("worker_identity") is None else None):
        return job
    with control_lock(store, job["id"]):
        latest = store.job(job["id"])
        held = not lock_available(store, latest["id"]) if latest.get("worker_identity") is None else None
        if latest["status"] not in ACTIVE or time.time() - latest["updated"] <= 10 or worker_alive(latest, lock_held=held):
            return latest
        orphaned = bool(store.executions(job["id"])) or not lock_available(store, job["id"])
        store.update(job["id"], status="orphaned" if orphaned else "interrupted",
                     error="Worker 已退出；请检查并清理本实验遗留进程后恢复" if orphaned else "Worker 已退出，可恢复；已持久化结果保留")
        return store.job(job["id"])


def validate_frozen_job(store: Store, job: dict):
    if resume_runtime(job["config"].get("runtime")) != resume_runtime(runtime_manifest()):
        raise ValueError("评测 core 代码或 Python/依赖版本已变化，请创建新实验；UI 改动不影响恢复，旧结果仍可读取与重评分")
    model = job["config"].get("model")
    if model:
        frozen = Model.model_validate(model)
        for entry in store.registry("models"):
            current = Model.model_validate(entry)
            if current.pool == frozen.pool and (current.concurrency, current.rpm) != (frozen.concurrency, frozen.rpm):
                raise ValueError("共享网关限额与冻结配置不一致；请统一配置或创建新实验")
    if job["kind"] == "generation":
        verify_manifest(job["config"])
    else:
        command = Grader.model_validate(job["config"]["grader"]).command
        if command_manifest(command) != job["config"]["code_manifest"]:
            raise ValueError("评分代码已变化，请创建新的评分版本")


def launch(store: Store, job_id: str):
    reconcile(store, store.job(job_id))
    with storage_lock(store), control_lock(store, job_id):
        job = store.job(job_id)
        if job["status"] in ACTIVE:
            raise ValueError("任务已经在运行或等待暂停，不能重复启动")
        if store.executions(job_id) or not lock_available(store, job_id):
            raise ValueError("实验仍有遗留执行或占用的锁，请先检查并恢复异常任务；不能删除锁文件绕过")
        if job["status"] in {"completed", "generated", "awaiting_external"}:
            raise ValueError("任务已完成；重评分应创建独立评分任务")
        validate_frozen_job(store, job)
        store.update(job_id, status="queued", pid=None, worker_identity=None, error=None)
        try:
            with (store.job_dir(job_id) / "worker.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-m", "benchmark_eval_infra", "--workspace", str(store.root), "worker", job_id],
                    cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=log, start_new_session=True)
            # Worker records its identity after acquiring the lock. Do not
            # overwrite a heartbeat or final status if it has already finished.
            # Record the child's verified identity from the parent, before the
            # worker gets a chance to register its own. Without this there is a
            # window where the row holds a bare pid and no identity, and
            # worker_alive() fails *open*: if the worker dies before line ~166
            # and the OS recycles its pid, both reconcile() and recover_orphan()
            # believe a live worker owns the job and refuse to act, stranding it.
            identity = None
            try:
                identity = process_identity(process.pid)
            except Exception:
                # ps failed; leave identity NULL rather than guessing. The job
                # stays recoverable via lock_available()'s liveness evidence.
                pass
            with store.db() as db:
                db.execute("UPDATE jobs SET pid=?,worker_identity=? WHERE id=? AND pid IS NULL",
                           (process.pid, encode(identity) if identity else None, job_id))
            store.event(job_id, "Worker 已独立启动；关闭浏览器/SSH 不会停止执行")
        except Exception:
            store.update(job_id, status="failed", error="无法启动 Worker")
            raise
    return store.job(job_id)


def request_pause(store: Store, job_id: str):
    reconcile(store, store.job(job_id))
    # Serialize the accepted pause with finalization/automatic grader launch.
    with control_lock(store, job_id):
        status = store.status(job_id)
        if status in {"pause_requested", "paused"}:
            return store.job(job_id)
        if status not in {"running", "queued"}:
            raise ValueError("只有正在运行的任务可以暂停；生成与评分任务需分别暂停")
        store.update(job_id, status="pause_requested")
        store.event(job_id, "已接受暂停：停止分发新任务，等待在途任务落盘，不自动启动后续评分")
    return store.job(job_id)


def recover_orphan(store: Store, job_id: str, confirm: bool = False):
    if not confirm:
        raise ValueError("此操作会终止已核验属于本实验的遗留进程/容器，请明确确认")
    with control_lock(store, job_id):
        job = store.job(job_id)
        if job["status"] in {"completed", "generated", "awaiting_external"}:
            raise ValueError("已完成的实验不需要异常恢复")
        if worker_alive(job, lock_held=not lock_available(store, job_id) if job.get("worker_identity") is None else None):
            raise ValueError("Worker 仍存活，拒绝强制重置；请先使用优雅暂停")
        if job["status"] == "queued" and time.time() - job["updated"] < 10:
            raise ValueError("Worker 尚在启动，请稍后检查")
        for execution in store.executions(job_id):
            terminate_execution(execution)
            store.execution(execution["id"], job_id, execution["metadata"], status="reclaimed")
            store.event(job_id, f"已核验并清理遗留执行 {execution['id']}")
        if not lock_available(store, job_id):
            raise ValueError("锁仍被未确认的进程持有，未重置。请人工核对本实验的进程；不要删除 worker.lock")
        with store.db() as db:
            db.execute("UPDATE items SET status='pending',error=NULL WHERE job_id=? AND status='running'", (job_id,))
        store.update(job_id, status="paused", pid=None, worker_identity=None, error=None)
        store.event(job_id, "异常恢复完成，状态为 paused。已完成答案未修改；请显式恢复，可能重试未落盘的请求")
    return store.job(job_id)


async def run_worker(store: Store, job_id: str):
    with storage_lock(store), (store.job_dir(job_id) / "worker.lock").open("a") as lock:
        deadline = time.monotonic() + 2
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    store.event(job_id, "Worker 启动时锁仍被占用，未重复执行；请查看现有 Worker 或异常恢复")
                    return
                await asyncio.sleep(.05)
        store.worker_lock_fd = lock.fileno()
        try:
            await _run_locked(store, job_id)
        finally:
            store.worker_lock_fd = None

async def _run_locked(store: Store, job_id: str):
    job = store.job(job_id)
    if job["status"] not in ACTIVE | {"created", "interrupted", "paused", "failed", "generated_with_errors", "completed_with_errors"}:
        return
    if store.executions(job_id):
        store.update(job_id, status="orphaned", error="有未回收的旧执行，未启动新任务")
        return
    try:
        validate_frozen_job(store, job)
    except Exception as exc:
        store.update(job_id, status="failed", error=store.redact(str(exc)))
        return
    if job["status"] == "pause_requested":
        store.update(job_id, status="paused")
        return
    store.update(job_id, pid=os.getpid(), worker_identity=process_identity(os.getpid()), heartbeat=time.time(), error=None)
    with store.db() as db:
        # A queued pause may arrive between the read and the worker startup.
        db.execute("UPDATE jobs SET status='running' WHERE id=? AND status!='pause_requested'", (job_id,))
        db.execute("UPDATE items SET status='pending',error=NULL WHERE job_id=? AND status IN ('running','error')", (job_id,))
    stop_event, pause_event = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    def signal_pause():
        pause_event.set()
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_pause)

    def refresh_stop():
        if store.status(job_id) == "pause_requested":
            signal_pause()

    async def heartbeat():
        # A heartbeat failure (e.g. "database is locked" under a long writer,
        # or the job row disappearing) must never escape: this task is awaited
        # from the finally block below, and an exception there would skip the
        # whole finalization section, abandoning the job in "running".
        while True:
            try:
                refresh_stop()
                store.update(job_id, heartbeat=time.time())
            except Exception as exc:
                heartbeat_errors.append(store.redact(str(exc))[:500])
            await asyncio.sleep(.5)

    heartbeat_errors: list[str] = []
    heart = asyncio.create_task(heartbeat())
    queue = asyncio.Queue()
    for row in store.items(job_id, "pending"):
        queue.put_nowait(row["input"])
    errors = []
    blocking_error = False

    async def consumer():
        nonlocal blocking_error
        while not stop_event.is_set():
            refresh_stop()
            if stop_event.is_set():
                return
            try:
                task = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            store.item_status(job_id, task["id"], "running")
            try:
                result = await (generate if job["kind"] == "generation" else grade)(store, job, task, stop_event.is_set)
                store.finish_item(job_id, task["id"], result)
            except Paused:
                store.item_status(job_id, task["id"], "pending")
                stop_event.set()
            except Exception as exc:
                error = store.redact(str(exc))[:2000]
                if not isinstance(exc, InfraError) or exc.fatal:
                    blocking_error = True
                if isinstance(exc, InfraError) and exc.fatal:
                    stop_event.set()
                errors.append(error)
                # Recording the failure can itself fail (locked database). That
                # must not propagate out of the consumer: gather would then skip
                # finalization and leave sibling consumers running.
                try:
                    store.item_status(job_id, task["id"], "error", error)
                    store.event(job_id, f"任务 {task['task_id']}: {error}")
                except Exception as report_failure:
                    errors.append(store.redact(str(report_failure))[:500])
                    blocking_error = True
                    stop_event.set()
            finally:
                queue.task_done()
    cancelled = False
    try:
        # return_exceptions keeps one consumer's unexpected failure from
        # propagating before its siblings are done: an escaping exception here
        # would skip finalization entirely and strand in-flight subprocesses.
        outcomes = await asyncio.gather(*(consumer() for _ in range(job["config"]["concurrency"])),
                                        return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, asyncio.CancelledError):
                cancelled = True
            elif isinstance(outcome, BaseException):
                errors.append(store.redact(str(outcome))[:2000])
                blocking_error = True
    except asyncio.CancelledError:
        cancelled = True
    finally:
        heart.cancel()
        try:
            await heart
        except BaseException:
            # Includes CancelledError on the normal path. Any other failure has
            # already been collected into heartbeat_errors; never let it escape
            # a finally block and skip the finalization below.
            pass
        errors.extend(heartbeat_errors)
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)
    with control_lock(store, job_id):
        state = store.job(job_id)
        if store.executions(job_id):
            status = "orphaned"
        elif cancelled or pause_event.is_set() or state["status"] == "pause_requested":
            status = "paused"
        elif errors:
            drained = not state["counts"].get("pending", 0) and not state["counts"].get("running", 0)
            partial = not blocking_error and drained and state["counts"].get("done", 0) > 0
            if not partial:
                status = "failed"
            else:
                status = "generated_with_errors" if job["kind"] == "generation" else "completed_with_errors"
        elif state["counts"].get("done", 0) == state["total"]:
            status = "generated" if job["kind"] == "generation" else "completed"
        else:
            status = "paused"
        error = errors[0] if errors else None
        if status == "orphaned":
            error = "仍有未确认结束的执行，请检查并清理后恢复" + (f"；{error}" if error else "")
        elif status == "generated_with_errors":
            error = f"已生成 {state['counts'].get('done', 0)}/{state['total']}；{state['counts'].get('error', 0)} 项待补测。首个错误：{error}"
        elif status == "completed_with_errors":
            error = f"已评分 {state['counts'].get('done', 0)}/{state['total']}；{state['counts'].get('error', 0)} 项未评分，成绩为暂定。首个错误：{error}"
        store.update(job_id, status=status, error=error, heartbeat=time.time())
        store.event(job_id, f"本轮结束: {status}；完成 {state['counts'].get('done', 0)}/{state['total']}")
        write_json(store.job_dir(job_id) / "manifest.json", store.job(job_id))
        if status in {"generated", "generated_with_errors"} and job["config"].get("auto_score"):
            from .service import create_grading
            try:
                create_grading(store, job_id, automatic=True)
            except Exception as exc:
                store.event(job_id, "自动评分未启动；生成结果已保留：" + store.redact(str(exc)))
    if cancelled:
        raise asyncio.CancelledError
    # A generation repair can finish while its previous automatic grader is
    # still running. Once that grader stops, catch up under the parent's lock;
    # this never overrides a pause or starts a second concurrent judge batch.
    if job["kind"] == "grading" and job["config"].get("automatic") and status in {"completed", "completed_with_errors", "failed"}:
        from .service import create_grading
        parent_id = job["parent_id"]
        with control_lock(store, parent_id):
            parent = store.job(parent_id)
            if parent["status"] in {"generated", "generated_with_errors"} and parent["config"].get("auto_score"):
                try:
                    create_grading(store, parent_id, automatic=True)
                except Exception as exc:
                    store.event(parent_id, "补充自动评分未启动，已有评分保留：" + store.redact(str(exc)))
