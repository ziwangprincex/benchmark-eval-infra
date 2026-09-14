"""Preview-first cleanup of verified duplicate attachments, never result files."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

from .config import digest, file_hash
from .processes import control_lock, storage_lock
from .store import Store, encode


FINISHED = {"generated", "completed", "awaiting_external"}
PLAN_TTL = 15 * 60


def _size(path: Path):
    total, files, skipped = 0, 0, 0
    if path.is_symlink() or not path.is_dir():
        return {"bytes": 0, "files": 0, "skipped": 1}
    def walk_error(_):
        nonlocal skipped
        skipped += 1
    for folder, dirs, names in os.walk(path, followlinks=False, onerror=walk_error):
        for name in list(dirs):
            if (Path(folder) / name).is_symlink():
                dirs.remove(name)
                skipped += 1
        for name in names:
            try:
                info = (Path(folder) / name).lstat()
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    files += 1
                else:
                    skipped += 1
            except OSError:
                skipped += 1
    return {"bytes": total, "files": files, "skipped": skipped}


def usage(store: Store):
    records = []
    for job in store.jobs():
        config = job["config"]
        records.append({"id": job["id"], "kind": job["kind"], "status": job["status"],
                        "benchmark": config.get("benchmark_id") or config.get("benchmark", {}).get("id", ""),
                        **_size(store.job_dir(job["id"]))})
    return {"workspace": str(store.root), "workspace_size": _size(store.root),
            "disk_free_bytes": shutil.disk_usage(store.root).free, "jobs": records,
            "note": "按文件内容大小统计；实际磁盘回收量受文件系统影响。扫描不删除文件。"}


@contextmanager
def _parent_fd(root: Path, relative: str):
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or any(p in {".", ".."} for p in parts):
        raise ValueError("文件路径不在允许的清理范围内")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


def _signature(root: Path, relative: str):
    with _parent_fd(root, relative) as (parent, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as file:
            before = os.fstat(file.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError("跳过链接或非普通文件")
            checksum = hashlib.sha256()
            for block in iter(lambda: file.read(1024 * 1024), b""):
                checksum.update(block)
            after = os.fstat(file.fileno())
            identity = lambda info: [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
            if identity(before) != identity(after):
                raise ValueError("文件正在变化，请稍后重新预览")
            return {"identity": identity(after), "bytes": after.st_size, "sha256": checksum.hexdigest()}


def _protected_paths(store: Store):
    protected = set()
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"source", "data_path", "reference_root", "judge_root", "code_dir", "artifact_dir"} and isinstance(child, str) and child:
                    path = Path(child)
                    if path.is_absolute():
                        protected.add(path.resolve())
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    with store.db() as db:
        for table, columns in (("jobs", ("config",)), ("items", ("input", "result")), ("registry", ("config",))):
            for column in columns:
                for row in db.execute(f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL"):
                    visit(json.loads(row[0]))
    return protected


def _eligible(store: Store, job_id: str):
    job = store.job(job_id)
    family_id = job["parent_id"] or job_id
    family = [j for j in store.jobs() if j["id"] == family_id or j["parent_id"] == family_id]
    for member in family:
        if member["status"] not in FINISHED:
            raise ValueError("本实验或相关评分仍未结束。运行、暂停、待补测和待恢复的任务不能清理。")
        # A FINISHED status was itself the last write under control_lock, so no
        # worker can still be producing files; re-checking process liveness
        # here would wrongly flag the in-process test/CLI runner as active.
        if store.executions(member["id"]):
            raise ValueError("还有未回收的执行记录，请先处理异常任务")
    return job, family


def _candidates(store: Store, job_id: str):
    job, family = _eligible(store, job_id)
    items = {row["id"]: row for row in store.items(job_id)}
    protected = _protected_paths(store)
    with store.db() as db:
        executions = db.execute("SELECT metadata FROM executions WHERE job_id=? AND status='finished'", (job_id,)).fetchall()
    root = store.job_dir(job_id)
    found, skipped, source_checks = {}, Counter(), {}
    for row in executions:
        metadata = json.loads(row[0])
        item = items.get(metadata.get("item_id"))
        attempt = Path(metadata.get("attempt_dir", ""))
        if not item or item["status"] != "done" or not attempt.is_relative_to(root):
            skipped["未确认完成的执行记录"] += 1
            continue
        parts = attempt.relative_to(root).parts
        if len(parts) != 3 or parts[:2] != ("tasks", item["id"]) or not re.fullmatch(r"[0-9a-f]{12}", parts[2]):
            skipped["目录格式不符合工作台约定"] += 1
            continue
        task = item["input"]
        copies = []
        for field, subfolder in (("references", "input/references"), ("judge_references", "input/judge_references")):
            for ref in task.get(field, []):
                copies.append((subfolder + "/" + ref["name"], ref["source"], ref["sha256"]))
        generation = task.get("generation") or {}
        for artifact in generation.get("artifacts", []):
            if generation.get("artifact_dir"):
                copies.append(("generated/" + artifact["name"], str(Path(generation["artifact_dir"]) / artifact["name"]), artifact["sha256"]))
        for name, source, checksum in copies:
            relative = str(attempt.relative_to(root) / name)
            path = root / relative
            try:
                if any(path.resolve() == p or path.resolve().is_relative_to(p) for p in protected):
                    skipped["仍被其他配置或评分引用"] += 1
                    continue
                info = _signature(root, relative)
                original = Path(source)
                if source not in source_checks:
                    source_checks[source] = file_hash(original) if original.is_file() and not original.is_symlink() else None
                if source_checks[source] != checksum or info["sha256"] != checksum:
                    skipped["源文件缺失、变化或副本内容不一致"] += 1
                    continue
                found[relative] = {"path": relative, "source": source, **info}
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                skipped["链接、权限或文件变化，保留未删"] += 1
    files = sorted(found.values(), key=lambda f: f["path"])
    return {"job_id": job_id, "files": files, "file_count": len(files),
            "bytes": sum(f["bytes"] for f in files), "skipped": dict(skipped),
            "family": {j["id"]: j["status"] for j in family},
            "policy": "只清理已结束执行的重复附件；源文件须存在且校验一致。所有输出、日志、任务描述和评分记录都保留。"}


def _write_new(root: Path, relative: str, value):
    with _parent_fd(root, relative) as (parent, name):
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(encode(value))
            file.flush()
            os.fsync(file.fileno())


def preview(store: Store, job_id: str):
    with control_lock(store, job_id):
        plan = _candidates(store, job_id)
        root = store.job_dir(job_id)
        (root / "cleanup").mkdir(mode=0o700, exist_ok=True)
        plan.update(plan_id=uuid.uuid4().hex, created=time.time(), expires=time.time() + PLAN_TTL)
        _write_new(root, "cleanup/" + plan["plan_id"] + ".json", plan)
    return plan


def clean(store: Store, job_id: str, plan_id: str, confirm: bool = False):
    if not confirm:
        raise ValueError("清理会删除预览中的附件副本，请先查看清单并明确确认")
    if not re.fullmatch(r"[0-9a-f]{32}", plan_id):
        raise ValueError("清理预览编号无效，请重新预览")
    root = store.job_dir(job_id)
    with storage_lock(store, exclusive=True), control_lock(store, job_id):
        # Block even legacy workers which do not yet participate in storage.lock.
        if any(j["status"] in {"created", "queued", "running", "pause_requested"} for j in store.jobs()):
            raise ValueError("工作区有任务正在运行或准备运行，请等结束后清理")
        with _parent_fd(root, "cleanup/" + plan_id + ".json") as (parent, name):
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(fd, "r", encoding="utf-8") as file:
                plan = json.load(file)
        if plan["job_id"] != job_id or time.time() > plan["expires"]:
            raise ValueError("清理预览已过期或不属于本实验，请重新预览")
        current = _candidates(store, job_id)
        if digest({k: plan[k] for k in current}) != digest(current):
            raise ValueError("预览后文件或实验状态有变化，尚未删除任何文件，请重新预览")
        job, family = _eligible(store, job_id)
        from contextlib import ExitStack
        with ExitStack() as locks:
            for member in family:
                lock = locks.enter_context((store.job_dir(member["id"]) / "worker.lock").open("a"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError("实验文件仍被后台进程占用，请稍后重试") from None
            marker = "cleanup/" + plan_id
            _write_new(root, marker + ".started.json", {"started": time.time(), "file_count": current["file_count"]})
            deleted, failure = [], None
            store.event(job_id, f"用户确认清理预览 {plan_id}：{current['file_count']} 个附件副本，共 {current['bytes']} 字节")
            try:
                for entry in current["files"]:
                    if file_hash(Path(entry["source"])) != entry["sha256"] or _signature(root, entry["path"]) != {k: entry[k] for k in ("identity", "bytes", "sha256")}:
                        raise ValueError("清理期间文件发生变化，已停止；请查看清理记录")
                    with _parent_fd(root, entry["path"]) as (parent, name):
                        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                        if [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] != entry["identity"]:
                            raise ValueError("删除前文件发生变化，已停止")
                        os.unlink(name, dir_fd=parent)
                    deleted.append(entry)
            except (OSError, ValueError) as exc:
                failure = str(exc)
            result = {"job_id": job_id, "plan_id": plan_id, "deleted_files": [f["path"] for f in deleted],
                      "deleted_bytes": sum(f["bytes"] for f in deleted), "error": failure, "finished": time.time()}
            _write_new(root, marker + ".result.json", result)
            store.event(job_id, f"清理结束：删除 {len(deleted)} 个附件副本、{result['deleted_bytes']} 字节；记录 cleanup/{plan_id}.result.json" + ("；部分清理失败：" + failure if failure else ""))
            return result
