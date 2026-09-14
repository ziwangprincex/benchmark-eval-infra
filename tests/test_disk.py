"""Every deletion in these tests is restricted to pytest's temporary workspace."""
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest

from benchmark_eval_infra.core import disk
from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import run_worker
from benchmark_eval_infra.core.processes import storage_lock
from benchmark_eval_infra.core.service import create_runs, create_grading, get_artifact


@pytest.fixture
def finished(demo, no_launch, tmp_path):
    sources = tmp_path / "originals"
    sources.mkdir()
    (sources / "reference.txt").write_text("reference material" * 100)
    (sources / "rubric.txt").write_text("hidden grading material" * 100)
    data = tmp_path / "tasks.jsonl"
    data.write_text(json.dumps({"id": "one", "prompt": "ADD 2 3", "answer": "5",
        "reference_files": ["reference.txt"], "judge_files": ["rubric.txt"]}) + "\n")
    bench = demo.get_config("benchmarks", "demo-agent")
    bench.update(data_path=str(data), reference_root=str(sources), judge_root=str(sources))
    demo.register("benchmarks", bench)
    id = create_runs(demo, RunRequest(benchmarks=["demo-agent"], models=["mock"], auto_score=False))["ids"][0]
    asyncio.run(run_worker(demo, id))
    grading = create_grading(demo, id)
    asyncio.run(run_worker(demo, grading["id"]))
    assert demo.status(id) == "generated" and demo.status(grading["id"]) == "completed"
    return demo, id, grading["id"], sources


def test_usage_and_preview_do_not_delete_files(finished):
    store, id, grade_id, _ = finished
    before = {str(p): p.read_bytes() for p in store.job_dir(id).rglob("*") if p.is_file()}
    usage = disk.usage(store)
    assert usage["workspace_size"]["bytes"] > 0 and usage["disk_free_bytes"] > 0
    assert {j["id"] for j in usage["jobs"]} == {id, grade_id}
    plan = disk.preview(store, id)
    assert plan["file_count"] == 1 and plan["bytes"] > 0
    assert all(Path(p).read_bytes() == content for p, content in before.items())
    assert plan["files"][0]["path"].endswith("input/references/reference.txt")
    assert not any("/output/" in f["path"] for f in plan["files"])


def test_confirmed_cleanup_preserves_artifacts_logs_inputs_scores_and_originals(finished):
    store, id, grade_id, sources = finished
    snapshots = {j: deepcopy(store.items(j)) for j in (id, grade_id)}
    originals = {p.name: p.read_bytes() for p in sources.iterdir()}
    for job in (id, grade_id):
        root = store.job_dir(job)
        keep = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file() and (p.name in {"task.json", "model.json", "process.log", "result.json"} or "output" in p.parts)}
        plan = disk.preview(store, job)
        assert plan["file_count"] == (1 if job == id else 3)
        with pytest.raises(ValueError, match="明确确认"):
            disk.clean(store, job, plan["plan_id"])
        assert all((root / f["path"]).exists() for f in plan["files"])
        result = disk.clean(store, job, plan["plan_id"], confirm=True)
        assert result["error"] is None
        assert result["deleted_bytes"] == plan["bytes"]
        assert all(not (root / f["path"]).exists() for f in plan["files"])
        assert all(Path(p).read_bytes() == value for p, value in keep.items())
        assert (root / "cleanup" / (plan["plan_id"] + ".result.json")).is_file()
    assert all(store.items(j) == snapshot for j, snapshot in snapshots.items())
    assert all((sources / name).read_bytes() == value for name, value in originals.items())
    row = store.items(id)[0]
    assert get_artifact(store, id, row["id"], "answer.txt").read_text() == "5"
    assert disk.preview(store, grade_id)["file_count"] == 0
    # Regrading reads original sources/canonical output, never the deleted copies.
    new = create_grading(store, id)
    asyncio.run(run_worker(store, new["id"]))
    assert store.items(new["id"])[0]["result"]["score"] == 1


@pytest.mark.parametrize("status", ["running", "queued", "created", "pause_requested", "paused", "failed", "interrupted", "orphaned", "generated_with_errors"])
def test_incomplete_or_related_active_jobs_block_cleanup(finished, status):
    store, id, grade_id, _ = finished
    store.update(grade_id, status=status)
    with pytest.raises(ValueError, match="不能清理"):
        disk.preview(store, id)


def test_new_reference_after_preview_invalidates_plan(finished):
    store, id, _, _ = finished
    plan = disk.preview(store, id)
    copy = store.job_dir(id) / plan["files"][0]["path"]
    store.register("benchmarks", {"id": "reads-copy", "data_path": str(copy)})
    with pytest.raises(ValueError, match="变化"):
        disk.clean(store, id, plan["plan_id"], confirm=True)
    assert copy.exists()
    assert disk.preview(store, id)["file_count"] == 0


def test_file_change_and_source_loss_preserve_copies(finished):
    store, id, grade_id, sources = finished
    plan = disk.preview(store, grade_id)
    changed = store.job_dir(grade_id) / plan["files"][0]["path"]
    changed.write_text("changed after review")
    with pytest.raises(ValueError, match="变化"):
        disk.clean(store, grade_id, plan["plan_id"], confirm=True)
    assert all((store.job_dir(grade_id) / f["path"]).exists() for f in plan["files"])
    (sources / "reference.txt").unlink()
    assert disk.preview(store, id)["file_count"] == 0


def test_symlink_and_hardlink_copies_are_never_deleted(finished, tmp_path):
    store, id, _, _ = finished
    plan = disk.preview(store, id)
    path = store.job_dir(id) / plan["files"][0]["path"]
    outside = tmp_path / "do-not-delete.txt"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    assert disk.preview(store, id)["file_count"] == 0
    with pytest.raises(ValueError):
        disk.clean(store, id, plan["plan_id"], confirm=True)
    assert outside.exists() and path.is_symlink()
    path.unlink()
    os.link(outside, path)
    assert disk.preview(store, id)["file_count"] == 0
    assert outside.exists() and path.exists()


def test_symlink_parent_cannot_escape_workspace(finished):
    store, id, _, sources = finished
    plan = disk.preview(store, id)
    path = store.job_dir(id) / plan["files"][0]["path"]
    parent = path.parent
    parent.rename(parent.with_name("kept-original"))
    parent.symlink_to(sources, target_is_directory=True)
    assert disk.preview(store, id)["file_count"] == 0
    with pytest.raises(ValueError):
        disk.clean(store, id, plan["plan_id"], confirm=True)
    assert (sources / "reference.txt").exists()


def test_expired_or_wrong_plan_is_rejected(finished, monkeypatch):
    store, id, grade_id, _ = finished
    plan = disk.preview(store, id)
    with pytest.raises(ValueError):
        disk.clean(store, id, "../escape", confirm=True)
    with pytest.raises(FileNotFoundError):
        disk.clean(store, grade_id, plan["plan_id"], confirm=True)
    monkeypatch.setattr(disk.time, "time", lambda: plan["expires"] + 1)
    with pytest.raises(ValueError, match="过期"):
        disk.clean(store, id, plan["plan_id"], confirm=True)
    assert (store.job_dir(id) / plan["files"][0]["path"]).exists()


def test_lock_prevents_cleanup_while_workers_or_registration_are_active(finished):
    store, id, _, _ = finished
    plan = disk.preview(store, id)
    with storage_lock(store):
        with pytest.raises(ValueError, match="正在运行任务或清理"):
            disk.clean(store, id, plan["plan_id"], confirm=True)
    with storage_lock(store, exclusive=True):
        with pytest.raises(ValueError):
            store.register("benchmarks", {"id": "new", "data_path": "x"})
    assert (store.job_dir(id) / plan["files"][0]["path"]).is_file()


def test_cleanup_failure_is_audited_without_touching_outputs(finished, monkeypatch):
    store, _, grade_id, _ = finished
    plan = disk.preview(store, grade_id)
    real_unlink = disk.os.unlink
    calls = []
    def fail_second(path, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise PermissionError("test permission denied")
        return real_unlink(path, **kwargs)
    monkeypatch.setattr(disk.os, "unlink", fail_second)
    result = disk.clean(store, grade_id, plan["plan_id"], confirm=True)
    assert len(result["deleted_files"]) == 1 and "permission denied" in result["error"]
    assert (store.job_dir(grade_id) / "cleanup" / (plan["plan_id"] + ".result.json")).is_file()
    assert any(p.name == "result.json" for p in store.job_dir(grade_id).rglob("*"))


def test_untracked_attempt_and_output_scratch_are_conservatively_kept(finished):
    store, id, _, sources = finished
    root = store.job_dir(id)
    untracked = root / "tasks" / store.items(id)[0]["id"] / "aaaaaaaaaaaa" / "input" / "references"
    untracked.mkdir(parents=True)
    (untracked / "reference.txt").write_bytes((sources / "reference.txt").read_bytes())
    output = Path(store.items(id)[0]["result"]["artifact_dir"])
    (output / "large-unknown-file.bin").write_bytes(b"x" * 4096)
    plan = disk.preview(store, id)
    assert plan["file_count"] == 1
    disk.clean(store, id, plan["plan_id"], confirm=True)
    assert (untracked / "reference.txt").exists() and (output / "large-unknown-file.bin").exists()
