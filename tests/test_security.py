import io
import json
import stat
import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmark_eval_infra.core.benchmarks import read_tasks
from benchmark_eval_infra.core.config import Benchmark, Remote
from benchmark_eval_infra.core.executors import artifacts, validate_score
from benchmark_eval_infra.core.providers import InfraError
from benchmark_eval_infra.app.server import streamlit_command
from benchmark_eval_infra.core.service import dispatch, import_bundle


def archive(name, value="data", symlink=False):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        info = zipfile.ZipInfo(name)
        if symlink:
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, value)
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["../escape.txt", "/tmp/escape.txt", "a/../../b", "a\\b", ".env", "nested/credentials.json"])
def test_zip_blocks_traversal_and_credentials(store, name):
    with pytest.raises(ValueError):
        import_bundle(store, archive(name), "project.zip")


def test_zip_blocks_symlinks_and_duplicate_paths(store):
    with pytest.raises(ValueError):
        import_bundle(store, archive("link", "../secret", symlink=True), "project.zip")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("a", "first")
        with pytest.warns(UserWarning):
            z.writestr("a", "second")
    with pytest.raises(ValueError, match="重复路径"):
        import_bundle(store, buffer.getvalue(), "project.zip")


def test_upload_only_stages_code_without_running_it(store):
    result = import_bundle(store, archive("setup.py", "raise Exception('must not execute')"), "project.zip")
    assert result["executed"] is False
    assert (Path(result["directory"]) / "setup.py").is_file()


def test_reference_paths_and_gold_projection(tmp_path):
    (tmp_path / "reference.txt").write_text("allowed input")
    (tmp_path / "gold.txt").write_text("hidden rubric")
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"id": "task-a", "prompt": "do work", "answer": "gold", "rubric": "hidden", "category": "demo", "reference_files": ["reference.txt"], "judge_files": ["gold.txt"]}) + '\n' +
                    json.dumps({"id": "task-b", "prompt": "different question", "answer": "other"}) + '\n')
    bench = Benchmark(id="b", data_path=str(path), adapter="command", kind="agent", input_fields=["category"], judge_fields=["rubric"], command={"argv": ["python"], "code_dir": str(tmp_path)})
    tasks = read_tasks(bench, repeats=2)
    assert len({t["id"] for t in tasks}) == 4
    assert tasks[0]["context"] == {"category": "demo"}
    assert tasks[0]["gold"]["rubric"] == "hidden"
    assert tasks[0]["judge_references"][0]["name"] == "gold.txt"
    assert "gold" not in tasks[0]["messages"][0]["content"]
    path.write_text(json.dumps({"id": "same-id", "prompt": "q1", "answer": "1"}) + '\n' + json.dumps({"id": "same-id", "prompt": "q2", "answer": "2"}) + '\n')
    with pytest.raises(ValueError, match="重复"):
        read_tasks(bench)
    path.write_text(json.dumps({"prompt": "q", "reference_files": ["../outside"]}))
    with pytest.raises(ValueError, match="越过"):
        read_tasks(bench)


def test_explicit_input_fields_cannot_leak_judge_fields():
    with pytest.raises(ValidationError, match="评分侧"):
        Benchmark(id="b", data_path="x.jsonl", judge_fields=["rubric"], input_fields=["rubric"])


@pytest.mark.parametrize("name", ["../outside", "/tmp/absolute", "a/../../outside"])
def test_artifacts_must_be_relative_and_contained(tmp_path, name):
    with pytest.raises(InfraError):
        artifacts(tmp_path, [name])


def test_credential_storage_permissions_and_no_readback(store):
    dispatch(store, "model.save", {"config": {"id": "m", "model": "m", "provider": "anthropic", "base_url": "https://gateway.test", "api_key_env": "SECRET_NAME"}, "key": "secret-value-abc"})
    assert (store.root / "credentials.json").stat().st_mode & 0o777 == 0o600
    result = dispatch(store, "overview", {})
    assert "secret-value-abc" not in json.dumps(result)
    assert result["models"][0]["has_key"]
    store.attempt("job", "task", {"error": "secret-value-abc"})
    assert "secret-value-abc" not in json.dumps(store.history("job"))


def test_job_details_redact_display_copy_without_changing_saved_answer(demo, no_launch):
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs, export_run
    key = "test-display-only-secret"
    demo.set_key("TEST_DISPLAY_KEY", key)
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    row = demo.items(run_id)[0]
    result = {"text": key, "outcome": "completed", "artifacts": [], "input_tokens": 0}
    demo.attempt(run_id, row["id"], {"status": "ok", "response": result})
    demo.finish_item(run_id, row["id"], result)
    shown = dispatch(demo, "job.get", {"id": run_id})
    assert key not in json.dumps(shown)
    assert shown["items"][0]["result"]["text"] == "[REDACTED]"
    assert shown["items"][0]["result"]["input_tokens"] == 0
    assert demo.item(run_id, row["id"])["result"] == result
    with zipfile.ZipFile(export_run(demo, run_id)) as bundle:
        assert not any("parsed_responses" in name or name.endswith("sqlite3") for name in bundle.namelist())
        assert all(key.encode() not in bundle.read(name) for name in bundle.namelist())


def test_numeric_credential_export_keeps_valid_json_and_checksums(demo, no_launch):
    import hashlib
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs, export_run
    demo.set_key("TEST_NUMERIC_KEY", "0")
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    original = {"text": "credential=0", "outcome": "completed", "artifacts": [],
                "input_tokens": 10, "output_tokens": 0, "metadata": {"v0": 0.5}}
    for row in demo.items(run_id):
        demo.finish_item(run_id, row["id"], original)
    with zipfile.ZipFile(export_run(demo, run_id)) as bundle:
        for name in bundle.namelist():
            if name.endswith(".json"):
                json.loads(bundle.read(name))
            elif name.endswith(".jsonl"):
                for line in bundle.read(name).decode().splitlines():
                    entry = json.loads(line)
                    assert entry["repeat"] == 0
                    assert entry["result"]["input_tokens"] == 10
                    assert entry["result"]["output_tokens"] == 0
                    assert entry["result"]["metadata"] == {"v0": 0.5}
                    assert entry["result"]["text"] == "credential=[REDACTED]"
        for line in bundle.read("SHA256SUMS").decode().splitlines():
            checksum, name = line.split("  ", 1)
            assert hashlib.sha256(bundle.read(name)).hexdigest() == checksum
    assert all(row["result"] == original for row in demo.items(run_id))


@pytest.mark.parametrize("host", ["-oProxyCommand=bad", "alias;echo bad", "alias\nother", "user@host $(cmd)"])
def test_ssh_target_does_not_allow_options_or_shell_syntax(host):
    with pytest.raises(ValidationError):
        Remote(id="r", host=host, python="/venv/bin/python", workspace="/workspace")


@pytest.mark.parametrize("score", [float("nan"), float("inf"), True, "0.5", None])
def test_invalid_scores_rejected(score):
    with pytest.raises(InfraError):
        validate_score({"score": score})


def test_streamlit_launch_keeps_loopback_and_browser_protection():
    command = streamlit_command(8765)
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert Path(command[4]).name == "streamlit_app.py"
    assert "--server.address=127.0.0.1" in command
    assert "--server.enableCORS=true" in command
    assert "--server.enableXsrfProtection=true" in command
    assert "--server.enableStaticServing=false" in command
    assert "--browser.gatherUsageStats=false" in command
    assert "--server.maxUploadSize=48" in command
    for bad_port in (0, -1, 65536):
        with pytest.raises(ValueError):
            streamlit_command(bad_port)
