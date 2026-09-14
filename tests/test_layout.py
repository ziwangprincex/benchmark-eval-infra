"""Guard the core/app split and renamed public entrypoints."""
import ast
import importlib
import json
from pathlib import Path
import shlex
from types import SimpleNamespace
import tomllib

from benchmark_eval_infra.app.remote import remote_call
from benchmark_eval_infra.core.benchmarks import runtime_manifest
from benchmark_eval_infra.core.config import Remote
from benchmark_eval_infra.core.service import dispatch


ROOT = Path(__file__).resolve().parents[1]


def test_project_and_console_names_resolve_to_new_package():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["project"]["name"] == "benchmark-eval-infra"
    entry = config["project"]["scripts"]["benchmark-eval-infra"]
    module, name = entry.split(":")
    assert module == "benchmark_eval_infra.app.cli"
    assert callable(getattr(importlib.import_module(module), name))
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["benchmark_eval_infra"]
    assert wheel["force-include"]["examples"] == "benchmark_eval_infra/examples"


def test_core_does_not_import_application_layer():
    for path in (ROOT / "benchmark_eval_infra" / "core").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("benchmark_eval_infra.app"), path
                assert not (node.level > 1 and (node.module or "").startswith("app")), path
            elif isinstance(node, ast.Import):
                assert not any(n.name.startswith("benchmark_eval_infra.app") for n in node.names), path


def test_runtime_manifest_separates_application_audit_from_core():
    manifest = runtime_manifest()
    paths = manifest["core"]
    assert {"core/engine.py", "core/config.py", "core/providers.py", "core/executors.py"} <= paths.keys()
    assert not any(p.startswith("app/") for p in paths)
    assert {"app/cli.py", "app/streamlit_app.py", "__main__.py"} <= manifest["audit"].keys()
    assert all((ROOT / "benchmark_eval_infra" / p).is_file() for p in paths)


def test_demo_registration_finds_relocated_source_examples(store):
    result = dispatch(store, "demo", {})
    assert result["ok"]
    for benchmark in store.registry("benchmarks"):
        assert Path(benchmark["data_path"]).is_file()
        if benchmark.get("command"):
            assert Path(benchmark["command"]["code_dir"]).is_dir()
    assert len(store.registry("benchmarks")) == 2


def test_remote_rpc_uses_renamed_module_without_shell_interpolation(monkeypatch):
    captured = {}
    def run(argv, **kwargs):
        captured.update(argv=argv, **kwargs)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "result": {"ok": True}}), stderr="")
    monkeypatch.setattr("benchmark_eval_infra.app.remote.subprocess.run", run)
    remote = Remote(id="test", host="test-alias", python="/venv with spaces/bin/python", workspace="/workspace with spaces")
    assert remote_call(remote, "overview", {}) == {"ok": True}
    assert shlex.split(captured["argv"][-1]) == [remote.python, "-m", "benchmark_eval_infra", "--workspace", remote.workspace, "rpc"]
    assert "StrictHostKeyChecking=yes" in captured["argv"]
    assert json.loads(captured["input"])["action"] == "overview"
