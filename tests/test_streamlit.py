"""UI reruns must never act as a scheduler or repeat a paid submission."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from benchmark_eval_infra.app.client import Workbench
from benchmark_eval_infra.app.server import serve
from benchmark_eval_infra.core.service import dispatch


APP = Path(__file__).resolve().parents[1] / "benchmark_eval_infra/app/streamlit_app.py"


def widget(app, kind, label):
    return next(w for w in getattr(app, kind) if w.label.removesuffix(" :red[*]") == label)


def click(app, label):
    widget(app, "button", label).click().run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def navigate(app, page):
    app.radio(key="navigation").set_value(page).run()
    assert not app.exception, [e.message for e in app.exception]
    return app


@pytest.fixture
def ui(store, monkeypatch):
    monkeypatch.setenv("EVALINFRA_WORKSPACE", str(store.root))
    return AppTest.from_file(str(APP), default_timeout=15).run()


def test_empty_ui_and_demo_registration_are_explicit(ui, store):
    assert not ui.exception
    assert not store.jobs() and not store.registry("models")
    for _ in range(2):
        ui.run()
    assert not store.registry("models")
    click(ui, "载入离线样例")
    assert len(store.registry("benchmarks")) == 2
    assert len(store.registry("models")) == 1
    assert not store.jobs()


def test_editing_preflight_and_reruns_never_start_a_job(ui, store):
    click(ui, "载入离线样例")
    navigate(ui, "新建实验")
    widget(ui, "multiselect", "Benchmarks").set_value(["demo-chat", "demo-agent"])
    widget(ui, "number_input", "每个实验的任务并发").set_value(2)
    ui.run()
    click(ui, "静态预检（不调用模型）")
    assert len(ui.success) == 2
    assert not store.jobs()
    click(ui, "启动实验")
    assert any("确认" in e.value for e in ui.error)
    assert not store.jobs()


def test_submit_runs_once_and_page_refresh_does_not_repeat(ui, store, no_launch):
    click(ui, "载入离线样例")
    navigate(ui, "新建实验")
    widget(ui, "multiselect", "Benchmarks").set_value(["demo-chat", "demo-agent"])
    widget(ui, "checkbox", "确认数据使用许可、模型和预算，允许启动本次实验").check()
    click(ui, "启动实验")
    assert len(store.jobs()) == 2
    assert ui.radio(key="navigation").value == "实验运行"
    for _ in range(3):
        ui.run()
    assert len(store.jobs()) == 2 and not ui.exception
    navigate(ui, "结果对比")
    navigate(ui, "新建实验")
    ui.run()
    assert len(store.jobs()) == 2


def test_failed_submission_is_consumed_until_new_draft(ui, store, monkeypatch):
    click(ui, "载入离线样例")
    original = Workbench.call
    submissions = []
    def fail(self, action, payload=None):
        if action == "run.create":
            submissions.append(payload)
            raise ValueError("SSH reply lost after possible submission")
        return original(self, action, payload)
    monkeypatch.setattr(Workbench, "call", fail)
    navigate(ui, "新建实验")
    widget(ui, "checkbox", "确认数据使用许可、模型和预算，允许启动本次实验").check()
    click(ui, "启动实验")
    assert len(submissions) == 1
    ui.run()
    ui.run()
    assert len(submissions) == 1
    assert any("已提交" in w.value for w in ui.warning)
    click(ui, "创建新的提交草稿")
    assert any(b.label == "启动实验" for b in ui.button)
    assert len(submissions) == 1


def test_anthropic_form_saves_and_clears_secret(ui, store):
    navigate(ui, "模型与网关")
    widget(ui, "selectbox", "协议").set_value("anthropic").run()
    for label, value in {"配置 ID": "claude-test", "模型名称": "test-only-model", "网关 base_url": "https://gateway.test",
                         "凭据环境变量名": "TEST_CLAUDE_KEY", "API Key（留空保留原值）": "test-only-secret"}.items():
        widget(ui, "text_input", label).set_value(value)
    widget(ui, "text_area", "extra_body（原生 JSON 参数）").set_value('{"thinking":{"type":"enabled","budget_tokens":1024}}')
    click(ui, "保存模型")
    model = store.get_config("models", "claude-test")
    assert model["provider"] == "anthropic" and model["token_limit_param"] == "max_tokens"
    assert model["extra_body"]["thinking"]["budget_tokens"] == 1024
    assert store.key("TEST_CLAUDE_KEY") == "test-only-secret"
    assert widget(ui, "text_input", "API Key（留空保留原值）").value == ""
    assert "test-only-secret" not in json.dumps(dispatch(store, "overview", {}))
    assert not store.jobs()


def test_openai_completion_token_field_survives_edit(ui, store):
    dispatch(store, "model.save", {"config": {"id": "reasoner", "model": "test", "base_url": "https://gateway.test/v1",
        "api_key_env": "KEY", "token_limit_param": "max_completion_tokens", "max_tokens": 2048, "extra_body": {"reasoning_effort": "high"}}})
    navigate(ui, "模型与网关")
    widget(ui, "selectbox", "编辑或新增模型").set_value("reasoner").run()
    assert widget(ui, "selectbox", "Token 上限字段").value == "max_completion_tokens"
    click(ui, "保存模型")
    assert store.get_config("models", "reasoner")["extra_body"] == {"reasoning_effort": "high"}


def test_benchmark_form_validates_local_data_without_running(ui, store, tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"id":"1","prompt":"q","answer":"a"}\n')
    navigate(ui, "Benchmarks")
    widget(ui, "text_area", "Benchmark 配置（YAML / JSON）").set_value(json.dumps({"id": "custom", "data_path": str(path), "grader": {"type": "exact_match"}}))
    click(ui, "验证数据并保存 Benchmark")
    assert store.get_config("benchmarks", "custom")["data_path"] == str(path)
    assert not store.jobs()


def test_onboarding_guides_method_pilot_and_summary_without_starting_jobs(ui, store):
    navigate(ui, "接入与远程")
    guide = "\n".join(item.value for item in ui.markdown)
    for step in ("准备数据与方法", "核对评分脚本", "运行小样本并核对", "全量与官方汇总"):
        assert step in guide
    assert not store.jobs() and not store.registry("benchmarks")
    navigate(ui, "Benchmarks")
    assert any(e.label == "接入前：把题目和评分方法分开" for e in ui.expander)
    help_text = "\n".join(item.value for item in ui.markdown)
    assert "judge_fields" in help_text and "不会自动做逐条 Rubric 加权" in help_text
    click(ui, "验证数据并保存 Benchmark")
    assert not store.jobs() and not store.registry("benchmarks")
    navigate(ui, "实验运行")
    click(ui, "载入离线样例")
    navigate(ui, "新建实验")
    assert any(e.label == "全量前怎么核对小样本？" for e in ui.expander)
    assert any("静态预检不验证评分是否正确" in e.value for e in ui.caption)
    # Guidance is not another approval gate and cannot launch work on refresh.
    assert len(ui.checkbox) == 2
    ui.run()
    assert not store.jobs()


def test_pilot_details_offer_checks_without_automatically_starting_full_run(ui, store, no_launch):
    import asyncio
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.engine import run_worker
    from benchmark_eval_infra.core.service import create_runs
    dispatch(store, "demo", {})
    run_id = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["offline-demo"], limit=1, auto_score=False))["ids"][0]
    asyncio.run(run_worker(store, run_id))
    ui.run()
    widget(ui, "selectbox", "查看实验详情").set_value(run_id).run()
    assert not ui.exception
    assert any(e.label == "小样本验收：核对后再跑全量" for e in ui.expander)
    text = "\n".join(item.value for item in ui.markdown)
    assert "逐项理由" in text and "新建一次全量实验" in text
    ui.run()
    assert len(store.jobs()) == 1 and store.status(run_id) == "generated"


def test_remote_config_and_disconnected_target_are_safe(ui, store, monkeypatch):
    navigate(ui, "接入与远程")
    for label,value in {"工作区 ID": "cvm", "SSH Host / Alias": "trusted-alias", "远程 Python 绝对路径": "/venv/bin/python", "远程工作区绝对路径": "/workspace"}.items():
        widget(ui, "text_input", label).set_value(value)
    click(ui, "保存 SSH 执行位置")
    assert store.get_config("remotes", "cvm")["host"] == "trusted-alias"
    calls = []
    def disconnected(remote, action, payload):
        calls.append(action)
        raise ValueError("SSH connection unavailable")
    monkeypatch.setattr("benchmark_eval_infra.app.client.remote_call", disconnected)
    ui.selectbox(key="target").set_value("cvm").run()
    navigate(ui, "实验运行")
    assert ui.error and not ui.exception
    assert calls == ["overview"]
    ui.selectbox(key="target").set_value("local").run()
    assert not ui.error and not store.jobs()


def test_client_rejects_unknown_actions_and_remote_errors_without_credentials(store, monkeypatch):
    client = Workbench(store)
    with pytest.raises(ValueError):
        client.call("arbitrary.shell")
    client.save_target({"id": "cvm", "host": "alias", "python": "/venv/python", "workspace": "/data"})
    def error(*args):
        raise ValueError("provider rejected dummy-secret")
    monkeypatch.setattr("benchmark_eval_infra.app.client.remote_call", error)
    with pytest.raises(ValueError) as exc:
        Workbench(store, "cvm").call("model.save", {"key": "dummy-secret"})
    assert "dummy-secret" not in str(exc.value)
    with pytest.raises(ValueError):
        client.save_target({"id": "local", "host": "alias", "python": "/venv/python", "workspace": "/data"})


def test_serve_exec_keeps_workspace_and_loopback(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr("benchmark_eval_infra.app.server.os.execve", lambda file, argv, env: captured.update(file=file, argv=argv, env=env))
    serve(str(tmp_path), port=9876)
    assert captured["env"]["EVALINFRA_WORKSPACE"] == str(tmp_path)
    assert "--server.port=9876" in captured["argv"]
    assert "--server.address=127.0.0.1" in captured["argv"]


def test_completed_runs_comparison_export_and_external_score(ui, store, no_launch):
    import asyncio
    from benchmark_eval_infra.core.engine import run_worker
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs, create_grading
    dispatch(store, "demo", {})
    run = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["offline-demo"], auto_score=False))["ids"][0]
    asyncio.run(run_worker(store, run))
    grading = create_grading(store, run)
    asyncio.run(run_worker(store, grading["id"]))
    ui.run()
    assert not ui.exception
    click(ui, "准备结果导出包")
    assert any(store.job_dir(j["id"]).joinpath("export.zip").exists() for j in store.jobs())
    navigate(ui, "结果对比")
    assert not ui.exception and len(ui.dataframe) == 1
    assert widget(ui, "selectbox", "选择同一评测协议查看图表").value[0] == "demo-chat"
    external = create_grading(store, run, {"type": "external", "metric": "official"})
    navigate(ui, "实验运行")
    widget(ui, "selectbox", "查看实验详情").set_value(external["id"]).run()
    widget(ui, "text_input", "成绩来源 / 官方提交编号").set_value("official-test-submission")
    widget(ui, "text_area", "成绩 JSON（metrics 或 records）").set_value('{"metrics":{"official_score":87.5}}')
    click(ui, "导入外部成绩")
    assert store.job(external["id"])["status"] == "completed"
    assert store.get_config("external", external["id"])["metrics"]["official_score"] == 87.5
    assert len(store.jobs()) == 3


def test_independent_sessions_and_target_switch_do_not_share_model_credentials(store, monkeypatch):
    monkeypatch.setenv("EVALINFRA_WORKSPACE", str(store.root))
    first = AppTest.from_file(str(APP), default_timeout=15).run()
    second = AppTest.from_file(str(APP), default_timeout=15).run()
    navigate(first, "模型与网关")
    widget(first, "text_input", "API Key（留空保留原值）").set_value("unsaved-private-input")
    first.run()
    navigate(second, "模型与网关")
    assert widget(second, "text_input", "API Key（留空保留原值）").value == ""
    assert not store.registry("models") and not store.secrets()


def test_required_markers_and_optional_model_fields(ui):
    navigate(ui, "模型与网关")
    for label in ("配置 ID", "模型名称", "网关 base_url", "凭据环境变量名"):
        assert widget(ui, "text_input", label).label.endswith(" :red[*]")
    assert widget(ui, "selectbox", "协议").label.endswith(" :red[*]")
    for label in ("API Key（留空保留原值）", "Temperature（留空使用模型默认值）", "quota_group（选填）"):
        assert not widget(ui, "text_input", label).label.endswith(" :red[*]")
    widget(ui, "selectbox", "协议").set_value("mock").run()
    for label in ("网关 base_url", "凭据环境变量名"):
        assert not widget(ui, "text_input", label).label.endswith(" :red[*]")
    for label in ("最大生成 Token", "共享网关 HTTP 并发", "每分钟请求上限（0 不限）"):
        assert widget(ui, "number_input", label).label.endswith(" :red[*]")


def test_markers_cover_benchmark_run_and_remote_forms(ui, store):
    click(ui, "载入离线样例")
    navigate(ui, "Benchmarks")
    assert widget(ui, "text_area", "Benchmark 配置（YAML / JSON）").label.endswith(" :red[*]")
    assert not widget(ui, "text_input", "相对路径基准目录（选填）").label.endswith(" :red[*]")
    navigate(ui, "新建实验")
    assert all(w.label.endswith(" :red[*]") for w in ui.multiselect)
    assert widget(ui, "checkbox", "确认数据使用许可、模型和预算，允许启动本次实验").label.endswith(" :red[*]")
    assert not widget(ui, "checkbox", "生成完成后自动启动独立评分").label.endswith(" :red[*]")
    navigate(ui, "接入与远程")
    assert all(w.label.endswith(" :red[*]") for w in ui.text_input)
    assert not store.jobs()


def test_required_model_name_cannot_be_blank_and_extra_body_can_be_empty(ui, store):
    navigate(ui, "模型与网关")
    widget(ui, "selectbox", "协议").set_value("mock").run()
    widget(ui, "text_input", "配置 ID").set_value("blank-name-test")
    widget(ui, "text_input", "模型名称").set_value("   ")
    click(ui, "保存模型")
    assert any("请填写配置 ID 和模型名称" in e.value for e in ui.error)
    assert not store.registry("models")
    widget(ui, "text_input", "模型名称").set_value("offline-test")
    widget(ui, "text_area", "extra_body（原生 JSON 参数）").set_value("")
    click(ui, "保存模型")
    assert store.get_config("models", "blank-name-test")["extra_body"] == {}


def test_two_models_use_independent_gateways_and_configured_task_concurrency(ui, store, no_launch):
    dispatch(store, "demo", {})
    for model_id, provider, base_url, key_env in [
        ("model-a", "openai", "https://gateway-a.test/v1", "MODEL_A_KEY"),
        ("model-b", "anthropic", "https://gateway-b.test", "MODEL_B_KEY"),
    ]:
        navigate(ui, "模型与网关")
        widget(ui, "selectbox", "编辑或新增模型").set_value("新增").run()
        widget(ui, "selectbox", "协议").set_value(provider).run()
        for label, value in {"配置 ID": model_id, "模型名称": "test-" + model_id,
                             "网关 base_url": base_url, "凭据环境变量名": key_env,
                             "API Key（留空保留原值）": "dummy-" + model_id}.items():
            widget(ui, "text_input", label).set_value(value)
        widget(ui, "number_input", "共享网关 HTTP 并发").set_value(8)
        click(ui, "保存模型")
    assert store.key("MODEL_A_KEY") == "dummy-model-a"
    assert store.key("MODEL_B_KEY") == "dummy-model-b"
    navigate(ui, "新建实验")
    widget(ui, "multiselect", "Benchmarks").set_value(["demo-chat"])
    widget(ui, "multiselect", "模型").set_value(["model-a", "model-b"])
    widget(ui, "number_input", "每个实验的任务并发").set_value(6)
    widget(ui, "checkbox", "确认数据使用许可、模型和预算，允许启动本次实验").check()
    click(ui, "启动实验")
    jobs = store.jobs()
    assert len(jobs) == 2
    assert {j["config"]["model"]["base_url"] for j in jobs} == {"https://gateway-a.test/v1", "https://gateway-b.test"}
    assert all(j["config"]["concurrency"] == 6 and j["config"]["model"]["concurrency"] == 8 for j in jobs)
    assert all(j["status"] == "created" for j in jobs)  # No worker or real API call in this test.


def test_orphan_recovery_form_requires_confirmation_and_does_not_start_jobs(ui, store, no_launch):
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs
    dispatch(store, "demo", {})
    id = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["offline-demo"], auto_score=False))["ids"][0]
    store.update(id, status="orphaned", pid=None)
    ui.run()
    click(ui, "检查并恢复异常任务")
    assert any("确认" in e.value for e in ui.error)
    assert store.status(id) == "orphaned"
    widget(ui, "checkbox", "确认清理本实验已核验的遗留进程，保留已完成结果").check()
    click(ui, "检查并恢复异常任务")
    assert store.status(id) == "paused"
    assert len(store.jobs()) == 1 and store.job(id)["counts"] == {"pending": 3}
    assert any(b.label == "只恢复未完成项" for b in ui.button)


def test_pause_is_available_for_both_generation_and_grading(ui, store, no_launch):
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.service import create_runs, create_grading
    dispatch(store, "demo", {})
    id = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["offline-demo"], auto_score=False))["ids"][0]
    store.update(id, status="queued")
    ui.run()
    click(ui, "优雅暂停")
    assert store.status(id) == "pause_requested"
    row = store.items(id)[0]
    store.finish_item(id, row["id"], {"text": "5", "outcome": "completed"})
    grading = create_grading(store, id)
    store.update(grading["id"], status="queued")
    ui.run()
    widget(ui, "selectbox", "查看实验详情").set_value(grading["id"]).run()
    click(ui, "优雅暂停")
    assert store.status(grading["id"]) == "pause_requested"
    assert store.status(id) == "pause_requested"


def test_partial_generation_is_warning_and_remains_resumable(ui, store, no_launch, monkeypatch):
    import asyncio
    from benchmark_eval_infra.core.config import RunRequest
    from benchmark_eval_infra.core.engine import run_worker
    from benchmark_eval_infra.core.providers import InfraError
    from benchmark_eval_infra.core.service import create_runs
    dispatch(store, "demo", {})
    async def generate(store, job, task, stop):
        if task["index"] == 0:
            raise InfraError("unknown HTTP 422", retryable=False)
        return {"text": str(task["gold"]["answer"]), "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    id = create_runs(store, RunRequest(benchmarks=["demo-chat"], models=["offline-demo"], auto_score=True))["ids"][0]
    asyncio.run(run_worker(store, id))
    grading = next(j for j in store.jobs() if j["parent_id"] == id)
    asyncio.run(run_worker(store, grading["id"]))
    ui.run()
    widget(ui, "selectbox", "查看实验详情").set_value(id).run()
    assert not ui.exception and not ui.error
    assert any("部分生成完成" in c.value for c in ui.caption)
    assert any("1 项待补测" in w.value for w in ui.warning)
    assert any(b.label == "只恢复未完成项" for b in ui.button)
    widget(ui, "selectbox", "查看实验详情").set_value(grading["id"]).run()
    assert any("2/3" in c.value for c in ui.caption)
    assert any("不是全量" in w.value for w in ui.warning)
    ui.run()
    assert len(store.jobs()) == 2
