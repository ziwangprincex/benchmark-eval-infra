"""Streamlit is the control panel; durable jobs live in SQLite and detached workers."""
from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import json
import os
import uuid

import pandas as pd
import streamlit as st
import yaml

from benchmark_eval_infra.app.client import Workbench, safe_error
from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.store import Store


PAGES = ["实验运行", "新建实验", "Benchmarks", "模型与网关", "结果对比", "空间管理", "接入与远程"]
STATUS = {"created": "已创建", "queued": "等待启动", "running": "运行中", "pause_requested": "等待在途任务",
          "paused": "已暂停", "interrupted": "已中断", "orphaned": "遗留执行待清理", "failed": "有待补测", "generated": "生成完成",
          "generated_with_errors": "部分生成完成（待补测）",
          "completed": "评分完成", "completed_with_errors": "部分评分完成（待补评）", "awaiting_external": "待外部评分", "pending": "待处理", "done": "已完成", "error": "基础设施错误"}
CHAT_TEMPLATE = """id: my-benchmark
name: 我的文本评测
version: '1'
source: ''
source_revision: ''
kind: llm
adapter: chat
data_path: /absolute/path/tasks.jsonl
prompt_field: prompt
answer_field: answer
grader:
  type: exact_match
  metric: accuracy
  # extract: '(-?\\d+)\\s*$'   # 选填：只比较回答里最后一个数字，模型多说一句不算错
  # failure_policy: floor       # 拒答/超时默认记最低分；安全类评测可在 llm_judge/command 下改为 grade，交给评分器判断
"""
COMMAND_TEMPLATE = """id: my-agent-benchmark
version: '1'
kind: agent
adapter: command
data_path: /absolute/path/tasks.jsonl
reference_root: /absolute/path/input-files
judge_root: /absolute/path/grading-files
input_fields: [category]
judge_fields: [rubric]
command:
  code_dir: /absolute/path/adapter-code
  argv: ['{python}', '{code}/run.py', '--task', '{task}', '--model', '{model}', '--output', '{output}']
  runtime: host  # 需要文件隔离时改成 docker，并填 image；容器默认以当前用户身份运行，内存默认上限 4g（可用 memory: 512m 之类的值覆盖）
  trusted: false
  timeout: 900
  timeout_outcome: model_failure
grader:
  type: external
  metric: official_score
"""


PILOT_CHECKS = """运行结束后，到「实验运行」查看生成记录和对应评分记录，逐题核对：

- **模型输入**：提示词、附件和生成参数符合方法要求，参考答案与 Rubric 没有送给被测模型。
- **回答与产物**：答案提取结果正确；文件任务确实生成了需要的文件。
- **评分依据**：对照少量已知答案检查分数；Rubric 任务还要抽查逐项理由和权重计算，不能只看总分。
- **汇总口径**：完成题数、失败项、重复次数和分组统计清楚；工作台等权均值不一定等于官方指标。

核对通过后，到「新建实验」把 Pilot 任务数设为 0，新建一次全量实验。不会自动转全量，也不会把 Pilot 回答合并进新实验。
"""


def required_label(label: str, required: bool = True) -> str:
    return label + " :red[*]" if required else label


def attempt(client: Workbench, action: str, payload: dict | None = None):
    try:
        return client.call(action, payload)
    except Exception as exc:
        st.error(safe_error(client.store, exc))
        return None


def success(message: str, page: str | None = None):
    st.session_state["_notice"] = message
    if page:
        st.session_state["_navigate_to"] = page
    st.rerun()


def new_draft(client: Workbench) -> str:
    key = "_draft:" + client.target
    if key not in st.session_state:
        st.session_state[key] = uuid.uuid4().hex
    return st.session_state[key]


def submit_once(client: Workbench, payload: dict, token: str):
    # A form event is consumed before any remote side effect. Reruns/refreshes
    # must not retry an ambiguous submission or spend model budget a second time.
    key = "_submitted:" + client.target + ":" + token
    if st.session_state.get(key):
        st.warning("此提交已处理。请先检查实验列表，不要重复启动。")
        return None
    st.session_state[key] = True
    return attempt(client, "run.create", payload)


def format_score(j: dict) -> str | None:
    if j.get("mean_score") is None:
        return None
    if j.get("stderr") is None:
        return f"{j['mean_score']:.4f}"
    return f"{j['mean_score']:.4f} ± {j['stderr']:.4f}"


def display_runs(jobs: list[dict]):
    rows = [{"实验 ID": j["id"], "Benchmark": j["benchmark_id"], "模型": j["model_id"],
             "阶段": "生成" if j["kind"] == "generation" else "评分",
             "状态": STATUS.get(j["status"], j["status"]), "完成": f"{j['counts'].get('done', 0)}/{j['total']}",
             "分数 (± 标准误)": format_score(j), "覆盖": "暂定 / 未全量" if j["kind"] == "grading" and j["provisional"] else "—",
             "创建时间": datetime.fromtimestamp(j["created"]).strftime("%m-%d %H:%M:%S")} for j in jobs]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


@st.fragment(run_every="3s")
def live_status(client: Workbench):
    # This fragment reads status only. Form submissions and worker launch are elsewhere.
    data = attempt(client, "overview")
    if data is None:
        return
    jobs = data["jobs"]
    a, b, c, d = st.columns(4)
    a.metric("生成实验", sum(j["kind"] == "generation" for j in jobs))
    b.metric("活跃 Worker", sum(j["status"] in {"queued", "running", "pause_requested"} for j in jobs))
    c.metric("待补测 / 中断", sum(j["status"] in {"failed", "interrupted", "orphaned", "generated_with_errors", "completed_with_errors"} for j in jobs))
    d.metric("已记录 Token", sum(j["usage"]["input_tokens"] + j["usage"]["output_tokens"] for j in jobs))
    if jobs:
        display_runs(jobs)
    else:
        st.info("还没有实验。载入离线样例或接入你的 benchmark 后，进入「新建实验」。")
    st.caption("列表每 3 秒同步数据库。关闭页面不会停止评测；详情和操作通过刷新按钮更新。")


def runs_page(client: Workbench, data: dict):
    if not data["models"] or not data["benchmarks"]:
        if st.button("载入离线样例", type="primary", key="demo:" + client.target):
            if attempt(client, "demo") is not None:
                success("已载入两套离线样例，不调用外部 API。")
    live_status(client)
    if not data["jobs"]:
        return
    st.divider()
    ids = [j["id"] for j in data["jobs"]]
    key = "selected_job:" + client.target
    pending = st.session_state.pop("_select_job", None)
    if pending in ids:
        st.session_state[key] = pending
    if st.session_state.get(key) not in ids:
        st.session_state[key] = ids[0]
    selected = st.selectbox("查看实验详情", ids, key=key)
    if st.button("刷新详情", key="refresh_details"):
        st.rerun()
    job_details(client, selected)


def download_panel(client: Workbench, action: str, payload: dict, label: str, key: str):
    if st.button(label, key="prepare:" + key):
        result = attempt(client, action, payload)
        if result is not None:
            if result.get("large"):
                st.info("文件超过 48 MiB。请从执行机器的路径获取，或使用 scp 下载。")
                st.code(result["path"])
                st.caption("SHA-256: " + result["sha256"])
            else:
                raw = base64.b64decode(result["data"], validate=True)
                if hashlib.sha256(raw).hexdigest() != result["sha256"]:
                    st.error("下载内容校验失败。")
                    return
                # Explicit fetch only; never re-export or fetch on download-button reruns.
                st.download_button("下载 " + result["name"], raw, file_name=result["name"],
                                   mime="application/octet-stream", key="download:" + key, on_click="ignore")
                st.caption("SHA-256: " + result["sha256"])


def job_details(client: Workbench, job_id: str):
    prefix = client.target + ":" + job_id
    page = int(st.number_input("任务页码（每页 25 项）", min_value=1, value=1, step=1, key="page:" + prefix))
    detail = attempt(client, "job.get", {"id": job_id, "offset": (page - 1) * 25, "limit": 25})
    if detail is None:
        return
    job = detail["job"]
    st.subheader(job["benchmark_id"] + " · " + job["model_id"])
    st.caption(job_id + " · " + STATUS.get(job["status"], job["status"]) + " · 协议 " + job["protocol_id"])
    st.progress(job["counts"].get("done", 0) / max(1, job["total"]), text=f"已完成 {job['counts'].get('done', 0)} / {job['total']}")
    if job.get("error"):
        if job["status"] == "generated_with_errors":
            st.warning(job["error"])
            st.caption("本轮已遍历任务；非致命错误保留待补测。已勾选自动评分时，已有回答会继续评分，成绩标记为未全量。")
        elif job["status"] == "completed_with_errors":
            st.warning(job["error"])
            st.caption("本轮已遍历全部待评项；个别题评分失败（如 Judge 格式预算耗尽、交付物校验失败）保留为错误，可点「只恢复未完成项」重试，或调整评分配置新建评分版本。")
        else:
            st.error(job["error"])
    if job["kind"] == "grading":
        a, b, c = st.columns(3)
        a.metric("评分均值（按题等权）", "—" if job["mean_score"] is None else f"{job['mean_score']:.4f}")
        b.metric("标准误", "—" if job.get("stderr") is None else f"{job['stderr']:.4f}",
                 help="按题聚合后的均值标准误。要判断两个模型谁更强，请到「结果对比」做逐题配对比较，不要只看两个区间是否重叠。")
        method = {"wilson": "Wilson", "normal": "正态近似", "hoeffding": "Hoeffding 保守区间"}.get(job.get("ci_method") or "", "")
        c.metric("95% 区间" + (f"（{method}）" if method else ""), "—" if not job.get("ci95") else f"[{job['ci95'][0]:.3f}, {job['ci95'][1]:.3f}]",
                 help="二元单次评分用 Wilson；重复评分按独立题数计算 Hoeffding 保守区间，不把重复次数当作新题目；其他情况用正态近似。区间不能消除数据抽样偏差。")
        caption = f"已评分 {job['scored']}/{job['expected_total']} · 覆盖 {job.get('scored_tasks', 0)} 题 · {job['metric']}"
        if job.get("pass_at"):
            caption += " · " + " · ".join(f"pass@{k} = {v:.4f}" for k, v in job["pass_at"].items())
        st.caption(caption)
        if job.get("small_sample") and job.get("ci95"):
            st.info(f"只有 {job.get('scored_tasks', 0)} 题；不到 30 题时区间只是粗略参考，不足以支撑模型间的结论。")
        if job["provisional"]:
            st.warning("当前不是全量逐题成绩；不把缺失或基础设施失败默认为模型错答。")
    if job.get("external"):
        st.json(job["external"])
    left, right = st.columns(2)
    with left:
        if job["status"] in {"running", "queued"} and st.button("优雅暂停", key="pause:" + prefix):
            if attempt(client, "job.pause", {"id": job_id}) is not None:
                success("已请求暂停，等待在途任务结束或超时；不会自动启动后续评分。")
        if job["status"] in {"failed", "paused", "interrupted", "created", "generated_with_errors", "completed_with_errors"} and st.button("只恢复未完成项", key="resume:" + prefix):
            if attempt(client, "job.resume", {"id": job_id}) is not None:
                success("已请求恢复；已持久化结果不会重跑。")
    with right:
        download_panel(client, "export", {"id": job_id}, "准备结果导出包", prefix)
    st.caption("导出为通用实验包，不是官方提交包；包含敏感内容时外发前请审查。")
    if job["status"] in {"orphaned", "interrupted", "failed"}:
        with st.expander("异常任务恢复", expanded=job["status"] == "orphaned"):
            st.warning("仅在 Worker 已退出时使用。会核验并终止本实验的遗留进程/容器；不删除锁文件，不清空答案，不自动重跑。无法确认身份时拒绝操作。")
            with st.form("recover:" + prefix, enter_to_submit=False):
                confirmed = st.checkbox(required_label("确认清理本实验已核验的遗留进程，保留已完成结果"))
                recover = st.form_submit_button("检查并恢复异常任务")
            if recover:
                if not confirmed:
                    st.error("请先确认异常恢复的范围。")
                elif attempt(client, "job.recover", {"id": job_id, "confirm": True}) is not None:
                    success("遗留执行已核验清理，实验已暂停。请再点击「只恢复未完成项」。")
    st.caption("暂停仅作用于当前生成或评分记录；其他模型/实验需分别暂停。")
    if job["kind"] == "generation" and job["config"].get("limit"):
        with st.expander("小样本验收：核对后再跑全量"):
            st.markdown(PILOT_CHECKS)
    if job["kind"] == "generation" and job["counts"].get("done"):
        with st.expander("新建独立评分版本"):
            with st.form("grade:" + prefix, enter_to_submit=False):
                config = st.text_area(required_label("Grader 配置（YAML / JSON）"), yaml.safe_dump(job["config"]["benchmark"]["grader"], allow_unicode=True, sort_keys=False), height=220)
                st.caption("LLM Judge 的 max_response_attempts 控制每题格式失败的响应采样上限，默认 2；仅无效格式重采，分数低不重采。")
                consent = st.checkbox(required_label("确认评分配置，允许使用指定 Judge / 执行器"))
                submitted = st.form_submit_button("创建评分版本")
            if submitted:
                if not consent:
                    st.error("请先确认评分配置。")
                else:
                    try:
                        parsed = yaml.safe_load(config)
                        if not isinstance(parsed, dict):
                            raise ValueError("Grader 配置必须是对象")
                        result = attempt(client, "grade.create", {"id": job_id, "grader": parsed})
                        if result is not None:
                            if result.get("id"):
                                st.session_state["_select_job"] = result["id"]
                            success("评分版本已创建，原生成结果不重跑。")
                    except Exception as exc:
                        st.error(safe_error(client.store, exc))
    if job["status"] == "awaiting_external":
        with st.expander("导入外部成绩", expanded=True):
            with st.form("external:" + prefix, enter_to_submit=False):
                source = st.text_input(required_label("成绩来源 / 官方提交编号"))
                value = st.text_area(required_label("成绩 JSON（metrics 或 records）"), '{"metrics": {"official_score": 0}}')
                submitted = st.form_submit_button("导入外部成绩")
            if submitted:
                try:
                    parsed = json.loads(value)
                    if not isinstance(parsed, dict):
                        raise ValueError("成绩必须是 JSON 对象")
                    if attempt(client, "external.import", {**parsed, "id": job_id, "source": source}) is not None:
                        success("外部成绩已留档。")
                except Exception as exc:
                    st.error(safe_error(client.store, exc))
    with st.expander("冻结配置与版本来源"):
        st.json(job["config"])
    st.subheader("逐项结果与产物")
    if not detail["items"]:
        st.info("当前页没有记录，请选择前一页。")
    for row in detail["items"]:
        with st.expander(f"{row['input']['task_id']} · repeat {row['input'].get('repeat', 0)} · {STATUS.get(row['status'], row['status'])}"):
            st.caption("内部 ID: " + row["id"])
            st.json(row["result"] or {"error": row["error"], "status": row["status"]})
            if st.checkbox("查看输入与评分资料（管理者可见）", key="input:" + prefix + ":" + row["id"]):
                st.json(row["input"])
            for artifact in (row["result"] or {}).get("artifacts", []):
                download_panel(client, "artifact", {"id": job_id, "item_id": row["id"], "name": artifact["name"]},
                               "准备文件 " + artifact["name"], prefix + ":" + row["id"] + ":" + artifact["name"])
    with st.expander("最近事件 / 请求记录"):
        st.json(detail["events"])
        st.json(detail["attempts"])


def run_page(client: Workbench, data: dict):
    if not data["models"] or not data["benchmarks"]:
        st.info("请先接入 benchmark 与模型，或在「实验运行」载入离线样例。")
        return
    token = new_draft(client)
    if st.session_state.get("_submitted:" + client.target + ":" + token):
        st.warning("此草稿已提交。请检查实验列表后再新建，避免重复消费。")
        if st.button("创建新的提交草稿", key="reset_draft"):
            st.session_state["_draft:" + client.target] = uuid.uuid4().hex
            st.rerun()
        return
    st.caption("表单只在明确提交后启动任务。页面刷新、图表刷新与切换页面不会启动实验。")
    st.caption("建议先小样本，再核对评分，最后全量。静态预检不验证评分是否正确，也不会调用模型。")
    with st.expander("全量前怎么核对小样本？"):
        st.markdown(PILOT_CHECKS)
    with st.form("run:" + client.target + ":" + token, enter_to_submit=False):
        left, right = st.columns(2)
        benchmarks = left.multiselect(required_label("Benchmarks"), [b["id"] for b in data["benchmarks"]], default=[data["benchmarks"][0]["id"]])
        models = right.multiselect(required_label("模型"), [m["id"] for m in data["models"]], default=[data["models"][0]["id"]])
        a, b, c = st.columns(3)
        concurrency = a.number_input(required_label("每个实验的任务并发"), 1, 128, 4, step=1, help="可在启动前修改。本次实验的并发与其他参数一同保存，运行中不支持热修改。")
        repeats = b.number_input(required_label("独立重复次数"), 1, 100, 1, step=1, help="大于 1 时结果页额外给出 pass@k；均值按题聚合，重复次数不会放大单题权重。")
        limit = c.number_input(required_label("Pilot 任务数（0 为全量）"), min_value=0, value=3, step=1)
        seed_text = st.text_input("抽样种子（选填，仅在 Pilot 任务数 > 0 时生效）", "", help="留空取数据文件前 N 条，适合调试；填整数则从全量中确定性随机抽 N 条，结果可复现，适合当结论依据。")
        auto_score = st.checkbox("生成完成后自动启动独立评分", value=True)
        consent = st.checkbox(required_label("确认数据使用许可、模型和预算，允许启动本次实验"))
        st.caption("真实模型会向所选网关发送任务内容并可能收费；command 会执行已审查的脚本。")
        left, right = st.columns(2)
        check = left.form_submit_button("静态预检（不调用模型）")
        start = right.form_submit_button("启动实验", type="primary")
    if not (check or start):
        return
    try:
        seed = int(seed_text) if seed_text.strip() else None
        payload = RunRequest(benchmarks=benchmarks, models=models, concurrency=concurrency, repeats=repeats,
                             limit=limit or None, sample_seed=seed if limit else None, auto_score=auto_score).model_dump()
    except Exception as exc:
        st.error(safe_error(client.store, exc))
        return
    if check:
        for benchmark in benchmarks:
            for model in models:
                result = attempt(client, "preflight", {"benchmark": benchmark, "model": model, "limit": limit or None, "sample_seed": payload["sample_seed"]})
                if result is not None:
                    st.success(benchmark + " × " + model + " 预检通过")
                    st.json(result)
    if start:
        if not consent:
            st.error("请先确认数据使用许可与运行预算。")
            return
        result = submit_once(client, payload, token)
        if result is not None:
            st.session_state["_draft:" + client.target] = uuid.uuid4().hex
            st.session_state["_select_job"] = result["ids"][0]
            success(f"已创建 {len(result['ids'])} 个生成实验；后台 Worker 正在启动。", "实验运行")
        else:
            st.warning("提交可能已部分完成，请先查看实验记录再决定是否新建。不会自动重试此提交。")


def benchmarks_page(client: Workbench, data: dict):
    with st.expander("接入前：把题目和评分方法分开"):
        st.markdown("""先根据 benchmark 的原方法准备 JSONL 和必要的适配脚本，再填写配置。上传仓库或 ZIP 不会自动完成转换。

| 要确定什么 | 对应配置或处理方式 |
|---|---|
| 题目怎么发给模型 | `prompt_field` / `messages_field`、`system_prompt`；特殊题目模板先在转换脚本中构造 |
| 附件与额外输入 | `reference_files_field`、`input_fields`；只有 command 脚本会读取这些额外输入 |
| 哪些内容只用于评分 | `answer_field`、`judge_fields`、`judge_files_field`；Rubric 不要放进模型提示词 |
| 怎样提取和评分 | 简单答案用 `exact_match` / `extract`；通用文本判断用 `llm_judge`；复用专用评分脚本用 `grader.type: command` |
| 方法来自哪里 | `source` 和 `source_revision`；填写数据版本、脚本版本对应的来源说明 |

内置 `llm_judge` 返回总分，**不会自动做逐条 Rubric 加权**。这类方法需专用评分脚本：Judge 返回逐项判断 → 检查完整性 → 本地算分，逐项理由可放在结果的 `details` 中。

运行前还要对照原方法，在「模型与网关」设置温度、输出长度等参数。保存时验证数据格式，不代表已经验证评分正确。
""")
    records = data["benchmarks"]
    if records:
        st.dataframe(pd.DataFrame([{"ID": b["id"], "名称": b["name"], "类型": b["kind"], "适配器": b["adapter"],
                                    "评分": b["grader"]["type"], "数据路径": b["data_path"]} for b in records]), hide_index=True, width="stretch")
    else:
        st.info("还没有接入 benchmark。")
    choice = st.selectbox("编辑或新增 Benchmark", ["新增"] + [b["id"] for b in records], key="bench_choice:" + client.target)
    template = st.radio("新配置模板", ["文本 LLM", "Agent / 现有脚本"], horizontal=True, key="bench_template:" + client.target) if choice == "新增" else "已有"
    current = next((b for b in records if b["id"] == choice), None)
    initial = yaml.safe_dump(current, allow_unicode=True, sort_keys=False) if current else (CHAT_TEMPLATE if template == "文本 LLM" else COMMAND_TEMPLATE)
    with st.form("benchmark:" + client.target + ":" + choice + ":" + template, enter_to_submit=False):
        config = st.text_area(required_label("Benchmark 配置（YAML / JSON）"), initial, height=360)
        base = st.text_input("相对路径基准目录（选填）", help="路径属于当前执行工作区；推荐使用绝对路径。")
        st.caption("GitHub / HF 链接写入 source，commit/tag 写入 source_revision。不会自动下载、安装或执行仓库。")
        save = st.form_submit_button("验证数据并保存 Benchmark", type="primary")
    if save:
        result = attempt(client, "benchmark.save", {"yaml": config, "base_dir": base})
        if result is not None:
            success(f"已保存 {result['id']}，验证 {result['tasks']} 项任务。")
    with st.expander("上传数据 / 项目 ZIP"):
        st.warning("文件只传到选中的工作区。只解包与检查，不执行代码；超过 48 MiB 请用机器上的现有路径。")
        with st.form("upload:" + client.target, enter_to_submit=False):
            file = st.file_uploader(required_label("选择 ZIP、JSONL、JSON 或 YAML"), type=["zip", "jsonl", "json", "yaml", "yml"])
            consent = st.checkbox(required_label("确认允许把所选文件传到当前工作区"))
            upload = st.form_submit_button("上传并检查")
        if upload:
            if file is None or not consent:
                st.error("请选择文件并确认上传范围。")
            elif file.size > 48 * 1024 * 1024:
                st.error("文件超过 48 MiB。")
            else:
                result = attempt(client, "upload", {"name": file.name, "data": base64.b64encode(file.getvalue()).decode()})
                if result is not None:
                    st.success("已保存。将下方路径用于 data_path / code_dir；尚未执行任何代码。")
                    st.json(result)


def models_page(client: Workbench, data: dict):
    records = data["models"]
    st.info("可以新增多个模型，每个模型分别配置网关。在「新建实验」同时选择两个模型，就能在本机并行测试。")
    if records:
        st.dataframe(pd.DataFrame([{"ID": m["id"], "协议": m["provider"], "模型": m["model"], "网关": m["base_url"],
                                    "凭据可用": m["has_key"], "并发": m["concurrency"], "RPM": m["rpm"]} for m in records]), hide_index=True, width="stretch")
    choice = st.selectbox("编辑或新增模型", ["新增"] + [m["id"] for m in records], key="model_choice:" + client.target)
    current = next((m for m in records if m["id"] == choice), {})
    providers = ["openai", "anthropic", "mock"]
    provider = st.selectbox(required_label("协议"), providers, index=providers.index(current.get("provider", "openai")), key="provider:" + client.target + ":" + choice)
    st.caption("OpenAI-compatible 网关代理 Claude 时选 openai；原生 Messages 才选 anthropic。mock 不联网。")
    key = client.target + ":" + choice + ":" + provider
    with st.form("model:" + key, enter_to_submit=False):
        a, b = st.columns(2)
        model_id = a.text_input(required_label("配置 ID"), current.get("id", ""))
        model_name = b.text_input(required_label("模型名称"), current.get("model", ""))
        base_url = st.text_input(required_label("网关 base_url", provider != "mock"), current.get("base_url", ""), placeholder="填写已授权的网关根地址，OpenAI 通常包含 /v1")
        allow_internal = st.checkbox("允许本机/内网网关地址", bool(current.get("allow_internal_gateway", False)), help="默认拒绝 localhost、127.0.0.1、10.x、192.168.x 等地址，防止已保存的密钥被发往非预期主机。本地部署（如 vLLM）请勾选。")
        a, b = st.columns(2)
        key_env = a.text_input(required_label("凭据环境变量名", provider != "mock"), current.get("api_key_env") or ("EVAL_ANTHROPIC_KEY" if provider == "anthropic" else "EVAL_OPENAI_KEY"), help="不同密钥使用不同变量名，例如 MODEL_A_KEY、MODEL_B_KEY，避免覆盖；相同凭据可以共用。")
        secret = b.text_input("API Key（留空保留原值）", type="password", key="_secret:" + key, help="运行前必须有可用凭据，但可由环境变量或已保存的密钥提供，因此此输入框不必重复填写。")
        st.caption("可以在执行机器预设环境变量。界面保存到权限 600 的 credentials.json，不是加密密钥库；环境变量优先。")
        a, b = st.columns(2)
        max_tokens = a.number_input(required_label("最大生成 Token"), 1, 1000000, int(current.get("max_tokens", 4096)), step=1)
        temperature = b.text_input("Temperature（留空使用模型默认值）", "" if current.get("temperature") is None else str(current["temperature"]))
        token_params = ["max_tokens"] if provider == "anthropic" else ["max_tokens", "max_completion_tokens"]
        token_param = st.selectbox(required_label("Token 上限字段"), token_params, index=token_params.index(current.get("token_limit_param", "max_tokens")) if current.get("token_limit_param", "max_tokens") in token_params else 0)
        a, b = st.columns(2)
        concurrency = a.number_input(required_label("共享网关 HTTP 并发"), 1, 256, int(current.get("concurrency", 4)), step=1, help="同一工作区、同一 quota_group 的内置 API 请求合计受此限制。运行中的配额组不能改限额；外部脚本内部的并发由原 runner 控制。")
        rpm = b.number_input(required_label("每分钟请求上限（0 不限）"), min_value=0, value=int(current.get("rpm", 0)), step=1)
        attempts = a.number_input(required_label("真实 HTTP 尝试上限"), 1, 10, int(current.get("max_attempts", 3)), step=1)
        timeout = b.number_input(required_label("单次请求超时（秒）"), min_value=1.0, max_value=7200.0, value=float(current.get("timeout", 120)))
        quota_group = st.text_input("quota_group（选填）", current.get("quota_group", ""), help="两个模型共用网关配额时填同一组名，并保持并发/RPM 一致。独立网关可用不同组名。")
        extra = st.text_area("extra_body（原生 JSON 参数）", json.dumps(current.get("extra_body", {}), ensure_ascii=False, indent=2))
        st.caption("共享配额组使用一致的并发/RPM。推理参数按提供商原生协议填写，不猜测转换。保存配置不调用模型。")
        save = st.form_submit_button("保存模型", type="primary")
    if save:
        try:
            if not model_id.strip() or not model_name.strip():
                raise ValueError("请填写配置 ID 和模型名称。")
            config = {"id": model_id, "provider": provider, "model": model_name, "base_url": base_url, "allow_internal_gateway": allow_internal,
                      "api_key_env": "" if provider == "mock" else key_env, "temperature": float(temperature) if temperature.strip() else None,
                      "max_tokens": max_tokens, "token_limit_param": token_param, "concurrency": concurrency, "rpm": rpm,
                      "max_attempts": attempts, "timeout": timeout, "quota_group": quota_group, "extra_body": json.loads(extra) if extra.strip() else {}}
            if provider == "mock" and secret:
                raise ValueError("Mock 模型不需要密钥，请清空 API Key。")
            result = attempt(client, "model.save", {"config": config, "key": secret})
            if result is not None:
                st.session_state["_clear_secrets"] = True
                success("模型配置已保存，未发起模型请求。")
        except Exception as exc:
            message = safe_error(client.store, exc)
            st.error(message.replace(secret, "[REDACTED]") if secret else message)


def compare_page(client: Workbench, data: dict):
    latest = {}
    for job in data["jobs"]:
        if job["kind"] == "grading":
            latest.setdefault((job["benchmark_id"], job["model_id"]), job)
    if not latest:
        st.info("还没有评分。完成一次实验后查看这里。")
        return
    st.caption("展示每个 benchmark × model 最新创建的评分版本。原始记录仍保留在实验详情。")
    st.warning("只对比相同协议、相同覆盖范围的成绩。不跨指标汇总总分；未全量均值标记暂定。误差棒是各自的 95% 区间，两个区间重叠不代表没有差异：模型答的是同一批题，请用下方的逐题配对比较下结论。")
    rows = [{"Benchmark": j["benchmark_id"], "模型": j["model_id"], "指标": j["metric"], "评分": j["mean_score"],
             "标准误": j.get("stderr"), "95% 下界": (j.get("ci95") or [None, None])[0], "95% 上界": (j.get("ci95") or [None, None])[1],
             "区间方法": {"wilson": "Wilson", "normal": "正态近似", "hoeffding": "Hoeffding 保守区间"}.get(j.get("ci_method") or "", "—"),
             "pass@k": " · ".join(f"@{k}={v:.3f}" for k, v in (j.get("pass_at") or {}).items()) or "—",
             "覆盖": f"{j['scored']}/{j['expected_total']}", "题数": j.get("scored_tasks", 0), "暂定": j["provisional"], "协议": j["protocol_id"], "评分 ID": j["id"]} for j in latest.values()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    numeric = [r for r in rows if r["评分"] is not None]
    if numeric:
        choices = list(dict.fromkeys((r["Benchmark"], r["指标"], r["协议"]) for r in numeric))
        selected = st.selectbox("选择同一评测协议查看图表", choices, format_func=lambda v: " · ".join(v))
        group = [r for r in numeric if (r["Benchmark"], r["指标"], r["协议"]) == selected]
        subset = pd.DataFrame(group)
        score_chart(subset)
        if any(r["题数"] < 30 for r in group):
            st.info("该协议下有评分覆盖不到 30 题，区间只是粗略参考。")
        paired_compare(client, group)
    for job in latest.values():
        if job.get("external"):
            with st.expander("外部成绩 · " + job["benchmark_id"] + " · " + job["model_id"]):
                st.json(job["external"])


def paired_compare(client: Workbench, group: list[dict]):
    if len(group) < 2:
        return
    st.subheader("逐题配对比较")
    st.caption("同一批题上两个模型的逐题分差。二元评分给出赢/输题数和 McNemar 精确检验；其他评分给出分差均值的 95% 区间。")
    labels = {r["评分 ID"]: r["模型"] for r in group}
    left, right = st.columns(2)
    first = left.selectbox("基准", list(labels), format_func=labels.get, key="pair_first")
    second = right.selectbox("对比", [k for k in labels if k != first], format_func=labels.get, key="pair_second")
    result = attempt(client, "grade.compare", {"first": first, "second": second})
    if result is None:
        return
    a, b, c = st.columns(3)
    a.metric(f"{labels[second]} − {labels[first]}", f"{result['mean_difference']:+.4f}",
             help="逐题分差的均值：正数表示「对比」模型更高。")
    b.metric("分差 95% 区间", f"[{result['ci95'][0]:+.3f}, {result['ci95'][1]:+.3f}]" if result["ci95"] else "样本不足，不给区间")
    c.metric("共同题数", f"{result['paired_tasks']} / {result['expected_total']}")
    verdict = f"赢 {result['wins']} · 输 {result['losses']} · 平 {result['ties']}"
    if result["test"] == "mcnemar":
        verdict += f" · McNemar 精确检验 p = {result['mcnemar_p']:.4f}"
    else:
        verdict += " · 非二元评分按配对均值差判断"
    st.caption(verdict)
    if result["provisional"]:
        st.warning(f"两个评分尚未覆盖全部 {result['expected_total']} 题（双方都缺 {result['missing_both']} 题）。"
                   "p 值只描述已完成的子集，不给出胜负结论。")
    elif result["significant"]:
        winner = labels[second] if result["better"] == "second" else labels[first]
        st.success(f"在 5% 水平上，{winner} 更高。")
    else:
        st.info("差异未达到 5% 显著水平；不能断言谁更强。")
    if result["small_sample"]:
        st.warning(f"只有 {result['paired_tasks']} 道共同题，检验功效很低。")
    if result["only_first"] or result["only_second"]:
        st.caption(f"未纳入：仅基准有分 {result['only_first']} 题，仅对比有分 {result['only_second']} 题。")


def score_chart(subset: pd.DataFrame):
    try:
        import altair as alt
    except ImportError:
        st.bar_chart(subset.set_index("模型")[["评分"]], color="#405add")
        return
    base = alt.Chart(subset).encode(x=alt.X("模型:N", sort=None, title=None))
    bars = base.mark_bar(color="#405add").encode(
        y=alt.Y("评分:Q", title="评分（按题等权均值）"),
        tooltip=["模型", alt.Tooltip("评分:Q", format=".4f"), alt.Tooltip("标准误:Q", format=".4f"), "覆盖", "题数", "pass@k"])
    with_error = subset[subset["标准误"].notna()]
    if with_error.empty:
        st.altair_chart(bars, width="stretch")
        st.caption("只有一题有分数时无法估计标准误，图中不画误差棒。")
        return
    rule = alt.Chart(with_error).mark_rule(color="#1f2a5a", strokeWidth=2).encode(
        x=alt.X("模型:N", sort=None), y="95% 下界:Q", y2="95% 上界:Q")
    tick = alt.Chart(with_error).mark_tick(color="#1f2a5a", thickness=2, size=18).encode(x=alt.X("模型:N", sort=None))
    st.altair_chart(bars + rule + tick.encode(y="95% 下界:Q") + tick.encode(y="95% 上界:Q"), width="stretch")


def format_bytes(value: int):
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024


def storage_page(client: Workbench):
    st.write("查看实验占用了多少空间。清理前先列出文件，你确认后才删除；不会自动清理。")
    st.caption("只处理已结束任务中的重复附件。所有输出、日志、任务描述和评分记录都保留；原文件缺失、内容变化或仍被引用的副本不删。")
    key = "_storage_scan:" + client.target
    if st.button("扫描空间占用", type="primary"):
        result = attempt(client, "storage.usage")
        if result is not None:
            st.session_state[key] = result
    scan = st.session_state.get(key)
    if scan is None:
        return
    a, b = st.columns(2)
    a.metric("工作区文件大小", format_bytes(scan["workspace_size"]["bytes"]))
    b.metric("磁盘剩余空间", format_bytes(scan["disk_free_bytes"]))
    st.caption(scan["note"] + " 当前为上次扫描结果，刷新页面不会重新扫描。")
    if not scan["jobs"]:
        st.info("还没有实验目录。")
        return
    st.dataframe(pd.DataFrame([{"实验 ID": j["id"], "Benchmark": j["benchmark"], "状态": STATUS.get(j["status"], j["status"]),
                                "文件大小": format_bytes(j["bytes"]), "文件数": j["files"]} for j in scan["jobs"]]), hide_index=True, width="stretch")
    selected = st.selectbox("选择要预览清理的实验", [j["id"] for j in scan["jobs"]], key="cleanup_job:" + client.target)
    plan_key = "_cleanup_plan:" + client.target + ":" + selected
    if st.button("预览可清理文件"):
        plan = attempt(client, "storage.preview", {"id": selected})
        if plan is not None:
            st.session_state[plan_key] = plan
    plan = st.session_state.get(plan_key)
    if plan is None:
        return
    st.info(f"本次预览：{plan['file_count']} 个附件副本，共 {format_bytes(plan['bytes'])}。预览 15 分钟有效，实际释放空间以文件系统为准。")
    if plan["skipped"]:
        st.write("以下情况保留文件：")
        st.json(plan["skipped"])
    if not plan["files"]:
        st.caption("没有可安全清理的附件副本。")
        return
    rows = [{"待删除的副本（相对实验目录）": f["path"], "大小": format_bytes(f["bytes"]), "保留的原文件": f["source"]} for f in plan["files"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.download_button("下载完整清理清单", json.dumps(rows, ensure_ascii=False, indent=2), file_name="cleanup-preview.json", mime="application/json", on_click="ignore")
    st.warning("只删除上表中的文件，不可撤销。确认时会重新检查；实验或文件有变化会要求重新预览。有运行中的任务时暂不允许清理。")
    with st.form("cleanup:" + client.target + ":" + plan["plan_id"], enter_to_submit=False):
        confirmed = st.checkbox(required_label("我已查看清单，确认删除这些重复附件"))
        submitted = st.form_submit_button("确认清理")
    if submitted:
        if not confirmed:
            st.error("请先查看文件清单并勾选确认。尚未删除文件。")
        else:
            result = attempt(client, "storage.clean", {"id": selected, "plan_id": plan["plan_id"], "confirm": True})
            if result is not None:
                del st.session_state[plan_key]
                st.session_state.pop(key, None)
                message = f"已清理 {len(result['deleted_files'])} 个副本、{format_bytes(result['deleted_bytes'])}，结果和日志均保留。"
                if result["error"]:
                    st.warning(message + " 部分文件未删除，请查看实验清理记录：" + result["error"])
                else:
                    success(message)


def guide_page(client: Workbench):
    st.subheader("一次接入，重复评测")
    st.write("先把方法接对，再确认小样本的输入和评分，最后运行全量。生成和评分分别保存，换评分方法不用重新生成回答。")
    st.markdown("""1. **准备数据与方法**：在「Benchmarks」配置题目字段、模型输入、评分专用资料和方法来源。非 JSONL 数据或特殊题目模板由转换脚本处理；不要把参考答案交给被测模型。
2. **核对评分脚本**：按 benchmark 原方法选择答案提取和评分方式。专用评分脚本先用几份固定回答核对预期分数；逐条 Rubric 判断与加权计算放在该脚本里，不只换一段 Judge 提示词。这一步在脚本中完成，工作台不会自动生成验收答案。
3. **运行小样本并核对**：在「模型与网关」配置生成参数，到「新建实验」静态预检并运行 Pilot，再到「实验运行」检查输入、回答、逐项评分理由和失败项。需要单独重评时使用「新建独立评分版本」。
4. **全量与官方汇总**：核对通过后新建全量实验。按原方法做分组及官方指标计算；复杂汇总可先用独立分析脚本处理，人工平台成绩用外部评分导入。工作台默认等权均值不一定是官方分数。
""")
    st.info("这些是接入与验收步骤，不会自动运行脚本、调用模型或批准全量实验。现有 runner 仍可通过 command 接入。")
    st.write("普通文本生成选 chat；工具循环、文件交付等环境任务选 command。生成方式与评分方式分开选择：chat 生成也能使用 command 评分。代码须先审查，trusted: true 才能执行；host 执行不是沙箱。")
    st.caption("配置和脚本示例见 README.md 与 examples/。")
    if st.button("载入离线样例", key="guide_demo:" + client.target):
        if attempt(client, "demo") is not None:
            success("离线样例已注册。", "新建实验")
    st.divider()
    st.subheader("SSH / CVM 执行位置")
    st.write("远端先安装同版本项目，准备 Python、数据、运行环境和网关访问权限。本机先验证 SSH alias/key 与 known_hosts。不会自动复制本机密钥或上传数据。")
    st.caption("下方保存的是本机工作台的 SSH 连接信息；选择远程工作区后，模型、任务与凭据存储在远端。")
    with st.form("remote", enter_to_submit=False):
        remote_id = st.text_input(required_label("工作区 ID"), placeholder="cvm-a")
        host = st.text_input(required_label("SSH Host / Alias"), placeholder="~/.ssh/config 中的别名")
        python = st.text_input(required_label("远程 Python 绝对路径"), placeholder="/home/user/benchmark-eval-infra/.venv/bin/python")
        workspace = st.text_input(required_label("远程工作区绝对路径"), placeholder="/home/user/benchmark-eval-infra/.evalinfra")
        save = st.form_submit_button("保存 SSH 执行位置")
    if save:
        try:
            client.save_target({"id": remote_id, "host": host, "python": python, "workspace": workspace})
            success("SSH 配置已保存。用左侧工作区选择器连接；不会自动关闭主机校验。")
        except Exception as exc:
            st.error(safe_error(client.store, exc))
    st.divider()
    st.subheader("安全与当前边界")
    st.write("单用户 loopback 服务，无多用户鉴权。远程看页面请用 SSH 隧道，不直接暴露公网。Streamlit 的 CORS / XSRF 保护保持开启，遥测关闭。")
    st.code("ssh -N -L 8765:127.0.0.1:8765 your-ssh-alias", language="bash")
    st.write("未内置 AI 自动适配、GPU 集群调度、跨机器统一限流、精确 TPM、官方格式自动提交。输入、gold、轨迹和交付物可能敏感，外发前仍需审查。")


def main():
    st.set_page_config(page_title="benchmark-eval-infra", layout="wide", initial_sidebar_state="expanded")
    if st.session_state.pop("_clear_secrets", False):
        for key in list(st.session_state):
            if key.startswith("_secret:"):
                del st.session_state[key]
    if "_navigate_to" in st.session_state:
        st.session_state["navigation"] = st.session_state.pop("_navigate_to")
    store = Store(os.environ.get("EVALINFRA_WORKSPACE", ".evalinfra"))
    targets = ["local"] + [r["id"] for r in store.registry("remotes")]
    with st.sidebar:
        st.title("benchmark-eval-infra")
        st.caption("STREAMLIT WORKBENCH")
        target = st.selectbox("执行工作区", targets, format_func=lambda x: "本机 · local" if x == "local" else x, key="target")
        st.caption("数据、状态和凭据属于选中的机器。")
        page = st.radio("导航", PAGES, key="navigation", label_visibility="collapsed")
        if st.button("刷新工作区", width="stretch"):
            st.rerun()
        st.caption("任务后台执行，刷新页面不重跑。")
    if st.session_state.get("_last_target") != target:
        st.session_state.pop("_select_job", None)
        st.session_state.pop("_notice", None)
        for key in list(st.session_state):
            if key.startswith("_secret:"):
                del st.session_state[key]
        st.session_state["_last_target"] = target
    client = Workbench(store, target)
    st.title(page)
    st.caption(":red[*] 为必填项；有默认值的可直接保留，其余为选填。")
    if notice := st.session_state.pop("_notice", None):
        st.success(notice)
    if page == "接入与远程":
        guide_page(client)
        return
    if page == "空间管理":
        storage_page(client)
        return
    data = attempt(client, "overview")
    if data is None:
        st.info("可以切回本机，或在「接入与远程」检查配置。没有自动安装软件、重试提交或启动任务。")
        return
    st.caption("工作区：" + data["workspace"])
    if page == "实验运行":
        runs_page(client, data)
    elif page == "新建实验":
        run_page(client, data)
    elif page == "Benchmarks":
        benchmarks_page(client, data)
    elif page == "模型与网关":
        models_page(client, data)
    elif page == "结果对比":
        compare_page(client, data)


if __name__ == "__main__":
    main()
