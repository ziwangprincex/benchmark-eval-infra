from __future__ import annotations

import base64
import io
import math
import os
import shutil
import stat
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

import yaml

from .benchmarks import code_files, command_manifest, effective_messages, manifest, preflight, read_tasks, resolve_profile, runtime_manifest, resume_runtime, check_command
from .config import Benchmark, Grader, Model, RunRequest, digest, file_hash
from .executors import validate_score, write_json
from .store import Store, encode


def new_id(prefix: str):
    return prefix + "_" + uuid.uuid4().hex[:16]


def stage_code(command, destination: Path):
    if not command:
        return
    destination.mkdir(parents=True, exist_ok=True)
    for source in code_files(command):
        target = destination / source.relative_to(command.code_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def create_runs(store: Store, request: RunRequest):
    from .engine import launch
    prepared = []
    for benchmark_id in dict.fromkeys(request.benchmarks):
        benchmark = Benchmark.model_validate(store.get_config("benchmarks", benchmark_id))
        before = file_hash(Path(benchmark.data_path))
        tasks = read_tasks(benchmark, request.limit, request.repeats, request.sample_seed)
        inputs = manifest(benchmark, tasks)
        if inputs["dataset_sha256"] != before:
            raise ValueError("读取过程中数据文件变化，请固定数据后重试")
        for model_id in dict.fromkeys(request.models):
            model = Model.model_validate(store.get_config("models", model_id))
            preflight(store, benchmark, model, request.limit, request.sample_seed)
            config = {"benchmark": benchmark.model_dump(), "model": model.model_dump(),
                      "manifest": inputs, "runtime": runtime_manifest(), "concurrency": request.concurrency, "repeats": request.repeats,
                      "limit": request.limit, "sample_seed": request.sample_seed, "auto_score": request.auto_score,
                      "grader_model": store.get_config("models", benchmark.grader.model_id) if benchmark.grader.model_id else None,
                      "grader_code_manifest": command_manifest(benchmark.grader.command)}
            config["fingerprint"] = digest(config)
            prepared.append((benchmark, config, tasks))
    ids = []
    for benchmark, config, tasks in prepared:
        id = new_id("run")
        store.create_job(id, "generation", config, tasks)
        stage_code(benchmark.command, store.job_dir(id) / "code")
        stage_code(benchmark.grader.command, store.job_dir(id) / "grader-code")
        write_json(store.job_dir(id) / "manifest.json", store.job(id))
        ids.append(id)
    for id in ids:
        launch(store, id)
    return {"ids": ids}


def create_grading(store: Store, run_id: str, override: dict | None = None, automatic=False):
    from .engine import launch
    run = store.job(run_id)
    if run["kind"] != "generation":
        raise ValueError("请对 generation run 创建评分")
    grader = Grader.model_validate(override or run["config"]["benchmark"]["grader"])
    if grader.type == "none":
        return {"status": "not_required"}
    rows = store.items(run_id, "done")
    if not rows:
        raise ValueError("没有可评分的已完成产物")
    if grader.type == "exact_match" and any(row["input"]["gold"].get("answer") is None for row in rows):
        raise ValueError("exact_match 缺少参考答案")
    model = None
    if grader.type == "llm_judge" and any(r["result"].get("artifacts") or r["input"].get("references") or r["input"].get("judge_references") for r in rows):
        raise ValueError("内置 LLM Judge 只处理文本；含文件的评测请接入 command grader")
    if grader.model_id:
        model = store.get_config("models", grader.model_id) if override else run["config"].get("grader_model")
        if model is None:
            model = store.get_config("models", grader.model_id)
    id = new_id("grade")
    if grader.command:
        check_command(grader.command)
    code_manifest = command_manifest(grader.command)
    if not override and code_manifest != run["config"]["grader_code_manifest"]:
        raise ValueError("原评分脚本已变化，请显式指定新 grader 创建评分版本")
    config = {"grader": grader.model_dump(), "model": model, "runtime": runtime_manifest(), "concurrency": run["config"]["concurrency"],
              "code_manifest": code_manifest, "expected_total": run["total"],
              "expected_tasks": run["total"] // max(1, run["config"].get("repeats", 1)), "automatic": automatic,
              "benchmark_id": run["config"]["benchmark"]["id"], "model_id": run["config"]["model"]["id"],
              # Frozen at creation: the scores below were produced under *this*
              # version, and a later bump must not relabel them.
              "semantics_version": GRADING_SEMANTICS_VERSION}
    config["fingerprint"] = digest({"grader": config["grader"], "model": model, "code": code_manifest,
                                    "runtime": resume_runtime(config["runtime"]),
                                    "semantics": config["semantics_version"]})
    system_prompt = run["config"]["benchmark"].get("system_prompt", "")
    items = [{**row["input"], "messages": effective_messages(row["input"], system_prompt),
              "generation": row["result"]} for row in rows]
    source_hashes = {item["id"]: digest(item) for item in items}
    config["generation_snapshot"] = digest(sorted(source_hashes.items()))
    reused = {}
    if automatic:
        # Engine calls automatic grading while holding the generation job's
        # control lock. Idempotence is per input snapshot, not per run forever.
        previous = [j for j in store.jobs() if j["parent_id"] == run_id and j["config"].get("automatic")]
        compatible = []
        for prior in previous:
            if prior["config"]["fingerprint"] != config["fingerprint"]:
                continue
            prior_items = store.items(prior["id"])
            prior_hashes = {item["id"]: digest(item["input"]) for item in prior_items}
            if digest(sorted(prior_hashes.items())) == config["generation_snapshot"]:
                return prior
            compatible.append((prior, prior_items, prior_hashes))
        for prior in previous:
            if prior["status"] in {"created", "queued", "running", "paused", "pause_requested", "orphaned", "interrupted"}:
                store.event(run_id, f"已有自动评分 {prior['id']} 状态为 {prior['status']}；保留其状态，不重复判题。完成或显式恢复后再接入新增回答。")
                return prior
        if compatible and grader.command and grader.command.pass_env:
            raise ValueError("评分脚本使用 pass_env，无法确认环境与上次一致；请手动创建新评分版本，重新评分已保存的回答。旧分数不变。")
        if grader.type != "external":
            for prior, prior_items, prior_hashes in compatible:
                for item in prior_items:
                    item_id = item["id"]
                    if item_id not in reused and item["status"] == "done" and source_hashes.get(item_id) == prior_hashes[item_id]:
                        validate_score(item["result"], grader)
                        for artifact in item["input"]["generation"].get("artifacts", []):
                            get_artifact(store, run_id, item_id, artifact["name"])
                        reused[item_id] = {**item["result"], "reused_from": {"job_id": prior["id"], "item_id": item_id}}
    if model and model["provider"] != "mock" and not store.key(model["api_key_env"]):
        raise ValueError("Judge 凭据未配置；生成结果不会重跑")
    config["reused_score_count"] = len(reused)
    store.create_job(id, "grading", config, items, parent_id=run_id)
    for item_id, result in reused.items():
        store.finish_item(id, item_id, result)
    store.event(id, f"评分输入覆盖 {len(items)}/{run['total']}；复用 {len(reused)} 项同协议、相同输入的已完成评分。")
    stage_code(grader.command, store.job_dir(id) / "code")
    if grader.type == "external":
        store.update(id, status="awaiting_external")
        store.event(id, "等待人工提交/外部评分。可导出产物，随后导入成绩和来源。")
    else:
        launch(store, id)
    return store.job(id)


ROW_KEY = "CASE WHEN instr(i.id,'_r')>0 THEN substr(i.id,1,instr(i.id,'_r')-1) ELSE i.id END"


def score_rows(db, job_id: str | None = None):
    """Per (job, dataset row) aggregates of finished item scores.

    Returns {job_id: [(row_key, mean, n, hits), ...]}. Grouping by row first
    is what makes repeats honest: a row sampled 5 times contributes one
    number to the mean, not five correlated ones. The key is the item id with
    its `_r<k>` repeat suffix removed: a content digest of the dataset row,
    stable across runs of the same file. Older jobs were allowed to reuse the
    same business `task_id` for different rows, so grouping by task_id would
    silently merge distinct questions and invent repeats. `hits` counts
    repeats that reached the grader's declared max_score.
    """
    where = "j.kind='grading' AND i.status='done' AND json_type(i.result,'$.score') IN ('integer','real')"
    params: tuple = ()
    if job_id is not None:
        where += " AND i.job_id=?"
        params = (job_id,)
    grouped: dict[str, list[tuple]] = {}
    for row in db.execute(f"""SELECT i.job_id, {ROW_KEY}, avg(json_extract(i.result,'$.score')), count(*),
                                     sum(json_extract(i.result,'$.score') >= json_extract(j.config,'$.grader.max_score'))
                              FROM items i JOIN jobs j ON j.id=i.job_id WHERE {where}
                              GROUP BY i.job_id, {ROW_KEY}""", params):
        grouped.setdefault(row[0], []).append(tuple(row[1:]))
    return grouped


def _pass_at_k(n: int, c: int, k: int) -> float:
    # Unbiased estimator from Chen et al. 2021: 1 - C(n-c, k) / C(n, k).
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


Z95 = 1.96
SMALL_SAMPLE = 30


def wilson(p: float, n: int, z: float = Z95):
    """Wilson score interval for a proportion; never collapses to a point at 0/1."""
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z / denominator * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def statistics(task_rows: list[tuple], grader: dict | None):
    """Turn per-row (row_key, mean, n, hits) rows into a score summary.

    - mean_score: equal-weight mean over rows.
    - stderr: sample standard error of that mean across rows; None with < 2.
    - ci95 / ci_method: for binary single-shot scores the Wilson interval
      (`wilson`), which stays honest at 3/3 correct instead of printing
      [1.0, 1.0]. Bounded repeated scores use a conservative, task-level
      Hoeffding bound (`hoeffding`); other scores use mean ± 1.96 * stderr
      (`normal`), an approximation flagged `small_sample` below 30 rows.
    - pass_at: only when rows were repeated. "hits" counts repeats that
      reached max_score, so pass@k is meaningful for binary or capped scores;
      for graded rubrics it reads "share of rows with at least one perfect".
    """
    scored_items = sum(n for _, _, n, _ in task_rows)
    if not task_rows:
        return {"mean_score": None, "stderr": None, "ci95": None, "ci_method": None, "small_sample": False,
                "scored": 0, "scored_tasks": 0, "pass_at": {}, "repeats_per_task": None}
    means = [m for _, m, _, _ in task_rows]
    counts = [n for _, _, n, _ in task_rows]
    tasks = len(means)
    mean = sum(means) / tasks
    lo_bound = grader["min_score"] if grader else -math.inf
    hi_bound = grader["max_score"] if grader else math.inf
    stderr = None
    if tasks >= 2:
        variance = sum((m - mean) ** 2 for m in means) / (tasks - 1)
        stderr = math.sqrt(variance / tasks)
    binary = grader is not None and all(n == 1 for n in counts) and all(m in (lo_bound, hi_bound) for m in means)
    ci = method = None
    if binary:
        span = hi_bound - lo_bound
        low, high = wilson((mean - lo_bound) / span, tasks)
        ci, method = [lo_bound + low * span, lo_bound + high * span], "wilson"
    elif grader is not None and any(n > 1 for n in counts):
        # Independent units are tasks, not repeats; zero observed variance
        # does not establish certainty about unseen tasks.
        half = (hi_bound - lo_bound) * math.sqrt(math.log(2 / 0.05) / (2 * tasks))
        ci, method = [max(lo_bound, mean - half), min(hi_bound, mean + half)], "hoeffding"
    elif stderr is not None:
        ci, method = [max(lo_bound, mean - Z95 * stderr), min(hi_bound, mean + Z95 * stderr)], "normal"
    pass_at = {}
    smallest = min(counts)
    if smallest > 1:
        for k in sorted({1, smallest}):
            pass_at[str(k)] = sum(_pass_at_k(n, int(hits), k) for _, _, n, hits in task_rows) / tasks
    return {"mean_score": mean, "stderr": stderr, "ci95": ci, "ci_method": method, "small_sample": tasks < SMALL_SAMPLE,
            "scored": scored_items, "scored_tasks": tasks, "pass_at": pass_at,
            "repeats_per_task": {"min": smallest, "max": max(counts)}}


def _sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test on discordant pairs (ties dropped).

    For binary scores this *is* McNemar's exact test. For graded scores it is
    a distribution-free fallback that stays valid at n = 2, unlike the normal
    approximation, at the price of ignoring the size of each difference.
    """
    discordant = wins + losses
    if not discordant:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(discordant, i) for i in range(k + 1)) / 2 ** discordant
    return min(1.0, 2 * tail)


def compare_gradings(store: Store, first_id: str, second_id: str):
    """Paired comparison of two grading jobs on the same rows.

    Two overlapping marginal intervals say nothing about whether B beats A:
    the models answered the *same* questions, so the right quantity is the
    per-row score difference. Returns its mean and win/loss/tie counts. Binary
    scores use exact McNemar; graded scores use the paired mean-difference
    interval. The normal 95% interval on the mean difference is only reported
    with >= SMALL_SAMPLE rows; below that it is unreliable and omitted rather
    than caveated.

    A verdict (`better`) is only issued when both gradings cover their full
    planned set. On partial coverage the p-value still describes the paired
    subset, but `provisional` is set and `better` stays None.
    """
    a, b = store.job(first_id), store.job(second_id)
    if a["kind"] != "grading" or b["kind"] != "grading":
        raise ValueError("只能对比两个评分任务")
    sa, sb = summary(store, a), summary(store, b)
    if sa["benchmark_id"] != sb["benchmark_id"] or sa["protocol_id"] != sb["protocol_id"]:
        raise ValueError("两个评分不属于同一 benchmark 和评测协议，逐题差值没有意义")
    with store.db() as db:
        rows_a = {key: (mean, n, hits) for key, mean, n, hits in score_rows(db, first_id).get(first_id, [])}
        rows_b = {key: (mean, n, hits) for key, mean, n, hits in score_rows(db, second_id).get(second_id, [])}
    shared = sorted(set(rows_a) & set(rows_b))
    if len(shared) < 2:
        raise ValueError("两个评分没有足够的共同题目")
    grader = a["config"]["grader"]
    lo, hi = grader["min_score"], grader["max_score"]
    diffs = [rows_b[k][0] - rows_a[k][0] for k in shared]
    n = len(diffs)
    mean = sum(diffs) / n
    stderr = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1) / n)
    small = n < SMALL_SAMPLE
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    provisional = bool(sa.get("provisional") or sb.get("provisional"))

    def planned_tasks(job: dict) -> int:
        if job["config"].get("expected_tasks") is not None:
            return job["config"]["expected_tasks"]
        # Compatibility for gradings created before expected_tasks was frozen.
        parent = store.job(job["parent_id"])
        return job["config"].get("expected_total", job["total"]) // max(1, parent["config"].get("repeats", 1))

    expected = max(planned_tasks(a), planned_tasks(b), len(rows_a | rows_b))
    ci = None if small else [mean - Z95 * stderr, mean + Z95 * stderr]
    result = {"first": {"id": first_id, "model_id": sa["model_id"]}, "second": {"id": second_id, "model_id": sb["model_id"]},
              "benchmark_id": sa["benchmark_id"], "protocol_id": sa["protocol_id"], "paired_tasks": n,
              "only_first": len(rows_a) - n, "only_second": len(rows_b) - n, "missing_both": max(0, expected - len(rows_a | rows_b)),
              "expected_total": expected, "provisional": provisional,
              "mean_difference": mean, "stderr": stderr, "ci95": ci,
              "small_sample": small, "better": None, "wins": wins, "losses": losses, "ties": n - wins - losses}
    binary = all(rows_a[k][1] == 1 and rows_b[k][1] == 1 and rows_a[k][0] in (lo, hi) and rows_b[k][0] in (lo, hi) for k in shared)
    if binary:
        p = _sign_test_p(wins, losses)
        result.update(test="mcnemar", mcnemar_p=p, significant=p < 0.05 and not provisional)
    else:
        # The estimand displayed above is the mean score difference. A sign
        # test answers a different question (which model wins more rows) and
        # can point opposite to the mean when win magnitudes differ. Do not use
        # it to declare a mean-score winner. Below 30 rows remain descriptive.
        significant = ci is not None and (ci[0] > 0 or ci[1] < 0) and not provisional
        result.update(test="paired_mean", significant=significant)
    if result["significant"]:
        result["better"] = "second" if mean > 0 else "first"
    return result


def summary(store: Store, job: dict, context: dict | None = None):
    config = job["config"]
    grader = config["grader"] if job["kind"] == "grading" else None
    stats = statistics([], grader)
    if job["kind"] == "grading":
        if context is not None:
            rows = context["scores"].get(job["id"], [])
        else:
            with store.db() as db:
                rows = score_rows(db, job["id"]).get(job["id"], [])
        stats = statistics(rows, grader)
    result = {**job, **stats, "expected_total": config.get("expected_total", job["total"])}
    result["provisional"] = stats["scored"] < result["expected_total"] if job["kind"] == "grading" else job["counts"].get("done", 0) < job["total"]
    if job["kind"] == "generation":
        result["benchmark_id"] = config["benchmark"]["id"]
        result["model_id"] = config["model"]["id"]
        result["metric"] = ""
        result["protocol_id"] = digest(summary_protocol(job))[:12]
    else:
        result["benchmark_id"], result["model_id"] = config["benchmark_id"], config["model_id"]
        result["metric"] = grader["metric"]
        parent = context["jobs"][job["parent_id"]] if context is not None else store.job(job["parent_id"])
        result["protocol_id"] = digest({"generation": summary_protocol(parent), "grader": grading_protocol(config)})[:12]
        external = context["external"] if context is not None else {r["id"]: r for r in store.registry("external")}
        if job["id"] in external:
            result["external"] = external[job["id"]]
    result["usage"] = context["usage"].get(job["id"], {"input_tokens": 0, "output_tokens": 0, "attempts": 0}) if context is not None else store.usage(job["id"])
    return result


# Bump when the platform's own scoring semantics change in a way that makes
# earlier scores incomparable (e.g. how model_failure is scored, how answers
# are extracted). Unlike the core file hashes, an unrelated bug fix in disk
# cleanup or the UI does not touch it.
GRADING_SEMANTICS_VERSION = 4
# Gradings created before the version was frozen into the job carry no
# `semantics_version`. At that time the live constant was 2, so that is what
# their scores were produced (and their protocol_id computed) under. Pin it:
# a later bump must not silently relabel history.
LEGACY_SEMANTICS_VERSION = 2
# `token_limit_param` is in: max_tokens vs max_completion_tokens is a
# different request field with different semantics on reasoning models, not a
# connection setting.
JUDGE_PROTOCOL_FIELDS = ("provider", "model", "temperature", "max_tokens", "token_limit_param", "extra_body")


def grading_protocol(config: dict):
    """The grading protocol: everything that shaped the *scores*.

    Distinct from `config["fingerprint"]`, which additionally pins core file
    hashes and the Judge's connection settings so that an automatic grading is
    only *reused* byte-for-byte. Here the Judge's gateway, timeout, retry and
    quota settings are excluded (they change where the request goes, not what
    is asked), as are core hashes; the grader definition, grader code and the
    scoring semantics version *frozen at creation* stay in.
    """
    model = config.get("model") or None
    if model:
        model = {k: model.get(k, "max_tokens" if k == "token_limit_param" else None) for k in JUDGE_PROTOCOL_FIELDS}
    runtime = resume_runtime(config.get("runtime")) or {}
    return {"grader": config["grader"], "model": model, "code": config.get("code_manifest"),
            "python": runtime.get("python"), "semantics": config.get("semantics_version", LEGACY_SEMANTICS_VERSION)}


def summary_protocol(job):
    """The generation protocol: everything that shaped the *answers*.

    The grader is deliberately excluded (it is fingerprinted separately on the
    grading job), so re-judging with new instructions keeps runs comparable.
    Core code hashes are excluded too: they gate *resuming* a frozen job, but
    a bug-fix release should not make every earlier experiment incomparable.
    """
    c = job["config"]
    benchmark = {k: v for k, v in c["benchmark"].items() if k != "grader"}
    runtime = resume_runtime(c.get("runtime")) or {}
    return {"benchmark": benchmark, "manifest": c["manifest"],
            "runtime": {"python": runtime.get("python"), "dependencies": runtime.get("dependencies")},
            "limit": c["limit"], "repeats": c["repeats"], "sample_seed": c.get("sample_seed"),
            "max_tokens": c["model"]["max_tokens"], "token_limit_param": c["model"].get("token_limit_param", "max_tokens"),
            "temperature": c["model"]["temperature"], "extra_body": c["model"]["extra_body"]}


def get_artifact(store: Store, job_id: str, item_id: str, name: str):
    row = store.item(job_id, item_id)
    result = row["result"] or {}
    listed = next((a for a in result.get("artifacts", []) if a["name"] == name), None)
    if not listed:
        raise ValueError("产物未在任务结果中登记")
    root = Path(result["artifact_dir"]).resolve()
    path = (root / name).resolve()
    if not root.is_relative_to(store.job_dir(job_id).resolve()) or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("产物路径越界")
    if file_hash(path) != listed["sha256"]:
        raise ValueError("产物校验失败，文件可能被修改")
    return path


def export_run(store: Store, job_id: str):
    job = store.job(job_id)
    destination = store.job_dir(job_id) / "export.zip"
    all_jobs = [job] + [j for j in store.jobs() if j["parent_id"] == job_id]
    if any(j["status"] in {"queued", "running", "pause_requested"} for j in all_jobs):
        raise ValueError("请先等待相关运行/评分完成或暂停，再导出一致的结果包")
    import hashlib
    import tempfile
    # Same secret set redaction knows about (models' api_key_env plus every
    # command.pass_env name), so a binary artifact cannot carry out a
    # credential that the JSON redactor would have caught.
    secrets = [s.encode() for s in [*store.secrets().values(),
                                    *[store.key(name) for name in store.secret_env_names()]] if s]
    overlap = max((len(s) for s in secrets), default=1) - 1
    # Build privately and publish atomically; a failed export must not truncate
    # an earlier valid archive or expose a partially checked file.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=store.job_dir(job_id)) as temp:
        staging = Path(temp) / "export.zip"
        checksums = {}
        with zipfile.ZipFile(staging, "w", zipfile.ZIP_DEFLATED) as z:
            def text_file(name, value):
                raw = value.encode()
                z.writestr(name, raw)
                checksums[name] = hashlib.sha256(raw).hexdigest()

            text_file("manifest.json", encode(store.redact_data(summary(store, job))))
            for current in all_jobs:
                rows = store.items(current["id"])
                text_file(current["id"] + "/manifest.json", encode(store.redact_data(summary(store, current))))
                entries = [{"id": row["id"], "task_id": row["input"]["task_id"], "repeat": row["input"].get("repeat"),
                            "status": row["status"], "result": row["result"], "error": row["error"]} for row in rows]
                text_file(current["id"] + "/results.jsonl", "\n".join(encode(e) for e in store.redact_data(entries)))
                for row in rows:
                    for a in (row["result"] or {}).get("artifacts", []):
                        path = get_artifact(store, current["id"], row["id"], a["name"])
                        name = current["id"] + "/artifacts/" + row["id"] + "/" + a["name"]
                        checksum, tail = hashlib.sha256(), b""
                        with path.open("rb") as src, z.open(name, "w", force_zip64=True) as dst:
                            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                                if any(secret in tail + chunk for secret in secrets):
                                    raise ValueError("交付文件包含已知凭据，拒绝导出")
                                checksum.update(chunk)
                                dst.write(chunk)
                                tail = (tail + chunk)[-overlap:] if overlap else b""
                        if checksum.hexdigest() != a["sha256"]:
                            raise ValueError("导出期间产物变化，拒绝发布")
                        checksums[name] = checksum.hexdigest()
            text_file("NOTICE.txt", store.redact("通用实验导出，不是官方提交包。不主动包含原始输入/gold、凭据或原始进程日志；生成和评分输出可能包含源材料内容，外发前须审查。官方提交格式需由 benchmark 专用转换脚本生成。\n"))
            z.writestr("SHA256SUMS", "\n".join(checksum + "  " + name for name, checksum in sorted(checksums.items())) + "\n")
        staging.replace(destination)
    return destination


def import_bundle(store: Store, content: bytes, name: str):
    root = store.root / "imports" / uuid.uuid4().hex[:12]
    if len(content) > 48 * 1024 * 1024:
        raise ValueError("上传文件超过 48 MiB；大数据请使用执行机器上的路径")
    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            entries = z.infolist()
            if len(entries) > 5000 or sum(i.file_size for i in entries) > 200 * 1024 * 1024:
                raise ValueError("ZIP 解压后过大")
            seen = set()
            for info in entries:
                path = PurePosixPath(info.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in info.filename or "\x00" in info.filename or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("ZIP 存在越界路径或符号链接")
                if path in seen:
                    raise ValueError("ZIP 存在重复路径")
                seen.add(path)
                if any(part in {".env", "credentials.json", "id_rsa", "id_ed25519"} or part.startswith(".env.") for part in path.parts):
                    raise ValueError("ZIP 包含敏感凭据文件，请先移除")
            root.mkdir(parents=True)
            for info in entries:
                destination = root / info.filename
                if info.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, destination.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    elif Path(name).suffix.lower() in {".jsonl", ".yaml", ".yml", ".json"} and Path(name).name == name:
        root.mkdir(parents=True)
        (root / name).write_bytes(content)
    else:
        raise ValueError("仅接受 ZIP、JSONL、JSON 或 YAML；上传不会自动执行代码")
    return {"directory": str(root), "files": [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()], "executed": False}


def dispatch(store: Store, action: str, payload: dict):
    from .engine import launch, reconcile, request_pause, recover_orphan
    if action in {"storage.usage", "storage.preview", "storage.clean"}:
        from . import disk
        if action == "storage.usage":
            return disk.usage(store)
        if action == "storage.preview":
            return disk.preview(store, payload["id"])
        return disk.clean(store, payload["id"], payload["plan_id"], confirm=payload.get("confirm") is True)
    if action == "overview":
        records = [reconcile(store, j) for j in store.jobs()]
        with store.db() as db:
            usage = {r["job_id"]: {k: r[k] for k in ("input_tokens", "output_tokens", "attempts")} for r in db.execute("SELECT * FROM job_usage")}
            scores = score_rows(db)
        context = {"jobs": {j["id"]: j for j in records}, "usage": usage, "scores": scores,
                   "external": {r["id"]: r for r in store.registry("external")}}
        jobs = [summary(store, j, context) for j in records]
        models = [{**m, "has_key": m["provider"] == "mock" or bool(store.key(m["api_key_env"]))} for m in store.registry("models")]
        return {"workspace": str(store.root), "models": models, "benchmarks": store.registry("benchmarks"), "jobs": jobs}
    if action == "model.save":
        model = Model.model_validate(payload["config"])
        model.check_gateway_destination()
        for m in store.registry("models"):
            other = Model.model_validate(m)
            if other.id != model.id and other.pool == model.pool and (other.concurrency, other.rpm) != (model.concurrency, model.rpm):
                raise ValueError("同一 quota_group 的 concurrency/rpm 必须一致")
        for active in store.jobs():
            if active["status"] in {"queued", "running", "pause_requested"}:
                snapshot = active["config"].get("model")
                if snapshot and Model.model_validate(snapshot).pool == model.pool:
                    frozen = Model.model_validate(snapshot)
                    if (frozen.concurrency, frozen.rpm) != (model.concurrency, model.rpm):
                        raise ValueError("该配额组存在运行中的实验，暂不能改变共享限额")
        if payload.get("key") and not model.api_key_env:
            raise ValueError("设置密钥需要有效 api_key_env")
        store.register("models", model.model_dump())
        if payload.get("key"):
            store.set_key(model.api_key_env, payload["key"])
        return {"id": model.id}
    if action == "benchmark.save":
        data = yaml.safe_load(payload["yaml"]) if "yaml" in payload else payload["config"]
        bench = resolve_profile(data, Path(payload.get("base_dir") or os.getcwd()))
        count = len(read_tasks(bench))
        store.register("benchmarks", bench.model_dump())
        return {"id": bench.id, "tasks": count}
    if action == "preflight":
        return preflight(store, Benchmark.model_validate(store.get_config("benchmarks", payload["benchmark"])), Model.model_validate(store.get_config("models", payload["model"])), payload.get("limit"), payload.get("sample_seed"))
    if action == "run.create":
        return create_runs(store, RunRequest.model_validate(payload))
    if action == "job.get":
        job = reconcile(store, store.job(payload["id"]))
        offset, limit = max(0, int(payload.get("offset", 0))), min(100, max(1, int(payload.get("limit", 50))))
        return store.redact_data({"job": summary(store, job), "items": store.items(job["id"], limit=limit, offset=offset),
                                  "offset": offset, "limit": limit, **store.history(job["id"])})
    if action == "job.pause":
        return request_pause(store, payload["id"])
    if action == "job.recover":
        return recover_orphan(store, payload["id"], confirm=payload.get("confirm") is True)
    if action == "job.resume":
        return launch(store, payload["id"])
    if action == "grade.create":
        return create_grading(store, payload["id"], payload.get("grader"))
    if action == "grade.compare":
        return compare_gradings(store, payload["first"], payload["second"])
    if action == "external.import":
        job = store.job(payload["id"])
        if job["kind"] != "grading" or job["config"]["grader"]["type"] != "external":
            raise ValueError("仅外部评分任务支持成绩导入")
        if job["status"] == "completed":
            raise ValueError("已导入的成绩不可覆盖；请新建评分版本")
        if not payload.get("source"):
            raise ValueError("请填写成绩来源或提交凭据标识")
        records = payload.get("records", [])
        if not records and not payload.get("metrics"):
            raise ValueError("需要逐题 records 或平台返回的汇总 metrics")
        items = {r["id"]: r for r in store.items(job["id"])}
        if len({r["id"] for r in records}) != len(records) or any(r["id"] not in items for r in records):
            raise ValueError("逐题成绩的内部任务 ID 无效或重复")
        grader = Grader.model_validate(job["config"]["grader"])
        parsed = [(r["id"], validate_score(r, grader)) for r in records]
        if grader.failure_policy == "floor":
            for item_id, result in parsed:
                if items[item_id]["input"]["generation"].get("outcome") == "model_failure" and result["score"] != grader.min_score:
                    raise ValueError(
                        f"任务 {item_id} 的成绩与 failure_policy=floor 冲突：模型失败应为 {grader.min_score} 分。"
                        "本次未导入任何成绩；如需保留官方原分，请新建 failure_policy=grade 的外部评分版本。")
        metrics = payload.get("metrics", {})
        if not isinstance(metrics, dict):
            raise ValueError("metrics 必须是对象")
        metadata = encode({"id": job["id"], "source": payload["source"], "metrics": metrics, "imported": time.time()})
        with store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            status = db.execute("SELECT status FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
            if status == "completed":
                raise ValueError("该评分已被导入，请新建评分版本")
            for item_id, result in parsed:
                db.execute("UPDATE items SET status='done',result=?,error=NULL WHERE job_id=? AND id=?", (encode(result), job["id"], item_id))
            db.execute("INSERT INTO registry(kind,id,config) VALUES('external',?,?)", (job["id"], metadata))
            db.execute("UPDATE jobs SET status='completed',updated=? WHERE id=?", (time.time(), job["id"]))
        return store.job(job["id"])
    if action == "upload":
        return import_bundle(store, base64.b64decode(payload["data"], validate=True), payload["name"])
    if action in {"export", "artifact"}:
        path = export_run(store, payload["id"]) if action == "export" else get_artifact(store, payload["id"], payload["item_id"], payload["name"])
        if path.stat().st_size > 48 * 1024 * 1024:
            return {"path": str(path), "large": True, "sha256": file_hash(path)}
        return {"name": path.name, "data": base64.b64encode(path.read_bytes()).decode(), "sha256": file_hash(path)}
    if action == "demo":
        package_root = Path(__file__).resolve().parents[1]
        examples = package_root / "examples"
        if not examples.exists():
            examples = package_root.parent / "examples"
        if not any(m["id"] == "offline-demo" for m in store.registry("models")):
            dispatch(store, "model.save", {"config": {"id": "offline-demo", "provider": "mock", "model": "deterministic-demo"}})
        for filename in ("chat.yaml", "agent.yaml"):
            content = (examples / filename).read_text()
            if not any(b["id"] == yaml.safe_load(content)["id"] for b in store.registry("benchmarks")):
                dispatch(store, "benchmark.save", {"yaml": content, "base_dir": str(examples)})
        return {"ok": True, "notice": "离线样例，不代表真实模型能力，不调用外部 API"}
    raise ValueError(f"未知操作: {action}")
