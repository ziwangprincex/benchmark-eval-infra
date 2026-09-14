from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import signal
import sys
import time
import uuid
from pathlib import Path

from .config import Benchmark, Command, Grader, Model, file_hash
from .benchmarks import command_manifest, effective_messages
from .providers import InfraError, Paused, call_model
from .store import Store, encode
from .processes import process_identity, remove_docker_container


def response_record(store: Store, job_id: str, item_id: str):
    # Only completed requests store a parsed response. The display status may
    # be redacted, so it cannot determine recovery or the Judge sampling budget.
    with store.db() as db:
        row = db.execute("""SELECT a.seq,a.details,p.response FROM attempts a
            LEFT JOIN parsed_responses p ON p.attempt_seq=a.seq
            WHERE a.job_id=? AND a.item_id=?
            AND json_type(a.details,'$.response')='object'
            AND NOT EXISTS (SELECT 1 FROM judge_rejections r WHERE r.attempt_seq=a.seq)
            ORDER BY a.seq DESC LIMIT 1""", (job_id, item_id)).fetchone()
    if row is None:
        return None
    if row[2] is not None:
        return {"seq": row[0], "response": json.loads(row[2])}
    details = json.loads(row[1])
    if details.get("response_storage") == "parsed_responses":
        raise InfraError("已保存响应的原件缺失，无法可靠恢复；不会自动重新请求模型。", retryable=False)
    response = details["response"]
    if "[REDACTED]" in encode(response):
        raise InfraError("旧版已保存响应含脱敏内容，无法还原原始回答；不会自动重新请求模型。", retryable=False)
    return {"seq": row[0], "response": response}


def saved_response(store: Store, job_id: str, item_id: str):
    record = response_record(store, job_id, item_id)
    return record["response"] if record else None


def parse_judge_response(text: str, grader: Grader):
    decoder = json.JSONDecoder()
    try:
        result = decoder.decode(text.strip())
    except ValueError:
        candidates, offset = [], 0
        while offset < len(text):
            start = text.find("{", offset)
            if start < 0:
                break
            try:
                result, length = decoder.raw_decode(text[start:])
                offset = start + length
                if isinstance(result, dict) and "score" in result:
                    candidates.append(result)
            except ValueError:
                offset = start + 1
        if len(candidates) != 1:
            raise InfraError("Judge 输出没有唯一可识别的评分 JSON 对象", retryable=False)
        result = candidates[0]
    if not isinstance(result, dict):
        raise InfraError("Judge 评分必须是 JSON 对象", retryable=False)
    return validate_score(result, grader)


async def judge_text(store: Store, job: dict, task: dict, grader: Grader, model: Model, messages: list[dict], stop):
    while True:
        if stop and stop():
            raise Paused("评分已暂停")
        record = response_record(store, job["id"], task["id"])
        if record is None:
            with store.db() as db:
                count = db.execute("SELECT count(*) FROM attempts WHERE job_id=? AND item_id=? AND json_type(details,'$.response')='object'", (job["id"], task["id"])).fetchone()[0]
            if count >= grader.max_response_attempts:
                raise InfraError("Judge 格式重采预算已耗尽；原回答与失败响应已保留。请调整评分配置并创建新评分版本。", retryable=False)
            await call_model(store, model, messages, job["id"], task["id"], stop)
            record = response_record(store, job["id"], task["id"])
            if record is None:
                raise InfraError("Judge 响应未持久化，拒绝使用无来源的评分")
        response = record["response"]
        try:
            if response.get("outcome") == "model_failure" or response.get("truncated"):
                raise InfraError("Judge 请求被拒绝或响应被截断，不是被测模型失败")
            result = parse_judge_response(response["text"], grader)
            return {**result, "judge_response": response, "judge_attempt_seq": record["seq"]}
        except (ValueError, TypeError, KeyError, InfraError) as exc:
            reason = store.redact(str(exc))[:1000]
            with store.db() as db:
                db.execute("INSERT OR IGNORE INTO judge_rejections VALUES(?,?,?,?,?)",
                           (record["seq"], job["id"], task["id"], reason, time.time()))
            store.event(job["id"], f"任务 {task['task_id']} 的 Judge attempt {record['seq']} 无效：{reason}；按固定预算重采，不重跑生成。")


def write_json(path: Path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def artifacts(root: Path, names: list[str]):
    collected = []
    if any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise InfraError("artifacts 必须是不重复的相对路径字符串列表")
    for name in names:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise InfraError("产物必须使用相对路径")
        path = root / name
        resolved = path.resolve()
        if path.is_symlink() or not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
            raise InfraError(f"产物路径非法或不存在: {name}")
        try:
            collected.append({"name": str(resolved.relative_to(root.resolve())), "size": path.stat().st_size, "sha256": file_hash(path)})
        except OSError as exc:
            raise InfraError(f"读取产物 {name} 失败: {exc.strerror or exc}") from exc
    return collected


async def execute_command(store: Store, job_id: str, task: dict, command: Command, model: Model | None, grading=False):
    if not command.trusted:
        raise InfraError("外部代码尚未被信任", fatal=True)
    attempt_dir = store.job_dir(job_id) / "tasks" / task["id"] / uuid.uuid4().hex[:12]
    input_dir, output_dir = attempt_dir / "input", attempt_dir / "output"
    input_dir.mkdir(parents=True)
    output_dir.mkdir()
    code_dir = store.job_dir(job_id) / "code"
    snapshot = store.job(job_id)["config"]
    expected_code = snapshot["code_manifest"] if grading else snapshot["manifest"]["code"]
    staged_command = command.model_copy(update={"code_dir": str(code_dir)})
    if command_manifest(staged_command) != expected_code:
        raise InfraError("已冻结的执行代码被修改，拒绝继续", fatal=True)
    public = {k: task[k] for k in ("id", "task_id", "repeat", "prompt", "messages", "context") if k in task}
    public["reference_files"] = []
    for ref in task.get("references", []):
        target = input_dir / "references" / ref["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ref["source"], target)
        if file_hash(target) != ref["sha256"]:
            raise InfraError("复制期间参考文件变化", fatal=True)
        public["reference_files"].append("references/" + ref["name"])
    generated_dir = None
    if grading:
        public["gold"] = task["gold"]
        public["generation"] = task["generation"]
        public["judge_files"] = []
        for ref in task.get("judge_references", []):
            target = input_dir / "judge_references" / ref["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref["source"], target)
            if file_hash(target) != ref["sha256"]:
                raise InfraError("评分参考文件已变化", fatal=True)
            public["judge_files"].append("judge_references/" + ref["name"])
        if task["generation"].get("artifacts"):
            from .service import get_artifact
            generated_dir = attempt_dir / "generated"
            generated_dir.mkdir()
            for artifact in task["generation"]["artifacts"]:
                try:
                    source = get_artifact(store, store.job(job_id)["parent_id"], task["id"], artifact["name"])
                except ValueError as exc:
                    # Tampered or missing artifact: this item stays unscored and
                    # visible as an error; other items keep grading.
                    raise InfraError(f"交付物 {artifact['name']} {exc}", retryable=False) from exc
                target = generated_dir / artifact["name"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                if file_hash(target) != artifact["sha256"]:
                    raise InfraError("复制评分交付物期间文件变化", fatal=True)
        public["generation"] = {**public["generation"], "artifact_dir": "/generated" if command.runtime == "docker" and generated_dir else str(generated_dir or "")}
    write_json(input_dir / "task.json", public)
    write_json(input_dir / "model.json", model.model_dump() if model else {})
    environment = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if k in os.environ}
    # No parent env dump, cloud credentials, HOME secrets, or judge key are inherited.
    environment["HOME"] = str(attempt_dir)
    names = set(command.pass_env)
    if model and model.api_key_env:
        names.add(model.api_key_env)
    for name in names:
        value = store.key(name)
        if value:
            environment[name] = value
    if command.runtime == "docker":
        paths = {"python": "python", "code": "/code", "input": "/input", "output": "/output",
                 "task": "/input/task.json", "model": "/input/model.json", "result": "/output/result.json"}
    else:
        paths = {"python": sys.executable, "code": str(code_dir), "input": str(input_dir), "output": str(output_dir),
                 "task": str(input_dir / "task.json"), "model": str(input_dir / "model.json"), "result": str(output_dir / "result.json")}
    argv = []
    for argument in command.argv:
        for key, value in paths.items():
            argument = argument.replace("{" + key + "}", value)
        argv.append(argument)
    execution_id = uuid.uuid4().hex
    container_name = "evalinfra-" + execution_id
    if command.runtime == "docker":
        # Not "--rm": we need to inspect the container after it exits (to tell
        # an out-of-memory kill apart from a script bug) before removing it.
        prefix = ["docker", "run", "--pull=never", "--name", container_name,
                  "--label", "benchmark-eval-infra.execution=" + execution_id,
                  "--label", "benchmark-eval-infra.job=" + job_id,
                  "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=512",
                  "--memory", command.memory, "--memory-swap", command.memory,
                  "--mount", f"type=bind,src={code_dir},dst=/code,readonly",
                  "--mount", f"type=bind,src={input_dir},dst=/input,readonly",
                  "--mount", f"type=bind,src={output_dir},dst=/output", "--workdir", "/output"]
        # Run as the host caller's uid:gid rather than the image's default
        # (often root), so a compromised or buggy benchmark container can't
        # write to root-owned files outside the mounted read-write /output.
        if hasattr(os, "getuid"):
            prefix += ["--user", f"{os.getuid()}:{os.getgid()}"]
        if generated_dir:
            prefix += ["--mount", f"type=bind,src={generated_dir},dst=/generated,readonly"]
        for name in sorted(names):
            if name in environment:
                prefix += ["--env", name]
        # "--" terminates docker's own flag parsing: everything after it is the
        # image and the container command, never an option. Config validation
        # already rejects a leading-dash image; this is the second line of
        # defence so the hardening flags above cannot be undone by a config.
        argv = prefix + ["--", command.image] + argv
        # Docker CLI needs user context; this env is not passed into the container.
        for key in ("HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
            if key in os.environ:
                environment[key] = os.environ[key]
    start = time.monotonic()
    log_path = attempt_dir / "process.log"
    timed_out = False
    oom_killed = False
    cancelled = None
    metadata = {"runtime": command.runtime, "container": container_name if command.runtime == "docker" else None,
                "pid": None, "identity": None, "item_id": task["id"], "attempt_dir": str(attempt_dir)}
    store.execution(execution_id, job_id, metadata)
    with log_path.open("wb") as log:
        try:
            process = await asyncio.create_subprocess_exec(*argv, cwd=output_dir, env=environment,
                stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
            # The worker.lock fd is deliberately NOT inherited. flock lives on
            # the open file description, so a child holding the fd can simply
            # flock(LOCK_UN) and release the worker's lock -- letting a second
            # worker start on the same job and write the same results. Under
            # `runtime: host` that child is arbitrary benchmark code. Orphan
            # detection does not need it: the `executions` row is written
            # before spawn and cleared after exit, so it already covers a
            # strictly wider window than the inherited lock did.
        except BaseException:
            # Includes CancelledError: without this the row stays "active" with
            # pid=None, which terminate_execution refuses to reclaim, pinning
            # the job in "orphaned" with no recovery path.
            store.execution(execution_id, job_id, metadata, status="not_started")
            raise
        metadata["pid"] = process.pid
        store.execution(execution_id, job_id, metadata)
        # process_identity shells out to `ps` (~3ms, up to its 3s timeout).
        # Run it off the event loop: called inline it stalls every other
        # consumer in this worker once per command execution.
        metadata["identity"] = await asyncio.to_thread(process_identity, process.pid)
        store.execution(execution_id, job_id, metadata)
        try:
            try:
                await asyncio.wait_for(process.wait(), timeout=command.timeout)
            except (TimeoutError, asyncio.CancelledError) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    cancelled = exc
                else:
                    timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    except TimeoutError as exc:
                        raise InfraError("执行器进程尚未结束，请检查遗留执行后恢复", fatal=True) from exc
        finally:
            if command.runtime == "docker":
                cleanup = asyncio.create_task(asyncio.to_thread(remove_docker_container,
                    {"id": execution_id, "job_id": job_id, "metadata": metadata}))
                try:
                    try:
                        container = await asyncio.shield(cleanup)
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                        container = await asyncio.shield(cleanup)
                    oom_killed = bool(container and container.get("State", {}).get("OOMKilled"))
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    raise InfraError(f"Docker 清理未完成：{exc}；请检查遗留执行后恢复", fatal=True) from exc
    store.execution(execution_id, job_id, metadata, status="finished")
    if cancelled is not None:
        raise cancelled
    # Logs are private, but redact known credentials before exposing their tail.
    with log_path.open("rb") as f:
        f.seek(max(0, log_path.stat().st_size - 16000))
        tail = store.redact(f.read().decode(errors="replace"))
        for name in names:
            if environment.get(name):
                tail = tail.replace(environment[name], "[REDACTED]")
    store.attempt(job_id, task["id"], {"status": "timeout" if timed_out else "command_exit", "exit_code": process.returncode,
                                      "oom_killed": oom_killed, "latency": time.monotonic() - start, "log_tail": tail})
    if timed_out:
        if grading or command.timeout_outcome == "infra_error":
            raise InfraError("执行器超时，按 Profile 记为基础设施失败；已完成的生成结果保留")
        return {**timeout_checkpoint(store, output_dir), "outcome": "model_failure", "failure_reason": "task_timeout",
                "artifact_dir": str(output_dir)}
    if oom_killed:
        # A container killed for exceeding its memory limit never gets to
        # write result.json, so this has to be checked before the generic
        # "no result.json" error below, which would otherwise mask it.
        raise InfraError(
            f"容器超出内存限制（{command.memory}）被系统杀死，退出码 {process.returncode}；"
            "这是基础设施问题而非模型表现，可以调大该 benchmark 的 command.memory 后重跑"
        )
    result_file = output_dir / "result.json"
    if not result_file.is_file() or result_file.is_symlink() or result_file.stat().st_size > 8 * 1024 * 1024:
        raise InfraError(f"执行器没有返回合法 result.json，退出码 {process.returncode}；查看 attempt 日志")
    # A malformed result.json is this item's problem, not a reason to mark the
    # other 999 items' run as failed; keep it a per-item, non-fatal infra error.
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InfraError(f"执行器写出的 result.json 不是合法 JSON: {store.redact(str(exc))[:300]}") from exc
    if not isinstance(result, dict):
        raise InfraError("result.json 必须是 JSON 对象")
    if result.get("outcome") == "infra_error":
        raise InfraError(store.redact(str(result.get("error", "执行器报告基础设施错误"))))
    if process.returncode:
        raise InfraError(f"执行器退出码 {process.returncode}；已有文件不作为完成依据")
    if grading:
        return validate_score(result)
    if result.get("outcome") not in {"completed", "model_failure"}:
        raise InfraError("result.json 必须声明 outcome: completed/model_failure/infra_error")
    if not isinstance(result.get("text", ""), str) or not isinstance(result.get("artifacts", []), list):
        raise InfraError("执行器结果不符合 text/artifacts 协议")
    collected = artifacts(output_dir, result.get("artifacts", []))
    return {"text": result.get("text", ""), "outcome": result["outcome"], "failure_reason": result.get("failure_reason"),
            "artifacts": collected, "artifact_dir": str(output_dir), "metadata": result.get("metadata", {})}


def timeout_checkpoint(store: Store, output_dir: Path):
    """Partial work an adapter left behind before it was killed on timeout.

    Contract: the adapter may keep `checkpoint.json` up to date in its output
    dir with the same `text`/`artifacts` shape as result.json. On timeout we
    read it under the same artifact validation as a normal result; anything
    malformed is dropped (recorded in `metadata.checkpoint_error`) rather than
    failing the item, because the timeout itself is already the outcome. The
    outcome stays `model_failure/task_timeout`; only `failure_policy: grade`
    graders ever see the partial text and artifacts.
    """
    empty = {"text": "", "artifacts": [], "metadata": {}}
    path = output_dir / "checkpoint.json"
    if not path.is_file() or path.is_symlink():
        return empty
    try:
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("checkpoint.json 超过 8MB")
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or not isinstance(data.get("text", ""), str)
                or not isinstance(data.get("artifacts", []), list)
                or not isinstance(data.get("metadata", {}), dict)):
            raise ValueError("checkpoint.json 不符合 text/artifacts/metadata 协议")
        collected = artifacts(output_dir, data.get("artifacts", []))
        result = {"text": data.get("text", ""), "artifacts": collected,
                  "metadata": {**data.get("metadata", {}), "partial": True}}
        encode(result)
        return result
    except (ValueError, TypeError, RecursionError, OSError, InfraError) as exc:
        return {**empty, "metadata": {"checkpoint_error": store.redact(str(exc))[:300]}}


def validate_score(result: dict, grader: Grader | None = None):
    score = result.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise InfraError("评分器必须返回有限数值 score")
    if grader and not grader.min_score <= score <= grader.max_score:
        raise InfraError("score 超出声明的 min_score/max_score")
    return {"score": score, "reason": str(result.get("reason", "")), "details": result.get("details", {})}


async def generate(store: Store, job: dict, task: dict, stop):
    config = job["config"]
    bench = Benchmark.model_validate(config["benchmark"])
    model = Model.model_validate(config["model"])
    messages = effective_messages(task, bench.system_prompt)
    if bench.adapter == "command":
        return await execute_command(store, job["id"], {**task, "messages": messages}, bench.command, model)
    response = saved_response(store, job["id"], task["id"])
    if response is None:
        response = await call_model(store, model, messages, job["id"], task["id"], stop)
    return {**response, "outcome": response.get("outcome", "completed"), "artifacts": []}


JUDGE_VISIBLE = ("text", "outcome", "truncated", "failure_reason", "refusal")


def judge_evidence(generated: dict):
    """What the Judge is allowed to see about a response.

    Model identity, response ids, token usage, latency and raw tool_calls stay
    in attempts for audit but never reach the Judge prompt: knowing *which*
    model produced the text invites preference bias, and usage numbers are
    signals unrelated to the rubric. The refusal *wording* is visible: under
    `failure_policy: grade` the rubric may care how the model declined.
    """
    return {key: generated.get(key) for key in JUDGE_VISIBLE if generated.get(key) is not None}


def extract_answer(text: str, grader: Grader):
    if not grader.extract:
        return text
    matches = list(re.finditer(grader.extract, text, re.S))
    if not matches:
        return None
    last = matches[-1]
    return last.group(1) if last.re.groups else last.group(0)


async def grade(store: Store, job: dict, task: dict, stop):
    grader = Grader.model_validate(job["config"]["grader"])
    generated = task["generation"]
    # A refused, timed-out or context-rejected response is a recorded model
    # outcome. Under the default `floor` policy it is scored at min_score for
    # every grader type, so a Judge never sees an empty answer by accident.
    # Under `grade` the benchmark has declared that its grader knows what a
    # refusal or a partial trajectory is worth, and gets the outcome intact.
    if generated.get("outcome") == "model_failure" and (grader.failure_policy == "floor" or grader.type == "exact_match"):
        return {"score": float(grader.min_score), "reason": "model_failure: " + str(generated.get("failure_reason") or "unspecified"),
                "details": {"graded_by": "outcome", "failure_reason": generated.get("failure_reason")}}
    if grader.type == "exact_match":
        raw = generated.get("text", "")
        predicted = extract_answer(raw, grader)
        expected = str(task["gold"]["answer"])
        if predicted is None:
            return {"score": float(grader.min_score), "reason": "exact_match: extract 未匹配到答案", "details": {"extracted": None}}
        if grader.strip:
            predicted, expected = predicted.strip(), expected.strip()
        if not grader.case_sensitive:
            predicted, expected = predicted.casefold(), expected.casefold()
        correct = predicted == expected
        details = {"extracted": predicted} if grader.extract else {}
        return {"score": float(grader.max_score if correct else grader.min_score), "reason": "exact_match", "details": details}
    model = Model.model_validate(job["config"]["model"]) if job["config"].get("model") else None
    if grader.type == "command":
        result = await execute_command(store, job["id"], task, grader.command, model, grading=True)
    elif grader.type == "llm_judge":
        if generated.get("artifacts") or task.get("references") or task.get("judge_references"):
            raise InfraError("内置文本 Judge 不会读取文件产物；请用能渲染/解析文件的 command grader", fatal=True)
        instructions = grader.instructions + f"\n返回 JSON 对象，包含 score（{grader.min_score} 到 {grader.max_score}）和 reason。"
        evidence = {"task": task["messages"], "reference": task["gold"], "response": judge_evidence(generated)}
        return await judge_text(store, job, task, grader, model,
            [{"role": "system", "content": instructions}, {"role": "user", "content": encode(evidence)}], stop)
    else:
        raise ValueError("该评分类型不能自动执行")
    return validate_score(result, grader)
