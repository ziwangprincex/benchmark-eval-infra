from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import yaml

from .config import Benchmark, Command, Model, digest, file_hash
from .store import Store


def runtime_manifest():
    import platform
    from importlib.metadata import version
    package_root = Path(__file__).resolve().parents[1]
    modules = sorted((package_root / "core").glob("*.py"))
    audit = [p for folder in (package_root, package_root / "app") for p in folder.glob("*.py")]
    return {"python": platform.python_version(),
            "dependencies": {p: version(p) for p in ("httpx", "pydantic", "pyyaml")},
            "core": {str(p.relative_to(package_root)): file_hash(p) for p in modules if p.name != "__init__.py"},
            "audit": {str(p.relative_to(package_root)): file_hash(p) for p in sorted(audit)}}


def resume_runtime(runtime: dict | None):
    if not runtime:
        return None
    # Earlier runs stored app/ and root entrypoints in "core". Filter them
    # when checking compatibility, without overwriting their historical hashes.
    hashes = {name: checksum for name, checksum in runtime.get("core", {}).items()
              if name.startswith("core/") and name != "core/__init__.py"}
    return {"python": runtime.get("python"), "dependencies": runtime.get("dependencies"), "core": hashes}


IGNORED = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".DS_Store", ".env", ".evalinfra"}


def resolve_profile(data: dict, base: Path) -> Benchmark:
    if not isinstance(data, dict):
        raise ValueError("Benchmark 配置必须是 YAML/JSON 对象")
    data = json.loads(json.dumps(data))
    for field in ("data_path", "reference_root", "judge_root"):
        if data.get(field):
            path = Path(data[field]).expanduser()
            data[field] = str((base / path).resolve())
    commands = [data.get("command"), (data.get("grader") or {}).get("command")]
    for command in commands:
        if command and command.get("code_dir"):
            command["code_dir"] = str((base / Path(command["code_dir"]).expanduser()).resolve())
    return Benchmark.model_validate(data)


def read_profile(path: str) -> Benchmark:
    source = Path(path).expanduser().resolve()
    return resolve_profile(yaml.safe_load(source.read_text()), source.parent)


def code_files(command: Command):
    root = Path(command.code_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"代码目录不存在: {root}")
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in IGNORED or part.startswith(".env.") for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"代码包不允许符号链接: {relative}")
        if path.is_file():
            files.append(path)
    if sum(p.stat().st_size for p in files) > 50 * 1024 * 1024:
        raise ValueError("Adapter 代码目录超过 50 MiB；请将数据与代码分离")
    return files


def command_manifest(command: Command | None):
    if not command:
        return {}
    return {str(p.relative_to(command.code_dir)): file_hash(p) for p in code_files(command)}


def reference_files(refs, root: Path):
    if not isinstance(refs, list) or any(not isinstance(x, str) for x in refs):
        raise ValueError("附件字段必须是相对路径字符串列表")
    files = []
    for ref in refs:
        relative = Path(ref)
        p = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not p.is_relative_to(root) or not p.is_file():
            raise ValueError(f"附件不存在或越过 root: {ref}")
        files.append({"name": str(relative), "source": str(p), "sha256": file_hash(p)})
    return files


def effective_messages(task: dict, system_prompt: str):
    prefix = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return prefix + task["messages"]


def read_tasks(bench: Benchmark, limit: int | None = None, repeats: int = 1, sample_seed: int | None = None):
    path = Path(bench.data_path)
    if not path.is_file() or path.suffix.lower() != ".jsonl":
        raise ValueError("内置适配器使用 JSONL 文件；其他格式请先由接入脚本转换")
    tasks = []
    seen_ids = {}
    reference_root = Path(bench.reference_root or path.parent).resolve()
    # A seeded sample must see the whole file to pick uniformly; a plain prefix
    # limit can stop early. Both are checked for duplicate ids on what they read.
    read_all = sample_seed is not None
    with path.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"数据第 {index + 1} 行不是合法 JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"数据第 {index + 1} 行必须是对象")
            prompt = record.get(bench.prompt_field, "")
            messages = record.get(bench.messages_field)
            if messages is None:
                if not isinstance(prompt, str) or not prompt:
                    raise ValueError(f"第 {index + 1} 行缺少 prompt 或 messages")
                messages = [{"role": "user", "content": prompt}]
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"第 {index + 1} 行 messages 必须是非空列表")
            if any(not isinstance(m, dict) or "role" not in m or "content" not in m for m in messages):
                raise ValueError(f"第 {index + 1} 行 messages 格式不正确")
            files = reference_files(record.get(bench.reference_files_field, []) or [], reference_root)
            judge_files = reference_files(record.get(bench.judge_files_field, []) or [], Path(bench.judge_root or path.parent).resolve())
            if files and bench.adapter == "chat":
                raise ValueError("chat adapter 不会猜测如何处理附件；请用 command adapter 明确文件读取方法")
            task_id = str(record.get(bench.id_field, index))
            if task_id in seen_ids:
                raise ValueError(f"第 {index + 1} 行的 {bench.id_field}={task_id!r} 与第 {seen_ids[task_id] + 1} 行重复；task_id 必须唯一，否则结果无法按题对齐")
            seen_ids[task_id] = index
            uid = digest([index, record])[:24]
            tasks.append({"id": uid, "task_id": task_id, "index": index,
                          "prompt": prompt, "messages": messages, "references": files, "judge_references": judge_files,
                          "context": {k: record.get(k) for k in bench.input_fields},
                          "gold": {"answer": record.get(bench.answer_field), **{k: record.get(k) for k in bench.judge_fields}}})
            if limit and not read_all and len(tasks) >= limit:
                break
    if not tasks:
        raise ValueError("数据集中没有任务")
    if limit and read_all and len(tasks) > limit:
        # random.Random(seed).sample is stable across runs for a given Python
        # major version; the chosen indices are also recorded on each task.
        chosen = sorted(random.Random(sample_seed).sample(range(len(tasks)), limit))
        tasks = [tasks[i] for i in chosen]
    return [{**t, "id": f"{t['id']}_r{r}", "repeat": r} for r in range(repeats) for t in tasks]


def manifest(bench: Benchmark, tasks: list[dict]):
    return {"dataset_sha256": file_hash(Path(bench.data_path)),
            "references": {ref["source"]: ref["sha256"] for t in tasks for ref in [*t["references"], *t["judge_references"]]},
            "code": command_manifest(bench.command)}


def verify_manifest(config: dict):
    bench = Benchmark.model_validate(config["benchmark"])
    expected = config["manifest"]
    if file_hash(Path(bench.data_path)) != expected["dataset_sha256"]:
        raise ValueError("数据文件已变化；请创建新实验，不能混用原缓存")
    for source, checksum in expected["references"].items():
        if file_hash(Path(source)) != checksum:
            raise ValueError(f"附件已变化: {source}")
    if command_manifest(bench.command) != expected["code"]:
        raise ValueError("执行器代码已变化；请创建新实验")


def check_command(command: Command):
    checks = []
    code_files(command)
    if not command.trusted:
        raise ValueError("执行外部代码前须审查，并显式设置 command.trusted: true")
    if command.runtime == "docker":
        if not shutil.which("docker"):
            raise ValueError("执行机器未安装 Docker")
        checks.append("Docker CLI 可用；镜像须预先准备，正式运行不会自动 pull")
    else:
        program = command.argv[0]
        if program != "{python}" and "{" not in program and not shutil.which(program):
            raise ValueError(f"执行程序不可用: {program}")
        checks.append("host 执行不是安全沙箱：仅运行已审查代码")
        # `trusted` is asserted by the same config that supplies the code, so
        # it is not an approval by the operator. Say plainly what host
        # execution grants, instead of only that it "isn't a sandbox".
        checks.append("警告：host 执行以当前用户身份运行，可读取工作区内的 credentials.json"
                      "（即全部已保存的模型密钥）。不要运行来源不明的 benchmark 包；"
                      "需要隔离时使用 runtime: docker")
    return checks


def preflight(store: Store, bench: Benchmark, model: Model, limit=None, sample_seed=None):
    checks = []
    tasks = read_tasks(bench, limit=limit, sample_seed=sample_seed)
    checks.append(f"已验证 {len(tasks)} 项任务及其参考附件")
    if limit and sample_seed is None:
        checks.append(f"limit={limit} 取数据文件前 {limit} 条，不是随机抽样；作为结论依据时请设置 sample_seed 做确定性抽样")
    elif limit:
        checks.append(f"limit={limit} 按 sample_seed={sample_seed} 从全量中确定性抽样")
    if bench.grader.type == "exact_match" and any(t["gold"].get("answer") is None for t in tasks):
        raise ValueError("exact_match 需要每条任务包含参考答案")
    if bench.grader.type == "exact_match" and not bench.grader.extract:
        checks.append("exact_match 未设置 extract：整段回答与参考答案比较，模型多说一句即判错；如需只比较最终答案请配置 extract 正则")
    if bench.command:
        checks.extend(check_command(bench.command))
    if bench.grader.command:
        checks.extend(check_command(bench.grader.command))
    judge = Model.model_validate(store.get_config("models", bench.grader.model_id)) if bench.grader.model_id else None
    for configured in [model, *([judge] if judge else [])]:
        if configured.provider != "mock" and not store.key(configured.api_key_env):
            raise ValueError(f"模型 {configured.id} 缺少凭据 {configured.api_key_env}")
    checks.append("凭据引用可用（不会返回密钥）")
    if judge and bench.grader.type == "llm_judge":
        if judge.provider != "mock" and (judge.provider, judge.base_url.rstrip("/"), judge.model) == (model.provider, model.base_url.rstrip("/"), model.model):
            checks.append(f"注意：Judge {judge.id} 与被测模型 {model.id} 是同一个模型，存在自我偏好（self-preference）风险；建议换用不同模型做 Judge")
        if judge.temperature is None or judge.temperature > 0:
            checks.append(f"Judge {judge.id} 的 temperature 为 {'默认值' if judge.temperature is None else judge.temperature}；重评分的可复现性依赖 temperature=0")
    if bench.adapter == "command":
        checks.append("原脚本内部 HTTP 并发/重试由原执行器管理；上层仅限制任务并发")
    checks.append("静态预检不调用付费 API；请用小样本 Pilot 验证实际网关、工具与评分能力")
    return {"ok": True, "task_count": len(tasks), "checks": checks}
