from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import yaml

from ..core.config import Remote
from ..core.service import dispatch
from ..core.store import Store, encode


def main():
    parser = argparse.ArgumentParser(prog="benchmark-eval-infra", description="本地/SSH Benchmark 评测工作台")
    parser.add_argument("--workspace", default=os.environ.get("EVALINFRA_WORKSPACE", ".evalinfra"))
    parser.add_argument("--target", default="local", help="已注册的 SSH target ID")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="启动 loopback Web UI；远程请通过 SSH 隧道访问")
    serve.add_argument("--port", type=int, default=8765)
    sub.add_parser("demo", help="注册不调用外部 API 的离线样例")
    for name in ("import", "model", "remote"):
        p = sub.add_parser(name, help="注册 YAML 配置")
        p.add_argument("file")
    pre = sub.add_parser("preflight")
    pre.add_argument("benchmark")
    pre.add_argument("model")
    run = sub.add_parser("run")
    run.add_argument("benchmarks", help="逗号分隔的 benchmark ID")
    run.add_argument("--models", required=True, help="逗号分隔的 model ID")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--limit", type=int)
    run.add_argument("--seed", type=int, help="与 --limit 搭配：从全量中按种子确定性随机抽样，而不是取前 N 条")
    run.add_argument("--no-score", action="store_true")
    run.add_argument("--wait", action="store_true")
    status = sub.add_parser("status")
    status.add_argument("id", nargs="?")
    for name in ("pause", "resume", "worker", "export"):
        p = sub.add_parser(name)
        p.add_argument("id")
    sub.add_parser("storage", help="查看工作区和各实验占用的空间，不删除文件")
    cleanup = sub.add_parser("clean", help="默认只预览；指定预览编号并确认后才删除附件副本")
    cleanup.add_argument("id", help="实验 ID")
    cleanup.add_argument("--plan", help="先前预览返回的 plan_id，15 分钟有效")
    cleanup.add_argument("--confirm", action="store_true", help="确认删除此预览列出的附件副本")
    recovery = sub.add_parser("recover", help="核验并清理已退出 Worker 的遗留执行，保留已完成结果")
    recovery.add_argument("id")
    recovery.add_argument("--confirm", action="store_true", help="确认终止本实验的已核验遗留进程/容器，不自动重跑")
    grade = sub.add_parser("score")
    grade.add_argument("id")
    grade.add_argument("--grader", help="新评分配置 YAML；不覆盖旧评分")
    compare = sub.add_parser("compare", help="两个同协议评分的逐题配对比较（分差区间、McNemar）")
    compare.add_argument("first", help="基准评分 ID")
    compare.add_argument("second", help="对比评分 ID")
    ext = sub.add_parser("external")
    ext.add_argument("id")
    ext.add_argument("file", help="含 source 与 metrics 或 records 的 JSON")
    sub.add_parser("rpc", help=argparse.SUPPRESS)
    args = parser.parse_args()
    store = Store(args.workspace)

    def call(action, payload=None):
        if args.target == "local":
            return dispatch(store, action, payload or {})
        from .remote import remote_call
        return remote_call(Remote.model_validate(store.get_config("remotes", args.target)), action, payload or {})

    try:
        if args.command == "serve":
            from .server import serve
            serve(str(store.root), port=args.port)
            return
        if args.command == "rpc":
            request = json.loads(sys.stdin.read(68 * 1024 * 1024))
            result = dispatch(store, request["action"], request.get("payload", {}))
            print(encode({"ok": True, "result": result}))
            return
        if args.command == "worker":
            from ..core.engine import run_worker
            asyncio.run(run_worker(store, args.id))
            return
        if args.command == "storage":
            result = call("storage.usage")
        elif args.command == "clean":
            if args.confirm and not args.plan:
                raise ValueError("请先执行 clean <实验ID> 查看清单，再使用 --plan <预览编号> --confirm")
            if args.plan and not args.confirm:
                raise ValueError("执行已预览的清理需要 --confirm；不加参数可重新预览")
            result = call("storage.clean", {"id": args.id, "plan_id": args.plan, "confirm": True}) if args.confirm else call("storage.preview", {"id": args.id})
        elif args.command == "demo":
            result = call("demo")
        elif args.command == "import":
            path = Path(args.file).resolve()
            if args.target != "local":
                raise ValueError("远程导入请使用 Web UI 并填写远程路径，或在远端执行 import")
            result = call("benchmark.save", {"yaml": path.read_text(), "base_dir": str(path.parent)})
        elif args.command == "model":
            result = call("model.save", {"config": yaml.safe_load(Path(args.file).read_text())})
        elif args.command == "remote":
            config = Remote.model_validate(yaml.safe_load(Path(args.file).read_text()))
            if config.id == "local":
                raise ValueError("local 为保留 target 名称")
            store.register("remotes", config.model_dump())
            result = {"id": config.id}
        elif args.command == "preflight":
            result = call("preflight", {"benchmark": args.benchmark, "model": args.model})
        elif args.command == "run":
            result = call("run.create", {"benchmarks": args.benchmarks.split(","), "models": args.models.split(","),
                         "concurrency": args.concurrency, "repeats": args.repeats, "limit": args.limit, "sample_seed": args.seed, "auto_score": not args.no_score})
            if args.wait:
                while True:
                    overview = call("overview")
                    relevant = [j for j in overview["jobs"] if j["id"] in result["ids"] or j["parent_id"] in result["ids"]]
                    if relevant and all(j["status"] not in {"created", "queued", "running", "pause_requested"} for j in relevant):
                        # Let generation workers finish launching their automatic grading job.
                        time.sleep(0.5)
                        again = call("overview")
                        if not any(j["status"] in {"created", "queued", "running"} for j in again["jobs"] if j["id"] in result["ids"] or j["parent_id"] in result["ids"]):
                            result["jobs"] = relevant
                            break
                    time.sleep(0.5)
        elif args.command == "status":
            result = call("job.get", {"id": args.id}) if args.id else call("overview")
        elif args.command in {"pause", "resume"}:
            result = call("job." + args.command, {"id": args.id})
        elif args.command == "recover":
            result = call("job.recover", {"id": args.id, "confirm": args.confirm})
        elif args.command == "score":
            result = call("grade.create", {"id": args.id, "grader": yaml.safe_load(Path(args.grader).read_text()) if args.grader else None})
        elif args.command == "compare":
            result = call("grade.compare", {"first": args.first, "second": args.second})
        elif args.command == "external":
            result = call("external.import", {**json.loads(Path(args.file).read_text()), "id": args.id})
        elif args.command == "export":
            if args.target == "local":
                from ..core.service import export_run
                result = {"path": str(export_run(store, args.id))}
            else:
                import base64
                result = call("export", {"id": args.id})
                if result.get("data"):
                    out = Path(f"{args.id}.zip")
                    if out.exists():
                        raise ValueError(f"不覆盖现有文件: {out}")
                    out.write_bytes(base64.b64decode(result.pop("data")))
                    result["path"] = str(out.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == "run" and args.wait and any(j["status"] in {"failed", "interrupted", "orphaned", "paused", "generated_with_errors", "completed_with_errors"} for j in result.get("jobs", [])):
            raise SystemExit(1)
    except Exception as exc:
        from pydantic import ValidationError
        message = "; ".join(e["msg"] for e in exc.errors(include_input=False)) if isinstance(exc, ValidationError) else str(exc)
        message = store.redact(message)
        if args.command == "rpc":
            print(encode({"ok": False, "error": message}))
        else:
            print("错误: " + message, file=sys.stderr)
            raise SystemExit(1)
