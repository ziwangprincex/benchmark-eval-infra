from __future__ import annotations

import json
import shlex
import subprocess

from ..core.config import Remote
from ..core.store import encode


ALLOWED = {"overview", "model.save", "benchmark.save", "preflight", "run.create", "job.get", "job.pause",
           "job.resume", "job.recover", "grade.create", "external.import", "upload", "export", "artifact", "demo",
           "storage.usage", "storage.preview", "storage.clean"}


def remote_call(remote: Remote, action: str, payload: dict):
    if action not in ALLOWED:
        raise ValueError("不支持的远程操作")
    command = shlex.join([remote.python, "-m", "benchmark_eval_infra", "--workspace", remote.workspace, "rpc"])
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                             "--", remote.host, command], input=encode({"action": action, "payload": payload}),
                            text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError("SSH 操作失败。请检查 SSH alias/known_hosts、远程 Python 与 benchmark-eval-infra 安装。" + result.stderr[-600:])
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("远程 RPC 未返回合法 JSON；请确认远程安装版本及 shell 启动脚本不向 stdout 输出内容") from exc
    if not response.get("ok"):
        raise ValueError(response.get("error", "远程执行失败"))
    return response["result"]
