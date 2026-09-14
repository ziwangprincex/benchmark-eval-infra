"""Thin local/SSH facade shared by Streamlit pages; never executes on import."""
from __future__ import annotations

from pydantic import ValidationError

from benchmark_eval_infra.core.config import Remote
from benchmark_eval_infra.core.service import dispatch
from benchmark_eval_infra.core.store import Store
from benchmark_eval_infra.app.remote import ALLOWED, remote_call


class Workbench:
    def __init__(self, store: Store, target: str = "local"):
        self.store = store
        self.target = target

    def call(self, action: str, payload: dict | None = None):
        if action not in ALLOWED:
            raise ValueError("不支持的工作台操作")
        payload = payload or {}
        try:
            if self.target == "local":
                return dispatch(self.store, action, payload)
            remote = Remote.model_validate(self.store.get_config("remotes", self.target))
            return remote_call(remote, action, payload)
        except Exception as exc:
            message = safe_error(self.store, exc)
            if payload.get("key"):
                message = message.replace(payload["key"], "[REDACTED]")
            raise ValueError(message) from None

    def save_target(self, config: dict):
        remote = Remote.model_validate(config)
        if remote.id == "local":
            raise ValueError("local 为保留工作区名称")
        self.store.register("remotes", remote.model_dump())
        return remote.id


def safe_error(store: Store, exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        message = "; ".join(".".join(str(p) for p in item["loc"]) + ": " + item["msg"]
                            for item in exc.errors(include_input=False))
    else:
        message = str(exc)
    return store.redact(message)[:2000]
