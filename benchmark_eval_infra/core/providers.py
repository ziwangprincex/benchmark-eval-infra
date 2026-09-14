from __future__ import annotations

import asyncio
import random
import re
import time
import uuid
from contextlib import asynccontextmanager

import httpx

from .config import Model
from .store import Store


class InfraError(RuntimeError):
    def __init__(self, message: str, fatal: bool = False, retryable: bool = True):
        super().__init__(message)
        self.fatal = fatal
        self.retryable = retryable


class Paused(RuntimeError):
    pass


class Quota:
    """A SQLite lease coordinates HTTP concurrency across detached local workers."""

    def __init__(self, store: Store, model: Model):
        self.store, self.model = store, model

    @asynccontextmanager
    async def slot(self, stop=None):
        token = uuid.uuid4().hex
        while True:
            if stop and stop():
                raise Paused("任务已暂停")
            now = time.time()
            with self.store.db() as db:
                count = db.execute("SELECT count(*) FROM leases WHERE pool=? AND expires>=?", (self.model.pool, now)).fetchone()[0]
                recent = db.execute("SELECT count(*) FROM requests WHERE pool=? AND created>=?", (self.model.pool, now - 60)).fetchone()[0]
                allowed = count < self.model.concurrency and (not self.model.rpm or recent < self.model.rpm)
                if allowed:
                    # Waiting consumers do read-only probes. Claimers recheck
                    # under the write lock so separate workers cannot overbook.
                    db.execute("BEGIN IMMEDIATE")
                    count = db.execute("SELECT count(*) FROM leases WHERE pool=? AND expires>=?", (self.model.pool, now)).fetchone()[0]
                    recent = db.execute("SELECT count(*) FROM requests WHERE pool=? AND created>=?", (self.model.pool, now - 60)).fetchone()[0]
                    allowed = count < self.model.concurrency and (not self.model.rpm or recent < self.model.rpm)
                    if allowed:
                        # Sweep every pool, not just this one. Pools are keyed by
                        # quota_group or a digest of base_url/api_key_env/provider,
                        # so renaming a group or deleting a model strands its rows
                        # forever: nothing would ever be granted under that key
                        # again to trigger a pool-scoped cleanup.
                        db.execute("DELETE FROM leases WHERE expires<?", (now,))
                        db.execute("DELETE FROM requests WHERE created<?", (now - 60,))
                        db.execute("INSERT INTO leases VALUES(?,?,?)", (token, self.model.pool, now + self.model.timeout + 30))
                        db.execute("INSERT INTO requests VALUES(?,?)", (self.model.pool, now))
            if allowed:
                break
            await asyncio.sleep(0.15 + random.uniform(0, 0.1))
        try:
            yield
        finally:
            with self.store.db() as db:
                db.execute("DELETE FROM leases WHERE id=?", (token,))


def classify_http_error(response: httpx.Response) -> tuple[str, str]:
    """Only explicit sample-specific errors become model outcomes."""
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if not isinstance(error, dict):
        error = {}
    code = str(error.get("code") or error.get("type") or "").lower()
    message = str(error.get("message") or "").lower()
    status = response.status_code
    if status in {401, 402, 403, 404} or 300 <= status < 400:
        return "fatal", code or f"http_{status}"
    if code in {"insufficient_quota", "billing_hard_limit_reached", "invalid_api_key", "model_not_found", "authentication_error", "permission_error"}:
        return "fatal", code
    if status in {408, 409, 425, 429} or status >= 500:
        return "retry", code or f"http_{status}"
    if status in {400, 413, 422}:
        if code in {"context_length_exceeded", "prompt_too_long", "input_too_long", "request_too_large"} or message.startswith(("prompt is too long", "input is too long", "this model's maximum context length")):
            return "model_failure", "context_length_exceeded"
        if code in {"content_policy_violation", "content_filter", "content_filter_error", "safety_violation"} or message.startswith(("your request was rejected as a result of our safety system", "the response was filtered due to the prompt triggering")):
            return "model_failure", "content_rejected"
        if code in {"unsupported_parameter", "unsupported_value", "missing_required_parameter", "invalid_model"} or message.startswith(("unsupported parameter", "unrecognized request argument", "missing required parameter", "unknown model", "model not found")):
            return "fatal", code or "invalid_configuration"
        # Unknown 400/422 may be bad data or a misconfigured gateway. Keep the
        # item unresolved, continue other items, and never fabricate a zero score.
        return "item_error", code or f"http_{status}"
    return "fatal", code or f"http_{status}"


def request_parts(model: Model, messages: list[dict], key: str):
    body = {"model": model.model, model.token_limit_param: model.max_tokens, **model.extra_body}
    if model.temperature is not None:
        body["temperature"] = model.temperature
    root = model.base_url.rstrip("/")
    if model.provider == "openai":
        body["messages"] = messages
        return root + "/chat/completions", {"Authorization": f"Bearer {key}"}, body
    system = []
    conversation = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role == "system":
            if not isinstance(content, str):
                raise ValueError("Anthropic 的 system 内容在 chat adapter 中必须是字符串")
            system.append(content)
        elif role in {"user", "assistant"}:
            if isinstance(content, list):
                blocks = []
                for block in content:
                    if block.get("type") == "image_url":
                        url = block["image_url"]["url"]
                        if url.startswith("data:"):
                            meta, data = url.split(",", 1)
                            if not meta.endswith(";base64"):
                                raise ValueError("图片 data URI 必须使用 base64")
                            blocks.append({"type": "image", "source": {"type": "base64", "media_type": meta[5:-7], "data": data}})
                        else:
                            blocks.append({"type": "image", "source": {"type": "url", "url": url}})
                    else:
                        blocks.append(block)
                content = blocks
            conversation.append({"role": role, "content": content})
        else:
            raise ValueError(f"Anthropic chat adapter 不支持角色 {role}；多轮工具轨迹请使用 command adapter")
    body["messages"] = conversation
    if system:
        body["system"] = "\n\n".join(system)
    endpoint = root + ("/messages" if root.endswith("/v1") else "/v1/messages")
    return endpoint, {"x-api-key": key, "anthropic-version": "2023-06-01"}, body


def parse_response(provider: str, data: dict):
    usage = data.get("usage") or {}
    if provider == "openai":
        choice = data["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        if isinstance(text, list):
            text = "".join(b.get("text", "") for b in text if b.get("type") == "text")
        finish = choice.get("finish_reason")
        refusal = message.get("refusal")
        result = {"text": text, "finish_reason": finish, "truncated": finish == "length",
                  "tool_calls": message.get("tool_calls", []), "response_id": data.get("id"),
                  "response_model": data.get("model"), "system_fingerprint": data.get("system_fingerprint"), "refusal": refusal,
                  "input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0), "usage": usage}
        # A structured refusal with no answer text is the same event as an HTTP
        # content_filter rejection; both are a model outcome, graded as failure.
        if refusal and not text.strip() and not result["tool_calls"]:
            result.update(outcome="model_failure", failure_reason="refusal")
        elif finish == "content_filter":
            # Azure/OpenAI-compatible gateways return 200 with an empty or
            # truncated message when the *output* trips the filter.
            result.update(outcome="model_failure", failure_reason="content_filtered")
        return result
    blocks = data["content"]
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    finish = data.get("stop_reason")
    result = {"text": text, "finish_reason": finish, "truncated": finish == "max_tokens",
              "tool_calls": [b for b in blocks if b.get("type") == "tool_use"], "response_id": data.get("id"),
              "response_model": data.get("model"),
              "input_tokens": sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
              "output_tokens": usage.get("output_tokens", 0), "usage": usage}
    if finish == "refusal":
        # Anthropic's streaming classifier stopped the reply; whatever text was
        # emitted before the stop is kept for audit, but this is a refusal.
        result.update(outcome="model_failure", failure_reason="refusal")
    return result


async def call_model(store: Store, model: Model, messages: list[dict], job_id: str, item_id: str, stop=None, transport=None):
    if model.provider == "mock":
        text = str(messages[-1]["content"])
        match = re.fullmatch(r"ADD\s+(-?\d+)\s+(-?\d+)", text.strip())
        result = {"text": str(int(match[1]) + int(match[2])) if match else text, "finish_reason": "mock",
                  "truncated": False, "tool_calls": [], "input_tokens": 0, "output_tokens": 0, "usage": {}, "response_id": None}
        store.attempt(job_id, item_id, {"provider": "mock", "status": "ok", "latency": 0, "input_tokens": 0, "output_tokens": 0, "response": result})
        return result
    key = store.key(model.api_key_env)
    if not key:
        raise InfraError(f"缺少凭据变量 {model.api_key_env}", fatal=True)
    url, headers, body = request_parts(model, messages, key)
    quota = Quota(store, model)
    async with httpx.AsyncClient(timeout=model.timeout, follow_redirects=False, transport=transport) as client:
        for attempt in range(1, model.max_attempts + 1):
            retry_delay = min(2 ** (attempt - 1), 20) + random.uniform(0, 0.2)
            async with quota.slot(stop):
                start = time.monotonic()
                fatal = False
                try:
                    # asyncio.timeout bounds the whole request, not only each socket read.
                    async with asyncio.timeout(model.timeout):
                        response = await client.post(url, headers=headers, json=body)
                    if response.is_error or response.is_redirect:
                        status = response.status_code
                        disposition, reason = classify_http_error(response)
                        if disposition == "model_failure":
                            result = {"text": "", "outcome": "model_failure", "failure_reason": reason,
                                      "http_status": status, "finish_reason": "request_rejected", "truncated": False,
                                      "tool_calls": [], "response_id": response.headers.get("x-request-id"),
                                      "input_tokens": 0, "output_tokens": 0, "usage": {}}
                            store.attempt(job_id, item_id, {"provider": model.provider, "attempt": attempt,
                                "status": "ok", "outcome": "model_failure", "http_status": status,
                                "failure_reason": reason, "response": result, "latency": time.monotonic() - start})
                            return result
                        fatal = disposition == "fatal"
                        retryable = disposition == "retry"
                        message = f"网关 HTTP {status} ({reason})"
                        delay = response.headers.get("retry-after", "")
                        if delay.isdigit():
                            retry_delay = min(float(delay), 120)
                        raise InfraError(message, fatal=fatal, retryable=retryable)
                    result = parse_response(model.provider, response.json())
                    store.attempt(job_id, item_id, {"provider": model.provider, "attempt": attempt, "status": "ok",
                        "latency": time.monotonic() - start, "response_id": result["response_id"],
                        "finish_reason": result["finish_reason"], "input_tokens": result["input_tokens"],
                        "output_tokens": result["output_tokens"], "usage": result["usage"], "response": result})
                    # A truncated, empty, refused, or incorrect answer is a model outcome,
                    # not an invitation to sample repeatedly until a nicer answer appears.
                    return result
                except (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError, TypeError, InfraError) as exc:
                    fatal = isinstance(exc, InfraError) and exc.fatal
                    error = store.redact(str(exc))[:500]
                    store.attempt(job_id, item_id, {"provider": model.provider, "attempt": attempt,
                        "status": "infra_error", "error": error, "latency": time.monotonic() - start})
                    retryable = not isinstance(exc, InfraError) or exc.retryable
                    if fatal or not retryable or attempt == model.max_attempts:
                        raise InfraError(error, fatal=fatal, retryable=retryable) from exc
            for _ in range(max(1, int(retry_delay * 10))):
                if stop and stop():
                    raise Paused("退避期间暂停")
                await asyncio.sleep(0.1)
    raise InfraError("未获得响应")
