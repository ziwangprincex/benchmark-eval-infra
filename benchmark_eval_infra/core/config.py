from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _is_internal_host(hostname: str | None) -> bool:
    """Loopback, link-local (incl. cloud metadata), or RFC1918 address.

    Only literal IPs are classified; a DNS name is not resolved here, because
    resolution at validation time says nothing about where the name points at
    request time. This raises the bar against casual credential redirection
    and metadata probing, not against a determined DNS-rebinding attacker.
    """
    if not hostname:
        return False
    name = hostname.strip("[]").lower()
    if name in {"localhost", "metadata.google.internal"} or name.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return (address.is_loopback or address.is_link_local or address.is_private
            or address.is_reserved or address.is_unspecified)


class Model(Schema):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    provider: Literal["openai", "anthropic", "mock"] = "openai"
    model: str
    base_url: str = ""
    # A stored credential is referenced by *name*, so a new model config can
    # point an existing key at any host. Cloud metadata and internal addresses
    # are refused unless the operator says this gateway really is internal.
    allow_internal_gateway: bool = False
    api_key_env: str = Field(default="", pattern=r"^$|^[A-Za-z_][A-Za-z0-9_]*$")
    temperature: float | None = None
    max_tokens: int = Field(default=4096, ge=1, le=1000000)
    token_limit_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    timeout: float = Field(default=120, gt=0, le=7200)
    max_attempts: int = Field(default=3, ge=1, le=10)
    concurrency: int = Field(default=4, ge=1, le=256)
    rpm: int = Field(default=0, ge=0)
    quota_group: str = ""
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_provider(self):
        if self.provider != "mock":
            parsed = urlparse(self.base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("base_url 必须是 http(s) 网关根地址，OpenAI 通常包含 /v1")
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("base_url 不允许内嵌凭据、query 或 fragment")
            if not self.api_key_env:
                raise ValueError("请指定 api_key_env，密钥不写进模型配置")
        if self.provider == "anthropic" and self.token_limit_param != "max_tokens":
            raise ValueError("Anthropic 原生协议使用 max_tokens")
        if self.extra_body.get("n", 1) != 1:
            raise ValueError("多次独立采样请使用 RunRequest.repeats，不能通过 n 丢弃多余响应")
        reserved = {"model", "messages", "system", "max_tokens", "max_completion_tokens", "temperature", "stream"}
        if reserved.intersection(self.extra_body):
            raise ValueError("extra_body 不得覆盖 model/messages/system/max_tokens/temperature/stream")
        if re.search(r'"(?:api_key|authorization|api-key|x-api-key)"\s*:', json.dumps(self.extra_body), re.I):
            raise ValueError("extra_body 不允许包含凭据")
        return self

    def check_gateway_destination(self) -> None:
        """Refuse loopback/internal/metadata hosts unless explicitly opted in.

        Called only at the ``model.save`` entry point, not inside the pydantic
        validator: stored registry rows and frozen job snapshots are re-validated
        on every run/resume, and a legacy row pointing at a local gateway must
        not make the whole workspace unusable.
        """
        if self.provider == "mock" or self.allow_internal_gateway:
            return
        if _is_internal_host(urlparse(self.base_url).hostname):
            raise ValueError(
                "base_url 指向本机/内网/云元数据地址；已保存的凭据会被发送到该地址。"
                "确属内部网关时请显式设置 allow_internal_gateway: true")

    @property
    def pool(self) -> str:
        return self.quota_group or digest([self.base_url.rstrip("/"), self.api_key_env, self.provider])[:24]


class Command(Schema):
    argv: list[str] = Field(min_length=1)
    code_dir: str
    runtime: Literal["host", "docker"] = "host"
    image: str = ""
    timeout: float = Field(default=900, gt=0, le=86400)
    pass_env: list[str] = Field(default_factory=list)
    trusted: bool = False
    timeout_outcome: Literal["model_failure", "infra_error"] = "model_failure"
    # Docker-only resource cap, in Docker's own memory syntax (e.g. "4g", "512m").
    # A container that runs out of memory is an infrastructure problem, not a
    # model failure, so this also lets us tell the two apart when a run dies.
    memory: str = "4g"

    @model_validator(mode="after")
    def check_command(self):
        if not self.argv[0] or any("\x00" in part for part in self.argv):
            raise ValueError("argv 包含空程序名或 NUL")
        if self.runtime == "docker":
            if not self.image:
                raise ValueError("Docker runtime 需要 image，建议固定 digest")
            # `docker run` parses flags until the first non-option argument, so an
            # image like "--privileged" would be read as a flag and silently undo
            # every hardening option (--cap-drop, --user, memory/pids caps) set
            # above it. The call site also passes "--", but reject the shape here
            # too: a leading dash is never a valid image reference.
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]*", self.image):
                raise ValueError("image 只能包含字母、数字和 _.:/@-，且不能以 - 开头")
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x) for x in self.pass_env):
            raise ValueError("pass_env 必须是环境变量名")
        if self.runtime == "docker" and not re.fullmatch(r"[0-9]+[bkmgBKMG]?", self.memory):
            raise ValueError("memory 必须是 Docker 内存格式，例如 4g、512m、1073741824")
        return self


class Grader(Schema):
    type: Literal["exact_match", "llm_judge", "command", "external", "none"] = "none"
    model_id: str = ""
    instructions: str = ""
    command: Command | None = None
    strip: bool = True
    case_sensitive: bool = True
    # exact_match only: a regex applied to the model's reply before comparing.
    # The last match wins; group 1 is used when the pattern has a group. This
    # separates "can the model answer" from "did it reply with nothing else".
    extract: str = ""
    min_score: float = 0
    max_score: float = 1
    metric: str = "score"
    max_response_attempts: int = Field(default=2, ge=1, le=5)
    # What a `model_failure` response (refusal, timeout, context rejection)
    # is worth is the benchmark's call, not the platform's. `floor` scores it
    # at min_score without running the grader; `grade` hands it to the grader
    # like any other reply, for safety suites where a refusal can be correct
    # or agent tasks where partial output still earns credit.
    failure_policy: Literal["floor", "grade"] = "floor"

    @model_validator(mode="before")
    @classmethod
    def external_failure_default(cls, value):
        if isinstance(value, dict) and value.get("type") == "external" and "failure_policy" not in value:
            return {**value, "failure_policy": "grade"}
        return value

    @model_validator(mode="after")
    def check_grader(self):
        if self.max_score <= self.min_score:
            raise ValueError("max_score 必须大于 min_score")
        if self.type == "llm_judge" and (not self.model_id or not self.instructions):
            raise ValueError("LLM Judge 需要 model_id 和明确的 instructions/rubric")
        if self.type == "command" and not self.command:
            raise ValueError("command grader 需要 command 配置")
        if self.failure_policy == "grade" and self.type in {"exact_match", "none"}:
            raise ValueError("failure_policy=grade 只用于 llm_judge、command 或 external；exact_match 的模型失败按最低分计算")
        if self.extract:
            if self.type != "exact_match":
                raise ValueError("extract 只用于 exact_match")
            try:
                if re.compile(self.extract).groups > 1:
                    raise ValueError("extract 最多一个捕获组")
            except re.error as exc:
                raise ValueError(f"extract 不是合法正则: {exc}") from exc
        return self


class Benchmark(Schema):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    name: str = ""
    version: str = "1"
    description: str = ""
    source: str = ""
    source_revision: str = ""
    kind: Literal["llm", "agent"] = "llm"
    adapter: Literal["chat", "command"] = "chat"
    data_path: str
    id_field: str = "id"
    prompt_field: str = "prompt"
    messages_field: str = "messages"
    reference_files_field: str = "reference_files"
    reference_root: str = ""
    input_fields: list[str] = Field(default_factory=list)
    judge_files_field: str = "judge_files"
    judge_root: str = ""
    answer_field: str = "answer"
    judge_fields: list[str] = Field(default_factory=list)
    system_prompt: str = ""
    command: Command | None = None
    grader: Grader = Field(default_factory=Grader)

    @model_validator(mode="after")
    def check_adapter(self):
        protected = {self.answer_field, self.judge_files_field, *self.judge_fields}
        if protected.intersection(self.input_fields):
            raise ValueError("input_fields 不得包含评分侧字段")
        if self.adapter == "command" and not self.command:
            raise ValueError("command adapter 需要 command 配置")
        if self.kind == "agent" and self.adapter != "command":
            raise ValueError("Agent 必须接入现有执行器；chat adapter 不会自动执行工具")
        return self


class RunRequest(Schema):
    benchmarks: list[str] = Field(min_length=1)
    models: list[str] = Field(min_length=1)
    concurrency: int = Field(default=4, ge=1, le=128)
    repeats: int = Field(default=1, ge=1, le=100)
    limit: int | None = Field(default=None, ge=1)
    # With a seed, `limit` draws a deterministic random sample instead of the
    # first N rows, so a pilot is not biased by dataset ordering.
    sample_seed: int | None = Field(default=None, ge=0)
    auto_score: bool = True

    @model_validator(mode="after")
    def check_sampling(self):
        if self.sample_seed is not None and not self.limit:
            raise ValueError("sample_seed 只在设置 limit 时有意义")
        return self


class Remote(Schema):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
    host: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.@-]{0,199}$")
    python: str
    workspace: str

    @field_validator("python", "workspace")
    @classmethod
    def absolute_path(cls, value: str):
        if not value.startswith("/") or any(c in value for c in "\n\r\x00"):
            raise ValueError("远程 python/workspace 必须是绝对路径")
        return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
