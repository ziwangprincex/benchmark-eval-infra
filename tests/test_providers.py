import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from benchmark_eval_infra.core.config import Model
from benchmark_eval_infra.core.providers import InfraError, Paused, Quota, call_model, parse_response, request_parts


def model(provider="openai", **kwargs):
    return Model(id="test", provider=provider, model="model-under-test", base_url="https://gateway.test/v1", api_key_env="TEST_KEY", **kwargs)


def test_openai_request_and_completion_parameter():
    m = model(token_limit_param="max_completion_tokens", max_tokens=1234)
    url, headers, body = request_parts(m, [{"role": "user", "content": "hi"}], "secret")
    assert url == "https://gateway.test/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    assert body["max_completion_tokens"] == 1234 and "max_tokens" not in body


def test_anthropic_system_images_and_native_thinking():
    m = model("anthropic", extra_body={"thinking": {"type": "enabled", "budget_tokens": 1024}})
    messages = [{"role": "system", "content": "one"}, {"role": "system", "content": "two"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}, {"type": "text", "text": "describe"}]}]
    url, headers, body = request_parts(m, messages, "secret")
    assert url == "https://gateway.test/v1/messages"
    assert headers == {"x-api-key": "secret", "anthropic-version": "2023-06-01"}
    assert body["system"] == "one\n\ntwo" and "temperature" not in body
    assert body["messages"][0]["content"][0] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YQ=="}}
    assert body["thinking"]["budget_tokens"] == 1024
    assert request_parts(m.model_copy(update={"base_url": "https://gateway.test"}), messages, "secret")[0] == url


def test_anthropic_response_preserves_usage_and_tool_calls():
    result = parse_response("anthropic", {"id": "msg-1", "stop_reason": "tool_use", "content": [
        {"type": "thinking", "thinking": "private processing"}, {"type": "text", "text": "hello"},
        {"type": "tool_use", "id": "tool-1", "name": "calc", "input": {"a": 1}}],
        "usage": {"input_tokens": 2, "output_tokens": 3, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 5}})
    assert result["text"] == "hello"
    assert result["input_tokens"] == 11 and result["output_tokens"] == 3
    assert result["tool_calls"][0]["name"] == "calc"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_truncated_empty_model_outcome_is_not_retried(store, provider):
    store.set_key("TEST_KEY", "secret-key-value")
    calls = []
    def handler(request):
        calls.append(request)
        payload = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": {"completion_tokens": 10}} if provider == "openai" else {
            "content": [], "stop_reason": "max_tokens", "usage": {"output_tokens": 10}}
        return httpx.Response(200, json=payload)
    response = await call_model(store, model(provider), [{"role": "user", "content": "q"}], "job", "item", transport=httpx.MockTransport(handler))
    assert response["truncated"] is True and response["text"] == ""
    assert len(calls) == 1
    assert "secret-key-value" not in json.dumps(store.history("job"))
    assert store.history("job")["attempts"][0]["details"]["response"]["truncated"] is True


async def test_retry_503_then_success_and_log_real_attempts(store):
    store.set_key("TEST_KEY", "secret-key-value")
    count = 0
    def handler(request):
        nonlocal count
        count += 1
        if count == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
    response = await call_model(store, model(max_attempts=2), [{"role": "user", "content": "q"}], "job", "item", transport=httpx.MockTransport(handler))
    assert response["text"] == "ok" and count == 2
    assert len(store.history("job")["attempts"]) == 2


async def test_auth_error_is_fatal_and_never_retried(store):
    store.set_key("TEST_KEY", "secret-key-value")
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(401, json={"error": "secret-key-value"})
    with pytest.raises(InfraError) as exc:
        await call_model(store, model(), [{"role": "user", "content": "q"}], "job", "item", transport=httpx.MockTransport(handler))
    assert exc.value.fatal and len(calls) == 1
    assert "secret-key-value" not in json.dumps(store.history("job"))


async def test_global_concurrency_across_models_and_connections(store):
    from benchmark_eval_infra.core.store import Store
    other_store = Store(store.root)
    current = maximum = 0
    m = model(concurrency=2, quota_group="shared")
    async def work(index):
        nonlocal current, maximum
        quota = Quota(store if index % 2 else other_store, m.model_copy(update={"id": str(index)}))
        async with quota.slot():
            current += 1
            maximum = max(maximum, current)
            await asyncio.sleep(.03)
            current -= 1
    await asyncio.gather(*(work(i) for i in range(8)))
    assert maximum == 2
    with store.db() as db:
        assert db.execute("SELECT count(*) FROM leases").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM requests").fetchone()[0] == 8


async def test_rpm_limit_and_pause(store):
    m = model(rpm=1)
    async with Quota(store, m).slot():
        pass
    stopped = False
    async def waiting():
        async with Quota(store, m).slot(lambda: stopped):
            pytest.fail("RPM must block the second request")
    task = asyncio.create_task(waiting())
    await asyncio.sleep(.05)
    stopped = True
    with pytest.raises(Paused):
        await task


@pytest.mark.parametrize("fields", [
    {"base_url": "https://user:secret@gateway.test"}, {"extra_body": {"messages": []}},
    {"extra_body": {"api_key": "secret"}}, {"extra_body": {"n": 3}},
    {"concurrency": 0}, {"temperature": float("nan")},
])
def test_reject_unsafe_or_ambiguous_configuration(fields):
    base = {"id": "m", "provider": "openai", "model": "m", "base_url": "https://gateway.test/v1", "api_key_env": "KEY"}
    with pytest.raises(ValidationError):
        Model(**{**base, **fields})
