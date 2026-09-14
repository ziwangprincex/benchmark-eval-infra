"""Real loopback HTTP tests, not real provider endpoints or credentials."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from benchmark_eval_infra.core.config import RunRequest
from benchmark_eval_infra.core.engine import run_worker
from benchmark_eval_infra.core.service import create_grading, create_runs, summary


@pytest.fixture
def gateway():
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "headers": dict(self.headers), "body": payload})
            content = payload["messages"][-1]["content"]
            _, a, b = content.split()
            answer = str(int(a) + int(b))
            if self.path == "/v1/messages":
                response = {"id": "msg-loopback", "model": "local-anthropic-fixture", "content": [{"type": "text", "text": answer}], "stop_reason": "end_turn", "usage": {"input_tokens": 4, "output_tokens": 1}}
            else:
                response = {"id": "chat-loopback", "model": "local-openai-fixture", "choices": [{"message": {"content": answer}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_live_protocol_to_independent_grading(demo, no_launch, gateway, provider):
    port, requests = gateway
    demo.set_key("LOCAL_TEST_KEY", "loopback-only-secret")
    from benchmark_eval_infra.core.config import Model
    m = Model(id=provider, provider=provider, model="local-fixture", base_url=f"http://127.0.0.1:{port}/v1", api_key_env="LOCAL_TEST_KEY", concurrency=2,
              allow_internal_gateway=True)
    demo.register("models", m.model_dump())
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=[provider], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    assert demo.job(id)["status"] == "generated"
    assert len(requests) == 3
    assert all(r["path"] == ("/v1/messages" if provider == "anthropic" else "/v1/chat/completions") for r in requests)
    assert summary(demo, demo.job(id))["usage"]["input_tokens"] == 12
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    assert summary(demo, demo.job(grading["id"]))["mean_score"] == 1


async def test_two_protocols_pause_reopen_compare_and_export(demo, no_launch, gateway, monkeypatch):
    from collections import Counter
    import hashlib
    from zipfile import ZipFile
    from benchmark_eval_infra.core.config import Model
    from benchmark_eval_infra.core.engine import request_pause
    from benchmark_eval_infra.core.service import compare_gradings, export_run
    from benchmark_eval_infra.core.store import Store

    port, requests = gateway
    for provider, key in (("openai", "ok"), ("anthropic", "0")):
        name = provider.upper() + "_LOCAL_KEY"
        demo.set_key(name, key)
        demo.register("models", Model(id=provider, provider=provider, model=provider,
            base_url=f"http://127.0.0.1:{port}/v1", api_key_env=name, concurrency=1,
            allow_internal_gateway=True).model_dump())
    ids = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["openai", "anthropic"],
                                     repeats=3, concurrency=1, auto_score=False))["ids"]
    first = ids[0]
    finish = demo.finish_item
    paused = []

    def finish_and_pause(job_id, item_id, result):
        finish(job_id, item_id, result)
        if job_id == first and not paused:
            paused.append(item_id)
            request_pause(demo, first)

    with monkeypatch.context() as patcher:
        patcher.setattr(demo, "finish_item", finish_and_pause)
        await run_worker(demo, first)
    assert demo.status(first) == "paused"
    assert demo.job(first)["counts"] == {"done": 1, "pending": 8}
    assert len(requests) == 1
    first_result = demo.item(first, paused[0])["result"]
    demo.close()
    reopened = Store(demo.root)
    try:
        for id in ids:
            await run_worker(reopened, id)
            assert reopened.status(id) == "generated"
        assert reopened.item(first, paused[0])["result"] == first_result
        assert len(requests) == 18  # 3 questions × 3 repeats × 2 models; no extra call on resume
        assert Counter(r["body"]["model"] for r in requests) == {"openai": 9, "anthropic": 9}
        gradings = []
        for id in ids:
            grading = create_grading(reopened, id)
            await run_worker(reopened, grading["id"])
            stats = summary(reopened, reopened.job(grading["id"]))
            assert stats["mean_score"] == 1 and stats["scored_tasks"] == 3 and stats["scored"] == 9
            assert not stats["provisional"]
            gradings.append(grading["id"])
            with ZipFile(export_run(reopened, id)) as bundle:
                for name in bundle.namelist():
                    if name.endswith(".json"):
                        json.loads(bundle.read(name))
                    elif name.endswith(".jsonl"):
                        rows = [json.loads(line) for line in bundle.read(name).decode().splitlines()]
                        assert len(rows) == 9
                for line in bundle.read("SHA256SUMS").decode().splitlines():
                    checksum, name = line.split("  ", 1)
                    assert hashlib.sha256(bundle.read(name)).hexdigest() == checksum
        comparison = compare_gradings(reopened, *gradings)
        assert comparison["paired_tasks"] == comparison["expected_total"] == 3
        assert comparison["mean_difference"] == 0 and comparison["better"] is None
        assert len(requests) == 18  # Grading, comparison and export never call the candidate again.
    finally:
        reopened.close()
