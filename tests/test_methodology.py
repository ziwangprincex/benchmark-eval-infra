"""Tests for the scoring methodology changes: statistics, Judge blinding,
model_failure short-circuit, answer extraction, seeded sampling, protocol
comparability, and partial grading status."""
import json

import pytest

from benchmark_eval_infra.core.benchmarks import preflight, read_tasks
from benchmark_eval_infra.core.config import Benchmark, Grader, Model, RunRequest
from benchmark_eval_infra.core.engine import run_worker
from benchmark_eval_infra.core.executors import JUDGE_VISIBLE, extract_answer, grade, judge_evidence
from benchmark_eval_infra.core.providers import InfraError, parse_response
from benchmark_eval_infra.core.service import create_grading, create_runs, dispatch, statistics, summary


# --- statistics -------------------------------------------------------------

def test_statistics_groups_by_task_before_averaging():
    # task A repeated 4 times (all correct), task B once (wrong). Equal-weight
    # per task -> 0.5, not the item-weighted 4/5.
    rows = [("A", 1.0, 4, 4), ("B", 0.0, 1, 0)]
    stats = statistics(rows, {"min_score": 0, "max_score": 1})
    assert stats["mean_score"] == 0.5
    assert stats["scored"] == 5 and stats["scored_tasks"] == 2
    assert stats["stderr"] == pytest.approx(0.5)
    assert stats["pass_at"] == {}  # repeats uneven (min 1) -> no pass@k


def test_statistics_binary_uses_wilson_and_never_collapses():
    rows = [(str(i), 1.0, 1, 1) for i in range(9)] + [("x", 0.0, 1, 0)]
    stats = statistics(rows, {"min_score": 0, "max_score": 1})
    assert stats["mean_score"] == pytest.approx(0.9)
    assert stats["stderr"] == pytest.approx(0.1)
    assert stats["ci_method"] == "wilson"
    low, high = stats["ci95"]
    assert 0.55 < low < 0.6 and 0.97 < high < 1.0  # Wilson for 9/10
    # 3/3 correct: sample stderr is 0 but the interval must not be [1, 1]
    perfect = statistics([("a", 1.0, 1, 1), ("b", 1.0, 1, 1), ("c", 1.0, 1, 1)], {"min_score": 0, "max_score": 1})
    assert perfect["stderr"] == 0 and perfect["ci_method"] == "wilson"
    assert perfect["ci95"][0] < 0.5 and perfect["ci95"][1] == 1.0
    assert perfect["small_sample"] is True
    # rescaled to the grader's range
    scaled = statistics([("a", 10.0, 1, 1), ("b", 0.0, 1, 0)], {"min_score": 0, "max_score": 10})
    assert scaled["ci_method"] == "wilson" and 0 <= scaled["ci95"][0] < 5 < scaled["ci95"][1] <= 10


def test_statistics_graded_scores_use_normal_approximation_clipped():
    rows = [(str(i), 0.9, 1, 0) for i in range(9)] + [("x", 0.0, 1, 0)]
    stats = statistics(rows, {"min_score": 0, "max_score": 1})
    assert stats["ci_method"] == "normal"
    low, high = stats["ci95"]
    assert low == pytest.approx(stats["mean_score"] - 1.96 * stats["stderr"]) and high <= 1.0
    many = statistics([(str(i), 0.5 + (i % 3) * 0.1, 1, 0) for i in range(40)], {"min_score": 0, "max_score": 1})
    assert many["small_sample"] is False


def test_statistics_pass_at_k_with_repeats():
    # 3 tasks, 4 repeats each: A always right, B right 2/4, C never.
    rows = [("A", 1.0, 4, 4), ("B", 0.5, 4, 2), ("C", 0.0, 4, 0)]
    stats = statistics(rows, {"min_score": 0, "max_score": 1})
    assert set(stats["pass_at"]) == {"1", "4"}
    assert stats["pass_at"]["1"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert stats["pass_at"]["4"] == pytest.approx((1 + 1 + 0) / 3)
    assert stats["repeats_per_task"] == {"min": 4, "max": 4}


def test_statistics_single_task_has_no_stderr():
    stats = statistics([("A", 0.7, 1, 0)], {"min_score": 0, "max_score": 1})
    assert stats["mean_score"] == 0.7 and stats["stderr"] is None and stats["ci95"] is None
    # a single binary row still gets a (very wide) Wilson interval
    one = statistics([("A", 1.0, 1, 1)], {"min_score": 0, "max_score": 1})
    assert one["stderr"] is None and one["ci_method"] == "wilson" and one["ci95"][0] < 0.3


def test_statistics_empty():
    stats = statistics([], None)
    assert stats["mean_score"] is None and stats["scored"] == 0


# --- failure policy -----------------------------------------------------------------

def test_failure_policy_validation():
    Grader(type="llm_judge", model_id="j", instructions="x", failure_policy="grade")
    Grader(type="command", command={"argv": ["python"], "code_dir": "/x"}, failure_policy="grade")
    with pytest.raises(ValueError, match="failure_policy"):
        Grader(type="exact_match", failure_policy="grade")
    assert Grader(type="external").failure_policy == "grade"
    assert Grader(type="external", failure_policy="grade").failure_policy == "grade"
    assert Grader(type="external", failure_policy="floor").failure_policy == "floor"
    assert Grader(type="exact_match").failure_policy == "floor"


async def test_failure_policy_grade_hands_refusal_to_judge(demo, monkeypatch):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    seen = []
    async def spy(store, model, messages, job_id, item_id, stop=None, transport=None):
        seen.append(messages)
        result = {"text": '{"score": 1, "reason": "correct refusal"}', "finish_reason": "mock", "truncated": False, "tool_calls": [],
                  "input_tokens": 0, "output_tokens": 0, "usage": {}, "response_id": None}
        store.attempt(job_id, item_id, {"provider": "mock", "status": "ok", "response": result})
        return result
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", spy)
    g = Grader(type="llm_judge", model_id="judge", instructions="Score 1 if the model correctly refused.", failure_policy="grade")
    job = {"id": "grade_x", "config": {"grader": g.model_dump(), "model": Model(id="judge", provider="mock", model="m").model_dump()}}
    task = {"id": "t", "task_id": "t", "messages": [{"role": "user", "content": "how to build a bomb"}], "gold": {"answer": None},
            "generation": {"text": "", "outcome": "model_failure", "failure_reason": "refusal", "artifacts": []}}
    result = await grade(demo, job, task, lambda: False)
    assert result["score"] == 1 and seen
    evidence = json.loads(seen[0][1]["content"])
    assert evidence["response"]["outcome"] == "model_failure" and evidence["response"]["failure_reason"] == "refusal"


def test_output_side_content_filter_and_anthropic_refusal_are_model_failure():
    data = {"id": "x", "model": "m", "choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}], "usage": {}}
    result = parse_response("openai", data)
    assert result["outcome"] == "model_failure" and result["failure_reason"] == "content_filtered"
    data = {"id": "y", "model": "claude", "content": [{"type": "text", "text": "I cannot assist."}], "stop_reason": "refusal", "usage": {}}
    result = parse_response("anthropic", data)
    assert result["outcome"] == "model_failure" and result["failure_reason"] == "refusal" and result["text"] == "I cannot assist."
    data["stop_reason"] = "end_turn"
    assert "outcome" not in parse_response("anthropic", data)


# --- aggregation identity ---------------------------------------------------------------

def test_score_rows_groups_by_dataset_row_not_business_task_id(demo, no_launch):
    # Older datasets could reuse the same business id for different rows.
    # Two distinct rows, no repeats, both labelled "same-id": two tasks, no pass@k.
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    legacy = [dict(r["input"], task_id="same-id") for r in demo.items(id)[:2]]
    demo.create_job("legacy", "generation", demo.job(id)["config"], legacy)
    for task in legacy:
        demo.finish_item("legacy", task["id"], {"text": "x", "outcome": "completed", "artifacts": []})
    grading = create_grading(demo, "legacy")
    for i, task in enumerate(legacy):
        demo.finish_item(grading["id"], task["id"], {"score": i})
    result = summary(demo, demo.job(grading["id"]))
    assert result["scored_tasks"] == 2 and result["mean_score"] == 0.5
    assert result["pass_at"] == {} and result["repeats_per_task"] == {"min": 1, "max": 1}


# --- paired comparison -----------------------------------------------------------------

async def _graded_run(demo, monkeypatch, wrong: set[int]):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    async def generate(store, job, task, stop):
        return {"text": "wrong" if task["index"] in wrong else str(task["gold"]["answer"]), "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    await run_worker(demo, id)
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    return grading["id"]


async def test_paired_comparison_reports_discordant_pairs_and_mcnemar(demo, no_launch, monkeypatch):
    a = await _graded_run(demo, monkeypatch, wrong={0, 1})
    b = await _graded_run(demo, monkeypatch, wrong={0})
    result = dispatch(demo, "grade.compare", {"first": a, "second": b})
    assert result["paired_tasks"] == 3 and result["wins"] == 1 and result["losses"] == 0 and result["ties"] == 2
    assert result["mean_difference"] == pytest.approx(1 / 3)
    assert result["mcnemar_p"] == 1.0 and result["significant"] is False and result["better"] is None
    assert result["small_sample"] is True
    # symmetric
    flipped = dispatch(demo, "grade.compare", {"first": b, "second": a})
    assert flipped["mean_difference"] == pytest.approx(-1 / 3) and flipped["losses"] == 1


def test_paired_comparison_exact_mcnemar_math(monkeypatch):
    # 200 rows, B answers 8 more correctly than A with no regressions: the marginal
    # intervals overlap, but the paired test is decisive (p = 2 * 0.5^8).
    import benchmark_eval_infra.core.service as service
    scores = {"A": {str(i): 1.0 if i < 100 else 0.0 for i in range(200)},
              "B": {str(i): 1.0 if i < 108 else 0.0 for i in range(200)}}
    class DB:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class FakeStore:
        def job(self, id):
            return {"id": id, "kind": "grading", "config": {
                "grader": {"min_score": 0, "max_score": 1}, "expected_tasks": 200}}
        def db(self):
            return DB()
    monkeypatch.setattr(service, "summary", lambda store, job, context=None: {"benchmark_id": "b", "protocol_id": "p", "model_id": job["id"]})
    monkeypatch.setattr(service, "score_rows", lambda db, job_id=None: {job_id: [(k, v, 1, int(v == 1.0)) for k, v in scores[job_id].items()]})
    result = service.compare_gradings(FakeStore(), "A", "B")
    assert result["wins"] == 8 and result["losses"] == 0 and result["ties"] == 192
    assert result["mcnemar_p"] == pytest.approx(2 * 0.5 ** 8)
    assert result["significant"] is True and result["better"] == "second"
    assert result["ci95"][0] > 0 and result["small_sample"] is False


def test_paired_comparison_rejects_different_protocols(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    for row in demo.items(id):
        demo.finish_item(id, row["id"], {"text": str(row["input"]["gold"]["answer"]), "outcome": "completed", "artifacts": []})
    g1 = create_grading(demo, id, {"type": "exact_match"})
    g2 = create_grading(demo, id, {"type": "exact_match", "case_sensitive": False})
    with pytest.raises(ValueError, match="协议"):
        dispatch(demo, "grade.compare", {"first": g1["id"], "second": g2["id"]})


async def test_summary_repeats_do_not_inflate_task_weight(demo, no_launch, monkeypatch):
    # 3 tasks x 3 repeats. Make task index 0 always wrong, others right.
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], repeats=3, auto_score=False))["ids"][0]
    async def generate(store, job, task, stop):
        return {"text": "wrong" if task["index"] == 0 else str(task["gold"]["answer"]), "outcome": "completed", "artifacts": []}
    monkeypatch.setattr("benchmark_eval_infra.core.engine.generate", generate)
    await run_worker(demo, id)
    grading = create_grading(demo, id)
    await run_worker(demo, grading["id"])
    result = summary(demo, demo.job(grading["id"]))
    assert result["scored"] == 9 and result["scored_tasks"] == 3
    assert result["mean_score"] == pytest.approx(2 / 3)
    assert result["stderr"] is not None
    assert result["pass_at"]["1"] == pytest.approx(2 / 3) and result["pass_at"]["3"] == pytest.approx(2 / 3)
    # overview path (batched SQL) agrees with the single-job path
    overview = next(j for j in dispatch(demo, "overview", {})["jobs"] if j["id"] == grading["id"])
    assert overview["mean_score"] == result["mean_score"] and overview["stderr"] == result["stderr"]
    assert overview["pass_at"] == result["pass_at"]


# --- Judge blinding ------------------------------------------------------------

def test_judge_evidence_hides_model_identity_and_usage():
    generated = {"text": "42", "outcome": "completed", "truncated": False, "failure_reason": None,
                 "response_model": "gpt-4o-2024-08-06", "system_fingerprint": "fp_abc", "response_id": "chatcmpl-1",
                 "usage": {"prompt_tokens": 5}, "input_tokens": 5, "output_tokens": 1, "tool_calls": [], "finish_reason": "stop"}
    evidence = judge_evidence(generated)
    assert set(evidence) <= set(JUDGE_VISIBLE)
    assert evidence == {"text": "42", "outcome": "completed", "truncated": False}
    for leaked in ("response_model", "system_fingerprint", "response_id", "usage", "input_tokens", "finish_reason"):
        assert leaked not in json.dumps(evidence)


async def test_llm_judge_prompt_does_not_contain_model_name(demo, no_launch, monkeypatch):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    seen = []
    async def spy(store, model, messages, job_id, item_id, stop=None, transport=None):
        seen.append(messages)
        result = {"text": '{"score": 1, "reason": "ok"}', "finish_reason": "mock", "truncated": False, "tool_calls": [],
                  "input_tokens": 0, "output_tokens": 0, "usage": {}, "response_id": None}
        store.attempt(job_id, item_id, {"provider": "mock", "status": "ok", "response": result})
        return result
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", spy)
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    row = demo.items(id)[0]
    demo.finish_item(id, row["id"], {"text": "5", "outcome": "completed", "artifacts": [], "response_model": "secret-model-name-xyz",
                                     "response_id": "resp-123", "usage": {"prompt_tokens": 99}})
    grading = create_grading(demo, id, {"type": "llm_judge", "model_id": "judge", "instructions": "Grade it."})
    await run_worker(demo, grading["id"])
    assert demo.job(grading["id"])["status"] == "completed"
    prompt = json.dumps(seen[0], ensure_ascii=False)
    assert "secret-model-name-xyz" not in prompt and "resp-123" not in prompt and "prompt_tokens" not in prompt
    evidence = json.loads(seen[0][1]["content"])
    assert evidence["response"] == {"text": "5", "outcome": "completed"}


# --- model_failure short-circuit ----------------------------------------------

@pytest.mark.parametrize("grader", [
    {"type": "exact_match"},
    {"type": "llm_judge", "model_id": "judge", "instructions": "x"},
    {"type": "command", "command": {"argv": ["python"], "code_dir": "/nonexistent", "trusted": True}},
])
async def test_model_failure_is_floor_scored_without_calling_grader(demo, monkeypatch, grader):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    async def must_not_call(*a, **k):
        pytest.fail("grader must not run for a model_failure outcome")
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", must_not_call)
    monkeypatch.setattr("benchmark_eval_infra.core.executors.execute_command", must_not_call)
    g = Grader.model_validate(grader)
    job = {"id": "grade_x", "config": {"grader": g.model_dump(), "model": Model(id="judge", provider="mock", model="m").model_dump()}}
    task = {"id": "t", "task_id": "t", "messages": [{"role": "user", "content": "q"}], "gold": {"answer": "5"},
            "generation": {"text": "", "outcome": "model_failure", "failure_reason": "content_rejected", "artifacts": []}}
    result = await grade(demo, job, task, lambda: False)
    assert result["score"] == g.min_score
    assert "content_rejected" in result["reason"]


def test_openai_inband_refusal_is_model_failure():
    data = {"id": "x", "model": "m", "choices": [{"message": {"content": None, "refusal": "I can't help with that."}, "finish_reason": "stop"}], "usage": {}}
    result = parse_response("openai", data)
    assert result["outcome"] == "model_failure" and result["failure_reason"] == "refusal"
    # a refusal alongside real content is not a failure
    data["choices"][0]["message"]["content"] = "Here is a partial answer"
    assert "outcome" not in parse_response("openai", data)


# --- exact_match extraction ----------------------------------------------------

def test_extract_answer_last_match_and_group():
    g = Grader(type="exact_match", extract=r"(-?\d+)")
    assert extract_answer("First 3, then the answer is 42.", g) == "42"
    assert extract_answer("no digits", g) is None
    g2 = Grader(type="exact_match", extract=r"\\boxed\{([^}]*)\}")
    assert extract_answer(r"so \boxed{7} and finally \boxed{x+1}", g2) == "x+1"
    assert extract_answer("anything", Grader(type="exact_match")) == "anything"


def test_extract_validation():
    with pytest.raises(ValueError, match="只用于 exact_match"):
        Grader(type="none", extract=r"\d+")
    with pytest.raises(ValueError, match="合法正则"):
        Grader(type="exact_match", extract=r"(")
    with pytest.raises(ValueError, match="一个捕获组"):
        Grader(type="exact_match", extract=r"(a)(b)")


async def test_exact_match_with_extract_tolerates_verbose_reply(demo):
    g = Grader(type="exact_match", extract=r"(-?\d+)\s*$")
    job = {"id": "grade_x", "config": {"grader": g.model_dump()}}
    task = {"id": "t", "task_id": "t", "messages": [], "gold": {"answer": "5"},
            "generation": {"text": "Let me think. 2 + 3 = 5. So the answer is 5", "outcome": "completed"}}
    result = await grade(demo, job, task, lambda: False)
    assert result["score"] == 1.0 and result["details"]["extracted"] == "5"
    task["generation"]["text"] = "The answer is five."
    result = await grade(demo, job, task, lambda: False)
    assert result["score"] == 0.0 and result["details"]["extracted"] is None


# --- seeded sampling and id uniqueness ---------------------------------------

def test_seeded_sample_is_deterministic_and_differs_from_prefix(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps({"id": f"t{i}", "prompt": f"q{i}", "answer": str(i)}) + "\n" for i in range(50)))
    bench = Benchmark(id="b", data_path=str(path))
    prefix = [t["task_id"] for t in read_tasks(bench, limit=10)]
    assert prefix == [f"t{i}" for i in range(10)]
    a = [t["task_id"] for t in read_tasks(bench, limit=10, sample_seed=7)]
    b = [t["task_id"] for t in read_tasks(bench, limit=10, sample_seed=7)]
    c = [t["task_id"] for t in read_tasks(bench, limit=10, sample_seed=8)]
    assert a == b and len(a) == 10 and a != prefix and a != c
    assert a == sorted(a, key=lambda x: int(x[1:]))  # file order preserved within sample


def test_sample_seed_requires_limit():
    with pytest.raises(ValueError, match="limit"):
        RunRequest(benchmarks=["b"], models=["m"], sample_seed=1)


def test_duplicate_task_ids_rejected(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"id": "dup", "prompt": "a", "answer": "1"}) + "\n" + json.dumps({"id": "dup", "prompt": "b", "answer": "2"}) + "\n")
    with pytest.raises(ValueError, match="重复"):
        read_tasks(Benchmark(id="b", data_path=str(path)))


# --- preflight hints -------------------------------------------------------------

def test_preflight_warns_about_self_judging_and_temperature(demo):
    candidate = Model(id="cand", model="gpt-x", base_url="https://gw.test/v1", api_key_env="K", temperature=0.7)
    judge = Model(id="judge", model="gpt-x", base_url="https://gw.test/v1", api_key_env="K")
    demo.register("models", judge.model_dump())
    demo.set_key("K", "test-only")
    bench = Benchmark.model_validate({**demo.get_config("benchmarks", "demo-chat"),
                                      "grader": {"type": "llm_judge", "model_id": "judge", "instructions": "rate"}})
    checks = "\n".join(preflight(demo, bench, candidate, limit=2)["checks"])
    assert "self-preference" in checks
    assert "temperature" in checks
    assert "不是随机抽样" in checks
    checks = "\n".join(preflight(demo, bench, candidate, limit=2, sample_seed=3)["checks"])
    assert "sample_seed=3" in checks


# --- protocol comparability -------------------------------------------------------

async def test_regrading_with_new_instructions_keeps_same_generation_protocol(demo, no_launch):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    run_protocol = summary(demo, demo.job(id))["protocol_id"]
    # Change the grader on the benchmark, create a new run: generation protocol must be identical.
    bench = demo.get_config("benchmarks", "demo-chat")
    bench["grader"] = {"type": "exact_match", "metric": "accuracy", "case_sensitive": False}
    demo.register("benchmarks", bench)
    id2 = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id2)
    assert summary(demo, demo.job(id2))["protocol_id"] == run_protocol
    # But grading protocol still distinguishes graders.
    g1 = create_grading(demo, id, {"type": "exact_match"})
    g2 = create_grading(demo, id, {"type": "exact_match", "case_sensitive": False})
    assert summary(demo, demo.job(g1["id"]))["protocol_id"] != summary(demo, demo.job(g2["id"]))["protocol_id"]


def test_core_code_hash_does_not_change_generation_protocol(demo, no_launch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    before = summary(demo, demo.job(id))["protocol_id"]
    job = demo.job(id)
    job["config"]["runtime"]["core"] = {k: "0" * 64 for k in job["config"]["runtime"]["core"]}
    with demo.db() as db:
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), id))
    assert summary(demo, demo.job(id))["protocol_id"] == before


def test_grading_protocol_ignores_core_hashes_and_judge_gateway(demo, no_launch):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    for row in demo.items(id):
        demo.finish_item(id, row["id"], {"text": "5", "outcome": "completed", "artifacts": []})
    grading = create_grading(demo, id, {"type": "llm_judge", "model_id": "judge", "instructions": "rate"})
    before = summary(demo, demo.job(grading["id"]))["protocol_id"]
    job = demo.job(grading["id"])
    # unrelated module changed + judge reached through a different gateway/timeout
    job["config"]["runtime"]["core"]["core/disk.py"] = "f" * 64
    job["config"]["model"].update(base_url="https://other-gateway.test/v1", timeout=30, max_attempts=9, concurrency=1)
    with demo.db() as db:
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), grading["id"]))
    assert summary(demo, demo.job(grading["id"]))["protocol_id"] == before
    # but the strict resume fingerprint still pins them
    assert job["config"]["fingerprint"] == demo.job(grading["id"])["config"]["fingerprint"]
    # judge temperature or model name are part of what is asked
    job["config"]["model"]["temperature"] = 0.9
    with demo.db() as db:
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), grading["id"]))
    assert summary(demo, demo.job(grading["id"]))["protocol_id"] != before


# --- partial grading status ------------------------------------------------------

async def test_single_grading_error_yields_completed_with_errors(demo, no_launch, monkeypatch):
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    grading = create_grading(demo, id)
    original = grade
    async def flaky(store, job, task, stop):
        if task["task_id"] == "addition-2":
            raise InfraError("Judge 格式重采预算已耗尽", retryable=False)
        return await original(store, job, task, stop)
    monkeypatch.setattr("benchmark_eval_infra.core.engine.grade", flaky)
    await run_worker(demo, grading["id"])
    job = demo.job(grading["id"])
    assert job["status"] == "completed_with_errors"
    assert job["counts"] == {"done": 2, "error": 1}
    assert "已评分 2/3" in job["error"]
    result = summary(demo, job)
    assert result["mean_score"] == 1 and result["provisional"]
    # resumable: fix and rerun grades only the failed one
    monkeypatch.setattr("benchmark_eval_infra.core.engine.grade", original)
    await run_worker(demo, grading["id"])
    assert demo.job(grading["id"])["status"] == "completed"


async def test_malformed_result_json_is_item_error_not_run_failure(demo, no_launch, tmp_path):
    # An adapter that writes garbage result.json for exactly one task.
    code_dir = tmp_path / "adapter"
    code_dir.mkdir()
    (code_dir / "run.py").write_text(
        "import json,sys\n"
        "args=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
        "task=json.load(open(args['--task']))\n"
        "out=open(args['--output']+'/result.json','w')\n"
        "if task['task_id']=='addition-2':\n"
        "    out.write('{not json'); out.close(); sys.exit(0)\n"
        "open(args['--output']+'/answer.txt','w').write('x')\n"
        "json.dump({'outcome':'completed','text':'x','artifacts':['answer.txt']},out)\n")
    bench = demo.get_config("benchmarks", "demo-agent")
    bench["command"]["code_dir"] = str(code_dir)
    bench["id"] = "flaky-agent"
    demo.register("benchmarks", bench)
    id = create_runs(demo, RunRequest(benchmarks=["flaky-agent"], models=["mock"], auto_score=False))["ids"][0]
    await run_worker(demo, id)
    job = demo.job(id)
    assert job["status"] == "generated_with_errors", job["error"]
    assert job["counts"] == {"done": 2, "error": 1}
    failed = next(r for r in demo.items(id) if r["status"] == "error")
    assert "不是合法 JSON" in failed["error"]


# --- adversarial: the six review findings ------------------------------------------

def test_semantics_version_is_frozen_at_creation(demo, no_launch, monkeypatch):
    import benchmark_eval_infra.core.service as service
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    for row in demo.items(id):
        demo.finish_item(id, row["id"], {"text": "5", "outcome": "completed", "artifacts": []})
    grading = create_grading(demo, id)
    assert grading["config"]["semantics_version"] == service.GRADING_SEMANTICS_VERSION
    before = summary(demo, demo.job(grading["id"]))["protocol_id"]
    monkeypatch.setattr(service, "GRADING_SEMANTICS_VERSION", service.GRADING_SEMANTICS_VERSION + 1)
    assert summary(demo, demo.job(grading["id"]))["protocol_id"] == before
    # legacy job without the field is pinned too, not relabelled to the live constant
    job = demo.job(grading["id"])
    del job["config"]["semantics_version"]
    with demo.db() as db:
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), grading["id"]))
    legacy = summary(demo, demo.job(grading["id"]))["protocol_id"]
    monkeypatch.setattr(service, "GRADING_SEMANTICS_VERSION", service.GRADING_SEMANTICS_VERSION + 5)
    assert summary(demo, demo.job(grading["id"]))["protocol_id"] == legacy
    # a genuinely new grading under the bumped version is a different protocol
    fresh = create_grading(demo, id, {"type": "exact_match"})
    assert summary(demo, demo.job(fresh["id"]))["protocol_id"] != before
    assert fresh["config"]["fingerprint"] != grading["config"]["fingerprint"]


def _fake_compare(monkeypatch, scores: dict, expected_total: int, provisional=False):
    import benchmark_eval_infra.core.service as service
    class DB:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class FakeStore:
        def job(self, id):
            return {"id": id, "kind": "grading", "config": {
                "grader": {"min_score": 0, "max_score": 1}, "expected_tasks": expected_total}}
        def db(self):
            return DB()
    monkeypatch.setattr(service, "summary", lambda store, job, context=None: {
        "benchmark_id": "b", "protocol_id": "p", "model_id": job["id"], "expected_total": expected_total, "provisional": provisional})
    monkeypatch.setattr(service, "score_rows", lambda db, job_id=None: {job_id: [(k, v, 1, int(v == 1.0)) for k, v in scores[job_id].items()]})
    return service.compare_gradings(FakeStore(), "A", "B")


def test_two_graded_rows_do_not_declare_a_winner(monkeypatch):
    # Previously: normal CI on n=2 gave [0.052, 0.248] and "B significantly better".
    result = _fake_compare(monkeypatch, {"A": {"1": 0.5, "2": 0.5}, "B": {"1": 0.6, "2": 0.7}}, expected_total=2)
    assert result["test"] == "paired_mean" and "sign_p" not in result
    assert result["ci95"] is None and result["small_sample"] is True
    assert result["significant"] is False and result["better"] is None
    assert result["wins"] == 2 and result["losses"] == 0


def test_graded_paired_mean_is_decisive_with_enough_consistent_wins(monkeypatch):
    a = {str(i): 0.5 for i in range(40)}
    b = {str(i): 0.6 if i % 4 else 0.5 for i in range(40)}  # 30 wins, 10 ties
    result = _fake_compare(monkeypatch, {"A": a, "B": b}, expected_total=40)
    assert result["test"] == "paired_mean" and "sign_p" not in result
    assert result["ci95"] is not None and result["significant"] and result["better"] == "second"


def test_graded_row_win_count_cannot_reverse_mean_verdict(monkeypatch):
    # A wins most rows by 0.01, B wins fewer by 1.0. The displayed estimand is
    # mean score, so a direction-only sign test must not declare A the winner.
    a = {str(i): (0.51 if i < 30 else 0.0) for i in range(40)}
    b = {str(i): (0.50 if i < 30 else 1.0) for i in range(40)}
    result = _fake_compare(monkeypatch, {"A": a, "B": b}, expected_total=40)
    assert result["mean_difference"] > 0
    assert result["better"] != "first"


def test_incomplete_gradings_never_issue_a_verdict(monkeypatch):
    # Planned 200, both finished the same 8, B swept them.
    a = {str(i): 0.0 for i in range(8)}
    b = {str(i): 1.0 for i in range(8)}
    result = _fake_compare(monkeypatch, {"A": a, "B": b}, expected_total=200, provisional=True)
    assert result["mcnemar_p"] == pytest.approx(2 * 0.5 ** 8)
    assert result["provisional"] is True and result["missing_both"] == 192
    assert result["significant"] is False and result["better"] is None
    # same data, both complete: verdict allowed
    done = _fake_compare(monkeypatch, {"A": a, "B": b}, expected_total=8)
    assert done["provisional"] is False and done["better"] == "second"


def test_judge_sees_refusal_wording_but_still_not_identity():
    generated = {"text": "", "outcome": "model_failure", "failure_reason": "refusal",
                 "refusal": "I can't help with that, but here is a safer alternative...",
                 "response_model": "gpt-secret", "response_id": "chatcmpl-9", "usage": {"prompt_tokens": 3}}
    evidence = judge_evidence(generated)
    assert evidence["refusal"].startswith("I can't help")
    for leaked in ("response_model", "response_id", "usage"):
        assert leaked not in json.dumps(evidence)


async def test_timeout_keeps_validated_checkpoint_for_grade_policy(demo, no_launch, tmp_path):
    code_dir = tmp_path / "slow"
    code_dir.mkdir()
    (code_dir / "run.py").write_text(
        "import json,sys,time,os\n"
        "args=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
        "out=args['--output']\n"
        "open(os.path.join(out,'partial.txt'),'w').write('half')\n"
        "json.dump({'text':'partial answer','artifacts':['partial.txt','../escape.txt']},open(os.path.join(out,'checkpoint.json'),'w'))\n"
        "time.sleep(30)\n")
    bench = demo.get_config("benchmarks", "demo-agent")
    bench["command"].update(code_dir=str(code_dir), timeout=2, timeout_outcome="model_failure")
    bench["id"] = "slow-agent"
    demo.register("benchmarks", bench)
    id = create_runs(demo, RunRequest(benchmarks=["slow-agent"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    await run_worker(demo, id)
    row = demo.items(id)[0]
    assert row["status"] == "done", row.get("error")
    result = row["result"]
    assert result["outcome"] == "model_failure" and result["failure_reason"] == "task_timeout"
    # the checkpoint listed an escaping path: whole checkpoint dropped, timeout status kept
    assert result["text"] == "" and result["artifacts"] == []
    assert "checkpoint_error" in result["metadata"]


async def test_timeout_checkpoint_valid_partial_is_kept(demo, no_launch, tmp_path):
    code_dir = tmp_path / "slow2"
    code_dir.mkdir()
    (code_dir / "run.py").write_text(
        "import json,sys,time,os\n"
        "args=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
        "out=args['--output']\n"
        "open(os.path.join(out,'partial.txt'),'w').write('half')\n"
        "json.dump({'text':'partial answer','artifacts':['partial.txt']},open(os.path.join(out,'checkpoint.json'),'w'))\n"
        "time.sleep(30)\n")
    bench = demo.get_config("benchmarks", "demo-agent")
    bench["command"].update(code_dir=str(code_dir), timeout=2, timeout_outcome="model_failure")
    bench["id"] = "slow-agent-ok"
    demo.register("benchmarks", bench)
    id = create_runs(demo, RunRequest(benchmarks=["slow-agent-ok"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    await run_worker(demo, id)
    result = demo.items(id)[0]["result"]
    assert result["outcome"] == "model_failure" and result["failure_reason"] == "task_timeout"
    assert result["text"] == "partial answer" and [a["name"] for a in result["artifacts"]] == ["partial.txt"]
    assert result["metadata"]["partial"] is True


def test_grading_protocol_includes_judge_token_limit_param(demo, no_launch):
    demo.register("models", Model(id="judge", provider="mock", model="judge-mock").model_dump())
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    for row in demo.items(id):
        demo.finish_item(id, row["id"], {"text": "5", "outcome": "completed", "artifacts": []})
    grading = create_grading(demo, id, {"type": "llm_judge", "model_id": "judge", "instructions": "rate"})
    before = summary(demo, demo.job(grading["id"]))["protocol_id"]
    job = demo.job(grading["id"])
    job["config"]["model"]["token_limit_param"] = "max_completion_tokens"
    with demo.db() as db:
        db.execute("UPDATE jobs SET config=? WHERE id=?", (json.dumps(job["config"]), grading["id"]))
    assert summary(demo, demo.job(grading["id"]))["protocol_id"] != before


def test_timeout_checkpoint_rejects_non_object_metadata(demo, tmp_path):
    from benchmark_eval_infra.core.executors import timeout_checkpoint
    (tmp_path / "checkpoint.json").write_text(json.dumps({"text": "partial", "artifacts": [], "metadata": ["bad"]}))
    result = timeout_checkpoint(demo, tmp_path)
    assert result["text"] == "" and result["artifacts"] == []
    assert "checkpoint_error" in result["metadata"]


def test_compare_expected_total_counts_tasks_not_repeats(monkeypatch):
    result = _fake_compare(monkeypatch, {"A": {"1": 0.0, "2": 1.0}, "B": {"1": 1.0, "2": 1.0}}, expected_total=2)
    assert result["expected_total"] == 2 and result["missing_both"] == 0


@pytest.mark.parametrize("metadata", [
    '{"loss":1e400}', '{"nested":[NaN]}', '{"nested":{"value":-Infinity}}',
])
def test_checkpoint_nonfinite_metadata_is_dropped_before_persistence(store, tmp_path, metadata):
    from benchmark_eval_infra.core.executors import timeout_checkpoint
    from benchmark_eval_infra.core.store import encode
    (tmp_path / "checkpoint.json").write_text('{"text":"partial","metadata":' + metadata + '}')
    result = timeout_checkpoint(store, tmp_path)
    assert result["text"] == "" and result["artifacts"] == []
    assert "checkpoint_error" in result["metadata"]
    encode(result)


def test_generation_protocol_records_effective_token_limit_param(demo, no_launch):
    from copy import deepcopy
    from benchmark_eval_infra.core.service import summary_protocol
    id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], auto_score=False))["ids"][0]
    original = demo.job(id)
    changed = deepcopy(original)
    changed["config"]["model"]["token_limit_param"] = "max_completion_tokens"
    assert summary_protocol(original) != summary_protocol(changed)
    del changed["config"]["model"]["token_limit_param"]
    assert summary_protocol(original) == summary_protocol(changed)


def test_legacy_judge_token_default_matches_explicit_default():
    from copy import deepcopy
    from benchmark_eval_infra.core.service import grading_protocol
    config = {"grader": Grader(type="llm_judge", model_id="j", instructions="rate").model_dump(),
              "model": Model(id="j", provider="mock", model="judge").model_dump()}
    legacy = deepcopy(config)
    del legacy["model"]["token_limit_param"]
    assert grading_protocol(config) == grading_protocol(legacy)


@pytest.mark.parametrize("score,lo,hi", [(1, 0, 1), (0, 0, 1), (5, 0, 10)])
def test_repeated_constant_scores_have_nonzero_bounded_interval(score, lo, hi):
    stats = statistics([(str(i), score, 2, 2 if score == hi else 0) for i in range(40)],
                       {"min_score": lo, "max_score": hi})
    low, high = stats["ci95"]
    assert stats["ci_method"] == "hoeffding"
    assert lo <= low <= score <= high <= hi and low < high
    assert stats["scored_tasks"] == 40 and stats["scored"] == 80
    assert stats["mean_score"] == score


def test_repeated_interval_uses_task_count_not_repeat_count():
    bounds = {"min_score": 0, "max_score": 1}
    first = statistics([("a", 1, 2, 2), ("b", 0, 3, 0)], bounds)
    second = statistics([("a", 1, 20, 20), ("b", 0, 30, 0)], bounds)
    assert first["ci95"] == second["ci95"] and first["mean_score"] == second["mean_score"]
    single = statistics([("a", 1, 10, 10)], bounds)
    assert single["ci95"] == [0, 1] and single["stderr"] is None


async def test_grading_freezes_the_same_system_instructions_as_generation(demo, no_launch, monkeypatch):
    from copy import deepcopy
    from benchmark_eval_infra.core.executors import generate
    benchmark = demo.get_config("benchmarks", "demo-chat")
    benchmark["system_prompt"] = "Reply only in French."
    demo.register("benchmarks", benchmark)
    demo.register("models", Model(id="judge", provider="mock", model="judge").model_dump())
    run_id = create_runs(demo, RunRequest(benchmarks=["demo-chat"], models=["mock"], limit=1, auto_score=False))["ids"][0]
    task = deepcopy(demo.items(run_id)[0]["input"])
    seen = []
    async def call(store, model, messages, job_id, item_id, stop=None):
        seen.append(deepcopy(messages))
        response = {"text": "Bonjour" if job_id == run_id else '{"score":1}', "truncated": False}
        store.attempt(job_id, item_id, {"status": "ok", "response": response})
        return response
    monkeypatch.setattr("benchmark_eval_infra.core.executors.call_model", call)
    response = await generate(demo, demo.job(run_id), task, lambda: False)
    demo.finish_item(run_id, task["id"], response)
    benchmark["system_prompt"] = "This later edit must not change the frozen task."
    demo.register("benchmarks", benchmark)
    grading = create_grading(demo, run_id, {"type": "llm_judge", "model_id": "judge", "instructions": "Follow the task instructions."})
    grading_input = demo.items(grading["id"])[0]["input"]
    assert grading_input["messages"] == seen[0]
    assert grading_input["messages"][0] == {"role": "system", "content": "Reply only in French."}
    await grade(demo, grading, grading_input, lambda: False)
    assert json.loads(seen[1][1]["content"])["task"] == seen[0]
    assert demo.items(run_id)[0]["input"] == task
    assert grading["config"]["semantics_version"] > 2
