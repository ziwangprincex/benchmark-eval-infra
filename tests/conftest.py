from pathlib import Path

import pytest

from benchmark_eval_infra.core.benchmarks import read_profile
from benchmark_eval_infra.core.config import Model
from benchmark_eval_infra.core.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "workspace")


@pytest.fixture
def demo(store):
    examples = Path(__file__).resolve().parents[1] / "examples"
    model = Model(id="mock", provider="mock", model="offline")
    store.register("models", model.model_dump())
    for name in ("chat.yaml", "agent.yaml"):
        benchmark = read_profile(str(examples / name))
        store.register("benchmarks", benchmark.model_dump())
    return store


@pytest.fixture
def no_launch(monkeypatch):
    monkeypatch.setattr("benchmark_eval_infra.core.engine.launch", lambda store, id: store.job(id))
