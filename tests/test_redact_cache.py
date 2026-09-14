"""Credential file caching must not hide model registrations or rotated keys."""
from __future__ import annotations


def test_redact_picks_up_a_newly_written_key_without_restarting(store):
    assert store.redact("sk-secret-1 leaked") == "sk-secret-1 leaked"
    store.set_key("OPENAI_API_KEY", "sk-secret-1")
    assert store.redact("sk-secret-1 leaked") == "[REDACTED] leaked"


def test_redact_still_scrubs_a_key_rotated_out_from_credentials_json(store):
    store.set_key("OPENAI_API_KEY", "sk-old-secret")
    assert store.redact("sk-old-secret in log") == "[REDACTED] in log"

    # Rotate to a new value. In-flight log lines produced with the old value
    # (e.g. an HTTP error captured just before rotation) must still be
    # redacted even though the old value is no longer in credentials.json.
    store.set_key("OPENAI_API_KEY", "sk-new-secret")
    assert store.redact("sk-old-secret in log") == "[REDACTED] in log"
    assert store.redact("sk-new-secret in log") == "[REDACTED] in log"


def test_redact_picks_up_a_newly_registered_model_env_var(store):
    import os

    os.environ["TEST_REDACT_MODEL_KEY"] = "sk-model-secret"
    try:
        assert store.redact("sk-model-secret leaked") == "sk-model-secret leaked"
        store.register("models", {
            "id": "m1", "provider": "openai", "base_url": "https://api.example.com/v1",
            "model": "gpt-4o-mini", "api_key_env": "TEST_REDACT_MODEL_KEY",
            "concurrency": 1, "rpm": 60, "quota_group": "m1",
        })
        assert store.redact("sk-model-secret leaked") == "[REDACTED] leaked"
    finally:
        del os.environ["TEST_REDACT_MODEL_KEY"]


def test_redact_caches_are_not_shared_across_workspaces(tmp_path):
    from benchmark_eval_infra.core.store import Store

    a = Store(tmp_path / "workspace-a")
    b = Store(tmp_path / "workspace-b")
    a.set_key("OPENAI_API_KEY", "sk-workspace-a-secret")
    assert a.redact("sk-workspace-a-secret leaked") == "[REDACTED] leaked"
    assert b.redact("sk-workspace-a-secret leaked") == "sk-workspace-a-secret leaked"


def test_redact_sees_model_registered_by_another_store(store, monkeypatch):
    from benchmark_eval_infra.core.store import Store

    monkeypatch.setenv("OTHER_STORE_KEY", "sk-other-store-secret")
    assert store.redact("sk-other-store-secret") == "sk-other-store-secret"
    writer = Store(store.root)
    try:
        writer.register("models", {"id": "model", "api_key_env": "OTHER_STORE_KEY"})
        assert store.redact("sk-other-store-secret") == "[REDACTED]"
    finally:
        writer.close()


def test_redact_sees_model_environment_change_from_another_connection(store, monkeypatch):
    import json
    import sqlite3

    monkeypatch.setenv("OLD_MODEL_KEY", "sk-old-model-secret")
    monkeypatch.setenv("NEW_MODEL_KEY", "sk-new-model-secret")
    store.register("models", {"id": "model", "api_key_env": "OLD_MODEL_KEY"})
    assert store.redact("sk-old-model-secret") == "[REDACTED]"
    with sqlite3.connect(store.db_path) as writer:
        writer.execute("UPDATE registry SET config=? WHERE kind='models' AND id='model'",
                       (json.dumps({"id": "model", "api_key_env": "NEW_MODEL_KEY"}),))
    assert store.redact("sk-new-model-secret") == "[REDACTED]"
    assert store.redact("sk-old-model-secret") == "[REDACTED]"


def test_redact_still_caches_unchanged_credentials_file(store, monkeypatch):
    from pathlib import Path

    store.set_key("FILE_KEY", "sk-file-secret")
    original_read_text = Path.read_text
    reads = []

    def track_read(path, *args, **kwargs):
        if path == store.root / "credentials.json":
            reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_read)
    for _ in range(4):
        assert store.redact("sk-file-secret") == "[REDACTED]"
    assert len(reads) == 1


def test_redact_retries_a_failed_credentials_read(store, monkeypatch):
    from pathlib import Path

    store.set_key("FILE_KEY", "sk-file-secret")
    original_read_text = Path.read_text
    reads = []

    def fail_once(path, *args, **kwargs):
        if path == store.root / "credentials.json":
            reads.append(path)
            if len(reads) == 1:
                raise OSError("temporary read failure")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_once)
    store.redact("first attempt")
    assert store.redact("sk-file-secret") == "[REDACTED]"
    assert len(reads) == 2


def test_redact_keeps_previous_environment_value_after_rotation(store, monkeypatch):
    store.register("models", {"id": "model", "api_key_env": "ROTATING_KEY"})
    monkeypatch.setenv("ROTATING_KEY", "sk-old-env-secret")
    assert store.redact("sk-old-env-secret") == "[REDACTED]"
    monkeypatch.setenv("ROTATING_KEY", "sk-new-env-secret")
    assert store.redact("sk-old-env-secret sk-new-env-secret") == "[REDACTED] [REDACTED]"
    monkeypatch.delenv("ROTATING_KEY")
    assert store.redact("sk-old-env-secret sk-new-env-secret") == "[REDACTED] [REDACTED]"


def test_redact_matches_longest_secret_first(store):
    store.set_key("SHORT_KEY", "sk-prefix")
    store.set_key("LONG_KEY", "sk-prefix-private-suffix")
    assert store.redact("sk-prefix-private-suffix sk-prefix") == "[REDACTED] [REDACTED]"


def test_redact_data_uses_one_snapshot_without_mutating_values_or_numbers(store, monkeypatch):
    store.set_key("ZERO_KEY", "0")
    refresh = store._refresh_redact_cache
    calls = []

    def tracked_refresh():
        calls.append(True)
        return refresh()

    monkeypatch.setattr(store, "_refresh_redact_cache", tracked_refresh)
    data = {"key0": [0, 10.5, False, None, "value0", {"nested": "0"}]}
    assert store.redact_data(data) == {"key0": [0, 10.5, False, None, "value[REDACTED]", {"nested": "[REDACTED]"}]}
    assert data == {"key0": [0, 10.5, False, None, "value0", {"nested": "0"}]}
    assert len(calls) == 1


def test_history_redacts_current_secret_without_rewriting_persisted_details(store):
    import json

    store.event("probe", "new-secret")
    seq = store.attempt("probe", "item", {"status": "ok", "response": {"text": "new-secret"}, "input_tokens": 10})
    store.set_key("NEW_KEY", "new-secret")
    history = store.history("probe")
    assert history["events"][0]["message"] == "[REDACTED]"
    assert history["attempts"][0]["details"]["response"]["text"] == "[REDACTED]"
    assert history["attempts"][0]["details"]["input_tokens"] == 10
    with store.db() as db:
        details = json.loads(db.execute("SELECT details FROM attempts WHERE seq=?", (seq,)).fetchone()[0])
    assert details["response"]["text"] == "new-secret"
