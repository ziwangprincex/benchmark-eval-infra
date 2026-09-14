from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .processes import storage_lock


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # mkdir's mode is ignored when the directory already exists, and is
        # masked by umask even when it doesn't. The workspace holds every
        # prompt, response and parsed_responses row, so tighten it explicitly
        # on each open; on a shared host the default 0o755 exposes all of it.
        try:
            self.root.chmod(0o700)
        except OSError:
            pass
        self.db_path = self.root / "state.sqlite3"
        # One connection per thread, kept open for the Store's lifetime. This
        # avoids re-opening (and re-setting durability pragmas on) a fresh
        # connection for every single read/write, which matters once many
        # asyncio consumers or Streamlit sessions hit the same workspace.
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._connections_lock = threading.Lock()
        # redact() cache: see _refresh_redact_cache() for how this is kept fresh.
        self._redact_known_values: set[str] = set()
        self._redact_known_env_names: set[str] = set()
        self._redact_secrets_seen: tuple | None = None
        self._redact_lock = threading.RLock()
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS registry (
                    kind TEXT NOT NULL, id TEXT NOT NULL, config TEXT NOT NULL,
                    PRIMARY KEY(kind,id));
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, parent_id TEXT,
                    status TEXT NOT NULL, config TEXT NOT NULL, created REAL NOT NULL,
                    updated REAL NOT NULL, heartbeat REAL, pid INTEGER, error TEXT);
                CREATE TABLE IF NOT EXISTS items (
                    job_id TEXT NOT NULL, id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', input TEXT NOT NULL,
                    result TEXT, error TEXT, PRIMARY KEY(job_id,id),
                    FOREIGN KEY(job_id) REFERENCES jobs(id));
                CREATE INDEX IF NOT EXISTS items_status ON items(job_id,status);
                CREATE TABLE IF NOT EXISTS attempts (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
                    item_id TEXT NOT NULL, created REAL NOT NULL, details TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS parsed_responses (
                    attempt_seq INTEGER PRIMARY KEY, response TEXT NOT NULL,
                    FOREIGN KEY(attempt_seq) REFERENCES attempts(seq));
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
                    created REAL NOT NULL, message TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS leases (
                    id TEXT PRIMARY KEY, pool TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS requests (
                    pool TEXT NOT NULL, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS requests_pool ON requests(pool,created);
                CREATE INDEX IF NOT EXISTS attempts_item_seq ON attempts(job_id,item_id,seq DESC);
                CREATE INDEX IF NOT EXISTS attempts_job_seq ON attempts(job_id,seq DESC);
                CREATE INDEX IF NOT EXISTS events_job_seq ON events(job_id,seq DESC);
                CREATE INDEX IF NOT EXISTS leases_pool_expiry ON leases(pool,expires);
                CREATE TABLE IF NOT EXISTS judge_rejections (
                    attempt_seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL, item_id TEXT NOT NULL,
                    reason TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS executions (
                    id TEXT PRIMARY KEY, job_id TEXT NOT NULL, metadata TEXT NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS executions_job_status ON executions(job_id,status);
            """)

        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] < 1:
                db.execute("ALTER TABLE jobs ADD COLUMN worker_identity TEXT")
                db.execute("CREATE TABLE job_usage (job_id TEXT PRIMARY KEY, input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0)")
                db.execute("INSERT INTO job_usage SELECT job_id,coalesce(sum(json_extract(details,'$.input_tokens')),0),coalesce(sum(json_extract(details,'$.output_tokens')),0),count(*) FROM attempts GROUP BY job_id")
                db.execute("""CREATE TRIGGER usage_after_attempt AFTER INSERT ON attempts BEGIN
                    INSERT INTO job_usage VALUES(NEW.job_id,coalesce(json_extract(NEW.details,'$.input_tokens'),0),coalesce(json_extract(NEW.details,'$.output_tokens'),0),1)
                    ON CONFLICT(job_id) DO UPDATE SET input_tokens=input_tokens+excluded.input_tokens,
                        output_tokens=output_tokens+excluded.output_tokens,attempts=attempts+1;
                END""")
                db.execute("PRAGMA user_version=1")

    def _open_connection(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        # Durability is not traded away for speed: every transaction is still
        # fsynced before this context manager reports success to the caller.
        con.execute("PRAGMA synchronous=FULL")
        # SQLite creates the db and its -wal/-shm sidecars with 0o644 minus
        # umask. They hold the same evaluation content as the db itself.
        for suffix in ("", "-wal", "-shm"):
            sidecar = self.db_path.with_name(self.db_path.name + suffix)
            try:
                if sidecar.exists():
                    sidecar.chmod(0o600)
            except OSError:
                pass
        with self._connections_lock:
            self._connections.append(con)
        return con

    def _discard(self, con: sqlite3.Connection):
        # A connection that failed to roll back is left in an unknown state;
        # never hand it out again, and let the next call transparently reconnect.
        if getattr(self._local, "con", None) is con:
            self._local.con = None
        with self._connections_lock:
            if con in self._connections:
                self._connections.remove(con)
        try:
            con.close()
        except sqlite3.Error:
            pass

    @contextmanager
    def db(self):
        # Nested "with store.db(): ... with store.db(): ..." calls on the same
        # thread share one connection. Only the outermost call may commit or
        # roll back; an inner failure marks the transaction as failed so the
        # outer call rolls back too, even if the inner exception was caught
        # and swallowed somewhere in between instead of propagating out.
        con = getattr(self._local, "con", None)
        if con is None:
            con = self._open_connection()
            self._local.con = con
        depth = getattr(self._local, "depth", 0) + 1
        self._local.depth = depth
        try:
            yield con
        except BaseException:
            self._local.failed = True
            if depth == 1:
                self._local.failed = False
                try:
                    con.rollback()
                except sqlite3.Error:
                    self._discard(con)
            raise
        else:
            if depth == 1:
                if getattr(self._local, "failed", False):
                    self._local.failed = False
                    try:
                        con.rollback()
                    except sqlite3.Error:
                        self._discard(con)
                    raise RuntimeError(
                        "transaction rolled back: a nested store.db() block failed earlier "
                        "in this transaction, so nothing in it was saved"
                    )
                try:
                    con.commit()
                except BaseException:
                    try:
                        con.rollback()
                    except sqlite3.Error:
                        self._discard(con)
                    raise
        finally:
            self._local.depth = depth - 1

    def close(self):
        """Close every connection this Store instance has opened, in any thread.

        Intended for tests/short-lived processes that create many Store
        instances; a long-running server process simply exits and lets the
        OS reclaim the file descriptors, same as before this change.
        """
        with self._connections_lock:
            connections, self._connections = self._connections, []
        for con in connections:
            try:
                con.close()
            except sqlite3.Error:
                pass
        if getattr(self._local, "con", None) in connections:
            self._local.con = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def registry(self, kind: str):
        with self.db() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT config FROM registry WHERE kind=? ORDER BY id", (kind,))]

    def get_config(self, kind: str, id: str):
        with self.db() as db:
            row = db.execute("SELECT config FROM registry WHERE kind=? AND id=?", (kind, id)).fetchone()
        if not row:
            raise ValueError(f"未找到 {kind}: {id}")
        return json.loads(row[0])

    def register(self, kind: str, config: dict):
        with storage_lock(self), self.db() as db:
            db.execute("INSERT INTO registry VALUES(?,?,?) ON CONFLICT(kind,id) DO UPDATE SET config=excluded.config", (kind, config["id"], encode(config)))

    def create_job(self, id: str, kind: str, config: dict, items: list[dict], parent_id: str | None = None):
        now = time.time()
        with storage_lock(self), self.db() as db:
            db.execute("INSERT INTO jobs(id,kind,parent_id,status,config,created,updated) VALUES(?,?,?,'created',?,?,?)", (id, kind, parent_id, encode(config), now, now))
            db.executemany("INSERT INTO items(job_id,id,ordinal,input) VALUES(?,?,?,?)", [(id, item["id"], i, encode(item)) for i, item in enumerate(items)])
        self.job_dir(id).mkdir(parents=True, exist_ok=True, mode=0o700)

    def job_dir(self, id: str) -> Path:
        if not id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in id):
            raise ValueError("无效 job ID")
        return self.root / "runs" / id

    def job(self, id: str):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
            if not row:
                raise ValueError(f"未找到实验: {id}")
            data = dict(row)
            data["config"] = json.loads(data["config"])
            data["worker_identity"] = json.loads(data["worker_identity"]) if data["worker_identity"] else None
            data["counts"] = {r[0]: r[1] for r in db.execute("SELECT status,count(*) FROM items WHERE job_id=? GROUP BY status", (id,))}
            data["total"] = sum(data["counts"].values())
        return data

    def jobs(self):
        with self.db() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created DESC").fetchall()
            counts = {}
            for job_id, status, count in db.execute("SELECT job_id,status,count(*) FROM items GROUP BY job_id,status"):
                counts.setdefault(job_id, {})[status] = count
        return [{**dict(r), "config": json.loads(r["config"]),
                 "worker_identity": json.loads(r["worker_identity"]) if r["worker_identity"] else None,
                 "counts": counts.get(r["id"], {}), "total": sum(counts.get(r["id"], {}).values())} for r in rows]

    def status(self, id: str):
        with self.db() as db:
            row = db.execute("SELECT status FROM jobs WHERE id=?", (id,)).fetchone()
        if row is None:
            raise ValueError(f"未找到实验: {id}")
        return row[0]

    def usage(self, id: str):
        with self.db() as db:
            row = db.execute("SELECT input_tokens,output_tokens,attempts FROM job_usage WHERE job_id=?", (id,)).fetchone()
        return dict(row) if row else {"input_tokens": 0, "output_tokens": 0, "attempts": 0}

    def executions(self, job_id: str):
        with self.db() as db:
            rows = db.execute("SELECT * FROM executions WHERE job_id=? AND status='active'", (job_id,)).fetchall()
        return [{**dict(r), "metadata": json.loads(r["metadata"])} for r in rows]

    def execution(self, id: str, job_id: str, metadata: dict, status: str = "active"):
        with self.db() as db:
            db.execute("INSERT INTO executions VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,status=excluded.status",
                       (id, job_id, encode(metadata), status, time.time()))

    def update(self, id: str, **values):
        if not set(values) <= {"status", "heartbeat", "pid", "worker_identity", "error"}:
            raise ValueError("不支持的 job 字段")
        if isinstance(values.get("worker_identity"), dict):
            values["worker_identity"] = encode(values["worker_identity"])
        values["updated"] = time.time()
        with self.db() as db:
            db.execute("UPDATE jobs SET " + ",".join(f"{k}=?" for k in values) + " WHERE id=?", [*values.values(), id])

    @staticmethod
    def decode_item(row):
        return {**dict(row), "input": json.loads(row["input"]), "result": json.loads(row["result"]) if row["result"] else None}

    def items(self, id: str, status: str | None = None, limit: int | None = None, offset: int = 0):
        with self.db() as db:
            query = "SELECT * FROM items WHERE job_id=?"
            args = [id]
            if status:
                query += " AND status=?"
                args.append(status)
            query += " ORDER BY ordinal"
            if limit is not None:
                query += " LIMIT ? OFFSET ?"
                args.extend([limit, offset])
            rows = db.execute(query, args).fetchall()
        return [self.decode_item(r) for r in rows]

    def item(self, job_id: str, item_id: str):
        with self.db() as db:
            r = db.execute("SELECT * FROM items WHERE job_id=? AND id=?", (job_id, item_id)).fetchone()
        if not r:
            raise ValueError("未找到任务")
        return self.decode_item(r)

    def finish_item(self, job_id: str, item_id: str, result: dict):
        with self.db() as db:
            db.execute("UPDATE items SET status='done',result=?,error=NULL WHERE job_id=? AND id=?", (encode(result), job_id, item_id))

    def item_status(self, job_id: str, item_id: str, status: str, error: str | None = None):
        with self.db() as db:
            db.execute("UPDATE items SET status=?,error=? WHERE job_id=? AND id=?", (status, error, job_id, item_id))

    def event(self, job_id: str, message: str):
        with self.db() as db:
            db.execute("INSERT INTO events(job_id,created,message) VALUES(?,?,?)", (job_id, time.time(), message))

    def attempt(self, job_id: str, item_id: str, details: dict):
        safe_details = self.redact_data(details)
        response = details.get("response")
        if isinstance(response, dict):
            # Public attempt details stay redacted; recovery uses the exact
            # parsed response committed alongside them, never that display copy.
            safe_details["response_storage"] = "parsed_responses"
        with self.db() as db:
            cursor = db.execute("INSERT INTO attempts(job_id,item_id,created,details) VALUES(?,?,?,?)", (job_id, item_id, time.time(), encode(safe_details)))
            if isinstance(response, dict):
                db.execute("INSERT INTO parsed_responses(attempt_seq,response) VALUES(?,?)", (cursor.lastrowid, encode(response)))
            return cursor.lastrowid

    def history(self, job_id: str):
        with self.db() as db:
            events = [dict(r) for r in db.execute("SELECT * FROM events WHERE job_id=? ORDER BY seq DESC LIMIT 100", (job_id,))]
            attempts = [{**dict(r), "details": json.loads(r["details"])} for r in db.execute("SELECT * FROM attempts WHERE job_id=? ORDER BY seq DESC LIMIT 100", (job_id,))]
        return self.redact_data({"events": events, "attempts": attempts})

    def secrets(self):
        path = self.root / "credentials.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _refresh_redact_cache(self):
        # Cache the credential file, retaining old values for in-flight logs
        # after key rotation. Model environment names are read below on every
        # call because another Store or process may update the registry.
        path = self.root / "credentials.json"
        if path.exists():
            stat = path.stat()
            fingerprint = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if fingerprint != self._redact_secrets_seen:
                try:
                    data = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    pass
                else:
                    self._redact_known_values.update(v for v in data.values() if v)
                    self._redact_secrets_seen = fingerprint
        with self.db() as db:
            names = db.execute("SELECT json_extract(config,'$.api_key_env') FROM registry WHERE kind='models'").fetchall()
            # Secrets also reach executors through command.pass_env (both the
            # benchmark's own adapter and its grader). Collect those names too,
            # otherwise their values are redacted from the process log tail
            # (executors.py) but leak through script output into job.get and
            # export bundles.
            passed = db.execute("""
                SELECT value FROM registry, json_each(coalesce(
                    json_extract(config,'$.command.pass_env'), '[]'))
                WHERE kind='benchmarks'
                UNION ALL
                SELECT value FROM registry, json_each(coalesce(
                    json_extract(config,'$.grader.command.pass_env'), '[]'))
                WHERE kind='benchmarks'
                UNION ALL
                SELECT value FROM jobs, json_each(coalesce(
                    json_extract(config,'$.benchmark.command.pass_env'), '[]'))
                UNION ALL
                SELECT value FROM jobs, json_each(coalesce(
                    json_extract(config,'$.grader.command.pass_env'), '[]'))
            """).fetchall()
        self._redact_known_env_names.update(row[0] for row in names if row[0])
        self._redact_known_env_names.update(row[0] for row in passed if row[0])

    def key(self, name: str):
        return os.environ.get(name) or self.secrets().get(name, "")

    def set_key(self, name: str, value: str):
        import fcntl
        import re
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("无效凭据变量名")
        path = self.root / "credentials.json"
        with (self.root / "credentials.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.secrets()
            data[name] = value
            temp = self.root / "credentials.tmp"
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            temp.replace(path)
            path.chmod(0o600)

    def secret_env_names(self):
        """Every env var name known to carry a credential into this workspace.

        Models' `api_key_env` plus every `command.pass_env` entry. Shared by
        redaction and the export scanner so the two cannot drift apart.
        """
        with self._redact_lock:
            self._refresh_redact_cache()
            return tuple(sorted(self._redact_known_env_names))

    def _redact_values(self):
        with self._redact_lock:
            self._refresh_redact_cache()
            for name in self._redact_known_env_names:
                value = os.environ.get(name)
                if value:
                    self._redact_known_values.add(value)
            values = set(self._redact_known_values)
        values.update(json.dumps(value, ensure_ascii=False)[1:-1] for value in tuple(values))
        return tuple(sorted(values, key=len, reverse=True))

    def redact(self, text: str) -> str:
        for value in self._redact_values():
            text = text.replace(value, "[REDACTED]")
        return text

    def redact_data(self, value):
        values = self._redact_values()

        def scrub(data):
            if isinstance(data, str):
                for secret in values:
                    data = data.replace(secret, "[REDACTED]")
                return data
            if isinstance(data, dict):
                return {key: scrub(item) for key, item in data.items()}
            if isinstance(data, list):
                return [scrub(item) for item in data]
            return data

        return scrub(value)
