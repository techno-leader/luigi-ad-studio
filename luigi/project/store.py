"""The workspace state database: SQLite at <workspace>/.luigi/state.db (B1 design D1).

One database per workspace holds every project's revisions and change batches, the asset index, analysis evidence and
(luigi.jobs) jobs, checks and spend links. It must sit on a local disk: a workspace inside a cloud-synced folder is
refused, so OneDrive never holds a live database (portable snapshots are the way to move a project).

Every client opens the database directly (WAL, short transactions); writes take `BEGIN IMMEDIATE`, so concurrent
writers in other processes queue instead of interleaving.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from .. import safety
from ..pipeline import in_cloud_folder
from .schema import doc_sha, ensure, migrate

DB_MIGRATIONS: list[tuple[int, str]] = [
    (1, """
    CREATE TABLE projects (id TEXT PRIMARY KEY, slug TEXT UNIQUE NOT NULL, name TEXT NOT NULL, created TEXT NOT NULL,
                           head INTEGER NOT NULL);
    CREATE TABLE revisions (project TEXT NOT NULL, rev INTEGER NOT NULL, parent INTEGER, sha256 TEXT NOT NULL,
                            doc TEXT NOT NULL, batch TEXT, created TEXT NOT NULL, PRIMARY KEY (project, rev));
    CREATE TABLE batches (id TEXT PRIMARY KEY, project TEXT NOT NULL, base_rev INTEGER NOT NULL, new_rev INTEGER NOT NULL,
                          ops TEXT NOT NULL, inverse TEXT NOT NULL, affected TEXT NOT NULL, diff TEXT NOT NULL,
                          reason TEXT NOT NULL DEFAULT '', actor TEXT NOT NULL, undo_of TEXT, created TEXT NOT NULL);
    CREATE INDEX batches_project ON batches (project, new_rev);
    CREATE TABLE asset_index (project TEXT NOT NULL, asset_id TEXT NOT NULL, sha256 TEXT NOT NULL, path TEXT NOT NULL,
                              PRIMARY KEY (project, asset_id));
    CREATE INDEX asset_sha ON asset_index (sha256);
    CREATE TABLE evidence (id TEXT PRIMARY KEY, project TEXT NOT NULL, asset_id TEXT, asset_sha TEXT, capability TEXT,
                           cache_key TEXT, modality TEXT, range_in INTEGER, range_out INTEGER, models TEXT,
                           confidence REAL, summary TEXT, files TEXT, created TEXT NOT NULL);
    """),
    (2, """
    CREATE TABLE jobs (id TEXT PRIMARY KEY, project TEXT NOT NULL, kind TEXT NOT NULL, input_rev INTEGER NOT NULL,
                       input_sha TEXT NOT NULL, state TEXT NOT NULL, stage TEXT, options TEXT NOT NULL,
                       created TEXT NOT NULL, updated TEXT NOT NULL, lease_owner TEXT, lease_until REAL,
                       attempts INTEGER NOT NULL DEFAULT 0, error TEXT, outputs TEXT, ready INTEGER,
                       cancel INTEGER NOT NULL DEFAULT 0);
    CREATE INDEX jobs_state ON jobs (state, created);
    CREATE TABLE job_stages (job TEXT NOT NULL, idx INTEGER NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL,
                             checkpoint TEXT, story TEXT, started REAL, finished REAL, PRIMARY KEY (job, name));
    CREATE TABLE job_events (id INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL, t REAL NOT NULL, stage TEXT,
                             kind TEXT NOT NULL, message TEXT NOT NULL, file TEXT);
    CREATE INDEX job_events_job ON job_events (job, id);
    CREATE TABLE decisions (job TEXT NOT NULL, id TEXT NOT NULL, stage TEXT, question TEXT NOT NULL, options TEXT NOT NULL,
                            default_choice TEXT, blocking INTEGER NOT NULL, answer TEXT, answered_by TEXT,
                            created REAL NOT NULL, answered REAL, PRIMARY KEY (job, id));
    CREATE TABLE spend (id TEXT PRIMARY KEY, job TEXT NOT NULL, stage TEXT NOT NULL, ledger TEXT, hold_id TEXT,
                        idem_key TEXT NOT NULL, provider TEXT, request TEXT, estimate REAL NOT NULL DEFAULT 0,
                        usd REAL, state TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
    CREATE INDEX spend_idem ON spend (job, idem_key);
    CREATE TABLE checks (id TEXT PRIMARY KEY, job TEXT NOT NULL, project TEXT NOT NULL, rev INTEGER NOT NULL,
                         requirement TEXT NOT NULL, scope TEXT NOT NULL, status TEXT NOT NULL, severity TEXT NOT NULL,
                         evidence TEXT, policy TEXT, created REAL NOT NULL);
    CREATE TABLE outputs (job TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT, bytes INTEGER,
                          PRIMARY KEY (job, path));
    """),
    (3, """
    CREATE TABLE machine_profiles (machine TEXT PRIMARY KEY, tier TEXT NOT NULL, profile TEXT NOT NULL, updated REAL NOT NULL);
    CREATE TABLE resource_leases (id TEXT PRIMARY KEY, machine TEXT NOT NULL, resource TEXT NOT NULL, amount REAL NOT NULL,
                                  job TEXT NOT NULL, stage TEXT, holder TEXT NOT NULL, expires REAL NOT NULL);
    CREATE INDEX leases_machine ON resource_leases (machine, resource);
    CREATE TABLE egress (id TEXT PRIMARY KEY, job TEXT, stage TEXT, capability TEXT, host TEXT NOT NULL, what TEXT NOT NULL,
                         kind TEXT NOT NULL, bytes INTEGER, policy TEXT, reason TEXT, t REAL NOT NULL);
    CREATE INDEX egress_job ON egress (job, t);
    ALTER TABLE jobs ADD COLUMN blocker TEXT;
    ALTER TABLE jobs ADD COLUMN resume_after REAL
    """),
    (4, """
    CREATE TABLE tool_calls (id TEXT PRIMARY KEY, t REAL NOT NULL, client TEXT NOT NULL, conversation TEXT, tool TEXT NOT NULL,
                             args TEXT NOT NULL, project TEXT, rev_read INTEGER, rev_written INTEGER, batch TEXT, job TEXT,
                             affected TEXT, approval TEXT, evidence TEXT, egress TEXT, cost_usd REAL, outcome TEXT NOT NULL,
                             error TEXT, summary TEXT, ms INTEGER);
    CREATE INDEX tool_calls_project ON tool_calls (project, t);
    CREATE INDEX tool_calls_job ON tool_calls (job);
    CREATE TABLE idempotency (client TEXT NOT NULL, key TEXT NOT NULL, tool TEXT NOT NULL, args_sha TEXT NOT NULL,
                              result TEXT NOT NULL, call TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY (client, key));
    CREATE TABLE approvals (id TEXT PRIMARY KEY, project TEXT NOT NULL, status TEXT NOT NULL, base_rev INTEGER NOT NULL,
                            revs TEXT NOT NULL, actions TEXT NOT NULL, plan_sha TEXT, data_flow TEXT NOT NULL,
                            max_spend_usd REAL NOT NULL, spent_usd REAL NOT NULL DEFAULT 0, requested_by TEXT NOT NULL,
                            summary TEXT NOT NULL, granted_by TEXT, via TEXT, created REAL NOT NULL, decided REAL, expires REAL);
    CREATE INDEX approvals_project ON approvals (project, status);
    CREATE TABLE conversations (id TEXT PRIMARY KEY, project TEXT, provider TEXT, title TEXT, created REAL NOT NULL);
    CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT NOT NULL, t REAL NOT NULL, role TEXT NOT NULL,
                           content TEXT NOT NULL, call TEXT, tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL);
    CREATE INDEX messages_conversation ON messages (conversation, id)
    """),
    (5, """
    CREATE TABLE review_notes (id TEXT PRIMARY KEY, project TEXT NOT NULL, rev INTEGER NOT NULL, anchor TEXT NOT NULL,
                               text TEXT NOT NULL, actor TEXT NOT NULL, state TEXT NOT NULL, proposal TEXT,
                               created TEXT NOT NULL, updated TEXT NOT NULL);
    CREATE INDEX review_notes_project ON review_notes (project, created);
    CREATE TABLE review_proposals (id TEXT PRIMARY KEY, project TEXT NOT NULL, base_rev INTEGER NOT NULL,
                                   new_rev INTEGER NOT NULL, batch TEXT NOT NULL, state TEXT NOT NULL,
                                   summary TEXT NOT NULL, notes TEXT NOT NULL, actor TEXT NOT NULL, job TEXT,
                                   created TEXT NOT NULL, updated TEXT NOT NULL);
    CREATE INDEX review_proposals_project ON review_proposals (project, created)
    """),
    (6, """
    CREATE TABLE editor_runs (id TEXT PRIMARY KEY, project TEXT NOT NULL, state TEXT NOT NULL, recipe TEXT NOT NULL,
                              brief TEXT, blueprint TEXT, limits TEXT NOT NULL, counters TEXT NOT NULL, history TEXT NOT NULL,
                              base_rev INTEGER NOT NULL, proposal TEXT, actor TEXT NOT NULL, created REAL NOT NULL,
                              updated REAL NOT NULL);
    CREATE INDEX editor_runs_project ON editor_runs (project, created);
    CREATE TABLE editor_questions (id TEXT PRIMARY KEY, project TEXT NOT NULL, run TEXT, topic TEXT NOT NULL,
                                   question TEXT NOT NULL, options TEXT NOT NULL, context TEXT, state TEXT NOT NULL,
                                   answer TEXT, answered_by TEXT, via TEXT, created REAL NOT NULL, answered REAL);
    CREATE INDEX editor_questions_project ON editor_questions (project, created);
    CREATE TABLE editor_preferences (id TEXT PRIMARY KEY, scope TEXT NOT NULL, scope_ref TEXT NOT NULL, key TEXT NOT NULL,
                                     value TEXT NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, recorded_by TEXT NOT NULL,
                                     state TEXT NOT NULL, created REAL NOT NULL, reset_at REAL, reset_by TEXT);
    CREATE INDEX editor_preferences_scope ON editor_preferences (scope, scope_ref, key)
    """),
    (7, """
    CREATE TABLE editor_spend_limits (project TEXT PRIMARY KEY, limit_usd REAL NOT NULL, set_by TEXT NOT NULL, updated REAL NOT NULL);
    CREATE TABLE editor_spend (id TEXT PRIMARY KEY, project TEXT NOT NULL, run TEXT, what TEXT NOT NULL, provider TEXT NOT NULL,
                               model TEXT, estimate_usd REAL NOT NULL, usd REAL, state TEXT NOT NULL, detail TEXT, t REAL NOT NULL);
    CREATE INDEX editor_spend_project ON editor_spend (project, t);
    CREATE TABLE editor_spend_requests (id TEXT PRIMARY KEY, project TEXT NOT NULL, run TEXT, amount_usd REAL NOT NULL,
                                        reason TEXT NOT NULL, state TEXT NOT NULL, requested_by TEXT NOT NULL, decided_by TEXT,
                                        created REAL NOT NULL, decided REAL)
    """),
    (8, """
    CREATE TABLE editor_paid_providers (project TEXT NOT NULL, provider TEXT NOT NULL, turned_on_by TEXT NOT NULL, t REAL NOT NULL,
                                        PRIMARY KEY (project, provider))
    """),
    (9, """
    CREATE TABLE editor_plans (id TEXT PRIMARY KEY, project TEXT NOT NULL, run TEXT, base_rev INTEGER NOT NULL, state TEXT NOT NULL,
                               key TEXT NOT NULL, plan TEXT NOT NULL, blueprint TEXT NOT NULL, signoff TEXT NOT NULL, changes TEXT,
                               final TEXT, final_key TEXT, proposal TEXT, actor TEXT NOT NULL, created REAL NOT NULL, decided REAL,
                               decided_by TEXT);
    CREATE INDEX editor_plans_project ON editor_plans (project, created);
    CREATE TABLE editor_plan_settings (project TEXT PRIMARY KEY, mode TEXT NOT NULL, off TEXT NOT NULL, set_by TEXT NOT NULL, t REAL NOT NULL);
    CREATE TABLE editor_looks (id TEXT PRIMARY KEY, project TEXT NOT NULL, run TEXT, kind TEXT NOT NULL, state TEXT NOT NULL,
                               spec TEXT NOT NULL, results TEXT, pick TEXT, actor TEXT NOT NULL, created REAL NOT NULL, decided REAL,
                               decided_by TEXT);
    CREATE INDEX editor_looks_project ON editor_looks (project, created)
    """),
    (10, """
    CREATE TABLE editor_technique_use (id TEXT PRIMARY KEY, brand TEXT NOT NULL, project TEXT, rev INTEGER, stack TEXT NOT NULL,
                                       source TEXT NOT NULL, recorded_by TEXT NOT NULL, t REAL NOT NULL);
    CREATE INDEX editor_technique_use_brand ON editor_technique_use (brand, t)
    """),
    (11, """
    ALTER TABLE editor_plans ADD COLUMN build TEXT
    """),
]


class StoreError(RuntimeError):
    pass


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Store:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).expanduser().resolve()
        if in_cloud_folder(self.root):
            raise StoreError(f"workspace {self.root} is inside a cloud-synced folder; the live database must be on a local disk "
                             "(move projects with `luigi project export`)")
        self.dir = self.root / ".luigi"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.db"
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.path, timeout=60, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self.db.close()

    # ---------------- transactions
    @contextlib.contextmanager
    def tx(self):
        """One write transaction, BEGIN IMMEDIATE: other writers wait; a failure rolls everything back."""
        with self._lock:
            if self.db.in_transaction:  # nested: join the outer transaction
                yield self.db
                return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            else:
                self.db.execute("COMMIT")

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self.db.execute(sql, args).fetchall()

    def q1(self, sql: str, args=()) -> sqlite3.Row | None:
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def _migrate(self) -> None:
        with self.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied TEXT NOT NULL)")
            done = {r[0] for r in db.execute("SELECT version FROM schema_migrations")}
            for version, sql in DB_MIGRATIONS:
                if version in done:
                    continue
                for stmt in (s.strip() for s in sql.split(";")):
                    if stmt:
                        db.execute(stmt)
                db.execute("INSERT INTO schema_migrations VALUES (?, ?)", (version, now()))

    def schema_version(self) -> int:
        return int(self.q1("SELECT MAX(version) FROM schema_migrations")[0] or 0)

    # ---------------- projects and revisions
    def project_dir(self, slug: str) -> Path:
        return safety.safe_join(self.root / "projects", safety.check_slug(slug, "project"))

    def create_project(self, slug: str, doc: dict) -> dict:
        safety.check_slug(slug, "project")
        doc = ensure(migrate(doc))
        with self.tx() as db:
            if db.execute("SELECT 1 FROM projects WHERE slug=? OR id=?", (slug, doc["id"])).fetchone():
                raise StoreError(f"a project {slug!r} (or id {doc['id']}) already exists in this workspace")
            db.execute("INSERT INTO projects VALUES (?, ?, ?, ?, 1)", (doc["id"], slug, doc["name"], now()))
            db.execute("INSERT INTO revisions VALUES (?, 1, NULL, ?, ?, NULL, ?)", (doc["id"], doc_sha(doc), json.dumps(doc), now()))
            self._index_assets(db, doc)
        for sub in ("media", "derived", "jobs", "renders"):
            (self.project_dir(slug) / sub).mkdir(parents=True, exist_ok=True)
        return self.project(doc["id"])

    def project(self, ref: str) -> dict:
        r = self.q1("SELECT * FROM projects WHERE id=? OR slug=?", (ref, ref))
        if r is None:
            raise StoreError(f"no project {ref!r} in {self.root}")
        return dict(r)

    def projects(self) -> list[dict]:
        return [dict(r) for r in self.q("SELECT * FROM projects ORDER BY slug")]

    def revision(self, pid: str, rev: int | None = None) -> dict:
        proj = self.project(pid)
        pid = proj["id"]
        if rev is None:
            rev = proj["head"]
        r = self.q1("SELECT * FROM revisions WHERE project=? AND rev=?", (pid, int(rev)))
        if r is None:
            raise StoreError(f"project {pid} has no revision {rev}")
        d = dict(r)
        d["doc"] = json.loads(d["doc"])
        return d

    def write_revision(self, db, pid: str, parent: int, doc: dict, batch_id: str | None) -> tuple[int, str]:
        """Inside a tx: append revision parent+1 and move the head. The caller has checked the head is `parent`."""
        rev, sha = parent + 1, doc_sha(doc)
        db.execute("INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?)", (pid, rev, parent, sha, json.dumps(doc), batch_id, now()))
        db.execute("UPDATE projects SET head=?, name=? WHERE id=?", (rev, doc["name"], pid))
        self._index_assets(db, doc)
        return rev, sha

    def _index_assets(self, db, doc: dict) -> None:
        """Where each asset lives on this machine. The document keeps the asset's identity (checksum, original path);
        a relink after a snapshot import changes only this index, so the revision's hash stays the same."""
        for aid, a in doc.get("assets", {}).items():
            db.execute("INSERT OR IGNORE INTO asset_index VALUES (?, ?, ?, ?)", (doc["id"], aid, a["sha256"], a.get("stored") or a.get("original") or ""))

    def relink(self, pid: str, aid: str, sha256: str, path: str) -> None:
        with self.tx() as db:
            db.execute("INSERT OR REPLACE INTO asset_index VALUES (?, ?, ?, ?)", (pid, aid, sha256, str(path)))

    def asset_location(self, pid: str, aid: str) -> str | None:
        r = self.q1("SELECT path FROM asset_index WHERE project=? AND asset_id=?", (pid, aid))
        return r[0] if r else None

    # ---------------- batches
    def insert_batch(self, db, b: dict) -> None:
        db.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (b["id"], b["project"], b["base_rev"], b["new_rev"], json.dumps(b["ops"]), json.dumps(b["inverse"]),
                    json.dumps(b["affected"]), json.dumps(b["diff"]), b.get("reason", ""), json.dumps(b["actor"]), b.get("undo_of"), b["created"]))

    @staticmethod
    def _batch(r) -> dict:
        d = dict(r)
        for k in ("ops", "inverse", "affected", "diff", "actor"):
            d[k] = json.loads(d[k])
        return d

    def batch(self, bid: str) -> dict:
        r = self.q1("SELECT * FROM batches WHERE id=?", (bid,))
        if r is None:
            raise StoreError(f"no change batch {bid!r}")
        return self._batch(r)

    def batches(self, pid: str, since_rev: int = 0) -> list[dict]:
        return [self._batch(r) for r in self.q("SELECT * FROM batches WHERE project=? AND new_rev>? ORDER BY new_rev", (pid, since_rev))]

    # ---------------- assets and evidence
    def find_asset_paths(self, sha256: str) -> list[str]:
        return [r[0] for r in self.q("SELECT DISTINCT path FROM asset_index WHERE sha256=?", (sha256,))]

    def add_evidence(self, ev: dict) -> str:
        cols = ("id", "project", "asset_id", "asset_sha", "capability", "cache_key", "modality", "range_in", "range_out", "models",
                "confidence", "summary", "files")
        row = [ev.get(c) for c in cols]
        for i, c in enumerate(cols):
            if c in ("models", "summary", "files") and row[i] is not None:
                row[i] = json.dumps(row[i])
        with self.tx() as db:
            db.execute("INSERT INTO evidence (id, project, asset_id, asset_sha, capability, cache_key, modality, range_in, range_out, "
                       "models, confidence, summary, files, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (*row, now()))
        return ev["id"]

    def evidence(self, eid: str) -> dict:
        r = self.q1("SELECT * FROM evidence WHERE id=?", (eid,))
        if r is None:
            raise StoreError(f"no evidence {eid!r}")
        d = dict(r)
        for k in ("models", "summary", "files"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d
