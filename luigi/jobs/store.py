"""Job records in the workspace database: states, stages and checkpoints, events and previews, decisions, spend links
to the B0 ledger, check results and outputs.

States: queued, running, waiting_for_input, waiting_for_resources, cancel_requested, cancelled, failed, outcome_unknown,
completed. waiting_for_resources (B2) is a pause nobody has to answer: memory, disk, the GPU, Adobe or a pack; the
job's `blocker` says what and what will clear it, and a worker requeues the job when it clears. A job pins
its input revision and that revision's SHA-256 when it is submitted and never reads the project head again.
"""
from __future__ import annotations

import json
import os
import statistics
import time

from ..project.ids import new_id
from ..project.store import Store, now

STATES = ("queued", "running", "waiting_for_input", "waiting_for_resources", "cancel_requested", "cancelled", "failed", "outcome_unknown", "completed")
LIVE = ("queued", "running", "waiting_for_input", "waiting_for_resources", "cancel_requested")
FINAL = ("cancelled", "failed", "outcome_unknown", "completed")


class JobError(RuntimeError):
    pass


def _j(v):
    return json.loads(v) if v else None


class Jobs:
    def __init__(self, store: Store):
        self.store = store

    # ---------------- submit and read
    def submit(self, project: str, kind: str, rev: int | None = None, options: dict | None = None, stages: list[str] | None = None) -> str:
        """Queue a job on one exact revision (the head unless given) and return its id at once."""
        from .worker import engine_for

        p = self.store.project(project)
        r = self.store.revision(p["id"], rev)
        names = stages or engine_for(kind).stages(options or {})
        jid = new_id("job")
        t = time.time()
        with self.store.tx() as db:
            db.execute("INSERT INTO jobs (id, project, kind, input_rev, input_sha, state, stage, options, created, updated) "
                       "VALUES (?, ?, ?, ?, ?, 'queued', NULL, ?, ?, ?)", (jid, p["id"], kind, r["rev"], r["sha256"], json.dumps(options or {}), now(), now()))
            for i, n in enumerate(names):
                db.execute("INSERT INTO job_stages (job, idx, name, status) VALUES (?, ?, ?, 'pending')", (jid, i, n))
            db.execute("INSERT INTO job_events (job, t, stage, kind, message) VALUES (?, ?, NULL, 'state', ?)",
                       (jid, t, f"queued: {kind} of revision {r['rev']}"))
        return jid

    def job(self, jid: str) -> dict:
        r = self.store.q1("SELECT * FROM jobs WHERE id=?", (jid,))
        if r is None:
            raise JobError(f"no job {jid!r}")
        d = dict(r)
        d["options"], d["outputs"] = _j(d["options"]) or {}, _j(d["outputs"])
        d["blocker"] = _j(d.get("blocker"))
        return d

    def stages(self, jid: str) -> list[dict]:
        out = []
        for r in self.store.q("SELECT * FROM job_stages WHERE job=? ORDER BY idx", (jid,)):
            d = dict(r)
            d["checkpoint"] = _j(d["checkpoint"])
            out.append(d)
        return out

    def events(self, jid: str, kind: str | None = None) -> list[dict]:
        rows = self.store.q("SELECT * FROM job_events WHERE job=? ORDER BY id", (jid,))
        return [dict(r) for r in rows if kind is None or r["kind"] == kind]

    def list(self, project: str | None = None, states: tuple[str, ...] | None = None, limit: int = 50) -> list[dict]:
        """Newest first; the project and state filters apply before the limit."""
        cols = "SELECT id, project, kind, input_rev, state, stage, created, updated, ready FROM jobs"
        where, args = [], []
        if project:
            where.append("project=?")
            args.append(self.store.project(project)["id"])
        if states:
            where.append("state IN (" + ",".join("?" * len(states)) + ")")
            args += list(states)
        sql = cols + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created DESC LIMIT ?"
        return [dict(r) for r in self.store.q(sql, (*args, limit))]

    def status(self, jid: str) -> dict:
        """What the B4 job card shows: the stage as a story, elapsed time and an honest range, previews in order, decisions."""
        j, st = self.job(jid), self.stages(jid)
        done = sum(1 for s in st if s["status"] == "done")
        cur = next((s for s in st if s["status"] == "running"), None) or next((s for s in st if s["status"] != "done"), None)
        first = self.store.q1("SELECT MIN(t) FROM job_events WHERE job=?", (jid,))[0] or time.time()
        last = time.time() if j["state"] in LIVE else (self.store.q1("SELECT MAX(t) FROM job_events WHERE job=?", (jid,))[0] or first)
        story = (cur or {}).get("story") or (f"{done + 1} of {len(st)}: {cur['name']}" if cur and j["state"] in LIVE else None)
        return {"job": jid, "project": j["project"], "kind": j["kind"], "revision": j["input_rev"], "sha256": j["input_sha"], "state": j["state"],
                "stage": cur["name"] if cur and j["state"] in LIVE else None, "story": story, "done_stages": done, "stages": len(st),
                "stage_list": [{"name": s["name"], "status": s["status"], "story": s["story"]} for s in st],
                "elapsed_s": round(last - first, 1), "estimate_s": self.estimate(j, st),
                "previews": [{"stage": e["stage"], "file": e["file"], "label": e["message"]} for e in self.events(jid, "preview")],
                "decisions_waiting": [d for d in self.decisions(jid) if d["answer"] is None],
                "ready": None if j["ready"] is None else bool(j["ready"]), "error": j["error"], "outputs": j["outputs"],
                "blocker": j["blocker"], "fallbacks": [e["message"] for e in self.events(jid, "fallback")],
                "left_device": self.egress(jid)}

    def egress(self, jid: str) -> dict:
        """What left the device for this job (B2.4): "Nothing left this device." is a recorded fact, not an absence."""
        rows = [dict(r) for r in self.store.q("SELECT host, what, kind, bytes, capability, stage FROM egress WHERE job=? ORDER BY t", (jid,))]
        by: dict[str, int] = {}
        for r in rows:
            by[r["host"]] = by.get(r["host"], 0) + int(r["bytes"] or 0)
        summary = "Nothing left this device." if not rows else "Left this device: " + "; ".join(f"{h} ({n / 1e6:.1f} MB)" for h, n in by.items())
        return {"summary": summary, "sends": rows}

    def pin_option(self, jid: str, key: str, value, message: str) -> None:
        """Record a value on the job's options once (the execution policy it runs under, the preflight result)."""
        with self.store.tx() as db:
            o = json.loads(db.execute("SELECT options FROM jobs WHERE id=?", (jid,)).fetchone()[0] or "{}")
            o[key] = value
            db.execute("UPDATE jobs SET options=?, updated=? WHERE id=?", (json.dumps(o), now(), jid))
            self._event(db, jid, "state", message)

    def set_blocker(self, jid: str, blocker: dict | None, message: str = "") -> None:
        """Show (or clear) what is holding this job. Never a silent wait: the blocker is on the job and in its events."""
        with self.store.tx() as db:
            db.execute("UPDATE jobs SET blocker=?, updated=? WHERE id=?", (json.dumps(blocker) if blocker else None, now(), jid))
            if blocker:
                self._event(db, jid, "blocker", f"{blocker['message']} What clears it: {blocker['clears']}")
            else:
                self._event(db, jid, "blocker", "blocker cleared" + (f": {message}" if message else ""))

    def estimate(self, j: dict, st: list[dict]) -> list[float] | None:
        """A padded range for the remaining stages from this machine's past jobs of the same kind (None until there are some)."""
        rows = self.store.q("SELECT s.name, s.finished - s.started FROM job_stages s JOIN jobs j ON j.id = s.job "
                            "WHERE j.kind=? AND s.status='done' AND s.finished IS NOT NULL AND j.id != ? ORDER BY j.created DESC LIMIT 400", (j["kind"], j["id"]))
        by: dict[str, list[float]] = {}
        for n, d in rows:
            by.setdefault(n, []).append(float(d))
        left = [s["name"] for s in st if s["status"] != "done"]
        if not left or any(n not in by for n in left):
            return None
        mid = sum(statistics.median(by[n]) for n in left)
        hi = sum(max(by[n]) for n in left)
        return [round(mid * 0.8, 1), round(max(hi, mid) * 1.5, 1)]

    # ---------------- state changes
    def _event(self, db, jid: str, kind: str, message: str, stage: str | None = None, file: str | None = None) -> None:
        db.execute("INSERT INTO job_events (job, t, stage, kind, message, file) VALUES (?, ?, ?, ?, ?, ?)", (jid, time.time(), stage, kind, message, file))

    def set_state(self, jid: str, state: str, message: str = "", **fields) -> None:
        if state not in STATES:
            raise JobError(f"unknown state {state}")
        sets = ["state=?", "updated=?"] + [f"{k}=?" for k in fields]
        vals = [state, now()] + [json.dumps(v) if k == "outputs" else v for k, v in fields.items()]
        with self.store.tx() as db:
            db.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", (*vals, jid))  # noqa: S608  # nosec B608: column names are fixed above
            self._event(db, jid, "state", f"{state}" + (f": {message}" if message else ""))

    def claim(self, owner: str, lease_s: float) -> dict | None:
        """Take the oldest queued job whose project has no other running job (one render per project at a time)."""
        t = time.time()
        with self.store.tx() as db:
            busy = {r[0] for r in db.execute("SELECT project FROM jobs WHERE state IN ('running', 'cancel_requested') AND lease_until > ?", (t,))}
            for r in db.execute("SELECT id, project FROM jobs WHERE state='queued' ORDER BY created").fetchall():
                if r["project"] in busy:
                    continue
                db.execute("UPDATE jobs SET state='running', lease_owner=?, lease_until=?, attempts=attempts+1, updated=? WHERE id=? AND state='queued'",
                           (owner, t + lease_s, now(), r["id"]))
                self._event(db, r["id"], "state", f"running (worker {owner})")
                return self.job(r["id"])
        return None

    def heartbeat(self, jid: str, owner: str, lease_s: float) -> bool:
        """Extend the lease; returns True when the job has been asked to cancel."""
        with self.store.tx() as db:
            db.execute("UPDATE jobs SET lease_until=? WHERE id=? AND lease_owner=?", (time.time() + lease_s, jid, owner))
            r = db.execute("SELECT cancel FROM jobs WHERE id=?", (jid,)).fetchone()
        return bool(r and r[0])

    def recover(self) -> list[str]:
        """Jobs whose worker died (lease expired): running ones go back to the queue (finished stages stay done),
        cancel-requested ones are cancelled."""
        t, back = time.time(), []
        with self.store.tx() as db:
            for r in db.execute("SELECT id, state FROM jobs WHERE state IN ('running', 'cancel_requested') AND (lease_until IS NULL OR lease_until < ?)", (t,)).fetchall():
                new = "cancelled" if r["state"] == "cancel_requested" else "queued"
                db.execute("UPDATE jobs SET state=?, lease_owner=NULL, lease_until=NULL, updated=? WHERE id=?", (new, now(), r["id"]))
                db.execute("UPDATE job_stages SET status='pending' WHERE job=? AND status='running'", (r["id"],))
                self._event(db, r["id"], "state", f"{new}: the worker stopped (lease expired); " + ("resuming from the last checkpoint" if new == "queued" else "cancel completed"))
                back.append(r["id"])
        return back

    def cancel(self, jid: str, actor: str = "cli") -> str:
        j = self.job(jid)
        if j["state"] in ("queued", "waiting_for_input", "waiting_for_resources"):
            self.set_state(jid, "cancelled", f"by {actor}", cancel=1)
            return "cancelled"
        if j["state"] == "running":
            self.set_state(jid, "cancel_requested", f"by {actor}; stops at the next stage boundary", cancel=1)
            return "cancel_requested"
        return j["state"]

    # ---------------- stages
    def stage_start(self, jid: str, name: str) -> None:
        with self.store.tx() as db:
            db.execute("UPDATE job_stages SET status='running', started=COALESCE(started, ?) WHERE job=? AND name=?", (time.time(), jid, name))
            db.execute("UPDATE jobs SET stage=?, updated=? WHERE id=?", (name, now(), jid))
            self._event(db, jid, "stage", f"started {name}", name)

    def stage_done(self, jid: str, name: str, checkpoint: dict) -> None:
        with self.store.tx() as db:
            db.execute("UPDATE job_stages SET status='done', checkpoint=?, finished=? WHERE job=? AND name=?", (json.dumps(checkpoint), time.time(), jid, name))
            self._event(db, jid, "stage", f"finished {name}", name)

    def story(self, jid: str, stage: str, message: str) -> None:
        with self.store.tx() as db:
            db.execute("UPDATE job_stages SET story=? WHERE job=? AND name=?", (message, jid, stage))
            self._event(db, jid, "story", message, stage)

    def preview(self, jid: str, stage: str, path: str, label: str) -> None:
        with self.store.tx() as db:
            self._event(db, jid, "preview", label, stage, str(path))

    # ---------------- decisions
    def decide(self, jid: str, did: str, question: str, options: list[str], default: str | None, blocking: bool, stage: str | None = None) -> dict:
        with self.store.tx() as db:
            db.execute("INSERT OR IGNORE INTO decisions (job, id, stage, question, options, default_choice, blocking, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (jid, did, stage, question, json.dumps(options), default, int(bool(blocking)), time.time()))
        return next(d for d in self.decisions(jid) if d["id"] == did)

    def decisions(self, jid: str) -> list[dict]:
        out = []
        for r in self.store.q("SELECT * FROM decisions WHERE job=? ORDER BY created", (jid,)):
            d = dict(r)
            d["options"], d["blocking"] = json.loads(d["options"]), bool(d["blocking"])
            out.append(d)
        return out

    def answer(self, jid: str, did: str, choice: str, actor: str = "cli") -> dict:
        d = next((x for x in self.decisions(jid) if x["id"] == did), None)
        if d is None:
            raise JobError(f"job {jid} has no decision {did!r}")
        if choice not in d["options"]:
            raise JobError(f"choose one of {', '.join(d['options'])}")
        with self.store.tx() as db:
            db.execute("UPDATE decisions SET answer=?, answered_by=?, answered=? WHERE job=? AND id=?", (choice, actor, time.time(), jid, did))
            self._event(db, jid, "decision", f"{did}: {choice} (by {actor})")
            db.execute("UPDATE jobs SET state='queued', blocker=NULL, updated=? WHERE id=? AND state='waiting_for_input'", (now(), jid))
        return next(x for x in self.decisions(jid) if x["id"] == did)

    # ---------------- spend (links to the B0 ledger; the ledger stays the money authority)
    def spend_open(self, jid: str, stage: str, idem_key: str, estimate: float, ledger: str, hold_id: str, provider: str = "") -> str:
        sid = new_id("spd")
        t = time.time()
        with self.store.tx() as db:
            db.execute("INSERT INTO spend (id, job, stage, ledger, hold_id, idem_key, provider, estimate, state, created, updated) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)", (sid, jid, stage, ledger, hold_id, idem_key, provider, estimate, t, t))
        return sid

    def spend_update(self, sid: str, **fields) -> None:
        allowed = {"state", "usd", "request", "provider"}
        if set(fields) - allowed:
            raise JobError(f"spend fields are {allowed}")
        sets = ", ".join(f"{k}=?" for k in fields)
        with self.store.tx() as db:
            db.execute(f"UPDATE spend SET {sets}, updated=? WHERE id=?",  # noqa: S608  # nosec B608: keys checked against `allowed`
                       (*[json.dumps(v) if k == "request" else v for k, v in fields.items()], time.time(), sid))

    def spend(self, jid: str, stage: str | None = None) -> list[dict]:
        rows = self.store.q("SELECT * FROM spend WHERE job=? ORDER BY created", (jid,))
        out = []
        for r in rows:
            if stage is not None and r["stage"] != stage:
                continue
            d = dict(r)
            d["request"] = _j(d["request"])
            out.append(d)
        return out

    # ---------------- checks and outputs
    def add_check(self, jid: str, rev: int, requirement: str, scope: str, status: str, severity: str = "required", evidence=None, policy=None) -> None:
        if status not in ("pass", "fail", "skipped", "needs_review") or severity not in ("required", "advisory"):
            raise JobError("check status is pass, fail, skipped or needs_review; severity required or advisory")
        j = self.job(jid)
        with self.store.tx() as db:
            db.execute("INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (new_id("chk"), jid, j["project"], rev, requirement, scope, status, severity, json.dumps(evidence), json.dumps(policy), time.time()))

    def checks(self, jid: str) -> list[dict]:
        out = []
        for r in self.store.q("SELECT * FROM checks WHERE job=? ORDER BY created", (jid,)):
            d = dict(r)
            d["evidence"], d["policy"] = _j(d["evidence"]), _j(d["policy"])
            out.append(d)
        return out

    def add_output(self, jid: str, kind: str, path: str, sha256: str | None, size: int | None) -> None:
        with self.store.tx() as db:
            db.execute("INSERT OR REPLACE INTO outputs VALUES (?, ?, ?, ?, ?)", (jid, kind, str(path), sha256, size))

    def outputs(self, jid: str) -> list[dict]:
        return [dict(r) for r in self.store.q("SELECT * FROM outputs WHERE job=? ORDER BY kind, path", (jid,))]

    def job_dir(self, jid: str) -> str:
        j = self.job(jid)
        slug = self.store.project(j["project"])["slug"]
        d = self.store.project_dir(slug) / "jobs" / jid
        d.mkdir(parents=True, exist_ok=True)
        return os.fspath(d)
