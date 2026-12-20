"""The worker: claims queued jobs with a lease and a heartbeat, runs their stages in order and checkpoints each one.

A killed worker loses nothing durable: its lease expires, `recover()` puts the job back in the queue, and the next
worker skips every stage already done. An interrupted stage runs again, and the capability cache turns its finished
sub-steps into hits.

Paid calls go through `ctx.ledger()`, a wrapper of the B0 ledger that writes a spend row (the intent) when it
reserves, before anything is submitted. On resume, a stage that left an unresolved spend row is not re-run blindly:
the engine may poll the provider by the stored request id (`Engine.poll`); if it cannot, the job stops in
`outcome_unknown` with the ledger hold still counted, until a person reconciles it (`luigi job reconcile`).

B2: each job runs under an execution policy pinned when it first starts; a production job starts with the readiness
preflight; every stage runs with a `Resources` hook (luigi.resources.scheduler) that plans each capability call, holds
the GPU lease, checks the memory and disk floors and records what leaves the device. A pause for resources goes to
`waiting_for_resources` with a visible blocker; a worker requeues the job when it clears. A watchdog stops the running
stage's ML process at the hard memory or disk floor; the finished stages stay done.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import socket
import threading
import time
import traceback
from pathlib import Path

from .. import safety
from ..ledger import Ledger
from ..project.store import Store
from .store import Jobs


class Cancelled(Exception):
    pass


class WaitForInput(Exception):
    def __init__(self, decision: str):
        self.decision = decision
        super().__init__(f"waiting for decision {decision}")


class OutcomeUnknown(Exception):
    pass


class Engine:
    """One job kind. Subclasses name the stages and run them; each stage returns a JSON checkpoint."""

    kind = ""

    def stages(self, options: dict) -> list[str]:
        raise NotImplementedError

    def run_stage(self, name: str, ctx: Ctx) -> dict:
        raise NotImplementedError

    def poll(self, spend_row: dict, ctx: Ctx) -> dict | None:
        """Ask the provider about a paid call that was submitted before a restart. Return {"usd": .., ...} when its
        result was collected, None when it cannot be known (the job then goes to outcome_unknown)."""
        return None

    def finish(self, ctx: Ctx) -> dict:
        """Outputs and readiness once every stage is done: {"outputs": {...}, "ready": bool}."""
        return {"outputs": ctx.checkpoints, "ready": True}


ENGINES = {"render": "luigi.jobs.render:RenderEngine", "legacy_film": "luigi.jobs.legacy:FilmEngine",
           "ingest": "luigi.jobs.ingest:IngestEngine", "preview": "luigi.jobs.ingest:PreviewEngine",
           "look": "luigi.jobs.look:LookEngine"}        # B6.5: a look test, a few seconds in two or three treatments


def engine_for(kind: str) -> Engine:
    extra = dict(x.split("=", 1) for x in os.environ.get("LUIGI_JOB_ENGINES", "").split(",") if "=" in x)
    ref = extra.get(kind) or ENGINES.get(kind)
    if not ref:
        raise KeyError(f"no job engine for kind {kind!r}")
    mod, _, attr = ref.partition(":")
    return getattr(importlib.import_module(mod), attr)()


class JobLedger:
    """The B0 ledger, with every reservation linked to the job stage that made it (a spend row written first)."""

    def __init__(self, ledger: Ledger, jobs: Jobs, jid: str, stage: str):
        self.ledger, self.jobs, self.jid, self.stage = ledger, jobs, jid, stage
        self._rows: dict[str, str] = {}

    def __getattr__(self, name):
        return getattr(self.ledger, name)

    def reserve(self, usd: float, item: str = "") -> str:
        aid = (self.jobs.job(self.jid)["options"] or {}).get("approval")
        if aid:  # B4: a job an agent started never spends past the person's approval, whatever the project budget allows
            from ..agent import approvals
            from ..ledger import BudgetExceeded

            # check and reserve in one IMMEDIATE transaction, so concurrent jobs under one approval cannot together pass
            # its limit (review 3, item 7)
            with self.jobs.store.tx():
                a = approvals.get(self.jobs.store, aid)
                why = approvals.usable(a)
                if why:
                    raise BudgetExceeded(f"{why}; no paid call is made under it. Ask the person for a new approval.")
                used = approvals.spent(self.jobs.store, aid)
                if used + float(usd) > float(a["max_spend_usd"]) + 1e-9:
                    raise BudgetExceeded(f"approval {aid} allows USD {float(a['max_spend_usd']):.2f} of engine spend; "
                                         f"USD {used:.2f} is used and this call needs USD {float(usd):.2f}. Ask the person for a new approval.")
                return self._reserve(usd, item)
        return self._reserve(usd, item)

    def _reserve(self, usd: float, item: str) -> str:
        rid = self.ledger.reserve(usd, item)
        key = item.split(" ", 1)[1] if " " in item else item
        self._rows[rid] = self.jobs.spend_open(self.jid, self.stage, key or rid, usd, str(self.ledger.path), rid, provider=item.split(" ", 1)[0])
        return rid

    def submitted(self, rid: str, request: dict) -> None:
        """Record the provider's request id (or status URL) as soon as it is known, so a restart can poll it."""
        self.jobs.spend_update(self._rows[rid], request=request, state="submitted")

    def settle(self, ref, item: str, usd: float, provider: str = "", model: str = "", note: str = "") -> None:
        self.ledger.settle(ref, item, usd, provider=provider, model=model, note=note)
        if ref in self._rows:
            self.jobs.spend_update(self._rows[ref], state="settled", usd=float(usd))

    def release(self, ref) -> None:
        self.ledger.release(ref)
        if ref in self._rows:
            self.jobs.spend_update(self._rows[ref], state="released", usd=0.0)


class Ctx:
    """What a stage sees: the job, its pinned revision, earlier checkpoints, and ways to report progress."""

    def __init__(self, worker: Worker, job: dict, stage: str, checkpoints: dict):
        self.worker, self.job, self.stage, self.checkpoints = worker, job, stage, checkpoints
        self.store, self.jobs = worker.store, worker.jobs
        self.id = job["id"]
        self.options = job["options"]
        rev = self.store.revision(job["project"], job["input_rev"])
        if rev["sha256"] != job["input_sha"]:
            raise RuntimeError(f"revision {job['input_rev']} no longer matches the hash the job was submitted with")
        self.doc, self.revision, self.sha256 = rev["doc"], rev["rev"], rev["sha256"]
        self.project = self.store.project(job["project"])
        self.dir = Path(self.jobs.job_dir(self.id))

    def story(self, message: str) -> None:
        self.jobs.story(self.id, self.stage, safety.redact(message))

    def preview(self, path, label: str) -> None:
        self.jobs.preview(self.id, self.stage, str(path), label)

    def decide(self, did: str, question: str, options: list[str], default: str | None = None, blocking: bool = False) -> str | None:
        """Post a decision. Non-blocking: returns the answer if there is one, else the default (the job carries on).
        Blocking: returns the answer, or stops the job in waiting_for_input until it is answered."""
        d = self.jobs.decide(self.id, did, question, options, default, blocking, self.stage)
        if d["answer"] is not None:
            return d["answer"]
        if blocking:
            raise WaitForInput(did)
        return default

    def check_cancel(self) -> None:
        if self.jobs.job(self.id)["cancel"]:
            raise Cancelled()

    def ledger(self) -> JobLedger:
        path = self.store.project_dir(self.project["slug"]) / "ledger.jsonl"
        budget = float(self.options.get("budget_usd", self.doc.get("recipe", {}).get("budget_usd") or 20.0))
        return JobLedger(Ledger(path, budget), self.jobs, self.id, self.stage)


PREFLIGHT_KINDS = ("render", "preview")


class Worker:
    def __init__(self, store: Store, owner: str | None = None, lease_s: float = 20.0, log=print):
        self.store, self.jobs = store, Jobs(store)
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}"
        self.lease_s = float(lease_s)
        self.log = log
        self.alive_file = store.dir / "workers" / f"{os.getpid()}.json"

    # ---------------- presence (so the CLI can tell whether a worker is running)
    def _beat(self) -> None:
        self.alive_file.parent.mkdir(parents=True, exist_ok=True)
        self.alive_file.write_text(json.dumps({"pid": os.getpid(), "owner": self.owner, "t": time.time()}), encoding="utf-8")

    @staticmethod
    def running(store: Store, fresh_s: float = 15.0) -> list[dict]:
        out = []
        for f in (store.dir / "workers").glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if time.time() - float(d.get("t", 0)) < fresh_s:
                out.append(d)
        return out

    # ---------------- the loop
    def run_once(self) -> str | None:
        """Recover jobs from dead workers, then run one queued job to a stop. Returns its id (None if the queue was empty)."""
        self._beat()
        self.jobs.recover()
        from ..resources import scheduler

        scheduler.wake(self.store)
        job = self.jobs.claim(self.owner, self.lease_s)
        if job is None:
            return None
        self.execute(job)
        return job["id"]

    def run(self, idle_exit_s: float | None = None, poll_s: float = 0.5) -> None:
        idle_since = time.time()
        try:
            while True:
                if self.run_once():
                    idle_since = time.time()
                elif idle_exit_s is not None and time.time() - idle_since > idle_exit_s:
                    return
                else:
                    self._beat()
                    time.sleep(poll_s)
        finally:
            self.alive_file.unlink(missing_ok=True)

    def execute(self, job: dict) -> None:
        jid = job["id"]
        eng = engine_for(job["kind"])
        stop = threading.Event()
        cancel_flag = threading.Event()

        from .. import net
        from ..edit.contract import RESOURCES
        from ..resources import policy as rpolicy
        from ..resources import scheduler

        hard: dict = {}
        holder = f"{self.owner}:{jid}"
        scheduler.release(self.store, job=jid)  # leases a dead attempt of this job left behind

        def heartbeat():
            while not stop.wait(self.lease_s / 3):
                try:
                    if self.jobs.heartbeat(jid, self.owner, self.lease_s):
                        cancel_flag.set()
                    self._beat()
                    scheduler.renew(self.store, holder)
                except Exception as e:  # noqa: BLE001 (a missed beat only shortens the lease)
                    self.log(f"heartbeat missed: {e}")

        def watchdog():
            disk = float(job["options"].get("disk_estimate_gb", scheduler.DEFAULT_JOB_DISK_GB))
            while not stop.wait(2.0):
                try:
                    b = scheduler.floors(self.store, disk, hard=True)
                except Exception:  # noqa: BLE001 (a failed reading never stops a job)
                    b = None
                if b and not hard:
                    hard["blocker"] = b
                    scheduler.stop_children()
        hb = threading.Thread(target=heartbeat, daemon=True)
        hb.start()
        wd = threading.Thread(target=watchdog, daemon=True)
        wd.start()
        checkpoints: dict = {}
        stage = None
        try:
            job = self.jobs.job(jid)
            first = Ctx(self, job, "preflight", checkpoints)
            pol = rpolicy.resolve(self.store.root, first.doc, job["options"])
            if job["options"].get("execution_policy") != pol:
                self.jobs.pin_option(jid, "execution_policy", pol, f"execution policy pinned: {rpolicy.LABELS[pol]}")
                job = self.jobs.job(jid)
            if job["kind"] in PREFLIGHT_KINDS and not job["options"].get("preflight_done"):
                from ..resources import preflight

                rep = preflight.for_job(self.store, self.jobs, job, first.doc, pol)
                self.jobs.pin_option(jid, "preflight_done", True, preflight.one_line(rep))
                job = self.jobs.job(jid)
            for s in self.jobs.stages(jid):
                stage = s["name"]
                if s["status"] == "done":
                    checkpoints[stage] = s["checkpoint"] or {}
                    continue
                ctx = Ctx(self, self.jobs.job(jid), stage, checkpoints)
                ctx.check_cancel()
                self._check_approval(ctx.job)
                b = scheduler.floors(self.store, float(job["options"].get("disk_estimate_gb", scheduler.DEFAULT_JOB_DISK_GB)))
                if b:
                    raise scheduler.Blocked(b)
                self._resolve_spend(eng, ctx)
                res = scheduler.Resources(self.store, self.jobs, ctx.job, stage, holder, pol, preview=bool(job["options"].get("preview")), log=self.log)
                t1, t2 = RESOURCES.set(res), net.EGRESS.set(res.guard)
                try:
                    self.jobs.stage_start(jid, stage)
                    checkpoints[stage] = eng.run_stage(stage, ctx) or {}
                finally:
                    RESOURCES.reset(t1)
                    net.EGRESS.reset(t2)
                self.jobs.stage_done(jid, stage, checkpoints[stage])
                hard.clear()  # the stage finished anyway; the next stage's floor check decides whether to pause
            ctx = Ctx(self, self.jobs.job(jid), stage or "finish", checkpoints)
            ctx.check_cancel()
            fin = eng.finish(ctx)
            ready, why = bool(fin.get("ready")), "ready"
            if not ready:
                why = "finished, but not ready: a required check failed"
            missing = self.jobs.job(jid)["options"].get("protection_missing")
            if ready and missing:
                ready, why = False, f"finished, but not ready: required protection checks did not run here ({', '.join(missing)})"
            self.jobs.set_state(jid, "completed", why, outputs=fin.get("outputs"), ready=int(ready), lease_owner=None, lease_until=None)
        except scheduler.Blocked as e:
            self._pause(jid, stage, e.blocker)
        except scheduler.AskUser as e:
            self._pending(jid, stage)
            self._release_unsent(jid)
            self.jobs.decide(jid, e.did, e.question, e.options, None, True, stage)
            self.jobs.set_blocker(jid, e.blocker)
            self.jobs.set_state(jid, "waiting_for_input", f"decision {e.did}", lease_owner=None, lease_until=None)
        except Cancelled:
            self._pending(jid, stage)
            charged = [r for r in self.jobs.spend(jid) if r["state"] in ("reserved", "submitted", "settled")]
            msg = "stopped at a stage boundary" + (f"; {len(charged)} paid call(s) were already submitted (see luigi job status)" if charged else "")
            self.jobs.set_state(jid, "cancelled", msg, lease_owner=None, lease_until=None)
        except WaitForInput as e:
            self._pending(jid, stage)
            self.jobs.set_state(jid, "waiting_for_input", f"decision {e.decision}", lease_owner=None, lease_until=None)
        except OutcomeUnknown as e:
            self._pending(jid, stage)
            self.jobs.set_state(jid, "outcome_unknown", str(e), lease_owner=None, lease_until=None)
        except Exception as e:  # noqa: BLE001 (any stage failure ends the job as failed, with the reason)
            if hard:  # the watchdog stopped the stage's ML process: a pause, not a failure
                self._pause(jid, stage, hard["blocker"])
                return
            self._pending(jid, stage)
            self.jobs.set_state(jid, "failed", safety.redact(e)[:300], error=safety.redact(traceback.format_exc(limit=4))[-2000:],
                                lease_owner=None, lease_until=None)
        finally:
            stop.set()
            hb.join(timeout=2)
            scheduler.release(self.store, holder=holder)

    def _check_approval(self, job: dict) -> None:
        """Before each stage: a tightened policy pauses the job; a job an agent started stops once its approval is revoked or
        expired (B4 review 2, item 5)."""
        from ..resources import policy as rpolicy
        from ..resources.scheduler import Blocked

        pinned = (job["options"] or {}).get("execution_policy")
        if pinned:  # a policy tightened after the job was queued applies from the next stage (review 2, follow-up G)
            now_pol = rpolicy.resolve(self.store.root, self.store.revision(job["project"])["doc"], None)
            if rpolicy.stricter(pinned, now_pol) != pinned:
                raise Blocked({"kind": "policy", "message": f"this job was started under {rpolicy.LABELS[pinned]}, and the policy is now "
                               f"{rpolicy.LABELS[now_pol]}.", "clears": "Cancel it and start it again under the current policy, or set the policy back.",
                               "check": {"kind": "policy", "project": job["project"], "pinned": pinned}})
        aid = (job["options"] or {}).get("approval")
        if not aid:
            return
        from ..agent import approvals

        why = approvals.usable(approvals.get(self.store, aid))
        if why:
            self.jobs.set_state(job["id"], "cancel_requested", f"{why}; stopping at this stage boundary", cancel=1)
            raise Cancelled()

    def _pause(self, jid: str, stage: str | None, blocker: dict) -> None:
        self._pending(jid, stage)
        self.jobs.set_blocker(jid, blocker)
        self.jobs.set_state(jid, "waiting_for_resources", blocker["message"], lease_owner=None, lease_until=None)

    def _release_unsent(self, jid: str) -> None:
        """Before waiting for a yes on hosted work: holds reserved for calls that were refused before sending are dropped
        (the guard refuses the first send, so no request of this job ever left; submitted rows are kept)."""
        for row in self.jobs.spend(jid):
            if row["state"] == "reserved" and not row["request"]:
                if row["ledger"]:
                    with contextlib.suppress(Exception):
                        Ledger(row["ledger"], 1e9).release(row["hold_id"])
                self.jobs.spend_update(row["id"], state="released", usd=0.0)

    def _pending(self, jid: str, stage: str | None) -> None:
        if stage:
            with self.store.tx() as db:
                db.execute("UPDATE job_stages SET status='pending' WHERE job=? AND name=? AND status='running'", (jid, stage))

    def _resolve_spend(self, eng: Engine, ctx: Ctx) -> None:
        """Before (re)running a stage: any paid call it reserved and never settled was cut off by a restart."""
        for row in ctx.jobs.spend(ctx.id, ctx.stage):
            if row["state"] not in ("reserved", "submitted"):
                continue
            got = eng.poll(row, ctx) if row["request"] else None
            led = Ledger(row["ledger"], 1e9) if row["ledger"] else None
            if got is not None:
                if led is not None:
                    led.settle(row["hold_id"], f"{row['provider']} (collected after restart)", float(got.get("usd", row["estimate"])))
                ctx.jobs.spend_update(row["id"], state="settled", usd=float(got.get("usd", row["estimate"])))
                ctx.story(f"collected a paid result submitted before the restart ({row['provider']})")
                continue
            ctx.jobs.spend_update(row["id"], state="unknown")
            raise OutcomeUnknown(f"stage {ctx.stage}: a paid call ({row['provider']}, about USD {row['estimate']:.2f}) was submitted before the "
                                 f"worker stopped and its result cannot be confirmed. It was not resubmitted; the hold stays on the ledger. "
                                 f"Check the provider, then run: luigi job reconcile {ctx.id} --charged USD (or --not-charged)")


def reconcile(store: Store, jid: str, charged_usd: float | None, actor: str = "human") -> dict:
    """After a person checked the provider: settle (charged) or release (not charged) every unknown paid call of the job,
    then queue it again. The stage then runs again; if it was charged and the result was lost, it is paid again."""
    jobs = Jobs(store)
    j = jobs.job(jid)
    if j["state"] != "outcome_unknown":
        raise ValueError(f"job {jid} is {j['state']}, not outcome_unknown")
    done = []
    for row in jobs.spend(jid):
        if row["state"] != "unknown":
            continue
        led = Ledger(row["ledger"], 1e9)
        if charged_usd is not None:
            led.settle(row["hold_id"], f"{row['provider']} (reconciled by {actor})", float(charged_usd), note=f"job {jid}")
            jobs.spend_update(row["id"], state="settled", usd=float(charged_usd))
        else:
            led.release(row["hold_id"])
            jobs.spend_update(row["id"], state="released", usd=0.0)
        done.append(row["id"])
    jobs.set_state(jid, "queued", f"reconciled by {actor} ({f'charged USD {charged_usd:.2f}' if charged_usd is not None else 'not charged'})")
    return {"job": jid, "reconciled": done}
