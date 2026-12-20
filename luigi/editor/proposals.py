"""The agent's side of the review app's pending-change path (B5 `review_proposals`).

A change an agent makes in an edit run is written exactly as a direct fix from the review page is: applied as the next
revision, marked as the one open change, and shown in the app's compare view, where only a person accepts or rejects
it. A later change by the same agent folds into its own open change (the waiting revision is taken back and one
revision with everything is put in its place), so there is never more than one thing to decide. An agent never writes
over a change a person has waiting, and no agent tool accepts a change.
"""
from __future__ import annotations

import copy
import json

from ..jobs.store import LIVE, Jobs
from ..project.ids import is_id, new_id
from ..project.service import Service
from ..project.store import now

DIRECT = "Small fix applied directly:"  # the reason every directly applied batch starts with (the review app marks those rows)


class ProposalOpen(RuntimeError):
    def __init__(self, message: str, proposal: dict):
        super().__init__(message)
        self.proposal = proposal


def _prop(r) -> dict:
    d = dict(r)
    d["notes"], d["actor"] = json.loads(d["notes"] or "[]"), json.loads(d["actor"] or "{}")
    return d


def open_proposal(store, pid: str) -> dict | None:
    r = store.q1("SELECT * FROM review_proposals WHERE project=? AND state='open' ORDER BY created DESC", (pid,))
    return _prop(r) if r else None


def get(store, prid: str) -> dict | None:
    r = store.q1("SELECT * FROM review_proposals WHERE id=?", (prid,))
    return _prop(r) if r else None


def same_actor(a: dict, b: dict) -> bool:
    return (a.get("kind"), a.get("name")) == (b.get("kind"), b.get("name"))


def is_own(store, p: dict | None, run: dict | None, actor: dict, key: str | None, head: int) -> bool:
    """Whether an open change is this caller's own to fold into: it is the change of the run the caller holds (the run's
    key, see loop.holds), it still carries the caller's name (a person's fix folded into it makes it the person's), and
    nothing has been written on top of it. A client name alone never makes a change one's own."""
    from . import loop

    return bool(p and run and run.get("proposal") == p["id"] and same_actor(p["actor"], actor) and loop.holds(run, actor, key) and p["new_rev"] == head)


def propose(store, pid: str, head: int, ops: list[dict], summary: str, notes: list[str], actor: dict, own: bool = False, replace: bool = False) -> dict:
    """Apply `ops` as the open change. When a change is already open it must be the caller's `own` (is_own): the new ops
    fold into it, or with `replace` stand in for it (a second draft). Call inside the caller's transaction.
    Returns {proposal, revision, sha256, batch, diff, affected, folded, revisions}."""
    svc = Service(store)
    notes = [n for n in notes if is_id(n, "nte")]
    open_p = open_proposal(store, pid)
    if open_p is not None and not own:
        raise ProposalOpen("a change is waiting for the person's answer in the review app", open_p)
    t, made, base_rev, all_ops, all_notes = now(), [], head, copy.deepcopy(ops), notes
    with store.tx() as db:
        if open_p is not None:
            old = store.batch(open_p["batch"])
            fold = {"kind": "system", "name": f"fold of {actor.get('name') or actor.get('kind')}'s open change"}
            back = svc.undo(pid, open_p["batch"], head, fold, "Folded into a newer change")
            made.append(back["revision"])
            db.execute("UPDATE review_proposals SET state='superseded', updated=? WHERE id=?", (t, open_p["id"]))
            db.execute("UPDATE review_notes SET state='open', proposal=NULL, updated=? WHERE proposal=? AND state='proposed'", (t, open_p["id"]))
            head, base_rev = back["revision"], open_p["base_rev"]
            if not replace:                            # a replaced draft's edits are gone, so the notes they answered are open again
                all_ops = copy.deepcopy(old["ops"]) + all_ops
                all_notes = sorted(set(open_p["notes"]) | set(notes))
        r = svc.apply(pid, head, all_ops, actor, summary)
        made.append(r["revision"])
        prid = new_id("prp")
        db.execute("INSERT INTO review_proposals VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, NULL, ?, ?)",
                   (prid, pid, base_rev, r["revision"], r["batch"], summary, json.dumps(all_notes), json.dumps(actor), t, t))
        for n in all_notes:
            db.execute("UPDATE review_notes SET state='proposed', proposal=?, updated=? WHERE id=? AND project=? AND state='open'", (prid, t, n, pid))
    if open_p is not None and open_p.get("job"):
        jobs = Jobs(store)
        try:
            if jobs.job(open_p["job"])["state"] in LIVE:
                jobs.cancel(open_p["job"], f"{actor.get('kind')}:{actor.get('name')}")   # the render of the older, smaller change is no longer wanted
        except Exception:  # noqa: BLE001, S110  # nosec B110 (a finished or missing job needs no cancel)
            pass
    return {"proposal": prid, "revision": r["revision"], "sha256": r["sha256"], "batch": r["batch"], "diff": r["diff"], "affected": r["affected"],
            "folded": open_p is not None, "revisions": made, "base_revision": base_rev}


def attach_job(store, prid: str, jid: str) -> None:
    with store.tx() as db:
        db.execute("UPDATE review_proposals SET job=?, updated=? WHERE id=?", (jid, now(), prid))


def render_of(store, pid: str, rev: int) -> dict | None:
    """The finished render of this exact content (by the revision's hash, as the review app matches it)."""
    from pathlib import Path

    row = store.q1("SELECT sha256 FROM revisions WHERE project=? AND rev=?", (pid, int(rev)))
    if row is None:
        return None
    for r in store.q("SELECT id, outputs FROM jobs WHERE project=? AND kind='render' AND state='completed' AND input_sha=? ORDER BY created DESC", (pid, row["sha256"])):
        out = json.loads(r["outputs"] or "{}")
        pick = next((p for k, p in (out.get("masters") or {}).items() if "h264" in k.lower() or str(p).endswith("_h264.mp4")), None)
        if pick and Path(pick).is_file():
            return {"job": r["id"], "path": pick, "outputs": out}
    return None
