"""The project's spend limit for paid steps of the edit run (B6, Ravindra's decision of 2 Dec 2026).

A project has one limit in US dollars, USD 0 until a person sets it. Every paid step an edit run takes (today: the
"watch" step, a hosted model looking at frames) reserves its estimated cost against that limit before it runs and
records what it really cost afterwards. When a step would go over, it does not run; the agent may ask for more with a
reason, and only a person grants or refuses that, on the review page or at the terminal. No agent can change the limit.

This is separate from, and inside, B4's approval: the approval's spend limit bounds the engine's jobs; this bounds the
edit run's own paid steps. Engine spend of the project's jobs is shown next to it, not added to it.
"""
from __future__ import annotations

import json
import time

from ..project.ids import new_id

DEFAULT_LIMIT_USD = 0.0
MAX_REQUEST_USD = 100.0  # a single request for more may not ask for more than this


class Over(Exception):
    def __init__(self, limit: float, spent: float, estimate: float):
        super().__init__(f"USD {estimate:.2f} would take the project to USD {spent + estimate:.2f} of its USD {limit:.2f} spend limit")
        self.limit, self.spent, self.estimate = limit, spent, estimate


# A paid provider is off for every project until a person turns it on for that project (at the terminal: `luigi editor
# spend <project> --provider-on <name>`). No tool turns one on, a spend limit alone does not, and an approval does not.
def providers_on(store, pid: str) -> list[str]:
    return sorted(r["provider"] for r in store.q("SELECT provider FROM editor_paid_providers WHERE project=?", (pid,)))


def turn_on(store, pid: str, provider: str, by: str) -> None:
    if not str(by).startswith("human:"):
        raise ValueError("only a person turns a paid provider on")
    with store.tx() as db:
        db.execute("INSERT OR REPLACE INTO editor_paid_providers VALUES (?, ?, ?, ?)", (pid, str(provider), by, time.time()))


def turn_off(store, pid: str, provider: str) -> None:
    with store.tx() as db:
        db.execute("DELETE FROM editor_paid_providers WHERE project=? AND provider=?", (pid, str(provider)))


def limit(store, pid: str) -> float:
    r = store.q1("SELECT limit_usd FROM editor_spend_limits WHERE project=?", (pid,))
    return float(r["limit_usd"]) if r else DEFAULT_LIMIT_USD


def set_limit(store, pid: str, usd: float, by: str) -> float:
    usd = round(max(0.0, float(usd)), 2)
    with store.tx() as db:
        db.execute("INSERT INTO editor_spend_limits VALUES (?, ?, ?, ?) ON CONFLICT(project) DO UPDATE SET limit_usd=excluded.limit_usd, set_by=excluded.set_by, "
                   "updated=excluded.updated", (pid, usd, by, time.time()))
    return usd


def spent(store, pid: str, run: str | None = None) -> float:
    """What the project's paid steps have cost: settled amounts, plus the estimate of any step still running."""
    rows = store.q("SELECT state, usd, estimate_usd, run FROM editor_spend WHERE project=?", (pid,))
    return round(sum((float(r["usd"] or 0) if r["state"] == "settled" else float(r["estimate_usd"]) if r["state"] == "reserved" else 0.0)
                     for r in rows if run is None or r["run"] == run), 4)


def reserve(store, pid: str, run: str | None, what: str, provider: str, model: str, estimate_usd: float, detail: dict | None = None) -> str:
    """Hold the estimate against the limit, or raise Over. Checked and written in one transaction."""
    sid = new_id("esp")
    with store.tx() as db:
        lim, now = limit(store, pid), spent(store, pid)
        if now + float(estimate_usd) > lim + 1e-9:
            raise Over(lim, now, float(estimate_usd))
        db.execute("INSERT INTO editor_spend VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 'reserved', ?, ?)",
                   (sid, pid, run, what, provider, model, float(estimate_usd), json.dumps(detail or {}), time.time()))
    return sid


def settle(store, sid: str, usd: float, detail: dict | None = None) -> None:
    with store.tx() as db:
        db.execute("UPDATE editor_spend SET state='settled', usd=?, detail=COALESCE(?, detail) WHERE id=?", (round(float(usd), 6), json.dumps(detail) if detail else None, sid))


def fail(store, sid: str, why: str = "") -> None:
    """The step did not run (or failed before it was billed): its hold is released."""
    from ..agent.redact import text as redact_text

    with store.tx() as db:                             # the reason is kept for the person; a key or token in an error text is not
        db.execute("UPDATE editor_spend SET state='failed', usd=0, detail=? WHERE id=? AND state='reserved'", (json.dumps({"why": redact_text(str(why))[:300]}), sid))


def entries(store, pid: str) -> list[dict]:
    return [dict(r) | {"detail": json.loads(r["detail"] or "{}")} for r in store.q("SELECT * FROM editor_spend WHERE project=? ORDER BY t", (pid,))]


def request(store, pid: str, run: str | None, amount_usd: float, reason: str, by: str) -> dict:
    """Ask a person to raise the limit by an amount. One pending request per project. A request never changes once it
    exists: asking for something different (amount, reason or asker) withdraws the old request and makes a new one under
    a new id, so an answer the person gives to what they saw cannot land on something else."""
    amount, reason = round(float(amount_usd), 2), str(reason)[:500]
    if not 0 < amount <= MAX_REQUEST_USD:              # also refuses nan
        raise ValueError(f"ask for more than USD 0 and at most USD {MAX_REQUEST_USD:.0f}")
    with store.tx() as db:
        have = store.q1("SELECT * FROM editor_spend_requests WHERE project=? AND state='pending'", (pid,))
        if have and (float(have["amount_usd"]), have["reason"], have["requested_by"]) == (amount, reason, by):
            return dict(have)
        if have:
            db.execute("UPDATE editor_spend_requests SET state='withdrawn', decided_by=?, decided=? WHERE id=? AND state='pending'", (f"replaced by a new request from {by}", time.time(), have["id"]))
        rid = new_id("erq")
        db.execute("INSERT INTO editor_spend_requests VALUES (?, ?, ?, ?, ?, 'pending', ?, NULL, ?, NULL)", (rid, pid, run, amount, reason, by, time.time()))
    return dict(store.q1("SELECT * FROM editor_spend_requests WHERE id=?", (rid,)))


def requests(store, pid: str, state: str | None = "pending") -> list[dict]:
    return [dict(r) for r in store.q("SELECT * FROM editor_spend_requests WHERE project=? ORDER BY created", (pid,)) if state is None or r["state"] == state]


def decide(store, rid: str, grant: bool, by: str, amount_usd: float | None = None) -> dict:
    """A person's answer. Granting raises the project's limit by the amount asked for, which must be the amount the
    person was shown (`amount_usd`, sent back by the page): a grant with no amount, or another amount, is refused."""
    with store.tx() as db:
        r = store.q1("SELECT * FROM editor_spend_requests WHERE id=? AND state='pending'", (rid,))
        if r is None:
            raise ValueError(f"no pending spend request {rid}")
        if grant and (amount_usd is None or abs(float(amount_usd) - float(r["amount_usd"])) > 0.004):
            raise ValueError("the amount granted is not the amount this request asks for")
        n = db.execute("UPDATE editor_spend_requests SET state=?, decided_by=?, decided=? WHERE id=? AND state='pending'",
                       ("granted" if grant else "refused", by, time.time(), rid)).rowcount
        if grant and n:
            set_limit(store, r["project"], limit(store, r["project"]) + float(r["amount_usd"]), by)
    return dict(store.q1("SELECT * FROM editor_spend_requests WHERE id=?", (rid,)))


def view(store, pid: str, run: str | None = None) -> dict:
    lim, used = limit(store, pid), spent(store, pid)
    return {"limit_usd": lim, "spent_usd": used, "left_usd": round(max(0.0, lim - used), 4), "this_run_usd": spent(store, pid, run) if run else None,
            "pending_request": next(({k: r[k] for k in ("id", "amount_usd", "reason", "requested_by")} for r in requests(store, pid)), None),
            "paid_providers_on": providers_on(store, pid),
            "note": "Set by a person per project (USD 0 until they do). An agent can ask for more with request_spend; only a person grants it. "
                    "A paid provider is off until a person turns it on for the project."}
