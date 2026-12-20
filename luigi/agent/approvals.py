"""Scope and authorization (B4.5, Decision D7): a person's yes to a bounded plan.

An approval is bound to
- the project and the revision it was given against, plus the revisions its own batches made (`revs`): if anyone else
  changes the project in between, the plan was approved against a project that no longer exists, so the next agent
  write asks again;
- the action kinds it covers (operation families such as `item.*`, and job kinds such as `render`);
- the data flow (the execution policy its jobs are pinned to);
- the money: engine spend of its jobs is capped at `max_spend_usd` (Decision D8: USD 5 unless the person sets it),
  inside the project budget the B0 ledger enforces.

Only a person grants one: on Luigi's approval page (which Luigi opens in the browser itself), or in the chat where the
client asks the person directly (docs/SECURITY.md, "Approvals in the chat"); no command grants one. An agent's tool call
can only create a pending request. This is enforced for agents that reach Luigi only over MCP. An agent with a shell on
this Mac, running as the same user, can reach the database and the panel itself: for it, approvals are a guardrail and an
audit trail, not a security boundary (docs/SECURITY.md, "Agents and approvals").
"""
from __future__ import annotations

import fnmatch
import json
import time
from pathlib import Path

from ..project.ids import new_id

DEFAULT_MAX_SPEND_USD = 5.0  # Decision D8
DEFAULT_HOURS = 12.0
NEVER_BY_FAMILY = {"constraint.remove"}  # covered only when named explicitly
STATES = ("pending", "granted", "declined", "revoked", "used")
# What a grant adds unless the person picks "only what was asked" (exact). Shown in full before every grant.
ROUTINE_OPS = ["item.*", "timeline.*", "effect.*", "caption.*", "captions.*", "title.*", "motion.*", "sound.*", "sfx.*"]
ROUTINE_JOBS = ["ingest", "preview", "render"]


def routine_text() -> str:
    return ("routine local edits (" + ", ".join(o.replace(".*", "") for o in ROUTINE_OPS) + ") and " + ", ".join(ROUTINE_JOBS) +
            " jobs on this project")


def family(op_name: str) -> str:
    if op_name in NEVER_BY_FAMILY:
        return op_name
    return op_name.split(".", 1)[0] + ".*"


def _row(r) -> dict:
    d = dict(r)
    for k in ("revs", "actions", "requested_by"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def get(store, aid: str) -> dict | None:
    r = store.q1("SELECT * FROM approvals WHERE id=?", (aid,))
    return _row(r) if r else None


def listing(store, project: str | None = None, status: str | None = None) -> list[dict]:
    """Requests, newest first. Pending and granted rows are read in full (the page, "Decline all", the cap and find_cover
    must see every one, however old); other listings show the latest 200 (PR 29 follow-up, M1)."""
    q = "SELECT * FROM approvals WHERE (? IS NULL OR project=?) AND (? IS NULL OR status=?) ORDER BY created DESC"
    if status in ("pending", "granted"):
        rows = store.q(q, (project, project, status, status))
    else:
        rows = store.q(q + " LIMIT 200", (project, project, status, status))
    return [_row(r) for r in rows]


def covers(a: dict, head: int, ops: set[str], job: str | None, now: float | None = None, plan_sha: str | None = None) -> list[str]:
    """Why approval `a` does not cover this action (empty list: it does). An exact grant covers only the plan it was asked
    for (its sha256), once."""
    why = []
    t = now or time.time()
    if a["actions"].get("exact") and (a.get("plan_sha") is None or plan_sha != a["plan_sha"]):
        why.append(f"approval {a['id']} was for one specific change, not this one")
    if a["status"] != "granted":
        why.append(f"approval {a['id']} is {a['status']}")
    if a.get("expires") and t > a["expires"]:
        why.append(f"approval {a['id']} expired")
    if head not in a["revs"]:
        why.append(f"the project changed since approval {a['id']} (it covers revisions {a['revs']}, the head is {head})")
    pats = a["actions"].get("ops", [])
    for op in sorted(ops):
        if not any(fnmatch.fnmatchcase(op, p) and (op not in NEVER_BY_FAMILY or p == op) for p in pats):
            why.append(f"operation {op} is not in approval {a['id']}")
    if job and job not in a["actions"].get("jobs", []):
        why.append(f"a {job} job is not in approval {a['id']}")
    return why


def find_cover(store, project: str, head: int, ops: set[str], job: str | None = None, plan_sha: str | None = None) -> tuple[dict | None, list[str]]:
    """The newest granted approval that covers this action, else (None, reasons from the newest granted one)."""
    best_why: list[str] = ["no approval has been granted for this project"]
    for a in listing(store, project, "granted"):
        why = covers(a, head, ops, job, plan_sha=plan_sha)
        if not why:
            return a, []
        if best_why and best_why[0].startswith("no approval"):
            best_why = why
    return None, best_why


def request(store, project: str, head: int, ops: set[str], job: str | None, summary: str, requested_by: dict, data_flow: str,
            max_spend_usd: float = DEFAULT_MAX_SPEND_USD, plan_sha: str | None = None, detail: dict | None = None,
            expected_usd: float = 0.0, hosted: list[str] | None = None, ceiling_usd: float | None = None,
            sends: dict | None = None, project_limit: dict | None = None) -> dict:
    """A pending request a person can approve. A pending request is reused only for the same project, head, actions, data
    flow and plan (sha256), so the person never approves one summary while another plan is applied."""
    from .redact import secrets_only

    summary = secrets_only(summary)
    actions = {"ops": sorted({family(o) for o in ops}), "jobs": [job] if job else []}
    actions["expected_usd"] = round(float(expected_usd), 4)  # what this request is expected to cost; the cap is separate
    if hosted:
        actions["hosted"] = sorted(set(hosted))  # capabilities this plan would run on a provider
    if ceiling_usd is not None:
        actions["ceiling_usd"] = round(float(ceiling_usd), 4)  # the most this exact plan can cost (a priced hosted call)
    if sends:
        actions["sends"] = {"what": str(sends["what"]), "to": str(sends["to"])}  # what leaves this Mac and to whom, in Luigi's words
    if project_limit:
        actions["project_limit"] = {"usd": round(float(project_limit["usd"]), 2), "used": round(float(project_limit["used"]), 2)}  # B6.5: the limit a paid step is charged to
    if detail:
        actions["detail"] = detail  # the complete plan the person sees (for ingest: every file), not only the summary
    for r in listing(store, project, "pending"):
        if (r["base_rev"] == head and r["actions"] == actions and r["data_flow"] == data_flow and r.get("plan_sha") == plan_sha
                and _who(r.get("requested_by")) == _who(requested_by)):  # never another client's request (follow-up, M3)
            return r
    _throttle(store, project, requested_by)
    aid = new_id("apr")
    with store.tx() as db:
        db.execute("INSERT INTO approvals (id, project, status, base_rev, revs, actions, plan_sha, data_flow, max_spend_usd, requested_by, summary, created) "
                   "VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (aid, project, head, json.dumps([head]), json.dumps(actions), plan_sha, data_flow, float(max_spend_usd),
                    json.dumps(requested_by), summary[:500], time.time()))
    return get(store, aid)


DECLINE_COOLDOWN_S = 60.0  # after a person says no, an agent waits this long before asking anything new on the project
MAX_PENDING = 20           # requests one client has waiting on one project; more is an agent asking in a loop (reviews 3 and 4)


class Throttled(ValueError):
    def __init__(self, message: str, retry_after_s: float):
        super().__init__(message)
        self.retry_after_s = retry_after_s


def client_label(name) -> str:
    """A client's self-declared name, safe inside Luigi's own facts: printable letters, digits and . _ - only, at most 40
    characters, and marked as the client's own claim (PR 29 review 4)."""
    import re as _re

    clean = _re.sub(r"[^A-Za-z0-9._ -]", "", str(name or ""))[:40].strip() or "unnamed"
    return f'a client that calls itself "{clean}"'


def _who(requested_by) -> str:
    d = requested_by if isinstance(requested_by, dict) else json.loads(requested_by or "{}")
    return str(d.get("name") or d.get("kind") or "agent")


def _throttle(store, project: str, requested_by: dict) -> None:
    """Refuse a new request from this client right after a decline of one of its own requests on the project, or when it
    already has too many waiting, so a model cannot re-ask in a loop (each new request is a new card with a fresh nonce).
    Keyed on client and project: one client's declines and junk never block another client (PR 29 review 4)."""
    now, who = time.time(), _who(requested_by)
    mine = [r for r in store.q("SELECT status, decided, requested_by FROM approvals WHERE project=? AND (status='pending' OR "
                               "(status='declined' AND decided>?))", (project, now - DECLINE_COOLDOWN_S)) if _who(r["requested_by"]) == who]
    last = max((float(r["decided"] or 0) for r in mine if r["status"] == "declined"), default=0.0)
    if now - last < DECLINE_COOLDOWN_S:
        raise Throttled(f"the person declined a request from {who} on this project {now - last:.0f} s ago", round(DECLINE_COOLDOWN_S - (now - last), 1))
    n = sum(1 for r in mine if r["status"] == "pending")
    if n >= MAX_PENDING:
        raise Throttled(f"{n} requests from {who} are already waiting on this project", 60.0)


def decline_waiting(store, project: str, requester: str, by: str, via: str) -> list[str]:
    """The page's one action for junk: decline every request still waiting from one client on one project."""
    out = []
    for r in listing(store, project, "pending"):
        if _who(r.get("requested_by")) == requester:
            try:
                decline(store, r["id"], by, via)
                out.append(r["id"])
            except ValueError:
                pass
    return out


def grant(store, aid: str, by: str, via: str, max_spend_usd: float | None = None, hours: float = DEFAULT_HOURS,
          extra_ops: list[str] | None = None, extra_jobs: list[str] | None = None, exact: bool = False) -> dict:
    """A person's yes. `by` must name a person; agents never call this (the MCP server has no tool for it). `exact` binds
    the grant to the requested plan (its sha256) and nothing else, for one use."""
    a = get(store, aid)
    if a is None:
        raise KeyError(f"no approval request {aid}")
    if a["status"] != "pending":
        raise ValueError(f"approval {aid} is already {a['status']}")
    actions = a["actions"]
    if exact:
        actions["exact"] = True
    else:
        actions["ops"] = sorted(set(actions["ops"]) | set(extra_ops or []))
        actions["jobs"] = sorted(set(actions["jobs"]) | set(extra_jobs or []))
    return _grant_row(store, aid, by, via, actions, float(a["max_spend_usd"] if max_spend_usd is None else max_spend_usd), hours)


def _grant_row(store, aid: str, by: str, via: str, actions: dict, max_spend_usd: float, hours: float) -> dict:
    """Write a grant only over a request that is still pending, so a chat answer racing a decline on the page can never
    override the decline (PR 29 review 2)."""
    with store.tx() as db:
        n = db.execute("UPDATE approvals SET status='granted', granted_by=?, via=?, decided=?, expires=?, actions=?, max_spend_usd=? "
                       "WHERE id=? AND status='pending'",
                       (by, via, time.time(), time.time() + hours * 3600, json.dumps(actions), float(max_spend_usd), aid)).rowcount
    if n != 1:
        raise ValueError(f"approval {aid} was already answered")
    return get(store, aid)


def decline(store, aid: str, by: str, via: str) -> dict:
    """A person's no, only over a request that is still pending: an answer that lost a race raises, so the log never says
    "decline" for a request that was granted (PR 29 review 3)."""
    with store.tx() as db:
        n = db.execute("UPDATE approvals SET status='declined', granted_by=?, via=?, decided=? WHERE id=? AND status='pending'",
                       (by, via, time.time(), aid)).rowcount
    if n != 1:
        raise ValueError(f"approval {aid} was already answered")
    return get(store, aid)


def revoke(store, aid: str, by: str) -> dict:
    """Ends an approval and cancels the live jobs started under it (finished stages and paid results are kept)."""
    from ..jobs.store import LIVE, Jobs

    with store.tx() as db:
        db.execute("UPDATE approvals SET status='revoked', granted_by=?, decided=? WHERE id=?", (by, time.time(), aid))
    jobs = Jobs(store)
    for j in store.q("SELECT id, state, options FROM jobs"):
        if j["state"] in LIVE and (json.loads(j["options"] or "{}")).get("approval") == aid:
            jobs.cancel(j["id"], f"{by} (approval {aid} revoked)")
    return get(store, aid)


def mark_used(store, aid: str) -> None:
    """An exact grant has done its one change."""
    with store.tx() as db:
        db.execute("UPDATE approvals SET status='used' WHERE id=? AND status='granted'", (aid,))


def consume(db, aid: str) -> bool:
    """Use an exact grant, atomically: True for the one caller that flips it from granted to used. Call inside the same
    store.tx() as the change it pays for, so a failed change gives the grant back (review 2, follow-up C)."""
    return db.execute("UPDATE approvals SET status='used' WHERE id=? AND status='granted'", (aid,)).rowcount == 1


def usable(a: dict | None, now: float | None = None) -> str | None:
    """Why a job may not go on under approval `a` (None: it may)."""
    if a is None:
        return "its approval no longer exists"
    if a["status"] not in ("granted", "used"):
        return f"approval {a['id']} was {a['status']}"
    if a.get("expires") and (now or time.time()) > a["expires"]:
        return f"approval {a['id']} expired"
    return None


def extend(store, aid: str, new_rev: int) -> None:
    """A batch made under this approval: its new revision stays covered."""
    with store.tx() as db:
        revs = json.loads(db.execute("SELECT revs FROM approvals WHERE id=?", (aid,)).fetchone()[0])
        if new_rev not in revs:
            revs.append(new_rev)
        db.execute("UPDATE approvals SET revs=? WHERE id=?", (json.dumps(revs), aid))


def spent(store, aid: str) -> float:
    """Engine spend of the jobs started under this approval (settled, plus holds still counted)."""
    total = 0.0
    for j in store.q("SELECT id, options FROM jobs"):
        if (json.loads(j["options"] or "{}")).get("approval") != aid:
            continue
        for s in store.q("SELECT state, usd, estimate FROM spend WHERE job=?", (j["id"],)):
            if s["state"] == "settled":
                total += float(s["usd"] or 0)
            elif s["state"] in ("reserved", "submitted", "unknown"):
                total += float(s["estimate"] or 0)
    return round(total, 4)


def describe(a: dict) -> str:
    acts = ", ".join(a["actions"]["ops"] + [f"{j} job" for j in a["actions"]["jobs"]]) or "nothing"
    if a["actions"].get("exact"):
        acts = "only the change it asked for, once"
    return (f"{a['id']} ({a['status']}): {a['summary']} | covers {acts} from revision {a['base_rev']} | data flow {a['data_flow']} | "
            f"{cost_text(a)}")


def cost_text(a: dict) -> str:
    """Expected cost and the spend limit, said separately, from Luigi's own facts (never the agent's note). "No charge" only
    when nothing hosted or priced is planned; otherwise the plan may spend up to the limit (PR 29 reviews 2 and 3)."""
    acts = a["actions"]
    hosted = acts.get("hosted") or []
    exp = float(acts.get("expected_usd", 0.0) or 0.0)
    ceil = acts.get("ceiling_usd")
    if ceil is not None and acts.get("project_limit"):
        lim = acts["project_limit"]
        return (f"paid: estimate USD {exp:.2f}, at most USD {float(ceil):.2f}, charged to this project's spend limit "
                f"(USD {lim['usd']:.2f}, USD {lim['used']:.2f} used)")
    if ceil is not None:
        return (f"paid: estimate USD {exp:.2f}, at most USD {float(ceil):.2f}, charged to this project's spend limit; "
                f"this approval's limit USD {a['max_spend_usd']:.2f}")
    if hosted:
        return (f"may use hosted steps ({', '.join(hosted)}), which can cost up to the spend limit of USD {a['max_spend_usd']:.2f}"
                + (f"; estimate USD {exp:.2f}" if exp else ""))
    if exp:
        return f"expected cost USD {exp:.2f}; spend limit USD {a['max_spend_usd']:.2f}"
    if acts.get("sends"):
        return "no charge"
    if a.get("data_flow") == "fastest":
        return f"no hosted step is planned; any the fastest policy picks stays inside the spend limit of USD {a['max_spend_usd']:.2f}"
    return "no charge (runs on this Mac)"


FLOW_WORDS = {"local_only": "Nothing leaves this Mac", "local_preferred": "Stays on this Mac unless you say yes to a hosted step",
              "fastest": "Hosted steps may send footage to a provider, inside the limit"}


def data_text(a: dict) -> str:
    """Where the data goes, from Luigi's own facts. A plan that sends something says what, and to whom, in full."""
    s = a["actions"].get("sends")
    if s:
        return f"Leaves this Mac: {s['what']}, sent to {s['to']}"
    if a["actions"].get("hosted"):
        return f"Leaves this Mac: what the hosted steps ({', '.join(a['actions']['hosted'])}) need goes to their provider"
    if _all_local(a) and a.get("data_flow") == "local_preferred":
        return "Stays on this Mac"
    return FLOW_WORDS.get(a["data_flow"], a["data_flow"])


def exact_only(a: dict) -> bool:
    """A request the page grants for this exact change only, whatever its once switch says: a priced call (it has a
    ceiling) and a look test (it renders like a render) are never inside the 12 hour routine grant."""
    act = a.get("actions") or {}
    return act.get("ceiling_usd") is not None or "look" in (act.get("jobs") or [])


def max_cost(a: dict) -> float | None:
    """The most a person is agreeing to spend by approving once: the plan's priced ceiling, else the approval's limit when
    the plan may spend at all, else None (it costs nothing)."""
    acts = a["actions"]
    if acts.get("ceiling_usd") is not None:
        return float(acts["ceiling_usd"])
    if acts.get("hosted") or float(acts.get("expected_usd", 0) or 0) > 0 or (a.get("data_flow") == "fastest" and not acts.get("sends")):
        return float(a["max_spend_usd"])
    return None  # it costs nothing, so the button names no amount (PR 29 review 4)


JOB_WORDS = {"preview": "a preview (540 px)", "render": "a full render (masters and the Premiere package)",
             "ingest": "adding footage and analysing it", "small_fix": "small fixes applied directly, without a proposal",
             "frames": "low-resolution frames shown to the agent (they leave this Mac)", "watch": "a paid look at the render by a hosted model",
             "look": "a look test: one beat rendered in a few caption treatments", "asset_sheet": "asset sheets made by a paid image model",
             "voice_test": "a voice test read by a paid speech model"}
LOCAL_JOBS = {"preview", "ingest", "look"}  # said to run "on this Mac" only when nothing hosted is planned and the policy is not fastest


def _all_local(a: dict) -> bool:
    acts = a["actions"]
    return not acts.get("hosted") and not acts.get("sends") and acts.get("ceiling_usd") is None and a.get("data_flow") != "fastest"


OP_WORDS = {"item": "clips", "caption": "captions", "captions": "captions", "title": "on-screen text", "motion": "graphics", "effect": "effects",
            "sound": "sound", "sfx": "sound effects", "timeline": "timing", "project": "the project's details", "deliverable": "what is delivered",
            "constraint": "what is protected", "recipe": "the recipe", "asset": "footage records"}


def will_run(a: dict) -> str:
    """What a request would do, in words, from its actions (the same text in the chat form, the card and the page)."""
    acts = a["actions"]
    edits = sorted({OP_WORDS.get(o.split(".")[0], o.replace(".*", "")) for o in acts.get("ops", [])})
    local = _all_local(a)
    jobs = [JOB_WORDS.get(j, f"a {j} job") + (" on this Mac" if local and j in LOCAL_JOBS else "") for j in acts.get("jobs", [])]
    if acts.get("hosted"):
        jobs.append("hosted steps: " + ", ".join(acts["hosted"]))
    parts = (["changes to " + ", ".join(edits)] if edits else []) + jobs
    return "; ".join(parts) or "nothing"


def facts(a: dict) -> dict:
    """What a person reads before answering, as short fields (the chat card, the chat prompt, the page)."""
    acts = a["actions"]
    will = will_run(a)
    files = (acts.get("detail") or {}).get("files") or []
    check = " ".join((acts.get("detail") or {}).get("confirm") or []) or None
    return {"summary": " ".join(str(a["summary"]).split())[:300], "will_run": will, "revision": f"{a['base_rev']}", "data": data_text(a), "cost": cost_text(a),
            "check": check,
            "files": (f"{len(files)} files: " + ", ".join(Path(f["path"]).name for f in files[:8]) + (" and more" if len(files) > 8 else "")) if files else None}
