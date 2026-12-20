"""Agent activity in plain words (B4.6, Decision D6 as answered: an activity and approvals panel, no chat).

One reader for `luigi agent log` and the web panel: each tool call with who made it, what it read and wrote, the job,
approval, evidence, cost and what left the device; the approval requests waiting for a person; the jobs agents
started; and a summary of what was sent off this Mac.
"""
from __future__ import annotations

import json
import time

from . import approvals

TOOL_WORDS = {"get_project": "read the project", "list_capabilities": "read what Luigi can do", "read_timeline": "read the timeline",
              "search_media": "searched the footage", "propose_edit": "proposed a change", "apply_edit_batch": "changed the edit",
              "undo_edit_batch": "undid a change", "create_project": "created a project", "ingest_assets": "added footage",
              "estimate_job": "asked for an estimate", "preview": "started a preview", "start_render": "started a render",
              "get_job": "checked a job", "approve_approval": "approved a request", "decline_approval": "declined a request",
              "revoke_approval": "revoked an approval", "answer_decision_terminal": "answered a job's question in a terminal",
              "set_policy_terminal": "changed the execution policy in a terminal", "answer_job_decision": "answered a job's question", "cancel_job": "cancelled a job",
              "run_checks": "ran the checks", "get_deliverables": "fetched the finished files",
              "interpret_brief": "read the brief", "start_edit_run": "started an edit run", "get_edit_run": "checked the edit run",
              "answer_question": "recorded an answer it says you gave in chat (not confirmed by you)",
              "answer_question_card": "answered a question with the chat card's buttons", "answer_question_prompt": "answered a question in the chat form", "select_material": "looked for lines and shots", "draft_blueprint": "drafted a plan for the cut",
              "check_blueprint": "checked a plan for the cut", "propose_change": "proposed a change", "inspect_revision": "inspected the cut",
              "apply_small_fix": "applied a small fix directly", "request_spend": "asked for a higher spend limit", "get_frames": "looked at frames of the cut",
              "watch_revision": "had a paid model look at frames of the cut", "list_feedback": "read your notes", "list_preferences": "read your preferences", "record_preference": "recorded or suggested a preference"}
ERROR_WORDS = {"needs_decision": "is waiting for your answer to a question", "proposal_open": "is waiting for you to accept or reject a change",
               "loop_limit": "stopped at its limit", "outside_feedback_scope": "refused: it went beyond what your note points at",
               "approval_required": "needs your approval", "stale_revision": "refused: the project had changed",
               "budget_exceeded": "refused: over the spend limit", "outside_scope": "refused: outside what it may open",
               "policy_refused": "refused by the execution policy", "missing_file": "a source file is missing",
               "invalid_ops": "refused: the change was not valid", "protected": "refused: protected by a constraint",
               "job_not_finished": "the job was still running", "not_ready": "finished, but a required check failed"}


def _slugs(store) -> dict[str, str]:
    return {p["id"]: p["slug"] for p in store.projects()}


def calls(store, project: str | None = None, limit: int = 200, refused_only: bool = False, collapse_polls: bool = True) -> list[dict]:
    """Newest first. Repeated get_job polls of one job collapse into one row with a count."""
    pid = store.project(project)["id"] if project else None
    slugs = _slugs(store)
    rows = [dict(r) for r in store.q("SELECT * FROM tool_calls ORDER BY t DESC LIMIT ?", (max(1, min(limit * 4, 4000)),))]
    out: list[dict] = []
    for r in rows:
        if pid and r["project"] != pid:
            continue
        if refused_only and r["outcome"] == "ok":
            continue
        if collapse_polls and r["tool"] == "get_job" and out and out[-1]["tool"] == "get_job" and out[-1]["job"] == r["job"] and r["outcome"] == "ok":
            out[-1]["count"] += 1
            out[-1]["first_t"] = r["t"]
            continue
        words = TOOL_WORDS.get(r["tool"], r["tool"])
        what = r["summary"] or ""
        ev = json.loads(r["evidence"]) if r["evidence"] else []
        eg = json.loads(r["egress"]) if r["egress"] else []
        out.append({"id": r["id"], "t": r["t"], "first_t": r["t"], "client": r["client"], "tool": r["tool"], "words": words, "detail": what,
                    "ok": r["outcome"] == "ok", "error": r["error"], "error_words": ERROR_WORDS.get(r["error"] or "", r["error"] or ""),
                    "project": slugs.get(r["project"] or "", None), "rev_read": r["rev_read"], "rev_written": r["rev_written"], "batch": r["batch"],
                    "job": r["job"], "approval": r["approval"], "evidence": ev, "sends": len(eg), "cost_usd": r["cost_usd"], "ms": r["ms"], "count": 1})
        if len(out) >= limit:
            break
    return out


def line(c: dict) -> str:
    """One call as a sentence, for the terminal."""
    when = time.strftime("%d %b %H:%M:%S", time.localtime(c["t"]))
    revs = f" r{c['rev_read']}" + (f" -> r{c['rev_written']}" if c["rev_written"] else "") if c["rev_read"] else ""
    bits = [f"{when}  {c['client']}: {c['tool']}{revs}" + (f" (x{c['count']})" if c["count"] > 1 else ""),
            "ok" if c["ok"] else f"refused ({c['error']})"]
    if c["detail"]:
        bits.append(c["detail"])
    if c["job"]:
        bits.append(f"job {c['job']}")
    if c["approval"]:
        bits.append(f"approval {c['approval']}")
    if c["evidence"]:
        bits.append("cites " + ", ".join(c["evidence"]))
    if c["sends"]:
        bits.append(f"{c['sends']} send(s) to the agent")
    if c["cost_usd"]:
        bits.append(f"USD {c['cost_usd']:.2f}")
    return " | ".join(bits)


def pending(store) -> list[dict]:
    slugs = _slugs(store)
    out = []
    for a in approvals.listing(store, status="pending"):
        extra = sorted(set(a["actions"].get("ops", [])) - set(approvals.ROUTINE_OPS))
        out.append({**_approval_view(a, slugs), "describe": approvals.describe(a), "extra_kinds": extra})
    return out


def _approval_view(a: dict, slugs: dict) -> dict:
    by = a.get("requested_by") or {}
    return {"id": a["id"], "project": slugs.get(a["project"], a["project"]), "status": a["status"], "summary": a["summary"],
            "requested_by": by.get("name") or by.get("kind") or "agent", "base_rev": a["base_rev"], "revs": a["revs"],
            "ops": a["actions"].get("ops", []), "jobs": a["actions"].get("jobs", []), "data_flow": a["data_flow"],
            "plan": a["actions"].get("detail"), "exact": bool(a["actions"].get("exact")), "exact_only": approvals.exact_only(a),
            "max_spend_usd": a["max_spend_usd"], "expected_usd": a["actions"].get("expected_usd", 0.0), "created": a["created"], "decided": a.get("decided"), "granted_by": a.get("granted_by"),
            "via": a.get("via"), "expires": a.get("expires"), "data": approvals.data_text(a), "cost": approvals.cost_text(a)}


def recent_approvals(store, limit: int = 20) -> list[dict]:
    """Answered requests, newest first: every live grant (so it can always be revoked, however many newer requests wait;
    PR 32 review), then the latest other answers up to `limit`."""
    import time

    slugs = _slugs(store)
    live = store.q("SELECT * FROM approvals WHERE status='granted' AND (expires IS NULL OR expires > ?)", (time.time(),))
    rest = store.q("SELECT * FROM approvals WHERE status != 'pending' ORDER BY created DESC LIMIT ?", (limit,))
    rows = {r["id"]: approvals._row(r) for r in [*rest, *live]}
    out = []
    for a in sorted(rows.values(), key=lambda a: a["created"], reverse=True):
        out.append({**_approval_view(a, slugs), "spent_usd": approvals.spent(store, a["id"]) if a["status"] == "granted" else None,
                    "origin": answer_origin(store, a["id"])})
    return out


def agent_jobs(store, limit: int = 20) -> list[dict]:
    from ..jobs.store import Jobs

    jobs, slugs, out = Jobs(store), _slugs(store), []
    for r in store.q("SELECT id, project, kind, state, input_rev, ready, options, created FROM jobs ORDER BY created DESC LIMIT 200"):
        if not (json.loads(r["options"] or "{}")).get("approval"):
            continue
        st = jobs.status(r["id"])
        out.append({"job": r["id"], "project": slugs.get(r["project"]), "kind": r["kind"], "state": r["state"], "revision": r["input_rev"],
                    "ready": None if r["ready"] is None else bool(r["ready"]), "story": st["story"], "elapsed_s": st["elapsed_s"],
                    "error": (st["error"] or "")[:200], "left_device": st["left_device"]["summary"], "decisions": len(st["decisions_waiting"])})
        if len(out) >= limit:
            break
    return out


def sent_to_agents(store) -> list[dict]:
    rows = store.q("SELECT host, COUNT(*) n, SUM(bytes) b, MAX(t) last FROM egress WHERE host LIKE 'agent:%' GROUP BY host ORDER BY last DESC")
    return [{"to": r["host"].split(":", 1)[1], "sends": r["n"], "bytes": int(r["b"] or 0), "last": r["last"]} for r in rows]


def snapshot(store, project: str | None = None, limit: int = 150, refused_only: bool = False) -> dict:
    recent = recent_approvals(store)
    flagged = [x for x in recent if x["status"] in ("granted", "used") and (x.get("origin") or {}).get("flags")]
    return {"routine": approvals.routine_text(), "flagged": [{"id": x["id"], "project": x["project"], "summary": x["summary"],
                                                              "flags": x["origin"]["flags"], "by": x["origin"]["by"]} for x in flagged],
            "pending": pending(store), "calls": calls(store, project, limit, refused_only), "approvals": recent,
            "jobs": agent_jobs(store), "sent": sent_to_agents(store), "projects": [p["slug"] for p in store.projects()], "now": time.time()}


# ---------------------------------------------------------------- answers and local actions (review 3, items 1 and 8)
QUICK_S = 5.0  # a grant this soon after the request was not plausibly read by a person


def record_local(store, client: str, tool: str, summary: str, project: str | None = None, job: str | None = None,
                 approval: str | None = None, args: dict | None = None, ok: bool = True) -> str:
    """A visible activity entry for something done outside the MCP tools (the panel, a terminal)."""
    from ..project.ids import new_id
    from . import redact

    cid = new_id("tcl")
    with store.tx() as db:
        db.execute("INSERT INTO tool_calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (cid, time.time(), client, None, tool, json.dumps(redact.deep(args or {}), default=str), project, None, None, None, job, None,
                    approval, None, None, None, "ok" if ok else "error", None, redact.secrets_only(summary)[:1000], 0))
    return cid


def record_answer(store, a: dict, action: str, origin: dict, requested_at: float) -> dict:
    """Keep how an approval answer was made. A grant is flagged "not confirmed by a person" when it did not come from a
    browser session opened with the one-time link, when the studio was started without a browser, or when it came within
    QUICK_S seconds of the request. Flagged grants still count (a shell-capable agent can always act as the user); the
    flag makes them visible."""
    if origin.get("auth") == "chat card":  # the Approve button on the Claude Desktop card (Ravindra's choice, 2 Dec 2026)
        fast = float(origin.get("latency_s", 99)) < 2.0  # the chat prompt's rule, timed from the nonce's issue (PR 29 review 3)
        why = ["pressed within 2 s of the card appearing, possibly not by a person"] if fast else []
        confirmed = not why
        who = "chat card, Claude Desktop"  # the origin, never proof of a person
    elif origin.get("auth") == "chat prompt":  # the client drew the question for the person (2 Dec 2026)
        fast = float(origin.get("latency_s", 99)) < 2.0
        why = ["answered within 2 s of the prompt, possibly by an automatic hook rather than a person"] if fast else []
        confirmed = not why
        who = f"person (chat prompt, {origin.get('client', 'client')})" if confirmed else f"automatic answer? (chat prompt, {origin.get('client', 'client')})"
    else:
        quick = time.time() - float(requested_at or 0) < QUICK_S
        why = [w for w, bad in (("made with the raw token, not a browser session", origin.get("auth") != "browser session"),
                                ("the studio was started without a browser", bool(origin.get("serve_no_browser"))),
                                (f"answered within {QUICK_S:.0f} s of the request", quick)) if bad]
        confirmed = not why
        who = "person (web panel)" if confirmed else "local shell (not confirmed by a person)"
    summary = f"{action} {a['id']}: {a['summary']}" + ("" if confirmed else " | NOT CONFIRMED BY A PERSON: " + "; ".join(why))
    record_local(store, who, f"{action}_approval", summary, project=a["project"], approval=a["id"], args={"origin": origin, "flags": why})
    return {"confirmed": confirmed, "flags": why}


def answer_origin(store, aid: str) -> dict | None:
    r = store.q1("SELECT client, args, t FROM tool_calls WHERE approval=? AND tool IN ('approve_approval', 'decline_approval', 'revoke_approval') "
                 "ORDER BY t DESC", (aid,))
    if r is None:
        return None
    d = json.loads(r["args"] or "{}")
    return {"by": r["client"], "flags": d.get("flags", []), "auth": (d.get("origin") or {}).get("auth")}
