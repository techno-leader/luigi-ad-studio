"""Approval in the chat (B4 follow-up, changed by Ravindra on 2 Dec 2026: "find a way to take permissions in chat only").

For a client that shows MCP form elicitation to the person and gives the model no way to answer it (Claude Code), a tool
call that needs approval returns an InputRequiredResult (protocol 2026-07-28) instead of `approval_required`. The
client draws a form that shows what will run, the revision, what leaves the Mac, and the expected cost against the
limit. The person approves this change once, approves routine work for 12 hours, or declines. The client then retries
the same call with the answer and the `requestState` Luigi sent.

The answer only counts when:
- the requestState is sealed by this server process (HMAC-SHA256 with a per-process secret), unexpired (10 minutes),
  unused, and names this client, this tool, these exact arguments, and the pending request with its plan hash;
- the response comes under the request's own key, with action "accept" and one of the offered choices.
Anything else is ignored: the person is asked again. Nothing in tool arguments can approve.

Clients that cannot draw such a prompt (Claude Desktop today, Codex whose approvals may go to a reviewer model) fall
back to the approval page Luigi opens itself (panel_host.py). See docs/SECURITY.md for what this trusts.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time

from . import activity, approvals
from .api import canonical_sha

TTL_S = 600.0
QUICK_S = 2.0  # an answer faster than this was probably not typed by a person (a configured hook, for example)
ONCE = "Approve this change once"
ROUTINE = "Approve routine work for 12 hours: edits, previews and adding footage on this project, no spending (renders are not included)"
DECLINE = "Decline"
CHOICES = {ONCE: "exact", ROUTINE: "routine", DECLINE: "decline"}
CHAT_CLIENTS = {"claude-code"}  # exact names of clients known to show elicitation to the person only (see the B4 decisions)
ROUTINE_JOBS = ["ingest", "preview"]  # a chat routine grant never covers renders or spending (PR 29 review, item 1)


def routine_ok(req: dict) -> bool:
    """The 12 hour choice is offered only when the request itself is routine: routine edit families, previews or ingest,
    and no expected spend. It then grants exactly that scope and nothing from the request beyond it."""
    a = req["actions"]
    return (set(a.get("ops", [])) <= set(approvals.ROUTINE_OPS) and set(a.get("jobs", [])) <= set(ROUTINE_JOBS)
            and float(a.get("expected_usd", 0) or 0) == 0.0 and not a.get("hosted"))


def client_can_prompt(client_name: str, caps) -> bool:
    if (client_name or "").strip().lower() not in CHAT_CLIENTS:  # exact match, never a substring
        return False
    el = getattr(caps, "elicitation", None) if caps else None
    if el is None:
        return False
    return getattr(el, "form", None) is not None or getattr(el, "url", None) is None  # bare {} means form


class Sealer:
    """Seals and opens requestState for one server process. A state is used once."""

    def __init__(self, secret: bytes | None = None):
        self._key = secret or os.urandom(32)
        self.started = time.time()
        self._used: set[str] = set()
        self._lock = threading.Lock()

    def seal(self, body: dict) -> str:
        raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        mac = hmac.new(self._key, raw, hashlib.sha256).hexdigest()
        return base64.urlsafe_b64encode(raw).decode() + "." + mac

    def open(self, state: str | None) -> dict | None:
        if not isinstance(state, str) or "." not in state or len(state) > 4096 or not state.isascii():
            return None  # hmac.compare_digest raises on non-ASCII text (follow-up, M5)
        b64, mac = state.rsplit(".", 1)
        try:
            raw = base64.urlsafe_b64decode(b64.encode())
        except (ValueError, TypeError):
            return None
        if not hmac.compare_digest(hmac.new(self._key, raw, hashlib.sha256).hexdigest(), mac):
            return None
        body = json.loads(raw)
        if time.time() > float(body.get("exp", 0)):
            return None
        return body

    def spend(self, state: str) -> bool:
        with self._lock:
            if state in self._used:
                return False
            self._used.add(state)
            return True


def page_confirmed(store, project: str, since: float) -> bool:
    """Has a person confirmed an approval for this project on the page (unflagged) since this server started? The chat's
    12 hour choice needs that first, so a client hook alone can never start a routine grant (PR 29 review 2)."""
    for r in store.q("SELECT args FROM tool_calls WHERE tool='approve_approval' AND client='person (web panel)' AND project=? AND t>=?",
                     (project, since)):
        if not (json.loads(r["args"] or "{}").get("flags")):
            return True
    return False


def offer_routine(store, req: dict, since: float) -> bool:
    return routine_ok(req) and page_confirmed(store, req["project"], since)


def form_text(req: dict, routine: bool = False) -> str:
    """What the person reads before answering."""
    a = req["actions"]
    what = approvals.will_run(req)
    lines = [f"Will run: {what}", f"On revision {req['base_rev']}", f"Data: {approvals.data_text(req)}", f"Cost: {approvals.cost_text(req)}"]
    files = (a.get("detail") or {}).get("files") or []
    if files:
        lines.append("Files: " + "; ".join(f["path"] for f in files[:20]) + (f" and {len(files) - 20} more" if len(files) > 20 else ""))
    for c in (a.get("detail") or {}).get("confirm") or []:          # Luigi's own: something the person confirms by approving
        lines.append(f"Check: {c}")
    note = " ".join(str(req["summary"]).split())[:300]  # the agent's words: one line, after Luigi's own facts
    lines.append(f'Agent\'s note (written by the agent, not checked by Luigi): "{note}"')
    if routine:
        lines.append("If you choose routine work: for 12 hours, Luigi may make edits on this project (clips, captions, titles, graphics, "
                     "effects, sound and timing), make previews and add footage, without asking again. Spend limit USD 0.00. "
                     "Renders are not included and always ask.")
    return "\n".join(lines)


def prompt(sealer: Sealer, req: dict, tool: str, args: dict, client: str, store=None):
    """The InputRequiredResult that asks the person, bound to this request, tool, arguments and client."""
    import mcp_types as types

    routine = store is not None and offer_routine(store, req, sealer.started)
    state = sealer.seal({"apr": req["id"], "plan": req.get("plan_sha"), "tool": tool, "args": canonical_sha(args), "client": client,
                         "issued": time.time(), "exp": time.time() + TTL_S})
    params = types.ElicitRequestFormParams(message=form_text(req, routine), requested_schema={
        "type": "object", "properties": {"decision": {"type": "string", "title": "Your answer",
                                                       "enum": [ONCE, ROUTINE, DECLINE] if routine else [ONCE, DECLINE]}},
        "required": ["decision"]})
    return types.InputRequiredResult(input_requests={f"approve_{req['id']}": types.ElicitRequest(params=params)}, request_state=state)


def answer(store, sealer: Sealer, tool: str, args: dict, client: str, responses, state) -> dict | None:
    """Apply a person's in-chat answer. Returns None when there is nothing valid to apply (ask again), else
    {"granted": bool, "approval": ..., "flags": [...]}."""
    body = sealer.open(state)
    if not body or body.get("tool") != tool or body.get("client") != client or body.get("args") != canonical_sha(args):
        return None
    req = approvals.get(store, body["apr"])
    if req is None or req["status"] != "pending" or req.get("plan_sha") != body.get("plan"):
        return None
    resp = (responses or {}).get(f"approve_{req['id']}")
    action = getattr(resp, "action", None) if resp is not None else None
    content = getattr(resp, "content", None) or {}
    if action is None and isinstance(resp, dict):
        action, content = resp.get("action"), resp.get("content") or {}
    if action not in ("accept", "decline", "cancel") or not sealer.spend(state):
        return None
    latency = time.time() - float(body["issued"])
    origin = {"auth": "chat prompt", "client": client, "latency_s": round(latency, 2)}
    choice = CHOICES.get((content or {}).get("decision")) if action == "accept" else "decline"
    if choice is None or (choice == "routine" and not offer_routine(store, req, sealer.started)):
        return None
    if choice == "routine" and latency < QUICK_S:  # possibly a hook: no 12 hour grant; the person answers on the page
        return {"granted": False, "fallback": True, "approval": req, "flags": ["answered within 2 s, possibly an automatic hook"]}
    by = f"chat prompt ({client})"  # the app that drew the question, not proof of a person (PR 29 review 3)
    try:
        if choice == "decline":
            out = approvals.decline(store, req["id"], by, by)
            rec = activity.record_answer(store, out, "decline", origin, req["created"])
            return {"granted": False, "approval": out, "flags": rec["flags"]}
        routine = choice == "routine"
        out = approvals.grant(store, req["id"], by, by, 0.0 if routine else None, approvals.DEFAULT_HOURS,
                              approvals.ROUTINE_OPS if routine else [], ROUTINE_JOBS if routine else [], exact=not routine)
    except ValueError:  # answered on the page meanwhile: nothing to apply
        return None
    rec = activity.record_answer(store, out, "approve", origin, req["created"])
    return {"granted": True, "approval": out, "flags": rec["flags"]}
