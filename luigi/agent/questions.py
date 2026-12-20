"""Editorial questions answered in the app (3 Dec 2026, after Ravindra's first Claude Desktop test).

`start_edit_run`, `draft_blueprint`, `propose_change` and the plan step can stop on a question only a person answers
("What should the last title say?"), or on an answer an agent relayed from chat that the person has not confirmed.
Before this, the agent asked in chat text and pointed at a page nothing had started. Now:

- Claude Desktop draws the Luigi card with the question and its options as buttons, or, for a relayed answer,
  "Confirm: <answer>" and "Change". The press goes straight to Luigi as the person's answer, under the Approve button's
  safeguards: an app-only tool (`answer_from_card`) offered only to the client named exactly "claude-ai"; a nonce in the
  result's `_meta`, sealed to that question, its options, the relayed answer shown, this client and this server
  process; single use; 10 minutes; failed calls lock that question's button for a minute; a press within 2 s of the
  card appearing is kept only as a relayed answer that still waits for the person's confirmation; every press is
  recorded as "chat card, Claude Desktop".
- Claude Code asks the same in its own form (MCP elicitation), answered by the person; the call then goes on.
- An answer relayed in chat (`answer_question`) is still possible, but it is no longer the main route.

No Luigi question takes free text today (every question has fixed options), so neither the card nor the form shows a
text field. The page link for each question comes from `Api.page` (the review page, started and opened by Luigi).
"""
from __future__ import annotations

import time

from . import activity
from .api import canonical_sha

TTL_S = 600.0
CARD_WHO = "chat card, Claude Desktop"   # the origin, never proof of a person
MAX_SHOWN = 4


def _q(store, qid: str) -> dict | None:
    from ..editor import loop

    r = store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,))
    return loop._q(r) if r else None


def view(api, qid: str) -> dict | None:
    """A question as the card or the form shows it, read fresh from Luigi (never from what the tool result said), or None
    when it is not waiting for the person or not in this server's projects."""
    from ..editor import loop

    q = _q(api.store, qid) if isinstance(qid, str) else None
    if q is None:
        return None
    try:
        proj = api.store.project(q["project"])
    except Exception:  # noqa: BLE001
        return None
    if not api._in_scope(proj):
        return None
    if q["state"] == "open":
        kind = "ask"
    elif loop.relayed(q):
        kind = "confirm"
    else:
        return None
    return {"id": q["id"], "project": proj["slug"], "topic": q["topic"], "question": q["question"], "options": list(q["options"]), "kind": kind,
            "answer": q["answer"] if kind == "confirm" else None, "relayed_by": str(q["via"]).split(":", 1)[1] if kind == "confirm" else None,
            "note": (q.get("context") or {}).get("note"), "needs_person": loop.needs_person(q["topic"])}


def collect(api, out: dict) -> list[dict]:
    """The person-only questions and relayed answers a tool result names, as they stand now."""
    ids: list[str] = []
    data = out.get("data") if isinstance(out.get("data"), dict) else {}
    det = ((out.get("error") or {}).get("details") or {}) if isinstance(out.get("error"), dict) else {}
    for src in (data, det):
        for key in ("questions", "waiting_for_confirmation"):
            for q in src.get(key) or []:
                if isinstance(q, dict) and isinstance(q.get("id"), str):
                    ids.append(q["id"])
    if isinstance(data.get("question"), str):   # answer_question: the answer it just relayed
        ids.append(data["question"])
    views = [v for v in (view(api, i) for i in dict.fromkeys(ids)) if v]
    return views[:MAX_SHOWN]


def seal(sealer, v: dict, client: str) -> str:
    now = time.time()
    return sealer.seal({"kind": "question", "q": v["id"], "mode": v["kind"], "opts": v["options"], "answer": v.get("answer"), "client": client,
                        "issued": now, "exp": now + TTL_S})


def _apply(api, q: dict, action: str, choice: str, by: str, via: str) -> str:
    """Write the person's answer. Returns what happened."""
    from ..editor import loop

    if action == "answer":
        loop.answer(api.store, q["id"], choice, by, via, q["project"])
        return "answered"
    if action == "confirm":
        if via.startswith("relayed:"):        # a fast press does not confirm: the answer keeps waiting for the person
            return "not_confirmed"
        loop.confirm(api.store, q["id"], by, via, answer=choice)   # only the answer the person was shown
        return "confirmed"
    loop.reopen(api.store, q["id"])           # change: the relayed answer is taken back and the person's own is recorded
    loop.answer(api.store, q["id"], choice, by, via, q["project"])
    return "changed"


def _matches(q: dict | None, mode: str, opts: list, answer) -> bool:
    from ..editor import loop

    if q is None or list(q["options"]) != list(opts or []):
        return False
    if mode == "ask":
        return q["state"] == "open"
    return loop.relayed(q) and q["answer"] == answer


def _action(mode: str, action: str, choice: str, opts: list, answer) -> bool:
    if mode == "ask":
        return action == "answer" and choice in opts
    if action == "confirm":
        return choice == answer
    return action == "change" and choice in opts


# ---------------------------------------------------------------- the card's buttons (Claude Desktop)
def press(api, sealer, args: dict) -> dict:
    """The card's answer to a question, or its Confirm / Change on a relayed answer. Writes only with a valid nonce for this
    exact question, from this client, for an answer the card showed, once."""
    from . import card

    key = {"request": args.get("question") if isinstance(args.get("question"), str) else ""}

    def fail(msg: str) -> dict:
        out = card._fail(api, key, msg)
        out["error"]["code"] = "needs_decision"
        return out

    if set(args) != {"question", "nonce", "action", "choice"} or not all(isinstance(args[x], str) for x in args):
        return fail("answer_from_card takes {question, nonce, action, choice}")
    body = sealer.open(args["nonce"])
    valid = bool(body) and body.get("kind") == "question" and body.get("q") == args["question"] and body.get("client") == api.client
    if not valid:
        if card._locked(api, key):
            return {"ok": False, "error": {"code": "needs_decision", "message": "too many failed attempts; answer on Luigi's review page"}}
        return fail("this card's question has expired or does not belong to this question")
    q = _q(api.store, body["q"])
    if q is None or not api._in_scope(api.store.project(q["project"])) or not _matches(q, body.get("mode"), body.get("opts"), body.get("answer")):
        return fail("the question was already answered or changed; ask Claude to call again for a new card")
    if not _action(body["mode"], args["action"], args["choice"], body.get("opts") or [], body.get("answer")):
        return fail("that answer is not one the card showed")
    latency = time.time() - float(body.get("issued") or 0)
    if not sealer.spend(args["nonce"]):
        return fail("this card was already answered")
    fast = latency < card.QUICK_S
    flags = ["pressed within 2 s of the card appearing, possibly not by a person"] if fast else []
    by = "chat card (Claude Desktop)"
    via = f"relayed:{api.client} (card pressed within 2 s)" if fast else f"chat-card:{api.client}"
    try:
        what = _apply(api, q, args["action"], args["choice"], by, via)
    except (ValueError, KeyError):   # answered elsewhere (the page, the terminal) between the check and the write
        return {"ok": False, "error": {"code": "needs_decision", "message": "the question was answered elsewhere meanwhile"}}
    origin = {"auth": "chat card", "client": api.client, "latency_s": round(latency, 2)}
    answer = args["choice"]
    activity.record_local(api.store, CARD_WHO, "answer_question_card",
                          f"{q['question']} {what}: {answer}" + (" | NOT CONFIRMED BY A PERSON: " + "; ".join(flags) if flags else ""),
                          project=q["project"], args={"origin": origin, "flags": flags, "question": q["id"], "action": args["action"]})
    out = {"ok": True, "question": q["id"], "status": what, "answer": answer, "flags": flags,
           "next": "Tell Claude to go on; it calls the same tool again."}
    if fast:
        out["note"] = ("That press came within 2 s of the card appearing, so it was possibly not by a person: Luigi keeps it as a relayed "
                       "answer that still waits for the person's confirmation.")
    return out


# ---------------------------------------------------------------- the form (Claude Code)
def prompt(sealer, views: list[dict], tool: str, args: dict, client: str, held: bool = False):
    """An InputRequiredResult with one form question per Luigi question, bound to this call, these questions and this client."""
    import mcp_types as types

    reqs = {}
    for v in views:
        if v["kind"] == "ask":
            enum = list(v["options"])
            msg = f"Luigi asks you ({v['project']}): {v['question']}" + (f"\nNote: {v['note']}" if v.get("note") else "")
        else:
            enum = [f"Confirm: {v['answer']}"] + [f"Change to: {o}" for o in v["options"] if o != v["answer"]]
            msg = (f"An agent ({v['relayed_by']}) passed on your answer to this question ({v['project']}): {v['question']}\n"
                   f"Recorded: {v['answer']}. Is that your answer?")
        reqs[f"question_{v['id']}"] = types.ElicitRequest(params=types.ElicitRequestFormParams(message=msg, requested_schema={
            "type": "object", "properties": {"answer": {"type": "string", "title": "Your answer", "enum": enum}}, "required": ["answer"]}))
    now = time.time()
    state = sealer.seal({"kind": "questions", "qs": {v["id"]: {"mode": v["kind"], "opts": v["options"], "answer": v.get("answer")} for v in views},
                         "tool": tool, "args": canonical_sha(args), "client": client, "held": held, "issued": now, "exp": now + TTL_S})
    return types.InputRequiredResult(input_requests=reqs, request_state=state)


def apply_prompt(api, sealer, tool: str, args: dict, responses, state) -> dict | None:
    """Apply the person's answers from the form. None when nothing valid came back (ask again); else what was applied and
    whether the person declined or dismissed the form (then Luigi does not ask again in this call)."""
    from . import inchat

    body = sealer.open(state)
    if not body or body.get("kind") != "questions" or body.get("tool") != tool or body.get("client") != api.client or body.get("args") != canonical_sha(args):
        return None
    if not sealer.spend(state):
        return None
    latency = time.time() - float(body.get("issued") or 0)
    fast = latency < inchat.QUICK_S
    by = f"chat prompt ({api.client})"
    via = f"relayed:{api.client} (form answered within 2 s)" if fast else f"chat-prompt:{api.client}"
    flags = ["answered within 2 s of the form, possibly by an automatic hook rather than a person"] if fast else []
    applied, declined = [], False
    for qid, spec in (body.get("qs") or {}).items():
        resp = (responses or {}).get(f"question_{qid}")
        action = getattr(resp, "action", None) if resp is not None else None
        content = getattr(resp, "content", None) or {}
        if action is None and isinstance(resp, dict):
            action, content = resp.get("action"), resp.get("content") or {}
        if action != "accept":
            declined = declined or action in ("decline", "cancel")
            continue
        val = (content or {}).get("answer")
        if not isinstance(val, str):
            continue
        if spec["mode"] == "ask":
            act, choice = "answer", val
        elif val == f"Confirm: {spec['answer']}":
            act, choice = "confirm", spec["answer"]
        elif val.startswith("Change to: "):
            act, choice = "change", val[len("Change to: "):]
        else:
            continue
        q = _q(api.store, qid)
        if q is None or not _matches(q, spec["mode"], spec["opts"], spec.get("answer")) or not _action(spec["mode"], act, choice, spec["opts"], spec.get("answer")):
            continue
        try:
            what = _apply(api, q, act, choice, by, via)
        except (ValueError, KeyError):
            continue
        activity.record_local(api.store, f"person (chat prompt, {api.client})" if not fast else f"automatic answer? (chat prompt, {api.client})",
                              "answer_question_prompt", f"{q['question']} {what}: {choice}" + (" | NOT CONFIRMED BY A PERSON: " + "; ".join(flags) if flags else ""),
                              project=q["project"], args={"origin": {"auth": "chat prompt", "client": api.client, "latency_s": round(latency, 2)},
                                                          "flags": flags, "question": qid, "action": act})
        applied.append({"question": qid, "status": what, "answer": choice})
    return {"applied": applied, "declined": declined, "flags": flags}
