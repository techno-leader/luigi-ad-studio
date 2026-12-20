"""The plan step on the review page (B6.5): what the Plan view reads, and the person's decisions on it.

Kept apart from `local.py` so the page's backend stays one thin seam: `LocalBackend` forwards four calls here. Only a
person reaches these (the page's token and session); no agent tool approves a plan, changes the setting or picks a look.
"""
from __future__ import annotations

import os
import threading

from .. import safety
from ..agent import approvals
from ..editor import auto, loop, plantools, spend
from ..editor import plan as plans
from .backend import ReviewError

# why a plan waits, in a chip, where nothing else on the page shows it (Written, Check and the cost do)
WHY = {"asked": "You asked to see it", "ambiguous": "Brief left open", "changed": "Changed while open", "low_confidence": "Unsure match",
       "always": "Every plan shown"}
STATE_WORDS = {"waiting": "Waiting", "beside": "Built", "approved": "Approved", "rejected": "Changes requested", "superseded": "Replaced"}


def _who() -> str:
    return f"human:{os.environ.get('USER', 'person')}"


def brief(b) -> dict | None:
    """The few fields the page's header and banner need, cheap enough for every state read."""
    row = plans.latest(b.store, b.pid, states=("beside", "waiting", "approved", "rejected"))
    if row is None:
        return None
    so = row["signoff"] or {}
    return {"id": row["id"], "state": row["state"], "words": STATE_WORDS.get(row["state"], row["state"]), "beats": len(row["plan"]["beats"]),
            "because": [x["why"] for x in so.get("because", [])][:3], "built": bool(row.get("proposal"))}


def view(b) -> dict:
    """What the Plan view shows: the current plan with its frames named by asset and frame, what the person changed,
    the spend limit, and whether Luigi is building it or the build stopped. The plan-mode setting, the looks and the
    repeated changes are not on the page (the CLI, the brand policy and the agent tools keep them)."""
    head = plans.current_base(b.store, b.pid)      # the revision the next draft builds on
    row = plans.latest(b.store, b.pid, states=("beside", "waiting", "approved", "rejected"))
    cur = None
    if row is not None:
        run = loop.get(b.store, row["run"]) if row.get("run") else None
        driver = ((run or {}).get("actor") or {}).get("name") or ""
        ch = row.get("changes") or {}
        cur = {"id": row["id"], "state": row["state"], "words": STATE_WORDS.get(row["state"], row["state"]), "plan": row["plan"], "signoff": row["signoff"],
               "version": version(b, row),
               "base_revision": row["base_rev"], "current": row["base_rev"] == head or bool(row.get("proposal")), "built_as": row.get("proposal"),
               "builtin": driver == auto.CLIENT, "driver": driver,
               "can_decide": row["state"] in ("waiting", "beside") and not row.get("proposal") and row["base_rev"] == head,
               "changes": ch, "decided_by": row.get("decided_by"), "created": row["created"], "decided": row.get("decided"),
               "why": list(dict.fromkeys(WHY[x["id"]] for x in (row["signoff"] or {}).get("because", []) if x.get("id") in WHY))}
    cut = plans.of_open_cut(b.store, b.pid)
    if cur is not None and cut is not None and cut["id"] != cur["id"]:   # a redraft waits while the cut in review came from another plan: show both
        cur["cut_plan"] = {"id": cut["id"], "words": STATE_WORDS.get(cut["state"], cut["state"]), "plan": cut["plan"], "built_as": cut.get("proposal")}
    if cur is not None and cur["state"] in ("waiting", "beside"):
        style = _pending_style(b, row)
        if style:
            cur["caption_style"] = style
    sp = spend.view(b.store, b.pid)
    building = bool(getattr(b, "_builder", None) and b._builder.is_alive())
    stopped = None if building or cur is None or cur["state"] != "approved" or cur["built_as"] else settle(b, row)
    building = bool(getattr(b, "_builder", None) and b._builder.is_alive())
    return {"plan": cur, "spend": {"limit_usd": sp["limit_usd"], "spent_usd": sp["spent_usd"]}, "building": building, "build": stopped}


def version(b, row: dict) -> str:
    """What the page saw: everything on it that bears on the decision (the plan and its sign-off as stored, the spend
    limit and what is spent, a caption style picked since). A waiting plan is rewritten in place under the same id
    (plans.save), so the page sends this back with its decision and a decision on a page it never showed is refused."""
    sp = spend.view(b.store, b.pid)
    style = _pending_style(b, row) if row["state"] in ("waiting", "beside") else None
    return plans.sha({"plan": row["plan"], "signoff": row["signoff"], "spend": [sp["limit_usd"], sp["spent_usd"]], "style": style})[:16]


def settle(b, row: dict | None = None) -> dict | None:
    """The stored stop of an approved plan's build, while it still waits. An answer or an approval given anywhere (the
    Agents tab, the terminal, the job card, the studio) ends the wait: the stop is cleared and, when what it waited for
    was given, the build goes on. A declined approval leaves the plan with Build."""
    row = row or plans.unbuilt(b.store, b.pid)
    out = (row or {}).get("build")
    kind = (out or {}).get("kind")
    if kind not in ("question", "approval", "answer"):
        return out
    go = False
    if kind == "question":
        live = {q["id"] for q in loop.questions(b.store, b.pid, "open")}
        left = [q for q in out.get("questions") or [] if q["id"] in live]
        if left:
            return {**out, "questions": left}
        go = True
    elif kind == "approval":
        a = approvals.get(b.store, out["request"]) if out.get("request") else None
        if a is not None and a["status"] == "pending" or a is None and approvals.listing(b.store, b.pid, "pending"):
            return out
        go = a is not None and a["status"] == "granted"
    else:
        j = b.store.q1("SELECT state FROM jobs WHERE id=?", (out.get("job") or "",))
        if j is not None and j["state"] == "waiting_for_input":
            return out
        go = True
    plans.record_build(b.store, row["id"], None)
    if go:
        kick_build(b)
    return None


def _pending_style(b, row: dict) -> str | None:
    """A caption style picked after the plan was drafted: approval puts it on the plan (plantools.decide), so it is shown."""
    from ..editor import prefs

    eff = prefs.effective(b.store, {"id": b.pid}, b._open().doc)
    if "caption_preset" not in eff or "caption_preset" in (row.get("changes") or {}):
        return None
    want = eff["caption_preset"] or ""
    return (want or "standard") if want != (((row.get("blueprint") or {}).get("captions") or {}).get("preset") or "") else None


def repeated(b) -> list[dict]:
    """Plan changes made on two or more plans, and whether each is saved as a preference (for the CLI and tests; the
    page no longer shows them)."""
    return [{**r, "can_save": r["key"] in REMEMBER, "saved": _saved(b, r)} for r in plans.repeated_changes(b.store, b.pid)]


def _saved(b, r: dict) -> bool:
    from ..editor import prefs

    if r["key"] not in REMEMBER:
        return False
    cur = prefs.effective(b.store, {"id": b.pid}, b._open().doc).get("sound_changes") or {}
    want = REMEMBER[r["key"]](r["value"])
    return all((cur.get(k) or {}).get(a) == x if isinstance(v, dict) else cur.get(k) == v for k, v in want.items() for a, x in (v.items() if isinstance(v, dict) else [(None, v)]))


def decide(b, body: dict, origin: dict | None = None) -> dict:
    """Approve (with changes) or turn down the plan. Approving builds nothing by itself: the driver that holds the run
    builds the approved plan through propose_change, inside an approval, and the cut arrives as a change to accept."""
    body = body or {}
    pid, action = str(body.get("id") or ""), body.get("action")
    if not pid.startswith("pln_") or action not in ("approve", "reject"):
        raise ReviewError("bad_answer", "Send {id: pln_..., action: approve | reject, changes}.")
    seen = body.get("seen")
    if seen is not None:                             # the page's view of the plan: refused when the plan changed under it
        row = plans.get(b.store, pid)
        if row is not None and row["project"] == b.pid and row["state"] in ("waiting", "beside") and str(seen) != version(b, row):
            raise ReviewError("plan_changed", "The plan changed while you had it open. Review it again.", 409)
    try:
        row = plantools.decide(b.store, b.svc, b.pid, pid, action == "approve", body.get("changes"), _who())
    except KeyError as e:
        raise ReviewError("not_found", "That plan is not one of this project's.", 404) from e
    except ValueError as e:
        raise ReviewError("bad_answer", safety.redact(e)[:400]) from e
    words = plans.describe_changes(row.get("changes") or {}, row["plan"])
    b._said("approve_plan" if action == "approve" else "reject_plan", ("approved the plan" if action == "approve" else "turned the plan down") +
            (": " + "; ".join(words[:6]) if words else ""))
    started = kick_build(b) if action == "approve" else False
    return {"plan": {"id": row["id"], "state": row["state"]}, "changes": words, "building": started}


def set_settings(b, body: dict) -> dict:
    body = body or {}
    try:
        st = plans.set_settings(b.store, b.pid, body.get("mode"), body.get("off"), _who())
    except ValueError as e:
        raise ReviewError("bad_answer", safety.redact(e)[:300]) from e
    b._said("set_plan_mode", f"set when the plan is shown first: {st['mode']}" + (f" (not for: {', '.join(st['off'])})" if st["off"] else ""))
    return st


REMEMBER = {"sound_room_tone": lambda v: {"room_tone": {"on": bool(v)}}, "sound_foley": lambda v: {"foley": {"on": bool(v)}},
            "sound_type_accent": lambda v: {"type_accent": {"on": bool(v)}}, "sound_duck_db": lambda v: {"bed": {"duck_db": float(v)}},
            "sound_cut_whoosh": lambda v: {"cut_whoosh": bool(v)}}


def remember(b, body: dict) -> dict:
    """Save a plan change the person has made on two or more plans as this project's preference. It is their act, on the
    page, and it names the plans it comes from. The next draft's sound plan starts from it; it can be reset like any
    preference."""
    from ..editor import prefs, sound

    key = str((body or {}).get("key") or "")
    hit = next((r for r in plans.repeated_changes(b.store, b.pid) if r["key"] == key and r["value"] == (body or {}).get("value")), None)
    if hit is None or key not in REMEMBER:
        raise ReviewError("bad_answer", "That is not a change you have made on two plans of this project.")
    doc = b._open().doc
    cur = dict(prefs.effective(b.store, {"id": b.pid}, doc).get("sound_changes") or {})
    for k, v in REMEMBER[key](hit["value"]).items():
        cur[k] = {**cur.get(k, {}), **v} if isinstance(v, dict) else v
    row = prefs.record(b.store, "project", b.pid, "sound_changes", sound.clean_changes(cur), "preference", {"plans": hit["plans"], "project": b.pid}, _who())
    b._said("save_preference", f"saved a plan change as a preference: {key.replace('_', ' ')} = {hit['value']}")
    return {"preference": row["id"], "value": row["value"]}


def build(b, body: dict | None = None) -> dict:
    """Build the approved plan, or try again after a stop. Says why when nothing started."""
    if kick_build(b):
        return {"building": True, "why": None}
    row = plans.unbuilt(b.store, b.pid)
    run = loop.get(b.store, row["run"]) if row and row.get("run") else None
    driver = ((run or {}).get("actor") or {}).get("name") or ""
    why = ("Nothing to build" if row is None else f"{driver} builds this plan" if driver and driver != auto.CLIENT else
           "The project changed since this plan was made" if row["base_rev"] != plans.current_base(b.store, b.pid) else "Luigi review is not building here")
    return {"building": False, "why": why}


def kick_build(b) -> bool:
    """Start Luigi's own editor on an approved, unbuilt plan of its own run, in the background. It is the same driver as
    `luigi editor run`: it stops where it always stops (an approval that is not in force shows in the Agents tab), and a
    connected agent's run is left to that agent. Returns whether a build was started."""
    if not b.start_worker:
        return False
    head = plans.current_base(b.store, b.pid)      # the revision the next draft builds on
    row = b.store.q1("SELECT id, run FROM editor_plans WHERE project=? AND state='approved' AND base_rev=? AND proposal IS NULL ORDER BY decided DESC LIMIT 1", (b.pid, head))
    if row is None or not row["run"]:
        return False
    run = loop.get(b.store, row["run"])
    if ((run or {}).get("actor") or {}).get("name") != auto.CLIENT:
        return False
    with b._wlock:
        t = getattr(b, "_builder", None)
        if t is not None and t.is_alive():
            return True
        root, slug = b.store.root, b.slug

        plan_id = row["id"]

        def work():
            from ..project import Store

            st = Store(root)
            try:
                api = auto.api_for(st, slug, start_worker=lambda s: b._ensure_worker())
                auto.Auto(api, slug).run()                                     # it keeps where it stopped with the plan (plans.build_outcome)
            except Exception as e:  # noqa: BLE001 (the page shows the reason and a Try again; the terminal can run it too)
                plans.record_build(st, plan_id, plans.build_outcome(None, e))
                print(f"luigi review: building the plan: {safety.redact(e)[:200]}")
            finally:
                st.close()
        t = threading.Thread(target=work, daemon=True)
        t.start()
        b._builder = t
    return True
