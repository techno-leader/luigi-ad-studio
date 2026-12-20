"""B6.6 The bounded loop: an edit run with limits, its questions, and the refusals that keep it from spinning.

A run may make one draft and a limited number of automatic repair passes (two unless a person sets otherwise), inside
a time limit, a spend limit and a list of operation kinds. The same repair is never tried twice for the same defect,
and a defect that survives its repair is escalated to a person with the alternatives instead of being retried.
Editorial questions live here too: a question is asked once per topic, and only a person's answer closes it.
"""
from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import secrets
import time

from ..project.ids import new_id

DEFAULT_LIMITS = {"max_repair_passes": 2, "max_elapsed_s": 1200.0,
                  "ops": ["item.*", "timeline.*", "effect.*", "caption.*", "captions.*", "title.*", "motion.*", "sound.*", "sfx.*", "constraint.add"]}
STATES = ("briefing", "waiting_decision", "drafting", "inspecting", "repairing", "ready_for_review", "escalated", "stopped")
PHASES = ("draft", "repair", "feedback")
# Money is not a limit of the run: every job a run starts is inside a person's approval, and the approval's spend limit
# (B4) is what bounds engine spend. The run adds limits the approval does not have: passes, time and kinds of change.


def _row(r) -> dict:
    d = dict(r)
    for k in ("brief", "blueprint", "limits", "counters", "history", "actor"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def key_sha(key: str) -> str:
    return hashlib.sha256(str(key).encode()).hexdigest()


def start(store, pid: str, base_rev: int, recipe: str, brief: dict, actor: dict, limits: dict | None = None) -> tuple[dict, str]:
    """A new run and its key. The key is given once, to whoever started the run; only its hash is stored. A write in the
    run must present it, so a second connection that reports the same client name is not the same writer."""
    rid, t, key = new_id("run"), time.time(), secrets.token_urlsafe(18)
    lim = {**DEFAULT_LIMITS, **{k: v for k, v in (limits or {}).items() if k in DEFAULT_LIMITS}}
    with store.tx() as db:
        db.execute("INSERT INTO editor_runs VALUES (?, ?, 'briefing', ?, ?, NULL, ?, ?, '[]', ?, NULL, ?, ?, ?)",
                   (rid, pid, recipe, json.dumps(brief), json.dumps(lim), json.dumps({"repair_passes": 0, "proposals": 0, "feedback": 0}),
                    base_rev, json.dumps({**actor, "key_sha": key_sha(key)}), t, t))
    return get(store, rid), key


def holds(run: dict, actor: dict, key: str | None) -> bool:
    """Whether this caller is the run's writer. The built-in driver and a person at the terminal are local processes with
    no connection to tell apart, so they are known by kind and name; an agent must present the run's key."""
    a = run["actor"] or {}
    if (a.get("kind"), a.get("name")) != (actor.get("kind"), actor.get("name")):
        return False
    return actor.get("kind") in ("assistant", "human") or (bool(key) and hmac.compare_digest(key_sha(key), str(a.get("key_sha") or "")))


def may_start_new(store, run: dict | None, actor: dict) -> str | None:
    """Why this caller may not start a fresh run (fresh counters and clock), or None. A run's limits are only worth
    something if the agent they bind cannot reset them: a new run needs a person. That is a person at the terminal, or a
    person's decision on the run's change in the review app. A run that has written nothing has nothing to reset."""
    if run is None or actor.get("kind") == "human" or not (run["counters"]["proposals"] or run["counters"].get("small_fixes")):
        return None
    from . import proposals

    if proposals.open_proposal(store, run["project"]) is not None:
        return "a change is still waiting for the person's answer in the review app"
    prop = proposals.get(store, run["proposal"]) if run.get("proposal") else None
    if prop is not None and prop["state"] in ("accepted", "kept", "rejected"):
        return None
    return "the last run's change was not decided by a person"


def closed(store, run: dict) -> str | None:
    """Why nothing more may be written in this run, or None. A run ends when the person decides on its change, and when a
    newer run of the project starts: each run has its own limits and its own approvals, so an older run left open would
    be a second allowance."""
    from . import proposals

    newest = latest(store, run["project"])
    if newest is not None and newest["id"] != run["id"]:
        return "a newer edit run of this project has started, which closes this one"
    prop = proposals.get(store, run["proposal"]) if run.get("proposal") else None
    if prop is not None and prop["state"] != "open":
        return "this run's change has been decided by the person, which closes the run"
    return None


def get(store, rid: str) -> dict | None:
    r = store.q1("SELECT * FROM editor_runs WHERE id=?", (rid,))
    return _row(r) if r else None


def latest(store, pid: str) -> dict | None:
    r = store.q1("SELECT * FROM editor_runs WHERE project=? ORDER BY created DESC, rowid DESC LIMIT 1", (pid,))
    return _row(r) if r else None


def update(store, rid: str, **fields) -> dict:
    sets, vals = ["updated=?"], [time.time()]
    for k, v in fields.items():
        sets.append(f"{k}=?")
        vals.append(json.dumps(v) if k in ("brief", "blueprint", "limits", "counters", "history") else v)
    with store.tx() as db:
        db.execute(f"UPDATE editor_runs SET {', '.join(sets)} WHERE id=?", (*vals, rid))  # noqa: S608  # nosec B608: column names are fixed above
    return get(store, rid)


def elapsed(run: dict) -> float:
    return time.time() - float(run["created"])


def last_inspection(run: dict) -> dict | None:
    return next((h for h in reversed(run["history"]) if h.get("kind") == "inspect"), None)


def _ops_sha(v) -> str:
    """The same digest propose_change takes of the ops it is sent (luigi.agent.api.canonical_sha)."""
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def addressed(run: dict, affected: set[str], ops_sha: str | None = None) -> list[str]:
    """The defects of the last inspection that a change touches (by the objects the critic named), worked out by Luigi
    from the change itself, never taken from the caller. A change that is exactly the critic's own repair for a defect addresses it too: a
    defect that names no object (an end line missing from the screen) and a repair that adds an object rather than
    changing the one named (a cutaway over a blank strip) are answered that way, and so is the repair pass's own batch
    (several repairs, with captions rebuilt): it addresses every finding it was made from."""
    insp = last_inspection(run) or {}
    hit = {d for d, objs in (insp.get("objects") or {}).items() if set(objs) & set(affected)}
    if ops_sha:
        hit |= {d for d, sha in (insp.get("repairs") or {}).items() if sha == ops_sha}
        b = insp.get("batch") or {}
        if b.get("sha") == ops_sha:                    # the pass's own batch: every repair in it, captions rebuilt or not
            hit |= set(b.get("fixes") or [])
    return sorted(hit)


def gate(run: dict, phase: str, op_names: set[str], ops_sha: str, uses_pass: bool = False, fixes: list[str] | None = None, head: int | None = None,
         editor: bool = False) -> dict | None:
    """Why this write may not happen inside the run, or None. Returns {limit, message, fix}. Every phase is under the
    run's time limit and kinds of change; `uses_pass` says the write is a correction (a repair, a second draft, or a
    second answer to notes already answered) and takes one of the run's repair passes."""
    lim, cnt = run["limits"], run["counters"]
    outside = sorted(o for o in op_names if not any(fnmatch.fnmatch(o, pat) for pat in lim["ops"]))
    if outside:
        return {"limit": "ops", "message": f"this edit run may not use {', '.join(outside)}", "fix": "Leave those operations out, or ask the person to make that change."}
    if elapsed(run) > float(lim["max_elapsed_s"]):
        return {"limit": "time", "message": f"the run has used its {lim['max_elapsed_s'] / 60:.0f} minutes",
                "fix": "Leave what there is for the person on Luigi's review page. A new run starts after they decide on it, or when they start one (`luigi editor run --new`)."}
    if (phase == "repair" or uses_pass) and not editor and cnt["repair_passes"] >= int(lim["max_repair_passes"]):
        return {"limit": "repair_passes", "message": f"the run has made its {lim['max_repair_passes']} automatic repair passes",
                "fix": "Stop repairing: put the remaining defects to the person with their alternatives."}
    if phase == "repair":
        insp = last_inspection(run)
        if insp is None or (head is not None and insp.get("revision") != head):
            return {"limit": "inspect", "message": "a repair answers the critic's report on the revision as it stands", "fix": "Call inspect_revision first, then send its repair."}
        if not fixes:
            return {"limit": "scope", "message": "this change touches none of the objects the critic reported",
                    "fix": "A repair changes what a reported defect names. For anything else, propose a new blueprint or answer a review note."}
        stuck = stuck_ids(run)
        if set(fixes) <= stuck:
            return {"limit": "repeat", "message": "a repair for that defect was already tried and the defect is still there",
                    "fix": "Put the alternatives to the person instead of repairing again."}
    if any(h.get("ops_sha") == ops_sha for h in run["history"] if h.get("kind") in PHASES):
        return {"limit": "repeat", "message": "this exact change was already tried in this run", "fix": "Try a different change or put the choice to the person."}
    return None


def record_write(store, run: dict, phase: str, ops_sha: str, proposal: str, revision: int, fixes: list[str] | None = None, uses_pass: bool = False,
                 editor: bool = False) -> dict:
    cnt, hist = dict(run["counters"]), list(run["history"])
    if (phase == "repair" or uses_pass) and not editor:
        cnt["repair_passes"] += 1
    cnt["proposals"] += 1
    if phase == "feedback":
        cnt["feedback"] += 1
    hist.append({"kind": phase, "t": time.time(), "ops_sha": ops_sha, "revision": revision, "proposal": proposal, "fixes": fixes or []})
    return update(store, run["id"], counters=cnt, history=hist, proposal=proposal, state="inspecting" if phase != "feedback" else "ready_for_review")


def record_direct(store, run: dict, kind: str, ops_sha: str, revision: int | None, extra: dict | None = None) -> dict:
    """A small fix applied directly (it takes a repair pass), or a look at frames (it does not): noted on the run."""
    cnt, hist = dict(run["counters"]), list(run["history"])
    if kind == "small_fix":
        cnt["repair_passes"] += 1
        cnt["small_fixes"] = cnt.get("small_fixes", 0) + 1
    else:
        cnt[kind] = cnt.get(kind, 0) + 1
    hist.append({"kind": kind, "t": time.time(), "ops_sha": ops_sha, "revision": revision, **(extra or {})})
    return update(store, run["id"], counters=cnt, history=hist)


def record_inspection(store, run: dict, revision: int, defects: list[dict]) -> dict:
    """Note what the critic found, and which defects have now survived a repair aimed at them (those are never retried)."""
    hist = list(run["history"])
    tried = {f for h in hist if h.get("kind") == "repair" for f in h.get("fixes", [])}
    stuck = sorted(d["id"] for d in defects if d["id"] in tried)
    hist.append({"kind": "inspect", "t": time.time(), "revision": revision, "defects": [d["id"] for d in defects], "stuck": stuck,
                 "objects": {d["id"]: list(d.get("objects") or []) for d in defects if d.get("repair")},
                 "repairs": {d["id"]: _ops_sha(d["repair"]["ops"]) for d in defects if (d.get("repair") or {}).get("ops")},
                 "editor": sorted(d["id"] for d in defects if d.get("editor_choice")),
                 "counts": {s: sum(1 for d in defects if d["severity"] == s) for s in ("hard", "soft", "taste")}})
    return update(store, run["id"], history=hist)


def record_batch(store, run: dict, ops: list, fixes: list[str]) -> dict:
    """The repair batch offered with the last inspection, so sending it exactly is known to answer those findings."""
    hist = list(run["history"])
    for h in reversed(hist):
        if h.get("kind") == "inspect":
            h["batch"] = {"sha": _ops_sha(ops), "fixes": list(fixes)}
            break
    return update(store, run["id"], history=hist)


def editorial(run: dict, fixes: list[str] | None) -> bool:
    """Whether a repair answers only the editor's own findings (editor choices): it spends none of the run's automatic
    repair passes, which are kept for what the cut must meet."""
    insp = last_inspection(run) or {}
    return bool(fixes) and set(fixes) <= set(insp.get("editor") or [])


def tried_ids(run: dict) -> set[str]:
    """The defects a repair in this run was aimed at."""
    return {f for h in run["history"] if h.get("kind") == "repair" for f in h.get("fixes", [])}


def stuck_ids(run: dict) -> set[str]:
    return {s for h in run["history"] if h.get("kind") == "inspect" for s in h.get("stuck", [])}


# ---------------------------------------------------------------- questions
def _q(r) -> dict:
    d = dict(r)
    d["options"] = json.loads(d["options"])
    d["context"] = json.loads(d["context"]) if d.get("context") else None
    return d


def ask(store, pid: str, run: str | None, topic: str, question: str, options: list[str], context: dict | None = None) -> dict:
    """Ask once: an open question on the same topic is returned as it is; an answered one is not asked again unless the
    options changed."""
    have = store.q1("SELECT * FROM editor_questions WHERE project=? AND topic=? AND state IN ('open','answered') ORDER BY created DESC", (pid, topic))
    if have and (have["state"] == "open" or json.loads(have["options"]) == list(options)):
        return _q(have)
    qid = new_id("qst")
    with store.tx() as db:
        db.execute("INSERT INTO editor_questions VALUES (?, ?, ?, ?, ?, ?, ?, 'open', NULL, NULL, NULL, ?, NULL)",
                   (qid, pid, run, topic, question, json.dumps(list(options)), json.dumps(context) if context else None, time.time()))
    return _q(store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,)))


def questions(store, pid: str, state: str | None = None) -> list[dict]:
    rows = store.q("SELECT * FROM editor_questions WHERE project=? ORDER BY created", (pid,))
    return [_q(r) for r in rows if state is None or r["state"] == state]


def answer(store, qid: str, choice: str, by: str, via: str, pid: str | None = None) -> dict:
    """A person's answer. `via` says how it arrived: `review-app` (on the page), `cli`, or `relayed:<client>` when a
    connected agent passes on what the person said in chat (shown as not confirmed on the page)."""
    r = store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,))
    if r is None:
        raise KeyError(qid)
    q = _q(r)
    if pid is not None and q["project"] != pid:        # checked before anything is written
        raise KeyError(qid)
    if q["state"] != "open":
        raise ValueError(f"question {qid} is already {q['state']}")
    if choice not in q["options"]:
        raise ValueError(f"choose one of: {'; '.join(q['options'])}")
    with store.tx() as db:
        db.execute("UPDATE editor_questions SET state='answered', answer=?, answered_by=?, via=?, answered=? WHERE id=? AND state='open'",
                   (choice, by, via, time.time(), qid))
    return _q(store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,)))


# Questions a relayed answer does not settle: what the ad claims or offers, and which product it leads with. An agent may
# pass on what the person said in chat (Ravindra, 2 Dec 2026), but for these the cut is not built until the person has
# confirmed the answer on the review page; the same holds for making a shorter cut than the brief asks for (material).
# Other questions (length, aspect) take a relayed answer at once; it stays marked as not confirmed, on the page and on any change built on it.
NEEDS_PERSON = ("lead_product", "cta", "claim", "offer", "material")


def needs_person(topic: str) -> bool:
    return str(topic).split(":")[0] in NEEDS_PERSON


def waiting_confirmation(store, pid: str) -> list[dict]:
    """Relayed answers to questions that need the person, not yet confirmed: they do not count as answers."""
    return [q for q in questions(store, pid, "answered") if relayed(q) and needs_person(q["topic"])]


def relayed(q: dict) -> bool:
    return q["state"] == "answered" and str(q.get("via") or "").startswith("relayed:")


def confirm(store, qid: str, by: str, via: str, answer: str | None = None) -> dict:
    """A person confirms an answer an agent relayed from chat: it becomes an answer given on the page. With `answer` (the
    one the person was shown), nothing is confirmed if the stored answer has changed since (PR 33 review, item 5)."""
    with store.tx() as db:
        n = db.execute("UPDATE editor_questions SET answered_by=?, via=?, answered=? WHERE id=? AND state='answered' AND via LIKE 'relayed:%' "
                       "AND (? IS NULL OR answer=?)", (by, via, time.time(), qid, answer, answer)).rowcount
    if not n:
        raise ValueError(f"question {qid} has no relayed answer to confirm")
    return _q(store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,)))


def reopen(store, qid: str) -> dict:
    """A person says a relayed answer is not theirs: the question is open again."""
    with store.tx() as db:
        n = db.execute("UPDATE editor_questions SET state='open', answer=NULL, answered_by=NULL, via=NULL, answered=NULL WHERE id=? AND state='answered' "
                       "AND via LIKE 'relayed:%'", (qid,)).rowcount
    if not n:
        raise ValueError(f"question {qid} has no relayed answer to take back")
    return _q(store.q1("SELECT * FROM editor_questions WHERE id=?", (qid,)))


def answers(store, pid: str) -> dict:
    """The newest answer per topic. A relayed answer to a question that needs the person is left out until confirmed."""
    return {q["topic"]: q["answer"] for q in questions(store, pid, "answered") if not (relayed(q) and needs_person(q["topic"]))}
