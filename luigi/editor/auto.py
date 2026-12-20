"""The built-in driver (`luigi editor run`): the edit run done by fixed rules, with no model.

It calls the same tools a connected agent calls, as the client `luigi-editor`, so it needs the same approvals and its
change waits in the review app like anyone else's. It stops, and says why, whenever a person is needed: a question to
answer, an approval to give, or the finished change to review. Run it again to carry on from where it stopped. Its
judgement is a set of word rules (docs/B6_PLAN.md section 2): it is for unattended first cuts and for tests, and a
connected agent can replace any choice it makes.
"""
from __future__ import annotations

import time

from ..agent.api import Api, Scope
from ..jobs.store import FINAL
from . import loop

CLIENT = "luigi-editor"


def api_for(store, slug: str, media_roots=(), start_worker=None) -> Api:
    return Api(store, Scope(projects={slug}, media_roots=list(media_roots), allow_create=False), client=CLIENT, actor_kind="assistant", start_worker=start_worker)


class Blocked(Exception):
    def __init__(self, on: str, info: dict):
        super().__init__(on)
        self.on, self.info = on, info


def wait_job(api: Api, jid: str, timeout_s: float = 3600.0, poll_s: float = 2.0) -> dict:
    t0 = time.time()
    while True:
        st = api.jobs.status(jid)
        if st["state"] in FINAL or st["state"] in ("waiting_for_input",):
            return st
        if time.time() - t0 > timeout_s:
            return st
        time.sleep(poll_s)


class Auto:
    def __init__(self, api: Api, project: str, wait=wait_job, log=lambda s: None):
        self.api, self.project, self.wait, self.log = api, project, wait, log
        self.timeline: list[dict] = []

    def _call(self, name: str, args: dict) -> dict:
        t0 = time.time()
        out = self.api.call(name, {"project": self.project, **args})
        self.timeline.append({"tool": name, "ok": out["ok"], "s": round(time.time() - t0, 3), "error": None if out["ok"] else out["error"]["code"]})
        if out["ok"]:
            return out["data"]
        e = out["error"]
        if e["code"] == "approval_required":
            raise Blocked("approval", {"request": e["details"].get("request"), "summary": e["details"].get("summary"), "message": e["message"]})
        if e["code"] == "needs_decision" and e["details"].get("plan"):
            raise Blocked("plan", {"plan": e["details"]["plan"], "because": e["details"].get("because", []), "message": e["message"]})
        if e["code"] == "needs_decision":
            raise Blocked("question", {"questions": e["details"].get("questions", []), "message": e["message"]})
        if e["code"] == "proposal_open":
            raise Blocked("review", {"proposal": e["details"].get("proposal"), "message": e["message"]})
        if e["code"] == "loop_limit":
            raise Blocked("limit", {"limit": e["details"].get("limit"), "message": e["message"]})
        raise Blocked("error", {"code": e["code"], "message": e["message"], "fix": e["fix"], "details": e["details"]})

    def run(self, limits: dict | None = None, fields: dict | None = None, new: bool = False) -> dict:
        """Work until a person is needed or the change is ready. Returns {state, blocked_on, ...}."""
        from . import plan as plans

        t0 = time.time()
        p = self.api.store.project(self.project)
        pending = plans.unbuilt(self.api.store, p["id"])       # an approved plan this run builds: where it stops is kept with the plan
        if pending:
            plans.record_build(self.api.store, pending["id"], None)
        try:
            out = self._work(limits, fields, new)
        except Blocked as b:
            out = {"blocked_on": b.on, **b.info}
        except Exception as e:
            if pending:
                plans.record_build(self.api.store, pending["id"], plans.build_outcome(None, e))
            raise
        if pending and (plans.get(self.api.store, pending["id"]) or {}).get("proposal") is None:
            plans.record_build(self.api.store, pending["id"], plans.build_outcome(out))
        p = self.api.store.project(self.project)
        r = loop.latest(self.api.store, p["id"])
        return {"project": self.project, "run": r["id"] if r else None, "state": r["state"] if r else None, **out, "active_s": round(time.time() - t0, 2),
                "calls": self.timeline}

    def _work(self, limits, fields, new=False) -> dict:
        run = self._call("start_edit_run", {**({"limits": limits} if limits else {}), **({"fields": fields} if fields else {}), **({"new": True} if new else {})})
        ask = [q for q in run["questions"] if not q["topic"].startswith("defect:")]   # questions about a finished cut do not hold up the run
        if ask:
            raise Blocked("question", {"questions": ask, "message": "the brief leaves a choice open"})
        if run["state"] == "stopped":
            raise Blocked("stopped", {"message": "the person stopped this run"})
        if (run.get("started_by") or {}).get("name") != CLIENT:
            raise Blocked("review", {"message": f"the current edit run belongs to {(run.get('started_by') or {}).get('name')}; the built-in editor does not write in it"})
        if run["state"] in ("accepted", "rejected"):
            return {"blocked_on": None, "message": f"the person {run['state']} the change"}   # a fresh run needs --new: nothing is redrafted unasked
        prop = run.get("proposal")
        if run["state"] in ("ready_for_review", "escalated") and prop and prop["state"] == "open":
            return {"blocked_on": "review", "proposal": prop["id"], "message": "the change is waiting in the review app"}
        if not prop or prop["state"] != "open":
            pl = self._call("get_plan", {})
            if pl.get("state") == "waiting" and pl.get("run") == run["run"]:
                raise Blocked("plan", {"plan": pl["id"], "because": (pl.get("signoff") or {}).get("because", []), "message": "the plan is waiting for the person's sign-off in the review app"})
            if pl.get("state") == "rejected" and pl.get("run") == run["run"]:
                raise Blocked("plan", {"plan": pl["id"], "message": "the person turned the plan down; a fresh run (--new) drafts another"})
            head = self.api.store.project(self.project)["head"]
            if pl.get("state") == "approved" and not pl.get("built_as") and pl.get("base_revision") == head:
                bp = pl["blueprint"]                   # the plan as the person approved it, with their changes
                self.log(f"building the approved plan {pl['id']}: {len(bp['beats'])} lines")
            else:
                d = self._call("draft_blueprint", {"run": run["run"]})
                if d["questions"]:
                    run = self._call("get_edit_run", {"run": run["run"]})
                    raise Blocked("question", {"questions": run["questions"] or d["questions"], "message": "the footage leaves a choice open"})
                if not d["check"]["valid"]:
                    raise Blocked("error", {"code": "invalid_ops", "message": "the rule-based blueprint does not pass its own checks: " + "; ".join(d["check"]["problems"][:3]),
                                            "details": d["check"]})
                bp = d["blueprint"]
                self.log(f"draft: {len(bp['beats'])} lines, {d['check']['seconds']:.1f} s")
                for c in bp.get("choices") or []:     # editorial choices need judgement; fixed rules make none (the critic reports what is left)
                    self.log(f"left to the editor: {c['question']}")
            w = self._call("propose_change", {"expected_revision": head, "blueprint": bp, "run": run["run"]})
            job = (w.get("render") or {}).get("job")
            if not job:
                raise Blocked("approval", (w.get("render") or {}).get("error", {}).get("details", {}) | {"message": "the render of the draft needs an approval"})
        else:
            job = prop.get("render_job")
        while True:
            if job:
                st = self.wait(self.api, job)
                self.log(f"render {job}: {st['state']}")
                if st["state"] == "waiting_for_input":
                    raise Blocked("job_decision", {"job": job, "decisions": st.get("decisions_waiting"), "message": "the render is waiting for an answer only a person gives"})
                if st["state"] != "completed":
                    raise Blocked("error", {"code": "job", "message": f"render {job} ended as {st['state']}: {st.get('error') or ''}", "job": job})
            rep = self._call("inspect_revision", {"run": run["run"]})
            self.log(f"critic: {rep['counts']} -> {rep['state']}")
            if rep["state"] != "repairing" or not rep["repair"]:
                break
            head = self.api.store.project(self.project)["head"]
            w = self._call("propose_change", {"expected_revision": head, "ops": rep["repair"]["ops"], "run": run["run"],
                                              "reason": "Repair: " + "; ".join(d["message"] for d in rep["defects"] if d["id"] in rep["repair"]["fixes"])[:300]})
            job = (w.get("render") or {}).get("job")
        p = self.api.store.project(self.project)
        asked = []
        for d in rep["unresolved"][:4]:               # what is left is a person's call: asked once, with the alternatives
            if d["alternatives"]:
                asked.append(loop.ask(self.api.store, p["id"], run["run"], f"defect:{d['id']}", d["message"] + ". What should happen?", d["alternatives"], {"severity": d["severity"]})["id"])
        hard = sum(1 for d in rep["unresolved"] if d["severity"] == "hard")
        # the built-in driver makes no editorial choice: what the critic left to the editor is told, not decided or asked
        notes = rep.get("editor_choices") or []
        for d in notes:
            self.log(f"left to the editor: {d['message']}")
        tail = ((f", with {hard} requirement(s) not met" if hard else "") + (f" and {len(asked)} question(s) about what the critic found" if asked else "")
                + (f"; {len(notes)} editorial note(s) for whoever edits next (a jump, footage left out, the order, a held picture)" if notes else ""))
        return {"blocked_on": "review", "critic": {"state": rep["state"], "counts": rep["counts"], "unresolved": rep["unresolved"], "editor_choices": notes},
                "questions_asked": asked,
                "message": "the change is waiting in the review app" + tail}
