"""B6.5 plan v2 (the owner's UX audit, 3 Dec 2026): the plan page is a decision screen. The view carries the plan only
(no plan-mode setting, looks or repeated changes; those stay in the CLI, the brand policy and the agent tools), a send
back carries one note the agent reads, a build that stops is shown with its reason and can be tried again, a claim has
a one-line reason for its beat, an approved plan keeps the beats as shown, and the page opens on a pending plan."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK, start  # noqa: E402

from luigi.editor import auto, plantools  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.review import planview  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REAL_RUN = auto.Auto.run
STATIC = ROOT / "luigi" / "review" / "static"


def _waiting(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    held = pc(job, blueprint=bp)
    return store, held["error"]["details"]["plan"], bp


@ASK
def test_the_view_is_the_plan_only_in_short_words(job):  # noqa: F811
    store, pid, _ = _waiting(job)
    v = LocalBackend(store, "job", start_worker=False).plan()
    assert set(v) == {"plan", "spend", "building", "build"}
    assert v["plan"]["words"] == "Waiting" and "by" not in v["plan"] and v["building"] is False and v["build"] is None
    assert planview.STATE_WORDS == {"waiting": "Waiting", "beside": "Built", "approved": "Approved", "rejected": "Changes requested", "superseded": "Replaced"}


@ASK
def test_send_back_keeps_one_note_for_the_agent(job):  # noqa: F811
    store, pid, bp = _waiting(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.decide_plan({"id": pid, "action": "reject", "changes": {"drop_beats": [bp["beats"][1]["id"]], "note": "  Open on the before and after.  "}})
    row = plans.get(store, pid)
    assert row["state"] == "rejected" and row["changes"]["note"] == "Open on the before and after."
    assert "note: Open on the before and after." in plans.describe_changes(row["changes"], row["plan"])
    got = ok(job["api"].call("get_plan", {"project": "job"}))
    assert got["note_for_you"] == "Open on the before and after." and review.plan()["plan"]["words"] == "Changes requested"
    assert plans.clean_person_changes({"note": "   "}) == {} and len(plans.clean_person_changes({"note": "x" * 900})["note"]) == 600


@ASK
def test_an_approved_plan_keeps_the_beats_as_they_were_shown(job):  # noqa: F811
    store, pid, bp = _waiting(job)
    gone = bp["beats"][1]["id"]
    row = plantools.decide(store, job["api"].svc, store.project("job")["id"], pid, True, {"drop_beats": [gone]}, "human:t")
    assert gone not in [b["id"] for b in row["plan"]["beats"]] and gone in [b["id"] for b in row["plan"]["shown_beats"]]


def _builtin(store, pid):
    with store.tx() as db:
        db.execute("UPDATE editor_runs SET actor=? WHERE id=(SELECT run FROM editor_plans WHERE id=?)", (json.dumps({"kind": "assistant", "name": auto.CLIENT}), pid))


def _settle(b):
    for _ in range(200):
        if not (b._builder and b._builder.is_alive()):
            return
        time.sleep(0.02)


@ASK
def test_a_build_that_fails_says_why_and_can_be_tried_again(job, monkeypatch):  # noqa: F811
    store, pid, _ = _waiting(job)
    _builtin(store, pid)
    calls = []

    def boom(self, *a, **k):
        calls.append(1)
        raise RuntimeError("the cut came out at 41 s, over the 35 s the brief allows\nsecond line")
    monkeypatch.setattr(auto.Auto, "run", boom)
    review = LocalBackend(store, "job", start_worker=False)
    review.start_worker = True                     # kick_build runs; the worker itself is never started here
    review._ensure_worker = lambda: None
    out = review.decide_plan({"id": pid, "action": "approve", "changes": {}})
    assert out["building"] is True
    _settle(review)
    v = review.plan()
    assert v["building"] is False and v["build"] == {"kind": "error", "message": "The cut came out at 41 s, over the 35 s the brief allows"} and v["plan"]["state"] == "approved"
    def waits(self, *a, **k):
        raise auto.Blocked("approval", {"request": "apr_t", "message": "waits"})
    monkeypatch.setattr(auto.Auto, "run", REAL_RUN)
    monkeypatch.setattr(auto.Auto, "_work", waits)
    assert review.build_plan({})["building"] is True and len(calls) == 1
    _settle(review)
    monkeypatch.setattr(planview.approvals, "get", lambda s, a: {"id": a, "status": "pending"})      # the approval is still waiting
    v = review.plan()
    assert v["build"] == {"kind": "approval", "request": "apr_t"}


def test_a_claim_has_a_one_line_reason():
    bp = {"screen_text": [{"where": "effect", "beat": "b1", "text": "Visibly brighter in 7 days", "origin": "generated"},
                          {"where": "effect", "beat": "b2", "text": "Fresh", "origin": "generated"}]}
    rows = plans.claims_table(bp, {}, {"forbidden_claims": ["cures"]})
    assert rows[0]["status"] == "WATCH" and rows[0]["short"] == 'No approved claim matches "in 7 days"' and rows[1]["short"] == ""
    stop = plans.claims_table({"screen_text": [{"where": "effect", "beat": "b1", "text": "Cures eczema", "origin": "generated"}]}, {}, {"forbidden_claims": ["cures"]})[0]
    assert stop["status"] == "STOP" and stop["short"].startswith('Uses "cures"')


def test_the_page_drops_what_the_owner_rejected_and_opens_on_a_pending_plan():
    js = (STATIC / "plan.js").read_text(encoding="utf-8")
    for gone in ("/api/plan/settings", "/api/look/", "/api/plan/remember", "Techniques", "Standing rules", "When the plan is shown first",
                 "You have changed this before", "Sound for the whole cut", "confidence", "line.name", "curly(", "bd-pick", "bd-ok", chr(0x2014)):
        assert gone not in js, gone
    for kept in ("Needs your eye", "Request changes", "What should change?", "Approve", "Try again", "Ask for a new plan", "/api/plan/build", "Over limit", "Written"):
        assert kept in js, kept
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "planOnly()" in app and 'toast("Cut ready"' in app
    views = (STATIC / "views.js").read_text(encoding="utf-8")
    assert "The plan for this cut" not in views and "Open the plan" not in views
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    plan_css = css[css.index("the plan step (B6.5, plan v3"):]
    assert "border-left" not in plan_css and "border-right" not in plan_css and "max-width:1180px;margin-inline:auto" in plan_css


def test_warnings_are_yellow_and_the_demo_is_marked_and_offline():
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    plan_css = css[css.index("the plan step (B6.5, plan v3"):]
    assert "var(--warn)" not in plan_css and plan_css.count("var(--wait-bg)") >= 3      # the review app's waiting-bar yellow
    assert ".pl-tag.is-stop{background:var(--danger-bg);color:var(--danger)}" in plan_css    # blocked stays red
    demo = ROOT / "docs" / "b65_ui" / "plan_demo.html"
    html = demo.read_text(encoding="utf-8")
    assert "DEMO ONLY, not shipped UI" in html and "url(/static/" not in html and 'src="http' not in html and "window.fetch = async" in html
    import re
    frames = set(re.findall(r'"asset": ?"(ast_\w+)"', html))
    assert frames and all(any((demo.parent / "plan_demo" / "frames").glob(f"{a}_*.jpg")) for a in frames)
    assert demo.stat().st_size < 15e6 and sum(f.stat().st_size for f in (demo.parent / "plan_demo").rglob("*")) < 45e6
