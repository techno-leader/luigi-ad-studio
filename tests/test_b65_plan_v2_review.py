"""B6.5 plan v2, the coordinator's review of bb01e56. One test per finding, each failing on bb01e56: generated media is
always named in the cost; the plan alone is the app only while a plan waits; a build's stop is kept with the plan and
says what it waits for; Cmd+Enter, the strike on editable words, brief claims, "Ask for a new plan" and a pending
caption style."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK  # noqa: E402
from test_b65_plan_v2 import _builtin, _waiting  # noqa: E402

from luigi.editor import auto, plantools, prefs  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.review import lookview, planview  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "luigi" / "review" / "static"
JS = (STATIC / "plan.js").read_text(encoding="utf-8")


def fn(src: str, name: str) -> str:
    """The text of one top-level function or arrow in a module."""
    m = re.search(rf"^(?:export )?(?:async )?(?:function {name}\b|const {name} = ).*?(?=^(?:export |function |const |let |document\.|//))", src, flags=re.M | re.S)
    assert m, name
    return m.group(0)


# ---------------------------------------------------------------- 1. generated media is named, priced or not
def test_1_every_generated_item_is_listed_with_its_price_or_no_cost():
    cost = fn(JS, "costBlock")
    assert "if (!(pl.estimate_usd > 0)) return null" not in cost and "No cost" in cost and ".filter((g) => g.estimate_usd > 0)" not in cost


def test_1_a_reason_with_no_marker_of_its_own_is_one_short_chip():
    assert set(plans.TRIGGER_IDS) - {"written_copy", "claims", "generates", "costs"} <= set(planview.WHY) and planview.WHY["asked"] == "You asked to see it"
    assert 'cur.why' in JS and 'badge("pl-why"' in JS


# ---------------------------------------------------------------- 2. the plan alone only while it waits; a way back; the count
def test_2_the_plan_is_the_whole_app_only_while_a_plan_waits():
    only = fn(JS, "planOnly")
    assert 'state === "waiting"' in only and "S.leftPlan !== " in only, "a left plan is keyed by its id, so a new waiting plan opens again"
    views = (STATIC / "views.js").read_text(encoding="utf-8")
    head = views[views.index("export function renderHeader"):views.index("// ---------- finish")]
    plan_branch = head[head.index('S.view === "plan" ?'):]
    assert "asksBtn()" in plan_branch and "S.data.asks" in fn(JS, "asksBtn"), "pending approvals, questions and spend requests are counted in the plan's header"


# ---------------------------------------------------------------- 3. the build's outcome is kept with the plan
def _approved(job, monkeypatch, stop):  # noqa: F811
    store, pid, _ = _waiting(job)
    _builtin(store, pid)
    plantools.decide(store, job["api"].svc, store.project("job")["id"], pid, True, {}, "human:t")
    monkeypatch.setattr(auto.Auto, "_work", stop)
    return store, pid


@ASK
def test_3_a_question_from_luigi_editor_run_is_kept_and_shown_with_its_options(job, monkeypatch):  # noqa: F811
    from luigi.editor import loop

    def ask(self, *a, **k):
        p = self.api.store.project("job")
        q = loop.ask(self.api.store, p["id"], None, "end", "Which end line?", ["Shop now", "Try it"])
        raise auto.Blocked("question", {"questions": [q], "message": "the footage leaves a choice open"})
    store, _ = _approved(job, monkeypatch, ask)
    auto.Auto(job["api"], "job").run()                              # the terminal's `luigi editor run`, not the page
    v = LocalBackend(store, "job", start_worker=False).plan()       # a new backend: nothing held in memory
    qid = loop.questions(store, store.project("job")["id"], "open")[-1]["id"]
    assert v["build"] == {"kind": "question", "questions": [{"id": qid, "question": "Which end line?", "options": ["Shop now", "Try it"]}]}


@ASK
def test_3_a_spend_stop_is_over_limit_and_only_an_error_is_failed(job, monkeypatch):  # noqa: F811
    def broke(self, *a, **k):
        raise auto.Blocked("error", {"code": "budget_exceeded", "message": "this project's spend limit (USD 0.10, USD 0.00 used) cannot cover USD 0.15"})
    store, _ = _approved(job, monkeypatch, broke)
    auto.Auto(job["api"], "job").run()
    assert LocalBackend(store, "job", start_worker=False).plan()["build"]["kind"] == "spend"

    def crash(self, *a, **k):
        raise RuntimeError("the cut came out at 41 s\nmore")
    monkeypatch.setattr(auto.Auto, "_work", crash)
    try:
        auto.Auto(job["api"], "job").run()
    except RuntimeError:
        pass
    assert LocalBackend(store, "job", start_worker=False).plan()["build"] == {"kind": "error", "message": "The cut came out at 41 s"}


@ASK
def test_3_build_says_when_nothing_started_and_the_page_believes_it(job):  # noqa: F811
    store, pid, _ = _waiting(job)
    plantools.decide(store, job["api"].svc, store.project("job")["id"], pid, True, {}, "human:t")     # an agent's plan: Luigi does not build it
    review = LocalBackend(store, "job", start_worker=True)
    review._ensure_worker = lambda: None
    out = planview.build(review, {})
    assert out["building"] is False and out["why"]
    assert "r.building" in fn(JS, "build"), "Building is said only when a build started"
    assert 'btn("b-p", [ic("play"),' in JS, "an unbuilt approved plan has a Build button"


# ---------------------------------------------------------------- minor findings
def test_4_cmd_enter_does_not_approve_while_typing_or_with_a_blocked_claim():
    key = fn(JS, "approveKey")
    assert "blocked(" in key
    hook = JS[JS.index('document.addEventListener("keydown"'):]
    assert "typing(e)" in hook.split("approveKey")[0]


def test_5_editable_words_have_a_strike_control():
    row = fn(JS, "titleRow")
    edit = row[row.index("if (can && t.key && !t.fixed"):row.index("} else {")]
    assert "strikeBtn(" in edit


def test_6_a_claim_with_no_beat_shows_its_words():
    assert 'label: b ? role(b.role) : q(c.text)' in fn(JS, "panel")


def test_7_ask_for_a_new_plan_sends_no_note():
    assert "The project changed since this plan was made" not in JS


@ASK
def test_8_a_pending_caption_style_is_on_the_plan_and_a_pick_rides_on_a_waiting_plan(job, monkeypatch):  # noqa: F811
    store, pid, bp = _waiting(job)
    p = store.project("job")
    prefs.record(store, "project", p["id"], "caption_preset", "karaoke.dim_to_white", "preference", {"project": p["id"]}, "human:t")
    review = LocalBackend(store, "job", start_worker=False)
    assert review.plan()["plan"]["caption_style"] == "karaoke.dim_to_white"
    assert "Captions" in fn(JS, "panel")
    row = {"id": "lk_1", "project": p["id"], "kind": "look_test", "results": {"items": [{"id": "B", "name": "Bold", "preset": "karaoke.dim_to_white"}]}}
    monkeypatch.setattr(lookview.looks, "get", lambda s, i: row)
    monkeypatch.setattr(lookview.looks, "pick", lambda s, i, c, by: row)
    fixed = []
    monkeypatch.setattr(review, "fix", lambda body: fixed.append(body) or {"ok": True})
    monkeypatch.setattr(review, "_open", lambda: type("O", (), {"doc": {"items": {"x": {}}, "brief": {}}})())
    monkeypatch.setattr(review, "_open_proposal", lambda: None)
    assert lookview.pick(review, {"id": "lk_1", "pick": "B"})["applied_to_cut"] is False and fixed == [], "the pick rides on the waiting plan"


# ---------------------------------------------------------------- second review of 5423047: a stored stop that no longer waits
def _stored(job, outcome_for, monkeypatch):  # noqa: F811
    """An approved plan of Luigi's own run whose build stopped; Auto.run is counted, not run."""
    store, pid, _ = _waiting(job)
    _builtin(store, pid)
    plantools.decide(store, job["api"].svc, store.project("job")["id"], pid, True, {}, "human:t")
    plans.record_build(store, pid, outcome_for(store, plans.get(store, pid)))
    runs = []
    monkeypatch.setattr(auto.Auto, "run", lambda self, *a, **k: runs.append(1) or {"blocked_on": None})
    review = LocalBackend(store, "job", start_worker=True)
    review._ensure_worker = lambda: None
    return store, pid, review, runs


def _wait_runs(review, runs):
    for _ in range(200):
        if runs and not (review._builder and review._builder.is_alive()):
            return
        import time
        time.sleep(0.02)


@ASK
def test_r2_a_question_answered_elsewhere_lets_the_build_go_on(job, monkeypatch):  # noqa: F811
    from luigi.editor import loop

    def ask(store, row):
        q = loop.ask(store, row["project"], row["run"], "end_line", "Which end line?", ["Shop now", "Try it"])
        return {"kind": "question", "questions": [{"id": q["id"], "question": q["question"], "options": q["options"]}]}
    store, pid, review, runs = _stored(job, ask, monkeypatch)
    assert review.plan()["build"]["kind"] == "question"
    qid = plans.get(store, pid)["build"]["questions"][0]["id"]
    loop.answer(store, qid, "Shop now", "human:t", "cli")            # answered in the terminal, not on the plan
    v = review.plan()
    _wait_runs(review, runs)
    assert v["build"] is None and runs == [1], "the answer is not shown again, and the build goes on"


@ASK
def test_r2_the_page_answer_kicks_the_build(job, monkeypatch):  # noqa: F811
    from luigi.editor import loop

    def ask(store, row):
        q = loop.ask(store, row["project"], row["run"], "end_line", "Which end line?", ["Shop now", "Try it"])
        return {"kind": "question", "questions": [{"id": q["id"], "question": q["question"], "options": q["options"]}]}
    store, pid, review, runs = _stored(job, ask, monkeypatch)
    review.answer_question({"id": plans.get(store, pid)["build"]["questions"][0]["id"], "choice": "Try it"})   # the Agents tab
    _wait_runs(review, runs)
    assert runs == [1]


@ASK
def test_r2_an_approval_decided_outside_the_page_leaves_build_or_builds(job, monkeypatch):  # noqa: F811
    from luigi.review import planview as pv

    store, pid, review, runs = _stored(job, lambda s, r: {"kind": "approval", "request": "apr_x"}, monkeypatch)
    monkeypatch.setattr(pv.approvals, "get", lambda s, a: {"id": a, "status": "declined"})
    assert review.plan()["build"] is None and runs == [], "declined: nothing pending, Build shows, nothing starts by itself"
    plans.record_build(store, pid, {"kind": "approval", "request": "apr_x"})
    monkeypatch.setattr(pv.approvals, "get", lambda s, a: {"id": a, "status": "granted"})
    review.plan()
    _wait_runs(review, runs)
    assert runs == [1], "granted in the studio: the build goes on"
    plans.record_build(store, pid, {"kind": "approval", "request": "apr_x"})
    monkeypatch.setattr(pv.approvals, "get", lambda s, a: {"id": a, "status": "pending"})
    assert review.plan()["build"]["kind"] == "approval"


def test_r2_a_loop_limit_is_a_stop_with_its_reason_not_a_failure():
    got = plans.build_outcome({"blocked_on": "limit", "limit": "time", "message": "the run has used its 30 minutes"})
    assert got == {"kind": "stopped", "message": "The run has used its 30 minutes"}
    assert plans.build_outcome({"blocked_on": "approval", "request": "apr_1"}) == {"kind": "approval", "request": "apr_1"}
    assert plans.build_outcome({"blocked_on": "job_decision", "job": "job_1"}) == {"kind": "answer", "job": "job_1"}
    assert '"Build again"' in JS and "b.message" in fn(JS, "waitsFor")
