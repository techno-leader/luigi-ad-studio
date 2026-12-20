"""B6.5, the second independent review of bc703a1: one test per finding, from the reviewer's reproductions, each failing
on bc703a1 (see docs/B6_5_PLAN.md section 14)."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK, FakeGen, start  # noqa: E402

from luigi.agent import TOOLS, approvals, card  # noqa: E402
from luigi.editor import looks, plantools, spend  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402

CLAIM = "Cures eczema in 3 days, guaranteed"


def fx(bp, cap, params, **extra):
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][0]["id"], "cap": cap, "params": params, "reason": "emphasis", **extra}]
    return b


# ---------------------------------------------------------------- N1. text an effect draws is judged like a title
@pytest.mark.parametrize("cap,params", [
    ("typemotion", {"elements": [{"kind": "text", "text": CLAIM, "family": "Newsreader", "size": 0.05}]}),
])
def test_n1_text_in_any_effect_is_the_agents_and_waits_with_its_claim(job, cap, params):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    out = pc(job, blueprint=fx(bp, cap, params))
    assert out["error"]["code"] == "needs_decision", out
    because = {b["id"] for b in out["error"]["details"]["because"]}
    assert {"written_copy", "claims"} <= because
    got = ok(api.call("get_plan", {"project": "job"}))
    shown = [t for b in got["plan"]["beats"] for t in b["titles"] if t["text"] == CLAIM]
    assert shown and shown[0]["origin"] == "generated" and shown[0]["role"] == "effect text"
    assert any(c["text"] == CLAIM and c["status"] in ("WATCH", "STOP") for c in got["plan"]["claims"])


@pytest.mark.parametrize("cap,params", [("composite", {"overlay": {"headline": CLAIM}}), ("sting", {"lines": ["New", CLAIM]}),
                                        ("product", {"endcard": {"cta": CLAIM}})])
def test_n1_an_effect_whose_words_cannot_be_read_is_refused_in_an_agents_draft(job, cap, params):  # noqa: F811
    """Since the fifth review (docs/B6_5_PLAN.md section 17): a capability outside the agent allow list is refused."""
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    out = pc(job, blueprint=fx(bp, cap, params))
    assert out["error"]["code"] == "invalid_ops" and f"({cap!r})" in out["error"]["message"] and "may not use" in out["error"]["message"]


def test_n1_effect_text_claiming_someone_elses_words_is_checked_and_its_dash_repaired(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = fx(bp, "typemotion", {"elements": [{"kind": "text", "text": "Soft — so soft", "origin": "brief"}]}, origin="brief")
    pc(job, blueprint=b)
    got = ok(api.call("get_plan", {"project": "job"}))
    texts = {t["text"]: t for bb in got["plan"]["beats"] for t in bb["titles"]}
    assert "Soft, so soft" in texts and texts["Soft, so soft"]["origin"] == "generated"
    assert any(x["claimed"] == "brief" for x in got["plan"]["origin_corrected"])
    assert got["plan"]["copy_repaired"] == [{"was": "Soft — so soft", "now": "Soft, so soft"}]


def test_n1_the_creators_own_words_in_an_effect_keep_their_origin(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    line = bp["beats"][0]["text"]
    out = pc(job, blueprint=fx(bp, "typemotion", {"elements": [{"kind": "text", "text": line}]}, origin="source"))
    assert out["ok"], out                              # a quote of what she said is not written copy
    got = ok(api.call("get_plan", {"project": "job"}))
    assert [t["origin"] for bb in got["plan"]["beats"] for t in bb["titles"] if t["text"] == line] == ["source"]


# ---------------------------------------------------------------- N2. a refused draft leaves no plan behind
def test_n2_a_refused_redraft_does_not_replace_the_plan_beside_the_cut(job):  # noqa: F811
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    bp = d["blueprint"]
    results = []
    for i in range(1, 5):
        b = copy.deepcopy(bp)
        b["beats"][0]["reason"] = f"variant {i}"
        results.append(pc(job, blueprint=b))
    built = [r for r in results if r["ok"]]
    refused = [r for r in results if not r["ok"]]
    assert built and refused and all(r["error"]["code"] == "loop_limit" for r in refused)
    got = ok(api.call("get_plan", {"project": "job"}))
    open_prop = store.q1("SELECT id FROM review_proposals WHERE state='open' ORDER BY rowid DESC LIMIT 1")["id"]
    assert got["built_as"] == open_prop == built[-1]["data"]["proposal"], "the plan beside the cut is the cut's own"
    assert got["plan"]["beats"][0]["reason"] == f"variant {len(built)}"
    pid = store.project("job")["id"]
    assert not store.q("SELECT id FROM editor_plans WHERE project=? AND state='beside' AND proposal IS NULL", (pid,)), "no plan that never became a cut"


# ---------------------------------------------------------------- N3. the Desktop card is drawn for every tool that can raise an approval
def test_n3_every_b65_tool_that_can_ask_carries_the_card():
    for name in ("propose_plan", "make_look_test", "make_asset_sheets", "make_voice_test", "propose_change", "apply_small_fix"):
        assert name in TOOLS and name in card.CARD_TOOLS, name


# ---------------------------------------------------------------- 7. a person's dash goes through check, propose_change and decide
@pytest.mark.parametrize("job", [{"cta": "Shop now \u2014 while it lasts"}], indirect=True)     # no claim in it: the claims check is not what this tests
def test_7_a_briefs_dashed_end_line_is_built_as_written(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    assert d["check"]["valid"], d["check"]["problems"]
    w = ok(pc(job, blueprint=d["blueprint"]))
    doc = store.revision(store.project("job")["id"], w["revision"])["doc"]
    assert [t["text"] for t in doc["titles"].values()] == ["Shop now \u2014 while it lasts"]


@ASK
def test_7_a_title_the_person_types_with_a_dash_is_approved_as_typed(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    held = pc(job, blueprint=bp)
    pid = store.project("job")["id"]
    last = bp["beats"][-1]["id"]
    row = plantools.decide(store, api.svc, pid, held["error"]["details"]["plan"], True, {"titles": {last: "Shop now – free shipping"}}, "human:t")
    assert [t["text"] for t in row["final"]["titles"]] == ["Shop now – free shipping"]
    w = ok(pc(job, blueprint=row["final"]))
    assert [t["text"] for t in store.revision(pid, w["revision"])["doc"]["titles"].values()] == ["Shop now – free shipping"]


# ---------------------------------------------------------------- N4 and the minor items
def test_n4_a_paid_look_the_limit_cannot_cover_is_refused_before_asking(job, monkeypatch):  # noqa: F811
    store = job["store"]
    f = FakeGen()
    monkeypatch.setitem(looks.PROVIDERS, "fakegen", lambda: f)
    draft(job)
    pid = store.project("job")["id"]
    spend.turn_on(store, pid, "fakegen", "human:t")
    sheets = [{"kind": "character", "name": "Meera", "prompt": "A woman of about sixty in a linen kurta, front and back"}]
    args = {"project": "job", "run_key": job["key"], "provider": "fakegen", "sheets": sheets}
    out = job["api"].call("make_asset_sheets", args)
    assert out["error"]["code"] == "budget_exceeded" and "request_spend" in out["error"]["fix"] and approvals.listing(store, pid, "pending") == []
    spend.set_limit(store, pid, 2.0, "human:t")
    out = job["api"].call("make_asset_sheets", args)
    cost = out["error"]["details"]["facts"]["cost"]
    assert "this project's spend limit (USD 2.00, USD 0.00 used)" in cost and "approval's limit" not in cost
    # the page grants a priced call exactly, whatever its tick box said
    from types import SimpleNamespace

    from luigi.web.server import Studio
    Studio.decide_approval(SimpleNamespace(_store=lambda: store), {"id": out["error"]["details"]["request"], "action": "approve", "exact": False}, {})
    g = approvals.get(store, out["error"]["details"]["request"])
    assert g["actions"]["exact"] is True and "render" not in g["actions"]["jobs"] and not set(approvals.ROUTINE_OPS) & set(g["actions"]["ops"])


def test_n4_a_tweaked_blueprint_keeps_the_reasons_a_waiting_plan_gave(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    gen = [{"what": "hero image", "kind": "image", "count": 2, "why": "x"}]
    r1 = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "blueprint": bp, "show_first": True, "generate": gen}))
    assert {"asked", "generates", "costs"} <= {f["id"] for f in r1["signoff"]["because"]}
    b2 = copy.deepcopy(bp)
    b2["beats"][0]["reason"] = "same shots, new wording"
    r2 = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "blueprint": b2}))
    assert r2["state"] == "waiting" and {"asked", "generates", "costs"} <= {f["id"] for f in r2["signoff"]["because"]} and len(r2["plan"]["generate"]) == 1
    out = pc(job, blueprint=b2)
    assert out["error"]["code"] == "needs_decision" and {"asked", "generates", "costs"} <= {b["id"] for b in out["error"]["details"]["because"]}


@pytest.mark.parametrize("text,ok_", [("Shop", False), ("now", False), ("ad", False), ("body lotion", False), ("Shop now", True),
                                      ("Clarava body lotion", True), ("women 45+ with dry skin", True), ("honest and warm", True)])
def test_n4_a_fragment_of_the_brief_does_not_prove_whose_words_a_title_is(text, ok_):
    src = {"brief": [BRIEF["text"], BRIEF["cta"], BRIEF["offer"], BRIEF["audience"]]}
    assert (plans.verify_origin(text, "brief", src) == "brief") is ok_
