"""B6.5, the third independent review of 88bec22: one test per finding, from the reviewer's reproductions, each
failing on 88bec22 (see docs/B6_5_PLAN.md section 15)."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK, start  # noqa: E402

from luigi.agent import approvals  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.editor import plantools  # noqa: E402

CLAIM = "Cures eczema in 3 days, guaranteed"


def fx(bp, *effects):
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][min(i, len(bp["beats"]) - 1)]["id"], "reason": "r", **e} for i, e in enumerate(effects)]
    return b


# ---------------------------------------------------------------- N1. every drawn string, whatever its key
CASES = [
    ("endcard offer", "product", {"mode": "packshot", "endcard": {"offer": "Flat 90% off, clinically proven"}}),
    ("endcard sub", "product", {"mode": "packshot", "endcard": {"sub": CLAIM}}),
    ("compare labels", "compare", {"labels": ["Before", "Cured in 3 days"]}),
    ("counter suffix", "typemotion", {"elements": [{"kind": "counter", "to": 98, "suffix": "% saw eczema gone in 3 days"}]}),
    ("counter prefix", "typemotion", {"elements": [{"kind": "counter", "to": 98, "prefix": "Cures eczema: "}]}),
    ("ui reviews name", "typemotion", {"elements": [{"kind": "ui", "d": {"reviews": [{"name": "Dr A. Sharma, MD"}]}}]}),
    ("ui thanks", "typemotion", {"elements": [{"kind": "ui", "d": {"thanks": CLAIM}}]}),
    ("ui store", "typemotion", {"elements": [{"kind": "ui", "d": {"store": "Dermatologist Approved Store"}}]}),
    ("ui items body", "typemotion", {"elements": [{"kind": "ui", "d": {"items": [{"body": CLAIM}]}}]}),
    ("ui button", "typemotion", {"elements": [{"kind": "ui", "d": {"button": "Cure it now"}}]}),
    ("split panels", "split", {"panels": [{"label": CLAIM}]}),
    ("non-str text", "typemotion", {"elements": [{"kind": "text", "text": {"en": CLAIM}}]}),
    ("list of lists", "typemotion", {"elements": [{"kind": "text", "lines": [[CLAIM]]}]}),
    ("upper key", "typemotion", {"elements": [{"kind": "text", "TEXT": CLAIM}]}),
    ("unknown key", "typemotion", {"elements": [{"kind": "text", "strings": [CLAIM]}]}),
]


@pytest.mark.parametrize("name,cap,params", CASES, ids=[c[0] for c in CASES])
def test_n1_a_string_any_effect_draws_is_seen_whatever_its_key(job, name, cap, params):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    out = pc(job, blueprint=fx(bp, {"cap": cap, "params": params}))
    # never built unread: it waits with its words on the plan, or (since the fifth review) an agent's draft is refused
    # when Luigi cannot read the effect's words as drawn (a capability outside the allow list, keys the renderer refuses)
    if out["error"]["code"] == "invalid_ops":
        assert f"({cap!r})" in out["error"]["message"], out
        return
    assert out["error"]["code"] == "needs_decision", out
    assert "written_copy" in {b["id"] for b in out["error"]["details"]["because"]}


def test_n1_settings_are_not_text():
    """Keys the engine reads as settings, and values that are plainly colours, numbers or ratios, are not screen text."""
    bp = {"beats": [{"id": "b1"}], "effects": [
        {"beat": "b1", "cap": "colour", "params": {"method": "neutral", "region": "auto", "lighting": "auto"}},
        {"beat": "b1", "cap": "transition", "params": {"name": "InkBleed", "kind": "squircle", "ease": "default_in_out"}},
        {"beat": "b1", "cap": "typemotion", "params": {"elements": [{"kind": "text", "font": "Newsreader", "colour": "#FFFFFF", "size": "64px", "at": "9:16"}]}}]}
    assert plans.screen_texts(bp) == []


def test_n1_every_capabilitys_string_settings_are_classified():
    """A capability's string default is either a setting (never drawn) or reviewed as drawn. A new key that is neither
    fails here, so it is classified before an agent can put words on screen through it."""
    from luigi.edit.registry import all_caps

    found = {}

    def walk(n, k, cap):
        if isinstance(n, dict):
            for kk, v in n.items():
                walk(v, kk, cap)
        elif isinstance(n, list):
            for v in n:
                walk(v, k, cap)
        elif isinstance(n, str) and k is not None:
            found.setdefault((cap, str(k)), n)
    for name, c in all_caps().items():
        walk(getattr(c, "defaults", {}) or {}, None, name)
    from luigi.edit import screentext
    unknown = sorted(f"{cap}.{k}" for (cap, k) in found if plans.drawn_key(k, cap) and k not in plans.DRAWN_KEYS and k.lower() not in screentext.settings_of(cap))
    assert unknown == [], f"classify these keys in luigi/editor/plan.py (NOT_DRAWN or DRAWN_KEYS) or luigi/edit/screentext.py SETTINGS: {unknown}"
    # and the reviewed drawn ones are collected
    bp = {"beats": [{"id": "b1"}], "effects": [{"beat": "b1", "cap": "compare", "params": {"labels": ["Before", "After"]}}]}
    assert [t["text"] for t in plans.screen_texts(bp)] == ["Before", "After"]


# ---------------------------------------------------------------- N5. the person can strike or reword exactly one string
@ASK
def test_n5_striking_an_effects_text_on_the_plan_keeps_it_out_of_the_cut(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    first = bp["beats"][0]["id"]
    b = copy.deepcopy(bp)
    b["titles"].append({"role": "headline", "text": "Soft skin, simply", "origin": "generated", "beat": first, "seconds": 2.0})
    b["effects"] = [{"beat": first, "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": CLAIM}]}, "reason": "r"}]
    held = pc(job, blueprint=b)
    pid = store.project("job")["id"]
    row = plans.get(store, held["error"]["details"]["plan"])
    shown = {t["text"]: t["key"] for t in row["plan"]["beats"][0]["titles"]}
    assert shown[CLAIM] == "effects[0]:params.elements[0].text" and shown["Soft skin, simply"].startswith("title:")
    got = plantools.decide(store, api.svc, pid, row["id"], True, {"texts": {shown[CLAIM]: None, shown["Soft skin, simply"]: "Softer, gently"}}, "human:t")
    final = got["final"]
    assert CLAIM not in str(final["effects"]) and "Softer, gently" in [t["text"] for t in final["titles"]] and "Soft skin, simply" not in str(final["titles"])
    w = ok(pc(job, blueprint=final))                 # the approved plan builds as approved: the keys match
    doc = store.revision(pid, w["revision"])["doc"]
    assert CLAIM not in str(doc) and "Softer, gently" in [t["text"] for t in doc["titles"].values()]


@ASK
def test_n5_rewording_an_effects_text_makes_it_the_persons(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = fx(bp, {"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Before"}, {"kind": "text", "text": "Cured in 3 days"}]}})
    held = pc(job, blueprint=b)
    pid = store.project("job")["id"]
    key = "effects[0]:params.elements[1].text"
    got = plantools.decide(store, api.svc, pid, held["error"]["details"]["plan"], True, {"texts": {key: "After a month"}}, "human:t")
    assert [e["text"] for e in got["final"]["effects"][0]["params"]["elements"]] == ["Before", "After a month"]
    assert plans.blueprint_key(got["final"]) == got["final_key"]
    assert {t["text"]: t["origin"] for t in got["final"]["screen_text"]}["After a month"] == "person"
    w = ok(pc(job, blueprint=got["final"]))
    assert "Cured in 3 days" not in str(store.revision(pid, w["revision"])["doc"])


# ---------------------------------------------------------------- N7, N8, the N2 note
def test_n7_a_look_test_approved_on_the_page_is_exact(job):  # noqa: F811
    from luigi.web.server import Studio

    store, api = job["store"], job["api"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    out = api.call("make_look_test", {"project": "job", "run_key": job["key"]})
    rid = out["error"]["details"]["request"]
    Studio.decide_approval(SimpleNamespace(_store=lambda: store), {"id": rid, "action": "approve"}, {})
    g = approvals.get(store, rid)
    assert g["actions"].get("exact") is True and g["actions"]["jobs"] == ["look"]


def test_n8_an_effect_on_a_beat_that_does_not_exist_is_refused(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": "b99", "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": CLAIM}]}, "reason": "r"}]
    out = pc(job, blueprint=b)
    assert out["error"]["code"] == "invalid_ops" and "b99" in out["error"]["message"]


def test_n2_a_waiting_redraft_keeps_the_plan_of_the_cut_in_review(job):  # noqa: F811
    from luigi.review.local import LocalBackend

    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    b = copy.deepcopy(d["blueprint"])
    b["titles"].append({"role": "claim", "text": "Firmer skin in 7 days, guaranteed", "origin": "generated", "beat": b["beats"][0]["id"], "seconds": 2.0})
    held = pc(job, blueprint=b)
    assert held["error"]["code"] == "needs_decision"
    cut = plans.get(store, w["plan"]["id"])
    assert cut["state"] == "beside" and cut["proposal"] == w["proposal"], "the open cut's own plan is not superseded"
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["state"] == "waiting" and got["plan_of_open_cut"] == {"id": cut["id"], "built_as": w["proposal"]}
    v = LocalBackend(store, "job", start_worker=False).plan()["plan"]
    assert v["state"] == "waiting" and v["cut_plan"]["id"] == cut["id"] and v["cut_plan"]["built_as"] == w["proposal"]


# ---------------------------------------------------------------- the claim check and the written-copy trigger are separate switches
def test_the_claim_check_and_the_written_copy_trigger_are_separate_switches(job):  # noqa: F811
    """Ravindra (2 Dec 2026): on-screen words are the agent's to choose. Whether agent copy with no claim should still
    make the plan wait is put to him; until then both triggers stay on by default, and each can be switched off alone."""
    from luigi.editor import loop, material
    from luigi.editor import policy as P

    api, store = job["api"], job["store"]
    start(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    pol, mat, run = P.for_project(doc), material.load(store, p["id"], doc), loop.latest(store, p["id"])
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]

    def waits_for(b):
        b = plantools.prepare_bp(store, p["id"], doc, pol, b)[0]
        so = plans.signoff(plans.fired(plans.compose(b, doc, mat, run["brief"], pol), doc, run["brief"], store, p["id"], run), plans.settings(store, p["id"]))
        return {x["id"] for x in so["because"]} if so["required"] else set()
    plain = fx(bp, {"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Soft skin, simply"}]}})
    claim = fx(bp, {"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": CLAIM}]}})
    assert plans.settings(store, p["id"])["off"] == [] and waits_for(plain) == {"written_copy"} and waits_for(claim) == {"written_copy", "claims"}
    plans.set_settings(store, p["id"], None, ["written_copy"], "human:t")    # agent copy alone no longer waits...
    assert waits_for(plain) == set() and waits_for(claim) == {"claims"}      # ...but a claim in it still does
    plans.set_settings(store, p["id"], None, ["claims"], "human:t")
    assert waits_for(claim) == {"written_copy"}
    plans.set_settings(store, p["id"], None, [], "human:t")
