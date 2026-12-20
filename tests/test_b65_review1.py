"""B6.5, the first independent review of 02113ee: one test per finding, each written from the reviewer's reproduction
and each failing on 02113ee (see docs/B6_5_ACCEPTANCE.md section 10)."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK, FakeGen, ctx, start  # noqa: E402

from luigi.agent import approvals  # noqa: E402
from luigi.editor import blueprint as B  # noqa: E402
from luigi.editor import brief as briefs  # noqa: E402
from luigi.editor import (  # noqa: E402
    critic,
    looks,
    loop,
    material,  # noqa: E402
    plantools,
    prefs,
    rules,
    spend,
    techniques,
)
from luigi.editor import plan as plans  # noqa: E402
from luigi.project.schema import rate_of  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402


def title(bp, text, origin, role="kicker"):
    b = copy.deepcopy(bp)
    b["titles"].append({"role": role, "text": text, "origin": origin, "beat": bp["beats"][0]["id"], "seconds": 2.0})
    return b


# ---------------------------------------------------------------- 1. a title's origin is checked, not taken on trust
@pytest.mark.parametrize("claimed", ["brief", "preference", "policy", "person"])
def test_1_written_copy_labelled_as_someone_elses_is_still_the_agents(job, claimed):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    out = pc(job, blueprint=title(bp, "Softer skin, trust us", claimed))
    assert out["error"]["code"] == "needs_decision", out
    because = {b["id"]: b["why"] for b in out["error"]["details"]["because"]}
    assert "written_copy" in because and "Softer skin, trust us" in because["written_copy"]
    got = ok(api.call("get_plan", {"project": "job"}))
    t = next(t for b in got["plan"]["beats"] for t in b["titles"] if t["text"] == "Softer skin, trust us")
    assert t["origin"] == "generated" and got["plan"]["origin_corrected"] == [{"text": "Softer skin, trust us", "claimed": claimed}]


def test_1_words_that_really_are_the_briefs_the_policys_or_a_preferences_keep_their_origin(job):  # noqa: F811
    store = job["store"]
    start(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    prefs.record(store, "project", p["id"], "cta_text", "Try it tonight", "preference", {"note": "x", "project": p["id"]}, "human:t")
    src = plans.sources(store, p["id"], doc, {"cta": {"text": "Shop now"}})
    assert plans.verify_origin("Shop now", "brief", src) == "brief"                     # the fixture's brief states it
    assert plans.verify_origin("shop now!", "policy", src) == "policy"
    assert plans.verify_origin("Try it tonight", "preference", src) == "preference"
    assert plans.verify_origin("Clarava body lotion", "brief", src) == "brief"          # the brief's own offer
    assert plans.verify_origin("Try it tonight", "brief", src) == "generated"          # not the brief's words
    assert plans.verify_origin("Shop", "person", src) == "generated"                    # no approved plan has these words of the person's


# ---------------------------------------------------------------- 2. every draft, and every redraft, has its plan and its gate
def test_2_a_redraft_is_gated_and_the_plan_beside_the_cut_is_always_the_one_proposed(job):  # noqa: F811
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    assert w["plan"]["state"] == "beside"
    b = title(d["blueprint"], "Firmer skin in 7 days, guaranteed", "generated", role="claim")
    held = pc(job, blueprint=b)
    assert held["error"]["code"] == "needs_decision" and {"written_copy", "claims"} <= {x["id"] for x in held["error"]["details"]["because"]}
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["state"] == "waiting" and "Firmer skin in 7 days, guaranteed" in [t["text"] for bb in got["plan"]["beats"] for t in bb["titles"]]
    # a redraft that sets nothing off is proposed, and the plan stored with it is the one that matches it
    b2 = copy.deepcopy(d["blueprint"])
    b2["beats"] = [x for x in b2["beats"] if x["role"] != "problem"]
    LocalBackend(store, "job", start_worker=False).decide_plan({"id": got["id"], "action": "reject", "changes": {}})
    held2 = pc(job, blueprint=b2)
    assert held2["error"]["code"] == "needs_decision" and held2["error"]["details"]["because"][0]["id"] == "changed", "after a person turned one down, the next waits"


def test_2_a_quiet_redraft_is_proposed_with_its_own_plan(job):  # noqa: F811
    api = job["api"]
    run, d, w = draft(job)
    b2 = copy.deepcopy(d["blueprint"])
    b2["beats"] = [x for x in b2["beats"] if x["role"] != "problem"]
    w2 = ok(pc(job, blueprint=b2))
    assert w2["plan"]["id"] != w["plan"]["id"]
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["id"] == w2["plan"]["id"] and got["built_as"] == w2["proposal"] and "problem" not in [x["role"] for x in got["plan"]["beats"]]


# ---------------------------------------------------------------- 3. only a person moves a plan that waits
def test_3_an_agent_cannot_take_back_the_reason_a_plan_waits(job):  # noqa: F811
    api = job["api"]
    start(job)
    a = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "show_first": True}))
    assert a["state"] == "waiting"
    b = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "show_first": False}))
    assert b["id"] == a["id"] and b["state"] == "waiting" and [x["id"] for x in b["signoff"]["because"]] == ["asked"]
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    assert pc(job, blueprint=bp)["error"]["code"] == "needs_decision"


def test_3_a_list_of_media_to_generate_cannot_shrink_once_shown(job):  # noqa: F811
    api = job["api"]
    start(job)
    gen = [{"what": "two drawn storyboards", "kind": "storyboard", "count": 2, "why": "asked"}]
    a = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "generate": gen}))
    b = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "generate": []}))
    assert b["id"] == a["id"] and b["state"] == "waiting" and b["plan"]["estimate_usd"] == 0.30 and len(b["plan"]["generate"]) == 1


# ---------------------------------------------------------------- 4. the sign-off covers the whole cut
@ASK
def test_4_nothing_can_be_added_or_taken_out_after_sign_off(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    held = pc(job, blueprint=bp)
    pid = held["error"]["details"]["plan"]
    plantools.decide(store, api.svc, store.project("job")["id"], pid, True, {}, "human:t")
    final = ok(api.call("get_plan", {"project": "job"}))["blueprint"]
    assert len(final["protect"]) >= 1
    for change in (lambda b: b["sound"].update(sfx=[{"at_s": 1.0, "kind": "hit", "gain_db": 0, "label": "LOUD"}]),
                   lambda b: b["sound"].update(gain_db=6.0),
                   lambda b: b.update(motion=[{"cap": "camera", "beat": b["beats"][0]["id"]}]),
                   lambda b: b.update(protect=[]),
                   lambda b: [c["cutaway"].update(offset_s=0.0) for c in b["beats"] if c.get("cutaway")]):
        b = copy.deepcopy(final)
        change(b)
        assert plans.blueprint_key(b) != plans.blueprint_key(final)
        out = pc(job, blueprint=b)
        assert out["error"]["code"] == "needs_decision" and "changed" in [x["id"] for x in out["error"]["details"]["because"]], out
    w = ok(pc(job, blueprint=final))                    # the approved plan itself is built
    assert w["plan"]["id"] == pid
    assert len(store.revision(store.project("job")["id"])["doc"]["constraints"]) == len(final["protect"]) * 2


# ---------------------------------------------------------------- 5. every switch is real, or shown as fixed with the reason
def test_5_a_policy_switch_is_obeyed_and_a_rule_that_cannot_be_switched_says_so():
    switchable = [i for i, _, _, _, why in rules.CARRIED if why is None]
    fixed = [i for i, _, _, _, why in rules.CARRIED if why]
    assert switchable == ["loudness_on_master", "sound_designed", "cold_open", "live_end", "min_text", "no_em_dash", "ai_presenter"]
    assert fixed == ["own_words", "asked_aspects", "no_generated_labels", "safe_zones", "two_fixes", "ask_before_spending"]
    off = {"rules": {i: False for i, *_ in rules.CARRIED}}
    assert [i for i in switchable if rules.on(off, i)] == []
    assert [i for i in fixed if not rules.on(off, i)] == [], "a fixed rule stays on whatever the policy says"


def test_5_the_sound_rules_obey_the_brand_policy(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    master = finish_render(store, w["render"]["job"], job["tmp"])
    (master.parent / "job_verification.json").write_text(json.dumps({"sound": {"music": "", "sfx": [], "stems": ["dialogue", "mix"], "audibility": {}}}))
    doc = store.revision(store.project("job")["id"])["doc"]
    r = rate_of(doc)
    assert critic.sound_defects(doc, r, master, {"lufs": -20.0}, True, {"rules": {"sound_designed": False}}) == []
    assert [x["code"] for x in critic.sound_defects(doc, r, master, {"lufs": -20.0}, True, {"rules": {"loudness_on_master": False}})] == ["sound_stems", "sound_room_tone"]


# ---------------------------------------------------------------- 6. old cuts are not nagged
def test_6_a_cut_without_a_sound_plan_gets_no_sound_or_craft_notes(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    p = store.project("job")
    doc = copy.deepcopy(store.revision(p["id"])["doc"])
    doc["sound"].pop("design")
    mat = material.load(store, p["id"], doc)
    brief = loop.latest(store, p["id"])["brief"]
    from luigi.editor import policy as P
    out = critic.inspect(doc, mat, brief, P.for_project(doc))
    assert not [x["code"] for x in out["defects"] if x["code"].startswith(("sound_", "rule_"))], out["defects"]


# ---------------------------------------------------------------- 7. the no-dash rule is about the agent's words only
def test_7_a_persons_dash_is_never_stopped_flagged_or_rewritten(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    rows = plans.claims_table({"beats": [], "titles": [{"role": "cta", "text": "Shop now – free shipping", "origin": "brief", "beat": "b1"},
                                                        {"role": "other", "text": "Mon–Fri only", "origin": "policy", "beat": "b1"}]},
                              {"required": {"facts": ["Ships Mon–Fri"]}}, {})
    assert [x["status"] for x in rows] == ["OK", "OK", "OK"] and all("dash" not in x["why"] for x in rows)
    # the agent's own dash is repaired, as a repair on that text, and the plan says so
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = title(bp, "Soft skin — simply", "generated")
    held = pc(job, blueprint=b)
    got = ok(api.call("get_plan", {"project": "job"}))
    texts = [t["text"] for bb in got["plan"]["beats"] for t in bb["titles"]]
    assert "Soft skin, simply" in texts and "Soft skin — simply" not in texts and got["plan"]["copy_repaired"] == [{"was": "Soft skin — simply", "now": "Soft skin, simply"}]
    assert held["error"]["code"] == "needs_decision" and "dash" not in json.dumps(held["error"]["details"]["because"])
    # the critic never rewrites a title for a dash
    doc2 = copy.deepcopy(doc)
    doc2["titles"] = {"ttl_0000000000000000": {"tl": {"in": 0, "out": 30}, "text": "Shop now — today", "role": "cta"}}
    assert not [x for x in rules.defects(doc2, rate_of(doc2), {}, None, None, critic._defect) if "dash" in x["code"]]


# ---------------------------------------------------------------- 8. a chosen Standard style is a choice
def test_8_a_person_who_picks_standard_keeps_it(job):  # noqa: F811
    store = job["store"]
    store_, p, doc, mat, pol = ctx(job)
    prefs.record(store, "project", p["id"], "caption_preset", "", "preference", {"look": "lok_x", "project": p["id"]}, "human:t")
    b = briefs.interpret(doc, pol, prefs.effective(store, p, doc), loop.answers(store, p["id"]))["brief"]
    assert b["caption_preset"] == "" and b["source"]["caption_preset"] == "preference"
    techniques.log_use(store, {**doc, "captions": {"cap_x": {}}}, "prj_OTHER", 1, "test")       # the brand's last cut was Standard too
    bp = B.draft(material.candidates(store, p["id"], doc, b, mat), b, pol)["blueprint"]
    note = techniques.choose(store, doc, p["id"], bp, b, pol)
    assert note["changed"] is False and note["pinned_by"] == "preference" and bp["captions"]["preset"] == ""


@ASK
def test_8_a_standard_look_pick_rides_onto_a_waiting_plan(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    bp["captions"]["preset"] = "karaoke.box_jump"
    held = pc(job, blueprint=bp)
    pid = store.project("job")["id"]
    prefs.record(store, "project", pid, "caption_preset", "", "preference", {"look": "lok_x", "project": pid}, "human:t")
    row = plantools.decide(store, api.svc, pid, held["error"]["details"]["plan"], True, {}, "human:t")
    assert row["final"]["captions"]["preset"] == "" and row["changes"]["caption_preset"] == "standard"
    w = ok(pc(job, blueprint=row["final"]))
    assert store.revision(pid, w["revision"])["doc"]["brief"]["caption_preset"] == ""


# ---------------------------------------------------------------- 9. no uv.lock in the repository
def test_9_the_repository_has_one_lock_file():
    root = Path(__file__).resolve().parents[1]
    import subprocess  # nosec B404
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "uv.lock"], capture_output=True, text=True).stdout.strip()  # nosec B603 B607
    assert tracked == "" and (root / "requirements-lock.txt").is_file()


# ---------------------------------------------------------------- 10. stems, the spend reservation, a failed look, the run key
def test_10_a_paid_look_that_stops_after_its_reservation_releases_it(job, monkeypatch):  # noqa: F811
    store = job["store"]
    f = FakeGen()
    monkeypatch.setitem(looks.PROVIDERS, "fakegen", lambda: f)
    draft(job)
    pid = store.project("job")["id"]
    spend.turn_on(store, pid, "fakegen", "human:t")
    spend.set_limit(store, pid, 1.0, "human:t")
    sheets = [{"kind": "character", "name": "Meera", "prompt": "A woman of about sixty in a linen kurta, front and back"}]
    args = {"project": "job", "run_key": job["key"], "provider": "fakegen", "sheets": sheets}
    ask = job["api"].call("make_asset_sheets", args)
    approvals.grant(store, ask["error"]["details"]["request"], "human:t", "test", exact=True)

    def boom(*a, **k):
        raise KeyboardInterrupt("cancelled")
    monkeypatch.setattr(looks, "create", boom)
    with pytest.raises(KeyboardInterrupt):
        job["api"].call("make_asset_sheets", args)
    v = spend.view(store, pid)
    assert v["spent_usd"] == 0.0 and not [e for e in spend.entries(store, pid) if e["state"] == "reserved"]


def test_10_a_look_whose_job_failed_is_shown_as_failed(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    row = looks.create(store, pid, None, "look_test", {"source": {}, "treatments": []}, {"kind": "ui"})
    jid = store.q1("SELECT id FROM jobs WHERE project=? ORDER BY created LIMIT 1", (pid,))["id"]
    looks.set_job(store, row["id"], jid)
    with store.tx() as db:
        db.execute("UPDATE jobs SET state='failed', error='ffmpeg said no' WHERE id=?", (jid,))
    got = next(x for x in looks.listing(store, pid) if x["id"] == row["id"])
    assert got["state"] == "failed" and "ffmpeg said no" in got["results"]["error"]


def test_10_the_look_test_tool_needs_the_run_key(job):  # noqa: F811
    draft(job)
    out = job["api"].call("make_look_test", {"project": "job"})
    assert out["error"]["code"] == "outside_scope"
