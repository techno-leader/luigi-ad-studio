"""B6.5 the plan step and the look work: the plan a person reads, when it waits for them (the triggers and the
setting), that only a person approves it, that their changes are built and recorded, the built-in driver, the free
look test, and the paid asset sheets and voice tests behind the provider switch, the named approval and the spend limit
(against a stand-in provider: nothing here calls a real one)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF, finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401

from luigi.agent import TOOLS, approvals  # noqa: E402
from luigi.editor import auto, looks, loop, material, plantools, spend  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.editor import policy as policy_mod  # noqa: E402
from luigi.jobs import Worker  # noqa: E402
from luigi.providers.base import Provider, Result  # noqa: E402
from luigi.review import lookview, planview  # noqa: E402
from luigi.review.backend import ReviewError  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

ASK = pytest.mark.parametrize("job", [{"text": BRIEF["text"] + " Show me the plan first."}], indirect=True)


def start(j, **kw):
    run = ok(j["api"].call("start_edit_run", {"project": "job", **kw}))
    j["key"] = run["run_key"]
    return run


def ctx(j):
    store = j["store"]
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    return store, p, doc, material.load(store, p["id"], doc), policy_mod.for_project(doc)


# ---------------------------------------------------------------- what the plan holds
def test_a_simple_job_goes_straight_to_a_cut_with_the_plan_beside_it(job):  # noqa: F811
    api, store = job["api"], job["store"]
    run, d, w = draft(job)                             # no trigger fires: the draft is proposed as before
    assert w["plan"]["state"] == "beside"
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["state"] == "beside" and got["built_as"] == w["proposal"] and got["signoff"]["required"] is False
    pl = got["plan"]
    assert [b["role"] for b in pl["beats"]] == [b["role"] for b in d["blueprint"]["beats"]] and pl["seconds"] == pytest.approx(d["check"]["seconds"], abs=0.05)
    first = pl["beats"][0]
    assert len(first["frames"]) == 3 and all(f["asset"] == first["line"]["asset"] and isinstance(f["frame"], int) for f in first["frames"])
    assert first["line"]["origin"] == "source" and first["line"]["written"] is False and first["line"]["name"] == "take1.mp4"
    assert [h["layer"] for h in first["sound"]][:2] == ["voice", "room_tone"]
    cut = next(b for b in pl["beats"] if b["cutaway"])
    assert cut["cutaway"]["name"] == "bottle.mp4" and isinstance(cut["cutaway"]["frame"], int)
    end = pl["beats"][-1]["titles"][0]
    assert end == {"key": "title:0", "text": "Shop now", "role": "cta", "origin": "brief", "written": True, "seconds": 2.5}     # written, by the person's own brief
    # the claims table: every line, whose words, and a status; a creator's "after two weeks" is a note, not a stop
    by = {c["text"]: c for c in pl["claims"]}
    assert by["Shop now"]["origin"] == "brief" and by["Shop now"]["status"] == "OK"
    assert all(c["status"] in ("OK", "NOTE") for c in pl["claims"]) and pl["generate"] == [] and pl["estimate_usd"] == 0
    # the review page shows it beside the cut
    v = LocalBackend(store, "job", start_worker=False).plan()
    assert v["plan"]["state"] == "beside" and v["plan"]["can_decide"] is False and v["plan"]["built_as"] and v["plan"]["words"] == "Built"
    assert "settings" not in v and "looks" not in v and "repeated" not in v, "plan v2: the page shows the plan only"
    assert plans.settings(store, store.project("job")["id"])["mode"] == "auto"


def test_claims_whose_words_and_what_waits():
    bp = {"beats": [{"id": "b1", "role": "hook", "text": "This is honestly a miracle for my skin", "text_origin": "source"},
                    {"id": "b2", "role": "proof", "text": "After two weeks it feels so soft", "text_origin": "source"}],
          "titles": [{"role": "cta", "text": "Shop now", "origin": "policy", "beat": "b2"}, {"role": "claim", "text": "Firmer skin in 14 days", "origin": "generated", "beat": "b2"},
                     {"role": "claim", "text": "Guaranteed results", "origin": "generated", "beat": "b1"}, {"role": "claim", "text": "Clinically shown to hydrate", "origin": "generated", "beat": "b1"}]}
    pol = {"forbidden_claims": ["miracle", "guaranteed"], "approved_claims": ["clinically shown to hydrate"]}
    rows = {r["text"]: r for r in plans.claims_table(bp, {"required": {"facts": ["free shipping over 50 dollars"]}}, pol)}
    assert rows["This is honestly a miracle for my skin"]["status"] == "WATCH" and "forbids" in rows["This is honestly a miracle for my skin"]["why"]
    assert rows["After two weeks it feels so soft"]["status"] == "OK"
    assert rows["Firmer skin in 14 days"]["status"] == "WATCH" and "no approved claim" in rows["Firmer skin in 14 days"]["why"]
    assert rows["Guaranteed results"]["status"] == "STOP" and rows["Clinically shown to hydrate"]["status"] == "OK" and rows["Shop now"]["status"] == "OK"
    assert rows["free shipping over 50 dollars"]["where"] == "required by the brief"
    assert plans.claims_table({"beats": [{"id": "b", "role": "proof", "text": "it worked in 3 days honestly", "text_origin": "source"}], "titles": []}, {}, {})[0]["status"] == "NOTE"


# ---------------------------------------------------------------- the triggers and the setting
def test_each_trigger_fires_for_its_own_reason_and_the_setting_decides(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    store, p, doc, mat, pol = ctx(job)
    brief = loop.latest(store, p["id"])["brief"]
    run = loop.latest(store, p["id"])
    fire = lambda b=bp, d=doc, gen=None, **kw: [f["id"] for f in plans.fired(plans.compose(b, d, mat, brief, pol, gen), d, brief, store, p["id"], run, **kw)]  # noqa: E731
    assert fire() == []
    asked = copy.deepcopy(doc)
    asked["brief"]["text"] += " Please show me a storyboard first."
    assert fire(d=asked) == ["asked"] and fire(asked=True) == ["asked"]
    wrote = copy.deepcopy(bp)
    wrote["titles"].append({"role": "kicker", "text": "Soft skin, simply", "origin": "generated", "beat": bp["beats"][0]["id"], "seconds": 2.0})
    assert fire(b=wrote) == ["written_copy"]
    wrote["titles"][-1]["text"] = "Softer skin in 7 days"
    assert fire(b=wrote) == ["written_copy", "claims"]
    gen = plantools.cost_items([{"what": "a pump close-up", "kind": "video", "seconds": 5, "why": "no b-roll of the pump"}, {"what": "room tone", "kind": "room_tone"}])
    assert [g["estimate_usd"] for g in gen] == [0.56, 0.02] and gen[0]["model"] == "fal-ai/kling-video/v3/standard/image-to-video"
    assert fire(gen=gen) == ["generates", "costs"]
    unsure = copy.deepcopy(bp)
    unsure["beats"][1]["confidence"] = 0.3
    assert fire(b=unsure) == ["low_confidence"] and fire(material_question=True) == ["low_confidence"]
    assert fire(agent_read=[{"field": "audience", "value": "everyone"}, {"field": "goal", "value": "x"}]) == ["ambiguous"]
    assert fire(agent_read=[{"field": "goal", "value": "x"}, {"field": "forbidden", "value": ["no jump cuts"]}]) == []      # they decide nothing about the cut
    # the setting: automatic by default; a trigger can be switched off, money and generated media cannot; never still stops for those
    st = plans.settings(store, p["id"])
    assert st["mode"] == "auto" and [t["id"] for t in st["triggers"] if not t["can_switch_off"]] == ["generates", "costs", "changed"]
    f_w = plans.fired(plans.compose(wrote, doc, mat, brief, pol), doc, brief, store, p["id"], run)
    f_g = plans.fired(plans.compose(bp, doc, mat, brief, pol, gen), doc, brief, store, p["id"], run)
    assert plans.signoff(f_w, st)["required"] and plans.signoff([], st)["required"] is False
    st = plans.set_settings(store, p["id"], None, ["written_copy", "claims"], "human:t")
    so = plans.signoff(f_w, st)
    assert so["required"] is False and [x["id"] for x in so["switched_off"]] == ["written_copy", "claims"]
    with pytest.raises(ValueError, match="always wait for a person"):
        plans.set_settings(store, p["id"], None, ["costs"], "human:t")
    st = plans.set_settings(store, p["id"], "never", [], "human:t")
    assert plans.signoff(f_w, st)["required"] is False and plans.signoff(f_g, st)["required"] is True
    st = plans.set_settings(store, p["id"], "always", None, "human:t")
    assert plans.signoff([], st)["required"] is True and plans.signoff([], st)["because"][0]["id"] == "always"
    with pytest.raises(ValueError):
        plans.set_settings(store, p["id"], "sometimes", None, "human:t")


# ---------------------------------------------------------------- the gate, and the person's sign-off
@ASK
def test_a_plan_that_waits_holds_the_draft_until_a_person_approves_and_their_changes_are_built(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    head = store.project("job")["head"]
    held = pc(job, blueprint=bp)
    assert held["error"]["code"] == "needs_decision" and "sign-off" in held["error"]["message"] and held["error"]["details"]["because"][0]["id"] == "asked"
    assert store.project("job")["head"] == head, "nothing is built while the plan waits"
    pid = held["error"]["details"]["plan"]
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["id"] == pid and got["state"] == "waiting" and "blueprint" not in got
    assert pc(job, blueprint=bp)["error"]["code"] == "needs_decision"      # asking again changes nothing
    # no tool approves a plan, and the agent's own client cannot decide it
    assert not [t for t in TOOLS if "plan" in t and t not in ("propose_plan", "get_plan")]
    review = LocalBackend(store, "job", start_worker=False)
    v = review.plan()["plan"]
    assert v["state"] == "waiting" and v["can_decide"] and v["signoff"]["because"][0]["why"].startswith("The brief asks") and review.plan_brief()["state"] == "waiting"
    cut = next(b for b in v["plan"]["beats"] if b["cutaway"])
    last = v["plan"]["beats"][-1]["id"]
    # dropping the opening leaves no hook: refused, in words for the page
    with pytest.raises(ReviewError, match="no longer fits the format"):
        review.decide_plan({"id": pid, "action": "approve", "changes": {"drop_beats": [v["plan"]["beats"][0]["id"]]}})
    changes = {"drop_cutaways": [cut["id"]], "titles": {last: "Try it tonight"}, "sound": {"off": {"accent": [last]}, "room_tone": {"under_voice_lu": 28}},
               "notes": {cut["id"]: "the bottle shot is too dark"}, "junk": True}
    out = review.decide_plan({"id": pid, "action": "approve", "changes": changes})
    assert out["plan"]["state"] == "approved" and out["building"] is False
    assert out["changes"] == [f"removed the b-roll from the {cut['role']} beat", f'reworded the title on the {v["plan"]["beats"][-1]["role"]} beat to "Try it tonight"',
                              "set room tone to 28 dB", f'switched the accent off on the {v["plan"]["beats"][-1]["role"]} beat', f"note on the {cut['role']} beat: the bottle shot is too dark"]
    with pytest.raises(ReviewError):
        review.decide_plan({"id": pid, "action": "approve"})                 # decided once
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["state"] == "approved" and got["notes_for_you"] == {cut["id"]: "the bottle shot is too dark"} and len(got["persons_changes"]) == 5
    # the original blueprint is no longer what was approved: it would need its own sign-off
    assert pc(job, blueprint=bp)["error"]["code"] == "needs_decision"
    review2 = LocalBackend(store, "job", start_worker=False)
    again = review2.plan()["plan"]
    assert again["state"] == "waiting"
    review2.decide_plan({"id": again["id"], "action": "reject", "changes": {}})
    # the approved one is built through propose_change like any draft, and the cut carries the person's changes
    w = ok(pc(job, blueprint=got["blueprint"]))
    assert w["plan"] == {"id": pid, "state": "approved"} and w["proposal"]
    doc = store.revision(store.project("job")["id"])["doc"]
    cut_item = [it for it in doc["items"].values() if it["track"] == "V2"]
    assert len(cut_item) == len([b for b in bp["beats"] if b.get("cutaway")]) - 1
    (title,) = doc["titles"].values()
    assert title["text"] == "Try it tonight" and "person copy" in title["label"]
    assert doc["sound"]["sfx"] == [] and doc["sound"]["design"]["room_tone"]["under_voice_lu"] == 28.0 and doc["sound"]["design"]["off"]["accent"] == [last]
    assert ok(api.call("get_plan", {"project": "job", "plan": pid}))["built_as"] == w["proposal"]
    assert review.proposal() is not None, "the cut is still a change the person accepts"


@ASK
def test_the_builtin_driver_stops_at_a_waiting_plan_and_builds_what_was_approved(job, tmp_path):  # noqa: F811
    store = job["store"]
    api = auto.api_for(store, "job", start_worker=lambda s: None)
    wait = lambda api_, jid: (finish_render(store, jid, job["tmp"]), api_.jobs.status(jid))[1]  # noqa: E731
    one = auto.Auto(api, "job", wait=wait).run()
    assert one["blocked_on"] == "plan" and one["plan"].startswith("pln_") and one["because"][0]["id"] == "asked"
    two = auto.Auto(api, "job", wait=wait).run()
    assert two["blocked_on"] == "plan" and two["plan"] == one["plan"], "running it again does not get round the plan"
    review = LocalBackend(store, "job", start_worker=False)
    v = review.plan()["plan"]
    assert v["builtin"] is True
    cut = next(b for b in v["plan"]["beats"] if b["cutaway"])
    review.decide_plan({"id": one["plan"], "action": "approve", "changes": {"drop_cutaways": [cut["id"]]}})
    three = auto.Auto(api, "job", wait=wait).run()
    assert three["blocked_on"] == "review", three
    doc = store.revision(store.project("job")["id"])["doc"]
    n_cut = len([b for b in v["plan"]["beats"] if b["cutaway"]])
    assert len([it for it in doc["items"].values() if it["track"] == "V2"]) == n_cut - 1
    assert review.plan()["plan"]["built_as"]


@ASK
def test_a_plan_turned_down_stays_down_and_the_same_change_twice_is_offered_not_applied(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    held = pc(job, blueprint=bp)
    review = LocalBackend(store, "job", start_worker=False)
    review.decide_plan({"id": held["error"]["details"]["plan"], "action": "reject", "changes": {"notes": {bp["beats"][0]["id"]: "wrong opening"}}})
    got = ok(api.call("get_plan", {"project": "job"}))
    assert got["state"] == "rejected" and "asked for changes" in got["next"] and list(got["notes_for_you"].values()) == ["wrong opening"]
    # recorded plan changes: one plan is not a habit, two are offered (and nothing is applied by itself)
    pid = store.project("job")["id"]
    assert plans.repeated_changes(store, pid) == []
    for _ in range(2):
        row = plans.save(store, pid, None, store.project("job")["head"], bp, plans.compose(bp, *ctx(job)[2:4], loop.latest(store, pid)["brief"], ctx(job)[4]), {"required": True, "because": []},
                         {"kind": "agent", "name": "t"})
        plans.decide(store, row["id"], True, {"sound": {"room_tone": {"on": False}}, "drop_cutaways": ["b3"]}, bp, None, "human:t")
    rep = {(r["key"], r["value"]): r["times"] for r in plans.repeated_changes(store, pid)}
    assert rep == {("sound_room_tone", False): 2, ("broll", "less"): 2}
    shown = {r["key"]: r for r in planview.repeated(review)}
    assert shown["sound_room_tone"]["can_save"] and not shown["sound_room_tone"]["saved"] and not shown["broll"]["can_save"]
    # saving it is the person's act on the page; the next draft's sound plan then starts from it
    with pytest.raises(ReviewError):
        review.remember_plan_change({"key": "sound_cut_whoosh", "value": True})       # not something they did twice
    review.remember_plan_change({"key": "sound_room_tone", "value": False})
    assert {r["key"]: r["saved"] for r in planview.repeated(review)}["sound_room_tone"] is True
    from luigi.editor import brief as brief_mod
    from luigi.editor import prefs
    store2, p2, doc2, mat2, pol2 = ctx(job)
    b2 = brief_mod.interpret(doc2, pol2, prefs.effective(store2, p2, doc2), loop.answers(store2, p2["id"]))["brief"]
    assert b2["sound_changes"] == {"room_tone": {"on": False}} and b2["source"]["sound_changes"] == "preference"
    from luigi.editor import blueprint as B
    d2 = B.draft(material.candidates(store2, p2["id"], doc2, b2, mat2), b2, pol2)["blueprint"]
    from luigi.editor import sound as sound_mod
    assert d2["sound"]["changes"] == {"room_tone": {"on": False}} and sound_mod.plan(d2, doc2, mat2)["design"]["room_tone"]["on"] is False


def test_propose_plan_composes_costs_and_waits_when_something_would_be_generated(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    out = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"]}))
    assert out["state"] == "beside" and "did not need a sign-off" in out["next"] and out["plan"]["generate"] == []
    out = ok(api.call("propose_plan", {"project": "job", "run_key": job["key"], "generate": [{"what": "two drawn storyboards", "kind": "storyboard", "count": 2, "why": "the person asked"}]}))
    assert out["state"] == "waiting" and [b["id"] for b in out["signoff"]["because"]] == ["generates", "costs"] and out["plan"]["estimate_usd"] == 0.30
    assert out["plan"]["generate"][0]["model"] == "fal-ai/nano-banana-pro/edit"
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    assert pc(job, blueprint=bp)["error"]["code"] == "needs_decision", "the same cut with something to generate still waits when sent as a draft"
    assert api.call("propose_plan", {"project": "job", "run_key": job["key"], "generate": [{"kind": "hologram"}]})["error"]["code"] == "invalid_args"
    assert api.call("propose_plan", {"project": "job", "run_key": "not-the-key"})["error"]["code"] == "outside_scope"
    # never: it still waits, because money and generated media always do
    plans.set_settings(store, store.project("job")["id"], "never", [], "human:t")
    assert pc(job, blueprint=bp)["error"]["code"] == "needs_decision"


# ---------------------------------------------------------------- the look test (free)
def test_a_look_test_is_a_local_job_inside_an_approval_and_only_a_person_picks(job, monkeypatch):  # noqa: F811
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])       # the draft's own render is done; the queue is empty
    asked = api.call("make_look_test", {"project": "job", "run_key": job["key"]})
    assert asked["error"]["code"] == "approval_required" and "no cost" in asked["error"]["details"]["summary"] and "caption treatments" in asked["error"]["details"]["summary"]
    approvals.grant(store, asked["error"]["details"]["request"], "human:tester", "test", extra_jobs=["look"])
    out = ok(api.call("make_look_test", {"project": "job", "run_key": job["key"]}))
    assert out["kind"] == "look_test" and out["state"] == "requested" and [t["id"] for t in out["spec"]["treatments"]] == ["A", "B", "C"]
    assert out["spec"]["treatments"][0]["name"] == "Standard" and len({t["preset"] for t in out["spec"]["treatments"]}) == 3
    assert api.call("make_look_test", {"project": "job", "run_key": job["key"], "treatments": [{"preset": "no-such-style"}, {"preset": ""}]})["error"]["code"] == "invalid_args"
    assert api.call("make_look_test", {"project": "job"})["error"]["code"] == "outside_scope", "only the agent that holds the run"
    # the job's own stages, with deliver stood in for (the real render is exercised on the seed jobs)
    made = []

    def fake_run(name, inputs, params, **kw):
        assert name == "deliver" and params["aspects"] == ["9:16"] and params["prores"] is False and params["sound"] == {"bed": None, "sfx": {"cuts": ""}}
        made.append(params["type"].get("preset", ""))
        f = Path(inputs["edl"]).parent / f"{params['name']}.mp4"
        f.write_bytes(Path(inputs["v1"]).read_bytes())
        from types import SimpleNamespace
        return SimpleNamespace(files={"master_9x16_h264": f})
    from luigi.jobs import look as look_job
    monkeypatch.setattr(look_job, "run", fake_run)
    Worker(store).run_once()
    st = ok(api.call("get_job", {"job": out["job"]}))
    assert st["state"] == "completed", (st.get("error"), st)
    got = ok(api.call("get_looks", {"project": "job"}))["looks"][0]
    assert got["state"] == "ready" and [i["file"] for i in got["items"]] == ["look_A.mp4", "look_B.mp4", "look_C.mp4"] and got["cost_usd"] == 0.0 and made[0] == ""
    assert not [t for t in TOOLS if "pick" in t], "no tool picks a look"
    review = LocalBackend(store, "job", start_worker=False)
    shown = lookview.listing(review)[0]
    assert shown["items"][1]["url"] == f"/media/{out['job']}/look_B.mp4" and review.media(out["job"], "look_B.mp4").is_file()
    picked = review.pick_look({"id": got["look"], "pick": "B"})
    assert picked["name"] == got["items"][1]["name"] and picked["preset"] == got["items"][1]["preset"]
    assert ok(api.call("get_looks", {"project": "job"}))["looks"][0]["pick"] == "B"
    from luigi.editor import prefs
    eff = prefs.effective(store, store.project("job"), store.revision(store.project("job")["id"])["doc"])
    assert eff.get("caption_preset") == got["items"][1]["preset"], "the pick is this project's caption style for the next draft"
    with pytest.raises(ReviewError):
        review.pick_look({"id": got["look"], "pick": "Z"})


def test_a_picked_caption_style_reaches_the_next_draft_through_an_ordinary_operation(job):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    bp["captions"]["preset"] = "karaoke.dim_to_white"
    ok(pc(job, blueprint=bp))
    doc = store.revision(store.project("job")["id"])["doc"]
    assert doc["brief"]["caption_preset"] == "karaoke.dim_to_white"
    from luigi.project.ops import apply_one
    undo = apply_one(doc, {"op": "captions.set_style", "preset": ""}, {"kind": "agent", "name": "t"})
    assert doc["brief"]["caption_preset"] == "" and undo == [{"op": "captions.set_style", "preset": "karaoke.dim_to_white"}]      # Standard is kept as a choice


# ---------------------------------------------------------------- asset sheets and voice tests (paid), against a stand-in
class FakeGen(Provider):
    name = "fakegen"
    caps = frozenset({"image", "image_edit", "tts"})

    def __init__(self):
        super().__init__({"fakegen": {"models": {"image": "fake/image-1", "image_edit": "fake/image-edit-1", "tts": "fake/voice-1"},
                                      "prices": {"image": 0.15, "image_edit": 0.15, "tts_per_char": 0.0001, "tts_min": 0.01}}})
        self.calls = []

    def image(self, prompt, out, refs=None, aspect="9:16", resolution="2K", seed=None):
        from PIL import Image

        self.calls.append(("image", prompt, [str(r) for r in refs or []]))
        if "FAIL" in prompt:
            raise RuntimeError("the provider said no, key sk-not-a-real-key-000000000000")
        Image.new("RGB", (270, 480), (90, 120, 150)).save(out)
        return Result(Path(out), self.name, self.model_for("image_edit" if refs else "image"), self.estimate("image"))

    def tts(self, text, out, voice="Matilda", speed=1.0, stability=0.5, language=None):
        from luigi.edit import synth as S

        self.calls.append(("tts", voice, text))
        f0 = {"Matilda": 190.0, "Rae": 220.0}.get(voice, 150.0)
        t = np.arange(int(2.0 * S.SR)) / S.SR
        x = (0.3 * np.sign(np.sin(2 * np.pi * f0 * t)) * (np.sin(2 * np.pi * 3 * t) > -0.5)).astype(np.float32)
        S.write_wav(out, np.stack([x, x], axis=1))
        return Result(Path(out), self.name, self.model_for("tts"), self.estimate("tts", chars=len(text)))


@pytest.fixture
def fakegen(monkeypatch):
    f = FakeGen()
    monkeypatch.setitem(looks.PROVIDERS, "fakegen", lambda: f)
    return f


def call(j, tool, **args):
    return j["api"].call(tool, {"project": "job", "run_key": j.get("key"), **args})


SHEETS = [{"kind": "character", "name": "Meera, the presenter", "prompt": "A woman of about sixty in a linen kurta, front and back, plain background, soft daylight"},
          {"kind": "lineup", "name": "Presenter and set", "prompt": "The presenter standing in a small kitchen with a wooden counter, full figure, soft daylight"}]


def test_asset_sheets_need_the_provider_on_a_named_approval_and_the_spend_limit(job, fakegen):  # noqa: F811
    store = job["store"]
    draft(job)
    pid = store.project("job")["id"]
    off = call(job, "make_asset_sheets", provider="fakegen", sheets=SHEETS)
    assert off["error"]["code"] == "policy_refused" and "no person has turned fakegen on" in off["error"]["message"] and fakegen.calls == []
    spend.turn_on(store, pid, "fakegen", "human:tester")
    # a product from words alone is refused before anything is asked or sent
    bad = call(job, "make_asset_sheets", provider="fakegen", sheets=[{"kind": "asset", "name": "The bottle", "prompt": "An amber bottle with a white label and a pump"}])
    assert bad["error"]["code"] == "invalid_args" and "never generated from words alone" in bad["error"]["message"]
    # the limit is USD 0 until a person raises it: refused before anything is asked, with the way to raise it
    over = call(job, "make_asset_sheets", provider="fakegen", sheets=SHEETS)
    assert over["error"]["code"] == "budget_exceeded" and over["error"]["details"]["short_by_usd"] == 0.30 and fakegen.calls == []
    assert "nothing was asked or sent" in over["error"]["message"] and approvals.listing(store, pid, "pending") == []
    spend.set_limit(store, pid, 1.00, "human:tester")
    ask = call(job, "make_asset_sheets", provider="fakegen", sheets=SHEETS)
    text = ask["error"]["details"]["summary"]
    assert ask["error"]["code"] == "approval_required" and "Make 2 asset sheet image(s), 9:16" in text and "Estimated cost USD 0.30 (fakegen, fake/image-1)" in text
    assert ask["error"]["details"]["facts"]["cost"] == "paid: estimate USD 0.30, at most USD 0.30, charged to this project's spend limit (USD 1.00, USD 0.00 used)"
    assert ask["error"]["details"]["plan"]["estimate_usd"] == 0.30 and fakegen.calls == []
    approvals.grant(store, ask["error"]["details"]["request"], "human:tester", "test", exact=True)
    # different prompts are a different call: the approval does not stretch to them
    other = call(job, "make_asset_sheets", provider="fakegen", sheets=[{**SHEETS[0], "prompt": SHEETS[0]["prompt"] + ", smiling"}, SHEETS[1]])
    assert other["error"]["code"] == "approval_required" and fakegen.calls == []
    out = ok(call(job, "make_asset_sheets", provider="fakegen", sheets=SHEETS))
    assert out["state"] == "ready" and out["cost_usd"] == 0.30 and [i["name"] for i in out["items"]] == ["Meera, the presenter", "Presenter and set"]
    assert [c[0] for c in fakegen.calls] == ["image", "image"] and out["spend"]["spent_usd"] == 0.30
    folder = store.project_dir("job") / "looks" / out["look"]
    assert (folder / "01_character.png").is_file() and (folder / "sheet.jpg").is_file()
    assert call(job, "make_asset_sheets", provider="fakegen", sheets=SHEETS)["error"]["code"] == "approval_required", "one approval, one call"
    # shown to the person, who picks; the file is served from the project's own folder only
    review = LocalBackend(store, "job", start_worker=False)
    shown = next(x for x in lookview.listing(review) if x["kind"] == "asset_sheet")
    assert shown["cost_usd"] == 0.30 and shown["sheet"].endswith("/sheet.jpg") and review.look_file(out["look"], "sheet.jpg").is_file()
    with pytest.raises(ReviewError):
        review.look_file(out["look"], "../../state.db")
    assert review.pick_look({"id": out["look"], "pick": "1"})["name"] == "Meera, the presenter"


def test_a_failed_paid_look_is_charged_only_for_what_was_made_and_says_so_without_secrets(job, fakegen):  # noqa: F811
    store = job["store"]
    draft(job)
    pid = store.project("job")["id"]
    spend.turn_on(store, pid, "fakegen", "human:tester")
    spend.set_limit(store, pid, 1.00, "human:tester")
    sheets = [SHEETS[0], {**SHEETS[1], "prompt": "FAIL this one please, the presenter in a kitchen"}]
    ask = call(job, "make_asset_sheets", provider="fakegen", sheets=sheets)
    approvals.grant(store, ask["error"]["details"]["request"], "human:tester", "test", exact=True)
    out = call(job, "make_asset_sheets", provider="fakegen", sheets=sheets)
    assert out["error"]["code"] == "unsupported" and "USD 0.15 was spent on 1 image(s)" in out["error"]["message"] and "sk-not-a-real-key" not in str(out)
    assert spend.view(store, pid)["spent_usd"] == 0.15
    assert ok(job["api"].call("get_looks", {"project": "job"}))["looks"][0]["state"] == "failed"


def test_a_voice_test_reads_the_hook_measures_each_voice_and_costs_what_was_shown(job, fakegen):  # noqa: F811
    store = job["store"]
    draft(job)
    pid = store.project("job")["id"]
    lines = ["Okay my skin felt so dry before", "After two weeks it feels so soft"]
    assert call(job, "make_voice_test", provider="fakegen", voices=["Matilda", "Rae"], lines=lines)["error"]["code"] == "policy_refused"
    spend.turn_on(store, pid, "fakegen", "human:tester")
    assert call(job, "make_voice_test", provider="fakegen", voices=["Matilda"], lines=lines)["error"]["code"] == "invalid_args", "a test compares at least two voices"
    spend.set_limit(store, pid, 0.50, "human:tester")
    ask = call(job, "make_voice_test", provider="fakegen", voices=["Matilda", "Rae"], lines=lines)
    assert ask["error"]["code"] == "approval_required" and "Have 2 voice(s) (Matilda, Rae) read 2 line(s)" in ask["error"]["details"]["summary"]
    assert "Estimated cost USD 0.02" in ask["error"]["details"]["summary"] and fakegen.calls == []
    approvals.grant(store, ask["error"]["details"]["request"], "human:tester", "test", exact=True)
    out = ok(call(job, "make_voice_test", provider="fakegen", voices=["Matilda", "Rae"], lines=lines))
    assert out["cost_usd"] == 0.02 and [c[1] for c in fakegen.calls] == ["Matilda", "Rae"]
    a, b = out["items"]
    assert a["median_pitch_hz"] == pytest.approx(190, abs=6) and b["median_pitch_hz"] == pytest.approx(220, abs=6) and a["words_per_s"] == pytest.approx(7.0, abs=0.2)
    review = LocalBackend(store, "job", start_worker=False)
    assert review.look_file(out["look"], a["file"]).suffix == ".m4a"
    assert review.pick_look({"id": out["look"], "pick": "2"})["name"] == "Rae"


# ---------------------------------------------------------------- the technique log and the novelty check
def test_the_usage_log_is_kept_when_a_person_accepts_and_the_next_cut_for_the_brand_does_not_look_the_same(tmp_path, monkeypatch):
    from luigi.editor import techniques as T
    from luigi.project.schema import new_document  # noqa: F401

    j = make_job(tmp_path, monkeypatch)
    try:
        api, store = j["api"], j["store"]
        run, d, w = draft(j)
        tq = d["blueprint"]["techniques"]
        assert tq["changed"] is False and tq["brand"] == "default"            # nothing on record for the brand yet: nothing to vary
        pl = ok(api.call("get_plan", {"project": "job"}))["plan"]["techniques"]
        assert pl["check"]["cuts_compared"] == 0 and "nothing to compare with yet" in pl["words"][0]
        assert {s["id"] for s in pl["stack"]} >= {"caption:standard", "sound:room_tone", "sound:type_accent", "structure:broll"}
        pid = store.project("job")["id"]
        assert T.history(store) == []
        LocalBackend(store, "job", start_worker=False).accept(w["proposal"])       # the person accepts: the log is written, nothing is asked
        (row,) = T.history(store)
        assert row["brand"] == "default" and row["project"] == pid and "caption:standard" in row["stack"] and row["source"] == "accepted"
        doc = store.revision(pid)["doc"]
        mat = material.load(store, pid, doc)
        pol = policy_mod.for_project(doc)
        from luigi.editor import blueprint as B
        from luigi.editor import brief as brief_mod
        b = brief_mod.interpret(doc, pol)["brief"]
        # another project of the same brand: Luigi's draft would look the same, so it picks another caption style and says why
        bp = B.draft(material.candidates(store, pid, doc, b, mat), b, pol)["blueprint"]
        note = T.choose(store, doc, "prj_another", bp, b, pol)
        assert note["changed"] and note["was"] == "" and bp["captions"]["preset"] == note["picked"] != "" and "do not look alike" in note["reason"]
        rv = T.review(store, doc, "prj_another", bp, b, pol)
        assert rv["check"]["same_look_as_last"] is False and rv["words"][0] == note["reason"] and rv["caption"]["picked_by"] == "Luigi, for variety"
        assert rv["alternatives"][0]["preset"] == "" and rv["alternatives"][0]["family"] == "as the last cut"        # the person can put the old one back
        # the person overrides on the plan: their choice stands and the plan says so
        back = plans.apply_changes(bp, {"caption_preset": "standard"})
        assert back["captions"]["preset"] == "" and back["techniques"]["overridden"]
        rv = T.review(store, doc, "prj_another", back, b, pol)
        assert rv["check"]["same_look_as_last"] and "you chose it on the plan" in rv["words"][0]
        # a style somebody chose is never changed: the brief's, a saved preference, the brand policy's
        for src, pol2, b2 in (("stated", pol, {**b, "caption_preset": "", "source": {**b["source"], "caption_preset": "stated"}}),
                              ("policy", {**pol, "captions": {**pol["captions"], "preset": "karaoke.box_jump"}}, {**b, "caption_preset": "karaoke.box_jump", "source": {**b["source"], "caption_preset": "policy"}})):
            bp2 = B.draft(material.candidates(store, pid, doc, b2, mat), b2, pol2)["blueprint"]
            T.log_use(store, {**doc, "brief": {**doc["brief"], "caption_preset": bp2["captions"]["preset"]}}, pid, 5, "t")
            n2 = T.choose(store, doc, "prj_another", bp2, b2, pol2)
            assert n2["changed"] is False and n2["pinned_by"] == src
            assert "house style" in T.review(store, doc, "prj_another", bp2, b2, pol2)["words"][0]
        # the same project's own earlier cut is not "the brand's last cut"
        assert T.check(T.stack_of_blueprint(bp), T.recent(store, "default", exclude_project=pid))["cuts_compared"] == 0
        # three cuts in a row with one style: noted as a streak, never refused
        for k in range(3):
            T.log_use(store, {**doc, "brief": {**doc["brief"], "caption_preset": "karaoke.box_jump"}}, f"prj_{k}", 1, "t")
        chk = T.check(["caption:karaoke.box_jump"], T.recent(store, "default"))
        assert chk["streaks"] == ["caption:karaoke.box_jump"] and chk["same_look_as_last"]
        assert all(a["preset"] != "karaoke.box_jump" for a in T.alternatives("", T.recent(store, "default")))
        assert "caption:karaoke.box_jump" in T.catalogue() and "effect:colour" in T.catalogue() and "sound:room_tone" in T.catalogue()
    finally:
        j["store"].close()


# ---------------------------------------------------------------- the standing rules carried as checks
def test_standing_rules_are_checks_that_add_no_step_and_a_policy_can_strike_one(job):  # noqa: F811
    from luigi.editor import critic, rules
    from luigi.project.schema import rate_of

    store = job["store"]
    run, d, w = draft(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    pol = policy_mod.for_project(doc)
    r = rate_of(doc)
    ids = [i for i, *_ in rules.CARRIED]
    assert len(ids) == len(set(ids)) == 13 and [i for i, _, _, by, _ in rules.CARRIED if by is None] == ["cold_open", "live_end", "min_text", "no_em_dash", "ai_presenter"]
    plan_rules = ok(job["api"].call("get_plan", {"project": "job"}))["plan"]["rules"]
    assert [x["id"] for x in plan_rules] == ids and all(x["on"] for x in plan_rules)
    # the opening shot of this fixture is under 2.5 s: a note with no question, so the cut is not held up
    D = rules.defects(doc, r, pol, None, None, critic._defect)
    (cold,) = D
    assert cold["code"] == "rule_cold_open" and cold["severity"] == "soft" and cold["alternatives"] is None and cold["repair"] is None
    assert rules.defects(doc, r, {**pol, "rules": {"cold_open": False}}, None, None, critic._defect) == []       # struck in the brand policy
    # a frozen end and a silent tail: notes; small type: a note from the render's own report. Dashes are not a cut check:
    # they are repaired in the plan, on the agent's own words only (tests/test_b65_review1.py)
    dashed = copy.deepcopy(doc)
    tid = next(iter(dashed["titles"]))
    dashed["titles"][tid]["text"] = "Soft skin \u2014 simply"
    total = float(r.seconds(doc["sequence"]["duration"]))
    master = job["tmp"] / "m" / "job_9x16_h264.mp4"
    master.parent.mkdir()
    master.write_bytes(b"x")
    (master.parent / "job_verification.json").write_text('{"captions": {"9:16": {"min_font_px": 31}}}')
    D = rules.defects(dashed, r, {**pol, "rules": {"cold_open": False}}, master, {"frozen": [(total - 1.6, total)], "silence": [(total - 1.2, total - 0.1)]}, critic._defect)
    by = {x["code"]: x for x in D}
    assert sorted(by) == ["rule_frozen_end", "rule_min_text", "rule_silent_tail"]
    assert all(by[k]["alternatives"] is None and by[k]["repair"] is None for k in by)
    assert rules.defects(dashed, r, {**pol, "rules": {"cold_open": False, "live_end": False, "min_text": False}}, master, {"frozen": [(total - 1.6, total)]}, critic._defect) == []
    # a cut built before sound plans existed is not given the craft notes
    old = copy.deepcopy(dashed)
    old["sound"].pop("design")
    assert rules.defects(old, r, pol, master, {"frozen": [(total - 1.6, total)]}, critic._defect) == []
    # an AI presenter is a brand host, never a customer: on the plan it stops, on a cut it is a hard defect
    ai = copy.deepcopy(doc)
    ai["brief"]["text"] += " The film uses an AI presenter."
    assert rules.ai_presenter(ai) and not rules.ai_presenter(doc)
    bp = {"beats": [{"id": "b1", "role": "hook", "text": "I've been using this for weeks", "text_origin": "source"}], "titles": [{"role": "cta", "text": "Loved on my skin", "origin": "generated", "beat": "b1"}]}
    rows = plans.claims_table(bp, {}, pol, ai=True)
    assert [x["status"] for x in rows] == ["STOP", "STOP"] and rows[0]["rules"] == ["ai_presenter"] and "never a customer" in rows[1]["why"]
    assert [x["status"] for x in plans.claims_table(bp, {}, pol)] == ["OK", "OK"], "a real creator may say it"
    ai["titles"][tid]["text"] = "I use it every night"
    ai["sound"].pop("design")                          # it applies to any cut, old or new
    (hard,) = [x for x in rules.defects(ai, r, pol, None, None, critic._defect)]
    assert hard["code"] == "rule_ai_presenter" and hard["severity"] == "hard" and hard["alternatives"]
