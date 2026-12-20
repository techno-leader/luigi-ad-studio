"""B6: the bounded editorial agent. The structured brief and its questions, local observation, material selection, the
blueprint and its format rules, assembly, the critic, the loop limits, the proposal path shared with the review app,
feedback scoping, preferences and the built-in driver. Renders are recorded, not run (tests/b6_fixtures.py)."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import clip  # noqa: E402
from b6_fixtures import BRIEF, LINES, api_for, finish_render, footage, grant, words_for  # noqa: E402

from luigi.agent import TOOLS, Api, Scope, approvals  # noqa: E402
from luigi.editor import assemble, auto, blueprint, brief, critic, loop, material, observe, policy, prefs, proposals  # noqa: E402
from luigi.jobs import Worker  # noqa: E402
from luigi.project import Store  # noqa: E402
from luigi.project.schema import (
    new_document,  # noqa: E402
    rate_of,  # noqa: E402
)
from luigi.project.service import Service  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

NEW_TOOLS = {"interpret_brief", "start_edit_run", "get_edit_run", "answer_question", "select_material", "draft_blueprint", "check_blueprint",
             "propose_change", "inspect_revision", "list_feedback", "list_preferences", "record_preference"}


def make_job(tmp_path, monkeypatch, brief_=None, lines=LINES):
    monkeypatch.setenv("LUIGI_JOB_ENGINES", "ingest=b4_engines:FakeIngest")
    store = Store(tmp_path / "ws")
    foot = footage(tmp_path, lines)
    for helper in [*foot.glob("*_v.mp4"), *foot.glob("*.wav")]:
        helper.unlink()
    api = api_for(store, tmp_path)
    assert api.call("create_project", {"slug": "job", "brief": brief_ or BRIEF})["ok"]
    grant(store, api.call("ingest_assets", {"project": "job", "files": [{"path": str(foot)}]}))
    out = api.call("ingest_assets", {"project": "job", "files": [{"path": str(foot)}]})
    assert out["ok"], out
    Worker(store).run_once()
    st = api.call("get_job", {"job": out["data"]["job"]})["data"]
    assert st["state"] == "completed" and st["ready"], st
    return {"store": store, "api": api, "tmp": tmp_path, "foot": foot, "ingest": st}


@pytest.fixture
def job(tmp_path, monkeypatch, request):
    j = make_job(tmp_path, monkeypatch, brief_={**BRIEF, **getattr(request, "param", {})})
    yield j
    j["store"].close()


# The brief states its own end line. (An agent's `fields` may not set one: that is the person's, third review M2.)
TRY = pytest.mark.parametrize("job", [{"cta": "Try Clarava"}], indirect=True)


def ok(out):
    assert out["ok"], out
    return out["data"]


def draft(j, **kw):
    """Start the run, take Luigi's blueprint and propose it (the approval from ingest covers routine edits and renders).
    The run's key is kept in j["key"]; pc() sends it."""
    api = j["api"]
    run = ok(api.call("start_edit_run", {"project": "job", **kw}))
    assert run["questions"] == [], run["questions"]
    j["key"] = run["run_key"]
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    # the editor's choice on the end card (offered when the speaker says the call to action): these tests take it
    d["blueprint"]["titles"] += [c["title"] for c in d["blueprint"].get("choices") or [] if c["id"] == "end_card"]
    w = ok(pc(j, blueprint=d["blueprint"], render=True))
    return run, d, w


def pc(j, api=None, **args):
    """propose_change at the head, with this job's run key, no render unless asked."""
    return (api or j["api"]).call("propose_change", {"project": "job", "expected_revision": j["store"].project("job")["head"], "run_key": j.get("key"),
                                                      "render": False, **args})


def next_run(j, **kw):
    """After the person decided on the last change: the next run, and its key."""
    run = ok(j["api"].call("start_edit_run", {"project": "job", "new": True, **kw}))
    j["key"] = run["run_key"]
    return run


# ---------------------------------------------------------------- contract
def test_editor_tools_are_on_the_same_contract():
    assert NEW_TOOLS <= set(TOOLS) and len(TOOLS) == 39
    assert TOOLS["propose_change"].kind == "write" and TOOLS["inspect_revision"].kind == "write" and TOOLS["get_edit_run"].kind == "read"
    assert not any("accept" in n or "approve" in n or "grant" in n for n in TOOLS), "no tool accepts a change or grants an approval"


# ---------------------------------------------------------------- B6.1
def test_brief_is_structured_and_says_where_each_value_came_from():
    doc = new_document("x")
    doc["brief"] = {"text": "Creator ad for Clarava lotion, 20 to 35 seconds, warm and honest. Do not use music. Must mention the 30 day guarantee.",
                    "audience": "women 45+", "offer": "Clarava lotion", "cta": "Try Clarava"}
    out = brief.interpret(doc, policy.load("default"))
    b = out["brief"]
    assert b["duration_s"] == {"min": 20.0, "max": 35.0} and b["source"]["duration_s"] == "stated"
    assert b["tone"] == ["warm", "honest"] and b["lead_product"] == "Clarava lotion" and b["aspects"] == ["9:16"]
    assert "use music" in b["forbidden"] and b["required"]["facts"] == ["the 30 day guarantee"]
    assert b["cta"] == "Try Clarava" and b["source"]["cta"] == "stated" and b["recipe"] == "testimonial_ad" and out["questions"] == []
    doc["brief"] = {"text": "How-to: the ginger tea recipe, step by step", "offer": "Amber Resin"}
    assert brief.interpret(doc, policy.load("nova"))["brief"]["recipe"] == "howto"



def test_brief_word_rules_come_from_the_language_data():
    """The how-to words and the "and" that joins products are English data in luigi/lang, not rules in brief.py."""
    from luigi import lang
    from luigi.edit.caps import typeset

    assert brief.split_products("Solaaya and Mirasadi", "en") == ["Solaaya", "Mirasadi"]
    assert brief.split_products("Solaaya and Mirasadi", "xx") == ["Solaaya and Mirasadi"]   # no data: no English split
    assert brief.split_products("Solaaya + Mirasadi", "xx") == ["Solaaya", "Mirasadi"]
    doc = new_document("x")
    doc["brief"] = {"text": "How-to: the ginger tea recipe, step by step", "offer": "Amber Resin", "language": "xx"}
    assert brief.interpret(doc, policy.load("nova"))["brief"]["recipe"] != "howto"
    for key in ("caption_i_forms", "caption_weak_end", "caption_object_start", "howto", "list_and"):
        assert lang.words("en", key) and lang.words("xx", key) == ()
    assert "i'm" in typeset._words({"lang": "en"}, "caption_i_forms") and not typeset._words({"lang": "xx"}, "caption_weak_end")

def test_consequential_ambiguity_becomes_a_question_not_a_guess():
    doc = new_document("x")
    doc["brief"] = {"text": "Ad for the duo, also needed in 4:5.", "offer": "Clarava body lotion and Barrier Booster"}
    out = brief.interpret(doc, policy.load("default"))
    topics = {q["topic"]: q for q in out["questions"]}
    assert set(topics) == {"lead_product", "aspects", "cta"}
    assert topics["lead_product"]["options"][:2] == ["Clarava body lotion", "Barrier Booster"] and out["brief"]["lead_product"] is None
    assert 2 <= len(topics["aspects"]["options"]) <= 4 and out["brief"]["aspects"] == ["9:16"], "the project's aspect ratios are never widened by a guess"
    done = brief.interpret(doc, policy.load("default"), answers={"lead_product": "Barrier Booster", "aspects": "9:16 only", "cta": "No end line"})
    assert done["questions"] == [] and done["brief"]["lead_product"] == "Barrier Booster" and done["brief"]["cta"] is None
    assert done["brief"]["source"]["lead_product"] == "answer"
    assert brief.interpret(doc, policy.load("nova"))["brief"]["cta"] == "Shop now", "the brand policy supplies the end line"


def test_brand_policy_is_a_file_and_a_user_can_bring_their_own(tmp_path):
    assert policy.load("nova")["cta"]["text"] == "Shop now" and policy.load("nope")["missing"] == "nope" and policy.load("../etc")["id"] == "default"
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "mine.json").write_text(json.dumps({"name": "Mine", "duration_s": {"min": 10, "max": 20}, "forbidden_claims": ["best ever"]}))
    mine = policy.load("mine", tmp_path)
    assert mine["duration_s"] == {"min": 10, "max": 20} and mine["captions"]["min_page_s"] == 0.3 and "mine" in policy.available(tmp_path)
    doc = new_document("x", brand="no_such_brand")
    assert policy.for_project(doc, tmp_path)["id"] == "default" and "missing" not in policy.for_project(doc, tmp_path)
    assert policy.for_project(new_document("x", brand="vyora"), tmp_path)["brand"] == "vyora", "a brand pack with no policy: the defaults, for that brand"
    doc["brief"] = {"policy": "mine"}
    assert policy.for_project(doc, tmp_path)["id"] == "mine"


# ---------------------------------------------------------------- B6.2
def test_observe_samples_motion_and_listens(tmp_path):
    moving = clip(tmp_path / "m.mp4", 3.0, (120, 90, 60), bursts=((1.0, 2.0),))
    obs = observe.measure(moving)
    assert len(obs["luma"]) == 12 and obs["audio"] and len(obs["audio"]["rms_db"]) >= 29
    speech, quiet = observe.window(obs, 1.1, 1.9), observe.window(obs, 2.3, 2.9)
    assert speech["sound_share"] > 0.9 and quiet["sound_share"] < 0.1 and speech["level_db"] > quiet["level_db"] + 20
    assert speech["motion"] > 0.001 and speech["black_share"] == 0.0
    dark = observe.window(observe.measure(clip(tmp_path / "d.mp4", 1.0, (0, 0, 0), bursts=())), 0.0, 1.0)
    assert dark["brightness"] < 0.1 and observe.window(None, 0, 1) == {"measured": False}


def test_select_material_gives_exact_ranges_scores_confidence_and_evidence(job):
    api = job["api"]
    assert {e["capability"] for e in job["ingest"]["outputs"]["evidence"]} == {"transcript", "shots", "observe"}
    out = ok(api.call("select_material", {"project": "job"}))
    lines = out["lines"]
    assert [ln["untrusted_text"] for ln in lines] == [t for _, t in LINES]
    first = lines[0]
    assert first["src"]["in"] == round((0.4 - 0.06) * 30) and first["src"]["out"] == round((0.4 + 6 * 0.25 + 0.2 + 0.14) * 30)
    assert len(first["evidence"]) == 2 and all(e.startswith("evd_") for e in first["evidence"]) and 0 < first["confidence"] <= 0.98
    assert first["measured"]["sound_share"] > 0.5 and first["roles"]["hook"] > first["roles"]["cta"]
    best = {r: ok(api.call("select_material", {"project": "job", "role": r, "limit": 1}))["lines"][0]["untrusted_text"] for r in ("hook", "proof", "product", "cta")}
    assert best == {"hook": LINES[0][1], "proof": LINES[2][1], "product": LINES[3][1], "cta": LINES[4][1]}
    assert LINES[1][1] in [ln["untrusted_text"] for ln in ok(api.call("select_material", {"project": "job", "role": "problem", "limit": 2}))["lines"]]
    broll = ok(api.call("select_material", {"project": "job", "role": "broll"}))["shots"]
    assert broll and broll[0]["asset_name"] == "bottle.mp4" and broll[0]["product"] and broll[0]["spoken_words"] == 0
    assert ok(api.call("select_material", {"project": "job", "query": "two weeks"}))["lines"][0]["untrusted_text"] == LINES[2][1]
    sends = job["store"].q("SELECT what FROM egress WHERE what LIKE '%select_material%'")
    assert len(sends) >= 3, "transcript text handed to an agent is recorded as leaving the device"


def test_a_line_said_twice_keeps_the_later_take(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, lines=[(0.4, "Okay my skin felt so dry before"), (3.0, "Okay my skin felt so dry before"), (6.0, "After two weeks it feels so soft"),
                                               (9.0, "Grab yours with the link below")])
    out = ok(j["api"].call("select_material", {"project": "job", "include_retakes": True}))
    assert "retake_of" in out["lines"][0] and out["lines"][0]["retake_of"] == out["lines"][1]["id"] and "retake_of" not in out["lines"][1]
    assert len(ok(j["api"].call("select_material", {"project": "job"}))["lines"]) == 3
    j["store"].close()


# ---------------------------------------------------------------- B6.3
@TRY
def test_blueprint_follows_the_format_and_separates_source_from_written_copy(job):
    api = job["api"]
    ok(api.call("start_edit_run", {"project": "job"}))
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    bp = d["blueprint"]
    assert d["check"]["valid"], d["check"]
    assert [b["role"] for b in bp["beats"]] == ["hook", "problem", "proof", "product", "cta"]
    assert all(b["text_origin"] == "source" and b["evidence"] and b["reason"] for b in bp["beats"])
    prod = next(b for b in bp["beats"] if b["role"] == "product")
    assert prod["cutaway"]["product"] and {"beat": prod["id"], "what": "cutaway", "property": "source", "why": "declared product imagery"} in bp["protect"]
    # the brief states the end line, so the card is built even though the speaker says a call to action (B6 round three)
    assert bp["titles"] == [{"role": "cta", "text": "Try Clarava", "origin": "brief", "beat": bp["beats"][-1]["id"], "seconds": 2.5}]
    assert not [c for c in bp["choices"] if c["id"] == "end_card"]
    assert bp["effects"] == [] and d["check"]["claims"] == {"source_lines": 5, "written_titles": 1}

    def problems(change):
        b2 = copy.deepcopy(bp)
        change(b2)
        return " | ".join(ok(api.call("check_blueprint", {"project": "job", "blueprint": b2}))["problems"])
    assert "order" in problems(lambda b: b["beats"].insert(1, b["beats"].pop(3)))
    assert problems(lambda b: b["beats"].insert(2, b["beats"].pop(3))) == "", "product talk may come before the proof"
    assert "first beat must be the hook" in problems(lambda b: b["beats"].append(b["beats"].pop(0)))
    assert "not what is said" in problems(lambda b: b["beats"][2].update(text="After two days it cured my eczema"))
    assert "written copy goes in titles" in problems(lambda b: b["beats"][2].update(text_origin="generated"))
    assert "person's own words" in problems(lambda b: b["titles"].append({"role": "quote", "text": "It changed my life", "origin": "generated", "beat": "b1"}))
    assert "no chosen line says it" in problems(lambda b: b["titles"].append({"role": "quote", "text": "It changed my life", "origin": "source", "beat": "b1"}))
    assert problems(lambda b: b["titles"].append({"role": "quote", "text": "it feels so soft", "origin": "source", "beat": "b3"})) == ""
    assert "effects are off by default" in problems(lambda b: b["effects"].append({"beat": "b1", "cap": "punch_in"}))
    assert "the brief asks for" in problems(lambda b: [b["beats"].pop(1), b["beats"].pop(1), b["beats"].pop(1)])
    assert "one frame before the end" in problems(lambda b: b["beats"][-1]["src"].update(out=420))
    assert "is not in this project" in problems(lambda b: b["beats"][0].update(evidence=["evd_0000000000000000"]))


def test_a_how_to_keeps_its_steps_in_source_order(tmp_path, monkeypatch):
    steps = [(0.4, "First add the ginger to the cup"), (3.0, "Then pour the hot water in"), (5.8, "Next stir in the resin slowly"), (8.6, "Finally add lemon and enjoy it")]
    j = make_job(tmp_path, monkeypatch, {"text": "How-to: ginger tea recipe, 6 to 12 seconds", "offer": "Amber Resin"}, steps)
    api = j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    assert run["recipe"] == "howto" and run["questions"] == []
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    assert d["check"]["valid"], d["check"]
    ins = [b["src"]["in"] for b in d["blueprint"]["beats"]]
    assert ins == sorted(ins) and {b["role"] for b in d["blueprint"]["beats"]} == {"step"}
    swapped = copy.deepcopy(d["blueprint"])
    swapped["beats"][0], swapped["beats"][1] = swapped["beats"][1], swapped["beats"][0]
    assert "order they happen" in " ".join(ok(api.call("check_blueprint", {"project": "job", "blueprint": swapped}))["problems"])
    j["store"].close()


# ---------------------------------------------------------------- B6.4 and the proposal path
@TRY
def test_the_draft_is_a_proposed_change_in_the_review_app(job):
    api, store = job["api"], job["store"]
    base = store.project("job")["head"]
    run, d, w = draft(job)
    assert w["proposal"].startswith("prp_") and w["phase"] == "draft" and w["base_revision"] == base and w["render"]["job"].startswith("job_")
    doc = store.revision(store.project("job")["id"])["doc"]
    v1 = sorted((it for it in doc["items"].values() if it["track"] == "V1"), key=lambda it: it["tl"]["in"])
    assert [it["label"] for it in v1] == ["hook", "problem", "proof", "product", "cta"] and v1[0]["tl"]["in"] == 0
    assert all(it["effects"] == [] and it["audio"] == {"from": "self", "role": "dialogue"} for it in v1), "restrained: straight cuts, the speaker's sound, no effects"
    cuts = [it for it in doc["items"].values() if it["track"] == "V2"]
    cut = cuts[0]
    assert cut["label"] == "product" and cut["audio"]["from"] == "none"
    assert sorted(k["property"] for k in doc["constraints"].values()) == sorted(["effects", "source"] * len(cuts))
    said = " ".join(t for _, t in LINES)
    assert " ".join(c["text"] for c in sorted(doc["captions"].values(), key=lambda c: c["tl"]["in"])).lower() == said.lower(), "captions are the words that were said"
    title = next(iter(doc["titles"].values()))
    assert title["text"] == "Try Clarava" and title["role"] == "cta" and "brief copy" in title["label"]
    # the review app sees exactly one open change, by the agent, and a person decides
    b = LocalBackend(store, "job", start_worker=False)
    p = b.proposal()
    assert p["id"] == w["proposal"] and p["base_rev"] == base and p["who"] and b.project()["accepted"] == base
    # the product shot is protected: the agent cannot swap it afterwards
    head = store.project("job")["head"]
    swap = pc(job, ops=[{"op": "item.replace_source", "id": next(k for k, it in doc["items"].items() if it["track"] == "V2"), "asset": cut["asset"], "src_in": 40}])
    assert swap["error"]["code"] == "protected", swap
    assert head == store.project("job")["head"]
    b.reject(p["id"])
    assert store.revision(store.project("job")["id"])["doc"]["items"] == {} and b.proposal() is None, "a rejected draft is undone like any other change"
    assert ok(api.call("get_edit_run", {"project": "job"}))["state"] == "rejected"


def test_an_agent_never_writes_over_a_persons_waiting_change_and_cannot_decide(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    b = LocalBackend(store, "job", start_worker=False)
    b.accept(w["proposal"])
    assert ok(api.call("get_edit_run", {"project": "job"}))["state"] == "accepted"
    cap = sorted(store.revision(store.project("job")["id"])["doc"]["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])[0]
    mine = b.fix({"kind": "caption", "id": cap[0], "text": cap[1]["text"] + " honestly"})          # the person's own direct fix is now waiting
    head = store.project("job")["head"]
    note = b.add_note({"kind": "caption", "caption": cap[0]}, "Make this shorter")
    change = {"notes": [note["id"]], "ops": [{"op": "caption.set_text", "id": cap[0], "text": "Okay my skin felt dry"}]}
    out = pc(job, **change)
    assert out["error"]["code"] == "proposal_open" and out["error"]["details"]["proposal"] == mine["id"] and out["error"]["retryable"]
    assert store.project("job")["head"] == head, "nothing was written"
    b.accept(mine["id"])
    closed = pc(job, **change)
    assert closed["error"]["code"] == "loop_limit" and closed["error"]["details"]["limit"] == "run_closed", "the person decided on the run's change: the run is over"
    next_run(job)
    first = pc(job, **change)
    grant(store, first)                              # the person's own edit came in between: the earlier approval no longer covers the project
    first = pc(job, **change)
    assert first["ok"] and first["data"]["phase"] == "feedback", first
    head = store.project("job")["head"]
    other = api_for(store, job["tmp"], client="another-agent")
    second = pc(job, api=other, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": cap[0], "text": "Dry skin"}])
    assert second["error"]["code"] == "outside_scope" and store.project("job")["head"] == head, "another agent does not hold the run"
    keyless = other.call("propose_change", {"project": "job", "expected_revision": head, "notes": [note["id"]], "render": False,
                                            "ops": [{"op": "caption.set_text", "id": cap[0], "text": "Dry skin"}]})
    assert keyless["error"]["code"] == "outside_scope" and store.project("job")["head"] == head


def test_propose_change_needs_an_approval_bound_to_the_revision(job):
    api, store = job["api"], job["store"]
    job["key"] = ok(api.call("start_edit_run", {"project": "job"}))["run_key"]
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    head = store.project("job")["head"]
    Service(store).apply("job", head, [{"op": "project.set", "name": "Renamed by a person"}], actor={"kind": "human", "name": "ravi"})
    stale = api.call("propose_change", {"project": "job", "expected_revision": head, "blueprint": d["blueprint"], "run_key": job["key"]})
    assert stale["error"]["code"] == "stale_revision"
    again = pc(job, blueprint=d["blueprint"])
    assert again["error"]["code"] == "approval_required" and proposals.open_proposal(store, store.project("job")["id"]) is None, \
        "the earlier approval was given against a project a person has since changed"
    a = grant(store, again)
    w = ok(pc(job, blueprint=d["blueprint"]))
    assert w["approval"] == a["id"] and set(approvals.get(store, a["id"])["revs"]) >= {w["revision"]}
    calls = [dict(r) for r in store.q("SELECT tool, outcome, error, approval, rev_written FROM tool_calls WHERE tool='propose_change' ORDER BY t")]
    assert [c["error"] for c in calls] == ["stale_revision", "approval_required", None] and calls[-1]["rev_written"] == w["revision"]


# ---------------------------------------------------------------- B6.5
@TRY
def test_critic_finds_defects_and_proposes_scoped_repairs(job, monkeypatch):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    assert rep["inspected"]["looked_at"] == ["project", "evidence", "rendered picture", "rendered sound"] and rep["measures"]["seconds"] > 8
    assert [x for x in rep["defects"] if x["severity"] == "hard"] == [], rep["defects"]
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    mat = material.load(store, pid, doc)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    pol = policy.load("default")
    v1 = sorted(((k, it) for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"])
    # a cut that lands inside a word, a tail of dead air, captions that say something else, and no end line
    bad = copy.deepcopy(doc)
    iid, it = v1[1]
    it2 = bad["items"][iid]
    it2["src"]["out"] -= 5                                       # clips the end of "worked"
    it2["tl"]["out"] -= 5
    for k, x in bad["items"].items():
        if x["tl"]["in"] >= it["tl"]["out"]:
            x["tl"] = {"in": x["tl"]["in"] - 5, "out": x["tl"]["out"] - 5}
    first_cap = min(bad["captions"], key=lambda k: bad["captions"][k]["tl"]["in"])
    bad["captions"][first_cap]["text"] = "My skin was cured"
    bad["titles"] = {}
    rep2 = critic.inspect(bad, mat, b, pol)
    codes = {x["code"]: x for x in rep2["defects"]}
    assert {"cut_in_word", "caption_mismatch", "no_cta"} <= set(codes) and rep2["verdict"] == "repairable"
    fix = codes["cut_in_word"]["repair"]["ops"][0]
    assert fix["op"] == "item.trim" and fix["id"] == iid and fix["src"]["out"] > it2["src"]["out"] and codes["cut_in_word"]["objects"] == [iid]
    assert codes["caption_mismatch"]["severity"] == "hard" and codes["no_cta"]["repair"]["ops"][0]["text"] == "Try Clarava"
    batch = critic.repair_batch(bad, mat, rep2["defects"])
    assert sum(1 for o in batch["ops"] if o["op"] == "captions.replace") == 1 and set(batch["fixes"]) >= {codes["cut_in_word"]["id"], codes["no_cta"]["id"]}
    # the end card (B6 round three): a stated end line is always built, even after a spoken call to action; only the
    # policy's default is the editor's choice then (soft, editor_choice, never applied by the repair pass)
    assert b["source"]["cta"] == "stated" and not codes["no_cta"].get("editor_choice")
    monkeypatch.setattr(critic.material, "role_scores", lambda *a, **k: {"cta": 1.0})
    said_cta = {x["code"]: x for x in critic.inspect(bad, mat, b, pol)["defects"]}["no_cta"]
    assert said_cta["severity"] == "hard" and not said_cta.get("editor_choice"), "a stated end line never becomes droppable"
    by_policy = dict(b, source={**b["source"], "cta": "policy"})
    opt = {x["code"]: x for x in critic.inspect(bad, mat, by_policy, pol)["defects"]}["no_cta"]
    assert opt["severity"] == "soft" and opt["editor_choice"] is True and opt["repair"]["ops"][0]["op"] == "title.add"
    monkeypatch.undo()
    # too long for the brief: the repair removes one middle line and ripples, never the hook or the end
    short = dict(b, duration_s={"min": 4.0, "max": 7.0})
    dur = next(x for x in critic.inspect(doc, mat, short, pol)["defects"] if x["code"] == "duration")
    removed = [o["id"] for o in dur["repair"]["ops"] if o["op"] == "item.remove" and o.get("ripple")]
    assert dur["severity"] == "hard" and len(removed) == 1 and removed[0] not in (v1[0][0], v1[-1][0])
    under = next(x for x in critic.inspect(doc, mat, dict(b, duration_s={"min": 30.0, "max": 60.0}), pol)["defects"] if x["code"] == "duration")
    assert under["repair"] is None and "Accept this length" in under["alternatives"], "too little footage is a person's call, not a repair"
    # a failed render check is a hard defect with no automatic repair
    assert any(x["code"] == "render_check" for x in critic.inspect(doc, mat, b, pol, None, [{"status": "fail", "severity": "required", "requirement": "deliver: loudness"}])["defects"])


@TRY
def test_editorial_findings_are_the_editors_dismissed_with_a_reason_and_never_wait_on_the_person(job, monkeypatch):
    """B6 round three review: a finding marked editor_choice is offered with its repair, never applied by the repair
    pass, never put to the person, and the editor dismisses it with a reason the run keeps."""
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    before = ok(api.call("inspect_revision", {"project": "job"}))

    def jump(doc, mat, brief, v1, sec, rv=None):
        return [critic._defect("jump_cut", "soft", "a jump in one take", [v1[1][0]], [1.0, 2.0], {}, {"ops": [{"op": "item.remove", "id": v1[1][0]}], "why": "test"},
                               ["Keep the jump"], key="j", editor=True)]
    monkeypatch.setattr(critic, "jump_defects", jump)
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    ch = [x for x in rep["editor_choices"] if x["code"] == "jump_cut"]
    assert ch and ch[0]["repair"]["ops"] and not [x for x in rep["unresolved"] if x["id"] == ch[0]["id"]]
    assert ch[0]["id"] not in ((rep["repair"] or {}).get("fixes") or []), "never applied by the repair pass"
    assert rep["state"] == before["state"] and rep["counts"]["editor_choice"] == 1, "it changes nothing the person waits on"
    bad = api.call("inspect_revision", {"project": "job", "dismiss": [{"id": ch[0]["id"]}]})
    assert not bad["ok"] and bad["error"]["code"] == "invalid_args", "a dismissal needs a reason"
    by_code = api.call("inspect_revision", {"project": "job", "dismiss": [{"code": "jump_cut", "why": "all of them"}]})
    assert not by_code["ok"] and by_code["error"]["code"] == "invalid_args", "one finding by its id, never every finding of a kind"
    hard = [x for x in rep["defects"] if x["severity"] == "hard"] or [{"id": "cta_over_captions:nothing"}]
    nothing = api.call("inspect_revision", {"project": "job", "dismiss": [{"id": hard[0]["id"], "why": "keep it"}]})
    assert not nothing["ok"] and nothing["error"]["code"] == "invalid_args", "a dismissal that dismisses nothing says so"
    rep2 = ok(api.call("inspect_revision", {"project": "job", "dismiss": [{"id": ch[0]["id"], "why": "the jump keeps her energy"}]}))
    assert not [x for x in rep2["defects"] if x["code"] == "jump_cut"]
    assert any(x["code"] == "jump_cut" and x["why"] == "the jump keeps her energy" for x in rep2["dismissed"])
    assert any(x["code"] == "jump_cut" for x in ok(api.call("inspect_revision", {"project": "job"}))["dismissed"]), "the run keeps it"

    def two(doc, mat, brief, v1, sec, rv=None):            # another jump, at another join, is a new finding
        return [*jump(doc, mat, brief, v1, sec, rv), critic._defect("jump_cut", "soft", "another jump", [v1[0][0]], [0.5, 1.0], {}, None, ["Keep the jump"],
                                                                     key="k", editor=True)]
    monkeypatch.setattr(critic, "jump_defects", two)
    rep3 = ok(api.call("inspect_revision", {"project": "job"}))
    assert [x["message"] for x in rep3["editor_choices"] if x["code"] == "jump_cut"] == ["another jump"]


@TRY
def test_inspect_reports_a_blank_band_and_a_held_picture_with_their_repairs(job, monkeypatch):
    """B6 round three: the blank band (hard, a clean cutaway over the banded part) and a held picture (the editor's,
    soft) reach the critic's report from the evidence and the measured render."""
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    mat = material.load(store, pid, doc)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    pol = policy.load("default")
    v1 = sorted(((k, it) for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"])
    iid, it = v1[0]
    obs = mat["observe"][it["asset"]]["obs"]
    obs["band"] = [0.3] * len(obs.get("luma") or [0] * 400)
    band = next(x for x in critic.inspect(doc, mat, b, pol)["defects"] if x["code"] == "blank_band")
    assert band["severity"] == "hard" and band["objects"] == [iid]
    obs["band"] = [0.0] * len(obs["band"])
    media = proposals.render_of(store, pid, store.project("job")["head"])["path"]
    real = critic.measure_media
    a, z = float(rate_of(doc).seconds(it["tl"]["in"])), float(rate_of(doc).seconds(it["tl"]["out"]))
    monkeypatch.setattr(critic, "measure_media", lambda path, freeze_s: {**real(path, freeze_s), "frozen": [(a + 0.1, a + 0.4), (a + 0.45, min(z, a + 1.2))]})
    held = [x for x in critic.inspect(doc, mat, b, pol, media)["defects"] if x["code"] == "frozen_picture"]
    assert len(held) == 1 and held[0]["severity"] == "soft" and held[0]["editor_choice"] is True and iid in held[0]["objects"], "pieces joined into one hold"


def test_critic_measures_the_rendered_picture_and_sound(tmp_path):
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    black = tmp_path / "black.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=180x320:r=30:d=3", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3",
                "-c:v", "libx264", "-c:a", "aac", media_arg(black)])
    m = critic.measure_media(black)
    assert m["black"] and m["black"][0][1] - m["black"][0][0] > 2 and m["silence"] and m["seconds"] == pytest.approx(3.0, abs=0.2)


# ---------------------------------------------------------------- B6.6
def clipped_draft(j, beats=(1, 2, 3)):
    """A draft in which some lines start three frames late, so the critic reports a clipped first word on each."""
    api = j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    j["key"] = run["run_key"]
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    for i in beats:
        bp["beats"][i]["src"]["in"] += 3
    w = ok(pc(j, blueprint=bp))
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    clips = [x for x in rep["defects"] if x["code"] == "cut_in_word"]
    assert len(clips) == len(beats), rep["defects"]
    return run, w, rep, clips


def test_the_loop_is_bounded_through_the_tool_and_the_agent_cannot_reset_it(job):
    api, store = job["api"], job["store"]
    run, w, rep, (a, b, c) = clipped_draft(job)
    assert run["limits"] == {"max_repair_passes": 2, "max_elapsed_s": 1200.0, "ops": run["limits"]["ops"]} and "spend" not in run["used"], \
        "money is bounded by the approval, not claimed by the run"
    doc = store.revision(store.project("job")["id"])["doc"]
    cap = min(doc["captions"], key=lambda k: doc["captions"][k]["tl"]["in"])
    stray = pc(job, ops=[{"op": "caption.set_text", "id": cap, "text": "Something else entirely"}])
    assert stray["error"]["code"] == "loop_limit" and stray["error"]["details"]["limit"] == "scope", "ops alone are a repair, and a repair changes what the critic reported"
    kind = pc(job, ops=[{"op": "deliverable.set", "aspects": ["9:16", "4:5"]}])
    assert kind["error"]["code"] == "loop_limit" and kind["error"]["details"]["limit"] == "ops"
    wrong = pc(job, ops=a["repair"]["ops"], phase="feedback")
    assert wrong["error"]["code"] == "invalid_args" and "is a repair" in wrong["error"]["message"], "the phase is what was sent, not what the caller says"
    # pass 1: a repair of b that does not repair it (the cut still clips the word)
    b_item = b["objects"][0]
    still = dict(b["repair"]["ops"][0], src={"in": doc["items"][b_item]["src"]["in"], "out": doc["items"][b_item]["src"]["out"] - 1})
    one = ok(pc(job, ops=[still]))
    assert one["phase"] == "repair" and one["folded"] and one["addresses"] == [b["id"]] and one["used_a_repair_pass"], "Luigi works out what a repair addresses"
    review = LocalBackend(store, "job", start_worker=False)
    assert review.proposal()["id"] == one["proposal"] and review.proposal()["base_rev"] == w["base_revision"], "still one thing for the person to decide"
    blind = pc(job, ops=a["repair"]["ops"])
    assert blind["error"]["details"]["limit"] == "inspect", "a repair answers the critic's report on the revision as it stands"
    rep2 = ok(api.call("inspect_revision", {"project": "job"}))
    assert b["id"] in rep2["already_tried"] and b["id"] not in rep2["repair"]["fixes"] and {a["id"], c["id"]} <= set(rep2["repair"]["fixes"])
    again = pc(job, ops=[dict(still, src={"in": still["src"]["in"], "out": still["src"]["out"] - 1})])
    assert again["error"]["code"] == "loop_limit" and again["error"]["details"]["limit"] == "repeat" and again["error"]["details"]["defects"] == [b["id"]], \
        "a defect that survived its repair is put to the person, not tried again"
    # pass 2: a real repair of a
    two = ok(pc(job, ops=a["repair"]["ops"]))
    assert two["addresses"] == [a["id"]]
    rep3 = ok(api.call("inspect_revision", {"project": "job"}))
    assert a["id"] not in [x["id"] for x in rep3["defects"]] and rep3["repair"] is None and rep3["repair"] is None and c["id"] in [x["id"] for x in rep3["unresolved"]]
    third = pc(job, ops=c["repair"]["ops"])
    assert third["error"]["code"] == "loop_limit" and third["error"]["details"]["limit"] == "repair_passes" and "person" in third["error"]["fix"]
    view = ok(api.call("get_edit_run", {"project": "job"}))
    assert view["used"]["repair_passes"] == 2 and view["left"]["repair_passes"] == 0
    # the agent cannot give itself a fresh run, more passes or more time
    head = store.project("job")["head"]
    reset = api.call("start_edit_run", {"project": "job", "new": True})
    assert reset["error"]["code"] == "approval_required" and "only a person" in reset["error"]["message"]
    assert api.call("start_edit_run", {"project": "job", "limits": {"max_repair_passes": 9}})["error"]["code"] == "approval_required"
    assert pc(job, ops=c["repair"]["ops"])["error"]["details"]["limit"] == "repair_passes" and store.project("job")["head"] == head
    assert api.call("start_edit_run", {"project": "job", "limits": {"max_elapsed_s": 600}})["error"]["code"] == "outside_scope", "a run is changed with its key"
    lowered = ok(api.call("start_edit_run", {"project": "job", "run_key": job["key"], "limits": {"max_elapsed_s": 600}}))
    assert lowered["limits"]["max_elapsed_s"] == 600 and "run_key" not in lowered, "limits on a running run can be lowered; the key is given once"


def test_the_time_limit_holds_for_every_kind_of_write_and_a_person_gives_the_next_run(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    doc = store.revision(store.project("job")["id"])["doc"]
    cap = min(doc["captions"], key=lambda k: doc["captions"][k]["tl"]["in"])
    note = review.add_note({"kind": "caption", "caption": cap}, "capitals please")
    with store.tx() as db:
        db.execute("UPDATE editor_runs SET created=? WHERE id=?", (run and loop.latest(store, store.project("job")["id"])["created"] - 5000, run["run"]))
    head = store.project("job")["head"]
    late = pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": cap, "text": "OKAY MY SKIN"}])
    assert late["error"]["code"] == "loop_limit" and late["error"]["details"]["limit"] == "time", "an answer to a note is under the time limit too"
    assert pc(job, blueprint=d["blueprint"])["error"]["details"]["limit"] == "time"
    assert api.call("start_edit_run", {"project": "job", "new": True})["error"]["code"] == "approval_required" and store.project("job")["head"] == head
    review.accept(w["proposal"])                       # the person's decision is what opens the way to the next run
    nxt = next_run(job)
    assert nxt["run"] != run["run"] and nxt["used"]["repair_passes"] == 0 and nxt["used"]["proposals"] == 0
    fb = ok(pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": cap, "text": "OKAY MY SKIN"}]))
    assert fb["phase"] == "feedback" and not fb["used_a_repair_pass"]
    # a second and third go at the same note are corrections: they take the run's passes, and then stop
    for n in (1, 2):
        assert ok(pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": cap, "text": f"OKAY MY SKIN {n}"}]))["used_a_repair_pass"]
    over = pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": cap, "text": "OKAY MY SKIN 3"}])
    assert over["error"]["details"]["limit"] == "repair_passes"


def test_gate_and_stuck_defects_at_the_level_of_the_loop(job):
    store = job["store"]
    pid = store.project("job")["id"]
    r, key = loop.start(store, pid, 1, "testimonial_ad", {}, {"kind": "agent", "name": "t"})
    assert loop.holds(r, {"kind": "agent", "name": "t"}, key) and not loop.holds(r, {"kind": "agent", "name": "t"}, None)
    assert not loop.holds(r, {"kind": "agent", "name": "t"}, "guess") and not loop.holds(r, {"kind": "agent", "name": "u"}, key)
    assert key not in json.dumps(r), "only the key's hash is stored"
    r = loop.record_inspection(store, r, 2, [{"id": "cut_in_word:abc", "severity": "soft", "objects": ["itm_a"], "repair": {"ops": []}}])
    assert loop.addressed(r, {"itm_a", "cap_x"}) == ["cut_in_word:abc"] and loop.addressed(r, {"cap_x"}) == []
    r = loop.record_write(store, r, "repair", "sha1", "prp_x", 3, ["cut_in_word:abc"])
    r = loop.record_inspection(store, r, 3, [{"id": "cut_in_word:abc", "severity": "soft", "objects": ["itm_a"], "repair": {"ops": []}},
                                             {"id": "silence:new", "severity": "soft", "objects": ["itm_b"], "repair": {"ops": []}}])
    assert loop.stuck_ids(r) == {"cut_in_word:abc"}
    assert loop.gate(r, "repair", {"item.trim"}, "sha2", fixes=["cut_in_word:abc"], head=3)["limit"] == "repeat"
    assert loop.gate(r, "repair", {"item.trim"}, "sha2", fixes=["cut_in_word:abc", "silence:new"], head=3) is None
    assert loop.gate(r, "repair", {"item.trim"}, "sha2", fixes=["silence:new"], head=4)["limit"] == "inspect"
    assert loop.gate(r, "repair", {"item.trim"}, "sha1", fixes=["silence:new"], head=3)["limit"] == "repeat"
    slow = dict(r, created=r["created"] - 5000)
    assert all(loop.gate(slow, ph, {"item.trim"}, "sha3", fixes=["silence:new"], head=3)["limit"] == "time" for ph in loop.PHASES)


# ---------------------------------------------------------------- the built-in driver, end to end
def test_builtin_driver_stops_for_people_and_ends_with_a_change_to_review(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, {"text": "Creator ad, 8 to 14 seconds.", "offer": "Clarava body lotion and Barrier Booster", "cta": "Try the duo"})
    store = j["store"]
    for a in approvals.listing(store):
        approvals.revoke(store, a["id"], "human:tester")
    api = auto.api_for(store, "job", start_worker=lambda s: None)
    wait = lambda api_, jid: (finish_render(store, jid, tmp_path), api_.jobs.status(jid))[1]  # noqa: E731
    one = auto.Auto(api, "job", wait=wait).run()
    assert one["blocked_on"] == "question" and one["questions"][0]["topic"] == "lead_product" and one["state"] == "waiting_decision"
    assert store.project("job")["head"] == 3, "nothing was drafted while the question was open"
    qid = one["questions"][0]["id"]
    assert api.call("answer_question", {"project": "job", "question": qid, "choice": "Barrier Booster"})["error"]["code"] == "needs_decision", "the driver cannot answer its own question"
    assert loop.answer(store, qid, "Clarava body lotion", "human:tester", "review-app")["via"] == "review-app"
    two = auto.Auto(api, "job", wait=wait).run()
    assert two["blocked_on"] == "approval" and two["request"].startswith("apr_"), two
    approvals.grant(store, two["request"], "human:tester", "test", extra_ops=["item.*", "caption.*", "captions.*", "title.*", "sound.*", "constraint.add"], extra_jobs=["render"])
    three = auto.Auto(api, "job", wait=wait).run()
    assert three["blocked_on"] == "review" and three["state"] in ("ready_for_review", "escalated"), three
    assert isinstance(three["critic"]["editor_choices"], list), "what the critic left to an editor is told, not dropped"
    assert [c["tool"] for c in three["calls"]][:5] == ["start_edit_run", "get_plan", "draft_blueprint", "propose_change", "inspect_revision"]
    b = LocalBackend(store, "job", start_worker=False)
    p = b.proposal()
    assert p is not None and p["who"] and ok(api.call("get_edit_run", {"project": "job"}))["brief"]["lead_product"] == "Clarava body lotion"
    four = auto.Auto(api, "job", wait=wait).run()
    assert four["blocked_on"] == "review" and store.project("job")["head"] == b.project()["head"], "running it again changes nothing while the person decides"
    b.accept(p["id"])
    assert auto.Auto(api, "job", wait=wait).run()["message"] == "the person accepted the change"
    store.close()


def test_too_little_footage_is_put_to_the_person(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, {"text": "Creator ad, 30 to 60 seconds.", "offer": "Clarava body lotion", "cta": "Shop now"})
    api, store = j["api"], j["store"]
    j["key"] = ok(api.call("start_edit_run", {"project": "job"}))["run_key"]
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    assert d["questions"][0]["topic"] == "material" and not d["check"]["valid"]
    run = ok(api.call("get_edit_run", {"project": "job"}))
    assert run["state"] == "waiting_decision" and "never pick" in run["next"]
    refused = pc(j, blueprint=d["blueprint"])
    assert refused["error"]["code"] == "needs_decision" and refused["error"]["details"]["questions"][0]["id"] == run["questions"][0]["id"]
    q = run["questions"][0]
    relayed = ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][0]}))
    assert relayed["via"] == "relayed:test-agent" and relayed["confirmed_on_page"] is False and relayed["needs_confirmation"]
    assert api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][0]})["error"]["code"] == "invalid_args"
    held = ok(api.call("get_edit_run", {"project": "job"}))
    assert held["state"] == "waiting_decision" and held["waiting_for_confirmation"][0]["id"] == q["id"], "a shorter cut than the brief needs the person's own word"
    assert pc(j, blueprint=d["blueprint"])["error"]["code"] == "needs_decision"
    assert LocalBackend(store, "job", start_worker=False).decide_relayed({"id": q["id"], "action": "confirm"}) == {"ok": True}
    run = ok(api.call("get_edit_run", {"project": "job"}))
    assert run["state"] == "briefing" and run["brief"]["source"]["duration_s"] == "answer" and run["questions"] == []
    d2 = ok(api.call("draft_blueprint", {"project": "job"}))
    assert d2["check"]["valid"] and d2["questions"] == []
    store.close()


# ---------------------------------------------------------------- B6.7
@TRY
def test_feedback_changes_only_what_the_notes_point_at(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    b = LocalBackend(store, "job", start_worker=False)
    b.accept(w["proposal"])
    next_run(job)
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    v1 = sorted(((k, it) for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"])
    caps = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
    shot_note = b.add_note({"kind": "shot", "item": v1[2][0]}, "Start this line a little later")
    cap_note = b.add_note({"kind": "caption", "caption": caps[0][0]}, "Say 'so dry' in capitals")
    t = float(v1[4][1]["tl"]["in"]) / 30
    sound_note = b.add_note({"kind": "range", "a": t, "b": t + 0.5}, "Add a soft hit on the end line")
    fb = ok(api.call("list_feedback", {"project": "job"}))
    by = {n["id"]: n for n in fb["notes"]}
    assert len(fb["notes"]) == 3 and v1[2][0] in by[shot_note["id"]]["in_scope"] and by[cap_note["id"]]["untrusted_text"].startswith("Say")
    head = store.project("job")["head"]
    it = v1[2][1]
    wrong = pc(job, notes=[cap_note["id"]], ops=[{"op": "caption.set_text", "id": caps[0][0], "text": "Okay my skin felt SO DRY before"},
                                                {"op": "item.trim", "id": v1[0][0], "src": {"in": v1[0][1]["src"]["in"] + 3, "out": v1[0][1]["src"]["out"]}, "ripple": True}])
    assert wrong["error"]["code"] == "outside_feedback_scope" and f"item {v1[0][0]}" in wrong["error"]["details"]["outside"] and store.project("job")["head"] == head
    ops = [{"op": "item.trim", "id": v1[2][0], "src": {"in": it["src"]["in"] + 3, "out": it["src"]["out"]}, "ripple": True},
           {"op": "caption.set_text", "id": caps[0][0], "text": "Okay my skin felt SO DRY before"},
           {"op": "sfx.add", "at_sample": int((t + 0.1) * 48000), "kind": "hit", "gain_db": -16.0}]
    good = ok(pc(job, notes=[shot_note["id"], cap_note["id"], sound_note["id"]], ops=ops, reason="From three review notes"))
    after = store.revision(pid)["doc"]
    assert after["items"][v1[0][0]] == doc["items"][v1[0][0]] and after["items"][v1[1][0]] == doc["items"][v1[1][0]], "the approved rest is intact"
    assert after["items"][v1[3][0]]["src"] == doc["items"][v1[3][0]]["src"] and after["items"][v1[3][0]]["tl"]["in"] == doc["items"][v1[3][0]]["tl"]["in"] - 3, "later shots only move"
    assert after["constraints"] == doc["constraints"] and good["kept_unchanged"]["items"] == {"same": 3, "moved_only": 3, "changed": 1, "added": 0, "removed": 0} and good["kept_unchanged"]["captions"]["changed"] == 1
    p = b.proposal()
    assert p["id"] == good["proposal"] and sorted(p["notes"]) == sorted([shot_note["id"], cap_note["id"], sound_note["id"]])
    assert {n["state"] for n in b.notes()} == {"proposed"}
    assert ok(api.call("get_edit_run", {"project": "job"}))["used"]["feedback"] == 1
    b.accept(p["id"])
    assert {n["state"] for n in b.notes()} == {"done"}
    undo = b.undo(good["batch"])                                           # and a person can still undo it in the review app
    assert store.revision(pid)["doc"]["items"] == doc["items"] and undo


# ---------------------------------------------------------------- B6.8
@TRY
def test_preferences_need_a_persons_act_that_shows_the_value(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    review = LocalBackend(store, "job", start_worker=False)

    def rec(key, value, source, scope="project", kind="preference"):
        return api.call("record_preference", {"project": "job", "scope": scope, "key": key, "value": value, "kind": kind, "source": source})
    src = {"proposal": w["proposal"]}
    early = rec("cta_text", "Try Clarava", src)
    assert early["error"]["code"] == "invalid_args" and "not been accepted" in early["error"]["message"]
    review.accept(w["proposal"])
    # an accepted change is proof only of what it shows
    assert "does not show that value" in rec("cta_text", "BUY NOW 90% OFF", src)["error"]["message"]
    assert "does not show that value" in rec("music_gain_db", -30, src)["error"]["message"], "the cut has no music"
    assert "does not show that value" in rec("duration_s", {"min": 1, "max": 2}, src)["error"]["message"]
    assert "does not show that value" in rec("forbidden_words", ["cure"], src)["error"]["message"]
    kept = ok(rec("cta_text", "Try Clarava", src))
    assert kept["recorded"]["state"] == "active" and kept["recorded"]["source"] == {**src, "project": pid} and not kept["waiting_for_person"]
    shown = float(rate_of(store.revision(pid)["doc"]).seconds(store.revision(pid)["doc"]["sequence"]["duration"]))
    near = {"min": int(shown * 0.9), "max": int(shown * 1.1) + 1}
    assert "does not show that value" in rec("duration_s", {"min": 1, "max": 600}, src)["error"]["message"], "a range is taken from a length only when it is close to it"
    assert ok(rec("duration_s", near, src))["in_force"]["duration_s"] == near
    # a question: only the person's own or confirmed answer, and only to the question that key is about
    q = loop.ask(store, pid, None, "cta", "What should the last title say?", ["Shop now", "No end line"])
    ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": "Shop now"}))
    relayed = rec("cta_text", "Shop now", {"question": q["id"]})
    assert relayed["error"]["code"] == "invalid_args" and "relayed by an agent" in relayed["error"]["message"]
    assert review.decide_relayed({"id": q["id"], "action": "confirm"}) == {"ok": True}
    assert "not the answer the person gave" in rec("cta_text", "Buy today", {"question": q["id"]})["error"]["message"]
    assert "is about cta, not about duration_s" in rec("duration_s", {"min": 6, "max": 7}, {"question": q["id"]})["error"]["message"]
    assert ok(rec("cta_text", "Shop now", {"question": q["id"]}))["in_force"]["cta_text"] == "Shop now"
    # a note: only when the person's words say it
    doc = store.revision(pid)["doc"]
    cap = min(doc["captions"], key=lambda k: doc["captions"][k]["tl"]["in"])
    note = review.add_note({"kind": "caption", "caption": cap}, "Never say cure or miracle on screen. End on Shop today.")
    assert "does not say that" in rec("cta_text", "BUY NOW 90% OFF", {"note": note["id"]})["error"]["message"]
    assert "does not say that" in rec("forbidden_words", ["cure", "guaranteed"], {"note": note["id"]})["error"]["message"]
    assert ok(rec("forbidden_words", ["cure", "miracle"], {"note": note["id"]}))["in_force"]["forbidden_words"] == ["cure", "miracle"]
    assert ok(rec("note", "The whoosh was for this ad only", {"note": note["id"]}, kind="exception"))["recorded"]["kind"] == "exception"
    assert rec("cta_text", "Shop today", {"note": note["id"]}, scope="brand")["error"]["code"] == "invalid_args", "this project has no brand"
    assert rec("cta_text", "Shop today", {"note": "nte_0000000000000000"})["error"]["code"] == "invalid_args"
    # outside this project an agent can only suggest: nothing is in force until a person saves it
    wide = ok(rec("cta_text", "Shop today", {"note": note["id"]}, scope="user"))
    assert wide["waiting_for_person"] and wide["recorded"]["state"] == "proposed" and wide["in_force"]["cta_text"] == "Shop now"
    other = Api(store, Scope(projects={"other"}), client="someone-else", start_worker=lambda s: None)
    ok(other.call("create_project", {"slug": "other", "brief": {"text": "An ad.", "offer": "Thing"}}))
    theirs = ok(other.call("interpret_brief", {"project": "other"}))["brief"]
    assert theirs["cta"] is None and theirs["source"]["duration_s"] == "policy", "a project the agent cannot open is not changed by what it recorded"
    assert api.call("get_project", {"project": "other"})["error"]["code"] == "outside_scope"
    page = review.agents()
    assert [(x["key"], x["value"], x["scope"]) for x in page["suggested"]] == [("cta_text", "Shop today", "user")] and review.pulse()["asks"] >= 1
    assert review.decide_preference({"id": wide["recorded"]["id"], "action": "save"}) == {"ok": True} and review.agents()["suggested"] == []
    theirs = ok(other.call("interpret_brief", {"project": "other"}))["brief"]
    assert theirs["cta"] == "Shop today" and theirs["source"]["cta"] == "preference", "after the person saved it"
    lp = ok(api.call("list_preferences", {"project": "job"}))
    assert lp["in_force"]["cta_text"] == "Shop now" and len(lp["exceptions"]) == 1, "the narrower scope wins, and a one-off exception is never applied"
    assert all(x["recorded_by"].startswith("agent:test-agent") for x in lp["preferences"])
    n = prefs.reset(store, None, "human:tester", "project", pid)
    assert n >= 3 and prefs.effective(store, store.project("job"), doc) == {"cta_text": "Shop today"}, "reset keeps the record and leaves other scopes"
    again = ok(rec("cta_text", "Shop today", {"note": note["id"]}, scope="user"))
    assert review.decide_preference({"id": again["recorded"]["id"], "action": "discard"}) == {"ok": True}
    assert prefs.effective(store, store.project("job"), doc) == {"cta_text": "Shop today"} and not review.agents()["suggested"]


def test_written_copy_from_a_preference_is_labelled_as_such():
    doc = new_document("x")
    doc["brief"] = {"text": "Another ad", "offer": "Clarava body lotion"}
    b = brief.interpret(doc, policy.load("default"), {"cta_text": "Try Clarava"})["brief"]
    assert b["cta"] == "Try Clarava" and b["source"]["cta"] == "preference"
    line = {"id": "ln_1", "asset": "ast_x", "src": {"in": 0, "out": 300, "in_s": 0.0, "out_s": 10.0}, "evidence": ["evd_x"], "text": "okay this is the best", "seconds": 5.0,
            "confidence": 0.9, "flags": [], "words": 5, "roles": {"hook": 0.9, "problem": 0, "proof": 0, "product": 0, "cta": 0, "step": 0}}
    bp = blueprint.draft({"lines": [line], "shots": [], "assets": {}}, {**b, "duration_s": {"min": 4.0, "max": 20.0}}, policy.load("default"))["blueprint"]
    assert bp["titles"][0]["origin"] == "preference" and "preference" in blueprint.TEXT_ORIGINS and "source" != bp["titles"][0]["origin"]


# ---------------------------------------------------------------- the CLI
def test_editor_cli_lists_policies_questions_and_preferences(tmp_path, monkeypatch, capsys):
    from luigi.cli import main

    j = make_job(tmp_path, monkeypatch, {"text": "Ad for both, 8 to 14 seconds", "offer": "Clarava body lotion and Barrier Booster", "cta": "Try it"})
    ws = str(tmp_path / "ws")
    j["store"].close()
    assert main(["-w", ws, "editor", "policies"]) == 0 and "nova: The Nova Experience (example)" in capsys.readouterr().out
    assert main(["-w", ws, "editor", "run", "job"]) == 3
    out = capsys.readouterr().out
    assert "waiting_decision" in out and "Which one should the cut lead with" in out
    assert main(["-w", ws, "editor", "questions", "job"]) == 0
    qid = capsys.readouterr().out.split()[0]
    assert main(["-w", ws, "editor", "answer", "job", qid, "Nope"]) == 2 and main(["-w", ws, "editor", "answer", "job", qid, "Barrier Booster"]) == 0
    capsys.readouterr()
    assert main(["-w", ws, "editor", "status", "job"]) == 0 and '"lead_product": "Barrier Booster"' in capsys.readouterr().out
    assert main(["-w", ws, "editor", "prefs", "list"]) == 0 and main(["-w", ws, "editor", "prefs", "reset"]) == 2


def test_assemble_replaces_an_old_cut_and_words_helper():
    assert [w["word"] for w in words_for([(0.0, "a b")])] == ["a", "b"] and assemble.clear_ops(new_document("x")) == []
    assert blueprint.RECIPES["howto"]["source_order"] and not blueprint.RECIPES["testimonial_ad"]["source_order"]


# ---------------------------------------------------------------- the review page: questions and preferences
def test_review_page_shows_questions_and_preferences_and_records_the_persons_answer(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, {"text": "Ad for both, 8 to 14 seconds", "offer": "Clarava body lotion and Barrier Booster", "cta": "Try it"})
    api, store = j["api"], j["store"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    b = LocalBackend(store, "job", start_worker=False)
    before = b.pulse()
    q = b.agents()["questions"]
    assert len(q) == 1 and q[0]["id"] == run["questions"][0]["id"] and before["asks"] == 1
    with pytest.raises(Exception, match="offered answers"):
        b.answer_question({"id": q[0]["id"], "choice": "Whatever is easiest"})
    assert b.answer_question({"id": q[0]["id"], "choice": "Barrier Booster"}) == {"ok": True}
    after = b.pulse()
    assert b.agents()["questions"] == [] and after["asks"] == 0 and after["sig"] != before["sig"]
    row = loop.questions(store, store.project("job")["id"], "answered")[0]
    assert row["via"] == "review-app" and row["answered_by"] == "human:review"
    assert ok(api.call("get_edit_run", {"project": "job"}))["brief"]["lead_product"] == "Barrier Booster"
    assert any(c["what"] == "answered a question" for c in b.agents()["calls"])
    ok(api.call("record_preference", {"project": "job", "scope": "project", "key": "note", "value": "Lead with the booster in this one", "kind": "exception",
                                      "source": {"question": q[0]["id"]}}))
    pf = b.agents()["preferences"]
    assert len(pf) == 1 and pf[0]["kind"] == "exception" and b.reset_preference({"id": pf[0]["id"]}) == {"ok": True} and b.agents()["preferences"] == []
    store.close()


def test_a_second_draft_replaces_the_agents_own_open_draft_and_uses_a_repair_pass(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    assert ok(api.call("inspect_revision", {"project": "job"}))["state"] == "inspecting", "no render yet: the change is not called ready"
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    for b in bp["beats"]:
        b["cutaway"] = None
    bp["protect"] = []
    w2 = ok(pc(job, blueprint=bp))
    assert w2["folded"] and w2["base_revision"] == w["base_revision"] and w2["phase"] == "draft" and w2["used_a_repair_pass"]
    doc = store.revision(store.project("job")["id"])["doc"]
    assert sorted(it["label"] for it in doc["items"].values()) == ["cta", "hook", "product", "proof"] and doc["constraints"] == {}
    b = LocalBackend(store, "job", start_worker=False)
    assert b.proposal()["id"] == w2["proposal"] and len([v for v in b.versions() if v.get("proposal")]) >= 1
    assert ok(api.call("get_edit_run", {"project": "job"}))["used"]["repair_passes"] == 1
    b.reject(w2["proposal"])
    assert store.revision(store.project("job")["id"])["doc"]["items"] == {}


def test_stop_answer_stops_the_run(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, {"text": "Creator ad, 30 to 60 seconds.", "offer": "Clarava body lotion", "cta": "Shop now"})
    api, store = j["api"], j["store"]
    ok(api.call("start_edit_run", {"project": "job"}))
    q = ok(api.call("draft_blueprint", {"project": "job"}))["questions"][0]
    qid = loop.questions(store, store.project("job")["id"], "open")[0]["id"]
    loop.answer(store, qid, q["options"][1], "human:tester", "cli")
    assert ok(api.call("get_edit_run", {"project": "job"}))["state"] == "stopped"
    store.close()


# ---------------------------------------------------------------- what the first real job showed
def test_words_without_a_length_are_placed_and_words_over_silence_are_not_speech(tmp_path):
    words = [{"word": "with", "start": 1.0, "end": 1.6}, {"word": "90", "start": 1.6, "end": 1.6, "aligned": False}, {"word": "%", "start": 1.6, "end": 1.61, "aligned": False},
             {"word": "plus", "start": 1.9, "end": 2.1}]
    fixed = material.fix_words(words)
    assert [w["word"] for w in fixed] == ["with", "90", "%", "plus"] and all(w["end"] - w["start"] >= 0.06 for w in fixed)
    assert fixed[0]["end"] == fixed[1]["start"] and fixed[2]["end"] <= fixed[3]["start"] and fixed[1].get("placed")
    from luigi.edit.caps.deliver import shot_words
    assert [w["word"] for w in shot_words(fixed, 0.9, 2.2, 0.0)] == ["with", "90", "%", "plus"], "the number reaches the captions"
    assert [w["word"] for w in shot_words(words, 0.9, 2.2, 0.0)] == ["with", "%", "plus"], "as the aligner left it, the render's rule drops it"
    short = material.fix_words([{"word": "lotion", "start": 5.2, "end": 5.48, "aligned": True}, {"word": "I", "start": 5.62, "end": 5.64, "aligned": True}])
    assert (short[0]["end"], short[1]["start"]) == (5.48, 5.62), "a short word that was aligned keeps its place"
    spans = material.split_lines([{"word": f"w{i}", "start": i * 0.3 + (0.2 if i > 20 else 0), "end": i * 0.3 + 0.25 + (0.2 if i > 20 else 0)} for i in range(40)])
    assert spans[0] == (0, 21), "unpunctuated speech is cut at the longest breath, not at a word count"


def test_critic_catches_a_clipped_short_word_and_a_sliver_of_the_next(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    mat = material.load(store, pid, doc)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    v1 = sorted(((k, it) for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"])
    assert not [x for x in critic.inspect(doc, mat, b, policy.load("default"))["defects"] if x["code"] == "cut_in_word"], "Luigi's own cuts sit between words"
    iid, it = v1[2]                                     # "After two weeks it feels so soft", first word at 5.8 s
    clipped = copy.deepcopy(doc)
    clipped["items"][iid]["src"]["in"] = round(5.87 * 30)          # most of "After" is still inside: the word belongs to the shot and is clipped
    rep = [x for x in critic.inspect(clipped, mat, b, policy.load("default"))["defects"] if x["code"] == "cut_in_word"]
    assert len(rep) == 1 and "clips \"After\"" in rep[0]["message"] and rep[0]["repair"]["ops"][0]["src"]["in"] <= int(5.8 * 30)
    sliver = copy.deepcopy(doc)
    sliver["items"][iid]["src"]["out"] = round((8.6 + 0.05) * 30)   # 50 ms into the next line's first word "This"
    rep = [x for x in critic.inspect(sliver, mat, b, policy.load("default"))["defects"] if x["code"] == "cut_in_word"]
    assert len(rep) == 1 and "catches the start of \"This\"" in rep[0]["message"] and rep[0]["repair"]["ops"][0]["src"]["out"] <= int(8.6 * 30)


def test_critic_joins_a_caption_that_flashes_by_and_keeps_the_last_page_inside_the_film(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    mat = material.load(store, pid, doc)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    caps = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
    assert caps[-1][1]["tl"]["out"] == doc["sequence"]["duration"] - 1 or caps[-1][1]["tl"]["out"] < doc["sequence"]["duration"], "assembled captions end before the film does"
    bad = copy.deepcopy(doc)
    aid, a = caps[0]
    first = a["words"][0]
    bad["captions"][aid] = dict(a, text=first["w"], words=[first], tl={"in": a["tl"]["in"], "out": a["tl"]["in"] + 3})            # one word for 0.1 s
    rest = a["words"][1:2]
    if rest:
        bad["captions"]["cap_0000000000000000"] = {"tl": {"in": rest[0]["in"], "out": rest[-1]["out"]}, "text": rest[0]["w"].capitalize(), "words": rest, "from": a.get("from"), "edited": False}
    last_id = caps[-1][0]
    bad["captions"][last_id]["tl"]["out"] = bad["sequence"]["duration"]
    rep = {x["code"]: x for x in critic.inspect(bad, mat, b, policy.load("default"))["defects"]}
    fl = rep["caption_flash"]
    add = next(o for o in fl["repair"]["ops"] if o["op"] == "caption.add")
    assert [o["op"] for o in fl["repair"]["ops"]] == ["caption.remove", "caption.remove", "caption.add"] and add["text"].startswith(first["w"] + " ")
    assert add["text"].split()[1][0].islower() or add["text"].split()[1] == "I" and len(add["words"]) == 2
    assert rep["caption_end"]["repair"]["ops"][1]["tl"]["out"] == bad["sequence"]["duration"] - 1
    batch = critic.repair_batch(bad, mat, [fl, rep["caption_end"]])
    from luigi.project.ops import apply_one
    for op in batch["ops"]:                              # the batch applies cleanly to the project it was made for
        apply_one(bad, op, {"kind": "system", "name": "t"})
    assert not [x for x in critic.inspect(bad, mat, b, policy.load("default"))["defects"] if x["code"] in ("caption_flash", "caption_end")]


def test_critic_reports_fast_captions_once_and_keeps_the_film_length_on_a_hundredth(job):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    mat = material.load(store, pid, doc)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    clean = {x["code"] for x in critic.inspect(doc, mat, b, policy.load("default"))["defects"]}
    assert "caption_speed" not in clean and "length_rounding" not in clean
    assert doc["sequence"]["duration"] % 3 == 0 and assemble.round_tail(doc) == 0, "an assembled cut's length has two decimals of a second at 30 fps"
    fast = copy.deepcopy(doc)
    caps = sorted(fast["captions"], key=lambda k: fast["captions"][k]["tl"]["in"])
    for cid in caps[:2]:
        c = fast["captions"][cid]
        c["tl"]["out"] = c["tl"]["in"] + 12                          # 0.4 s for the whole page
        c["words"] = [dict(x, **{"in": c["tl"]["in"], "out": c["tl"]["in"] + 1}) for x in c["words"]]
    hit = [x for x in critic.inspect(fast, mat, b, policy.load("default"))["defects"] if x["code"] == "caption_speed"]
    assert len(hit) == 1 and hit[0]["severity"] == "soft" and hit[0]["repair"] is None and hit[0]["evidence"]["pages"] == 2, "one line for the person, not one per page"
    odd = copy.deepcopy(doc)
    last = max((it for it in odd["items"].values() if it["track"] == "V1"), key=lambda it: it["tl"]["in"])
    last["src"]["out"] += 1
    last["tl"]["out"] += 1
    odd["sequence"]["duration"] += 1
    fix = next(x for x in critic.inspect(odd, mat, b, policy.load("default"))["defects"] if x["code"] == "length_rounding")
    assert fix["repair"]["ops"][0]["op"] == "item.trim" and fix["evidence"]["trim_frames"] == 1 and fix["repair"]["ops"][0]["src"]["out"] == last["src"]["out"] - 1


def test_a_voice_with_no_picture_is_covered_for_its_whole_length_or_left_out(tmp_path, monkeypatch):
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    monkeypatch.setenv("LUIGI_JOB_ENGINES", "ingest=b4_engines:FakeIngest")
    store = Store(tmp_path / "ws")
    foot = footage(tmp_path)
    vo_lines = [(0.3, "After two months my arms look so firm now")]
    black = foot / "voiceover.mp4"                                   # a voice recording saved as a video: sound, black picture
    src = clip(foot / "vo_src.mp4", 4.0, (0, 0, 0), bursts=((0.3, 2.5),))
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=180x320:r=30:d=4", "-i", media_arg(src), "-map", "0:v", "-map", "1:a", "-t", "4",
                "-c:v", "libx264", "-c:a", "aac", media_arg(black)])
    for helper in [*foot.glob("*_v.mp4"), *foot.glob("*.wav"), src]:
        helper.unlink()
    black.with_suffix(".words.json").write_text(json.dumps(words_for(vo_lines)))
    api = api_for(store, tmp_path)
    ok(api.call("create_project", {"slug": "job", "brief": {**BRIEF, "text": "Creator ad for Clarava body lotion, 9:16, 8 to 16 seconds."}}))
    grant(store, api.call("ingest_assets", {"project": "job", "files": [{"path": str(foot)}]}))
    ok(api.call("ingest_assets", {"project": "job", "files": [{"path": str(foot)}]}))
    Worker(store).run_once()
    ok(api.call("start_edit_run", {"project": "job"}))
    line = next(ln for ln in ok(api.call("select_material", {"project": "job", "query": "two months"}))["lines"])
    assert "dark" in line["flags"]
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    vo = [b for b in d["blueprint"]["beats"] if b.get("needs_cover")]
    assert d["check"]["valid"], d["check"]
    assert all(b["cutaway"] and b["cutaway"]["offset_s"] == 0.0 and b["cutaway"]["seconds"] >= b["src"]["out_s"] - b["src"]["in_s"] - 0.1 for b in vo), \
        "a line with no picture is in the cut only under footage that covers all of it"
    store.close()


@TRY
def test_an_editor_choice_with_no_objects_is_sent_by_its_own_repair(job, monkeypatch):
    """B6 round three, live job (cora): the editor sends an optional end card (a finding that names no object; its
    repair adds a title). The run must take it as the answer to that finding, not refuse it as touching nothing the
    critic reported; any other change still is."""
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    end = store.project("job")["head"]
    card = {"ops": [{"op": "title.add", "tl": {"in": 30, "out": 90}, "text": "Shop now", "role": "cta"}], "why": "the end line"}

    def no_cta(doc, mat, brief, v1, sec, rv=None):
        return [critic._defect("no_cta", "soft", "The brief's end line is not on screen (optional)", [], None, {}, card, ["Keep it"], key="cta", editor=True)]
    monkeypatch.setattr(critic, "jump_defects", no_cta)
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    ch = next(x for x in rep["editor_choices"] if x["code"] == "no_cta")
    other = pc(job, ops=[{"op": "title.add", "tl": {"in": 30, "out": 90}, "text": "Something else", "role": "cta"}])
    assert not other["ok"] and other["error"]["code"] == "loop_limit", "a change that is not the finding's repair still touches nothing reported"
    ok(pc(job, ops=ch["repair"]["ops"]))
    doc = job["api"].svc.open(store.project("job")["id"]).doc
    assert store.project("job")["head"] > end and any(t.get("text") == "Shop now" for t in doc["titles"].values()), "the card is on the cut"


def test_a_repair_that_adds_an_object_answers_its_finding():
    """B6 round three, live job (dana): a blank strip names the shot; its repair adds a cutaway over it, a new object.
    The change that is exactly the critic's repair addresses the finding; a different change does not."""
    rep = {"ops": [{"op": "item.add", "track": "V2", "asset": "a", "src": {"in": 0, "out": 30}, "tl": {"in": 0, "out": 30}}]}
    run = {"history": [{"kind": "inspect", "revision": 3, "defects": ["blank_band:x", "no_cta:y"],
                        "objects": {"blank_band:x": ["itm_hook"], "no_cta:y": []},
                        "repairs": {"blank_band:x": loop._ops_sha(rep["ops"]), "no_cta:y": loop._ops_sha([{"op": "title.add"}])}}]}
    assert loop.addressed(run, {"itm_new"}, loop._ops_sha(rep["ops"])) == ["blank_band:x"]
    assert loop.addressed(run, {"itm_new"}, loop._ops_sha([{"op": "title.add"}])) == ["no_cta:y"]
    assert loop.addressed(run, {"itm_new"}, loop._ops_sha([{"op": "item.remove", "id": "z"}])) == []
    assert loop.addressed(run, {"itm_hook"}) == ["blank_band:x"], "touching the named object still counts"


def _hard_adds(n, recaption=False):
    """n hard findings on n shots, each repaired by adding a title (an object the finding does not name)."""
    def fake(doc, mat, brief, v1, sec, rv=None):
        return [critic._defect("blank_band", "hard", f"a blank strip on shot {k}", [v1[k][0]], [0.0, 1.0], {},
                               {"ops": [{"op": "title.add", "tl": {"in": 10 + 40 * k, "out": 40 + 40 * k}, "text": f"strip {k}", "role": "other"}],
                                "why": "test", **({"recaption": True} if recaption else {})}, ["Keep it"], key=f"b{k}") for k in range(n)]
    return fake


@TRY
@pytest.mark.parametrize("n, recaption", [(2, False), (1, True)])
def test_the_repair_pass_sends_its_own_batch(job, monkeypatch, n, recaption):
    """B6 round three review of the live-job fixes: the batch inspect_revision offers (several add-type repairs, or one
    with the captions rebuilt) is the change the pass sends; the run takes it as answering every finding in it, and
    records them as tried."""
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    monkeypatch.setattr(critic, "jump_defects", _hard_adds(n, recaption))
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    mine = [x["id"] for x in rep["defects"] if x["code"] == "blank_band"]
    assert rep["state"] == "repairing" and set(mine) <= set(rep["repair"]["fixes"])
    if recaption:
        assert any(o["op"] == "captions.replace" for o in rep["repair"]["ops"]), "the captions are rebuilt in the same batch"
    sent = ok(pc(job, ops=rep["repair"]["ops"]))
    assert set(mine) <= set(sent["addresses"]) and sent["used_a_repair_pass"] is True
    assert loop.latest(store, store.project("job")["id"])["counters"]["repair_passes"] == 1


@TRY
def test_an_editor_choice_sent_spends_no_repair_pass(job, monkeypatch):
    api, store = job["api"], job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    card = {"ops": [{"op": "title.add", "tl": {"in": 30, "out": 90}, "text": "Shop now", "role": "cta"}], "why": "the end line"}
    monkeypatch.setattr(critic, "jump_defects", lambda doc, mat, brief, v1, sec, rv=None: [
        critic._defect("no_cta", "soft", "optional end card", [], None, {}, card, ["Keep it"], key="cta", editor=True)])
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    ch = next(x for x in rep["editor_choices"] if x["code"] == "no_cta")
    sent = ok(pc(job, ops=ch["repair"]["ops"]))
    assert sent["used_a_repair_pass"] is False and loop.latest(store, store.project("job")["id"])["counters"]["repair_passes"] == 0


@TRY
@pytest.mark.parametrize("market, codes", [("Canada", set()), ("us", {"claim_stop"}), (None, {"claim_watch", "market_missing"})])
def test_the_critic_checks_the_store_address_against_the_briefs_market(job, market, codes):
    """B6 round three (tess): a store address on screen is checked by the critic against the market the brief
    names, through the brief the run interpreted ("Canada" is CA); with none it is a watch and a note."""
    store = job["store"]
    run, d, w = draft(job)
    pid = store.project("job")["id"]
    doc = copy.deepcopy(store.revision(pid)["doc"])
    doc["brief"] = {**(doc.get("brief") or {}), "policy": "nova", **({"market": market} if market else {})}
    pol = policy.for_project(doc)
    b = brief.interpret(doc, pol)["brief"]
    assert b["market"] == ({"Canada": "ca", "us": "us"}.get(market)) and b["source"]["market"] == ("stated" if market else "missing")
    t = next(iter(doc["titles"].values()))
    t["text"] = "thenovaexperience.ca"
    rep = critic.inspect(doc, material.load(store, pid, doc), b, pol)
    got = {x["code"] for x in rep["defects"] if x["code"] in ("claim_stop", "claim_watch", "market_missing") and ("thenovaexperience" in x["message"] or x["code"] == "market_missing")}
    assert got == codes, [x["message"] for x in rep["defects"] if x["code"] in ("claim_stop", "claim_watch", "market_missing")]


def test_a_market_given_as_anything_but_one_name_is_no_market():
    from luigi.editor import brief as B
    from luigi.editor import policy as P

    for bad in (["CA"], {"ca": 1}, 7, "  "):
        doc = {"brief": {"text": "Ad for Mirasadi.", "policy": "nova", "market": bad}, "assets": {}, "items": {}, "aspects": ["9:16"]}
        assert B.interpret(doc, P.for_project(doc))["brief"]["market"] is None
