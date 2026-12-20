"""B6 after the third independent review (2 Dec 2026). Each test failed before its fix.

M1 a token with no letter or digit (an emoji, a row of stars) is a word on screen: a small fix cannot add one;
M2 an agent's `fields` cannot settle what only the person settles (which product leads, the end line, the products),
   cannot override what the brief states, and what it does add is shown on the open change;
m1 small-fix nudges are measured from where the caption was when the run started, so they do not add up;
and a note on a shot does not put a title's wording in scope unless the note is about the wording."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF, grant  # noqa: E402
from test_b6_decisions import accepted, caps_of  # noqa: E402
from test_b6_editor import draft, make_job, next_run, ok, pc  # noqa: E402
from test_b6_review2 import problems, sf  # noqa: E402

from luigi.project.service import Service  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch)
    yield j
    j["store"].close()


# ---------------------------------------------------------------- M1
def test_a_small_fix_cannot_put_symbols_on_screen(job):
    store = job["store"]
    accepted(job)
    doc, caps = caps_of(store)
    head = store.project("job")["head"]
    first, last = doc["captions"][caps[0]], doc["captions"][caps[-1]]
    for extra in ("\U0001F600", "★★★★★", "✅", "!!!"):
        assert "differ from what is said" in problems(sf(job, [{"op": "caption.set_text", "id": caps[0], "text": f"{first['text']} {extra}"}])), extra
    room = doc["sequence"]["duration"] - last["tl"]["out"]
    tl = {"in": last["tl"]["out"], "out": last["tl"]["out"] + room} if room >= 2 else {"in": first["tl"]["in"], "out": first["tl"]["in"] + 2}
    out = sf(job, [{"op": "caption.add", "tl": tl, "text": "★★★★★", "from": first["from"]}])
    assert not out["ok"] and out["error"]["code"] == "invalid_ops", out
    assert store.project("job")["head"] == head and len(caps_of(store)[1]) == len(caps)


# ---------------------------------------------------------------- m1
def test_small_fix_nudges_do_not_add_up_within_a_run(job):
    store = job["store"]
    accepted(job)
    doc, caps = caps_of(store)
    c = doc["captions"][caps[1]]
    retime = lambda by: [{"op": "caption.retime", "id": caps[1], "tl": {"in": c["tl"]["in"], "out": c["tl"]["out"] + by}}]  # noqa: E731
    ok(sf(job, retime(-3)))
    assert "more than 3 frames" in problems(sf(job, retime(-6))), "the second nudge is measured from where the caption was when the run started"
    assert caps_of(store)[0]["captions"][caps[1]]["tl"]["out"] == c["tl"]["out"] - 3
    ok(sf(job, retime(-1)))                                # moving back towards where it was is still a small fix


# ---------------------------------------------------------------- M2
TWO = {**BRIEF, "offer": "Clarava body lotion and Barrier Booster", "cta": ""}


def test_an_agents_fields_cannot_settle_what_only_the_person_settles(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_=TWO)
    store, api = j["store"], j["api"]
    for fields in ({"lead_product": "Barrier Booster"}, {"cta": "Free gift worth 500 dollars with every order"}, {"products": ["Barrier Booster"]},
                   {"message": "Clinically proven"}, {"required_facts": ["x"]}, {"anything_else": 1}):
        out = api.call("start_edit_run", {"project": "job", "fields": fields})
        assert out["error"]["code"] == "invalid_args" and next(iter(fields)) in out["error"]["message"], (fields, out)
    assert store.q("SELECT id FROM editor_runs") == [], "a refused start leaves no run"
    run = ok(api.call("start_edit_run", {"project": "job", "fields": {"goal": "Sell the lotion to women with dry skin", "tone": ["warm"]}}))
    assert {q["topic"] for q in run["questions"]} == {"lead_product", "cta"} and run["state"] == "waiting_decision", "the questions are asked, whatever the agent read"
    assert run["brief"]["lead_product"] is None and run["brief"]["cta"] is None
    changed = api.call("start_edit_run", {"project": "job", "run_key": run["run_key"], "fields": {"cta": "Buy two"}})
    assert changed["error"]["code"] == "invalid_args"
    store.close()


def test_an_agents_reading_never_overrides_the_brief_and_shows_on_the_open_change(job):
    store, api = job["store"], job["api"]
    run, d, w = draft(job, fields={"goal": "Sell the lotion", "audience": "everyone", "duration_s": {"min": 1, "max": 90}, "forbidden": ["no jump cuts"]})
    b = run["brief"]
    assert b["duration_s"] == {"min": 8.0, "max": 14.0} and b["source"]["duration_s"] == "stated", "the brief's own length stands"
    assert b["audience"] == BRIEF["audience"] and b["source"]["audience"] == "stated"
    assert b["goal"] == "Sell the lotion" and b["source"]["goal"] == "agent" and "no jump cuts" in b["forbidden"]
    review = LocalBackend(store, "job", start_worker=False)
    shown = {x["field"]: x["value"] for x in review.proposal()["agent_reading"]}
    assert shown == {"goal": "Sell the lotion", "forbidden": ["no jump cuts"]}, "only what the agent's reading actually put into the brief"
    assert "goal" in ok(api.call("get_edit_run", {"project": "job"}))["proposal"]["built_on_agent_reading"]


# ---------------------------------------------------------------- a shot note and the title over the shot
def test_a_note_on_a_shot_does_not_open_a_titles_wording(job):
    store, api = job["store"], job["api"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    doc = Service(store).open("job").doc
    v1 = sorted((k for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda k: doc["items"][k]["tl"]["in"])
    title = next(iter(doc["titles"]))
    note = review.add_note({"kind": "shot", "item": v1[-1]}, "this shot feels long")
    listed = ok(api.call("list_feedback", {"project": "job"}))["notes"][0]
    assert title not in listed["in_scope"] and v1[-1] in listed["in_scope"]
    ops = [{"op": "title.set", "id": title, "text": "FREE GIFT WORTH 500 DOLLARS"}]
    out = pc(job, notes=[note["id"]], ops=ops)
    if not out["ok"] and out["error"]["code"] == "approval_required":
        grant(store, out)
        out = pc(job, notes=[note["id"]], ops=ops)
    assert out["error"]["code"] == "outside_feedback_scope", out
    worded = review.add_note({"kind": "shot", "item": v1[-1]}, "Change the end line to Shop today")
    listed = {n["id"]: n for n in ok(api.call("list_feedback", {"project": "job"}))["notes"]}
    assert title in listed[worded["id"]]["in_scope"], "a note about the wording does put the title in scope"


# ---------------------------------------------------------------- the paid picture check is dormant (Ravindra, 2 Dec 2026)
def test_the_paid_step_cannot_run_unless_a_person_turns_the_provider_on_for_the_project(job, monkeypatch):
    import json

    from b6_fixtures import finish_render
    from test_b6_decisions import approve, call

    from luigi.agent import TOOLS, approvals
    from luigi.editor import spend, watch

    store, api = job["store"], job["api"]
    f = watch.Fake(usd=0.02, text="ok")
    monkeypatch.setitem(watch.ADAPTERS, "fake", lambda model=None: f)
    monkeypatch.setitem(TOOLS["watch_revision"].schema["properties"]["provider"], "enum", ["anthropic", "fake"])
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    pid = store.project("job")["id"]
    spend.set_limit(store, pid, 5.0, "human:t")                     # a spend limit alone does not turn it on
    before = len(approvals.listing(store, status="pending"))
    for provider in ("anthropic", "fake"):
        out = call(job, "watch_revision", provider=provider)
        assert out["error"]["code"] == "policy_refused" and "off for this project" in out["error"]["message"], out
    assert len(approvals.listing(store, status="pending")) == before, "nothing is put to the person for a step that is off"
    assert not list((store.project_dir("job") / "derived").rglob("*.jpg")) and f.seen == [] and spend.entries(store, pid) == []
    assert ok(api.call("get_edit_run", {"project": "job"}))["spend"]["paid_providers_on"] == []
    # no tool turns it on: not by name, and not through any argument an agent can send
    assert not [n for n in TOOLS if "provider" in n or "turn_on" in n]
    assert "provider_on" not in json.dumps({n: t.schema for n, t in TOOLS.items()})
    with pytest.raises(ValueError):
        spend.turn_on(store, pid, "fake", "agent:test-agent")
    spend.turn_on(store, pid, "fake", "human:ravi")
    assert call(job, "watch_revision", provider="anthropic")["error"]["code"] == "policy_refused", "on for one provider is not on for another"
    approve(store, call(job, "watch_revision", provider="fake"))
    ok(call(job, "watch_revision", provider="fake"))
    spend.turn_off(store, pid, "fake")
    assert call(job, "watch_revision", provider="fake")["error"]["code"] == "policy_refused"


# ---------------------------------------------------------------- fourth review, minor: malformed fields
def test_malformed_fields_are_refused_cleanly_and_the_schema_lists_what_is_read(job):
    from luigi.agent import TOOLS
    from luigi.editor import brief

    api = job["api"]
    bad = ({"forbidden": 5}, {"forbidden": "no music"}, {"forbidden": [1, {"a": 2}]}, {"duration_s": "long"}, {"duration_s": {"min": "a", "max": 30}},
           {"duration_s": {"min": float("nan"), "max": 30}}, {"duration_s": {"min": 40, "max": 30}}, {"duration_s": {"min": 10}}, {"duration_s": {"min": -1, "max": float("inf")}},
           {"tone": 3}, {"tone": [1]}, {"goal": {"x": 1}}, {"audience": ["a"]}, {"recipe": "music_video"}, {"recipe": 7})
    for tool in ("interpret_brief", "start_edit_run"):
        for fields in bad:
            out = api.call(tool, {"project": "job", "fields": fields})
            assert not out["ok"] and out["error"]["code"] == "invalid_args", (tool, fields, out)
            assert next(iter(fields)) in out["error"]["message"]
    assert api.call("interpret_brief", {"project": "job", "fields": {"lead_product": "X"}})["error"]["code"] == "invalid_args", "the read tool refuses what the write tool refuses"
    good = ok(api.call("interpret_brief", {"project": "job", "fields": {"forbidden": ["no jump cuts"], "tone": ["warm"], "goal": "Sell the lotion", "recipe": "testimonial_ad"}}))
    assert "no jump cuts" in good["brief"]["forbidden"]
    # whoever calls the reader directly, a malformed value is ignored, never a crash
    doc = {"brief": {"text": "An ad, 20 to 30 seconds.", "offer": "Thing"}, "assets": {}, "deliverables": [{"aspect": "9:16", "masters": []}]}
    from luigi.editor import policy
    for fields in bad:
        brief.interpret(doc, policy.load("default"), fields=fields)
    for name in ("interpret_brief", "start_edit_run"):
        d = TOOLS[name].schema["properties"]["fields"].get("description", "")
        offered = d[d.index("{"):d.index("}")]                  # the keys it offers, as against the ones it says are never read
        assert all(k in offered for k in brief.AGENT_FIELDS) and not any(k in offered for k in ("lead_product", "cta", "products", "message")), (name, d)
        assert "never read" in d
