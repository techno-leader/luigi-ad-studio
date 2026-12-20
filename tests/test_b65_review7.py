"""B6.5, the seventh independent review of b9734e9 (docs/B6_5_PLAN.md section 19). One test per finding, each failing on
b9734e9: an effect switched on is checked and its words shown; a shot inserted with effects shows their words;
propose_edit tells an agent which effects its drafts may not use; the ops path's diff carries the claim check; a line
that is only a dash goes; the guard sees skia's paragraph layout and any text call it does not know; ratings and social
proof are claims."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_b65_review5 as G  # noqa: E402
from test_b6_editor import draft, job, make_job, next_run, ok, pc  # noqa: E402, F401
from test_b6_review1 import granted  # noqa: E402
from test_b65_plan import start  # noqa: E402
from test_b65_review4 import fx  # noqa: E402

from luigi.edit import screentext as ST  # noqa: E402
from luigi.edit.typemotion import capture, dryrun  # noqa: E402
from luigi.edit.typemotion import scene as SC  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.project import diff  # noqa: E402
from luigi.project.service import Service  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

TM = lambda t: {"elements": [{"kind": "text", "text": t}]}  # noqa: E731


def _cut(job):  # noqa: F811
    store = job["store"]
    _, _, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    doc = Service(store).open("job").doc
    v1 = sorted((k for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda k: doc["items"][k]["tl"]["in"])
    return store, review, v1


def _answer(job, store, review, shot, ops):  # noqa: F811
    note = review.add_note({"kind": "shot", "item": shot}, "punchier")
    return granted(store, lambda: pc(job, notes=[note["id"]], ops=ops))


# ---------------------------------------------------------------- 1. switching an effect on
def test_1_switching_on_a_persons_refused_effect_is_refused_for_an_agent(job):  # noqa: F811
    store, review, v1 = _cut(job)
    svc = Service(store)
    svc.apply("job", store.project("job")["head"], [{"op": "effect.add", "id": "eff_2123456789ABCDEF", "item": v1[1], "cap": "sting",
                                                      "params": {"tagline": "CURES ECZEMA"}, "on": False}], actor={"kind": "human", "name": "t"})
    out = _answer(job, store, review, v1[1], [{"op": "effect.set", "id": "eff_2123456789ABCDEF", "item": v1[1], "on": True}])
    assert out["error"]["code"] == "invalid_ops" and "eff_2123456789ABCDEF" in out["error"]["message"], out


def test_1_switching_an_effect_on_shows_its_words():
    item = {"id": "itm_1", "effects": [{"id": "eff_1", "cap": "typemotion", "params": TM("Cures eczema"), "on": False}]}
    on = {"id": "itm_1", "effects": [{**item["effects"][0], "on": True}]}
    assert diff._effect_words("Shot", item["effects"], on["effects"])[0].startswith('Shot effect typemotion (eff_1) turned on, draws: "Cures eczema" [WATCH')
    assert diff._effect_words("Shot", on["effects"], item["effects"]) == ['Shot effect typemotion (eff_1) turned off; it would draw: "Cures eczema"']
    assert plans.ops_effect_problems({"items": {"itm_1": {"effects": [{"id": "e", "cap": "sting", "params": {}, "on": False}]}}},
                                     {"items": {"itm_1": {"effects": [{"id": "e", "cap": "sting", "params": {}, "on": True}]}}})
    assert not plans.ops_effect_problems({"items": {"itm_1": {"effects": [{"id": "e", "cap": "sting", "params": {}, "on": True}]}}},
                                         {"items": {"itm_1": {"effects": [{"id": "e", "cap": "sting", "params": {}, "on": False}]}}}), "switching off is fine"


# ---------------------------------------------------------------- 2. a shot inserted with effects
def test_2_an_inserted_shot_shows_the_words_its_effects_draw(job):  # noqa: F811
    store, review, v1 = _cut(job)
    it = Service(store).open("job").doc["items"][v1[0]]
    out = _answer(job, store, review, v1[0], [{"op": "item.insert", "track": "V2", "asset": it["asset"], "src": it["src"], "at": 0,
                                                "effects": [{"id": "eff_4123456789ABCDEF", "cap": "typemotion", "params": TM("CURES ECZEMA"), "on": True}]}])
    assert out["ok"], out
    assert any('effect typemotion (eff_4123456789ABCDEF) draws: "CURES ECZEMA"' in d for d in out["data"]["diff"]), out["data"]["diff"]


# ---------------------------------------------------------------- 3. propose_edit says what an agent's draft may not use
def test_3_propose_edit_names_effects_outside_the_agent_allow_list(job):  # noqa: F811
    store, review, v1 = _cut(job)
    out = ok(job["api"].call("propose_edit", {"project": "job", "expected_revision": store.project("job")["head"],
                                             "ops": [{"op": "effect.add", "item": v1[0], "cap": "sting", "params": {"tagline": "CURES ECZEMA"}}]}))
    assert out["screen_words"]["outside_agent_allow_list"][0].startswith("effect ") and "a person's approval" in out["screen_words"]["note"]
    assert any('draws: "CURES ECZEMA"' in d for d in out["diff"]), out["diff"]


# ---------------------------------------------------------------- 4. the claim check on the ops path
def test_4_a_title_added_by_an_answer_to_notes_carries_the_claim_check(job):  # noqa: F811
    store, review, v1 = _cut(job)
    out = _answer(job, store, review, v1[0], [{"op": "title.add", "text": "CURES ECZEMA", "tl": {"in": 0, "out": 30}}])
    assert out["ok"], out
    assert any("claim check: [WATCH" in d and "cures" in d for d in out["data"]["diff"]), out["data"]["diff"]


def test_4_an_effect_added_by_an_answer_to_notes_carries_the_claim_check(job):  # noqa: F811
    store, review, v1 = _cut(job)
    out = _answer(job, store, review, v1[0], [{"op": "effect.add", "item": v1[0], "cap": "typemotion", "params": TM("Clinically proven")}])
    assert any('draws: "Clinically proven" [WATCH' in d for d in out["data"]["diff"]), out["data"]["diff"]


# ---------------------------------------------------------------- 5. a line that was only a dash
def test_5_an_element_that_was_only_a_dash_goes_and_the_draft_builds(job):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][0]["id"], "reason": "r", "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "—"}, {"kind": "text", "text": "Fresh"}]}}]
    out = pc(job, blueprint=b)
    assert out.get("ok") or out["error"]["code"] == "needs_decision", out
    if not out.get("ok"):
        assert "empty" not in out["error"]["message"]


def test_5_repair_drops_the_dash_element_and_an_effect_left_empty():
    bp = {"beats": [{"id": "b1"}], "titles": [{"beat": "b1", "text": "—", "origin": "generated"}],
          "effects": [{"beat": "b1", "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "—"}]}},
                      {"beat": "b1", "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "—"}, {"kind": "text", "text": "Fresh"}]}}]}
    bp["screen_text"] = [{"key": r["key"], "where": r["where"], "beat": "b1", "text": r["text"], "origin": "generated"} for r in plans.screen_texts(bp)]
    done = plans.repair_copy(bp, {"rules": {"no_em_dash": True}})
    assert bp["titles"] == [] and [e["params"]["elements"] for e in bp["effects"]] == [[{"kind": "text", "text": "Fresh"}]]
    assert all(d.get("dropped") for d in done) and len(done) == 2      # the title, and the two identical dash rows recorded once


# ---------------------------------------------------------------- 6. the guard: paragraph layout and calls it does not know
def test_6_the_guard_fails_on_skias_paragraph_layout(monkeypatch):
    import skia

    class Para(SC.Element):
        kind = "para"
        keys = {"blurb", "at"}

        def __init__(self, s, ctx):
            super().__init__(s, ctx)
            self.blurb = str(s.get("blurb", ""))

        def draw(self, canvas, t):
            fc = skia.textlayout_FontCollection()
            fc.setDefaultFontManager(skia.FontMgr.RefDefault())
            b = skia.textlayout_ParagraphBuilder.make(skia.textlayout_ParagraphStyle(), fc, skia.Unicodes.ICU.Make())
            b.addText(self.blurb)
            p = b.Build()
            p.layout(400)
            p.paint(canvas, 0, 0)

        def rest_bounds(self):
            return (0, 0, 10, 10)

    table = {**SC.kinds(), "para": Para}
    monkeypatch.setattr(SC, "kinds", lambda: table)
    monkeypatch.setattr(ST, "AGENT_KINDS", ST.AGENT_KINDS | {"para"})
    monkeypatch.setitem(G.BASE, "para", {"kind": "para", "blurb": "Hello"})
    bad = G.kind_failures("para", Para)
    assert any("textlayout_ParagraphBuilder.addText" in b for b in bad) and any("textlayout_Paragraph.paint" in b for b in bad), bad


def test_6_the_guard_fails_on_a_text_call_it_has_never_heard_of(monkeypatch):
    import skia

    monkeypatch.setattr(skia.Font, "drawWordsSomehow", lambda self, s: s, raising=False)
    with capture.primitives() as calls:
        skia.Font().drawWordsSomehow("CURES")
        skia.Font().measureText("CURES")                     # measuring puts nothing on screen
    assert [c for c, _ in calls] == ["skia.Font.drawWordsSomehow"]


def test_6_every_real_kind_still_passes_the_generic_guard():
    for el in list(G.BASE.values()) + [{"kind": "ui", "screen": "checkout"}, {"kind": "ui", "screen": "notification"}]:
        with capture.primitives() as calls:
            dryrun.run({"elements": [el]})
        assert calls == [], (el, calls)


# ---------------------------------------------------------------- 7. ratings and social proof are claims
@pytest.mark.parametrize("text", ["5/5", "\U0001f4af", "12,400 reviews", "4.8 stars", "Verified Buyer", "Rated 4.9/5 by 2k+ customers"])
def test_7_ratings_and_social_proof_are_claims(text):
    bp = {"screen_text": [{"where": "effect", "beat": "b1", "text": text, "origin": "generated"}]}
    assert plans.claims_table(bp, {}, {})[0]["status"] == "WATCH"


def test_7_the_default_review_screen_makes_claims(job):  # noqa: F811
    _, claims, _ = fx(job, {"elements": [{"kind": "ui", "screen": "review", "data": {"reviews": [{"name": "Ann", "text": "Lovely"}]}}]})
    assert claims.get("4.8") == "WATCH" and claims.get("12,400 reviews") == "WATCH" and claims.get("Verified Buyer") == "WATCH", claims
