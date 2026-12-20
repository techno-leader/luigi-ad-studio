"""B6.5, the fourth independent review of 3dc6e7f: each capability that draws words declares them (luigi/edit/screentext.py),
numbers joined with their words as drawn, and the plan, the claims check and the written-copy trigger read those
declarations. One test per finding, each failing on 3dc6e7f (see docs/B6_5_PLAN.md section 16)."""
import copy
import inspect
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import start  # noqa: E402

from luigi.agent import activity, approvals  # noqa: E402
from luigi.editor import loop, material, plantools  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.editor import policy as policy_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPS = ROOT / "luigi" / "edit" / "caps"
DRAWS = re.compile(r"drawString|TextBlock\(|\bd\.text\(|draw\.text\(|typekit\.(?:tw|font)|text_layer\(|run\(\"type\"|Motion\(\)\.execute|SC\.Scene\(|\"kind\": \"text\"")


def fx(job, params, cap="typemotion", off=("written_copy",)):  # noqa: F811
    """The triggers and claims a plan with this one effect sets off, with the written-copy trigger switched off (so a
    claim is what makes it wait)."""
    api, store = job["api"], job["store"]
    if not job.get("key"):
        start(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    pol, mat, run = policy_mod.for_project(doc), material.load(store, p["id"], doc), loop.latest(store, p["id"])
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][0]["id"], "cap": cap, "reason": "emphasis", "params": params}]
    plans.set_settings(store, p["id"], None, list(off), "human:t")
    b = plantools.prepare_bp(store, p["id"], doc, pol, b)[0]
    pl = plans.compose(b, doc, mat, run["brief"], pol)
    so = plans.signoff(plans.fired(pl, doc, run["brief"], store, p["id"], run), plans.settings(store, p["id"]))
    return ({x["id"] for x in so["because"]} if so["required"] else set()), {c["text"]: c["status"] for c in pl["claims"]}, b


def texts(cap, params):
    return [r["text"] for r in plans.screen_texts({"beats": [{"id": "b1"}], "effects": [{"beat": "b1", "cap": cap, "params": params}]})]


# ---------------------------------------------------------------- the structure: every capability that draws words declares them
def test_every_capability_that_draws_text_declares_what_it_draws():
    from luigi.edit import screentext

    drawing = sorted(f.stem for f in CAPS.glob("*.py") if f.stem != "__init__" and DRAWS.search(f.read_text(encoding="utf-8")))
    names = {f.stem: re.search(r'^\s+name = "(\w+)"', f.read_text(encoding="utf-8"), re.M) for f in CAPS.glob("*.py")}
    caps = {names[m].group(1) if names.get(m) else m for m in drawing}
    missing = sorted(c for c in caps if c not in screentext.DECLARED and c not in screentext.DIAGNOSTIC_ONLY)
    assert missing == [], f"these capabilities draw text and declare nothing in luigi/edit/screentext.py: {missing}"


def test_every_type_motion_element_that_draws_text_is_declared():
    from luigi.edit import screentext
    from luigi.edit.typemotion import scene

    words = re.compile(r"TextBlock\(|text_block\(|self\.text\(|G\.layout\(|Number\(")
    for kind, cls in scene.kinds().items():
        if words.search(inspect.getsource(cls)) or (kind in ("counter", "ring", "bars") and words.search(inspect.getsource(sys.modules[cls.__module__]))):
            assert kind in screentext.TM_KINDS, f"typemotion {kind} draws text and is not declared"


def test_every_phone_screen_string_the_renderer_draws_is_declared():
    from luigi.edit import screentext
    from luigi.edit.typemotion import ui

    src = inspect.getsource(ui)
    keys = set(re.findall(r'(?:\bd|\br|\bit|self\.d)\.get\(\s*["\'](\w+)["\']', src))
    declared = ({k for v in screentext.UI_TEXT.values() for k, _ in v} | {k for v in screentext.UI_JOINED.values() for k in v}
                | {k for k, _ in screentext.UI_REVIEW_ITEM} | {k for k, _ in screentext.UI_NOTE_ITEM} | {"items", "reviews"})
    settings = screentext.UI_SETTINGS
    left = sorted(keys - declared - settings)
    assert left == [], f"ui.py reads these keys: declare each as drawn or a setting in luigi/edit/screentext.py: {left}"


def test_a_counter_draws_through_the_same_join_the_plan_reads():
    from luigi.edit.typemotion import data

    s = {"kind": "counter", "to": 98, "suffix": "% of users saw results", "prefix": "", "decimals": 0}
    assert data.counter_text(s) == "98% of users saw results" == texts("typemotion", {"elements": [s]})[0]
    assert data.ring_text({"value": 0.92}) == "92%" and texts("typemotion", {"elements": [{"kind": "ring", "value": 0.92}]}) == ["92%"]
    src = inspect.getsource(data.CounterEl.__init__) + inspect.getsource(data.BarsEl.__init__)
    assert "counter_text(s)" in src and "bar_text(s, it)" in src, "the renderer uses the declared join"


# ---------------------------------------------------------------- N-A. a fine-print source and a phone screen's address are drawn
@pytest.mark.parametrize("params,text", [
    ({"elements": [{"kind": "counter", "to": 3, "suffix": " x", "source": "Clinically proven, 112 women"}]}, "Clinically proven, 112 women"),
    ({"elements": [{"kind": "ring", "value": 0.4, "source": "Dermatologist approved"}]}, "Dermatologist approved"),
    ({"elements": [{"kind": "bars", "items": [{"label": "Week one", "value": 2}], "source": "Clinically proven"}]}, "Clinically proven"),
    ({"elements": [{"kind": "ui", "screen": "review", "data": {"url": "cure-eczema-guaranteed.com"}}]}, "cure-eczema-guaranteed.com"),
])
def test_na_a_source_line_and_an_address_are_judged_as_screen_text(job, params, text):  # noqa: F811
    because, claims, _ = fx(job, params)
    assert text in claims and claims[text] in ("WATCH", "STOP") and "claims" in because


def test_na_a_mattes_source_is_a_setting():
    assert "fill" not in texts("typemotion", {"elements": [{"kind": "matte", "text": "GLOW", "source": "fill"}]})


# ---------------------------------------------------------------- N-B. the claim is read as drawn: the number with its words
def test_nb_a_counters_number_and_its_words_are_one_claim(job):  # noqa: F811
    because, claims, _ = fx(job, {"elements": [{"kind": "counter", "to": 98, "suffix": "% of users saw results"}]})
    assert claims.get("98% of users saw results") in ("WATCH", "STOP") and "claims" in because
    because, claims, _ = fx(job, {"elements": [{"kind": "ring", "value": 0.92, "label": "would buy again"}]})
    assert claims.get("92%") in ("WATCH", "STOP") and "claims" in because


def test_nb_a_joined_number_is_struck_whole_not_retyped(job):  # noqa: F811
    _, _, b = fx(job, {"elements": [{"kind": "counter", "to": 98, "suffix": "%"}, {"kind": "text", "text": "Real results"}]})
    key = next(r["key"] for r in b["screen_text"] if r["text"] == "98%")
    assert next(r for r in b["screen_text"] if r["key"] == key).get("fixed")
    with pytest.raises(ValueError, match="joined"):
        plans.apply_changes(b, {"texts": {key: "99%"}})
    out = plans.apply_changes(b, {"texts": {key: None}})
    assert [e["kind"] for e in out["effects"][0]["params"]["elements"]] == ["text"]


# ---------------------------------------------------------------- N-C and N-D. a struck text element goes; the record names its words
def held(job, effects):  # noqa: F811
    api, store = job["api"], job["store"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][0]["id"], "reason": "emphasis", **e} for e in effects]
    out = pc(job, blueprint=b)
    assert out["error"]["code"] == "needs_decision", out
    row = plans.get(store, out["error"]["details"]["plan"])
    keys = {t["text"]: t["key"] for bb in row["plan"]["beats"] for t in bb["titles"] if t.get("key")}
    return api, store, store.project("job")["id"], row, keys


def test_nc_a_struck_type_motion_text_element_is_removed_and_the_cut_builds(job):  # noqa: F811
    api, store, pid, row, keys = held(job, [{"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Alpha line"}, {"kind": "text", "text": "Bravo line"}]}},
                                            {"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Charlie line"}]}}])
    got = plantools.decide(store, api.svc, pid, row["id"], True, {"texts": {keys["Alpha line"]: None, keys["Charlie line"]: None}}, "human:t")
    eff = got["final"]["effects"]
    assert [e["params"]["elements"] for e in eff] == [[{"kind": "text", "text": "Bravo line"}]], "struck elements removed; an effect left empty goes"
    assert not any(el.get("text") == "" for e in eff for el in e["params"]["elements"])
    assert pc(job, blueprint=got["final"])["ok"]


def test_nd_the_change_record_shows_the_words_before_and_after(job):  # noqa: F811
    api, store, pid, row, keys = held(job, [{"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Alpha line"}, {"kind": "text", "text": "Bravo line"}]}}])
    plantools.decide(store, api.svc, pid, row["id"], True, {"texts": {keys["Alpha line"]: None, keys["Bravo line"]: "Bravo, reworded"}}, "human:t")
    words = ok(api.call("get_plan", {"project": "job"}))["persons_changes"]
    assert 'removed "Alpha line"' in words and 'reworded "Bravo line" to "Bravo, reworded"' in words, words
    assert not any("params." in w for w in words), "never the raw key"


# ---------------------------------------------------------------- N-E. selectors are not words; drawn numbers are
def test_ne_selectors_are_settings_and_drawn_numbers_are_text():
    got = texts("typemotion", {"elements": [{"kind": "ui", "screen": "checkout", "device": "phone", "data": {"store": "Shop", "variant": "100 ml"}},
                                            {"kind": "text", "text": "3"}, {"kind": "badge", "text": "10:1"}, {"kind": "text", "text": "30s"}]})
    assert "checkout" not in got and "phone" not in got
    assert {"3", "10:1", "30s", "100 ml", "Shop"} <= set(got)
    assert "10:08" in texts("typemotion", {"elements": [{"kind": "ui", "screen": "notification"}]}), "the lock screen's clock is drawn"
    assert texts("sting", {"brand": "vyora", "tagline": "Botanica for today"}) == ["Botanica for today"]


# ---------------------------------------------------------------- N-F. the page says what approving a look test or a paid call allows
def test_nf_a_look_test_row_is_exact_only_and_the_page_says_so(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    out = job["api"].call("make_look_test", {"project": "job", "run_key": job["key"]})
    row = next(a for a in activity.snapshot(store, None)["pending"] if a["id"] == out["error"]["details"]["request"])
    assert row["exact_only"] is True and approvals.exact_only(approvals.get(store, row["id"]))
    js = (ROOT / "luigi" / "review" / "static" / "app.js").read_text(encoding="utf-8")
    assert "q.exact_only" in js and "never covered by the 12 hour routine choice" in js
