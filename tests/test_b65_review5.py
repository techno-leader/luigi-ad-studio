"""B6.5, the fifth independent review of f800cf7: capture, not mirror (docs/B6_5_PLAN.md section 17).

The type motion engine records every string it lays out (luigi/edit/typemotion/capture.py) and can be run with no
pixels (dryrun.py); the plan's screen text for a type motion effect is that capture. An agent's blueprint may only use
capabilities and element kinds whose words Luigi can read that way (screentext.AGENT_*). The guard below runs every
allowed element kind with a sentinel string and a sentinel number in each of its parameters and fails on a word that is
laid out but not reported; the two fakes at the end show it fails for a capability or element kind it does not know."""
import ast
import copy
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_b6_editor import job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import start  # noqa: E402

from luigi.edit import screentext as ST  # noqa: E402
from luigi.edit.typemotion import capture, dryrun  # noqa: E402
from luigi.edit.typemotion import glyphs as G  # noqa: E402
from luigi.edit.typemotion import scene as SC  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPS = ROOT / "luigi" / "edit" / "caps"
TEXT_CALL = re.compile(r"drawString|drawSimpleText|TextBlob|drawText|TextBlock\(|\.text\(|multiline_text|typekit|text_layer|run\(\"type\"|Motion\(\)|SC\.Scene|"
                       r"drawtext|putText|ImageFont|getPaths?\(|textToGlyphs|draw_glyph|getmask|uharfbuzz|freetype|\"kind\": \"text\"|"
                       r"from \.\.typemotion\b|from \.\.text(?:\.(?:render|runs|shaping|blocks|fonts))?\s+import\s[^\n]*\b(?:render|runs|shaping|blocks|fonts|layer)\b|"
                       r"from \.\.text\.(?:render|runs|shaping|blocks|fonts)\b")   # a module that draws text for it
SENT_S, SENT_N = "Zqxv", 7341
BASE = {  # one valid element of each kind; the guard sets each parameter in turn to a sentinel
    "text": {"kind": "text", "text": "Base words"},
    "matte": {"kind": "matte", "text": "GLOW"},
    "path": {"kind": "path", "text": "Round we go", "mode": "rotate", "shape": {"shape": "circle", "r": 0.3}, "badge": {"label": {"text": "SALE"}}},
    "badge": {"kind": "badge", "text": "FREE GIFT", "label": "Gift", "sub": "today", "style": "crawl"},
    "callout": {"kind": "callout", "label": "Hi", "sub": "there", "anchor": [0.5, 0.5]},
    "draw": {"kind": "draw", "label": "note", "shape": "circle", "box": [0.1, 0.1, 0.2, 0.2]},
    "counter": {"kind": "counter", "to": 98, "suffix": "%", "label": "felt it", "source": "Study"},
    "ring": {"kind": "ring", "value": 0.92, "label": "would buy again", "source": "Survey"},
    "bars": {"kind": "bars", "items": [{"label": "Week one", "value": 40}, {"label": "Week four", "value": 80}], "suffix": "%", "source": "Panel"},
    "ui": {"kind": "ui", "screen": "review", "data": {"reviews": [{"name": "Ann", "text": "Lovely"}]}},
}
UI_SCREENS = {"review": [k for k, _ in ST.UI_TEXT["review"]] + ["count_label", "rating", "count"],
              "checkout": [k for k, _ in ST.UI_TEXT["checkout"]] + ["gift", "gift_label", "discount_label", "price"],
              "notification": [k for k, _ in ST.UI_TEXT["notification"]]}


def reported(params) -> list[str]:
    return [r["text"] for r in plans.screen_texts({"beats": [{"id": "b1"}], "effects": [{"beat": "b1", "cap": "typemotion", "params": params}]})]


def _digits(s: str) -> str:
    return re.sub(r"[^0-9]", "", s)


def check_one(params) -> list[str]:
    """For one effect: every laid string is accounted for by the capture, and every sentinel laid out is reported."""
    plans._CAPTURED.clear()
    try:
        run = dryrun.run(params)
    except Exception:          # noqa: BLE001 - a value the engine refuses draws nothing; an agent's draft with it is refused
        return []
    bad = [f"laid but not captured: {t!r}" for _, t in run["uncaptured"]]
    rep = reported(params)
    for _, t in run["laid"]:
        if SENT_S.lower() in t.lower() and not any(SENT_S.lower() in r.lower() for r in rep):
            bad.append(f"sentinel drawn but not in the screen text: {t!r}")
        if str(SENT_N) in _digits(t) and len(_digits(t)) >= 4 and not any(str(SENT_N) in _digits(r) for r in rep):
            bad.append(f"sentinel number drawn but not in the screen text: {t!r}")
    return bad


def kind_failures(kind: str, cls) -> list[str]:
    """The guard for one element kind: it must be on the agent allow list, draw text only through glyphs.layout (which
    the capture sees), and report every sentinel it draws, whichever parameter carries it."""
    import inspect

    out = []
    if kind not in ST.AGENT_KINDS:
        out.append(f"{kind}: not on the agent allow list")
    if kind not in BASE:
        out.append(f"{kind}: on the agent allow list with no capture test (add a valid example to BASE)")
    if re.search(r"drawString|drawSimpleText|TextBlob|drawText|ImageFont|putText", inspect.getsource(sys.modules[cls.__module__])):
        out.append(f"{kind}: draws text outside glyphs.layout, where the capture cannot see it")
    base = BASE.get(kind, {"kind": kind})
    runs = [base] + [{**copy.deepcopy(base), key: v} for key in sorted(set(getattr(cls, "keys", set())) - {"kind"}) for v in (SENT_S + " words", SENT_N)]
    with capture.primitives() as calls:          # sixth review: no text primitive may be reached except through glyphs.py
        for el in runs:
            out += [f"{kind} {el}: {b}" for b in check_one({"elements": [el]})]
    out += [f"{kind}: text primitive {p} called outside glyphs.py, from {w}" for p, w in sorted(set(calls))]
    return out


@pytest.mark.parametrize("kind", sorted(ST.AGENT_KINDS))
def test_every_allowed_element_kind_reports_every_word_it_draws(kind):
    assert kind_failures(kind, SC.kinds()[kind]) == []


@pytest.mark.parametrize("screen", sorted(UI_SCREENS))
def test_every_phone_screen_field_is_reported_as_drawn(screen):
    bad = []
    for key in UI_SCREENS[screen]:
        for v in (SENT_S + " words", SENT_N):
            bad += [f"{screen}.{key}={v!r}: {b}" for b in check_one({"elements": [{"kind": "ui", "screen": screen, "data": {key: v}}]})]
    for v in (SENT_S + " words", SENT_N):
        item = {"review": "reviews", "notification": "items"}.get(screen)
        if item:
            for k in ("name", "where", "title", "text", "verified_label", "subtitle", "body", "when"):
                bad += [f"{screen}.{item}[].{k}: {b}" for b in check_one({"elements": [{"kind": "ui", "screen": screen, "data": {item: [{k: v}]}}]})]
    assert bad == []


def test_every_bar_item_field_is_reported_as_drawn():
    bad = []
    for item in ({"label": SENT_S + " words", "value": 40}, {"label": "Week", "value": SENT_N}, {"label": "Week", "value": 40, "suffix": SENT_S}):
        bad += [f"bars item {item}: {b}" for b in check_one({"elements": [{"kind": "bars", "items": [item, {"label": "B", "value": 10}]}]})]
    assert bad == []


def test_the_capture_and_the_screen_text_agree_on_numbers_and_joins():
    assert reported({"elements": [{"kind": "counter", "to": 98, "suffix": "% of users saw results"}]}) == ["98% of users saw results"]
    assert reported({"elements": [{"kind": "bars", "items": [{"label": "A", "value": 99.6}], "decimals": 1, "suffix": "%"}]}) == ["A", "99.6%"]
    assert reported({"elements": [{"kind": "text", "text": 98}]}) == ["98"], "a number given as text is drawn with str() and read"
    bad = {"effects": [{"cap": "typemotion", "params": {"elements": [{"kind": "ui", "screen": "review", "data": {"title": 98}}]}}]}
    assert "would not render" in plans.agent_effect_problems(bad)[0], "a phone title given as a number does not draw; an agent may not send it"
    assert "CURES ECZEMA" in [t.upper() for t in reported({"elements": [{"kind": "badge", "text": "Gift", "style": "crawl", "sep": "Cures eczema"}]})]


# ---------------------------------------------------------------- the capabilities an agent may use
def _functions_with_text(src: str) -> set[str]:
    tree = ast.parse(src)
    lines = src.splitlines()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            inner = {n.lineno for n in ast.walk(node) if isinstance(n, ast.FunctionDef) and n is not node for n in [n]}
            body = [ln for i, ln in enumerate(lines[node.lineno - 1:node.end_lineno], node.lineno) if not any(i >= j for j in inner)]
            if TEXT_CALL.search("\n".join(body)):
                out.add(node.name)
    return out


def cap_failures(name: str, src: str) -> list[str]:
    """The guard for one capability: on the agent allow list, and either captured, free of any text call, or drawing
    text only in its reviewed check-image functions."""
    if not ST.agent_allowed(name):
        return [f"{name}: not on the agent allow list"]
    if name in ST.AGENT_CAPTURED:
        return []
    if name in ST.AGENT_TEXT_FREE:
        return [f"{name}: listed as drawing no text, but it has a text call"] if TEXT_CALL.search(src) else []
    extra = _functions_with_text(src) - ST.AGENT_STRIP_ONLY[name]
    return [f"{name}: draws text in {sorted(extra)}, outside its check images"] if extra else []


def _cap_sources() -> dict[str, str]:
    out = {}
    for f in CAPS.glob("*.py"):
        src = f.read_text(encoding="utf-8")
        m = re.search(r'^\s+name = "(\w+)"', src, re.M)
        if m:
            out[m.group(1)] = src
    return out


def test_every_capability_an_agent_may_use_passes_the_guard():
    srcs = _cap_sources()
    allowed = ST.AGENT_CAPTURED | ST.AGENT_TEXT_FREE | set(ST.AGENT_STRIP_ONLY)
    assert allowed <= set(srcs), allowed - set(srcs)
    assert [f for n in sorted(allowed) for f in cap_failures(n, srcs[n])] == []


@pytest.mark.parametrize("cap,params", [
    ("compare", {"labels": ["Before", "Cured"]}), ("sting", {"tagline": "Cures"}), ("product", {"endcard": {"offer": "-70%"}}),
    ("type", {"elements": [{"kind": "offer", "percent": 70}]}), ("deliver", {"type": {"elements": [{"kind": "offer", "percent": 70}]}}),
    ("composite", {"layers": [{"text": "Cures"}]}), ("track", {"labels": ["Cures"]}), ("motion", {"spec": {"layers": []}}), ("nosuchcap", {})])
def test_an_agents_draft_is_refused_a_capability_whose_words_cannot_be_read(job, cap, params):  # noqa: F811
    api = job["api"]
    start(job)
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    b = copy.deepcopy(bp)
    b["effects"] = [{"beat": bp["beats"][0]["id"], "cap": cap, "params": params, "reason": "emphasis"}]
    out = pc(job, blueprint=b)
    assert out["error"]["code"] == "invalid_ops" and "may not use this capability" in out["error"]["message"], out


def test_an_agents_draft_is_refused_an_effect_that_would_not_draw():
    msgs = plans.agent_effect_problems({"effects": [{"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "x", "content": "Cures"}]}}]})
    assert msgs and "would not render" in msgs[0]


def test_a_counter_with_words_after_its_number_now_paints():
    run = dryrun.run({"elements": [{"kind": "counter", "to": 98, "suffix": "% of users saw results"}]})
    assert run["errors"] == [] and ("98% of users saw results" in [t for _, t in run["said"]])


# ---------------------------------------------------------------- the guard fails for what it does not know
class FakeEl(SC.Element):
    """A new element kind that draws its `blurb` through the glyph layout but records nothing."""
    kind = "fake"
    keys = {"blurb", "at"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        self.lay = G.layout(str(s.get("blurb", "")), G.Face(ctx.lib, "Open Sans", 600), 40.0)

    def draw(self, canvas, t):
        pass


def test_the_guard_fails_on_a_new_element_kind(monkeypatch):
    table = {**SC.kinds(), "fake": FakeEl}
    monkeypatch.setattr(SC, "kinds", lambda: table)
    BASE["fake"] = {"kind": "fake", "blurb": "Hello there"}
    try:
        bad = kind_failures("fake", FakeEl)
    finally:
        BASE.pop("fake")
    assert any("not on the agent allow list" in b for b in bad)
    assert any("laid but not captured" in b for b in bad)
    assert plans.agent_effect_problems({"effects": [{"cap": "typemotion", "params": {"elements": [{"kind": "fake", "blurb": "Cures"}]}}]})


def test_the_guard_fails_on_a_new_capability(monkeypatch):
    src = 'class Fake:\n    name = "fakecap"\n\n    def execute(self):\n        d = ImageDraw.Draw(im)\n        d.text((0, 0), self.p["blurb"])\n'
    assert cap_failures("fakecap", src) == ["fakecap: not on the agent allow list"]
    monkeypatch.setattr(ST, "AGENT_TEXT_FREE", ST.AGENT_TEXT_FREE | {"fakecap"})
    assert cap_failures("fakecap", src) == ["fakecap: listed as drawing no text, but it has a text call"]
    monkeypatch.setattr(ST, "AGENT_STRIP_ONLY", {**ST.AGENT_STRIP_ONLY, "fakecap2": {"strip"}})
    assert cap_failures("fakecap2", src.replace("fakecap", "fakecap2")) == ["fakecap2: draws text in ['execute'], outside its check images"]


def test_an_origin_claim_never_reaches_the_renderer():
    assert ST.render_params({"origin": "brief", "elements": [{"kind": "text", "text": "x", "origin": "brief"}]}) == {"elements": [{"kind": "text", "text": "x"}]}
    with capture.recording() as rec:
        capture.said("a")
    assert rec.said == [(None, "a")]
