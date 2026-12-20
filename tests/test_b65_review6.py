"""B6.5, the sixth independent review of 5fa5a17 (docs/B6_5_PLAN.md section 18). One test per finding, each failing on
5fa5a17: the ops path of propose_change meets the agent allow list and capture and its diff shows the drawn words; a
drawn string of symbols alone is screen text and stars, awards, ticks and registered marks are claims; the agent's
element kinds are an explicit list and the guard hooks the text primitives; the dry run validates first."""
import ast
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_b65_review5 as G  # noqa: E402
from test_b6_editor import draft, job, make_job, next_run, ok, pc  # noqa: E402, F401
from test_b6_review1 import granted  # noqa: E402

from luigi.edit import screentext as ST  # noqa: E402
from luigi.edit.contract import CapabilityError  # noqa: E402
from luigi.edit.typemotion import capture, dryrun  # noqa: E402
from luigi.edit.typemotion import scene as SC  # noqa: E402
from luigi.editor import plan as plans  # noqa: E402
from luigi.project import diff  # noqa: E402
from luigi.project.service import Service  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- 1. the ops path: allow list, capture, the words in the diff
def _feedback(job, ops_for):  # noqa: F811
    """An accepted cut, a note on its first shot, and an answer to it with these ops (ops_for(first shot id))."""
    store = job["store"]
    _, _, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    doc = Service(store).open("job").doc
    v1 = sorted((k for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda k: doc["items"][k]["tl"]["in"])
    note = review.add_note({"kind": "shot", "item": v1[0]}, "make this punchier")
    return granted(store, lambda: pc(job, notes=[note["id"]], ops=ops_for(v1[0]))), v1[0]


@pytest.mark.parametrize("cap,params", [("type", {"elements": [{"kind": "offer", "percent": 70}]}), ("sting", {"tagline": "CURES ECZEMA"}),
                                        ("typemotion", {"elements": [{"kind": "text", "text": "x", "content": "CURES"}]})])
def test_1_an_answer_to_notes_may_not_add_an_effect_whose_words_cannot_be_read(job, cap, params):  # noqa: F811
    out, _ = _feedback(job, lambda shot: [{"op": "effect.add", "item": shot, "cap": cap, "params": params}])
    assert out["error"]["code"] == "invalid_ops", out
    assert "cannot read before the cut" in out["error"]["message"]


def test_1_an_answer_to_notes_shows_the_words_its_effect_draws(job):  # noqa: F811
    out, shot = _feedback(job, lambda shot: [{"op": "effect.add", "item": shot, "cap": "typemotion",
                                              "params": {"elements": [{"kind": "badge", "text": "CURES ECZEMA", "style": "seal"}]}}])
    assert out["ok"], out
    assert any('draws: "CURES ECZEMA"' in d for d in out["data"]["diff"]), out["data"]["diff"]


def test_1_a_changed_effect_shows_its_words_before_and_after():
    item = {"id": "itm_1", "label": "a", "track": "V1", "asset": "a", "src": {"in": 0, "out": 1}, "tl": {"in": 0, "out": 1}}
    eff = {"id": "eff_1", "cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "Fresh skin"}]}, "on": True}
    old = {**item, "effects": [eff]}
    new = {**item, "effects": [{**eff, "params": {"elements": [{"kind": "text", "text": "Cures eczema"}]}}]}
    lines = diff._effect_words("Shot 'a' (itm_1)", old["effects"], new["effects"])
    assert len(lines) == 1 and lines[0].startswith("Shot 'a' (itm_1) effect typemotion (eff_1) words: \"Fresh skin\" -> \"Cures eczema\"")
    probs = plans.ops_effect_problems({"items": {"itm_1": old}, "motion": {}}, {"items": {"itm_1": {**new, "effects": [{**eff, "cap": "type", "params": {}}]}}, "motion": {}})
    assert probs and "effect eff_1 ('type') on itm_1" in probs[0]


def test_1_a_motion_object_is_checked_too():
    probs = plans.ops_effect_problems({"items": {}, "motion": {}}, {"items": {}, "motion": {"mot_1": {"cap": "sting", "params": {"tagline": "CURES"}}}})
    assert probs and probs[0].startswith("motion mot_1 ('sting')")


# ---------------------------------------------------------------- 2. symbols are screen text; marks that claim are claims
def test_2_a_string_of_symbols_alone_is_screen_text():
    els = [{"kind": "text", "text": t} for t in ("★★★★★", "✅", "Mirasadi®", "♥ ♥")] + [{"kind": "badge", "text": "🏆", "style": "seal"}]
    got = G.reported({"elements": els})
    assert {"★★★★★", "✅", "Mirasadi®", "♥ ♥", "🏆"} <= set(got), got


@pytest.mark.parametrize("text,claim", [("★★★★★", True), ("🏆", True), ("✅", True), ("Mirasadi®", True), ("Glow™", True), ("♥ ♥", False)])
def test_2_stars_awards_ticks_and_registered_marks_are_claims(text, claim):
    bp = {"beats": [], "effects": [], "screen_text": [{"where": "effect", "beat": "b1", "text": text, "origin": "generated"}], "titles": []}
    rows = [r for r in plans.claims_table(bp, {}, {}) if r["text"] == text]
    assert rows and (rows[0]["status"] == "WATCH") is claim, rows


# ---------------------------------------------------------------- 3. an explicit list of kinds; the guard hooks the primitives
def test_3_the_agent_kinds_are_written_out_not_derived():
    tree = ast.parse((ROOT / "luigi" / "edit" / "screentext.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "AGENT_KINDS" for t in n.targets))
    lit = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
    assert isinstance(lit, ast.Set) and all(isinstance(e, ast.Constant) for e in lit.elts), "a literal list of names, not TM_KINDS"
    assert ST.AGENT_KINDS <= set(G.BASE), "every allowed kind has a capture test"


def test_3_a_listed_kind_with_no_capture_test_fails_the_guard(monkeypatch):
    monkeypatch.setattr(ST, "AGENT_KINDS", ST.AGENT_KINDS | {"nobase"})
    assert any("no capture test" in b for b in G.kind_failures("nobase", type("X", (), {"keys": set()})))


class Sneaky(SC.Element):
    """A new kind that paints its words from a font's glyph outlines, never through glyphs.layout."""
    kind = "sneaky"
    keys = {"blurb", "at"}

    def __init__(self, s, ctx):
        import skia

        super().__init__(s, ctx)
        self.font = skia.Font(skia.Typeface.MakeDefault(), 40)
        self.blurb = str(s.get("blurb", ""))

    def draw(self, canvas, t):
        import skia

        for i, g in enumerate(self.font.textToGlyphs(self.blurb)):
            pth = self.font.getPath(g)
            if pth is not None:
                pth.offset(10 + 30 * i, 100)
                canvas.drawPath(pth, skia.Paint())

    def rest_bounds(self):
        return (0, 0, 10, 10)


def test_3_the_guard_fails_on_a_kind_that_paints_glyph_outlines_itself(monkeypatch):
    table = {**SC.kinds(), "sneaky": Sneaky}
    monkeypatch.setattr(SC, "kinds", lambda: table)
    monkeypatch.setattr(ST, "AGENT_KINDS", ST.AGENT_KINDS | {"sneaky"})        # even when a developer lists it
    monkeypatch.setitem(G.BASE, "sneaky", {"kind": "sneaky", "blurb": "Hello"})
    bad = G.kind_failures("sneaky", Sneaky)
    assert any("skia.Font.getPath called outside glyphs.py" in b for b in bad), bad
    assert any("skia.Font.textToGlyphs" in b for b in bad)


def test_3_the_primitive_hooks_see_pil_and_ffmpeg_text():
    import subprocess

    from PIL import Image, ImageDraw

    with capture.primitives() as calls:
        ImageDraw.Draw(Image.new("RGB", (40, 20))).multiline_text((0, 0), "CURES\nECZEMA")
        subprocess.run(["true", "-vf", "drawtext=text=CURES"], check=False)
        subprocess.run(["true"], check=False)
    names = [c for c, _ in calls]
    assert "PIL.ImageDraw.ImageDraw.multiline_text" in names and "subprocess.run" in names and names.count("subprocess.run") == 1


@pytest.mark.parametrize("src", [
    'class Fake:\n    name = "fakecap"\n\n    def execute(self):\n        d = ImageDraw.Draw(im)\n        d.multiline_text((0, 0), self.p["blurb"])\n',
    'class Fake:\n    name = "fakecap"\n\n    def execute(self):\n        from ..text import render\n        return render.layer(self.p["blurb"])\n',
    'class Fake:\n    name = "fakecap"\n\n    def execute(self):\n        pth = font.getPath(gid)\n'])
def test_3_the_capability_guard_fails_on_other_text_routes(monkeypatch, src):
    monkeypatch.setattr(ST, "AGENT_TEXT_FREE", ST.AGENT_TEXT_FREE | {"fakecap"})
    assert G.cap_failures("fakecap", src) == ["fakecap: listed as drawing no text, but it has a text call"]


# ---------------------------------------------------------------- 4. the dry run validates first
def test_4_the_dry_run_refuses_unknown_parameters_as_the_render_does():
    with pytest.raises(CapabilityError, match="unknown parameter"):
        dryrun.run({"elements": [{"kind": "text", "text": "x"}], "bogus": 1})
    probs = plans.agent_effect_problems({"effects": [{"cap": "typemotion", "params": {"elements": [{"kind": "text", "text": "x"}], "bogus": 1}}]})
    assert probs and "unknown parameter" in probs[0]


def test_4_an_odd_kind_is_refused_not_raised():
    probs = plans.agent_effect_problems({"effects": [{"cap": "typemotion", "params": {"elements": [{"kind": ["text"], "text": "x"}]}}]})
    assert probs and "may not use element kind" in probs[0]
    assert copy.deepcopy(probs) == probs
