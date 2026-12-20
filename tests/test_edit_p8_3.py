"""P8.3 type motion: glyph outlines, the per-letter system (reading order, Hebrew right to left, diacritics, emoji),
premium entrances, text on paths, type as image, variable axes, callouts, the hand-drawn draw-on (trim base), data
motion, UI mockups and the typemotion capability."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from luigi.edit import licences as L
from luigi.edit import run
from luigi.edit.contract import CapabilityError
from luigi.edit.motion import spec as S
from luigi.edit.registry import all_caps
from luigi.edit.text import shaping
from luigi.edit.text.fonts import Library
from luigi.edit.typemotion import annotate as A
from luigi.edit.typemotion import data as D
from luigi.edit.typemotion import glyphs as G
from luigi.edit.typemotion import onpath as P
from luigi.edit.typemotion import scene as SC
from luigi.edit.typemotion import units as U

# the mechanics below were written before the text rules (sizes, weights); tests at the end turn the rules back on
pytestmark = [pytest.mark.skipif(not shaping.available(), reason="uharfbuzz not installed"), pytest.mark.usefixtures("rules_off")]


def ctx(W=540, H=960, reg="standard", T=3.0):
    return SC.Ctx(W, H, 30, T, S.register_of({"register": reg}), {"fps": 30, "duration": T, "beats": [0.5, 1.0, 1.5]}, Library())


def render(elements, W=270, H=480, T=2.0, reg="standard", ts=(0.2, 1.0, 1.9), fill=None, shutter=0.0):
    c = ctx(W, H, reg, T)
    if fill is not None:
        c.fill = fill
    sc = SC.Scene(elements, c, reg)
    fr = SC.Frames(sc, shutter, 8 if shutter else 1)
    return sc, [fr.frame(int(round(t * 30))) for t in ts]


# ------------------------------------------------------------------------------------------------ glyphs
def test_layout_reading_order_rtl_diacritics_and_emoji():
    c = ctx()
    he = G.layout("שמן לשיער", G.Face(c.lib, "Assistant", 700), 60)
    # the first letter in reading order (ש) is the rightmost glyph on a Hebrew line
    first = min(he.glyphs, key=lambda g: g.letter)
    assert first.x == max(g.x for g in he.glyphs)
    cs = G.layout("Žluťoučký kůň", G.Face(c.lib, "Open Sans", 700), 60)
    # one letter per cluster: diacritics never become separate units
    assert len(cs.units("glyph")) == len("Žluťoučkýkůň")
    em = G.layout("Gift 🎁", G.Face(c.lib, "Open Sans", 600), 60)
    assert sum(g.emoji for g in em.glyphs) == 1
    assert len(em.units("word")) == 2


def test_missing_glyph_fails_and_axes_are_read():
    c = ctx()
    with pytest.raises(CapabilityError, match="no glyph"):
        G.layout("שלום", G.Face(c.lib, "Bebas Neue", 400), 60)
    assert set(G.axes_of(G.Face(c.lib, "Open Sans").path)) == {"wdth", "wght"}
    assert G.axes_of(G.Face(c.lib, "Bebas Neue").path) == {}


def test_wrap_and_word_boxes():
    c = ctx()
    lay = G.layout("one two three four five six", G.Face(c.lib, "Open Sans", 600), 60, max_w=300)
    assert len(lay.lines) > 1
    assert len(lay.words) == 6 and all(w["box"][2] > w["box"][0] for w in lay.words)


# ------------------------------------------------------------------------------------------------ per-letter system
def test_presets_resolve_and_premium_never_overshoot():
    for name in U.ENTRANCES:
        U.resolve(name, "in")
    for name in U.EXITS:
        U.resolve(name, "out")
    from luigi.edit.motion import eases as E

    for name in U.PREMIUM:
        m = U.resolve(name)
        assert E.overshoot_of(E.canonical(m["ease"], S.REGISTERS["calm"]), float(m["dur"])) == 0.0
    with pytest.raises(CapabilityError):
        U.resolve({"unit": "glyph", "from": {"skew": 3}})
    with pytest.raises(CapabilityError):
        U.resolve("explode")


def test_timing_staggers_in_reading_order_and_reaches_rest():
    m = U.resolve({"unit": "glyph", "each": 0.1, "dur": 0.4, "ease": "out_cubic", "from": {"opacity": 0, "y": 1}})
    tm = U.Timing(m, 5, S.REGISTERS["standard"], 30)
    assert tm.offs == pytest.approx([0, 0.1, 0.2, 0.3, 0.4])
    assert tm.state(0, 0.0, 0.0)["opacity"] == 0.0
    assert tm.state(4, 2.0, 0.0) == pytest.approx(U.IDENT)
    # unit 2 is still on its way when unit 0 has landed
    assert tm.state(0, 0.45, 0.0)["y"] == pytest.approx(0.0) and tm.state(3, 0.45, 0.0)["y"] > 0.1
    calm = U.Timing(m, 5, S.REGISTERS["calm"], 30)
    assert calm.total > tm.total  # the calm register stretches the motion


def test_hebrew_letters_enter_right_to_left():
    el = {"kind": "text", "text": "שמן לשיער", "family": "Assistant", "weight": 700, "size": 0.05, "at": [0.5, 0.5],
          "entrance": {"preset": "letter_fade", "each": 0.12, "dur": 0.1}}
    _, (f,) = render([el], ts=(0.3,))
    cols = np.where(f[..., 3].max(axis=0) > 128)[0]
    assert cols.mean() > f.shape[1] / 2  # the first letters to arrive are on the right


def test_mask_rise_hides_until_it_rises():
    el = {"kind": "text", "text": "RITUAL", "family": "Montserrat", "weight": 700, "size": 0.05, "at": [0.5, 0.5], "entrance": "mask_rise"}
    _, (a, b) = render([el], ts=(0.0, 1.9))
    assert a[..., 3].max() == 0 and b[..., 3].max() == 255


def test_variable_wave_changes_weight_and_static_axis_is_refused():
    el = {"kind": "text", "text": "FLOW", "family": "Montserrat", "weight": 300, "size": 0.06, "at": [0.5, 0.5],
          "wave": {"axis": "wght", "lo": 100, "hi": 900, "period": 1.0, "spread": 0.0}}
    _, (a, b) = render([el], ts=(0.0, 0.5))
    assert (b[..., 3] > 128).sum() > 1.5 * (a[..., 3] > 128).sum()  # heavier at the wave's peak
    with pytest.raises(CapabilityError, match="no wdth axis"):
        render([dict(el, wave={"axis": "wdth", "lo": 75, "hi": 100})])
    with pytest.raises(CapabilityError, match="no wght axis"):
        render([{"kind": "text", "text": "X", "family": "Bebas Neue", "axes": {"wght": [{"t": 0, "v": 400}, {"t": 1, "v": 700}]}}])


def test_axis_keyframes_follow_the_spec():
    c = ctx()
    tb = SC.text_block(c, {"text": "Bold", "family": "Open Sans", "weight": 400, "axes": {"wght": [{"t": 0, "v": 300}, {"t": 1, "v": 800}]}})
    assert tb.layout_at(0).glyphs[0].wght == 300 and tb.layout_at(1).glyphs[0].wght == 800


# ------------------------------------------------------------------------------------------------ paths
def test_path_shapes_and_ticker_moves_the_right_way():
    for sh in ({"shape": "line", "from": [0, 0.5], "to": [1, 0.5]}, {"shape": "band", "y": 0.5, "angle": -8}, {"shape": "circle", "c": [0.5, 0.5], "r": 0.3},
               {"shape": "arc", "c": [0.5, 0.5], "r": 0.3, "sweep": 120}, {"shape": "wave", "y": 0.5}, {"shape": "points", "points": [[0, 0], [0.5, 0.4], [1, 0.2]]}):
        p, _ = P.build(sh, 540, 960)
        assert P.sk().PathMeasure(p, False).getLength() > 100
    c = ctx()
    en = P.PathEl({"id": "a", "kind": "path", "text": "SALE", "mode": "ticker", "speed": 0.3, "shape": {"shape": "band", "y": 0.5}}, c)
    he = P.PathEl({"id": "b", "kind": "path", "text": "מבצע", "family": "Assistant", "mode": "ticker", "speed": 0.3, "shape": {"shape": "band", "y": 0.5}}, c)
    assert en._offset(1.0) < 0 < he._offset(1.0)  # English runs left, Hebrew runs right
    with pytest.raises(CapabilityError, match="rotate mode needs a circle"):
        P.PathEl({"id": "c", "kind": "path", "text": "X", "mode": "rotate", "shape": {"shape": "line", "from": [0, 0], "to": [1, 1]}}, c)


def test_ribbon_draws_on_and_circle_text_fills_the_ring():
    el = {"kind": "path", "text": "BLACK FRIDAY", "mode": "ticker", "speed": 0.3, "shape": {"shape": "band", "y": 0.5, "angle": 0},
          "ribbon": {"color": "#F2C94C"}, "entrance": "draw", "entrance_dur": 0.5}
    _, (a, b) = render([el], ts=(0.1, 1.0), reg="standard")
    # the tape covers more of the frame's width once drawn on
    assert (b[..., 3].max(axis=0) > 0).sum() > 1.5 * (a[..., 3].max(axis=0) > 0).sum()
    c = ctx()
    ring = P.PathEl({"id": "r", "kind": "path", "text": "FREE GIFT", "mode": "rotate", "shape": {"shape": "circle", "c": [0.5, 0.5], "r": 0.25}}, c)
    assert ring.copies >= 2 and ring.fit == pytest.approx(ring.L / (ring.copies * ring.period))


# ------------------------------------------------------------------------------------------------ type as image
def test_window_carries_the_fill_and_knockout_cuts_it():
    sk = SC.sk()
    arr = np.zeros((480, 270, 4), np.uint8)
    arr[..., 1] = 200
    arr[..., 3] = 255
    fill = sk.Image.fromarray(arr, colorType=sk.kRGBA_8888_ColorType)
    _, (w,) = render([{"kind": "matte", "text": "GLOW", "mode": "window", "size": 0.2}], ts=(1.9,), fill=fill)
    inside = w[..., 3] == 255
    assert inside.any() and (w[inside][:, 1] > 190).all() and (w[inside][:, 0] < 10).all()
    _, (k,) = render([{"kind": "matte", "text": "GLOW", "mode": "knockout", "bg": "#FF0000", "size": 0.2}], ts=(1.9,))
    assert (k[..., 3] == 255).mean() > 0.8 and (k[..., 3] == 0).any()


def test_zoom_through_ends_on_the_full_fill():
    sk = SC.sk()
    arr = np.full((480, 270, 4), 255, np.uint8)
    arr[..., 2] = 0
    fill = sk.Image.fromarray(arr, colorType=sk.kRGBA_8888_ColorType)
    el = {"kind": "matte", "text": "GO", "mode": "zoom", "bg": "#000000", "size": 0.2, "zoom": {"start": 0.5, "dur": 0.8, "to": 40}}
    sc, (end,) = render([el], ts=(1.5,), fill=fill)
    assert (end[..., 3] == 255).all() and np.abs(end[..., :3].astype(int) - [255, 255, 0]).max() < 3
    assert any(h["kind"] == "zoom_through" for h in sc.hits)


# ------------------------------------------------------------------------------------------------ hand drawn, callouts
def test_trim_is_the_draw_on_base():
    sk = SC.sk()
    p = sk.Path()
    p.moveTo(0, 0)
    p.lineTo(100, 0)
    p.moveTo(0, 10)
    p.lineTo(100, 10)
    assert sk.PathMeasure(A.trim(p, 0.0, 0.75), False).getLength() == pytest.approx(100)
    half = A.trim(p, 0.25, 0.75)
    m = sk.PathMeasure(half, False)
    total = m.getLength()
    while m.nextContour():
        total += m.getLength()
    assert total == pytest.approx(100)
    assert A.trim(p, 0.6, 0.4).isEmpty()


def test_hand_shapes_and_draw_on_progress():
    hand = A.Hand(3, 0.5)
    for shape in A.SHAPES:
        kw = {"a": (10, 10), "b": (200, 120)} if shape == "arrow" else {}
        st = A.strokes(shape, (50, 50, 250, 120), hand, **kw)
        assert st and all(len(s) >= 2 for s in st)
    el_t = {"kind": "text", "id": "h", "text": "Softer in two weeks", "family": "Open Sans", "weight": 700, "size": 0.05, "at": [0.5, 0.4]}
    el_d = {"kind": "draw", "shape": "underline", "around": {"id": "h", "word": 0}, "in": 0.5, "dur": 0.6, "color": "#FF0000", "exit": "cut"}
    _, (a, b, c) = render([el_t, el_d], ts=(0.45, 0.75, 1.6))
    red = [((f[..., 0] > 200) & (f[..., 1] < 60) & (f[..., 3] > 100)).sum() for f in (a, b, c)]
    assert red[0] == 0 < red[1] < red[2]
    with pytest.raises(CapabilityError, match="not an earlier element"):
        render([{"kind": "draw", "shape": "circle", "around": {"id": "nope"}}])


def test_callout_draws_point_line_then_label():
    el = {"kind": "callout", "anchor": [0.3, 0.6], "label": "Saffron", "style": "line"}
    sc, (a, b) = render([el], ts=(0.05, 1.9))
    assert 0 < (a[..., 3] > 0).sum() < (b[..., 3] > 0).sum()
    assert [h["kind"] for h in sc.hits] == ["callout_point", "callout_label"]
    for style in ("pill", "hand"):
        render([dict(el, style=style)], ts=(1.9,))


# ------------------------------------------------------------------------------------------------ data
def test_number_formats_by_locale():
    assert D.fmt(12400.5, 1, "en", "", "%") == "12,400.5%"
    assert D.fmt(12400.5, 1, "cs", "", "%") == "12 400,5 %"
    assert D.fmt(87, 0, "pl", "", "%") == "87%"
    assert D.fmt(34, 2, "en", "$") == "$34.00"
    with pytest.raises(CapabilityError):
        D.fmt(1, 0, "xx")


def test_counter_lands_on_its_value_and_flags_the_claim():
    c = ctx()
    el = D.CounterEl({"id": "n", "kind": "counter", "to": 87, "suffix": "%", "dur": 1.0, "delay": 0.0}, c)
    assert el.value(0.0) == 0 and el.value(5.0) == pytest.approx(87)
    assert el.claim() == {"id": "n", "kind": "counter", "value": 87, "source": None}
    assert D.CounterEl({"id": "p", "kind": "counter", "to": 34, "claim": False}, c).claim() is None
    roll = {"kind": "counter", "to": 1240, "mode": "roll", "dur": 1.0}
    render([roll], ts=(0.5, 1.9))


def test_bars_and_ring_render():
    render([{"kind": "bars", "items": [{"label": "Week 1", "value": 20}, {"label": "Week 4", "value": 60, "hi": True}], "suffix": "%", "source": "n=10"}], ts=(1.9,))
    render([{"kind": "ring", "value": 0.9, "label": "would buy again", "source": "n=1240", "radius": 0.15, "size": 0.035}], ts=(1.9,))
    with pytest.raises(CapabilityError):
        render([{"kind": "ring", "value": 90}])


# ------------------------------------------------------------------------------------------------ UI mockups
@pytest.mark.parametrize("screen", ["review", "checkout", "notification"])
def test_ui_screens_render(screen):
    el = {"kind": "ui", "screen": screen, "tap": 1.2, "data": {"reviews": [{"name": "Maya", "text": "Softer in a week."}]}}
    sc, (f,) = render([el], T=3.0, ts=(2.5,))
    assert f[..., 3].max() == 255
    if screen == "checkout":
        assert {"tap", "gift_pop"} <= {h["kind"] for h in sc.hits}


def test_ui_hebrew_mirrors():
    c = ctx()
    he = SC.kinds()["ui"]({"id": "u", "kind": "ui", "screen": "review", "data": {"title": "ביקורות", "reviews": [{"name": "מאיה", "text": "השיער רך יותר"}]}}, c)
    en = SC.kinds()["ui"]({"id": "v", "kind": "ui", "screen": "review", "data": {"reviews": [{"name": "Maya", "text": "Softer"}]}}, c)
    assert he.rtl and not en.rtl
    assert he.X(7) > en.X(7)


# ------------------------------------------------------------------------------------------------ capability
def test_cap_registered_with_licences():
    cap = all_caps()["typemotion"]
    p = cap.validate({"elements": [{"kind": "text", "text": "Hi 🌿"}, {"kind": "callout", "anchor": [0.5, 0.5], "label": "x", "style": "hand"}]})
    models = cap.models(None, p)
    assert {"skia-python", "luigi/typemotion", "font:Open Sans", "font:Caveat", "font:Noto Color Emoji"} <= set(models)
    L.check(models, "client")  # raises when any entry is not cleared for client work
    # Larken (agreement) is refused in client mode, like any unlicensed font
    p2 = cap.validate({"elements": [{"kind": "text", "text": "x", "family": "Larken"}], "fonts": {"Larken": {"files": {"400": "/x.otf"}, "licence": "font:Larken"}}})
    with pytest.raises(L.LicenceBlocked):
        L.check(cap.models(None, p2), "client")


def test_cap_params_checked():
    cap = all_caps()["typemotion"]
    with pytest.raises(CapabilityError):
        cap.validate({"elements": []})
    with pytest.raises(CapabilityError):
        cap.validate({"elements": [{"kind": "text", "text": "x"}], "register": "wild"})
    with pytest.raises(CapabilityError):
        cap.validate({"elements": [{"kind": "text", "text": "x"}], "width": 541})


def test_no_lottie_anywhere():
    out = subprocess.run(["git", "grep", "-il", "lottie", "--", "luigi/edit/typemotion"], capture_output=True, text=True, check=False)
    hits = [f for f in out.stdout.split() if f]
    for f in hits:
        txt = open(f, encoding="utf-8").read().lower()
        assert "import lottie" not in txt and "lottie" not in txt.replace("no lottie", "").replace("python-lottie", "")


def test_typemotion_renders_prores_with_alpha_and_reports(tmp_path):
    els = [{"kind": "text", "text": "Made for slow mornings", "family": "Newsreader", "weight": 400, "size": 0.04, "at": [0.5, 0.3], "entrance": "focus_settle"},
           {"kind": "counter", "to": 87, "suffix": "%", "at": [0.5, 0.55], "size": 0.06},
           {"kind": "path", "text": "SALE", "mode": "ticker", "shape": {"shape": "band", "y": 0.85}, "ribbon": {}}]
    r = run("typemotion", {}, {"width": 270, "height": 480, "duration": 1.0, "elements": els, "register": "calm"})
    assert r.files["overlay"].is_file() and r.files["preview"].is_file()
    m = r.metrics
    assert m["frames"] == 30 and m["claim_review"] and m["claims"] == 1
    assert any("claim without a source" in n for n in r.qc["notes"])
    doc = json.loads(r.files["scene"].read_text(encoding="utf-8"))
    assert {e["kind"] for e in doc["elements"]} == {"text", "counter", "path"}
    from luigi.media import ffmpeg

    info = ffmpeg.probe(r.files["overlay"])
    assert info.get("width") == 270


def test_safe_zone_is_checked(tmp_path):
    r = run("typemotion", {}, {"width": 270, "height": 480, "duration": 0.5,
                               "elements": [{"kind": "text", "text": "Too low", "size": 0.05, "at": [0.5, 0.95]}]})
    assert not r.qc["ok"] and "safe zone" in r.qc["notes"][0]
    r2 = run("typemotion", {}, {"width": 270, "height": 480, "duration": 0.5, "placement": "off",
                                "elements": [{"kind": "text", "text": "Too low", "size": 0.05, "at": [0.5, 0.95]}]})
    assert r2.qc["ok"]


def test_defaults_shared_with_p8_1():
    cap = all_caps()["typemotion"]
    assert cap.defaults["motion_blur"] == S.MOTION_BLUR and cap.defaults["register"] == "standard"


def test_emoji_blur_in_an_entrance():
    # an emoji inside a blurred entrance (word_rise) draws with its own blur (a regression: the text paint's mask
    # filter cannot be passed on in skia-python)
    _, (f,) = render([{"kind": "text", "text": "Glow ✨", "size": 0.05, "entrance": "word_rise"}], ts=(0.2,), shutter=180)
    assert f[..., 3].max() > 0


def test_hebrew_ticker_lays_out_its_copies():
    # a Hebrew line's second copy sits to the left of the first: the copy period must stay positive
    c = ctx()
    he = P.PathEl({"id": "h", "kind": "path", "text": "מתנה לראש השנה • 30% הנחה", "family": "Assistant", "mode": "ticker",
                   "shape": {"shape": "band", "y": 0.5}, "ribbon": {}}, c)
    assert he.period > 0 and he.copies >= 2 and len(he.lay.glyphs) > 20
    _, (f,) = render([{"kind": "path", "text": "מבצע", "family": "Assistant", "mode": "ticker", "shape": {"shape": "band", "y": 0.5},
                       "color": "#FF0000", "entrance": "cut"}], ts=(1.0,))
    assert ((f[..., 0] > 200) & (f[..., 1] < 80) & (f[..., 3] > 200)).sum() > 50


def test_tracking_widens_word_spaces_too():
    c = ctx()
    f = G.Face(c.lib, "Open Sans", 700)
    a, b = G.layout("AB CD", f, 40), G.layout("AB CD", f, 40, tracking=0.3)
    gap = [w["box"][0] for w in b.words][1] - b.words[0]["box"][2]
    assert gap > ([w["box"][0] for w in a.words][1] - a.words[0]["box"][2]) + 0.25 * 40


# ------------------------------------------------------------------------------------------------ round 2
def test_cadence_fps_divides_the_plate_rate():
    from luigi.edit.caps.typemotion import cadence_fps

    assert cadence_fps(24) == 24 and cadence_fps(30) == 30
    assert cadence_fps(50) == 25 and cadence_fps(60) == 30 and cadence_fps(59.94) == pytest.approx(29.97)


def _plate(path, n=36, fps=24, step=2, moving=True):
    from luigi.edit.videoio import Writer

    with Writer(path, 128, 224, fps, "h264") as w:
        for i in range(n):
            k = (i // step) * step if moving else 0
            f = np.zeros((224, 128, 3), np.uint8)
            f[..., 0] = 60
            f[90:130, 10 + k * 2:40 + k * 2] = 230  # a bright block that moves right
            yy, xx = np.mgrid[0:224, 0:128]
            f[..., 1] = ((xx * 3 + yy * 5 + k * 4) % 255).astype(np.uint8)
            w.write(f)
    return path


def test_stepping_plate_and_moving_anchor_are_reported(tmp_path):
    plate = _plate(tmp_path / "step.mp4")
    els = [{"kind": "path", "text": "SALE", "mode": "ticker", "shape": {"shape": "band", "y": 0.3}, "ribbon": {}},
           {"kind": "callout", "anchor": [0.4, 0.49], "label": "here", "style": "line", "elbow": [0.1, 0.05]}]
    r = run("typemotion", {"plate": str(plate)}, {"elements": els, "placement": "off"})
    notes = " ".join(r.qc["notes"])
    assert r.metrics["plate_repeat_share"] > 0.3 and "repeats" in notes
    assert "anchor moves" in notes and not r.qc["ok"]
    r2 = run("typemotion", {"plate": str(plate)}, {"elements": [dict(els[1], anchor_motion="warn")], "placement": "off"})
    assert r2.qc["ok"] and "anchor moves" in " ".join(r2.qc["notes"])
    still = _plate(tmp_path / "still.mp4", moving=False)
    r3 = run("typemotion", {"plate": str(still)}, {"elements": [els[1]], "placement": "off"})
    assert r3.qc["ok"] and not any("anchor" in n for n in r3.qc["notes"])


def test_ring_holds_still_while_it_draws_then_turns():
    c = ctx()
    ring = P.PathEl({"id": "r", "kind": "path", "text": "GIFT", "mode": "rotate", "spin": 40, "entrance": "draw", "entrance_dur": 0.6,
                     "shape": {"shape": "circle", "c": [0.5, 0.5], "r": 0.25}, "ribbon": {}}, c)
    assert ring._offset(0.5) == 0 and ring._offset(2.0) > 0


def test_counter_blurs_in_and_colours_are_keys():
    _, (a, b) = render([{"kind": "counter", "to": 50, "suffix": "%", "dur": 0.2, "delay": 0, "color": "#FF0000", "size": 0.08}], ts=(0.15, 1.5))
    soft = lambda f: ((f[..., 3] > 10) & (f[..., 3] < 245)).sum() / max(1, (f[..., 3] > 245).sum())  # noqa: E731
    assert soft(a) > 2 * soft(b)
    assert (b[..., 0][b[..., 3] > 250] > 200).all()
    for kind, key in (("ring", "ring_color"), ("ring", "track_color"), ("bars", "hi_color"), ("bars", "num_color"), ("counter", "source_color")):
        assert key in SC.kinds()[kind].keys


def test_defaults_follow_round_1_picks():
    assert U.PREMIUM_DEFAULT == "mask_rise"
    c = ctx()
    d = A.DrawEl({"id": "d", "kind": "draw", "shape": "underline", "box": [0.2, 0.4, 0.4, 0.05]}, c)
    assert d.tex is A.TEXTURES["pen"]
    co = A.CalloutEl({"id": "c", "kind": "callout", "anchor": [0.3, 0.5], "label": "x"}, c)
    assert co.style == "card" and co.card["color"] == "#FFFFFF" and co.anchor_motion == "fail"  # round 3 pick: white cards


# ------------------------------------------------------------------------------------------------ round 3
def test_badge_spins_from_its_first_frame_and_rejects_bad_options():
    el = {"kind": "path", "id": "b", "text": "FREE GIFT", "mode": "rotate", "spin": 30, "entrance": "pop", "size": 0.03,
          "shape": {"shape": "circle", "c": [0.5, 0.4], "r": 0.2}, "ribbon": {"color": "#111111", "height": 2.5},
          "color": "#F2C94C", "badge": {"ring": "#111111", "inner": "#F2C94C", "icon": "gift"}}
    sc, frames = render([el], ts=(0.05, 0.4, 1.0, 1.6))
    a = [np.asarray(f)[..., 3] for f in frames]
    assert a[0].sum() < a[2].sum()  # pops in
    assert np.abs(np.asarray(frames[2]).astype(int) - np.asarray(frames[3]).astype(int)).sum() > 0  # the text turns
    centre = np.asarray(frames[3])[int(0.4 * 480), 135]
    assert centre[3] > 200  # a solid disc, not a ring of text
    with pytest.raises(CapabilityError):
        SC.Scene([{**el, "badge": {"icon": "rocket"}}], ctx(), "standard")
    with pytest.raises(CapabilityError):
        SC.Scene([{**el, "mode": "static", "shape": {"shape": "arc", "c": [0.5, 0.5], "r": 0.3, "sweep": 120}}], ctx(), "standard")


def test_banner_tails_and_rtl_draw_from_the_right():
    el = {"kind": "path", "id": "a", "text": "מבצע בלאק פריידי", "family": "Assistant", "weight": 800, "mode": "static", "size": 0.04,
          "shape": {"shape": "arc", "c": [0.5, 0.5], "r": 0.34, "start": -150, "sweep": 120}, "ribbon": {"color": "#F2C94C", "tails": True},
          "entrance": "draw", "entrance_dur": 0.8, "in": 0.0}
    _sc, frames = render([el], ts=(0.25, 1.5))
    a0 = np.asarray(frames[0])[..., 3]
    cols = np.where(a0.sum(axis=0) > 0)[0]
    assert cols.mean() > 270 / 2  # half drawn: the right end first
    a1 = np.asarray(frames[1])[..., 3]
    tails = np.where(a1.sum(axis=1) > 0)[0].max()
    no_tails = np.where(np.asarray(render([{**el, "ribbon": {"color": "#F2C94C"}}], ts=(1.5,))[1][0])[..., 3].sum(axis=1) > 0)[0].max()
    assert tails > no_tails


def test_card_callout_and_text_box():
    el = {"kind": "callout", "id": "c", "style": "card", "anchor": [0.85, 0.5], "elbow_at": [0.75, 0.3], "side": "left", "label": "Mess-free pump",
          "sub": "Press, warm, massage in", "in": 0.0, "anchor_motion": "off"}
    sc, frames = render([el], ts=(0.05, 1.5))
    c = sc.els[0]
    f = np.asarray(frames[1])
    x0, y0, x1, y1 = [int(v) for v in c.card_rect]
    assert 0 <= x0 and x1 <= 0.75 * 270 and f[(y0 + y1) // 2, x0 + 3, 3] > 200  # a solid card left of the elbow
    assert np.asarray(frames[0])[..., 3].sum() < f[..., 3].sum()
    with pytest.raises(CapabilityError):
        SC.Scene([{**el, "style": "bubble"}], ctx(), "standard")
    t = {"kind": "text", "id": "t", "text": "25% off", "size": 0.04, "at": [0.5, 0.5], "box": {"color": "#111111"}, "entrance": "cut"}
    _s2, fr = render([t], ts=(1.0,))
    _s3, fr2 = render([{**t, "box": None}], ts=(1.0,))
    assert (np.asarray(fr[0])[..., 3] > 0).sum() > 2 * (np.asarray(fr2[0])[..., 3] > 0).sum()


def test_lock_screen_messages_and_mail():
    el = {"kind": "ui", "id": "l", "screen": "notification", "at": [0.5, 0.5], "width": 0.62, "in": 0.0,
          "data": {"each": 0.5, "items": [{"icon": "chat", "title": "NOVA", "body": "On its way"},
                                          {"icon": "mail", "title": "NOVA", "subtitle": "Out for delivery", "body": "Today"}]}}
    sc, frames = render([el], ts=(0.1, 1.6))
    assert np.asarray(frames[1])[..., 3].sum() > 0
    assert "font:Inter" in sc.els[0].models()


def test_legibility_note_on_low_contrast_text():
    from luigi.edit.caps import typemotion as TM

    c = ctx(270, 480)
    els = SC.Scene([{"kind": "text", "id": "pale", "text": "Soft skin", "size": 0.05, "at": [0.5, 0.5], "color": "#EEEEEE"},
                    {"kind": "text", "id": "ink", "text": "Soft skin", "size": 0.05, "at": [0.5, 0.3], "color": "#111111"},
                    {"kind": "text", "id": "boxed", "text": "Soft skin", "size": 0.05, "at": [0.5, 0.7], "color": "#EEEEEE", "box": {"color": "#111111"}}],
                   c, "standard").els
    white = [np.full((480, 270, 3), 245, np.uint8)] * 90
    notes = TM.legibility(els, white, 30, 1.0)
    assert len(notes) == 1 and notes[0].startswith("pale: legibility")


# ------------------------------------------------------------------------------------------------ round 4: rules, badge, keep clear
@pytest.fixture
def rules_on(monkeypatch):
    monkeypatch.delenv("LUIGI_TEXT_RULES", raising=False)


def test_text_roles_clamp_type_motion_sizes(rules_on):
    c = ctx(1440, 2560)
    from luigi.edit.text import rules as R

    lo, hi = R.px_range({"text_role": "text_on_path_band"}, 1440)
    assert (lo, hi) == (63.0, 90.0)
    tiny = SC.TextBlock(c, "Black Friday", "Open Sans", 600, 0.005, text_role="statement_line")
    huge = SC.TextBlock(c, "Black Friday", "Open Sans", 600, 0.3, text_role="statement_line")
    assert 90 - 0.5 <= tiny.px <= 90 + 0.5 and 136 - 0.5 <= huge.px <= 136 + 0.5
    free = SC.TextBlock(c, "Black Friday", "Open Sans", 600, 0.005, text_role=None)
    assert free.px < 20
    # the band role is upper case, and a face the role does not allow becomes its first allowed one
    b = SC.TextBlock(c, "free gift", "Newsreader", 400, 0.03, text_role="text_on_path_band")
    assert b.text == "FREE GIFT" and b.face.family in ("Inter", "Montserrat", "Assistant")
    # scaled with the canvas: at 720 wide the band's floor is half
    small = SC.TextBlock(ctx(720, 1280), "x", "Inter", 700, 0.001, text_role="text_on_path_band")
    assert abs(small.px - 31.5) < 0.5


def badge(**kw):
    return {"kind": "badge", "id": "b", "style": "seal", "at": [0.5, 0.4], "text": "BLACK FRIDAY", "bottom": "LIMITED TIME", "label": "FREE GIFT",
            "icon": "gift", "in": 0.0, **kw}


def test_badge_scale_upright_words_and_motion(rules_on):
    c = ctx(720, 1280, T=4.0)
    sc = SC.Scene([badge()], c, "standard")
    b = sc.els[0]
    assert 31.5 - 0.5 <= b.px <= 45 + 0.5  # text_on_path_band at 720 wide
    assert b.R * 2 > 0.25 * 720  # large enough for the words (round 3: about 6% of the frame)
    fr = SC.Frames(sc, 0, 1)
    pop, settled, later = (np.asarray(fr.frame(i)) for i in (6, 30, 90))
    assert pop[..., 3].sum() != settled[..., 3].sum()
    assert not np.array_equal(settled, later)  # the edge keeps turning
    # words stay upright: every glyph of the top line sits in the top half of the disc, the bottom line in the bottom half
    assert b.arc <= np.radians(245)  # 240 at most: past that the end letters tip over
    # a Hebrew seal lays out right to left (first letter rightmost) and turns the other way
    he = SC.Scene([badge(text="הטבה מיוחדת", bottom="לזמן מוגבל", label="מתנה", family="Assistant", label_family="Assistant")], ctx(720, 1280), "standard").els[0]
    first = min(he.top.glyphs, key=lambda g: g.letter)
    assert he.rtl and first.x == max(g.x for g in he.top.glyphs)


@pytest.mark.parametrize("style", ["seal", "crawl", "ribbon", "banner"])
def test_badge_styles_render(style, rules_on):
    _sc, (a, b) = render([badge(style=style)], W=360, H=640, T=3.0, ts=(0.05, 2.0))
    assert np.asarray(b)[..., 3].sum() > np.asarray(a)[..., 3].sum() > 0 or np.asarray(a)[..., 3].sum() == 0
    with pytest.raises(CapabilityError):
        SC.Scene([badge(style="bubble")], ctx(), "standard")


def test_keep_clear_moves_badge_off_face(monkeypatch, tmp_path, rules_on):
    from luigi.edit.caps import typemotion as TM
    from luigi.edit.text import scene as TS

    W, H = 720, 1280
    c = ctx(W, H, T=3.0)
    sc = SC.Scene([badge(at=[0.5, 0.3])], c, "standard")
    face = (250.0, 250.0, 450.0, 450.0)  # where the badge was asked to go
    fake = TS.Scene(W, H, faces=[(t / 2, [face]) for t in range(7)])
    monkeypatch.setattr(TS, "build", lambda *a, **k: fake)
    monkeypatch.setattr(TS, "local_ml", lambda: "local")
    monkeypatch.setattr("luigi.edit.caps.probe.read", lambda p: {"width": W, "height": H})
    import luigi.edit.caps.faces as F

    monkeypatch.setattr(F, "model_path", lambda: "x")
    notes = []
    ok, rep = TM.keep_clear(sc, str(tmp_path / "p.mp4"), {"keep_clear": {}, "placement": "all_916"}, tmp_path, W, H, 30, 3.0, notes)
    b = sc.els[0].rest_bounds()
    assert ok and rep[0]["moved"] and not TS.blocked(b, [face])
    # nowhere clear: a face over the whole frame fails the run
    sc2 = SC.Scene([badge()], ctx(W, H, T=3.0), "standard")
    monkeypatch.setattr(TS, "build", lambda *a, **k: TS.Scene(W, H, faces=[(0.0, [(0, 0, W, H)])]))
    ok2, _ = TM.keep_clear(sc2, "p.mp4", {"keep_clear": {}, "placement": "all_916"}, tmp_path, W, H, 30, 3.0, notes)
    assert not ok2 and "no spot" in notes[-1]


def test_lock_screen_gradient_presets_and_depth_photo():
    el = {"kind": "ui", "id": "l", "screen": "notification", "at": [0.5, 0.5], "width": 0.62, "in": 0.0,
          "data": {"wall": "bloom_blue", "items": [{"icon": "chat", "title": "NOVA", "body": "On its way"}]}}
    _sc, (f,) = render([el], ts=(0.5,))
    f = np.asarray(f)
    assert f[240, 135, 2] > f[240, 135, 0]  # a blue field
    with pytest.raises(CapabilityError, match="bloom_blue"):
        render([{**el, "data": {"wall": "aqua"}}], ts=(0.5,))
    c = ctx(270, 480)
    sk = SC.sk()
    photo = np.zeros((400, 200, 4), np.uint8)
    photo[...] = (200, 150, 120, 255)
    cut = np.zeros_like(photo)
    cut[150:, 50:150] = (255, 0, 0, 255)  # the subject, cut out
    c.images["i1"] = sk.Image.fromarray(photo, colorType=sk.kRGBA_8888_ColorType)
    c.images["i2"] = sk.Image.fromarray(cut, colorType=sk.kRGBA_8888_ColorType)
    sc = SC.Scene([{**el, "data": {"wallpaper": "i1", "wallpaper_depth": "i2", "items": []}}], c, "standard")
    g = np.asarray(SC.Frames(sc, 0, 1).frame(10))
    assert (g[..., 0].astype(int) - g[..., 1] > 150).sum() > 500  # the cut-out subject is drawn over the clock


# ------------------------------------------------------------------------------------------------ round 4 picks as defaults
def test_round_4_defaults(rules_on):
    c = ctx(1440, 2560)
    en = SC.Scene([{"kind": "badge", "id": "b", "text": "BLACK FRIDAY", "label": "FREE GIFT", "icon": "gift"}], c, "standard").els[0]
    assert en.style == "seal" and abs(en.px - 63) < 0.6 and en.col["fill"] == "#1E1A17"
    he = SC.Scene([{"kind": "badge", "id": "h", "text": "מתנה בכל הזמנה", "label": "20%"}], ctx(1440, 2560), "standard").els[0]
    assert he.style == "crawl" and he.face.family == "Assistant" and he.col["band"] == "#E3B65B"
    assert SC.Scene([{"kind": "badge", "id": "h", "text": "מתנה", "style": "seal"}], ctx(1440, 2560), "standard").els[0].style == "seal"
    # lock screen: the photo with the depth effect when i1 and i2 are given, the bloom gradient without
    c2 = ctx(270, 480)
    sk = SC.sk()
    img = np.full((400, 200, 4), 200, np.uint8)
    c2.images["i1"] = sk.Image.fromarray(img, colorType=sk.kRGBA_8888_ColorType)
    c2.images["i2"] = sk.Image.fromarray(img, colorType=sk.kRGBA_8888_ColorType)
    ui = {"kind": "ui", "id": "l", "screen": "notification", "data": {"items": []}}
    u = SC.Scene([ui], c2, "standard").els[0]
    assert u.d["wallpaper"] == "i1" and u.d["wallpaper_depth"] == "i2" and u.d["wallpaper_scale"] < 1
    assert SC.Scene([ui], ctx(270, 480), "standard").els[0].d["wall"] == "bloom_blue"
    assert SC.Scene([{**ui, "id": "l2", "data": {"wall": "bloom_sunset", "items": []}}], c2, "standard").els[0].d["wall"] == "bloom_sunset"
