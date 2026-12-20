"""P8.2 transitions: foreground wipe (found matte, added cut-out, bounding-path fallback), stripe, shape and luma wipes,
whip pan, zoom-through, light, smear, match cut and its finder, speed-ramped cuts, split screens, the new GL ports,
and the motion spec (register, anchors, hits) behind every kind."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import licences as L
from luigi.edit import run
from luigi.edit.caps import transition as TR
from luigi.edit.contract import CapabilityError
from luigi.edit.motion import gl as GL
from luigi.edit.motion import layout as LY
from luigi.edit.motion import match as MT
from luigi.edit.motion import plates as PL
from luigi.edit.motion import wipes as WP
from luigi.edit.registry import all_caps
from luigi.edit.videoio import Writer, decode


# ------------------------------------------------------------------------------------------------ wipes
def test_travel_map_runs_back_to_front_along_the_direction():
    u = WP.travel_map(40, 20, "up")
    assert u[-1, 10] < 0.05 and u[0, 10] > 0.95  # moving up: the bottom is the back, the top the front
    u = WP.travel_map(40, 20, "right")
    assert u[20, 0] < u[20, 10] < u[20, 19]
    d = WP.travel_map(40, 40, 45)
    assert d[0, 0] < d[20, 20] < d[39, 39]
    with pytest.raises(CapabilityError):
        WP.unit("sideways")


def test_sweep_reveals_behind_the_leading_edge_with_a_soft_edge():
    u = WP.travel_map(1, 101, "right")[0]
    r = WP.sweep(u, 0.5, 0.1)
    assert r[10] == pytest.approx(1.0) and r[90] == pytest.approx(0.0)
    assert 0.0 < r[45] < 1.0  # the feather sits just behind the edge
    assert r[51] == pytest.approx(0.0, abs=1e-6)


def test_behind_fills_against_the_travel():
    m = np.zeros((10, 10), bool)
    m[4, 6] = True
    left = WP.behind(m, "left")
    assert left[4, 6:].all() and not left[4, :6].any() and not left[3].any()
    up = WP.behind(m, "up")
    assert up[4:, 6].all() and not up[:4, 6].any()


def test_signed_distance_is_negative_inside_and_grows_outside():
    m = np.zeros((40, 40), bool)
    m[10:20, 10:20] = True
    d = WP.signed_distance(m)
    assert d[15, 15] < -3 and d[15, 30] == pytest.approx(10.0, abs=1.0) and d[15, 30] > d[15, 25] > 0
    assert np.isinf(WP.signed_distance(np.zeros((5, 5), bool))).all()


def test_trail_reveal_has_the_subject_shape_and_spreads_with_reach():
    m = np.zeros((40, 40), bool)
    m[5:35, 2:22] = True
    r0 = WP.trail_reveal(m, 0.0, 6.0)
    assert r0[20, 12] == pytest.approx(1.0) and r0[20, 34] == 0.0  # deep inside revealed, far outside not
    r1 = WP.trail_reveal(m, 20.0, 6.0)
    assert r1[20, 34] == pytest.approx(1.0) and r1[20, 34] > r0[20, 34]
    mid = WP.trail_reveal(m, 8.0, 6.0)
    assert mid[20, 26] > mid[1, 36]  # the edge keeps the region's shape: nearer the subject reveals first


def test_leading_edge_follows_the_front_of_the_subject():
    a = np.zeros((100, 60), np.float32)
    a[60:90, 20:40] = 1.0  # a subject low in the frame
    u = WP.travel_map(100, 60, "up")
    lead = WP.leading_edge(a, u)
    assert lead == pytest.approx(0.4, abs=0.03)  # its top edge is 40% of the way up
    assert WP.leading_edge(np.zeros_like(a), u) is None


def test_matte_quality_flags_empty_and_jumping_mattes():
    good = []
    for i in range(10):
        a = np.zeros((40, 30), np.float32)
        a[20 - i:30 - i, 10:20] = 1
        good.append(a)
    assert not WP.matte_quality(good)["weak"]
    bad = [g if i % 2 else np.zeros_like(g) for i, g in enumerate(good)]
    q = WP.matte_quality(bad)
    assert q["weak"] and q["empty_frames"]


def test_bbox_path_fills_gaps_and_smooths():
    frames = []
    for i in range(9):
        a = np.zeros((50, 50), np.float32)
        if i != 4:
            a[10:20, 5 + 4 * i:15 + 4 * i] = 1
        frames.append(a)
    p = WP.bbox_path(frames, smooth=1)
    assert p[4] is not None  # the empty frame is filled
    assert p[3][0] < p[4][0] < p[5][0]
    m = WP.shape_from_box(p[4], 50, 50, 1.1)
    assert m.max() > 0.9 and m[0, 0] == 0


def test_svg_paths_parse_absolute_relative_and_curves():
    p = WP.svg_path("M 0.5 0 L 1 1 L 0 1 Z")
    assert p.countPoints() >= 3
    q = WP.svg_path("m0.1 0.1 l0.8 0 c0 0.4 -0.8 0.8 -0.8 0.8 z")
    assert q.countPoints() >= 4
    m = WP.shape_matte("svg", 0.4, 80, 80, (0.5, 0.5), svg="M 0.5 0 L 1 1 L 0 1 Z")
    assert m[70, 40] > 0.9 and m[5, 5] == 0  # the triangle's base is filled, its top corner empty
    with pytest.raises(CapabilityError):
        WP.svg_path("M 0 0 X 1 1")
    with pytest.raises(CapabilityError):
        WP.svg_path("M 0 0")


def test_stripes_start_on_a_end_on_b_and_draw_brand_bands():
    a = np.full((60, 40, 3), (200, 0, 0), np.uint8)
    b = np.full((60, 40, 3), (0, 0, 200), np.uint8)
    cols = ["#f2b33d", "#2f5d3a"]
    f0 = WP.stripes_frame(a, b, 0.0, cols, "up", 0.2, 0.15, 0.0, 1.0, lambda u: u)
    f1 = WP.stripes_frame(a, b, 1.0, cols, "up", 0.2, 0.15, 0.0, 1.0, lambda u: u)
    assert np.abs(f0.astype(int) - a).max() <= 2 and np.abs(f1.astype(int) - b).max() <= 2
    mid = WP.stripes_frame(a, b, 0.45, cols, "up", 0.2, 0.15, 0.02, 1.0, lambda u: u)
    yellow = (np.abs(mid.astype(int) - np.array(WP.hex_rgb("#f2b33d"))).sum(axis=2) < 12).mean()
    assert yellow > 0.05


def test_luma_reveal_starts_clean_ends_clean_and_noise_reveals_evenly():
    key = WP.value_noise(80, 50, 20, 3)
    assert key.min() >= 0 and key.max() <= 1
    for p in (0.25, 0.5, 0.75):
        assert WP.luma_reveal(key, p, 0.0).mean() == pytest.approx(p, abs=0.03)  # ranked: area follows progress
    assert WP.luma_reveal(key, 0.0, 0.2).max() < 0.02 and WP.luma_reveal(key, 1.0, 0.2).min() > 0.98


def test_place_draws_a_cutout_where_asked():
    asset = np.zeros((20, 10, 4), np.uint8)
    asset[..., 1] = 200
    asset[..., 3] = 255
    out = WP.place(asset, 100, 100, 0.25, 0.5, 0.4)
    assert out[50, 25, 3] == 255 and out[50, 80, 3] == 0
    assert out[50, 25, 1] > 190


# ------------------------------------------------------------------------------------------------ plates
def test_whip_moves_a_out_and_b_in_and_streaks_with_a_tent():
    a = np.zeros((20, 100, 3), np.uint8)
    a[:, :50] = 255
    b = np.full_like(a, 90)
    assert np.array_equal(PL.whip(a, b, 0.0, "left", 0), a)
    assert np.array_equal(PL.whip(a, b, 1.0, "left", 0), b)
    half = PL.whip(a, b, 0.5, "left", 0)
    assert half[5, 10, 0] == 0 and half[5, 70, 0] == 90  # a's dark half went left, b came in from the right
    s = PL.tent_blur(a.astype(np.float32), 1, 40)[5, :, 0]
    ramp = s[30:70]
    assert np.all(np.diff(ramp) <= 1e-3) and ramp[0] > ramp[-1]
    d2 = np.diff(ramp)
    assert d2[len(d2) // 2] < d2[1] - 0.1  # steepest in the middle: a tent's S, not a box's straight line
    with pytest.raises(CapabilityError):
        PL.whip(a, b, 0.5, "diagonal", 0)


def test_light_is_screened_capped_and_identity_at_zero():
    f = np.full((30, 20, 3), 120, np.uint8)
    assert np.array_equal(PL.light(f, 0.0, "flash", 0.5), f)
    for kind in ("flash", "leak", "burst"):
        g = PL.light(f, 0.8, kind, 0.5)
        assert g.max() <= 255 and g.mean() > f.mean()
    w = PL.light(np.full((30, 20, 3), 250, np.uint8), 1.0, "flash", 0.5)
    assert w.max() <= 255
    assert PL.envelope(1.0, 1.0, 0.1, 0.2) == 1.0 and PL.envelope(0.85, 1.0, 0.1, 0.2) == 0.0 and PL.envelope(1.25, 1.0, 0.1, 0.2) == 0.0


def test_smear_stretches_along_the_travel_only():
    f = np.zeros((40, 60, 3), np.uint8)
    f[:, 30:] = 255
    assert np.array_equal(PL.smear(f, 0.0, "left"), f[..., :3])
    s = PL.smear(f, 0.3, "right")
    assert s[:, 20, 0].mean() == 0  # pixels left of the edge pull from further left (still dark)
    s = PL.smear(f, 0.3, "left")
    assert s[:, 20, 0].mean() > 10  # moving left: the bright half streaks over the dark one
    assert np.all(s[:, :, 0] == s[:, :, 1])


def test_align_puts_b_subject_on_a_and_cover_scale_hides_borders():
    s, sh = PL.align((0.6, 0.6), 0.2, (0.3, 0.4), 0.1)
    assert s == pytest.approx(0.5) and sh == pytest.approx((-0.3, -0.2))
    assert not PL.cover_ok(0.5, (0.6, 0.6), sh)
    need = PL.min_cover_scale((0.6, 0.6), (0.05, 0.0))
    assert PL.cover_ok(need, (0.6, 0.6), (0.05, 0.0)) and need > 1.0


def test_transform_scales_about_the_point():
    f = np.zeros((100, 100, 3), np.uint8)
    f[45:55, 45:55] = 255
    g = PL.transform(f, 3.0, (0.5, 0.5))
    assert g[50, 50, 0] > 200 and g[50, 62, 0] > 200 and g[50, 75, 0] < 30  # the 10 px square now spans 35..65


def test_source_serves_times_and_averages_over_a_shutter(tmp_path):
    p = tmp_path / "ramp.mp4"
    with Writer(p, 32, 32, 30, "h264") as wr:
        for i in range(30):
            wr.write(np.full((32, 32, 3), i * 8, np.uint8))
    s = PL.Source(p, 32, 32, 30)
    v0 = float(s.at(0.0).mean())
    v1 = float(s.at(10 / 30).mean())
    vb = float(s.at(20 / 30, span=8 / 30).mean())
    s.close()
    assert v1 == pytest.approx(80, abs=4) and v0 < 6
    assert vb == pytest.approx(160, abs=6)  # the average of frames 16..24
    ka, kb = PL.ramp_keys(1.0, 3.0, 0.25, 0.3)
    assert ka[-1] == {"t": 1.0, "speed": 3.0, "ease": "smooth"} and kb[0]["speed"] == 3.0 and kb[-1]["t"] == pytest.approx(1.3)


# ------------------------------------------------------------------------------------------------ match finder
def _disc(h, w, cx, cy, r, bg=40, fg=230):
    yy, xx = np.mgrid[0:h, 0:w]
    f = np.full((h, w, 3), bg, np.uint8)
    f[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = fg
    return f


def test_saliency_blob_finds_the_subject():
    f = _disc(160, 90, 30, 100, 12)
    b = MT.blob(MT.saliency(f))
    assert b["point"][0] == pytest.approx(30 / 90, abs=0.08) and b["point"][1] == pytest.approx(100 / 160, abs=0.08)


def test_phase_correlation_finds_a_pan_and_whip_peaks():
    rng = np.random.default_rng(0)
    base = (rng.random((64, 128, 3)) * 255).astype(np.uint8)
    moved = np.roll(base, 6, axis=1)
    x, y = MT.shift(base, moved)
    assert x == pytest.approx(6, abs=1) and abs(y) <= 1
    frames = np.stack([np.roll(base, s, axis=1) for s in (0, 1, 2, 12, 30, 34, 35)])
    peaks = MT.whip_peaks(frames, 30)
    assert peaks and peaks[0]["frame"] == 4


def test_pairs_rank_a_graphic_match_over_a_mismatch():
    same = np.stack([_disc(160, 90, 45, 80, 14)] * 6)
    off = np.stack([_disc(160, 90, 12, 20, 6)] * 6)
    tails = {"a": MT.describe(same, 30)}
    heads = {"b": MT.describe(same, 30), "c": MT.describe(off, 30)}
    c = MT.pairs(tails, heads, min_score=0.0)
    best = c[0]
    assert best["b"] == "b" and best["style"] == "graphic" and best["score"] > 0.6
    assert all(x["score"] < best["score"] for x in c if x["b"] == "c")


# ------------------------------------------------------------------------------------------------ layout
def test_panels_keep_gutters_and_fill_the_frame():
    r = LY.panels("2x2", 1000, 2000, gutter=0.01, margin=0.0)
    assert r[0][0] == 0 and r[0][1] == 0 and r[1][0] + r[1][2] == 1000 and r[3][1] + r[3][3] == 2000
    assert r[1][0] - (r[0][0] + r[0][2]) == 10  # one gutter between panels
    assert len(LY.panels("1+2", 1440, 2560)) == 3
    with pytest.raises(CapabilityError):
        LY.cells("5x5")
    with pytest.raises(CapabilityError):
        LY.cells([[0.5, 0.5, 0.8, 0.2]])


def test_crop_box_keeps_aspect_and_stays_inside():
    x, y, w, h = LY.crop_box(1080, 1920, 1440, 1270, focus=(0.9, 0.1), zoom=1.2)
    assert w / h == pytest.approx(1440 / 1270, rel=1e-3)
    assert x >= 0 and y >= 0 and x + w <= 1080 + 1e-6 and y + h <= 1920 + 1e-6


def test_swap_times_from_beats_every_and_anchors():
    ctx = {"fps": 30, "beats": [0.5, 1.0, 1.5, 2.0, 2.5], "downbeats": [0.5, 2.5]}
    assert LY.swap_times("beat", ctx, 0.6, 2.2) == [1.0, 1.5, 2.0]
    assert LY.swap_times("bar", ctx, 0.0, 3.0) == [0.5, 2.5]
    assert LY.swap_times("every", {}, 0.0, 2.0, 0.6) == [0.6, 1.2, 1.8]
    assert LY.swap_times(["beat:2", 1.7], ctx, 0, 3) == [1.0, 1.7]
    assert LY.swap_times(None, ctx, 0, 3) == []
    with pytest.raises(CapabilityError):
        LY.swap_times("beat", {}, 0, 3)


# ------------------------------------------------------------------------------------------------ capabilities
def test_caps_versions_and_licences():
    caps = all_caps()
    assert caps["transition"].version == "1.3" and caps["cutplan"].version == "1.1" and caps["split"].version == "1.0"
    for n in ("GlitchDisplace", "InkBleed", "DirectionalWarp", "LightStreaks"):
        assert n in GL.PORTED and GL.header(n)["licence"] == "MIT"
        assert L.lookup(f"gl-transitions/{n}")["status"] == "ok"
        assert "shadertoy" not in GL.source(n).lower()
    assert len(GL.PORTED) == 7


def test_transition_params_are_checked():
    t = all_caps()["transition"]
    for bad in ({"kind": "dissolve"}, {"kind": "stripes", "stripes": {"colors": []}}, {"kind": "stripes", "stripes": {"colors": ["red"]}},
                {"kind": "shape", "shape": {"shape": "star"}}, {"kind": "shape", "shape": {"shape": "svg"}}, {"kind": "luma", "luma": {"source": "x"}},
                {"kind": "whip", "whip": {"direction": "diagonal"}}, {"kind": "foreground", "foreground": {"mode": "lost"}},
                {"kind": "foreground", "foreground": {"speed": 2}}, {"kind": "light", "light": {"amount": 2}}, {"kind": "cut", "ramp": {"peak": 20}},
                {"kind": "cut", "ramp": {"fast": 1}}, {"cut": 1.5}, {"kind": "match", "match": {"style": "colour"}}):
        with pytest.raises(CapabilityError):
            t.validate(bad)
    assert t.validate({"kind": "whip", "dur": "6f"})["dur"] == "6f"
    s = all_caps()["split"]
    with pytest.raises(CapabilityError):
        s.validate({"layout": "2v", "panels": [{"kind": "color"}]})  # two cells, one panel
    with pytest.raises(CapabilityError):
        s.validate({"layout": [[0, 0, 1, 0.25], [0, 0.25, 1, 0.25], [0, 0.5, 1, 0.25], [0, 0.75, 1, 0.25]],
                    "panels": [{"kind": "color"}] * 4})  # four rows on a phone


def _clip(path: Path, color: str, seconds: float = 2.0, w: int = 90, h: int = 160):
    from luigi.media import ffmpeg

    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r=30:d={seconds}", "-vf",
                "drawbox=x=iw/4:y=ih/4:w=iw/2:h=ih/2:color=white@0.8:t=fill", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


def _ends(r):
    f = decode(r.files["video"], 90, 160, 30, "rgb24")
    return f[0, 150, 5], f[-1, 150, 5]


@pytest.mark.slow
@pytest.mark.parametrize("params", [
    {"kind": "stripes"}, {"kind": "shape", "shape": {"stroke": {"width": 0.01}}}, {"kind": "luma", "luma": {"source": "ink"}},
    {"kind": "luma", "luma": {"source": "a"}}, {"kind": "whip", "dur": "6f"}, {"kind": "zoom"}, {"kind": "light"},
    {"kind": "light", "light": {"kind": "burst"}}, {"kind": "smear"}, {"kind": "cut", "ramp": {"peak": 3}},
    {"kind": "match", "match": {"a_point": [0.3, 0.4], "a_size": 0.1, "b_point": [0.6, 0.6], "b_size": 0.2}}])
def test_every_kind_starts_on_a_and_ends_on_b(tmp_path, params):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    bt = tmp_path / "beats.json"
    bt.write_text(json.dumps({"beats": [0.4, 0.8, 1.2], "downbeats": [0.4]}))
    r = run("transition", {"a": a, "b": b, "beats": bt}, {"at": "beat:1", "dur": 0.4, "width": 90, "height": 160, "samples": 2, "duration": 1.4, **params})
    first, last = _ends(r)
    assert first[0] > 150 and first[2] < 60 and last[2] > 150 and last[0] < 60
    hits = json.loads(Path(r.files["hits"]).read_text())
    assert hits[0]["t"] == pytest.approx(0.4) and len(hits) >= 2
    assert r.metrics["register"] == "standard"


def _moving_disc_matte(path: Path, n: int = 45, w: int = 90, h: int = 160, empty_every: int = 0):
    with Writer(path, w, h, 30, "gray") as wr:
        yy, xx = np.mgrid[0:h, 0:w]
        for i in range(n):
            f = np.zeros((h, w), np.uint8)
            if not (empty_every and i % empty_every == 0):
                f[(xx - w / 2) ** 2 + (yy - (h - i * 4)) ** 2 < 30 ** 2] = 255
            wr.write(f[..., None].repeat(3, 2))
    return path


@pytest.mark.slow
def test_foreground_found_window_and_over_and_fallback(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    m = _moving_disc_matte(tmp_path / "m.mp4")
    base = {"kind": "foreground", "at": 0.3, "dur": 0.6, "width": 90, "height": 160, "samples": 2, "duration": 1.2}
    for sub in ("window", "over"):
        r = run("transition", {"a": a, "b": b, "matte": m}, {**base, "foreground": {"mode": "found", "subject": sub}})
        first, last = _ends(r)
        assert first[0] > 150 and last[2] > 150
        assert r.metrics["direction"] == pytest.approx([0.0, -1.0], abs=0.01) and not r.metrics["fallback"] and not r.metrics["matte_quality"]["weak"]
        f = decode(r.files["video"], 90, 160, 30, "rgb24")
        mid = f[int(0.6 * 30)]
        disc_y = 160 - int(0.6 * 30) * 4
        inside = mid[min(max(disc_y, 5), 155), 45]
        assert (inside[2] > 150) if sub == "window" else (inside[0] > 150)  # window shows b in the subject; over keeps a's subject
        assert r.metrics["edge"] == "trail"
        behind_px = mid[min(disc_y + 45, 158), 45]  # in the disc's wake: b
        assert behind_px[2] > 150
    weak = _moving_disc_matte(tmp_path / "weak.mp4", empty_every=2)
    r = run("transition", {"a": a, "b": b, "matte": weak}, {**base, "foreground": {"mode": "found"}})
    assert r.metrics["fallback"] and any("bounding path" in n for n in r.qc["notes"])
    with pytest.raises(CapabilityError):
        run("transition", {"a": a, "b": b}, {**base, "foreground": {"mode": "found"}})


@pytest.mark.slow
def test_foreground_added_flies_the_cutout_across(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    asset = np.zeros((80, 40, 4), np.uint8)
    asset[..., 1] = 220
    asset[..., 3] = 255
    Image.fromarray(asset).save(tmp_path / "leaf.png")
    r = run("transition", {"a": a, "b": b, "asset": tmp_path / "leaf.png"},
            {"kind": "foreground", "at": 0.3, "dur": 0.5, "width": 90, "height": 160, "samples": 3, "duration": 1.2,
             "foreground": {"mode": "added", "subject": "over", "fly": {"direction": "left", "height": 0.8, "spin": 0}}})
    first, last = _ends(r)
    assert first[0] > 150 and last[2] > 150
    f = decode(r.files["video"], 90, 160, 30, "rgb24")
    green = [(np.abs(x.astype(int) - (0, 220, 0)).sum(axis=2) < 60).mean() for x in f]
    assert max(green) > 0.05 and green[0] == 0 and green[-1] == 0  # the cut-out appears mid-move and leaves the frame
    assert r.metrics["fly_from"][0] > 1.0 and r.metrics["fly_to"][0] < 0.0
    rot = [fr["rotate"] for fr in json.loads(Path(r.files["curve"]).read_text())["frames"]]
    assert rot[-1] == pytest.approx(8.0, abs=1.0)  # no spin: the rotate range only
    assert TR.fly_spin({"direction": "left", "spin": "roll"}) == -150.0  # the default rolls the way it travels
    assert TR.fly_spin({"direction": "right", "spin": "roll"}) == 150.0 and TR.fly_spin({"direction": "left", "spin": 0}) == 0.0
    assert TR.FOREGROUND["fly"]["spin"] == "roll"
    with pytest.raises(CapabilityError):
        TR.fly_spin({"direction": "left", "spin": "fast"})
    r = run("transition", {"a": a, "b": b, "asset": tmp_path / "leaf.png"},
            {"kind": "foreground", "at": 0.3, "dur": 0.5, "width": 90, "height": 160, "samples": 2, "duration": 1.2,
             "foreground": {"mode": "added", "subject": "over", "fly": {"direction": "left", "height": 0.8}}})
    rot = [fr["rotate"] for fr in json.loads(Path(r.files["curve"]).read_text())["frames"]]
    assert -70 < rot[-1] < -55 and (np.diff(rot) <= 0).all()  # no spin given: the default roll, 150 a second anticlockwise
    r = run("transition", {"a": a, "b": b, "asset": tmp_path / "leaf.png"},
            {"kind": "foreground", "at": 0.3, "dur": 0.5, "width": 90, "height": 160, "samples": 3, "duration": 1.2,
             "foreground": {"mode": "added", "subject": "over", "fly": {"direction": "left", "height": 0.8, "rotate": [0, 0], "spin": -360}}})
    rot = [fr["rotate"] for fr in json.loads(Path(r.files["curve"]).read_text())["frames"]]
    steps = np.diff(rot)
    assert rot[-1] < -150 and (steps < 0).all() and steps.std() < 0.5  # a steady anticlockwise turn, about half a turn in 0.5 s
    # a long cut-out spinning: b never opens ahead of it (left of its centre, where it has not been)
    long = np.zeros((40, 160, 4), np.uint8)
    long[..., 1] = 220
    long[..., 3] = 255
    Image.fromarray(long).save(tmp_path / "long.png")
    r = run("transition", {"a": a, "b": b, "asset": tmp_path / "long.png"},
            {"kind": "foreground", "at": 0.3, "dur": 0.6, "width": 90, "height": 160, "samples": 2, "duration": 1.2,
             "foreground": {"mode": "added", "subject": "over", "fly": {"direction": "left", "height": 0.5, "rotate": [0, 0], "spin": -600}}})
    f = decode(r.files["video"], 90, 160, 30, "rgb24")
    cv = json.loads(Path(r.files["curve"]).read_text())["frames"]
    start, stop = r.metrics["fly_from"], r.metrics["fly_to"]
    checked = 0
    for fr in cv:
        cx = start[0] + (stop[0] - start[0]) * fr["travel"]
        ahead = int((cx - 0.3) * 90)  # ahead of the cut-out's centre along the travel
        if 0 < ahead < 90:
            checked += 1
            assert (f[fr["frame"], :, :ahead, 2] > 150).mean() < 0.15  # b has not opened where the cut-out has not been
    assert checked


@pytest.mark.slow
def test_ramp_averages_source_frames_when_fast(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    r = run("transition", {"a": a, "b": b}, {"kind": "cut", "at": 0.5, "dur": 0.2, "width": 90, "height": 160, "duration": 1.2,
                                            "ramp": {"peak": 4, "in": "6f", "out": "6f"}})
    rm = r.metrics["ramp"]
    assert rm["max_speed_a"] == pytest.approx(4.0) and rm["blurred_frames"] > 0
    cur = json.loads(Path(r.files["curve"]).read_text())["frames"]
    assert cur[-1]["speed_b"] < cur[0]["speed_b"] or cur[0]["speed_a"] > 1.0


@pytest.mark.slow
def test_split_swaps_on_beats_with_fixed_borders(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    bt = tmp_path / "beats.json"
    bt.write_text(json.dumps({"beats": [0.5, 1.0, 1.5], "downbeats": [0.5]}))
    r = run("split", {"v1": a, "v2": b, "beats": bt}, {"layout": "2v", "width": 90, "height": 160, "duration": 1.8, "gutter": 0.02,
                                                        "panels": [{"kind": "color", "fill": "#f3e6d3"},
                                                                   {"items": [{"clip": "v1"}, {"clip": "v2"}], "swap": "beat"}]})
    assert r.qc["ok"] and r.metrics["border_wobble_px"] == 0 and r.metrics["swaps"] == 3
    f = decode(r.files["video"], 90, 160, 30, "rgb24")
    assert f[3, 20, 45].tolist() == pytest.approx([243, 230, 211], abs=6)  # the calm panel
    low = [f[int(t * 30), 150, 5] for t in (0.2, 0.7, 1.2)]
    assert low[0][0] > 150 and low[1][2] > 150 and low[2][0] > 150  # v1, v2, v1 on the beats
    hits = json.loads(Path(r.files["hits"]).read_text())
    assert [h["kind"] for h in hits].count("swap") == 3
    r = run("split", {"v1": a, "v2": b, "beats": bt}, {"layout": "2x2", "width": 90, "height": 160, "duration": 1.2, "entrance": "slide",
                                                        "swap_style": "slide", "radius": 0.2, "at": 0.2,
                                                        "panels": [{"items": [{"clip": "v1"}, {"clip": "v2"}], "swap": "beat"}] * 4})
    assert r.metrics["border_wobble_px"] == 0 and r.metrics["panels"] == 4


@pytest.mark.slow
def test_cutplan_match_finds_candidates(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    r = run("cutplan", {"v1": a, "v2": b}, {"mode": "match", "shots": [{"clip": "v1", "in": 0, "out": 1.5}, {"clip": "v2", "in": 0, "out": 1.5}],
                                           "width": 90, "height": 160, "min_score": 0.0})
    doc = json.loads(Path(r.files["matches"]).read_text())
    assert r.metrics["candidates"] >= 1 and doc["candidates"][0]["style"] == "graphic"
    assert Path(r.files["sheet"]).exists()


@pytest.mark.golden
@pytest.mark.slow
def test_whip_and_split_on_golden_clips(tmp_path):
    from luigi.edit import golden

    a, b = golden.path("pump_macro"), golden.path("full_shot_6b_5fe4e6")
    if a is None or b is None:
        pytest.skip("golden clips not fetched")
    r = run("transition", {"a": a, "b": b}, {"kind": "whip", "at": 0.4, "dur": "6f", "width": 180, "height": 320, "duration": 1.0})
    assert r.metrics["peak_speed_px"] > 100
    r = run("split", {"v1": a, "v2": b}, {"layout": "2v", "width": 180, "height": 320, "duration": 0.6,
                                          "panels": [{"items": [{"clip": "v1"}]}, {"items": [{"clip": "v2", "focus": "auto"}]}]})
    assert r.metrics["border_wobble_px"] == 0
