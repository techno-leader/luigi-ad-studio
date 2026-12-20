"""P3 of the editing engine: track, depth and composite. No model runs here except the `ml` tests at the end; the
OpenCV and Depth Anything workers' numpy helpers are tested directly, composite runs end to end (it has no model)."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import CapabilityError, LicenceBlocked, licences, run
from luigi.edit import backends as B
from luigi.edit import imgops as ops
from luigi.edit.caps import composite as C
from luigi.edit.caps import depth as D
from luigi.edit.caps import track as T
from luigi.edit.registry import all_caps, get
from luigi.edit.videoio import Layer, Writer, decode, to_alpha
from luigi.media import ffmpeg

ML = Path(__file__).resolve().parent.parent / "luigi" / "edit" / "ml"


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ML / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tw():
    return load("track_cv")


@pytest.fixture(scope="module")
def dw():
    return load("depth_da2")


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def video(path: Path, frames: list[np.ndarray], fps: int = 10, kind: str = "h264") -> Path:
    h, w = frames[0].shape[:2]
    with Writer(path, w, h, fps, kind) as wr:
        for f in frames:
            wr.write(f)
    return path


# ---------------------------------------------------------------- registry, contract, licences
def test_p3_caps_registered_with_clean_models():
    caps = all_caps()
    for name in ("track", "depth", "composite"):
        assert name in caps
    assert get("track").backends == (B.LOCAL_CPU,)
    assert get("depth").backends == B.ML_LOCAL
    assert get("composite").backends == (B.LOCAL,)
    for name, params in (("track", {"quad": [[0, 0], [9, 0], [9, 9], [0, 9]]}), ("depth", {}), ("composite", {"layers": [{"text": "A"}]})):
        cap = get(name)
        p = cap.validate(params)
        for b in cap.backends:
            assert "R&D" not in licences.check(cap.models(b, p), "client")


def test_p3_licence_entries():
    for m in ("facebook/cotracker3", "depth-anything/Depth-Anything-V2-Base-hf", "depth-anything/Depth-Anything-V2-Large-hf",
              "depth-anything/Video-Depth-Anything-Large", "apple/DepthPro-hf"):
        with pytest.raises(LicenceBlocked):
            licences.check([m], "client")
        assert licences.check([m], "rd").startswith("R&D ONLY")
    licences.check(["depth-anything/Depth-Anything-V2-Small-hf", "depth-anything/Video-Depth-Anything-Small", "opencv/opencv", "luigi/composite"], "client")
    assert set(D.REVISIONS) == set(D.MODELS.values())
    assert all(len(r) == 40 for r in D.REVISIONS.values())  # exact commits (bandit B615)


def test_optional_inputs(tmp_path, cache):
    plate = video(tmp_path / "plate.mp4", [np.full((32, 32, 3), 60, np.uint8)] * 2)
    with pytest.raises(CapabilityError, match="unexpected"):
        run("composite", {"plate": plate, "l9": plate}, {"layers": [{"text": "A"}], "width": 32, "height": 32}, cache_root=cache)
    with pytest.raises(CapabilityError, match="missing"):
        run("composite", {"l1": plate}, {"layers": [{"src": "l1"}]}, cache_root=cache)
    with pytest.raises(CapabilityError, match="not given"):
        run("composite", {"plate": plate}, {"layers": [{"src": "l2"}], "width": 32, "height": 32, "strip": 0}, cache_root=cache)


def test_cli_list_shows_optional_inputs(capsys):
    from luigi.edit.cli import cmd_list

    cmd_list(None)
    out = capsys.readouterr().out
    assert "inputs: plate, l1?, l2?, l3?, l4?, holdout?, depth?" in out
    assert "inputs: src, graphic?" in out


# ---------------------------------------------------------------- track: parameters and worker maths
def test_track_rejects_bad_values():
    cap = get("track")
    q = [[0, 0], [10, 0], [10, 10], [0, 10]]
    for bad in ({"mode": "warp"}, {"mode": "planar"}, {"mode": "planar", "quad": [[0, 0], [1, 1]]}, {"mode": "points"},
                {"mode": "points", "points": [[1, 2, 3]]}, {"quad": q, "smooth": 99}, {"quad": q, "fps": 0}, {"quad": q, "start": 2, "end": 1},
                {"quad": q, "pin_quad": [[0, 0]]}, {"quad": q, "labels": [1]}, {"quad": q, "callout": {"size": 10}}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)
    cap.validate({"mode": "stabilise"})
    cap.validate({"mode": "points", "points": [[5, 5]], "labels": ["Cold-pressed"]})


def test_track_homography_helpers(tw):
    src = [[0, 0], [100, 0], [100, 50], [0, 50]]
    dst = [[10, 5], [120, 12], [115, 70], [5, 60]]
    H = tw.quad_h(src, dst)
    assert np.allclose(tw.apply_h(H, src), dst, atol=1e-6)
    assert np.allclose(tw.apply_h(np.eye(3), dst), dst)
    sq = tw.shrink_quad(src, 0.1)
    assert np.allclose(sq.mean(axis=0), [50, 25]) and sq[1, 0] == pytest.approx(95)
    assert tw.square([10, 20], 5) == [[5, 15], [15, 15], [15, 25], [5, 25]]


def test_track_smoothing_keeps_lines_and_calms_noise(tw):
    line = np.linspace(0, 100, 40)
    assert np.allclose(tw.gauss_smooth(line, 2)[5:-5], line[5:-5], atol=1e-6)  # a steady move is kept
    rng = np.random.default_rng(1)
    noisy = line + rng.normal(0, 2, 40)
    assert np.diff(tw.gauss_smooth(noisy, 2), 2).std() < 0.3 * np.diff(noisy, 2).std()
    w = np.ones(40)
    w[20] = 0.0
    spike = line.copy()
    spike[20] += 50  # a frame with no confidence barely pulls the path
    assert abs(tw.gauss_smooth(spike, 2, weights=w)[20] - line[20]) < 1.0
    assert tw.gauss_smooth(line, 0).tolist() == line.tolist()


def test_track_stabilise_maths(tw):
    A = tw.similarity_matrix([12.0, -4.0, 0.05, np.log(1.1)])
    assert np.allclose(tw.similarity_params(A), [12.0, -4.0, 0.05, np.log(1.1)])
    eye = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    assert np.allclose(tw.compose(A, eye), A)
    assert tw.stab_zoom([eye, eye], 100, 200, 1.3) == 1.0
    shifted = np.array([[1.0, 0, 8], [0, 1.0, 0]])
    z = tw.stab_zoom([eye, shifted], 100, 200, 1.3)
    assert 1.1 < z <= 1.3  # 8 px of 100 wide needs about 1.16
    assert tw.stab_zoom([np.array([[1.0, 0, 60], [0, 1.0, 0]])], 100, 200, 1.25) == 1.25  # capped


def test_track_jitter_and_drawing(tmp_path):
    assert T.jitter(np.c_[np.arange(10.0), np.zeros(10)]) == 0.0
    assert T.jitter(np.array([[0, 0], [5, 0], [0, 0], [5, 0]], float)) > 4
    f = tmp_path / "f.jpg"
    Image.new("RGB", (200, 300), (80, 80, 80)).save(f)
    v = T.draw_track(f, "planar", 0.9, corners=[[20, 60], [150, 60], [150, 200], [20, 200]], pin=[[40, 80], [120, 80], [120, 160], [40, 160]])
    assert v.shape == (300, 200, 3) and (v[60, 80] != 80).any()


def test_callout_layer_eases_in_and_stays_inside():
    style = get("track").defaults["callout"]
    a0 = T.callout_layer(400, 700, [[380, 350]], ["Cold-pressed"], 0.0, style)
    a1 = T.callout_layer(400, 700, [[380, 350]], ["Cold-pressed"], 1.0, style)
    assert a0[..., 3].max() == 0 and a1[..., 3].max() == 255
    xs = np.flatnonzero(a1[..., 3].max(axis=0))
    assert xs.min() < 380 - 100  # the leader flipped left: the point sits at the right edge
    assert T.alpha_over(np.zeros((700, 400, 3), np.uint8), a1).max() == 255
    assert T.callout_layer(400, 700, [[380, 350]], ["x"], 1.0, style, vis=[0.0])[..., 3].max() == 0


def test_callout_visibility_fades_when_lost():
    conf = np.array([[0.9], [0.9], [0.0], [0.0], [0.0], [0.9], [0.9]])
    v = T.visibility(conf, fps=4, ramp=0.5)[:, 0]  # two frames to fade
    assert v.tolist() == [1.0, 1.0, 0.5, 0.0, 0.0, 0.5, 1.0]


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="OpenCV lives in the ML environment")
def test_track_region_recovers_a_known_homography(tw):
    import cv2

    rng = np.random.default_rng(3)
    tex = (rng.random((240, 240)) * 255).astype(np.uint8)
    tex = cv2.GaussianBlur(cv2.resize(tex, (240, 240), interpolation=cv2.INTER_NEAREST), (5, 5), 1.2)
    quad = np.array([[60, 60], [180, 60], [180, 180], [60, 180]], float)
    gray, truth = [], []
    for t in range(8):
        dst = quad + np.array([[2 * t, t], [2.5 * t, 0.5 * t], [2 * t, 1.5 * t], [1.5 * t, t]])
        H = tw.quad_h(quad, dst)
        gray.append(cv2.warpPerspective(tex, H, (240, 240), borderMode=cv2.BORDER_REFLECT))
        truth.append(dst)
    job = {"features": 400, "quality": 0.005, "min_distance": 5, "win": 21, "levels": 3, "fb_max": 1.5, "ransac": 2.0, "refine": True}
    Hs, conf, nf = tw.track_region(cv2, gray, 0, quad, job, "homography")
    err = max(np.abs(tw.apply_h(h, quad) - d).max() for h, d in zip(Hs, truth, strict=True))
    assert err < 1.0 and min(conf) > 0.5 and nf > 20


# ---------------------------------------------------------------- depth: worker filter, layers, parallax
def test_depth_scale_shift_fit_and_filter(dw):
    rng = np.random.default_rng(0)
    ref = rng.random((40, 60)).astype(np.float32)
    s, b = dw.fit_scale_shift(2.0 * ref + 0.5, ref)
    assert s == pytest.approx(0.5, abs=1e-3) and b == pytest.approx(-0.25, abs=1e-3)
    frames = np.stack([(1 + 0.2 * np.sin(t)) * ref + 0.1 * t + rng.normal(0, 0.01, ref.shape) for t in range(12)]).astype(np.float32)
    out, raw_f, f = dw.stabilise(frames, 0.6)
    assert out.min() >= 0 and out.max() <= 1 and out.shape == frames.shape
    assert np.mean(f[1:]) < 0.5 * np.mean(raw_f[1:])  # scale and offset drift removed
    assert raw_f[0] == 0.0 and len(f) == 12


def test_depth_params():
    cap = get("depth")
    for bad in ({"model": "large"}, {"parallax": {"move": "spin"}}, {"parallax": {"move": "push"}, "layers": 1}, {"parallax": {"seconds": 60}},
                {"temporal": 1.0}, {"layers": 9}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)
    p = cap.validate({"parallax": {"move": "push", "seconds": 2}})
    assert cap.models(B.LOCAL_MPS, p) == ["depth-anything/Depth-Anything-V2-Small-hf"]


def test_depth_thresholds_split_a_bimodal_scene():
    d = np.r_[np.full(500, 0.2), np.full(300, 0.8)] + np.random.default_rng(1).normal(0, 0.02, 800)
    (cut,) = D.thresholds(d.clip(0, 1), 2)
    assert 0.3 < cut < 0.7
    cuts = D.thresholds(np.r_[np.full(300, 0.1), np.full(300, 0.5), np.full(300, 0.9)], 3)
    assert len(cuts) == 2 and 0.1 < cuts[0] < 0.5 < cuts[1] < 0.9
    assert D.thresholds(d, 1) == []


def test_depth_layers_cover_and_extend():
    h, w = 60, 80
    d = np.full((h, w), 0.2, np.float32)
    d[20:40, 30:50] = 0.9  # a near box
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 0] = 200
    rgb[20:40, 30:50] = (0, 0, 220)
    layers = D.split_layers(rgb, d, [0.5], feather=0.0, margin=6)
    far, near = layers
    assert (far[..., 3] == 1).all()  # the farthest layer covers the frame
    assert far[30, 40, 0] > 150 and far[30, 40, 2] < 60  # behind the box: filled from the far colour, not the box
    assert near[30, 40, 3] == pytest.approx(1.0) and near[5, 5, 3] == 0.0
    maps = D.layer_depth_maps(d, [0.5])
    assert maps[1][30, 40] == pytest.approx(0.9) and maps[0][30, 40] == pytest.approx(0.2, abs=0.02)


def test_depth_moves_and_overscan():
    for move in D.MOVES:
        s0, x0 = D.move_at(move, 0.0, 0.8, 0.8, 1.0, 1000)
        s1, x1 = D.move_at(move, 1.0, 0.8, 0.8, 1.0, 1000)
        assert s1 >= s0
    _, near = D.move_at("pan", 1.0, 0.9, 0.9, 1.0, 1000)
    _, far = D.move_at("pan", 1.0, 0.1, 0.9, 1.0, 1000)
    assert near > far > 0  # near layers slide further
    _, xf = D.move_at("orbit", 1.0, 0.9, 0.9, 1.0, 1000)
    assert xf == 0.0  # the focus layer stays put
    assert D.overscan([0.1, 0.5, 0.9], "orbit", 1.0, 1000) > 1.0
    img = np.random.default_rng(0).random((20, 30, 4)).astype(np.float32)
    yy, xx = np.mgrid[0:20, 0:30].astype(np.float32)
    assert np.allclose(D.sample(img, xx, yy), img, atol=1e-5)


def test_depth_parallax_render_moves_the_background():
    h, w = 40, 60
    d = np.full((h, w), 0.1, np.float32)
    d[15:30, 25:40] = 0.9
    rgb = (np.random.default_rng(2).random((h, w, 3)) * 255).astype(np.float32)
    cuts = D.thresholds(d, 2)
    layers = D.split_layers(rgb, d, cuts, 1.0, 8)
    depths = D.layer_depths(d, cuts)
    frames = list(D.render_parallax(layers, D.layer_depth_maps(d, cuts), depths, "orbit", 1.0, 3, w, h, D.overscan(depths, "orbit", 1.0, w)))
    assert len(frames) == 3 and frames[0].shape == (h, w, 3)
    assert np.abs(frames[0][:10].astype(int) - frames[2][:10]).mean() > 3  # the far wall swung past


# ---------------------------------------------------------------- composite: maths
def test_blend_modes():
    b, f = np.array([0.25]), np.array([0.5])
    assert C.blend("normal", b, f) == 0.5
    assert C.blend("multiply", b, f) == 0.125
    assert C.blend("screen", b, f) == pytest.approx(0.625)
    assert C.blend("add", b, np.array([0.9])) == 1.0
    assert C.blend("overlay", b, f) == pytest.approx(0.25)
    assert C.blend("lighten", b, f) == 0.5 and C.blend("darken", b, f) == 0.25
    assert C.blend("soft_light", b, np.array([0.5])) == pytest.approx(0.25)  # 50% grey leaves soft light unchanged
    with pytest.raises(CapabilityError):
        C.blend("dissolve", b, f)
    base = np.zeros((2, 2, 3))
    out = C.over(base, np.ones((2, 2, 3)), np.array([[0.0, 0.5], [1.0, 1.0]]))
    assert out[0, 0, 0] == 0 and out[0, 1, 0] == 0.5 and out[1, 0, 0] == 1


def test_light_wrap_and_despill_and_shade():
    h, w = 40, 40
    a = np.zeros((h, w), np.float32)
    a[10:30, 10:30] = 1
    rgb = np.full((h, w, 3), 0.2, np.float32)
    bright = np.ones((h, w, 3), np.float32)
    wrapped = C.light_wrap(rgb, a, bright, 0.8, 8)
    assert wrapped[10, 20, 0] > wrapped[20, 20, 0] + 0.05  # the edge picks up the light, the middle hardly
    assert np.array_equal(C.light_wrap(rgb, a, bright, 0.0, 8), rgb)
    soft = a.copy()
    soft[9, 10:30] = 0.3  # a soft edge row carrying green from the old background
    col = rgb.copy()
    col[9, 10:30] = (0.1, 0.9, 0.1)
    clean = C.despill_edges(col, soft, 1.0)
    assert clean[9, 20, 1] < 0.6 and clean[20, 20, 1] == pytest.approx(0.2)
    plate = np.full((h, w, 3), 0.5, np.float32)
    plate[:, 20:] = 1.0
    shaded = C.shade_from(np.full((h, w, 3), 0.5, np.float32), a, plate, 1.0)
    assert shaded[20, 12, 0] < shaded[20, 27, 0]


def test_grain_and_sharpness_measures():
    rng = np.random.default_rng(5)
    flat = np.full((120, 120, 3), 0.5, np.float32)
    noisy = flat + rng.normal(0, 0.02, (120, 120, 1)).astype(np.float32)
    assert C.grain_level(flat) < 1e-4 < C.grain_level(noisy)
    g = C.grain_field(120, 120, 0.02, 1)
    assert g.std() == pytest.approx(0.02, rel=0.05)
    step = np.zeros((60, 120, 3), np.float32)
    step[:, 60:] = 1.0
    assert C.edge_sigma(step) < 0.15
    assert C.edge_sigma(ops.gauss_fine(step, 1.5)) == pytest.approx(1.5, abs=0.15)
    assert C.edge_sigma(ops.gauss_fine(step, 0.8)) == pytest.approx(0.8, abs=0.15)
    blur, before, after = C.match_sharpness(step, np.ones((60, 120), bool), 1.2)
    assert before < 0.15 and blur == pytest.approx(1.2, abs=0.02) and after == pytest.approx(1.2, abs=0.15)
    assert C.match_sharpness(ops.gauss_fine(step, 2.0), np.ones((60, 120), bool), 1.0)[0] == 0.0  # never sharpened


def test_text_layer_and_fades():
    spec = {**C.LAYER, "text": "GLOW", "size": 40, "x": 100, "y": 50}
    a = C.text_layer(spec, 200, 100)
    assert a.shape == (100, 200, 4) and a[..., 3].max() == 1.0
    ys, xs = np.nonzero(a[..., 3])
    assert abs((xs.min() + xs.max()) / 2 - 100) < 6
    tracked = C.text_layer({**spec, "tracking": 20}, 200, 100)
    assert np.ptp(np.nonzero(tracked[..., 3])[1]) > np.ptp(xs)
    f = {**C.LAYER, "in": 1.0, "out": 3.0, "fade": 0.5}
    assert [C.fade_at(t, f) for t in (0.5, 1.0, 1.25, 2.0, 2.75, 3.0)] == [0.0, 0.0, 0.5, 1.0, 0.5, 0.0]


def test_composite_rejects_bad_layers():
    cap = get("composite")
    for bad in ({"layers": []}, {"layers": [{"src": "l1", "text": "x"}]}, {"layers": [{}]}, {"layers": [{"src": "l7"}]},
                {"layers": [{"text": "x", "blend": "hue"}]}, {"layers": [{"text": "x", "z": 2}]}, {"layers": [{"text": "x", "colour": [1, 2, 3]}]},
                {"layers": [{"text": "x", "opacity": 3}]}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


# ---------------------------------------------------------------- composite: end to end (no model)
def test_composite_end_to_end(tmp_path, cache):
    w, h, n = 64, 96, 4
    plate = video(tmp_path / "plate.mp4", [np.full((h, w, 3), (40 + 20 * t, 90, 140), np.uint8) for t in range(n)], fps=10)
    lay = np.zeros((h, w, 4), np.uint8)
    lay[20:70, 10:54] = (250, 250, 250, 255)
    Image.fromarray(lay, "RGBA").save(tmp_path / "card.png")
    hold = np.zeros((h, w, 3), np.uint8)
    hold[:, :32] = 255  # the subject covers the left half
    holdout = video(tmp_path / "mask.mp4", [hold] * n, fps=10)
    disp = np.zeros((n, h // 2, w // 2), np.float16)
    disp[:, :, :] = 0.2
    disp[:, :24] = 0.9  # the top quarter is near
    np.savez(tmp_path / "depth.npz", disparity=disp)
    params = {"width": w, "height": h, "fps": 10, "strip": 2, "master": True,
              "layers": [{"src": "l1", "behind": True, "z": 0.5, "grain": True, "sharpness": True, "light_wrap": 0.3, "despill": 0.5, "shade": 0.3}]}
    r = run("composite", {"plate": plate, "l1": tmp_path / "card.png", "holdout": holdout, "depth": tmp_path / "depth.npz"}, params, cache_root=cache)
    for k in ("composite", "master", "qc_video", "strip", "qc_sheet"):
        assert Path(r.files[k]).exists(), k
    out = decode(r.files["composite"], w, h, 0, "rgb24")
    assert len(out) == n and r.metrics["frames"] == n
    f = out[1].astype(int)
    assert f[40, 45].mean() > 200  # the card shows on the right, away from the subject
    assert f[30, 15].mean() < 150  # hidden where the subject is matted and nearer than the plane (top left)...
    assert f[60, 15].mean() > 200  # ...but over the matted part that is farther than the plane
    params2 = dict(params, layers=[{"src": "l1", "behind": True, "z": 0.95}])
    f2 = decode(run("composite", {"plate": plate, "l1": tmp_path / "card.png", "holdout": holdout, "depth": tmp_path / "depth.npz"}, params2,
                    cache_root=cache).files["composite"], w, h, 0, "rgb24")[1].astype(int)
    assert f2[30, 15].mean() > 200  # with the plane nearer than everything, the subject no longer covers the card
    assert "layer0_grain_before" in r.metrics and "plate_edge_sigma" in r.metrics


def test_composite_text_over_plate(tmp_path, cache):
    plate = video(tmp_path / "p.mp4", [np.full((96, 64, 3), 30, np.uint8)] * 3, fps=10)
    r = run("composite", {"plate": plate}, {"width": 64, "height": 96, "fps": 10, "strip": 0,
                                           "layers": [{"text": "A", "size": 40, "x": 32, "y": 48, "blend": "screen", "fade": 0.1}]}, cache_root=cache)
    out = decode(r.files["composite"], 64, 96, 0, "rgb24")
    assert out[0].max() < 60 < out[2].max()  # faded in after frame 0
    assert "strip" not in r.files


# ---------------------------------------------------------------- frames in and out
def test_layer_streams_alpha_and_holds_the_last_frame(tmp_path):
    frames = []
    for t in range(3):
        a = np.zeros((32, 48, 4), np.uint8)
        a[..., 0] = 80 * t
        a[:, : 16 * (t + 1), 3] = 255
        frames.append(a)
    p = video(tmp_path / "a.mov", frames, fps=10, kind="prores4444")
    lay = Layer(p, 48, 32, 10)
    assert lay.has_alpha
    assert lay.frame(0)[0, 20, 3] == 0 and lay.frame(1)[0, 20, 3] == 255
    assert abs(int(lay.frame(2)[0, 0, 0]) - 160) < 6 and lay.frame(9)[0, 0, 0] == lay.frame(2)[0, 0, 0]
    lay.close()
    m = to_alpha(np.dstack([np.full((4, 4, 3), 255, np.uint8), np.full((4, 4), 255, np.uint8)]), False)
    assert m.max() == 1.0
    Image.new("RGBA", (10, 20), (255, 0, 0, 128)).save(tmp_path / "s.png")
    st = Layer(tmp_path / "s.png", 20, 20, 10)
    assert st.frame(5).shape == (20, 20, 4) and st.has_alpha


def test_imgops():
    m = np.zeros((20, 20), bool)
    m[10, 10] = True
    assert ops.dilate(m, 2).sum() == 25 and ops.erode(ops.dilate(m, 2), 2).sum() == 1
    a = np.random.default_rng(0).random((30, 30)).astype(np.float32)
    assert ops.gauss(a, 2).std() < a.std() and np.allclose(ops.gauss(a, 0.2), a)
    assert ops.box(np.ones((5, 7, 3)), 2).shape == (5, 7, 3) and np.allclose(ops.box(np.ones((5, 7)), 3), 1)
    rgb = np.zeros((16, 16, 3), np.float32)
    rgb[:, :8] = 1.0
    known = np.zeros((16, 16), bool)
    known[:, :4] = True
    known[:, 12:] = True
    rgb[:, 12:] = 0.0
    f = ops.fill(rgb, known)
    assert f[5, 1, 0] == 1.0 and f[5, 14, 0] == 0.0 and 0.0 < f[5, 8, 0] < 1.0
    assert ops.resize(np.ones((10, 20), np.float32), 5, 4).shape == (4, 5)
    assert ops.colormap(np.array([0.0, 1.0])).shape == (2, 3)
    assert ops.smoothstep(0, 1, 0.5) == pytest.approx(0.5)


def test_ffmpeg_present():
    assert ffmpeg.exe()


# ---------------------------------------------------------------- the real workers (ML environment)
def _ml():
    if os.environ.get("LUIGI_ML") != "1":
        pytest.skip("set LUIGI_ML=1 to run the ML environment")


@pytest.mark.ml
def test_track_planar_on_a_synthetic_shot(tmp_path, cache):
    _ml()
    rng = np.random.default_rng(4)
    w, h = 160, 240
    tex = np.kron(rng.integers(0, 255, (h // 8, w // 8)), np.ones((8, 8))).astype(np.uint8)
    frames = [np.repeat(np.roll(np.roll(tex, 2 * t, axis=1), t, axis=0)[..., None], 3, 2) for t in range(10)]
    src = video(tmp_path / "s.mp4", frames, fps=10)
    Image.new("RGBA", (40, 40), (255, 200, 0, 255)).save(tmp_path / "g.png")
    r = run("track", {"src": src, "graphic": tmp_path / "g.png"}, {"mode": "planar", "fps": 10, "width": w, "height": h,
                                                                   "quad": [[40, 60], [120, 60], [120, 180], [40, 180]]}, cache_root=cache)
    doc = json.loads(Path(r.files["summary"]).read_text())
    c = np.array(doc["corners"])
    assert np.allclose(c[9] - c[0], [[18, 9]] * 4, atol=1.5)
    for k in ("pinned", "preview", "qc_video", "strip"):
        assert Path(r.files[k]).exists()


@pytest.mark.ml
@pytest.mark.golden
def test_depth_on_golden_clip(cache):
    _ml()
    from luigi.edit import golden

    p = golden.path("ai_kling_s3")
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("depth", {"src": p}, {"end": 0.5, "fps": 10, "width": 270, "height": 480, "parallax": {"seconds": 1}}, cache_root=cache)
    z = np.load(r.files["depth"])["disparity"]
    assert z.shape[0] == 5 and 0 <= float(z.min()) and float(z.max()) <= 1
    assert r.metrics["flicker"] <= r.metrics["flicker_raw"] + 1e-6
    assert Path(r.files["parallax"]).exists() and len(list(Path(r.files["layers"]).glob("L*.png"))) == 3


def test_depth_snap_pulls_soft_edges_onto_the_picture():
    h, w = 40, 80
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[:, 40:] = 255  # the object's real edge is at x = 40
    soft = np.clip((np.arange(w, dtype=np.float32) - 30) / 20, 0, 1)[None].repeat(h, 0)  # the model's soft ramp, 30..50
    snapped = D.snap(rgb, soft, r=6, eps=1e-4)
    assert abs(snapped[20, 36] - snapped[20, 30]) < abs(soft[20, 36] - soft[20, 30])  # flatter on each side...
    assert snapped[20, 41] - snapped[20, 38] > soft[20, 41] - soft[20, 38]  # ...and a steeper step at the real edge
    assert np.array_equal(D.snap(rgb, soft, r=0), soft)


def test_depth_layer_seam_keeps_real_colour_on_a_continuous_surface():
    h, w = 20, 60
    d = np.tile(np.linspace(0.2, 0.8, w, dtype=np.float32), (h, 1))  # one slanted surface running across the cut
    rgb = np.zeros((h, w, 3), np.float32)
    rgb[..., 1] = np.linspace(0, 255, w)
    far, near = D.split_layers(rgb, d, [0.5], feather=0.0, margin=10)
    x = int(np.argmax(d[0] >= 0.5)) + 1  # just past the cut, inside the near layer
    assert far[5, x, 1] == pytest.approx(rgb[5, x, 1])  # the far layer carries the real colour under the seam


def test_depth_layer_extends_only_where_it_is_behind():
    h, w = 40, 90
    d = np.full((h, w), 0.1, np.float32)  # far wall
    d[:, :30] = 0.5  # a mid-depth arm on the left
    d[10:30, 25:60] = 0.9  # a near hand over the arm's end and over the wall
    rgb = np.zeros((h, w, 3), np.float32)
    far, mid, near = D.split_layers(rgb, d, [0.3, 0.7], feather=0.0, margin=40)
    assert mid[20, 28, 3] > 0.9  # under the hand next to the arm: the arm continues
    assert mid[20, 56, 3] == 0.0  # under the hand's far end, next to the wall: the wall is behind, not the arm


# ---------------------------------------------------------------- P3 rework: subject lift, label mesh, relight
from luigi.edit.caps import lift as LF  # noqa: E402


def test_lift_registered_params_and_licence():
    cap = get("lift")
    assert cap.inputs == ("src", "matte") and cap.optional == ("depth",)
    assert cap.models(B.LOCAL_MPS, cap.validate({})) == ["advimman/big-lama"]
    licences.check(["advimman/big-lama"], "client")
    assert len(LF.CHECKPOINT["sha256"]) == 64
    for bad in ({"move": "spin"}, {"grow": -1}, {"amount": 9}, {"seconds": 0.1}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


def test_lift_moves():
    p0, p1 = LF.move_at("push", 0.0, 1.0, 1000), LF.move_at("push", 1.0, 1.0, 1000)
    assert p0["s_sub"] == 1.0 and p1["s_sub"] > p1["s_bg"] > 1.0  # the subject comes forward faster than the room
    o0, o1 = LF.move_at("orbit", 0.0, 1.0, 1000), LF.move_at("orbit", 1.0, 1.0, 1000)
    assert o0["x_bg"] == -o1["x_bg"] and abs(o1["x_sub"]) < abs(o1["x_bg"])
    assert LF.overscan("orbit", 1.0, 1000) > 1.07 and LF.overscan("push", 1.0, 1000) < 1.01
    a = np.zeros((20, 30), np.float32)
    a[5:15, 10:20] = 1
    assert not LF.touches_sides(a)
    a[8:12, 0:10] = 1
    assert LF.touches_sides(a)


def test_lift_render_keeps_the_subject_edge_and_shows_the_fill():
    h, w = 60, 40
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 2] = 200  # filled background: blue
    sub = np.zeros((h, w, 4), np.float32)
    sub[20:60, 12:28, :3] = (250, 40, 40)
    sub[20:60, 12:28, 3] = 1.0  # a red subject standing on the bottom edge
    frames = list(LF.render(sub, bg, {"move": "push", "amount": 2.0, "bg_blur": 0, "depth_push": 0}, 3))
    assert len(frames) == 3 and frames[0][40, 20, 0] > 240 and frames[0][5, 5, 2] > 190
    last = frames[-1]
    assert last[h - 3, 20, 0] > 240  # the subject stays on the bottom edge as it grows (anchored at the bottom)
    assert (last[:, :, 0] > 200).sum() > (frames[0][:, :, 0] > 200).sum()  # and it grows


def test_track_grid_mesh_and_bend(tw):
    q = [[0, 0], [90, 0], [90, 60], [0, 60]]
    cells, grid = tw.grid_cells(q, 2, 3)
    assert len(cells) == 6 and grid.shape == (3, 4, 2) and np.allclose(grid[1, 1], [30, 30])
    shift = np.array([[1.0, 0, 5], [0, 1.0, -2], [0, 0, 1.0]])
    mesh = tw.mesh_points([[shift, shift]] * 6, grid, 2, 3)
    assert mesh.shape == (2, 3, 4, 2) and np.allclose(mesh[1] - grid, [5, -2])
    flat, bent = tw.bend_columns(100, 0), tw.bend_columns(100, 40)
    assert np.allclose(flat, np.arange(100))
    assert abs(bent[50] - 50) < 1
    assert np.diff(bent)[0] > np.diff(bent)[49]  # columns crowd together towards the sides
    g = tw.grow_quad(q, 5)
    assert g[0][0] < 0 and g[2][0] > 90


def test_relight_and_levels():
    h, w = 80, 80
    a = np.zeros((h, w), np.float32)
    a[10:70, 10:70] = 1
    plate = np.full((h, w, 3), 40.0, np.float32)
    plate[:, 40:] = 80.0  # light falls off to the left of the old print
    plate[30:33, 15:65] = 250.0  # a thin line of old text: must not print through
    rgb = np.full((h, w, 3), 0.5, np.float32)
    out = C.relight(rgb, a, plate, 1.0, 3, 12, 0.0)
    assert out[50, 20, 0] < out[50, 60, 0]  # the falloff carries over
    assert abs(out[31, 30, 0] - out[50, 30, 0]) < 0.08  # the old text does not
    hl = C.relight(rgb, a, plate, 0.0, 3, 12, 1.0)
    assert hl[50, 65, 0] >= rgb[50, 65, 0]  # highlights only ever brighten
    leveled, (black, white) = C.levels(np.stack([np.zeros((h, w)), np.ones((h, w)), np.zeros((h, w))], 2).astype(np.float32), a, plate)
    assert black[0] == pytest.approx(40 / 255, abs=0.01) and white[0] > 0.9
    assert np.allclose(C.relight(rgb, a, plate, 0.0, 3, 12, 0.0), rgb)
    assert C.opened(np.zeros((10, 10), np.float32), 2).shape == (10, 10)


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="OpenCV lives in the ML environment")
def test_ecc_pulls_a_wrong_homography_back_onto_the_panel(tw):
    import cv2

    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur((rng.random((240, 240)) * 255).astype(np.uint8), (7, 7), 1.5)
    quad = np.array([[70, 70], [170, 70], [170, 170], [70, 170]], float)
    truth = tw.quad_h(quad, quad + [[6, 3], [8, 2], [7, 5], [5, 4]])
    gray = [tex, cv2.warpPerspective(tex, truth, (240, 240), borderMode=cv2.BORDER_REFLECT)]
    wrong = tw.quad_h(quad, quad + [[9, 6], [11, 0], [4, 8], [2, 6]])  # 3 px off at every corner
    Hs, cc, changed = tw.ecc_refine(cv2, gray, 0, quad, [np.eye(3), wrong])
    assert changed == 1 and cc[1] > 0.9
    assert np.abs(tw.apply_h(Hs[1], quad) - tw.apply_h(truth, quad)).max() < 0.5
