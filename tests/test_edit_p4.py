"""P4 of the editing engine: colour and time. The colour science, the .cube files, the time map and the virtual camera are
tested directly; both capabilities run end to end on synthetic clips on the local backend (no model). The `ml` tests at
the end run RIFE and the golden-clip gate in the ML environment."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import CapabilityError, licences, run
from luigi.edit import backends as B
from luigi.edit.caps import colour as C
from luigi.edit.caps import retime as T
from luigi.edit.registry import all_caps, get
from luigi.edit.videoio import Writer, decode

ML = Path(__file__).resolve().parent.parent / "luigi" / "edit" / "ml"


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def video(path: Path, frames: list[np.ndarray], fps: int = 10) -> Path:
    h, w = frames[0].shape[:2]
    with Writer(path, w, h, fps) as wr:
        for f in frames:
            wr.write(f)
    return path


def scene(w=96, h=160, cast=(1.0, 1.0, 1.0), shift=0):
    """A grey wall, a skin-coloured disc and a blue block, under a light of the given RGB cast."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 150.0)
    img[(xx - 48 - shift) ** 2 + (yy - 50) ** 2 < 22 ** 2] = (200, 150, 125)
    img[110:150, 10 + shift:40 + shift] = (40, 70, 160)
    img[5:20, 60:90] = (230, 230, 230)
    return np.clip(img * np.asarray(cast), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- registry and licences
def test_p4_caps_registered_with_clean_models():
    caps = all_caps()
    assert "colour" in caps and "time" in caps
    for name in ("colour", "time"):
        cap = get(name)
        assert B.LOCAL in cap.backends and cap.backends[0] == B.LOCAL_CUDA
        for be in cap.backends:
            licences.check(cap.models(be, cap.validate({})), "client")
    assert get("colour").optional == ("hero", "lut", "mask", "hero_mask", "skin_mask")  # P7 skin matte
    assert get("time").optional == ("music", "target", "target2")  # P7 target mattes
    assert T.RIFE in get("time").models(B.LOCAL_MPS, get("time").validate({}))
    assert T.RIFE not in get("time").models(B.LOCAL, get("time").validate({"interp": "blend"}))


def test_p4_licence_entries():
    reg = licences.registry()
    assert reg["hzwer/Practical-RIFE-v4.25"]["status"] == "ok" and "MIT" in reg["hzwer/Practical-RIFE-v4.25"]["licence"]
    assert reg["hahnec/color-matcher"]["status"] == "gpl"
    for k in ("luigi/colour-transfer", "luigi/frame-blend", "luigi/virtual-camera"):
        assert reg[k]["status"] == "ok"


def test_params_are_checked():
    with pytest.raises(CapabilityError, match="method"):
        get("colour").validate({"method": "magic"})
    with pytest.raises(CapabilityError, match="skin_correct"):
        get("colour").validate({"skin_correct": 2})
    with pytest.raises(CapabilityError, match="interp"):
        get("time").validate({"interp": "dain"})
    with pytest.raises(CapabilityError, match="aspect"):
        get("time").validate({"aspect": "2:1"})
    with pytest.raises(CapabilityError, match="key"):
        get("time").validate({"keys": [{"at": 1}]})
    with pytest.raises(CapabilityError, match="hold"):
        get("time").validate({"holds": [{"at": 1, "seconds": 0}]})
    with pytest.raises(CapabilityError, match="camera"):
        get("time").validate({"camera": "drone"})


# ---------------------------------------------------------------- colour science
def test_lab_round_trip_and_vectorscope_angles():
    rng = np.random.default_rng(1)
    rgb = rng.uniform(0.02, 0.98, (500, 3))
    assert np.abs(C.lab_to_rgb(C.rgb_to_lab(rgb)) - rgb).max() < 1e-6
    assert C.rgb_to_lab(np.ones(3))[0] == pytest.approx(100, abs=1e-3)
    y, cb, cr = C.ycbcr(np.array([1.0, 0, 0]))
    assert C.hue_deg(cb, cr) == pytest.approx(102.9, abs=0.3)  # red on a Rec.709 vectorscope
    y, cb, cr = C.ycbcr(np.array([0.8, 0.6, 0.5]))
    assert 115 < C.hue_deg(cb, cr) < 130  # a typical skin tone sits near the skin line
    assert np.allclose(C.from_ycbcr(*C.ycbcr(rgb)), rgb)
    assert C.wrap(350) == pytest.approx(-10) and C.wrap(-190) == pytest.approx(170)


def test_monotone_curve_passes_its_knots_and_never_turns_back():
    f = C.monotone([0, 30, 70, 100], [0, 20, 80, 100])
    x = np.linspace(0, 100, 1001)
    y = f(x)
    assert np.all(np.diff(y) >= -1e-9)
    assert f(np.array([30.0, 70.0])) == pytest.approx([20, 80])


def test_mkl_maps_one_covariance_onto_the_other():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(3, 3))
    b = rng.normal(size=(3, 3))
    cs, ch = a @ a.T + np.eye(3), b @ b.T + np.eye(3)
    m = C.mkl(cs, ch)
    assert np.allclose(m @ cs @ m.T, ch, atol=1e-6)
    w = np.linalg.eigvalsh(C.clamp_map(np.diag([5.0, 1.0, 0.1]), 0.5, 2.0))
    assert w.min() >= 0.5 - 1e-9 and w.max() <= 2.0 + 1e-9


def test_neutral_match_undoes_a_white_balance_cast():
    hero = scene().reshape(-1, 3) / 255
    warm = scene(cast=(1.12, 1.0, 0.82)).reshape(-1, 3) / 255
    t = C.fit_transfer("neutral", warm, hero)
    out = C.apply_transfer(warm, t)
    wall_h, wall_w, wall_o = hero[0], warm[0], out[0]  # pixel (0, 0) is the grey wall
    assert np.abs(wall_o - wall_h).max() < 0.03 < np.abs(wall_w - wall_h).max()
    assert t["tone_anchor"] == "scene median"
    sk = C.fit_transfer("neutral", warm, hero, src_skin=np.tile(warm[50 * 96 + 48], (300, 1)), hero_skin=np.tile(hero[50 * 96 + 48], (300, 1)))
    assert sk["tone_anchor"] == "face skin"
    for m in ("mkl", "reinhard"):
        o = C.apply_transfer(warm, C.fit_transfer(m, warm, hero))
        assert np.abs(C.rgb_to_lab(o).mean(axis=0) - C.rgb_to_lab(hero).mean(axis=0)).max() < 2.0
    assert C.apply_transfer(warm, {"method": "none"}) is not None


def test_skin_rotation_moves_skin_only():
    skin = np.array([[0.80, 0.58, 0.50]])
    grey, blue = np.array([[0.5, 0.5, 0.5]]), np.array([[0.15, 0.25, 0.7]])
    h0 = C.hue_deg(*C.ycbcr(skin)[1:])[0]
    out = C.skin_rotation(np.vstack([skin, grey, blue]), 6.0, h0)
    assert C.hue_deg(*C.ycbcr(out[:1])[1:])[0] == pytest.approx(h0 + 6, abs=0.3)
    assert np.allclose(out[1:], np.vstack([grey, blue]), atol=1e-9)
    assert C.ycbcr(out[:1])[0] == pytest.approx(C.ycbcr(skin)[0])  # luma kept


def test_cube_round_trip(tmp_path):
    ident = C.cube_read(C.cube_write(tmp_path / "i.cube", lambda x: x, 17))
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, (400, 3))
    assert np.abs(C.cube_apply(x, ident) - x).max() < 1e-5
    f = lambda v: np.clip(v ** 1.2 * np.array([1.05, 1.0, 0.9]), 0, 1)  # noqa: E731
    lut = C.cube_read(C.cube_write(tmp_path / "f.cube", f, 33))
    assert np.abs(C.cube_apply(x, lut) - f(x)).max() < 0.01
    text = (tmp_path / "f.cube").read_text()
    assert "LUT_3D_SIZE 33" in text and len(text.strip().splitlines()) == 4 + 33 ** 3
    (tmp_path / "bad.cube").write_text("LUT_1D_SIZE 4\n0 0 0\n")
    with pytest.raises(CapabilityError, match="1D"):
        C.cube_read(tmp_path / "bad.cube")


def test_skin_stats_reads_the_angle():
    rgb = np.zeros((20, 20, 3)) + np.array([0.8, 0.6, 0.5])
    m = np.ones((20, 20), bool)
    st = C.skin_stats([rgb, rgb], [m, None])
    want = C.hue_deg(*C.ycbcr(np.array([0.8, 0.6, 0.5]))[1:])
    assert st["hue"] == pytest.approx(float(want), abs=0.01) and st["error"] == pytest.approx(float(want) - 123, abs=0.01)
    assert st["frames"][1] is None and C.skin_stats([rgb], [None])["hue"] is None


def test_regions_and_pictures(tmp_path):
    faces = [{"box": [0.4, 0.1, 0.2, 0.15]}]
    m = C.person_region(faces, 100, 200)
    assert m[150, 50] and not m[5, 50] and not m[150, 2]
    fr = C.face_region(faces, 100, 200)
    assert fr[35, 50] and not fr[100, 50]
    rgb = scene() / 255
    im = C.vectorscope([rgb], [np.ones(rgb.shape[:2], bool)], "t")
    assert im.size == (360, 360)
    C.sheet([[rgb * 255, rgb * 255]], ["a", "b"], tmp_path / "s.jpg")
    assert (tmp_path / "s.jpg").exists()


def test_colour_end_to_end_on_the_local_backend(tmp_path, cache):
    hero = video(tmp_path / "hero.mp4", [scene(shift=s) for s in range(6)])
    src = video(tmp_path / "src.mp4", [scene(cast=(1.15, 1.0, 0.8), shift=s) for s in range(6)])
    C.cube_write(tmp_path / "look.cube", lambda x: np.clip(x * 0.9 + 0.05, 0, 1), 17)
    r = run("colour", {"src": src, "hero": hero, "lut": tmp_path / "look.cube"}, {"region": "all", "samples": 4}, backend="local", cache_root=cache)
    assert r.backend == "local" and r.metrics["method"] == "neutral"
    assert r.metrics["delta_e"]["after"] < r.metrics["delta_e"]["before"] / 2
    for k in ("graded", "match", "graded_cube", "compare", "vectorscope", "compare_video", "colour"):
        assert Path(r.files[k]).exists(), k
    assert any("skin line not checked" in n for n in r.qc["notes"])
    out = decode(r.files["graded"], 96, 160, pix="rgb24")
    assert len(out) == 6
    v = decode(r.files["compare_video"], 288, 160, pix="rgb24")  # hero, before, after at half size
    assert v.shape[0] == 6
    again = run("colour", {"src": src, "hero": hero, "lut": tmp_path / "look.cube"}, {"region": "all", "samples": 4}, backend="local", cache_root=cache)
    assert again.cached


# ---------------------------------------------------------------- time
BEATS = {"beats": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], "downbeats": [0.5, 2.5]}


def test_beat_references():
    assert T.resolve(1.25, None) == 1.25
    assert T.resolve("beat:1", BEATS) == 0.5 and T.resolve("beat:3.5", BEATS) == pytest.approx(1.75)
    assert T.resolve("bar:2", BEATS) == 2.5
    with pytest.raises(CapabilityError, match="needs beats"):
        T.resolve("beat:2", None)
    with pytest.raises(CapabilityError, match="outside"):
        T.resolve("beat:9", BEATS)
    with pytest.raises(CapabilityError, match="seconds"):
        T.resolve("bpm:2", BEATS)


def test_time_map_speed_ramp_and_holds():
    half = T.time_map(10, 0.0, 1.0, [], 0.5, [])
    assert len(half) == 21 and half[-1]["src"] == pytest.approx(1.0)
    keys = [{"t": 0.5, "speed": 1.0, "ease": "smooth"}, {"t": 1.0, "speed": 0.25, "ease": "smooth"}]
    m = T.time_map(30, 0.0, 2.0, keys, 1.0, [])
    sp = [x["speed"] for x in m]
    assert sp[0] == 1.0 and min(sp) == 0.25 and all(np.diff(sp[:40]) <= 1e-9)  # eases down, never back up
    assert all(np.diff([x["src"] for x in m]) > 0)
    held = T.time_map(10, 0.0, 1.0, [], 1.0, [(0.3, 0.5)])
    hs = [x for x in held if x["hold"]]
    assert len(hs) == 5 and len({x["src"] for x in hs}) == 1
    assert len(held) == len(T.time_map(10, 0.0, 1.0, [], 1.0, [])) + 5
    capped = T.time_map(10, 0.0, 10.0, [], 1.0, [], duration=1.0)
    assert len(capped) == 11
    assert T.speed_at(5, keys, 1.0) == 0.25 and T.ease(0.5, "hold") == 0.0 and T.ease(0.5, "linear") == 0.5


def test_frame_plan_snaps_and_mixes():
    m = T.time_map(10, 0.0, 1.0, [], 0.5, [])  # 10 fps source at half speed into 10 fps: every other output frame is in between
    plan = T.frame_plan(m, 0.0, 10, 11, "rife", out_fps=10)
    kinds = [p["kind"] for p in plan]
    assert kinds[:4] == ["src", "mix", "src", "mix"] and plan[1]["f"] == 0.5
    near = T.frame_plan(m, 0.0, 10, 11, "nearest", out_fps=10)
    assert all(p["kind"] == "src" for p in near)
    one = [{"t": k / 10, "src": 0.033 + k / 10, "speed": 1.0, "hold": False} for k in range(5)]  # 1x after a ramp, phase a third of a frame off
    assert all(p["kind"] == "src" for p in T.frame_plan(one, 0.0, 10, 10, "rife", out_fps=10))


def test_virtual_camera_locks_follows_and_stays_calm():
    p = {"deadzone": 0.12, "smooth": 1.2, "max_speed": 0.5, "camera": "auto"}
    rng = np.random.default_rng(5)
    still = 900 + rng.normal(0, 25, 60)
    path, modes = T.camera_path(still, np.zeros(60, int), 1920, 608, 10.0, p)
    assert modes == ["lock"] and np.ptp(path) == 0
    walk = np.linspace(400, 1500, 80) + rng.normal(0, 30, 80)
    path, modes = T.camera_path(walk, np.zeros(80, int), 1920, 608, 10.0, p)
    assert modes == ["follow"]
    assert np.sqrt(np.mean(np.diff(path, 2) ** 2)) < np.sqrt(np.mean(np.diff(walk, 2) ** 2)) / 20
    assert np.abs(np.diff(path)).max() <= 0.5 * 608 / 10 + 1e-6
    assert path.min() >= 304 and path.max() <= 1920 - 304
    two, modes = T.camera_path(np.r_[np.full(30, 500.0), np.full(30, 1400.0)], np.r_[np.zeros(30, int), np.ones(30, int)], 1920, 608, 10.0, p)
    assert modes == ["lock", "lock"] and two[0] == 500 and two[-1] == 1400  # the camera cuts with the picture
    forced, modes = T.camera_path(still, np.zeros(60, int), 1920, 608, 10.0, {**p, "camera": "follow"})
    assert modes == ["follow"] and np.ptp(forced) < 30
    assert T.crop_size(1920, 1080, (9, 16))[2] == "x" and T.crop_size(1080, 1920, (4, 5))[:2] == (1080.0, 1350.0)
    z = T.deadzone(np.array([10.0, 10, 10, 30, 30, 31]), 10)  # starts on the median of the first frames
    assert list(z[:3]) == [10.0, 10.0, 10.0] and z[3] == 20 and z[5] == 21


def test_interest_prefers_the_label_over_a_plain_wall():
    img = np.full((90, 160, 3), 60, np.uint8)
    rng = np.random.default_rng(6)
    img[20:80, 100:130] = rng.integers(0, 255, (60, 30, 3))  # a colourful printed label on the right
    img[40:44, 10:60] = 220  # thin cream text on the left
    m = T.interest(img, None)
    c, share = T.best_window(m.sum(axis=0), 0.35)
    assert 0.6 < c < 0.85 and 0 < share <= 1


def test_time_end_to_end_on_the_local_backend(tmp_path, cache):
    frames = [scene(shift=2 * s) for s in range(10)]
    src = video(tmp_path / "s.mp4", frames, fps=10)
    r = run("time", {"src": src}, {"speed": 0.5, "interp": "blend", "holds": [{"at": 0.4, "seconds": 0.3}], "pixels": "proxy"},
            backend="local", cache_root=cache)
    assert r.metrics["hold_frames"] == 3 and r.metrics["inbetween_frames"] > 5
    assert r.metrics["frames"] == pytest.approx(2 * 9 + 1 + 3, abs=1)
    out = decode(r.files["video"], 96, 160, pix="rgb24")
    assert len(out) == r.metrics["frames"]
    doc = json.loads(Path(r.files["timemap"]).read_text())
    assert doc["frames"][0]["kind"] == "src" and any(f["kind"] == "mix" for f in doc["frames"])
    for k in ("curve", "strip"):
        assert Path(r.files[k]).exists()
    with pytest.raises(CapabilityError, match="ML environment"):
        run("time", {"src": src}, {"interp": "rife"}, backend="local", cache_root=cache)
    with pytest.raises(CapabilityError, match="reframe"):
        run("time", {"src": src}, {"interp": "blend", "aspect": "1:1"}, backend="local", cache_root=cache)
    with pytest.raises(CapabilityError, match="beat"):
        run("time", {"src": src}, {"interp": "blend", "keys": [{"at": "beat:2", "speed": 0.5}]}, backend="local", cache_root=cache)


# ---------------------------------------------------------------- the ML environment and the golden clips
def _ml():
    if os.environ.get("LUIGI_ML") != "1":
        pytest.skip("set LUIGI_ML=1 to run the ML environment")


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ML / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rife_worker_imports_without_torch():
    w = load("interp_rife")
    assert callable(w.build) and callable(w.main) and len(w.sha256(__file__)) == 64


@pytest.mark.ml
def test_rife_beats_a_blend_on_a_moving_square(tmp_path, cache):
    _ml()
    w, h = 128, 96
    frames = []
    for t in range(5):
        a = np.full((h, w, 3), 30, np.uint8)
        a[30:62, 10 + 12 * t:42 + 12 * t] = (230, 180, 60)
        frames.append(a)
    src = video(tmp_path / "sq.mp4", frames, fps=5)
    r = run("time", {"src": src}, {"speed": 0.5, "interp": "rife", "pixels": "proxy", "strip": 0}, cache_root=cache)
    out = decode(r.files["video"], w, h, pix="rgb24").astype(float)

    def bright(a):  # columns where the square is at full strength: (count, centre)
        cols = np.nonzero(a[30:62, :, 0].mean(axis=0) > 170)[0]
        return len(cols), float(cols.mean()) if len(cols) else -1.0

    n, c = bright(out[1])  # halfway between source frames 0 and 1: the square whole, 6 px on
    assert abs(n - 32) <= 4 and abs(c - 31.5) <= 2
    nb, _ = bright((frames[0].astype(float) + frames[1]) / 2)  # a cross-dissolve keeps only the overlap at full strength
    assert nb < 24
    assert r.metrics["device"] in ("cuda", "mps", "cpu")


@pytest.mark.ml
@pytest.mark.golden
def test_two_creator_phones_matched_inside_the_skin_tolerance(cache):
    _ml()
    from luigi.edit import golden

    a, b = golden.path("ava_hair_bottle"), golden.path("bea_closet_bottle")
    if a is None or b is None:
        pytest.skip("golden clips not fetched")
    r = run("colour", {"src": a, "hero": b}, {}, cache_root=cache)
    assert abs(r.metrics["skin_error_after"]) <= 5 and r.metrics["skin_delta_e_after"] < r.metrics["skin_delta_e_before"]
    assert r.qc["ok"]
    s = run("colour", {"src": b}, {}, cache_root=cache)
    assert abs(s.metrics["skin_error_after"]) <= 5
