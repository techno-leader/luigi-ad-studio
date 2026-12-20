"""P4 colour 1.1: mixed light. The detector's two cues, the time segmentation, the per-region balance and the multi-LUT
render are tested on synthetic scenes lit by one light or two; the capability runs end to end on the local backend."""
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import run
from luigi.edit.caps import colour as C
from luigi.edit.caps import lightmix as L
from luigi.edit.videoio import Writer, decode


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


WARM, COOL = np.array([1.3, 1.0, 0.62]), np.array([0.78, 1.0, 1.3])


def room(w=136, h=240, left=(150, 150, 150), seed=0):
    """Walls (left and right halves may differ), white trim on both sides, a skin disc, a blue block: display RGB 0..255
    under white light."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 150.0)
    img[:, : w // 2] = left
    img[10:30, 5:60] = img[10:30, 75:130] = 225  # white trim, both sides
    img[200:215, 5:60] = img[200:215, 75:130] = 215
    img[(xx - 67) ** 2 + (yy - 110) ** 2 < 24 ** 2] = (205, 150, 125)
    img[150:185, 20:45] = (40, 70, 160)
    img += rng.normal(0, 2, img.shape)
    return np.clip(img, 0, 255)


def lit(img, lights, w=None):
    """img under one light, or two blended left to right (w: 0 = first light, 1 = second)."""
    lin = L.to_linear(img / 255)
    if len(lights) == 1:
        out = lin * lights[0]
    else:
        h, wd = img.shape[:2]
        ramp = np.clip((np.arange(wd) - wd * 0.35) / (wd * 0.3), 0, 1)[None, :, None] if w is None else w[..., None]
        out = lin * (lights[0] * (1 - ramp) + lights[1] * ramp)
    return np.clip(L.from_linear(out / out.max() * 0.92), 0, 1)


def video(path: Path, frames: list[np.ndarray], fps: int = 10) -> Path:
    h, w = frames[0].shape[:2]
    with Writer(path, w, h, fps) as wr:
        for f in frames:
            wr.write(np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8))
    return path


# ---------------------------------------------------------------- the two cues
def test_two_lights_show_on_both_cues():
    two = L.frame_mix(lit(room(), [WARM, COOL]))
    assert two["spread"] >= 9.5 and two["white_angle"] is not None and two["white_angle"] >= 13
    one = L.frame_mix(lit(room(), [WARM]))
    assert one["spread"] < 9.5  # the rule needs both cues; under one light the field does not spread


def test_a_coloured_wall_under_one_light_is_not_a_second_light():
    """Half the room painted orange, one white light: the field drifts, but the white trim is the same colour on both
    sides, so the white-surface cue says one light."""
    m = L.frame_mix(lit(room(left=(210, 120, 60)), [np.ones(3)]))
    assert m["white_angle"] is None or m["white_angle"] < 13


def test_white_surfaces_ignore_skin_and_colour():
    img = lit(room(), [np.ones(3)])
    lin, ok = L.to_linear(img), L.usable(img)
    w, share = L.white_surfaces(lin, ok)
    assert w is not None and L.angle(w, np.ones(3)) < 3 and 0 < share < 1


def test_robust_white_and_gains_towards():
    img = lit(room(), [WARM])
    lin, ok = L.to_linear(img), L.usable(img)
    w = L.robust_white(lin[ok])
    assert L.angle(w, WARM) < 6
    g = L.gains_towards(w, np.ones(3), 1.0, 4.0)
    assert L.angle(w * g, np.ones(3)) < 0.5 and abs(g @ L.LUMA - 1) < 1e-9
    half = L.gains_towards(w, np.ones(3), 0.5, 4.0)
    assert 0.3 * L.angle(w, np.ones(3)) < L.angle(w * half, np.ones(3)) < 0.7 * L.angle(w, np.ones(3))
    assert np.allclose(L.gains_towards(w, np.ones(3), 0.0, 4.0), 1.0)


# ---------------------------------------------------------------- time
def test_drift_sees_a_light_change_not_an_object_entering():
    base = room()
    change = [lit(base, [np.ones(3)])] * 8 + [lit(base, [WARM])] * 8
    d, shares = L.drift(change)
    ws = [L.chroma_to_white(c) for c in d]
    ts = [k / 10 for k in range(len(change))]
    segs = L.segments(ws, ts, 6.0, 0.4)
    assert len(segs) == 2 and abs(segs[0][1] - 0.75) < 0.11
    moving = []
    for k in range(16):  # a red card slides in over the room: content changes, light does not
        a = base.copy()
        a[60:140, max(0, 135 - 9 * k):135] = (200, 30, 30)
        moving.append(lit(a, [np.ones(3)]))
    d2, shares2 = L.drift(moving)
    assert len(L.segments([L.chroma_to_white(c) for c in d2], ts, 6.0, 0.4)) == 1
    assert min(shares2) > 0.5
    tex = np.random.default_rng(3).uniform(40, 220, (24, 14, 3)).repeat(10, axis=0).repeat(10, axis=1)[:240, :136]
    cut = [lit(room(seed=1), [np.ones(3)])] * 5 + [lit(tex, [np.ones(3)])] * 5  # a hard cut to another shot
    _, sh = L.drift(cut)
    assert sh[4] < 0.12 < min(sh[:4] + sh[5:])


# ---------------------------------------------------------------- tables and pictures
def test_dense_table_matches_the_cube(tmp_path):
    p = C.cube_write(tmp_path / "t.cube", lambda x: np.clip(x ** 1.2 * np.array([1.1, 1.0, 0.9]), 0, 1), 17)
    lut = C.cube_read(p)
    tab = L.dense_table(lut, C.cube_apply)
    rgb8 = (np.random.default_rng(1).random((40, 3)) * 255).astype(np.uint8)
    want = np.clip(C.cube_apply(rgb8 / 255.0, lut) * 255 + 0.5, 0, 255).astype(np.uint8)
    assert np.array_equal(L.lookup(tab, rgb8), want)
    w = np.zeros((20, 30))
    w[:, 15:] = 1
    ov = L.overlay(np.full((20, 30, 3), 100, np.uint8), w)
    assert ov[5, 25, 2] > ov[5, 5, 2] and (ov == 255).all(axis=-1).any()


# ---------------------------------------------------------------- end to end
def test_mixed_light_end_to_end_on_the_local_backend(tmp_path, cache):
    frames = [lit(room(seed=k), [WARM, COOL]) for k in range(12)]
    src = video(tmp_path / "two.mp4", frames)
    r = run("colour", {"src": src}, {"samples": 4}, backend="local", cache_root=cache)
    m = r.metrics
    assert m["lighting"] == "multi" and m["light_split"] == "zones" and m["light_segments"] == 1
    assert m["light_angle_after"] < m["light_angle_before"] * 0.6
    names = sorted(p.name for p in Path(r.files["regions"]).iterdir())
    assert names == ["matte_cool.mp4", "one_lut.cube", "seg1_cool.cube", "seg1_warm.cube"]
    for k in ("graded", "graded_single", "match", "stacking", "regions_sheet", "compare_regions", "matte"):
        assert Path(r.files[k]).exists(), k
    note = Path(r.files["stacking"]).read_text(encoding="utf-8")
    assert "Track Matte Key" in note and "seg1_cool.cube" in note and "Layer Mixer" in note
    matte = decode(r.files["matte"], 136, 240, pix="rgb24").astype(float)
    assert matte[3][:, 120].mean() > 150 > 100 > matte[3][:, 10].mean()  # cool on the right, soft between
    out = decode(r.files["graded"], 136, 240, pix="rgb24").astype(float) / 255
    trim_l, trim_r = out[3][15:25, 10:50].reshape(-1, 3).mean(0), out[3][15:25, 85:125].reshape(-1, 3).mean(0)
    src_l, src_r = frames[3][15:25, 10:50].reshape(-1, 3).mean(0), frames[3][15:25, 85:125].reshape(-1, 3).mean(0)
    lin = L.to_linear
    assert L.angle(lin(trim_l), lin(trim_r)) < 0.5 * L.angle(lin(src_l), lin(src_r))  # the white trim agrees again
    one = run("colour", {"src": src}, {"samples": 4, "lighting": "single"}, backend="local", cache_root=cache)
    assert one.metrics["lighting"] == "single" and "regions" not in one.files and "graded_single" not in one.files


def test_subject_split_with_a_matte(tmp_path, cache):
    """A subject (the middle band) under a warm lamp, the room behind under cool light; the matte names the subject."""
    h, w = 240, 136
    sub = np.zeros((h, w))
    sub[40:240, 18:118] = 1  # a subject that fills most of the frame, as a vertical creator shot does
    soft = np.clip(L.small(np.repeat(sub[..., None], 3, -1), h)[..., 0], 0, 1)
    frames = [lit(room(seed=k), [COOL, WARM], w=soft) for k in range(10)]
    src = video(tmp_path / "subj.mp4", frames)
    mask = video(tmp_path / "mask.mp4", [np.repeat(sub[..., None], 3, -1)] * 10)
    r = run("colour", {"src": src, "mask": mask}, {"samples": 4, "region": "all"}, backend="local", cache_root=cache)
    m = r.metrics
    assert m["light_split"] == "subject" and m["lighting"] == "multi" and m["light_subject_angle"] > 13
    assert sorted(p.name for p in Path(r.files["regions"]).iterdir()) == ["matte_subject.mp4", "one_lut.cube", "seg1_background.cube", "seg1_subject.cube"]
    assert m["light_angle_after"] < m["light_angle_before"] * 0.6


def test_uniform_light_keeps_one_lut(tmp_path, cache):
    src = video(tmp_path / "one.mp4", [lit(room(seed=k), [WARM]) for k in range(10)])
    r = run("colour", {"src": src}, {"samples": 4}, backend="local", cache_root=cache)
    assert r.metrics["lighting"] == "single" and "regions" not in r.files
    assert any("lighting uniform: one LUT" in n for n in r.qc["notes"])


def test_light_params_are_checked():
    from luigi.edit import CapabilityError
    from luigi.edit.registry import get

    cap = get("colour")
    for bad in ({"lighting": "two"}, {"split": "grid"}, {"balance": 1.5}, {"time_threshold": 0}, {"feather": 0.9}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


# ---------------------------------------------------------------- golden clips (ML environment: faces, shots)
@pytest.mark.ml
@pytest.mark.golden
def test_golden_mixed_light_is_found_and_single_light_is_left_alone(cache):
    import os

    if os.environ.get("LUIGI_ML") != "1":
        pytest.skip("set LUIGI_ML=1 to run the ML environment")
    from luigi.edit import golden

    clips = {c: golden.path(c) for c in ("lena_window_dusk", "ava_hair_bottle", "bea_closet_bottle", "pump_macro", "application_split")}
    if any(p is None for p in clips.values()):
        pytest.skip("golden clips not fetched")
    r = run("colour", {"src": clips.pop("lena_window_dusk")}, {}, cache_root=cache)
    assert r.metrics["lighting"] == "multi" and r.metrics["light_angle_after"] < r.metrics["light_angle_before"] / 2
    for cid, p in clips.items():
        assert run("colour", {"src": p}, {}, cache_root=cache).metrics["lighting"] == "single", cid
