"""P7 (Part 1.5) product-safe foundations: QC that works without a person, product-safe colour, sound source roles,
split-frame and target-driven reframes. Everything here runs without the ML environment."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import run
from luigi.edit import synth as S
from luigi.edit.caps import colour as C
from luigi.edit.caps import deliver as D
from luigi.edit.caps import retime as R
from luigi.edit.caps import sound as SO
from luigi.edit.caps.matte import presence
from luigi.edit.contract import CapabilityError
from luigi.edit.registry import get
from luigi.media import ffmpeg, verify
from luigi.safety import media_arg

SR = S.SR


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


# ---------------------------------------------------------------- deliver: declared holds and roles
def test_inside_holds():
    holds = [(2.0, 5.0)]
    assert verify.inside_holds(2.0, 4.9, holds) and verify.inside_holds(1.97, 5.05, holds)
    assert not verify.inside_holds(1.5, 4.0, holds) and not verify.inside_holds(4.0, 6.0, holds)


def test_edl_holds_and_roles(tmp_path):
    a = tmp_path / "a.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=6", "-c:v", "libx264", "-pix_fmt", "yuv420p", media_arg(a)])
    doc = {"events": [{"clip": "v1", "in": 0, "out": 2, "role": "dialogue"}, {"clip": "v1", "in": 2, "out": 5, "hold": True, "role": "product"},
                      {"clip": "v1", "in": 0, "out": 1}],
           "cutaways": [{"clip": "v1", "in": 0, "at": 0.5, "dur": 1.0, "hold": True}]}
    edl = D.parse_edl(doc, {"v1": a}, ["9:16"], 30.0)
    assert D.declared_holds(edl, 30.0) == [(0.5, 1.5), (2.0, 5.0)]
    assert D.sound_roles(edl, 30.0) == [{"start": 0.0, "end": 2.0, "role": "dialogue"}, {"start": 2.0, "end": 5.0, "role": "product"}]
    with pytest.raises(CapabilityError, match="role"):
        D.parse_edl({"events": [{"clip": "v1", "in": 0, "out": 1, "role": "music"}]}, {"v1": a}, ["9:16"], 30.0)


def test_freeze_spans_find_a_still(tmp_path):
    v = tmp_path / "still_then_moving.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=30:d=2", "-f", "lavfi", "-i", "testsrc=s=64x64:r=30:d=1",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", media_arg(v)])
    spans = verify.freeze_spans(v, 1.2)
    assert len(spans) == 1 and spans[0][0] < 0.1 and 1.8 < spans[0][1] < 2.2
    assert verify.inside_holds(*spans[0], [(0.0, 2.0)], 0.1) and not verify.inside_holds(*spans[0], [(1.0, 3.0)], 0.1)


# ---------------------------------------------------------------- matte: presence
def test_presence_excuses_an_exit_at_the_edge():
    cov = [0.08, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.03, 0.06]
    edges = ["r", "r", "r", "r", "", "", "", "l", "l", "l"]
    p = presence(cov, edges)
    assert p["empty_frames"] == [] and p["coverage_jumps"] == [] and p["absent_runs"] == [[4, 6]]
    assert presence(cov, edges, "always")["empty_frames"] == [4, 5, 6]


def test_presence_still_fails_a_lost_track():
    # half the frame vanishes in one frame, touching the top: a lost object, not an exit
    p = presence([0.5, 0.5, 0.0, 0.5], ["t", "t", "", "t"])
    assert p["empty_frames"] == [2] and 2 in p["coverage_jumps"]
    # a small subject vanishing from the middle of the frame (no edge contact)
    p = presence([0.03, 0.02, 0.0, 0.0, 0.03], ["", "", "", "", ""])
    assert p["empty_frames"] == [2, 3]
    # nothing at all is not an exit
    assert presence([0.0, 0.0, 0.0], ["", "", ""])["empty_frames"] == [0, 1, 2]


def test_presence_excuses_a_jump_on_a_cut(tmp_path):
    from PIL import Image

    from luigi.edit.caps.matte import picture_cuts
    cov, edges = [0.2, 0.2, 0.05, 0.05], ["", "", "", ""]
    assert presence(cov, edges)["coverage_jumps"] == [2]
    assert presence(cov, edges, cuts=[2])["coverage_jumps"] == [] and presence(cov, edges, cuts=[1])["coverage_jumps"] == [2]
    paths = []
    for i, v in enumerate((40, 42, 41, 200, 199)):
        p = tmp_path / f"f{i}.png"
        Image.fromarray(np.full((40, 30), v, np.uint8)).save(p)
        paths.append(p)
    assert picture_cuts(paths) == [3]
    # the product only appears after a cut (a packshot shot following an ingredient shot)
    assert presence([0.0, 0.0, 0.2, 0.2], ["", "", "", ""], cuts=[2])["empty_frames"] == []
    assert presence([0.2, 0.0, 0.0, 0.2], ["", "", "", ""], cuts=[3])["empty_frames"] == [1, 2]  # gone mid-shot


def test_matte_presence_param():
    cap = get("matte")
    assert cap.validate({})["presence"] == "may_leave"
    with pytest.raises(CapabilityError, match="presence"):
        cap.validate({"presence": "never"})


# ---------------------------------------------------------------- sound: roles
def voice(seconds, bursts):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * math.pi * 180 * k * t) / k for k in range(1, 6)) * 0.2
    g = np.zeros_like(t)
    for a, b in bursts:
        g[(t >= a) & (t < b)] = 1
    x = x * g
    return np.stack([x, x], 1).astype(np.float32)


def clicks(seconds, at, level=0.5):
    """Pump clicks: 25 ms bursts of noise with a fast decay (no pitch)."""
    rng = np.random.default_rng(3)
    x = np.zeros(int(seconds * SR), np.float32)
    n = int(0.025 * SR)
    env = np.exp(-np.arange(n) / (0.004 * SR)).astype(np.float32)
    for t in at:
        i = int(t * SR)
        x[i:i + n] += (rng.normal(0, 1, n).astype(np.float32) * env * level)[: len(x) - i]
    x += rng.normal(0, 0.0003, len(x)).astype(np.float32)
    return np.stack([x, x], 1)


def test_speech_score_tells_voice_from_clicks():
    v, _ = SO.speech_score(voice(3.0, [(0.2, 1.2), (1.6, 2.6)]))
    c, _ = SO.speech_score(clicks(3.0, [0.4, 0.9, 1.5, 2.2, 2.6]))
    assert v > 0.6 and c < 0.1


def test_span_env_and_region_mask():
    e = SO.span_env(SR, [(0.25, 0.75)], ramp=0.01)
    assert e[int(0.1 * SR)] == 0 and e[int(0.5 * SR)] == 1 and 0 < e[int(0.252 * SR)] < 1
    assert SO.region_mask(SR, [[0.5, 1.0]]).sum() == SR // 2


def clip_with(path: Path, sound: np.ndarray, seconds: float) -> Path:
    v = path.with_name(path.stem + "_v.mp4")
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=s=96x160:r=10:d={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", media_arg(v)])
    w = S.write_wav(path.with_suffix(".wav"), sound)
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(v), "-i", media_arg(w), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", media_arg(path)])
    return path


@pytest.mark.slow
def test_broll_clicks_are_product_and_duck_the_music(tmp_path, cache):
    src = clip_with(tmp_path / "pump.mp4", clicks(4.0, [0.5, 1.2, 2.0, 2.8, 3.4]), 4.0)
    r = run("sound", {"src": src}, {"sfx": {"cuts": ""}}, cache_root=cache)
    m = r.metrics
    assert m["src_role"] == "product" and m["speech_regions"] == 0  # no transcript: the VAD never ducks on pump clicks
    assert m["product_events"] >= 1 and m["product_over_music_lu"] is not None and m["product_over_music_lu"] >= 0, m
    assert r.qc["ok"], r.qc
    rep = json.loads(Path(r.files["report"]).read_text())
    assert rep["roles"]["src"] == "product" and "stem_product" in r.files
    # forcing the old treatment (dialogue): the clicks become 'speech' for the VAD and duck the bed
    old = run("sound", {"src": src}, {"sfx": {"cuts": ""}, "role": "dialogue"}, cache_root=cache)
    assert old.metrics["speech_regions"] > 0


@pytest.mark.slow
def test_music_floor_under_speech(tmp_path, cache):
    src = clip_with(tmp_path / "talk.mp4", voice(5.0, [(0.3, 2.4), (2.8, 4.6)]), 5.0)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": [{"word": "a", "start": 0.3, "end": 2.4}, {"word": "b", "start": 2.8, "end": 4.6}]}))
    deep = run("sound", {"src": src, "transcript": tr}, {"duck": {"db": -20.0}, "sfx": {"cuts": ""}}, cache_root=cache)
    assert deep.metrics["src_role"] == "dialogue" and deep.metrics["duck_floor_raised_db"] > 5
    assert deep.metrics["duck_db_used"] > -15
    rep = json.loads(Path(deep.files["report"]).read_text())
    assert rep["duck"]["music_under_speech_lufs"] >= rep["duck"]["floor_lufs"] - 0.5 and rep["duck"]["floor_lufs"] >= -29.0
    assert rep["duck"]["floor_lufs"] == pytest.approx(rep["duck"]["speech_lufs"] - 6, abs=0.05) or rep["duck"]["floor_lufs"] == -29.0
    off = run("sound", {"src": src, "transcript": tr}, {"duck": {"db": -20.0, "floor_lufs": None, "max_below_lu": None}, "sfx": {"cuts": ""}}, cache_root=cache)
    assert off.metrics["duck_db_used"] == -20.0


def test_sound_stem_inputs_need_licences(tmp_path):
    cap = get("sound")
    with pytest.raises(CapabilityError, match="licences"):
        cap.validate({"licences": {"voice": "no/such-entry"}})
    with pytest.raises(CapabilityError, match="roles"):
        cap.validate({"roles": [{"start": 1, "end": 0.5, "role": "product"}]})
    p = cap.validate({"duck": {"db": -12.0}})
    assert p["duck"]["floor_lufs"] == -29.0 and p["duck"]["max_below_lu"] == 6.0 and p["duck"]["db"] == -12.0  # a partial duck keeps the other defaults


def moving_then_still(path: Path, fps: int = 24) -> Path:
    """1 s of a bright square crossing a dark frame, then 1 s with it standing still (a slow overall brightening drift
    the whole time, as a camera exposure creep would give)."""
    frames = []
    for i in range(2 * fps):
        im = np.full((160, 96, 3), 40 + i * 0.4, np.uint8)
        x = int(min(i, fps) * (70 / fps))
        im[60:84, x:x + 24] = 230
        frames.append(im)
    raw = path.with_suffix(".rgb")
    raw.write_bytes(np.stack(frames).tobytes())
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "96x160", "-r", str(fps), "-i", media_arg(raw),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", media_arg(path)])
    return path


@pytest.mark.slow
def test_product_sound_follows_the_motion(tmp_path):
    v = moving_then_still(tmp_path / "move.mp4")
    loc, cuts = SO.local_motion(v)
    assert cuts == [] and loc[5:20].mean() > 5 * max(loc[30:].mean(), 1e-4)
    g, info = SO.motion_follow(v, 2 * SR, 2.0)
    db = 20 * np.log10(g + 1e-9)
    assert db[int(0.5 * SR)] > -6 and db[int(1.8 * SR)] < -40  # heard while it moves, silent once it stops
    assert info["mode"] == "motion" and 0.3 < info["still_share"] < 0.7


def test_sound_follow_and_ambience_params():
    cap = get("sound")
    p = cap.validate({})
    assert p["product_follow"] == "motion" and p["product_merge"] == 0.6 and p["ambience_lufs"] == -36.0 and p["ambience_below_music_lu"] == 10.0
    assert p["duck"]["db"] == -6.0 and cap.version == "1.7"     # 1.4: tail_fade; 1.5: tail_from; 1.6: a minimum end fade (B6 pilot fixes); 1.7: music_keys (B7.4)
    with pytest.raises(CapabilityError, match="product_follow"):
        cap.validate({"product_follow": "beats"})
    with pytest.raises(CapabilityError, match="follow_range_db"):
        cap.validate({"follow_range_db": 2})
    assert SO.merge([(0.1, 0.2), (0.5, 0.6), (2.0, 2.1)], 0.6) == [[0.1, 0.6], [2.0, 2.1]]


# ---------------------------------------------------------------- colour: product-safe
def test_de2000_reference_pairs():
    # Sharma, Wu and Dalal (2005) test data, pairs 1 and 7
    assert float(C.de2000(np.array([50, 2.6772, -79.7751]), np.array([50, 0, -82.7485]))) == pytest.approx(2.0425, abs=1e-3)
    assert float(C.de2000(np.array([50, 0, 0]), np.array([50, -1, 2]))) == pytest.approx(2.3669, abs=1e-3)


def oil_frame(h=120, w=80):
    """A golden oil macro: every pixel an amber, from pale highlight to deep, no neutral anywhere."""
    t = np.linspace(0, 1, h * w).reshape(h, w)
    rgb = np.stack([0.95 - 0.35 * t, 0.70 - 0.40 * t, 0.20 - 0.15 * t], -1)
    return np.clip(rgb, 0, 1)


def test_no_neutrals_on_a_macro_but_yes_on_a_cast_scene():
    bad, why = C.no_neutrals(C.rgb_to_lab(oil_frame().reshape(-1, 3)), 10)
    assert bad, why
    scene = np.full((120, 80, 3), 0.55) * np.array([1.12, 1.0, 0.82])  # a grey wall under a warm cast ...
    scene[10:40, 10:40] = (0.2, 0.3, 0.7)  # ... with other colours in it
    scene[60:90, 40:70] = (0.2, 0.6, 0.3)
    assert not C.no_neutrals(C.rgb_to_lab(scene.reshape(-1, 3)), 10)[0]


def test_white_balance_never_chases_the_product():
    src, hero = oil_frame().reshape(-1, 3), (oil_frame() * np.array([0.9, 1.0, 1.1])).reshape(-1, 3)
    t = C.fit_transfer("neutral", src, hero, wb={"max_chroma": 10})
    assert t["gains"] == [1.0, 1.0, 1.0] and t["wb_source"] == "kept (no neutrals)"
    t1 = C.fit_transfer("neutral", src, hero)  # v1 behaviour: chases
    assert max(abs(g - 1) for g in t1["gains"]) > 0.05
    t2 = C.fit_transfer("neutral", src, hero, wb={"src_white": [0.9, 0.9, 0.8], "hero_white": [0.9, 0.9, 0.9], "max_chroma": 10})
    assert t2["wb_source"] == "declared" and t2["gains"][2] > 1.05


def test_skin_protection_only_with_skin():
    assert C.skin_window(None) is None and C.skin_window(None, fallback=True)["hue"] == C.SKIN_DEFAULT["hue"]
    t_ = np.linspace(0, 1, 9600).reshape(-1, 1)
    src = np.clip(np.hstack([0.72 - 0.3 * t_, 0.52 - 0.25 * t_, 0.32 - 0.15 * t_]), 0, 1)  # wood and gold: inside the v1 default skin range
    hero = np.clip(src[:, ::-1] * 0.8 + 0.1, 0, 1)  # a cool, teal reference look
    t = C.fit_transfer("look", src, hero, look={"skin_protect": 1.0})
    assert t["skin"] is None
    out = C.apply_look(src, t)
    t_v1 = C.fit_transfer("look", src, hero, look={"skin_protect": 1.0, "skin_fallback": True})
    held = C.apply_look(src, t_v1)
    look_only = C.apply_look(src, dict(t, skin_protect=0.0))
    assert np.abs(out - look_only).max() < 1e-9  # no skin: the oil takes the look
    assert np.abs(held - look_only).max() > 0.01  # v1: the default skin range held the amber back


def test_skin_rotation_leaves_a_saturated_label_alone():
    skin = np.array([[0.80, 0.60, 0.50]])
    label = np.array([[0.95, 0.45, 0.05]])  # an orange label: near the skin hue, far more saturated
    _, cb, cr = C.ycbcr(skin)
    centre = float(C.hue_deg(cb, cr)[0])
    c_skin = float(np.hypot(cb, cr)[0])
    wide = C.skin_rotation(label, 10, centre, 32)
    narrow = C.skin_rotation(label, 10, centre, 32, chroma=c_skin, chroma_sd=0.01)
    assert np.abs(wide - label).max() > 0.01 and np.abs(narrow - label).max() < 0.005
    assert np.abs(C.skin_rotation(skin, 10, centre, 32, chroma=c_skin, chroma_sd=0.01) - skin).max() > 0.005  # skin still moves
    lab = C.rgb_to_lab(label)[0]
    prot = C.skin_rotation(label, 10, centre, 32, protect=[[*lab, 6.0]])
    assert np.abs(prot - label).max() < 1e-6


def test_product_report_flags_a_moved_label():
    before = [np.tile(np.array([0.9, 0.5, 0.1]), (80, 80, 1))]
    moved = [np.tile(np.array([0.85, 0.55, 0.25]), (80, 80, 1))]
    r = C.product_report(before, moved, [{"name": "label", "hex": "#E6801A"}], 14, 4.0)
    assert not r[0]["ok"] and r[0]["shift_de00"] > 4
    same = C.product_report(before, before, [{"name": "label", "box": [0.1, 0.1, 0.9, 0.9]}], 14, 4.0)
    assert same[0]["ok"] and same[0]["shift_de00"] < 0.01
    toward = C.product_report(moved, before, [{"name": "label", "box": [0, 0, 1, 1], "ref": "#E6801A"}], 14, 4.0)
    assert toward[0]["ok"]  # the grade moved it a lot, but toward its reference swatch
    auto = C.auto_product_colours(before, [None])
    assert auto and auto[0]["auto"]


def test_colour_params_checked():
    cap = get("colour")
    p = cap.validate({})
    assert p["product_colours"] == "auto" and p["skin_fallback"] is False and p["skin_window"] == "measured"
    for bad in ({"white_point": "#12"}, {"white_point": [0.5, 0.5, 0.2, 0.9]}, {"product_colours": [{"name": "x"}]}, {"skin_window": "huge"}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)
    assert cap.validate({"white_point": [0.1, 0.1, 0.2, 0.3], "product_colours": [{"name": "oil", "hex": "#C8871E", "ref": "#C08020"}]})


# ---------------------------------------------------------------- time: panes and targets
def grid(w=180, h=320, cols=3, rows=3, seed=0):
    rng = np.random.default_rng(seed)
    im = np.zeros((h, w, 3), np.uint8)
    for i in range(cols):
        for j in range(rows):
            im[j * h // rows:(j + 1) * h // rows, i * w // cols:(i + 1) * w // cols] = rng.integers(30, 230, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.clip(im.astype(int) + (((xx + yy) % 7) * 2)[..., None], 0, 255).astype(np.uint8)


def test_seams_and_panes_on_a_grid():
    frames = [grid(seed=s) for s in range(6)]
    xs, ys = R.seams(frames, "x"), R.seams(frames, "y")
    assert len(xs) == 2 and len(ys) == 2 and abs(xs[0] - 1 / 3) < 0.02
    pn = R.panes(xs, ys)
    assert pn is not None and len(pn[0]) == 4
    blocks = R.pane_blocks(pn[0], pn[1], 180, 320, (4, 5))
    assert blocks and all(b[4] <= 0.18 for b in blocks)
    cuts = R.pane_cut_share([b[:4] for b in blocks], pn[0], pn[1], 180, 320)
    assert cuts == 0.0
    assert R.pane_cut_share([(0, 50, 180, 225)], pn[0], pn[1], 180, 320) == 1.0  # a 4:5 crop through the middle row


def test_no_panes_on_a_horizon():
    frames = []
    for s in range(6):
        im = np.full((320, 180, 3), 200, np.uint8)
        im[107:] = 60  # a horizon on the third, the same in every frame
        frames.append(im)
    assert R.panes(R.seams(frames, "x"), R.seams(frames, "y")) is None


def test_mask_centre_and_land():
    m = np.zeros((100, 50), bool)
    m[60:80, 10:20] = True
    c, box = R.mask_centre(m, "y")
    assert c == pytest.approx(0.695, abs=0.01) and box[1] == pytest.approx(0.6)
    times = np.arange(20) / 10
    cam = np.full(20, 100.0)
    goal = np.full(20, 300.0)
    out = R.land(cam, times, goal, 1.5, 0.6, np.ones(20, bool))
    assert out[0] == 100 and out[15] == pytest.approx(300.0) and 100 < out[12] < 300


def test_time_target_params():
    cap = get("time")
    with pytest.raises(CapabilityError, match="aspect"):
        cap.validate({"target": {"prompt": "hand"}})
    with pytest.raises(CapabilityError, match="prompt"):
        cap.validate({"aspect": "1:1", "target": {"prompt": "hand", "input": "target"}})
    p = cap.validate({"aspect": "1:1", "target": [{"prompt": "hand", "to": 2.0}, {"prompt": "bottle", "from": 2.0, "land": True}]})
    assert p["panes"] == "auto" and "facebook/sam2.1-hiera-large" in cap.models(get("time").backends[1], p)


def test_reframe_qc_gates():
    q = get("time")._reframe_qc
    params = {"interest_min": 0.8, "interest_floor": 0.5}
    ok, _ = q({"face_led_share": 0.0, "interest_kept": 0.92, "interest_kept_min": 0.7, "panes": None}, params)
    assert ok
    ok, notes = q({"face_led_share": 0.0, "interest_kept": 0.7, "interest_kept_min": 0.3, "panes": None}, params)
    assert not ok and "no face leads" in notes[0]
    ok, _ = q({"face_led_share": 0.9, "interest_kept": 0.5, "interest_kept_min": 0.1, "panes": None}, params)
    assert ok  # a face leads: the face gate decides
    ok, notes = q({"face_led_share": 0.0, "interest_kept": 0.95, "interest_kept_min": 0.8, "panes": [{"x": [0, 0.5, 1], "y": [0, 1]}], "pane_cut_share": 0.6}, params)
    assert not ok and any("cuts through a pane" in n for n in notes)
    ok, notes = q({"target_frames": 10, "target_kept": 0.95, "landings": [{"t": 3.0, "error": 0.3}]}, params)
    assert not ok and "off the target" in notes[0]


def test_product_dips_never_reach_under_speech():
    assert SO.subtract([(0.0, 2.0)], [(0.5, 1.0)]) == [[0.0, 0.5], [1.0, 2.0]]
    assert SO.subtract([(0.6, 0.9)], [(0.5, 1.0)]) == []
    n = 3 * SR
    mus = np.full((n, 2), 0.05, np.float32)
    d = {**get("sound").defaults["duck"]}
    g, _ = SO.Sound._duck(mus, n, [[1.0, 2.0]], [[0.0, 3.0]], dict(d, floor_lufs=None, max_below_lu=None), Path("."), None)
    db = 20 * np.log10(g)
    assert db[int(0.5 * SR)] < -10 and db[int(1.5 * SR)] == pytest.approx(d["db"], abs=0.5)  # speech dip, not the deeper product dip
