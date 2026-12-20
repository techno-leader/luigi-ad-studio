"""P8.1 motion foundation: eases, the motion spec, anchors, helpers, motion blur, squircle, GL Transitions host, cut
planner and stutter hook, and the three capabilities (motion, transition, cutplan) plus deliver's motion track."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import licences as L
from luigi.edit import run
from luigi.edit.contract import CapabilityError
from luigi.edit.motion import blur as MB
from luigi.edit.motion import cutplan as CP
from luigi.edit.motion import eases as E
from luigi.edit.motion import gl as GL
from luigi.edit.motion import hyperframes as HF
from luigi.edit.motion import spec as S
from luigi.edit.motion import vector as V
from luigi.edit.registry import all_caps

CTX = {"fps": 30, "duration": 6.0, "beats": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], "downbeats": [0.5, 2.5],
       "words": [{"start": 0.2, "end": 0.5}, {"start": 0.7, "end": 1.1}, {"start": 1.5, "end": 1.9}], "cuts": [1.2, 2.4]}


# ------------------------------------------------------------------------------------------------ eases
def test_named_eases_end_on_their_values_and_match_known_points():
    for name in E.BEZIER:
        f = E.ease_fn(name)
        assert f(0) == 0.0 and f(1) == 1.0
    assert E.ease_fn("power1.out")(0.5) == pytest.approx(0.75)
    assert E.ease_fn("power2.in")(0.5) == pytest.approx(0.125)
    assert E.ease_fn("sine.inOut")(0.5) == pytest.approx(0.5)
    assert E.ease_fn("expo.out")(0.1) == pytest.approx(0.5)
    assert E.ease_fn("linear")(0.37) == pytest.approx(0.37, abs=1e-9)
    assert E.ease_fn("steps(4)")(0.6) == 0.5
    assert E.ease_fn("bounce.out")(1 / 2.75) == pytest.approx(1.0)


def test_overshoot_eases_pass_the_target_and_plain_ones_do_not():
    assert E.overshoot_of(E.canonical("back.out(1.7)")) > 0.05
    assert E.overshoot_of(E.canonical("elastic.out(1, 0.3)")) > 0.1
    assert E.overshoot_of(E.canonical("out_expo")) == 0.0
    assert E.overshoot_of(E.canonical([0.34, 1.56, 0.64, 1])) > 0.05


def test_spring_settles_and_the_swiftui_form_maps_to_physics():
    p = E.spring_params({"duration": 0.5, "bounce": 0.0})
    assert p["stiffness"] == pytest.approx((2 * math.pi / 0.5) ** 2)
    c = E.canonical({"spring": {"duration": 0.5, "bounce": 0.3}})
    assert E.curve(c, 1.0, 0.8) == 1.0 and E.curve(c, 0.0, 0.8) == 0.0
    assert E.overshoot_of(c, 0.8) > 0.02
    assert E.spring_settle(E.spring_params({"stiffness": 170, "damping": 26})) < 1.0


def test_bad_eases_are_errors():
    for bad in ("wobble", [0.1, 0.2, 0.3], [1.5, 0, 0, 1], "power9.out", {"spring": {"duration": -1}}):
        with pytest.raises(CapabilityError):
            E.canonical(bad)
    with pytest.raises(CapabilityError):
        E.canonical("default")  # needs the register


def test_type_motion_shares_the_curves():
    from luigi.edit.text import motion as TM

    for name, v in TM.EASES.items():
        assert E.BEZIER[name] == v, name
    assert TM.ease_fn("power3.out")(0.5) == pytest.approx(E.ease_fn("power3.out")(0.5))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_runtime_evaluates_the_same_curves(tmp_path):
    forms = ["out_expo", "in_out", [0.34, 1.56, 0.64, 1], "power3.out", "power2.inOut", "back.out(1.7)", "elastic.out(1, 0.4)",
             "bounce.out", "circ.in", "sine.inOut", "expo.in", "steps(5)", {"spring": {"duration": 0.5, "bounce": 0.3}},
             {"spring": {"stiffness": 300, "damping": 40}}]
    cs = [E.canonical(f) for f in forms]
    us = [i / 37 for i in range(38)]
    py = [[E.curve(c, u, 0.7) for u in us] for c in cs]
    js = HF.RUNTIME_JS
    src = f"const M=require({json.dumps(str(js))});const cs={json.dumps(cs)};const us={json.dumps(us)};" \
          "console.log(JSON.stringify(cs.map(c=>us.map(u=>M.curve(c,u,0.7)))));"
    out = json.loads(subprocess.run(["node", "-e", src], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(np.array(out), np.array(py), atol=1e-12)
    # a whole track too: holds, eases into each key
    keys = S.resolve({"layers": [{"id": "a", "tracks": {"x": [{"t": 0, "v": 0}, {"t": 1, "v": 1, "ease": "back.out(1.7)"},
                                                              {"t": 2, "v": 0.5, "hold": True}]}}]})["layers"][0]["tracks"]["x"]
    ts = [i / 10 for i in range(25)]
    src = f"const M=require({json.dumps(str(js))});const k={json.dumps(keys)};console.log(JSON.stringify({json.dumps(ts)}.map(t=>M.value(k,t))));"
    out = json.loads(subprocess.run(["node", "-e", src], capture_output=True, text=True, check=True).stdout)
    assert np.allclose(out, [S.value(keys, t) for t in ts], atol=1e-12)


# ------------------------------------------------------------------------------------------------ anchors and the spec
def test_anchors_resolve_beats_bars_words_cuts_and_offsets():
    a = lambda x: S.anchor(x, CTX)
    assert a(1.25) == 1.25
    assert a("beat:3") == 1.5 and a("beat:3.5") == 1.75 and a("bar:2") == 2.5
    assert a("word:2") == 0.7 and a("word:2.end") == 1.1
    assert a("cut:2") == 2.4 and a("end") == 6.0
    assert a("beat:3+0.1") == pytest.approx(1.6) and a("cut:1-3f") == pytest.approx(1.1)
    for bad in ("beat:99", "word:9", "nope:1", "beat:x", True):
        with pytest.raises(CapabilityError):
            a(bad)


def test_register_sets_default_ease_and_helpers_add_keys():
    sp = {"register": "bouncy", "layers": [{"id": "pill", "kind": "rect", "tracks": {"y": [{"t": "beat:1", "v": 0.1}, {"t": "beat:2", "v": 0.0}]},
                                              "anticipate": {"track": "y"}, "overshoot": {"track": "y"}}]}
    r = S.resolve(sp, CTX)
    ks = r["layers"][0]["tracks"]["y"]
    assert len(ks) == 4  # held start, wind-up, past the target, settle
    reg = S.REGISTERS["bouncy"]
    assert ks[0]["t"] == pytest.approx(0.5 - reg["lead"]) and ks[0]["v"] == pytest.approx(0.1)
    assert ks[1]["t"] == pytest.approx(0.5) and ks[1]["v"] == pytest.approx(0.1 + 0.1 * reg["anticipation"])  # back past the start
    assert ks[2]["t"] == pytest.approx(1.0) and ks[2]["v"] == pytest.approx(-ks[1]["v"] * reg["overshoot"])  # the move starts from the wind-up
    assert ks[3]["t"] == pytest.approx(1.0 + reg["settle"]) and ks[3]["v"] == 0.0
    assert ks[2]["ease"] == E.canonical("back.out(1.7)")
    calm = S.resolve({**sp, "register": "calm"}, CTX)["layers"][0]["tracks"]["y"]
    assert len(calm) == 2  # calm: no anticipation, no overshoot


def test_stagger_orders_and_lag_and_hits():
    assert S.stagger_offsets(4, 0.1) == pytest.approx([0, 0.1, 0.2, 0.3])
    assert S.stagger_offsets(5, 1.0, "center") == [2, 1, 0, 1, 2]
    assert S.stagger_offsets(5, 1.0, "edges") == [0, 1, 2, 1, 0]
    rnd = S.stagger_offsets(6, 1.0, "random", seed=3)
    assert sorted(rnd) == [0, 1, 2, 3, 4, 5] and rnd == S.stagger_offsets(6, 1.0, "random", seed=3)
    kid = {"id": "k", "kind": "rect", "tracks": {"opacity": [{"t": 0, "v": 0}, {"t": 0.3, "v": 1, "hit": "pop"}]}}
    sp = {"fps": 30, "layers": [{"group": "g", "stagger": {"each": "2f"}, "layers": [dict(kid, id=f"k{i}") for i in range(3)]},
                                {"id": "shadow", "kind": "rect", "lag": {"of": "k0", "frames": 2}}],
          "hits": [{"t": "beat:2", "kind": "accent"}]}
    r = S.resolve(sp, CTX)
    starts = [L_["tracks"]["opacity"][0]["t"] for L_ in r["layers"][:3]]
    assert starts == pytest.approx([0, 2 / 30, 4 / 30])
    assert r["layers"][3]["tracks"]["opacity"][0]["t"] == pytest.approx(2 / 30)
    assert [h["kind"] for h in r["hits"]] == ["pop", "pop", "pop", "accent"]


def test_values_hold_and_visibility():
    r = S.resolve({"layers": [{"id": "a", "in": 0.5, "out": 2.0, "tracks": {"x": [{"t": 0, "v": 0}, {"t": 1, "v": 1, "ease": "linear"},
                                                                                     {"t": 2, "v": 3, "hold": True}]}}]})
    L_ = r["layers"][0]
    assert S.value(L_["tracks"]["x"], 0.5) == pytest.approx(0.5)
    assert S.value(L_["tracks"]["x"], 1.9) == 1.0 and S.value(L_["tracks"]["x"], 2.0) == 3.0
    assert not S.state(L_, 0.2)["visible"] and S.state(L_, 1.0)["visible"] and not S.state(L_, 2.0)["visible"]
    with pytest.raises(CapabilityError):
        S.resolve({"layers": [{"id": "a"}, {"id": "a"}]})
    with pytest.raises(CapabilityError):
        S.resolve({"register": "wild", "layers": [{"id": "a"}]})


# ------------------------------------------------------------------------------------------------ blur, squircle, GL
def _square(t, w=200, h=100, speed=600):
    a = np.zeros((h, w, 4), np.float32)
    x = int(round(20 + speed * t))
    a[30:70, x:x + 40] = 255
    return a


def test_shutter_accumulate_smears_a_moving_square_and_the_check_sees_it():
    sharp = np.stack([_square(i / 30).astype(np.uint8) for i in range(6)])
    smeared = np.stack([MB.accumulate(_square, i / 30, 30, 180, 12).astype(np.uint8) for i in range(6)])
    row = smeared[3, 50, :, 3]
    assert ((row > 10) & (row < 245)).sum() >= 6  # the edges are ramps now
    assert MB.offsets(30, 180, 4) == pytest.approx([-1 / 160, -1 / 480, 1 / 480, 1 / 160])
    assert MB.check_layer(sharp, 30)["unblurred_fast_frames"]
    assert not MB.check_layer(smeared, 30)["unblurred_fast_frames"]


def test_flow_blur_leaves_still_pixels_alone_and_smears_moving_ones():
    img = np.zeros((40, 60, 3), np.float32)
    img[:, 30:] = 255
    flow = np.zeros((40, 60, 2), np.float32)
    assert np.array_equal(MB.flow_blur(img, flow), img)
    flow[..., 0] = 12
    out = MB.flow_blur(img, flow)
    assert 10 < out[20, 29, 0] < 245 and 10 < out[20, 31, 0] < 245


def test_squircle_corners_flatten_with_smoothness():
    areas = [V.matte(V.squircle(0, 0, 200, 200, 0.6, s), 200, 200).mean() for s in (0.0, 0.5, 1.0)]
    assert areas[0] > areas[1] > areas[2]
    rr = 1 - (1 - math.pi / 4) * 0.6 ** 2  # a plain rounded rectangle of radius 0.6 x half the side
    assert areas[0] == pytest.approx(rr, abs=0.01)
    assert V.matte(V.squircle(0, 0, 100, 100, 0.0, 1.0), 100, 100).mean() == pytest.approx(1.0, abs=1e-3)
    e, hl = V.corner(10, 1.0, 100)
    assert e == pytest.approx(15) and hl == pytest.approx(10 * V.KAPPA * 2)


def test_card_draws_the_plate_inside_the_matte_with_straight_alpha():
    plate = np.zeros((320, 180, 3), np.uint8)
    plate[...] = (200, 40, 10)
    c = V.card(plate, (45.5, 80, 90, 160), 0.3, 0.6)
    assert c[0, 0, 3] == 0 and c[160, 90, 3] == 255 and tuple(c[160, 90, :3]) == (200, 40, 10)
    edge = c[160, 45:50, 3]
    assert edge.min() < 255  # anti-aliased edge


def test_ported_transitions_are_mit_and_registered():
    for n in GL.PORTED:
        h = GL.header(n)
        assert h["licence"] == "MIT" and h["author"]
        e = L.lookup(f"gl-transitions/{n}")
        assert e and e["status"] == "ok"
        assert "shadertoy" not in GL.source(n).lower()
    assert GL.defaults("WhipPan") == {"direction": [-1.0, 0.0], "blur": 0.4}
    with pytest.raises(CapabilityError):
        GL.source("Ascii")


def _gl_ok() -> bool:
    try:
        GL.context()
        return True
    except CapabilityError:
        return False


@pytest.mark.skipif(not _gl_ok(), reason="no OpenGL context")
def test_gl_host_starts_on_a_and_ends_on_b():
    a = np.zeros((64, 36, 3), np.uint8)
    a[..., 0] = 200
    b = np.zeros_like(a)
    b[..., 2] = 200
    for n in GL.PORTED:
        h = GL.Host(n, 36, 64)
        assert np.abs(h.render(a, b, 0.0).astype(int) - a).max() <= 2
        assert np.abs(h.render(a, b, 1.0).astype(int) - b).max() <= 2
        mid = h.render(a, b, 0.5)
        assert mid[..., 0].mean() > 10 or mid[..., 2].mean() > 10
        h.release()
    with pytest.raises(CapabilityError):
        GL.Host("WhipPan", 36, 64, {"speed": 2})


# ------------------------------------------------------------------------------------------------ cut planner
def test_snap_tight_moves_cuts_onto_beats_and_reports():
    plan = CP.snap([0.96, 1.79, 3.3], CTX["beats"], CTX["downbeats"], style="tight", duration=5)
    to = [r["to"] for r in plan["cuts"]]
    assert to == pytest.approx([1.0, 1.75, 3.25])  # 1.79 and 3.3 go to half-beats
    assert plan["cuts"][0]["target"] == "beat" and plan["cuts"][1]["target"] == "half_beat"


def test_snap_respects_holds_min_shot_and_pull():
    plan = CP.snap([1.04, 1.9], CTX["beats"], style="tight", holds=[{"at": 0.9, "seconds": 0.5}], duration=5)
    assert plan["cuts"][0]["to"] == pytest.approx(1.04) and "hold" in plan["cuts"][0]["note"]
    plan = CP.snap([0.4, 0.55], CTX["beats"], style="tight", min_shot=0.3, duration=5)
    assert plan["cuts"][1]["to"] == pytest.approx(0.55)
    loose = CP.snap([1.2], CTX["beats"], style="loose", duration=5)
    assert loose["cuts"][0]["to"] == pytest.approx(1.2 - 0.2 * 0.6)


def test_snap_speech_prefers_pauses():
    words = [{"start": 0.0, "end": 0.4}, {"start": 0.8, "end": 1.2}, {"start": 1.25, "end": 1.6}]
    plan = CP.snap([0.65, 1.3], [], words=words, style="speech", duration=3)
    assert plan["cuts"][0]["to"] == pytest.approx(0.6) and plan["cuts"][0]["target"] == "pause"
    assert plan["cuts"][1]["to"] == pytest.approx(1.25) and plan["cuts"][1]["target"] == "word_start"


def test_apply_to_edl_moves_both_sides_of_each_cut():
    edl = {"fps": 30, "events": [{"clip": "v1", "in": 1.0, "out": 2.0}, {"clip": "v2", "in": 0.5, "out": 2.5}]}
    plan = {"cuts": [{"to": 1.1}]}
    out = CP.apply_to_edl(edl, plan, 30)
    assert out["events"][0]["out"] == pytest.approx(2.1) and out["events"][1]["in"] == pytest.approx(0.6)
    assert CP.edl_cuts(out) == [pytest.approx(1.1)]


def test_stutter_strobe_and_flash_guard():
    ev = CP.stutter([{"clip": f"v{i}"} for i in range(1, 7)], 30)
    assert [e["frames"] for e in ev] == [5, 5, 6, 6, 7, 7]
    assert sum(e["out"] - e["in"] for e in ev) == pytest.approx(36 / 30)
    st = CP.strobe({"clip": "v1", "in": 1.0}, {"clip": "v2"}, 24, every=2, cycles=3)
    assert [e["clip"] for e in st] == ["v1", "v2"] * 3 and st[2]["in"] == pytest.approx(1.0 + 2 / 24)
    g = CP.flash_guard([0.2, 0.8, 0.2, 0.8, 0.2, 0.8], 30, [2] * 6)
    assert not g["ok"] and g["risky_events"]
    assert CP.flash_guard([0.4, 0.45, 0.42], 30, [2, 2, 2])["ok"]
    with pytest.raises(CapabilityError):
        CP.stutter([{"clip": "v1"}], 30)


def test_pacing_counts_movers_and_text_across_cuts():
    r = S.resolve({"fps": 10, "duration": 2, "layers": [
        {"id": "a", "kind": "text", "tracks": {"y": [{"t": 0, "v": 0.1}, {"t": 0.5, "v": 0}]}},
        {"id": "b", "kind": "rect", "tracks": {"x": [{"t": 0, "v": 0.1}, {"t": 0.3, "v": 0}]}}]})
    rep = CP.pacing([0.8, 1.4], 2.0, None, r, endcard=1.6)
    assert rep["shots"] == 3 and rep["max_simultaneous_movers"] == 2 and rep["text_held_across_cuts"] == 1
    assert rep["endcard_share"] == pytest.approx(0.2)


# ------------------------------------------------------------------------------------------------ capabilities
def test_caps_registered_with_licences():
    caps = all_caps()
    for n in ("motion", "transition", "cutplan"):
        assert n in caps
    assert caps["motion"].version == "1.1"  # 1.1: P8.4 model and sprite layers (three.js); transition and cutplan moved on in P8.2 and P8.4
    assert caps["deliver"].version == "2.1"  # 2.1: replayable recipes for titles, motion layers and fallback clips (B7.7); 2.0: stereo audio as Premiere's own track pair, two-channel copies (B7); 1.9: music as level keys, colour and sound records (B7.4); 1.8: handoff manifest 2 (B7); 1.3: the E1 Premiere package (B3)
    for m in ("heygen-com/hyperframes", "greensock/gsap", "skia-python", "moderngl", "luigi/motion"):
        assert L.lookup(m)["status"] == "ok"
    for banned in ("python-lottie", "lottie", "shadertoy", "easings.net"):
        assert not any(banned in k.lower() for k in L.registry())


def test_cap_params_are_checked():
    with pytest.raises(CapabilityError):
        all_caps()["motion"].validate({"spec": {}})
    with pytest.raises(CapabilityError):
        all_caps()["transition"].validate({"kind": "gl", "name": "Ascii"})
    with pytest.raises(CapabilityError):
        all_caps()["transition"].validate({"squircle": {"roundness": 2}})
    with pytest.raises(CapabilityError):
        all_caps()["cutplan"].validate({"mode": "stutter", "shots": [{"clip": "v1"}]})
    with pytest.raises(CapabilityError):
        all_caps()["deliver"].validate({"motion": [{"slot": "m9"}]})


def _clip(path: Path, color: str, seconds: float = 2.0, w: int = 180, h: int = 320):
    from luigi.media import ffmpeg

    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r=30:d={seconds}", "-vf",
                "drawbox=x=iw/4:y=ih/4:w=iw/2:h=ih/2:color=white@0.8:t=fill", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


@pytest.mark.slow
def test_transition_squircle_runs_both_ways_and_reports_hits(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    for d in ("out", "in"):
        r = run("transition", {"a": a, "b": b}, {"at": 0.4, "dur": 0.3, "width": 180, "height": 320, "samples": 3, "squircle": {"direction": d}})
        assert r.qc["ok"] and r.metrics["transition_frames"] > 9
        hits = json.loads(Path(r.files["hits"]).read_text())
        assert hits[0]["kind"] == "start" and hits[0]["t"] == pytest.approx(0.4)
    from luigi.edit.videoio import decode

    f = decode(r.files["video"], 180, 320, 30, "rgb24")
    assert f[0, 160, 90, 0] > 150 and f[-1, 160, 90, 2] > 150  # starts on a (red), ends on b (blue)


@pytest.mark.slow
@pytest.mark.skipif(not _gl_ok(), reason="no OpenGL context")
def test_transition_gl_runs(tmp_path):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    r = run("transition", {"a": a, "b": b}, {"kind": "gl", "name": "CrossZoom", "at": 0.3, "dur": 0.3, "width": 180, "height": 320})
    assert r.metrics["kind"] == "gl:CrossZoom" and r.models[-1] == "gl-transitions/CrossZoom"


@pytest.mark.slow
def test_cutplan_stutter_and_rhythm(tmp_path):
    clips = {f"v{i}": _clip(tmp_path / f"c{i}.mp4", c) for i, c in enumerate(("red", "green", "blue"), 1)}
    r = run("cutplan", clips, {"mode": "stutter", "width": 180, "height": 320,
                               "shots": [{"clip": "v1"}, {"clip": "v2"}, {"clip": "v3"}], "tail": {"clip": "v1", "in": 0.5, "dur": 0.5}})
    edl = json.loads(Path(r.files["edl"]).read_text())
    assert [e["clip"] for e in edl["events"]] == ["v1", "v2", "v3", "v1"] and r.metrics["burst_seconds"] == pytest.approx(16 / 30, abs=1e-3)
    beats = tmp_path / "beats.json"
    beats.write_text(json.dumps({"beats": [0.5, 1.0, 1.5, 2.0], "downbeats": [0.5]}))
    e2 = tmp_path / "edl.json"
    e2.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.2, "out": 1.17}, {"clip": "v2", "in": 0.2, "out": 1.2}]}))
    r = run("cutplan", {"edl": e2, "beats": beats, **clips}, {"mode": "rhythm", "width": 180, "height": 320})
    assert r.metrics["moved"] == 1 and r.metrics["on_grid_share"] == 1.0 and "timeline" in r.files and "preview" in r.files


@pytest.mark.slow
@pytest.mark.skipif(not HF.available(), reason="HyperFrames runtime not installed")
def test_motion_renders_prores_4444_with_straight_alpha(tmp_path):
    from luigi.edit.videoio import decode

    sp = {"fps": 30, "width": 200, "height": 356, "duration": 0.5, "layers": [
        {"id": "half", "kind": "rect", "box": [0.1, 0.1, 0.4, 0.2], "style": {"fill": "#ffffff"}, "tracks": {"opacity": [{"t": 0, "v": 0.5}]}},
        {"id": "m", "kind": "rect", "box": [0.3, 0.6, 0.4, 0.2], "style": {"fill": "#e8572a", "radius": 0.3},
         "tracks": {"x": [{"t": 0, "v": -0.4}, {"t": 0.4, "v": 0.3, "ease": "default"}]}}]}
    r = run("motion", {}, {"spec": sp, "workers": 1})
    assert r.qc["ok"], r.qc
    assert r.metrics["frames"] == 15 and r.metrics["width"] == 200
    a = decode(r.files["motion"], 200, 356, 30, "rgba")
    px = a[0, 50, 50]
    assert abs(int(px[3]) - 128) <= 3 and px[0] > 245  # straight alpha: white stays white at half opacity
    assert json.loads(Path(r.files["resolved"]).read_text())["layers"][1]["tracks"]["x"][1]["ease"]["kind"] == "bezier"


@pytest.mark.slow
def test_deliver_burns_a_motion_layer_and_gives_it_a_track(tmp_path):
    from test_edit_p5 import clip, speechy, words

    from luigi.edit.caps import deliver as D
    from luigi.edit.videoio import Writer, decode

    a = clip(tmp_path / "a.mp4", 2.0, colour=(150, 110, 90), sound=speechy(2.0, [(0.2, 1.2)]))
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.0, "out": 2.0, "label": "only"}]}))
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("hello", 0.2, 0.8)])}))
    mov = tmp_path / "m.mov"  # a stand-in motion render: a green box with alpha, 0.5 s
    with Writer(mov, 1080, 1920, 30, "prores4444") as wr:
        for _ in range(15):
            f = np.zeros((1920, 1080, 4), np.uint8)
            f[200:400, 200:400] = (0, 255, 0, 255)
            wr.write(f)
    r = run("deliver", {"edl": edl, "v1": a, "transcript": tr, "m1": mov},
            {"name": "t", "aspects": ["9:16"], "prores": False, "motion": [{"slot": "m1", "at": 1.0, "label": "badge"}]},
            cache_root=tmp_path / "cache")
    pkg = Path(r.files["package"])
    assert (pkg / "layers" / "t_badge_9x16_4444.mov").is_file()
    master = next(Path(r.files["package"]).parent.glob("masters/t_9x16_h264.mp4"))
    fr = decode(master, 1080, 1920, 30, "rgb24")
    assert fr[10, 300, 300, 1] < 200 and fr[35, 300, 300, 1] > 200 and fr[50, 300, 300, 1] < 200  # shows from 1.0 s for 0.5 s
    assert "luigi/motion" in r.models
    if D.otio_available():
        import opentimelineio as otio

        tl = otio.adapters.read_from_file(str(pkg / "xml" / "t_9x16.otio"))
        names = [t.name for t in tl.tracks]
        assert names[:4] == ["V1 picture", "V2 cutaways", "V3 motion", "V4 captions"]
        clips = list(tl.tracks[2].find_clips())
        assert len(clips) == 1 and tl.tracks[2].range_of_child(clips[0]).start_time.to_frames() == 30


def test_defaults_follow_round_1_picks():
    """Ravindra's P8.1 picks (25 Nov 2026) are the defaults; every register and transition stays selectable."""
    from luigi.edit.caps.transition import SQUIRCLE, register_for

    tr = all_caps()["transition"].validate({})
    assert SQUIRCLE["smoothness"] == 0.6 and tr["shutter"] == 180 and tr["samples"] == 8
    assert register_for(tr) == "calm" and register_for({**tr, "kind": "gl"}) == "standard"
    for reg in S.REGISTERS:
        assert register_for(all_caps()["transition"].validate({"register": reg})) == reg
    for name in GL.PORTED:
        all_caps()["transition"].validate({"kind": "gl", "name": name})
    assert S.resolve({"layers": [{"id": "a"}]})["register"] == "standard"
    assert S.resolve({"layers": [{"id": "a"}]})["motion_blur"] == {"shutter": 180, "samples": 8}
    assert all_caps()["cutplan"].validate({})["style"] == "tight" and CP.STYLES["tight"]["tolerance"] == 0.08 and CP.STYLES["tight"]["half"]
    assert [e["frames"] for e in CP.stutter([{"clip": "v1"}] * 6, 30)] == [5, 5, 6, 6, 7, 7]
