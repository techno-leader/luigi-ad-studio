"""B7.3: moves, constant speed and transitions as Premiere's own keys, speed and transitions, where proven."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import run
from luigi.edit.caps import deliver as D
from luigi.edit.contract import CapabilityError
from luigi.edit.motion import eases as EA
from luigi.export import fcp7 as X
from luigi.export import handoff as HO
from luigi.export import moverender as MR
from luigi.export import moves as MV
from luigi.export import nativemotion as NM
from luigi.export.adobe import capability as CAP
from luigi.export.adobe import livecheck as LC
from luigi.export.adobe import mapping as MAP
from luigi.media import ffmpeg
from luigi.safety import media_arg

FPS = 30.0
SIZE = (1080, 1920)
NEW_ROWS = ("xml.keyframes.position", "xml.keyframes.rotation", "xml.keyframes.opacity", "xml.keyframes.bezier", "xml.transition.dip_black", "xml.transition.dip_white",
            "xml.speed.0_5", "xml.speed.2", "xml.speed.0_4")


# ---------------------------------------------------------------- the ease maths
def _cubic(p0, p1, p2, p3, s):
    return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s * s * p2 + s ** 3 * p3


@pytest.mark.parametrize("ease", ["out_cubic", "in_out", "ease", "out_back", "in_back", [0.2, 0.9, 0.4, 1.3]])
def test_bezier_handles_draw_the_same_curve_as_the_ease(ease):
    """The two keys and their handles, drawn as Premiere draws a bezier stretch (a cubic through the key, its handle,
    the next key's handle and the next key, in time and value), pass through the ease's own value at every time."""
    e = EA.canonical(ease)
    f0, f1, v0, v1 = 12, 57, 100.0, 132.5
    (ot, ov), (it, iv) = MV.handles(e, f0, f1, v0, v1)
    assert ot >= 0 >= it  # the out handle points forward, the in handle back
    pts_t = (f0, f0 + ot, f1 + it, f1)
    pts_v = (v0, v0 + ov, v1 + iv, v1)
    for s in np.linspace(0, 1, 41):
        t, v = _cubic(*pts_t, s), _cubic(*pts_v, s)
        assert v == pytest.approx(v0 + (v1 - v0) * EA.curve(e, (t - f0) / (f1 - f0)), abs=1e-6)


def test_bezier_handles_of_a_position_move_are_per_axis():
    (ot, ov), (it, iv) = MV.handles(EA.canonical("out_cubic"), 0, 30, (0.5, 0.5), (0.6, 0.4))
    assert ot == pytest.approx(0.33 * 30) and ov == pytest.approx((0.1, -0.1)) and iv == pytest.approx((0.0, 0.0))
    with pytest.raises(ValueError):
        MV.handles(EA.canonical("power3.out"), 0, 30, 0.0, 1.0)  # not a cubic bezier: it has no handles to give


@pytest.mark.parametrize("prop,ease,v0,v1", [("scale", "out_cubic", 100.0, 125.0), ("rotation", "power3.inOut", 0.0, 12.0),
                                             ("opacity", {"spring": {"stiffness": 170, "damping": 12}}, 100.0, 20.0),
                                             ("position", "in_out", (0.5, 0.5), (0.62, 0.41)), ("scale", "steps(4)", 100.0, 140.0)])
def test_baked_keys_hold_any_ease_within_the_tolerance(prop, ease, v0, v1):
    tol = MAP.load()["bake_tolerance"]
    ks = [(5, v0, EA.canonical("linear")), (50, v1, EA.canonical(ease))]
    baked = MV.bake(prop, ks, FPS, tol, SIZE)
    assert baked[0][0] == 5 and baked[-1][0] == 50 and all(b > a for (a, _), (b, _) in zip(baked, baked[1:], strict=False))
    assert MV.bake_error(prop, ks, baked, FPS, SIZE) <= MV.tolerance(prop, tol) + 1e-9
    assert len(baked) < 46  # fewer keys than one per frame


def test_a_linear_move_bakes_to_its_own_two_keys():
    ks = [(0, 100.0, EA.canonical("linear")), (60, 120.0, EA.canonical("linear"))]
    assert MV.bake("scale", ks, FPS, MAP.load()["bake_tolerance"], SIZE) == [(0, 100.0), (60, 120.0)]


def test_value_at_holds_outside_the_keys_and_eases_between():
    ks = MV.parse({"keys": [{"at": 0.5, "scale": 100}, {"at": 1.5, "scale": 120, "ease": "out_cubic"}]}, 90, FPS, "event 1")["scale"]
    assert MV.value_at(ks, 0, FPS) == 100 and MV.value_at(ks, 90, FPS) == 120
    assert MV.value_at(ks, 30, FPS) == pytest.approx(110.0 + 0.0 * 1 + 10.0 * (2 * EA.curve(EA.canonical("out_cubic"), 0.5) - 1), abs=1e-9)


@pytest.mark.parametrize("move,msg", [({"keys": []}, "move needs keys"), ({"keys": [{"scale": 100}]}, "needs at"),
                                      ({"keys": [{"at": 9, "scale": 100}]}, "outside the clip"), ({"keys": [{"at": 0, "zoom": 2}]}, "unknown zoom"),
                                      ({"keys": [{"at": 0, "opacity": 120}]}, "opacity is a percent"), ({"keys": [{"at": 0, "position": [1]}]}, r"position is \[x, y\]"),
                                      ({"keys": [{"at": 0, "scale": 100}, {"at": 0.01, "scale": 110}]}, "two scale keys at frame 0"),
                                      ({"keys": [{"at": 0, "scale": 100, "ease": "wobbly"}]}, "unknown ease")])
def test_a_bad_move_is_refused_with_why(move, msg):
    with pytest.raises(CapabilityError, match=msg):
        MV.parse(move, 60, FPS, "event 1")


def test_coverage_finds_the_first_frame_that_shows_past_the_edge():
    ok = MV.parse({"keys": [{"at": 0, "scale": 100}, {"at": 1, "scale": 120}]}, 60, FPS, "e")
    assert MV.covered(ok, 60, *SIZE, FPS) is None
    out = MV.parse({"keys": [{"at": 0, "scale": 110, "position": [0.5, 0.5]}, {"at": 1, "position": [0.6, 0.5]}]}, 60, FPS, "e")
    f = MV.covered(out, 60, *SIZE, FPS)
    assert f is not None and 0 < f < 30  # 10% larger leaves 5% each side: the slide uncovers the left edge partway
    turned = MV.parse({"keys": [{"at": 0, "rotation": 2}]}, 60, FPS, "e")
    assert MV.covered(turned, 60, *SIZE, FPS) == 0  # any turn at 100% shows the corners


# ---------------------------------------------------------------- the mapping table
def test_the_mapping_names_only_operations_of_the_capability_table():
    doc = MAP.load()
    assert MAP.check(doc) == []
    for name, e in doc["effects"].items():
        if e["mode"] == "native":
            assert all(r in CAP.OPERATIONS for r in e["relies_on"]), name
    assert set(NEW_ROWS) <= set(CAP.OPERATIONS)
    assert {"speed.ramp", "transition.designed", "motion_layer", "camera", "move.with_speed", "move.outside_frame"} <= set(MAP.rendered_only(doc))


def test_a_mapping_with_a_typo_row_or_a_bridge_route_is_not_believed(tmp_path):
    doc = json.loads(MAP.PATH.read_text())
    doc["effects"]["move.scale"]["relies_on"] = ["xml.keyframes.scael"]
    doc["effects"]["move.opacity"]["route"] = "bridge"
    doc["effects"]["speed.constant"]["speeds"]["1.50"] = "xml.speed.1_5"
    doc["effects"]["move.ease.bezier"]["proven"]["properties"].append("position")
    bad = MAP.check(doc)
    assert any("speed 1.50 is not a speed" in b for b in bad) and any("xml.speed.1_5 is not an operation" in b for b in bad)
    assert any("proven property position" in b for b in bad)
    assert any("xml.keyframes.scael is not an operation" in b for b in bad) and any("bridge route is not built" in b for b in bad)
    p = tmp_path / "mapping.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="mapping"):
        MAP.load(p)


# ---------------------------------------------------------------- the plan, against recorded tables
def _table_dir(tmp_path, passing=(), failing=()):
    """A copy of the recorded tables with rows set to pass (as a probe run would record them) or taken out."""
    d = tmp_path / "caps"
    shutil.copytree(CAP.DIR, d)
    for f in d.glob("*.json"):
        doc = json.loads(f.read_text())
        for r in passing:
            doc["operations"][r] = {"source": "probe", "probed_at": "2026-12-14T15:44:56+05:30", "status": "pass", "detail": "test"}
        for r in failing:
            doc["operations"].pop(r, None)
        f.write_text(json.dumps(doc, indent=1))
    return d


def _edl(**kw):
    ev = [{"i": 0, "in_f": 30, "out_f": 90, "tl_f": 0, "dur_f": 60, "label": "a"},
          {"i": 1, "in_f": 30, "out_f": 90, "tl_f": 60, "dur_f": 60, "label": "b"},
          {"i": 2, "in_f": 30, "out_f": 60, "tl_f": 120, "dur_f": 60, "label": "c", "speed": 0.5}]
    ev[0]["move"] = MV.parse(kw.get("move", {"keys": [{"at": 0, "scale": 100}, {"at": 1.5, "scale": 118, "ease": "out_cubic"}]}), 60, FPS, "event 1")
    ev[1]["transition"] = {"kind": kw.get("kind", "dissolve"), "effect": D.TRANSITIONS[kw.get("kind", "dissolve")], "frames": 10}
    cut = [{"j": 0, "in_f": 10, "tl_f": 20, "dur_f": 30, "label": "x", "move": MV.parse({"keys": [{"at": 0, "opacity": 100}, {"at": 0.5, "opacity": 40}]}, 30, FPS, "c")}]
    return {"events": ev, "cutaways": cut, "frames": 180}


def test_on_todays_table_scale_opacity_and_dissolve_are_native_and_the_rest_says_why():
    pl = NM.plan(_edl(), "9:16", *SIZE, FPS)
    assert pl["shot-1"]["native"] and pl["shot-1"]["relies_on"] == ["xml.import", "xml.keyframes.scale"]
    assert pl["shot-1"]["ease"] == {"scale": "baked"}  # bezier keys are not proven yet: the ease is baked into linear keys
    assert pl["transition-shot-2"]["native"]
    # xml.speed.0_5 failed on the second probe of 14 Dec (the out point in the file is not where the writer means it): rendered
    assert not pl["shot-3"]["native"] and pl["shot-3"]["relies_on"] == ["xml.import", "xml.speed.0_5"] and "xml.speed.0_5" in pl["shot-3"]["why"]
    assert pl["cutaway-1"]["native"] and pl["cutaway-1"]["relies_on"] == ["xml.import", "xml.keyframes.opacity"]  # proven on that probe
    dip = NM.plan(_edl(kind="dip_black"), "9:16", *SIZE, FPS)["transition-shot-2"]
    assert not dip["native"] and "xml.transition.dip_black" in dip["why"]


def test_with_every_row_proven_everything_is_native_and_beziers_get_handles(tmp_path):
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    pl = NM.plan(_edl(kind="dip_white"), "9:16", *SIZE, FPS, folder=d)
    assert all(p["native"] for p in pl.values())
    assert pl["shot-1"]["ease"] == {"scale": "bezier"} and "xml.keyframes.bezier" in pl["shot-1"]["relies_on"]
    mv = NM.plan(_edl(move={"keys": [{"at": 0, "scale": 110, "position": [0.5, 0.5]}, {"at": 1, "position": [0.52, 0.5], "ease": "out_cubic"}]}), "9:16", *SIZE, FPS, folder=d)
    assert mv["shot-1"]["ease"] == {"scale": "linear", "position": "baked"}  # position never takes bezier handles: in the XML those are spatial


def test_a_sped_clip_is_written_in_its_scaled_frames():
    """FCP7 XML counts a sped clip's in, out and duration in its own speed-scaled frames, and Premiere starts it at
    source frame in x speed (the second probe of 14 Dec 2026: in 30 became source 12 at 0.4 and 60 at 2)."""
    assert [X.scaled_frame(30, k) for k in (0.5, 2.0, 0.4, None)] == [60, 15, 75, 30]
    assert X.speed_error(30, 2.0) == 0 and X.speed_error(31, 2.0) == pytest.approx(1.0) and X.speed_error(31, 0.4) == pytest.approx(0.2)
    for k, src_in, frames in ((2.0, 30, 40), (0.4, 30, 90), (0.5, 33, 60)):
        s = X.Sequence("m", 1080, 1920, "30/1", 120, video_tracks=["V1"])
        s.add_file(X.File("a", "media/a.mov", 240))
        s.add(X.Clip("c", "c", "a", "video", 0, 0, frames, src_in, speed=k))
        c = next(x for x in X.read(X.to_xml(s, "/pkg"))["clips"] if x["name"] == "c")
        assert c["out"] - c["in"] == frames and c["src_in"] == pytest.approx(X.scaled_frame(src_in, k) * k)
        assert c["src_out"] - c["src_in"] == pytest.approx(frames * k)  # the source frames it plays
    s = X.Sequence("m", 1080, 1920, "30/1", 120, video_tracks=["V1"])
    s.add_file(X.File("a", "media/a.mov", 240))
    with pytest.raises(ValueError, match="past the end"):  # at 2, 120 frames of timeline need 240 frames of source from 30
        s.add(X.Clip("c", "c", "a", "video", 0, 0, 120, 30, speed=2.0))


def test_a_speed_that_cannot_start_on_its_frame_is_rendered(tmp_path):
    """Native only when the source frame divided by the speed is whole: a part-frame start puts Premiere's picture off
    the master's (which draws floor(j x speed) from the first frame) on some frames."""
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    e = _edl()
    for sp, odd, even in ((2.0, 31, 30), (0.4, 31, 30), (0.4, 3, 2)):
        e["events"][2].update(speed=sp, in_f=odd)  # at 2 and 0.4 the XML starts on even source frames only
        pl = NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]
        assert not pl["native"] and f"source frame {odd} is not a whole frame of the clip's scaled time" in pl["why"], (sp, odd)
        e["events"][2]["in_f"] = even
        assert NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]["native"], (sp, even)
    e["events"][2].update(speed=0.5, in_f=31)  # at 0.5 every frame is a whole scaled frame
    assert NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]["native"]
    del e["events"][2]["in_f"]  # no first frame known: fail closed
    assert "first source frame is not known" in NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]["why"]


def test_a_sped_shot_with_dialogue_or_beside_a_transition_is_rendered(tmp_path):
    """deliver refuses both; the plan fails closed on them too, for an EDL that did not come through deliver."""
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    e = _edl()
    e["events"][2]["audio"] = "media/c.wav"
    assert "speech at another speed is not offered" in NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]["why"]
    e = _edl()
    e["events"][2]["transition"] = {"kind": "dissolve", "effect": D.TRANSITIONS["dissolve"], "frames": 10}
    pl = NM.plan(e, "9:16", *SIZE, FPS, folder=d)
    assert not pl["transition-shot-3"]["native"] and "a speed change beside it (shot-3)" in pl["transition-shot-3"]["why"]
    assert pl["transition-shot-2"]["native"]  # the one between two unsped shots is not affected


def test_a_sped_clip_beside_a_rendered_transition_is_rendered_too(tmp_path):
    """e1 trims the clips beside a rendered transition by half its length in source frames: a 10-frame dip before a
    clip at 0.5 from frame 30 would write source 35 where the master draws 32. So that clip is rendered as well, for a
    transition rendered for any reason (here an unproven dip)."""
    d = _table_dir(tmp_path, passing=tuple(r for r in NEW_ROWS if r != "xml.transition.dip_black"))
    e = _edl()
    e["events"][2]["transition"] = {"kind": "dip_black", "effect": D.TRANSITIONS["dip_black"], "frames": 10}
    pl = NM.plan(e, "9:16", *SIZE, FPS, folder=d)
    assert not pl["transition-shot-3"]["native"]
    assert not pl["shot-3"]["native"] and "a rendered transition beside it (transition-shot-3)" in pl["shot-3"]["why"]
    e = _edl()  # with no transition beside it, the same sped clip stays native
    assert NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]["native"]


def test_the_dips_are_written_as_fcp7s_dip_to_color_dissolve():
    """Premiere took effectid Dip to Black (its own name, not an FCP7 effect) as a plain dissolve on 14 Dec. The dips are
    now FCP7's Dip to Color Dissolve with their colour; Premiere's names for them come from mapping.json."""
    for which, rgb, name in (("dip_black", [0, 0, 0], "Dip to Black"), ("dip_white", [255, 255, 255], "Dip to White")):
        s = X.Sequence("m", 1080, 1920, "30/1", 120, video_tracks=["V1"])
        s.add_file(X.File("a", "media/a.mov", 240))
        s.add(X.Clip("one", "one", "a", "video", 0, 0, 60, 30))
        s.add(X.Clip("two", "two", "a", "video", 0, 60, 120, 120))
        s.transitions.append(X.Transition(0, 60, 10, MAP.effect(f"transition.{which}")["xml"]))
        xml = X.to_xml(s, "/pkg")
        assert "<effectid>Dip to Color Dissolve</effectid>" in xml and "<parameterid>color</parameterid>" in xml and "<alpha>255</alpha>" in xml
        (t,) = X.read(xml)["transitions"]
        assert t["color"] == rgb and MAP.premiere_name(t["name"], t["color"]) == name
        seen = {"transitions": [{"name": name, "start": 55 * 8467200000, "end": 65 * 8467200000}], "video": []}
        assert LC.natives_arrived({"rate_fps": 30.0, "transitions": [t], "clips": []}, seen)["ok"]
    bad = MAP.load()
    bad = {**bad, "effects": {**bad["effects"], "transition.dip_black": {**bad["effects"]["transition.dip_black"],
                                                                         "xml": {**bad["effects"]["transition.dip_black"]["xml"], "color": [0, 0, 256]}}}}
    assert any("color must be three whole numbers" in x for x in MAP.check(bad))
    assert MAP.check(MAP.load()) == []


def test_a_speed_is_native_only_at_a_speed_its_own_row_proves(tmp_path):
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    for sp, native, row in ((2.0, True, "xml.speed.2"), (0.4, True, "xml.speed.0_4"), (0.5, True, "xml.speed.0_5"), (1.5, False, None), (0.25, False, None)):
        e = _edl()
        e["events"][2]["speed"] = sp
        pl = NM.plan(e, "9:16", *SIZE, FPS, folder=d)["shot-3"]
        assert pl["native"] is native, sp
        if native:
            assert pl["relies_on"] == ["xml.import", row]
        else:
            assert f"speed {sp:g} has no probe row" in pl["why"] and "0.4, 0.5, 2" in pl["why"]
    one = _table_dir(tmp_path / "one", passing=("xml.speed.2",))
    e = _edl()
    e["events"][2]["speed"] = 0.4
    assert "no recorded Premiere proves xml.speed.0_4" in NM.plan(e, "9:16", *SIZE, FPS, folder=one)["shot-3"]["why"]  # 2 proven is not 0.4 proven


def test_bezier_keys_only_in_the_shape_the_probe_proves(tmp_path):
    """xml.keyframes.bezier tests Scale, one out_cubic stretch, at fit 100. Rotation and opacity eases, a second
    stretch, another ease and another fit are baked into linear keys, even with every row proven."""
    d = _table_dir(tmp_path, passing=NEW_ROWS)

    def route(move):
        return NM.plan(_edl(move=move), "9:16", *SIZE, FPS, folder=d)["shot-1"]["ease"]
    assert route({"keys": [{"at": 0, "scale": 100}, {"at": 1.5, "scale": 118, "ease": "out_cubic"}]}) == {"scale": "bezier"}
    assert route({"keys": [{"at": 0, "rotation": 0}, {"at": 1.5, "rotation": -3, "ease": "out_cubic"}, {"at": 1.9, "rotation": 0}]}) == {"rotation": "baked"}
    assert NM.ease_route({"rotation": MV.parse({"keys": [{"at": 0, "rotation": 0}, {"at": 1, "rotation": 4, "ease": "out_cubic"}]}, 60, FPS, "e")["rotation"],
                          "opacity": MV.parse({"keys": [{"at": 0, "opacity": 100}, {"at": 1, "opacity": 40, "ease": "out_cubic"}]}, 60, FPS, "e")["opacity"]},
                         MAP.bezier_proven()) == {"rotation": "baked", "opacity": "baked"}
    assert route({"keys": [{"at": 0, "scale": 100}, {"at": 0.8, "scale": 110, "ease": "out_cubic"}, {"at": 1.6, "scale": 120, "ease": "out_cubic"}]}) == {"scale": "baked"}
    assert route({"keys": [{"at": 0, "scale": 100}, {"at": 1.5, "scale": 118, "ease": "in_out"}]}) == {"scale": "baked"}
    tracks = MV.parse({"keys": [{"at": 0, "scale": 100}, {"at": 1, "scale": 120, "ease": "out_cubic"}]}, 60, FPS, "e")
    m100, _o, w100 = NM.params(tracks, {"scale": "bezier"}, 0, 100.0, FPS, SIZE)
    m140, _o, w140 = NM.params(tracks, {"scale": "bezier"}, 0, 140.0, FPS, SIZE)
    assert w100["scale"]["form"] == "bezier" and len(m100["scale"].keys) == 2
    assert w140["scale"]["form"] == "baked" and "fit is 100; this clip's fit is 140" in w140["scale"]["why"]  # the originals' cover fit is not the proven one
    assert all(k[2] is None and k[3] is None for k in m140["scale"].keys)


def test_a_missing_row_makes_its_element_fall_back_and_a_transition_beside_it_too(tmp_path):
    d = _table_dir(tmp_path, failing=("xml.keyframes.scale",))
    pl = NM.plan(_edl(), "9:16", *SIZE, FPS, folder=d)
    assert not pl["shot-1"]["native"] and "no recorded Premiere proves xml.keyframes.scale" in pl["shot-1"]["why"]
    assert not pl["transition-shot-2"]["native"] and "the clip beside it is rendered (shot-1)" in pl["transition-shot-2"]["why"]


def test_keys_on_a_speed_change_and_a_move_past_the_edge_are_never_native(tmp_path):
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    e = _edl()
    e["events"][2]["move"] = MV.parse({"keys": [{"at": 0, "scale": 100}, {"at": 1, "scale": 110}]}, 60, FPS, "e")
    e["events"][0]["move"] = MV.parse({"keys": [{"at": 0, "rotation": 0}, {"at": 1, "rotation": 4}]}, 60, FPS, "e")
    pl = NM.plan(e, "9:16", *SIZE, FPS, folder=d)
    assert not pl["shot-3"]["native"] and "speed change" in pl["shot-3"]["why"]
    assert not pl["shot-1"]["native"] and "past the edge" in pl["shot-1"]["why"] and "first at frame 1" in pl["shot-1"]["why"]


def test_params_encode_scale_on_the_fit_position_as_center_and_keys_in_file_frames(tmp_path):
    tracks = MV.parse({"keys": [{"at": 0, "scale": 100, "position": [0.5, 0.5], "opacity": 100}, {"at": 1, "scale": 120, "position": [0.6, 0.4], "opacity": 50}]}, 60, FPS, "e")
    motion, opacity, written = NM.params(tracks, {"scale": "linear", "position": "linear", "opacity": "linear"}, 30, 140.0, FPS, SIZE)
    assert motion["scale"].keys == [(30, 140.0, None, None), (60, 168.0, None, None)]  # 100% and 120% of a 140% cover fit
    assert motion["center"].keys == [(30, (0.0, 0.0), None, None), (60, pytest.approx((0.1, -0.1)), None, None)]  # frame: x 0.6 is horiz 0.1
    assert opacity.keys == [(30, 100.0, None, None), (60, 50.0, None, None)] and written["scale"] == {"keys": 2, "form": "linear"}
    bez = MV.parse({"keys": [{"at": 0, "scale": 100}, {"at": 1, "scale": 106, "ease": "out_cubic"}]}, 60, FPS, "e")
    m2, _o, w2 = NM.params(bez, {"scale": "bezier"}, 0, 100.0, FPS, SIZE)
    (w0, v0, i0, o0), (w1, v1, i1, o1) = m2["scale"].keys
    assert (w0, w1, i0, o1) == (0, 30, None, None) and o0 == pytest.approx((9.9, 6.0)) and i1 == pytest.approx((-9.6, 0.0)) and w2["scale"]["form"] == "bezier"


# ---------------------------------------------------------------- the writer
def test_the_writer_round_trips_keys_speed_and_a_transition():
    s = X.Sequence("m", 1080, 1920, "30/1", 120, video_tracks=["V1 shots"])
    s.add_file(X.File("a", "media/a.mov", 240))
    s.add_file(X.File("b", "media/b.mov", 240))
    c = s.add(X.Clip("shot-1", "one", "a", "video", 0, 0, 60, 30, scale=100.0, speed=0.5))
    c.motion = {"scale": X.Param(100.0, [(30, 100.0, None, (9.9, 20.0)), (90, 120.0, (-19.2, 0.0), None)]), "center": X.Param((0.0, 0.0), [(30, (0.0, 0.0), None, None), (90, (0.1, 0.0), None, None)])}
    c.opacity = X.Param(100.0, [(30, 100.0, None, None), (60, 50.0, None, None)])
    s.add(X.Clip("shot-2", "two", "b", "video", 0, 60, 120, 40, scale=100.0))
    s.transitions.append(X.Transition(0, 60, 10, MAP.effect("transition.dissolve")["xml"]))
    back = X.read(X.to_xml(s, "/pkg"))
    a, b = (next(x for x in back["clips"] if x["name"] == n) for n in ("one", "two"))
    # read back at the cut, as the clips were made; the clip at 0.5 counts its in and out in its scaled frames (source 30 is in 60)
    assert (a["start"], a["end"], a["in"], a["out"], b["start"], b["in"]) == (0, 60, 60, 120, 60, 40) and (a["src_in"], a["src_out"]) == (30.0, 60.0)
    assert back["transitions"] == [{"track": 0, "cut": 60, "frames": 10, "name": "Cross Dissolve"}]
    assert a["speed"] == 0.5 and a["keys"]["scale"] == [(30, 100.0, True), (90, 120.0, True)] and a["keys"]["center"][1] == (90, (0.1, 0.0), False)
    assert a["keys"]["opacity"] == [(30, 100.0, False), (60, 50.0, False)]
    xml = X.to_xml(s, "/pkg")
    assert "<duration>480</duration>" in xml  # the sped clipitem's own duration counted in its scaled frames too (its <file> keeps 240)
    assert "<end>-1</end>" in xml and "<start>-1</start>" in xml and "<out>125</out>" in xml and "<in>35</in>" in xml  # Premiere's form for a centred transition (the sped clip's handle in its scaled frames)


def test_a_transition_without_handles_or_of_odd_length_is_refused():
    s = X.Sequence("m", 1080, 1920, "30/1", 120)
    s.add_file(X.File("a", "media/a.mov", 60))
    s.add(X.Clip("shot-1", "one", "a", "video", 0, 0, 60, 0))
    s.add(X.Clip("shot-2", "two", "a", "video", 0, 60, 120, 0))
    s.transitions.append(X.Transition(0, 60, 10, MAP.effect("transition.dissolve")["xml"]))
    with pytest.raises(ValueError, match="needs 5 frames of handle"):
        X.to_xml(s, "/pkg")
    s.transitions[0] = X.Transition(0, 50, 10, MAP.effect("transition.dissolve")["xml"])
    with pytest.raises(ValueError, match="not between two clips"):
        X.to_xml(s, "/pkg")


# ---------------------------------------------------------------- the EDL
def _src(d: Path, name: str, pattern: str = "testsrc2", seconds: float = 4.0) -> Path:
    p = d / name
    if not p.exists():
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{pattern}=size=1080x1920:rate=30:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=f=440:duration={seconds}", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", media_arg(p)])
    return p


def test_the_edl_takes_speed_moves_and_transitions_and_refuses_what_is_not_offered(tmp_path):
    slots = {"v1": _src(tmp_path, "a.mp4"), "v2": _src(tmp_path, "b.mp4")}
    e = D.parse_edl({"events": [{"clip": "v1", "in": 0.5, "out": 1.5, "move": {"keys": [{"at": 0, "scale": 100}]}},
                                {"clip": "v2", "in": 0.5, "out": 1.5, "audio": None, "transition": {"kind": "dip_black", "dur": 0.3}},
                                {"clip": "v1", "in": 2.0, "out": 2.5, "audio": None, "speed": 0.5}]}, slots, ["9:16"], FPS)
    assert [x["dur_f"] for x in e["events"]] == [30, 30, 30] and e["frames"] == 90 and e["events"][2]["tl_f"] == 60  # half speed: 15 source frames, 30 on the timeline
    assert e["events"][1]["transition"] == {"kind": "dip_black", "effect": "transition.dip_black", "frames": 10} and D.motion_features(e)
    bad = [({"events": [{"clip": "v1", "in": 0, "out": 1, "speed": 2}]}, '"audio": null'),
           ({"events": [{"clip": "v1", "in": 0, "out": 1, "transition": {"kind": "dissolve", "dur": 0.2}}]}, "no event before it"),
           ({"events": [{"clip": "v1", "in": 0, "out": 1}, {"clip": "v2", "in": 0.5, "out": 1, "transition": {"kind": "whip", "dur": 0.2}}]}, "designed transitions"),
           ({"events": [{"clip": "v1", "in": 0, "out": 1}, {"clip": "v2", "in": 0.05, "out": 1, "transition": {"kind": "dissolve", "dur": 0.4}}]}, "needs 6 frames of source"),
           ({"events": [{"clip": "v1", "in": 0, "out": 1, "audio": None, "speed": 0.5}, {"clip": "v2", "in": 0.5, "out": 1, "transition": {"kind": "dissolve", "dur": 0.2}}]},
            "beside a speed change"),
           ({"events": [{"clip": "v1", "in": 0, "out": 1}], "cutaways": [{"clip": "v2", "in": 0, "at": 0, "dur": 0.5, "speed": 2}]}, "a cutaway takes a move")]
    for doc, msg in bad:
        with pytest.raises(CapabilityError, match=msg):
            D.parse_edl(doc, slots, ["9:16"], FPS)


# ---------------------------------------------------------------- the reference picture
def test_the_reference_draws_a_move_as_the_matrix_says(tmp_path):
    """A picture with one bright square, scaled to 150% and slid right: the square lands where moves.matrix sends it."""
    w, h = 64, 96
    img = np.zeros((h, w, 3), np.float32)
    img[40:48, 28:36] = 1.0  # an 8 px square around the centre (32, 44)
    v = {"scale": 150.0, "position": (0.6, 0.5), "rotation": 0.0, "opacity": 100.0}
    col, a = MR.warp(img, v, w, h)
    ys, xs = np.nonzero(col[..., 0] > 0.5)
    m = MV.matrix(v, w, h)
    cx, cy = m[0] * 32 + m[1] * 44 + m[2], m[3] * 32 + m[4] * 44 + m[5]
    assert abs((xs.min() + xs.max() + 1) / 2 - cx) <= 1 and abs((ys.min() + ys.max() + 1) / 2 - cy) <= 1
    assert xs.max() - xs.min() + 1 == pytest.approx(12, abs=1)  # 8 px at 150%
    assert a.min() == pytest.approx(1.0)  # 150% covers the frame
    small = {"scale": 50.0, "position": (0.5, 0.5), "rotation": 0.0, "opacity": 100.0}
    _c2, a2 = MR.warp(img, small, w, h)
    assert a2[0, 0] == 0 and a2[h // 2, w // 2] == 1  # outside a shrunk picture is transparent


# ---------------------------------------------------------------- the package
def _motion_deliver(d: Path, edl: dict):
    src = d / "src"
    src.mkdir(parents=True, exist_ok=True)
    slots = {"v1": _src(src, "one.mp4"), "v2": _src(src, "two.mp4", "smptebars"), "v3": _src(src, "three.mp4", "rgbtestsrc")}
    (d / "edl.json").write_text(json.dumps(edl))
    return run("deliver", {"edl": d / "edl.json", **slots}, {"name": "m", "aspects": ["9:16"]}, cache_root=d / "cache")


MOTION_EDL = {"fps": 30, "events": [
    {"clip": "v1", "in": 0.5, "out": 2.0, "label": "first", "move": {"keys": [{"at": 0, "scale": 100}, {"at": 1.4, "scale": 120, "ease": "out_cubic"}]}},
    {"clip": "v2", "in": 0.5, "out": 1.5, "label": "second", "audio": None, "transition": {"kind": "dissolve", "dur": 0.4}},
    {"clip": "v3", "in": 0.5, "out": 2.0, "label": "third", "audio": None, "transition": {"kind": "dip_black", "dur": 0.4}},
    {"clip": "v1", "in": 2.2, "out": 3.0, "label": "fourth", "audio": None, "speed": 0.5}],
    "cutaways": [{"clip": "v3", "in": 2.2, "at": 0.4, "dur": 0.6, "label": "cut",
                   "move": {"keys": [{"at": 0, "scale": 120, "position": [0.5, 0.5]}, {"at": 0.5, "scale": 120, "position": [0.54, 0.5]}]}}]}


@pytest.fixture(scope="module")
def moved(tmp_path_factory):
    d = tmp_path_factory.mktemp("b7m")
    r = _motion_deliver(d, MOTION_EDL)
    return {"pkg": Path(r.files["package"]), "result": r, "dir": d}


@pytest.mark.slow
def test_a_package_carries_its_proven_moves_natively_and_the_rest_as_rendered_clips(moved):
    p = moved["pkg"]
    assert HO.verify(p)["ok"] and HO.preflight(p, app_version="27.0.1", build="7", os_name="mac", apps={"premiere": [], "aftereffects": []})["ok"]
    doc = json.loads((p / "handoff.json").read_text())
    el = {e["id"]: e for e in doc["elements"] if e.get("effects")}
    assert (el["shot-1"]["mode"], el["transition-shot-2"]["mode"]) == ("native",) * 2
    assert el["shot-1"]["relies_on"] == ["xml.import", "xml.keyframes.scale"] and el["shot-1"]["move_written"]["scale"]["form"] == "baked"
    assert el["shot-4"]["mode"] == "rendered" and "xml.speed.0_5" in el["shot-4"]["why"] and el["shot-4"]["speed"] == 0.5
    assert el["cutaway-1"]["mode"] == "rendered" and "xml.keyframes.position" in el["cutaway-1"]["why"]  # position failed on the 14 Dec probe
    assert el["transition-shot-3"]["mode"] == "rendered" and "xml.transition.dip_black" in el["transition-shot-3"]["why"]
    listed = {r["id"] for r in doc["rendered_only"]}
    assert {"cutaway-1", "transition-shot-3", "shot-4"} <= listed and not {"shot-1", "transition-shot-2"} & listed
    back = X.read((p / "xml" / "m_9x16_local.xml").read_text())
    clips = {c["name"]: c for c in back["clips"] if c["kind"] == "video"}
    assert back["transitions"] == [{"track": 0, "cut": 45, "frames": 12, "name": "Cross Dissolve"}]
    assert "speed" not in clips["fourth (rendered)"] and len(clips["first"]["keys"]["scale"]) == el["shot-1"]["move_written"]["scale"]["keys"]
    tl = json.loads((p / "verification.json").read_text())["timeline"]
    assert tl["events"][3]["speed"] == 0.5 and tl["events"][1]["transition"]["kind"] == "dissolve" and tl["events"][0]["move"]["scale"][1]["value"] == 120
    assert tl["cutaways"][0]["move"]["position"][1]["value"] == [0.54, 0.5]  # the master's recipe says what it drew
    assert clips["dip black (rendered)"]["start"] == 69 and clips["third"]["start"] == 81 and clips["second"]["end"] == 69  # the rendered dip sits between, both trimmed
    assert clips["cut (rendered)"]["pathurl"].endswith("m_9x16_cutaway-1_4444.mov")
    conf = X.read((p / "xml" / "m_9x16_local_conformed.xml").read_text())
    assert conf["transitions"] == back["transitions"] and next(c for c in conf["clips"] if c["name"] == "first")["keys"]["scale"][-1][1] == pytest.approx(120.0)
    assert (p / "layers" / "m_9x16_transition-shot-3.mov").is_file() and (p / "layers" / "m_9x16_cutaway-1_4444.mov").is_file()


@pytest.mark.slow
def test_the_master_shows_the_dissolve_and_the_half_speed_shot(moved):
    """The reference picture: halfway through the dissolve it is the mean of the two shots; the half-speed shot shows
    each source frame twice."""
    m = next((moved["dir"] / "cache").rglob("m_9x16_prores.mov"), None) or next((moved["dir"] / "cache").rglob("*9x16*prores*.mov"))

    def frame(n):
        r = ffmpeg.run(["-v", "error", "-i", media_arg(m), "-vf", f"select=eq(n\\,{n}),scale=108:192,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"])
        return np.frombuffer(r.stdout, np.uint8).reshape(192, 108, 3).astype(float)
    a, mid, b = frame(38), frame(45), frame(51)  # the dissolve runs 39..50 around the cut at 45
    assert np.abs(mid - (a + b) / 2).mean() < np.abs(mid - a).mean() / 2
    assert np.abs(frame(120) - frame(121)).mean() < 1.0 and np.abs(frame(121) - frame(122)).mean() > 1.0  # source frame 66 twice, then 67


@pytest.mark.slow
def test_a_proven_table_makes_a_new_package_with_every_move_native(moved, tmp_path, monkeypatch):
    """The cache key covers the tables: proving the rows makes a new package, not the cached one."""
    d = _table_dir(tmp_path, passing=NEW_ROWS)
    monkeypatch.setattr(CAP, "DIR", d)
    r = _motion_deliver(moved["dir"], MOTION_EDL)
    assert not r.cached and Path(r.files["package"]) != moved["pkg"]
    doc = json.loads((Path(r.files["package"]) / "handoff.json").read_text())
    assert all(e["mode"] == "native" for e in doc["elements"] if e.get("effects"))
    assert doc["elements"][0]["move_written"]["scale"]["form"] == "bezier"
    s4 = next(e for e in doc["elements"] if e["id"] == "shot-4")  # the native half-speed shot: 48 frames on the timeline play 24 of source
    assert (s4["tl"]["out"] - s4["tl"]["in"], s4["src"]["in"], s4["src"]["out"]) == (48, 66, 90) and s4["handles"]["head"] == 66
    back = {c["name"]: c for c in X.read((Path(r.files["package"]) / "xml" / "m_9x16_local.xml").read_text())["clips"] if c["kind"] == "video"}
    assert (back["fourth"]["in"], back["fourth"]["src_in"], back["fourth"]["speed"]) == (132, 66.0, 0.5)
    monkeypatch.undo()
    again = _motion_deliver(moved["dir"], MOTION_EDL)
    assert again.cached and Path(again.files["package"]) == moved["pkg"]


def test_a_package_without_moves_keeps_its_cache_key(tmp_path, monkeypatch):
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"events": [{"clip": "v1", "in": 0, "out": 1}]}))
    cap = D.Deliver()
    assert cap.cache_extra({}, {"edl": edl}) is None
    edl.write_text(json.dumps({"events": [{"clip": "v1", "in": 0, "out": 1, "speed": 0.5, "audio": None}]}))
    one = cap.cache_extra({}, {"edl": edl})
    assert set(one) == {"capability_tables", "mapping"}
    d = _table_dir(tmp_path, passing=("xml.keyframes.opacity",))
    monkeypatch.setattr(CAP, "DIR", d)
    assert cap.cache_extra({}, {"edl": edl})["capability_tables"] != one["capability_tables"]


# ---------------------------------------------------------------- the live check's read-back judge
def test_natives_arrived_holds_premiere_to_the_xml():
    T = 254016000000 // 30
    xml = {"rate_fps": 30.0, "transitions": [{"track": 0, "cut": 45, "frames": 12, "name": "Cross Dissolve"}],
           "clips": [{"kind": "video", "name": "first", "start": 0, "end": 45, "in": 15, "keys": {"scale": [(15, 100.0, False), (57, 120.0, False)],
                                                                                                   "center": [(15, (0.0, 0.0), False), (57, (0.1, -0.1), False)]}},
                     {"kind": "video", "name": "fourth", "start": 120, "end": 168, "in": 132, "speed": 0.5}]}  # source 66, in its scaled frames
    seen = {"transitions": [{"name": "Cross Dissolve", "start": 39 * T, "end": 51 * T}],
            "video": [{"name": "first", "start": 0, "inPoint": 15 * T, "scale": {"keys": [15 * T, 57 * T], "values": [100.0, 120.0]},
                       "position": {"keys": [15 * T, 57 * T], "values": [[0.5, 0.5], [0.6, 0.4]]}},
                      {"name": "fourth", "start": 120 * T, "inPoint": 132 * T, "outPoint": 180 * T, "speed": 0.5}]}  # Premiere's scaled answer
    r = LC.natives_arrived(xml, seen)
    assert r["ok"] and any("an echo; the source frames are read from the saved project" in x for x in r["rows"])
    seen["video"][1]["outPoint"] = 228 * T  # not the XML's out: another clip or another length arrived
    assert "fourth: ends at frame 228.0 in its scaled frames, written 180" in LC.natives_arrived(xml, seen)["detail"]
    seen["video"][1]["outPoint"], seen["video"][1]["inPoint"] = 180 * T, 138 * T
    assert "starts at frame 138.0 of its file, written 132 (in its scaled frames)" in LC.natives_arrived(xml, seen)["detail"]
    seen["video"][1]["inPoint"] = 132 * T
    seen["video"][0]["scale"]["keys"] = [0, 42 * T]  # right values, keys moved to the clip's own time
    assert "scale keys at file frames [0.0, 42.0], written [15, 57]" in LC.natives_arrived(xml, seen)["detail"]
    seen["video"][0]["scale"]["keys"] = [15 * T, 57 * T]
    seen["video"][0]["position"]["values"][-1] = [0.55, 0.45]
    r = LC.natives_arrived(xml, seen)
    assert not r["ok"] and "position" in r["detail"]
    seen["video"][0]["position"]["values"][-1] = [0.6, 0.4]
    seen["transitions"] = []
    assert "transitions written" in LC.natives_arrived(xml, seen)["detail"]
    seen["transitions"] = [{"name": "Cross Dissolve", "start": 39 * T, "end": 51 * T}]
    seen["video"][1]["speed"] = 1.0
    assert "speed 1.0, written 0.5" in LC.natives_arrived(xml, seen)["detail"]


def test_speeds_stored_holds_the_saved_project_to_the_source_frames_written():
    """The scripting in and out only echo the XML; the project Premiere saves holds the source frames it plays."""
    T = 254016000000 // 30
    xml = {"rate_fps": 30.0, "clips": [{"kind": "video", "name": "fourth", "start": 120, "end": 168, "in": 132, "src_in": 66.0, "speed": 0.5},
                                       {"kind": "video", "name": "first", "start": 0, "end": 45, "in": 15}]}

    def stored(i, o, sp=0.5, length=48):
        return [{"name": "first", "start": 0, "end": 45 * T, "in": 15 * T, "out": 60 * T, "speed": 1.0},
                {"name": "fourth", "start": 120 * T, "end": (120 + length) * T, "in": round(i * T), "out": round(o * T), "speed": sp}]
    r = LC.speeds_stored(xml, stored(66, 90))
    assert r["ok"] and r["rows"] == ["fourth: stored speed 0.5, 48 frames on the timeline, source frames 66 to 90 (meant 66 to 90)"]
    assert "plays source frames 132 to 156, meant 66 to 90" in LC.speeds_stored(xml, stored(132, 156))["detail"]  # in taken as a source frame
    assert "stored speed 1.0" in LC.speeds_stored(xml, stored(66, 90, sp=1.0))["detail"]
    assert "47 frames on the timeline, written 48" in LC.speeds_stored(xml, stored(66, 89.5, length=47))["detail"]
    assert "no clip at frame 120" in LC.speeds_stored(xml, stored(66, 90)[:1])["detail"]
    other = stored(66, 90)
    other[1]["name"] = "fourth [itm_4]"  # names match exactly, not by prefix
    assert "no clip at frame 120" in LC.speeds_stored(xml, other)["detail"]
    assert LC.speeds_stored(xml, stored(66, 90), {"fourth": 66})["ok"]  # the handoff's src.in agrees
    assert "the handoff starts it at source frame 70, its XML at 66" in LC.speeds_stored(xml, stored(66, 90), {"fourth": 70})["detail"]


def test_motion_check_refuses_a_package_with_nothing_native_to_prove(tmp_path, monkeypatch):
    p = tmp_path / "pkg"
    p.mkdir()
    (p / "handoff.json").write_text(json.dumps({"elements": [{"id": "shot-1", "aspect": "9:16", "mode": "native"}], "sequences": []}))
    monkeypatch.setattr(HO, "verify", lambda pkg: {"ok": True, "checks": []})
    from luigi.export.adobe import probe as PR

    with pytest.raises(PR.Refused, match="nothing to prove"):
        LC.motion(p, tmp_path / "work", send=lambda code: (_ for _ in ()).throw(AssertionError("nothing may be sent")))


def test_the_source_reader_gives_the_frame_asked_for_after_a_seek(tmp_path):
    """A clip whose every frame carries its own number in brightness: a read after a seek, and the reads after it,
    land on the frames asked for (not one late from a repeated first frame)."""
    p = tmp_path / "count.mp4"  # an mp4 with AAC beside it, as phones and the test sources write: its first frame starts after zero
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:size=64x64:rate=30:duration=3", "-f", "lavfi", "-i", "sine=f=440:duration=3",
                "-vf", "geq=lum='16+N*2':cb=128:cr=128", "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", media_arg(p)])
    s = MR.Source(p, 64, 64, FPS, 0)
    try:
        straight = [float(s.get(n).mean()) for n in range(90)]  # read from the start, no seek
        s._open(66)
        got = [float(s.get(n).mean()) for n in (66, 66, 67, 68, 70)]
        s._open(40)
        got += [float(s.get(n).mean()) for n in (40, 41)]
    finally:
        s.close()
    assert len(set(round(x, 4) for x in straight)) == 90  # every frame its own brightness
    assert got == pytest.approx([straight[n] for n in (66, 66, 67, 68, 70, 40, 41)], abs=1e-6)


def test_the_source_reader_counts_frames_from_the_first_video_frame(tmp_path):
    """A file whose video starts two frames after its audio: frame n is the n-th video frame, as deliver's trim
    (trim=start_frame) counts it, after a seek and when reading on."""
    v = tmp_path / "v.mp4"
    p = tmp_path / "late.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:size=64x64:rate=30:duration=3", "-vf", "geq=lum='16+N*2':cb=128:cr=128",
                "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", media_arg(v)])
    ffmpeg.run(["-y", "-loglevel", "error", "-itsoffset", f"{2 / FPS:.7f}", "-i", media_arg(v), "-f", "lavfi", "-i", "sine=f=440:duration=3.2",
                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", media_arg(p)])
    assert MR.video_offset(p) == pytest.approx(2 / FPS, abs=1e-4) and MR.video_offset(v) == 0.0

    def trimmed(n):  # what deliver's trim makes of frame n
        r = ffmpeg.run(["-v", "error", "-i", media_arg(p), "-an", "-vf", f"trim=start_frame={n}:end_frame={n + 1},scale=64:64:in_color_matrix=bt709:in_range=tv,format=rgb48le",
                        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"])
        return float((np.frombuffer(r.stdout, "<u2").astype(np.float32) / 65535.0).mean())
    s = MR.Source(p, 64, 64, FPS, 0)
    try:
        s._open(40)
        got = [float(s.get(n).mean()) for n in (40, 41, 45)]
        s._open(0)
        got.append(float(s.get(0).mean()))
    finally:
        s.close()
    assert got == pytest.approx([trimmed(n) for n in (40, 41, 45, 0)], abs=1e-6)
