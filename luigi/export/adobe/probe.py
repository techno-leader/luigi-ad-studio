"""The capability probe (B7.1): run each operation B7 relies on in the installed Premiere Pro, in a scratch project
of Luigi's own, and report what the app actually did. `luigi premiere probe` writes the result as a capabilities
document (capability.py).

What is run, all through the CEP bridge (ExtendScript; decision 2 of the B7 plan):
    project    new, save, close, reopen
    xml        import of an FCP7 XML; and whether keyframes, a cross dissolve and a constant speed change written in
               the XML arrive as native keyframes, a native transition and native clip speed; and (B7.3) keys on
               position, rotation and opacity, bezier keys on scale, and the two dips, each written by Luigi's own
               FCP7 writer in the form mapping.json names
    keyframes  Motion > Scale and Position, Opacity, Volume > Level: add two keys by script and read them back
    captions   a native caption track from an SRT
    mogrt      place a template (Adobe's own bundled `Basic Title.mogrt` by default), list its controls, read its
               text, set it, set it again, and read it after save and reopen
    ids        which place for a Luigi id survives save and reopen: clip name, node id, sequence marker

Safety. The probe never launches or quits Premiere and never answers a dialog. It saves, closes and imports into one
project only: the scratch project it makes in this run, a fresh timestamped file under one of Luigi's own folders.
    - It does not start while Premiere has any project open (Refused, with the list): what creating and reopening a
      project does to another open project with unsaved changes has not been shown on this version. It saves no
      project to get there: closing them is the person's act.
    - Every script sent once the scratch project exists first checks, inside Premiere in the same evaluation, that
      the active project is that scratch project, and throws before doing anything otherwise.
    - The scratch project is reopened only after Premiere reports it is no longer open.
    - When Premiere stops answering (it may be showing a dialog) nothing more is sent; the remaining operations are
      marked not_run and the run is marked stopped, which `--record` refuses.

The media is synthetic (ffmpeg test pattern and a tone): no footage, no brand, nothing paid.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import fcp7 as X
from .. import moves as MV
from . import bridge as B
from . import capability as C
from . import jsx as J
from . import mapping as MAP
from . import premiere as P
from . import prproj as PJ
from . import readback as RB
from . import stereo as ST

FPS = 30
TICK = J.TICKS // FPS
MEDIA_FRAMES = 240          # 8 s of synthetic media: every clip has handles
SEQ_FRAMES = 180
SRC_IN = 30
LUIGI_ID = "itm_probe1"


def default_mogrt() -> Path:
    """Adobe's own bundled template, installed with Premiere in the user's Motion Graphics Templates folder."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", str(Path.home()))) / "Adobe/Common/Motion Graphics Templates"
    else:
        base = Path.home() / "Library/Application Support/Adobe/Common/Motion Graphics Templates"
    return base / "Basic Title.mogrt"


# ---------------------------------------------------------------- fixtures (pure: no Premiere)
def make_media(work: Path) -> dict:
    """Two test-pattern clips with a stereo 48 kHz tone, a music tone and a two-line SRT, under `work`/media."""
    from ...media import ffmpeg
    from ...safety import media_arg

    m = work / "media"
    m.mkdir(parents=True, exist_ok=True)
    secs = MEDIA_FRAMES / FPS
    out = {}
    for name, pattern, tone in (("probe_a.mp4", "testsrc2", 440), ("probe_b.mp4", "smptebars", 660)):
        p = m / name
        if not p.is_file():
            ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{pattern}=s=1080x1920:r={FPS}:d={secs}",
                        "-f", "lavfi", "-i", f"sine=f={tone}:r=48000:d={secs}", "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-g", "15", "-c:a", "aac", "-shortest", media_arg(p)])
        out[name.split(".")[0]] = p
    w = m / "probe_music.wav"
    if not w.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=f=220:r=48000:d={secs}", "-ac", "2", "-c:a", "pcm_s24le", media_arg(w)])
    out["music"] = w
    for name, colour in ((SWAP_FILE, "0x3060c0@0.8"), (SWAP_NEW, "0xc06030@0.6")):  # bridge.clip.replace_media: two different ProRes 4444 files with alpha
        p = m / name
        if not p.is_file():
            ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={colour}:s=1080x1920:r={FPS}:d={SWAP_FRAMES / FPS},format=yuva444p10le",
                        "-c:v", "prores_ks", "-profile:v", "4444", "-vendor", "apl0", "-pix_fmt", "yuva444p10le", media_arg(p)])
        out[name.split(".")[0]] = p
    srt = m / "probe.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nLuigi probe one\n\n2\n00:00:02,500 --> 00:00:04,000\nLuigi probe two\n", encoding="utf-8")
    out["srt"] = srt
    return out


def base_sequence(name: str) -> X.Sequence:
    """Two shots on V1 (with handles), an empty V2 for the template, music on A1 at a set level."""
    s = X.Sequence(name, 1080, 1920, f"{FPS}/1", SEQ_FRAMES, video_tracks=["V1 shots", "V2 titles"], audio_tracks=["A1 music"])
    s.add_file(X.File("a", "media/probe_a.mp4", MEDIA_FRAMES, f"{FPS}/1", 1080, 1920, has_audio=True))
    s.add_file(X.File("b", "media/probe_b.mp4", MEDIA_FRAMES, f"{FPS}/1", 1080, 1920, has_audio=True))
    s.add_file(X.File("m", "media/probe_music.wav", MEDIA_FRAMES, has_video=False, has_audio=True))
    s.add(X.Clip("shot-a", "probe a", "a", "video", 0, 0, 90, SRC_IN, scale=100.0))
    s.add(X.Clip("shot-b", "probe b", "b", "video", 0, 90, SEQ_FRAMES, SRC_IN, scale=100.0))
    s.add(X.Clip("music", "probe music", "m", "audio", 0, 0, SEQ_FRAMES, 0, level=0.5))
    s.markers = [(0, "probe a", ""), (90, "probe b", "")]
    return s


def _split(xml: str) -> tuple[str, ET.Element]:
    head, body = xml.split("<!DOCTYPE xmeml>", 1)
    return head + "<!DOCTYPE xmeml>\n", ET.fromstring(body)  # noqa: S314  # nosec B314: Luigi's own XML, written a line above


def _join(head: str, x: ET.Element) -> str:
    ET.indent(x, space=" ")
    return head + ET.tostring(x, encoding="unicode") + "\n"


def _clipitem(x: ET.Element, name: str) -> ET.Element:
    return next(ci for ci in x.iter("clipitem") if ci.findtext("name") == name)


def _clipitems(x: ET.Element, name: str) -> list[ET.Element]:
    """Every clipitem of that name: an audio clip is two (the writer's stereo pair, B7), and both halves must agree."""
    return [ci for ci in x.iter("clipitem") if ci.findtext("name") == name]


def _key(param: ET.Element, when: int, value: float) -> None:
    k = ET.SubElement(param, "keyframe")
    ET.SubElement(k, "when").text = str(when)
    ET.SubElement(k, "value").text = f"{value:g}"


def with_keyframes(xml: str) -> str:
    """Scale 100 to 120 over the first shot's first two seconds, and the music level 0.5 to 0.25 over the same
    stretch, as `<keyframe>` entries on the parameters the writer already makes."""
    head, x = _split(xml)
    scale = next(p for p in _clipitem(x, "probe a").iter("parameter") if p.findtext("parameterid") == "scale")
    _key(scale, SRC_IN, 100)
    _key(scale, SRC_IN + 60, 120)
    for ci in _clipitems(x, "probe music"):  # both halves of the pair
        level = next(p for p in ci.iter("parameter") if p.findtext("parameterid") == "level")
        _key(level, 0, 0.5)
        _key(level, 60, 0.25)
    return _join(head, x)


def with_keyframes_in(xml: str) -> str:
    """The music clip starting SRC_IN frames inside its file, its level 0.5 to 0.25 over the clip's first two seconds.
    FCP7 XML counts a key's `when` in frames of the file, so the keys are written at SRC_IN and SRC_IN + 60: the
    probe then reads where Premiere put them (B7.4 writes the music's keys this way)."""
    head, x = _split(xml)
    for ci in _clipitems(x, "probe music"):  # both halves of the pair: the same in, out and keys
        ci.find("in").text, ci.find("out").text = str(SRC_IN), str(SRC_IN + SEQ_FRAMES)
        level = next(p for p in ci.iter("parameter") if p.findtext("parameterid") == "level")
        _key(level, SRC_IN, 0.5)
        _key(level, SRC_IN + 60, 0.25)
    return _join(head, x)


def judge_level_in_point_all(clips: list) -> dict:
    """Every music clip Premiere shows for the pair (two halves, or one when it folds them) must hold the in point
    and the keys; the first that does not decides the row."""
    music = [c for c in clips if c.get("name") == "probe music"] or clips[:1]
    if not music:
        return {"status": "fail", "detail": "no music clip arrived"}
    rs = [judge_level_in_point(c) for c in music]
    bad = next((r for r in rs if r["status"] != "pass"), None)
    r = dict(bad or rs[0])
    r["clips"] = len(music)
    r["detail"] = (f"{len(music)} music clip{'s' if len(music) != 1 else ''}" + (f", clip {rs.index(bad) + 1} fails: " if bad else ", each: ") + r["detail"])[:300]
    return r


def judge_level_in_point(clip: dict) -> dict:
    """Level keys on a clip with an in point: the values as judge_level reads them, the clip's in point where the XML
    put it, and the keys at the file frames the XML named (SRC_IN and SRC_IN + 60)."""
    r = judge_level({"found": True, **(clip.get("level") or {})}, J.db_from_gain(0.5), J.db_from_gain(0.25))
    if r["status"] != "pass":
        return r
    want, got, inp = [SRC_IN * TICK, (SRC_IN + 60) * TICK], [r["key_ticks"][0], r["key_ticks"][-1]], clip.get("inPoint")
    ok = inp == SRC_IN * TICK and len(r["key_ticks"]) == 2 and all(abs(g - w) <= TICK // 2 for g, w in zip(got, want, strict=True))
    r["status"] = "pass" if ok else "fail"
    r["detail"] = (f"clip in point at frame {inp / TICK if isinstance(inp, (int, float)) else inp} (meant {SRC_IN}); {len(r['key_ticks'])} keys at frames "
                   f"{[round(k / TICK, 2) for k in r['key_ticks']]} of the file (meant {SRC_IN} and {SRC_IN + 60}); " + r["detail"])[:300]
    return r


def with_dissolve(xml: str, frames: int = 30, effect: dict | None = None) -> str:
    """A centred cross dissolve of `frames` between the two shots, in the form Premiere writes: the clips on either
    side give their cut as -1 and carry the extra source, and a `<transitionitem>` sits between them. `effect` (name,
    effectid, effectcategory, and a dip's color) makes it another transition: the dips of mapping.json."""
    eff = effect or {"name": "Cross Dissolve", "effectid": "Cross Dissolve", "effectcategory": "Dissolve"}
    head, x = _split(xml)
    half = frames // 2
    a, b = _clipitem(x, "probe a"), _clipitem(x, "probe b")
    cut = int(a.findtext("end"))
    a.find("end").text = "-1"
    a.find("out").text = str(int(a.findtext("out")) + half)
    b.find("start").text = "-1"
    b.find("in").text = str(int(b.findtext("in")) - half)
    track = next(t for t in x.iter("track") if a in list(t))
    ti = X._transition(X.Transition(0, cut, frames, eff), f"{FPS}/1")  # the package writer's own transitionitem (a dip's colour too)
    track.insert(list(track).index(b), ti)
    return _join(head, x)


def with_dip(which: str):
    """A centred dip (mapping.json's transition.dip_black or transition.dip_white) between the two shots."""
    return lambda xml: with_dissolve(xml, effect=MAP.effect(f"transition.{which}")["xml"])


MOVE_TO = {"position": (0.6, 0.4), "rotation": 10.0, "opacity": 40.0}  # where the motion variant's keys go, from the centre, 0 degrees and 100%
BEZIER_EASE = MAP.bezier_proven()["eases"][0]  # the bezier variant's ease, scale 100 to 120: the shape mapping.json says is proven


def encoded_center(pos, doc: dict | None = None) -> tuple[float, float]:
    """A position as the XML's center (mapping.json's encoding), through the same code the package uses."""
    from .. import nativemotion as NM

    return NM._center(pos, (doc or MAP.load())["xml"]["position"])


def seq_motion(s: X.Sequence) -> None:
    """Position, rotation and opacity keyed on the first shot over its first two seconds, by Luigi's own writer."""
    m = MAP.load()
    c = next(x for x in s.clips if x.name == "probe a")
    rot = MOVE_TO["rotation"] if m["xml"]["rotation"]["clockwise"] else -MOVE_TO["rotation"]
    c.motion = {"center": X.Param(encoded_center((0.5, 0.5), m), [(SRC_IN, encoded_center((0.5, 0.5), m), None, None), (SRC_IN + 60, encoded_center(MOVE_TO["position"], m), None, None)]),
                "rotation": X.Param(0.0, [(SRC_IN, 0.0, None, None), (SRC_IN + 60, rot, None, None)])}
    c.opacity = X.Param(100.0, [(SRC_IN, 100.0, None, None), (SRC_IN + 60, MOVE_TO["opacity"], None, None)])


def seq_bezier(s: X.Sequence) -> None:
    """Scale 100 to 120 on the first shot over its first two seconds, eased (BEZIER_EASE) as two bezier keys."""
    from ...edit.motion import eases as EA

    c = next(x for x in s.clips if x.name == "probe a")
    e = EA.canonical(BEZIER_EASE)
    hout, hin = MV.handles(e, 0, 60, 100.0, 120.0)
    c.motion = {"scale": X.Param(100.0, [(SRC_IN, 100.0, None, hout), (SRC_IN + 60, 120.0, hin, None)])}


def bezier_expected(u: float) -> float:
    from ...edit.motion import eases as EA

    return 100.0 + 20.0 * EA.curve(EA.canonical(BEZIER_EASE), u)


def seq_speed(speed: float):
    """The first shot at a constant speed, by Luigi's own writer (in = SRC_IN / speed in the clip's scaled frames, out =
    in + its 90 frames on the timeline): it should start at source frame SRC_IN."""
    def fn(s: X.Sequence) -> None:
        next(x for x in s.clips if x.name == "probe a").speed = speed
    return fn


def speed_variant(speed: float) -> str:
    return "speed_" + f"{speed:g}".replace(".", "_")


SPEEDS = sorted(float(k) for k in MAP.load()["effects"]["speed.constant"]["speeds"])  # one variant per speed mapping.json maps to a row
SEQ_VARIANTS = {"motion": seq_motion, "bezier": seq_bezier, **{speed_variant(v): seq_speed(v) for v in SPEEDS}}
B73_VARIANTS = ("motion", "bezier", "dip_black", "dip_white", *(speed_variant(v) for v in SPEEDS))  # imported last (after every older row)
SWAP_FILE, SWAP_NEW = "probe_swap_4444.mov", "probe_swap_4444_r1.mov"  # bridge.clip.replace_media's clip, before and after
SWAP_FRAMES = 150  # 5 s: the swapped clip uses 90 frames from SRC_IN
B73_ROWS = ["xml.keyframes.position", "xml.keyframes.rotation", "xml.keyframes.opacity", "xml.keyframes.bezier", "xml.transition.dip_black",
            "xml.transition.dip_white", *(MAP.speed_row(v) for v in SPEEDS)]
BEZIER_AT = (0.25, 0.5, 0.75)  # where on the bezier variant's stretch Premiere's value is read
BEZIER_TOL = 0.5  # percent points of Scale


def with_speed(xml: str, percent: float = 50.0) -> str:
    """A constant speed on the first shot, as the Time Remap filter Premiere writes for a clip speed change, with its in,
    out and duration in the clip's speed-scaled frames so it starts at source frame SRC_IN."""
    head, x = _split(xml)
    a = _clipitem(x, "probe a")
    k = percent / 100
    s_in, length = X.scaled_frame(SRC_IN, k), int(a.findtext("end")) - int(a.findtext("start"))
    a.find("in").text, a.find("out").text = str(s_in), str(s_in + length)
    a.find("duration").text = str(int(round(int(a.findtext("duration")) / k)))
    fl = ET.SubElement(a, "filter")
    ef = ET.SubElement(fl, "effect")
    for tag, val in (("name", "Time Remap"), ("effectid", "timeremap"), ("effectcategory", "motion"), ("effecttype", "motion"), ("mediatype", "video")):
        ET.SubElement(ef, tag).text = val
    for pid, val in (("variablespeed", "0"), ("speed", f"{percent:g}"), ("reverse", "FALSE"), ("frameblending", "FALSE")):
        p = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
        ET.SubElement(p, "parameterid").text = pid
        ET.SubElement(p, "name").text = pid
        ET.SubElement(p, "value").text = val
    return _join(head, x)


VARIANTS = {"base": lambda s: s, "keys": with_keyframes, "keys_in": with_keyframes_in, "dissolve": with_dissolve, "speed": with_speed,
            "dip_black": with_dip("dip_black"), "dip_white": with_dip("dip_white")}


def write_xmls(work: Path) -> dict[str, Path]:
    """One XML per variant, each with its own sequence name (`luigi_probe_<variant>`), media under `work`. The
    SEQ_VARIANTS are made on the sequence itself, so the XML is the package writer's own."""
    out = {}
    (work / "xml").mkdir(parents=True, exist_ok=True)
    for v, fn in VARIANTS.items():
        p = work / "xml" / f"luigi_probe_{v}.xml"
        p.write_text(fn(X.to_xml(base_sequence(f"luigi_probe_{v}"), str(work.resolve()))), encoding="utf-8")
        out[v] = p
    for v, fn in SEQ_VARIANTS.items():
        s = base_sequence(f"luigi_probe_{v}")
        fn(s)
        p = work / "xml" / f"luigi_probe_{v}.xml"
        p.write_text(X.to_xml(s, str(work.resolve())), encoding="utf-8")
        out[v] = p
    return out


def judge_position(k: dict, doc: dict | None = None) -> dict:
    """Position keys read back (Premiere's scripted value is [x, y] in fractions of the frame) against the motion
    variant's: the centre, then MOVE_TO. On a miss the detail says what XML unit Premiere's reading implies."""
    keys, vals = k.get("keys") or [], k.get("values") or []
    want = MOVE_TO["position"]
    if not k.get("varying") or len(keys) < 2 or len(vals) < 2 or not all(isinstance(v, list) and len(v) >= 2 for v in (vals[0], vals[-1])):
        return {"status": "fail", "detail": f"time-varying {k.get('varying')}, {len(keys)} keys, values {vals[:2]}"}
    v0, v1 = [float(a) for a in vals[0][:2]], [float(a) for a in vals[-1][:2]]
    t_ok, t_det = times_ok(keys)
    ok = all(close(a, b, 0.002) for a, b in zip(v0 + v1, [0.5, 0.5, *want], strict=True)) and t_ok
    det = f"{len(keys)} keys, values {[round(a, 4) for a in v0]} and {[round(a, 4) for a in v1]}; meant [0.5, 0.5] and {list(want)}; {t_det}"
    if not ok:
        enc = (doc or MAP.load())["xml"]["position"]
        hx = encoded_center(want, doc)[0]
        if abs(hx) > 1e-9:
            det += f"; the XML's horiz {hx:g} came out as x {v1[0]:.4f}, so one unit of horiz is {(v1[0] - 0.5) / hx:.4f} of the frame (mapping.json says {enc['unit']})"
    return {"status": "pass" if ok else "fail", "detail": det, "key_ticks": keys}


KEYS_AT = (SRC_IN, SRC_IN + 60)  # where the motion and bezier variants put their keys: frames of the file


def times_ok(keys: list, at=KEYS_AT) -> tuple[bool, str]:
    """Whether the first and last key sit at the frames of the file the XML wrote (within half a frame)."""
    try:
        got = [float(keys[0]) / TICK, float(keys[-1]) / TICK]
    except (TypeError, ValueError, IndexError):
        return False, f"key times {keys[:2]} are not times"
    ok = abs(got[0] - at[0]) <= 0.5 and abs(got[1] - at[1]) <= 0.5
    return ok, f"keys at frames {got[0]:g} and {got[1]:g} of the file (meant {at[0]} and {at[1]})"


def judge_values(k: dict, v0: float, v1: float, tol: float, at=KEYS_AT) -> dict:
    keys, vals = k.get("keys") or [], k.get("values") or []
    if not k.get("varying") or len(keys) < 2 or len(vals) < 2:
        return {"status": "fail", "detail": f"time-varying {k.get('varying')}, {len(keys)} keys, {len(vals)} values"}
    try:
        a, b = float(vals[0]), float(vals[-1])
    except (TypeError, ValueError):
        return {"status": "fail", "detail": f"{len(keys)} keys with values {vals[:2]}, not numbers"}
    t_ok, t_det = times_ok(keys, at)
    ok = close(a, v0, tol) and close(b, v1, tol) and t_ok
    return {"status": "pass" if ok else "fail", "detail": f"{len(keys)} keys, values {a:g} and {b:g}; meant {v0:g} and {v1:g}; {t_det}", "key_ticks": keys}


def judge_speed(a: dict, speed: float, frames: int = 90) -> dict:
    """A sped clip as Premiere's scripting answers it: its speed and its length on the timeline are real readings, so a
    wrong one fails the row. Its in and out points only echo the XML's own `<in>` and `<out>` (speed-scaled frames;
    the second probe of 14 Dec 2026), so they cannot prove where in the file it starts: with the rest right the row
    stays `unverified` until `judge_speed_project` reads the source frames from the project Premiere saved."""
    sp = a.get("speed")
    try:
        start, end = a["start"] / TICK, a["end"] / TICK
        i, o = a["inPoint"] / TICK, a["outPoint"] / TICK
    except (KeyError, TypeError):
        return {"status": "fail", "detail": f"the clip's times were not read back ({ {k: a.get(k) for k in ('start', 'end', 'inPoint', 'outPoint')} })"}
    ok = isinstance(sp, (int, float)) and (close(sp, speed, 1e-3) or close(sp, speed * 100, 0.05)) and abs(start) <= 0.5 and abs(end - frames) <= 0.5
    det = f"speed {sp} (meant {speed:g}); on the timeline {start:g} to {end:g} (meant 0 to {frames}); scripting in and out {i:g} to {o:g} (an echo of the XML)"
    return {"status": "unverified" if ok else "fail", "detail": det + ("; the source frames wait for the saved project" if ok else "")}


def judge_speed_project(c: dict | None, speed: float, frames: int = 90, echo: str = "") -> dict:
    """The sped clip as Premiere stored it in the project it saved (prproj.video_clips: media ticks): it plays at
    `speed` for `frames` on the timeline, from source frame SRC_IN to SRC_IN + frames x speed."""
    if not c or c.get("in") is None or c.get("out") is None or c.get("end") is None:
        return {"status": "fail", "detail": f"the saved project holds no clip 'probe a' with source times ({c}); {echo}"}
    i, o, length = c["in"] / TICK, c["out"] / TICK, (c["end"] - (c.get("start") or 0)) / TICK
    want_o = SRC_IN + frames * speed
    ok = close(c["speed"], speed, 1e-3) and abs(length - frames) <= 0.5 and abs(i - SRC_IN) <= 0.5 and abs(o - want_o) <= 0.5
    return {"status": "pass" if ok else "fail",
            "detail": f"saved project: speed {c['speed']:g} (meant {speed:g}), {length:g} frames on the timeline (meant {frames}), source frames {i:g} to {o:g} "
                      f"(meant {SRC_IN} to {want_o:g}); scripting: {echo}"[:300]}


def judge_bezier(k: dict, at: dict) -> dict:
    """Scale keys with bezier handles: two keys at 100 and 120, and Premiere's value between them (read at BEZIER_AT
    of the stretch) on the bezier, not on the straight line."""
    base = judge_values(k, 100.0, 120.0, 0.02)
    if base["status"] != "pass":
        return base
    rows = []
    ok = True
    for u in BEZIER_AT:
        got = at.get(str(u))
        want, line = bezier_expected(u), 100.0 + 20.0 * u
        good = isinstance(got, (int, float)) and abs(got - want) <= BEZIER_TOL
        ok = ok and good
        rows.append(f"{u:g}: {got if not isinstance(got, float) else round(got, 3)} (bezier {want:.3f}, straight {line:.3f})")
    return {"status": "pass" if ok else "fail", "detail": (base["detail"] + "; between them " + ", ".join(rows))[:300], "key_ticks": base.get("key_ticks")}


def judge_transition(tr: list, name: str) -> dict:
    hit = [t for t in tr if t.get("name") == name]
    return {"status": "pass" if hit else "fail",
            "detail": f"{len(tr)} transitions: {[(t.get('name'), (t.get('start') or 0) // TICK, (t.get('end') or 0) // TICK) for t in tr]}; meant {name}"}


# ---------------------------------------------------------------- text values (pure)
def text_of(value) -> str | None:
    """The words in a template's text value. Premiere hands text back either as the words themselves or as a JSON
    string with the words under `textEditValue`."""
    if not isinstance(value, str):
        return None
    try:
        d = json.loads(value)
    except ValueError:
        return value
    if isinstance(d, dict) and "textEditValue" in d:
        return str(d["textEditValue"])
    return value


def with_text(value, new: str) -> str:
    """`value` with its words replaced by `new`, in the same form it came in (plain, or the JSON form with its run
    lengths set to the new length so the styling covers every character)."""
    if isinstance(value, str):
        try:
            d = json.loads(value)
        except ValueError:
            return new
        if isinstance(d, dict) and "textEditValue" in d:
            d["textEditValue"] = new
            for k in ("fontTextRunLength", "styleRunLength"):
                if isinstance(d.get(k), list) and len(d[k]) == 1:
                    d[k] = [len(new)]
            return json.dumps(d, ensure_ascii=False)
    return new


def pick_text(params: list[dict]) -> dict | None:
    """The control that holds the template's words: a string value, preferring a name that says text or title."""
    strings = [p for p in params if p.get("type") == "string" and p.get("colour") is None]
    named = [p for p in strings if any(w in str(p.get("name", "")).lower() for w in ("text", "title"))]
    return (named or strings or [None])[0]


def close(a, b, tol: float = 1e-3) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b, strict=True))
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    except (TypeError, ValueError):
        return False


INTRINSIC = ("Opacity", "Motion", "Vector Motion")  # a clip's own components: listed with a template's controls, not part of the template
LEVEL_DB = (-6.0, -12.0)  # the two levels the scripted keyframe probe sets
DB_TOL = 0.1   # dB: how far a level read back from Premiere may sit from the level meant
UNICODE_TEXTS = (("accented Latin", "Crème brûlée à 50 %"), ("Devanagari", "अभी खरीदें"))


def raw_text(p: dict) -> dict:
    """What a text control's value is, as Premiere handed it over: for the record, since the plan relies on reading it."""
    v = p.get("value")
    form = "not a string"
    if isinstance(v, str):
        try:
            d = json.loads(v)
            form = "JSON with textEditValue" if isinstance(d, dict) and "textEditValue" in d else f"JSON {type(d).__name__}"
        except ValueError:
            form = "plain string"
    codes = p.get("codes")
    return {"form": form, "raw_type": p.get("type"), "raw_length": p.get("len") if p.get("len") is not None else (len(v) if isinstance(v, str) else None),
            "raw_codes": [f"{c:04x}" for c in codes] if isinstance(codes, list) else None}


PROBE_FONT = "Helvetica-Bold"   # a PostScript name every Mac has (System/Library/Fonts/Helvetica.ttc): what the font row sets
TEMPLATE_FRAMES = 90             # what the length row asks a placed template to run (the plan saw 147 frames for 150 asked)


def pick_point(params: list[dict], text: dict | None = None) -> dict | None:
    """A point control of the template itself (two numbers): the same allow rule as pick_number."""
    own = {-1} | ({text["comp"]} if text else set())
    pts = [p for p in params if p.get("comp") in own and p.get("colour") is None and isinstance(p.get("value"), list) and len(p["value"]) == 2
           and all(isinstance(x, (int, float)) for x in p["value"]) and str(p.get("name", "")).strip()]
    named = [p for p in pts if "position" in str(p["name"]).lower()]
    return (named or pts or [None])[0]


def with_font(value, font: str) -> str | None:
    """The text value with its font set to `font`, when it is the JSON form that carries one; else None."""
    if not isinstance(value, str):
        return None
    try:
        d = json.loads(value)
    except ValueError:
        return None
    if not (isinstance(d, dict) and isinstance(d.get("fontEditValue"), list) and d["fontEditValue"]):
        return None
    d["fontEditValue"] = [font] * len(d["fontEditValue"])
    return json.dumps(d, ensure_ascii=False)


def font_of(value) -> str | None:
    try:
        d = json.loads(value) if isinstance(value, str) else None
    except ValueError:
        return None
    f = d.get("fontEditValue") if isinstance(d, dict) else None
    return str(f[0]) if isinstance(f, list) and f else None


def pick_number(params: list[dict], text: dict | None = None) -> tuple[dict, float] | None:
    """A numeric control of the template itself, and a value to set that is inside any plausible range for it.
    Which controls are the template's is an allow rule, not a list of ones to avoid: everything read through
    getMGTComponent (comp -1), or, when the controls were read off the clip's components, only the component that
    holds the template's text control (`text`). A clip's own Opacity, Motion or Time Remapping is never picked.
    ExtendScript has no call that reads a control's range, so the value is moved towards zero from where it is."""
    own = {-1} | ({text["comp"]} if text else set())
    mine = [p for p in params if p.get("type") == "number" and p.get("colour") is None and str(p.get("name", "")).strip() and p.get("comp") in own]

    def target(p):
        try:
            v = float(p["value"])
        except (TypeError, ValueError):
            return None
        name = str(p["name"]).lower()
        if "rotation" in name:
            return 15.0 if not close(v, 15.0) else 30.0  # an angle has no range to leave
        if abs(v) >= 2 or (("opacity" in name or "scale" in name) and abs(v) >= 0.05):
            return round(v * 0.6, 4)  # 100 to 60, and 1.0 to 0.6 on a control that runs 0 to 1
        return None
    for want in ("opacity", "scale", "rotation", ""):
        for p in mine:
            if want in str(p["name"]).lower() and target(p) is not None:
                return p, target(p)
    return None


def judge_level(r: dict, db0: float, db1: float) -> dict:
    """The verdict on level keyframes, compared in dB. The row keeps what Premiere holds (raw) and what that is in dB."""
    if r.get("error"):
        return {"status": "error", "detail": str(r["error"])[:200]}
    if r.get("found") is False:
        return {"status": "fail", "detail": "no such property on the clip"}
    keys, vals = r.get("keys") or [], r.get("values") or []
    if not r.get("varying") or len(keys) < 2 or len(vals) < 2:
        return {"status": "fail", "detail": f"time-varying {r.get('varying')}, {len(keys)} keys, {len(vals)} values"}
    try:
        raw = [float(vals[0]), float(vals[-1])]
    except (TypeError, ValueError):
        return {"status": "fail", "detail": f"values read back are not numbers: {vals[0]!r} and {vals[-1]!r}"}
    db = [round(J.db_from_level(x), 3) for x in raw]
    ok = all(abs(g - w) <= DB_TOL for g, w in zip(db, (db0, db1), strict=True))
    return {"status": "pass" if ok else "fail", "key_ticks": keys, "raw": raw, "db": db, "wanted_db": [round(db0, 3), round(db1, 3)],
            "detail": f"{len(keys)} keys; Premiere holds {raw[0]:.6f} and {raw[1]:.6f}, which is {db[0]:+.2f} and {db[1]:+.2f} dB; "
                      f"meant {db0:+.2f} and {db1:+.2f} dB (within {DB_TOL} dB: {'yes' if ok else 'no'})"}


def judge_keys(r: dict, v0, v1) -> dict:
    """A scripted keyframe probe's verdict from what Premiere read back."""
    if r.get("error"):
        return {"status": "error", "detail": str(r["error"])[:200]}
    if not r.get("found"):
        return {"status": "fail", "detail": "no such property on the clip"}
    keys, vals = r.get("keys") or [], r.get("values") or []
    if not r.get("varying") or len(keys) < 2 or len(vals) < 2:
        return {"status": "fail", "detail": f"keyframes supported: {r.get('supported')}; time-varying after: {r.get('varying')}; keys read back: {len(keys)}"}
    if not (close(vals[0], v0) and close(vals[-1], v1)):
        return {"status": "fail", "detail": f"keys made, values read back {vals[0]} and {vals[-1]}, wanted {v0} and {v1}"}
    return {"status": "pass", "detail": f"{len(keys)} keys, values {vals[0]} and {vals[-1]}", "key_ticks": keys}


# ---------------------------------------------------------------- ExtendScript
def _fill(src: str, **kw) -> str:
    """A snippet with its `@name@` places filled, in one pass over the snippet itself: a value that happens to contain
    `@track@` (a path can) is never looked at again."""
    return J.SHIM + re.sub(r"@([a-z0-9_]+)@", lambda m: J.lit(kw[m.group(1)]), src)


_PROP = r"""
function _prop(k,comp,prop){for(var i=0;i<k.components.numItems;i++){var cm=k.components[i];if(cm.displayName!==comp)continue;
 for(var p=0;p<cm.properties.numItems;p++){if(cm.properties[p].displayName===prop)return cm.properties[p];}}return null;}
function _keys(pr){var o={varying:null,keys:[],values:[]};if(!pr)return o;try{o.varying=pr.isTimeVarying();var ks=pr.getKeys();
 if(ks){for(var i=0;i<ks.length;i++){o.keys.push(Number(ks[i].ticks));o.values.push(pr.getValueAtKey(ks[i]));}}}catch(e){o.error=String(e);}return o;}
function _clip(s,kind,track,start){var tr=(kind==='video'?s.videoTracks:s.audioTracks)[track];
 for(var c=0;c<tr.clips.numItems;c++){if(String(tr.clips[c].start.ticks)===String(start))return tr.clips[c];}return null;}
"""

SEQ_DETAIL = _PROP + r"""
var s=_seq(@seq@);var out={found:!!s,video:[],audio:[],transitions:[]};
if(s){for(var t=0;t<s.videoTracks.numTracks;t++){var tr=s.videoTracks[t];
 for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];var sp=null;try{sp=k.getSpeed();}catch(e){}
  out.video.push({track:t,name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),inPoint:Number(k.inPoint.ticks),outPoint:Number(k.outPoint.ticks),
   speed:sp,scale:_keys(_prop(k,'Motion','Scale')),position:_keys(_prop(k,'Motion','Position')),rotation:_keys(_prop(k,'Motion','Rotation')),
   opacity:_keys(_prop(k,'Opacity','Opacity'))});}
 try{for(var x=0;x<tr.transitions.numItems;x++){var ti=tr.transitions[x];out.transitions.push({track:t,name:ti.name,start:Number(ti.start.ticks),end:Number(ti.end.ticks)});}}catch(e){out.transitions_error=String(e);}}
 for(var t=0;t<s.audioTracks.numTracks;t++){var tr=s.audioTracks[t];for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];
  out.audio.push({track:t,name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),inPoint:Number(k.inPoint.ticks),level:_keys(_prop(k,'Volume','Level'))});}}}
_j(out);"""

# Premiere's value of one property between keys, at media times (the clip's in point plus each offset, in ticks)
VALUES_AT = _PROP + r"""
var s=_seq(@seq@);var k=_clip(s,'video',0,0);var out={found:!!k,values:{},error:null};
try{var pr=k?_prop(k,@comp@,@prop@):null;out.prop=!!pr;if(pr){var at=@at@;for(var i=0;i<at.length;i++){
 out.values[String(at[i][0])]=pr.getValueAtTime(_t(Number(k.inPoint.ticks)+at[i][1]));}}}
catch(e){out.error=String(e);}
_j(out);"""

KEYFRAMES = _PROP + r"""
var s=_seq(@seq@);var k=_clip(s,@kind@,@track@,@start@);var out={found:false,supported:null,error:null};
try{var pr=k?_prop(k,@comp@,@prop@):null;out.found=!!pr;
 if(pr){out.supported=pr.areKeyframesSupported();pr.setTimeVarying(true);
  var t0=_t(Number(k.inPoint.ticks)+@d0@),t1=_t(Number(k.inPoint.ticks)+@d1@);
  pr.addKey(t0);pr.setValueAtKey(t0,@v0@,true);pr.addKey(t1);pr.setValueAtKey(t1,@v1@,true);
  var r=_keys(pr);out.varying=r.varying;out.keys=r.keys;out.values=r.values;if(r.error)out.error=r.error;}}
catch(e){out.error=String(e);}
_j(out);"""

_MG = _PROP + r"""
function _short(v){var t=typeof v;if(t==='string')return v.length>4000?v.substring(0,4000):v;if(t==='number'||t==='boolean')return v;
 if(v instanceof Array){var a=[];for(var i=0;i<v.length&&i<8;i++)a.push(_short(v[i]));return a;}return v===null||v===undefined?null:String(v);}
function _mgparams(k){var out={via:null,params:[]};var comps=[];var mg=null;try{mg=k.getMGTComponent();}catch(e){out.mgt_error=String(e);}
 if(mg){out.via='getMGTComponent';comps.push([-1,mg]);}else{out.via='components';for(var i=0;i<k.components.numItems;i++)comps.push([i,k.components[i]]);}
 for(var c=0;c<comps.length;c++){var ci=comps[c][0],cm=comps[c][1];for(var p=0;p<cm.properties.numItems;p++){var pr=cm.properties[p];var v=null,col=null,err=null;
  try{v=pr.getValue();}catch(e){err=String(e);}try{var cv=pr.getColorValue();if(cv&&cv.length>=3)col=_short(cv);}catch(e){}
  var len=null,codes=null;if(typeof v==='string'){len=v.length;codes=[];for(var q=0;q<v.length&&q<24;q++)codes.push(v.charCodeAt(q));}
  out.params.push({comp:ci,comp_name:cm.displayName,index:p,name:pr.displayName,type:v===null?'null':(v instanceof Array?'array':typeof v),value:_short(v),len:len,codes:codes,colour:col,error:err});}}
 return out;}
function _mgprop(k,comp,index){var cm=null;if(comp<0){cm=k.getMGTComponent();}else{cm=k.components[comp];}return cm?cm.properties[index]:null;}
"""

MOGRT_PLACE = _MG + r"""
var s=_seq(@seq@);var out={placed:false,error:null};
try{var before=s.videoTracks[@track@].clips.numItems;var k=s.importMGT(@path@,String(@at@),@track@,0);
 out.returned=!!k;out.clips_before=before;out.clips_after=s.videoTracks[@track@].clips.numItems;
 var kk=_clip(s,'video',@track@,@at@);out.placed=!!kk;if(kk){out.name=kk.name;out.start=Number(kk.start.ticks);out.end=Number(kk.end.ticks);
  var pi=kk.projectItem;out.item=pi?pi.name:null;}}
catch(e){out.error=String(e);}
_j(out);"""

MOGRT_LIST = _MG + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',@track@,@at@):null;var out={found:!!k,error:null};
try{if(k){var r=_mgparams(k);out.via=r.via;out.params=r.params;out.mgt_error=r.mgt_error||null;}}catch(e){out.error=String(e);}
_j(out);"""

MOGRT_SET = _MG + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',@track@,@at@):null;var out={found:!!k,error:null,before:null,after:null,ret:null};
try{var pr=k?_mgprop(k,@comp@,@index@):null;out.prop=!!pr;if(pr){out.before=_short(pr.getValue());
 if(@mode@==='colour'){var c=@value@;out.ret=pr.setColorValue(c[0],c[1],c[2],c[3],true);out.after=_short(pr.getColorValue());}
 else{out.ret=pr.setValue(@value@,true);out.after=_short(pr.getValue());}}}
catch(e){out.error=String(e);}
_j(out);"""

MOGRT_END = _MG + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',@track@,@at@):null;var out={found:!!k,error:null,before:null,after:null};
try{if(k){out.before=Number(k.end.ticks)-Number(k.start.ticks);k.end=_t(Number(k.start.ticks)+@ticks@);out.after=Number(k.end.ticks)-Number(k.start.ticks);}}
catch(e){out.error=String(e);}
_j(out);"""

CLIP_DISABLE = _PROP + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',@track@,@at@):null;var out={found:!!k,error:null,before:null,off:null,back:null};
try{if(k){out.before=k.disabled;k.disabled=true;out.off=k.disabled;k.disabled=false;out.back=k.disabled;}}
catch(e){out.error=String(e);}
_j(out);"""

# Project item metadata is left out on purpose: writing a Luigi field means adding it to Premiere's project metadata
# schema first, and that schema may outlive the scratch project. Not done without an explicit go-ahead.
IDS_WRITE = _PROP + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',0,0):null;var out={found:!!k,name:null,node:null,marker:null,errors:[]};
if(k){try{k.name=@name@;out.name=k.name;}catch(e){out.errors.push('name: '+String(e));}
 try{out.node=k.nodeId;}catch(e){out.errors.push('node: '+String(e));}
 try{var m=s.markers.createMarker(1.0);m.name='luigi id';m.comments=@id@;out.marker=m.comments;}catch(e){out.errors.push('marker: '+String(e));}}
_j(out);"""

IDS_READ = _PROP + r"""
var s=_seq(@seq@);var k=s?_clip(s,'video',0,0):null;var out={found:!!k,name:null,node:null,markers:[],errors:[]};
if(k){out.name=k.name;try{out.node=k.nodeId;}catch(e){out.errors.push('node: '+String(e));}
 try{var m=s.markers.getFirstMarker();var n=0;while(m&&n<50){out.markers.push(String(m.comments));m=s.markers.getNextMarker(m);n++;}}catch(e){out.errors.push('marker: '+String(e));}}
_j(out);"""

# every open project and the active one; reads only, safe with no project open, and it reports a read that failed
# instead of passing it off as "nothing open"
OPEN = J.SHIM + r"""
var a=[],act=null,n=null,err=null;
try{n=app.projects.numProjects;for(var i=0;i<n;i++)a.push(_p(app.projects[i].path));}catch(e){err='open list: '+String(e);}
try{if(app.project&&app.project.path)act=_p(app.project.path);}catch(e2){err=(err?err+'; ':'')+'active project: '+String(e2);}
_j({active:act,open:a,count:n,error:err});"""

# the app's version and build, with no project needed (a fresh Premiere has none, and that is where the probe starts)
APP = J.SHIM + "var v=null,b=null;try{v=app.version;}catch(e){}try{b=app.build||null;}catch(e2){}_j({version:v,build:b});"


def read_open(answer) -> tuple[list[str], str | None, str | None]:
    """(open paths, active path, why it cannot be trusted) from OPEN's answer. Anything short of a clean, consistent
    answer is a reason: the caller must then treat Premiere as possibly having a project open."""
    if not isinstance(answer, dict):
        return [], None, f"Premiere answered {str(answer)[:80]!r} instead of its open-project list"
    if answer.get("error"):
        return [], None, f"Premiere could not read its open projects ({answer['error']})"
    n, paths, act = answer.get("count"), answer.get("open"), answer.get("active")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        return [], None, f"Premiere reported {n!r} as the number of open projects"
    if not isinstance(paths, list) or len(paths) != n or (act is not None and not isinstance(act, str)):
        return [], None, f"Premiere's open-project list does not add up ({n} projects, list {str(paths)[:120]}, active {str(act)[:80]})"
    if any(not isinstance(x, str) or not x.strip() or x.strip() in ("undefined", "null", "None") for x in paths):
        return [], None, f"Premiere listed an open project with no readable path ({str(paths)[:120]})"
    if act and act.strip() in ("undefined", "null", "None"):
        return [], None, f"Premiere reported {act!r} as the active project"
    if act and norm(act) not in [norm(x) for x in paths]:
        return [], None, f"Premiere's active project {act[:120]} is not in its own list of open projects ({str(paths)[:120]})"
    return list(paths), (act or None), None


def norm(path) -> str:
    """A path in one form for comparing what Luigi asked for with what Premiere reports: symlinks resolved, forward
    slashes, no Windows long-path prefix, one Unicode form."""
    s = str(path).replace("\\", "/")
    if s.startswith("//?/"):
        s = s[4:]
    return unicodedata.normalize("NFC", os.path.normcase(os.path.realpath(s)).replace("\\", "/"))


def own_folder(work: str | os.PathLike) -> bool:
    """Is `work` one of Luigi's own folders: `~/Claude code/luigi_*` itself or inside it (the first folder under
    `~/Claude code` must be the luigi_ one), or a folder named in LUIGI_PREMIERE_OWNED or inside one."""
    p = Path(os.path.realpath(Path(work).expanduser()))
    for o in (x for x in os.environ.get("LUIGI_PREMIERE_OWNED", "").split(os.pathsep) if x):
        o = Path(os.path.realpath(Path(o).expanduser()))
        if p == o or o in p.parents:
            return True
    base = Path(os.path.realpath(Path.home() / "Claude code"))
    return base in p.parents and p.relative_to(base).parts[0].startswith("luigi_")


def guard_js(path: str) -> str:
    """ExtendScript that throws unless the active project is `path` (as Premiere itself reported it). It goes in
    front of a script, so the check and the script run in one evaluation: nothing can change the active project
    between them."""
    return (f"if(!app.project||String(app.project.path).replace(/\\\\/g,'/')!=={J.lit(path)})"
            "{throw new Error('LUIGI_NOT_THE_PROBE_PROJECT');}\n")


# ---------------------------------------------------------------- the run
SCRATCH_NAME = re.compile(r"luigi_probe_[0-9][0-9_-]*\.prproj")  # what premiere.fresh_project(work, "luigi_probe") makes


def last_scratch(work: str | os.PathLike) -> Path:
    """The scratch project the last probe run in `work` made, read from that run's own last_probe.json. Raises
    Refused unless everything about it says it is the probe's: the folder is Luigi's, the file is the run's record,
    the name is a probe name, and the project sits in that same folder."""
    if not own_folder(work):
        raise Refused(f"{work} is not one of Luigi's folders: nothing was read and nothing was sent")
    work = Path(os.path.realpath(Path(work).expanduser()))
    try:
        doc = json.loads((work / "last_probe.json").read_text(encoding="utf-8"))
        notes = doc["notes"] if isinstance(doc, dict) and isinstance(doc.get("notes"), list) else []
    except (OSError, ValueError) as e:
        raise Refused(f"no readable last_probe.json in {work} ({type(e).__name__}): there is no probe run here to close a project for") from e
    named = [n[len("scratch project: "):] for n in notes if isinstance(n, str) and n.startswith("scratch project: ")]
    if len(named) != 1:
        raise Refused(f"last_probe.json in {work} names {len(named)} scratch projects, not one")
    p = Path(named[0])
    if not SCRATCH_NAME.fullmatch(p.name):
        raise Refused(f"{p.name} is not a probe scratch project name (luigi_probe_<time>.prproj)")
    if not p.is_absolute() or Path(os.path.realpath(p.parent)) != work or not own_folder(p):
        raise Refused(f"{p} is not directly inside {work}")
    if not p.is_file():
        raise Refused(f"{p} is not on disk")
    return p


def close_scratch(work: str | os.PathLike, send) -> dict:
    """Close the scratch project the last probe run left open, and nothing else. It is closed only when Premiere has
    exactly that one project open and it is the active one; the check that it is active and the close run in one
    evaluation. Raises Refused before anything is changed; a timeout is raised to the caller, and nothing more is sent.
    Returns {"closed": True|False|None, "detail"}: None when Premiere would not say what is open afterwards."""
    return close_exact(last_scratch(work), send, "the scratch project")


def close_exact(p: Path, send, what: str) -> dict:
    """The guarded close itself, for one of Luigi's own projects whose exact path the caller has already established
    from the run's own record (last_scratch here, livecheck.last_project). Same rules for every caller: exactly that
    one project open, and active; a fail-closed read first; the active check and the close in one evaluation."""
    listed, active, why = read_open(send(OPEN))
    if why:
        raise Refused(f"{why}: nothing was closed")
    if len(listed) != 1 or norm(listed[0]) != norm(p) or not active or norm(active) != norm(p):
        raise Refused(f"Premiere has {listed or 'no project'} open and {active or 'none'} active; the close needs exactly {what} "
                      f"{p} open, and active. Nothing was closed")
    threw = None
    try:
        r = send(guard_js(active) + J.CLOSE)  # save, then close: its own project, so no prompt can ask about unsaved changes
    except B.BridgeTimeout:
        raise
    except B.BridgeError as e:
        r, threw = None, str(e)[:160]  # the guard refused, or the close itself failed: read the list before saying which
    said = f"the close script threw ({threw})" if threw else f"close returned {r.get('ok') if isinstance(r, dict) else r!r}"
    try:
        after, act2, why2 = read_open(send(OPEN))
    except (B.BridgeError, B.BridgeUnavailable) as e:  # a timeout too: the close was sent, so what is open is simply not known
        after, act2, why2 = [], None, f"Premiere did not answer the read of its open projects ({str(e)[:120]})"
    if why2:
        return {"closed": None, "detail": f"{said}, and then {why2}. Nothing more was sent"}
    if any(norm(x) == norm(p) for x in after + ([act2] if act2 else [])):
        return {"closed": False, "detail": f"{said} and Premiere still lists {p.name} as open" + (f" (active: {act2})" if threw else "")}
    return {"closed": True, "detail": f"{p.name} is closed ({said}); Premiere now has {after or 'no project'} open"}


class Stopped(RuntimeError):
    """Premiere stopped answering, or the active project is no longer the probe's: nothing more is sent."""


class Refused(RuntimeError):
    """The probe will not start here. Nothing was created, saved, closed or imported."""


class Probe:
    """One probe run. Everything sent to Premiere goes through `call` (and so through `send`, which a test can
    replace to stand in for the bridge)."""

    def __init__(self, work: str | os.PathLike, mogrt: str | os.PathLike | None = None, timeout: float = 90, send=None,
                 allow_open_projects: bool = False, font: str | None = None):
        self.work = Path(os.path.realpath(Path(work).expanduser()))
        self.font = font  # the PostScript name the font row sets; default: the style's own when the template is one Luigi built
        self.mogrt = Path(mogrt).expanduser() if mogrt else default_mogrt()
        self.timeout = timeout
        self.send = send or (lambda code: B.jsx(code, timeout=self.timeout))
        self.allow_open_projects = allow_open_projects
        self.results: dict[str, dict] = {}
        self.guard_path: str | None = None   # the scratch project's path as Premiere reports it, once it is the active project
        self.others: list[str] = []
        self.ids: dict | None = None
        self.seqs: dict[str, str | None] = {}
        self.mg: dict = {}
        self.mg_text: dict | None = None
        self.mg_now: str | None = None      # the template's words as last read back from Premiere
        self.notes: list[str] = []
        self.stopped_at: str | None = None
        self.project: Path | None = None
        self.speed_checks: list[tuple[str, str, float]] = []  # (row, sequence, speed): judged again from the saved project
        self.speed_save: str | None = "not saved"  # why the save the speed rows read cannot be trusted; None once it can

    # -- plumbing
    def call(self, code: str, guard: bool = True):
        """Send one script. Once the scratch project is the active project every script carries the guard (guard_js),
        except the two sent while it is closed: the read of the open list and the reopen of the scratch project."""
        if self.stopped_at:
            raise Stopped(self.stopped_at)
        if not (guard and self.guard_path):
            return self.send(code)
        try:
            return self.send(guard_js(self.guard_path) + code)
        except B.BridgeTimeout:
            raise
        except B.BridgeError as e:
            try:
                _open, active, why = read_open(self.send(OPEN))
            except (B.BridgeError, B.BridgeUnavailable) as e2:
                why = str(e2)
            if why:
                self.stopped_at = "the active project could not be confirmed"
                self.notes.append("a script failed and Premiere then would not say which project is active: the probe stopped, sending nothing more")
                raise Stopped(self.stopped_at) from e
            if active != self.guard_path:
                self.stopped_at = "the active project changed"
                self.notes.append(f"the active Premiere project is {active or 'none'}, not the probe's scratch project: nothing was sent to it and "
                                  "the probe stopped. Luigi does not touch a project it did not make")
                raise Stopped(self.stopped_at) from e
            raise

    def put(self, op: str, status: str, detail: str = "", **extra) -> None:
        self.results[op] = {"status": status, "detail": str(detail)[:300], **extra}

    def stop(self, where: str, note: str) -> None:
        self.stopped_at = where
        self.notes.append(note)

    def step(self, ops: list[str], fn, label: str | None = None) -> None:
        """Run one probe; whatever it leaves unrecorded among `ops` is recorded here. A timeout stops the run."""
        at = label or ops[0]
        try:
            fn()
        except Stopped:
            pass
        except B.BridgeUnavailable as e:
            self.stop(at, f"the bridge stopped answering at {at}: {e}")
        except B.BridgeTimeout as e:
            self.stop(at, f"Premiere did not answer within {self.timeout:.0f} s at {at}: it may be showing a dialog. Luigi does not answer "
                          "Premiere's dialogs; the probe stopped there")
            hit = at if at in C.OPERATIONS else ops[0] if ops else None  # a step with no row of its own (writing the ids) still stops the run
            if hit:
                self.results.setdefault(hit, {"status": "error", "detail": str(e)[:300]})  # the rest of the step was not run
        except B.BridgeError as e:
            for op in ops:
                self.results.setdefault(op, {"status": "error", "detail": str(e)[:300]})
        except Exception as e:  # noqa: BLE001  a probe must never take the run down: the fault is the finding
            for op in ops:
                self.results.setdefault(op, {"status": "error", "detail": f"{type(e).__name__}: {e}"[:300]})
        for op in ops:
            if op not in self.results:
                self.put(op, "not_run", f"stopped: {self.stopped_at}" if self.stopped_at else "an earlier step it needs did not pass")

    def ok(self, op: str) -> bool:
        return self.results.get(op, {}).get("status") == "pass"

    # -- before anything is made
    def precheck(self) -> dict:
        """Everything that must hold before the probe creates its project. Raises Refused; sends reads only."""
        if not own_folder(self.work):
            raise Refused(f"{self.work} is not one of Luigi's folders (a luigi_* folder directly under ~/Claude code, or one named in "
                          "LUIGI_PREMIERE_OWNED): the probe makes its scratch project nowhere else")
        st = self.call(APP)
        if not isinstance(st, dict) or not st.get("version") or str(st.get("version")) in ("None", "null", "undefined"):
            raise Refused("Premiere did not report its version: nothing can be recorded for an unknown version")
        self.others, active, why = read_open(self.call(OPEN))
        if why:  # never "probably nothing open": with or without the flag, an answer that cannot be trusted is a refusal
            raise Refused(f"{why}, so Luigi cannot tell that no project is open. Nothing was made and nothing was saved")
        if (self.others or active) and not self.allow_open_projects:
            raise Refused("Premiere has " + (", ".join(self.others) or active) + " open. The probe creates, closes and reopens "
                          "a project, and what that does to another open project with unsaved changes has not been shown on this version. "
                          "Save and close every project in Premiere yourself, leave Premiere open, and run the probe again. Luigi saved nothing")
        return st

    # -- probes
    def p_project(self) -> None:
        self.project = P.fresh_project(self.work, "luigi_probe")
        self.work.mkdir(parents=True, exist_ok=True)
        r = self.call(J.new_project(str(self.project)))
        if not r.get("ok") or not r.get("path") or norm(r["path"]) != norm(self.project):
            self.stop("project.new_save_reopen", f"newProject returned {r}, and the active project is not the scratch project {self.project}: the probe sends nothing more")
            self.put("project.new_save_reopen", "fail", f"newProject returned {r}; wanted the active project to be {self.project}")
            return
        self.guard_path = r["path"]
        if self.others:
            listed, _act, why = read_open(self.call(OPEN))
            now = [norm(x) for x in listed]
            gone = [x for x in self.others if norm(x) not in now]
            self.put("project.new_leaves_others_open", "error" if why else "fail" if gone else "pass",
                     why if why else f"no longer open after newProject: {gone}" if gone else f"{len(self.others)} other project(s) still open after newProject (their unsaved state is not checked)")
        else:
            self.put("project.new_leaves_others_open", "not_run", "no other project was open (the probe refuses to start otherwise)")

    def p_xml(self) -> None:
        make_media(self.work)
        xmls = write_xmls(self.work)
        self.xmls = xmls
        for v, p in xmls.items():
            if v in B73_VARIANTS:  # imported at the end of the run (p_xml_b73), so a dialog there loses no earlier row
                continue
            r = self.call(J.import_files([str(p)]))
            self.seqs[v] = f"luigi_probe_{v}" if f"luigi_probe_{v}" in (r.get("sequences") or []) else None
        ins = self.call(J.INSPECT)
        s = next((q for q in ins["sequences"] if q["name"] == self.seqs.get("base")), None)
        if not s:
            self.put("xml.import", "fail", "the sequence did not arrive")
            return
        want = [("probe a", 0, 90 * TICK, SRC_IN * TICK), ("probe b", 90 * TICK, SEQ_FRAMES * TICK, SRC_IN * TICK)]
        got = [(c["name"], c["start"], c["end"], c["inPoint"]) for c in s["video"]]
        off = [c["name"] for c in s["video"] + s["audio"] if c.get("offline")]
        ok = (s["w"], s["h"]) == (1080, 1920) and got == want and not off and len(s["audio"]) >= 1
        self.put("xml.import", "pass" if ok else "fail", f"{s['w']}x{s['h']}, video {got}, {len(s['audio'])} audio clips, offline {off or 'none'}")

    def _xml_keys(self, op: str, k: dict, v0: float, v1: float, at=KEYS_AT) -> None:
        keys, vals = k.get("keys") or [], k.get("values") or []
        if not k.get("varying") or len(keys) < 2 or len(vals) < 2:
            self.put(op, "fail", f"time-varying {k.get('varying')}, {len(keys)} keys, {len(vals)} values")
            return
        t_ok, t_det = times_ok(keys, at)
        if not (close(vals[0], v0, 0.02) and close(vals[-1], v1, 0.02)):
            self.put(op, "fail", f"{len(keys)} keys arrived, with values {vals[0]} and {vals[-1]}; the XML says {v0:g} and {v1:g}; {t_det}", key_ticks=keys)
        elif not t_ok:
            self.put(op, "fail", f"{len(keys)} keys, values {vals[0]} and {vals[-1]}; {t_det}", key_ticks=keys)
        else:
            self.put(op, "pass", f"{len(keys)} keys, values {vals[0]} and {vals[-1]}; {t_det}", key_ticks=keys)

    def p_xml_variants(self) -> None:
        if self.seqs.get("keys"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["keys"]))
            a = next((c for c in d["video"] if c["name"] == "probe a"), {})
            self._xml_keys("xml.keyframes.scale", a.get("scale") or {}, 100, 120, at=(SRC_IN, SRC_IN + 60))  # with_keyframes: file frames 30 and 90
            # the XML carries linear gain (0.5, 0.25); Premiere holds its own level scale: compared in dB
            self.results["xml.keyframes.level"] = judge_level({"found": True, **(((d["audio"] or [{}])[0]).get("level") or {})}, J.db_from_gain(0.5), J.db_from_gain(0.25))
        else:
            self.put("xml.keyframes.scale", "fail", "the XML with keyframes did not import as a sequence")
            self.put("xml.keyframes.level", "fail", "the XML with keyframes did not import as a sequence")
        if self.seqs.get("keys_in"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["keys_in"]))
            self.results["xml.keyframes.level.in_point"] = judge_level_in_point_all(d["audio"] or [])
        else:
            self.put("xml.keyframes.level.in_point", "fail", "the XML with level keyframes on a clip with an in point did not import as a sequence")
        if self.seqs.get("dissolve"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["dissolve"]))
            tr = d.get("transitions") or []
            self.put("xml.transition.dissolve", "pass" if tr else "fail",
                     f"{len(tr)} transitions: {[(t['name'], t['start'] // TICK, t['end'] // TICK) for t in tr]}" + (f"; {d['transitions_error']}" if d.get("transitions_error") else ""))
        else:
            self.put("xml.transition.dissolve", "fail", "the XML with a dissolve did not import as a sequence")
        if self.seqs.get("speed"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["speed"]))
            a = next((c for c in d["video"] if c["name"] == "probe a"), {})
            self.results["xml.speed"] = judge_speed(a, 0.5)
            self.speed_checks.append(("xml.speed", self.seqs["speed"], 0.5))
        else:
            self.put("xml.speed", "fail", "the XML with a speed change did not import as a sequence")

    def p_save_for_speeds(self) -> None:
        """Save the scratch project for the speed rows to read: trusted only when Premiere says it saved, the project it
        saved is the guarded scratch project, and the file on disk is newer than before."""
        p = self.project
        try:
            before = p.stat().st_mtime_ns if p is not None else None
        except OSError:
            before = None
        r = self.call(J.SAVE)
        try:
            after = p.stat().st_mtime_ns if p is not None else None
        except OSError:
            after = None
        if not (isinstance(r, dict) and r.get("ok")):
            self.speed_save = f"the save before reading them did not report success ({r})"
        elif not r.get("path") or not self.guard_path or norm(r["path"]) != norm(self.guard_path):
            self.speed_save = f"the save before reading them saved {r.get('path')}, not the scratch project"
        elif after is None or (before is not None and after <= before):
            self.speed_save = "the project file did not change on disk when it was saved before reading them"
        else:
            self.speed_save = None

    def p_speeds_from_project(self) -> None:
        """Each speed row that Premiere's scripting answer did not already fail, judged on the source frames Premiere
        stored in the scratch project it just saved (read from disk; nothing is sent). Only this run's own scratch
        project is read. A project that cannot be read leaves the row unverified, never a pass."""
        todo = [(op, seq, v) for op, seq, v in self.speed_checks if (self.results.get(op) or {}).get("status") == "unverified"]
        if not todo:
            return
        p = self.project
        why = None
        if p is None or not SCRATCH_NAME.fullmatch(p.name) or Path(os.path.realpath(p)).parent != Path(os.path.realpath(self.work)) or not p.is_file():
            why = f"the scratch project {p} is not this run's own file on disk"
        elif self.speed_save:
            why = self.speed_save
        for op, seq, v in todo:
            echo = self.results[op]["detail"]
            if why is None:
                try:
                    c = next((x for x in PJ.video_clips(p, seq) if x["name"] == "probe a"), None)
                    self.results[op] = judge_speed_project(c, v, echo=echo)
                    continue
                except (OSError, ValueError, LookupError, EOFError) as e:
                    why_one = f"the saved project could not be read ({type(e).__name__}: {e})"
            else:
                why_one = why
            self.put(op, "unverified", f"{echo}; {why_one}")

    def p_xml_b73(self) -> None:
        """B7.3's rows, last in the run: their XMLs are imported only now, after every older row is judged, so a dialog
        on one of them stops nothing that came before. Keys on position, rotation and opacity; bezier keys on scale;
        the two dips; one constant speed per speed mapping.json maps to a row."""
        for v in B73_VARIANTS:
            r = self.call(J.import_files([str(self.xmls[v])]))
            self.seqs[v] = f"luigi_probe_{v}" if f"luigi_probe_{v}" in (r.get("sequences") or []) else None
        for v in SPEEDS:
            op = MAP.speed_row(v)
            if self.seqs.get(speed_variant(v)):
                d = self.call(_fill(SEQ_DETAIL, seq=self.seqs[speed_variant(v)]))
                self.results[op] = judge_speed(next((c for c in d["video"] if c["name"] == "probe a"), {}), v)
                self.speed_checks.append((op, self.seqs[speed_variant(v)], v))
            else:
                self.put(op, "fail", f"the XML with speed {v:g} did not import as a sequence")
        if self.seqs.get("motion"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["motion"]))
            a = next((c for c in d["video"] if c["name"] == "probe a"), {})
            self.results["xml.keyframes.position"] = judge_position(a.get("position") or {})
            self.results["xml.keyframes.rotation"] = judge_values(a.get("rotation") or {}, 0.0, MOVE_TO["rotation"], 0.05)
            self.results["xml.keyframes.opacity"] = judge_values(a.get("opacity") or {}, 100.0, MOVE_TO["opacity"], 0.2)
        else:
            for op in ("xml.keyframes.position", "xml.keyframes.rotation", "xml.keyframes.opacity"):
                self.put(op, "fail", "the XML with position, rotation and opacity keys did not import as a sequence")
        if self.seqs.get("bezier"):
            d = self.call(_fill(SEQ_DETAIL, seq=self.seqs["bezier"]))
            a = next((c for c in d["video"] if c["name"] == "probe a"), {})
            v = self.call(_fill(VALUES_AT, seq=self.seqs["bezier"], comp="Motion", prop="Scale", at=[[u, int(round(u * 60)) * TICK] for u in BEZIER_AT]))
            self.results["xml.keyframes.bezier"] = judge_bezier(a.get("scale") or {}, (v or {}).get("values") or {})
        else:
            self.put("xml.keyframes.bezier", "fail", "the XML with bezier keys did not import as a sequence")
        for which in ("dip_black", "dip_white"):
            op = f"xml.transition.{which}"
            if self.seqs.get(which):
                d = self.call(_fill(SEQ_DETAIL, seq=self.seqs[which]))
                self.results[op] = judge_transition(d.get("transitions") or [], MAP.effect(f"transition.{which}")["xml"].get("premiere_name") or MAP.effect(f"transition.{which}")["xml"]["name"])
            else:
                self.put(op, "fail", f"the XML with a {which.replace('_', ' to ')} did not import as a sequence")

    def p_swap(self) -> None:
        """bridge.clip.replace_media: a ProRes 4444 clip with alpha (what a regenerated layer is) on V2 of a sequence of
        its own, moved to another 4444 file by swap.apply itself (the same script and changeMediaPath flag that
        `luigi package regen --swap` sends). Pass only when that clip's media changed and nothing else did, and the
        change is still there after a save, close and reopen of the scratch project."""
        from . import swap as SW

        m = self.work / "media"
        m.mkdir(parents=True, exist_ok=True)
        for n in (SWAP_FILE, SWAP_NEW):
            if not (m / n).exists():
                (m / n).write_bytes(b"")  # make_media made none (a stand-in Premiere in the tests)
        s = base_sequence("luigi_probe_swap")
        s.add_file(X.File("s", f"media/{SWAP_FILE}", SWAP_FRAMES, f"{FPS}/1", 1080, 1920, has_audio=False))
        s.add(X.Clip("swap-1", "probe swap", "s", "video", 1, 0, 90, SRC_IN))
        xml = self.work / "xml" / "luigi_probe_swap.xml"
        xml.parent.mkdir(parents=True, exist_ok=True)
        xml.write_text(X.to_xml(s, str(self.work.resolve())), encoding="utf-8")
        r = self.call(J.import_files([str(xml)]))
        if "luigi_probe_swap" not in (r.get("sequences") or []):
            self.put(SW.ROW, "fail", "the XML with the clip to swap did not import as a sequence")
            return
        new = str((m / SWAP_NEW).resolve())
        try:
            res = SW.apply(self.call, "", ["luigi_probe_swap"], ["probe swap"], str((m / SWAP_FILE).resolve()), new)
        except SW.Refused as e:
            self.put(SW.ROW, "fail", self._plain(f"refused before the swap: {e}")[:300])
            return
        if not res["ok"]:
            self.put(SW.ROW, "fail", self._plain("; ".join(f"{x['step']}: {'ok' if x['ok'] else 'FAIL'} ({x.get('detail', '')})" for x in res["steps"]))[:400])
            return
        if not self._cycle(SW.ROW):
            return
        snap = self.call(SW.SNAPSHOT)
        clip = next((c for c in SW.clips_of(snap if isinstance(snap, dict) else {}) if c["seq"] == "luigi_probe_swap" and c["name"] == "probe swap"), None)
        if not clip or not SW.same(clip.get("path"), new):
            self.put(SW.ROW, "fail", self._plain(f"after save, close and reopen the clip plays {clip.get('path') if clip else 'nothing'}, not the new file")[:300])
            return
        self.put(SW.ROW, "pass", "Replace Footage moved a ProRes 4444 clip to another 4444 file; its times and name, and every other clip in the project, "
                 "read the same before and after, and the new file is still there after save, close and reopen")

    def _plain(self, t) -> str:
        """Text for the shared table: no local paths, user folders or scratch names in it."""
        t = str(t)
        for w in {str(self.work.resolve()), str(self.work), norm(self.work)}:
            t = t.replace(w, "<probe folder>")
        t = re.sub(r"luigi_probe_\w+", "<probe sequence>", t)
        return re.sub(r"(/Users/|/home/|[A-Za-z]:[\\/]+Users[\\/]+)[^/\\\s'\"]+", r"\1<user>", t)

    def _cycle(self, row: str) -> bool:
        """Save, close and reopen the scratch project (as p_reopen does), so a row can read back what survived. Puts a
        failed row and stops the run when any step does not hold; True when the scratch project is active again."""
        before = self._stamp()
        self.call(J.SAVE)
        if self._stamp() in (None, before):
            self.put(row, "fail", "the scratch project did not save after the swap")
            return False
        mine = self.guard_path
        self.call(J.CLOSE)
        self.guard_path = None
        listed, active, why = read_open(self.call(OPEN, guard=False))
        new = [x for x in listed + ([active] if active else []) if norm(x) not in [norm(y) for y in self.others]]
        if why or new:
            self.put(row, "fail", "after closing the scratch project " + (why or "a project not open at the start is open") + ": not reopened")
            self.stop(row, "Premiere's open projects could not be confirmed after the close; the probe stopped without opening anything")
            return False
        o = self.call(J.open_project(str(self.project)), guard=False)
        if not isinstance(o, dict) or not o.get("ok") or not o.get("path") or norm(o["path"]) != norm(mine):
            self.put(row, "fail", "the scratch project did not come back as the active project")
            self.stop(row, "the scratch project did not reopen; the probe stopped")
            return False
        self.guard_path = o["path"]
        return True

    def p_keyframes(self) -> None:
        seq = self.seqs["base"]
        for op, kind, comp, prop, v0, v1 in (
                ("keyframes.motion.scale", "video", "Motion", "Scale", 100.0, 120.0),
                ("keyframes.motion.position", "video", "Motion", "Position", [0.5, 0.5], [0.4, 0.6]),
                ("keyframes.opacity", "video", "Opacity", "Opacity", 100.0, 40.0),
                ("keyframes.volume.level", "audio", "Volume", "Level", J.level_from_db(LEVEL_DB[0]), J.level_from_db(LEVEL_DB[1]))):
            def one(op=op, kind=kind, comp=comp, prop=prop, v0=v0, v1=v1):
                r = self.call(_fill(KEYFRAMES, seq=seq, kind=kind, track=0, start=0, comp=comp, prop=prop, d0=0, d1=J.TICKS, v0=v0, v1=v1))
                # a level is meant in dB and set in Premiere's own scale (jsx.level_from_db): judged in dB, both recorded
                self.results[op] = judge_level(r, *LEVEL_DB) if prop == "Level" else judge_keys(r, v0, v1)
            self.step([op], one)

    def p_captions(self) -> None:
        r = self.call(J.caption_track(self.seqs["base"], str(self.work / "media" / "probe.srt")))
        if r.get("made"):
            # no script in Premiere 27 can see a caption track (B3), so there is nothing to read back: not a pass
            self.put("caption.track.create", "unverified", "createCaptionTrack returned true; ExtendScript cannot see a caption track, so the track is not read back")
        else:
            self.put("caption.track.create", "fail", f"createCaptionTrack returned {r.get('made')}" + (f"; {r['error']}" if r.get("error") else ""))

    def p_mogrt(self) -> None:
        seq, track, at = self.seqs["base"], 1, 0
        self.mg = {"seq": seq, "track": track, "at": at}
        r = self.call(_fill(MOGRT_PLACE, seq=seq, path=str(self.mogrt), at=at, track=track))
        if not r.get("placed"):
            self.put("mogrt.place", "error" if r.get("error") else "fail", r.get("error") or f"importMGT returned {r.get('returned')}; clips on the track {r.get('clips_before')} to {r.get('clips_after')}")
            return
        self.put("mogrt.place", "pass", f"placed as '{r.get('name')}', {r['start'] // TICK} to {r['end'] // TICK} frames")
        ls = self.call(_fill(MOGRT_LIST, **self.mg))
        params = ls.get("params") or []
        if not params:
            self.put("mogrt.params.list", "fail", f"no controls read (via {ls.get('via')}; {ls.get('mgt_error') or ls.get('error') or 'no error'})")
            return
        self.put("mogrt.params.list", "pass", f"{len(params)} controls via {ls.get('via')}: {[p['name'] for p in params][:12]}", via=ls.get("via"),
                 controls=[{"component": p["comp_name"], "name": p["name"], "type": "colour" if p.get("colour") else p["type"]} for p in params])
        tp = pick_text(params)
        if tp is None or text_of(tp.get("value")) is None:
            for op in ("mogrt.text.read", "mogrt.text.write", "mogrt.text.write_twice"):
                self.put(op, "fail", "no control with a text value among the controls read")
        else:
            self.mg_text = tp
            raw = raw_text(tp)
            self.mg_now = text_of(tp["value"])
            self.put("mogrt.text.read", "pass", f"'{tp['name']}' reads '{self.mg_now[:60]}' ({raw['form']}, {raw['raw_length']} characters, "
                     f"first codes {' '.join((raw['raw_codes'] or [])[:8]) or 'not read'})", control=tp["name"], **raw)
            value = tp["value"]

            def write(words, value):
                """Set the words, read them back. (verdict, detail, value as Premiere now holds it)"""
                w = self.call(_fill(MOGRT_SET, **self.mg, comp=tp["comp"], index=tp["index"], mode="value", value=with_text(value, words)))
                if w.get("error"):
                    return "error", str(w["error"]), value
                got = text_of(w.get("after"))
                self.mg_now = got  # whatever the control holds now is what must still be there after the reopen
                return ("pass" if got == words else "fail"), f"set '{words}', read back '{str(got)[:60]}' (setValue returned {w.get('ret')})", w.get("after")
            for op, words in (("mogrt.text.write", "Luigi probe A"), ("mogrt.text.write_twice", "Luigi probe B")):
                verdict, detail, value = write(words, value)
                self.put(op, verdict, detail)
                if verdict != "pass":
                    break
            if self.ok("mogrt.text.write"):
                seen = []
                for script, words in UNICODE_TEXTS:
                    verdict, detail, value = write(words, value)
                    seen.append((script, verdict, detail))
                    if verdict == "error":
                        break
                worst = "error" if any(v == "error" for _, v, _ in seen) else "fail" if any(v != "pass" for _, v, _ in seen) or len(seen) < len(UNICODE_TEXTS) else "pass"
                self.put("mogrt.text.write_unicode", worst, "; ".join(f"{sc}: {d}" for sc, _, d in seen), scripts={sc: v for sc, v, _ in seen})
        picked = pick_number(params, self.mg_text)
        if picked is None:
            self.put("mogrt.param.number.write", "not_run", "this template exposes no numeric control of its own that the probe can move to a value surely inside its range")
        else:
            num, want = picked
            w = self.call(_fill(MOGRT_SET, **self.mg, comp=num["comp"], index=num["index"], mode="value", value=want))
            self.put("mogrt.param.number.write", "error" if w.get("error") else "pass" if close(w.get("after"), want) else "fail",
                     w.get("error") or f"'{num.get('comp_name')} > {num['name']}' {num['value']} set to {want}, read back {w.get('after')} "
                                       "(the range is not readable by script; the value is inside any range that holds the old one)",
                     control=f"{num.get('comp_name')} > {num['name']}", before=num["value"], set=want, after=w.get("after"))
        col = next((p for p in params if p.get("colour")), None)
        if col is None:
            self.put("mogrt.param.colour.write", "not_run", "this template exposes no colour control")
        else:
            want = [255, 10, 200, 30]
            w = self.call(_fill(MOGRT_SET, **self.mg, comp=col["comp"], index=col["index"], mode="colour", value=want))
            self.put("mogrt.param.colour.write", "error" if w.get("error") else "pass" if close(w.get("after"), want, 0.02) else "fail",
                     w.get("error") or f"'{col['name']}' set to {want}, read back {w.get('after')}")

        # B7.2 (PR 5): a point control, the placed clip's length, the font of its text, and switching a clip off
        pt = pick_point(params, self.mg_text)
        if pt is None:
            self.put("mogrt.param.point.write", "not_run", "this template exposes no point control of its own")
        else:
            # a point read as a fraction of the frame goes to a quarter across, three quarters down; one in pixels to 80% of itself
            frac = max(abs(float(x)) for x in pt["value"]) <= 1.5
            want = [0.25, 0.75] if frac else [round(float(x) * 0.8, 2) for x in pt["value"]]
            w = self.call(_fill(MOGRT_SET, **self.mg, comp=pt["comp"], index=pt["index"], mode="value", value=want))
            ok = not w.get("error") and close(w.get("after"), want)
            unit = ("fraction" if frac else "pixels") if ok else None  # the fill plan sends a position in this unit; with none recorded the row is unproven
            self.put("mogrt.param.point.write", "error" if w.get("error") else "pass" if ok else "fail",
                     w.get("error") or f"'{pt['name']}' {pt['value']} set to {want}, read back {w.get('after')}; the control reads as {unit or 'unknown'}",
                     control=pt["name"], before=pt["value"], set=want, after=w.get("after"), unit=unit)
        d = self.call(_fill(MOGRT_END, **self.mg, ticks=TEMPLATE_FRAMES * TICK))
        got = (d.get("after") or 0) / TICK
        self.put("mogrt.duration.set", "error" if d.get("error") else "pass" if close(got, TEMPLATE_FRAMES) else "fail",
                 d.get("error") or f"placed at {(d.get('before') or 0) / TICK:g} frames; end set for {TEMPLATE_FRAMES}, reads {got:g} frames")
        if not self.ok("mogrt.text.write"):
            self.put("mogrt.text.font.write", "not_run", "the text was not set")
        else:
            ls2 = self.call(_fill(MOGRT_LIST, **self.mg))
            tp2 = next((p for p in ls2.get("params") or [] if p["comp"] == self.mg_text["comp"] and p["index"] == self.mg_text["index"]), None)
            from . import titles as TT

            font = self.font or TT.font_for_template(C.sha256_file(self.mogrt)) or PROBE_FONT  # a style's own template is proven with its own font
            nv = with_font(tp2.get("value"), font) if tp2 else None
            if nv is None:
                self.put("mogrt.text.font.write", "not_run", "this template's text does not carry a font a script can set (no fontEditValue): the font stays the template's own")
            else:
                w = self.call(_fill(MOGRT_SET, **self.mg, comp=tp2["comp"], index=tp2["index"], mode="value", value=nv))
                f = font_of(w.get("after"))
                self.put("mogrt.text.font.write", "error" if w.get("error") else "pass" if f == font else "fail",
                         w.get("error") or f"font set to {font}, reads back {f!r}; the words read '{str(text_of(w.get('after')))[:40]}'", font=font)
                self.mg_now = text_of(w.get("after"))
        c = self.call(_fill(CLIP_DISABLE, **self.mg))
        self.put("clip.disable", "error" if c.get("error") else "pass" if c.get("off") is True and c.get("back") is False else "fail",
                 c.get("error") or f"disabled was {c.get('before')}; set off, read {c.get('off')}; set on again, read {c.get('back')}")

    def _stamp(self) -> tuple | None:
        """The scratch project file's size and modified time, or None when it is not on disk."""
        try:
            st = self.project.stat()
        except OSError:
            return None
        return (st.st_size, st.st_mtime_ns)

    def p_ids_write(self) -> None:
        self.ids = self.call(_fill(IDS_WRITE, seq=self.seqs["base"], name=f"probe a [{LUIGI_ID}]", id=LUIGI_ID))

    def p_reopen(self) -> None:
        before = self._stamp()
        s = self.call(J.SAVE)
        after_save = self._stamp()
        if after_save is None or after_save == before:  # judged by the file, not by what save() returns (Adobe documents 0 for success)
            self.put("project.new_save_reopen", "fail", f"save returned {s.get('ok') if isinstance(s, dict) else s!r} and the project file "
                     + ("is not on disk" if after_save is None else "did not change") + ": the project is not closed")
            return
        mine = self.guard_path
        c = self.call(J.CLOSE)
        self.guard_path = None  # closed, or about to be shown not closed: either way no guarded script follows until it is reopened
        listed, active, why = read_open(self.call(OPEN, guard=False))
        if why:
            self.put("project.new_save_reopen", "fail", f"after close, {why}: not reopened")
            self.stop("project.new_save_reopen", "Premiere would not say what is open after the scratch project was closed; the probe stopped without opening anything")
            return
        if any(norm(x) == norm(mine) for x in listed + ([active] if active else [])):
            self.put("project.new_save_reopen", "fail", f"close returned {c.get('ok') if isinstance(c, dict) else c!r} but Premiere still lists the scratch project as open: not reopened")
            self.stop("project.new_save_reopen", "the scratch project did not close; the probe stopped without opening it again")
            return
        new = [x for x in listed + ([active] if active else []) if norm(x) not in [norm(y) for y in self.others]]
        if new:
            self.put("project.new_save_reopen", "fail", f"after closing the scratch project Premiere has {new} open, which were not open when the probe started: not reopened")
            self.stop("project.new_save_reopen", "a project was opened in Premiere while the probe ran; the probe stopped without opening anything")
            return
        o = self.call(J.open_project(str(self.project)), guard=False)
        if not o.get("ok") or not o.get("path") or norm(o["path"]) != norm(mine):
            self.put("project.new_save_reopen", "fail", f"reopen returned {o.get('ok')} and the active project is {o.get('path')}, not the scratch project")
            self.stop("project.new_save_reopen", "the scratch project did not come back as the active project; the probe stopped")
            return
        self.guard_path = o["path"]
        back = o.get("sequences", 0) >= 1
        self.put("project.new_save_reopen", "pass" if back else "fail", f"saved, closed (no longer in the open list), reopened with {o.get('sequences')} sequences")
        if not back:
            return
        if self.ids is not None:
            r = self.call(_fill(IDS_READ, seq=self.seqs["base"]))
            w = self.ids
            self.put("id.clip_name", "pass" if r.get("name") == f"probe a [{LUIGI_ID}]" else "fail", f"clip name after reopen: {r.get('name')}")
            self.put("id.node_id", "pass" if w.get("node") and r.get("node") == w.get("node") else "fail", f"node id before {w.get('node')}, after {r.get('node')}")
            self.put("id.sequence_marker", "pass" if LUIGI_ID in (r.get("markers") or []) else "fail", f"marker comments after reopen: {r.get('markers')}")
        if not self.ok("mogrt.text.write"):
            self.put("mogrt.text.survives_reopen", "not_run", "the text was not set")
        else:
            ls = self.call(_fill(MOGRT_LIST, **self.mg))
            tp = next((p for p in ls.get("params") or [] if p["comp"] == self.mg_text["comp"] and p["index"] == self.mg_text["index"]), None)
            got = text_of(tp["value"]) if tp else None
            want = self.mg_now
            if want is None:  # nothing was read back before the close, so there is nothing for the reopened text to match: never a pass
                self.put("mogrt.text.survives_reopen", "fail", f"the text before the close was not read back; after reopen it reads '{str(got)[:60]}'")
                return
            self.put("mogrt.text.survives_reopen", "pass" if got == want else "fail", f"after reopen the text reads '{str(got)[:60]}', wanted '{want}'")

    def _read_xml(self, name: str) -> Path:
        """The base XML under another sequence name, for the read-back rows (readback.py)."""
        p = self.work / "xml" / f"{name}.xml"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(X.to_xml(base_sequence(name), str(self.work.resolve())), encoding="utf-8")
        return p

    def run(self) -> dict:
        """Check the preconditions (Refused when they do not hold), run every probe in order, and return the
        capabilities document. A run that stopped part-way says so in `stopped`."""
        st = self.precheck()
        template = {"sha256": C.sha256_file(self.mogrt), "name": self.mogrt.name} if self.mogrt.is_file() else None
        mog = list(C.TEMPLATE_OPS)
        self.step(["project.new_leaves_others_open"], self.p_project, label="project.new_save_reopen")
        if self.guard_path:
            self.step(["xml.import"], self.p_xml)
        if self.ok("xml.import"):
            self.step(["xml.keyframes.scale", "xml.keyframes.level", "xml.keyframes.level.in_point", "xml.transition.dissolve", "xml.speed"], self.p_xml_variants)
            self.p_keyframes()
            self.step(["caption.track.create"], self.p_captions)
            if template:
                self.step([op for op in mog if op != "mogrt.text.survives_reopen"] + ["clip.disable"], self.p_mogrt)
            self.step([], self.p_ids_write, label="writing the ids")
            self.step(["project.new_save_reopen", "id.clip_name", "id.node_id", "id.sequence_marker"] + (["mogrt.text.survives_reopen"] if template else []), self.p_reopen)
            if self.ok("project.new_save_reopen") and self.guard_path and not self.stopped_at:  # the read-back rows (B7.6), in a sequence of their own
                RB.run(self, self._read_xml)
            if self.ok("project.new_save_reopen") and self.guard_path:  # last, in the reopened scratch project: no earlier row waits on it
                ST.run(self, _fill, SEQ_DETAIL, judge_level, SEQ_FRAMES, FPS, MEDIA_FRAMES)
            if self.ok("project.new_save_reopen") and self.guard_path:  # B7.3's rows after all the rest: a dialog here loses none of them
                self.step(B73_ROWS, self.p_xml_b73, label="xml.keyframes.position")
                self.step([], self.p_save_for_speeds, label="saving after the B7.3 rows")  # the speed rows read this save from disk
                self.step([], self.p_speeds_from_project, label="reading the speeds from the saved project")  # before the swap's own save, close and reopen
                self.step(["bridge.clip.replace_media"], self.p_swap)  # B7.7, after B7.3's rows: the swap `luigi package regen --swap` sends
                self.step([], lambda: self.call(J.SAVE), label="saving after the swap")  # the scratch project is not left with unsaved changes
            else:
                for op in B73_ROWS + ["bridge.clip.replace_media"]:
                    self.put(op, "not_run", f"stopped: {self.stopped_at}" if self.stopped_at else "run in the reopened scratch project, which did not reopen")
        if not template:
            self.notes.append(f"no template at {self.mogrt}: the template operations were not probed")
        self.put("id.project_metadata", "not_run", "not probed: writing a Luigi field needs a new field in Premiere's project metadata schema, which may "
                 "outlive the scratch project; not probed without an explicit go-ahead")
        self.put("aecomp.import", "not_run", "needs an .aep made in After Effects; After Effects is not run before decision 3 of the B7 plan is confirmed")
        for op in C.ops_for("premiere"):
            if op not in self.results and op not in C.NOT_AVAILABLE and (template or op not in mog):
                self.put(op, "not_run", f"stopped: {self.stopped_at}" if self.stopped_at else "an earlier step it needs did not pass")
        if self.project:
            self.notes.append(f"scratch project: {self.project}")
        return C.record("premiere", st.get("version"), st.get("build"), self.results, notes=self.notes, template=template, stopped=self.stopped_at)
