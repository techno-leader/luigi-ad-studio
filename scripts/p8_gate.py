"""P8.1 gate (motion foundation): squircle matte, GL transitions, stutter hook, cut planner and motion registers on
NOVA's own Solaaya footage, at 1440 px wide (9:16 1440 x 2560, 4:5 1440 x 1800), each item as A / B / C variants
with a contact sheet, staged on this machine's disk.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p8_cache .venv/bin/python scripts/p8_gate.py run
    PYTHONPATH=. .venv/bin/python scripts/p8_gate.py report     # README, MANIFEST (path, size, sha256), items.json

Stage: LUIGI_P8_STAGE (default ~/Claude code/luigi_p8_gate). No paid calls. Footage: SM Studio's Solaaya shoot (own),
the Rosh Hashanah Solaaya film (own production) and without_text_on_the_final_frame (agreement on file). Music: the
Pixabay acoustic guitar track of the generated Solaaya film (Pixabay Content License). Sources are 1080 wide, so the
1440 renders scale the footage up (Lanczos) while every graphic, matte edge and transition is drawn at 1440.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from luigi.edit import run
from luigi.edit.videoio import decode
from luigi.media import ffmpeg
from luigi.safety import media_arg

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
GOLDEN = Path(os.environ.get("LUIGI_GOLDEN") or Path.home() / "Claude code/luigi_golden")
MUSIC = OD / "Video_Studio/projects/2026-09_solaaya_generated/01_story/music/g1_1_acoustic_guitar_preview30.m4a"
STAGE = Path(os.environ.get("LUIGI_P8_STAGE") or Path.home() / "Claude code/luigi_p8_gate")
PUMP = GOLDEN / "pump_macro.mp4"
PACK = GOLDEN / "full_shot_6b_5fe4e6.mp4"
HANDS = GOLDEN / "solaaya_pump_vertical_acc964.mp4"
ROSH = GOLDEN / "solaaya_rosh_hashannah_video_bal_mirasa_1e64e1.mp4"
FINAL = GOLDEN / "without_text_on_the_final_frame_e2be9c.mp4"
SIZES = {"9:16": (1440, 2560), "4:5": (1440, 1800)}
TAG = {"9:16": "9x16", "4:5": "4x5"}
FPS = 30
SERIF = {"font": "Newsreader", "color": "#fff8ee", "weight": 400}
ITEMS: list[dict] = []


def out_dir(item: str) -> Path:
    d = STAGE / "items" / item
    d.mkdir(parents=True, exist_ok=True)
    return d


def mux(video: Path, dst: Path, music_start: float = 0.0) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(video), "-ss", f"{music_start:.3f}", "-i", media_arg(MUSIC), "-map", "0:v", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-af", "afade=t=out:st=0:d=0.01", "-shortest", media_arg(dst)])
    return dst


def copy(src: Path, dst: Path) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-c", "copy", media_arg(dst)])
    return dst


def sheet(videos: dict[str, Path], times: list[float], w: int, h: int, out: Path, title: str) -> Path:
    """Rows A, B, C; columns the same moments of each variant."""
    tw = 220
    th = round(tw * h / w)
    rows = []
    for _lab, v in videos.items():
        fr = decode(v, w // 4, h // 4, FPS, "rgb24")
        rows.append([fr[min(len(fr) - 1, int(round(t * FPS)))] for t in times])
    gap, top, left = 6, 44, 34
    im = Image.new("RGB", (left + len(times) * (tw + gap), top + len(rows) * (th + gap)), (18, 18, 20))
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill=(235, 235, 235))
    for c, t in enumerate(times):
        d.text((left + c * (tw + gap) + 4, 26), f"{t:.2f} s", fill=(170, 170, 170))
    for r, (lab, row) in enumerate(zip(videos, rows, strict=True)):
        d.text((10, top + r * (th + gap) + th // 2), lab, fill=(240, 150, 80))
        for c, f in enumerate(row):
            im.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), (left + c * (tw + gap), top + r * (th + gap)))
    im.save(out, quality=90)
    return out


def item(id_: str, title: str, aspect: str, what: str, variants: dict[str, dict], times: list[float], metrics: dict) -> None:
    d = out_dir(id_)
    w, h = SIZES[aspect]
    vids = {k: v["file"] for k, v in variants.items()}
    sheet(vids, times, w, h, d / f"{id_}_sheet.jpg", f"{title} ({aspect}, {w} x {h})")
    ITEMS.append({"id": id_, "title": title, "aspect": aspect, "size": [w, h], "what": what, "sheet": f"items/{id_}/{id_}_sheet.jpg",
                  "variants": {k: {"label": v["label"], "file": str(Path(v["file"]).relative_to(STAGE))} for k, v in variants.items()},
                  "metrics": metrics})
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")


def beats() -> Path:
    wrap = STAGE / "music_for_beats.mp4"  # ingest wants a video stream: the track over a small black picture
    if not wrap.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x568:r=30", "-i", media_arg(MUSIC), "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", media_arg(wrap)])
    r = run("beats", {"src": wrap}, {})
    dst = STAGE / "music_beats.json"
    dst.write_text(Path(r.files["beats"]).read_text(encoding="utf-8"), encoding="utf-8")
    return dst


# ------------------------------------------------------------------------------------------------ items
def squircle_shape(bt: Path) -> None:
    w, h = SIZES["9:16"]
    base = {"kind": "squircle", "at": "beat:3", "dur": 0.55, "duration": 3.6, "width": w, "height": h, "fps": FPS, "a_start": 0.3, "b_start": 0.6,
            "squircle": {"direction": "out", "width": 0.6, "height": 0.46, "offset": [0.0, -0.04], "roundness": 0.2}}
    var = {"A": ("plain rounded rectangle (smoothness 0)", {"smoothness": 0.0}),
           "B": ("squircle (smoothness 0.6, the default)", {"smoothness": 0.6}),
           "C": ("full squircle (smoothness 1) with a 0.4% cream stroke", {"smoothness": 1.0, "stroke": {"width": 0.004, "color": [255, 248, 238]}})}
    vs, ms = {}, {}
    d = out_dir("p8_squircle_shape")
    for k, (lab, sq) in var.items():
        p = json.loads(json.dumps(base))
        p["squircle"].update(sq)
        r = run("transition", {"a": PUMP, "b": PACK, "beats": bt}, p)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p8_squircle_shape_{k}_9x16.mp4")}
        ms[k] = r.metrics
    t0 = ms["A"]["at"]
    item("p8_squircle_shape", "Squircle matte: corner shape", "9:16",
         "Full frame shrinks into a card over the packshot on beat 3 (standard register, easy-ease in-out), holds, then leaves upward. "
         "Pick the corner: plain rounded rectangle, squircle, or full squircle with a stroke.",
         vs, [t0 - 0.1, t0 + 0.15, t0 + 0.3, t0 + 0.55, t0 + 0.75, t0 + 0.95], ms)


def squircle_register(bt: Path) -> None:
    w, h = SIZES["4:5"]
    base = {"kind": "squircle", "at": "beat:2", "dur": 0.5, "duration": 3.2, "width": w, "height": h, "fps": FPS, "a_start": 1.0, "b_start": 0.4,
            "squircle": {"direction": "in", "width": 0.58, "height": 0.5, "roundness": 0.2, "smoothness": 0.6, "exit": {"to": [0.0, 1.2], "dur": 0.4, "ease": "power3.in"}}}
    vs, ms = {}, {}
    d = out_dir("p8_squircle_register")
    for k, reg in (("A", "calm"), ("B", "standard"), ("C", "bouncy")):
        r = run("transition", {"a": ROSH, "b": HANDS, "beats": bt}, {**base, "register": reg})
        vs[k] = {"label": f"{reg} register", "file": mux(r.files["video"], d / f"p8_squircle_register_{k}_4x5.mp4")}
        ms[k] = r.metrics
    t0 = ms["A"]["at"]
    item("p8_squircle_register", "Squircle matte in, per register", "4:5",
         "The next shot rises in as a card from below and grows to full frame (direction in). Same move in the three motion registers: "
         "calm (out quint, in-out ease), standard (out expo, easy ease), bouncy (back out, power2 in-out).",
         vs, [t0 + 0.1, t0 + 0.3, t0 + 0.5, t0 + 0.7, t0 + 0.9, t0 + 1.2], ms)


def squircle_blur(bt: Path) -> None:
    w, h = SIZES["9:16"]
    base = {"kind": "squircle", "at": 0.8, "dur": 0.45, "duration": 2.6, "width": w, "height": h, "fps": FPS, "a_start": 0.3, "b_start": 0.6,
            "squircle": {"direction": "out", "width": 0.55, "height": 0.42, "roundness": 0.22, "smoothness": 0.6, "hold": 0.08}}
    vs, ms = {}, {}
    d = out_dir("p8_squircle_blur")
    for k, sh, lab in (("A", 0, "no motion blur"), ("B", 180, "180 degree shutter (film), 8 samples"), ("C", 270, "270 degree shutter, 12 samples")):
        r = run("transition", {"a": PUMP, "b": FINAL}, {**base, "shutter": sh, "samples": 12 if sh > 180 else 8})
        vs[k] = {"label": lab, "file": copy(r.files["video"], d / f"p8_squircle_blur_{k}_9x16.mp4")}
        ms[k] = r.metrics
    item("p8_squircle_blur", "Motion blur pass on the card", "9:16",
         "The motion blur pass on a footage operation: the card is drawn at sub-frame times over the shutter and averaged (exact, from the move's own curve). "
         "Watch the exit, the fastest part.", vs, [0.9, 1.05, 1.25, 1.38, 1.45, 1.52], ms)


def gl(bt: Path) -> None:
    w, h = SIZES["9:16"]
    vs, ms = {}, {}
    d = out_dir("p8_gl_transitions")
    for k, name, lab, dur in (("A", "WhipPan", "WhipPan (gre, MIT): whip pan with streak blur", 0.36), ("B", "CrossZoom", "CrossZoom (rectalogic, MIT): zoom-through smear", 0.5),
                              ("C", "Swirl", "Swirl (Sergey Kosarevsky, MIT): twirl", 0.6)):
        r = run("transition", {"a": ROSH, "b": PUMP, "beats": bt}, {"kind": "gl", "name": name, "at": "beat:3", "dur": dur, "duration": 3.0, "width": w,
                                                                     "height": h, "fps": FPS, "a_start": 3.0, "b_start": 0.5, "ease": "default_in_out"})
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p8_gl_transitions_{k}_9x16.mp4")}
        ms[k] = r.metrics
    t0 = ms["A"]["at"]
    item("p8_gl_transitions", "GL Transitions host: the first three ports", "9:16",
         "Original MIT GLSL from gl-transitions run on the M5 GPU (moderngl) at 1440 x 2560, progress on the register's in-out ease, landing on beat 3.",
         vs, [t0 - 0.05, t0 + 0.1, t0 + 0.2, t0 + 0.3, t0 + 0.45, t0 + 0.65], ms)


def caption(aspect: str, text: str, dur: float, reg: str = "calm") -> Path:
    w, h = SIZES[aspect]
    sp = {"fps": FPS, "width": w, "height": h, "duration": dur, "register": reg, "motion_blur": {"shutter": 180, "samples": 16},
          "layers": [{"id": "cap", "kind": "text", "text": text, "box": [0.06, 0.1 if aspect == "9:16" else 0.08, 0.88, 0.07],
                      "style": {**SERIF, "size": 0.034 if aspect == "9:16" else 0.046}, "tracks": {"opacity": [{"t": 0, "v": 1}]}}]}
    return Path(run("motion", {}, {"spec": sp}).files["motion"])


def stutter(aspect: str, bt: Path) -> None:
    w, h = SIZES[aspect]
    tag = TAG[aspect]
    clips = {"v1": PUMP, "v2": PACK, "v3": HANDS}  # one product, Solaaya, from three set-ups (the burst must read as one subject)
    shots = [{"clip": "v1", "in": 0.4}, {"clip": "v2", "in": 0.8}, {"clip": "v3", "in": 2.4}, {"clip": "v1", "in": 2.6}, {"clip": "v2", "in": 2.2},
             {"clip": "v3", "in": 0.6}]
    tail = {"clip": "v2", "in": 3.4, "dur": 1.6}
    cap = caption(aspect, "Six angles. One ritual.", 3.0)
    base = {"width": w, "height": h, "fps": FPS, "tail": tail}
    vs, ms = {}, {}
    d = out_dir(f"p8_stutter_{tag}")
    runs = {"A": ("stutter hook: six shots, 5-5-6-6-7-7 frames (Ritual timing)", {"mode": "stutter", "shots": shots, "frames": [5, 5, 6, 6, 7, 7]}),
            "B": ("faster stutter: 4-4-4-5-5-6 frames", {"mode": "stutter", "shots": shots, "frames": [4, 4, 4, 5, 5, 6]}),
            "C": ("strobe: two shots alternating every 2 frames, 6 times", {"mode": "strobe", "strobe": {"a": {"clip": "v2", "in": 0.8}, "b": {"clip": "v1", "in": 0.4}, "every": 2, "cycles": 6}})}
    for k, (lab, p) in runs.items():
        r = run("cutplan", {**clips, "overlay": cap, "music": MUSIC}, {**base, **p})
        vs[k] = {"label": lab, "file": copy(r.files["preview"], d / f"p8_stutter_{tag}_{k}.mp4")}
        ms[k] = r.metrics
    item(f"p8_stutter_{tag}", f"Stutter hook ({aspect})", aspect,
         "The hook device Ravindra flagged: a burst of very short shots of one product under one caption that never moves (motion cap, Newsreader), "
         "then the hero holds. The flash guard measures luma jumps (WCAG 3 per second) and gain-matches when needed.",
         vs, [0.08, 0.25, 0.45, 0.65, 0.95, 1.6], ms)


def rhythm(bt: Path) -> None:
    w, h = SIZES["9:16"]
    clips = {"v1": PUMP, "v2": PACK, "v3": HANDS, "v4": ROSH, "v5": FINAL}
    # a plain assembly: cuts every 1.25 s or so, wherever they happened to fall
    ev = [{"clip": "v1", "in": 0.2, "out": 1.43}, {"clip": "v3", "in": 0.5, "out": 1.91}, {"clip": "v4", "in": 2.0, "out": 3.05},
          {"clip": "v2", "in": 0.3, "out": 1.77}, {"clip": "v5", "in": 0.4, "out": 1.52}, {"clip": "v2", "in": 2.0, "out": 4.2}]
    edl = STAGE / "rhythm_edl.json"
    edl.write_text(json.dumps({"fps": FPS, "events": [dict(e, label=f"shot{i + 1}") for i, e in enumerate(ev)]}, indent=1), encoding="utf-8")
    vs, ms = {}, {}
    d = out_dir("p8_rhythm")
    for k, lab, p in (("A", "tight: beats and half-beats within 80 ms", {"style": "tight"}),
                      ("B", "loose: beats within 300 ms, pulled 60% of the way", {"style": "loose"}),
                      ("C", "tight with a real hold (no cut from 4.2 s for 1.6 s, the packshot)", {"style": "tight", "holds": [{"at": 4.2, "seconds": 1.6}]})):
        r = run("cutplan", {"edl": edl, "beats": bt, "music": MUSIC, **clips}, {"mode": "rhythm", "width": w, "height": h, "fps": FPS, **p})
        vs[k] = {"label": lab + " (left: before, right: after)", "file": copy(r.files["preview"], d / f"p8_rhythm_{k}_9x16_before_after.mp4")}
        copy_file(r.files["timeline"], d / f"p8_rhythm_{k}_timeline.png")
        copy_file(r.files["plan"], d / f"p8_rhythm_{k}_plan.json")
        ms[k] = r.metrics
    item("p8_rhythm", "Cut planner: hard-cut rhythm on the beat", "9:16",
         "One assembly of six Solaaya shots with cuts where they happened to fall; the planner snaps them to the music's beats (Beat This!). "
         "Each video is before (left) and after (right) side by side over the music; the timeline PNG shows beats, holds and both cut sets.",
         vs, [1.0, 1.5, 2.6, 3.6, 4.6, 5.4], ms)
    for k in vs:
        ITEMS[-1]["variants"][k]["timeline"] = f"items/p8_rhythm/p8_rhythm_{k}_timeline.png"


def copy_file(src, dst: Path) -> Path:
    dst.write_bytes(Path(src).read_bytes())
    return dst


def word_boxes(words: list[str], px: float, w: int, italic_last: bool = False) -> list[tuple[float, float]]:
    """Each word's left edge and width (shares of the frame width) for one centred line, measured on the Newsreader
    files HyperFrames embeds, so the words never overlap."""
    from PIL import ImageFont

    from luigi.edit.motion.hyperframes import FONT_FILES, FONTS_DIR

    reg = ImageFont.truetype(str(FONTS_DIR / FONT_FILES["Newsreader"]), round(px))
    ita = ImageFont.truetype(str(FONTS_DIR / FONT_FILES["Newsreader Italic"]), round(px))
    widths = [(ita if italic_last and i == len(words) - 1 else reg).getlength(wd) * 1.04 for i, wd in enumerate(words)]
    space = reg.getlength(" ") * 1.1
    total = sum(widths) + space * (len(words) - 1)
    x = (w - total) / 2
    out = []
    for wd in widths:
        out.append((x / w, wd / w))
        x += wd + space
    return out


def registers(aspect: str, bt: Path) -> None:
    w, h = SIZES[aspect]
    tag = TAG[aspect]
    vs, ms = {}, {}
    d = out_dir(f"p8_register_{tag}")
    words = ["Slow", "mornings,", "real", "results."]
    size = 0.04 if aspect == "9:16" else 0.052
    boxes = word_boxes(words, size * h, w, italic_last=True)
    y = 0.13 if aspect == "9:16" else 0.1
    for k, reg in (("A", "calm"), ("B", "standard"), ("C", "bouncy")):
        kids = []
        for i, word in enumerate(words):
            kids.append({"id": f"w{i}", "kind": "text", "text": word, "box": [boxes[i][0], y, boxes[i][1], size * 1.5],
                         "style": {**SERIF, "font": "Newsreader Italic" if i == 3 else "Newsreader", "size": size},
                         "tracks": {"opacity": [{"t": "beat:2", "v": 0}, {"t": "beat:2+0.3", "v": 1, "ease": "out_cubic"}],
                                    "y": [{"t": "beat:2", "v": 0.035}, {"t": "beat:2+0.5", "v": 0, "ease": "default"}]},
                         "anticipate": {"track": "y"}, "overshoot": {"track": "y"}})
        py = y + size * 1.9
        grow = {"scale_x": [{"t": "beat:4", "v": 0.0}, {"t": "beat:4+0.45", "v": 1.0, "ease": "default", "hit": "pill"}],
                "opacity": [{"t": "beat:4", "v": 0}, {"t": "beat:4+0.1", "v": 1}]}
        pill = {"id": "pill", "kind": "rect", "box": [0.32, py, 0.36, size * 1.25], "style": {"fill": "#fff8ee", "radius": 0.5},
                "tracks": grow, "overshoot": {"track": "scale_x"}}
        label = {"id": "pill_text", "kind": "text", "text": "Shop Solaaya", "box": [0.32, py, 0.36, size * 1.25],
                 "style": {"font": "Open Sans", "weight": 600, "size": size * 0.5, "color": "#2a2420", "tracking": 0.02},
                 "tracks": {"opacity": [{"t": "beat:4+0.2", "v": 0}, {"t": "beat:4+0.45", "v": 1, "ease": "out_cubic"}]}}
        pill = [pill, label]
        spec = {"fps": FPS, "width": w, "height": h, "duration": 3.2, "register": reg, "motion_blur": {"shutter": 180, "samples": 16},
                "layers": [{"group": "words", "layers": kids}, *pill]}
        m = run("motion", {"beats": bt}, {"spec": spec})
        comp = run("composite", {"plate": PACK, "l1": m.files["motion"]}, {"start": 1.0, "end": 4.2, "fps": FPS, "width": w, "height": h,
                                                                           "layers": [{"src": "l1", "grain": True}]})
        vs[k] = {"label": f"{reg} register: eases, anticipation {m.metrics.get('register')}", "file": mux(comp.files["composite"], d / f"p8_register_{tag}_{k}.mp4")}
        vs[k]["label"] = {"calm": "calm: out quint, no anticipation or overshoot, 0.1 s stagger",
                          "standard": "standard: out expo, 2% wind-up, 2.5% overshoot, 0.06 s stagger",
                          "bouncy": "bouncy: back out, 5% wind-up, 12% overshoot, 0.05 s stagger"}[reg]
        ms[k] = {**m.metrics, "composite": comp.metrics.get("frames")}
        copy_file(m.files["project"], d / f"p8_register_{tag}_{k}_hyperframes_index.html")
    item(f"p8_register_{tag}", f"Motion registers on a HyperFrames layer ({aspect})", aspect,
         "A serif line (word stagger, rise) on beat 2 and a cream pill on beat 4, authored once in the motion spec, rendered by HyperFrames to ProRes 4444 "
         "with alpha and laid over the packshot by composite (layer l1, grain matched). Only the register changes.",
         vs, [0.55, 0.75, 0.95, 1.3, 1.8, 2.4], ms)


def run_all() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bt = beats()
    steps = [("squircle_shape", lambda: squircle_shape(bt)), ("squircle_register", lambda: squircle_register(bt)),
             ("squircle_blur", lambda: squircle_blur(bt)), ("gl", lambda: gl(bt)), ("stutter_916", lambda: stutter("9:16", bt)),
             ("stutter_45", lambda: stutter("4:5", bt)), ("rhythm", lambda: rhythm(bt)), ("register_916", lambda: registers("9:16", bt)),
             ("register_45", lambda: registers("4:5", bt))]
    only = set(sys.argv[2:])
    log = []
    for name, fn in steps:
        if only and name not in only:
            continue
        t = time.time()
        try:
            fn()
            log.append({"step": name, "ok": True, "seconds": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            log.append({"step": name, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
        print(log[-1]["step"], log[-1]["ok"], log[-1].get("seconds", log[-1].get("error")), flush=True)
    prev = json.loads((STAGE / "items.json").read_text()) if (STAGE / "items.json").is_file() and only else []
    keep = [i for i in prev if i["id"] not in {x["id"] for x in ITEMS}]
    (STAGE / "items.json").write_text(json.dumps(keep + ITEMS, indent=1), encoding="utf-8")
    (STAGE / "run_log.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "steps": log}, indent=1), encoding="utf-8")


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    order = ["p8_squircle_shape", "p8_squircle_register", "p8_squircle_blur", "p8_gl_transitions", "p8_stutter_9x16", "p8_stutter_4x5", "p8_rhythm",
             "p8_register_9x16", "p8_register_4x5"]
    items.sort(key=lambda i: order.index(i["id"]) if i["id"] in order else 99)
    (STAGE / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    lines = ["# Luigi editing engine P8.1 (motion foundation): gate pack, round 1", "",
             "25 Nov 2026. Branch claude/p8-1-motion-foundation-63767a. Review page: see the PR. Every item has variants A, B, C; pick one and comment.", "",
             "Renders are 1440 px wide: 9:16 at 1440 x 2560, 4:5 at 1440 x 1800, 30 fps, H.264 (music where the cut is on the beat).",
             "Footage: Solaaya own shoot (SM Studio), the Solaaya Rosh Hashanah film (own production), without_text_on_the_final_frame (agreement on file).",
             "Sources are 1080 wide; the footage is scaled up with Lanczos, every matte edge, transition and graphic is drawn at 1440.",
             "Music: Pixabay acoustic guitar (Pixabay Content License), beats by Beat This! (MIT). No paid calls.", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            lines.append(f"- {k}: {v['label']}: `{v['file']}`")
        lines.append("")
    lines += ["## Engine", "", "- New capabilities: motion 1.0 (HyperFrames to ProRes 4444), transition 1.0 (squircle, GL Transitions), cutplan 1.0 (rhythm, stutter, strobe); deliver 1.2 (motion track).",
              "- Shared motion spec and eases: luigi/edit/motion (spec, eases, runtime/luigi_motion.js, blur, vector, gl, cutplan, hyperframes).",
              "- Docs: docs/ENGINE_REFERENCE.md (regenerated), docs/AE_CRAFT_REFERENCE.md.", ""]
    (STAGE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for f in sorted(STAGE.rglob("*")):
        rel = f.relative_to(STAGE)
        if f.is_file() and f.name not in ("MANIFEST.tsv", "music_for_beats.mp4") and not f.name.startswith(".") and rel.parts[0] != "review":
            rows.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
    (STAGE / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(len(rows) - 1, "files in the manifest")


def contact() -> None:
    """One overview sheet of every item's sheet, for the README and the review page header."""
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    ims = [Image.open(STAGE / i["sheet"]) for i in items]
    w = max(i.width for i in ims)
    hh = sum(int(i.height * w / i.width) for i in ims)
    out = Image.new("RGB", (w, hh), (10, 10, 10))
    y = 0
    for i in ims:
        r = i.resize((w, int(i.height * w / i.width)))
        out.paste(r, (0, y))
        y += r.height
    out.save(STAGE / "contact_all.jpg", quality=85)
    print(np.asarray(out).shape)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"run": run_all, "report": report, "contact": contact}[what]()
