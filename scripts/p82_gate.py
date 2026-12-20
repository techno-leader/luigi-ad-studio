"""P8.2 gate (transitions): foreground wipe (found and added), mask and shape wipes, match cut, whip pan and
zoom-through, smear, flash and light leak, twirl, glitch and ink, speed-ramped cuts and split screens, on NOVA's own
Solaaya shoot, at 1440 px wide (9:16 1440 x 2560, 4:5 1440 x 1800), each item as A / B / C variants with a contact
sheet, staged on this machine's disk.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p8_cache .venv/bin/python scripts/p82_gate.py prep   # work copies, mattes, cut-outs
    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p8_cache .venv/bin/python scripts/p82_gate.py run [step ...]
    PYTHONPATH=. .venv/bin/python scripts/p82_gate.py report     # README, MANIFEST (path, size, sha256), items.json
    PYTHONPATH=. .venv/bin/python scripts/p82_gate.py contact    # one overview sheet

Stage: LUIGI_P82_STAGE (default ~/Claude code/luigi_p82_gate); work files: LUIGI_P82_WORK (default
~/Claude code/luigi_p82_work). No paid calls: mattes and cut-outs come from the local matte capability (SAM 2.1,
Grounding DINO, ViTMatte). Footage: SM Studio's Solaaya shoot (own): pump vertical, Full Shot 2, 3, 4, 6b and the
mirror shot. Music: the Pixabay acoustic guitar track of the generated Solaaya film (Pixabay Content License).
Sources are 1080 wide (the full shots are cut down from 4000 x 6000 once), so the 1440 renders scale the footage up
(Lanczos) while every matte edge, wipe and transition is drawn at 1440.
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
SHOOT = OD / "Download/OneDrive_2026-07-13/Solaaya SM Studio 200325/Footage"
STAGE = Path(os.environ.get("LUIGI_P82_STAGE") or Path.home() / "Claude code/luigi_p82_gate")
WORK = Path(os.environ.get("LUIGI_P82_WORK") or Path.home() / "Claude code/luigi_p82_work")
PUMP = GOLDEN / "pump_macro.mp4"  # hands, pump, rub (50 fps, 4.2 s)
PACK = GOLDEN / "full_shot_6b_5fe4e6.mp4"  # bottle and tube packshot
FS1 = WORK / "fs1.mp4"  # the tube lifted off, the bottle tumbles in and lands
APP = WORK / "app.mp4"  # application: hands rubbing, then three panels of strokes (arm, shoulder, leg)
FS2 = WORK / "fs2.mp4"  # bottle on the counter, sunflower, candles
FS3 = WORK / "fs3.mp4"  # shower shelf
FS4 = WORK / "fs4.mp4"  # shower shelf, wider
MIRROR = WORK / "mirror.mp4"  # the woman walks in behind the mirror frame
SIZES = {"9:16": (1440, 2560), "4:5": (1440, 1800)}
TAG = {"9:16": "9x16", "4:5": "4x5"}
FPS = 30
SOLAAYA = ["#f2b33d", "#e0703a", "#2f5d3a", "#1c1a17"]  # sunflower yellow, orange, leaf green, ink: from the pack
CREAM = "#fff8ee"
SERIF = {"font": "Newsreader", "color": "#2a2420", "weight": 400}
ITEMS: list[dict] = []
ROUND = int(os.environ.get("LUIGI_P82_ROUND") or 2)  # round 2 (26 Nov 2026): only the items Ravindra sent back; round 3: the sunflower's spin
FORCE = os.environ.get("LUIGI_P82_FORCE") == "1"  # cache keys do not include code: force after an engine change


# ------------------------------------------------------------------------------------------------ helpers
def out_dir(item: str) -> Path:
    d = STAGE / "items" / item
    d.mkdir(parents=True, exist_ok=True)
    return d


def mux(video: Path, dst: Path, music_start: float = 0.0) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(video), "-ss", f"{music_start:.3f}", "-i", media_arg(MUSIC), "-map", "0:v", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", media_arg(dst)])
    return dst


def copy(src: Path, dst: Path) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-c", "copy", "-an", media_arg(dst)])
    return dst


def copy_file(src, dst: Path) -> Path:
    dst.write_bytes(Path(src).read_bytes())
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


def item(id_: str, title: str, aspect: str, what: str, variants: dict[str, dict], times: list[float], metrics: dict, extra: dict | None = None) -> None:
    d = out_dir(id_)
    w, h = SIZES[aspect]
    variants = dict(sorted(variants.items()))
    vids = {k: v["file"] for k, v in variants.items()}
    sheet(vids, times, w, h, d / f"{id_}_sheet.jpg", f"{title} ({aspect}, {w} x {h})")
    ITEMS.append({"id": id_, "title": title, "aspect": aspect, "size": [w, h], "what": what, "sheet": f"items/{id_}/{id_}_sheet.jpg",
                  "variants": {k: {"label": v["label"], "file": str(Path(v["file"]).relative_to(STAGE))} for k, v in variants.items()},
                  "metrics": metrics, **(extra or {})})
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")


def slim(m: dict) -> dict:
    return {k: v for k, v in m.items() if not isinstance(v, list) or len(v) < 12}


def beats() -> Path:
    dst = STAGE / "music_beats.json"
    if dst.is_file():
        return dst
    wrap = WORK / "music_for_beats.mp4"
    if not wrap.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x568:r=30", "-i", media_arg(MUSIC), "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", media_arg(wrap)])
    r = run("beats", {"src": wrap}, {})
    dst.write_text(Path(r.files["beats"]).read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def matte(key: str) -> dict:
    return json.loads((WORK / f"matte_{key}.json").read_text(encoding="utf-8"))


def matte_point(key: str) -> tuple[list[float], float]:
    """A subject's centre and size (half the square root of its box area, over the frame height, as the match finder
    measures) from the first frame of its matte."""
    from luigi.edit.motion import wipes as WP

    png = sorted(Path(matte(key)["files"]["mattes"]).glob("*.png"))[0]
    a = np.asarray(Image.open(png).convert("L"), np.float32) / 255.0
    x0, y0, x1, y1 = WP.bbox(a)
    h, w = a.shape
    return [round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4)], round(float(np.sqrt((x1 - x0) * w * (y1 - y0) * h) / 2 / h), 4)


# ------------------------------------------------------------------------------------------------ prep
def prep() -> None:
    """Work copies at 1080 x 1920 (cover crop) of the 4000 x 6000 full shots and the mirror shot, the subject mattes
    (hands, woman) and the added-mode cut-outs (bottle, sunflower), all local."""
    WORK.mkdir(parents=True, exist_ok=True)
    for name, dst, t0, t1 in (("Full Shot 1.mp4", FS1, 0.0, 4.7), ("Solaaya application Split vertical.mov", APP, 0.0, 4.6), ("Full Shot 2.mp4", FS2, 0.0, 5.8), ("Full Shot 3.mp4", FS3, 0.0, 2.4), ("Full Shot 4.mp4", FS4, 0.0, 6.0),
                              ("Solaaya mirror shot vertical.mp4", MIRROR, 0.0, 8.8)):
        if not dst.is_file():
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t0}", "-t", f"{t1 - t0}", "-i", media_arg(SHOOT / name), "-vf",
                        "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,fps=30", "-an", "-c:v", "libx264",
                        "-crf", "14", "-pix_fmt", "yuv420p", media_arg(dst)])
    jobs = {"hands": (PUMP, {"objects": [{"prompt": "hands", "frame": 30}], "start": 2.0, "end": 3.8}),
            "woman": (MIRROR, {"objects": [{"prompt": "woman", "frame": 30}], "start": 0.2, "end": 2.2}),
            "woman_walk": (MIRROR, {"objects": [{"prompt": "woman", "frame": 60}], "start": 0.2, "end": 3.6}),
            "bottle": (PACK, {"objects": [{"prompt": "amber bottle"}], "start": 0.5, "end": 0.6}),
            "sunflower": (FS2, {"objects": [{"prompt": "sunflower"}], "start": 0.5, "end": 0.6}),
            "bottle_fs2": (FS2, {"objects": [{"prompt": "amber bottle"}], "start": 0.6, "end": 0.7})}
    for k, (src, p) in jobs.items():
        if (WORK / f"matte_{k}.json").is_file():
            continue
        r = run("matte", {"src": src}, {**p, "fps": 30, "width": 1080, "height": 1920})
        (WORK / f"matte_{k}.json").write_text(json.dumps({"files": {a: str(b) for a, b in r.files.items()},
                                                          "metrics": {m: v for m, v in r.metrics.items() if not isinstance(v, (list, dict))}, "qc": r.qc}, indent=1))
    (WORK / "assets").mkdir(exist_ok=True)
    for k in ("bottle", "sunflower"):
        cut = Path(matte(k)["files"]["cutout"])
        src = sorted(Path(matte(k)["files"]["frames"]).glob("*.jpg"))[0]
        asset_png(cut, src, WORK / "assets" / f"{k}.png")
    print("prep done")


def asset_png(cutout: Path, frame: Path, out: Path) -> Path:
    """A cut-out from matte's cutout.mov, with holes inside the subject filled from the source frame (a dark centre the
    matte keyed out), trimmed to its alpha."""
    from luigi.edit.motion import wipes as WP
    from luigi.edit.videoio import Layer

    lay = Layer(cutout, 1080, 1920, 30, 0.0)
    f = np.array(lay.frame(0))
    lay.close()
    src = np.asarray(Image.open(frame).convert("RGB").resize((1080, 1920)))
    from luigi.edit import imgops as IO

    solid = IO.dilate(f[..., 3] > 24, 9)  # closed over thin gaps, so a hole with a soft rim still counts as a hole
    outside = Image.fromarray((solid * 255).astype(np.uint8)).copy()  # a copy: floodfill on a view of the array is lost
    ImageDraw.floodfill(outside, (0, 0), 128)
    o = np.array(outside)
    holes = ~IO.dilate(o == 128, 10)  # everything the outside cannot reach once grown back by the dilation
    a = f[..., 3].astype(np.float32)
    fill = holes & (a < 250)
    wgt = (a[fill] / 255.0)[:, None]
    f[fill, :3] = (f[fill, :3] * wgt + src[fill] * (1 - wgt)).astype(np.uint8)
    f[fill, 3] = 255
    Image.fromarray(WP.trim(f)).save(out)
    return out


# ------------------------------------------------------------------------------------------------ items
def T(a, b, params, extra_inputs=None, bt: Path | None = None):
    inp = {"a": a, "b": b, **(extra_inputs or {})}
    if bt:
        inp["beats"] = bt
    return run("transition", inp, params, force=FORCE)


def fg_found_hands(bt: Path) -> None:
    """Round 2: subject over (Ravindra's pick); the trail reveal opens the packshot behind the hands and spreads out
    from their path, no straight line and no forced layer."""
    w, h = SIZES["9:16"]
    m = matte("hands")["files"]["cutout"]
    base = {"kind": "foreground", "at": 0.8, "dur": 0.7, "duration": 2.6, "a_start": 1.6, "b_start": 0.3, "width": w, "height": h, "fps": FPS}
    var = {"A": ("over, trail reveal (default spread 0.22 of the short side), 0.7 s with the hands' rise", {}, {}),
           "B": ("over, wider and softer spread (0.32), 0.9 s", {"spread": 0.32}, {"dur": 0.9}),
           "C": ("over, the trail leads and the spread comes late (spread ease 2.2), 0.7 s", {"spread_ease": 2.2}, {})}
    vs, ms = {}, {}
    d = out_dir("p82_fg_found_9x16")
    for k, (lab, fg, extra) in var.items():
        r = T(PUMP, PACK, {**base, **extra, "foreground": {"mode": "found", "matte_start": 2.0, "subject": "over", **fg}}, {"matte": m})
        vs[k] = {"label": lab, "file": copy(r.files["video"], d / f"p82_fg_found_9x16_{k}.mp4")}
        ms[k] = slim(r.metrics)
    item("p82_fg_found_9x16", "Foreground wipe, found: the hands carry the cut (round 2)", "9:16",
         "Round 2, subject over. The reveal is now a trail: the packshot opens where the hands have been and behind them, and the last of the pump "
         "shot is eaten outward from the hands' path on a wide soft edge, gone exactly as the move ends. The straight sweep line and the forced "
         "finishing line are gone. Pick the softness and timing.",
         vs, [0.75, 0.95, 1.1, 1.25, 1.4, 1.7], ms)


def fg_found_woman(bt: Path) -> None:
    """Round 2: the counter shot unrolls behind the woman as she walks in from the right, following her across."""
    w, h = SIZES["4:5"]
    m = matte("woman_walk")["files"]["cutout"]
    base = {"kind": "foreground", "at": 0.3, "dur": 1.6, "duration": 3.0, "a_start": 0.3, "b_start": 0.5, "width": w, "height": h, "fps": FPS}
    var = {"A": ("over with carry, 1.6 s: the reveal follows her whole walk, she walks on into the counter shot", {"carry": True}, {}),
           "B": ("over with carry, 1.1 s from mid-walk: quicker, the spread finishes as she reaches the centre", {"carry": True}, {"at": 0.7, "dur": 1.1}),
           "C": ("over, no carry, 1.6 s: she leaves with the old shot, fading over the last quarter of the move", {"carry": False}, {})}
    vs, ms = {}, {}
    d = out_dir("p82_fg_found_4x5")
    for k, (lab, fg, extra) in var.items():
        r = T(MIRROR, FS2, {**base, **extra, "foreground": {"mode": "found", "matte_start": 0.2, "direction": "left", "subject": "over", "behind": False, **fg}}, {"matte": m})
        vs[k] = {"label": lab, "file": copy(r.files["video"], d / f"p82_fg_found_4x5_{k}.mp4")}
        ms[k] = slim(r.metrics)
    item("p82_fg_found_4x5", "Foreground wipe, found: the reveal follows her walk (round 2)", "4:5",
         "Round 2. A longer matte (0.2 to 3.6 s of the mirror shot) covers her whole walk in from the right. Everywhere she has walked turns into the "
         "counter shot as she goes, so the new scene unrolls in her wake (behind off: she steps out from behind the mirror's pillar, which stays "
         "until the soft edge reaches it); what is left of the old shot is eaten from her trail outward by the end of the move.",
         vs, [0.3, 0.7, 1.0, 1.3, 1.6, 2.2], ms)


def fg_added(bt: Path, aspect: str) -> None:
    w, h = SIZES[aspect]
    tag = TAG[aspect]
    A = WORK / "assets"
    base = {"kind": "foreground", "at": "beat:3", "duration": 3.4, "a_start": 0.0, "b_start": 0.4, "width": w, "height": h, "fps": FPS}
    sun = {"subject": "over", "fly": {"direction": "left", "height": 1.0, "rotate": [-25, 20]}}
    var = {"A": ("sunflower across, 0.9 s (round 1 was 0.5 s)", A / "sunflower.png", sun, 0.9),
           "B": ("sunflower across, 1.2 s", A / "sunflower.png", sun, 1.2),
           "C": ("sunflower across, 1.5 s", A / "sunflower.png", sun, 1.5)}
    if ROUND >= 3:  # Ravindra's round 2 note: the flower should turn as it flies. 0.9 s (his pick), rolling anticlockwise as it goes left
        def spun(deg):
            return {"subject": "over", "fly": {"direction": "left", "height": 1.0, "rotate": [0, 0], "spin": -deg}}
        var = {"A": ("0.9 s, a gentle roll: 150 degrees a second (about a third of a turn across the frame)", A / "sunflower.png", spun(150), 0.9),
               "B": ("0.9 s, a full roll: 400 degrees a second (one turn across the frame)", A / "sunflower.png", spun(400), 0.9),
               "C": ("0.9 s, a fast spin: 800 degrees a second (two turns across the frame)", A / "sunflower.png", spun(800), 0.9)}
    vs, ms = {}, {}
    d = out_dir(f"p82_fg_added_{tag}")
    for k, (lab, asset, fg, dur) in var.items():
        r = T(FS3, PACK, {**base, "dur": dur, "foreground": {"mode": "added", **fg}}, {"asset": asset}, bt)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_fg_added_{tag}_{k}.mp4")}
        ms[k] = slim(r.metrics)
    t0 = ms["A"]["at"]
    if ROUND >= 3:
        item(f"p82_fg_added_{tag}", f"Foreground wipe, added: the sunflower turning as it flies (round 3, {aspect})", aspect,
             "Round 3: your round 2 pick (A, 0.9 s) with the flower now turning as it flies (the new fly.spin, degrees per second, at a constant "
             "rate so it reads as a roll). Pick how much spin.", vs, [t0 + 0.05, t0 + 0.2, t0 + 0.35, t0 + 0.5, t0 + 0.65, t0 + 1.0], ms)
        return
    item(f"p82_fg_added_{tag}", f"Foreground wipe, added: the sunflower, slower (round 2, {aspect})", aspect,
         "Round 2: Ravindra picked the sunflower (A) but it flew too fast at 0.5 s. The same flight at three slower speeds, starting on beat 3, so "
         "the flower reads. Drawn at sub-frame times over a 180 degree shutter; the packshot is revealed behind it.",
         vs, [t0 + 0.1, t0 + 0.35, t0 + 0.6, t0 + 0.85, t0 + 1.1, t0 + 1.6], ms)


def mask_wipes(bt: Path) -> None:
    w, h = SIZES["4:5"]
    base = {"at": "beat:3", "dur": 0.5, "duration": 2.8, "a_start": 0.3, "b_start": 0.6, "width": w, "height": h, "fps": FPS}
    var = {"A": ("brand stripes: four Solaaya colour bands, wavy, 4 frames apart, upward", {"kind": "stripes", "dur": 0.55,
                 "stripes": {"colors": SOLAAYA, "direction": "up", "band": 0.14, "stagger": 0.13, "wave": 0.018, "waves": 1.2}}),
           "B": ("shape: a squircle opens from the bottle, no border (the new default)", {"kind": "shape", "shape": {"center": [0.42, 0.5]}}),
           "C": ("luma, ink: the packshot spreads in along fractal noise bent by its own light", {"kind": "luma", "dur": 0.6,
                 "luma": {"source": "ink", "softness": 0.22, "scale": 260}})}
    vs, ms = {}, {}
    d = out_dir("p82_mask_wipes_4x5")
    if ROUND >= 2:
        var = {"B": var["B"]}
    for k, (lab, p) in var.items():
        r = T(FS2, PACK, {**base, **p}, None, bt)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_mask_wipes_4x5_{k}.mp4")}
        ms[k] = slim(r.metrics)
    t0 = ms["B"]["at"]
    item("p82_mask_wipes_4x5", "Mask wipe B without the border (round 2)", "4:5",
         "Round 2: shape wipe B, now the mask family's default, re-rendered with the shape block's defaults (squircle, roundness 0.6, aspect 0.8, "
         "no stroke) from the bottle, landing on beat 3. Confirm it as the default.",
         vs, [t0 + 0.06, t0 + 0.15, t0 + 0.25, t0 + 0.35, t0 + 0.45, t0 + 0.7], ms)


def match_cut(bt: Path) -> None:
    w, h = SIZES["9:16"]
    shots = [{"clip": "v1", "in": 0.2, "out": 2.2, "label": "packshot"}, {"clip": "v2", "in": 0.3, "out": 2.3, "label": "counter"},
             {"clip": "v3", "in": 0.0, "out": 2.0, "label": "shelf"}, {"clip": "v4", "in": 2.4, "out": 3.6, "label": "hands"},
             {"clip": "v5", "in": 0.6, "out": 2.0, "label": "mirror"}]
    mf = run("cutplan", {"v1": PACK, "v2": FS2, "v3": FS4, "v4": PUMP, "v5": MIRROR},
             {"mode": "match", "shots": shots, "width": w, "height": h, "top": 12, "min_score": 0.1})
    d = out_dir("p82_match_9x16")
    copy_file(mf.files["matches"], d / "p82_match_candidates.json")
    if "sheet" in mf.files:
        copy_file(mf.files["sheet"], d / "p82_match_finder_sheet.jpg")
    cands = json.loads(Path(mf.files["matches"]).read_text())["candidates"]
    clip = {"v1": PACK, "v2": FS2, "v3": FS4, "v4": PUMP, "v5": MIRROR}
    vs, ms = {}, {}
    # B: the bottle in both shots from its matte (the subject's own box), so the aligner gets exact points
    pa, sa = matte_point("bottle")
    pb, sb = matte_point("bottle_fs2")
    p = {"kind": "match", "at": 0.7, "dur": 0.6, "cut": 0.5, "duration": 2.2, "a_start": 0.0, "b_start": 0.6, "width": w, "height": h, "fps": FPS,
         "match": {"style": "graphic", "a_point": pa, "a_size": sa, "b_point": pb, "b_size": sb, "push": 1.06}}
    r = T(PACK, FS2, p)
    vs["B"] = {"label": "graphic match bottle to bottle, points from the bottle's matte in each shot (exact subject boxes)",
               "file": copy(r.files["video"], d / "p82_match_9x16_B.mp4")}
    ms["B"] = {**slim(r.metrics), "a_point": pa, "a_size": sa, "b_point": pb, "b_size": sb}
    used = set()
    for k, style in (("A", "graphic"), ("C", "scale")):
        c = next((c for c in cands if c["style"] == style and (c["a"], c["b"]) not in used and c.get("a_point")), None)
        if c is None:
            c = next((c for c in cands if (c["a"], c["b"]) not in used and c.get("a_point")), None)
        if c is None:
            continue
        used.add((c["a"], c["b"]))
        a_start = max(c["cut_a"] - 1.0, 0.0)
        p = {"kind": "match", "at": 0.7, "dur": 0.6, "cut": 0.5, "duration": 2.2, "a_start": a_start, "b_start": c["cut_b"], "width": w, "height": h,
             "fps": FPS, "match": {"style": c["style"], "a_point": c["a_point"], "a_size": c["a_size"], "b_point": c["b_point"], "b_size": c["b_size"],
                                   "push": 1.06 if c["style"] != "scale" else 1.12}}
        r = T(clip[c["clip_a"]], clip[c["clip_b"]], p)
        vs[k] = {"label": f"{c['style']} match {c['a']} to {c['b']} (finder score {c['score']:.2f}: {c['why']})",
                 "file": copy(r.files["video"], d / f"p82_match_9x16_{k}.mp4")}
        ms[k] = {**slim(r.metrics), "candidate": c}
    item("p82_match_9x16", "Match cut: the finder's best pairs, aligned", "9:16",
         "cutplan's match mode describes every shot's head and tail (subject blob, its motion and growth, camera motion) and scores each pair; the "
         "transition pushes a into its subject (ease in) and lands b with its subject where a's was, relaxing over 0.45 s. "
         "A and C are the finder's own picks from saliency alone; these shots were not shot for match cuts, so judge whether they read as matches. "
         "B gives the aligner exact points from the bottle's matte in both shots. "
         "The finder's sheet is p82_match_finder_sheet.jpg.",
         vs, [0.75, 0.9, 0.98, 1.02, 1.15, 1.5], ms, {"extra_files": ["items/p82_match_9x16/p82_match_finder_sheet.jpg"]})


def whip_zoom(bt: Path) -> None:
    w, h = SIZES["9:16"]
    base = {"at": "beat:3", "duration": 2.6, "a_start": 0.4, "b_start": 0.5, "width": w, "height": h, "fps": FPS}
    var = {"A": ("whip pan (footage op): 7 frames, tent streak at the plates' own speed", {"kind": "whip", "dur": "7f", "whip": {"direction": "left"}}),
           "B": ("zoom-through into the bottle: a pushes to 3.5x on an accelerating ease, b lands from 1.6x", {"kind": "zoom", "dur": 0.5,
                 "zoom": {"target": [0.3, 0.47], "peak": 3.5, "b_from": 1.6}}),
           "C": ("whip with a speed ramp: a accelerates to 3x over 8 frames into the whip, b settles from 3x", {"kind": "whip", "dur": "7f",
                 "whip": {"direction": "left"}, "ramp": {"peak": 3.0, "in": "8f", "out": "8f"}})}
    vs, ms = {}, {}
    d = out_dir("p82_whip_zoom_9x16")
    for k, (lab, p) in var.items():
        r = T(PACK, FS2, {**base, **p}, None, bt)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_whip_zoom_9x16_{k}.mp4")}
        ms[k] = slim(r.metrics)
    t0 = ms["A"]["at"]
    item("p82_whip_zoom_9x16", "Whip pan and zoom-through on the footage", "9:16",
         "Footage operations beyond the GL ports: the whip offsets both plates on an in-out curve with a tent streak whose length is the plate's speed "
         "over a 180 degree shutter; the zoom-through renders sub-frame scales (radial blur) and cuts at its peak. Landing on beat 3.",
         vs, [t0 - 0.05, t0 + 0.05, t0 + 0.1, t0 + 0.17, t0 + 0.3, t0 + 0.6], ms)


def smear_flash(bt: Path) -> None:
    w, h = SIZES["4:5"]
    base = {"at": "beat:3-0.2", "dur": 0.4, "duration": 2.6, "a_start": 0.6, "b_start": 0.4, "width": w, "height": h, "fps": FPS}
    var = {"A": ("warm light leak drifting across, peaking on the cut (screen, 0.7)", {"kind": "light", "light": {"kind": "leak", "amount": 0.7}}),
           "B": ("soft flash: cream veil at 0.75, 4 frames up, 6 down (never full white)", {"kind": "light", "light": {"kind": "flash", "color": "#fff3e2", "amount": 0.75}}),
           "C": ("displacement smear: rows stretch left, cut at the peak, the packshot settles back", {"kind": "smear", "dur": 0.5, "smear": {"direction": "left", "amount": 0.4}})}
    vs, ms = {}, {}
    d = out_dir("p82_smear_flash_4x5")
    for k, (lab, p) in var.items():
        r = T(FS4, PACK, {**base, **p}, None, bt)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_smear_flash_4x5_{k}.mp4")}
        ms[k] = slim(r.metrics)
    t0 = ms["A"]["cut"]
    item("p82_smear_flash_4x5", "Smear, flash and light leak", "4:5",
         "Light is added in screen mode so highlights roll off, with the strength eased up to the cut and decayed after (Martovskyi's 5 frame decay). "
         "The smear stretches rows by a row noise and averages the stretch, so it reads as motion, not a box blur. The cut lands on beat 3.",
         vs, [t0 - 0.15, t0 - 0.07, t0, t0 + 0.07, t0 + 0.15, t0 + 0.4], ms)


def twirl_glitch(bt: Path) -> None:
    w, h = SIZES["9:16"]
    base = {"kind": "gl", "at": "beat:3", "duration": 2.6, "a_start": 0.4, "b_start": 0.2, "width": w, "height": h, "fps": FPS}
    var = {"A": ("GlitchDisplace (Matt DesLauriers, MIT): blocks displaced, 6 frames", {"name": "GlitchDisplace", "dur": "6f", "ease": "linear"}),
           "B": ("InkBleed (gre, MIT): the packshot blooms in like ink, 0.6 s", {"name": "InkBleed", "dur": 0.6, "gl_params": {"drops": 3.0}}),
           "C": ("LightStreaks (gre, MIT), warm tint: highlights flare into streaks, 0.45 s", {"name": "LightStreaks", "dur": 0.45,
                 "gl_params": {"tint": [1.0, 0.78, 0.5], "intensity": 1.2}})}
    vs, ms = {}, {}
    d = out_dir("p82_twirl_glitch_9x16")
    for k, (lab, p) in var.items():
        r = T(PUMP, PACK, {**base, **p}, None, bt)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_twirl_glitch_9x16_{k}.mp4")}
        ms[k] = slim(r.metrics)
    t0 = ms["A"]["at"]
    item("p82_twirl_glitch_9x16", "Glitch, ink and light streaks (new MIT GL ports)", "9:16",
         "Four more MIT GL Transitions ported unchanged (GlitchDisplace, InkBleed, DirectionalWarp, LightStreaks; Swirl came in P8.1), run on the GPU at "
         "1440 x 2560 with progress on the spec's ease. Kept behind an energy dial: rare for premium skincare.",
         vs, [t0 + 0.03, t0 + 0.1, t0 + 0.2, t0 + 0.3, t0 + 0.42, t0 + 0.7], ms)


def ramp_cut(bt: Path) -> None:
    """Round 2: clips with real motion into and out of the cut."""
    w, h = SIZES["9:16"]
    base = {"at": 1.0, "dur": 0.3, "duration": 2.4, "width": w, "height": h, "fps": FPS}
    var = {"A": ("bottle up and down: the bottle lifts out of the counter shot (3x into the cut), the next shot opens on it tumbling in and landing",
                 FS2, FS1, {"kind": "cut", "a_start": 4.3, "b_start": 2.5, "ramp": {"peak": 3.0}}),
           "B": ("lift-off into application: the tube flies up (4x into a whip up), the strokes on arm, shoulder and leg settle to 1x",
                 FS1, APP, {"kind": "whip", "dur": "6f", "a_start": 0.1, "b_start": 1.2, "whip": {"direction": "up"}, "ramp": {"peak": 4.0}}),
           "C": ("rub into the walk: the hands rub faster into the cut (3x), she walks in fast and settles to 1x",
                 PUMP, MIRROR, {"kind": "cut", "a_start": 2.2, "b_start": 0.5, "ramp": {"peak": 3.0}})}
    vs, ms = {}, {}
    d = out_dir("p82_ramp_cut_9x16")
    for k, (lab, a, b, p) in var.items():
        r = T(a, b, {**base, **p})
        vs[k] = {"label": lab, "file": copy(r.files["video"], d / f"p82_ramp_cut_9x16_{k}.mp4")}
        cv = json.loads(Path(r.files["curve"]).read_text())["frames"]
        ms[k] = {**slim(r.metrics), "src_at_cut": next(({"a": f["src_a"], "b": f["src_b"]} for f in cv if f["t"] >= r.metrics["cut"] - 1e-6), None)}
    t0 = ms["A"]["cut"]
    item("p82_ramp_cut_9x16", "Speed-ramped cuts on real motion (round 2)", "9:16",
         "Round 2: the ramps are unchanged (P4 time's speed keys, real temporal blur above 1.5x); the clips now carry motion through the cut: the "
         "bottle lifting out and tumbling in (Full Shot 2 to Full Shot 1), the tube flying off into the application strokes, the hands rubbing "
         "into her walk.",
         vs, [t0 - 0.25, t0 - 0.1, t0 - 0.03, t0 + 0.03, t0 + 0.15, t0 + 0.4], ms)


def claim(aspect: str, text: str, box: list[float], size: float, dur: float, at: float = 0.0) -> Path:
    w, h = SIZES[aspect]
    sp = {"fps": FPS, "width": w, "height": h, "duration": dur, "register": "calm", "motion_blur": {"shutter": 180, "samples": 16},
          "layers": [{"id": "claim", "kind": "text", "text": text, "box": box, "style": {**SERIF, "size": size},
                      "tracks": {"opacity": [{"t": at, "v": 0}, {"t": at + 0.35, "v": 1, "ease": "out_cubic"}],
                                 "y": [{"t": at, "v": 0.012}, {"t": at + 0.5, "v": 0, "ease": "default"}]}}]}
    return Path(run("motion", {}, {"spec": sp}).files["motion"])


def splits(aspect: str, bt: Path) -> None:
    w, h = SIZES[aspect]
    tag = TAG[aspect]
    clips = {"v1": PUMP, "v2": PACK, "v3": FS2, "v4": MIRROR, "v5": FS4}
    common = {"width": w, "height": h, "fps": FPS, "duration": 4.0, "at": 0.4, "gutter": 0.008, "background": "#1c1a17"}
    if aspect == "9:16":
        cl = claim(aspect, "Black Lentil, the ritual way.", [0.08, 0.2, 0.84, 0.1], 0.04, 4.0, 0.6)
        var = {"A": ("before and after split: two stacked tiles, hard cut in (Laneige)", {"layout": "2v", "panels": [
                    {"items": [{"clip": "v1", "in": 0.4, "focus": [0.5, 0.55]}], "swap": None},
                    {"items": [{"clip": "v2", "in": 0.4, "focus": [0.45, 0.5]}], "swap": None}]}, {}),
               "B": ("claim panel holds, the live panel changes on every beat (Glow Recipe)", {"layout": "2v", "panels": [
                    {"kind": "color", "fill": "#f3e6d3"},
                    {"items": [{"clip": "v1", "in": 2.6}, {"clip": "v2", "in": 0.6}, {"clip": "v4", "in": 1.6, "focus": [0.62, 0.3]}, {"clip": "v3", "in": 0.8}],
                     "swap": "beat"}]}, {"overlay": cl}),
               "C": ("2 x 2 collage, panels slide in staggered and swap on each beat, 2 frames apart, rounded", {"layout": "2x2", "radius": 0.08,
                     "gutter": 0.012, "margin": 0.012, "entrance": "slide", "panels": [
                    {"items": [{"clip": "v1", "in": 0.4}, {"clip": "v3", "in": 1.0}], "swap": "beat"},
                    {"items": [{"clip": "v2", "in": 0.4}, {"clip": "v4", "in": 1.4, "focus": [0.62, 0.3]}], "swap": "beat"},
                    {"items": [{"clip": "v5", "in": 0.4}, {"clip": "v1", "in": 2.8}], "swap": "beat"},
                    {"items": [{"clip": "v3", "in": 2.0}, {"clip": "v2", "in": 1.6}], "swap": "beat"}]}, {})}
    else:
        cl = claim(aspect, "Black Lentil, the ritual way.", [0.54, 0.4, 0.42, 0.2], 0.042, 4.0, 0.6)
        var = {"A": ("side by side: two tiles, hard cut in", {"layout": "2h", "panels": [
                    {"items": [{"clip": "v1", "in": 0.4, "focus": [0.55, 0.55]}], "swap": None},
                    {"items": [{"clip": "v2", "in": 0.4, "focus": [0.3, 0.5]}], "swap": None}]}, {}),
               "B": ("claim panel right, live panel left changing on the beat, slide swaps", {"layout": "2h", "swap_style": "slide", "swap_dir": "up",
                     "panels": [{"items": [{"clip": "v1", "in": 2.6}, {"clip": "v2", "in": 0.6}, {"clip": "v4", "in": 1.6, "focus": [0.62, 0.3]},
                                           {"clip": "v3", "in": 0.8}], "swap": "beat"},
                                {"kind": "color", "fill": "#f3e6d3"}]}, {"overlay": cl}),
               "C": ("one wide over two, panels slide in and swap per beat, rounded", {"layout": "1+2", "radius": 0.08, "gutter": 0.012, "margin": 0.012,
                     "entrance": "slide", "panels": [
                    {"items": [{"clip": "v2", "in": 0.4}, {"clip": "v3", "in": 1.0}], "swap": "bar"},
                    {"items": [{"clip": "v1", "in": 0.4}, {"clip": "v5", "in": 1.0}], "swap": "beat"},
                    {"items": [{"clip": "v4", "in": 1.4, "focus": [0.62, 0.3]}, {"clip": "v1", "in": 2.8}], "swap": "beat"}]}, {})}
    vs, ms = {}, {}
    d = out_dir(f"p82_split_{tag}")
    for k, (lab, p, extra) in var.items():
        r = run("split", {**clips, "beats": bt, **extra}, {**common, **p}, force=FORCE)
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p82_split_{tag}_{k}.mp4")}
        copy_file(r.files["layout"], d / f"p82_split_{tag}_{k}_layout.png")
        ms[k] = slim(r.metrics)
    item(f"p82_split_{tag}", f"Split screens and grids ({aspect})", aspect,
         "The new split capability: panels from a layout with gutters and rounded corners, each panel reframed on its own subject (saliency or a "
         "given focus), content swapping on the music's beats, borders fixed after the entrance (wobble measured: 0 px). The claim lives in its own "
         "calm panel (motion cap, Newsreader), never over a face.",
         vs, [0.2, 0.6, 1.1, 1.8, 2.6, 3.6], ms)


def run_all() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bt = beats()
    r2 = {"fg_found_hands", "fg_found_woman", "fg_added_916", "fg_added_45", "mask_wipes", "ramp_cut"}
    steps = [("fg_found_hands", lambda: fg_found_hands(bt)), ("fg_found_woman", lambda: fg_found_woman(bt)),
             ("fg_added_916", lambda: fg_added(bt, "9:16")), ("fg_added_45", lambda: fg_added(bt, "4:5")), ("mask_wipes", lambda: mask_wipes(bt)),
             ("match_cut", lambda: match_cut(bt)), ("whip_zoom", lambda: whip_zoom(bt)), ("smear_flash", lambda: smear_flash(bt)),
             ("twirl_glitch", lambda: twirl_glitch(bt)), ("ramp_cut", lambda: ramp_cut(bt)), ("split_916", lambda: splits("9:16", bt)),
             ("split_45", lambda: splits("4:5", bt))]
    r3 = {"fg_added_916", "fg_added_45"}
    only = set(sys.argv[2:]) or (r3 if ROUND >= 3 else r2 if ROUND >= 2 else set())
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
    prev = json.loads((STAGE / "items.json").read_text()) if (STAGE / "items.json").is_file() else []
    keep = [i for i in prev if i["id"] not in {x["id"] for x in ITEMS}]
    (STAGE / "items.json").write_text(json.dumps(keep + ITEMS, indent=1, default=str), encoding="utf-8")
    (STAGE / "run_log.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "steps": log}, indent=1), encoding="utf-8")


ORDER = ["p82_fg_found_9x16", "p82_fg_found_4x5", "p82_fg_added_9x16", "p82_fg_added_4x5", "p82_mask_wipes_4x5", "p82_match_9x16", "p82_whip_zoom_9x16",
         "p82_smear_flash_4x5", "p82_twirl_glitch_9x16", "p82_ramp_cut_9x16", "p82_split_9x16", "p82_split_4x5"]


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    items.sort(key=lambda i: ORDER.index(i["id"]) if i["id"] in ORDER else 99)
    (STAGE / "items.json").write_text(json.dumps(items, indent=1, default=str), encoding="utf-8")
    lines = [f"# Luigi editing engine P8.2 (transitions): gate pack, round {ROUND}", "",
             ("26 Nov 2026. Round 3: the sunflower turning as it flies (Ravindra's round 2 note). " if ROUND >= 3 else
              "26 Nov 2026. Round 2: only the items sent back in round 1 (P8_2_REVIEW1_DECISIONS.md). " if ROUND >= 2 else "25 Nov 2026. ")
             + "Branch claude/p8-2-transitions-b118bc, PR #15. Pick one variant per item and comment.", "",
             "Renders are 1440 px wide: 9:16 at 1440 x 2560, 4:5 at 1440 x 1800, 30 fps, H.264 (music where the move lands on a beat).",
             "Footage: Solaaya own shoot (SM Studio): pump vertical, Full Shot 2, 3, 4, 6b and the mirror shot. Mattes and cut-outs: local matte capability "
             "(SAM 2.1, Grounding DINO, ViTMatte). Music: Pixabay acoustic guitar (Pixabay Content License), beats by Beat This! (MIT). No paid calls.",
             "Sources are 1080 wide; the footage is scaled up with Lanczos, every matte edge, wipe and transition is drawn at 1440.", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            lines.append(f"- {k}: {v['label']}: `{v['file']}`")
        lines.append("")
    lines += ["## Engine", "",
              "- transition 1.1: foreground (found, added, bounding-path fallback), stripes, shape, luma, whip, zoom, light, smear, match, cut; speed-ramped cuts "
              "on any kind; four more MIT GL ports (GlitchDisplace, InkBleed, DirectionalWarp, LightStreaks).",
              "- cutplan 1.1: match mode (match-cut finder, real whips). New capability split 1.0 (split screens and grids).",
              "- New modules: luigi/edit/motion/wipes.py, plates.py, match.py, layout.py.",
              "- Docs: docs/ENGINE_REFERENCE.md (regenerated), README engine status.", ""]
    (STAGE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for f in sorted(STAGE.rglob("*")):
        rel = f.relative_to(STAGE)
        if f.is_file() and f.name not in ("MANIFEST.tsv",) and not f.name.startswith(".") and rel.parts[0] != "review":
            rows.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
    (STAGE / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(len(rows) - 1, "files in the manifest")


def contact() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    ims = [Image.open(STAGE / i["sheet"]) for i in items]
    w = max(i.width for i in ims)
    out = Image.new("RGB", (w, sum(int(i.height * w / i.width) for i in ims)), (10, 10, 10))
    y = 0
    for i in ims:
        r = i.resize((w, int(i.height * w / i.width)))
        out.paste(r, (0, y))
        y += r.height
    out.save(STAGE / "contact_all.jpg", quality=85)
    print(np.asarray(out).shape)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"prep": prep, "run": run_all, "report": report, "contact": contact}[what]()
