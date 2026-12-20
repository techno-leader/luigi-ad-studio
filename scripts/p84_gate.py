"""P8.4 gate (product and camera): virtual camera on a still and on footage, depth layering, product spin, rise and
settle, reveal, ingredient motion, texture macro, light sweep, before and after slider, packshot endcards and logo stings,
on NOVA's own products (Solaaya and Mirasadi first), at 1440 px wide (9:16
1440 x 2560, 4:5 1440 x 1800), each item as A / B / C variants with a contact sheet, plus the model registry sheet.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p84_cache .venv/bin/python scripts/p84_gate.py prep    # work copies, mattes
    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p84_cache .venv/bin/python scripts/p84_gate.py run [step ...]
    PYTHONPATH=. .venv/bin/python scripts/p84_gate.py report     # README, MANIFEST (path, size, sha256), items.json
    PYTHONPATH=. .venv/bin/python scripts/p84_gate.py contact    # one overview sheet

Stage: LUIGI_P84_STAGE (default ~/Claude code/luigi_p84_gate); work: LUIGI_P84_WORK (default ~/Claude code/luigi_p84_work).
No paid calls: mattes come from the local matte capability (SAM 2.1, Grounding DINO, ViTMatte); 3D renders from
HyperFrames' headless Chrome with three.js. Models: the registry (luigi/edit/product/models.json); Solaaya 100 ml was
exported once from its .blend with headless Blender. Footage: SM Studio's Solaaya shoot (own) and the golden clips;
the oil macro (tex_k) is internal-test footage: gate only, never client-facing. Mirasadi: the studio still (Luigi
assets, reference images). Music: the Pixabay acoustic guitar track of the generated Solaaya film.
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
P82 = Path.home() / "Claude code/luigi_p82_work"
MUSIC = OD / "Video_Studio/projects/2026-09_solaaya_generated/01_story/music/g1_1_acoustic_guitar_preview30.m4a"
STAGE = Path(os.environ.get("LUIGI_P84_STAGE") or Path.home() / "Claude code/luigi_p84_gate")
WORK = Path(os.environ.get("LUIGI_P84_WORK") or Path.home() / "Claude code/luigi_p84_work")
ASSETS = WORK / "assets"
KES_STILL = ASSETS / "mirasadi_ref.jpg"  # Mirasadi Daily Glow 30 ml carton and dropper, studio still, 4640 x 4640
KES_SQ = WORK / "kes_square.mp4"  # the still as a short square clip for the matte capability
FS2 = P82 / "fs2.mp4"  # Solaaya bottle on the counter, sunflower, candles (own shoot, 1080 x 1920)
PACK = GOLDEN / "full_shot_6b_5fe4e6.mp4"  # Solaaya bottle and tube packshot (own shoot)
PUMP = GOLDEN / "pump_macro.mp4"  # Solaaya pump, oil into the palm (own shoot, 50 fps)
TEX = GOLDEN / "tex_k_11_759904.mp4"  # oil drop macro (internal-test rights: gate only)
APP = P82 / "app.mp4"
SIZES = {"9:16": (1440, 2560), "4:5": (1440, 1800)}
TAG = {"9:16": "9x16", "4:5": "4x5"}
FPS = 30
CREAM = "#f3e6d3"
INK = "#2a2420"
KES_PINK = ["#fbe9ef", "#f2c4d3"]
BAL_WARM = ["#f6e7cf", "#e9c99a"]
ITEMS: list[dict] = []
FORCE = os.environ.get("LUIGI_P84_FORCE") == "1"  # cache keys do not include code: force after an engine change


# ------------------------------------------------------------------------------------------------ helpers
def out_dir(item: str) -> Path:
    d = STAGE / "items" / item
    d.mkdir(parents=True, exist_ok=True)
    return d


def mux(video: Path, dst: Path, music_start: float = 0.0) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(video), "-ss", f"{music_start:.3f}", "-i", media_arg(MUSIC), "-map", "0:v", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", media_arg(dst)])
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
    rec = {"id": id_, "title": title, "aspect": aspect, "size": [w, h], "what": what, "sheet": f"items/{id_}/{id_}_sheet.jpg",
           "variants": {k: {"label": v["label"], "file": str(Path(v["file"]).relative_to(STAGE))} for k, v in variants.items()},
           "metrics": metrics, **(extra or {})}
    ITEMS.append(rec)
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    (d / "item.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")  # report gathers these


def slim(m: dict) -> dict:
    return {k: v for k, v in m.items() if not isinstance(v, list) or len(v) < 12}


def matte(key: str) -> dict:
    return json.loads((WORK / f"matte_{key}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ prep
def prep() -> None:
    """The Mirasadi still as a square clip, the mattes (Mirasadi carton and dropper on the still; the Solaaya bottle on
    the counter clip; bottle and tube on the packshot clip), the Mirasadi subject alpha at the still's geometry."""
    WORK.mkdir(parents=True, exist_ok=True)
    if not KES_SQ.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-t", "0.4", "-i", media_arg(KES_STILL), "-vf", "scale=2048:2048:flags=lanczos,fps=30",
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", media_arg(KES_SQ)])
    jobs = {"kes_still": (KES_SQ, {"objects": [{"prompt": "pink cylinder box"}, {"prompt": "dropper bottle"}], "start": 0.0, "end": 0.1,
                                   "width": 2048, "height": 2048}),
            "bal_counter": (FS2, {"objects": [{"prompt": "amber bottle"}], "start": 0.0, "end": 4.6, "width": 1080, "height": 1920}),
            "bal_pack": (PACK, {"objects": [{"prompt": "amber bottle"}, {"prompt": "tube"}], "start": 0.0, "end": 4.6, "width": 1080, "height": 1920})}
    only = set(sys.argv[2:])
    for k, (src, p) in jobs.items():
        if (only and k not in only) or (WORK / f"matte_{k}.json").is_file():
            continue
        t = time.time()
        r = run("matte", {"src": src}, {**p, "fps": 30})
        (WORK / f"matte_{k}.json").write_text(json.dumps({"files": {a: str(b) for a, b in r.files.items()},
                                                          "metrics": {m: v for m, v in r.metrics.items() if not isinstance(v, (list, dict))}, "qc": r.qc}, indent=1))
        print(k, "matte", round(time.time() - t, 1), "s", flush=True)
    a = WORK / "kes_subject.png"
    if not a.is_file() and (WORK / "matte_kes_still.json").is_file():
        png = sorted(Path(matte("kes_still")["files"]["mattes"]).glob("*.png"))[0]
        Image.open(png).convert("L").save(a)
    print("prep done")


# ------------------------------------------------------------------------------------------------ steps
BEATS = Path.home() / "Claude code/luigi_p82_gate/music_beats.json"
FS3 = P82 / "fs3.mp4"
LOGO_DARK, LOGO_WHITE = ASSETS / "vyora_logo_dark.png", ASSETS / "vyora_logo_white.png"
SERIF = "Newsreader"


def R(cap: str, inputs: dict, params: dict):
    if cap == "product" and "renderer" not in params:
        params = {**params, "renderer": "preview"}  # the gate's 3D looks are previews; finals are Blender jobs
    return run(cap, inputs, params, force=FORCE)


def variants(id_: str, cap: str, var: dict, aspect: str, common: dict, file_key: str = "video", music: float | None = 0.0) -> tuple[dict, dict]:
    """Render each variant {k: (label, inputs, params)}; returns the variant files and slim metrics."""
    w, h = SIZES[aspect]
    d = out_dir(id_)
    vs, ms = {}, {}
    for k, (lab, inp, par) in var.items():
        r = R(cap, inp, {**common, "width": w, "height": h, "fps": FPS, **par})
        dst = d / f"{id_}_{k}.mp4"
        vs[k] = {"label": lab, "file": mux(r.files[file_key], dst, music) if music is not None else copy_file(r.files[file_key], dst)}
        ms[k] = {**slim(r.metrics), "qc": r.qc.get("notes", [])}
        if "check" in r.files:
            copy_file(r.files["check"], d / f"{id_}_{k}_check.json")
    return vs, ms


# ------------------------------------------------------------------------------------------------ footage picks
# Ravindra (26 Nov 2026, via the research session): no more reusing the same few clips. Every clip-based item draws
# its footage at random (seeded per item, recorded in items.json) from the wider library: the Luigi footage registry
# (creator and studio footage of many SKUs), NOVA's store stills and stock textures, each pool limited to clips that
# suit the effect, and no clip is used twice in the gate where a pool allows it.
REG = OD / "Luigi_Video_Studio/video-studio/registry/footage/footage.json"
STILLS = OD / "Luigi_Video_Studio/assets/product-images"
GATE_SEED = "p84-round1"


def S_(id_, start, prompt=None, product="", headline=None, kind="clip", crop=None, exact=False):
    """exact: the start is checked by eye to sit inside one shot (the cut search is skipped: it wants 0.2 s of slack)."""
    return {"id": id_, "start": start, "prompt": prompt, "product": product, "headline": headline, "kind": kind, **({"crop": crop} if crop else {}),
            **({"exact": True} if exact else {})}


RUF_FLOAT = "Blissful_Bestsellers_Bundle_with_Pro__ayurbright-face-revitalization-kit-with-pro-beauty-set-the-nova-experience-9.jpg"
RUF_BOX = ("serolia-pro-eye-contour-eyemulsion-brighten-firm-and-moisturize-under-eyes-new-formula-with-manjistha-aloe-vera-lotus-and-niacinamide-"
           "best-under-eye-cream-with-clinically-580108_c (1).jpg")
FIRM_SWATCH = "Firm-Form_Face_Serum_–_Best_for_loose,_crepey_facial_skin_-__firm-form-face-serum-firms-brightens-hydrates-aging-crepey-skin-focused-firming_5.jpg"
CREAM_SWATCH = "Blissful_Bestsellers_Bundle_with_Pro__serolia-pro-periorbital-eyemulsion-eye-contour-cream-brighten-firm-and-moisturiz.jpg"
POOLS = {
    # stills with a clear product (a camera move on a still, depth planes from its matte)
    "stills": [S_("still:mirasadi_ref", 0, ["pink cylinder box", "dropper bottle"], "Mirasadi Daily Glow", "Daily glow", "still"),
               S_(f"still:{RUF_FLOAT}", 0, ["box", "tube"], "Serolia Pro", "Bright and firm", "still"),
               S_(f"still:{RUF_BOX}", 0, ["box", "tube"], "Serolia Pro", "Bright and firm", "still"),
               S_("frame:img_7253_674a43", 3.0, ["serum bottle"], "Silver Days Serum", "Silver Days", "frame"),
               S_("frame:img_6877_21c31c", 2.5, ["amber bottle"], "Solaaya", "Body booster", "frame")],
    # footage with real motion for camera moves on footage
    "motion": [S_("bodyoil_73022d", 11.0, product="Solaaya (creator)"), S_("img_6878_e78448", 5.0, product="Solaaya tube reveal (creator, 4K)"),
               S_("a12d992a_9158_49be_b986_f02e2db444fc_f0aa5f", 9.8, product="Solaaya pump (creator)"),
               S_("2026_04_12_153918218_e17696", 33.0, product="Solaaya arm sheen (creator)"),
               S_("cff39ac04fd2469faa6391ae9dcd68cc_d20805", 6.0, product="Solaaya outdoors (creator)"),
               S_("final_reel_kimberley_bosso_bossomakeupbe_28724b", 6.0, product="Solaaya leg application (creator)"),
               S_("baee5eb77ca44a9088d42c81f91c80a5_768ce3", 12.0, product="Silver Days Serum (creator)"),
               S_("7b7738d1ba7c4b9ea9e26591eb4072eb_1c9d22", 22.5, product="Madra and Solaaya (creator)")],
    # a product that holds still (depth planes pinned to it, the light sweep across it)
    "static": [S_("without_text_on_the_final_frame_e2be9c", 9.0, ["bottle", "jar"], "Mirasadi, Madra and Clarava tableau", "Rituals that glow"),
               S_("7b7738d1ba7c4b9ea9e26591eb4072eb_1c9d22", 17.6, ["bottle"], "Madra and Solaaya on a stool", "Glow"),
               S_("bodyoil_73022d", 0.4, ["bottle", "tube"], "Solaaya on a beach ledge", "Sun-ready skin"),
               S_("img_6878_e78448", 0.3, ["tube"], "Solaaya tube presented (creator, 4K)", "Body booster"),
               S_("6d32280a6bb84b81a9f0b7e7190de4d9_20d565", 6.0, ["box"], "Silver Days Serum box on a counter (creator)", "Silver Days"),
               ],  # img_7253 (Silver Days in hand) left out: the hand moves the bottle and the face would sit under the type
    # calm textures for macros
    "texture": [S_("olive_oil_with_air_bubbles_macro_backgro_6d002d", 2.0, product="oil with air bubbles (stock)"),
                S_("golden_24126a", 0.0, product="golden silk (stock)"), S_("mvi_1465_21bc2c", 10.0, product="rippling liquid (stock)"),
                S_("tex_k_11_759904", 0.0, product="oil drop (internal-test)")],
    # round 2: stills with real depth behind the product (the round 1 still's plain backdrop gave the softening nothing to show)
    "depth_stills": [S_("frame:bodyoil_73022d", 0.4, ["bottle", "tube"], "Solaaya and its tube on a beach ledge (creator)", "Sun-ready skin", "frame"),
                     S_("frame:cff39ac04fd2469faa6391ae9dcd68cc_d20805", 18.6, ["bottle", "tube"], "Solaaya and its tube on a mat, lawn behind (creator)",
                        "Outdoors", "frame")],
    # round 2: a real wall for the lit set (product reveal): the studio's terracotta tiles above the shelf, no product in the crop
    "walls": [S_("frame:full_shot_4_bcccc8", 1.1, product="terracotta tile wall (studio, Full Shot 4)", kind="frame", crop=[0.0, 0.0, 1.0, 0.27]),
              S_("frame:full_shot_3_ded9f5", 0.2, product="terracotta tile wall (studio, Full Shot 3)", kind="frame", crop=[0.0, 0.0, 1.0, 0.27])],
    # round 3: footage where every product sits properly on its surface (Ravindra: round 2's Solaaya bottle floated off its
    # cylinder), static enough for depth planes
    "static_r3": [S_("cleo_lane_a_gray_in_the_life_52a905", 2.6, ["bottle", "tube"], "Solaaya bottle in its base cup and its tube on a bath edge (creator)",
                     "Ritual", exact=True),  # its shot runs 2.57 to 6.57 s
                  S_("full_shot_4_bcccc8", 3.0, ["amber bottle"], "Solaaya on a bathroom shelf (studio, locked off)", "Ritual")],
    # (bodyoil's beach ledge holds only 1.6 s before a hand lifts the bottle; full_shot_3 runs 2.5 s: both too short)
    # round 4: calm abstract footage behind the Blender spins, softened so the pack reads; no products, hands or faces
    # (bodyoil's beach vista was tried: a hand with another Solaaya pack enters within two seconds everywhere)
    "spin_bg": [S_("olive_oil_with_air_bubbles_macro_backgro_6d002d", 2.0, product="oil with air bubbles (stock)"),
                S_("golden_24126a", 0.0, product="golden silk (stock)"),
                S_("mvi_1465_21bc2c", 10.0, product="rippling liquid (stock)")],
    "texture_still": [S_(f"still:{FIRM_SWATCH}", 0, product="Firm-Form serum swatch", kind="still"),
                      S_(f"still:{CREAM_SWATCH}", 0, product="Serolia Pro cream swatch", kind="still"),
                      S_("frame:olive_oil_with_air_bubbles_macro_backgro_6d002d", 12.0, product="oil with air bubbles (stock)", kind="frame")],
}
NEEDS = [("p84_camera_still_9x16", "stills", 3), ("p84_depth_9x16", "stills", 1), ("p84_camera_footage_4x5", "motion", 3),
         ("p84_depth_footage_4x5", "static", 1), ("p84_sweep_4x5", "static", 1), ("p84_texture_9x16", "texture", 2),
         ("p84_texture_9x16#still", "texture_still", 1),
         ("p84_packshot_4x5#plate", "texture", 1),
         # round 2 (appended, so the round 1 picks above stay as they were)
         ("p84_depth_9x16#r2", "depth_stills", 1), ("p84_reveal_9x16#wall", "walls", 1),
         ("p84_depth_footage_4x5#r3", "static_r3", 1), ("p84_blender_spin#bg", "spin_bg", 2)]


def seed_of(key: str) -> int:
    return int(hashlib.sha256(f"{GATE_SEED}:{key}".encode()).hexdigest()[:8], 16)


def plan_picks() -> dict:
    """Seeded picks per item, in a fixed order, never repeating a clip while the pool still has an unused one."""
    import random

    used: set[str] = set()
    out = {}
    for key, pool, n in NEEDS:
        cands = list(POOLS[pool])
        rnd = random.Random(seed_of(key))  # nosec B311: a seeded gate pick, not security
        rnd.shuffle(cands)
        fresh = [c for c in cands if c["id"].split(":")[-1] not in used]
        pick = (fresh + [c for c in cands if c not in fresh])[:n]
        for c in pick:
            used.add(c["id"].split(":")[-1])
        out[key] = {"seed": seed_of(key), "pool": pool, "picks": pick}
    (WORK / "picks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


_REG: dict = {}


def registry() -> dict:
    if not _REG:
        _REG.update({c["id"]: c for c in json.loads(REG.read_text(encoding="utf-8"))})
    return _REG


def resolve(id_: str) -> Path:
    """A registry clip's file on this Mac (its rel under Luigi_Video_Studio/footage, or its Windows OneDrive path)."""
    c = registry()[id_]
    if c.get("rel"):
        p = OD / "Luigi_Video_Studio/footage" / c["rel"]
        if p.is_file():
            return p
    w = c["path"].replace("\\", "/")
    mark = "OneDrive - Transformative Ventures Pvt. Ltd/"
    if mark in w:
        p = OD / w.split(mark, 1)[1]
        if p.is_file():
            return p
    raise FileNotFoundError(f"{id_}: {c['path']}")


def source(pk: dict, dur: float = 4.6) -> Path:
    """The pick as a local work file: a still (stills at full size), a 4K frame grab, or a segment cut at 1440 x 2560
    (cover) from its start."""
    kind, id_ = pk["kind"], pk["id"].split(":", 1)[-1]
    (WORK / "picks").mkdir(parents=True, exist_ok=True)
    if kind == "still":
        if id_ == "mirasadi_ref":
            return KES_STILL
        f = STILLS / id_
        dst = WORK / "picks" / f"still_{hashlib.sha1(id_.encode()).hexdigest()[:10]}.png"  # noqa: S324
        if not dst.is_file():
            Image.open(f).convert("RGB").save(dst)
        return dst
    src = resolve(id_)
    if kind == "frame":
        dst = WORK / "picks" / f"frame_{id_}_{pk['start']:.1f}.png"
        if not dst.is_file():
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{pk['start']:.3f}", "-i", media_arg(src), "-frames:v", "1", media_arg(dst)])
        return dst
    dst = WORK / "picks" / f"clip_{id_}_{pk['start']:.1f}_{dur:.1f}.mp4"
    if not dst.is_file():
        start = float(pk["start"]) if pk.get("exact") else shot_start(src, float(pk["start"]), dur)
        pk["start_used"] = start
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur}", "-i", media_arg(src), "-vf",
                    "scale=1440:2560:force_original_aspect_ratio=increase:flags=lanczos,crop=1440:2560,fps=30", "-an", "-c:v", "libx264",
                    "-crf", "12", "-pix_fmt", "yuv420p", media_arg(dst)])
    return dst


def shot_start(src: Path, start: float, dur: float, look: float = 14.0) -> float:
    """A start inside one shot: creator finals are edited, so a segment must not cross a cut. Frame differences over
    `look` seconds from `start` (small frames) mark the cuts; the first run of at least `dur` seconds wins (else the
    longest)."""
    tmp = WORK / "picks" / "_probe.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{look}", "-i", media_arg(src), "-vf", "scale=72:128,fps=10", "-an",
                "-c:v", "libx264", "-crf", "18", media_arg(tmp)])
    f = decode(tmp, 72, 128, 10, "rgb24").astype(np.float32)
    if len(f) < 3:
        return start
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))
    thr = max(9.0, 3.0 * float(np.median(d)))  # jump cuts between similar framings are small
    cuts = [0] + [i + 1 for i, v in enumerate(d) if v > thr] + [len(f)]
    runs = [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]
    ok = [r for r in runs if (r[1] - r[0]) / 10 >= dur + 0.2]
    a, b = ok[0] if ok else max(runs, key=lambda r: r[1] - r[0])
    return start + (a + (1 if a else 0)) / 10


def record(key: str, picks: dict) -> dict:
    """What items.json keeps about the footage of one item: the seed and every clip's id, file and start."""
    out = []
    for k in [x for x in picks if x == key or x.startswith(key + "#")]:
        for pk in picks[k]["picks"]:
            kind, id_ = pk["kind"], pk["id"].split(":", 1)[-1]
            path = KES_STILL if id_ == "mirasadi_ref" else (STILLS / id_ if kind == "still" else resolve(id_))
            out.append({"role": k, "seed": picks[k]["seed"], "id": id_, "kind": kind, "start": pk["start"], "product": pk["product"],
                        "path": str(path).replace(str(OD), "OneDrive")})
    return {"sources": out}


def subject_alpha(pk: dict, src: Path, end: float = 4.4) -> Path:
    """The pick's subject matte (local SAM 2.1 + ViTMatte): an alpha PNG at the still's own geometry, or the clip's
    cutout.mov."""
    key = "m_" + hashlib.sha1((pk["id"] + str(pk["start"]) + ("" if end == 4.4 else f"e{end}")).encode()).hexdigest()[:10]  # noqa: S324
    rec = WORK / f"matte_{key}.json"
    still = src.suffix.lower() in (".png", ".jpg", ".jpeg")
    if not rec.is_file():
        objs = [{"prompt": q} for q in (pk.get("prompt") or ["product"])]
        if still:
            im = Image.open(src)
            s = 2048 / max(im.size)
            w, h = int(im.width * s) // 2 * 2, int(im.height * s) // 2 * 2
            clip = WORK / "picks" / f"{key}_still.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-t", "0.4", "-i", media_arg(src), "-vf", f"scale={w}:{h}:flags=lanczos,fps=30",
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", media_arg(clip)])
            r = run("matte", {"src": clip}, {"objects": objs, "start": 0.0, "end": 0.1, "width": w, "height": h, "fps": 30})
        else:
            r = run("matte", {"src": src}, {"objects": objs, "start": 0.0, "end": end, "width": 1080, "height": 1920, "fps": 30})
        rec.write_text(json.dumps({"files": {a: str(b) for a, b in r.files.items()}, "qc": r.qc}, indent=1))
    files = json.loads(rec.read_text())["files"]
    if still:
        png = WORK / f"{key}_alpha.png"
        if not png.is_file():
            Image.open(sorted(Path(files["mattes"]).glob("*.png"))[0]).convert("L").save(png)
        return png
    return Path(files["cutout"])


def headline(text: str, aspect: str, color: str, y: float, size: float = 0.05, dur: float = 4.0, align: str = "center") -> Path:
    """A large serif headline as a motion render (for the depth layering: set between the background and the product)."""
    w, h = SIZES[aspect]
    from luigi.edit.motion import spec as MS

    size = MS.role_size("text_behind_subject", size, w, h)  # the text rules' role for a word set behind the subject (230 to 352 px)
    sp = {"register": "calm", "duration": dur, "width": w, "height": h, "fps": FPS,
          "layers": [{"id": "h", "kind": "text", "text": text, "box": [0.04, y, 0.92, size * 2.2],
                      "style": {"font": SERIF, "size": size, "color": color, "weight": 600, "leading": 1.0, "wrap": "balance", "align": align,
                                "text_role": "text_behind_subject"},
                      "tracks": {"opacity": [{"t": 0.3, "v": 0}, {"t": 0.8, "v": 1}], "y": [{"t": 0.3, "v": 0.02}, {"t": 1.1, "v": 0, "ease": "default"}]}}]}
    return Path(run("motion", {}, {"spec": sp}).files["motion"])


def camera_still() -> None:
    P = plan_picks()
    pk = P["p84_camera_still_9x16"]["picks"]
    moves = [("push in (calm, 12%)", {"move": "push_in"}), ("slow drift (push and slide)", {"move": "drift", "amount": 0.07}),
             ("orbit-feel arc (slide with a 1 degree roll)", {"move": "orbit"})]
    var = {k: (f"{lab}: {p_['product']}", {"plate": source(p_)}, par) for k, (lab, par), p_ in zip("ABC", moves, pk, strict=True)}
    vs, ms = variants("p84_camera_still_9x16", "camera", var, "9:16", {"duration": 4.0, "at": 0.2})
    item("p84_camera_still_9x16", "Virtual camera on stills (9:16)", "9:16",
         "The virtual camera on stills picked at random from NOVA's stills (seeded, recorded under sources): each move on the calm register's "
         "in-out ease with sub-frame motion blur, uniform scale only, one constant cover scale so the frame never shows an edge. Flat (one plate): "
         "depth layering is its own item.", vs, [0.2, 1.0, 1.8, 2.6, 3.4, 3.95], ms, record("p84_camera_still_9x16", P))


def camera_footage() -> None:
    P = plan_picks()
    pk = P["p84_camera_footage_4x5"]["picks"]
    moves = [("push in (calm, 10%)", {"move": "push_in", "amount": 0.1}), ("pan left (8%)", {"move": "pan_left"}), ("orbit-feel arc", {"move": "orbit"})]
    var = {k: (f"{lab}: {p_['product']}", {"plate": source(p_)}, par) for k, (lab, par), p_ in zip("ABC", moves, pk, strict=True)}
    vs, ms = variants("p84_camera_footage_4x5", "camera", var, "4:5", {"duration": 4.0, "at": 0.1})
    item("p84_camera_footage_4x5", "Virtual camera on footage (4:5)", "4:5",
         "The same moves on moving creator footage picked at random from the footage registry (one clip per variant): the camera rides on top "
         "of the clip's own motion, blurred over the shutter when it moves more than half a pixel per frame.", vs, [0.1, 1.0, 1.9, 2.8, 3.5, 3.95], ms,
         record("p84_camera_footage_4x5", P))


def depth_map(pk: dict, src: Path, w: int, h: int, end: float = 4.4) -> Path:
    """The pick's depth (depth capability: Depth Anything V2 Small, Apache-2.0, local), as depth.npz: for a still, of a
    short clip at the still's own geometry; for footage, at the frame size the camera covers from it."""
    key = "d_" + hashlib.sha1((pk["id"] + str(pk["start"]) + f"{w}x{h}" + ("" if end == 4.4 else f"e{end}")).encode()).hexdigest()[:10]  # noqa: S324
    rec = WORK / f"depth_{key}.json"
    if not rec.is_file():
        if src.suffix.lower() in (".png", ".jpg", ".jpeg"):
            im = Image.open(src)
            sc = 2048 / max(im.size)
            w, h = int(im.width * sc) // 2 * 2, int(im.height * sc) // 2 * 2
            clip = WORK / "picks" / f"{key}_still.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-t", "0.4", "-i", media_arg(src), "-vf", f"scale={w}:{h}:flags=lanczos,fps=30",
                        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", media_arg(clip)])
            r = run("depth", {"src": clip}, {"start": 0.0, "end": 0.1, "width": w, "height": h, "fps": 30})
        else:
            r = run("depth", {"src": src}, {"start": 0.0, "end": end, "width": w, "height": h, "fps": 30})
        rec.write_text(json.dumps({"depth": str(r.files["depth"]), "strip": str(r.files.get("strip", ""))}, indent=1))
    return Path(json.loads(rec.read_text())["depth"])


def depth_still() -> None:
    """Round 2: a still with real depth behind the product (Ravindra: A did not read on round 1's plain backdrop), the
    background softened by depth (the depth capability's map), not by one blur."""
    P = plan_picks()
    pk = P["p84_depth_9x16#r2"]["picks"][0]
    plate = source(pk)
    a = subject_alpha(pk, plate)
    dm = depth_map(pk, plate, 0, 0)
    head = headline(pk["headline"], "9:16", "#fff8ee", 0.06, 0.09)  # one word over the hedge; its foot tucks behind the tube as the camera pushes in
    var = {"A": ("planes: push in, background softened by depth", {"plate": plate, "subject": a, "depth": dm},
                 {"move": "push_in", "planes": "layered", "defocus": 9}),
           "B": ("planes: headline set behind the product", {"plate": plate, "subject": a, "between": head, "depth": dm},
                 {"move": "push_in", "planes": "layered", "defocus": 6}),
           "C": ("planes: orbit round the product, light sweep across it", {"plate": plate, "subject": a, "depth": dm},
                 {"move": "orbit", "planes": "orbit", "defocus": 7, "sweep": {"at": 1.6, "dur": 1.4, "strength": 0.4}})}
    vs, ms = variants("p84_depth_9x16", "camera", var, "9:16", {"duration": 4.0, "at": 0.2})
    item("p84_depth_9x16", f"Depth layering on a still: {pk['product']} (9:16)", "9:16",
         "Round 2. A new still with real depth (picked at random from stills with depth behind the product). The product's matte (SAM 2.1 + "
         "ViTMatte) splits the planes, and the background now softens by depth (Depth Anything V2 Small, local): sharp where the packs stand, "
         "softer with distance. A pushes in with the background softened; B sets a headline between the background and the product; C "
         "pivots the arc on the product with a light sweep.", vs, [0.2, 1.0, 1.8, 2.6, 3.4, 3.95], ms, record("p84_depth_9x16#r2", P))


def depth_footage() -> None:
    P = plan_picks()
    pk = P["p84_depth_footage_4x5#r3"]["picks"][0]  # round 3: a clip where every product sits on its surface
    dur = 3.9  # the products' shot runs 4.0 s (cuts at 2.57 and 6.57 s in the source)
    plate = source(pk, dur=dur)
    a = subject_alpha(pk, plate, end=dur)
    head = headline(pk["headline"], "4:5", "#2a2420", -0.012, 0.128, dur=dur)  # dark on the white tiles, at the very top: the letters' upper half clears the packs
    w4, h4 = SIZES["4:5"]
    dm = depth_map(pk, plate, w4, h4, end=dur)
    var = {"A": ("planes: push in, softened by depth", {"plate": plate, "subject": a, "depth": dm}, {"move": "push_in", "planes": "layered", "defocus": 3}),
           "B": ("planes: headline behind the product", {"plate": plate, "subject": a, "between": head, "depth": dm},
                 {"move": "push_in", "planes": "layered", "defocus": 2.5})}
    # round 3 pick: A and B on footage; the orbit pivot (C) is for stills
    vs, ms = variants("p84_depth_footage_4x5", "camera", var, "4:5", {"duration": dur, "at": 0.1})
    item("p84_depth_footage_4x5", f"Depth layering on footage: {pk['product']} (4:5)", "4:5",
         "Round 3 (Ravindra: the Solaaya bottle was not on its cylinder and floated). A new clip picked at random from shots where every "
         "product rests on its surface (seeded, no repeats; the beach ledge was too short before a hand lifts the bottle). The depth-graded "
         "softening stays as approved: sharp where the products stand, softer with distance, 3 px at most. B puts the headline between the "
         "background and the products. (C, the orbit pivot, is for stills only: Ravindra's round 3 pick.)",
         vs, [0.1, 1.0, 1.9, 2.8, 3.4, 3.85], ms, record("p84_depth_footage_4x5#r3", P))

def spin() -> None:
    var = {"A": ("one turn, calm, ends on the label", {}, {"register": "calm"}),
           "B": ("one turn with a lean toward camera, then a light sweep", {}, {"spin": {"tilt": 7}, "sweep": {"at": 3.0, "dur": 1.0, "sheen": True}, "duration": 4.6}),
           "C": ("two turns, standard (fast, motion blurred)", {}, {"spin": {"turns": 2}})}
    vs, ms = variants("p84_spin_9x16", "product", var, "9:16", {"sku": "solaaya_100ml", "mode": "spin", "duration": 4.0, "background": CREAM})
    item("p84_spin_9x16", "Product spin: Solaaya 100 ml, from its GLB (9:16)", "9:16",
         "Solaaya's real 3D model (exported once from its .blend with headless Blender, registry check passed: aspect, label found, no stretch "
         "over 6%, not mirrored) spun by HyperFrames' three.js on the spec's eases with HyperFrames' motion blur. Every spin ends on the label "
         "front (checked). Long lens (20 degrees), shifted not tilted, so the bottle stays upright and the label square on.",
         vs, [0.3, 1.0, 1.7, 2.4, 3.2, 3.95], ms)


def rise() -> None:
    var = {"A": ("calm: rises and lands with no overshoot", {}, {"register": "calm", "rise": {"overshoot": 0}}),
           "B": ("standard: rises, passes its mark a little, settles", {}, {"register": "standard"}),
           "C": ("bouncy: a livelier overshoot and settle", {}, {"register": "bouncy"})}
    vs, ms = variants("p84_rise_4x5", "product", var, "4:5", {"sku": "mirasadi_50ml", "mode": "rise", "duration": 3.4, "background": {"gradient": KES_PINK}})
    item("p84_rise_4x5", "Product rise and settle: Mirasadi 50 ml (4:5)", "4:5",
         "Mirasadi Daily Glow's cylinder model rises from below with a small turn and settles on its mark, by register (the spec's overshoot "
         "helper). The contact shadow stays on the floor while the pack rises into it.", vs, [0.3, 0.6, 0.9, 1.3, 1.9, 3.3], ms)


def reveal() -> None:
    P = plan_picks()
    wp = P["p84_reveal_9x16#wall"]["picks"][0]
    wall = WORK / f"wall_{wp['id'].split(':')[-1]}.jpg"
    if not wall.is_file():
        im = Image.open(source(wp)).convert("RGB")
        x0, y0, x1, y1 = wp["crop"]
        im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height))).save(wall, quality=94)
    ledge_front = {"top": 0.05, "front": 1.2, "back": 0.24, "height": 1.6, "color": "#ece6dc", "roughness": 0.4}
    ledge_under = {"top": 0.0, "front": 1.2, "back": -1.3, "height": 1.6, "color": "#ece6dc", "roughness": 0.4}
    _ = ledge_front  # A (rising from behind the counter) dropped in round 2: B and C stay
    var = {"B": ("lit up from dark, the sweep crossing it (the default)", {},
                 {"reveal": {"style": "light", "dur": 1.8}, "background": {"gradient": ["#2a2018", "#0f0b08"]}, "shadow": 0.0}),
           "C": ("turns in from side-on, standing on the counter of the lit set", {"i1": wall},
                 {"reveal": {"style": "turn"}, "set": {"wall": "i1", "wall_z": -1.3, "ledge": ledge_under}})}
    vs, ms = variants("p84_reveal_9x16", "product", var, "9:16", {"sku": "solaaya_100ml", "mode": "reveal", "duration": 3.4})
    item("p84_reveal_9x16", "Product reveal: Solaaya 100 ml (9:16)", "9:16",
         "Round 2. B (lit from dark) is the default, as picked. A and C now play in a lit set instead of a plain backdrop: a real wall (the "
         "studio's terracotta tiles, cropped above the shelf from Full Shot 4, picked at random from the set walls) and a counter, both "
         "taking the key light, rim and the pack's shadow. A shows where the clip reveal is used: the pack rises from behind the counter's "
         "front edge, which hides it until it clears. C turns in standing on the counter.", vs, [0.3, 0.6, 0.9, 1.3, 1.9, 3.3], ms,
         record("p84_reveal_9x16#wall", P))


def ingredients() -> None:
    base = {"sku": "solaaya_100ml", "mode": "ingredients", "duration": 4.5, "background": {"gradient": BAL_WARM}}
    var = {"A": ("black lentil seeds orbit the bottle at true size (back half passes behind it)", {}, {"ingredients": {"style": "orbit", "count": 14}}),
           "B": ("black lentil seeds fall past the bottle at true size", {}, {"ingredients": {"style": "fall", "count": 18}}),
           "C": ("seeds poured onto linen round the base: rigid-body drop, 3.3x slow motion", {},
                 {"ingredients": {"style": "settle", "count": 14, "surface": "linen"}})}
    vs, ms = variants("p84_ingredients_9x16", "product", var, "9:16", base)
    item("p84_ingredients_9x16", "Ingredient motion: black lentil round Solaaya (9:16)", "9:16",
         "Round 2. True scale: a black lentil seed is 4.7 x 3.5 x 3.2 mm (CIGR Journal 2015, 100 seeds) against the bottle's 140 mm (registry "
         "height_mm, an estimate to confirm on a real pack), so each seed is 3.4% of the bottle's height (round 1 was 8.5%). C is a "
         "rigid-body simulation, not keyframes: each seed is an ellipsoid with its own inertia under real gravity, landing with impulse contact "
         "(restitution 0.2, friction 0.6, rolling resistance 0.35 for linen; seeds on hard plates bounce back 0.59 to 0.69 in drop tests), so "
         "it hits, bounces a few millimetres, tumbles, rolls and rocks to rest on its side; seeds knock each other and the bottle. Played at "
         "0.3x (as 100 fps footage at 30). On a hard counter the same pour scatters 10 to 30 cm, out of a 9:16 frame: real, but linen keeps it "
         "round the pack, as styled shoots do.", vs, [0.4, 1.0, 1.6, 2.4, 3.3, 4.4], ms)


def texture() -> None:
    P = plan_picks()
    t1, t2 = P["p84_texture_9x16"]["picks"]
    st = P["p84_texture_9x16#still"]["picks"][0]
    var = {"A": (f"macro: slow push and roll, half speed: {t1['product']}", {"plate": source(t1)}, {"move": "macro", "speed": 0.5}),
           "B": (f"macro: slow push, half speed: {t2['product']}", {"plate": source(t2)}, {"move": "macro", "speed": 0.5, "amount": 0.12}),
           "C": (f"still: liquid drift with a slow push: {st['product']}", {"plate": source(st)},
                 {"move": "macro", "amount": 0.1, "flow": {"amount": 0.01, "scale": 0.35, "speed": 0.03}})}
    vs, ms = variants("p84_texture_9x16", "camera", var, "9:16", {"duration": 4.0, "at": 0.0})
    item("p84_texture_9x16", "Texture macro: oil, serum and liquid moves (9:16)", "9:16",
         "Texture moves on calm textures picked at random (footage registry textures and NOVA's own serum swatch still): the macro camera (slow "
         "push with a slow roll) on footage played at half speed with frame blending (A, B), and a liquid drift on a still (C: two smooth noise "
         "fields slide under the picture, sub-pixel, so it never steps).", vs, [0.2, 1.0, 1.8, 2.6, 3.4, 3.95], ms, record("p84_texture_9x16", P))

def sweep() -> None:
    var = {"B": ("3D: a soft sheen band crosses the pack, no round highlight", {}, {"sku": "mirasadi_50ml", "background": {"gradient": KES_PINK},
                                                                                      "sweep": {"at": 0.6, "dur": 1.4, "sheen": True, "spot": False}}),
           "C": None}
    P = plan_picks()
    pk = P["p84_sweep_4x5"]["picks"][0]
    plate = source(pk, dur=2.25)  # the tableau holds 9 to 11.3 s; the clip's last frame holds after it
    var["C"] = (f"footage: a sheen across the product's matte: {pk['product']}", {"plate": plate, "subject": subject_alpha(pk, plate)}, None)
    w, h = SIZES["4:5"]
    d = out_dir("p84_sweep_4x5")
    vs, ms = {}, {}
    for k, (lab, inp, par) in var.items():
        if par is None:
            r = R("camera", inp, {"move": "still", "duration": 3.0, "sweep": {"at": 0.6, "dur": 1.4, "strength": 0.45}, "width": w, "height": h, "fps": FPS})
        else:
            r = R("product", inp, {"mode": "hold", "duration": 3.0, "width": w, "height": h, "fps": FPS, **par})
        vs[k] = {"label": lab, "file": mux(r.files["video"], d / f"p84_sweep_4x5_{k}.mp4")}
        ms[k] = {**slim(r.metrics), "qc": r.qc.get("notes", [])}
    item("p84_sweep_4x5", "Light sweep (4:5)", "4:5",
         "Round 2: A dropped and the round highlight (the 3D spot) taken out of B, as picked, so the 3D sweep is the soft band alone. C (the "
         "band across a product's matte on footage) stays as it was.", vs, [0.4, 0.8, 1.1, 1.4, 1.8, 2.9], ms,
         record("p84_sweep_4x5", P))


def compare() -> None:
    # the one real before and after pair in the footage registry (Tess Foss, own raw footage): her forearm before, then glowing after
    bid = "open_file_f85155"
    # the scar-free windows only (her wrist scar shows at 0.9 s and 4.3 to 6.2 s: never in a before and after)
    before = WORK / "picks" / "compare_before.mp4"
    after = WORK / "picks" / "compare_after.mp4"
    for dst, t0, t1 in ((before, 1.55, 1.1), (after, 6.5, 1.2)):
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t0}", "-t", f"{t1}", "-i", media_arg(resolve(bid)), "-vf",
                        "scale=1440:2560:force_original_aspect_ratio=increase:flags=lanczos,crop=1440:2560,fps=30,setpts=2.6*PTS", "-an",
                        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", media_arg(dst)])
    var = {"A": ("slides across and settles in the middle", {"before": before, "after": after}, {}),
           "B": ("scrubs back and forth, then rests", {"before": before, "after": after},
                 {"keys": [{"t": 0.3, "v": 0.5}, {"t": 1.0, "v": 0.15, "ease": "default_in_out"},
                           {"t": 1.9, "v": 0.85, "ease": "default_in_out"}, {"t": 2.7, "v": 0.5, "ease": "default"}]}),
           "C": ("divider moves down (top before, bottom after)", {"before": before, "after": after}, {"direction": "vertical"})}
    vs, ms = variants("p84_compare_9x16", "compare", var, "9:16", {"duration": 3.4})
    src = {"sources": [{"role": "before", "id": bid, "start": 1.55, "path": str(resolve(bid)).replace(str(OD), "OneDrive")},
                       {"role": "after", "id": bid, "start": 6.5, "path": str(resolve(bid)).replace(str(OD), "OneDrive")}],
           "note": "not random: the registry's only real before and after pair, its scar-free windows (before 1.55-2.65 s, after 6.5-7.7 s), slowed 2.6x"}
    item("p84_compare_9x16", "Before and after slider (9:16): sets claim_review", "9:16",
         "The slider on a real before and after from the footage registry (creator Tess Foss, Solaaya and Clarava duo: her forearm before, "
         "then the glow after; only the windows where her wrist scar is out of frame, slowed down). Every use sets the claim_review gate flag (metrics, qc, claim.json): a person approves the claim, the footage "
         "and the disclaimer before a film ships. Labels in sentence case under their text role (before_after_labels, 80 to 144 px, weight 500).", vs, [0.2, 0.7, 1.2, 1.7, 2.4, 3.3], ms, src)

def packshot(aspect: str) -> None:
    tag = TAG[aspect]
    kes = {"headline": "Glow, the Botanical way", "sub": "Saffron, rose and turmeric in every drop", "logo": "i1", "accent": "#c2185b"}
    bal = {"headline": "Deeply moisturized, firm skin", "sub": "Solaaya Black Lentil Body Booster", "logo": "i1", "accent": "#e0703a", "color": INK}
    if aspect == "9:16":
        var = {"A": ("Mirasadi on pink, with the offer", {"i1": LOGO_DARK}, {"sku": "mirasadi_50ml", "background": {"gradient": KES_PINK},
                                                                             "endcard": {**kes, "offer": "Free shipping over $50"}}),
               "B": ("Mirasadi on cream, no offer", {"i1": LOGO_DARK}, {"sku": "mirasadi_50ml", "background": CREAM, "endcard": kes}),
               "C": ("Solaaya with black lentil settling round it", {"i1": LOGO_DARK},
                     {"sku": "solaaya_100ml", "background": {"gradient": BAL_WARM}, "endcard": {**bal, "offer": "20% off today"},
                      "ingredients": {"style": "settle", "count": 12, "surface": "linen"}})}
        var["B"][2]["endcard"] = {**var["B"][2]["endcard"], "logo_position": "top_right"}
    else:
        var = {"A": ("Mirasadi on pink, with the offer", {"i1": LOGO_DARK}, {"sku": "mirasadi_50ml", "background": {"gradient": KES_PINK},
                                                                             "endcard": {**kes, "offer": "Free shipping over $50"}}),
               "B": ("Solaaya on warm cream, with the offer", {"i1": LOGO_DARK}, {"sku": "solaaya_100ml", "background": {"gradient": BAL_WARM},
                                                                                   "endcard": {**bal, "offer": "20% off today"}}),
               "C": None}
        var["A"][2]["endcard"] = {**var["A"][2]["endcard"], "logo_position": "top_right"}
        P = plan_picks()
        pk = P["p84_packshot_4x5#plate"]["picks"][0]
        soft = WORK / f"soft_{pk['id']}.jpg"
        if not soft.is_file():
            from PIL import ImageFilter

            fr = decode(source(pk), 720, 1280, FPS, "rgb24")[15]
            im = Image.fromarray(fr).resize((1440, 2560), Image.LANCZOS).filter(ImageFilter.GaussianBlur(22))
            Image.eval(im, lambda v: int(v * 0.6 + 255 * 0.4)).save(soft, quality=92)
        var["C"] = (f"Mirasadi over a softened texture plate: {pk['product']}", {"i1": LOGO_DARK, "plate": soft},
                    {"sku": "mirasadi_50ml", "background": "plate", "endcard": kes})
    vs, ms = variants(f"p84_packshot_{tag}", "product", var, aspect, {"mode": "packshot", "duration": 4.6})
    extra = record("p84_packshot_4x5", plan_picks()) if aspect == "4:5" else None
    item(f"p84_packshot_{tag}", f"Packshot endcard ({aspect})", aspect,
         "Round 3. Brand rule (brands.json, the Vyora guidelines): the logo goes top centre or top right of the screen only, measured from "
         "the screen's edge (72 px in), not a platform's safe area; any other spot is refused. Both positions are "
         "shown here (" + ("A and C top centre, B top right" if aspect == "9:16" else "A top right, B and C top centre") + "), the pack moved "
         "down to make room. The type stays under the pack, each line under its text role. C on 9:16 pours black lentil at true scale with "
         "the rigid-body drop.", vs, [0.4, 1.0, 1.7, 2.4, 3.2, 4.5], ms, extra)


def sting() -> None:
    var = {"B": ("sweep: the logo rises, a light crosses it", {"logo": LOGO_DARK}, {"style": "sweep", "tagline": "Rooted in Botanica"}),
           "C": ("wipe: revealed left to right, a rule draws under it", {"logo": LOGO_DARK}, {"style": "wipe", "tagline": "Rooted in Botanica"})}
    # round 3 pick: a sting sits in the centre of the frame (the top-of-screen rule is for logos on other content)
    vs, ms = variants("p84_sting_9x16", "sting", var, "9:16", {"duration": 2.6, "background": CREAM, "logo_width": 0.56})
    item("p84_sting_9x16", "Logo sting: Vyora (9:16)", "9:16",
         "Short stings for the end of a film, centred in the frame, on the calm register with motion blur, logo never stretched, tagline in "
         "sentence case under its text role (logo_sting_tagline, 64 to 80 px). Each also writes a ProRes 4444 with alpha to lay over the "
         "film's last shot.", vs, [0.2, 0.5, 0.8, 1.1, 1.6, 2.5], ms)


def _materials(path: Path) -> list[dict]:
    from luigi.edit.product import glb as G

    out = []
    for m in G.load(path).doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        ext = m.get("extensions", {})
        out.append({"name": m.get("name", "?"), "color": [float(c) for c in pbr.get("baseColorFactor", [1, 1, 1, 1])],
                    "texture": "baseColorTexture" in pbr, "metal": float(pbr.get("metallicFactor", 1.0)), "rough": float(pbr.get("roughnessFactor", 1.0)),
                    "transmission": float(ext.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0)),
                    "alpha": m.get("alphaMode", "OPAQUE")})
    return out


def registry_sheet() -> None:
    """Every registered model rendered from its GLB with its checks drawn on: scale against a ruler and a credit card
    (85.6 x 54 mm) from the registry's real height, the label's front panel against the camera (top view), the
    materials (glass without transmission renders as plastic), and pass or fail per product."""
    from PIL import ImageFont

    from luigi.edit.motion import hyperframes as HF_
    from luigi.edit.product import models as MR

    d = out_dir("p84_registry")
    font = lambda s_, w=400: ImageFont.truetype(str(HF_.FONTS_DIR / HF_.FONT_FILES["Inter"]), s_)  # noqa: E731
    f_h, f_b, f_s, f_v = font(26), font(19), font(16), font(44)
    TW, TH = 360, 640
    rows, recs = [], []
    import textwrap

    for sku, e in MR.entries().items():
        chk = MR.check(sku)
        asp = float(e.get("aspect") or chk["measured"]["aspect"] or 1.0)
        hf = min(0.6, 0.78 * TW * asp / TH)  # the pack's height share, so a wide jar still fits the tile
        bx = [0.5 - hf * TH / asp / TW / 2, 0.8 - hf, hf * TH / asp / TW, hf]
        sp = {"fps": 30, "width": TW, "height": TH, "duration": 0.1, "background": "#f1ede6", "layers": [
            {"id": "p", "kind": "model", "src": "m1", "box": bx, "front_yaw": float(chk.get("front_yaw") or 0.0), "shadow": 0.25,
             **({"materials": e["materials"]} if e.get("materials") else {}),
             "tracks": {"spin": [{"t": 0, "v": 0.0}, {"t": 1 / 30, "v": 90.0, "hold": True}]}}]}
        r = run("motion", {"m1": MR.local_path(sku)}, {"spec": sp})
        fr = decode(Path(r.files["preview"]), TW, TH, 30, "rgb24")
        front, side = Image.fromarray(fr[0]), Image.fromarray(fr[min(1, len(fr) - 1)])
        # ---- scale: a ruler and a credit card (85.6 x 54 mm) in a strip beside the render, at its scale and baseline
        SW = 240
        strip_ = Image.new("RGB", (SW, TH), (241, 237, 230))
        dr = ImageDraw.Draw(strip_)
        base_y, top_y = round(0.8 * TH), round((0.8 - hf) * TH)
        hmm = e.get("height_mm") or (max(e["dims_mm"]) if e.get("dims_mm") else None)
        scale_ok = bool(hmm) and chk["ok"]
        if hmm:
            ppm = (base_y - top_y) / float(hmm)
            dr.line([(24, base_y), (24, top_y)], fill=(40, 40, 40), width=2)
            step = 10 if hmm >= 40 else 1
            for mm in range(0, int(hmm) + 1, step):
                y = base_y - mm * ppm
                dr.line([(24, y), (32 if mm % (5 * step) else 40, y)], fill=(40, 40, 40), width=2)
            dr.text((8, top_y - 26), f"{hmm:g} mm", fill=(30, 30, 30), font=f_s)
            cw, ch = 53.98 * ppm, 85.6 * ppm
            if ch < TH * 0.95 and cw < SW - 60:
                dr.rounded_rectangle([52, base_y - ch, 52 + cw, base_y], radius=max(2, 3 * ppm), outline=(30, 90, 160), width=2, fill=(214, 228, 245))
                dr.text((52, base_y + 6), "bank card", fill=(30, 90, 160), font=f_s)
            else:
                dr.text((52, base_y + 6), "bank card: off scale", fill=(30, 90, 160), font=f_s)
        else:
            for k_, ln in enumerate(textwrap.wrap("no real height in the registry", 20)):
                dr.text((8, base_y + 8 + k_ * 20), ln, fill=(170, 40, 40), font=f_s)
        # ---- label front against the camera: a top view
        lab = chk["measured"].get("label") or {}
        diag = Image.new("RGB", (300, TH), (250, 248, 244))
        dg = ImageDraw.Draw(diag)
        cx, cy, R0 = 150, 260, 95
        dg.ellipse([cx - R0, cy - R0, cx + R0, cy + R0], outline=(60, 60, 60), width=3, fill=(236, 232, 224))
        dg.polygon([(cx, cy + R0 + 120), (cx - 22, cy + R0 + 160), (cx + 22, cy + R0 + 160)], fill=(40, 40, 40))
        dg.text((cx - 32, cy + R0 + 166), "camera", fill=(40, 40, 40), font=f_s)
        label_ok = False
        if e.get("label") is None:
            dg.text((20, 40), "no label (ingredient)", fill=(60, 60, 60), font=f_b)
            label_ok = True
        elif not lab.get("found"):
            dg.text((20, 40), "label not found", fill=(170, 40, 40), font=f_b)
        else:
            import math as _m

            err = 0.0 if chk.get("front_yaw") is None else ((lab["front_yaw"] - float(chk["front_yaw"]) + 180) % 360) - 180
            ang = _m.radians(err)  # 0: the front panel faces the camera (down in this view)
            span = float(lab.get("span_deg") or 0)
            dg.arc([cx - R0, cy - R0, cx + R0, cy + R0], 90 + err - span / 2, 90 + err + span / 2, fill=(194, 24, 91), width=9)
            px_, py_ = cx + R0 * _m.sin(ang), cy + R0 * _m.cos(ang)
            dg.line([(cx, cy), (px_, py_)], fill=(194, 24, 91), width=4)
            dg.ellipse([px_ - 9, py_ - 9, px_ + 9, py_ + 9], fill=(194, 24, 91))
            set_u = bool(lab.get("front_u_set"))
            label_ok = set_u and abs(err) <= 3 and not lab.get("mirrored") and not lab.get("upside_down") and abs(float(lab.get("stretch", 1)) - 1) <= 0.06
            lines_ = [f"front panel {err:+.1f} deg from camera" if set_u else "front panel place not read (front_u unset)",
                      f"label wraps {span:.0f} deg", f"stretch {100 * (float(lab.get('stretch', 1)) - 1):+.0f}%",
                      "mirrored" if lab.get("mirrored") else "not mirrored", "upside down" if lab.get("upside_down") else "upright"]
            y_ = 400
            for ln in lines_:
                for w_ in textwrap.wrap(ln, 32):
                    dg.text((14, y_), w_, fill=(30, 30, 30), font=f_s)
                    y_ += 22
            dg.text((14, 20), "top view: label (pink),", fill=(30, 30, 30), font=f_s)
            dg.text((14, 40), "front panel (dot), camera below", fill=(30, 30, 30), font=f_s)
        # ---- materials
        mats = _materials(MR.local_path(sku))
        mi = Image.new("RGB", (380, TH), (250, 248, 244))
        dm_ = ImageDraw.Draw(mi)
        dm_.text((12, 14), "materials (GLB)", fill=(30, 30, 30), font=f_b)
        mat_notes = []
        for k_, m in enumerate(mats[:9]):
            y = 50 + k_ * 64
            c = tuple(int(255 * min(1, max(0, v))) for v in m["color"][:3])
            dm_.rectangle([12, y, 56, y + 44], fill=c, outline=(80, 80, 80))
            if m["texture"]:
                dm_.text((16, y + 12), "tex", fill=(255, 255, 255), font=f_s)
            over = (e.get("materials") or {}).get(m["name"])
            nm_ = m["name"] if len(m["name"]) <= 24 else m["name"][:23] + "..."
            dm_.text((66, y), nm_ + ("  (override)" if over else ""), fill=(30, 30, 30), font=f_s)
            dm_.text((66, y + 22), f"metal {m['metal']:.2f}  rough {m['rough']:.2f}  transm. {m['transmission']:.2f}",
                     fill=(90, 90, 90), font=f_s)
            glassy = any(w in m["name"].lower() for w in ("glass", "bottle", "amber", "clear"))
            if glassy and m["transmission"] == 0 and not (over and over.get("transmission")):
                mat_notes.append(f"{m['name']}: glass without transmission (renders opaque)")
        if len(mats) > 9:
            dm_.text((12, 50 + 9 * 64), f"+ {len(mats) - 9} more", fill=(90, 90, 90), font=f_s)
        # ---- verdict
        ok = scale_ok and label_ok and not mat_notes
        vi = Image.new("RGB", (420, TH), (250, 248, 244))
        dv = ImageDraw.Draw(vi)
        dv.rounded_rectangle([14, 14, 200, 84], radius=14, fill=(46, 125, 74) if ok else (178, 58, 46))
        dv.text((34, 22), "PASS" if ok else "FAIL", fill=(255, 255, 255), font=f_v)
        for k_, ln in enumerate(textwrap.wrap(e.get("name") or sku, 36)[:2]):
            dv.text((14, 96 + k_ * 24), ln, fill=(30, 30, 30), font=f_b)
        dv.text((14, 146), sku, fill=(110, 110, 110), font=f_s)
        checks = [("scale", scale_ok, (f"{hmm} mm, aspect {chk['measured']['aspect']} vs {e.get('aspect')}" if hmm else "no real height")
                   + (f" ({e.get('height_source', '').split(':')[0]})" if hmm else "")),
                  ("label to camera", label_ok, "" if e.get("label") else "no label"),
                  ("materials", not mat_notes, "; ".join(mat_notes)[:60] or f"{len(mats)} materials")]
        y = 180
        for nm, good, why in checks:
            dv.ellipse([14, y + 2, 34, y + 22], fill=(46, 125, 74) if good else (178, 58, 46))
            dv.text((44, y), nm, fill=(30, 30, 30), font=f_b)
            y += 26
            for w_ in textwrap.wrap(why, 44)[:3]:
                dv.text((44, y), w_, fill=(90, 90, 90), font=f_s)
                y += 20
            y += 10
        for ln in (chk["notes"] + chk["warnings"])[:4]:
            for w_ in textwrap.wrap(ln, 48)[:3]:
                if y < TH - 22:
                    dv.text((14, y), w_, fill=(140, 70, 40), font=f_s)
                y += 20
            y += 6
        row = Image.new("RGB", (SW + TW * 2 + 300 + 380 + 420, TH), (250, 248, 244))
        for x_, im_ in ((0, strip_), (SW, front), (SW + TW, side), (SW + 2 * TW, diag), (SW + 2 * TW + 300, mi), (SW + 2 * TW + 680, vi)):
            row.paste(im_, (x_, 0))
        rows.append(row)
        recs.append({"sku": sku, "name": e.get("name"), "pass": ok, "scale_ok": scale_ok, "label_ok": label_ok, "material_notes": mat_notes,
                     "height_mm": hmm, "notes": chk["notes"], "warnings": chk["warnings"]})
    head = 60
    sheet = Image.new("RGB", (rows[0].width, head + len(rows) * (TH + 12)), (226, 222, 214))
    ImageDraw.Draw(sheet).text((16, 14), "Model registry: scale (ruler, bank card) | front | side | label front vs camera | materials | verdict",
                               fill=(30, 30, 30), font=f_h)
    for k_, row in enumerate(rows):
        sheet.paste(row, (0, head + k_ * (TH + 12)))
    sheet.save(d / "p84_registry_sheet.jpg", quality=90)
    (d / "registry_check.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    n_ok = sum(r_["pass"] for r_ in recs)
    rec = {"id": "p84_registry", "title": "Model registry: every product rendered with its checks", "aspect": "sheet", "size": list(sheet.size),
           "what": f"One row per registered model, rendered from its GLB with the checks drawn on: a millimetre ruler and a credit card to "
                   f"scale against the product's real height (registry height_mm; Solaaya's is an estimate to confirm), a top view of where the "
                   f"label's front panel sits against the camera, the GLB's materials (glass without transmission is flagged: it renders opaque, "
                   f"one cause of the plastic look), and pass or fail. {n_ok} of {len(recs)} pass.",
           "sheet": "items/p84_registry/p84_registry_sheet.jpg", "variants": {}, "metrics": {"models": recs}, "info": True}
    ITEMS.append(rec)
    (d / "item.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


R3_OD = "Luigi_Editing_Engine_P8_25Nov26/p8_4_round3/blender"


# the spin jobs the laptop rendered (round 3): the composite must use the same parameters, so the timing is the same
SPIN_BASE = {"sku": "solaaya_100ml", "mode": "spin", "duration": 4.0, "background": CREAM}
SPIN_JOBS = {"A": ("one turn, calm, ends on the label front", {"register": "calm"}),
             "B": ("one turn with a lean toward camera, then a light sweep across the pack",
                   {"spin": {"tilt": 7}, "sweep": {"at": 3.0, "dur": 1.0, "sheen": True}, "duration": 4.6}),
             "C": ("two turns, standard register (fast, motion blurred)", {"spin": {"turns": 2}})}


def blender_jobs() -> None:
    """Round 3 (Ravindra: 3D renders are Blender's, on the laptop): the product spin's three variants and the model
    registry as Blender jobs, written to OneDrive for the laptop. Luigi plans the motion (per-frame states on the spec's
    eases); Blender renders RGBA at 1440 wide; the renders come back as the product capability's `render` input."""
    from luigi.edit.product import models as MR

    jobs_od = OD / R3_OD / "jobs"
    jobs_st = out_dir("p84_blender") / "jobs"
    jobs_st.mkdir(parents=True, exist_ok=True)
    w, h = SIZES["9:16"]
    listing = []
    for k, (lab, par) in SPIN_JOBS.items():
        jid = f"p84_spin_{k}"
        r = R("product", {}, {**SPIN_BASE, "width": w, "height": h, "fps": FPS,
                              "renderer": "blender", "job": {"id": jid, "out": f"{R3_OD}/renders/{jid}", "notes": [f"variant {k}: {lab}"]}, **par})
        job = json.loads(Path(r.files["blender_job"]).read_text(encoding="utf-8"))
        for dst in (jobs_od, jobs_st):
            dst.mkdir(parents=True, exist_ok=True)
            (dst / f"{jid}.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
        listing.append({"job": jid, "variant": k, "label": lab, "frames": job["frames"], "seconds": job["duration"]})
    # the registry: every product rendered from three angles, its checks drawn on, pass or fail
    reg = []
    for sku, e in MR.entries().items():
        chk = MR.check(sku)
        asp = float(e.get("aspect") or chk["measured"]["aspect"] or 1.0)
        hf = min(0.6, 0.78 * 1440 * asp / 2560)
        bx = [0.5 - hf * 2560 / asp / 1440 / 2, 0.8 - hf, hf * 2560 / asp / 1440, hf]
        lab = chk["measured"].get("label") or {}
        src = e.get("source") or {}
        reg.append({"sku": sku, "name": e.get("name"), "glb": MR.od_path(sku),
                    "blend": (MR._src(src).relative_to(OD).as_posix() if str(src.get("path", "")).endswith(".blend") else None), "blend_root": src.get("blend_root"),
                    "front_yaw_deg": chk.get("front_yaw"), "height_mm": e.get("height_mm") or (max(e["dims_mm"]) if e.get("dims_mm") else None),
                    "height_source": e.get("height_source") or e.get("dims_source"), "aspect": e.get("aspect"),
                    "material_overrides": e.get("materials") or {}, "camera_box": [round(v, 5) for v in bx],
                    "views_deg": {"front": 0, "three_quarter": 35, "side": 90},
                    "checks": {"registry_ok": chk["ok"], "notes": chk["notes"], "warnings": chk["warnings"],
                               "label_front_error_deg": None if not lab.get("found") or chk.get("front_yaw") is None
                               else round(((lab["front_yaw"] - float(chk["front_yaw"]) + 180) % 360) - 180, 2),
                               "front_u_set": lab.get("front_u_set"), "label_span_deg": lab.get("span_deg"), "stretch": lab.get("stretch"),
                               "mirrored": lab.get("mirrored"), "upside_down": lab.get("upside_down")},
                    "materials": _materials(MR.local_path(sku))})
    regjob = {"job": "p84_registry", "kind": "luigi.registry.blender/1", "size": [1440, 2560], "products": reg,
              "output": {"dir": f"{R3_OD}/registry", "renders": "<sku>_<view>.png, RGBA, 1440 x 2560, the product framed in camera_box",
                         "sheet": "p84_registry_sheet.png: one row per product"},
              "sheet": ["scale: a millimetre ruler and a bank card (85.6 x 54 mm) beside the front view at the product's real height_mm",
                        "label: a top view of where the label's front panel sits against the camera (label_front_error_deg), the label's span, "
                        "stretch, mirrored, upside down",
                        "materials: each material's swatch and its glass settings in the Blender render (transmission, IOR, roughness, thickness); "
                        "flag glass rendered opaque",
                        "verdict: PASS or FAIL per product (scale known and matching aspect, label front within 3 degrees and not mirrored, "
                        "glass reads as glass)"],
              "reference": "the Mac's round 2 sheet: Luigi_Editing_Engine_P8_25Nov26/p8_4_round2/items/p84_registry/p84_registry_sheet.jpg"}
    for dst in (jobs_od, jobs_st):
        (dst / "p84_registry.json").write_text(json.dumps(regjob, indent=1), encoding="utf-8")
    rec = {"id": "p84_blender", "jobs": listing, "registry_products": len(reg), "jobs_dir": f"OneDrive/{R3_OD}/jobs"}
    (out_dir("p84_blender") / "jobs.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))


BLENDER_LOCAL = Path(os.environ.get("LUIGI_P84_BLENDER") or Path.home() / "Claude code/luigi_p84_r4/blender")


def soft_plate(pk: dict, dur: float) -> Path:
    """A footage plate softened and lifted so a pack in front of it reads (as the 4:5 packshot's plate in round 1)."""
    src = source(pk, dur=dur)
    dst = WORK / "picks" / f"soft2_{src.stem}.mp4"
    if not dst.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vf", "gblur=sigma=22,eq=saturation=0.5,colorlevels=romin=0.35:gomin=0.35:bomin=0.35",
                    "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", media_arg(dst)])
    return dst


def blender_spins() -> None:
    """Round 4: the laptop's Blender renders of spins A, B and C (job e948) through the normal product path: the PNG
    sequences wrapped losslessly, composited by the product capability over a background with the contact shadow in
    their alpha. A over the round 1 cream (for a straight comparison); B and C over footage picked at random (seeded,
    recorded), softened."""
    from luigi.edit.product import blender_jobs as BJ

    P = plan_picks()
    bgs = P["p84_blender_spin#bg"]["picks"]
    w, h = SIZES["9:16"]
    d = out_dir("p84_blender_spin_9x16")
    vs, ms = {}, {}
    back = {"A": ({}, {"background": CREAM}, "over cream"),
            "B": ({"plate": soft_plate(bgs[0], 4.6)}, {"background": "plate"}, f"over {bgs[0]['product']}, softened"),
            "C": ({"plate": soft_plate(bgs[1], 4.6)}, {"background": "plate"}, f"over {bgs[1]['product']}, softened")}
    for k, (lab, par) in SPIN_JOBS.items():
        jid = f"p84_spin_{k}"
        mov, nfr = BJ.sequence_to_mov(BLENDER_LOCAL / "renders" / jid, WORK / "blender" / f"{jid}.mov", FPS)
        inp, bpar, where = back[k]
        r = R("product", {"render": mov, **inp}, {**SPIN_BASE, "width": w, "height": h, "fps": FPS, "renderer": "blender",
                                                  "job": {"id": jid, "out": f"{R3_OD}/renders/{jid}"}, **par, **bpar})
        vs[k] = {"label": f"{lab}, {where}", "file": mux(r.files["video"], d / f"p84_blender_spin_9x16_{k}.mp4")}
        ms[k] = {**slim(r.metrics), "qc": r.qc.get("notes", []), "blender_frames": nfr}
    item("p84_blender_spin_9x16", "Product spin rendered in Blender: Solaaya 100 ml (9:16)", "9:16",
         "The laptop's Blender renders (Cycles, 1440 x 2560 RGBA, motion blur, contact shadow in the alpha; real amber glass with oil "
         "inside, a clear overcap, the label as printed paper with its gold foil) composited by Luigi with the same motion the jobs "
         "carried, frame for frame. A over cream, as the three.js spin was in round 1; B and C over footage picked at random and "
         "softened. B's light sweep is lit in Blender (no 2D sheen on top).", vs, [0.3, 1.0, 1.8, 2.6, 3.4, 3.95], ms,
         record("p84_blender_spin", P))


def registry_wording(verdicts: list[dict]) -> str:
    """The registry card's text, from the laptop's verdicts alone (no names or counts written in by hand)."""
    ok = [v["sku"] for v in verdicts if v["verdict"] == "PASS"]
    fails: dict[tuple[str, str], list[str]] = {}
    for v in verdicts:
        for c in v.get("checks", []):
            if not c.get("ok"):
                fails.setdefault((c["check"], c.get("note") or "failed"), []).append(v["sku"])
    out = (f"The laptop's Blender renders of all {len(verdicts)} registered models (front, three-quarter, side) with the checks drawn on: "
           f"{len(ok)} of {len(verdicts)} pass" + (f" ({', '.join(ok)})." if ok else "."))
    if fails:
        out += " Failed checks: " + "; ".join(f"{chk}, {note}: {', '.join(skus)}" for (chk, note), skus in fails.items()) + "."
    return out


def blender_registry() -> None:
    """Round 4: the laptop's Blender registry sheet (job e948) as an info card, with its verdicts."""
    d = out_dir("p84_blender_registry")
    src = BLENDER_LOCAL / "registry"
    im = Image.open(src / "p84_registry_sheet.png").convert("RGB")
    im.save(d / "p84_blender_registry_sheet.jpg", quality=90)
    verdicts = json.loads((src / "p84_registry_sheet_verdicts.json").read_text(encoding="utf-8"))
    rec = {"id": "p84_blender_registry", "title": "Model registry rendered in Blender: every product with its checks", "aspect": "sheet",
           "size": list(im.size), "info": True, "variants": {}, "metrics": {"verdicts": verdicts},
           "sheet": "items/p84_blender_registry/p84_blender_registry_sheet.jpg", "what": registry_wording(verdicts)}
    ITEMS.append(rec)
    (d / "item.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


STEPS = [("camera_still", camera_still), ("camera_footage", camera_footage), ("depth_still", depth_still), ("depth_footage", depth_footage),
         ("spin", spin), ("rise", rise), ("reveal", reveal), ("ingredients", ingredients), ("texture", texture), ("sweep", sweep),
         ("compare", compare), ("packshot_916", lambda: packshot("9:16")), ("packshot_45", lambda: packshot("4:5")), ("sting", sting),
         ("registry", registry_sheet), ("blender_jobs", blender_jobs), ("blender_spins", blender_spins),
         ("blender_registry", blender_registry)]


def run_all() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    only = set(sys.argv[2:])
    log = []
    for name, fn in STEPS:
        if only and name not in only:
            continue
        t = time.time()
        try:
            fn()
            log.append({"step": name, "ok": True, "seconds": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            log.append({"step": name, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2500:]})
        print(log[-1]["step"], log[-1]["ok"], log[-1].get("seconds", log[-1].get("error")), flush=True)
    tag = "_".join(sorted(only)) if only else "all"
    (STAGE / f"run_log_{tag[:60]}.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1), "steps": log}, indent=1), encoding="utf-8")


ORDER = ["p84_camera_still_9x16", "p84_camera_footage_4x5", "p84_depth_9x16", "p84_depth_footage_4x5", "p84_spin_9x16", "p84_rise_4x5", "p84_reveal_9x16",
         "p84_ingredients_9x16", "p84_texture_9x16", "p84_sweep_4x5", "p84_compare_9x16", "p84_packshot_9x16", "p84_packshot_4x5", "p84_sting_9x16",
         "p84_registry", "p84_blender_spin_9x16", "p84_blender_registry"]


DATED = {1: "27 Nov 2026 (main merged: text rules, P8.3 type motion, P8.2 sunflower spin). Branch claude/p8-4-product-camera-dd6bf2.",
         2: "27 Nov 2026. Branch claude/p8-4-product-camera-dd6bf2.", 3: "27 Nov 2026. Branch claude/p8-4-product-camera-dd6bf2.",
         4: "8 Dec 2026. Branch claude/p8-4-blender-spins."}
RENDERED = {False: "rendered by HyperFrames with three.js (MIT)",
            True: "the spin and registry rendered in Blender (Cycles) on the laptop; earlier rounds' items were three.js previews in HyperFrames"}


def report() -> None:
    items = [json.loads(f.read_text(encoding="utf-8")) for f in (STAGE / "items").glob("*/item.json")]
    items.sort(key=lambda i: ORDER.index(i["id"]) if i["id"] in ORDER else 99)
    (STAGE / "items.json").write_text(json.dumps(items, indent=1, default=str), encoding="utf-8")
    rnd = int(os.environ.get("LUIGI_P84_ROUND") or 1)
    head2 = ["Round 2 (27 Nov 2026), after Ravindra's round 1 review (P8_4_REVIEW1_DECISIONS.md): only the reworked items are here. Done "
             "in round 1 and not repeated: virtual camera (A is the default for stills and footage), rise and settle (all three), texture "
             "macro and the before and after slider. Product spin realism is on hold (renderer choice open).", ""] if rnd == 2 else []
    if rnd == 4:
        head2 = ["Round 4 (8 Dec 2026): the product spin rendered in Blender on the laptop (task e948: Cycles, real amber glass with oil, "
                 "clear overcap, printed label with gold foil, motion blur, contact shadow in the alpha), composited through the product "
                 "capability with the motion its jobs carried. The PNG sequences (blender/renders in the OneDrive round 3 folder; "
                 "their copy on the Mac was checked file by file against the laptop's MANIFEST.tsv before this run) went in losslessly. Plus the laptop's model registry sheet with its verdicts.", ""]
    if rnd == 3:
        head2 = ["Round 3 (27 Nov 2026), after Ravindra's round 2 review: the logo at the top of the screen (from the edge, not the platform "
                 "safe area) on every packshot and sting, and depth on footage on a clip where every product rests on its surface. 3D is "
                 "Blender's from now on: the spin (A, B, C) and the model registry are Blender jobs on the laptop (blender/jobs/, bridge task "
                 "20261127-1524-mac-p8-4-round-3-blender-renders-of-the-bala-e948); their renders land in blender/renders and blender/registry.",
                 ""]
    lines = [f"# Luigi editing engine P8.4 (product and camera): gate pack, round {rnd}", "",
             f"{DATED.get(rnd, DATED[1])} Pick one variant per item and comment.", "",
             *head2,
             "Renders are 1440 px wide: 9:16 at 1440 x 2560, 4:5 at 1440 x 1800, 30 fps, H.264 with the Pixabay acoustic guitar track.",
             "Products: NOVA's own 3D models from the new model registry (Solaaya 100 ml exported once from its .blend with headless Blender; "
             "Mirasadi Daily Glow 50 ml; the black lentil seed), " + RENDERED[rnd >= 4] + ". Footage: picked at random per item (seed "
             "and clips under each item's sources in items.json) from the Luigi footage registry (creator footage of Solaaya, Silver Days, Madra, "
             "Clarava, Mirasadi), NOVA store stills (Serolia Pro, Firm-Form) and stock textures; no clip twice where a pool allows. tex_k is "
             "internal-test footage (gate only). Mattes: local SAM 2.1 + ViTMatte. No paid calls.", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            lines.append(f"- {k}: {v['label']}: `{v['file']}`")
        lines.append("")
    lines += ["## Engine", "",
              "- New capabilities: camera 1.0 (virtual camera, depth planes, light sweep, texture macro), product 1.0 (GLB spin, rise and settle, "
              "reveal, ingredients, packshot endcard, light sweep), compare 1.0 (before and after slider, claim_review flag), sting 1.0 (logo sting).",
              "- motion 1.1: model and sprite layers (three.js in the HyperFrames render, luigi_three.js); a text layer takes text_role (the text rules: size in the role's px range, its weights).",
              "- Text: endcard, sting tagline, before and after labels and the depth headline (text_behind_subject) all go through text roles. The sunflower spin landed with P8.2 (#17).",
              "- Model registry: luigi/edit/product/models.json and models.py (fetch, Blender conversion, scale and label checks); GLB reader glb.py.",
              "- Docs: docs/ENGINE_REFERENCE.md (regenerated), README engine status.",
              *(["- Round 2: brand rule (luigi/edit/brands.json, brand.py): Vyora's logo top centre or top right inside the safe zone; "
                 "camera blurs by depth (`depth` input from the depth capability, `depth_falloff`); ingredients at true scale (registry "
                 "height_mm and dims_mm) and a rigid-body pour (product/ingredients.py simulate, surfaces stone, wood, linen); a lit set "
                 "for 3D scenes (`set`: wall from a plate, ledge) and reveal style `behind`; the sweep's 3D spot can be turned off "
                 "(`spot`); the registry sheet is visual (ruler and bank card to scale, label front against the camera, materials, pass "
                 "or fail)."] if rnd == 2 else []), ""]
    (STAGE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for f in sorted(STAGE.rglob("*")):
        rel = f.relative_to(STAGE)
        if f.is_file() and f.name not in ("MANIFEST.tsv",) and not f.name.startswith(".") and rel.parts[0] != "review":
            rows.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
    (STAGE / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(len(items), "items,", len(rows) - 1, "files in the manifest")


def contact() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    ims = [Image.open(STAGE / i["sheet"]) for i in items if not i.get("info")]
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
