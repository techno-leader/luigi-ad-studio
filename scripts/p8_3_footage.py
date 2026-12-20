"""Seeded footage picks for the P8.3 gate from the Luigi footage registry (Ravindra, 26 Nov 2026: stop reusing the same
clips; pick at random from the wider library, suited to the effect, no repeats across items).

The registry is OneDrive Video_Studio/registry/footage/footage.json (236 clips with probe facts and visual notes: what
each clip shows and when, quality, burned captions). A pick:
1. filters clips: portrait, at least 1080 wide, quality A or B, no burned captions, no watermark, not a GIF export,
   not a clip the round 1 gate used (the SM Studio studio shoot, the Rosh Hashanah film, the Mirasadi texture);
2. lists windows: the shots the visual notes time ("arm_application 37-47s") whose kind suits the role, or evenly
   spaced windows when a clip has no timed notes;
3. shuffles them with random.Random(seed) and measures each window in turn (decoded small): motion (mean frame
   difference), busyness (mean gradient), stepping (repeated frames between moving frames) and brightness, and takes
   the first that passes the role's limits and whose clip is not already used in this gate.

Roles: calm (inside type, behind numbers), product (a product in view, steady), still (callouts: almost no motion),
moving (the callout guard demo), lifestyle (application and routine b-roll), hebrew (the Israeli Hebrew influencer films).
Untimed windows (clips without timed shot notes) are used only for clips where nobody speaks to camera. Creator footage
is handheld, so a callout plate is a freeze frame of a steady product moment (`freeze`), as an editor would hold it.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np

from luigi.edit.videoio import decode
from luigi.media import ffmpeg
from luigi.safety import media_arg

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
REGISTRY = OD / "Video_Studio/registry/footage/footage.json"
ROUND1 = ("sm_studio", "full_shot", "pump_macro", "pump_vertical", "application_split", "rosh_hashannah", "tex_k_11", "without_text_on_the_final_frame", "gif")
KINDS = {
    "calm": ("macro", "drip", "sheen", "texture", "swatch", "tableau", "vista", "candle", "hero", "packshot", "label", "glow", "pour", "oil"),
    "product": ("bottle", "tube", "product", "tableau", "label", "hold", "box", "packshot", "hero"),
    "still": ("tableau", "label", "bottle", "product", "packshot", "hero", "box", "tube_on", "on_white", "on_vanity"),
    "lifestyle": ("application", "rub", "pump", "leg", "arm", "shoulder", "thigh", "neck", "routine", "robe", "massage", "hand"),
    "moving": ("application", "rub", "leg", "arm", "shoulder", "walk", "hold"),
    "hebrew": (),
}
LIMITS = {  # at 180 x 320, 12 fps: motion and busyness in 0..255 grey levels
    "calm": {"motion": (0.0, 4.5), "busy": (0.0, 12.0), "zone_std": 40},
    "product": {"motion": (0.0, 5.0), "busy": (0.0, 99.0)},
    "still": {"motion": (0.0, 4.5), "busy": (0.0, 99.0)},  # a steady product moment, then held as a freeze frame
    "lifestyle": {"motion": (0.6, 9.0), "busy": (0.0, 99.0)},
    "moving": {"motion": (2.5, 99.0), "busy": (0.0, 99.0)},
    "hebrew": {"motion": (0.3, 8.0), "busy": (0.0, 99.0)},
}
FACE_RULE = {"calm": "none", "still": "none", "lifestyle": "not_top", "product": "any", "moving": "any", "hebrew": "any"}
FACE_SCRIPT = """
import sys, json, cv2
det = cv2.FaceDetectorYN.create(sys.argv[1], "", (320, 320), 0.7)
out = []
for p in sys.argv[2:]:
    im = cv2.imread(p); h, w = im.shape[:2]; det.setInputSize((w, h))
    _, f = det.detect(im)
    out.append([[float(r[0]) / w, float(r[1]) / h, float(r[2]) / w, float(r[3]) / h] for r in (f if f is not None else [])])
print(json.dumps(out))
"""
# NOVA footage on OneDrive outside the registry: b-roll and texture folders (no visual notes: untimed windows, no speech)
EXTRA = [("Video_Studio/projects/2026-09_solaaya_avatar/02_look/clips", "solaaya", False),
         ("Video_Studio/projects/2026-09_solaaya_generated/03_production/CLIPS", "solaaya", False),
         ("NOVA_Video_Ads_Sep26/01_Assets/neck_mask", "neck_mask", False),
         ("Video_Studio/projects/2026-10_iris_video93_broll/EXPORTS", "vyora (IL)", True)]
TIMED = re.compile(r"([a-z_]+)\s+(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?s")


def _tmp() -> Path:
    import tempfile

    return Path(tempfile.gettempdir())


def resolve(c: dict) -> Path | None:
    if c.get("rel"):
        p = OD / "Luigi_Video_Studio/footage" / c["rel"]
        if p.is_file():
            return p
    w = c["path"].replace("\\", "/")
    key = "OneDrive - Transformative Ventures Pvt. Ltd/"
    if key in w:
        rest = w.split(key, 1)[1]
        for p in (OD / rest, OD / "Luigi_Video_Studio/footage" / rest):
            if p.is_file():
                return p
    return None


def library() -> list[dict]:
    out = []
    for c in json.loads(REGISTRY.read_text(encoding="utf-8")):
        p = resolve(c)
        pr = c.get("probe") or {}
        v = c.get("visual") or {}
        if p is None or not pr.get("width") or pr["height"] <= pr["width"] or pr["width"] < 1080:
            continue
        name = (c["id"] + " " + c.get("name", "")).lower()
        if any(k in name for k in ROUND1):
            continue
        q = str(v.get("quality") or "")
        cap = str(v.get("burned_captions") or "unknown").lower()
        note = json.dumps(v).lower()
        if q[:1] not in ("A", "B") or "watermark" in note or cap.startswith("yes") or cap.startswith("likely"):
            continue
        if cap.startswith("unknown") and c.get("stage") == "final":
            continue  # an unreviewed final may carry captions
        out.append({"id": c["id"], "path": p, "source": "registry", "dur": float(pr.get("duration") or 0), "fps": float(pr.get("fps") or 30), "visual": v,
                    "hebrew": "hebrew" in note, "product": str(v.get("product") or ""), "speech": bool((c.get("speech") or {}).get("has_speech"))})
    for rel, product, hebrew in EXTRA:
        for p in sorted((OD / rel).glob("*.mp4")):
            if p.stem.endswith("_720") or "end_card" in p.stem or "split" in p.stem:
                continue
            pr = ffmpeg.probe(p)
            if not pr.get("width") or pr["height"] <= pr["width"] or pr["width"] < 1080:
                continue
            out.append({"id": f"{p.parent.parent.name[:24]}_{p.stem}", "path": p, "source": rel, "dur": float(pr.get("duration") or 0),
                        "fps": float(pr.get("fps") or 30), "visual": {}, "hebrew": hebrew, "product": product, "speech": False})
    return out


def windows(clip: dict, role: str, length: float) -> list[tuple[float, str]]:
    shows = " ; ".join(clip["visual"].get("shows") or [])
    out = []
    if role != "hebrew":
        for m in TIMED.finditer(shows.lower()):
            kind, a = m.group(1), float(m.group(2))
            if "talking" in kind or "face" in kind or "end_card" in kind or "text" in kind:
                continue
            if any(k in kind for k in KINDS[role]):
                start = max(0.0, a - 0.3)
                if start + length <= clip["dur"] - 0.1:
                    out.append((round(start, 2), kind))
    if not out and (role == "hebrew" or not clip["speech"]):
        # no timed shot of this kind: evenly spaced windows, only where nobody talks to camera (or for the Hebrew films,
        # which are presenter films by design)
        step = max(length, (clip["dur"] - length) / 8)
        t = 1.0 if clip["dur"] >= length + 1.5 else 0.0
        while t + length <= clip["dur"] - 0.05:
            out.append((round(t, 2), "untimed"))
            t += step
        if not out and clip["dur"] >= 2.8:
            out.append((0.0, "untimed_short"))  # a short b-roll clip: the whole of it
    return out


def measure(path: Path, start: float, length: float, cache: dict) -> dict:
    key = f"{path.name}|{start}|{length}"
    if key in cache:
        return cache[key]
    tmp = _tmp() / "p83_measure.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", media_arg(path), "-vf", "scale=180:320,fps=12", "-an",
                "-c:v", "libx264", "-crf", "18", media_arg(tmp)])
    fr = decode(tmp, 180, 320, 12, "rgb24").astype(np.float32).mean(axis=3)
    d = [float(np.abs(fr[i + 1] - fr[i]).mean()) for i in range(len(fr) - 1)]
    gy, gx = np.gradient(fr[len(fr) // 2])
    zone = fr[:, 80:160]  # where type sits (a quarter to a half down the frame)
    m = {"motion": round(float(np.median(d)) if d else 0.0, 2), "busy": round(float(np.hypot(gx, gy).mean()), 2),
         "bright": round(float(fr.mean()), 1), "cut": round(max(d) if d else 0.0, 1), "zone_std": round(float(zone.std(axis=(1, 2)).mean()), 1)}
    cache[key] = m
    return m


def faces(path: Path, start: float, length: float) -> list[list[list[float]]]:
    """Face boxes (x, y, w, h as shares of the frame) on three frames of the window, by YuNet (MIT) in the ML environment."""
    import subprocess

    from luigi.edit import devices
    from luigi.edit.caps.faces import model_path

    tmp = _tmp()
    frames = []
    for i, f in enumerate((0.05, 0.27, 0.5, 0.73, 0.95)):
        png = tmp / f"p83_face_{i}.png"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start + length * f:.3f}", "-i", media_arg(path), "-frames:v", "1", "-vf", "scale=360:-2",
                    media_arg(png)])
        frames.append(str(png))
    r = subprocess.run([str(devices.ml_python()), "-c", FACE_SCRIPT, model_path(), *frames], capture_output=True, text=True, check=True)  # noqa: S603  # nosec B603: our own script, argv list
    return json.loads(r.stdout.strip().splitlines()[-1])


def face_ok(rule: str, fs: list) -> bool:
    boxes = [b for fr in fs for b in fr if b[2] * b[3] > 0.004]
    if rule == "any":
        return True
    if rule == "none":
        return not boxes
    return all(b[1] > 0.36 for b in boxes)  # not_top: every face starts below the upper part where the type sits


def clip_fps(path: Path) -> float:
    return float(ffmpeg.probe(path).get("fps") or 30)


def stepping(path: Path, start: float, length: float) -> float:
    """Share of repeated frames between moving frames at the clip's own rate (a 24 fps file with 12 fps motion is ~0.5)."""
    fps = clip_fps(path)
    tmp = _tmp() / "p83_step.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{min(length, 5.0):.3f}", "-i", media_arg(path), "-vf", "scale=180:320", "-an",
                "-c:v", "libx264", "-crf", "16", media_arg(tmp)])
    fr = decode(tmp, 180, 320, fps, "rgb24").astype(np.int16)
    d = [float(np.abs(fr[i + 1] - fr[i]).mean()) for i in range(len(fr) - 1)]
    reps = [i for i in range(1, len(d) - 1) if d[i] < 0.15 and max(d[i - 1], d[i + 1]) > 0.8]
    mov = sum(1 for x in d if x > 0.8) + len(reps)
    return round(len(reps) / max(1, mov), 3)


def pick(seed: int, role: str, length: float, used: set[str], lib: list[dict], cache: dict, tries: int = 120, face_rule: str | None = None,
         asked: str | None = None) -> dict:
    rng = random.Random(seed)  # nosec B311: a reproducible footage pick, not security
    pool = [c for c in lib if (c["hebrew"] if role == "hebrew" else not c["hebrew"]) and c["id"] not in used]
    cands = [(c, s, k) for c in pool for s, k in windows(c, role, length)]
    rng.shuffle(cands)
    lim = LIMITS[role]
    seen = 0
    for c, s, k in cands:
        stem = re.sub(r"\d*_[0-9a-f]{6}$", "", c["id"])
        if c["id"] in used or stem in used:
            continue
        seen += 1
        if seen > tries:
            break
        ln = min(length, round(c["dur"] - s - 0.05, 2))
        m = measure(c["path"], s, ln, cache)
        if not (lim["motion"][0] <= m["motion"] <= lim["motion"][1] and m["busy"] <= lim["busy"][1] and 35 <= m["bright"] <= 225):
            continue
        strict = asked or role
        if strict in ("calm", "still") and (m.get("cut", 0) > 28 or m.get("zone_std", 0) > float(LIMITS[strict].get("zone_std", 99))):
            continue  # calm means no hard cut inside the window and an even field where the type sits
        st = stepping(c["path"], s, ln) if role != "still" else 0.0  # a freeze frame cannot step
        if st > (0.55 if (asked or role) == "calm" else 0.15):  # calm plates carry type that counts in place, not type that travels
            continue
        fs = faces(c["path"], s, ln)
        if not face_ok(face_rule or FACE_RULE[role], fs):
            continue
        used.add(c["id"])
        used.add(stem)
        return {"seed": seed, "role": role, "id": c["id"], "path": str(c["path"]), "start": s, "length": ln, "shot": k, "product": c["product"],
                "fps": clip_fps(c["path"]), "measure": {**m, "stepping": st, "faces": [len(f) for f in fs]}, "candidates_tried": seen}
    raise RuntimeError(f"no {role} clip passed for seed {seed} after {seen} tries")


def cut(p: dict, out: Path) -> Path:
    """The picked window as a plate at the clip's own rate, 1080 wide; a plate whose picture repeats frames is cut again
    with the repeats dropped (measured on the whole cut, not just the pick's sample)."""
    if not out.is_file():
        _cut(p, out)
        st = stepping(out, 0.0, p["length"])
        if st > 0.15 and float(p.get("measure", {}).get("stepping", 0)) <= 0.15:
            out.unlink()
            _cut({**p, "measure": {**p.get("measure", {}), "stepping": st}}, out)
    return out


def _cut(p: dict, out: Path) -> Path:
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        vf, rate = "scale=1080:-2:flags=lanczos", []
        st = float(p.get("measure", {}).get("stepping", 0))
        if st > 0.15:
            # the picture repeats frames (24 fps material in a 30 fps file, say): drop the repeats and play the unique
            # frames at the cadence the picture really has, so type over it does not judder
            real = max(12.0, round(p["fps"] * (1 - st)))
            real = 24.0 if abs(real - 24) <= 3 else real
            vf = f"mpdecimate,setpts=N/{real:g}/TB,{vf}"
            rate = ["-r", f"{real:g}"]
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{p['start']:.3f}", "-t", f"{p['length']:.3f}", "-i", media_arg(Path(p["path"])),
                    "-vf", vf, *rate, "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", media_arg(out)])
    return out


def freeze(p: dict, out: Path, length: float = 5.0) -> Path:
    """A freeze frame of the pick's middle, held for `length` seconds at 30 fps."""
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        png = out.with_suffix(".png")
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{p['start'] + p['length'] / 2:.3f}", "-i", media_arg(Path(p["path"])), "-frames:v", "1",
                    "-vf", "scale=1080:-2:flags=lanczos", media_arg(png)])
        ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", f"{length:.2f}", "-i", media_arg(png), "-c:v", "libx264",
                    "-crf", "12", "-pix_fmt", "yuv420p", media_arg(out)])
    return out


PLAN = [  # (item, slot, role, seed): one seeded pick per slot, no clip twice in the gate
    ("p83r2_premium_9x16", "plate", "lifestyle", 83201),  # 83101 re-picked on review: a face rose under the type ("p83r2_premium_4x5", "plate", "lifestyle", 83102),
    ("p83r2_path_offer_9x16", "plate", "product", 83103), ("p83r2_path_he_4x5", "plate", "hebrew", 83104),
    ("p83r2_matte_9x16", "fill", "calm", 83105), # the knockout (matte B) reveals the item's own calm fill: no separate plate (83106 and 83206 found nothing even) ("p83r2_matte_faces_9x16", "fill", "calm", 83107),
    ("p83r2_callout_9x16", "still", "still", 83108), ("p83r2_callout_9x16", "moving", "moving", 83109),
    ("p83r2_handdrawn_9x16", "plate", "lifestyle", 83110), ("p83r2_data_9x16", "plate", "calm", 83211),  # 83111 re-picked: busy behind the numbers
    ("p83r2_data_cee_4x5", "plate", "calm", 83212),  # 83112 re-picked: a cut to a face behind the ring
    ("p83r2_ui_9x16", "plate", "lifestyle", 83113),
]
FALLBACK = {"calm": ["product", "lifestyle"], "still": ["product"], "product": ["lifestyle"], "lifestyle": ["product"], "moving": ["lifestyle"], "hebrew": []}


def pick_all(stage: Path, length: float = 5.0) -> dict:
    """Every pick of the plan (cached in stage/picks.json, so a rerun renders the same clips)."""
    path = stage / "picks.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if all(slot in out.get(item, {}) for item, slot, _r, _s in PLAN):  # `_rejected` lists clips turned down on review
        return out
    lib, cache = library(), {}
    used = {p["id"] for k, slots in out.items() if not k.startswith("_") for p in slots.values()} | set(out.get("_rejected", {}).get("ids", []))
    used |= {re.sub(r"\d*_[0-9a-f]{6}$", "", u) for u in used}
    for item, slot, role, seed in PLAN:
        if slot in out.get(item, {}):
            continue
        p = None
        for r in [role, *FALLBACK[role]]:
            try:
                p = pick(seed, r, length, used, lib, cache, face_rule=FACE_RULE[role], asked=role)
                if r != role:
                    p["role_asked"] = role
                break
            except RuntimeError:
                continue
        if p is None:
            raise RuntimeError(f"{item} {slot}: nothing in the library passed for {role}")
        out.setdefault(item, {})[slot] = p
        print(item, slot, role, p["id"], p["start"], p["shot"], p["measure"], flush=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
