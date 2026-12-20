"""B6.2 Local observations of picture and sound: Luigi samples motion and listens, instead of trusting a still frame.

`measure` decodes a clip once at a low rate (4 frames a second at 64 px, mono 8 kHz) and keeps, per sample: mean
brightness, motion (mean absolute difference from the sample before) and sharpness (gradient energy); per 0.1 s of
sound: the level in dB. Everything runs with ffmpeg and numpy on this Mac; nothing leaves it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..media import ffmpeg
from ..safety import media_arg

STEP_S, SIDE, WIN_S, SR = 0.25, 64, 0.1, 8000
VERSION = 3  # 2: a peak per window of sound (a file-wide peak marked every line of a take as clipping); 3: text burned into the
#              picture, and a blank band (a creator's own edit that letterboxes the picture over a flat colour)
TEXT_STEP_S = 2.0      # burned-in text is looked for every 2 s


def measure(path, has_video: bool = True, has_audio: bool = True) -> dict:
    out: dict = {"v": VERSION, "step_s": STEP_S, "luma": [], "motion": [], "sharp": [], "audio": None}
    if has_video:
        r = ffmpeg.run(["-loglevel", "error", "-i", media_arg(path), "-an", "-vf", f"fps={1 / STEP_S:g},scale={SIDE}:{SIDE},format=gray",
                        "-f", "rawvideo", "-"], timeout=900, check=False)
        n = len(r.stdout) // (SIDE * SIDE)
        if n:
            f = np.frombuffer(r.stdout[: n * SIDE * SIDE], np.uint8).reshape(n, SIDE, SIDE).astype(np.float32) / 255.0
            diff = np.concatenate([[0.0], np.abs(f[1:] - f[:-1]).mean(axis=(1, 2))]) if n > 1 else np.zeros(1)
            gx, gy = np.abs(np.diff(f, axis=2)).mean(axis=(1, 2)), np.abs(np.diff(f, axis=1)).mean(axis=(1, 2))
            out.update(luma=[round(float(x), 4) for x in f.mean(axis=(1, 2))], motion=[round(float(x), 4) for x in diff],
                       sharp=[round(float(x), 4) for x in gx + gy], band=[blank_band(x) for x in f])
    if has_video:
        out["text"] = screen_text(path)
    if has_audio:
        r = ffmpeg.run(["-loglevel", "error", "-i", media_arg(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], timeout=900, check=False)
        x = np.frombuffer(r.stdout[: len(r.stdout) // 4 * 4], np.float32)
        w = int(SR * WIN_S)
        if len(x) >= w:
            m = x[: len(x) // w * w].reshape(-1, w)
            rms = np.sqrt((m.astype(np.float64) ** 2).mean(axis=1))
            out["audio"] = {"win_s": WIN_S, "rms_db": [round(float(v), 1) for v in 20 * np.log10(np.maximum(rms, 1e-6))],
                            "peaks_db": [round(float(v), 1) for v in 20 * np.log10(np.maximum(np.abs(m).max(axis=1), 1e-6))],
                            "peak_db": round(float(20 * np.log10(max(float(np.abs(x).max()), 1e-6))), 1)}
    return out


def blank_band(frame: np.ndarray, flat: float = 0.008) -> float:
    """The share of the frame's height that is one flat white or black colour at its top or bottom, with a hard edge
    where the picture starts: a picture letterboxed over a blank strip in the source (it plays as a grey or white
    strip in a 9:16 cut). A plain wall or sky is not a band: it is neither pure white nor black, or it has no edge."""
    std, mean = frame.std(axis=1), frame.mean(axis=1)
    n = len(std)

    def run(order):
        k = 0
        for r in order:
            if std[r] < flat and abs(mean[r] - mean[order[0]]) < 0.01:
                k += 1
            else:
                break
        if k == 0 or k >= n:
            return 0.0
        m = mean[order[0]]
        hard = any(abs(mean[r] - m) > 0.08 or std[r] > 0.03 for r in order[k:k + 3])   # the edge may blend over a row
        return k / n if (m >= 0.85 or m <= 0.06) and hard else 0.0
    return round(max(run(list(range(n))), run(list(range(n - 1, -1, -1)))), 3)


def screen_text(path) -> dict | None:
    """Text already burned into the picture (a creator's own captions, a title card): where a caption-like band of
    text sits, sampled every TEXT_STEP_S. A band is a box the local detector (Grounding DINO, `detect`) calls
    subtitles that is wide and low (a strip of words), and it counts only where the same band comes back on at least
    three samples, so a patterned wall or a label is not taken for captions. None when the local ML environment is not
    here (then nothing is flagged, and the report says it was not looked for)."""
    import os

    if os.environ.get("LUIGI_PICTURE_ML", "on") == "off":
        return None
    try:
        from ..edit.contract import run
        from ..edit.text.scene import local_ml

        r = run("detect", {"src": path}, {"phrases": ["subtitles"], "fps": 1.0 / TEXT_STEP_S, "threshold": 0.3}, backend=local_ml())
    except Exception:  # noqa: BLE001 (no local ML here, or the detector failed: text is not looked for)
        return None
    return bands_from(json.loads(Path(r.files["detect"]).read_text(encoding="utf-8")))


def bands_from(doc: dict) -> dict:
    """The caption-like bands in a `detect` result (see screen_text)."""
    W, H = max(1, doc["size"][0]), max(1, doc["size"][1])
    bands = []
    for f in doc["frames"]:
        for b in f["boxes"]:
            x0, y0, x1, y1 = b["box"][0] / W, b["box"][1] / H, b["box"][2] / W, b["box"][3] / H
            if b["score"] >= 0.35 and 0.015 <= y1 - y0 <= 0.12 and x1 - x0 >= 0.2 and (x1 - x0) * W >= 2.5 * (y1 - y0) * H:
                bands.append((f["t"], round((y0 + y1) / 2, 3), [round(v, 3) for v in (x0, y0, x1, y1)]))
                break
    keep = [b for b in bands if sum(1 for o in bands if abs(o[1] - b[1]) <= 0.05) >= 3]
    return {"step_s": TEXT_STEP_S, "samples": len(doc["frames"]), "bands": [{"t": t, "box": box} for t, _, box in keep]}


def text_share(obs: dict | None, a_s: float, b_s: float) -> float | None:
    """The share of the samples between two source times on which text is burned into the picture (None: not looked for)."""
    tx = (obs or {}).get("text")
    if not tx:
        return None
    ts = [k * tx["step_s"] for k in range(tx["samples"]) if a_s - tx["step_s"] / 2 <= k * tx["step_s"] <= b_s + tx["step_s"] / 2]
    if not ts:
        return 0.0
    on = {round(b["t"], 2) for b in tx["bands"]}
    return round(sum(1 for t in ts if round(t, 2) in on) / len(ts), 3)


BAND_ROW = 0.12  # a sampled frame whose blank strip covers at least this share of its height counts as banded


def window(obs: dict | None, a_s: float, b_s: float) -> dict:
    """What was measured between two source times: the numbers the selection and the critic reason with."""
    if not obs:
        return {"measured": False}
    out: dict = {"measured": True}
    i, j = int(a_s / obs["step_s"]), max(int(a_s / obs["step_s"]) + 1, int(np.ceil(b_s / obs["step_s"])))
    lum, mot, shp = (np.array(obs.get(k, [])[i:j], np.float32) for k in ("luma", "motion", "sharp"))
    if len(lum):
        move = mot[1:] if len(mot) > 1 else mot
        out.update(brightness=round(float(lum.mean()), 3), motion=round(float(move.mean()), 4), sharpness=round(float(shp.mean()), 4),
                   black_share=round(float((lum < 0.06).mean()), 3), still_share=round(float((move < 0.002).mean()), 3))
        band = np.array(obs.get("band", [])[i:j], np.float32)
        if len(band):
            out["blank_band_share"] = round(float((band >= BAND_ROW).mean()), 3)
    au = obs.get("audio")
    if au:
        k, m = int(a_s / au["win_s"]), max(int(a_s / au["win_s"]) + 1, int(np.ceil(b_s / au["win_s"])))
        r = np.array(au["rms_db"][k:m], np.float32)
        if len(r):
            pk = au.get("peaks_db")
            out.update(level_db=round(float(np.median(r)), 1), sound_share=round(float((r > -45).mean()), 3),
                       peak_db=round(float(max(pk[k:m])), 1) if pk and pk[k:m] else au.get("peak_db"))
    share = text_share(obs, a_s, b_s)
    if share is not None:
        out["burned_text_share"] = share
    return out
