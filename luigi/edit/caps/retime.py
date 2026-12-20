"""time: when and where. Retimes a clip (constant speed, eased speed ramps keyed to the beat, freeze-frame holds), makes
the in-between frames a slow section needs, and reframes it to another aspect with a virtual camera that follows the
subject without jitter. One pass: output frame -> source time -> frame (real or in-between) -> crop -> encode.

Time map. Everything is keyed in OUTPUT time, the time the viewer and the music share:
    speed   constant speed when there are no keys (0.5 = half speed)
    keys    [{"at": 1.2, "speed": 0.25, "ease": "smooth"}, ...]: speed reaches each key's value at its time, eased from
            the previous key (smooth = smoothstep, linear, hold = a step). "at" may be seconds, "beat:N" or "bar:N"
            (1-based; fractions fall between beats, so "beat:4.5" is the off-beat), resolved on the beats of the
            `music` input (laid from music_start) or, without one, the clip's own audio (beats capability, Beat This!)
    holds   [{"at": "bar:3", "seconds": 0.6}]: the picture freezes on whatever frame is showing at that moment
Source time advances by the integral of speed and stops during holds; the output ends at the clip's end or `duration`.

In-between frames (`interp`): rife (RIFE 4.25, Practical-RIFE, MIT, in the ML environment), blend (cross-dissolve,
no model) or nearest (repeat; a stutter on purpose). Fast sections skip frames (no synthetic motion blur).

Reframe (`aspect` 9:16, 4:5, 1:1 or 16:9): a crop the full height (or width) of the source, moved by a virtual camera:
    target   the main face (eye line) when there is one, else the saliency focus point (faces, subject motion, contrast)
    per shot (shots capability; the camera cuts with the picture), `camera` auto picks:
      lock   when the target's range over the shot fits inside the crop, the camera does not move at all
      follow else a dead zone (the camera ignores the target until it leaves the middle `deadzone` of the crop), then a
             Whittaker smoother (`smooth` seconds) and a speed limit (`max_speed` crop widths per second)
    a vertical crop puts the eye line `headroom` of the way down the frame.

Pixels come from the source itself (`pixels` "original", through ingest's own device transform, so a 4K clip reframes
sharp) or from ingest's proxy. Audio: the music when given (from music_start, faded out), the clip's sound when the
time map is plain speed 1, else none.

Outputs: time.mp4, timemap.json (per output frame: output time, source time, kind, crop), curve.png (speed and
source time over output time, beats, keys and holds), strip.jpg, and for a reframe reframe_sheet.jpg (source frames
with the crop drawn, and the result) and path.png (the camera against the raw target).
Metrics: output frames and length, source span, in-between share, speed range, holds, beats used; for a reframe the
lock share, jitter (RMS of the crop centre's second difference, px per frame squared), top camera speed and the share
of frames whose main face is wholly inside the crop.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...media import ffmpeg
from ...resources.packs import checkpoint as active_checkpoint
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import Writer
from ..workers import call, frame_list, ingested, sub
from .colour import font, label
from .ingest import apple_log_lut, chain, choose_transform, proxy_size

RIFE = "hzwer/Practical-RIFE-v4.25"
CHECKPOINT = {"name": "rife-v4.25-flownet.pkl", "url": "https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.25.pkl",
              "sha256": "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2"}
INTERP = ("rife", "blend", "nearest")
EASES = ("smooth", "linear", "hold")
ASPECTS = {"9:16": (9, 16), "4:5": (4, 5), "1:1": (1, 1), "16:9": (16, 9)}
SIZES = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080), "16:9": (1920, 1080)}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff", ".ogg"}


# --------------------------------------------------------------------------- the time map
def resolve(at, beats: dict | None) -> float:
    """A key time in output seconds: a number, "beat:N" or "bar:N" (1-based, fractional between beats)."""
    if isinstance(at, (int, float)):
        return float(at)
    s = str(at).strip()
    kind, _, n = s.partition(":")
    if kind not in ("beat", "bar") or not n:
        raise CapabilityError(f"time: key time {at!r} must be seconds, beat:N or bar:N")
    if not beats:
        raise CapabilityError(f"time: {at!r} needs beats (a music input, or a clip with music)")
    seq = beats["beats"] if kind == "beat" else beats["downbeats"]
    try:
        x = float(n) - 1
    except ValueError as e:
        raise CapabilityError(f"time: bad beat number in {at!r}") from e
    if not seq or not 0 <= x <= len(seq) - 1:
        raise CapabilityError(f"time: {at!r} is outside the {len(seq)} {kind}s found")
    i = min(int(math.floor(x)), len(seq) - 2) if len(seq) > 1 else 0
    f = x - i
    return float(seq[i] + f * (seq[i + 1] - seq[i])) if len(seq) > 1 else float(seq[0])


def ease(u: float, kind: str) -> float:
    u = min(max(u, 0.0), 1.0)
    if kind == "hold":
        return 1.0 if u >= 1.0 else 0.0
    if kind == "linear":
        return u
    return u * u * (3 - 2 * u)


def speed_at(t: float, keys: list[dict], base: float) -> float:
    """Speed at output time t: keys are {t, speed, ease} sorted by t; constant base without keys."""
    if not keys:
        return base
    if t <= keys[0]["t"]:
        return keys[0]["speed"]
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        if t <= b["t"]:
            u = (t - a["t"]) / max(b["t"] - a["t"], 1e-9)
            return a["speed"] + (b["speed"] - a["speed"]) * ease(u, b.get("ease", "smooth"))
    return keys[-1]["speed"]


def time_map(fps: float, start: float, end: float, keys: list[dict], base: float, holds: list[tuple[float, float]],
             duration: float | None = None, substeps: int = 8) -> list[dict]:
    """Per output frame: {t, src, speed, hold}. Source time starts at `start` and advances by the integral of speed
    (trapezoid over substeps), paused inside holds; frames stop when the source passes `end` or t passes duration."""
    out: list[dict] = []
    tau, k = start, 0
    dt = 1.0 / fps
    limit = 100000
    def inside(x):
        return any(h0 - 1e-9 <= x < h0 + hs - 1e-9 for h0, hs in holds)

    while k < limit:
        t = k * dt
        held = inside(t)
        out.append({"t": round(t, 6), "src": round(tau, 6), "speed": round(0.0 if held else speed_at(t, keys, base), 4), "hold": held})
        if duration is not None and t + dt > duration + 1e-9:
            break
        for i in range(substeps):  # advance tau over [t, t + dt], skipping the parts inside holds
            a, b = t + i * dt / substeps, t + (i + 1) * dt / substeps
            if inside((a + b) / 2):
                continue
            tau += (speed_at(a, keys, base) + speed_at(b, keys, base)) / 2 * (b - a)
        k += 1
        if tau > end + 1e-9:
            break
    return out


def frame_plan(tmap: list[dict], start: float, src_fps: float, n_src: int, mode: str, snap: float = 0.02, out_fps: float = 0) -> list[dict]:
    """What each output frame is made of: {"kind": "src", "i"} or {"kind": "mix", "i", "j", "f"} (f quantised to 1/64).
    Where the source advances a whole number of frames per output frame (1x at the same rate, 2x, a hold), the nearest
    real frame is used: after a ramp the phase is fractional, and synthesising every 1x frame would only soften it."""
    plan = []
    for m in tmap:
        x = min(max((m["src"] - start) * src_fps, 0.0), n_src - 1)
        i = int(math.floor(x))
        f = x - i
        step = m["speed"] * src_fps / out_fps if out_fps else 0.0
        steady = m["hold"] or (step >= 0.98 and abs(step - round(step)) < 0.02)
        if mode == "nearest" or steady:
            plan.append({"kind": "src", "i": min(int(round(x)), n_src - 1)})
        elif f < snap or i >= n_src - 1:
            plan.append({"kind": "src", "i": min(int(round(x)) if mode == "nearest" else i, n_src - 1)})
        elif f > 1 - snap:
            plan.append({"kind": "src", "i": i + 1})
        else:
            plan.append({"kind": "mix", "i": i, "j": i + 1, "f": round(round(f * 64) / 64, 4)})
    return plan


# --------------------------------------------------------------------------- the virtual camera
def crop_size(w: int, h: int, aspect: tuple[int, int]) -> tuple[float, float, str]:
    """(crop width, crop height, axis it moves on) for the largest crop of that aspect in a w x h frame."""
    a = aspect[0] / aspect[1]
    if w / h > a:
        return h * a, float(h), "x"
    return float(w), w / a, "y"


def whittaker(y: np.ndarray, lam: float, w: np.ndarray | None = None) -> np.ndarray:
    """Whittaker-Eilers smoother (second differences): argmin sum w (z - y)^2 + lam sum (D2 z)^2. Dense solve, short
    sequences only (one shot's analysis frames)."""
    n = len(y)
    if n < 4 or lam <= 0:
        return np.asarray(y, np.float64).copy()
    d = np.diff(np.eye(n), 2, axis=0)
    ww = np.diag(np.ones(n) if w is None else np.asarray(w, np.float64))
    return np.linalg.solve(ww + lam * d.T @ d, ww @ np.asarray(y, np.float64))


def deadzone(y: np.ndarray, half: float) -> np.ndarray:
    """The target the camera aims at: held still until the raw target leaves +-half of it, then dragged along."""
    out = np.empty(len(y))
    c = float(np.median(y[: max(1, min(len(y), 5))]))
    for i, v in enumerate(y):
        if v > c + half:
            c = v - half
        elif v < c - half:
            c = v + half
        out[i] = c
    return out


def speed_limit(y: np.ndarray, vmax: float) -> np.ndarray:
    """No step larger than vmax, both ways (forward then backward, so the limit does not drag the path late)."""
    z = np.asarray(y, np.float64).copy()
    for _ in range(2):
        for i in range(1, len(z)):
            z[i] = z[i - 1] + np.clip(z[i] - z[i - 1], -vmax, vmax)
        for i in range(len(z) - 2, -1, -1):
            z[i] = z[i + 1] + np.clip(z[i] - z[i + 1], -vmax, vmax)
    return z


def camera_path(target: np.ndarray, shot_id: np.ndarray, extent: float, crop: float, rate: float, params: dict) -> tuple[np.ndarray, list[str]]:
    """Crop centres (pixels, on the moving axis) per analysis frame, and the mode per shot. target: wanted centres."""
    lo, hi = crop / 2, extent - crop / 2
    out = np.empty(len(target))
    modes = []
    for s in np.unique(shot_id):
        idx = np.nonzero(shot_id == s)[0]
        y = np.clip(target[idx], lo, hi)
        p5, p95 = (np.percentile(y, [5, 95]) if len(y) > 2 else (y.min(), y.max()))
        margin = float(params["deadzone"]) * crop
        fits = p95 - p5 <= crop - 2 * margin - 1e-6
        if params.get("camera", "auto") == "lock" or (params.get("camera", "auto") == "auto" and fits) or hi - lo < 1:
            out[idx] = np.clip((p5 + p95) / 2, lo, hi)
            modes.append("lock")
            continue
        z = deadzone(y, margin)
        lam = (max(float(params["smooth"]), 0.05) * rate) ** 4 / 16
        z = whittaker(z, lam)
        z = speed_limit(z, float(params["max_speed"]) * crop / rate)
        out[idx] = np.clip(z, lo, hi)
        modes.append("follow")
    return out, modes


def _norm(a: np.ndarray) -> np.ndarray:
    lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99.5))
    return np.clip((a - lo) / (hi - lo), 0, 1) if hi - lo > 1e-9 else np.zeros_like(a)


def interest(rgb: np.ndarray, sal: np.ndarray | None, long: int = 96) -> np.ndarray:
    """Where the picture's subject is, for framing (grid `long` cells on the long side): local colourfulness (Hasler and
    Suesstrunk's opponent channels, so a printed label beats a plain wall or cream text), edge density, and the
    saliency map with its borders tapered (the spectral-residual cue fires on frame edges)."""
    from .. import imgops as ops

    h, w = rgb.shape[:2]
    gw, gh = (long, max(8, round(long * h / w))) if w >= h else (max(8, round(long * w / h)), long)
    a = np.asarray(Image.fromarray(np.asarray(rgb, np.uint8)).resize((gw, gh), Image.BILINEAR), np.float32) / 255
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    mr, my = ops.box(rg, 2), ops.box(yb, 2)
    col = np.sqrt(np.maximum(ops.box(rg * rg, 2) - mr * mr, 0) + np.maximum(ops.box(yb * yb, 2) - my * my, 0)) + 0.3 * np.hypot(mr, my)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    gy, gx = np.gradient(lum)
    edge = ops.box(np.hypot(gx, gy), 2)
    m = 0.45 * _norm(col) + 0.25 * _norm(edge)
    if sal is not None:
        m = m + 0.30 * _norm(np.asarray(Image.fromarray(np.asarray(sal, np.float32)).resize((gw, gh), Image.BILINEAR)))
    yy, xx = np.mgrid[0:gh, 0:gw]
    taper = np.clip(np.minimum.reduce([xx, gw - 1 - xx]) / (0.06 * gw), 0, 1) * np.clip(np.minimum.reduce([yy, gh - 1 - yy]) / (0.06 * gh), 0, 1)
    return (m * (0.25 + 0.75 * taper)).astype(np.float32)


def best_window(profile: np.ndarray, frac: float, temp: float = 0.04) -> tuple[float, float]:
    """(centre as a fraction of the axis, share of the profile's mass inside) of the window `frac` of the axis wide that
    holds the most mass; a soft argmax, so two near-equal maxima do not make the camera flip between them."""
    n = len(profile)
    k = max(1, min(n, int(round(frac * n))))
    c = np.concatenate([[0.0], np.cumsum(profile)])
    sums = c[k:] - c[:-k]
    wgt = np.exp((sums - sums.max()) / max(temp * sums.max(), 1e-9))
    i = float((wgt * np.arange(len(sums))).sum() / wgt.sum())
    return (i + k / 2) / n, float(sums.max() / max(c[-1], 1e-9))


def targets(frames_doc: list[dict], maps: list[np.ndarray], follow: str, w: int, h: int, axis: str, crop_w: float, crop_h: float,
            headroom: float, sal_doc: list[dict] | None = None) -> tuple[np.ndarray, list[bool]]:
    """The wanted crop centre on the moving axis per analysis frame, and whether a face led it. A face (the largest) leads
    when there is one; otherwise the window holding the most interest (follow auto), or the saliency focus point (follow
    saliency)."""
    out, led = [], []
    for k, (f, m) in enumerate(zip(frames_doc, maps, strict=True)):
        face = max(f["faces"], key=lambda q: q["box"][2] * q["box"][3]) if f["faces"] and follow in ("auto", "faces") else None
        if face is not None:
            x, y, bw, bh = face["box"]
            c = (x + bw / 2) * w if axis == "x" else (y + 0.4 * bh) * h + crop_h * (0.5 - headroom)
        elif follow == "saliency" and sal_doc is not None:
            c = sal_doc[k]["x"] * w if axis == "x" else sal_doc[k]["y"] * h
        elif follow == "faces":
            c = w / 2 if axis == "x" else h * 0.4 + crop_h * (0.5 - headroom)
        else:
            prof = m.sum(axis=0) if axis == "x" else m.sum(axis=1)
            c = best_window(prof, crop_w / w if axis == "x" else crop_h / h)[0] * (w if axis == "x" else h)
        out.append(c)
        led.append(face is not None)
    return np.asarray(out, np.float64), led


# --------------------------------------------------------------------------- split and stacked frames (P7)
def seams(frames: list[np.ndarray], axis: str, thr: float = 0.07, share: float = 0.45, persist: float = 0.5) -> list[float]:
    """Straight pane borders of a split or stacked frame (a 2-up, a 3x3 grid) as fractions of the axis: lines across
    the frame where the picture changes abruptly (a gutter or a hard pane edge) on at least `share` of their length, in
    at least `persist` of the frames. axis x finds vertical borders (x positions), y horizontal ones. Image content
    rarely holds a straight full-length edge that does not move, so this stays quiet on ordinary shots."""
    hits = []
    for f in frames:
        lum = np.asarray(f, np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) / 255
        if axis == "y":
            lum = lum.T
        g = np.abs(np.diff(lum, axis=1))  # change across each column boundary
        col = (g > thr).mean(axis=0)
        n = len(col)
        cand = [i for i in range(int(0.08 * n), int(0.92 * n)) if col[i] >= share and col[i] >= col[max(0, i - 2):i + 3].max()]
        hits.append(set(cand))
    if not hits:
        return []
    n = np.asarray(frames[0]).shape[1 if axis == "x" else 0] - 1
    count = np.zeros(n + 1)
    wob = max(2, int(0.012 * n))  # a border may wobble or slide a little between frames (animated tiles)
    for h in hits:
        mark = np.zeros(n + 1)
        for i in h:
            mark[max(0, i - wob):i + wob + 1] = 1
        count += mark
    good = np.nonzero(count >= persist * len(hits))[0]
    out, run = [], []
    for i in good:
        if run and i - run[-1] > 3:
            out.append(float(np.mean(run)))
            run = []
        run.append(i)
    if run:
        out.append(float(np.mean(run)))
    merged: list[float] = []
    for v in sorted(x / n for x in out):
        if merged and v - merged[-1] < 0.04:  # a gutter's two edges are one border
            merged[-1] = (merged[-1] + v) / 2
        else:
            merged.append(v)
    return [round(v, 4) for v in merged]


LAYOUT = (1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4)


def panes(xs: list[float], ys: list[float], min_size: float = 0.15, tol: float = 0.02) -> tuple[list[float], list[float]] | None:
    """Pane edges on both axes (0 and 1 included) when the borders make a layout: borders on the fractions designers use
    (halves, thirds, quarters, within tol), at least two of them or one at the half (a 2-up), panes of at least min_size.
    A lone horizon on a third is a composition, not a split. None otherwise."""
    xs = [v for v in xs if any(abs(v - f) <= tol for f in LAYOUT)]
    ys = [v for v in ys if any(abs(v - f) <= tol for f in LAYOUT)]
    if len(xs) + len(ys) < 2 and not any(abs(v - 0.5) <= tol for v in xs + ys):
        return None
    ex, ey = [0.0, *xs, 1.0], [0.0, *ys, 1.0]
    for e in (ex, ey):
        while len(e) > 2 and any(q - p_ < min_size for p_, q in zip(e, e[1:], strict=False)):  # a sub-split inside one pane
            k = next(i for i in range(1, len(e)) if e[i] - e[i - 1] < min_size)
            del e[k if k < len(e) - 1 else k - 1]
    return (ex, ey) if len(ex) + len(ey) > 4 else None


def pane_blocks(ex: list[float], ey: list[float], fw: int, fh: int, aspect: tuple[int, int], max_cut: float = 0.18) -> list[tuple[float, float, float, float, float]]:
    """Every block of whole panes (contiguous columns x rows) that reaches the output aspect by trimming at most max_cut
    of its width or height (evenly, at the block's outer edges, never at an inner border): (x0, y0, w, h, cut) in
    pixels. The crop then never stops on a seam or keeps a sliver of the next pane."""
    a = aspect[0] / aspect[1]
    out = []
    for i0 in range(len(ex) - 1):
        for i1 in range(i0 + 1, len(ex)):
            for j0 in range(len(ey) - 1):
                for j1 in range(j0 + 1, len(ey)):
                    x0, x1, y0, y1 = ex[i0] * fw, ex[i1] * fw, ey[j0] * fh, ey[j1] * fh
                    w, h = x1 - x0, y1 - y0
                    if w / h > a:
                        nw, nh, cut = h * a, h, 1 - h * a / w
                    else:
                        nw, nh, cut = w, w / a, 1 - (w / a) / h
                    if cut <= max_cut:
                        out.append((x0 + (w - nw) / 2, y0 + (h - nh) / 2, nw, nh, cut))
    return out


def pane_cut_share(crops: list[tuple[float, float, float, float]], ex: list[float], ey: list[float], fw: int, fh: int, keep: float = 0.8) -> float:
    """Share of frames whose crop cuts through a pane: keeps more than 2% but under `keep` of it on either axis (a sliver
    of the next pane past a seam, or half a tile)."""
    bad = 0
    for x0, y0, w, h in crops:
        cut = False
        for e, lo, hi, size in ((ex, x0, x0 + w, fw), (ey, y0, y0 + h, fh)):
            for a, b in zip(e, e[1:], strict=False):
                pa, pb = a * size, b * size
                inside = max(0.0, min(hi, pb) - max(lo, pa)) / max(pb - pa, 1e-6)
                if 0.02 < inside < keep:
                    cut = True
        bad += int(cut)
    return bad / max(len(crops), 1)


# --------------------------------------------------------------------------- targets (P7): follow a named matte
def mask_centre(m: np.ndarray, axis: str) -> tuple[float, tuple[float, float, float, float]] | None:
    """(centre on the moving axis as a fraction, bbox x0, y0, x1, y1 as fractions) of a mask, None when empty."""
    ys, xs = np.nonzero(m)
    if len(xs) < 4:
        return None
    h, w = m.shape
    c = float(np.average(xs)) / w if axis == "x" else float(np.average(ys)) / h
    return c, (xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h)


def land(cam: np.ndarray, times: np.ndarray, goal: np.ndarray, t_end: float, seconds: float, ok: np.ndarray) -> np.ndarray:
    """Ease the camera onto the target over the last `seconds` before t_end (smoothstep), so the move lands on it."""
    out = cam.copy()
    sel = np.nonzero((times > t_end - seconds) & (times <= t_end + 1e-6) & ok)[0]
    if len(sel) == 0:
        return out
    k_end = sel[-1]
    for k in sel:
        u = float(np.clip((times[k] - (t_end - seconds)) / max(seconds, 1e-6), 0, 1))
        u = u * u * (3 - 2 * u)
        out[k] = cam[k] + (goal[k_end] - cam[k]) * u
    return out


# --------------------------------------------------------------------------- pictures
def plot_curve(tmap: list[dict], beats: list[float], keys: list[dict], holds: list[tuple[float, float]], out: Path, w: int = 900, h: int = 340) -> Path:
    im = Image.new("RGB", (w, h), (18, 18, 18))
    d = ImageDraw.Draw(im)
    t = np.array([m["t"] for m in tmap])
    sp = np.array([m["speed"] for m in tmap])
    src = np.array([m["src"] for m in tmap])
    T = max(float(t[-1]), 1e-6)
    smax = max(1.0, float(sp.max()) * 1.1)
    L, R, top, bot = 50, w - 50, 36, h - 34

    def X(v):
        return L + (R - L) * v / T

    for h0, hs in holds:
        d.rectangle([X(h0), top, X(min(h0 + hs, T)), bot], fill=(60, 40, 70))
    for b in beats:
        if 0 <= b <= T:
            d.line([X(b), bot - 8, X(b), bot], fill=(120, 120, 120))
    for k in keys:
        if 0 <= k["t"] <= T:
            d.line([X(k["t"]), top, X(k["t"]), bot], fill=(70, 90, 70))
    d.line([L, bot, R, bot], fill=(90, 90, 90))
    yy = bot - (bot - top) * (1.0 / smax)
    d.line([L, yy, R, yy], fill=(55, 55, 55))
    d.text((6, yy - 7), "1x", fill=(140, 140, 140), font=font(12))
    pts = [(X(a), bot - (bot - top) * (b / smax)) for a, b in zip(t, sp, strict=True)]
    d.line(pts, fill=(255, 170, 60), width=3)
    s0, s1 = float(src.min()), max(float(src.max()), float(src.min()) + 1e-6)
    pts = [(X(a), bot - (bot - top) * (b - s0) / (s1 - s0)) for a, b in zip(t, src, strict=True)]
    d.line(pts, fill=(80, 190, 255), width=2)
    d.text((L, 8), f"speed (orange, 0 to {smax:.1f}x)   source time (blue, {s0:.2f} to {s1:.2f} s)   beats (ticks)   keys (green)   holds (purple)",
           fill=(220, 220, 220), font=font(13))
    d.text((L, bot + 8), f"output time 0 to {T:.2f} s", fill=(160, 160, 160), font=font(12))
    im.save(out)
    return out


def plot_path(times: np.ndarray, raw: np.ndarray, cam: np.ndarray, extent: float, crop: float, cuts: list[float], out: Path, w: int = 900, h: int = 300) -> Path:
    im = Image.new("RGB", (w, h), (18, 18, 18))
    d = ImageDraw.Draw(im)
    L, R, top, bot = 50, w - 20, 30, h - 30
    T = max(float(times[-1]), 1e-6)

    def X(v):
        return L + (R - L) * v / T

    def Y(v):
        return top + (bot - top) * v / extent

    d.rectangle([L, top, R, bot], outline=(70, 70, 70))
    for c in cuts:
        d.line([X(c), top, X(c), bot], fill=(90, 60, 60))
    band = [(X(a), Y(c - crop / 2)) for a, c in zip(times, cam, strict=True)] + [(X(a), Y(c + crop / 2)) for a, c in zip(times[::-1], cam[::-1], strict=True)]
    d.polygon(band, fill=(35, 55, 75))
    d.line([(X(a), Y(b)) for a, b in zip(times, raw, strict=True)], fill=(255, 120, 80), width=1)
    d.line([(X(a), Y(b)) for a, b in zip(times, cam, strict=True)], fill=(120, 220, 255), width=3)
    d.text((L, 6), "camera centre (blue) and its crop (band) against the raw target (orange); cuts in red; across = position in the frame", fill=(220, 220, 220), font=font(12))
    im.save(out)
    return out


# --------------------------------------------------------------------------- the capability
@register
class Time(Capability):
    name = "time"
    version = "1.1"
    summary = "Retime: speed, eased beat-keyed ramps with RIFE in-betweens, freeze holds; reframe with a smoothed virtual camera that follows a face, the interest, a named target, or whole panes of a split frame"
    optional = ("music", "target", "target2")
    defaults = {"start": 0.0, "end": None, "fps": 0, "speed": 1.0, "keys": [], "holds": [], "duration": None, "interp": "rife", "rife_scale": 1.0,
                "aspect": None, "size": None, "follow": "auto", "camera": "auto", "deadzone": 0.12, "smooth": 1.2, "max_speed": 0.5, "headroom": 0.36,
                "pixels": "original", "audio": "auto", "music_start": 0.0, "crf": 16, "strip": 6, "ingest": {},
                # P7: split frames, named targets, and the interest gate for footage without a face
                "panes": "auto", "target": None, "land_s": 0.6, "target_fps": 10, "interest_min": 0.8, "interest_floor": 0.5}
    backends = (*B.ML_LOCAL, B.LOCAL)

    def check(self, p):
        if p["interp"] not in INTERP:
            raise CapabilityError(f"time: interp must be one of {', '.join(INTERP)}")
        if p["aspect"] is not None and p["aspect"] not in ASPECTS:
            raise CapabilityError(f"time: aspect must be one of {', '.join(ASPECTS)} or null")
        if p["follow"] not in ("auto", "faces", "saliency"):
            raise CapabilityError("time: follow must be auto, faces or saliency")
        if p["camera"] not in ("auto", "lock", "follow"):
            raise CapabilityError("time: camera must be auto, lock or follow")
        if p["pixels"] not in ("original", "proxy") or p["audio"] not in ("auto", "none", "music", "source"):
            raise CapabilityError("time: pixels must be original or proxy; audio auto, none, music or source")
        for k, lo, hi in (("speed", 0.02, 16), ("fps", 0, 120), ("rife_scale", 0.25, 1), ("deadzone", 0, 0.45), ("smooth", 0, 10), ("max_speed", 0.01, 10),
                          ("headroom", 0.1, 0.6), ("crf", 0, 51), ("strip", 0, 12), ("start", 0, 1e6), ("music_start", 0, 1e6)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"time: {k} must be {lo} to {hi}")
        if float(p["rife_scale"]) not in (0.25, 0.5, 1.0):
            raise CapabilityError("time: rife_scale must be 0.25, 0.5 or 1")
        if not isinstance(p["keys"], list) or not isinstance(p["holds"], list):
            raise CapabilityError("time: keys and holds must be lists")
        for k in p["keys"]:
            if not isinstance(k, dict) or "at" not in k or "speed" not in k or not 0.02 <= float(k["speed"]) <= 16:
                raise CapabilityError("time: each key needs at and a speed 0.02 to 16")
            if k.get("ease", "smooth") not in EASES:
                raise CapabilityError(f"time: ease must be one of {', '.join(EASES)}")
        for hd in p["holds"]:
            if not isinstance(hd, dict) or "at" not in hd or not 0 < float(hd.get("seconds", 0)) <= 30:
                raise CapabilityError("time: each hold needs at and seconds (above 0, at most 30)")
        if p["size"] is not None and (len(p["size"]) != 2 or not all(16 <= int(v) <= 4096 for v in p["size"])):
            raise CapabilityError("time: size must be [width, height], each 16 to 4096")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("time: end must be after start")
        if p["panes"] not in ("auto", "off"):
            raise CapabilityError("time: panes is auto (detect split or stacked frames and crop whole panes) or off")
        tg = p["target"]
        segs = [] if tg is None else (tg if isinstance(tg, list) else [tg])
        for sg in segs:
            if not isinstance(sg, dict) or not (("prompt" in sg) ^ ("input" in sg)):
                raise CapabilityError("time: each target segment needs a prompt (matte runs on it) or an input (target or target2)")
            if "input" in sg and sg["input"] not in ("target", "target2"):
                raise CapabilityError("time: a target input is target or target2")
            if float(sg.get("to", 1e9)) <= float(sg.get("from", 0)):
                raise CapabilityError("time: a target segment's to must be after its from")
        if segs and p["aspect"] is None:
            raise CapabilityError("time: a target needs an aspect (it drives the reframe)")
        for k, lo, hi in (("land_s", 0, 5), ("target_fps", 1, 30), ("interest_min", 0, 1), ("interest_floor", 0, 1)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"time: {k} must be {lo} to {hi}")
        if p["duration"] is not None and not 0 < float(p["duration"]) <= 600:
            raise CapabilityError("time: duration must be above 0 and at most 600 seconds")

    def needs_beats(self, p) -> bool:
        return any(isinstance(x.get("at"), str) for x in p["keys"] + p["holds"])

    def models(self, backend, params):
        from ..registry import get

        m = ["ffmpeg", "luigi/frame-blend"]
        if params["interp"] == "rife" and backend.device:
            m.append(RIFE)
        if self.needs_beats(params):
            m += get("beats").models(backend, get("beats").validate({}))
        if params["aspect"] is not None:
            m.append("luigi/virtual-camera")
            if backend.device:
                m += get("saliency").models(backend, get("saliency").validate({}))
            tg = params.get("target")
            if tg and any("prompt" in sg for sg in (tg if isinstance(tg, list) else [tg])):
                m += get("matte").models(backend, get("matte").validate({}))
        return sorted(set(m))

    # ---- beats
    def _beats(self, inputs, params, backend, work) -> dict | None:
        if not self.needs_beats(params):
            return None
        if not backend.device:
            raise CapabilityError("time: beat keys need the ML environment (beats capability); give seconds on the local backend")
        src = inputs.get("music", inputs["src"])
        if src.suffix.lower() in AUDIO_EXT:  # beats reads ingest, which needs a picture: carry the audio on a black frame
            carrier = work / "music_carrier.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1", "-i", media_arg(src), "-map", "0:v", "-map", "1:a",
                        "-shortest", "-c:v", "libx264", "-c:a", "aac", "-b:a", "192k", "-fflags", "+bitexact", "-flags:v", "+bitexact",
                        "-flags:a", "+bitexact", media_arg(carrier)])
            src = carrier
        r = sub("beats", src, work, {}, backend)
        doc = json.loads(Path(r.files["beats"]).read_text(encoding="utf-8"))
        off = float(params["music_start"]) if "music" in inputs else float(params["start"])
        return {"beats": [b - off for b in doc["beats"] if b >= off], "downbeats": [b - off for b in doc["downbeats"] if b >= off],
                "bpm": doc.get("bpm", 0.0), "music": doc.get("music", False), "source": "music" if "music" in inputs else "clip"}

    # ---- source frames
    def _frames(self, src: Path, info: dict, params: dict, ing, start: float, end: float, fps: float, folder: Path) -> tuple[list[Path], tuple[int, int]]:
        folder.mkdir(parents=True, exist_ok=True)
        if params["pixels"] == "proxy":
            meta = json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))
            w, h = meta["proxy_size"]
            vf = f"fps={fps:g}"
            path = Path(ing.files["proxy"])
        else:
            transform, _ = choose_transform(info, json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))["transform"])
            w, h = proxy_size(info, 3840)
            lut = apple_log_lut(folder.parent / "apple_log_to_709.cube") if transform == "apple_log" else None
            vf = f"fps={fps:g}," + chain(transform, info, w, h, lut)
            path = src
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start + 1.0 / fps:.3f}", "-i", media_arg(path), "-vf", vf,
                    "-q:v", "2", media_arg(folder / "f%05d.jpg")])
        frames = sorted(folder.glob("f*.jpg"))
        if not frames:
            raise CapabilityError("time: no frames extracted (check start and end against the clip)")
        return frames, (w, h)

    def execute(self, inputs, params, backend, work):
        src = inputs["src"]
        ing = ingested(src, work, params["ingest"])
        meta = json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))
        info = meta["probe"]
        src_fps = float(meta.get("fps") or 30)
        dur = float(meta.get("duration") or 0)
        start = float(params["start"])
        end = min(float(params["end"]) if params["end"] is not None else dur, dur) - 1.0 / src_fps
        if end <= start:
            raise CapabilityError("time: the clip is shorter than start")
        out_fps = float(params["fps"]) or src_fps
        notes: list[str] = []
        if params["interp"] == "rife" and not backend.device:
            raise CapabilityError("time: interp rife needs the ML environment (choose blend or nearest on the local backend)")
        if params["aspect"] is not None and not backend.device:
            raise CapabilityError("time: a reframe needs the ML environment (faces, saliency)")

        beats = self._beats(inputs, params, backend, work)
        keys = sorted(({"t": resolve(k["at"], beats), "speed": float(k["speed"]), "ease": k.get("ease", "smooth"), "at": k["at"]} for k in params["keys"]),
                      key=lambda k: k["t"])
        holds = sorted((resolve(hd["at"], beats), float(hd["seconds"])) for hd in params["holds"])
        tmap = time_map(out_fps, start, end, keys, float(params["speed"]), holds, None if params["duration"] is None else float(params["duration"]))
        frames, (fw, fh) = self._frames(src, info, params, ing, start, end, src_fps, work / "src")
        plan = frame_plan(tmap, start, src_fps, len(frames), params["interp"], out_fps=out_fps)
        mixes = sorted({(p["i"], p["j"], p["f"]) for p in plan if p["kind"] == "mix"})
        st: dict = {}
        interp_dir = work / "interp"
        if mixes and params["interp"] == "rife":
            interp_dir.mkdir()
            ck = active_checkpoint(CHECKPOINT)
            ckpt = Path(ck["path"])
            if not ckpt.is_file():
                raise CapabilityError(f"time: RIFE weights missing at {ckpt} (luigi edit fetch-weights)")
            pairs = [{"a": f"src/{frames[i].name}", "b": f"src/{frames[j].name}", "t": f, "out": f"interp/m{i:05d}_{round(f * 64):02d}.jpg"} for i, j, f in mixes]
            st = call("time", "interp_rife.py", {"pairs": pairs, "checkpoint": str(ckpt), "sha256": ck["sha256"], "device": backend.device,
                                                 "scale": float(params["rife_scale"])}, work)

        # ---- reframe path
        aspect = ASPECTS.get(params["aspect"]) if params["aspect"] else None
        crops = None
        rf: dict = {}
        if aspect is not None:
            crops, rf = self._reframe(src, work, params, backend, ing, tmap, fw, fh, aspect, files_dir=work, inputs=inputs)
        ow, oh = (int(params["size"][0]), int(params["size"][1])) if params["size"] else (SIZES[params["aspect"]] if aspect else (fw, fh))
        ow, oh = ow // 2 * 2, oh // 2 * 2

        # ---- compose
        silent = work / "video.mp4"
        cache: dict = {}

        def img(i):
            if i not in cache:
                if len(cache) > 4:
                    cache.pop(next(iter(cache)))
                cache[i] = Image.open(frames[i]).convert("RGB")
            return cache[i]

        kept = {}
        keep = set(np.linspace(0, len(plan) - 1, max(1, int(params["strip"]))).round().astype(int)) if params["strip"] else set()
        with Writer(silent, ow, oh, out_fps, crf=int(params["crf"])) as wr:
            for k, p in enumerate(plan):
                if p["kind"] == "src":
                    im = img(p["i"])
                elif params["interp"] == "rife":
                    im = Image.open(interp_dir / f"m{p['i']:05d}_{round(p['f'] * 64):02d}.jpg").convert("RGB")
                else:
                    im = Image.blend(img(p["i"]), img(p["j"]), float(p["f"]))
                if crops is not None:
                    x0, y0, cw, ch = crops[k]
                    out = im.resize((ow, oh), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
                else:
                    out = im if im.size == (ow, oh) else im.resize((ow, oh), Image.LANCZOS)
                a = np.asarray(out)
                wr.write(a)
                if k in keep:
                    kept[k] = a
        files = {"timemap": work / "timemap.json", "curve": work / "curve.png"}
        files["video"] = self._audio(silent, inputs, params, tmap, start, work / "time.mp4", notes)
        silent.unlink(missing_ok=True)
        doc = [{**m, **p, **({"crop": [round(v, 2) for v in crops[i]]} if crops is not None else {})} for i, (m, p) in enumerate(zip(tmap, plan, strict=True))]
        files["timemap"].write_text(json.dumps({"fps": out_fps, "src_fps": src_fps, "keys": keys, "holds": holds, "beats": beats, "frames": doc}, indent=1), encoding="utf-8")
        plot_curve(tmap, beats["beats"] if beats else [], keys, holds, files["curve"])
        if kept:
            files["strip"] = work / "strip.jpg"
            th = 400
            row = [label(np.asarray(Image.fromarray(kept[k]).resize((round(th * kept[k].shape[1] / kept[k].shape[0]), th), Image.LANCZOS)),
                         f"{tmap[k]['t']:.2f}s  src {tmap[k]['src']:.2f}  {('hold' if tmap[k]['hold'] else format(tmap[k]['speed'], 'g') + 'x')}", 0.55)
                   for k in sorted(kept)]
            Image.fromarray(np.concatenate(row, axis=1)).save(files["strip"], quality=88)
        files.update({k: v for k, v in rf.pop("_files", {}).items()})
        n_mix = sum(1 for p in plan if p["kind"] == "mix")
        sp = [m["speed"] for m in tmap if not m["hold"]]
        m = {"frames": len(tmap), "fps": out_fps, "seconds": round(len(tmap) / out_fps, 3), "src_start": round(tmap[0]["src"], 3), "src_end": round(tmap[-1]["src"], 3),
             "interp": params["interp"], "inbetween_frames": n_mix, "inbetween_share": round(n_mix / max(len(plan), 1), 3), "speed_min": min(sp) if sp else 0.0,
             "speed_max": max(sp) if sp else 0.0, "hold_frames": sum(1 for m_ in tmap if m_["hold"]), "keys": [{"at": k["at"], "t": round(k["t"], 3), "speed": k["speed"]} for k in keys],
             "beats_source": beats["source"] if beats else None, "bpm": beats["bpm"] if beats else None, "size": [ow, oh],
             **{k: st[k] for k in ("device", "per_frame_s", "peak_gpu_mb") if k in st}, **rf}
        if params["interp"] == "blend" and n_mix:
            notes.append("blend in-betweens double the image where things move; use rife for slow motion")
        if any(s > 1.5 for s in sp):
            notes.append("fast sections skip frames (no synthetic motion blur)")
        ok = True
        if aspect is not None and rf.get("face_inside_share") is not None and rf["face_inside_share"] < 0.9:
            ok = False
            notes.append(f"the main face is cut by the crop on {1 - rf['face_inside_share']:.0%} of frames")
        if aspect is not None:
            ok_rf, rf_notes = self._reframe_qc(rf, params)
            ok = ok and ok_rf
            notes += rf_notes
        return Output(files=files, metrics=m, qc={"ok": ok, "notes": notes})

    def _audio(self, silent: Path, inputs, params, tmap, start: float, out: Path, notes: list[str]) -> Path:
        n = len(tmap)
        fps = 1.0 / max(tmap[1]["t"] - tmap[0]["t"], 1e-6) if n > 1 else 30.0
        length = n / fps
        mode = params["audio"]
        plain = all(abs(m["speed"] - 1) < 1e-6 and not m["hold"] for m in tmap)
        if mode == "auto":
            mode = "music" if "music" in inputs else ("source" if plain else "none")
        if mode == "source" and not plain:
            notes.append("source audio with a changed time map would drift: dropped")
            mode = "none"
        if mode == "source" and not ffmpeg.probe(inputs["src"]).get("has_audio"):
            mode = "none"
        if mode == "none":
            silent.replace(out)
            return out
        if mode == "music":
            if "music" not in inputs:
                raise CapabilityError("time: audio music needs a music input")
            a_src, a_off = inputs["music"], float(params["music_start"])
        else:
            a_src, a_off = inputs["src"], start
        fade = min(0.5, length / 4)
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(silent), "-ss", f"{a_off:.3f}", "-i", media_arg(a_src), "-map", "0:v:0", "-map", "1:a:0",
                    "-t", f"{length:.3f}", "-af", f"afade=t=out:st={max(length - fade, 0):.3f}:d={fade:.3f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", media_arg(out)])
        return out

    @staticmethod
    def _reframe_qc(rf: dict, params: dict) -> tuple[bool, list[str]]:
        """P7 gates that work without a person: the interest the crop keeps (frames no face leads), whole panes on a split
        frame, and a named target inside the crop and landed on."""
        ok, notes = True, []
        if rf.get("target_frames"):
            if rf["target_kept"] < 0.8:
                ok = False
                notes.append(f"the crop keeps {rf['target_kept']:.0%} of the target on average (gate 80%)")
            for ld in rf.get("landings", []):
                if ld["error"] is not None and ld["error"] > 0.15:
                    ok = False
                    notes.append(f"the camera ends {ld['error']:.0%} of the crop off the target at {ld['t']:.2f} s (land)")
        elif rf.get("face_led_share", 0) < 0.5:
            lo, fl = float(params["interest_min"]), float(params["interest_floor"])
            if rf["interest_kept"] < lo or rf["interest_kept_min"] < fl:
                ok = False
                notes.append(f"no face leads: the crop keeps {rf['interest_kept']:.0%} of the best window's interest on average "
                             f"(min {rf['interest_kept_min']:.0%}; gate {lo:.0%} mean, {fl:.0%} min)")
        if rf.get("panes"):
            if rf["pane_cut_share"] > 0.1:
                ok = False
                notes.append(f"split frame: the crop cuts through a pane on {rf['pane_cut_share']:.0%} of frames")
            grids = ", ".join(str(len(q["x"]) - 1) + "x" + str(len(q["y"]) - 1) for q in rf["panes"])
            notes.append(f"split frame detected in {len(rf['panes'])} shot(s) ({grids} panes): "
                         + ("one block of whole panes per shot" if rf.get("pane_mode") else "panes off: the crop was not aligned to them"))
        return ok, notes

    def _targets(self, src, work, params, backend, inputs, times: np.ndarray, fw: int, fh: int, axis: str) -> dict | None:
        """Per analysis frame: the active target segment, its mask centre on the moving axis (pixels) and bbox, from the
        target inputs (matte videos, white = target) or a matte run on the segment's prompt (low rate, analysis size)."""
        tg = params["target"]
        if not tg:
            return None
        segs = tg if isinstance(tg, list) else [tg]
        from ..videoio import Layer, to_alpha

        n = len(times)
        centre, box, seg_of, small = np.full(n, np.nan), [None] * n, np.full(n, -1), [None] * n
        src_fps = 1.0 / max(float(np.median(np.diff(times))), 1e-6) if n > 1 else 10.0
        long = 960
        mw, mh = (long, round(long * fh / fw)) if fw >= fh else (round(long * fw / fh), long)
        mw, mh = mw // 2 * 2, mh // 2 * 2
        for j, sg in enumerate(segs):
            a, b = float(sg.get("from", 0.0)), float(sg.get("to", 1e9))
            idx = np.nonzero((times >= a - 1e-6) & (times < b))[0]
            if len(idx) == 0:
                continue
            if "input" in sg:
                if sg["input"] not in inputs:
                    raise CapabilityError(f"time: target segment {j + 1} names input {sg['input']}, which was not given")
                path, t0, fps = inputs[sg["input"]], 0.0, src_fps
            else:
                tf = int(params["target_fps"])
                mr = sub("matte", src, work, {"objects": [{"prompt": sg["prompt"]}], "start": round(float(times[idx[0]]), 3),
                                               "end": round(float(times[idx[-1]]) + 1.0 / tf, 3), "fps": tf, "width": mw, "height": mh,
                                               "cutout": False, "qc": False, "strip": 0, "temporal": False, "foreground": False}, backend)
                path, t0, fps = Path(mr.files["mask"]), float(times[idx[0]]), float(tf)
            lay = Layer(path, mw, mh, fps)
            try:
                for k in idx:
                    lay.frame(max(0, int(round((times[k] - t0) * fps))))
                    m = to_alpha(lay.cur, lay.has_alpha) > 0.5
                    got = mask_centre(m, axis)
                    seg_of[k] = j
                    if got is not None:
                        centre[k] = got[0] * (fw if axis == "x" else fh)
                        box[k] = got[1]
                        small[k] = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((96, max(8, round(96 * mh / mw))), Image.BILINEAR)) > 127
            finally:
                lay.close()
        return {"segs": segs, "centre": centre, "box": box, "seg": seg_of, "mask": small}

    @staticmethod
    def _p7_metrics(crops, tmap, times, tgt, landings, pane_of, cuts, pane_mode, fw, fh, axis) -> dict:
        sl, n_all = 0.0, 0
        for sid, (ex, ey) in pane_of.items():
            cr = [c for m, c in zip(tmap, crops, strict=True) if int(np.searchsorted(np.asarray(cuts), m["src"], side="right")) == sid]
            sl += pane_cut_share(cr, ex, ey, fw, fh) * len(cr)
            n_all += len(cr)
        out: dict = {"panes": [{"shot": sid + 1, "x": ex, "y": ey} for sid, (ex, ey) in sorted(pane_of.items())] or None, "pane_mode": bool(pane_mode),
                     "pane_cut_share": round(sl / max(len(crops), 1), 3)}
        if tgt is None:
            return out
        kept, seen = [], 0
        for m, (x0, y0, w_, h_) in zip(tmap, crops, strict=True):
            k = int(np.argmin(np.abs(times - m["src"])))
            mk = tgt["mask"][k]
            if mk is None or not mk.any():
                continue
            seen += 1
            gh, gw = mk.shape
            kept.append(float(mk[int(y0 / fh * gh):int(np.ceil((y0 + h_) / fh * gh)), int(x0 / fw * gw):int(np.ceil((x0 + w_) / fw * gw))].sum()) / float(mk.sum()))
        lands = []
        for ld in landings:
            if ld.get("t") is None:
                lands.append({"segment": ld["segment"], "t": None, "error": None})
                continue
            j = int(np.argmin([abs(m["src"] - ld["t"]) for m in tmap]))
            x0, y0, w_, h_ = crops[j]
            c, L = (x0 + w_ / 2, w_) if axis == "x" else (y0 + h_ / 2, h_)
            lands.append({"segment": ld["segment"], "t": ld["t"], "error": round(abs(c - float(tgt["centre"][ld["k"]])) / L, 3)})
        out.update(target_frames=seen, target_kept=round(float(np.mean(kept)), 3) if kept else None,
                   target_kept_min=round(float(np.min(kept)), 3) if kept else None, landings=lands,
                   target_segments=[{k: v for k, v in sg.items()} for sg in tgt["segs"]])
        return out

    def _reframe(self, src, work, params, backend, ing, tmap, fw, fh, aspect, files_dir, inputs=None):
        frames_a, times_a = frame_list(ing)
        ip = {"ingest": params["ingest"]}
        sr = sub("saliency", src, work, ip, backend)
        sal = json.loads(Path(sr.files["saliency"]).read_text(encoding="utf-8"))["frames"]
        smaps = np.load(sr.files["maps"])["maps"]
        fdoc = json.loads(Path(sub("faces", src, work, ip, backend).files["faces"]).read_text(encoding="utf-8"))["frames"]
        shots = json.loads(Path(sub("shots", src, work, ip, backend).files["shots"]).read_text(encoding="utf-8"))["shots"]
        cw, ch, axis = crop_size(fw, fh, aspect)
        extent, crop = (fw, cw) if axis == "x" else (fh, ch)
        times = np.asarray(times_a, np.float64)
        cuts = [float(s["start_s"]) for s in shots[1:]]
        shot_id = np.searchsorted(np.asarray(cuts), times, side="right")
        maps = [interest(np.asarray(Image.open(fp).convert("RGB")), smaps[i] if i < len(smaps) else None) for i, fp in enumerate(frames_a)]
        raw, led = targets(fdoc, maps, params["follow"], fw, fh, axis, cw, ch, float(params["headroom"]), sal)
        rate = 1.0 / max(float(np.median(np.diff(times))), 1e-6) if len(times) > 1 else 10.0
        tgt = self._targets(src, work, params, backend, inputs or {}, times, fw, fh, axis)
        if tgt is not None:  # P7: a named target leads instead of the largest face
            has = ~np.isnan(tgt["centre"])
            raw = np.where(has, tgt["centre"], raw)
            led = [bool(v) and not h for v, h in zip(led, has, strict=True)]
        cam, modes = camera_path(raw, shot_id, extent, crop, rate, params)
        landings = []
        if tgt is not None:
            for j, sg in enumerate(tgt["segs"]):
                if not sg.get("land"):
                    continue
                sel = np.nonzero((tgt["seg"] == j) & ~np.isnan(tgt["centre"]))[0]
                if len(sel) == 0:
                    landings.append({"segment": j + 1, "t": None, "error": None})
                    continue
                t_end = float(times[sel[-1]])
                sid = shot_id[sel[-1]]
                same = shot_id == sid
                cam = np.where(same, land(cam, times, np.clip(raw, crop / 2, extent - crop / 2), t_end, float(params["land_s"]), same), cam)
                landings.append({"segment": j + 1, "t": round(t_end, 3), "k": int(sel[-1])})
                modes[list(np.unique(shot_id)).index(sid)] = "land"
        # P7: a split or stacked frame (2-up, grid): crop whole panes, one block per shot, never on a seam
        # detected per shot (a grid's layout changes at its cuts), and even with panes off, so the sliver check still runs
        pane_of: dict[int, tuple[list[float], list[float]]] = {}
        block_of: dict[int, tuple[float, float, float, float]] = {}
        for sid in np.unique(shot_id):
            ks = np.nonzero(shot_id == sid)[0]
            pick = ks[np.linspace(0, len(ks) - 1, min(8, len(ks))).round().astype(int)]
            pn_s = panes(seams([np.asarray(Image.open(frames_a[i]).convert("RGB")) for i in pick], "x"),
                         seams([np.asarray(Image.open(frames_a[i]).convert("RGB")) for i in pick], "y")) if len(ks) >= 3 else None
            if pn_s is None:
                continue
            pane_of[int(sid)] = pn_s
            blocks = pane_blocks(pn_s[0], pn_s[1], fw, fh, aspect) if params["panes"] == "auto" and tgt is None else []
            if not blocks:
                continue

            def kept(bk, ks=ks):
                x0, y0, w_, h_, _ = bk
                tot = 0.0
                for k in ks:
                    mp = maps[k]
                    gh, gw = mp.shape
                    tot += mp[int(y0 / fh * gh):int((y0 + h_) / fh * gh), int(x0 / fw * gw):int((x0 + w_) / fw * gw)].sum() / max(mp.sum(), 1e-9)
                return tot / len(ks)
            block_of[int(sid)] = max(blocks, key=lambda bk: (round(kept(bk), 2), bk[2] * bk[3]))[:4]
            modes[list(np.unique(shot_id)).index(sid)] = "panes"
        pane_mode = bool(block_of)
        # per output frame: the camera at its source time, never interpolated across a cut
        crops, centres = [], []
        for m in tmap:
            tau = m["src"]
            sid = int(np.searchsorted(np.asarray(cuts), tau, side="right"))
            idx = np.nonzero(shot_id == sid)[0]
            if len(idx) == 0:
                idx = np.arange(len(times))
            if int(shot_id[idx[0]]) in block_of:
                bx = block_of[int(shot_id[idx[0]])]
                centres.append(bx[0] + bx[2] / 2 if axis == "x" else bx[1] + bx[3] / 2)
                crops.append(bx)
                continue
            c = float(np.interp(tau, times[idx], cam[idx]))
            centres.append(c)
            crops.append((c - cw / 2, 0.0, cw, ch) if axis == "x" else (0.0, c - ch / 2, cw, ch))
        cen = np.asarray(centres)
        sids = np.searchsorted(np.asarray(cuts), [m["src"] for m in tmap], side="right")
        same = sids[1:] == sids[:-1]  # camera moves measured inside shots (the jump at a cut is the cut)
        d1 = np.diff(cen)
        d2 = np.diff(cen, 2)
        same2 = same[1:] & same[:-1]
        jitter = float(np.sqrt(np.mean(d2[same2] ** 2))) if same2.any() else 0.0
        fps = 1.0 / max(tmap[1]["t"] - tmap[0]["t"], 1e-6) if len(tmap) > 1 else 30.0
        vmax = float(np.abs(d1[same]).max() * fps) if same.any() else 0.0
        kept_share = []
        for m, (x0, y0, w_, h_) in zip(tmap, crops, strict=True):
            k = int(np.argmin(np.abs(times - m["src"])))
            mp = maps[k]
            prof = mp.sum(axis=0) if axis == "x" else mp.sum(axis=1)
            n = len(prof)
            a0, a1 = (x0 / fw, (x0 + w_) / fw) if axis == "x" else (y0 / fh, (y0 + h_) / fh)
            got = prof[int(round(a0 * n)):int(round(a1 * n))].sum()
            kept_share.append(got / max(best_window(prof, a1 - a0)[1] * prof.sum(), 1e-9))
        inside, counted = 0, 0
        for m, (x0, y0, w_, h_) in zip(tmap, crops, strict=True):
            k = int(np.argmin(np.abs(times - m["src"])))
            fc = fdoc[k]["faces"]
            if not fc:
                continue
            f = max(fc, key=lambda q: q["box"][2] * q["box"][3])
            bx, by, bw, bh = f["box"][0] * fw, f["box"][1] * fh, f["box"][2] * fw, f["box"][3] * fh
            counted += 1
            inside += int(bx >= x0 - 1 and bx + bw <= x0 + w_ + 1 and by >= y0 - 1 and by + bh <= y0 + h_ + 1)
        rows = []
        pick = np.linspace(0, len(tmap) - 1, 4).round().astype(int)
        for k in pick:
            i = int(np.argmin(np.abs(times - tmap[k]["src"])))
            im = Image.open(frames_a[i]).convert("RGB")
            s = im.width / fw
            d = ImageDraw.Draw(im)
            x0, y0, w_, h_ = crops[k]
            d.rectangle([x0 * s, y0 * s, (x0 + w_) * s, (y0 + h_) * s], outline=(255, 60, 60), width=3)
            px = raw[i] * s
            if axis == "x":
                d.line([px, 0, px, im.height], fill=(255, 200, 60), width=1)
            else:
                d.line([0, px, im.width, px], fill=(255, 200, 60), width=1)
            crop_im = im.crop((round(x0 * s), round(y0 * s), round((x0 + w_) * s), round((y0 + h_) * s)))
            rows.append((im, crop_im, tmap[k]["src"]))
        th = 320
        sheet_parts = []
        for im, cr, tau in rows:
            a = np.asarray(im.resize((round(th * im.width / im.height), th), Image.LANCZOS))
            b = np.asarray(cr.resize((round(th * cr.width / cr.height), th), Image.LANCZOS))
            sheet_parts.append(np.concatenate([label(a, f"source {tau:.2f}s", 0.7), np.full((th, 6, 3), 20, np.uint8), b, np.full((th, 18, 3), 20, np.uint8)], axis=1))
        sheet = np.concatenate([np.pad(p, ((0, 6), (0, max(q.shape[1] for q in sheet_parts) - p.shape[1]), (0, 0)), constant_values=20) for p in sheet_parts], axis=0)
        Image.fromarray(sheet).save(files_dir / "reframe_sheet.jpg", quality=88)
        plot_path(times, np.clip(raw, crop / 2, extent - crop / 2), cam, extent, crop, cuts, files_dir / "path.png")
        rf = {"aspect": params["aspect"], "axis": axis, "crop": [round(cw, 1), round(ch, 1)], "source_size": [fw, fh], "shot_modes": modes,
              "lock_share": round(modes.count("lock") / max(len(modes), 1), 3), "jitter_px": round(jitter, 4), "camera_max_px_s": round(vmax, 1),
              "face_led_share": round(sum(led) / max(len(led), 1), 3), "face_inside_share": round(inside / counted, 3) if counted else None,
              "interest_kept": round(min(1.0, float(np.mean(kept_share))), 3), "interest_kept_min": round(min(1.0, float(np.min(kept_share))), 3),
              **self._p7_metrics(crops, tmap, times, tgt, landings, pane_of, cuts, pane_mode, fw, fh, axis),
              "_files": {"reframe_sheet": files_dir / "reframe_sheet.jpg", "path": files_dir / "path.png"}}
        return crops, rf

