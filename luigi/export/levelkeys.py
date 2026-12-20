"""A gain curve as Volume keyframes on timeline frames (B7.4), and the measure of how far those keys sit from it.

The mix knows the music's gain at every moment (`sound` reports it as `music_gain`). A clip's level in Premiere can
only change at keys, and FCP7 XML places keys on whole frames. So the keys are made on the frame grid, and then
measured against the curve itself; when they do not hold the rules in `level_keys.json`, there are no keys and the
caller keeps the ducked stem, with the reason. Every figure of those rules is in the data file. dB figures become
ratios through `adobe/jsx.py` only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .adobe import jsx as J

RULES = Path(__file__).with_name("level_keys.json")
SCHEMA = "luigi.level_keys/1"
FIGURES = ("tolerance_db", "floor_below_music_db", "floor_window_ms", "brief_ms", "brief_tolerance_db", "brief_share", "fit_share")


def rules(path: str | Path | None = None) -> dict:
    p = Path(path) if path else RULES
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"level key rules: {p.name} cannot be read ({e})") from e
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError(f"level key rules: {p.name} is not a {SCHEMA} file")
    for k in FIGURES:
        v = d.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise ValueError(f"level key rules: {k} must be a number above 0")
    if d["fit_share"] > 1:
        raise ValueError("level key rules: fit_share is a share of the tolerance, at most 1")
    return d


def _floor(gain: np.ndarray, step: float, r: dict) -> np.ndarray:
    """The floor at every step: `floor_below_music_db` under the music's usual level (the median of its gain where it
    is not silent), or under the loudest level within `floor_window_ms` around that step when that is lower. So a
    level the music is held at (a deep duck) is judged against itself, and only a passage through low levels (a fade
    to or from silence) has its last few dB left uncounted."""
    loud = gain[gain > 0]
    if not len(loud):
        return np.zeros(len(gain))
    half = max(1, int(round(r["floor_window_ms"] / 2000 / step)))
    pad = np.pad(gain, half, mode="edge")
    local = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1).max(axis=1)
    return np.minimum(float(np.median(loud)), local) * J.gain_from_db(-r["floor_below_music_db"])


def _off(keyed: np.ndarray, real: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """How far apart two levels are, as a ratio at or above 1, after both are raised to the floor (silence all
    through: any difference at all is infinitely far)."""
    a, b = np.maximum(keyed, floor), np.maximum(real, floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.maximum(a / b, b / a)
    return np.where((a <= 0) & (b <= 0), 1.0, np.where((a <= 0) | (b <= 0), np.inf, off))


def measure(keys: list, gain, step: float, fps: float, frames: int, r: dict | None = None) -> dict:
    """`keys` [(timeline frame, gain)] against the curve `gain` (one value per `step` seconds from the film's start),
    over the film's `frames`. Returns the worst difference, the brief stretches let through, and `ok`."""
    r = r or rules()
    g = np.asarray(gain, np.float64)
    t = np.arange(len(g)) * step
    keep = t <= frames / fps + 1e-9
    g, t = g[keep], t[keep]
    if not len(g) or not keys:
        return {"ok": False, "why": "no gain curve or no keys", "worst_db": None, "worst_at_s": None, "brief": []}
    kf, kg = np.array([k[0] for k in keys], np.float64) / fps, np.array([k[1] for k in keys], np.float64)
    off = _off(np.interp(t, kf, kg), g, _floor(g, step, r))
    tol = J.gain_from_db(r["tolerance_db"])
    over = off > tol
    runs, i, n = [], 0, len(over)
    while i < n:
        if not over[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and over[j + 1]:
            j += 1
        runs.append({"at_s": round(float(t[i]), 4), "ms": round((j - i + 1) * step * 1000, 1), "db": round(J.db_from_gain(float(off[i:j + 1].max())), 2)})
        i = j + 1
    bad = [x for x in runs if x["ms"] > r["brief_ms"] or x["db"] > r["brief_tolerance_db"] or not np.isfinite(x["db"])]
    k = int(np.argmax(off))
    brief_ms = sum(x["ms"] for x in runs if x not in bad)
    budget = max(r["brief_ms"], r["brief_share"] * frames / fps * 1000)  # a time budget: the film's share, never under one brief stretch
    many = brief_ms > budget + 1e-6
    out = {"ok": not bad and not many, "worst_db": round(J.db_from_gain(float(off[k])), 2) if np.isfinite(off[k]) else None, "worst_at_s": round(float(t[k]), 4),
           "brief": [x for x in runs if x not in bad], "over": bad, "steps_over": int(over.sum()), "steps": int(n)}
    if many and not bad:
        out["why"] = (f"the music's level moves faster than keys on frames can follow for {brief_ms:.0f} ms in all, in {len(runs)} places "
                      f"(brief stretches over {r['tolerance_db']:g} dB are let through up to {budget:.0f} ms in this film, {r['brief_share'] * 100:g}% of it)")
    if bad:
        w = max(bad, key=lambda x: (x["db"] if np.isfinite(x["db"]) else 1e9, x["ms"]))
        out["why"] = (f"the music's level moves faster than keys on frames can follow: {w['db']:.1f} dB off for {w['ms']:.0f} ms at {w['at_s']:.2f} s "
                      f"(allowed: {r['tolerance_db']:g} dB, or up to {r['brief_tolerance_db']:g} dB for at most {r['brief_ms']:g} ms)")
    return out


def fit(gain, step: float, fps: float, frames: int, r: dict | None = None) -> dict:
    """The curve as few keys on timeline frames 0..frames, then measured (see `measure`). The result carries `keys`
    [(frame, gain)] whether or not they hold; the caller uses them only when `ok`."""
    r = r or rules()
    g = np.asarray(gain, np.float64)
    if len(g) < 2 or frames < 1 or fps <= 0 or step <= 0:
        return {"ok": False, "why": "no gain curve to make keys from", "keys": []}
    t = np.arange(len(g)) * step
    tf = np.arange(frames + 1) / fps
    vf = np.interp(tf, t, g)
    inside = t <= frames / fps + 1e-9
    floor = np.zeros(len(g))
    floor[inside] = _floor(g[inside], step, r)
    lim = J.gain_from_db(r["tolerance_db"] * r["fit_share"])
    keep, todo = {0, frames}, [(0, frames)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        i0, i1 = int(np.searchsorted(t, tf[a], "right")), int(np.searchsorted(t, tf[b], "left"))
        if i1 <= i0:
            continue
        line = vf[a] + (vf[b] - vf[a]) * (t[i0:i1] - tf[a]) / (tf[b] - tf[a])
        off = _off(line, g[i0:i1], floor[i0:i1])
        k = int(np.argmax(off))
        if off[k] > lim:
            f = min(b - 1, max(a + 1, int(round(t[i0 + k] * fps))))
            keep.add(f)
            todo += [(a, f), (f, b)]
    keys = [(int(f), round(float(vf[f]), 6)) for f in sorted(keep)]
    return {**measure(keys, g, step, fps, frames, r), "keys": keys, "rules": {k: r[k] for k in FIGURES}}
