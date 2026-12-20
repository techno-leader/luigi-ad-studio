"""Moves on a clip (B7.3): keyed scale, position, rotation and opacity with Luigi's eases, as Premiere keys.

A move is written on an EDL event or cutaway as

    "move": {"keys": [{"at": 0, "scale": 100}, {"at": 1.5, "scale": 115, "position": [0.5, 0.45], "ease": "out_cubic"}]}

`at` is seconds from the clip's start on the timeline (snapped to frames). Each property moves between the keys that
carry it; a key's `ease` shapes the stretch that arrives at that key, for every property the key carries (default
linear). Units: scale in percent of the clip's fit to the frame (100 is the cover fit), position in fractions of the
frame (0.5, 0.5 is the centre: where the clip's centre sits), rotation in degrees clockwise, opacity in percent.

Premiere's keys are linear, or bezier with handles. A segment whose ease is a cubic bezier becomes two keys with
handles (`handles`): written only where the probe row for bezier keys is a pass. Any other ease, and every ease when
that row is not a pass, is baked (`bake`): linear keys on the frame grid, as few as hold the curve within the
tolerance of `adobe/mapping.json` at every frame. `value_at` is the one evaluation both the XML and the reference
render use, so the two agree by construction.

`covered` says whether the moved picture still covers the whole frame of the conformed copy at every frame: a move
that shows past that edge would show, on the originals, picture the reference does not have.
"""
from __future__ import annotations

import math

from ..edit.contract import CapabilityError
from ..edit.motion import eases as EA

PROPS = ("scale", "position", "rotation", "opacity")
DEFAULT = {"scale": 100.0, "position": (0.5, 0.5), "rotation": 0.0, "opacity": 100.0}


def _value(prop: str, v, where: str):
    if prop == "position":
        if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in v):
            raise CapabilityError(f"deliver: {where}: position is [x, y] in fractions of the frame")
        return (float(v[0]), float(v[1]))
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise CapabilityError(f"deliver: {where}: {prop} must be a number")
    v = float(v)
    if prop == "scale" and not 0 < v <= 1000:
        raise CapabilityError(f"deliver: {where}: scale is a percent above 0, at most 1000")
    if prop == "opacity" and not 0 <= v <= 100:
        raise CapabilityError(f"deliver: {where}: opacity is a percent from 0 to 100")
    return v


def parse(move, dur_f: int, fps: float, where: str) -> dict:
    """{prop: [(frame, value, ease)]} for the properties the move carries, keys in time order. `ease` is the resolved
    ease (eases.canonical) of the stretch arriving at that key; the first key's is never used."""
    if not isinstance(move, dict) or not isinstance(move.get("keys"), list) or not move["keys"]:
        raise CapabilityError(f"deliver: {where}: move needs keys, a list of {{at, scale/position/rotation/opacity, ease}}")
    out: dict = {}
    seen: dict = {}
    for n, k in enumerate(move["keys"]):
        w = f"{where} move key {n + 1}"
        if not isinstance(k, dict) or "at" not in k:
            raise CapabilityError(f"deliver: {w} needs at (seconds from the clip's start)")
        bad = set(k) - set(PROPS) - {"at", "ease"}
        if bad:
            raise CapabilityError(f"deliver: {w}: unknown {', '.join(sorted(bad))} (keys carry {', '.join(PROPS)}, at and ease)")
        at = k["at"]
        if isinstance(at, bool) or not isinstance(at, (int, float)):
            raise CapabilityError(f"deliver: {w}: at must be seconds")
        f = int(round(float(at) * fps))
        if not 0 <= f <= dur_f:
            raise CapabilityError(f"deliver: {w}: at {float(at):g} s is outside the clip (0 to {dur_f / fps:.2f} s)")
        ease = EA.canonical(k.get("ease", "linear"))
        for p in PROPS:
            if p in k:
                if f in seen.setdefault(p, set()):
                    raise CapabilityError(f"deliver: {w}: two {p} keys at frame {f}")
                seen[p].add(f)
                out.setdefault(p, []).append((f, _value(p, k[p], w), ease))
    if not out:
        raise CapabilityError(f"deliver: {where}: the move's keys set none of {', '.join(PROPS)}")
    return {p: sorted(v, key=lambda t: t[0]) for p, v in out.items()}


def _lerp(a, b, t):
    if isinstance(a, tuple):
        return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))
    return a + (b - a) * t


def value_at(keys: list, f: float, fps: float):
    """A property's value at timeline frame f of the clip (a float frame is allowed): held before the first key and
    after the last, eased between."""
    if f <= keys[0][0]:
        return keys[0][1]
    for (f0, v0, _e0), (f1, v1, e1) in zip(keys, keys[1:], strict=False):
        if f <= f1:
            u = (f - f0) / (f1 - f0)
            return _lerp(v0, v1, EA.curve(e1, u, (f1 - f0) / fps))
    return keys[-1][1]


def values_at(tracks: dict, f: float, fps: float) -> dict:
    """Every property at frame f, the ones the move does not carry at their defaults."""
    return {p: (value_at(tracks[p], f, fps) if p in tracks else DEFAULT[p]) for p in PROPS}


def is_bezier(ease: dict) -> bool:
    return ease.get("kind") == "bezier"


def handles(ease: dict, f0: int, f1: int, v0, v1) -> tuple:
    """The bezier handles of one segment as Premiere's keys hold them: (out handle of the first key, in handle of the
    second), each (frames, value change) relative to its own key. A CSS cubic-bezier (x1, y1, x2, y2) over T frames
    and a change D puts the first handle at (x1 T, y1 D) and the second at ((x2 - 1) T, (y2 - 1) D)."""
    if not is_bezier(ease):
        raise ValueError("handles: the ease is not a cubic bezier")
    x1, y1, x2, y2 = ease["p"]
    t = f1 - f0
    if isinstance(v0, tuple):
        d = tuple(b - a for a, b in zip(v0, v1, strict=True))
        return (x1 * t, tuple(y1 * x for x in d)), ((x2 - 1) * t, tuple((y2 - 1) * x for x in d))
    d = v1 - v0
    return (x1 * t, y1 * d), ((x2 - 1) * t, (y2 - 1) * d)


def _dist(prop: str, a, b, size: tuple[int, int]) -> float:
    if prop == "position":
        return math.hypot((a[0] - b[0]) * size[0], (a[1] - b[1]) * size[1])
    return abs(a - b)


def tolerance(prop: str, tol: dict) -> float:
    return float(tol["position_px" if prop == "position" else prop])


def bake(prop: str, keys: list, fps: float, tol: dict, size: tuple[int, int]) -> list[tuple[int, object]]:
    """Linear keys on the frame grid that hold the eased curve within the tolerance at every frame: every written key
    stays, and between two of them a key goes in only where a straight line no longer holds. A linear segment needs
    none; a hold (steps) is kept by keys on the frames either side of each step."""
    lim = tolerance(prop, tol)
    out: list = []
    for (f0, _v0, _e0), (f1, _v1, _e1) in zip(keys, keys[1:], strict=False):
        vals = {f: value_at(keys, f, fps) for f in range(f0, f1 + 1)}
        a = f0
        if not out:
            out.append((f0, vals[f0]))
        while a < f1:
            b = a + 1
            while b < f1:  # grow the straight stretch while every frame inside it stays within the tolerance
                c = b + 1
                if all(_dist(prop, _lerp(vals[a], vals[c], (g - a) / (c - a)), vals[g], size) <= lim for g in range(a + 1, c)):
                    b = c
                else:
                    break
            out.append((b, vals[b]))
            a = b
    if len(keys) == 1:
        out = [(keys[0][0], keys[0][1])]
    return out


def bake_error(prop: str, keys: list, baked: list, fps: float, size: tuple[int, int]) -> float:
    """The furthest the baked keys sit from the curve at any frame between the first key and the last."""
    worst = 0.0
    for (a, va), (b, vb) in zip(baked, baked[1:], strict=False):
        for g in range(a, b + 1):
            worst = max(worst, _dist(prop, _lerp(va, vb, (g - a) / (b - a) if b > a else 0.0), value_at(keys, g, fps), size))
    return worst


def matrix(v: dict, w: int, h: int, fit: float = 1.0) -> tuple:
    """The 2x3 map from a picture's pixel (its own frame, w x h, centre at its middle) to the sequence frame, for
    values `v` (values_at): scaled by fit x scale/100 about the picture's centre, turned clockwise by rotation, and
    its centre moved to position. Returned as (a, b, c, d, e, f): x' = a x + b y + c, y' = d x + e y + f."""
    s = fit * v["scale"] / 100.0
    r = math.radians(v["rotation"])
    cs, sn = math.cos(r) * s, math.sin(r) * s
    px, py = v["position"][0] * w, v["position"][1] * h
    cx, cy = w / 2.0, h / 2.0
    return (cs, -sn, px - cs * cx + sn * cy, sn, cs, py - sn * cx - cs * cy)


def inverse(m: tuple) -> tuple:
    a, b, c, d, e, f = m
    det = a * e - b * d
    if abs(det) < 1e-12:
        raise ValueError("the move scales the picture to nothing")
    ia, ib, id_, ie = e / det, -b / det, -d / det, a / det
    return (ia, ib, -(ia * c + ib * f), id_, ie, -(id_ * c + ie * f))


def covered(tracks: dict, dur_f: int, w: int, h: int, fps: float) -> int | None:
    """None when the moved picture (the conformed copy, w x h) covers the whole sequence frame at every frame of the
    clip, else the first frame where it does not."""
    for f in range(0, max(1, dur_f)):
        inv = inverse(matrix(values_at(tracks, f, fps), w, h))
        for (x, y) in ((0.0, 0.0), (w, 0.0), (0.0, h), (w, h)):
            sx = inv[0] * x + inv[1] * y + inv[2]
            sy = inv[3] * x + inv[4] * y + inv[5]
            if sx < -1e-6 or sy < -1e-6 or sx > w + 1e-6 or sy > h + 1e-6:
                return f
    return None


def summary(tracks: dict) -> dict:
    """What a manifest records of a move: per property its keys as written in the EDL (frame, value) and the eases."""
    out = {}
    for p, ks in tracks.items():
        out[p] = [{"frame": f, "value": list(v) if isinstance(v, tuple) else v, **({"ease": e} if i else {})} for i, (f, v, e) in enumerate(ks)]
    return out
