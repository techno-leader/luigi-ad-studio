"""The per-letter system: entrances and exits per glyph, word, line or element, on the motion spec's eases, stagger
orders and film register (P8.1), shaping-aware because units come from HarfBuzz clusters in reading order.

A motion is a preset name or a dict:

    {"unit": "glyph",            glyph | word | line | element
     "each": "2f",               stagger between units (seconds or frames; "default" = the register's stagger)
     "order": "forward",         forward (reading order: right to left on a Hebrew line) | reverse | center | edges | random
     "dur": 0.5,                 seconds per unit (scaled by the register's dur_scale)
     "ease": "default",          any motion-spec ease: a name, [x1, y1, x2, y2], "back.out(1.7)", {"spring": {...}}
     "opacity_frac": 0.6,        opacity reaches full in this share of dur
     "from": {"opacity": 0, "x": 0, "y": 0.5, "scale": 1, "rotate": 0, "blur": 0, "spread": 0},
     "jitter": {"x": 0.4, "y": 0.4, "rotate": 25},   seeded per-unit random spread of the offsets (scatter)
     "mask": "line",             units rise from under their own line box (clipped), or null
     "seed": 7}

Offsets x and y are in em (the text size), so a letter rise reads the same at any size; rotate in degrees; blur in px on
a 1080-wide frame; spread adds tracking in em around the line's centre (letters close in as it eases to 0). An exit has
the same shape with "to" in place of "from" and ends at the element's out time.

Premium entrances (Ravindra's pick "premium entrance", calm and restrained, for premium skincare) are the first four
presets; they never overshoot and their durations are long, their offsets small.
"""
from __future__ import annotations

import math
import random

from ..contract import CapabilityError
from ..motion import eases as E
from ..motion import spec as S

PREMIUM = ("focus_settle", "mask_rise", "tracking_settle", "letter_fade")
PREMIUM_DEFAULT = "mask_rise"
ENTRANCES: dict[str, dict] = {
    "cut": {"unit": "element", "dur": 0.0, "from": {}},
    "fade": {"unit": "element", "dur": 0.35, "ease": "out_cubic", "from": {"opacity": 0}},
    # premium: calm, restrained reveals
    "focus_settle": {"unit": "line", "each": 0.16, "dur": 1.0, "ease": "out_quint", "opacity_frac": 0.7, "from": {"opacity": 0, "blur": 14, "scale": 1.025}},
    # round 1 pick (Ravindra, 26 Nov 2026): mask_rise is the premium default
    "mask_rise": {"unit": "line", "each": 0.12, "dur": 0.9, "ease": "out_quint", "from": {"y": 1.05}, "mask": "line"},
    "tracking_settle": {"unit": "glyph", "each": 0.0, "dur": 1.4, "ease": "out_quint", "opacity_frac": 0.55, "from": {"opacity": 0, "spread": 0.32, "blur": 4}},
    "letter_fade": {"unit": "glyph", "each": 0.035, "dur": 0.75, "ease": "out_quint", "opacity_frac": 0.8, "from": {"opacity": 0, "y": 0.1, "blur": 5}},
    # per-letter system (standard and bouncy films)
    "letter_rise": {"unit": "glyph", "each": "1.5f", "dur": 0.5, "ease": "default", "from": {"y": 1.0}, "mask": "line"},
    "letter_pop": {"unit": "glyph", "each": "1.5f", "dur": 0.42, "ease": "back.out(2.2)", "opacity_frac": 0.25, "from": {"opacity": 0, "scale": 0.15}},
    "letter_drop": {"unit": "glyph", "each": "2f", "dur": 0.6, "ease": {"spring": {"duration": 0.6, "bounce": 0.3}}, "opacity_frac": 0.2,
                    "from": {"opacity": 0, "y": -0.9, "rotate": -14}},
    "scatter": {"unit": "glyph", "order": "random", "each": "1f", "dur": 0.7, "ease": "default", "opacity_frac": 0.5,
                "from": {"opacity": 0, "x": 0.0, "y": 0.0, "rotate": 0, "blur": 6}, "jitter": {"x": 1.6, "y": 1.2, "rotate": 40}},
    "word_rise": {"unit": "word", "each": 0.09, "dur": 0.55, "ease": "default", "opacity_frac": 0.6, "from": {"opacity": 0, "y": 0.45, "blur": 8}},
    "word_slam": {"unit": "word", "each": 0.14, "dur": 0.32, "ease": "out_expo", "opacity_frac": 0.15, "from": {"opacity": 0, "scale": 1.8, "blur": 10}},
    "line_slide": {"unit": "line", "each": 0.1, "dur": 0.55, "ease": "default", "from": {"x": -1.2}, "mask": "line"},
}
EXITS: dict[str, dict] = {
    "cut": {"unit": "element", "dur": 0.0, "to": {}},
    "fade": {"unit": "element", "dur": 0.35, "ease": "in_cubic", "to": {"opacity": 0}},
    "focus_out": {"unit": "line", "each": 0.06, "dur": 0.5, "ease": "in_cubic", "to": {"opacity": 0, "blur": 12, "scale": 1.02}},
    "mask_drop": {"unit": "line", "each": 0.05, "dur": 0.45, "ease": "quint.in", "to": {"y": 1.05}, "mask": "line"},
    "letter_out": {"unit": "glyph", "each": "1f", "dur": 0.3, "ease": "in_cubic", "to": {"opacity": 0, "y": -0.3}},
    "word_out": {"unit": "word", "each": 0.05, "dur": 0.3, "ease": "in_cubic", "to": {"opacity": 0, "y": -0.25, "blur": 6}},
}
UNITS = ("glyph", "letter", "word", "line", "element")
KEYS = {"opacity", "x", "y", "scale", "rotate", "blur", "spread"}
IDENT = {"opacity": 1.0, "x": 0.0, "y": 0.0, "scale": 1.0, "rotate": 0.0, "blur": 0.0, "spread": 0.0}


def resolve(m, kind: str = "in") -> dict:
    """A preset name or dict -> a full motion dict."""
    table = ENTRANCES if kind == "in" else EXITS
    key = "from" if kind == "in" else "to"
    if m in (None, ""):
        m = "cut"
    if isinstance(m, str):
        if m not in table:
            raise CapabilityError(f"typemotion: {'entrance' if kind == 'in' else 'exit'} {m!r} is not one of {', '.join(table)}")
        out = {**table[m], "name": m}
    elif isinstance(m, dict):
        base = table.get(m.get("preset", ""), {}) if m.get("preset") else {}
        if m.get("preset") and not base:
            raise CapabilityError(f"typemotion: preset {m['preset']!r} is not one of {', '.join(table)}")
        out = {**base, **{k: v for k, v in m.items() if k != "preset"}, "name": m.get("preset") or "custom"}
    else:
        raise CapabilityError("typemotion: a motion is a preset name or a dict")
    out = dict(out)
    out.setdefault("unit", "element")
    out.setdefault("each", "default")
    out.setdefault("order", "forward")
    out.setdefault("dur", 0.0)
    out.setdefault("ease", "default")
    out.setdefault("opacity_frac", 1.0)
    out.setdefault(key, {})
    out.setdefault("mask", None)
    if out["unit"] not in UNITS:
        raise CapabilityError(f"typemotion: unit is one of {', '.join(UNITS)}")
    if out["order"] not in S.ORDERS:
        raise CapabilityError(f"typemotion: order is one of {', '.join(S.ORDERS)}")
    bad = set(out[key]) - KEYS
    if bad:
        raise CapabilityError(f"typemotion: motion {key} keys are {', '.join(sorted(KEYS))} (not {', '.join(sorted(bad))})")
    if out["mask"] not in (None, "line"):
        raise CapabilityError("typemotion: mask is 'line' or null")
    if float(out["dur"]) < 0:
        raise CapabilityError("typemotion: dur is >= 0")
    E.canonical(out["ease"], S.REGISTERS["standard"])
    return out


class Timing:
    """A resolved motion for n units: per-unit start offsets, duration and curve, with the register applied."""

    def __init__(self, m: dict, n: int, reg: dict, fps: float, kind: str = "in"):
        self.m, self.kind, self.n = m, kind, max(1, n)
        ds = float(reg.get("dur_scale", 1.0))
        self.dur = float(m["dur"]) * ds
        each = m.get("each", "default")
        each = float(reg["stagger"]) if each == "default" else S.seconds(each, fps)
        self.each = each * ds
        self.offs = S.stagger_offsets(self.n, self.each, m.get("order", "forward"), int(m.get("seed", 7)))
        self.curve = E.canonical(m.get("ease", "default"), reg)
        self.of = max(1e-3, float(m.get("opacity_frac", 1.0)))
        self.vals = m.get("from" if kind == "in" else "to", {})
        jit = m.get("jitter") or {}
        rnd = random.Random(int(m.get("seed", 7)))  # nosec B311: a seeded layout spread, not security
        self.jit = [{k: float(v) * (rnd.random() * 2 - 1) for k, v in jit.items()} for _ in range(self.n)]

    @property
    def total(self) -> float:
        return self.dur + (max(self.offs) if self.offs else 0.0)

    def target(self, i: int) -> dict:
        v = {k: float(self.vals.get(k, IDENT[k])) for k in IDENT}
        for k, d in self.jit[min(i, self.n - 1)].items():
            v[k] = v.get(k, 0.0) + d
        return v

    def state(self, i: int, t: float, t0: float) -> dict:
        """Unit i at time t, for an entrance starting (or exit starting) at t0."""
        tgt = self.target(i)
        start = t0 + self.offs[min(i, self.n - 1)]
        if self.dur <= 0:
            done = t >= start
            if self.kind == "in":
                return dict(IDENT) if done else dict(IDENT, opacity=0.0)
            return dict(IDENT, opacity=0.0) if done else dict(IDENT)
        u = (t - start) / self.dur
        if self.kind == "in":
            if u <= 0:
                st = dict(tgt)
                if "opacity" not in self.vals and not self.m.get("mask") and not any(k in self.vals for k in ("x", "y", "scale", "spread")):
                    st["opacity"] = 0.0
                return st
            p = E.curve(self.curve, min(1.0, u), self.dur)
            po = E.curve(E.canonical("out_cubic"), min(1.0, u / self.of), self.dur)
            return {k: (tgt[k] + (IDENT[k] - tgt[k]) * (po if k == "opacity" else p)) for k in IDENT}
        if u <= 0:
            return dict(IDENT)
        p = E.curve(self.curve, min(1.0, u), self.dur)
        return {k: IDENT[k] + (tgt[k] - IDENT[k]) * p for k in IDENT}


def combine(a: dict, b: dict) -> dict:
    """An entrance state then an exit state on the same unit."""
    return {"opacity": a["opacity"] * b["opacity"], "x": a["x"] + b["x"], "y": a["y"] + b["y"], "scale": a["scale"] * b["scale"],
            "rotate": a["rotate"] + b["rotate"], "blur": max(a["blur"], b["blur"]), "spread": a["spread"] + b["spread"]}


def moving(st: dict) -> bool:
    return any(abs(st[k] - IDENT[k]) > 1e-4 for k in IDENT)


def axis_value(track: list[dict], t: float) -> float:
    """A resolved axis track (spec keyframes) at t."""
    return float(S.value(track, t))


def wave(n: int, t: float, period: float, lo: float, hi: float, spread: float = 0.5, phase: float = 0.0) -> list[float]:
    """A value travelling across n units: unit i peaks spread * period after unit i-1 (a variable-font wave)."""
    out = []
    for i in range(n):
        x = (t / period - i * spread / max(1, n) - phase) * 2 * math.pi
        out.append(lo + (hi - lo) * (0.5 - 0.5 * math.cos(x)))
    return out
