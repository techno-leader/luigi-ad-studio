"""The motion model for text: per-unit entrances and exits.

A motion is a dict (or a preset name):

    {"unit": "word",            element | line | word | letter
     "dur": 0.42,               seconds per unit
     "stagger": 0.08,           seconds between units (reading order; right to left on a Hebrew line)
     "ease": "out_expo",        a name below or [x1, y1, x2, y2] (CSS cubic-bezier)
     "opacity_frac": 0.6,       opacity reaches full in this share of dur
     "from": {"opacity": 0, "y": 0.03, "x": 0, "scale": 1.04, "blur": 20, "wipe": "start", "mask": "up"},
     "sync": "words"}           unit start times from the words' spoken times when the element has them

Offsets x and y are fractions of the frame (y 0.03 = 3% of the frame height below); blur is px on a 1080-wide frame;
wipe reveals along a direction with a soft edge (start = reading direction, so right to left in Hebrew); mask "up"
slides the unit up from under its own line box (clipped). An exit has the same shape with "to" in place of "from",
played at the element's end. A film picks one entrance and one exit; elements inherit them unless they say otherwise
(lints warn when a film uses more than one of each).
"""
from __future__ import annotations

from functools import lru_cache

from ..contract import CapabilityError

EASES = {"linear": (0.0, 0.0, 1.0, 1.0), "out_cubic": (0.33, 1.0, 0.68, 1.0), "out_quart": (0.25, 1.0, 0.5, 1.0),
         "out_expo": (0.16, 1.0, 0.3, 1.0), "in_out": (0.65, 0.0, 0.35, 1.0), "in_cubic": (0.32, 0.0, 0.67, 0.0),
         "in_quad": (0.11, 0.0, 0.5, 0.0), "out_back": (0.34, 1.36, 0.64, 1.0)}

IDENTITY = {"opacity": 1.0, "x": 0.0, "y": 0.0, "scale": 1.0, "blur": 0.0, "wipe": None, "mask": None, "reveal": 1.0}

ENTRANCES: dict[str, dict] = {
    "cut": {"unit": "element", "dur": 0.0, "from": {}},
    "fade": {"unit": "element", "dur": 0.25, "ease": "out_cubic", "from": {"opacity": 0}},
    "soft_fade": {"unit": "element", "dur": 0.33, "ease": "out_cubic", "from": {"opacity": 0, "blur": 6}},
    "premium_settle": {"unit": "line", "dur": 0.45, "stagger": 0.08, "ease": "out_expo", "opacity_frac": 0.6, "from": {"opacity": 0, "scale": 1.04, "blur": 20}},
    "premium_drift": {"unit": "word", "dur": 0.42, "stagger": 0.08, "ease": "out_expo", "opacity_frac": 0.6, "from": {"opacity": 0, "y": 0.03, "blur": 20}},
    "word_cascade": {"unit": "word", "dur": 0.4, "stagger": 0.08, "ease": "out_expo", "opacity_frac": 0.6, "from": {"opacity": 0, "y": 0.03, "blur": 12}},
    "word_slide": {"unit": "word", "dur": 0.4, "stagger": 0.08, "ease": "out_expo", "opacity_frac": 0.5, "from": {"opacity": 0, "x": -0.08, "blur": 14}},
    "word_fade": {"unit": "word", "dur": 0.25, "stagger": 0.09, "ease": "out_cubic", "from": {"opacity": 0, "blur": 4}},
    "word_build": {"unit": "word", "dur": 0.3, "stagger": 0.25, "ease": "out_cubic", "sync": "words", "from": {"opacity": 0.4}, "hidden_before": True},
    "typewriter": {"unit": "letter", "dur": 0.0, "stagger": 1 / 16, "ease": "linear", "from": {"opacity": 0}},
    "mask_up": {"unit": "line", "dur": 0.5, "stagger": 0.3, "ease": "out_expo", "from": {"mask": "up"}},
    "wipe": {"unit": "line", "dur": 0.33, "stagger": 0.3, "ease": "out_cubic", "from": {"wipe": "start"}},
    "pop": {"unit": "word", "dur": 0.17, "stagger": 0.06, "ease": "out_back", "opacity_frac": 0.01, "from": {"opacity": 0, "scale": 0.85}},
    "rise": {"unit": "element", "dur": 0.1, "ease": "out_cubic", "from": {"opacity": 0, "y": 12 / 1920}},
}
EXITS: dict[str, dict] = {
    "cut": {"unit": "element", "dur": 0.0, "to": {}},
    "fade": {"unit": "element", "dur": 0.2, "ease": "in_quad", "to": {"opacity": 0}},
    "premium_reverse": {"unit": "element", "dur": 0.25, "ease": "in_cubic", "to": {"opacity": 0, "scale": 1.02, "blur": 12}},
    "slide_up": {"unit": "element", "dur": 0.17, "ease": "in_cubic", "to": {"opacity": 0, "y": -0.02}},
    "wipe_out": {"unit": "element", "dur": 0.25, "ease": "in_cubic", "to": {"wipe": "end"}},
    "word_fade_out": {"unit": "word", "dur": 0.25, "stagger": 0.04, "ease": "in_quad", "to": {"opacity": 0}},
}
UNITS = ("element", "line", "word", "letter")
FROM_KEYS = {"opacity", "x", "y", "scale", "blur", "wipe", "mask"}


@lru_cache(maxsize=64)
def bezier(x1: float, y1: float, x2: float, y2: float):
    def bx(s):
        return 3 * x1 * s * (1 - s) ** 2 + 3 * x2 * s ** 2 * (1 - s) + s ** 3

    def by(s):
        return 3 * y1 * s * (1 - s) ** 2 + 3 * y2 * s ** 2 * (1 - s) + s ** 3

    def f(t: float) -> float:
        if t <= 0:
            return 0.0
        if t >= 1:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if bx(mid) < t:
                lo = mid
            else:
                hi = mid
        return by((lo + hi) / 2)
    return f


def ease_fn(e):
    if isinstance(e, (list, tuple)) and len(e) == 4:
        return bezier(*[float(v) for v in e])
    if e not in EASES:
        # P8.1: any ease of the shared motion spec (GSAP names such as power3.out or back.out(1.7), springs, the
        # extra bezier names) works here too, so type and motion layers can share one curve
        from ..motion import eases as ME

        try:
            return ME.ease_fn(e)
        except CapabilityError as err:
            raise CapabilityError(f"type: ease {e!r} is not one of {', '.join(EASES)}, [x1, y1, x2, y2] or a motion-spec ease") from err
    return bezier(*EASES[e])


def resolve(m, kind: str = "in") -> dict:
    """A preset name or a motion dict -> a full motion dict."""
    table = ENTRANCES if kind == "in" else EXITS
    key = "from" if kind == "in" else "to"
    if m is None or m == "":
        m = "cut"
    if isinstance(m, str):
        if m not in table:
            raise CapabilityError(f"type: {'entrance' if kind == 'in' else 'exit'} {m!r} is not one of {', '.join(table)}")
        out = dict(table[m])
        out["name"] = m
    elif isinstance(m, dict):
        base = dict(table.get(m.get("preset", ""), {})) if m.get("preset") else {}
        out = {**base, **{k: v for k, v in m.items() if k != "preset"}}
        out["name"] = m.get("preset") or "custom"
    else:
        raise CapabilityError("type: a motion is a preset name or a dict")
    out.setdefault("unit", "element")
    out.setdefault("dur", 0.0)
    out.setdefault("stagger", 0.0)
    out.setdefault("ease", "out_cubic")
    out.setdefault("opacity_frac", 1.0)
    out.setdefault(key, {})
    if out["unit"] not in UNITS:
        raise CapabilityError(f"type: motion unit is one of {', '.join(UNITS)}")
    bad = set(out[key]) - FROM_KEYS
    if bad:
        raise CapabilityError(f"type: motion {key} keys are {', '.join(sorted(FROM_KEYS))} (not {', '.join(sorted(bad))})")
    if float(out["dur"]) < 0 or float(out["stagger"]) < 0:
        raise CapabilityError("type: motion dur and stagger are >= 0")
    ease_fn(out["ease"])
    return out


def lerp(a, b, p):
    return a + (b - a) * p


def state_in(m: dict, t: float, t0: float) -> dict:
    """The unit's state at time t for an entrance starting at t0."""
    fr = m.get("from", {})
    if t < t0 and m.get("hidden_before"):
        return dict(IDENTITY, opacity=0.0)
    dur = float(m["dur"])
    if dur <= 0:
        return dict(IDENTITY) if t >= t0 else dict(IDENTITY, opacity=0.0)
    p = (t - t0) / dur
    if p < 0:
        st = {k: fr.get(k, IDENTITY[k]) for k in IDENTITY}
        st["reveal"] = 0.0
        if "opacity" not in fr and fr.get("wipe") is None and fr.get("mask") is None:
            st["opacity"] = 0.0
        return st
    e = ease_fn(m["ease"])(min(1.0, p))
    of = max(1e-3, float(m.get("opacity_frac", 1.0)))
    eo = ease_fn("out_cubic")(min(1.0, p / of))
    return {"opacity": lerp(float(fr.get("opacity", 1.0)), 1.0, eo), "x": lerp(float(fr.get("x", 0.0)), 0.0, e),
            "y": lerp(float(fr.get("y", 0.0)), 0.0, e), "scale": lerp(float(fr.get("scale", 1.0)), 1.0, e),
            "blur": lerp(float(fr.get("blur", 0.0)), 0.0, e), "wipe": fr.get("wipe"), "mask": fr.get("mask"), "reveal": e}


def state_out(m: dict, t: float, t0: float) -> dict:
    to = m.get("to", {})
    dur = float(m["dur"])
    if t < t0:
        return dict(IDENTITY)
    if dur <= 0:
        return dict(IDENTITY, opacity=0.0)
    p = min(1.0, (t - t0) / dur)
    e = ease_fn(m["ease"])(p)
    return {"opacity": lerp(1.0, float(to.get("opacity", 1.0)), e), "x": lerp(0.0, float(to.get("x", 0.0)), e),
            "y": lerp(0.0, float(to.get("y", 0.0)), e), "scale": lerp(1.0, float(to.get("scale", 1.0)), e),
            "blur": lerp(0.0, float(to.get("blur", 0.0)), e), "wipe": to.get("wipe"), "mask": to.get("mask"), "reveal": 1.0 - e}


def combine(a: dict, b: dict) -> dict:
    """Entrance state then exit state."""
    out = {"opacity": a["opacity"] * b["opacity"], "x": a["x"] + b["x"], "y": a["y"] + b["y"], "scale": a["scale"] * b["scale"],
           "blur": max(a["blur"], b["blur"]), "wipe": None, "mask": a.get("mask"), "reveal": 1.0, "wipe_in": None, "wipe_out": None}
    if a.get("wipe"):
        out["wipe_in"] = (a["wipe"], a["reveal"])
    if b.get("wipe"):
        out["wipe_out"] = (b["wipe"], b["reveal"])
    out["mask_p"] = a["reveal"] if a.get("mask") else 1.0
    return out


def total(m: dict, n_units: int) -> float:
    return float(m["dur"]) + float(m["stagger"]) * max(0, n_units - 1)
