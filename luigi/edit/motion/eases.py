"""Eases: the one curve library Luigi's motion uses, in Python here and in JavaScript in runtime/luigi_motion.js.

An ease maps u in [0, 1] (time through a keyframe segment) to progress (0 at the start, 1 at the end; it may pass
outside 0..1 for an overshoot). Written forms, all plain JSON:

    "out_expo"                       a name in BEZIER (CSS cubic-bezier values)
    [0.16, 1, 0.3, 1]                a CSS cubic-bezier; y may leave 0..1 (overshoot), x stays in 0..1
    "power3.out", "back.out(1.7)"    a GSAP-style name: none/linear, power0..4, quad, cubic, quart, quint, sine, expo,
                                     circ, back(overshoot), elastic(amplitude, period), bounce; .in, .out or .inOut;
                                     steps(n)
    {"spring": {"stiffness": 170, "damping": 26, "mass": 1}}   a damped spring (or {"duration": 0.5, "bounce": 0.2})
    "default", "default_in_out"      the film's motion register picks (see spec.REGISTERS)

`canonical(e)` turns any of these into one resolved form, {"kind": "bezier"|"gsap"|"spring"|"steps", ...}; both the
Python evaluator (`curve`) and the JavaScript runtime evaluate only the resolved form, with the same arithmetic
(the bezier is solved by 48 bisection steps on both sides), so a curve means the same motion everywhere. A test runs
the JavaScript side in node and compares.

The formulas are the standard closed forms (Penner's equations, a damped harmonic oscillator); our own code.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

from ..contract import CapabilityError

BEZIER: dict[str, tuple[float, float, float, float]] = {
    "linear": (0.0, 0.0, 1.0, 1.0),
    "ease": (0.25, 0.1, 0.25, 1.0),
    "in_out": (0.65, 0.0, 0.35, 1.0),
    "out_cubic": (0.33, 1.0, 0.68, 1.0),
    "out_quart": (0.25, 1.0, 0.5, 1.0),
    "out_quint": (0.22, 1.0, 0.36, 1.0),
    "out_expo": (0.16, 1.0, 0.3, 1.0),
    "in_cubic": (0.32, 0.0, 0.67, 0.0),
    "in_quad": (0.11, 0.0, 0.5, 0.0),
    "in_expo": (0.7, 0.0, 0.84, 0.0),
    "out_back": (0.34, 1.36, 0.64, 1.0),
    "in_back": (0.36, 0.0, 0.66, -0.56),
    "material_standard": (0.2, 0.0, 0.0, 1.0),
    "material_emphasized_decelerate": (0.05, 0.7, 0.1, 1.0),
    "material_emphasized_accelerate": (0.3, 0.0, 0.8, 0.15),
    # After Effects "easy ease" at 33% influence both ends, and Jake's 76% influence curve
    "ae_easy_ease": (0.33, 0.0, 0.67, 1.0),
    "ae_influence_76": (0.76, 0.0, 0.24, 1.0),
}

FAMILIES = ("power0", "power1", "power2", "power3", "power4", "quad", "cubic", "quart", "quint", "sine", "expo", "circ",
            "back", "elastic", "bounce")
POWER = {"power0": 1, "power1": 2, "power2": 3, "power3": 4, "power4": 5, "quad": 2, "cubic": 3, "quart": 4, "quint": 5}
GSAP_RX = re.compile(r"^(?P<fam>[a-z]+[0-4]?)(?:\.(?P<dir>in|out|inOut))?(?:\((?P<args>[-0-9., ]*)\))?$")
STEPS_RX = re.compile(r"^steps\((?P<n>\d+)\)$")
BISECT = 48


def bezier_eval(x1: float, y1: float, x2: float, y2: float, u: float) -> float:
    """CSS cubic-bezier at time u: solve x(s) = u by bisection (BISECT steps, as the JS runtime), return y(s)."""
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(BISECT):
        mid = (lo + hi) / 2
        x = 3 * x1 * mid * (1 - mid) ** 2 + 3 * x2 * mid * mid * (1 - mid) + mid ** 3
        if x < u:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    return 3 * y1 * s * (1 - s) ** 2 + 3 * y2 * s * s * (1 - s) + s ** 3


@lru_cache(maxsize=256)
def bezier(x1: float, y1: float, x2: float, y2: float):
    return lambda u: bezier_eval(x1, y1, x2, y2, u)


def _out(fam: str, u: float, a: list[float]) -> float:
    """The .out form of a family (in = 1 - out(1 - u); inOut joins the two halves)."""
    if fam in POWER:
        return 1 - (1 - u) ** POWER[fam]
    if fam == "sine":
        return math.sin(u * math.pi / 2)
    if fam == "expo":
        return 1.0 if u >= 1 else 1 - 2 ** (-10 * u)
    if fam == "circ":
        return math.sqrt(max(0.0, 1 - (u - 1) ** 2))
    if fam == "back":
        s = a[0] if a else 1.70158
        v = u - 1
        return 1 + (s + 1) * v ** 3 + s * v ** 2
    if fam == "elastic":
        amp = max(1.0, a[0] if a else 1.0)
        per = a[1] if len(a) > 1 else 0.3
        if u <= 0 or u >= 1:
            return float(u >= 1)
        sh = per / (2 * math.pi) * math.asin(1 / amp)
        return 1 + amp * 2 ** (-10 * u) * math.sin((u - sh) * 2 * math.pi / per)
    if fam == "bounce":
        n, d = 7.5625, 2.75
        if u < 1 / d:
            return n * u * u
        if u < 2 / d:
            u -= 1.5 / d
            return n * u * u + 0.75
        if u < 2.5 / d:
            u -= 2.25 / d
            return n * u * u + 0.9375
        u -= 2.625 / d
        return n * u * u + 0.984375
    raise CapabilityError(f"motion: unknown ease family {fam!r}")


def gsap_eval(fam: str, direction: str, args: list[float], u: float) -> float:
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    if direction == "out":
        return _out(fam, u, args)
    if direction == "in":
        return 1 - _out(fam, 1 - u, args)
    if u < 0.5:
        return (1 - _out(fam, 1 - 2 * u, args)) / 2
    return (1 + _out(fam, 2 * u - 1, args)) / 2


def spring_params(sp: dict) -> dict:
    """{stiffness, damping, mass, velocity} from either the physical form or SwiftUI's {duration, bounce}."""
    if "duration" in sp:
        d = float(sp["duration"])
        b = float(sp.get("bounce", 0.0))
        if d <= 0 or not -1 < b < 1:
            raise CapabilityError("motion: spring duration > 0 and bounce in (-1, 1)")
        k = (2 * math.pi / d) ** 2
        c = 4 * math.pi * (1 - b) / d if b >= 0 else 4 * math.pi / (d * (1 + b))
        return {"stiffness": k, "damping": c, "mass": 1.0, "velocity": float(sp.get("velocity", 0.0))}
    k, c, m = float(sp.get("stiffness", 170)), float(sp.get("damping", 26)), float(sp.get("mass", 1.0))
    if k <= 0 or c < 0 or m <= 0:
        raise CapabilityError("motion: spring stiffness > 0, damping >= 0, mass > 0")
    return {"stiffness": k, "damping": c, "mass": m, "velocity": float(sp.get("velocity", 0.0))}


def spring_x(p: dict, t: float) -> float:
    """Position of a spring released at 0 towards 1 after t seconds (initial velocity in units per second)."""
    k, c, m, v0 = p["stiffness"], p["damping"], p["mass"], p["velocity"]
    w0 = math.sqrt(k / m)
    z = c / (2 * math.sqrt(k * m))
    x0 = -1.0  # displacement from the target
    if z < 1:
        wd = w0 * math.sqrt(1 - z * z)
        x = math.exp(-z * w0 * t) * (x0 * math.cos(wd * t) + (v0 + z * w0 * x0) / wd * math.sin(wd * t))
    elif z == 1:
        x = math.exp(-w0 * t) * (x0 + (v0 + w0 * x0) * t)
    else:
        r1 = -w0 * (z - math.sqrt(z * z - 1))
        r2 = -w0 * (z + math.sqrt(z * z - 1))
        b = (v0 - r1 * x0) / (r2 - r1)
        a = x0 - b
        x = a * math.exp(r1 * t) + b * math.exp(r2 * t)
    return 1.0 + x


def spring_settle(p: dict, tol: float = 0.001) -> float:
    """Seconds until the spring stays within tol of the target (sampled at 1 ms)."""
    last_out, t = 0.0, 0.0
    while t < 10.0:
        if abs(spring_x(p, t) - 1) > tol:
            last_out = t
        t += 0.001
    return round(last_out + 0.001, 3)


def spring_eval(p: dict, seconds: float, u: float) -> float:
    """The spring as an ease over a segment of `seconds`: its own motion, nudged so it ends exactly on 1."""
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    end = spring_x(p, seconds)
    s = u * u * (3 - 2 * u)
    return spring_x(p, u * seconds) + (1 - end) * s


def canonical(e, register: dict | None = None) -> dict:
    """Any written ease -> its resolved form (plain JSON). `register` resolves "default" and "default_in_out"."""
    if isinstance(e, dict) and e.get("kind") in ("bezier", "gsap", "spring", "steps"):
        return e
    if e in ("default", "default_in_out", None):
        if register is None:
            raise CapabilityError("motion: ease 'default' needs the film's motion register")
        return canonical(register["ease" if e in ("default", None) else "ease_in_out"], None)
    if isinstance(e, (list, tuple)):
        if len(e) != 4 or not all(isinstance(v, (int, float)) for v in e):
            raise CapabilityError("motion: a bezier ease is [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (float(v) for v in e)
        if not (0 <= x1 <= 1 and 0 <= x2 <= 1):
            raise CapabilityError("motion: bezier x1 and x2 stay within 0..1")
        return {"kind": "bezier", "p": [x1, y1, x2, y2]}
    if isinstance(e, dict) and "spring" in e:
        return {"kind": "spring", "p": spring_params(e["spring"])}
    if isinstance(e, str):
        if e in BEZIER:
            return {"kind": "bezier", "p": list(BEZIER[e])}
        if e in ("none", "linear"):
            return {"kind": "bezier", "p": list(BEZIER["linear"])}
        m = STEPS_RX.match(e)
        if m:
            return {"kind": "steps", "n": max(1, int(m["n"]))}
        m = GSAP_RX.match(e)
        if m and m["fam"] in FAMILIES:
            args = [float(a) for a in (m["args"] or "").split(",") if a.strip()]
            return {"kind": "gsap", "family": m["fam"], "dir": m["dir"] or "out", "args": args}
    raise CapabilityError(f"motion: unknown ease {e!r} (a name in BEZIER, a GSAP name such as power3.out or back.out(1.7), "
                          "[x1, y1, x2, y2], steps(n) or {\"spring\": {...}})")


def curve(c: dict, u: float, seconds: float = 1.0) -> float:
    """Evaluate a resolved ease at u (seconds = the segment's length, used by springs only)."""
    k = c["kind"]
    if k == "bezier":
        return bezier_eval(*c["p"], u)
    if k == "gsap":
        return gsap_eval(c["family"], c["dir"], c["args"], u)
    if k == "spring":
        return spring_eval(c["p"], seconds, u)
    if k == "steps":
        if u >= 1:
            return 1.0
        return math.floor(max(0.0, u) * c["n"]) / c["n"]
    raise CapabilityError(f"motion: unresolved ease {c!r}")


def ease_fn(e, register: dict | None = None, seconds: float = 1.0):
    c = canonical(e, register)
    return lambda u: curve(c, u, seconds)


def overshoot_of(c: dict, seconds: float = 1.0, n: int = 400) -> float:
    """How far past 1 the curve goes (0 for a plain ease): for the register lint and the reference."""
    return max(0.0, max(curve(c, i / n, seconds) for i in range(n + 1)) - 1.0)
