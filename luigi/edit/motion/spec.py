"""The motion spec: one JSON description of motion that Luigi resolves once and hands to every renderer.

    {"fps": 30, "width": 1440, "height": 2560, "duration": 3.0, "register": "standard",
     "layers": [
       {"id": "offer", "kind": "text", "text": "20% off", "box": [0.1, 0.62, 0.8, 0.1], "style": {...},
        "in": "beat:3", "out": "cut:2",
        "tracks": {"y": [{"t": "beat:3", "v": 0.04}, {"t": "beat:3+0.45", "v": 0, "ease": "default", "hit": "rise"}],
                   "opacity": [{"t": "beat:3", "v": 0}, {"t": "beat:3+0.25", "v": 1}]},
        "anticipate": {"track": "y", "amount": "default"}, "overshoot": {"track": "y"}},
       {"group": "tiles", "stagger": {"each": "2f", "order": "center"}, "layers": [...]}],
     "hits": [{"t": "cut:2", "kind": "cut"}]}

Times (`t`, `in`, `out`, hits) are anchors: seconds, "beat:N" / "bar:N" (1-based; fractions fall between beats, so
"beat:4.5" is the off-beat), "word:N" (start of the Nth spoken word, 1-based) or "word:N.end", "cut:N" (the Nth cut of
the edit, 1-based), "end" (the film's end), with an optional offset "+0.12", "-0.1" (seconds) or "+3f" / "-2f"
(frames). Luigi resolves every anchor from the context (beats, words, cuts) before anything renders, so HyperFrames
and the Python footage operations see the same seconds.

Track properties: opacity, x, y (offsets as fractions of the frame's width and height), scale, rotate (degrees),
blur (px at 1080 wide), progress (0..1, for footage operations such as a matte transition), plus any number the
renderer understands. A keyframe {"t", "v", "ease"} eases INTO itself from the previous key (After Effects and GSAP
read it the same way); "hold": true jumps at the key; "hit": a kind marks a hit point for sound (laid later; Luigi has
no SFX library here).

Register (calm, standard, bouncy) is per film: default eases, overshoot and anticipation amounts, a duration scale
and the default stagger. Bounce is allowed when the film calls for it; it is not a brand default.

Helpers, expanded at resolve time into plain keyframes (so both renderers see the same keys):
  anticipate  {"track", "amount" (share of the move, or "default"), "lead" (seconds)}: a small move the other way
              before the move into the track's last key
  overshoot   {"track", "amount", "settle" (seconds)}: passes the last key by amount of the move and settles back
  lag         {"of": layer id, "frames": 2}: copies another layer's tracks, late by a few frames (loose parts)
  stagger     on a group: {"each": seconds or "Nf", "order": forward|reverse|center|edges|random, "seed"}: identical
              children offset in time
"""
from __future__ import annotations

import copy
import json
import math
import random
import re

from ..contract import CapabilityError
from . import eases as E

REGISTERS: dict[str, dict] = {
    "calm": {"ease": "out_quint", "ease_in_out": "in_out", "overshoot": 0.0, "anticipation": 0.0, "dur_scale": 1.25,
             "stagger": 0.1, "spring": {"duration": 0.6, "bounce": 0.0}, "lead": 0.2, "settle": 0.35},
    "standard": {"ease": "out_expo", "ease_in_out": "ae_easy_ease", "overshoot": 0.025, "anticipation": 0.02, "dur_scale": 1.0,
                 "stagger": 0.06, "spring": {"duration": 0.5, "bounce": 0.12}, "lead": 0.18, "settle": 0.3},
    "bouncy": {"ease": "back.out(1.7)", "ease_in_out": "power2.inOut", "overshoot": 0.12, "anticipation": 0.05, "dur_scale": 0.85,
               "stagger": 0.05, "spring": {"duration": 0.55, "bounce": 0.35}, "lead": 0.15, "settle": 0.33},
}
# Round 1 picks (Ravindra, 25 Nov 2026): the film register defaults to standard; motion blur is on by default at a
# 180 degree shutter with 8 samples (renderers and footage operations alike)
DEFAULT_REGISTER = "standard"
MOTION_BLUR = {"shutter": 180, "samples": 8}
PROPS = ("opacity", "x", "y", "scale", "scale_x", "scale_y", "rotate", "blur", "progress", "radius", "width", "height")
IDENTITY = {"opacity": 1.0, "x": 0.0, "y": 0.0, "scale": 1.0, "scale_x": 1.0, "scale_y": 1.0, "rotate": 0.0, "blur": 0.0,
            "progress": 0.0}
KINDS = ("text", "rect", "image", "group", "plate", "none", "model", "sprite")  # model, sprite: P8.4 3D (luigi_three.js)
ORDERS = ("forward", "reverse", "center", "edges", "random")
ANCHOR_RX = re.compile(r"^(?P<base>[a-z]+(?::[0-9.]+(?:\.end)?)?)(?P<off>[+-][0-9.]+f?)?$")


# --------------------------------------------------------------------------------------------- anchors
def _interp(seq: list[float], n: str, kind: str) -> float:
    try:
        x = float(n) - 1
    except ValueError as e:
        raise CapabilityError(f"motion: bad number in {kind}:{n}") from e
    if not seq:
        raise CapabilityError(f"motion: {kind}:{n} needs {kind}s (none found in the context)")
    if not 0 <= x <= len(seq) - 1:
        raise CapabilityError(f"motion: {kind}:{n} is outside the {len(seq)} {kind}s found")
    if len(seq) == 1:
        return float(seq[0])
    i = min(int(math.floor(x)), len(seq) - 2)
    return float(seq[i] + (x - i) * (seq[i + 1] - seq[i]))


def anchor(at, ctx: dict) -> float:
    """An anchor in seconds. ctx: {fps, duration, beats, downbeats, words [{start, end}], cuts [s]}."""
    if isinstance(at, bool):
        raise CapabilityError("motion: a time is a number or an anchor string")
    if isinstance(at, (int, float)):
        return float(at)
    s = str(at).replace(" ", "")
    m = ANCHOR_RX.match(s)
    if not m:
        raise CapabilityError(f"motion: bad anchor {at!r} (seconds, beat:N, bar:N, word:N, word:N.end, cut:N or end, with +0.1 or -2f)")
    base, off = m["base"], m["off"]
    kind, _, n = base.partition(":")
    if kind == "end" and not n:
        t = float(ctx.get("duration") or 0.0)
    elif kind == "beat":
        t = _interp(ctx.get("beats") or [], n, "beat")
    elif kind == "bar":
        t = _interp(ctx.get("downbeats") or [], n, "bar")
    elif kind == "cut":
        t = _interp(ctx.get("cuts") or [], n, "cut")
    elif kind == "word":
        end = n.endswith(".end")
        n = n[:-4] if end else n
        words = ctx.get("words") or []
        try:
            i = int(n) - 1
        except ValueError as e:
            raise CapabilityError(f"motion: word:{n} takes a whole number") from e
        if not 0 <= i < len(words):
            raise CapabilityError(f"motion: word:{n} is outside the {len(words)} words found")
        t = float(words[i]["end" if end else "start"])
    else:
        raise CapabilityError(f"motion: unknown anchor {at!r}")
    if off:
        t += float(off[:-1]) / float(ctx.get("fps") or 30) if off.endswith("f") else float(off)
    return t


def seconds(v, fps: float) -> float:
    """A duration: seconds or "Nf" frames."""
    if isinstance(v, str) and v.endswith("f"):
        return float(v[:-1]) / fps
    return float(v)


# --------------------------------------------------------------------------------------------- helpers
def _move(keys: list[dict]) -> tuple[dict, dict]:
    if len(keys) < 2:
        raise CapabilityError("motion: anticipate and overshoot need a track with at least two keys")
    return keys[-2], keys[-1]


def _vec(v):
    return [float(x) for x in v] if isinstance(v, list) else float(v)


def _lin(a, b, p):
    if isinstance(a, list):
        return [x + (y - x) * p for x, y in zip(a, b, strict=True)]
    return a + (b - a) * p


def anticipate(keys: list[dict], amount: float, lead: float) -> list[dict]:
    """Insert a wind-up before the last move: back by amount of the move, `lead` seconds before the move starts,
    the start shifted later by nothing (the move keeps its timing; the wind-up borrows time before it)."""
    a, b = _move(keys)
    if amount <= 0:
        return keys
    va, vb = _vec(a["v"]), _vec(b["v"])
    back = _lin(va, vb, -amount)
    t0 = a["t"]
    out = keys[:-2]
    out.append(dict(a, t=t0 - lead))
    out.append({"t": t0, "v": back, "ease": "default_in_out"})
    out.append(b)
    return out


def overshoot(keys: list[dict], amount: float, settle: float) -> list[dict]:
    """The last move passes its target by amount of the move and settles back over `settle` seconds."""
    a, b = _move(keys)
    if amount <= 0:
        return keys
    va, vb = _vec(a["v"]), _vec(b["v"])
    past = _lin(va, vb, 1 + amount)
    out = keys[:-1]
    out.append(dict(b, v=past))
    out.append({"t": b["t"] + settle, "v": b["v"], "ease": "default_in_out"})
    return out


def stagger_offsets(n: int, each: float, order: str = "forward", seed: int = 7) -> list[float]:
    """Start offsets for n identical children (Jake's offset fan, Buck's random tiles, centre-out builds)."""
    if order not in ORDERS:
        raise CapabilityError(f"motion: stagger order is one of {', '.join(ORDERS)}")
    idx = list(range(n))
    if order == "forward":
        rank = idx
    elif order == "reverse":
        rank = [n - 1 - i for i in idx]
    elif order in ("center", "edges"):
        c = (n - 1) / 2
        dist = [abs(i - c) for i in idx]
        levels = sorted(set(dist), reverse=(order == "edges"))
        rank = [levels.index(d) for d in dist]
    else:
        perm = idx[:]
        random.Random(seed).shuffle(perm)  # nosec B311: a seeded layout order, not security
        rank = [perm.index(i) for i in idx]
    return [r * each for r in rank]


def _shift(layer: dict, dt: float) -> dict:
    out = copy.deepcopy(layer)
    for keys in out.get("tracks", {}).values():
        for k in keys:
            k["t"] += dt
    for k in ("in", "out"):
        if out.get(k) is not None:
            out[k] += dt
    return out


# --------------------------------------------------------------------------------------------- resolve
def _ctx(spec: dict, ctx: dict | None) -> dict:
    c = dict(ctx or {})
    c.setdefault("fps", float(spec.get("fps", 30)))
    c.setdefault("duration", float(spec.get("duration", 0.0)))
    for k in ("beats", "downbeats", "words", "cuts"):
        c.setdefault(k, (spec.get("context") or {}).get(k, []))
    return c


def register_of(spec: dict) -> dict:
    r = spec.get("register", DEFAULT_REGISTER)
    if isinstance(r, dict):
        base = REGISTERS.get(r.get("base", "standard"), REGISTERS["standard"])
        return {**base, **{k: v for k, v in r.items() if k != "base"}}
    if r not in REGISTERS:
        raise CapabilityError(f"motion: register is one of {', '.join(REGISTERS)} (or a dict with base)")
    return dict(REGISTERS[r])


def _resolve_layer(L: dict, c: dict, reg: dict, hits: list[dict]) -> dict:
    fps = c["fps"]
    L = copy.deepcopy(L)
    if L.get("kind", "rect") not in KINDS:
        raise CapabilityError(f"motion: layer kind is one of {', '.join(KINDS)}")
    if not L.get("id"):
        raise CapabilityError("motion: every layer needs an id")
    for k in ("in", "out"):
        if L.get(k) is not None:
            L[k] = anchor(L[k], c)
    tracks = {}
    for prop, keys in (L.get("tracks") or {}).items():
        if not isinstance(keys, list) or not keys:
            raise CapabilityError(f"motion: {L['id']}.{prop} is a list of keyframes")
        rk = []
        for k in keys:
            if "t" not in k or "v" not in k:
                raise CapabilityError(f"motion: {L['id']}.{prop} keyframes need t and v")
            nk = {"t": anchor(k["t"], c), "v": _vec(k["v"]), "ease": k.get("ease", "default")}
            if k.get("hold"):
                nk["hold"] = True
            if k.get("hit"):
                nk["hit"] = str(k["hit"])
            rk.append(nk)
        rk.sort(key=lambda k: k["t"])
        tracks[prop] = rk
    for helper, fn, default_amount, timing in (("anticipate", anticipate, "anticipation", "lead"),
                                               ("overshoot", overshoot, "overshoot", "settle")):
        h = L.pop(helper, None)
        if not h:
            continue
        prop = h.get("track")
        if prop not in tracks:
            raise CapabilityError(f"motion: {L['id']} {helper} names track {prop!r}, which it does not have")
        amt = h.get("amount", "default")
        amt = float(reg[default_amount]) if amt == "default" else float(amt)
        tracks[prop] = fn(tracks[prop], amt, seconds(h.get(timing, reg[timing]), fps))
    for prop, keys in tracks.items():
        for i, k in enumerate(keys):
            k["ease"] = E.canonical(k["ease"], reg)
            if k.get("hit"):
                hits.append({"t": round(k["t"], 6), "kind": k["hit"], "layer": L["id"], "track": prop})
            if i and keys[i - 1]["t"] > k["t"]:
                raise CapabilityError(f"motion: {L['id']}.{prop} keys go back in time")
    L["tracks"] = tracks
    return L


def role_size(role: str | None, share: float, width: float, height: float) -> float:
    """A text size (share of the frame height) moved into its text role's px range (luigi.edit.text.rules, Ravindra's
    guidelines: px on the 1440-wide export, 48 px floor). No role, an unknown role or rules off: unchanged."""
    if not role:
        return float(share)
    from ..text import rules as TR

    if TR.role_of({"text_role": role}) is None:
        return float(share)
    return round(TR.clamp_px({"text_role": role}, float(share) * height, float(width)) / height, 6)


def govern_text(st: dict, width: float, height: float) -> dict:
    """A text layer's style under its `text_role`: size clamped to the role's range, weight snapped to one the role
    allows, a family the role does not allow swapped for its first available face. Alignment stays per use."""
    role = st.get("text_role")
    if not role:
        return st
    from ..text import rules as TR
    from .hyperframes import FONT_FILES

    if TR.role_of({"text_role": role}) is None:
        return st
    g = TR.govern({"text_role": role, "family": st.get("font", "Newsreader"), "weight": int(st.get("weight", 600)), "case": "as_is"},
                  lambda f: f in FONT_FILES)
    return {**st, "font": g.get("family", st.get("font")), "weight": int(g.get("weight", st.get("weight", 600))),
            "size": role_size(role, float(st.get("size", 0.04)), width, height)}


def resolve(spec: dict, ctx: dict | None = None) -> dict:
    """The written spec -> the resolved spec: anchors are seconds, eases are resolved forms, helpers, lags and
    staggers are plain keyframes, hits are listed. Pure JSON, hashed into every cache key that uses it."""
    spec = json.loads(json.dumps(spec))
    c = _ctx(spec, ctx)
    reg = register_of(spec)
    hits: list[dict] = []
    flat: list[dict] = []

    def walk(items, dt=0.0):
        for it in items:
            if "group" in it:
                kids = it.get("layers") or []
                st = it.get("stagger") or {}
                each = seconds(st.get("each", reg["stagger"]), c["fps"])
                offs = stagger_offsets(len(kids), each, st.get("order", "forward"), int(st.get("seed", 7)))
                for kid, o in zip(kids, offs, strict=True):
                    walk([kid], dt + o)
                continue
            r = _resolve_layer(it, c, reg, hits)
            flat.append(_shift(r, dt) if dt else r)

    walk(spec.get("layers") or [])
    by_id = {L["id"]: L for L in flat}
    if len(by_id) != len(flat):
        raise CapabilityError("motion: layer ids must be unique")
    for L in flat:
        lag = L.pop("lag", None)
        if lag:
            src = by_id.get(lag.get("of"))
            if src is None:
                raise CapabilityError(f"motion: {L['id']} lags {lag.get('of')!r}, which is not a layer")
            dt = seconds(f"{lag.get('frames', 2)}f", c["fps"])
            L["tracks"] = {**_shift(src, dt)["tracks"], **L["tracks"]}
    for h in spec.get("hits") or []:
        hits.append({"t": round(anchor(h["t"], c), 6), "kind": str(h.get("kind", "hit")), "layer": h.get("layer"), "track": None})
    hits.sort(key=lambda h: h["t"])
    W_, H_ = int(spec.get("width", 1080)), int(spec.get("height", 1920))
    for L in flat:
        if L.get("kind") == "text" and isinstance(L.get("style"), dict):
            L["style"] = govern_text(L["style"], W_, H_)
    dur = float(spec.get("duration") or 0.0) or max([k["t"] for L in flat for ks in L["tracks"].values() for k in ks] + [L.get("out") or 0 for L in flat] + [0.0])
    return {"fps": c["fps"], "width": int(spec.get("width", 1080)), "height": int(spec.get("height", 1920)), "duration": round(dur, 6),
            "register": spec.get("register", DEFAULT_REGISTER), "register_values": reg, "layers": flat, "hits": hits,
            "background": spec.get("background"), "motion_blur": spec.get("motion_blur", MOTION_BLUR)}


# --------------------------------------------------------------------------------------------- evaluate
def value(keys: list[dict], t: float):
    """A resolved track's value at t (seconds): before the first key its value, after the last key its value."""
    if t <= keys[0]["t"]:
        return keys[0]["v"]
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        if t < b["t"]:
            if b.get("hold"):
                return a["v"]
            seg = b["t"] - a["t"]
            p = E.curve(b["ease"], (t - a["t"]) / seg if seg > 0 else 1.0, seg)
            return _lin(a["v"], b["v"], p)
    return keys[-1]["v"]


def state(layer: dict, t: float) -> dict:
    """Every property of a resolved layer at t; `visible` from in and out."""
    st = dict(IDENTITY)
    for prop, keys in layer["tracks"].items():
        st[prop] = value(keys, t)
    lo, hi = layer.get("in"), layer.get("out")
    st["visible"] = (lo is None or t >= lo - 1e-9) and (hi is None or t < hi - 1e-9)
    return st


def moving(layer: dict, t: float, fps: float, eps: float = 1e-4) -> bool:
    """Whether the layer animates between this frame and the next (for the pacing report)."""
    a, b = state(layer, t), state(layer, t + 1 / fps)
    if not (a["visible"] or b["visible"]):
        return False
    for k in a:
        if k == "visible":
            continue
        va, vb = a[k], b[k]
        if isinstance(va, list):
            if any(abs(x - y) > eps for x, y in zip(va, vb, strict=True)):
                return True
        elif abs(float(va) - float(vb)) > eps:
            return True
    return False


def runtime_doc(resolved: dict) -> dict:
    """What the JavaScript runtime receives (the resolved spec as is; a separate name so the contract is explicit)."""
    return resolved
