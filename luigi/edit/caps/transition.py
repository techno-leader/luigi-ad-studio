"""transition: a designed move between two plates, at full resolution, frame-exact, driven by the motion spec's eases.

    run("transition", {"a": "shot1.mov", "b": "shot2.mov", "beats": "beats.json"},
        {"kind": "squircle", "at": "beat:5", "dur": 0.5,
         "squircle": {"direction": "out", "width": 0.62, "height": 0.48, "roundness": 0.2, "smoothness": 0.6}})
    run("transition", {"a": ..., "b": ...}, {"kind": "gl", "name": "WhipPan", "at": 1.2, "dur": 0.4})
    run("transition", {"a": ..., "b": ..., "matte": "cutout.mov"}, {"kind": "foreground", "at": 0.6, "dur": 0.6,
        "foreground": {"mode": "found", "matte_start": 2.0}})
    run("transition", {"a": ..., "b": ...}, {"kind": "whip", "at": "beat:3-3f", "dur": "6f", "ramp": {"peak": 3}})

Timeline: a plays from a_start until `at` (an anchor: seconds, beat:N, bar:N, word:N, cut:N, with +/- offsets), the
transition runs for `dur` (seconds or "Nf"), then b plays (b is already running from b_start when the transition
begins). The output is `duration` long (default: at + dur + 1.2 s). Kinds that switch plates at one moment (whip,
zoom, light, smear, match, cut) switch at `cut` of the way through the move (default half way).

Every kind is written in the motion spec (P8.1): its tracks run on the film's register (calm, standard or bouncy;
the default ease is the register's in-out), anchors resolve from beats, words and cuts, and the move's hit points
(start, cover or cut, settle, end) are written to hits.json for sound, laid later.

Kinds:
  squircle    (P8.1) our own Squircle Matte move: full frame to a rounded card (or back), skia, sub-frame motion blur
  gl          a ported MIT GL Transition on the GPU (moderngl): WhipPan, CrossZoom, Swirl, GlitchDisplace, InkBleed,
              DirectionalWarp, LightStreaks
  foreground  a subject passing near the lens carries the cut; b is revealed behind its leading edge and (subject
              "window") inside its matte, the edge feathered and smeared by the motion blur pass. mode found: the
              subject is in a (input `matte`: matte's cutout.mov or mask.mp4, from `matte_start` seconds of a's source);
              mode added: a cut-out (input `asset`, an RGBA PNG: leaf, hand, product, fabric) is flown across on the
              spec's tracks (`fly.spin`, degrees per second, signed, turns it steadily as it flies; default "roll", 150
              degrees a second turning the way it travels, Ravindra's round 3 pick; 0 for none), drawn at sub-frame times over the shutter. Both modes open b as a trail (where the subject has
              been and what lies behind it), then spreads outward from it on a soft edge (`spread`) until a is gone
              at the move's end: the edge keeps the subject's shape, no straight line. A weak matte (empty frames, jumps) falls back
              to a squircle following the subject's smoothed bounding path (`fallback` auto, always or never).
  stripes     brand-colour bands sweep across one after another (Ulta), b behind the last band; optional wave
  shape       b opens inside a growing shape (circle, squircle, diamond or an SVG path) from `center`, or a closes
              into it (direction close); optional stroke on the edge
  luma        b is revealed where a grey key falls under a moving threshold: a ramp, a's or b's own luma (highlights
              first), fractal noise or ink (noise bent by b's luma)
  whip        a simulated whip pan on the footage: both plates offset along an in-out curve and streaked with a tent
              blur whose length is the plate's own speed over the shutter (4 to 8 frames in watched ads)
  zoom        zoom-through: a pushes into `target` on an accelerating ease (to `peak` x), cut, b lands from `b_from` x
              and settles; radial blur from sub-frame scales over the shutter
  light       flash, light leak or burst peaking on the cut (screen mode, warm, `amount` under about 0.85)
  smear       displacement smear: a stretches along the travel, cut at the peak, b settles back (optional `bridge`
              input: a soft macro shown for `bridge_frames` at the peak, the footage smear)
  match       match cut: a pushes `push` x into its subject over the move, then b, aligned so its subject sits where
              a's was (a_point, a_size, b_point, b_size from cutplan's match finder), relaxes back over `settle`
  cut         a plain hard cut at `cut` of the move (for a speed-ramped cut)

Speed-ramped cut (`ramp`, any kind): a accelerates from 1x to `peak` over the last `in` before the cut and b starts at
`peak` and settles to 1x over `out` (P4 time's speed keys and integral); above 1.5x each frame averages the source
frames its shutter spanned (real temporal motion blur).

Defaults follow Ravindra's round 1 picks (25 Nov 2026): smoothness 0.6, the calm register for the squircle when the
film sets none (`register` overrides it; every other kind defaults to standard), motion blur on at 180 degrees with
8 samples. All registers and all GL transitions stay selectable. P8.2 round 1 picks (26 Nov 2026): shape defaults to a
squircle with no stroke, light to the warm leak, gl to InkBleed.

Outputs: transition.mp4 (H.264, crf 14), strip.jpg (frames across the move), hits.json, curve.json (the move's state
per frame). Metrics: frames, transition frames, kind, peak speed where the kind moves something, blur samples,
seconds per transition frame; foreground adds matte quality, the fallback used, the direction and the frame the
subject covers most; ramp adds the source span and the peak speed.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import blur as MB
from ..motion import gl as GL
from ..motion import plates as PL
from ..motion import spec as S
from ..motion import vector as V
from ..motion import wipes as WP
from ..registry import register
from ..videoio import Layer, Writer, pick, strip, to_alpha
from .motion import context
from .retime import time_map

ROLL = 150.0  # fly.spin "roll": degrees a second, Ravindra's round 3 pick for the added foreground (27 Nov 2026)


def fly_spin(fly: dict) -> float:
    """The cut-out's spin in degrees per second: a number as given, or "roll" (the default), ROLL turning the way it
    travels (anticlockwise flying left, clockwise flying right; vertical flights turn clockwise)."""
    v = fly.get("spin")
    if v is None or v is False:
        return 0.0
    if v == "roll":
        dx, _ = WP.unit(fly["direction"])
        return -ROLL if dx < -1e-6 else ROLL
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise CapabilityError('transition: foreground.fly.spin is degrees per second or "roll"')
    return float(v)


SQUIRCLE = {"direction": "out", "width": 0.62, "height": 0.5, "offset": [0.0, 0.0], "roundness": 0.18, "smoothness": 0.6,
            "full": {"scale": 1.0, "offset": [0.0, 0.0]},
            "stroke": None, "hold": 0.12, "exit": {"to": [0.0, -1.2], "dur": 0.38, "ease": "power3.in"}}
FOREGROUND = {"mode": "found", "subject": "window", "direction": "auto", "feather": 0.05, "matte_start": 0.0, "fallback": "auto", "grow": 1.15,
              "spread": 0.22, "spread_ease": 1.3, "behind": True,
              "carry": True, "fly": {"direction": "left", "height": 1.25, "rotate": [-10.0, 8.0], "spin": "roll", "y": 0.5,
                                                    "ease": "power1.inOut"}}
NEUTRAL_STRIPES = ["#f2f0ec", "#c9c4bc", "#8a847b", "#2b2925"]   # with no colours and no brand: greys, not any brand's
STRIPES = {"colors": None, "direction": "up", "band": 0.16, "stagger": 0.12, "wave": 0.0, "waves": 1.0}
SHAPE = {"shape": "squircle", "center": [0.5, 0.5], "aspect": 0.8, "svg": None, "roundness": 0.6, "smoothness": 0.6, "rotate": 0.0,
         "direction": "open", "stroke": None}
LUMA = {"source": "noise", "direction": "up", "softness": 0.18, "scale": 220.0, "seed": 7, "invert": False}
WHIP = {"direction": "left"}
ZOOM = {"target": [0.5, 0.5], "peak": 3.5, "b_from": 1.6, "b_target": None, "ease_in": "power3.in", "ease_out": "default"}
LIGHT = {"kind": "leak", "color": "#ffb46e", "amount": 0.7, "rise": "4f", "decay": "6f", "center": [0.5, 0.5], "direction": "right"}
SMEAR = {"direction": "left", "amount": 0.45, "seed": 5, "bridge_frames": 2, "bridge_blur": 18.0}
MATCH = {"style": "graphic", "a_point": [0.5, 0.5], "a_size": 0.2, "b_point": [0.5, 0.5], "b_size": 0.2, "push": 1.05, "settle": 0.45,
         "align": True}
RAMP = {"peak": 3.0, "in": "8f", "out": "8f", "ease": "smooth"}
KINDS = ("squircle", "gl", "foreground", "stripes", "shape", "luma", "whip", "zoom", "light", "smear", "match", "cut")
CUT_KINDS = ("whip", "zoom", "light", "smear", "match", "cut")
BLOCKS = {"squircle": SQUIRCLE, "foreground": FOREGROUND, "stripes": STRIPES, "shape": SHAPE, "luma": LUMA, "whip": WHIP, "zoom": ZOOM,
          "light": LIGHT, "smear": SMEAR, "match": MATCH}


def register_for(p: dict) -> str | dict:
    """The motion register of the move: the film's when given; unset, calm for the squircle (Ravindra's round 1 pick,
    25 Nov 2026) and standard (the film default) for every other kind."""
    if p["register"] is not None:
        return p["register"]
    return "calm" if p["kind"] == "squircle" else "standard"


def block(p: dict, kind: str) -> dict:
    base = BLOCKS[kind]
    given = p.get(kind) or {}
    out = {**base, **given}
    if kind == "stripes" and out.get("colors") is None:  # the brand's stripe colours (brands/<id>/brand.json style), else greys
        from ... import brandpack

        style = ((brandpack.pack(p.get("brand"), p.get("brands_root")) or {}).get("brand") or {}).get("style") or {}
        out["colors"] = list(style.get("stripe_colors") or NEUTRAL_STRIPES)
    for k, v in base.items():
        if isinstance(v, dict) and isinstance(given.get(k), dict):
            out[k] = {**v, **given[k]}
    return out


@register
class Transition(Capability):
    name = "transition"
    version = "1.3"
    summary = ("Plate transitions at full resolution on the motion spec's eases: squircle matte, foreground wipe (found matte or added cut-out, "
               "bounding-path fallback), stripe, shape and luma wipes, whip pan, zoom-through, flash and light leak, displacement smear, match cut, "
               "speed-ramped cuts and ported MIT GL Transitions (moderngl)")
    inputs = ("a", "b")
    optional = ("beats", "transcript", "edl", "matte", "asset", "bridge")
    defaults = {"kind": "squircle", "name": "InkBleed", "gl_params": {}, "at": 1.0, "dur": 0.5, "cut": 0.5, "duration": None, "a_start": 0.0,
                "b_start": 0.0, "fps": 30, "width": 1440, "height": 2560, "ease": "default_in_out", "register": None,
                "shutter": 180, "samples": 8, "ramp": None, "brand": None, "brands_root": None, "squircle": {}, "foreground": {}, "stripes": {}, "shape": {}, "luma": {},
                "whip": {}, "zoom": {}, "light": {}, "smear": {}, "match": {}}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["kind"] not in KINDS:
            raise CapabilityError(f"transition: kind is one of {', '.join(KINDS)}")
        if p["kind"] == "gl" and p["name"] not in GL.PORTED:
            raise CapabilityError(f"transition: name is one of {', '.join(GL.PORTED)}")
        dur = S.seconds(p["dur"], float(p["fps"]))
        if not 0.05 <= dur <= 3.0:
            raise CapabilityError("transition: dur 0.05 to 3 s")
        if not 0.0 <= float(p["cut"]) <= 1.0:
            raise CapabilityError("transition: cut is a share of the move, 0..1")
        if int(p["width"]) % 2 or int(p["height"]) % 2 or not 64 <= int(p["width"]) <= 3840:
            raise CapabilityError("transition: width and height even, width 64 to 3840")
        if not 0 <= float(p["shutter"]) <= 360 or not 1 <= int(p["samples"]) <= 32:
            raise CapabilityError("transition: shutter 0..360 degrees, samples 1..32")
        for k, base in BLOCKS.items():
            extra = set(p[k]) - set(base)
            if extra:
                raise CapabilityError(f"transition: {k} keys are {', '.join(base)} (not {', '.join(sorted(extra))})")
        sq = {**SQUIRCLE, **p["squircle"]}
        if sq["direction"] not in ("in", "out"):
            raise CapabilityError("transition: squircle direction is in or out")
        for k in ("width", "height"):
            if not 0.05 <= float(sq[k]) <= 1.0:
                raise CapabilityError(f"transition: squircle {k} 0.05..1 of the frame")
        for k in ("roundness", "smoothness"):
            if not 0 <= float(sq[k]) <= 1:
                raise CapabilityError(f"transition: squircle {k} 0..1")
        fg = block(p, "foreground")
        if fg["mode"] not in ("found", "added") or fg["subject"] not in ("window", "over") or fg["fallback"] not in ("auto", "always", "never"):
            raise CapabilityError("transition: foreground mode found|added, subject window|over, fallback auto|always|never")
        if fg["direction"] != "auto":
            WP.unit(fg["direction"])
        if not 0 <= float(fg["feather"]) <= 0.5:
            raise CapabilityError("transition: foreground feather 0..0.5 of the travel")
        st = block(p, "stripes")
        if not 1 <= len(st["colors"]) <= 8:
            raise CapabilityError("transition: stripes take 1 to 8 colours")
        for c in st["colors"]:
            WP.hex_rgb(c)
        WP.unit(st["direction"])
        if not 0.02 <= float(st["band"]) <= 0.6 or not 0 <= float(st["stagger"]) * (len(st["colors"]) - 1) < 0.95:
            raise CapabilityError("transition: stripe band 0.02..0.6, stagger x (stripes - 1) under 0.95")
        sh = block(p, "shape")
        if sh["shape"] not in ("circle", "squircle", "diamond", "svg") or sh["direction"] not in ("open", "close"):
            raise CapabilityError("transition: shape is circle, squircle, diamond or svg; direction open or close")
        if sh["shape"] == "svg" and not sh["svg"]:
            raise CapabilityError("transition: shape svg needs `svg`, a path in a 0..1 box")
        lu = block(p, "luma")
        if lu["source"] not in ("ramp", "a", "b", "noise", "ink") or not 0 <= float(lu["softness"]) <= 1:
            raise CapabilityError("transition: luma source ramp|a|b|noise|ink, softness 0..1")
        if block(p, "whip")["direction"] not in ("left", "right", "up", "down") or block(p, "smear")["direction"] not in ("left", "right", "up", "down"):
            raise CapabilityError("transition: whip and smear direction is left, right, up or down")
        z = block(p, "zoom")
        if not 1.0 <= float(z["peak"]) <= 30 or not 1.0 <= float(z["b_from"]) <= 10:
            raise CapabilityError("transition: zoom peak 1..30, b_from 1..10")
        li = block(p, "light")
        if li["kind"] not in ("flash", "leak", "burst") or not 0 <= float(li["amount"]) <= 1:
            raise CapabilityError("transition: light kind flash|leak|burst, amount 0..1")
        m = block(p, "match")
        if m["style"] not in ("graphic", "action", "scale") or not 1.0 <= float(m["push"]) <= 1.5:
            raise CapabilityError("transition: match style graphic|action|scale, push 1..1.5")
        if p["ramp"] is not None:
            r = {**RAMP, **p["ramp"]}
            if set(p["ramp"]) - set(RAMP):
                raise CapabilityError(f"transition: ramp keys are {', '.join(RAMP)}")
            if not 1.0 <= float(r["peak"]) <= 8 or r["ease"] not in ("smooth", "linear", "hold"):
                raise CapabilityError("transition: ramp peak 1..8, ease smooth|linear|hold")
        S.register_of({"register": register_for(p)})

    def models(self, backend, params):
        out = ["luigi/motion", "ffmpeg", "asset:client-footage"]
        k = params["kind"]
        if k == "gl":
            out += ["moderngl", f"gl-transitions/{params['name']}"]
        elif k in ("squircle", "foreground", "stripes", "shape", "zoom", "match"):
            out.append("skia-python")
        return out

    # ------------------------------------------------------------------ timing
    def plan(self, p: dict, ctx: dict) -> tuple[dict, float, float, float]:
        """The motion spec of the move (resolved), its start and end, and the output length."""
        fps = float(p["fps"])
        at = S.anchor(p["at"], ctx)
        dur = S.seconds(p["dur"], fps)
        reg = S.register_of({"register": register_for(p)})
        layer = {"id": "move", "kind": "none", "tracks": {}}
        end = at + dur
        cut = at + dur * float(p["cut"])
        hits = [{"t": at, "kind": "start"}]
        kind = p["kind"]
        e = p["ease"]
        if kind == "squircle":
            tr, hits, end = self._squircle_tracks(p, at, dur, hits)
        elif kind == "gl":
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": at + dur, "v": 1.0, "ease": e}]}
            hits += [{"t": at + dur / 2, "kind": "peak"}, {"t": at + dur, "kind": "end"}]
        elif kind == "foreground":
            fg = block(p, "foreground")
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": end, "v": 1.0, "ease": e}]}
            if fg["mode"] == "added":
                fly = fg["fly"]
                dx, dy = WP.unit(fly["direction"])
                r0, r1 = (float(v) for v in fly["rotate"])
                tr["travel"] = [{"t": at, "v": 0.0}, {"t": end, "v": 1.0, "ease": fly["ease"]}]
                spin = fly_spin(fly)
                if spin:  # a steady spin (degrees per second) on top of the rotate range: constant rate, so it reads as a roll
                    tr["rotate"] = [{"t": at, "v": r0}, {"t": end, "v": r1 + spin * (end - at), "ease": "linear"}]
                else:
                    tr["rotate"] = [{"t": at, "v": r0}, {"t": end, "v": r1, "ease": fly["ease"]}]
                hits.append({"t": at + dur / 2, "kind": "cover"})
            hits.append({"t": end, "kind": "end"})
        elif kind in ("stripes", "shape", "luma"):
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": end, "v": 1.0, "ease": e}]}
            hits += [{"t": at + dur / 2, "kind": "peak"}, {"t": end, "kind": "end"}]
        elif kind == "whip":
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": end, "v": 1.0, "ease": e}]}
            hits += [{"t": at + dur / 2, "kind": "peak"}, {"t": end, "kind": "end"}]
        elif kind == "zoom":
            z = block(p, "zoom")
            tr = {"scale_a": [{"t": at, "v": 1.0}, {"t": cut, "v": float(z["peak"]), "ease": z["ease_in"]}],
                  "scale_b": [{"t": cut, "v": float(z["b_from"])}, {"t": end, "v": 1.0, "ease": z["ease_out"]}]}
            hits += [{"t": cut, "kind": "cut"}, {"t": end, "kind": "settle"}]
        elif kind == "match":
            m = block(p, "match")
            settle = cut + float(m["settle"])
            tr = {"push": [{"t": at, "v": 1.0}, {"t": cut, "v": float(m["push"]), "ease": "power2.in"}],
                  "relax": [{"t": cut, "v": 0.0}, {"t": settle, "v": 1.0, "ease": "default"}]}
            hits += [{"t": cut, "kind": "cut"}, {"t": settle, "kind": "settle"}]
            end = max(end, settle)
        else:  # light, smear, cut
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": end, "v": 1.0, "ease": "linear"}]}
            hits += [{"t": cut, "kind": "cut"}, {"t": end, "kind": "end"}]
        layer["tracks"] = tr
        resolved = S.resolve({"fps": fps, "width": p["width"], "height": p["height"], "register": register_for(p), "layers": [layer],
                              "hits": [{"t": h["t"], "kind": h["kind"]} for h in hits]}, ctx)
        resolved["register_values"] = reg
        resolved["cut"] = cut
        total = float(p["duration"]) if p["duration"] else end + 1.2
        return resolved, at, end, total

    def _squircle_tracks(self, p, at, dur, hits):
        sq = {**SQUIRCLE, **p["squircle"]}
        end = at + dur
        ex = {**SQUIRCLE["exit"], **(sq.get("exit") or {})} if sq.get("exit") is not False else None
        ox, oy = (float(v) for v in sq["offset"])
        hold = float(sq["hold"])
        if sq["direction"] == "out":
            tr = {"progress": [{"t": at, "v": 0.0}, {"t": at + dur, "v": 1.0, "ease": p["ease"]}],
                  "x": [{"t": at, "v": 0.0}, {"t": at + dur, "v": ox, "ease": p["ease"]}],
                  "y": [{"t": at, "v": 0.0}, {"t": at + dur, "v": oy, "ease": p["ease"]}]}
            hits.append({"t": at + dur, "kind": "settle"})
            if ex:
                t2, t3 = at + dur + hold, at + dur + hold + float(ex["dur"])
                tr["x"] += [{"t": t2, "v": ox, "hold": False}, {"t": t3, "v": float(ex["to"][0]), "ease": ex["ease"]}]
                tr["y"] += [{"t": t2, "v": oy}, {"t": t3, "v": float(ex["to"][1]), "ease": ex["ease"]}]
                hits.append({"t": t2, "kind": "exit"})
                end = t3
        else:
            t1 = at
            tr = {"x": [], "y": []}
            if ex:
                t1 = at + float(ex["dur"])
                back = {"power3.in": "power3.out", "in_cubic": "out_cubic", "in_expo": "out_expo"}.get(ex["ease"], "default")
                tr["x"] += [{"t": at, "v": float(ex["to"][0])}, {"t": t1, "v": ox, "ease": back}]
                tr["y"] += [{"t": at, "v": float(ex["to"][1])}, {"t": t1, "v": oy, "ease": back}]
                hits.append({"t": t1, "kind": "arrive"})
            t2 = t1 + hold
            tr["progress"] = [{"t": at, "v": 1.0}, {"t": t2, "v": 1.0}, {"t": t2 + dur, "v": 0.0, "ease": p["ease"]}]
            tr["x"] = (tr["x"] or [{"t": at, "v": ox}]) + [{"t": t2, "v": ox}, {"t": t2 + dur, "v": 0.0, "ease": p["ease"]}]
            tr["y"] = (tr["y"] or [{"t": at, "v": oy}]) + [{"t": t2, "v": oy}, {"t": t2 + dur, "v": 0.0, "ease": p["ease"]}]
            hits.append({"t": t2 + dur, "kind": "full_frame"})
            end = t2 + dur
        return tr, hits, end

    # ------------------------------------------------------------------ squircle (P8.1)
    @staticmethod
    def card_rect(st: dict, sq: dict, W: int, H: int) -> tuple[tuple[float, float, float, float], float]:
        """The card at a state: progress 0 is the full-size state (`full` scale and offset, the frame by default),
        1 the matte (width, height); x and y carry the matte offset and the exit."""
        p = float(st["progress"])
        fs = float((sq.get("full") or {}).get("scale", 1.0))
        fo = (sq.get("full") or {}).get("offset", [0.0, 0.0])
        w = W * (fs + (float(sq["width"]) - fs) * p)
        h = H * (fs + (float(sq["height"]) - fs) * p)
        cx = W / 2 + (float(fo[0]) * (1 - p) + float(st["x"])) * W
        cy = H / 2 + (float(fo[1]) * (1 - p) + float(st["y"])) * H
        return (cx - w / 2, cy - h / 2, w, h), float(sq["roundness"]) * max(0.0, min(p, 1.0))

    def _gone(self, move, t, sq, W, H) -> bool:
        rect, _ = self.card_rect(S.state(move, t), sq, W, H)
        x, y, w, h = rect
        return x + w <= 0 or y + h <= 0 or x >= W or y >= H

    def _squircle(self, fa, fb, move, t, sq, W, H, fps, p) -> np.ndarray:
        card_src, base = (fa, fb) if sq["direction"] == "out" else (fb, fa)
        stroke = sq.get("stroke")

        def draw(tt):
            rect, rnd = self.card_rect(S.state(move, tt), sq, W, H)
            return V.card(card_src, rect, rnd, float(sq["smoothness"]), stroke if float(S.state(move, tt)["progress"]) > 0.02 else None)

        shutter, samples = float(p["shutter"]), int(p["samples"])
        a0, a1 = S.state(move, t - 0.5 / fps), S.state(move, t + 0.5 / fps)
        still = all(abs(float(a0[k]) - float(a1[k])) < 1e-4 for k in ("progress", "x", "y"))
        layer = draw(t) if shutter <= 0 or still else MB.accumulate(draw, t, fps, shutter, samples)
        return np.clip(V.over(base, np.asarray(layer)), 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ sources
    def _times(self, p, at, cut, total, fps):
        """Source time and shutter span of a and b per output frame (speed ramps: P4 time's speed keys and integral)."""
        n = int(round(total * fps))
        a0, b0 = float(p["a_start"]), float(p["b_start"])
        if p["ramp"] is None:
            ta = [(a0 + i / fps, 0.0, 1.0) for i in range(n)]
            tb = [(b0 + (i / fps - at), 0.0, 1.0) for i in range(n)]
            return ta, tb, 1
        r = {**RAMP, **p["ramp"]}
        peak = float(r["peak"])
        t_in, t_out = S.seconds(r["in"], fps), S.seconds(r["out"], fps)
        ka, kb = PL.ramp_keys(cut, peak, t_in, t_out, r["ease"])
        ma = time_map(fps, a0, 1e9, ka, 1.0, [], duration=total)
        kb = [dict(k, t=k["t"] - at) for k in kb]
        mb = time_map(fps, b0, 1e9, kb, 1.0, [], duration=max(total - at, 1 / fps))
        sh = float(p["shutter"]) / 360.0

        def rows(m, offset):
            out = []
            for i in range(n):
                j = i - offset
                row = m[min(max(j, 0), len(m) - 1)]
                sp = float(row["speed"])
                out.append((float(row["src"]) + (j / fps if j < 0 else 0.0), sp / fps * sh if sp > 1.5 else 0.0, sp))
            return out

        return rows(ma, 0), rows(mb, int(round(at * fps))), int(math.ceil(peak))

    # ------------------------------------------------------------------ run
    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps = int(p["width"]), int(p["height"]), float(p["fps"])
        ctx = context(inputs, fps, 0.0)
        resolved, at, end, total = self.plan(p, ctx)
        cut = resolved["cut"]
        move = resolved["layers"][0]
        n = int(round(total * fps))
        kind = p["kind"]
        ta, tb, over = self._times(p, at, cut, total, fps)
        a = PL.Source(inputs["a"], W, H, fps * over, float(p["a_start"]))
        b = PL.Source(inputs["b"], W, H, fps * over, float(p["b_start"]))
        b_first = int(round(at * fps))
        sq = {**SQUIRCLE, **p["squircle"]}
        host = GL.Host(p["name"], W, H, p["gl_params"]) if kind == "gl" else None
        notes: list[str] = []
        extra: dict = {}
        fgw = self._foreground_setup(inputs, p, move, at, end, n, fps, W, H, ta, notes, extra, work) if kind == "foreground" else None
        noise = None
        if kind == "luma" and block(p, "luma")["source"] in ("noise", "ink"):
            lu = block(p, "luma")
            noise = WP.value_noise(H, W, float(lu["scale"]) * W / 1440, int(lu["seed"]))
        u_luma = WP.travel_map(H, W, block(p, "luma")["direction"]) if kind == "luma" else None
        bridge = None
        if kind == "smear" and "bridge" in inputs:
            bridge = Layer(inputs["bridge"], W, H, fps, 0.0)
        curve, rows_idx, rows, speeds, t_move = [], [], [], [], 0.0
        tf = [i for i in range(n) if at - 1e-9 <= i / fps < end + 1e-9]
        sel = set(pick(len(tf), 6)) if tf else set()
        sel_frames = {tf[i] for i in sel}
        prev_c = None
        out = work / "transition.mp4"
        with Writer(out, W, H, fps, "h264") as wr:
            for i in range(n):
                t = i / fps
                fa = a.at(ta[i][0], ta[i][1])
                fb = b.at(tb[i][0], tb[i][1]) if i >= b_first else None
                if t < at - 1e-9 or fb is None:
                    frame = fa
                elif t >= end - 1e-9:
                    if kind == "squircle" and not (sq["direction"] == "in" or self._gone(move, t, sq, W, H)):
                        frame = self._squircle(fa, fb, move, t, sq, W, H, fps, p)
                    elif kind == "foreground":
                        frame = self._foreground_after(fgw, fa, fb, i, t)
                    else:
                        frame = fb
                else:
                    t0 = time.time()
                    st = S.state(move, t)
                    if host:
                        frame = host.render(fa, fb, float(st["progress"]))
                    elif kind == "squircle":
                        frame = self._squircle(fa, fb, move, t, sq, W, H, fps, p)
                        rect, _ = self.card_rect(st, sq, W, H)
                        c = (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2, rect[2])
                        if prev_c is not None:
                            speeds.append(float(np.hypot(c[0] - prev_c[0], c[1] - prev_c[1]) + abs(c[2] - prev_c[2]) / 2) * 1080 / W)
                        prev_c = c
                    else:
                        frame, spd = self._render(kind, p, fa, fb, move, t, cut, fps, W, H, fgw, i, noise, u_luma, bridge)
                        if spd is not None:
                            speeds.append(spd)
                    t_move += time.time() - t0
                    curve.append({"frame": i, "t": round(t, 4), **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.items()
                                                                   if k in ("progress", "x", "y", "travel", "rotate", "scale_a", "scale_b", "push", "relax")},
                                  **({"src_a": round(ta[i][0], 4), "src_b": round(tb[i][0], 4), "speed_a": ta[i][2], "speed_b": tb[i][2]} if p["ramp"] else {})})
                wr.write(frame)
                if i in sel_frames:
                    rows.append(np.asarray(frame, np.uint8))
                    rows_idx.append(i)
        a.close()
        b.close()
        if bridge:
            bridge.close()
        if host:
            host.release()
        if fgw is not None:
            fgw["close"]()
        if rows:
            strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        (work / "hits.json").write_text(json.dumps(resolved["hits"], indent=1), encoding="utf-8")
        (work / "curve.json").write_text(json.dumps({"move": move, "frames": curve}, indent=1), encoding="utf-8")
        files = {"video": out, "hits": work / "hits.json", "curve": work / "curve.json"}
        if rows:
            files["strip"] = work / "strip.jpg"
        label = {"squircle": "squircle", "gl": f"gl:{p['name']}"}.get(kind, kind)
        if kind == "foreground":
            label = f"foreground:{block(p, 'foreground')['mode']}"
        m = {"frames": n, "transition_frames": len(curve), "at": round(at, 4), "end": round(end, 4), "cut": round(cut, 4), "duration": round(total, 4),
             "kind": label, "peak_speed_px": round(max(speeds), 2) if speeds else 0.0,
             "blur_samples": int(p["samples"]) if float(p["shutter"]) > 0 else 1, "seconds_per_transition_frame": round(t_move / max(len(curve), 1), 3),
             "register": register_for(p) if isinstance(register_for(p), str) else "custom", **extra}
        if kind == "squircle":
            m["peak_card_speed_px"] = m["peak_speed_px"]
        if p["ramp"]:
            r = {**RAMP, **p["ramp"]}
            m["ramp"] = {"peak": float(r["peak"]), "a_source_span": round(ta[-1][0] - ta[0][0], 3), "max_speed_a": max(x[2] for x in ta),
                         "max_speed_b": max(x[2] for x in tb), "blurred_frames": sum(1 for x in ta + tb if x[1] > 0)}
        if end > total:
            notes.append(f"the move ends at {end:.2f} s, after the output's end ({total:.2f} s)")
        return Output(files=files, metrics=m, qc={"ok": True, "notes": notes})

    # ------------------------------------------------------------------ the new kinds
    def _accumulate(self, fn, t, fps, p, travel_px: float = 0.0):
        """The motion blur pass: fn rendered at sub-frame times over the shutter and averaged. `travel_px` (how far
        the fastest edge moves in one frame) raises the sample count so the copies stay under about 6 px apart (up to
        48): a fast cut-out or band smears smoothly instead of stepping."""
        sh, ns = float(p["shutter"]), int(p["samples"])
        if sh <= 0:
            return fn(t)
        ns = int(min(max(ns, math.ceil(travel_px * sh / 360.0 / 6.0)), 48))
        return MB.accumulate(fn, t, fps, sh, ns)

    def _render(self, kind, p, fa, fb, move, t, cut, fps, W, H, fgw, i, noise, u_luma, bridge):
        """One frame inside the move. Returns (frame, speed in px per frame at 1080 wide or None)."""
        st = S.state(move, t)
        if kind == "foreground":
            return self._foreground(fgw, p, fa, fb, move, t, fps, i, W, H)
        if kind == "stripes":
            s = block(p, "stripes")
            lin = lambda u: u  # noqa: E731: the spec's ease is already in progress

            def draw(tt):
                rv, lay = WP.stripes_layers(H, W, float(S.state(move, tt)["progress"]), s["colors"], s["direction"], float(s["band"]),
                                            float(s["stagger"]), float(s["wave"]), float(s["waves"]), lin)
                return np.concatenate([lay, rv[..., None] * 255.0], axis=2)  # bands premultiplied RGBA, then the reveal
            n_ = len(s["colors"])
            span = 1.0 - float(s["stagger"]) * (n_ - 1)
            dp = abs(float(S.state(move, t + 0.5 / fps)["progress"]) - float(S.state(move, t - 0.5 / fps)["progress"]))
            travel = dp / max(span, 1e-3) * (1.0 + float(s["band"]) * n_) * math.hypot(W, H)
            sh, ns = float(p["shutter"]), int(p["samples"])
            ns = int(min(max(ns, math.ceil(travel * sh / 360.0 / 6.0)), 48))
            offs = MB.offsets(fps, sh, ns) if sh > 0 else [0.0]
            acc = None
            for o in offs:
                f_ = draw(t + o)
                acc = f_ if acc is None else acc + f_
            acc /= len(offs)
            return WP.stripes_compose(fa, fb, acc[..., 4] / 255.0, acc[..., :4]), travel * 1080 / W
        if kind == "shape":
            s = block(p, "shape")
            asp = float(s["aspect"])
            cx, cy = float(s["center"][0]) * W, float(s["center"][1]) * H
            full = WP.cover_scale(cx, cy, W, H, H * asp, H, "circle" if s["shape"] in ("circle", "squircle") else s["shape"])
            if s["shape"] == "svg":
                full *= 1.6

            def mat(tt):
                pr = float(S.state(move, tt)["progress"])
                size = pr * full if s["direction"] == "open" else (1 - pr) * full
                if size <= 1e-4:
                    return np.zeros((H, W, 1), np.float32)
                return WP.shape_matte(s["shape"], size, W, H, s["center"], asp, s["svg"], float(s["roundness"]), float(s["smoothness"]),
                                      float(s["rotate"]))[..., None]
            m = self._accumulate(mat, t, fps, p)[..., 0]
            m = np.clip(m, 0, 1)
            frame = WP.mix(fa, fb, m) if s["direction"] == "open" else WP.mix(fb, fa, m)
            if s.get("stroke") and float(s["stroke"].get("width", 0)) > 0:
                ring = np.clip(m * (1 - m) * 4, 0, 1)
                ring = np.clip(WP.IO.gauss(ring, float(s["stroke"]["width"]) * W / 4) * 2.5, 0, 1)
                col = np.array(WP.hex_rgb(s["stroke"].get("color", "#fff8ee")), np.float32)
                frame = frame * (1 - ring[..., None]) + col * ring[..., None]
            return np.clip(frame, 0, 255).astype(np.uint8), None
        if kind == "luma":
            s = block(p, "luma")
            key = WP.luma_key(s["source"], fa, fb, u_luma, noise, 6.0 * W / 1440, bool(s["invert"]))
            r = WP.luma_reveal(key, float(st["progress"]), float(s["softness"]))
            return np.clip(WP.mix(fa, fb, r), 0, 255).astype(np.uint8), None
        if kind == "whip":
            s = block(p, "whip")
            ext = W if s["direction"] in ("left", "right") else H
            o0, o1 = float(S.state(move, t - 0.5 / fps)["progress"]), float(S.state(move, t + 0.5 / fps)["progress"])
            speed = abs(o1 - o0) * ext
            blur = speed * float(p["shutter"]) / 360.0
            return PL.whip(fa, fb, float(st["progress"]), s["direction"], blur), speed * 1080 / W
        if kind == "zoom":
            z = block(p, "zoom")
            before = t < cut - 1e-9
            plate = fa if before else fb
            img = PL._sk_image(plate)
            tgt = z["target"] if before or not z["b_target"] else z["b_target"]

            def draw(tt):
                stt = S.state(move, tt)
                if before:
                    s_ = float(stt["scale_a"]) if tt < cut else float(z["peak"])
                else:
                    s_ = float(stt["scale_b"]) if tt >= cut else float(z["b_from"])
                return PL.transform(plate, s_, tgt, (0.0, 0.0), image=img)
            s0 = float(S.state(move, t - 0.5 / fps)["scale_a" if before else "scale_b"])
            s1 = float(S.state(move, t + 0.5 / fps)["scale_a" if before else "scale_b"])
            travel = abs(s1 - s0) * math.hypot(W, H) / 2
            return np.clip(self._accumulate(draw, t, fps, p, travel), 0, 255).astype(np.uint8), travel * 1080 / W
        if kind == "light":
            li = block(p, "light")
            rise, decay = S.seconds(li["rise"], fps), S.seconds(li["decay"], fps)
            amt = float(li["amount"]) * PL.envelope(t, cut, rise, decay)
            plate = fa if t < cut - 1e-9 else fb
            return PL.light(plate, amt, li["kind"], float(st["progress"]), li["color"], li["center"], li["direction"]), None
        if kind == "smear":
            s = block(p, "smear")
            before = t < cut - 1e-9
            half_in, half_out = max(cut - (move["tracks"]["progress"][0]["t"]), 1e-6), max(move["tracks"]["progress"][-1]["t"] - cut, 1e-6)
            if before:
                u = (t - (cut - half_in)) / half_in
                amt = float(s["amount"]) * u * u
                plate, d = fa, s["direction"]
            else:
                u = (t - cut) / half_out
                amt = float(s["amount"]) * (1 - u) ** 2
                plate, d = fb, {"left": "right", "right": "left", "up": "down", "down": "up"}[s["direction"]]
                if bridge is not None and (t - cut) * fps < int(s["bridge_frames"]):
                    br = bridge.frame(int(round((t - cut) * fps)))[..., :3].astype(np.float32)
                    plate = np.clip(WP.IO.gauss(br, float(s["bridge_blur"]) * W / 1440), 0, 255).astype(np.uint8)
            return PL.smear(plate, amt, d, int(s["seed"])), amt * W * 1080 / W
        if kind == "match":
            mm = block(p, "match")
            before = t < cut - 1e-9
            if before:
                img = PL._sk_image(fa)

                def draw(tt):
                    return PL.transform(fa, float(S.state(move, min(tt, cut - 1e-6))["push"]), mm["a_point"], (0.0, 0.0), image=img)
                return np.clip(self._accumulate(draw, t, fps, p), 0, 255).astype(np.uint8), None
            sc, shf = PL.align(mm["b_point"], float(mm["b_size"]), mm["a_point"], float(mm["a_size"])) if mm["align"] else (1.0, (0.0, 0.0))
            sc *= float(mm["push"])
            img = PL._sk_image(fb)

            def drawb(tt):
                r = float(S.state(move, max(tt, cut))["relax"])
                s_ = sc + (1.0 - sc) * r
                sh_ = (shf[0] * (1 - r), shf[1] * (1 - r))
                s_ = max(s_, PL.min_cover_scale(mm["b_point"], sh_))
                return PL.transform(fb, s_, mm["b_point"], sh_, image=img)
            return np.clip(self._accumulate(drawb, t, fps, p), 0, 255).astype(np.uint8), None
        # cut
        return (fa if t < cut - 1e-9 else fb), None

    # ------------------------------------------------------------------ foreground wipe
    def _foreground_setup(self, inputs, p, move, at, end, n, fps, W, H, ta, notes, extra, work):
        fg = block(p, "foreground")
        st: dict = {"fg": fg}
        sw, sh = max(64, W // 4) // 2 * 2, max(64, H // 4) // 2 * 2
        if fg["mode"] == "found":
            if "matte" not in inputs:
                raise CapabilityError("transition: foreground found needs the subject's matte (input `matte`: matte's cutout.mov or mask.mp4)")
            ms = float(fg["matte_start"])
            # first pass, small: the matte over the move, its quality, path and leading edge
            low = Layer(inputs["matte"], sw, sh, fps, 0.0)
            alphas, idx = [], []
            frames_total = 0
            for i in range(n):
                j = int(round((ta[i][0] - ms) * fps))
                if j < 0:
                    continue
                f = low.frame(j)
                if low.i < j:  # the matte has ended
                    break
                frames_total = j + 1
                if at - 1e-9 <= i / fps < end + 1e-9 or (fg["subject"] == "over" and i / fps >= end and fg["carry"]):
                    alphas.append(to_alpha(f, low.has_alpha))
                    idx.append(i)
            low.close()
            if not alphas:
                raise CapabilityError("transition: the matte has no frames over the move (check matte_start against a_start and at)")
            in_move = [k for k, i in enumerate(idx) if i / fps < end + 1e-9]
            q = WP.matte_quality([alphas[k] for k in in_move])
            path = WP.bbox_path([alphas[k] for k in in_move])
            direction = fg["direction"]
            if direction == "auto":
                pts = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in path if b]
                if len(pts) >= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > 0.02:
                    direction = [pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]]
                else:
                    direction = "up"
                    notes.append("foreground: the subject hardly moves over the move; direction set to up (give `direction`)")
            use_fallback = fg["fallback"] == "always" or (fg["fallback"] == "auto" and q["weak"])
            if q["weak"] and fg["fallback"] == "never":
                notes.append(f"foreground: the matte is weak ({q['bad_share']:.0%} of frames empty or jumping) and the fallback is off")
            if use_fallback:
                notes.append("foreground: shape wipe following the subject's bounding path (the matte " + ("is weak" if q["weak"] else "fallback was asked for") + ")")
            reveals, speeds = self._trail(fg, move, fps, [idx[k] for k in in_move], [alphas[k] for k in in_move],
                                          [path[k] for k in in_move], use_fallback, direction, W, H)
            cover = max(in_move, key=lambda k: float(alphas[k].mean()))
            extra.update(matte_quality=q, fallback=bool(use_fallback), direction=[round(v, 3) for v in WP.unit(direction)],
                         cover_frame=idx[cover], cover_share=round(float(alphas[cover].mean()), 4), edge="trail")
            st.update(direction=direction, reveals=reveals, trail_speed=speeds, path={idx[k]: path[k] for k in in_move}, fallback=use_fallback,
                      matte=Layer(inputs["matte"], W, H, fps, 0.0), ms=ms, last=frames_total - 1, ta=ta)
            st["close"] = st["matte"].close
        else:
            if "asset" not in inputs:
                raise CapabilityError("transition: foreground added needs a cut-out (input `asset`, an RGBA PNG)")
            im = np.asarray(Image.open(inputs["asset"]).convert("RGBA"))
            asset = WP.trim(im)
            fly = fg["fly"]
            dx, dy = WP.unit(fly["direction"])
            hgt = float(fly["height"])
            ow = hgt * H * asset.shape[1] / asset.shape[0] / W  # share of the frame width
            # start fully off the frame against the travel, end fully off along it (centre shares)
            reach_x = 0.5 + ow / 2 + 0.06
            reach_y = 0.5 + hgt / 2 + 0.06
            k = min(reach_x / abs(dx) if abs(dx) > 1e-6 else 1e9, reach_y / abs(dy) if abs(dy) > 1e-6 else 1e9)
            k = max(k, 0.0)
            perp = float(fly["y"]) - 0.5
            start = (0.5 - dx * k - dy * perp, 0.5 - dy * k + dx * perp)
            stop = (0.5 + dx * k - dy * perp, 0.5 + dy * k + dx * perp)
            st.update(asset=asset, start=start, stop=stop, height=hgt, direction=fly["direction"], lead=0.0)
            st["close"] = lambda: None
            # the cut-out's trail, worked out ahead on the small grid from its known flight
            gw, gh = WP.trail_grid(W, H)
            frames = [i for i in range(n) if at - 1e-9 <= i / fps < end + 1e-9]
            lows = []
            for i in frames:
                s_ = S.state(move, i / fps)
                tv = float(s_["travel"])
                cx, cy = start[0] + (stop[0] - start[0]) * tv, start[1] + (stop[1] - start[1]) * tv
                if fly_spin(fly):
                    # spinning: the trail follows the circle inside the cut-out, which every turn of it covers, so a long
                    # cut-out sweeping its ends round never opens b ahead of itself
                    r_px = 0.46 * min(asset.shape[0], asset.shape[1]) * hgt * gh / asset.shape[0]
                    yy, xx = np.mgrid[0:gh, 0:gw]
                    lows.append(((xx + 0.5 - cx * gw) ** 2 + (yy + 0.5 - cy * gh) ** 2 < r_px ** 2).astype(np.float32))
                else:
                    lows.append(WP.place(asset, gw, gh, cx, cy, hgt, float(s_["rotate"]))[..., 3].astype(np.float32) / 255.0)
            if frames:
                st["reveals"], st["trail_speed"] = self._trail(fg, move, fps, frames, lows, [None] * len(frames), False, fly["direction"], W, H)
            else:
                st["reveals"], st["trail_speed"] = {}, {}
            extra["edge"] = "trail"
            extra.update(asset_px=[int(asset.shape[1]), int(asset.shape[0])], fly_from=[round(v, 3) for v in start], fly_to=[round(v, 3) for v in stop])
        st["u"] = WP.travel_map(H, W, st["direction"])
        st["lead"] = 0.0
        st["fps"] = fps
        return st

    def _trail(self, fg, move, fps, frames, alphas, path, use_fallback, direction, W, H):
        """The found wipe's reveal per frame, on a small grid: the region the subject has covered so far plus
        everything behind it along its travel, with a soft edge (`spread`, a share of the frame's short side) that
        reaches out from that region as the move progresses, so the last of a is eaten from the subject's trail
        outward and is gone exactly at the move's end. No straight line, no separate layer: the edge always has the
        subject's shape. Monotonic per pixel (nothing un-reveals)."""
        gw, gh = WP.trail_grid(W, H)
        soft = max(2.0, float(fg["spread"]) * min(gw, gh))
        regions, region = [], np.zeros((gh, gw), np.float32)
        for k, a_ in enumerate(alphas):
            if use_fallback and path[k] is not None:
                m = WP.shape_from_box(path[k], gw, gh, float(fg["grow"]))
            else:
                m = WP.IO.resize(a_, gw, gh)
            region = np.maximum(region, WP.behind(m > 0.5, direction) if fg["behind"] else (m > 0.5).astype(np.float32))
            regions.append(region.copy())
        d_end = WP.signed_distance(regions[-1]) if regions else np.zeros((gh, gw), np.float32)
        far = float(np.max(d_end[np.isfinite(d_end)])) if np.isfinite(d_end).any() else float(math.hypot(gw, gh))
        reach_end = max(far, 0.0) + soft
        reveals, speeds = {}, {}
        prev, prev_reach = np.zeros((gh, gw), np.float32), 0.0
        for k, i in enumerate(frames):
            pr = float(S.state(move, i / fps)["progress"])
            reach = reach_end * pr ** float(fg["spread_ease"])
            r = WP.trail_reveal(regions[k], reach, soft) * min(1.0, pr / 0.15 if pr < 0.15 else 1.0)
            if k == len(frames) - 1 and pr >= 0.999:
                r = np.ones_like(r)
            r = np.maximum(prev, r)
            speeds[i] = round(max(reach - prev_reach, 0.0) * 1080 / gw, 2)
            reveals[i], prev, prev_reach = r, r, reach
        return reveals, speeds

    def _matte_full(self, fgw, i):
        j = int(round((fgw["ta"][i][0] - fgw["ms"]) * fgw["fps"]))
        if j < 0 or j > fgw["last"]:
            return None, None
        f = fgw["matte"].frame(j)
        al = to_alpha(f, fgw["matte"].has_alpha)
        fgc = f[..., :3] if fgw["matte"].has_alpha else None
        return al, fgc

    def _foreground(self, fgw, p, fa, fb, move, t, fps, i, W, H):
        fg = fgw["fg"]
        st = S.state(move, t)
        pr = float(st["progress"])
        feather = float(fg["feather"])
        if fg["mode"] == "found":
            al, fgc = self._matte_full(fgw, i)
            if al is None:
                al = np.zeros((H, W), np.float32)
            win = al
            if fgw["fallback"] and fgw["path"].get(i):
                win = WP.shape_from_box(fgw["path"][i], W, H, float(fg["grow"]))
            small = fgw["reveals"].get(i)
            r = np.clip(WP.IO.resize(small, W, H), 0, 1) if small is not None else np.full((H, W), pr, np.float32)
            if fg["subject"] == "window" or fgw["fallback"]:
                r = np.maximum(r, WP.feather_matte(win, feather * 0.25 * min(W, H)) if win is al else win)
                frame = WP.mix(fa, fb, r)
            else:
                frame = WP.mix(fa, fb, r)
                keep = al
                if not fg["carry"]:  # the subject leaves with the old shot: it fades over the last quarter of the move
                    keep = al * (1.0 - float(WP.IO.smoothstep(0.75, 1.0, np.float32(pr))))
                src = fgc if fgc is not None else fa
                frame = frame * (1 - keep[..., None]) + src[..., :3].astype(np.float32) * keep[..., None]
            return np.clip(frame, 0, 255).astype(np.uint8), fgw["trail_speed"].get(i)
        # added: the cut-out flown across on the spec's tracks, drawn over the shutter
        sx, sy = fgw["start"], fgw["stop"]

        def draw(tt):
            s_ = S.state(move, tt)
            tv = float(s_["travel"])
            cx, cy = sx[0] + (sy[0] - sx[0]) * tv, sx[1] + (sy[1] - sx[1]) * tv
            return WP.place(fgw["asset"], W, H, cx, cy, fgw["height"], float(s_["rotate"])).astype(np.float32)
        tv0, tv1 = float(S.state(move, t - 0.5 / fps)["travel"]), float(S.state(move, t + 0.5 / fps)["travel"])
        travel_px = abs(tv1 - tv0) * math.hypot((sy[0] - sx[0]) * W, (sy[1] - sx[1]) * H)
        lay = self._accumulate(draw, t, fps, p, travel_px)
        al = np.clip(lay[..., 3] / 255.0, 0, 1)
        small = fgw["reveals"].get(i)
        r = np.clip(WP.IO.resize(small, W, H), 0, 1) if small is not None else np.full((H, W), pr, np.float32)
        if fg["subject"] == "window":
            r = np.maximum(r, al)
            frame = WP.mix(fa, fb, r)
        else:
            frame = WP.mix(fa, fb, r)
            frame = frame * (1 - al[..., None]) + lay[..., :3] * al[..., None]
        return np.clip(frame, 0, 255).astype(np.uint8), max(travel_px * 1080 / W, fgw["trail_speed"].get(i) or 0.0)

    def _foreground_after(self, fgw, fa, fb, i, t):
        """After the move: b, with a's subject still in front when it stays in the shot (subject over, carry)."""
        fg = fgw["fg"]
        if fg["mode"] == "found" and fg["subject"] == "over" and fg["carry"] and not fgw["fallback"]:
            al, fgc = self._matte_full(fgw, i)
            if al is not None and al.max() > 0.02:
                j = int(round((fgw["ta"][i][0] - fgw["ms"]) * fgw["fps"]))
                left = fgw["last"] - j
                if left < 6:  # the matte ends before the output does: fade the subject out over its last 6 frames
                    al = al * (left / 6.0)
                src = fgc if fgc is not None else fa
                fr = fb[..., :3].astype(np.float32) * (1 - al[..., None]) + src[..., :3].astype(np.float32) * al[..., None]
                return np.clip(fr, 0, 255).astype(np.uint8)
        return fb


def asset_from_cutout(cutout: Path, out: Path, t: float = 0.0, w: int = 1080, h: int = 1920) -> Path:
    """One frame of matte's cutout.mov as an RGBA PNG, trimmed to its alpha: an added-mode asset from footage."""
    lay = Layer(cutout, w, h, 30, t)
    f = np.asarray(lay.frame(0))
    lay.close()
    Image.fromarray(WP.trim(f)).save(out)
    return out
