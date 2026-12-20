"""Hand-drawn annotation and callouts with leader lines.

The stroke draw-on lives here (decision 4 of the P8 record: trim paths are Later, so the minimal draw-on is built
inside hand_drawn and becomes the trim-path base when that is picked up):

    trim(path, start, end)          the part of a skia path between two fractions of its total length (all contours)
    tapered(canvas, pts, p, ...)    a polyline drawn on to fraction p with a pen's taper (thin start and tail)

kind draw (hand drawn):

    {"kind": "draw", "shape": "circle", "around": {"id": "headline", "word": 2, "pad": 0.25}, "color": "#E4572E",
     "width": 9, "texture": "marker", "dur": 0.6, "in": "word:3", "seed": 4}

Shapes: circle (a loose loop that overlaps its start, as a hand draws it), underline, double_underline, arrow
(`from` and `to` points, `bend`), check, cross, scribble (a zigzag highlight), box, bracket, burst (short strokes
around a point), heart. A target is `box` [x, y, w, h] (fractions of the frame) or `around` a text element's word
(`word` index in reading order, `words` [first, last], or the whole element). Textures: marker (default), pen (thin), highlighter (wide,
see-through, drawn under the text when `z` is lower). `wobble` 0..1 sets the hand's unsteadiness, `seed` the hand.
The default texture is pen (round 1 pick). Exit: fade (default), undraw (the stroke withdraws), cut. `label` adds a word in Caveat beside it.

kind callout (a label tied to a point by a leader line):

    {"kind": "callout", "anchor": [0.46, 0.55], "label": "Saffron + 13 herbs", "sub": "cold-infused", "side": "right"}

Styles: card (the default, Ravindra's round 3 pick: a target point with a ripple, a leader and a solid white card;
`card` {"color": "#1A1410"} with a light `color` makes the dark card), line (a dot, a leader that runs out on a diagonal and then under the label), pill (a ring on the point, a
straight leader to a label in a rounded pill), hand (a hand-drawn leader with an arrowhead onto the point, the label in
Caveat). The dot pops, the leader draws on, the label rises from under its line as the leader arrives; the exit runs it
back. `elbow` [dx, dy] (fractions of the frame) moves the bend; `anchor_tracks` {"x": keyframes, "y": keyframes}
moves the point (keyframed by hand; Luigi does not track subjects with text). Callouts belong on still parts of the
picture (round 1): with a plate, the capability measures how far the picture under a fixed anchor moves during the
callout; past 1.5% of the frame width `anchor_motion` fail (default) makes qc fail, warn notes it, off skips. An
anchor with `anchor_tracks` is checked against its own keyframes instead.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..contract import CapabilityError
from ..motion import eases as E
from ..motion import spec as S
from .scene import Element, TextBlock, paint, rgba, sk

SHAPES = ("circle", "underline", "double_underline", "arrow", "check", "cross", "scribble", "box", "bracket", "burst", "heart")
TEXTURES = {"marker": {"alpha": 0.95, "width": 1.0, "taper": True}, "pen": {"alpha": 1.0, "width": 0.45, "taper": True},
            "highlighter": {"alpha": 0.42, "width": 3.2, "taper": False}}
STYLES = ("line", "pill", "hand", "card")


# ------------------------------------------------------------------------------------------------ draw-on base
def trim(path, start: float, end: float):
    """The trim-path base: the part of `path` between fractions start and end of its whole length, across contours."""
    s = sk()
    pm = s.PathMeasure(path, False)
    lens = []
    while True:
        lens.append(pm.getLength())
        if not pm.nextContour():
            break
    total = sum(lens)
    out = s.Path()
    a, b = max(0.0, start) * total, min(1.0, end) * total
    if b <= a or total <= 0:
        return out
    pm = s.PathMeasure(path, False)
    acc = 0.0
    for ln in lens:
        lo, hi = max(a, acc), min(b, acc + ln)
        if hi > lo:
            seg = s.Path()  # skia-python's getSegment does not append to a path that has contours: add each piece
            pm.getSegment(lo - acc, hi - acc, seg, True)
            out.addPath(seg)
        acc += ln
        if not pm.nextContour():
            break
    return out


def _cum(pts: np.ndarray) -> np.ndarray:
    d = np.hypot(*(pts[1:] - pts[:-1]).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def tapered(canvas, pts, p: float, color, width: float, alpha: float = 1.0, taper: bool = True, p0: float = 0.0) -> None:
    """A polyline drawn on from fraction p0 to p of its length, width tapering like a pen (thinner at the start and the
    tail). Drawn as overlapping round-capped chunks."""
    s = sk()
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2 or p <= p0:
        return
    cum = _cum(pts)
    L = cum[-1]
    if L <= 0:
        return
    n = max(8, min(90, int(L / max(2.0, width * 0.6))))
    r, g, b, _ = rgba(color)
    for i in range(n):
        s0, s1 = i / n, (i + 1) / n
        if s1 <= p0 or s0 >= p:
            continue
        s0, s1 = max(s0, p0), min(s1, p)
        mid = (s0 + s1) / 2
        w = width
        if taper:
            w *= max(0.35, min(1.0, (mid / 0.08) ** 0.5) * min(1.0, ((1 - mid) / 0.14) ** 0.6))
        seg = _sub(pts, cum, s0 * L, s1 * L)
        path = s.Path()
        path.moveTo(*seg[0])
        for q in seg[1:]:
            path.lineTo(*q)
        pa = s.Paint(AntiAlias=True, Color=s.Color(r, g, b, 255), Style=s.Paint.kStroke_Style, StrokeWidth=float(w),
                     StrokeCap=s.Paint.kRound_Cap, StrokeJoin=s.Paint.kRound_Join)
        canvas.drawPath(path, pa)


def _sub(pts, cum, a, b):
    out = [_at(pts, cum, a)]
    for j in range(len(cum)):
        if a < cum[j] < b:
            out.append(tuple(pts[j]))
    out.append(_at(pts, cum, b))
    return out


def _at(pts, cum, d):
    j = int(np.searchsorted(cum, d, side="right")) - 1
    j = max(0, min(len(pts) - 2, j))
    seg = cum[j + 1] - cum[j]
    u = 0.0 if seg <= 0 else (d - cum[j]) / seg
    return (pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u, pts[j][1] + (pts[j + 1][1] - pts[j][1]) * u)


# ------------------------------------------------------------------------------------------------ hand shapes
class Hand:
    """A seeded hand: smooth wobble from a few sines with random phases."""

    def __init__(self, seed: int, wobble: float):
        rnd = random.Random(seed)  # nosec B311: a drawing hand, not security
        self.ph = [rnd.random() * 6.283 for _ in range(8)]
        self.w = wobble
        self.rnd = rnd

    def n(self, u: float, k: int = 0) -> float:
        return (math.sin(6.283 * 1.3 * u + self.ph[k % 8]) * 0.6 + math.sin(6.283 * 3.1 * u + self.ph[(k + 3) % 8]) * 0.3
                + math.sin(6.283 * 7.7 * u + self.ph[(k + 5) % 8]) * 0.1) * self.w


def strokes(shape: str, box, hand: Hand, a=None, b=None, bend: float = 0.25, passes: int = 1) -> list[np.ndarray]:
    """Polylines (frame px) for a shape around box (x0, y0, x1, y1), or from a to b (arrow)."""
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    S_ = max(w, h, 1.0)
    out = []
    if shape == "circle":
        rx, ry = w / 2 * 1.04 + h * 0.08, h / 2 * 1.45  # a loop drawn round words clears their caps and descenders
        st = math.radians(-150 + hand.n(0.1, 1) * 30)
        turns = 1.12 + 0.1 * (passes - 1)
        pts = []
        for i in range(160):
            u = i / 159
            ang = st + u * turns * 2 * math.pi
            drift = 1.0 + 0.06 * u + hand.n(u, 2) * 0.08
            pts.append((cx + math.cos(ang) * rx * drift + hand.n(u, 3) * S_ * 0.02, cy + math.sin(ang) * ry * drift + hand.n(u, 4) * S_ * 0.02))
        out.append(np.array(pts))
    elif shape in ("underline", "double_underline"):
        rows = 2 if shape == "double_underline" else 1
        for r in range(rows):
            yb = y1 + h * 0.08 + r * h * 0.16
            pts = []
            for i in range(60):
                u = i / 59
                x = x0 - w * 0.03 + u * w * 1.06
                pts.append((x, yb - math.sin(u * math.pi) * h * 0.05 + hand.n(u, r + 1) * h * 0.05 - u * h * 0.04))
            out.append(np.array(pts))
    elif shape == "arrow":
        if a is None or b is None:
            raise CapabilityError("typemotion: an arrow needs from and to")
        (ax, ay), (bx, by) = a, b
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        nx, ny = -dy / max(L, 1), dx / max(L, 1)
        pts = []
        for i in range(60):
            u = i / 59
            off = math.sin(u * math.pi) * bend * L + hand.n(u, 1) * L * 0.02
            pts.append((ax + dx * u + nx * off, ay + dy * u + ny * off))
        out.append(np.array(pts))
        tx, ty = pts[-1][0] - pts[-6][0], pts[-1][1] - pts[-6][1]
        ang = math.atan2(ty, tx)
        hl = min(L * 0.2, 0.08 * L + 40)
        for side in (1, -1):
            aa = ang + math.pi - side * math.radians(28 + hand.n(0.3, side + 2) * 8)
            out.append(np.array([(bx + math.cos(aa) * hl * i / 9, by + math.sin(aa) * hl * i / 9) for i in range(10)][::-1]))
    elif shape == "check":
        p1 = (x0 + w * 0.05, cy + h * 0.05)
        p2 = (x0 + w * 0.38, y1 - h * 0.02)
        p3 = (x1 + w * 0.05, y0 - h * 0.15)
        pts = [_lerp(p1, p2, i / 20) for i in range(21)] + [_lerp(p2, p3, i / 30) for i in range(1, 31)]
        out.append(_wob(np.array(pts), hand, S_ * 0.015))
    elif shape == "cross":
        out.append(_wob(np.array([_lerp((x0, y0), (x1, y1), i / 30) for i in range(31)]), hand, S_ * 0.015))
        out.append(_wob(np.array([_lerp((x1, y0), (x0, y1), i / 30) for i in range(31)]), hand, S_ * 0.015, 2))
    elif shape == "scribble":
        n = max(3, int(w / max(h * 0.55, 1)))
        pts = []
        for i in range(n * 2 + 1):
            u = i / (n * 2)
            pts.append((x0 + w * u, y1 - h * 0.12 if i % 2 == 0 else y0 + h * 0.12))
        out.append(_wob(_densify(np.array(pts), 8), hand, h * 0.04))
    elif shape == "box":
        pts = [(x0, y0), (x1, y0 - h * 0.03), (x1 + w * 0.01, y1), (x0 - w * 0.01, y1 + h * 0.02), (x0 + w * 0.02, y0 - h * 0.06)]
        out.append(_wob(_densify(np.array(pts), 20), hand, S_ * 0.012))
    elif shape == "bracket":
        pts = [(x0 + w * 0.08, y0), (x0, y0 + h * 0.06), (x0, y1 - h * 0.06), (x0 + w * 0.08, y1)]
        out.append(_wob(_densify(np.array(pts), 14), hand, S_ * 0.008))
    elif shape == "burst":
        r0, r1 = S_ * 0.62, S_ * 0.95
        for j in range(5):
            ang = math.radians(-160 + j * 35 + hand.n(j / 5, j) * 10)
            out.append(np.array([(cx + math.cos(ang) * (r0 + (r1 - r0) * i / 9), cy + math.sin(ang) * (r0 + (r1 - r0) * i / 9)) for i in range(10)]))
    elif shape == "heart":
        pts = []
        for i in range(120):
            u = i / 119 * 2 * math.pi
            hx = 16 * math.sin(u) ** 3
            hy = 13 * math.cos(u) - 5 * math.cos(2 * u) - 2 * math.cos(3 * u) - math.cos(4 * u)
            pts.append((cx + hx / 34 * w, cy - hy / 32 * h))
        out.append(_wob(np.array(pts), hand, S_ * 0.01))
    else:
        raise CapabilityError(f"typemotion: draw shape is one of {', '.join(SHAPES)}")
    return out


def _lerp(a, b, u):
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def _densify(pts: np.ndarray, k: int) -> np.ndarray:
    out = []
    for i in range(len(pts) - 1):
        for j in range(k):
            out.append(_lerp(pts[i], pts[i + 1], j / k))
    out.append(tuple(pts[-1]))
    return np.array(out)


def _wob(pts: np.ndarray, hand: Hand, amp: float, k: int = 0) -> np.ndarray:
    n = len(pts)
    out = pts.copy()
    for i in range(n):
        u = i / max(1, n - 1)
        out[i, 0] += hand.n(u, k) * amp
        out[i, 1] += hand.n(u, k + 1) * amp
    return out


def _target(ctx, s: dict):
    if s.get("box"):
        x, y, w, h = s["box"]
        return (x * ctx.W, y * ctx.H, (x + w) * ctx.W, (y + h) * ctx.H)
    ar = s.get("around")
    if ar:
        el = ctx.elements.get(ar.get("id"))
        if el is None:
            raise CapabilityError(f"typemotion: around names {ar.get('id')!r}, which is not an earlier element")
        if ar.get("words"):
            a, z = ar["words"]
            bs = [el.word_box(i) for i in range(int(a), int(z) + 1)]
            b = (min(x[0] for x in bs), min(x[1] for x in bs), max(x[2] for x in bs), max(x[3] for x in bs))
        else:
            b = el.word_box(ar.get("word"))
        pad = float(ar.get("pad", 0.2)) * (b[3] - b[1])
        return (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    return None


class DrawEl(Element):
    kind = "draw"
    keys = {"text_role", "shape", "box", "around", "from", "to", "bend", "color", "width", "texture", "dur", "wobble", "seed", "passes", "exit", "exit_dur",
            "ease", "label", "label_at", "label_size", "label_color"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        shape = s.get("shape", "circle")
        if shape not in SHAPES:
            raise CapabilityError(f"typemotion: draw shape is one of {', '.join(SHAPES)}")
        tex = s.get("texture", "pen")  # round 1 pick: pen
        if tex not in TEXTURES:
            raise CapabilityError(f"typemotion: texture is one of {', '.join(TEXTURES)}")
        self.tex = TEXTURES[tex]
        box = _target(ctx, s)
        a = ctx.xy(s["from"]) if s.get("from") else None
        b = ctx.xy(s["to"]) if s.get("to") else None
        if box is None and shape != "arrow":
            raise CapabilityError("typemotion: a draw needs box or around (or from and to for an arrow)")
        if box is None:
            box = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        self.box = box
        hand = Hand(int(s.get("seed", 3)), float(s.get("wobble", 0.5)))
        self.strokes = strokes(shape, box, hand, a, b, float(s.get("bend", 0.25)), int(s.get("passes", 1)))
        lens = [float(_cum(p)[-1]) for p in self.strokes]
        self.dur = float(s.get("dur", 0.55)) * float(ctx.reg.get("dur_scale", 1.0))
        gap = 0.06
        tot = sum(lens) or 1.0
        draw_t = max(0.05, self.dur - gap * (len(lens) - 1))
        self.sched, t = [], 0.0
        for ln in lens:
            d = draw_t * ln / tot
            self.sched.append((t, d))
            t += d + gap
        self.curve = E.canonical(s.get("ease", "in_out"), ctx.reg)
        self.width = float(s.get("width", 9)) * ctx.k * self.tex["width"]
        self.color = s.get("color", "#E4572E")
        self.exit = s.get("exit", "fade")
        if self.exit not in ("fade", "undraw", "cut"):
            raise CapabilityError("typemotion: draw exit is fade, undraw or cut")
        self.label = None
        if s.get("label"):
            at = s.get("label_at") or [(box[2] + 0.02 * ctx.W) / ctx.W, (box[1] + box[3]) / 2 / ctx.H]
            self.label = TextBlock(ctx, s["label"], "Caveat", 700, float(s.get("label_size", 0.045)), at, "center", None, "left",
                                   color=s.get("label_color", self.color), entrance="word_rise", text_role=s.get("text_role", "hand_drawn_note"))

    def paint(self, canvas, t, opacity):
        tt = t - self.t_in
        ed = float(self.s.get("exit_dur", 0.35))
        tex_ = t - (self.t_out - ed)
        a = opacity * self.tex["alpha"]
        p0 = 0.0
        if tex_ > 0 and self.exit == "fade":
            a *= 1 - min(1.0, tex_ / ed)
        elif tex_ > 0 and self.exit == "undraw":
            p0 = E.curve(E.canonical("in_cubic"), min(1.0, tex_ / ed), ed)
        if a <= 0.003:
            return
        canvas.saveLayerAlpha(None, int(round(255 * a)))
        for pts, (st, d) in zip(self.strokes, self.sched, strict=True):
            u = (tt - st) / max(d, 1e-3)
            if u <= 0:
                continue
            p = E.curve(self.curve, min(1.0, u), d)
            tapered(canvas, pts, p, self.color, self.width, 1.0, self.tex["taper"], p0)
        canvas.restore()
        if self.label:
            self.label.draw(canvas, t, self.t_in + self.dur * 0.6, self.t_out, opacity)

    def rest_bounds(self):
        allp = np.concatenate(self.strokes)
        pad = self.width
        return (float(allp[:, 0].min() - pad), float(allp[:, 1].min() - pad), float(allp[:, 0].max() + pad), float(allp[:, 1].max() + pad))

    def hits(self):
        return [{"t": round(self.t_in, 6), "kind": "draw_on", "layer": self.id, "track": None}]

    def models(self):
        return ["font:Caveat"] if self.label else []


# ------------------------------------------------------------------------------------------------ callouts
class CalloutEl(Element):
    kind = "callout"
    keys = {"text_role", "sub_role", "anchor", "anchor_tracks", "label", "sub", "side", "style", "color", "line_color", "elbow", "family", "weight", "size", "sub_size",
            "pill", "line_width", "draw", "anchor_motion", "sub_color", "card", "elbow_at"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        if not s.get("anchor") or not s.get("label"):
            raise CapabilityError("typemotion: a callout needs anchor and label")
        self.style = s.get("style", "card")  # round 3 pick (27 Nov 2026): white cards; line, pill, hand and dark cards stay selectable
        if self.style not in STYLES:
            raise CapabilityError(f"typemotion: callout style is one of {', '.join(STYLES)}")
        self.ax, self.ay = ctx.xy(s["anchor"])
        side = s.get("side", "auto")
        if side == "auto":
            side = "right" if self.ax < ctx.W / 2 else "left"
        if side not in ("left", "right"):
            raise CapabilityError("typemotion: callout side is left, right or auto")
        self.side = side
        sg = 1 if side == "right" else -1
        ex, ey = s.get("elbow") or [0.13, -0.075]
        self.ex_, self.ey_ = self.ax + sg * abs(float(ex)) * ctx.W, self.ay + float(ey) * ctx.H
        if s.get("elbow_at"):
            self.ex_, self.ey_ = ctx.xy(s["elbow_at"])  # the elbow as a frame point (the leader may cross to the other side)
        self.color = s.get("color", "#FFFFFF")
        self.line_color = s.get("line_color", self.color)
        hand = self.style == "hand"
        fam = s.get("family", "Caveat" if hand else "Open Sans")
        wt = int(s.get("weight", 700 if hand else 600))
        size = float(s.get("size", 0.045 if hand else 0.026))
        pad = 0.012 * ctx.W
        align = "left" if side == "right" else "right"
        lx = self.ex_ + sg * pad
        ent = "word_rise" if hand else {"preset": "mask_rise", "unit": "line"}
        self.lab = TextBlock(ctx, s["label"], fam, wt, size, (lx / ctx.W, (self.ey_ - pad * 0.9) / ctx.H), "bottom", None, align,
                             color=self.color, entrance=ent, exit="fade", text_role=s.get("text_role", "hand_drawn_note" if hand else "callout_label"))
        self.sub = None
        if s.get("sub"):
            self.sub = TextBlock(ctx, s["sub"], "Open Sans", 400, float(s.get("sub_size", 0.017)), (lx / ctx.W, (self.ey_ + pad * 0.9) / ctx.H), "top",
                                 None, align, color=s.get("sub_color", self.color), entrance={"preset": "mask_rise", "unit": "line"}, exit="fade",
                                 text_role=s.get("sub_role", "callout_sub_line"))
        if self.style == "card":
            self._card_layout(s, ctx, sg, fam, wt)
        b = self.lab.bounds()
        run = (b[2] - b[0]) + 2 * pad
        if self.sub:
            sb = self.sub.bounds()
            run = max(run, (sb[2] - sb[0]) + 2 * pad)
        self.run_end = self.ex_ + sg * run if self.style != "card" else self.card_x
        self.lw = float(s.get("line_width", 6.0 if hand else 3.6 if self.style == "card" else 3.0)) * ctx.k
        self.draw_d = float(s.get("draw", 0.5)) * float(ctx.reg.get("dur_scale", 1.0))
        self.track = None
        if s.get("anchor_tracks"):
            res = S.resolve({"fps": ctx.fps, "duration": ctx.duration, "register": "standard",
                             "layers": [{"id": "a", "kind": "none", "tracks": s["anchor_tracks"]}]}, ctx.anchors)
            self.track = res["layers"][0]
        self.hand = Hand(5, 0.5)
        self.anchor_motion = s.get("anchor_motion", "fail")
        if self.anchor_motion not in ("fail", "warn", "off"):
            raise CapabilityError("typemotion: anchor_motion is fail, warn or off")

    def _card_layout(self, s, ctx, sg, fam, wt):
        """Card callouts (round 2 review; references: the target point and leader into a text box of product feature
        callout packs, one label per moment): a solid card at the end of a short run, label bold and large, sub quieter."""
        c = s.get("card") or {}
        self.card = {"color": c.get("color", "#FFFFFF"), "alpha": float(c.get("alpha", 0.95)), "radius": float(c.get("radius", 0.35))}
        size = float(s.get("size", 0.04))  # sized to read in a feed (round 2: legibility)
        sub_size = float(s.get("sub_size", 0.027))
        ink = s.get("color", "#1A1410")
        self.color = ink
        self.line_color = s.get("line_color", "#FFFFFF")
        lab = TextBlock(ctx, s["label"], fam, max(wt, 700), size, (0.5, 0.5), "top", None, "left", color=ink, text_role=s.get("text_role", "callout_label"))
        lb = lab.bounds()
        sub = TextBlock(ctx, s["sub"], "Open Sans", 500, sub_size, (0.5, 0.5), "top", None, "left", text_role=s.get("sub_role", "callout_sub_line")) if s.get("sub") else None
        sb = sub.bounds() if sub else (0, 0, 0, 0)
        padx, pady, gap = 0.032 * ctx.W, 0.024 * ctx.W, 0.012 * ctx.W
        w = max(lb[2] - lb[0], sb[2] - sb[0]) + 2 * padx
        h = (lb[3] - lb[1]) + ((sb[3] - sb[1]) + gap if sub else 0) + 2 * pady
        self.card_x = self.ex_ + sg * 0.03 * ctx.W
        x0 = self.card_x if sg > 0 else self.card_x - w
        y0 = self.ey_ - h / 2
        self.card_rect = (x0, y0, x0 + w, y0 + h)
        ent = {"preset": "mask_rise", "unit": "line"}
        self.lab = TextBlock(ctx, s["label"], fam, max(wt, 700), size, ((x0 + padx) / ctx.W, (y0 + pady) / ctx.H), "top", None, "left",
                             color=ink, entrance=ent, exit="fade", text_role=s.get("text_role", "callout_label"))
        self.sub = None
        if sub:
            ly = self.lab.bounds()[3] + gap
            self.sub = TextBlock(ctx, s["sub"], "Open Sans", 500, sub_size, ((x0 + padx) / ctx.W, ly / ctx.H), "top", None, "left",
                                 color=s.get("sub_color", "#5A5048"), entrance=ent, exit="fade", text_role=s.get("sub_role", "callout_sub_line"))

    def _paint_card(self, canvas, t, opacity, tt, back):
        s = sk()
        grow = min(1.0, max(0.0, (tt - 0.12 - self.draw_d * 0.9) / 0.32)) * (1 - back)
        if grow <= 0:
            return
        g = E.curve(E.canonical("out_quint"), grow, 0.32)
        x0, y0, x1, y1 = self.card_rect
        w = (x1 - x0) * (0.25 + 0.75 * g)
        hh = (y1 - y0) * (0.6 + 0.4 * g)
        cy = (y0 + y1) / 2
        r = s.Rect.MakeLTRB(x0, cy - hh / 2, x0 + w, cy + hh / 2) if self.side == "right" else s.Rect.MakeLTRB(x1 - w, cy - hh / 2, x1, cy + hh / 2)
        rad = self.card["radius"] * (y1 - y0) * 0.5
        k = self.ctx.k
        canvas.drawRRect(s.RRect.MakeRectXY(r.makeOffset(0, 5 * k), rad, rad), paint("#000000", opacity * g * 0.22, blur=14 * k))
        canvas.drawRRect(s.RRect.MakeRectXY(r, rad, rad), paint(self.card["color"], opacity * min(1.0, g * 1.6) * self.card["alpha"]))

    def _anchor(self, t):
        if not self.track:
            return self.ax, self.ay
        st = S.state(self.track, t)
        return self.ax + float(st["x"]) * self.ctx.W, self.ay + float(st["y"]) * self.ctx.H

    def paint(self, canvas, t, opacity):
        s = sk()
        tt = t - self.t_in
        k = self.ctx.k
        ax, ay = self._anchor(t)
        out_d = 0.4
        te = t - (self.t_out - out_d)
        back = E.curve(E.canonical("in_cubic"), min(1.0, max(0.0, te / out_d)), out_d) if te > 0 else 0.0
        # the point
        pop = E.curve(E.canonical("back.out(2)" if self.ctx.reg.get("overshoot", 0) > 0 else "out_quint"), min(1.0, max(0.0, tt / 0.3)), 0.3)
        pop *= 1 - back
        r = 7.0 * k * pop
        if r > 0.2:
            if self.style == "pill":
                canvas.drawCircle(ax, ay, r * 0.8, paint(self.line_color, opacity))
                ring = min(1.0, max(0.0, (tt % 1.6) / 1.6))
                canvas.drawCircle(ax, ay, r * (1.6 + 2.2 * ring), paint(self.line_color, opacity * (1 - ring) * 0.8, stroke=2.2 * k))
            elif self.style == "line":
                canvas.drawCircle(ax, ay, r * 1.9, paint(self.line_color, opacity * 0.25))
                canvas.drawCircle(ax, ay, r, paint(self.line_color, opacity))
            elif self.style == "card":
                # target point: a solid dot inside a ring, with one ripple as it lands
                r *= 1.3
                canvas.drawCircle(ax, ay, r * 2.3, paint("#000000", opacity * 0.18, blur=4 * k))
                canvas.drawCircle(ax, ay, r * 2.1, paint(self.line_color, opacity, stroke=2.6 * k))
                canvas.drawCircle(ax, ay, r * 1.0, paint(self.line_color, opacity))
                rip = min(1.0, max(0.0, (tt - 0.15) / 0.9))
                if 0 < rip < 1:
                    canvas.drawCircle(ax, ay, r * (2.1 + 3.5 * rip), paint(self.line_color, opacity * (1 - rip) * 0.7, stroke=2.0 * k))
        # the leader
        u = min(1.0, max(0.0, (tt - 0.12) / self.draw_d))
        p = E.curve(E.canonical("in_out"), u, self.draw_d)
        p0 = back
        if self.style == "hand":
            line = np.array([_lerp((self.run_end, self.ey_), (self.ex_, self.ey_), i / 12) for i in range(13)] +
                            [_lerp((self.ex_, self.ey_), (ax, ay), i / 40) for i in range(1, 41)])
            line = _wob(line, self.hand, 3 * k)
            tapered(canvas, line, p, self.line_color, self.lw, opacity, True, p0)
            if p >= 0.98 and back < 0.5:
                ang = math.atan2(ay - line[-6][1], ax - line[-6][0])
                hl = 26 * k
                for side in (1, -1):
                    aa = ang + math.pi - side * math.radians(30)
                    head = np.array([(ax + math.cos(aa) * hl * i / 8, ay + math.sin(aa) * hl * i / 8) for i in range(9)][::-1])
                    tapered(canvas, head, min(1.0, (tt - 0.12 - self.draw_d) / 0.15 + 0.01), self.line_color, self.lw, opacity, True)
        else:
            path = s.Path()
            path.moveTo(ax, ay)
            if self.style in ("line", "card"):
                path.lineTo(self.ex_, self.ey_)
                path.lineTo(self.run_end, self.ey_)
            else:
                path.lineTo(self.ex_, self.ey_)
            seg = trim(path, p0, p)
            if self.style == "card":
                canvas.drawPath(seg, paint("#000000", opacity * 0.2, blur=3 * k, stroke=self.lw * 1.6, cap="round"))
            canvas.drawPath(seg, paint(self.line_color, opacity, stroke=self.lw, cap="round"))
            if self.style == "card":
                self._paint_card(canvas, t, opacity, tt, back)
            if self.style == "pill" and p > 0.95:
                b = self.lab.bounds()
                padx, pady = 0.018 * self.ctx.W, 0.011 * self.ctx.W
                pr = s.Rect.MakeLTRB(b[0] - padx, b[1] - pady, b[2] + padx, b[3] + pady)
                if self.sub:
                    sb = self.sub.bounds()
                    pr = s.Rect.MakeLTRB(min(pr.left(), sb[0] - padx), pr.top(), max(pr.right(), sb[2] + padx), sb[3] + pady)
                grow = min(1.0, (tt - 0.12 - self.draw_d * 0.95) / 0.25) * (1 - back)
                if grow > 0:
                    g = E.curve(E.canonical("out_quint"), grow, 0.25)
                    cxr = pr.left() if self.side == "right" else pr.right()
                    w = pr.width() * g
                    rr = s.Rect.MakeLTRB(cxr, pr.top(), cxr + w, pr.bottom()) if self.side == "right" else s.Rect.MakeLTRB(cxr - w, pr.top(), cxr, pr.bottom())
                    rad = pr.height() / 2
                    canvas.drawRRect(s.RRect.MakeRectXY(rr, rad, rad), paint(self.s.get("pill", "#111111"), opacity * 0.82))
        lab_in = self.t_in + 0.12 + self.draw_d * (0.85 if self.style != "pill" else 1.05)
        self.lab.draw(canvas, t, lab_in, self.t_out, opacity)
        if self.sub:
            self.sub.draw(canvas, t, lab_in + 0.12, self.t_out, opacity)

    def rest_bounds(self):
        b = self.lab.bounds()
        if self.style == "card":
            b = self.card_rect
        xs = [b[0], b[2], self.ax, self.run_end]
        ys = [b[1], b[3], self.ay, self.ey_]
        if self.sub:
            sb = self.sub.bounds()
            xs += [sb[0], sb[2]]
            ys += [sb[1], sb[3]]
        return (min(xs), min(ys), max(xs), max(ys))

    def pivot(self):
        return self.ax, self.ay

    def hits(self):
        return [{"t": round(self.t_in, 6), "kind": "callout_point", "layer": self.id, "track": None},
                {"t": round(self.t_in + 0.12 + self.draw_d, 6), "kind": "callout_label", "layer": self.id, "track": None}]

    def models(self):
        fams = {self.lab.face.family}
        if self.sub:
            fams.add(self.sub.face.family)
        return [f"font:{f}" for f in sorted(fams)]


def anchor_drift(frames, fps: float, t0: float, t1: float, x: float, y: float, scale: float, patch: int = 12, reach: int = 20) -> float:
    """How far the picture under a callout's anchor moves during the callout (px at frame size): the patch around the
    anchor at t0 is found again (sum of squared differences, searched within `reach`) every few frames up to t1.
    frames: (n, h, w, 3) uint8 at the render rate, decoded at 1/scale of the frame."""
    n = len(frames)
    i0 = max(0, min(n - 1, int(round(t0 * fps))))
    i1 = max(i0, min(n - 1, int(round(t1 * fps))))
    cx, cy = int(round(x / scale)), int(round(y / scale))
    h, w = frames.shape[1:3]
    if not (patch + reach <= cx < w - patch - reach and patch + reach <= cy < h - patch - reach):
        return 0.0
    ref = frames[i0, cy - patch:cy + patch, cx - patch:cx + patch].astype(np.float32).mean(axis=2)
    worst = 0.0
    for i in range(i0 + 3, i1 + 1, 3):
        win = frames[i, cy - patch - reach:cy + patch + reach, cx - patch - reach:cx + patch + reach].astype(np.float32).mean(axis=2)
        v = np.lib.stride_tricks.sliding_window_view(win, ref.shape)
        ssd = ((v - ref) ** 2).sum(axis=(2, 3))
        dy, dx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
        worst = max(worst, float(np.hypot(dx - reach, dy - reach)))
    return worst * scale
