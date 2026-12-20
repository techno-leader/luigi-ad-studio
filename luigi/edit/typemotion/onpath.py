"""Text on a path (Ravindra's pick for offer and gift ads: fast, impactful messages): tickers on tape ribbons across the
frame, circular text around a product or badge, text riding a wave or an arc.

    {"kind": "path", "text": "BLACK FRIDAY", "sep": "•", "mode": "ticker", "speed": 0.35, "kick": 0.6,
     "shape": {"shape": "band", "y": 0.62, "angle": -7}, "family": "Montserrat", "weight": 800, "size": 0.026,
     "color": "#111111", "ribbon": {"color": "#F2C94C", "height": 2.6, "edge": {"color": "#111111", "width": 3}},
     "entrance": "draw", "exit": "retract"}

Shapes (fractions of the frame; r is a share of the frame width): line {from, to}; band {y, angle, x} (a line through
(x, y) crossing the whole frame); circle {c, r, start (deg, -90 = top), ccw}; arc {c, r, start, sweep}; wave {y, amp,
waves, phase, drift (cycles a second: the ribbon flows)}; points {points: [[x, y], ...], smooth}.

Modes: static (the text sits at `offset` along the path, `align` start | center | end), ticker (the text repeats with
`sep` and scrolls at `speed`, a share of the frame width per second, plus `kick`: extra distance in frame widths
eased out over `kick_dur`, so the tape arrives fast and settles to its cruise), rotate (circle text turning at `spin`
degrees a second; the copies are spread to fill the ring exactly). Direction follows the text: a Hebrew ticker runs the
other way, so its first word arrives first.

Glyphs sit on the path by their centre, rotated to its tangent, `baseline` center (the cap middle on the path, for
ribbons), on (baseline on the path) or under. Entrances: cut, fade, draw (the ribbon draws on along the path, the text
inside it), sweep (letters pop in along the path), pop (a badge scales up from 60% and settles). Exits: cut, fade,
retract (the ribbon withdraws from its start).

Badge (round 2 review: the ring that drew on and then turned read as random; references are the rotating text badges
and stickers of ecommerce and motion templates, Framer "Rotating Text Badge", Envato offer seals): `badge` on a rotate
circle makes it a solid sticker. A disc in `ring` colour carries the text all the way round with no seam (the copies
are fitted to the circumference), an inner disc in `inner` colour holds a centre `icon` (gift, heart, star, check) or
`label` ({text, family, weight, size, color}), an optional `edge` and a soft shadow. It turns at a constant `spin` from
its first frame, as those badges do; pair it with the pop entrance.

    {"kind": "path", "text": "FREE GIFT", "mode": "rotate", "spin": 30, "entrance": "pop",
     "shape": {"shape": "circle", "c": [0.72, 0.3], "r": 0.12}, "color": "#F2C94C",
     "badge": {"ring": "#111111", "inner": "#F2C94C", "icon": "gift", "icon_color": "#111111", "edge": "#F2C94C"}}
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from ..motion import eases as E
from . import capture as CAP
from . import glyphs as G
from .scene import Element, paint, rgba, sk

SHAPES = ("line", "band", "circle", "arc", "wave", "points")
MODES = ("static", "ticker", "rotate")
ENTRANCES = ("cut", "fade", "draw", "sweep", "pop")
EXITS = ("cut", "fade", "retract")


def catmull(pts: list[tuple[float, float]]):
    s = sk()
    p = s.Path()
    p.moveTo(*pts[0])
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        p.cubicTo(*c1, *c2, *p2)
    return p


def build(shape: dict, W: int, H: int, t: float = 0.0):
    """A shape dict -> (skia path in frame px, closed)."""
    s = sk()
    kind = shape.get("shape")
    if kind not in SHAPES:
        raise CapabilityError(f"typemotion: path shape is one of {', '.join(SHAPES)}")
    if kind == "line":
        a, b = shape.get("from"), shape.get("to")
        if not a or not b:
            raise CapabilityError("typemotion: a line needs from and to")
        p = s.Path()
        p.moveTo(a[0] * W, a[1] * H)
        p.lineTo(b[0] * W, b[1] * H)
        return p, False
    if kind == "band":
        cx, cy = float(shape.get("x", 0.5)) * W, float(shape.get("y", 0.5)) * H
        ang = math.radians(float(shape.get("angle", 0.0)))
        half = math.hypot(W, H) * 0.62
        dx, dy = math.cos(ang) * half, math.sin(ang) * half
        p = s.Path()
        p.moveTo(cx - dx, cy - dy)
        p.lineTo(cx + dx, cy + dy)
        return p, False
    if kind in ("circle", "arc"):
        cx, cy = shape.get("c", [0.5, 0.5])
        cx, cy = cx * W, cy * H
        r = float(shape.get("r", 0.3)) * W
        start = float(shape.get("start", -90.0))
        oval = s.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r)
        p = s.Path()
        if kind == "circle":
            sweep = -360.0 if shape.get("ccw") else 360.0
            p.addArc(oval, start, sweep * 0.9999)
            return p, True
        p.addArc(oval, start, float(shape.get("sweep", 180.0)))
        return p, False
    if kind == "wave":
        y = float(shape.get("y", 0.5)) * H
        amp = float(shape.get("amp", 0.03)) * H
        waves = float(shape.get("waves", 1.5))
        ph = float(shape.get("phase", 0.0)) + float(shape.get("drift", 0.0)) * t
        x0, x1 = -0.15 * W, 1.15 * W
        pts = []
        for i in range(97):
            u = i / 96
            # a travelling swell with a slower second harmonic, so the ribbon flows like cloth instead of a sine slide
            v = math.sin(2 * math.pi * (waves * u * 1.3 - ph)) + 0.3 * math.sin(2 * math.pi * (waves * u * 2.6 + 0.6 * ph) + 1.1)
            pts.append((x0 + (x1 - x0) * u, y + amp * v / 1.3))
        return catmull(pts), False
    pts = shape.get("points") or []
    if len(pts) < 2:
        raise CapabilityError("typemotion: points needs at least two [x, y]")
    pp = [(float(x) * W, float(y) * H) for x, y in pts]
    if shape.get("smooth", True):
        return catmull(pp), False
    p = s.Path()
    p.moveTo(*pp[0])
    for q in pp[1:]:
        p.lineTo(*q)
    return p, False


def segment(path, d0: float, d1: float):
    """The part of the path between distances d0 and d1 (the stroke draw-on; see annotate.trim for many contours)."""
    s = sk()
    pm = s.PathMeasure(path, False)
    out = s.Path()
    if d1 > d0:
        pm.getSegment(max(0.0, d0), min(pm.getLength(), d1), out, True)
    return out


class PathEl(Element):
    kind = "path"
    safe_default = False
    keys = {"text", "sep", "family", "weight", "size", "color", "tracking", "shape", "mode", "speed", "kick", "kick_dur", "spin", "offset",
            "align", "baseline", "ribbon", "entrance", "exit", "entrance_dur", "exit_dur", "direction", "features", "copies", "badge"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        self.shape = s.get("shape") or {}
        build(self.shape, ctx.W, ctx.H)
        self.mode = s.get("mode", "static")
        if self.mode not in MODES:
            raise CapabilityError(f"typemotion: path mode is one of {', '.join(MODES)}")
        self.ent, self.ex = s.get("entrance", "draw" if s.get("ribbon") else "sweep"), s.get("exit", "fade")
        if self.ent not in ENTRANCES or self.ex not in EXITS:
            raise CapabilityError(f"typemotion: path entrance is one of {', '.join(ENTRANCES)}, exit one of {', '.join(EXITS)}")
        if self.mode == "rotate" and self.shape.get("shape") != "circle":
            raise CapabilityError("typemotion: rotate mode needs a circle")
        self.badge = s.get("badge")
        self.badge_face = None
        if self.badge is not None:
            if self.mode != "rotate" or not isinstance(self.badge, dict):
                raise CapabilityError("typemotion: badge is a dict on a rotate circle")
            if self.badge.get("icon") not in (None, *ICONS):
                raise CapabilityError(f"typemotion: badge icon is one of {', '.join(ICONS)}")
            lab = self.badge.get("label")
            if isinstance(lab, dict):
                self.badge_face = G.Face(ctx.lib, lab.get("family", "Montserrat"), int(lab.get("weight", 800)))
        self.face = G.Face(ctx.lib, s.get("family", "Montserrat"), int(s.get("weight", 800)))
        self.px = float(s.get("size", 0.026)) * ctx.W / self.face.cap()
        self.cap_px = float(s.get("size", 0.026)) * ctx.W
        text = str(s.get("text", "")).strip()
        if not text:
            raise CapabilityError("typemotion: path text is empty")
        sep = str(s.get("sep", "•"))
        self.unit_text = f"{text} {sep}".strip() if self.mode != "static" else text
        CAP.said(text)
        if self.mode != "static":
            CAP.said(sep)
        tr = float(s.get("tracking", 0.04))
        one = G.layout(self.unit_text, self.face, self.px, None, "left", 1.0, tr, False, s.get("features"))
        two = G.layout(self.unit_text + " " + self.unit_text, self.face, self.px, None, "left", 1.0, tr, False, s.get("features"))
        n1 = len({g.letter for g in one.glyphs})
        first2 = [g for g in two.glyphs if g.letter == n1]
        # one copy's advance (a Hebrew line's second copy sits to the left of the first: the distance is what counts)
        self.period = abs(min(g.x for g in first2) - min(g.x for g in two.glyphs if g.letter == 0)) if first2 else one.w
        self.period = self.period if self.period > 1 else max(one.w, 1.0)
        self.rtl = one.rtl
        dirn = s.get("direction", "auto")
        self.sign = -1.0 if (dirn == "back" or (dirn == "auto" and not self.rtl)) else 1.0
        path, closed = build(self.shape, ctx.W, ctx.H)
        self.L = s_len = sk().PathMeasure(path, False).getLength()
        if self.mode == "static":
            self.lay = one
            self.copies = 1
        else:
            if closed:
                n = int(s.get("copies") or max(1, round(s_len / self.period)))
            else:
                n = int(math.ceil((s_len + self.period) / self.period)) + 1
            self.copies = n
            self.lay = G.layout(" ".join([self.unit_text] * n), self.face, self.px, None, "left", 1.0, tr, False, s.get("features"))
        self.fit = (self.L / (self.copies * self.period)) if (closed and self.mode != "static") else 1.0
        self.closed = closed
        self.ribbon = s.get("ribbon")
        self.color = s.get("color", "#111111" if self.ribbon else "#FFFFFF")

    def _dur(self, key: str, default: float) -> float:
        return float(self.s.get(key, default)) * float(self.ctx.reg.get("dur_scale", 1.0))

    def _offset(self, t: float) -> float:
        """Distance the text has travelled along the path at t (px)."""
        W = self.ctx.W
        tt = t - self.t_in
        if self.mode == "ticker":
            d = float(self.s.get("speed", 0.3)) * W * tt
            kick = float(self.s.get("kick", 0.0)) * W
            if kick:
                kd = float(self.s.get("kick_dur", 0.8))
                d += kick * E.curve(E.canonical("out_expo"), max(0.0, min(1.0, tt / kd)), kd)
            return d * self.sign
        if self.mode == "rotate" and self.badge is not None:
            return float(self.s.get("spin", 24.0)) / 360.0 * self.L * tt * (-self.sign if self.rtl else 1.0)
        if self.mode == "rotate":
            # the ring draws on first and holds still, then starts turning with an eased start (round 1: a ring that
            # turns while it draws reads as random)
            tt = max(0.0, tt - (self._dur("entrance_dur", 0.55) if self.ent == "draw" else 0.0))
            ramp = 0.8
            tt = tt * tt / (2 * ramp) if tt < ramp else tt - ramp / 2
            return float(self.s.get("spin", 24.0)) / 360.0 * self.L * tt * (-self.sign if self.rtl else 1.0)
        return 0.0

    def _wave_anchor(self, path, L: float) -> float:
        """Arc distance of the frame's centre column on a (moving) wave: glyph distances are kept relative to it, so a
        wave that changes shape does not push the letters back and forth (round 1 jitter)."""
        sk_ = sk()
        pm = sk_.PathMeasure(path, False)
        lo, hi, xc = 0.0, L, self.ctx.W / 2
        for _ in range(30):
            mid = (lo + hi) / 2
            ok, pos, _tan = _postan(pm, mid)
            if pos.x() < xc:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def _start(self) -> float:
        if self.mode != "static":
            return 0.0
        al = self.s.get("align", "center")
        off = float(self.s.get("offset", 0.5 if al == "center" else 0.0)) * self.L
        return {"start": off, "center": off - self.lay.w / 2, "end": off - self.lay.w}.get(al, off - self.lay.w / 2)

    def paint(self, canvas, t, opacity):
        s = sk()
        path, closed = build(self.shape, self.ctx.W, self.ctx.H, t - self.t_in)
        pm = s.PathMeasure(path, False)
        L = pm.getLength()
        k = self.ctx.k
        tin = t - self.t_in
        ein = self._dur("entrance_dur", 0.55)
        eout = self._dur("exit_dur", 0.4)
        p_in = 1.0 if self.ent == "cut" else min(1.0, max(0.0, tin / ein))
        p_in_e = E.curve(E.canonical("out_cubic" if self.ent != "draw" else "in_out"), p_in, ein)
        tex = t - (self.t_out - eout)
        p_out = 0.0 if self.ex == "cut" or tex <= 0 else min(1.0, tex / eout)
        p_out_e = E.curve(E.canonical("in_cubic"), p_out, eout)
        alpha = opacity
        if self.ent == "fade":
            alpha *= p_in_e
        pop = 1.0
        if self.ent == "pop":
            alpha *= min(1.0, p_in * 2.5)
            pop = 0.6 + 0.4 * E.curve(E.canonical("back.out(1.4)"), p_in, ein)
        if self.ex == "fade":
            alpha *= 1 - p_out_e
        d0, d1 = 0.0, L
        if self.ent == "draw" and self.rtl and self.mode == "static":
            d0 = L * (1 - p_in_e)  # a Hebrew banner draws on from its right end, where its first word sits
        elif self.ent == "draw":
            d1 = L * p_in_e
        if self.ex == "retract":
            d0 = L * p_out_e
        if alpha <= 0.003 or d1 <= d0:
            return
        clip = None
        badge_open = False
        bc = (0.0, 0.0)
        if self.badge is not None or pop != 1.0:
            cx0, cy0 = self.shape.get("c", [0.5, 0.5])
            bc = (cx0 * self.ctx.W, cy0 * self.ctx.H)
            canvas.save()
            badge_open = True
            m = s.Matrix.Translate(*bc)
            m.preScale(pop, pop)
            if self.ent == "pop":
                m.preRotate(-14.0 * (1 - E.curve(E.canonical("out_cubic"), p_in, ein)))
            m.preTranslate(-bc[0], -bc[1])
            canvas.concat(m)
            if self.badge is not None:
                self._badge_back(canvas, bc, alpha)
        if self.ribbon:
            rb = self.ribbon
            h = float(rb.get("height", 2.6)) * self.cap_px
            seg = segment(path, d0, d1) if (d0 > 0 or d1 < L) else path
            if rb.get("shadow", True):
                canvas.drawPath(seg, paint("#000000", alpha * 0.28, blur=14 * k, stroke=h * 1.04, cap="butt"))
            if rb.get("tails") and not closed:
                # a banner's folded tails (the curved ribbon banner of seals and labels), in once the ribbon has drawn
                ta = alpha * min(1.0, max(0.0, (p_in - 0.75) / 0.25)) * (1 - p_out_e)
                if ta > 0.003:
                    self._tails(canvas, path, L, h, rb, ta)
            edge = rb.get("edge")
            if edge:
                canvas.drawPath(seg, paint(edge.get("color", "#111111"), alpha, stroke=h + 2 * float(edge.get("width", 3)) * k, cap="butt"))
            canvas.drawPath(seg, paint(rb.get("color", "#F2C94C"), alpha, stroke=h, cap="butt"))
            shade = float(rb.get("shade", 0.22 if self.shape.get("shape") == "wave" else 0.0))
            if shade > 0:
                # cloth shading: the slopes of a flowing ribbon darken or lighten with their angle
                spm = s.PathMeasure(seg, False)
                sl = spm.getLength()
                n = max(8, int(sl / (h * 0.35)))
                for i in range(n):
                    a0, a1 = sl * i / n, sl * (i + 1) / n
                    _ok, _p, tan = _postan(spm, (a0 + a1) / 2)
                    v = -tan.y() * shade * 2.2
                    if abs(v) < 0.01:
                        continue
                    piece = segment(seg, a0, a1 + 0.5)
                    canvas.drawPath(piece, paint("#000000" if v < 0 else "#FFFFFF", alpha * min(0.5, abs(v)), stroke=h, cap="butt"))
            clip = s.Path()
            s.Paint(Style=s.Paint.kStroke_Style, StrokeWidth=h, StrokeCap=s.Paint.kButt_Cap).getFillPath(seg, clip)
        base = self.s.get("baseline", "center")
        v_off = {"center": self.cap_px / 2, "on": 0.0, "under": self.cap_px * 1.15}.get(base)
        if v_off is None:
            raise CapabilityError("typemotion: path baseline is center, on or under")
        off = self._offset(t)
        start = self._start()
        if self.shape.get("shape") == "wave":
            if not hasattr(self, "_c0"):
                p0, _ = build(self.shape, self.ctx.W, self.ctx.H, 0.0)
                self._c0 = self._wave_anchor(p0, sk().PathMeasure(p0, False).getLength())
            start += self._wave_anchor(path, L) - self._c0
        if self.mode == "ticker" and self.sign < 0:
            off = math.fmod(off, self.period)
        elif self.mode == "ticker":
            off = math.fmod(off, self.period) - self.period
        if clip is not None:
            canvas.save()
            canvas.clipPath(clip, doAntiAlias=True)
        col = self.color
        sweep_dur = ein
        for g in self.lay.glyphs:
            cx = g.x + g.adv / 2
            d = start + cx * self.fit + off
            if closed:
                d = d % L
            elif d < -g.adv or d > L + g.adv:
                continue
            a = alpha
            sc = 1.0
            if self.ent == "sweep" and self.mode == "static":
                lag = (cx / max(1.0, self.lay.w)) * sweep_dur * 0.6
                u = min(1.0, max(0.0, (tin - lag) / (sweep_dur * 0.5)))
                a *= E.curve(E.canonical("out_cubic"), u, 0.3)
                sc = 0.6 + 0.4 * E.curve(E.canonical("back.out(2)"), u, 0.3)
            elif self.ent == "sweep":
                u = min(1.0, max(0.0, (tin - (d / max(L, 1)) * sweep_dur * 0.7) / (sweep_dur * 0.4)))
                a *= u
            if self.ent == "draw" and not self.ribbon and (d > d1 or d < d0):
                continue
            if a <= 0.003:
                continue
            ok, pos, tan = _postan(pm, max(0.0, min(L, d)))
            if not ok:
                continue
            ang = math.degrees(math.atan2(tan.y(), tan.x()))
            m = s.Matrix.Translate(pos.x(), pos.y())
            m.preRotate(ang)
            if sc != 1.0:
                m.preScale(sc, sc)
            gl = G.Glyph(**{**g.__dict__, "x": g.x - cx, "y": v_off})
            G.draw_glyph(canvas, gl, paint(g.color or col, a * rgba(col)[3] / 255.0), m, alpha=a)
        if clip is not None:
            canvas.restore()
        if self.badge is not None:
            self._badge_centre(canvas, bc, alpha)
        if badge_open:
            canvas.restore()

    def _tails(self, canvas, path, L, h, rb, alpha):
        s = sk()
        pm = s.PathMeasure(path, False)
        col = rb.get("tail_color") or _shade(rb.get("color", "#F2C94C"), 0.72)
        fold = _shade(col, 0.6)
        for at, out in ((0.0, -1.0), (L, 1.0)):
            ok, pos, tan = _postan(pm, at)
            if not ok:
                continue
            tx, ty = tan.x() * out, tan.y() * out
            nx, ny = -tan.y(), tan.x()
            if ny < 0:
                nx, ny = -nx, -ny
            px, py = pos.x(), pos.y()
            drop, ln, hh = h * 0.38, h * 1.25, h * 0.5

            def P(a, b):
                return px + tx * a + nx * b, py + ty * a + ny * b

            tail = s.Path()
            tail.moveTo(*P(-h * 0.45, drop - hh))
            tail.lineTo(*P(ln, drop - hh))
            tail.lineTo(*P(ln - h * 0.42, drop))
            tail.lineTo(*P(ln, drop + hh))
            tail.lineTo(*P(-h * 0.45, drop + hh))
            tail.close()
            canvas.drawPath(tail, paint(col, alpha))
            f = s.Path()
            f.moveTo(*P(-h * 0.45, h / 2))
            f.lineTo(*P(0.0, h / 2))
            f.lineTo(*P(0.0, drop + hh))
            f.close()
            canvas.drawPath(f, paint(fold, alpha))

    # ------------------------------------------------------------------ badge
    def _band(self) -> float:
        rb = self.ribbon or {}
        return float(rb.get("height", 2.6)) * self.cap_px

    def _badge_back(self, canvas, c, alpha):
        b = self.badge
        r = float(self.shape.get("r", 0.3)) * self.ctx.W
        h = self._band()
        outer = r + h / 2
        k = self.ctx.k
        canvas.drawCircle(c[0], c[1] + 6 * k, outer, paint("#000000", alpha * 0.3, blur=18 * k))
        if b.get("edge"):
            canvas.drawCircle(*c, outer + float(b.get("edge_width", 4)) * k, paint(b["edge"], alpha))
        canvas.drawCircle(*c, outer, paint(b.get("ring", "#111111"), alpha))
        canvas.drawCircle(*c, r - h / 2, paint(b.get("inner", "#F2C94C"), alpha))

    def _badge_centre(self, canvas, c, alpha):
        b = self.badge
        r = float(self.shape.get("r", 0.3)) * self.ctx.W
        inner = r - self._band() / 2
        if b.get("icon"):
            icon(canvas, b["icon"], c, inner * float(b.get("icon_size", 1.0)), b.get("icon_color", "#111111"), alpha)
        lab = b.get("label")
        if isinstance(lab, dict) and lab.get("text"):
            px = float(lab.get("size", 0.3)) * inner * 2 / self.badge_face.cap()
            CAP.said(str(lab["text"]))
            lay = G.layout(str(lab["text"]), self.badge_face, px, inner * 1.7, "center", 1.0, float(lab.get("tracking", 0.0)), False, None)
            m = sk().Matrix.Translate(c[0] - lay.w / 2, c[1] - lay.h / 2)
            for g in lay.glyphs:
                G.draw_glyph(canvas, g, paint(lab.get("color", "#111111"), alpha), m, alpha=alpha)

    def rest_bounds(self):
        path, _ = build(self.shape, self.ctx.W, self.ctx.H)
        r = path.computeTightBounds()
        pad = self.cap_px * 1.2
        return (r.left() - pad, r.top() - pad, r.right() + pad, r.bottom() + pad)

    def hits(self):
        out = super().hits()
        if self.ent == "draw":
            out[0]["kind"] = "ribbon_in"
        return out

    def models(self):
        return [f"font:{self.face.family}"]


def _postan(pm, d):
    r = pm.getPosTan(d)
    if isinstance(r, tuple) and len(r) == 2:
        return True, r[0], r[1]
    return bool(r[0]), r[1], r[2]


ICONS = ("gift", "heart", "star", "check")


def icon(canvas, name: str, c, size: float, color, alpha: float) -> None:
    """A small filled icon centred on c, `size` across (badge centres)."""
    s = sk()
    x, y = c
    u = size / 2
    pt = paint(color, alpha)
    if name == "gift":
        # box and lid with the ribbon cut through them, and a two-loop bow: the shapes every gift glyph shares
        g = u * 0.09
        box = s.Path()
        box.addRoundRect(s.Rect.MakeLTRB(x - u * 0.78, y - u * 0.12, x + u * 0.78, y + u * 0.88), u * 0.08, u * 0.08)
        box.addRoundRect(s.Rect.MakeLTRB(x - u * 0.92, y - u * 0.44, x + u * 0.92, y - u * 0.2), u * 0.07, u * 0.07)
        cuts = s.Path()
        cuts.addRect(s.Rect.MakeLTRB(x - u * 0.15 - g, y - u * 0.5, x - u * 0.15, y + u * 0.95))
        cuts.addRect(s.Rect.MakeLTRB(x + u * 0.15, y - u * 0.5, x + u * 0.15 + g, y + u * 0.95))
        shape = s.Op(box, cuts, s.PathOp.kDifference_PathOp)
        canvas.drawPath(shape if shape is not None else box, pt)
        bow = paint(color, alpha, stroke=u * 0.12)
        for sgn in (-1, 1):
            p = s.Path()
            p.moveTo(x, y - u * 0.47)
            p.cubicTo(x + sgn * u * 0.1, y - u * 1.05, x + sgn * u * 0.78, y - u * 0.98, x + sgn * u * 0.1, y - u * 0.5)
            canvas.drawPath(p, bow)
        return
    p = s.Path()
    if name == "heart":
        p.moveTo(x, y + u * 0.85)
        p.cubicTo(x - u * 1.25, y - u * 0.05, x - u * 0.6, y - u * 1.0, x, y - u * 0.4)
        p.cubicTo(x + u * 0.6, y - u * 1.0, x + u * 1.25, y - u * 0.05, x, y + u * 0.85)
    elif name == "star":
        for i in range(10):
            rr = u if i % 2 == 0 else u * 0.42
            a = math.radians(-90 + i * 36)
            (p.moveTo if i == 0 else p.lineTo)(x + rr * math.cos(a), y + rr * math.sin(a))
        p.close()
    else:
        p.moveTo(x - u * 0.7, y)
        p.lineTo(x - u * 0.2, y + u * 0.5)
        p.lineTo(x + u * 0.75, y - u * 0.55)
        canvas.drawPath(p, paint(color, alpha, stroke=u * 0.28))
        return
    canvas.drawPath(p, pt)


def _shade(c, k: float) -> str:
    r, g, b, _a = rgba(c)
    return f"#{int(r * k):02X}{int(g * k):02X}{int(b * k):02X}"
