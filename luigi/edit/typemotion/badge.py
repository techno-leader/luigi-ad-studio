"""Offer and gift badges: a die-cut sticker that pops onto the shot, settles, then turns slowly, with its words always
upright (round 3 review: "this work all too sloppy").

Round 4 is built from offer ads, not templates: the BFCM swipe file's Meta ads and our own brands' Black Friday
work (an S-curve band, a die-cut sticker with a big number). What those share, and what round 3 lacked:
- scale: the ring words are set at the text rules' text_on_path_band size (63 to 90 px at 1440 wide), and the badge's
  radius follows from them (`r` "auto"), so it reads at a glance instead of looking like clip art;
- upright words: the top line runs over the top arc and the bottom line under the bottom arc, both upright, as on a
  seal; a crawl moves only over the top arc, so no word is ever upside down; Hebrew reads right to left in both;
- integration: a white die-cut edge and a soft contact shadow, as a sticker on the picture, in the brand's colours;
- motion with weight: a pop that overshoots and settles (scale and a small turn), then the scalloped edge, the rule
  ring or the crawl turns slowly and constantly; nothing ghosts in, every part is solid as soon as it shows;
- keep clear: `keep_clear` (default on) lets the capability move the badge to the nearest candidate spot clear of the
  faces and named objects (the product) over its whole life, and fail when there is none.

    {"kind": "badge", "style": "seal", "at": [0.74, 0.26], "r": "auto",
     "text": "BLACK FRIDAY", "bottom": "LIMITED TIME", "label": "FREE GIFT", "icon": "gift",
     "colors": {"fill": "#1E1A17", "ink": "#F6E7C8", "accent": "#E3B65B", "edge": "#FFFFFF"}, "spin": 10}

Styles:
- seal: a scalloped disc (`points` scallops, `depth`), a rule ring inside its edge, the top line over the top arc and
  `bottom` under the bottom arc; the scallops and the rule turn at `spin` degrees a second after the pop.
- crawl: a round disc with an arched band over its top `arc` degrees; the text (repeated with `sep`) crawls along the
  band at `speed` (a share of the arc a second), fading at the band's ends; `bottom` is optional.
- ribbon: the seal with a ribbon banner across its lower half (folded tails) carrying `bottom`, the top line on the arc.
- banner: no disc: an arched ribbon banner with folded tails carrying `text` (upright, on a gentle smile), and `label`
  under it on a solid pill that pops in with the banner (round 3: the pill drew on as a grey ghost with tiny type).

Defaults (Ravindra's round 4 picks, 27 Nov 2026): a badge is the seal (A: dark, cream words, gold rule and gift icon);
a badge whose text is Hebrew (right to left) is the crawl (B: a gold band over the top arc, a big number in the centre,
Assistant). Any key given overrides them.

Centre: `icon` (gift, heart, star, check) above `label` (offer_kicker_event: 64 to 96 px) and an optional `sub`.
Sizes: `size` is the ring words' cap height as a share of the frame width before the rules clamp it (default: the
role's floor, 63 px at 1440); `label_size` the
label's. Entrances: pop (default), fade, cut. Exits: shrink (default), fade, cut.
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from ..motion import eases as E
from . import capture as CAP
from . import glyphs as G
from .onpath import ICONS, _shade, icon
from .scene import Element, paint, rgba, ruled, sk

STYLES = ("seal", "crawl", "ribbon", "banner")
BADGE_ENTRANCES = ("pop", "fade", "cut")
BADGE_EXITS = ("shrink", "fade", "cut")
# Ravindra's round 4 picks (27 Nov 2026): A, the scalloped seal (dark, cream words, gold rule and gift), is the badge
# default; for a Hebrew (right-to-left) badge, B, the crawl over the top arc with a big number in the centre, gold band
HE_DEFAULT = {"style": "crawl", "family": "Assistant", "label_family": "Assistant", "label_size": 0.2,
              "colors": {"fill": "#1E1A17", "band": "#E3B65B", "band_ink": "#1E1A17", "ink": "#F6E7C8", "label": "#F6E7C8", "accent": "#E3B65B"}}
PALETTE = {"fill": "#1E1A17", "ink": "#F6E7C8", "accent": "#E3B65B", "edge": "#FFFFFF", "band": None, "band_ink": None, "ribbon": "#E3B65B",
           "ribbon_ink": "#1E1A17", "label": None, "shadow": "#000000"}


class BadgeEl(Element):
    kind = "badge"
    safe_default = True
    keys = {"style", "at", "r", "text", "bottom", "label", "sub", "icon", "colors", "family", "weight", "size", "label_size",
            "label_family", "label_weight", "label_role", "sub_role", "text_role", "tracking", "spin", "speed", "sep", "arc", "arc_bottom", "points", "depth",
            "entrance", "exit", "entrance_dur", "exit_dur", "keep_clear", "candidates", "tilt"}

    def __init__(self, s, ctx):
        from ..text import bidi
        from ..text import rules as R

        if bidi.has_rtl(str(s.get("text", ""))):
            s = {**HE_DEFAULT, **s, "colors": {**HE_DEFAULT["colors"], **(s.get("colors") or {})}}
        super().__init__(s, ctx)
        self.style = s.get("style", "seal")
        if self.style not in STYLES:
            raise CapabilityError(f"typemotion: badge style is one of {', '.join(STYLES)}")
        self.ent, self.ex = s.get("entrance", "pop"), s.get("exit", "shrink")
        if self.ent not in BADGE_ENTRANCES or self.ex not in BADGE_EXITS:
            raise CapabilityError(f"typemotion: badge entrance is one of {', '.join(BADGE_ENTRANCES)}, exit one of {', '.join(BADGE_EXITS)}")
        if s.get("icon") not in (None, *ICONS):
            raise CapabilityError(f"typemotion: badge icon is one of {', '.join(ICONS)}")
        text = str(s.get("text", "")).strip()
        if not text:
            raise CapabilityError("typemotion: badge text is empty")
        self.col = {**PALETTE, **(s.get("colors") or {})}
        self.c = ctx.xy(s.get("at", [0.5, 0.5]))
        k = ctx.k
        # ring words under the text rules (text_on_path_band)
        role = s.get("text_role", "text_on_path_band")
        fam0, wt0 = s.get("family", "Montserrat"), int(s.get("weight", 700))
        if "size" in s:
            size = float(s["size"])
        else:
            # the ring words at the role's floor (63 px at 1440 for text_on_path_band, round 4 pick): readable, and the
            # badge stays about a third of the frame, with room to sit clear of the product and the person
            rg = R.px_range({"text_role": role}, float(ctx.W))
            size = rg[0] * G.Face(ctx.lib, fam0, wt0).cap() / ctx.W if rg else 0.03
        text, fam, wt, size = ruled(ctx, role, text, fam0, wt0, size)
        self.face = G.Face(ctx.lib, fam, wt)
        self.cap = size * ctx.W
        self.px = self.cap / self.face.cap()
        tr = float(s.get("tracking", 0.05))
        self.tr = tr
        CAP.said(text)
        self.top = G.layout(text, self.face, self.px, None, "left", 1.0, tr, False, None)
        self.rtl = self.top.rtl
        self.bot = None
        if s.get("bottom"):
            btxt = ruled(ctx, role, str(s["bottom"]), fam, wt, size)[0]
            CAP.said(btxt)
            self.bot = G.layout(btxt, self.face, self.px, None, "left", 1.0, tr, False, None)
        self.band = self.cap * 2.4  # the band the ring words sit in
        # the radius the words need: the top line spans at most `arc` degrees of its circle
        # a seal's top line wraps up to 240 degrees and its bottom line 200, still upright (round 4); a crawl runs over 230
        arc = math.radians(float(s.get("arc", 240 if self.style != "crawl" else 230)))
        self.arc = arc
        need = (self.top.w if self.style != "crawl" else 0.0) / arc
        if self.bot is not None and self.style == "seal":
            need = max(need, self.bot.w / math.radians(float(s.get("arc_bottom", 200))))
        r = s.get("r", "auto")
        r_given = float(r) * ctx.W if r != "auto" else 0.0
        if self.style == "crawl":
            CAP.said(str(s.get("sep", "•")))
            unit0 = G.layout(f"{text} {s.get('sep', '•')} ", self.face, self.px, None, "left", 1.0, tr, False, None)
            need = max(need, unit0.w * 1.08 / arc)
        self.rt = max(r_given, need, 0.12 * ctx.W)  # radius of the words' centre line
        if self.style == "banner":
            self.rt = max(r_given, (self.top.w + 2.6 * self.cap) / (2 * math.sin(math.radians(28))) / 2.6)
        self.R = self.rt + self.band / 2  # the disc
        self.edge = 0.012 * ctx.W * float((s.get("colors") or {}).get("edge_width", 1.0)) if self.col.get("edge") else 0.0
        # centre: icon above the label
        self.label = None
        if s.get("label"):
            lrole = s.get("label_role", "offer_kicker_event")
            lmax = (self.rt - self.band / 2) * 1.75 if self.style != "banner" else None
            ls = float(s.get("label_size", 0.045))
            lt, lf, lw, ls = ruled(ctx, lrole, str(s["label"]), s.get("label_family", fam), int(s.get("label_weight", 800)), ls)
            lface = G.Face(ctx.lib, lf, lw)
            CAP.said(lt)
            self.label = G.layout(lt, lface, ls * ctx.W / lface.cap(), lmax, "center", 0.98, 0.02, False, None)
            if lmax and self.label.w > lmax:
                # a big centre offer (a number at the price role's size) widens the badge rather than shrinking below its role
                self.rt = self.label.w / 1.75 + self.band / 2
                self.R = self.rt + self.band / 2
        self.sub = None
        if s.get("sub"):
            st, sf, sw, ss = ruled(ctx, s.get("sub_role", "offer_kicker_event"), str(s["sub"]), fam, 700, 0.03)
            sface = G.Face(ctx.lib, sf, sw)
            CAP.said(st)
            self.sub = G.layout(st, sface, ss * ctx.W / sface.cap(), (self.rt - self.band / 2) * 1.6, "center", 1.0, 0.04, False, None)
        self.spin = float(s.get("spin", 10.0))
        self.speed = float(s.get("speed", 0.08))
        if self.style == "crawl":
            sep = str(s.get("sep", "•"))
            unit = f"{text} {sep} "
            one = G.layout(unit, self.face, self.px, None, "left", 1.0, tr, False, None)
            n = max(3, int(math.ceil((self.rt * arc) / max(1.0, one.w))) + 3)
            self.crawl = G.layout((unit * n).strip(), self.face, self.px, None, "left", 1.0, tr, False, None)
            self.period = one.w
        self.points = int(s.get("points", 16))
        self.depth = float(s.get("depth", 0.055))
        self.tilt = float(s.get("tilt", -6.0))
        self.keep_clear = bool(s.get("keep_clear", True))
        self.k = k

    # ------------------------------------------------------------------ timing
    def _dur(self, key, default):
        return float(self.s.get(key, default)) * float(self.ctx.reg.get("dur_scale", 1.0))

    def _pop(self, t):
        """(scale, alpha, turn) of the whole badge: pop and settle in, shrink or fade out."""
        ein, eout = self._dur("entrance_dur", 0.6), self._dur("exit_dur", 0.35)
        tin, tex = t - self.t_in, t - (self.t_out - eout)
        sc, al, turn = 1.0, 1.0, 0.0
        if self.ent == "pop":
            u = min(1.0, max(0.0, tin / ein))
            sc = E.curve(E.canonical("back.out(1.7)"), u, ein)
            al = min(1.0, u * 4.0)
            turn = -14.0 * (1 - E.curve(E.canonical("out_cubic"), u, ein))
        elif self.ent == "fade":
            al = min(1.0, max(0.0, tin / ein))
        if self.ex != "cut" and tex > 0:
            v = E.curve(E.canonical("in_cubic"), min(1.0, tex / eout), eout)
            al *= 1 - v
            if self.ex == "shrink":
                sc *= 1 - 0.35 * v
        return max(0.0, sc), max(0.0, al), turn + self.tilt

    def _run(self, t):
        """Seconds of constant motion so far: it starts after the pop with a short ease, never with a jump."""
        tt = max(0.0, t - self.t_in - self._dur("entrance_dur", 0.6) * (0.8 if self.ent == "pop" else 0.0))
        ramp = 0.6
        return tt * tt / (2 * ramp) if tt < ramp else tt - ramp / 2

    # ------------------------------------------------------------------ drawing
    def paint(self, canvas, t, opacity):
        s = sk()
        sc, al, turn = self._pop(t)
        a = opacity * al
        if a <= 0.003 or sc <= 0.01:
            return
        cx, cy = self.c
        canvas.save()
        m = s.Matrix.Translate(cx, cy)
        m.preRotate(turn)
        m.preScale(sc, sc)
        canvas.concat(m)
        run = self._run(t)
        spin = self.spin * run * (-1 if self.rtl else 1)
        R, e = self.R, self.edge
        if self.style == "banner":
            self._banner(canvas, a)
            canvas.restore()
            return
        disc = self._outline(R, spin if self.style != "crawl" else 0.0)
        # contact shadow: a tight dark one and a soft wide one, offset down (the sticker sits on the picture)
        sh = self.col.get("shadow") or "#000000"
        canvas.save()
        canvas.translate(0, 0.035 * R)
        canvas.drawPath(self._outline(R + e, spin if self.style != "crawl" else 0.0), paint(sh, a * 0.32, blur=0.06 * R))
        canvas.restore()
        canvas.save()
        canvas.translate(0, 0.012 * R)
        canvas.drawPath(self._outline(R + e, spin if self.style != "crawl" else 0.0), paint(sh, a * 0.25, blur=0.012 * R))
        canvas.restore()
        if e > 0:
            canvas.drawPath(self._outline(R + e, spin if self.style != "crawl" else 0.0), paint(self.col["edge"], a))
        canvas.drawPath(disc, paint(self.col["fill"], a))
        if self.style in ("seal", "ribbon"):
            self._rule(canvas, spin, a)
            self._words_top(canvas, self.top, a)
            if self.bot is not None and self.style == "seal":
                self._words_bottom(canvas, self.bot, a, self.rt, (0.0, 0.0), self.col["ink"])
        else:
            self._crawl(canvas, run, a)
            if self.bot is not None:
                self._words_bottom(canvas, self.bot, a, self.rt, (0.0, 0.0), self.col["ink"])
        self._centre(canvas, a)
        if self.style == "ribbon" and self.bot is not None:
            self._ribbon(canvas, a)
        canvas.restore()

    def _outline(self, R, spin_deg):
        """The disc's outline: a scalloped edge for seal and ribbon, a circle for crawl."""
        s = sk()
        p = s.Path()
        if self.style == "crawl":
            p.addCircle(0, 0, R)
            return p
        n, dep = self.points, self.depth
        steps = n * 16
        ph = math.radians(spin_deg)
        for i in range(steps + 1):
            th = 2 * math.pi * i / steps
            # rounded scallops: flat-topped bumps (a cosine raised to a soft power), the die-cut of an offer seal
            v = 0.5 + 0.5 * math.cos(n * (th - ph))
            rr = R * (1 - dep * (1 - v ** 0.55))
            x, y = rr * math.cos(th), rr * math.sin(th)
            (p.moveTo if i == 0 else p.lineTo)(x, y)
        p.close()
        return p

    def _rule(self, canvas, spin, a):
        """A dashed rule ring just inside the words' band, turning with the edge."""
        s = sk()
        r_in = self.rt - self.band / 2 + 0.1 * self.cap
        r_out = self.rt + self.band / 2 - self.R * self.depth * 1.15
        for rr in (r_in, r_out):
            n = max(24, int(2 * math.pi * rr / (self.cap * 0.55)))
            pt = paint(self.col["accent"], a)
            for i in range(n):
                th = math.radians(spin) + 2 * math.pi * i / n
                canvas.drawCircle(rr * math.cos(th), rr * math.sin(th), max(1.0, 0.07 * self.cap), pt)
        _ = s

    def _glyph_at(self, canvas, g, ang, rr, a, colour, upright_bottom=False):
        s = sk()
        x, y = rr * math.cos(ang), rr * math.sin(ang)
        m = s.Matrix.Translate(x, y)
        m.preRotate(math.degrees(ang) + (-90 if upright_bottom else 90))
        gl = G.Glyph(**{**g.__dict__, "x": -g.adv / 2, "y": self.cap / 2})
        G.draw_glyph(canvas, gl, paint(colour, a * rgba(colour)[3] / 255.0), m, alpha=a)

    def _words_top(self, canvas, lay, a):
        """The line over the top arc, centred at the top, upright: the visual order of a Hebrew line already runs right
        to left, so placing by its visual x reads correctly."""
        w = lay.w
        x0 = min((g.x for g in lay.glyphs), default=0.0)
        for g in lay.glyphs:
            d = (g.x - x0 + g.adv / 2) - w / 2
            self._glyph_at(canvas, g, -math.pi / 2 + d / self.rt, self.rt, a, self.col["ink"])

    def _words_arc_top(self, canvas, lay, a, rr, c, colour):
        w = lay.w
        x0 = min((g.x for g in lay.glyphs), default=0.0)
        canvas.save()
        canvas.translate(*c)
        for g in lay.glyphs:
            d = (g.x - x0 + g.adv / 2) - w / 2
            self._glyph_at(canvas, g, -math.pi / 2 + d / rr, rr, a, colour)
        canvas.restore()

    def _words_bottom(self, canvas, lay, a, rr, c, colour):
        """The line under the bottom arc, upright (letter tops toward the centre), left to right across the bottom."""
        w = lay.w
        x0 = min((g.x for g in lay.glyphs), default=0.0)
        canvas.save()
        canvas.translate(*c)
        for g in lay.glyphs:
            d = (g.x - x0 + g.adv / 2) - w / 2
            self._glyph_at(canvas, g, math.pi / 2 - d / rr, rr, a, colour, upright_bottom=True)
        canvas.restore()

    def _crawl(self, canvas, run, a):
        """The arched band over the top `arc` degrees with the text crawling along it; letters fade at its two ends."""
        s = sk()
        half = self.arc / 2
        band_col = self.col.get("band") or self.col["accent"]
        oval = s.Rect.MakeLTRB(-self.rt, -self.rt, self.rt, self.rt)
        bp = s.Path()
        bp.addArc(oval, math.degrees(-math.pi / 2 - half), math.degrees(2 * half))
        canvas.drawPath(bp, paint(band_col, a, stroke=self.band * 0.92, cap="round"))
        L = self.rt * 2 * half
        off = (self.speed * L * run) % self.period
        sgn = 1.0 if self.rtl else -1.0  # Latin moves left along the arc (its next word arrives from the right)
        x0 = min((g.x for g in self.crawl.glyphs), default=0.0)
        fade = 0.9 * self.cap
        ink = self.col.get("band_ink") or self.col["fill"]
        for g in self.crawl.glyphs:
            d = (g.x - x0 + g.adv / 2) - self.crawl.w / 2 + sgn * off
            if d < -L / 2 - g.adv or d > L / 2 + g.adv:
                continue
            edge = min(d + L / 2, L / 2 - d)
            ga = a * max(0.0, min(1.0, edge / fade))
            if ga <= 0.003:
                continue
            self._glyph_at(canvas, g, -math.pi / 2 + d / self.rt, self.rt, ga, ink)

    def _centre(self, canvas, a):
        s = sk()
        inner = self.rt - self.band / 2
        parts = []
        if self.s.get("icon"):
            parts.append(("icon", inner * 0.5))
        if self.label is not None:
            parts.append(("label", self.label.h))
        if self.sub is not None:
            parts.append(("sub", self.sub.h))
        gap = 0.18 * inner
        total = sum(h for _, h in parts) + gap * max(0, len(parts) - 1)
        y = -total / 2 - (0.12 * inner if (self.style == "ribbon" and self.bot is not None) else 0.0)
        lab_col = self.col.get("label") or self.col["ink"]
        for kind, h in parts:
            if kind == "icon":
                icon(canvas, self.s["icon"], (0.0, y + h / 2), h, self.col["accent"], a)
            else:
                lay = self.label if kind == "label" else self.sub
                bx = lay.bounds()
                m = s.Matrix.Translate(-(bx[0] + bx[2]) / 2, y - bx[1])
                colour = lab_col if kind == "label" else self.col["accent"]
                for g in lay.glyphs:
                    G.draw_glyph(canvas, g, paint(colour, a), m, alpha=a)
            y += h + gap

    def _ribbon(self, canvas, a):
        """A banner across the lower half: a gentle smile arc wider than the disc, folded tails, the bottom line upright."""
        Rb = self.R * 2.6
        span = max((self.bot.w + 2.2 * self.cap) / Rb, 2 * math.asin(min(0.98, self.R * 1.12 / Rb)))
        self._ribbon_at(canvas, a, Rb, self.R * 0.42 - Rb, span, self.band * 0.95, self.bot)

    def _banner_geo(self):
        Rb = self.rt * 2.6
        span = (self.top.w + 2.6 * self.cap) / Rb
        return Rb, -Rb, span, self.band * 1.05

    def _banner(self, canvas, a):
        """The standalone arched banner (the text's centre line passes through the badge's centre), the label on a solid
        pill under it."""
        s = sk()
        Rb, cy, span, h = self._banner_geo()
        # the arch: a frown (the circle below), so the banner bows up like a seal's banner over a product
        self._ribbon_at(canvas, a, Rb, cy, span, h, self.top, frown=True)
        if self.label is not None:
            bx = self.label.bounds()
            w, hh = bx[2] - bx[0], bx[3] - bx[1]
            pad = 0.55 * hh
            y0 = h * 0.85
            r = s.Rect.MakeLTRB(-w / 2 - pad * 1.5, y0, w / 2 + pad * 1.5, y0 + hh + 2 * pad)
            canvas.drawRoundRect(r, r.height() / 2, r.height() / 2, paint(self.col.get("pill") or self.col["fill"], a))
            m = s.Matrix.Translate(-(bx[0] + bx[2]) / 2, y0 + pad - bx[1])
            for g in self.label.glyphs:
                G.draw_glyph(canvas, g, paint(self.col.get("label") or self.col["ink"], a), m, alpha=a)

    def _ribbon_at(self, canvas, a, Rb, cy, span, h, lay, frown=False):
        s = sk()
        if frown:
            cy = Rb  # circle below: its top arc
        oval = s.Rect.MakeLTRB(-Rb, cy - Rb, Rb, cy + Rb)
        p = s.Path()
        if frown:
            p.addArc(oval, -90 - math.degrees(span / 2), math.degrees(span))
        else:
            p.addArc(oval, 90 + math.degrees(span / 2), -math.degrees(span))
        col = self.col["ribbon"]
        fold = _shade(col, 0.62)
        tail = _shade(col, 0.8)
        # tails behind the band ends
        for sg in (-1, 1):
            ang = (-math.pi / 2 + sg * span / 2) if frown else (math.pi / 2 - sg * span / 2)
            ex, ey = Rb * math.cos(ang), cy + Rb * math.sin(ang)
            # outward along the tangent (away from the banner's middle), and the tail drops downward on screen
            tx, ty = -math.sin(ang), math.cos(ang)
            if (tx * sg) < 0:
                tx, ty = -tx, -ty
            nx, ny = (-math.cos(ang), -math.sin(ang)) if frown else (math.cos(ang), math.sin(ang))
            if ny < 0:
                nx, ny = -nx, -ny
            ln, dp = h * 1.1, h * 0.32

            def P(u, v):
                return ex + tx * u + nx * v, ey + ty * u + ny * v

            tp = s.Path()
            tp.moveTo(*P(-h * 0.5, dp - h / 2))
            tp.lineTo(*P(ln, dp - h / 2))
            tp.lineTo(*P(ln - h * 0.38, dp))
            tp.lineTo(*P(ln, dp + h / 2))
            tp.lineTo(*P(-h * 0.5, dp + h / 2))
            tp.close()
            canvas.drawPath(tp, paint(tail, a))
            fp = s.Path()
            fp.moveTo(*P(-h * 0.5, h / 2))
            fp.lineTo(*P(0.0, h / 2))
            fp.lineTo(*P(0.0, dp + h / 2))
            fp.close()
            canvas.drawPath(fp, paint(fold, a))
        canvas.drawPath(p, paint("#000000", a * 0.25, stroke=h * 1.02, blur=0.01 * self.R, cap="butt"))
        canvas.drawPath(p, paint(col, a, stroke=h, cap="butt"))
        if frown:
            self._words_arc_top(canvas, lay, a, Rb, (0.0, cy), self.col["ribbon_ink"])
        else:
            self._words_bottom(canvas, lay, a, Rb, (0.0, cy), self.col["ribbon_ink"])

    # ------------------------------------------------------------------ geometry
    def rest_bounds(self):
        cx, cy = self.c
        if self.style == "banner":
            Rb, _cy, span, h = self._banner_geo()
            half_w = Rb * math.sin(span / 2) + h * 1.3
            top = -(1 - math.cos(span / 2)) * 0 - h * 0.6
            bot = Rb * (1 - math.cos(span / 2)) + h * 0.9
            if self.label is not None:
                bx = self.label.bounds()
                bot = max(bot, h * 0.85 + (bx[3] - bx[1]) * 2.1)
            return (cx - half_w, cy + top, cx + half_w, cy + bot)
        R = (self.R + self.edge) * 1.04
        if self.style == "ribbon" and self.bot is not None:
            Rb = self.R * 2.6
            span = max((self.bot.w + 2.2 * self.cap) / Rb, 2 * math.asin(min(0.98, self.R * 1.12 / Rb)))
            half_w = Rb * math.sin(span / 2) + self.band * 1.2
            return (cx - max(R, half_w), cy - R, cx + max(R, half_w), cy + R + 0.1 * R)
        return (cx - R, cy - R, cx + R, cy + R * 1.06)

    def moved(self, c) -> None:
        """Move the badge's centre (keep-clear placement)."""
        self.c = (float(c[0]), float(c[1]))

    def models(self):
        return [f"font:{self.face.family}"]
