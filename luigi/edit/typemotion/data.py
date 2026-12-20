"""Data motion for claims: counters, odometer rolls, bars and a percentage ring.

    {"kind": "counter", "to": 87, "suffix": "%", "locale": "cs", "mode": "roll", "dur": 1.4, "size": 0.09,
     "label": "méně padajících vlasů", "source": "4týdenní test, 112 žen", "at": [0.5, 0.42]}
    {"kind": "bars", "items": [{"label": "Week 1", "value": 21}, {"label": "Week 4", "value": 64, "hi": true}], "suffix": "%"}
    {"kind": "ring", "value": 0.92, "label": "would buy again", "source": "survey of 1,240 customers"}

Numbers are set in the font's tabular figures, right-aligned into the final number's cells, so a counter never jitters
as it climbs. `locale` formats them: en 12,400.5 and 87%; cs 12 400,5 and 87 % (no-break spaces); pl 12 400,5 and
87%; he 12,400.5 (the Hebrew label sits right to left beside a left-to-right number). Modes: count (the value eases to
its target), roll (a slot roll: each digit column turns up to its digit, the columns landing left to right).

Every data element is a claim: the capability lists it under `claims` with its source line, and the gate flag
`claim_review` asks a person to approve the number and its source before export (as the before/after slider does).
`claim: false` opts out for a number that is not a claim (a price, a countdown).

Colours are keys on every element (round 1: changeable on all): `color` (the number), `label_color`, `source_color`;
ring `ring_color` and `track_color`; bars `bar_color`, `hi_color` (the highlighted bar) and `num_color`. A counter
arrives out of a soft blur (`appear` blur, the default) or plainly (fade).
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from ..motion import eases as E
from . import capture as CAP
from . import glyphs as G
from .scene import Element, TextBlock, paint, ruled, sk

LOCALES = {"en": (",", ".", ""), "cs": (" ", ",", " "), "pl": (" ", ",", ""), "he": (",", ".", "")}
FAM = ("Montserrat", 800)


def fmt(v: float, decimals: int = 0, locale: str = "en", prefix: str = "", suffix: str = "", grouping: bool = True) -> str:
    if locale not in LOCALES:
        raise CapabilityError(f"typemotion: locale is one of {', '.join(LOCALES)}")
    th, dec, pct = LOCALES[locale]
    s = f"{abs(v):,.{int(decimals)}f}" if grouping else f"{abs(v):.{int(decimals)}f}"
    s = s.replace(",", "\u0000").replace(".", dec).replace("\u0000", th)
    if v < 0:
        s = "-" + s
    if suffix.startswith("%"):
        suffix = pct + suffix
    return f"{prefix}{s}{suffix}"


def counter_text(s: dict) -> str:
    """The string a counter ends on, as drawn: its `to` joined with `prefix` and `suffix` (luigi/edit/screentext.py
    declares it from here, so the editor checks the words a viewer reads)."""
    return fmt(float(s["to"]), int(s.get("decimals", 0)), s.get("locale", "en"), str(s.get("prefix", "")), str(s.get("suffix", "")), bool(s.get("grouping", True)))


def ring_counter(s: dict) -> dict:
    """A ring draws a counter: its value (0 to 1) as a percentage, `suffix` "%" unless set. RingEl and ring_text both use this."""
    return {"to": round(float(s.get("value", 0)) * 100, int(s.get("decimals", 0))), "suffix": s.get("suffix", "%")}


def ring_text(s: dict) -> str:
    """A ring's number as drawn."""
    return counter_text({**s, **ring_counter(s)})


def bar_text(s: dict, it: dict) -> str:
    """One bar's number as drawn: the item's value with the bars' `suffix`."""
    return fmt(float(it["value"]), int(s.get("decimals", 0)), s.get("locale", "en"), "", s.get("suffix", ""))


class Number:
    """A number drawn into the final value's tabular cells, counted or rolled."""

    def __init__(self, ctx, final: str, family: str, weight: int, size: float, at, color, anchor: str = "center", role: str | None = "data_number"):
        self.ctx = ctx
        _t, family, weight, size = ruled(ctx, role, final, family, int(weight), float(size))
        self.face = G.Face(ctx.lib, family, int(weight))
        self.px = float(size) * ctx.W / self.face.cap()
        self.color = color
        CAP.said(final)
        self.lay = G.layout(final, self.face, self.px, None, "left", 1.0, 0.0, True)
        x0, y0, x1, y1 = self.lay.bounds()
        ax, ay = ctx.xy(at)
        dy = {"center": ay - (y0 + y1) / 2, "top": ay - y0, "bottom": ay - y1}[anchor]
        self.lay.shift(ax - self.lay.w / 2, dy)
        self.final = final
        cells: dict[int, list] = {}
        for g in self.lay.glyphs:
            cells.setdefault(g.letter, []).append(g)
        # one per character of `final`, a space's cell empty: a suffix with spaces ("% of users") kept the later cells
        # off by one and the paint failed (found by the dry run, B6.5 fifth review)
        # glyph letters number the clusters that draw, skipping spaces: place them back on their characters
        drawn = [cells[k] for k in sorted(cells)]
        at = [j for j, ch in enumerate(final) if not ch.isspace()]
        if len(at) == len(drawn):
            self.cells = [[] for _ in final]
            for j, gs in zip(at, drawn, strict=True):
                self.cells[j] = gs
        else:
            self.cells = drawn
        self.base = self.lay.lines[0]["base"]
        self._glyph: dict[str, list] = {}
        self.blur = 0.0  # sigma (px) while the number blurs in

    def glyphs_of(self, ch: str) -> list:
        if ch not in self._glyph:
            self._glyph[ch] = [] if ch.isspace() else G.layout(ch, self.face, self.px, None, "left", 1.0, 0.0, True).glyphs
        return self._glyph[ch]

    def cell_box(self, j: int):
        return G.group_box(self.cells[j])

    def cell_x(self, j: int) -> tuple[float, float]:
        gs = self.cells[j]
        x0 = min(g.x for g in gs)
        return x0, sum(g.adv for g in gs)

    def draw_char(self, canvas, ch: str, j: int, dy: float, alpha: float) -> None:
        gs = self.glyphs_of(ch)
        if not gs:
            return
        cx, cw = self.cell_x(j)
        w = sum(g.adv for g in gs)
        x = cx + (cw - w) / 2
        for g in gs:
            gl = G.Glyph(**{**g.__dict__, "x": x + g.x, "y": self.base + dy})
            G.draw_glyph(canvas, gl, paint(self.color, alpha, self.blur), None, alpha, self.blur)

    def draw(self, canvas, text: str, alpha: float = 1.0) -> None:
        """`text` right-aligned into the final cells."""
        CAP.said(text)
        n, m = len(self.final), len(text)
        for i, ch in enumerate(text):
            j = n - m + i
            if 0 <= j < n:
                self.draw_char(canvas, ch, j, 0.0, alpha)

    def roll(self, canvas, p: float, alpha: float = 1.0) -> None:
        """A slot roll: every digit column turns up from 0 to its digit (the last two columns one turn more), the
        columns landing left to right as p (0..1) completes; separators and affixes stay put."""
        s = sk()
        cols = [j for j, ch in enumerate(self.final) if ch.isdigit()]
        if not cols:
            return
        n = len(cols)
        x0, y0, x1, y1 = self.lay.bounds()
        hgt = (y1 - y0) * 1.25
        for j, ch in enumerate(self.final):
            if j not in cols:
                self.draw_char(canvas, ch, j, 0.0, alpha)
                continue
            k = cols.index(j)
            land = 0.55 + 0.45 * k / max(1, n - 1)  # the leftmost column lands first
            u = min(1.0, p / land)
            e = 1 - (1 - u) ** 3
            target = int(ch) + (10 if k >= n - 2 else 0)  # the last two columns turn once more; more spins smear
            v = target * e
            d = int(math.floor(v + 1e-9)) % 10
            frac = v - math.floor(v + 1e-9)
            bx = self.cell_box(j)
            canvas.save()
            canvas.clipRect(s.Rect.MakeLTRB(bx[0] - self.px * 0.2, y0 - hgt * 0.12, bx[2] + self.px * 0.2, y1 + hgt * 0.04), True)
            self.draw_char(canvas, str(d), j, -frac * hgt, alpha)
            if frac > 1e-3:
                self.draw_char(canvas, str((d + 1) % 10), j, (1 - frac) * hgt, alpha)
            canvas.restore()


class _Claim(Element):
    def claim(self) -> dict | None:
        if not self.s.get("claim", True):
            return None
        return {"id": self.id, "kind": self.kind, "value": self.s.get("to", self.s.get("value", [i.get("value") for i in self.s.get("items", [])])),
                "source": self.s.get("source")}

    def _source(self, ctx, y: float, color, align_x: float = 0.5):
        if not self.s.get("source"):
            return None
        # fine print at P9's floor: a cap height of 1.5% of the frame height unless the call sets source_size
        size = float(self.s.get("source_size") or 0.015 * ctx.H / ctx.W)
        return TextBlock(ctx, self.s["source"], "Open Sans", 400, size, (align_x, y), "top",
                         0.72, "center", color=color, entrance="fade", exit="fade", text_role="footnote_legal_source")


class CounterEl(_Claim):
    kind = "counter"
    keys = {"num_role", "label_role", "from", "to", "decimals", "prefix", "suffix", "locale", "dur", "ease", "family", "weight", "size", "at", "color", "mode", "label",
            "label_size", "label_color", "source", "source_size", "source_color", "claim", "grouping", "delay", "appear"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        if "to" not in s:
            raise CapabilityError("typemotion: a counter needs to")
        self.mode = s.get("mode", "count")
        if s.get("appear", "blur") not in ("blur", "fade"):
            raise CapabilityError("typemotion: counter appear is blur or fade")
        if self.mode not in ("count", "roll"):
            raise CapabilityError("typemotion: counter mode is count or roll")
        self.a, self.b = float(s.get("from", 0)), float(s["to"])
        self.dec = int(s.get("decimals", 0))
        self.loc = s.get("locale", "en")
        self.pre, self.suf = str(s.get("prefix", "")), str(s.get("suffix", ""))
        self.grp = bool(s.get("grouping", True))
        final = counter_text(s)
        fam, wt = s.get("family", FAM[0]), int(s.get("weight", FAM[1]))
        self.color = s.get("color", "#FFFFFF")
        at = s.get("at", [0.5, 0.42])
        self.num = Number(ctx, final, fam, wt, float(s.get("size", 0.09)), at, self.color, role=s.get("num_role", "data_number"))
        self.dur = float(s.get("dur", 1.4)) * float(ctx.reg.get("dur_scale", 1.0))
        self.delay = float(s.get("delay", 0.15))
        self.curve = E.canonical(s.get("ease", "out_expo"), ctx.reg)
        nb = self.num.lay.bounds()
        gap = 0.018 * ctx.W
        self.label = None
        if s.get("label"):
            self.label = TextBlock(ctx, s["label"], "Open Sans", 600, float(s.get("label_size", 0.03)), (at[0], (nb[3] + gap) / ctx.H), "top",
                                   0.8, "center", color=s.get("label_color", self.color), entrance="word_rise", exit="fade",
                                   text_role=s.get("label_role", "data_label"))
        lb = self.label.bounds() if self.label else nb
        self.src = self._source(ctx, (lb[3] + gap * 1.2) / ctx.H, s.get("source_color", s.get("label_color", self.color)), at[0])

    def value(self, t: float) -> float:
        u = (t - self.t_in - self.delay) / max(self.dur, 1e-3)
        return self.a + (self.b - self.a) * E.curve(self.curve, min(1.0, max(0.0, u)), self.dur)

    def paint(self, canvas, t, opacity):
        # round 1: the number arrives smoothly, out of a soft blur (appear: blur, the default) or plainly (fade)
        app = self.s.get("appear", "blur")
        u_in = min(1.0, max(0.0, (t - self.t_in) / 0.5))
        e_in = E.curve(E.canonical("out_cubic"), u_in, 0.5)
        fade = e_in * min(1.0, max(0.0, (self.t_out - t) / 0.3))
        a = opacity * fade
        v = self.value(t)
        nb = self.num.lay.bounds()
        canvas.save()
        if app == "blur" and u_in < 1:
            self.num.blur = (1 - e_in) * 14 * self.ctx.k
            sc_ = 1.0 + 0.06 * (1 - e_in)
            cx, cy = (nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2
            canvas.translate(cx, cy)
            canvas.scale(sc_, sc_)
            canvas.translate(-cx, -cy)
        else:
            self.num.blur = 0.0
        if self.mode == "roll":
            u = (t - self.t_in - self.delay) / max(self.dur, 1e-3)
            self.num.roll(canvas, min(1.0, max(0.0, u)), a)
        else:
            self.num.draw(canvas, fmt(round(v, self.dec), self.dec, self.loc, self.pre, self.suf, self.grp), a)
        canvas.restore()
        if self.label:
            self.label.draw(canvas, t, self.t_in + self.delay + self.dur * 0.35, self.t_out, opacity)
        if self.src:
            self.src.draw(canvas, t, self.t_in + self.delay + self.dur * 0.6, self.t_out, opacity * 0.85)

    def rest_bounds(self):
        bs = [self.num.lay.bounds()] + ([self.label.bounds()] if self.label else []) + ([self.src.bounds()] if self.src else [])
        return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))

    def hits(self):
        return [{"t": round(self.t_in + self.delay, 6), "kind": "count_start", "layer": self.id, "track": None},
                {"t": round(self.t_in + self.delay + self.dur, 6), "kind": "count_land", "layer": self.id, "track": None}]

    def models(self):
        return [f"font:{self.num.face.family}", "font:Open Sans"]


class RingEl(CounterEl):
    """kind ring: a percentage ring drawn on round its track, the counter inside."""
    kind = "ring"
    keys = CounterEl.keys | {"value", "radius", "thickness", "track_color", "ring_color"}  # `to` and `mode` come from value

    def __init__(self, s, ctx):
        v = float(s.get("value", 0))
        if not 0 <= v <= 1:
            raise CapabilityError("typemotion: ring value is 0 to 1")
        s2 = {k: x for k, x in s.items() if k not in ("value", "radius", "thickness", "track_color", "ring_color")}
        s2.update({**ring_counter(s), "size": s.get("size", 0.045)})
        self.R = float(s.get("radius", 0.2)) * ctx.W
        at = s.get("at", [0.5, 0.42])
        self.c = ctx.xy(at)
        s2["at"] = at
        lab = s2.pop("label", None)
        src = s2.pop("source", None)
        super().__init__(s2, ctx)
        self.s = s
        self.th = float(s.get("thickness", 0.05)) * ctx.W
        gap = 0.04 * ctx.W  # clear of the ring's outer edge (round 1: the label sat on the ring)
        self.label = None
        if lab:
            self.label = TextBlock(ctx, lab, "Open Sans", 600, float(s.get("label_size", 0.03)), (at[0], (self.c[1] + self.R + self.th / 2 + gap) / ctx.H), "top",
                                   0.8, "center", color=s.get("label_color", self.color), entrance="word_rise", exit="fade",
                                   text_role=s.get("label_role", "data_label"))
        self.src = None
        if src:
            lb = self.label.bounds() if self.label else (0, 0, 0, self.c[1] + self.R + self.th / 2)
            self.src = self._source(ctx, (lb[3] + gap * 0.6) / ctx.H, s.get("source_color", s.get("label_color", self.color)), at[0])
        self.v = v

    def paint(self, canvas, t, opacity):
        s = sk()
        fade = min(1.0, max(0.0, (t - self.t_in) / 0.25)) * min(1.0, max(0.0, (self.t_out - t) / 0.3))
        cx, cy = self.c
        oval = s.Rect.MakeLTRB(cx - self.R, cy - self.R, cx + self.R, cy + self.R)
        canvas.drawOval(oval, paint(self.s.get("track_color", "#FFFFFF"), opacity * fade * 0.22, stroke=self.th))
        frac = (self.value(t) - self.a) / max(1e-6, (self.b - self.a)) * self.v
        if frac > 1e-4:
            p = s.Path()
            p.addArc(oval, -90.0, 360.0 * frac)
            canvas.drawPath(p, paint(self.s.get("ring_color", "#F2C94C"), opacity * fade, stroke=self.th, cap="round"))
        super().paint(canvas, t, opacity)

    def rest_bounds(self):
        cx, cy = self.c
        b = super().rest_bounds()
        return (min(b[0], cx - self.R - self.th), min(b[1], cy - self.R - self.th), max(b[2], cx + self.R + self.th), max(b[3], cy + self.R + self.th))

    def claim(self):
        if not self.s.get("claim", True):
            return None
        return {"id": self.id, "kind": "ring", "value": self.v, "source": self.s.get("source")}


class BarsEl(_Claim):
    kind = "bars"
    keys = {"num_role", "label_role", "items", "max", "box", "suffix", "decimals", "locale", "color", "bar_color", "hi_color", "each", "dur", "ease", "size", "source",
            "source_size", "source_color", "claim", "family", "label_color", "num_color"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        items = s.get("items") or []
        if not items or not all(isinstance(i, dict) and "value" in i and "label" in i for i in items):
            raise CapabilityError("typemotion: bars items are [{label, value, hi?}, ...]")
        self.items = items
        x, y, w, h = s.get("box", [0.12, 0.34, 0.76, 0.3])
        self.box = (x * ctx.W, y * ctx.H, w * ctx.W, h * ctx.H)
        self.mx = float(s.get("max", max(float(i["value"]) for i in items) * 1.08))
        self.dur = float(s.get("dur", 0.9)) * float(ctx.reg.get("dur_scale", 1.0))
        self.each = float(s.get("each", 0.14))
        self.curve = E.canonical(s.get("ease", "default"), ctx.reg)
        self.color = s.get("color", "#FFFFFF")
        n = len(items)
        X, Y, Wd, Hd = self.box
        row = Hd / n
        self.bar_h = row * 0.38
        size = float(s.get("size", 0.02))
        self.rows = []
        for i, it in enumerate(items):
            top = Y + i * row
            lab = TextBlock(ctx, it["label"], s.get("family", "Open Sans"), 600, size, (X / ctx.W, (top + row * 0.08) / ctx.H), "top", None, "left",
                            color=s.get("label_color", self.color), entrance="word_rise", exit="fade", text_role=s.get("label_role", "ring_or_bar_labels"))
            lb = lab.bounds()
            by = lb[3] + row * 0.1
            final = bar_text(s, it)
            self.rows.append({"lab": lab, "y": by, "v": float(it["value"]), "hi": bool(it.get("hi")), "final": final})
        self.size = size
        self.nums = {}
        self.src = self._source(ctx, (Y + Hd + 0.015 * ctx.H) / ctx.H, s.get("source_color", s.get("label_color", self.color)), (X + Wd / 2) / ctx.W)

    def _num(self, i: int, x_end: float, y: float) -> Number:
        key = (i, round(x_end))
        r = self.rows[i]
        if i not in self.nums:
            self.nums[i] = Number(self.ctx, r["final"], "Montserrat", 800, self.size, ((x_end) / self.ctx.W, (y + self.bar_h / 2) / self.ctx.H), self.s.get("num_color", self.color),
                                  role=self.s.get("num_role", "ring_or_bar_labels"))
        del key
        return self.nums[i]

    def paint(self, canvas, t, opacity):
        s = sk()
        X, Y, Wd, Hd = self.box
        fade = min(1.0, max(0.0, (self.t_out - t) / 0.3))
        a = opacity * fade
        for i, r in enumerate(self.rows):
            t0 = self.t_in + i * self.each
            r["lab"].draw(canvas, t, t0, self.t_out, opacity)
            u = (t - t0 - 0.15) / max(self.dur, 1e-3)
            p = E.curve(self.curve, min(1.0, max(0.0, u)), self.dur) if u > 0 else 0.0
            full = Wd * 0.78 * r["v"] / self.mx
            w = full * p
            canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(X, r["y"], Wd * 0.78, self.bar_h), self.bar_h / 2, self.bar_h / 2),
                             paint(self.s.get("bar_color", "#FFFFFF"), a * 0.16))
            if w > 0.5:
                col = self.s.get("hi_color", "#F2C94C") if r["hi"] else self.s.get("bar_color", "#FFFFFF")
                canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(X, r["y"], max(w, self.bar_h), self.bar_h), self.bar_h / 2, self.bar_h / 2),
                                 paint(col, a * (0.95 if r["hi"] else 0.7)))
                num = self._num(i, X + Wd * 0.78 + 0.075 * self.ctx.W, r["y"])
                num.draw(canvas, fmt(round(r["v"] * p, int(self.s.get("decimals", 0))), int(self.s.get("decimals", 0)), self.s.get("locale", "en"), "", self.s.get("suffix", "")),
                         a * min(1.0, p * 3))
        if self.src:
            self.src.draw(canvas, t, self.t_in + self.each * len(self.rows) + self.dur * 0.5, self.t_out, opacity * 0.85)

    def rest_bounds(self):
        X, Y, Wd, Hd = self.box
        return (X, Y, X + Wd, Y + Hd + (0.04 * self.ctx.H if self.src else 0))

    def hits(self):
        return [{"t": round(self.t_in + i * self.each + 0.15 + self.dur, 6), "kind": "bar_land", "layer": self.id, "track": None} for i in range(len(self.rows))]

    def models(self):
        return ["font:Montserrat", f"font:{self.s.get('family', 'Open Sans')}", "font:Open Sans"]
