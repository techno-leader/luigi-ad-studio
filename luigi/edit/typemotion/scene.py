"""The type-motion scene: elements drawn with skia at full resolution, timed by the motion spec (anchors, eases,
register), with an exact motion-blur shutter.

Conventions every element shares:
- `at` [x, y]: fractions of the frame width and height; `size`: the cap height as a share of the frame WIDTH (so a
  line keeps its size between 9:16 and 4:5 at the same width); stroke widths and blur in px on a 1080-wide frame.
- `in` / `out`: anchors (seconds, beat:N, bar:N, word:N, cut:N, end, with +0.1 or -2f). The entrance starts at `in`,
  the exit ends at `out`.
- `tracks`: motion-spec keyframes for the whole element (x, y as fractions of the frame, scale, rotate, opacity),
  with the spec's anticipate / overshoot helpers; resolved once by luigi.edit.motion.spec.
- `safe`: whether the element must sit inside the placement's safe zone (text, callouts, data and UI default true;
  ribbons that cross the frame and the zoom-through default false).
- `text_role`: the text rules' role every word is set under (luigi.edit.text.rules, Ravindra's guidelines): the size
  is clamped to the role's px range at 1440 wide (scaled to the canvas) and the 48 px floor, the face and weight snap
  to what the role allows, and an upper-case role sets the text in capitals. Each kind has a default role (a text line
  statement_line, a ribbon text_on_path_band, type as image type_as_image_word, a callout callout_label, a counter
  data_number, ...); `"text_role": null` opts a line out. Alignment is not a rule: each use sets its own.
"""
from __future__ import annotations

import numpy as np

from ..contract import CapabilityError
from ..motion import blur as MB
from ..motion import spec as S
from ..text import runs as TR
from ..text.fonts import Library
from . import capture as CAP
from . import glyphs as G
from . import units as U


def sk():
    return G._skia()


def ruled(ctx, role, text: str, family: str, weight: int, size: float, italic: bool = False, width: int = 100):
    """(text, family, weight, size) under the text rules for `role`; size stays a cap height share of the frame width.
    No role, an unknown role or the rules off: as given."""
    from ..text import bidi
    from ..text import rules as R

    if not role or R.role_of({"text_role": role}) is None:
        return text, family, weight, size
    st = R.govern({"text_role": role, "family": family, "weight": int(weight), "case": "as_is"}, ctx.lib.has, bidi.has_rtl(text))
    fam, wt = st.get("family", family), int(st.get("weight", weight))
    if st.get("case") == "upper":
        text = text.upper()
    elif st.get("case") == "lower":
        text = text.lower()
    cap = G.Face(ctx.lib, fam, wt, italic, width).cap()
    em = float(size) * ctx.W / cap
    em2 = R.clamp_px({"text_role": role}, em, float(ctx.W))
    return text, fam, wt, em2 * cap / ctx.W


def rgba(c, alpha: float = 1.0) -> tuple[int, int, int, int]:
    r, g, b, a = TR.hexrgba(c if c is not None else "#FFFFFF")
    return r, g, b, int(round(a * max(0.0, min(1.0, alpha))))


def paint(c="#FFFFFF", alpha: float = 1.0, blur: float = 0.0, stroke: float = 0.0, cap: str = "round", shader=None):
    """A skia paint: colour (hex or list), alpha 0..1, Gaussian blur sigma in px, stroke width in px (0 = fill)."""
    s = sk()
    r, g, b, a = rgba(c, alpha)
    kw = {}
    if shader is not None:
        # skia-python's setShader clones the shader through a PNG encode of its image (10 ms at 540 wide):
        # the constructor keyword keeps the reference
        kw["Shader"] = shader
    if blur > 0.25:
        kw["MaskFilter"] = s.MaskFilter.MakeBlur(s.kNormal_BlurStyle, float(blur))
    p = s.Paint(AntiAlias=True, Color=s.Color(r, g, b, a), **kw)
    if shader is not None:
        p.setAlphaf(a / 255.0)
    if stroke > 0:
        p.setStyle(s.Paint.kStroke_Style)
        p.setStrokeWidth(float(stroke))
        p.setStrokeCap({"round": s.Paint.kRound_Cap, "butt": s.Paint.kButt_Cap, "square": s.Paint.kSquare_Cap}[cap])
        p.setStrokeJoin(s.Paint.kRound_Join)
    return p


class Ctx:
    """What every element can read: frame size and rate, the register, anchors, fonts and the image sources."""

    def __init__(self, W: int, H: int, fps: float, duration: float, register: dict, anchors: dict, lib: Library):
        self.W, self.H, self.fps, self.duration = W, H, fps, duration
        self.reg, self.anchors, self.lib = register, anchors, lib
        self.k = W / 1080.0
        self.fill = None  # skia.Image of the fill source at the current frame (type as image)
        self.images: dict[str, object] = {}  # slot -> skia.Image (UI mockups, cut-outs)
        self.elements: dict[str, Element] = {}
        self.frame_t: float | None = None  # the frame being drawn (set by Frames)

    def at(self, v, default):
        if v is None:
            return float(default)
        return float(S.anchor(v, self.anchors))

    def xy(self, p) -> tuple[float, float]:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise CapabilityError("typemotion: a point is [x, y] as fractions of the frame")
        return float(p[0]) * self.W, float(p[1]) * self.H


class Element:
    kind = ""
    safe_default = True
    keys: set[str] = set()
    common = {"id", "kind", "in", "out", "tracks", "anticipate", "overshoot", "safe", "z"}

    def __init__(self, s: dict, ctx: Ctx):
        bad = set(s) - self.keys - self.common
        if bad:
            raise CapabilityError(f"typemotion: {self.kind} element keys are {', '.join(sorted(self.keys | self.common))} (not {', '.join(sorted(bad))})")
        self.s, self.ctx = s, ctx
        self.id = str(s.get("id") or "")
        self.t_in = ctx.at(s.get("in"), 0.0)
        self.t_out = ctx.at(s.get("out"), ctx.duration)
        if self.t_out <= self.t_in:
            raise CapabilityError(f"typemotion: {self.id}: out must come after in")
        self.layer = None  # resolved element tracks
        self.safe = bool(s.get("safe", self.safe_default))

    # -------------------------------------------------------------- the element's own transform
    def el_state(self, t: float) -> dict:
        return S.state(self.layer, t) if self.layer else dict(S.IDENTITY, visible=True)

    def pivot(self) -> tuple[float, float]:
        b = self.rest_bounds()
        if b is None:
            return self.ctx.W / 2, self.ctx.H / 2
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    def el_matrix(self, st: dict):
        s = sk()
        px, py = self.pivot()
        m = s.Matrix.Translate(px + float(st["x"]) * self.ctx.W, py + float(st["y"]) * self.ctx.H)
        if st.get("rotate"):
            m.preRotate(float(st["rotate"]))
        sx = float(st["scale"]) * float(st.get("scale_x", 1.0))
        sy = float(st["scale"]) * float(st.get("scale_y", 1.0))
        if sx != 1 or sy != 1:
            m.preScale(sx, sy)
        m.preTranslate(-px, -py)
        return m

    def live(self, t: float) -> bool:
        return self.t_in - 1e-6 <= t < self.t_out + 1e-6

    def draw(self, canvas, t: float) -> None:
        # in and out are judged at the frame's own time (a layer is either in a frame or not, as in After Effects);
        # the shutter's sub-samples only move it, clamped to its life
        ft = self.ctx.frame_t if self.ctx.frame_t is not None else t
        if not self.live(ft):
            return
        t = min(max(t, self.t_in), self.t_out - 1e-6)
        st = self.el_state(t)
        if not st.get("visible", True) or float(st["opacity"]) <= 0.002:
            return
        canvas.save()
        canvas.concat(self.el_matrix(st))
        self.paint(canvas, t, float(st["opacity"]))
        canvas.restore()

    def paint(self, canvas, t: float, opacity: float) -> None:
        raise NotImplementedError

    def rest_bounds(self) -> tuple[float, float, float, float] | None:
        """The element's box once it has entered (frame px), for the safe-zone check and as its pivot."""
        return None

    def hits(self) -> list[dict]:
        return [{"t": round(self.t_in, 6), "kind": f"{self.kind}_in", "layer": self.id, "track": None}]

    def word_box(self, word: int | None = None) -> tuple[float, float, float, float] | None:
        return self.rest_bounds()

    def models(self) -> list[str]:
        return []


# ------------------------------------------------------------------------------------------------ text block
class TextBlock:
    """A laid-out text with an entrance and exit on the per-letter system, optionally animating variable axes."""

    def __init__(self, ctx: Ctx, text: str, family: str = "Open Sans", weight: int = 600, size: float = 0.05, at=(0.5, 0.5),
                 anchor: str = "center", max_width: float | None = None, align: str = "auto", line_height: float = 1.15,
                 tracking: float = 0.0, color="#FFFFFF", entrance=None, exit=None, italic: bool = False, width: int = 100,
                 colors: list | None = None, features: dict | None = None, tabular: bool = False, shadow: dict | None = None,
                 outline: float = 0.0, axes: dict | None = None, wave: dict | None = None, text_role: str | None = None):
        if not str(text).strip():
            raise CapabilityError("typemotion: text is empty")
        text, family, weight, size = ruled(ctx, text_role, str(text), family, int(weight), float(size), bool(italic), int(width))
        self.role = text_role
        self.ctx, self.text = ctx, str(text)
        CAP.said(self.text)                                    # the words as drawn, after the text rules
        self.face = G.Face(ctx.lib, family, int(weight), bool(italic), int(width))
        self.px = float(size) * ctx.W / self.face.cap()
        self.color, self.shadow, self.outline = color, shadow, float(outline)
        self.max_w = float(max_width) * ctx.W if max_width else None
        self.opts = {"align": align, "line_height": float(line_height), "tracking": float(tracking), "tabular": bool(tabular),
                     "features": features, "colors": colors}
        self.at, self.anchor = ctx.xy(at), anchor
        self.axes = axes or {}
        self.wave = wave
        self._check_axes()
        self.lay = self._layout({})
        self.dx, self.dy = self._place(self.lay)
        self.lay.shift(self.dx, self.dy)
        self.ent = U.resolve(entrance, "in")
        self.ex = U.resolve(exit, "out")
        self._cache: dict = {}

    def _check_axes(self) -> None:
        names = set(self.axes) | ({self.wave["axis"]} if self.wave else set())
        if not names:
            return
        have = self.face.axes()
        for a in names:
            if a not in ("wght", "wdth", "opsz"):
                raise CapabilityError(f"typemotion: variable axis {a!r}: wght, wdth or opsz")
            if a not in have:
                raise CapabilityError(f"typemotion: {self.face.family} has no {a} axis (its axes: {', '.join(have) or 'none, a static font'})")

    def _layout(self, axes: dict) -> G.Layout:
        return G.layout(self.text, self.face, self.px, self.max_w, self.opts["align"], self.opts["line_height"], self.opts["tracking"],
                        self.opts["tabular"], self.opts["features"], axes, self.opts["colors"])

    def _place(self, lay: G.Layout) -> tuple[float, float]:
        x0, y0, x1, y1 = lay.bounds()
        ax, ay = self.at
        # the block is centred on at.x; `align` sets the lines inside it (auto: right for Hebrew), and an explicit
        # left or right makes at.x the block's left or right edge
        al = self.opts["align"] if self.opts["align"] in ("left", "right") else "center"
        dx = {"left": ax, "center": ax - lay.w / 2, "right": ax - lay.w}[al]
        dy = {"center": ay - (y0 + y1) / 2, "top": ay - y0, "bottom": ay - y1, "baseline": ay - lay.lines[0]["base"]}.get(self.anchor)
        if dy is None:
            raise CapabilityError("typemotion: anchor is center, top, bottom or baseline")
        return dx, dy

    def bounds(self) -> tuple[float, float, float, float]:
        return self.lay.bounds()

    def timings(self, n_ent: int, n_ex: int) -> tuple[U.Timing, U.Timing]:
        key = (n_ent, n_ex)
        if key not in self._cache:
            self._cache[key] = (U.Timing(self.ent, n_ent, self.ctx.reg, self.ctx.fps, "in"), U.Timing(self.ex, n_ex, self.ctx.reg, self.ctx.fps, "out"))
        return self._cache[key]

    def exit_total(self) -> float:
        n = len(self.lay.units(self.ex["unit"]))
        return self.timings(len(self.lay.units(self.ent["unit"])), n)[1].total

    def entrance_total(self) -> float:
        n = len(self.lay.units(self.ent["unit"]))
        return self.timings(n, len(self.lay.units(self.ex["unit"])))[0].total

    # ---------------------------------------------------------------- variable axes
    def layout_at(self, t: float) -> G.Layout:
        if not self.axes and not self.wave:
            return self.lay
        vals = {}
        for a, v in self.axes.items():
            vals[a] = float(S.value(v, t)) if isinstance(v, list) else float(v)
        key = tuple(sorted((a, int(round(v))) for a, v in vals.items()))
        lay = self._cache.get(("ax", key))
        if lay is None:
            lay = self._layout(dict(key))
            lay.shift(*self._place(lay))
            self._cache[("ax", key)] = lay
            if len(self._cache) > 400:
                self._cache = {k: v for k, v in self._cache.items() if k[0] != "ax"}
        if not self.wave:
            return lay
        return self._waved(lay, t)

    def _waved(self, lay: G.Layout, t: float) -> G.Layout:
        w = self.wave
        units = lay.units(w.get("unit", "glyph"))
        lo, hi = float(w["lo"]), float(w["hi"])
        tt = t - float(w.get("start", 0.0))
        vals = U.wave(len(units), max(0.0, tt), float(w.get("period", 1.6)), lo, hi, float(w.get("spread", 0.6)))
        if tt < 0:
            vals = [lo] * len(units)
        ax = w["axis"]
        out = []
        for gs, v in zip(units, vals, strict=True):
            for g in gs:
                out.append(G.restyle(g, wght=v if ax == "wght" else None, wdth=v if ax == "wdth" else None))
        # re-pen each line with the new advances, keeping the line's centre
        by_line: dict[int, list] = {}
        for g0, g1 in zip([g for gs in units for g in gs], out, strict=True):
            by_line.setdefault(g0.line, []).append((g0, g1))
        res = []
        for _li, pairs in by_line.items():
            pairs.sort(key=lambda p: p[0].x)
            shift, deltas = 0.0, []
            for g0, g1 in pairs:
                deltas.append(shift)
                shift += g1.adv - g0.adv
            for (_g0, g1), d in zip(pairs, deltas, strict=True):
                g = G.Glyph(**{**g1.__dict__, "x": g1.x + d - shift / 2})
                g.box = (g1.box[0] + d - shift / 2, g1.box[1], g1.box[2] + d - shift / 2, g1.box[3])
                res.append(g)
        return G.Layout(res, lay.lines, lay.px, lay.w, lay.h, lay.rtl, lay.words)

    # ---------------------------------------------------------------- drawing
    def draw(self, canvas, t: float, t_in: float, t_out: float, opacity: float = 1.0, paint_of=None) -> None:
        """Draw the block at t (canvas already holds the element's matrix). paint_of(glyph, alpha, blur) may supply a
        paint (type as image); the default is the colour fill."""
        s = sk()
        lay = self.layout_at(t)
        u_in, u_ex = lay.units(self.ent["unit"]), lay.units(self.ex["unit"])
        ti, te = self.timings(len(u_in), len(u_ex))
        idx_in = {id(g): i for i, gs in enumerate(u_in) for g in gs}
        idx_ex = {id(g): i for i, gs in enumerate(u_ex) for g in gs}
        box_in = [G.group_box(gs) for gs in u_in]
        box_ex = [G.group_box(gs) for gs in u_ex]
        ex0 = t_out - te.total
        em = self.px
        spread_pos = self._spread_pos(lay)
        k = self.ctx.k
        layer = self.shadow is not None
        if layer:
            sh = self.shadow
            r, g_, b, a = rgba(sh.get("color", "#000000"), float(sh.get("alpha", 0.35)))
            sig = float(sh.get("blur", 16)) * k / 2
            f = s.ImageFilters.DropShadow(0, float(sh.get("y", 0.0)) * self.ctx.H, sig, sig, s.Color(r, g_, b, a))
            canvas.saveLayer(None, s.Paint(ImageFilter=f))
        for g in lay.glyphs:
            i_in, i_ex = idx_in[id(g)], idx_ex[id(g)]
            st = U.combine(ti.state(i_in, t, t_in), te.state(i_ex, t, ex0))
            a = st["opacity"] * opacity
            if a <= 0.003:
                continue
            m = s.Matrix()
            for (bx, sti) in ((box_ex[i_ex], te.state(i_ex, t, ex0)), (box_in[i_in], ti.state(i_in, t, t_in))):
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                m.preTranslate(sti["x"] * em + cx, sti["y"] * em + cy)
                if sti["rotate"]:
                    m.preRotate(sti["rotate"])
                if sti["scale"] != 1:
                    m.preScale(sti["scale"], sti["scale"])
                m.preTranslate(-cx, -cy)
            if st["spread"]:
                m.preTranslate(st["spread"] * em * spread_pos[id(g)], 0)
            blur = st["blur"] * k / 2
            col = g.color if g.color is not None else self.color
            p = paint_of(g, a, blur) if paint_of else paint(col, a * (rgba(col)[3] / 255.0), blur)
            masked = self.ent.get("mask") == "line" and ti.state(i_in, t, t_in) != U.IDENT or \
                self.ex.get("mask") == "line" and te.state(i_ex, t, ex0) != U.IDENT
            if masked:
                ln = lay.lines[g.line]
                canvas.save()
                canvas.clipRect(s.Rect.MakeLTRB(ln["x0"] - em, ln["base"] - ln["asc"] * 1.05, ln["x1"] + em, ln["base"] + ln["desc"] * 1.1), True)
            if self.outline > 0 and not g.emoji:
                G.draw_glyph(canvas, g, paint(col, a, blur, stroke=self.outline * k), m)
            elif paint_of and not g.emoji:
                # a shader (footage) or blend paint is mapped in frame space: draw the outline already placed
                canvas.drawPath(G.glyph_path(g, m), p)
            else:
                G.draw_glyph(canvas, g, p, m, alpha=a, blur=blur)
            if masked:
                canvas.restore()
        if layer:
            canvas.restore()

    def _spread_pos(self, lay: G.Layout) -> dict[int, float]:
        out = {}
        by_line: dict[int, list] = {}
        for g in lay.glyphs:
            by_line.setdefault(g.line, []).append(g)
        for gs in by_line.values():
            letters = sorted({g.letter for g in gs}, key=lambda L: min(g.x for g in gs if g.letter == L))
            c = (len(letters) - 1) / 2
            rank = {L: i - c for i, L in enumerate(letters)}
            for g in gs:
                out[id(g)] = rank[g.letter]
        return out


TEXT_KEYS = {"text", "family", "weight", "size", "at", "anchor", "max_width", "align", "line_height", "tracking", "color", "entrance", "exit",
             "italic", "width", "colors", "features", "tabular", "shadow", "outline", "axes", "wave", "box", "text_role"}


def text_block(ctx: Ctx, s: dict, defaults: dict | None = None) -> TextBlock:
    d = {**(defaults or {}), **{k: v for k, v in s.items() if k in TEXT_KEYS}}
    axes = d.pop("axes", None)
    if axes:
        res = {}
        for a, v in axes.items():
            if isinstance(v, list):
                lay = S.resolve({"fps": ctx.fps, "duration": ctx.duration, "register": "standard",
                                 "layers": [{"id": "ax", "kind": "none", "tracks": {"v": v}}]}, ctx.anchors)
                res[a] = lay["layers"][0]["tracks"]["v"]
            else:
                res[a] = float(v)
        d["axes"] = res
    w = d.get("wave")
    if w:
        if not isinstance(w, dict) or w.get("axis") not in ("wght", "wdth") or "lo" not in w or "hi" not in w:
            raise CapabilityError("typemotion: wave is {axis: wght|wdth, lo, hi, period, spread, unit, start}")
        d["wave"] = dict(w, start=ctx.at(w.get("start"), 0.0))
    d.pop("box", None)  # drawn by TextEl
    return TextBlock(ctx, **d)


class TextEl(Element):
    """kind text: a line or block with an entrance and exit on the per-letter system; premium entrances; variable axes
    (`axes`: {"wght": keyframes or a number}, `wave`: an axis value travelling across the letters)."""
    kind = "text"
    keys = TEXT_KEYS

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        self.tb = text_block(ctx, s, {"text_role": "variable_font_word" if (s.get("wave") or s.get("axes")) else "statement_line"})

    def paint(self, canvas, t, opacity):
        box = self.s.get("box")
        if box:
            # a backing pill for legibility over busy footage (round 2 review): it fades in with the line and out with it
            b = self.tb.bounds()
            pad = float(box.get("pad", 0.45)) * self.tb.px * self.tb.face.cap()
            k = min(1.0, max(0.0, (t - self.t_in) / 0.3), max(0.0, (self.t_out - t) / 0.3))
            r = sk().Rect.MakeLTRB(b[0] - pad * 1.6, b[1] - pad, b[2] + pad * 1.6, b[3] + pad)
            rad = float(box.get("radius", 1.0)) * r.height() / 2
            canvas.drawRoundRect(r, rad, rad, paint(box.get("color", "#111111"), opacity * k * float(box.get("alpha", 1.0))))
        self.tb.draw(canvas, t, self.t_in, self.t_out, opacity)

    def rest_bounds(self):
        return self.tb.bounds()

    def word_box(self, word=None):
        if word is None:
            return self.tb.bounds()
        ws = self.tb.lay.words
        if not 0 <= int(word) < len(ws):
            raise CapabilityError(f"typemotion: {self.id} has {len(ws)} words (word {word} asked)")
        return ws[int(word)]["box"]

    def models(self):
        return [f"font:{self.tb.face.family}"]


# ------------------------------------------------------------------------------------------------ scene
def kinds() -> dict[str, type]:
    from . import annotate, badge, data, matte, onpath, ui

    return {"text": TextEl, "path": onpath.PathEl, "badge": badge.BadgeEl, "matte": matte.MatteEl, "callout": annotate.CalloutEl, "draw": annotate.DrawEl,
            "counter": data.CounterEl, "bars": data.BarsEl, "ring": data.RingEl, "ui": ui.UiEl}


class Scene:
    def __init__(self, elements: list[dict], ctx: Ctx, register_name="standard"):
        if not elements:
            raise CapabilityError("typemotion: elements is a list with at least one element")
        table = kinds()
        self.ctx = ctx
        self.els: list[Element] = []
        for i, s in enumerate(elements):
            if not isinstance(s, dict) or s.get("kind") not in table:
                raise CapabilityError(f"typemotion: element {i} kind is one of {', '.join(table)}")
            s = dict(s)
            s.setdefault("id", f"{s['kind']}{i + 1}")
            if s["id"] in ctx.elements:
                raise CapabilityError(f"typemotion: element ids must be unique ({s['id']})")
            CAP.at(i)
            el = table[s["kind"]](s, ctx)
            el.index = i
            ctx.elements[el.id] = el
            self.els.append(el)
        self.els.sort(key=lambda e: float(e.s.get("z", 0)))
        layers = [{"id": e.id, "kind": "none", "tracks": e.s["tracks"], **{h: e.s[h] for h in ("anticipate", "overshoot") if h in e.s}}
                  for e in self.els if e.s.get("tracks")]
        self.hits: list[dict] = []
        if layers:
            res = S.resolve({"fps": ctx.fps, "duration": ctx.duration, "register": register_name, "layers": layers}, ctx.anchors)
            by = {L["id"]: L for L in res["layers"]}
            for e in self.els:
                e.layer = by.get(e.id)
            self.hits += res["hits"]
        for e in self.els:
            self.hits += e.hits()
        self.hits.sort(key=lambda h: h["t"])

    def draw(self, canvas, t: float) -> None:
        for e in self.els:
            CAP.at(getattr(e, "index", None))
            e.draw(canvas, t)


def unpremultiply(a: np.ndarray) -> np.ndarray:
    al = a[..., 3:4].astype(np.float32)
    rgb = np.where(al > 0, np.clip(a[..., :3].astype(np.float32) * 255.0 / np.maximum(al, 1), 0, 255), 0)
    return np.concatenate([rgb, al], axis=2).astype(np.uint8)


class Frames:
    """Renders the scene frame by frame with a centred shutter: sub-frames are averaged premultiplied (8 samples at
    180 degrees by default, the P8.1 pick); a frame whose first and last sub-frames match is drawn once."""

    def __init__(self, scene: Scene, shutter: float = 180.0, samples: int = 8, background=None):
        s = sk()
        self.scene = scene
        self.surf = s.Surface(scene.ctx.W, scene.ctx.H)
        self.offs = MB.offsets(scene.ctx.fps, shutter, samples) if shutter > 0 and samples > 1 else [0.0]
        self.bg = background
        self.blurred = 0

    def _snap(self, t: float) -> np.ndarray:
        s = sk()
        c = self.surf.getCanvas()
        c.clear(s.ColorTRANSPARENT)
        if self.bg is not None:
            r, g, b, a = rgba(self.bg)
            c.drawColor(s.Color(r, g, b, a))
        self.scene.draw(c, t)
        return self.surf.makeImageSnapshot().toarray(colorType=s.kRGBA_8888_ColorType, alphaType=s.kPremul_AlphaType)

    def frame(self, i: int) -> np.ndarray:
        """Frame i as straight RGBA uint8."""
        t = i / self.scene.ctx.fps
        self.scene.ctx.frame_t = t
        if len(self.offs) == 1:
            return unpremultiply(self._snap(t))
        a = self._snap(t + self.offs[0])
        b = self._snap(t + self.offs[-1])
        if np.array_equal(a[::4, ::4], b[::4, ::4]) and np.array_equal(a, b):
            return unpremultiply(a)
        self.blurred += 1
        acc = a.astype(np.uint32) + b
        for o in self.offs[1:-1]:
            acc += self._snap(t + o)
        acc = (acc + len(self.offs) // 2) // len(self.offs)
        return unpremultiply(acc.astype(np.uint8))
