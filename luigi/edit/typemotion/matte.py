"""Type as image: text as a matte, a window onto footage.

    {"kind": "matte", "text": "GLOW", "family": "Bebas Neue", "size": 0.2, "mode": "window", "bg": "#F3EDE4",
     "fill_tracks": {"scale": [{"t": 0, "v": 1.12}, {"t": 3, "v": 1.0}]}, "entrance": "mask_rise"}

The fill is the cap's `fill` input (a clip or still; the plate when none is given), drawn to cover the frame and moved
by `fill_tracks` (scale, x, y: the footage drifts inside the letters).

Modes:
- window: the letters carry the footage; outside them is clear (or `bg`, a solid colour, so the frame reads as a
  poster with footage inside the type).
- knockout: a card (`bg`, the whole frame or `card` [x, y, w, h] with `radius`) with the letters cut out, so the
  layer under it (the plate in the composite) shows through.
- zoom: window on `bg`, then the letters scale up around `pivot` (a point inside a letter's stem, as a share of the
  frame; default the text's centre) until the footage fills the frame: a zoom-through cut into the shot. `zoom`
  {"start": anchor, "dur": 1.2, "to": 40} sets it; the background fades out over the last fifth.

Letters enter on the per-letter system like any text (mask_rise suits the window); an optional `stroke` (px at 1080)
outlines them so thin footage areas still read.
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from ..motion import eases as E
from ..motion import spec as S
from .scene import TEXT_KEYS, Element, paint, rgba, sk, text_block

MODES = ("window", "knockout", "zoom")


class MatteEl(Element):
    kind = "matte"
    safe_default = True
    keys = TEXT_KEYS | {"mode", "bg", "card", "radius", "fill_tracks", "zoom", "pivot", "stroke", "stroke_color", "source"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        self.mode = s.get("mode", "window")
        if self.mode not in MODES:
            raise CapabilityError(f"typemotion: matte mode is one of {', '.join(MODES)}")
        if self.mode == "zoom":
            self.safe = bool(s.get("safe", False))
        self.tb = text_block(ctx, s, {"family": "Bebas Neue", "weight": 400, "size": 0.16, "line_height": 0.92, "text_role": "type_as_image_word"})
        self.bg = s.get("bg")
        if self.mode in ("knockout",) and not self.bg:
            self.bg = "#F3EDE4"
        self.fill_layer = None
        if s.get("fill_tracks"):
            res = S.resolve({"fps": ctx.fps, "duration": ctx.duration, "register": "standard",
                             "layers": [{"id": "fill", "kind": "none", "tracks": s["fill_tracks"]}]}, ctx.anchors)
            self.fill_layer = res["layers"][0]
        z = s.get("zoom") or {}
        self.z_start = ctx.at(z.get("start"), self.t_out - float(z.get("dur", 1.2)) - 0.0)
        self.z_dur = float(z.get("dur", 1.2))
        self.z_to = float(z.get("to", 40.0))
        b = self.tb.bounds()
        self.piv = ctx.xy(s["pivot"]) if s.get("pivot") else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        self.source = s.get("source", "fill")

    def _shader(self, t: float):
        s = sk()
        img = self.ctx.fill if self.source == "fill" else self.ctx.images.get(self.source)
        if img is None:
            raise CapabilityError(f"typemotion: type as image needs a fill (the `fill` or `plate` input, or `source` {self.source!r})")
        W, H = self.ctx.W, self.ctx.H
        sc = max(W / img.width(), H / img.height())
        st = S.state(self.fill_layer, t) if self.fill_layer else S.IDENTITY
        m = s.Matrix.Translate(W / 2 + float(st["x"]) * W, H / 2 + float(st["y"]) * H)
        m.preScale(sc * float(st["scale"]), sc * float(st["scale"]))
        m.preTranslate(-img.width() / 2, -img.height() / 2)
        return img.makeShader(s.TileMode.kClamp, s.TileMode.kClamp, s.SamplingOptions(s.FilterMode.kLinear), m)

    def zoom_p(self, t: float) -> float:
        if self.mode != "zoom":
            return 0.0
        u = (t - self.z_start) / max(1e-3, self.z_dur)
        return E.curve(E.canonical("in_expo"), min(1.0, max(0.0, u)), self.z_dur)

    def paint(self, canvas, t, opacity):
        s = sk()
        W, H = self.ctx.W, self.ctx.H
        zp = self.zoom_p(t)
        bg_a = 1.0 - min(1.0, max(0.0, (zp - 0.8) / 0.2)) if self.mode == "zoom" else 1.0
        if self.mode == "knockout":
            canvas.saveLayer(None, None)
            r, g, b, a = rgba(self.bg, opacity)
            card = self.s.get("card")
            p = s.Paint(AntiAlias=True, Color=s.Color(r, g, b, a))
            if card:
                x, y, w, h = card
                rad = float(self.s.get("radius", 0.04)) * W
                canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(x * W, y * H, w * W, h * H), rad, rad), p)
            else:
                canvas.drawRect(s.Rect.MakeWH(W, H), p)

            def cut(g, a, blur):
                q = paint("#000000", a, blur)
                q.setBlendMode(s.BlendMode.kDstOut)
                return q
            self.tb.draw(canvas, t, self.t_in, self.t_out, 1.0, cut)
            canvas.restore()
            return
        if self.bg and bg_a > 0.003:
            canvas.drawRect(s.Rect.MakeWH(W, H), paint(self.bg, opacity * bg_a))
        if zp >= 0.999:
            canvas.drawRect(s.Rect.MakeWH(W, H), s.Paint(Shader=self._shader(t), AntiAlias=True, Alphaf=opacity))
            return
        sh = self._shader(t)
        canvas.save()
        if zp > 0:
            zs = math.exp(math.log(self.z_to) * zp)
            canvas.translate(*self.piv)
            canvas.scale(zs, zs)
            canvas.translate(-self.piv[0], -self.piv[1])
            # the footage stays put while the letters grow: counter-scale the shader
            inv = s.Matrix.Translate(self.piv[0], self.piv[1])
            inv.preScale(1 / zs, 1 / zs)
            inv.preTranslate(-self.piv[0], -self.piv[1])
            sh = sh.makeWithLocalMatrix(inv)
        stroke = float(self.s.get("stroke", 0.0)) * self.ctx.k

        def fill(g, a, blur):
            return paint("#FFFFFF", a, blur, shader=sh)
        self.tb.draw(canvas, t, self.t_in, self.t_out, opacity, fill)
        if stroke > 0:
            col = self.s.get("stroke_color", "#FFFFFF")
            self.tb.outline, self.tb.color = stroke / self.ctx.k, col
            self.tb.draw(canvas, t, self.t_in, self.t_out, opacity)
            self.tb.outline = 0.0
        canvas.restore()

    def rest_bounds(self):
        return self.tb.bounds()

    def hits(self):
        out = super().hits()
        if self.mode == "zoom":
            out.append({"t": round(self.z_start + self.z_dur, 6), "kind": "zoom_through", "layer": self.id, "track": None})
        return out

    def models(self):
        return [f"font:{self.tb.face.family}"]

