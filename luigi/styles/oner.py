"""Oner: one continuous camera move with no visible cut. Keyframe stills are generated as a consistent set, then
each clip is animated from one keyframe to the next (start and end frame), so every join lands on the exact
frame the next clip starts from. Where the provider has no end-frame model, clips chain from the previous clip's
last frame instead (`start: "lastframe:<clip>"`).

Look: warm film with halation and fine grain. Type: serif lines that drift up and settle as the camera moves,
attributions in spaced small caps. Good for: a sensory moment that unfolds in time (scent, ritual, a compliment).
"""
from __future__ import annotations

from PIL import Image

from ..media import looks
from ..media import typekit as T
from .base import Ctx, Style


class Oner(Style):
    name = "oner"
    title = "Seamless one-take"
    description = "Keyframes chained start-to-end into one unbroken camera move; serif type that drifts with the camera."
    grade = "film"
    default_cut = "morph"
    default_cut_d = 0.24
    still_guidance = (", cinematic 35mm film still, natural warm window light, intimate and calm, shallow depth of field, photorealistic skin "
                     "texture, vertical 9:16 frame filled edge to edge, no text, no logo, no watermark")
    move_guidance = (" One continuous smooth steadicam move with no cuts, the motion flows naturally and arrives exactly on the final frame; "
                   "any product and its label stay exactly as they are.")
    music_prompt = "Intimate cinematic instrumental: warm felt piano, soft strings swelling slowly, tender, unhurried, 70 bpm, no vocals"

    def setup(self, tl, ctx: Ctx) -> None:
        super().setup(tl, ctx)
        tl.post(looks.halation(0.22, threshold=205))
        tl.post(looks.vignette(0.32))
        tl.post(looks.grain(5.0))

    @staticmethod
    def _shade(im, y0, y1, strength):
        """Soft dark band behind light type when the picture under it is bright (a window, a lamp): the type stays
        readable without a hard box. Does nothing over darker pictures."""
        import numpy as np
        y0, y1 = max(0, int(y0)), min(im.height, int(y1))
        if y1 <= y0 or strength <= 0:
            return
        a = np.asarray(im.crop((0, y0, im.width, y1))).astype(np.float32)
        lum = float(a[:, 72:im.width - 72].mean())
        k = strength * min(1.0, max(0.0, (lum - 110) / 90))   # 0 at mid-grey, full over bright areas
        if k <= 0:
            return
        h = y1 - y0
        ys = np.arange(h, dtype=np.float32)
        prof = np.minimum(1.0, np.minimum(ys, ys[::-1]) / max(1.0, h * 0.3))   # feathered top and bottom
        band = a * (1 - k * prof)[:, None, None]
        im.paste(Image.fromarray(band.clip(0, 255).astype(np.uint8)), (0, y0))

    def _drift(self, im, text, role, size, col, a, b, t, cy, track0=10, maxw=860, sa=150, shade=0.0):
        alpha = T.window(t, a, b, 0.9, 0.6)
        if alpha <= 0:
            return 0
        p = T.ease((t - a) / 1.4)
        f, lines, size = T.fit(text, role, size, maxw, 4)
        lh = size * 1.18
        y = cy - lh * len(lines) / 2 + (1 - p) * 28 - max(0.0, t - a) * 3.0
        if shade:
            self._shade(im, y - 70, y + lh * len(lines) + 50, shade * alpha)
        for i, ln in enumerate(lines):
            pi = T.ease((t - a - 0.18 * i) / 1.2)
            if pi <= 0:
                continue
            lay = T.spaced(ln, f, col, track0 * (1 - pi)) if track0 else T.layer(ln, f, col)
            T.paste(im, T.fade(lay, alpha * pi), T.CX - lay.width / 2, y - 30, shadow=True, blur=16, sa=sa, dy=4)
            y += lh
        return len(lines) * lh

    SHADE = 0.42   # strength of the soft band behind light type over bright pictures

    def type_hook(self, im, item, t, ctx):
        self._drift(im, item["text"], "serif_italic" if not item.get("roman") else "serif", item.get("size", 78), ctx.col("light"),
                    item["at"], item.get("until", 1e9), t, item.get("y", 760), shade=item.get("shade", self.SHADE))

    type_quote_text = type_hook

    def type_line(self, im, item, t, ctx):
        self._drift(im, item["text"], "serif", item.get("size", 60), ctx.col("light"), item["at"], item.get("until", 1e9), t, item.get("y", 1060), track0=6,
                    shade=item.get("shade", self.SHADE))

    def type_quote(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        cy = item.get("y", 820)
        h = self._drift(im, item["text"], "serif_italic", item.get("size", 70), ctx.col("light"), a, b, t, cy, shade=item.get("shade", self.SHADE))
        if item.get("who") and h:
            alpha = T.window(t, a + 0.9, b, 0.8, 0.6)
            if alpha > 0:
                f = T.font("body_bold", 40)
                lay = T.spaced(item["who"].upper(), f, ctx.col("paper"), 5)
                T.paste(im, T.fade(lay, alpha), T.CX - lay.width / 2, cy + h / 2 + 10 - max(0.0, t - a) * 3.0, shadow=True, blur=10, sa=160)

    def type_label(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.6, 0.5)
        if alpha <= 0:
            return
        f = T.font("body_bold", item.get("size", 40))
        text = str(item["text"]).upper()
        track = 7
        lay = T.spaced(text, f, ctx.col("paper"), track)
        while lay.width > 900 and track > 1:   # keep spaced caps inside the safe width: loosen the tracking first
            track -= 1
            lay = T.spaced(text, f, ctx.col("paper"), track)
        layers = [lay]
        if lay.width > 900:   # still too wide at the 40 px minimum: two balanced lines
            words = text.split()
            cut = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
            layers = [T.spaced(" ".join(words[:cut]), f, ctx.col("paper"), track), T.spaced(" ".join(words[cut:]), f, ctx.col("paper"), track)]
        y = item.get("y", 1150) - sum(x.height for x in layers) / 2
        for x in layers:
            T.paste(im, T.fade(x, alpha), T.CX - x.width / 2, y, shadow=True, blur=10, sa=160)
            y += x.height * 0.8

    def type_endcard(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        col = ctx.col(item.get("color", "ink"))
        y = item.get("y", 430)
        self._drift(im, item.get("name") or ctx.product_name, "serif_bold" if "display" not in str(item.get("role", "")) else "display", item.get("size", 72), col, a, b, t, y, track0=4, sa=0)
        if item.get("claim"):
            self._drift(im, item["claim"], "body", 44, col, a + 0.5, b, t, y + 150, track0=0, sa=0)
        if item.get("sub"):
            T.pill(im, item["sub"], a + 1.0, t, T.CX, y + 262, size=40, fill=ctx.col("deep"), txt=ctx.col("paper"), a=T.window(t, a + 1.0, b, 0.4, 0.3))

    def template(self, brand, product_id):
        d = super().template(brand, product_id)
        p = brand.product(product_id)
        d["stills"] = {
            "k0": {"prompt": "Opening frame of a continuous shot: a calm room in morning light, the camera low and wide"},
            "k1": {"prompt": "The same room, the camera has moved closer: a woman's hands in the light"},
            "k2": {"prompt": f"The same scene, closer still: her hands with {p.get('describe', 'the product')}", "refs": ["product:hero", "still:k1"]},
            "k3": {"prompt": "The same scene, the camera rises past her to the window and the sky", "refs": ["still:k2"]},
        }
        d["clips"] = {
            "m1": {"start": "still:k0", "end": "still:k1", "move": "The camera glides forward toward the woman.", "seconds": 5},
            "m2": {"start": "still:k1", "end": "still:k2", "move": "The camera eases in to her hands.", "seconds": 5},
            "m3": {"start": "still:k2", "end": "still:k3", "move": "The camera rises toward the window light.", "seconds": 5},
        }
        d["shots"] = [{"src": "clip:m1", "dur": 4.8}, {"src": "clip:m2", "dur": 4.8, "cut": "morph", "cut_d": 0.24},
                      {"src": "clip:m3", "dur": 4.8, "cut": "morph", "cut_d": 0.24}, {"src": "product:hero", "dur": 3.2, "cut": "dip_cream", "cut_d": 0.8, "scale": [1.0, 1.05], "cy": 0.62}]
        d["type"][1]["at"], d["type"][1]["until"] = 15.0, 17.6
        return d
