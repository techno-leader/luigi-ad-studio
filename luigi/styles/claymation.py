"""Claymation: a handmade plasticine world shot as stop-motion, with the real product as the one real object in it.

Look: everything on twos (12 steps a second), a warm miniature-set grade, a little boil and exposure flicker per
step. Type: words on cream paper chips that pop on one step at a time (straight, never tilted), attributions in a
hand-lettered face. Good for: a sensory problem made physical (dry as cracked clay, then smoothed).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..media import looks
from ..media import typekit as T
from .base import Ctx, Style

STEP = 1 / 12


def _chip(word: str, f, fill, ink, pad_x=22, pad_y=14, seed=0) -> Image.Image:
    """A word on a paper chip with a slightly irregular hand-cut edge."""
    tw = T.tw(word, f)
    w, h = int(tw + 2 * pad_x), int(f.size * 1.18 + 2 * pad_y)
    rng = np.random.default_rng(seed)
    pts = []
    for x in np.linspace(0, w, 7):
        pts.append((x + rng.uniform(-2, 2), rng.uniform(0, 3)))
    for y in np.linspace(0, h, 4):
        pts.append((w - rng.uniform(0, 3), y + rng.uniform(-2, 2)))
    for x in np.linspace(w, 0, 7):
        pts.append((x + rng.uniform(-2, 2), h - rng.uniform(0, 3)))
    for y in np.linspace(h, 0, 4):
        pts.append((rng.uniform(0, 3), y + rng.uniform(-2, 2)))
    lay = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.polygon([(x + 4, y + 4) for x, y in pts], fill=tuple(fill) + (255,))
    noise = (np.random.default_rng(seed + 1).normal(0, 1, (h + 8, w + 8)) * 7).astype(np.int16)
    arr = np.asarray(lay).astype(np.int16)
    arr[..., :3] = np.clip(arr[..., :3] + noise[..., None], 0, 255)
    lay = Image.fromarray(arr.astype(np.uint8))
    ImageDraw.Draw(lay).text((4 + pad_x, 4 + pad_y - f.size * 0.08), word, font=f, fill=tuple(ink) + (255,))
    return lay


class Claymation(Style):
    name = "claymation"
    title = "Claymation stop-motion"
    description = "Plasticine miniature world on twos; the real product is the one real object; cut-paper word chips."
    grade = "clay"
    step = STEP
    default_cut = "cut"
    still_guidance = (". Claymation stop-motion miniature set: everything is handmade from plasticine and modelling clay with visible "
                     "thumbprints and tool marks, matte clay surfaces, soft warm studio lighting, shallow depth of field, tactile and charming, "
                     "vertical 9:16 frame filled edge to edge, no text, no letters, no watermark")
    product_guidance = (" The product bottle is NOT made of clay: it is the real product from the reference photo placed in the clay set as a real "
                      "object, exactly as it is, same bottle, same pump, same label artwork, unchanged and undistorted.")
    move_guidance = " Stop-motion claymation animation with slightly stepped handmade movement; the camera is locked off; the real bottle and its label stay exactly as they are."
    music_prompt = "Playful handmade stop-motion score: pizzicato strings, marimba and soft woodblock, warm and curious, gentle bounce, 96 bpm, no vocals"

    def setup(self, tl, ctx: Ctx) -> None:
        super().setup(tl, ctx)
        tl.post(looks.boil(px=2.2, flicker=0.022, step=STEP))
        tl.post(looks.vignette(0.28))
        tl.post(looks.grain(3.5, fps=12))

    def _chips(self, text, size, ctx, accent=None, seed=0):
        key = ("chips", text, size, accent)
        if key in ctx.cache:
            return ctx.cache[key]
        f = T.font("round", size, 600)
        acc = {w.strip(".,!?:;").lower() for w in (accent or "").split()}
        chips = []
        for i, w in enumerate(text.split()):
            is_acc = w.strip(".,!?:;").lower() in acc
            chips.append(_chip(w, f, ctx.col("accent") if is_acc else ctx.col("paper"), ctx.col("light") if is_acc else ctx.col("ink"), seed=seed + i * 7))
        # wrap chips into rows inside 880 px
        rows, cur, cw = [], [], 0
        for c in chips:
            if cur and cw + c.width + 8 > 880:
                rows.append(cur)
                cur, cw = [], 0
            cur.append(c)
            cw += c.width + 8
        if cur:
            rows.append(cur)
        ctx.cache[key] = rows
        return rows

    def _draw_chips(self, im, rows, a, t, cy, alpha=1.0):
        rh = max(c.height for r in rows for c in r) + 10
        y = cy - rh * len(rows) / 2
        k = 0
        for r in rows:
            x = T.CX - (sum(c.width for c in r) + 8 * (len(r) - 1)) / 2
            for c in r:
                appear = a + k * STEP * 1.5
                if t >= appear:
                    n = int((t - appear) / STEP + 1e-6)
                    s = {0: 1.18, 1: 1.06}.get(n, 1.0)
                    lay = T.scale_layer(c, s)
                    T.paste(im, T.fade(lay, alpha), x + c.width / 2 - lay.width / 2, y + c.height / 2 - lay.height / 2, shadow=True, blur=6, sa=130, dy=7)
                x += c.width + 8
                k += 1
            y += rh

    def type_hook(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        if t > b:
            return  # stop-motion: off in one step
        rows = self._chips(item["text"], item.get("size", 70), ctx, item.get("accent"), seed=len(item["text"]))
        self._draw_chips(im, rows, a, t, item.get("y", 760))

    type_line = type_hook

    def type_quote(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        if t > b:
            return
        rows = self._chips(item["text"], item.get("size", 58), ctx, item.get("accent"), seed=len(item["text"]) + 3)
        cy = item.get("y", 860)
        self._draw_chips(im, rows, a, t, cy)
        n_words = sum(len(r) for r in rows)
        if item.get("who") and t >= a + n_words * STEP * 1.5 + STEP * 2:
            rh = max(c.height for r in rows for c in r) + 10
            f = T.font("hand", 60)
            lay = T.layer(item["who"], f, ctx.col("paper"))
            T.paste(im, lay, T.CX - lay.width / 2, cy + rh * len(rows) / 2 + 4, shadow=True, blur=8, sa=170, dy=4)

    def type_label(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        if not (a <= t <= b):
            return
        f = T.font("hand", item.get("size", 64))
        lay = T.layer(item["text"], f, ctx.col("paper"))
        T.paste(im, lay, T.CX - lay.width / 2, item.get("y", 1140) - lay.height / 2, shadow=True, blur=8, sa=170, dy=4)

    def template(self, brand, product_id):
        d = super().template(brand, product_id)
        p = brand.product(product_id)
        d["stills"] = {
            "world": {"prompt": "A tiny clay landscape that shows the problem as a physical texture, wide establishing view"},
            "closeup": {"prompt": "Close-up of the clay texture that stands for the problem, cracked and dry"},
            "product": {"prompt": f"{p.get('describe', 'the product')} standing in the middle of the clay landscape", "refs": ["product:hero"]},
            "after": {"prompt": "The same clay landscape transformed: smooth, soft, blooming with clay flowers"},
        }
        d["clips"] = {k: {"start": f"still:{k}", "move": "Small stop-motion movements in the scene.", "seconds": 5} for k in d["stills"]}
        d["shots"] = [{"src": "clip:world", "dur": 3.0}, {"src": "clip:closeup", "dur": 2.6}, {"src": "clip:product", "dur": 3.0, "cut": "paper", "cut_d": 0.5},
                      {"src": "clip:after", "dur": 3.0}, {"src": "product:hero", "dur": 3.0, "cut": "paper", "cut_d": 0.5, "scale": [1.0, 1.04], "cy": 0.62}]
        d["type"][1]["at"], d["type"][1]["until"] = 11.8, 14.6
        return d

