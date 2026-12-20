"""Overhead recipe: the top-down food-video format applied to what is in the bottle. Locked overhead camera on a
bright counter, quick cuts on the beat, speed-ramped pours, numbered steps and ingredient labels that pop on, a
recipe-card header. Good for: ingredient transparency for sceptics, "what is actually in it".

Honesty rule built in: the ingredient shots illustrate the label's ingredient list; the film says so on screen
(type kind "label" with text such as "Illustration of the ingredient list") and the real product closes it.
"""
from __future__ import annotations

from PIL import ImageDraw

from ..media import looks
from ..media import typekit as T
from .base import Ctx, Style


class Recipe(Style):
    name = "recipe"
    title = "Overhead recipe"
    description = "Top-down food-video format for ingredients: speed-ramped pours, numbered steps, recipe-card header."
    grade = "highkey"
    default_cut = "cut"
    still_guidance = (", top-down overhead shot looking straight down at a white marble kitchen counter, bright soft daylight from a window, "
                     "clean modern food-video styling, crisp focus edge to edge, photorealistic, vertical 9:16 frame filled edge to edge, "
                     "no text, no labels on props, no watermark")
    move_guidance = " Overhead locked-off camera looking straight down; quick, satisfying, natural motion like a recipe video; the product and its label stay exactly as they are."
    music_prompt = "Upbeat bright kitchen-video instrumental: playful bossa nova guitar, light shaker, finger snaps, cheerful, 112 bpm, crisp downbeats, no vocals"
    exempt_kinds = ("title",)

    def setup(self, tl, ctx: Ctx) -> None:
        super().setup(tl, ctx)
        tl.post(looks.vignette(0.12))

    def type_title(self, im, item, t, ctx):
        """Recipe-card header: white card, small spaced kicker, big title, accent rule."""
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.2, 0.25)
        if alpha <= 0:
            return
        key = ("recipe_title", item["text"], item.get("kicker"))
        if key not in ctx.cache:
            f, lines, size = T.fit(item["text"], "display", item.get("size", 78), 760, 3)
            fk = T.font("body_bold", 40)
            kicker = str(item.get("kicker", "RECIPE")).upper()
            lh = int(size * 1.1)
            w = 860
            h = 60 + 56 + lh * len(lines) + 70
            card = T.rounded_box(w, h, (255, 255, 255, 248), 34)
            d = ImageDraw.Draw(card)
            kl = T.spaced(kicker, fk, ctx.col("accent"), 8)
            card.alpha_composite(kl, (int((w - kl.width) / 2), 22))
            y = 60 + 50
            for ln in lines:
                d.text(((w - T.tw(ln, f)) / 2, y), ln, font=f, fill=ctx.col("ink") + (255,))
                y += lh
            d.rounded_rectangle((w / 2 - 70, y + 18, w / 2 + 70, y + 28), radius=5, fill=ctx.col("accent") + (255,))
            ctx.cache[key] = card
        card = ctx.cache[key]
        p = T.back((t - a) / 0.4, 1.5)
        lay = T.scale_layer(card, max(0.05, min(p, 1.04)))
        T.paste(im, T.fade(lay, alpha), T.CX - lay.width / 2, item.get("y", 520) - lay.height / 2, shadow=True, blur=24, sa=80, dy=12)

    def type_label(self, im, item, t, ctx):
        """Ingredient label: a white box with an accent bar on the left; bold name, optional small line under it."""
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.12, 0.15)
        if alpha <= 0:
            return
        key = ("recipe_label", item["text"], item.get("sub"))
        if key not in ctx.cache:
            f = T.font("body_bold", item.get("size", 54), 800)
            fs = T.font("body", 40)
            lines = T.wrap(item["text"], f, 740)
            subl = T.wrap(item["sub"], fs, 740) if item.get("sub") else []
            lh, sh = int(f.size * 1.2), int(fs.size * 1.25)
            w = int(max([T.tw(x, f) for x in lines] + [T.tw(x, fs) for x in subl])) + 90
            h = lh * len(lines) + sh * len(subl) + 44
            box = T.rounded_box(w, h, (255, 255, 255, 250), 16)
            d = ImageDraw.Draw(box)
            d.rounded_rectangle((0, 0, 16, h - 1), radius=8, fill=ctx.col("accent") + (255,))
            y = 22
            for ln in lines:
                d.text((48, y), ln, font=f, fill=ctx.col("ink") + (255,))
                y += lh
            for ln in subl:
                d.text((48, y), ln, font=fs, fill=ctx.col("muted") + (255,))
                y += sh
            ctx.cache[key] = box
        box = ctx.cache[key]
        p = T.back((t - a) / 0.28, 1.8)
        lay = T.scale_layer(box, max(0.05, min(p, 1.05)))
        x = item.get("x", T.CX)
        T.paste(im, T.fade(lay, alpha), x - lay.width / 2, item.get("y", 1100) - lay.height / 2, shadow=True, blur=14, sa=70, dy=8)

    def type_hook(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.15, 0.2)
        T.headline(im, item["text"], a, t, item.get("y", 760), size=item.get("size", 80), role="display", col=ctx.col("ink"),
                   accent=item.get("accent"), accent_col=ctx.col("accent"), a=alpha, shadow=False, stagger=0.05)

    def template(self, brand, product_id):
        d = super().template(brand, product_id)
        p = brand.product(product_id)
        d["stills"] = {
            "bowl": {"prompt": "An empty clear glass mixing bowl in the centre of the counter"},
            "ing1": {"prompt": "A small dish of the first ingredient being poured into the glass bowl"},
            "ing2": {"prompt": "A pinch of the second ingredient dropping into the glass bowl"},
            "product": {"prompt": f"{p.get('describe', 'the product')} lying on the counter beside the glass bowl", "refs": ["product:hero"]},
        }
        d["clips"] = {k: {"start": f"still:{k}", "move": "The ingredient pours in quickly and settles.", "seconds": 5} for k in d["stills"]}
        d["shots"] = [{"src": "clip:bowl", "dur": 2.6}, {"src": "clip:ing1", "dur": 1.8, "speed": [1.8, 1.0]}, {"src": "clip:ing2", "dur": 1.8, "speed": [1.8, 1.0]},
                      {"src": "clip:product", "dur": 2.4, "cut": "push_left", "cut_d": 0.3}, {"src": "product:hero", "dur": 3.0, "cut": "cut", "cy": 0.62}]
        d["type"] = [{"kind": "title", "text": f"{p.get('category', 'Product').title()}, from scratch", "kicker": "Recipe", "at": 0.2, "until": 2.5, "written": True},
                     {"kind": "label", "text": "Ingredient one", "at": 2.7, "until": 4.3, "written": True},
                     {"kind": "label", "text": "Ingredient two", "at": 4.5, "until": 6.1, "written": True},
                     {"kind": "label", "text": "Illustration of the ingredient list", "at": 0.3, "until": 6.2, "y": 1180, "size": 40, "written": True},
                     {"kind": "endcard", "at": 8.8, "until": 11.4, "claim": "Write one approved claim.", "written": True}]
        return d
