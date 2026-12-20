"""A style is a film's visual language: the picture grade and finishing passes, the type renderers for each kind of
line, the prompt grammar added to every still and move, the default transition, and a starter template so any
brand can begin a film in that style.

Type items (from the film spec) carry: kind, text, at, until, y (centre), size, accent, who, source, written.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from ..media import looks
from ..media import typekit as T


@dataclass
class Ctx:
    """What a renderer needs besides the frame: palette, film data and a cache for built layers."""
    palette: dict
    film: dict = field(default_factory=dict)
    brand_name: str = ""
    product_name: str = ""
    cache: dict = field(default_factory=dict)

    def col(self, name: str, default=(255, 255, 255)):
        return tuple(self.palette.get(name, default))


class Style:
    name = "base"
    title = "Base"
    description = ""
    grade = "warm"
    step: float | None = None
    default_cut = "xfade"
    default_cut_d = 0.4
    still_guidance = ", photorealistic, natural colours, real texture, vertical 9:16 frame filled edge to edge, no text, no logo, no watermark"
    product_guidance = (" Use the real product from the reference image exactly as it is: same bottle shape, same pump, same label artwork, "
                      "unchanged and undistorted; do not invent or redraw any text.")
    move_guidance = " The product and its label stay exactly as they are."
    music_prompt = "Warm modern instrumental, gentle and confident, no vocals"
    exempt_kinds: tuple = ("title",)

    # ---------------- look
    def setup(self, tl, ctx: Ctx) -> None:
        """Add picture and finishing passes to the timeline."""
        g = looks.grade(self.grade)
        tl.fx(lambda im, t: g(im))

    # ---------------- prompts
    # Guidance for the agent that writes the prompts (the prompt rule, luigi.genprompt): Luigi never appends it. The agent
    # reads it (list_capabilities.prompt_guidance, `luigi styles --guidance`) and writes what applies into its own prompt.
    def guidance(self) -> dict:
        def tidy(t: str) -> str:
            t = t.strip().lstrip(",.").strip()
            return t[:1].upper() + t[1:] if t else t
        return {"style": self.name, "title": self.title, "stills": tidy(self.still_guidance), "with_product": tidy(self.product_guidance),
                "moves": tidy(self.move_guidance)}

    # ---------------- type
    def draw(self, im: Image.Image, item: dict, t: float, ctx: Ctx) -> None:
        a, b = float(item.get("at", 0)), float(item.get("until", 1e9))
        if t < a or t > b + 0.4:
            return
        fn = getattr(self, "type_" + str(item.get("kind")), None) or self.type_line
        fn(im, item, t, ctx)

    def type_hook(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.2, 0.25)
        T.headline(im, item["text"], a, t, item.get("y", 760), size=item.get("size", 92), role="display", col=ctx.col("light"),
                   accent=item.get("accent"), accent_col=ctx.col("accent"), a=alpha)

    def type_line(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.25, 0.25)
        T.headline(im, item.get("text", ""), a, t, item.get("y", 1080), size=item.get("size", 58), role="body_bold", col=ctx.col("light"), a=alpha, stagger=0.04)

    def type_title(self, im, item, t, ctx):
        self.type_hook(im, dict(item, size=item.get("size", 110)), t, ctx)

    def type_quote(self, im, item, t, ctx):
        T.quote_box(im, item["text"], item.get("who", ""), item["at"], t, item.get("y", 900), t1=item.get("until"), size=item.get("size", 62),
                    box=ctx.col("ink") + (214,), who_col=ctx.col("accent"))

    def type_card(self, im, item, t, ctx):
        key = ("card", item["text"], item.get("who"))
        if key not in ctx.cache:
            ctx.cache[key] = T.review_card(item["text"], item.get("who", ""), item.get("label", "Verified review"), accent=ctx.col("accent"), stars=item.get("stars", 5))
        c = ctx.cache[key]
        a, b = item["at"], item.get("until", 1e9)
        p = T.back((t - a) / 0.38, 1.4)
        e = T.window(t, a, b, 0.2, 0.25)
        cc = T.scale_layer(c, 0.92 + 0.08 * min(p, 1.05))
        T.paste(im, T.fade(cc, e), T.CX - cc.width / 2, item.get("y", 860) - cc.height / 2 + (1 - min(p, 1)) * 60, shadow=True, blur=22, sa=90, dy=12)

    def type_label(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.3, 0.3)
        f = T.font("body_bold", item.get("size", 42))
        lay = T.spaced(str(item["text"]).upper(), f, ctx.col("light"), 6)
        T.paste(im, T.fade(lay, alpha), T.CX - lay.width / 2, item.get("y", 1140) - lay.height / 2, shadow=True, blur=10, sa=140)

    def type_cta(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        T.pill(im, item["text"], a, t, T.CX, item.get("y", 1150), size=item.get("size", 44), fill=ctx.col("accent"), txt=ctx.col("light"), a=T.window(t, a, b, 0.2, 0.2))

    def type_caption(self, im, item, t, ctx):
        T.native_box(im, item["text"], item["at"], item.get("until", 1e9), t, item.get("y", 1120), size=item.get("size", 50))

    def type_sticker(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        if not (a <= t < b):
            return
        f = T.font("body_bold", item.get("size", 60), 800)
        tw = T.tw(item["text"], f)
        bw, bh = tw + 70, item.get("size", 60) * 1.55
        lay = T.rounded_box(bw, bh, ctx.col("light"), int(bh * 0.32))
        ImageDraw.Draw(lay).text((35, bh / 2 - item.get("size", 60) * 0.62), item["text"], font=f, fill=ctx.col("ink") + (255,))
        s = max(0.05, min(T.back((t - a) / 0.32, 1.8), 1.06))
        lay = T.scale_layer(lay, s)
        T.paste(im, T.fade(lay, T.ease((t - a) / 0.12)), item.get("x", T.CX) - lay.width / 2, item.get("y", 900) - lay.height / 2, shadow=True, blur=12, sa=70, dy=8)

    def type_step(self, im, item, t, ctx):
        """Numbered step: a filled circle with the number, then the line in a box."""
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.15, 0.2)
        if alpha <= 0:
            return
        n = str(item.get("n", ""))
        size = item.get("size", 52)
        f = T.font("body_bold", size, 800)
        fn = T.font("display", int(size * 1.05))
        lines = T.wrap(item["text"], f, 700)
        lh = int(size * 1.25)
        tw = int(max(T.tw(x, f) for x in lines))
        d_circle = int(size * 1.9)
        w = d_circle + 24 + tw + 48
        h = max(d_circle, lh * len(lines) + 34)
        lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        cy0 = (h - d_circle) // 2
        d.ellipse((0, cy0, d_circle, cy0 + d_circle), fill=ctx.col("accent") + (255,))
        d.text((d_circle / 2 - T.tw(n, fn) / 2, cy0 + d_circle / 2 - size * 0.66), n, font=fn, fill=ctx.col("light") + (255,))
        bx = d_circle + 24
        d.rounded_rectangle((bx, (h - (lh * len(lines) + 34)) // 2, w - 1, (h + lh * len(lines) + 34) // 2), radius=18, fill=(255, 255, 255, 245))
        y = (h - lh * len(lines)) // 2
        for ln in lines:
            d.text((bx + 24, y), ln, font=f, fill=ctx.col("ink") + (255,))
            y += lh
        p = min(T.back((t - a) / 0.3, 1.6), 1.04)
        lay = T.scale_layer(lay, max(0.05, p))
        T.paste(im, T.fade(lay, alpha), T.CX - lay.width / 2, item.get("y", 1080) - lay.height / 2, shadow=True, blur=16, sa=90, dy=8)

    def type_counter(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.2, 0.25)
        target = float(item.get("value", 0))
        v = target * T.ease((t - a) / max(0.2, float(item.get("count_s", 1.0))))
        txt = f"{int(round(v)):,}" + str(item.get("suffix", ""))
        f = T.font("display", item.get("size", 200))
        lay = T.layer(txt, f, ctx.col("light"))
        T.paste(im, T.fade(lay, alpha), T.CX - lay.width / 2, item.get("y", 700) - lay.height / 2, shadow=True, blur=16, sa=150)
        if item.get("text"):
            T.text_block(im, item["text"], "body_bold", 54, ctx.col("light"), item.get("y", 700) + item.get("size", 200) * 0.7, a=alpha)

    def type_endcard(self, im, item, t, ctx):
        """End-card lockup in the top band (the real product photo sits below it)."""
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.3, 0.3)
        col = ctx.col(item.get("color", "ink"))
        y = item.get("y", 420)
        name = item.get("name") or ctx.product_name
        T.headline(im, name, a, t, y, size=item.get("size", 76), role="display", col=col, a=alpha, max_lines=2, shadow=False)
        if item.get("claim"):
            T.headline(im, item["claim"], a + 0.4, t, y + 150, size=46, role="body", col=col, a=alpha, max_lines=2, shadow=False, stagger=0.03)
        if item.get("sub"):
            T.pill(im, item["sub"], a + 0.8, t, T.CX, y + 270, size=40, fill=ctx.col("deep"), txt=ctx.col("paper"), a=alpha)

    # ---------------- starter template
    def starter(self, brand, product_id: str) -> dict:
        """The template as `luigi film new` writes it: its stills and clips are examples of the shape, marked
        written_by "template", and the film does not validate until the agent has written each prompt itself."""
        d = self.template(brand, product_id)
        for k in ("stills", "clips"):
            for item in (d.get(k) or {}).values():
                item["written_by"] = "template"
        for k in ("sfx", "ambience"):
            for item in d.get(k) or []:
                item["written_by"] = "template"
        if (d.get("music") or {}).get("prompt"):
            d["music"]["written_by"] = "template"
        return d

    def template(self, brand, product_id: str) -> dict:
        p = brand.product(product_id)
        q_id, q = next(iter(brand.quotes().items()), (None, None))
        desc = p.get("describe", p.get("name", "the product"))
        hook = {"kind": "hook", "text": (q["text"].split(".")[0] + ".") if q else "Write your hook here.", "at": 0.3, "until": 3.2, "y": 760}
        if q:
            hook["source"] = f"quote:{q_id}"
        else:
            hook["written"] = True
        return {
            "schema": "luigi.film/1", "id": "new_film", "title": p.get("name", "New film"), "brand": brand.slug, "product": product_id,
            "style": self.name, "angle": "Describe the angle in one line.", "fps": 30, "seed": 7,
            "stills": {
                "problem": {"prompt": "A woman's hands in soft light showing the everyday problem this film answers"},
                "product": {"prompt": f"{desc} standing on a clean surface in soft daylight", "refs": ["product:hero"]},
            },
            "clips": {
                "problem": {"start": "still:problem", "move": "Slow gentle movement; camera nearly still.", "seconds": 5},
                "product": {"start": "still:product", "move": "Very slow push in toward the product.", "seconds": 5},
            },
            "shots": [
                {"src": "clip:problem", "dur": 3.4, "scale": [1.0, 1.05]},
                {"src": "clip:product", "dur": 3.0, "cut": self.default_cut},
                {"src": "product:hero", "dur": 3.0, "cut": self.default_cut, "scale": [1.0, 1.04], "cy": 0.62},
            ],
            "type": [hook, {"kind": "endcard", "at": 6.6, "until": 9.4, "claim": "Write one approved claim.", "written": True}],
            "music": {"prompt": self.music_prompt, "gain_db": -16},
            "sfx": [], "ambience": [], "voice": [], "written": [], "notes": [],
        }


def wobble_layer(lay: Image.Image, amount: float) -> Image.Image:
    """A tiny scale pulse used by playful renderers."""
    return T.scale_layer(lay, 1 + amount * math.sin(amount * 40))
