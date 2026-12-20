"""UI mockups drawn in-engine from the screens shoppers know (round 2, after Ravindra's round 1: "build from real
references so they feel familiar"; no screenshots, no device or app trademarks):

- review: the review widget on a brand's own product pages (read 26 Nov 2026): a warm beige
  panel, an italic serif "Review Highlights" heading, white cards with the reviewer's name in italic, orange stars
  (#F4A636), a bold quoted title and the review in the sans. Seen inside a mobile browser with the store's address.
- checkout: the standard Shopify mobile checkout: the store name, the order summary with thumbnails and their
  quantity badges, the discount field with Apply (the code types in, the applied code becomes a tag), Subtotal,
  Discount, Shipping and a Total with its currency, the Pay now button; a tap shows the spinner, then the thank-you.
- notification: an iOS-style lock screen after Apple's HIG (Dynamic Island, date over a large clock, notifications on
  light platters in the lower half: icon, bold sender, optional subject, the message, "now"; flashlight, camera and
  the home indicator). Wallpaper: by default a photo with the depth effect (round 4 pick: image i1, and i2 the same
  picture with only the person kept, drawn over the clock), else the bloom_blue gradient; `data.wall` selects a
  gradient (bloom_blue, bloom_sunset, bloom_green, or colours), `data.wallpaper` / `wallpaper_depth` other image keys.
  Message and mail notifications (`icon`: chat, mail, letter, or an image key); or floating cards over the footage.

    {"kind": "ui", "screen": "checkout", "device": "phone", "at": [0.5, 0.52], "width": 0.6,
     "data": {"store": "Your Store", "product": "Product name", "variant": "100 ml",
              "price": 45, "gift": "Mini size", "code": "BFCM25", "off": 0.25, "currency": "$", "image": "i1"},
     "tap": 3.0}

device: phone (a generic rounded phone, `at` its centre) or none (floating cards, `at` their top centre). `accent`
colours buttons and badges, `star` the stars; every colour has a key (`data.bg`, `data.card`, `data.ink`). A Hebrew
screen mirrors its layout right to left. Entrances: rise, pop, slide, cut; exits: fade, drop, cut.
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from ..motion import eases as E
from ..motion import vector as V
from ..text import bidi
from ..text.render import star_points
from .annotate import tapered
from .data import fmt
from .scene import Element, TextBlock, paint, sk

SCREENS = ("review", "checkout", "notification")
THEMES = {"review": {"bg": "#F5EFE6", "card": "#FFFFFF", "ink": "#1E1E1E", "muted": "#7A746C", "line": "#E7DFD3"},
          "checkout": {"bg": "#FFFFFF", "card": "#F5F5F5", "ink": "#1F1F1F", "muted": "#707070", "line": "#DEDEDE"},
          "notification": {"bg": "#2B211A", "card": "#F7F4F0", "ink": "#151515", "muted": "#6E6A66", "line": "#D9D4CE"}}
STAR = "#F4A636"
FAR = 1e9
# lock-screen wallpapers in the manner of the phone's own gradient wallpapers (round 3 review: "iphone default
# gradients"), drawn here: base (top to bottom), fields (x, y, radius, colour, alpha), petals (cx, cy, rx, ry, turn,
# colour, alpha), all as shares of the screen
WALLS = {
    "bloom_blue": {"base": ["#0B1240", "#1B2F8F", "#3B1D6E"],
                   "fields": [(0.2, 0.15, 0.9, "#2F7BFF", 0.75), (0.9, 0.55, 0.85, "#B44CFF", 0.6), (0.3, 0.95, 0.8, "#00C2FF", 0.55)],
                   "petals": [(0.2, 0.55, 0.85, 0.15, -34, "#7FB2FF", 0.5), (0.75, 0.72, 0.8, 0.14, 28, "#D58CFF", 0.46), (0.5, 0.92, 0.9, 0.12, -8, "#5FE1FF", 0.4)]},
    "bloom_sunset": {"base": ["#2A0B2E", "#7A1F4B", "#F06A3B"],
                     "fields": [(0.85, 0.2, 0.85, "#FF8A3D", 0.65), (0.1, 0.5, 0.9, "#E2337A", 0.6), (0.6, 1.0, 0.8, "#FFC15E", 0.6)],
                     "petals": [(0.22, 0.56, 0.85, 0.15, -32, "#FFB08A", 0.5), (0.78, 0.74, 0.8, 0.14, 30, "#FF7AA8", 0.46), (0.5, 0.93, 0.9, 0.12, -6, "#FFD27A", 0.42)]},
    "bloom_green": {"base": ["#03241F", "#0B5A4A", "#1F8F6E"],
                    "fields": [(0.15, 0.25, 0.9, "#2FE0A0", 0.55), (0.9, 0.6, 0.85, "#1FB8D6", 0.55), (0.4, 1.0, 0.8, "#C8F56A", 0.45)],
                    "petals": [(0.2, 0.56, 0.85, 0.15, -32, "#8AF0C8", 0.48), (0.78, 0.74, 0.8, 0.14, 28, "#7FDDF2", 0.44), (0.5, 0.93, 0.9, 0.12, -6, "#D6FF8A", 0.4)]},
}


def ease(name: str, u: float, d: float = 0.5) -> float:
    return E.curve(E.canonical(name), min(1.0, max(0.0, u)), d)


class UiEl(Element):
    kind = "ui"
    safe_default = False  # a phone is a picture; the text that matters on it is the screen's own
    keys = {"screen", "device", "at", "width", "theme", "data", "entrance", "exit", "tap", "scroll", "accent", "family", "star"}

    def __init__(self, s, ctx):
        super().__init__(s, ctx)
        self.screen = s.get("screen", "review")
        if self.screen not in SCREENS:
            raise CapabilityError(f"typemotion: ui screen is one of {', '.join(SCREENS)}")
        self.device = s.get("device", "phone")
        if self.device not in ("phone", "none"):
            raise CapabilityError("typemotion: ui device is phone or none")
        self.d = s.get("data") or {}
        self.T = {**THEMES[self.screen], **{k: self.d[k] for k in ("bg", "card", "ink", "muted", "line") if k in self.d}}
        self.accent = s.get("accent", "#1F1F1F" if self.screen == "checkout" else "#2F6F5E")
        self.star = s.get("star", STAR)
        self.fam = s.get("family", "Open Sans")
        self.ent, self.ex = s.get("entrance", "rise"), s.get("exit", "fade")
        if self.ent not in ("rise", "pop", "slide", "cut") or self.ex not in ("fade", "drop", "cut"):
            raise CapabilityError("typemotion: ui entrance is rise, pop, slide or cut; exit fade, drop or cut")
        W = ctx.W
        cx, cy = ctx.xy(s.get("at", [0.5, 0.52]))
        self.pw = float(s.get("width", 0.6)) * W
        self.ph = self.pw * 2.05 if self.device == "phone" else self.pw * 1.5
        self.box = (cx - self.pw / 2, cy - self.ph / 2 if self.device == "phone" else cy, self.pw, self.ph)
        bez = self.pw * 0.035 if self.device == "phone" else 0.0
        self.scr = (self.box[0] + bez, self.box[1] + bez, self.pw - 2 * bez, self.ph - 2 * bez)
        self.rtl = bidi.has_rtl(" ".join(_strings(self.d)))
        self.u = self.scr[2] / 100.0
        self.items: list[dict] = []
        self.tap = float(s["tap"]) if s.get("tap") is not None else None
        self._tb: dict = {}
        getattr(self, f"_build_{self.screen}")()

    # -------------------------------------------------------------- helpers
    def X(self, fx: float, w: float = 0.0) -> float:
        x = self.scr[0] + fx * self.u
        return self.scr[0] + self.scr[2] - (x - self.scr[0]) - w if self.rtl else x

    def Y(self, fy: float) -> float:
        return self.scr[1] + fy * self.u

    def text(self, s: str, fx: float, fy: float, size_u: float, weight: int = 400, color=None, max_u: float | None = None,
             anchor="top", center=False, family=None, end=False, italic=False, tabular=False, tracking=0.0) -> TextBlock:
        """Screen text at (fx, fy) units; `end` makes fx the line's end (the right edge, or the left on a Hebrew screen)."""
        W = self.ctx.W
        family = family or self.fam
        if bidi.has_rtl(s):
            from ..text.fonts import Spec

            if self.ctx.lib.missing(s, Spec(family, weight, italic)):
                family, italic = "Assistant", False  # the Hebrew face when the screen's family has no Hebrew
        if center:
            x, align = self.scr[0] + fx * self.u, "center"
        elif end:
            x, align = self.X(fx), ("left" if self.rtl else "right")
        else:
            x, align = self.X(fx), ("right" if self.rtl else "left")
        return TextBlock(self.ctx, s, family, weight, size_u * self.u / W, (x / W, self.Y(fy) / self.ctx.H), anchor,
                         (max_u * self.u / W) if max_u else None, align, 1.3, color=color or self.T["ink"], entrance="cut", exit="cut",
                         italic=italic, tabular=tabular, tracking=tracking)

    def live_text(self, key, s: str, *a, **kw) -> TextBlock:
        """A text whose string changes (typing, counting): cached per string."""
        k = (key, s)
        if k not in self._tb:
            self._tb[k] = self.text(s, *a, **kw)
        return self._tb[k]

    def rect(self, fx, fy, fw, fh):
        return sk().Rect.MakeXYWH(self.X(fx, fw * self.u), self.Y(fy), fw * self.u, fh * self.u)

    def rrect(self, canvas, fx, fy, fw, fh, r_u, col, alpha=1.0, stroke=0.0):
        s = sk()
        rr = s.RRect.MakeRectXY(self.rect(fx, fy, fw, fh), r_u * self.u, r_u * self.u)
        canvas.drawRRect(rr, paint(col, alpha, stroke=stroke * self.u))

    def money(self, v: float) -> str:
        cur, loc = self.d.get("currency", "$"), self.d.get("locale", "en")
        return fmt(v, 2, loc, cur if loc == "en" else "", "" if loc == "en" else f" {cur}")

    def _stars(self, canvas, fx, fy, r_u, n=5, filled=5, alpha=1.0):
        s = sk()
        for i in range(n):
            px = self.X(fx + i * r_u * 2.25, r_u * 2)
            pts = star_points(px + r_u * self.u, self.Y(fy) + r_u * self.u, r_u * self.u, 0.45)
            p = s.Path()
            p.moveTo(*pts[0])
            for q in pts[1:]:
                p.lineTo(*q)
            p.close()
            canvas.drawPath(p, paint(self.star if i < filled else self.T["line"], alpha))

    def _check(self, canvas, cx, cy, r, p, col="#FFFFFF", width=None):
        pts = [(cx - r * 0.42, cy + r * 0.02), (cx - r * 0.1, cy + r * 0.34), (cx + r * 0.46, cy - r * 0.32)]
        tapered(canvas, _dense(pts), p, col, width or r * 0.16, 1.0, False)

    # -------------------------------------------------------------- review widget (a brand's product page)
    def _build_review(self):
        d = self.d
        self.url = self.text(d.get("url", "yourstore.com"), 50, 7.6, 2.4, 600, self.T["muted"], center=True, anchor="center")
        self.head = [self.text(d.get("title", "Review Highlights"), 7, 15, 6.4, 600, family="Newsreader", italic=True),
                     self.text(d.get("subtitle", "Our Happy Customers!"), 7, 25, 2.9, 400, self.T["muted"])]
        self.rating = float(d.get("rating", 4.8))
        self.rate_tb = self.text(fmt(self.rating, 1, d.get("locale", "en")), 7, 32, 5.6, 600, family="Newsreader")
        self.count_tb = self.text(f"{fmt(float(d.get('count', 12400)), 0, d.get('locale', 'en'))} {d.get('count_label', 'reviews')}", 43, 34.3,
                                  2.7, 400, self.T["muted"])
        y = 45.0
        for r in d.get("reviews") or []:
            it = {"y": y, "stars": int(r.get("stars", 5))}
            it["name"] = self.text(r.get("name", "Customer"), 7, y + 4, 3.2, 500, family="Newsreader", italic=True)
            it["where"] = self.text(r.get("where", "US"), 93, y + 4.4, 2.5, 600, self.T["muted"], end=True)
            it["title"] = self.text(f"“{r.get('title', 'Great product')}”", 7, y + 14.5, 3.3, 700, max_u=84)
            tb = it["title"].bounds()
            body_y = (tb[3] - self.scr[1]) / self.u + 2.2
            it["body"] = self.text(r.get("text", ""), 7, body_y, 2.9, 400, "#3A3A3A", 84)
            bb = it["body"].bounds()
            ver_y = (bb[3] - self.scr[1]) / self.u + 2.4
            it["ver"] = self.text(r.get("verified_label", "Verified Buyer"), 11.5, ver_y, 2.4, 600, self.accent) if r.get("verified", True) else None
            it["ver_y"] = ver_y
            it["h"] = ver_y + 5.5 - y
            self.items.append(it)
            y += it["h"] + 3.2
        self.content_h = y

    def _paint_review(self, canvas, t):
        s = sk()
        tt = t - self.t_in
        T = self.T
        # the mobile browser's address bar (no browser trademark: a pill, a lock and the store's address)
        self.rrect(canvas, 4, 4.2, 92, 6.8, 3.4, "#ECE6DC")
        lb = self.url.bounds()
        lx, ly = lb[0] - 3.2 * self.u, (lb[1] + lb[3]) / 2
        canvas.drawRoundRect(s.Rect.MakeXYWH(lx, ly - 0.5 * self.u, 1.9 * self.u, 1.5 * self.u), 0.3 * self.u, 0.3 * self.u, paint(T["muted"]))
        canvas.drawArc(s.Rect.MakeXYWH(lx + 0.3 * self.u, ly - 1.6 * self.u, 1.3 * self.u, 2.2 * self.u), 180, 180, False,
                       paint(T["muted"], stroke=0.35 * self.u))
        self.url.draw(canvas, t, -FAR, FAR)
        each = float(self.d.get("each", 0.5))
        scroll = 0.0
        if self.s.get("scroll") and self.items:
            st = 0.9 + each * len(self.items) + 0.5
            room = max(0.0, self.content_h - (self.scr[3] / self.u) + 6)
            scroll = room * ease("in_out", (tt - st) / 1.8, 1.8) * self.u
        canvas.save()
        canvas.clipRect(s.Rect.MakeLTRB(self.scr[0], self.Y(12), self.scr[0] + self.scr[2], self.scr[1] + self.scr[3]))
        canvas.translate(0, -scroll)
        for tb in self.head:
            tb.draw(canvas, t, -FAR, FAR)
        self.rate_tb.draw(canvas, t, -FAR, FAR)
        self._stars(canvas, 19, 33.6, 1.9, 5, int(round(self.rating)))
        self.count_tb.draw(canvas, t, -FAR, FAR)
        for i, it in enumerate(self.items):
            u = (tt - 0.75 - i * each) / 0.6
            if u <= 0:
                continue
            p = ease("out_quint", u, 0.6)
            al = min(1.0, u * 1.8)
            canvas.save()
            canvas.translate(0, (1 - p) * 8 * self.u)
            r = self.rect(4, it["y"], 92, it["h"])
            rr = s.RRect.MakeRectXY(r, 1.6 * self.u, 1.6 * self.u)
            canvas.drawRRect(rr, paint("#000000", al * 0.06, blur=1.4 * self.u))
            canvas.drawRRect(rr, paint(T["card"], al))
            for k in ("name", "where", "title", "body"):
                it[k].draw(canvas, t, -FAR, FAR, al)
            self._stars(canvas, 7, it["y"] + 9.3, 1.45, 5, it["stars"], al)
            if it["ver"]:
                vy = self.Y(it["ver_y"] + 1.5)
                vx = self.X(8.6, 0)
                canvas.drawCircle(vx, vy, 1.4 * self.u, paint(self.accent, al))
                self._check(canvas, vx, vy, 1.4 * self.u, 1.0, "#FFFFFF", 0.32 * self.u)
                it["ver"].draw(canvas, t, -FAR, FAR, al)
            canvas.restore()
        canvas.restore()

    # -------------------------------------------------------------- checkout (Shopify mobile checkout)
    def _build_checkout(self):
        d = self.d
        self.price, self.off = float(d.get("price", 45)), float(d.get("off", 0.25))
        self.code = str(d.get("code", "BFCM25"))
        self.store = self.text(d.get("store", "Your Store"), 50, 8.2, 4.4, 600, family="Newsreader", center=True, anchor="center")
        self.sum_h = self.text(d.get("summary_label", "Order summary"), 6, 18, 3.6, 700)
        name = self.text(d.get("product", "Product name"), 26, 27.0, 3.0, 600, max_u=46)
        nb = name.bounds()
        self.prod = [name, self.text(d.get("variant", "100 ml"), 26, (nb[3] - self.scr[1]) / self.u + 1.2, 2.6, 400, self.T["muted"]),
                     self.text(self.money(self.price), 94, 27.0, 3.0, 600, end=True)]
        green = "#2E7D4F"
        self.gift = [self.text(f"{d.get('gift_label', 'Free gift')}: {d.get('gift', 'Mini size')}", 26, 47.4, 3.0, 600, max_u=46),
                     self.text(d.get("free_label", "FREE"), 94, 47.4, 3.0, 700, green, end=True)]
        self.ph_tb = self.text(d.get("code_placeholder", "Discount code or gift card"), 9, 63.4, 2.8, 400, self.T["muted"])
        self.apply_tb = self.text(d.get("apply", "Apply"), 84.5, 63.4, 2.9, 600, "#FFFFFF", center=True)
        self.apply_off = self.text(d.get("apply", "Apply"), 84.5, 63.4, 2.9, 600, "#9A9A9A", center=True)
        self.tag = self.text(self.code, 11, 76.3, 2.6, 700, self.T["ink"])
        self.rows = {"sub": (self.text(d.get("subtotal_label", "Subtotal"), 6, 86, 3.0), self.text(self.money(self.price), 94, 86, 3.0, end=True)),
                     "disc": (self.text(f"{d.get('discount_label', 'Discount')} · {self.code}", 6, 93, 3.0),
                              self.text("−" + self.money(self.price * self.off), 94, 93, 3.0, 600, green, end=True)),
                     "ship": (self.text(d.get("shipping_label", "Shipping"), 6, 100, 3.0), self.text(d.get("shipping", "FREE"), 94, 100, 3.0, 600, end=True))}
        self.total_l = self.text(d.get("total_label", "Total"), 6, 110, 4.2, 700)
        self.cur_tb = self.text(d.get("currency_code", "USD"), 0, 0, 2.6, 400, self.T["muted"])
        self.pay = self.text(d.get("button", "Pay now"), 50, 132.5, 3.8, 700, "#FFFFFF", center=True, anchor="center")
        self.done = [self.text(d.get("confirm", "Confirmation #A4821"), 50, 86, 2.8, 400, self.T["muted"], center=True),
                     self.text(d.get("thanks", "Thank you, Maya!"), 50, 92, 5.2, 700, center=True),
                     self.text(d.get("done", "Your order is confirmed"), 50, 101, 3.0, 400, self.T["muted"], center=True)]
        self.content_h = 190

    def _thumb(self, canvas, fy, img_key=None, emoji=None, qty=1):
        s = sk()
        r = self.rect(6, fy, 15, 15)
        rr = s.RRect.MakeRectXY(r, 1.6 * self.u, 1.6 * self.u)
        canvas.drawRRect(rr, paint("#F7F7F7"))
        img = self.ctx.images.get(img_key or "")
        if img is not None:
            canvas.save()
            canvas.clipRRect(rr, True)
            sc = min(r.width() / img.width(), r.height() / img.height()) * 1.15
            dw, dh = img.width() * sc, img.height() * sc
            canvas.drawImageRect(img, s.Rect.MakeXYWH(r.centerX() - dw / 2, r.centerY() - dh / 2, dw, dh), s.SamplingOptions(s.FilterMode.kLinear))
            canvas.restore()
        elif emoji:
            tb = self.live_text("emoji", emoji, 13.5, fy + 7.5, 5.0, 400, center=True, anchor="center")
            tb.draw(canvas, 0, -FAR, FAR)
        canvas.drawRRect(rr, paint(self.T["line"], 1.0, stroke=0.25 * self.u))
        bx, by = (r.right() if not self.rtl else r.left()), r.top()
        canvas.drawCircle(bx, by, 2.4 * self.u, paint("#6B6B6B"))
        q = self.live_text("qty", str(qty), 0, 0, 2.3, 700, "#FFFFFF", center=True, anchor="center")
        b = q.bounds()
        canvas.save()
        canvas.translate(bx - (b[0] + b[2]) / 2, by - (b[1] + b[3]) / 2)
        q.draw(canvas, 0, -FAR, FAR)
        canvas.restore()

    def _paint_checkout(self, canvas, t):
        s = sk()
        tt = t - self.t_in
        T = self.T
        self.store.draw(canvas, t, -FAR, FAR)
        canvas.drawRect(self.rect(0, 13.5, 100, 0.22), paint(T["line"]))
        self.sum_h.draw(canvas, t, -FAR, FAR)
        self._thumb(canvas, 24, self.d.get("image"), None, 1)
        for tb in self.prod:
            tb.draw(canvas, t, -FAR, FAR)
        g_t, type_t = 0.9, 1.5
        ug = (tt - g_t) / 0.45
        if ug > 0:
            p = E.curve(E.canonical({"spring": {"duration": 0.45, "bounce": 0.25}}), min(1.0, ug), 0.45)
            al = min(1.0, ug * 2.5)
            canvas.save()
            canvas.translate(0, (1 - p) * -4 * self.u)
            canvas.saveLayerAlpha(None, int(255 * al))
            self._thumb(canvas, 43, None, "\U0001F381", 1)
            for tb in self.gift:
                tb.draw(canvas, t, -FAR, FAR)
            canvas.restore()
            canvas.restore()
        # the discount field: the code types in, Apply darkens and is pressed, the code becomes a tag
        self.rrect(canvas, 6, 61, 66, 9, 1.3, "#FFFFFF")
        self.rrect(canvas, 6, 61, 66, 9, 1.3, T["line"], stroke=0.3)
        n_typed = int(max(0.0, (tt - type_t) / 0.07))
        typed = self.code[:min(len(self.code), n_typed)]
        applied_t = type_t + 0.07 * len(self.code) + 0.35
        ua = tt - applied_t
        if typed and ua < 0.15:
            tb = self.live_text("code", typed, 9, 63.4, 3.0, 600)
            tb.draw(canvas, t, -FAR, FAR)
            b = tb.bounds()
            if int(tt * 2.2) % 2 == 0:
                canvas.drawRect(s.Rect.MakeXYWH(b[2] + 0.4 * self.u, self.Y(63.0), 0.3 * self.u, 4.0 * self.u), paint(T["ink"]))
        elif not typed:
            self.ph_tb.draw(canvas, t, -FAR, FAR)
        on = len(typed) == len(self.code)
        press = 0.96 if 0 < ua + 0.12 < 0.2 else 1.0
        r = self.rect(74, 61, 21, 9)
        canvas.save()
        canvas.translate(r.centerX(), r.centerY())
        canvas.scale(press, press)
        canvas.translate(-r.centerX(), -r.centerY())
        canvas.drawRRect(s.RRect.MakeRectXY(r, 1.3 * self.u, 1.3 * self.u), paint(self.accent if on else "#EDEDED"))
        (self.apply_tb if on else self.apply_off).draw(canvas, t, -FAR, FAR)
        canvas.restore()
        if ua > 0:
            pa = ease("out_quint", ua / 0.35, 0.35)
            b = self.tag.bounds()
            if self.rtl:
                tag_r = s.Rect.MakeLTRB(b[0] - 5.5 * self.u, self.Y(74.3), self.X(6.5, 0), self.Y(80.6))
            else:
                tag_r = s.Rect.MakeLTRB(self.X(6.5, 0), self.Y(74.3), b[2] + 1.8 * self.u, self.Y(80.6))
            canvas.save()
            canvas.translate(0, (1 - pa) * 2 * self.u)
            canvas.drawRRect(s.RRect.MakeRectXY(tag_r, 1.2 * self.u, 1.2 * self.u), paint("#EDEDED", pa))
            ix, iy = self.X(8.4, 0), self.Y(77.45)
            tagp = s.Path()
            tagp.moveTo(ix - 1.1 * self.u, iy - 0.9 * self.u)
            tagp.lineTo(ix + 0.4 * self.u, iy - 0.9 * self.u)
            tagp.lineTo(ix + 1.2 * self.u, iy)
            tagp.lineTo(ix + 0.4 * self.u, iy + 0.9 * self.u)
            tagp.lineTo(ix - 1.1 * self.u, iy + 0.9 * self.u)
            tagp.close()
            canvas.drawPath(tagp, paint(T["muted"], pa))
            self.tag.draw(canvas, t, -FAR, FAR, pa)
            canvas.restore()
        # summary rows; the discount row arrives when the code applies and the total counts down
        for key in ("sub", "disc", "ship"):
            if key == "disc" and ua <= 0:
                continue
            al = min(1.0, ua / 0.3) if key == "disc" else 1.0
            for tb in self.rows[key]:
                tb.draw(canvas, t, -FAR, FAR, al)
        canvas.drawRect(self.rect(6, 107, 88, 0.22), paint(T["line"]))
        self.total_l.draw(canvas, t, -FAR, FAR)
        un = (ua - 0.15) / 0.8
        v = self.price - self.price * self.off * ease("out_expo", un, 0.8)
        tot = self.live_text("total", self.money(round(v, 2)), 94, 109.6, 4.8, 800, end=True, tabular=True)
        tot.draw(canvas, t, -FAR, FAR)
        tb = tot.bounds()
        cb = self.cur_tb.bounds()
        canvas.save()
        if self.rtl:
            canvas.translate(tb[2] + 1.6 * self.u - cb[0], tb[3] - cb[3])
        else:
            canvas.translate(tb[0] - 1.6 * self.u - cb[2], tb[3] - cb[3])
        self.cur_tb.draw(canvas, t, -FAR, FAR)
        canvas.restore()
        # pay: press, spinner, thank-you
        br = self.rect(6, 125, 88, 15)
        press = 1.0
        spin = None
        if self.tap is not None:
            ut = tt - self.tap
            if -0.2 < ut < 0.2:
                press = 1 - 0.035 * math.cos(ut / 0.2 * math.pi / 2)
            if 0.1 < ut < 1.0:
                spin = ut
        canvas.save()
        canvas.translate(br.centerX(), br.centerY())
        canvas.scale(press, press)
        canvas.translate(-br.centerX(), -br.centerY())
        canvas.drawRRect(s.RRect.MakeRectXY(br, 1.5 * self.u, 1.5 * self.u), paint(self.accent))
        if spin is None:
            self.pay.draw(canvas, t, -FAR, FAR)
        else:
            rr = 2.4 * self.u
            oval = s.Rect.MakeXYWH(br.centerX() - rr, br.centerY() - rr, 2 * rr, 2 * rr)
            canvas.drawArc(oval, spin * 540.0, 260, False, paint("#FFFFFF", stroke=0.5 * self.u, cap="round"))
        canvas.restore()
        if self.tap is not None:
            ut = tt - self.tap
            if -0.3 < ut < 0.5:
                fa = min(1.0, (ut + 0.3) / 0.15) * (1 - max(0.0, ut - 0.2) / 0.3)
                canvas.drawCircle(br.centerX() + 8 * self.u, br.centerY() + 1.5 * self.u, 4.2 * self.u, paint("#FFFFFF", 0.45 * fa))
            ud = (ut - 1.0) / 0.45
            if ud > 0:
                a = min(1.0, ud * 2)
                sx, sy, sw, sh = self.scr
                canvas.drawRect(s.Rect.MakeXYWH(sx, sy - 4 * self.u, sw, sh + 8 * self.u), paint(T["bg"], a))
                self.store.draw(canvas, t, -FAR, FAR, a)
                ccx, ccy = sx + sw / 2, self.Y(70)
                canvas.drawCircle(ccx, ccy, 9 * self.u, paint("#2E7D4F", a, stroke=0.9 * self.u))
                self._check(canvas, ccx, ccy, 9 * self.u, ease("out_cubic", (ud - 0.2) / 0.5), "#2E7D4F", 0.9 * self.u)
                for i, tbd in enumerate(self.done):
                    tbd.draw(canvas, t, -FAR, FAR, min(1.0, max(0.0, (ud - 0.35 - 0.1 * i) * 2.5)))

    # -------------------------------------------------------------- notifications (lock screen)
    # Round 2 review: a store sends no lock screen notifications, messages and mail do; follow Apple's HIG (iOS lock
    # screen: Dynamic Island, date over a large clock, notifications rising in the lower half on light material
    # platters, the app icon at the left, a bold sender, the message, "now" at the right; flashlight and camera at the
    # foot, the home indicator); a wallpaper of its own, not a frame of the ad. Icons are look-alikes drawn in-engine
    # (`icon`: chat, mail or a letter); a brand-approved app icon can be passed as an image key instead.
    def _build_notification(self):
        # Ravindra's round 4 pick (27 Nov 2026): the lock screen's default is a photo wallpaper with the depth effect,
        # the photo in image slot i1 and the same picture with only the person kept in i2 (drawn over the clock); with
        # no photo the default is the bloom_blue gradient; `wall` (a bloom preset or colours) selects a gradient
        d = self.d = dict(self.d)
        if "wall" not in d and "wallpaper" not in d:
            if self.ctx.images.get("i1") is not None:
                d["wallpaper"] = "i1"
                if self.ctx.images.get("i2") is not None:
                    d.setdefault("wallpaper_depth", "i2")
            else:
                d["wall"] = "bloom_blue"
        if self.ctx.images.get(d.get("wallpaper", "")) is not None and self.ctx.images.get(d.get("wallpaper_depth", "")) is not None:
            d.setdefault("wallpaper_scale", 0.895)  # her hair tucks under the clock's digits; the time still reads
            d.setdefault("list_top", 150.0)  # notifications start under the chin, the face stays clear
        f = "Inter"
        self.n_fam = f
        items = d.get("items") or [{"icon": "chat", "title": "Your Store", "body": "Your order is on its way, with a free gift"}]
        for it in items:
            # sizes a step over the system's (15 pt on a 393 pt screen) so the text holds in a feed ad (round 2: legibility)
            self.items.append({"title": self.text(it.get("title", ""), 21, 0, 3.4, 650, "#111111", max_u=58, family=f),
                               "sub": self.text(it["subtitle"], 21, 0, 3.3, 500, "#111111", max_u=70, family=f) if it.get("subtitle") else None,
                               "body": self.text(it.get("body", ""), 21, 0, 3.3, 400, "#222222", 70, family=f),
                               "when": self.text(it.get("when", "now"), 93, 0, 2.8, 400, "#4D4D4D", end=True, family=f),
                               "icon": it.get("icon", "chat"), "letter": (it.get("title", "S") or "S")[0].upper()})
        self.date_tb = self.text(d.get("date", "Friday 28 November"), 50, 17.5, 3.5, 600, "#FFFFFF", center=True, family=f)
        self.clock_tb = self.text(d.get("clock", "10:08"), 50, 24, 19.0, 700, "#FFFFFF", center=True, family=f, tracking=-0.02)
        self.content_h = 100

    def _cover(self, img):
        s = sk()
        sx, sy, sw, sh = self.scr
        sc = max(sw / img.width(), sh / img.height()) * float(self.d.get("wallpaper_scale", 1.0))
        dw, dh = img.width() * sc, img.height() * sc
        fx, fy = (self.d.get("wallpaper_focus") or [0.5, 0.5])
        if float(self.d.get("wallpaper_scale", 1.0)) < 1.0:
            fy = 1.0  # a photo set smaller sits on the screen's foot, the space above filled with its own top colour
        return s.Rect.MakeXYWH(sx + (sw - dw) * float(fx), sy + (sh - dh) * float(fy), dw, dh)

    def _top_colour(self, img) -> str:
        if not hasattr(self, "_topc"):
            a = img.toarray()
            row = a[: max(1, a.shape[0] // 40)].reshape(-1, a.shape[2])[:, :3].mean(axis=0)
            self._topc = "#" + "".join(f"{int(v):02X}" for v in row)
        return self._topc

    def _depth(self, canvas):
        """The photo's subject over the clock (the lock screen's depth effect): `wallpaper_depth` is the same picture
        cut out (RGBA), drawn after the clock."""
        s = sk()
        img = self.ctx.images.get(self.d.get("wallpaper_depth", ""))
        if img is None or self.ctx.images.get(self.d.get("wallpaper", "")) is None:
            return
        sx, sy, sw, sh = self.scr
        canvas.save()
        canvas.clipRect(s.Rect.MakeXYWH(sx, sy, sw, sh))
        canvas.drawImageRect(img, self._cover(self.ctx.images[self.d["wallpaper"]]), s.SamplingOptions(s.FilterMode.kLinear))
        canvas.restore()

    def _wallpaper(self, canvas):
        s = sk()
        sx, sy, sw, sh = self.scr
        img = self.ctx.images.get(self.d.get("wallpaper", ""))
        if img is not None:
            canvas.save()
            canvas.clipRect(s.Rect.MakeXYWH(sx, sy, sw, sh))
            if float(self.d.get("wallpaper_scale", 1.0)) < 1.0:
                canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint(self._top_colour(img), 1.0))
            r = self._cover(img)
            canvas.drawImageRect(img, r, s.SamplingOptions(s.FilterMode.kLinear))
            if float(self.d.get("wallpaper_scale", 1.0)) < 1.0:
                # the photo's top edge melts into the fill
                tc = _rgb(self._top_colour(img))
                g = s.GradientShader.MakeLinear([s.Point(0, r.top()), s.Point(0, r.top() + 0.08 * r.height())], [s.Color(*tc, 255), s.Color(*tc, 0)])
                canvas.drawRect(s.Rect.MakeLTRB(sx, r.top(), sx + sw, r.top() + 0.08 * r.height()), paint("#FFFFFF", 1.0, shader=g))
            canvas.restore()
            # a light scrim at the top (date and clock) and the foot (notifications), the photo stays bright between
            g = s.GradientShader.MakeLinear([s.Point(sx, sy), s.Point(sx, sy + sh)],
                                            [s.Color(0, 0, 0, 60), s.Color(0, 0, 0, 0), s.Color(0, 0, 0, 0), s.Color(0, 0, 0, 90)], [0.0, 0.25, 0.6, 1.0])
            canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint("#FFFFFF", 1.0, shader=g))
            return
        wall = self.d.get("wall")
        if isinstance(wall, str):
            if wall not in WALLS:
                raise CapabilityError(f"typemotion: ui wall is a list of colours or one of {', '.join(WALLS)}")
            self._bloom(canvas, WALLS[wall])
            return
        # a soft mesh gradient, the look of the system wallpapers (colours in data.wall)
        c = wall or ["#2E2347", "#9C4F63", "#F0A36B"]
        cols = [s.Color(*_rgb(x)) for x in c]
        sh_ = s.GradientShader.MakeLinear([s.Point(sx, sy), s.Point(sx + sw * 0.3, sy + sh)], cols)
        canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint("#FFFFFF", 1.0, shader=sh_))
        for (fx, fy, fr, col, al) in ((0.85, 0.25, 0.7, c[-1], 0.45), (0.1, 0.75, 0.8, c[0], 0.5)):
            g = s.GradientShader.MakeRadial(s.Point(sx + fx * sw, sy + fy * sh), fr * sw, [s.Color(*_rgb(col), int(255 * al)), s.Color(*_rgb(col), 0)])
            canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint("#FFFFFF", 1.0, shader=g))

    def _bloom(self, canvas, w):
        """A look-alike of the phone's own gradient wallpapers, drawn here (no system artwork): a deep base, large soft
        colour fields, and two overlapping translucent petals that catch the light along their edges."""
        s = sk()
        sx, sy, sw, sh = self.scr
        base = s.GradientShader.MakeLinear([s.Point(sx, sy), s.Point(sx, sy + sh)], [s.Color(*_rgb(c)) for c in w["base"]])
        canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint("#FFFFFF", 1.0, shader=base))
        for fx, fy, fr, col, al in w["fields"]:
            g = s.GradientShader.MakeRadial(s.Point(sx + fx * sw, sy + fy * sh), fr * sw, [s.Color(*_rgb(col), int(255 * al)), s.Color(*_rgb(col), 0)])
            canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint("#FFFFFF", 1.0, shader=g))
        canvas.save()
        canvas.clipRect(s.Rect.MakeXYWH(sx, sy, sw, sh))
        for (cx, cy, rx, ry, rot, col, al) in w["petals"]:
            canvas.save()
            canvas.translate(sx + cx * sw, sy + cy * sh)
            canvas.rotate(rot)
            r = s.Rect.MakeLTRB(-rx * sw, -ry * sh, rx * sw, ry * sh)
            g = s.GradientShader.MakeLinear([s.Point(0, -ry * sh), s.Point(0, ry * sh)], [s.Color(*_rgb(col), int(255 * al)), s.Color(*_rgb(col), int(255 * al * 0.25))])
            canvas.drawOval(r, paint("#FFFFFF", 1.0, shader=g))
            canvas.drawOval(r, paint("#FFFFFF", 0.35, stroke=0.006 * sw, blur=0.004 * sw))
            canvas.restore()
        canvas.restore()

    def _app_icon(self, canvas, r, it, al):
        s = sk()
        u = r.width() / 100.0
        kind = it["icon"]
        img = self.ctx.images.get(kind) if kind not in ("chat", "mail", "letter") else None
        rr = s.RRect.MakeRectXY(r, 22 * u, 22 * u)
        if img is not None:
            canvas.save()
            canvas.clipRRect(rr, doAntiAlias=True)
            canvas.drawImageRect(img, r, s.SamplingOptions(s.FilterMode.kLinear))
            canvas.restore()
            return
        x, y = r.left(), r.top()
        if kind == "chat":
            canvas.drawRRect(rr, paint("#25D366", al))
            bub = s.Path()
            bub.addCircle(x + 50 * u, y + 48 * u, 27 * u)
            tail = s.Path()
            tail.moveTo(x + 28 * u, y + 60 * u)
            tail.lineTo(x + 22 * u, y + 79 * u)
            tail.lineTo(x + 41 * u, y + 72 * u)
            tail.close()
            canvas.drawPath(bub, paint("#FFFFFF", al, stroke=6.5 * u))
            canvas.drawPath(tail, paint("#FFFFFF", al))
            hs = s.Path()  # the handset
            hs.moveTo(x + 40 * u, y + 37 * u)
            hs.cubicTo(x + 38 * u, y + 50 * u, x + 50 * u, y + 61 * u, x + 62 * u, y + 59 * u)
            canvas.drawPath(hs, paint("#FFFFFF", al, stroke=8 * u, cap="round"))
        elif kind == "mail":
            canvas.drawRRect(rr, paint("#FFFFFF", al))
            lft, t_, rgt, b = x + 18 * u, y + 30 * u, x + 82 * u, y + 72 * u
            canvas.drawPath(_poly([(lft, b), (lft, t_ + 4 * u)]), paint("#4285F4", al, stroke=10 * u, cap="butt"))
            canvas.drawPath(_poly([(rgt, b), (rgt, t_ + 4 * u)]), paint("#34A853", al, stroke=10 * u, cap="butt"))
            canvas.drawPath(_poly([(lft, t_ + 3 * u), (x + 50 * u, y + 55 * u), (rgt, t_ + 3 * u)]), paint("#EA4335", al, stroke=10 * u, cap="round"))
            canvas.drawCircle(rgt, t_ + 3 * u, 5 * u, paint("#FBBC04", al))
            canvas.drawCircle(lft, t_ + 3 * u, 5 * u, paint("#C5221F", al))
        else:
            canvas.drawRRect(rr, paint(self.accent, al))
            letter = self.live_text("icon", it["letter"], 0, 0, 3.6, 800, "#FFFFFF", center=True, anchor="center")
            lb = letter.bounds()
            canvas.save()
            canvas.translate(r.centerX() - (lb[0] + lb[2]) / 2, r.centerY() - (lb[1] + lb[3]) / 2)
            letter.draw(canvas, 0, -FAR, FAR, al)
            canvas.restore()

    def _lock_chrome(self, canvas):
        """The lock screen's own furniture: flashlight and camera buttons, the home indicator."""
        s = sk()
        H = self.scr[3] / self.u
        for fx in (14, 86):
            cx, cy = self.scr[0] + fx * self.u, self.Y(H - 17)
            canvas.drawCircle(cx, cy, 6.6 * self.u, paint("#000000", 0.32))
            if fx < 50:  # flashlight
                canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(cx - 1.3 * self.u, cy - 1.0 * self.u, 2.6 * self.u, 4.4 * self.u), 0.6 * self.u, 0.6 * self.u),
                                 paint("#FFFFFF", 0.95))
                canvas.drawPath(_poly([(cx - 2.2 * self.u, cy - 3.6 * self.u), (cx + 2.2 * self.u, cy - 3.6 * self.u), (cx + 1.3 * self.u, cy - 1.0 * self.u),
                                       (cx - 1.3 * self.u, cy - 1.0 * self.u)], True), paint("#FFFFFF", 0.95))
            else:  # camera
                canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(cx - 3.2 * self.u, cy - 2.0 * self.u, 6.4 * self.u, 4.6 * self.u), 1.0 * self.u, 1.0 * self.u),
                                 paint("#FFFFFF", 0.95))
                canvas.drawCircle(cx, cy + 0.3 * self.u, 1.3 * self.u, paint("#333333", 0.9))
        canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(self.scr[0] + 32 * self.u, self.Y(H - 3.2), 36 * self.u, 1.3 * self.u), 0.65 * self.u, 0.65 * self.u),
                         paint("#FFFFFF", 0.9))

    def _paint_notification(self, canvas, t):
        s = sk()
        tt = t - self.t_in
        each = float(self.d.get("each", 0.8))
        if self.device == "phone":
            self._wallpaper(canvas)
            self.date_tb.draw(canvas, t, -FAR, FAR, 0.92)
            self.clock_tb.draw(canvas, t, -FAR, FAR, 0.96)
            self._depth(canvas)
            self._lock_chrome(canvas)
            y0 = float(self.d.get("list_top", 96.0))
        else:
            y0 = 0.0
        heights = []
        for it in self.items:
            hh = it["title"].lay.h + it["body"].lay.h + (it["sub"].lay.h if it["sub"] else 0)
            heights.append(max(16.5, 7.4 + hh / self.u + (0.8 if it["sub"] else 0)))
        arrived = [(tt - 0.3 - i * each) for i in range(len(self.items))]
        live = [i for i in range(len(self.items)) if arrived[i] > 0]
        # the newest notification arrives at the top of the list and pushes the earlier ones down (eased)
        offset = {}
        for i in live:
            below = 0.0
            for j in live:
                if j > i:
                    pj = E.curve(E.canonical("out_quint"), min(1.0, arrived[j] / 0.5), 0.5)
                    below += (heights[j] + 1.8) * pj
            offset[i] = below
        for i in live:
            it = self.items[i]
            u = arrived[i] / 0.55
            p = E.curve(E.canonical({"spring": {"duration": 0.55, "bounce": 0.15}}), min(1.0, u), 0.55)
            al = min(1.0, u * 2.2)
            h = heights[i]
            canvas.save()
            # iOS: a new notification rises from below into its place, scaling up from 94%
            canvas.translate(0, offset[i] * self.u + (1 - p) * 14 * self.u)
            r = self.rect(3.5, y0, 93, h)
            sc = 0.94 + 0.06 * p
            canvas.translate(r.centerX(), r.centerY())
            canvas.scale(sc, sc)
            canvas.translate(-r.centerX(), -r.centerY())
            rr = s.RRect.MakeRectXY(r, 5.6 * self.u, 5.6 * self.u)
            canvas.drawRRect(rr, paint("#000000", al * 0.12, blur=2.0 * self.u))
            canvas.drawRRect(rr, paint(self.d.get("platter", "#F2EEF0"), al * 0.86))
            self._app_icon(canvas, self.rect(6.5, y0 + (h - 10.0) / 2, 10.0, 10.0), it, al)
            top = self.Y(y0 + 3.6)
            yy = top
            for key in ("title", "sub", "body"):
                tbk = it[key]
                if tbk is None:
                    continue
                b = tbk.bounds()
                canvas.save()
                canvas.translate(0, yy - b[1])
                tbk.draw(canvas, t, -FAR, FAR, al)
                canvas.restore()
                yy += (b[3] - b[1]) + 0.9 * self.u
            wb = it["when"].bounds()
            canvas.save()
            canvas.translate(0, top - wb[1])
            it["when"].draw(canvas, t, -FAR, FAR, al)
            canvas.restore()
            canvas.restore()

    # -------------------------------------------------------------- shell
    def _enter(self, t: float):
        ds = float(self.ctx.reg.get("dur_scale", 1.0))
        u = (t - self.t_in) / (0.9 * ds)
        out_d = 0.4
        v = (t - (self.t_out - out_d)) / out_d
        dy, sc, rot, a, dx = 0.0, 1.0, 0.0, 1.0, 0.0
        if self.ent != "cut" and u < 1:
            p = ease("out_quint" if self.ent != "pop" else "back.out(1.6)", u, 0.9)
            if self.ent == "rise":
                dy, rot = (1 - p) * self.ctx.H * 0.35, (1 - p) * 4.0
            elif self.ent == "pop":
                sc = 0.82 + 0.18 * p
            else:
                dx = (1 - p) * self.ctx.W * 0.8
            a = min(1.0, max(0.0, u * 2.5))
        if v > 0:
            q = ease("in_cubic", v, out_d)
            if self.ex == "fade":
                a *= 1 - q
            elif self.ex == "drop":
                dy += q * self.ctx.H * 0.3
                a *= 1 - q * 0.6
        return dx, dy, sc, rot, a

    def paint(self, canvas, t, opacity):
        s = sk()
        dx, dy, sc, rot, a = self._enter(t)
        a *= opacity
        if a <= 0.003:
            return
        x, y, w, h = self.box
        cx, cy = x + w / 2, y + h / 2
        canvas.save()
        canvas.translate(cx + dx, cy + dy)
        canvas.rotate(rot)
        canvas.scale(sc, sc)
        canvas.translate(-cx, -cy)
        canvas.saveLayerAlpha(None, int(255 * a))
        if self.device == "phone":
            body = V.squircle(x, y, w, h, 0.28, 0.6)
            canvas.drawPath(body, paint("#000000", 0.35, blur=26 * self.ctx.k))
            canvas.drawPath(body, paint("#0E0E0F"))
            canvas.drawPath(body, paint("#3A3A3C", 1.0, stroke=2.0 * self.ctx.k))
            sx, sy, sw, sh = self.scr
            scr = V.squircle(sx, sy, sw, sh, 0.24, 0.6)
            canvas.save()
            canvas.clipPath(scr, doAntiAlias=True)
            canvas.drawRect(s.Rect.MakeXYWH(sx, sy, sw, sh), paint(self.T["bg"]))
            canvas.save()
            canvas.translate(0, 3.5 * self.u if self.screen != "notification" else 0)
            getattr(self, f"_paint_{self.screen}")(canvas, t)
            canvas.restore()
            if self.screen == "notification":
                self._status_lock(canvas)
            else:
                self._status(canvas)
            canvas.restore()
            if self.screen == "notification":
                # the Dynamic Island (126 x 37 pt at 11 pt from the top on a 393 pt wide screen)
                canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(sx + sw / 2 - 16 * self.u, sy + 2.8 * self.u, 32 * self.u, 9.4 * self.u),
                                                    4.7 * self.u, 4.7 * self.u), paint("#000000"))
            else:
                canvas.drawCircle(sx + sw / 2, sy + 2.6 * self.u, 1.4 * self.u, paint("#0E0E0F"))
        else:
            getattr(self, f"_paint_{self.screen}")(canvas, t)
        canvas.restore()
        canvas.restore()

    def _status(self, canvas, light: bool = False):
        s = sk()
        ink = "#FFFFFF" if light else self.T["ink"]
        key = ("clock", light)
        if key not in self._tb:
            self._tb[key] = self.text(self.d.get("clock", "10:08"), 8, 1.4, 2.5, 600, ink)
        self._tb[key].draw(canvas, 0, -FAR, FAR)
        bx = self.X(84, 8)
        canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(bx, self.Y(1.3), 6.6 * self.u, 3.0 * self.u), 0.8 * self.u, 0.8 * self.u),
                         paint(ink, 1.0, stroke=0.3 * self.u))
        canvas.drawRect(s.Rect.MakeXYWH(bx + 0.6 * self.u, self.Y(1.9), 4.4 * self.u, 1.8 * self.u), paint(ink))

    def _status_lock(self, canvas):
        """Lock screen status bar beside the island: signal, wifi and battery at the right."""
        s = sk()
        cy = self.Y(7.5)
        x = self.scr[0] + 73 * self.u
        for i in range(4):
            hh = (1.1 + 0.75 * i) * self.u
            canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(x + i * 1.35 * self.u, cy + 1.5 * self.u - hh, 0.95 * self.u, hh), 0.3 * self.u, 0.3 * self.u),
                             paint("#FFFFFF"))
        wx, wy = x + 8.6 * self.u, cy + 1.5 * self.u
        for rr in (3.2, 2.1, 1.0):
            arc = s.Path()
            arc.addArc(s.Rect.MakeLTRB(wx - rr * self.u, wy - rr * self.u, wx + rr * self.u, wy + rr * self.u), -135, 90)
            canvas.drawPath(arc, paint("#FFFFFF", 1.0, stroke=0.65 * self.u, cap="round"))
        canvas.drawCircle(wx, wy - 0.2 * self.u, 0.45 * self.u, paint("#FFFFFF"))
        bx = x + 13.2 * self.u
        canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(bx, cy - 1.4 * self.u, 6.2 * self.u, 2.9 * self.u), 0.8 * self.u, 0.8 * self.u),
                         paint("#FFFFFF", 0.45, stroke=0.3 * self.u))
        canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(bx + 0.5 * self.u, cy - 0.9 * self.u, 4.4 * self.u, 1.9 * self.u), 0.45 * self.u, 0.45 * self.u),
                         paint("#FFFFFF"))
        canvas.drawRRect(s.RRect.MakeRectXY(s.Rect.MakeXYWH(bx + 6.5 * self.u, cy - 0.5 * self.u, 0.5 * self.u, 1.1 * self.u), 0.2 * self.u, 0.2 * self.u),
                         paint("#FFFFFF", 0.45))

    def rest_bounds(self):
        x, y, w, h = self.box
        return (x, y, x + w, y + h)

    def hits(self):
        out = [{"t": round(self.t_in, 6), "kind": "ui_in", "layer": self.id, "track": None}]
        if self.tap is not None:
            out.append({"t": round(self.t_in + self.tap, 6), "kind": "tap", "layer": self.id, "track": None})
        if self.screen == "checkout":
            out.append({"t": round(self.t_in + 0.9, 6), "kind": "gift_pop", "layer": self.id, "track": None})
        return out

    def models(self):
        fams = {self.fam}
        if self.screen in ("review", "checkout"):
            fams.add("Newsreader")
        if self.screen == "notification":
            fams.add("Inter")
        return [f"font:{f}" for f in sorted(fams)]


def _strings(d):
    if isinstance(d, dict):
        for v in d.values():
            yield from _strings(v)
    elif isinstance(d, list):
        for v in d:
            yield from _strings(v)
    elif isinstance(d, str):
        yield d


def _dense(pts, k: int = 12):
    out = []
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        for i in range(k):
            out.append((a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k))
    out.append(pts[-1])
    return out


def _rgb(c):
    c = c.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _poly(pts, close: bool = False):
    p = sk().Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if close:
        p.close()
    return p
