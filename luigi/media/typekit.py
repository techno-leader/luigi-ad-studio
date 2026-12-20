"""Type for vertical ads: fonts by role, text layers with a constant baseline box, shadows, eases, and the reusable
elements (headline rise, quote box, review card, pill, native text box, slam, spaced caps).

House layout (TikTok and Reels safe): canvas 1080x1920, type centred on x 506 (clear of the right action rail),
inside y 300 to 1220, nothing under 40 px, straight boxes, never on a face (callers place it).
"""
from __future__ import annotations

import math
from importlib import resources
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, CX = 1080, 1920, 506
SAFE_TOP, SAFE_BOT = 300, 1220
MIN_PX = 40
WHITE = (255, 255, 255)
INK = (24, 18, 14)

BUILTIN = {
    "display": ("Montserrat[wght].ttf", 800),
    "display_italic": ("Montserrat-Italic[wght].ttf", 800),
    "body": ("Montserrat[wght].ttf", 500),
    "body_bold": ("Montserrat[wght].ttf", 700),
    "body_italic": ("Montserrat-Italic[wght].ttf", 500),
    "ui": ("Inter[opsz,wght].ttf", 500),
    "ui_bold": ("Inter[opsz,wght].ttf", 700),
    "serif": ("PlayfairDisplay[wght].ttf", 500),
    "serif_bold": ("PlayfairDisplay[wght].ttf", 800),
    "serif_italic": ("PlayfairDisplay-Italic[wght].ttf", 500),
    "condensed": ("BebasNeue-Regular.ttf", None),
    "round": ("Fredoka[wdth,wght].ttf", 600),
    "hand": ("Caveat[wght].ttf", 600),
}
FALLBACK = {"serif_italic": "serif", "round": "body_bold", "hand": "body_italic", "serif_bold": "serif"}


def builtin_dir() -> Path:
    return Path(str(resources.files("luigi").joinpath("assets", "fonts")))


class Fonts:
    """Font lookup by role. Brand packs override roles with their own files: {"display": "/path/Larken-ExtraBold.otf"}."""

    def __init__(self, overrides: dict[str, str] | None = None):
        self.overrides = {k: str(v) for k, v in (overrides or {}).items()}
        self._cache: dict = {}
        self.warnings: list[str] = []

    def path(self, role: str) -> tuple[str, int | None]:
        if role in self.overrides and Path(self.overrides[role]).is_file():
            return self.overrides[role], None
        name, wght = BUILTIN.get(role, BUILTIN["body"])
        p = builtin_dir() / name
        if not p.is_file():
            if role in FALLBACK:
                return self.path(FALLBACK[role])
            name, wght = BUILTIN["body"]
            p = builtin_dir() / name
        return str(p), wght

    def get(self, role: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
        size = int(size)
        key = (role, size, weight)
        if key in self._cache:
            return self._cache[key]
        p, default_w = self.path(role)
        f = ImageFont.truetype(p, size)
        w = weight or default_w
        if w and self._is_variable(f):
            try:
                axes = f.get_variation_axes()
                vals = []
                for a in axes:
                    nm = a.get("name")
                    nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                    if nm.lower() in ("weight", "wght"):
                        vals.append(max(a["minimum"], min(a["maximum"], w)))
                    elif nm.lower() in ("optical size", "opsz"):
                        vals.append(max(a["minimum"], min(a["maximum"], 14 if size < 60 else 32)))
                    else:
                        vals.append(a["default"])
                f.set_variation_by_axes(vals)
            except (OSError, ValueError, KeyError) as e:  # a damaged or unusual variable font: keep its default instance
                self.warnings.append(f"{p}: {e}")
        self._cache[key] = f
        return f

    @staticmethod
    def _is_variable(f) -> bool:
        try:
            return bool(f.get_variation_axes())
        except OSError:  # FreeType says: not a variable font
            return False


FONTS = Fonts()


def set_fonts(f: Fonts) -> None:
    global FONTS
    FONTS = f


def font(role: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    return FONTS.get(role, max(int(size), 8), weight)


# ------------------------------------------------------------------ easing
def clamp(p: float) -> float:
    return max(0.0, min(1.0, p))


def lerp(a, b, p):
    return a + (b - a) * p


def ease(p: float) -> float:
    p = clamp(p)
    return 1 - (1 - p) ** 3


def ease_io(p: float) -> float:
    p = clamp(p)
    return 0.5 - 0.5 * math.cos(math.pi * p)


def back(p: float, k: float = 1.70158) -> float:
    p = clamp(p) - 1
    return 1 + (k + 1) * p ** 3 + k * p ** 2


def window(t: float, a: float, b: float, fi: float = 0.25, fo: float = 0.2) -> float:
    """0..1 fade envelope for an element shown from a to b."""
    if t < a or t > b + fo:
        return 0.0
    up = ease((t - a) / max(fi, 1e-3))
    down = 1.0 if t <= b else 1 - ease((t - b) / max(fo, 1e-3))
    return min(up, down)


# ------------------------------------------------------------------ text primitives
_D = ImageDraw.Draw(Image.new("RGBA", (1, 1)))


def tw(text: str, f) -> float:
    return _D.textlength(text, font=f)


def wrap(text: str, f, maxw: float) -> list[str]:
    out = []
    for para in str(text).split("\n"):
        cur = ""
        for wd in para.split():
            trial = (cur + " " + wd).strip()
            if cur and tw(trial, f) > maxw:
                out.append(cur)
                cur = wd
            else:
                cur = trial
        if cur:
            out.append(cur)
    return out


def fit(text: str, role: str, size: int, maxw: float, max_lines: int = 3, weight: int | None = None, min_size: int = MIN_PX):
    """Largest size <= size (not under min_size) at which text wraps into at most max_lines within maxw."""
    s = int(size)
    while True:
        f = font(role, s, weight)
        lines = wrap(text, f, maxw)
        if (len(lines) <= max_lines and all(tw(ln, f) <= maxw for ln in lines)) or s <= min_size:
            return f, lines, s
        s -= 2


def layer(text: str, f, fill, stroke: int = 0, stroke_fill=INK, pad: int = 30) -> Image.Image:
    """Text on a transparent layer with a constant ascender-to-descender box, so words set one by one share a baseline."""
    bb = _D.textbbox((0, 0), text, font=f, stroke_width=stroke)
    vb = _D.textbbox((0, 0), "ÉHgjy", font=f, stroke_width=stroke)
    lay = Image.new("RGBA", (max(1, int(bb[2] - bb[0]) + 2 * pad), max(1, int(vb[3] - vb[1]) + 2 * pad)), (0, 0, 0, 0))
    ImageDraw.Draw(lay).text((pad - bb[0], pad - vb[1]), text, font=f, fill=_rgba(fill), stroke_width=stroke, stroke_fill=_rgba(stroke_fill))
    return lay


def _rgba(c):
    c = tuple(int(v) for v in c)
    return c if len(c) == 4 else c + (255,)


def fade(lay: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return lay
    lay = lay.copy()
    lay.putalpha(lay.split()[3].point(lambda v: int(v * max(0.0, a))))
    return lay


def paste(im: Image.Image, lay: Image.Image, x: float, y: float, shadow: bool = True, blur: int = 14, sa: int = 120, dy: int = 6) -> None:
    if shadow:
        a = lay.split()[3].filter(ImageFilter.GaussianBlur(blur))
        sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
        sh.putalpha(a.point(lambda v: int(v * sa / 255)))
        im.alpha_composite(sh, (int(x), int(y) + dy))
    im.alpha_composite(lay, (int(x), int(y)))


def scale_layer(lay: Image.Image, s: float) -> Image.Image:
    if abs(s - 1) < 1e-3:
        return lay
    return lay.resize((max(1, int(lay.width * s)), max(1, int(lay.height * s))), Image.BICUBIC)


def spaced(text: str, f, fill, track: float) -> Image.Image:
    ws = [tw(c, f) for c in text]
    w = int(sum(ws) + track * max(0, len(text) - 1)) + 60
    lay = Image.new("RGBA", (max(1, w), int(f.size * 1.6) + 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    x = 30
    for c, cw in zip(text, ws, strict=True):
        d.text((x, 30), c, font=f, fill=_rgba(fill))
        x += cw + track
    return lay


def band(im: Image.Image, y0: float, y1: float, a: float, strength: float = 0.55, col=(0, 0, 0)) -> None:
    """Feathered colour band behind type so it reads on any picture."""
    h = max(2, int(y1 - y0))
    col_m = Image.new("L", (1, h))
    for i in range(h):
        v = min(1.0, min(i, h - i) / (h * 0.35))
        col_m.putpixel((0, i), int(255 * strength * a * v))
    lay = Image.new("RGBA", (W, h), tuple(col) + (0,))
    lay.putalpha(col_m.resize((W, h)))
    im.alpha_composite(lay, (0, int(y0)))


def rounded_box(w: int, h: int, fill, radius: int = 24) -> Image.Image:
    lay = Image.new("RGBA", (max(1, int(w)), max(1, int(h))), (0, 0, 0, 0))
    ImageDraw.Draw(lay).rounded_rectangle((0, 0, int(w) - 1, int(h) - 1), radius=radius, fill=_rgba(fill))
    return lay


# ------------------------------------------------------------------ elements
def headline(im, text, t0, t, cy, size=96, role="display", col=WHITE, maxw=860, accent=None, accent_col=(229, 137, 26),
             accent_role="display_italic", line_gap=1.12, a=1.0, max_lines=4, stagger=0.06, shadow=True, sa=140):
    """Centred multi-line headline rising in word by word. accent: words set in the accent role and colour."""
    if t < t0 or a <= 0:
        return
    f, lines, size = fit(text, role, size, maxw, max_lines)
    fa = font(accent_role, size)
    lh = size * line_gap
    y = cy - lh * len(lines) / 2
    acc = {w.strip(".,!?:;").lower() for w in (accent or "").split()}
    k = 0
    for ln in lines:
        words = ln.split()
        sp = tw(" ", f)
        widths = [tw(w, fa if w.strip(".,!?:;").lower() in acc else f) for w in words]
        x = CX - (sum(widths) + sp * (len(words) - 1)) / 2
        for w, wd in zip(words, widths, strict=True):
            p = ease((t - t0 - stagger * k) / 0.35)
            if p > 0:
                is_acc = w.strip(".,!?:;").lower() in acc
                lay = layer(w, fa if is_acc else f, accent_col if is_acc else col)
                paste(im, fade(lay, p * a), x - 30, y - 30 + (1 - p) * 26, shadow=shadow, blur=12, sa=sa)
            x += wd + sp
            k += 1
        y += lh


def text_block(im, text, role, size, col, cy, a=1.0, maxw=860, lh=1.15, shadow=True, track=0, max_lines=4, weight=None, sa=120):
    """Static centred block (no per-word motion); returns (top, bottom) of the block."""
    f, lines, size = fit(text, role, size, maxw, max_lines, weight)
    y = cy - len(lines) * size * lh / 2
    top = y
    for ln in lines:
        lay = spaced(ln, f, col, track) if track else layer(ln, f, col)
        paste(im, fade(lay, a), CX - lay.width / 2, y - 30, shadow=shadow, blur=12, sa=sa)
        y += size * lh
    return top, y


def quote_box(im, text, who, t0, t, cy, t1=None, size=66, maxw=800, box=(24, 18, 14, 214), txt=WHITE, who_col=(240, 162, 59), role="display", who_role="body_bold"):
    """A straight dark box: the quote, the attribution under it. Readable on any picture."""
    if t < t0 or (t1 is not None and t > t1 + 0.3):
        return
    f, lines, size = fit(text, role, size, maxw, 6)
    fw = font(who_role, 40)
    lh = int(size * 1.14)
    w = int(max(tw(ln, f) for ln in lines)) + 80
    hgt = lh * len(lines) + 40 + (64 if who else 0)
    b = rounded_box(w, hgt, box, 26)
    d = ImageDraw.Draw(b)
    y = 26
    for ln in lines:
        d.text(((w - tw(ln, f)) / 2, y), ln, font=f, fill=_rgba(txt))
        y += lh
    if who:
        d.text(((w - tw(who, fw)) / 2, y + 8), who, font=fw, fill=_rgba(who_col))
    a = ease((t - t0) / 0.3)
    if t1 is not None and t > t1:
        a *= 1 - ease((t - t1) / 0.3)
    s = 0.94 + 0.06 * min(back((t - t0) / 0.4, 1.2), 1.03)
    bb = scale_layer(b, s)
    paste(im, fade(bb, a), CX - bb.width / 2, cy - bb.height / 2, shadow=True, blur=20, sa=90, dy=10)


def review_card(text, who, label="Verified review", w=880, size=46, accent=(229, 137, 26), stars=5) -> Image.Image:
    fq = font("ui", size)
    fl = font("ui_bold", 40)
    fs = font("ui", 40)
    lines = wrap(text, fq, w - 88)
    lh = int(size * 1.3)
    head = 112
    h = head + lh * len(lines) + 44 + (60 if stars else 0)
    card = rounded_box(w, h, (255, 255, 255, 250), 30)
    d = ImageDraw.Draw(card)
    d.ellipse((32, 30, 108, 106), fill=_rgba(accent))
    ini = (who or "V").strip()[:1].upper()
    fi = font("ui_bold", 38)
    d.text((70 - tw(ini, fi) / 2, 46), ini, font=fi, fill=_rgba(WHITE))
    d.text((126, 26), who or "Verified buyer", font=fl, fill=_rgba(INK))
    d.ellipse((126, 80, 158, 112), fill=(22, 163, 74, 255))
    d.line((134, 96, 140, 103, 151, 88), fill=(255, 255, 255, 255), width=5)
    d.text((168, 76), label, font=fs, fill=(100, 116, 139, 255))
    y = head + 22
    for ln in lines:
        d.text((44, y), ln, font=fq, fill=_rgba(INK))
        y += lh
    if stars:
        _stars(d, 44, y + 10, 40, int(stars), accent)
    return card


def _stars(d, x, y, s, n, col):
    for i in range(n):
        cx, cy = x + i * (s + 10) + s / 2, y + s / 2
        pts = []
        for k in range(10):
            r = s / 2 if k % 2 == 0 else s / 4.6
            ang = -math.pi / 2 + k * math.pi / 5
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        d.polygon(pts, fill=_rgba(col))


def pill(im, text, t0, t, cx, cy, size=44, fill=(229, 137, 26), txt=WHITE, a=1.0, role="body_bold"):
    if t < t0:
        return
    f = font(role, size)
    p = back((t - t0) / 0.35)
    e = ease((t - t0) / 0.2) * a
    bw, bh = tw(text, f) + 64, size * 1.7
    lay = rounded_box(bw + 8, bh + 8, (0, 0, 0, 0), 0)
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle((4, 4, 4 + bw, 4 + bh), radius=int(bh / 2), fill=_rgba(fill))
    d.text((4 + 32, 4 + bh / 2 - size * 0.62), text, font=f, fill=_rgba(txt))
    lay = scale_layer(lay, max(0.01, min(p, 1.06)))
    paste(im, fade(lay, e), cx - lay.width / 2, cy - lay.height / 2, shadow=True, blur=10, sa=80)


def native_box(im, text, t0, t1, t, cy, size=50, bg=(255, 255, 255), fg=INK, role="body_bold"):
    """The classic native text box: white rounded box, dark bold sans, centred."""
    if not (t0 <= t < t1):
        return
    f = font(role, size)
    lines = wrap(text, f, 820)
    lh = int(size * 1.32)
    w = int(max(tw(ln, f) for ln in lines)) + 56
    h = lh * len(lines) + 34
    lay = rounded_box(w, h, bg, 18)
    d = ImageDraw.Draw(lay)
    y = 16
    for ln in lines:
        d.text(((w - tw(ln, f)) / 2, y), ln, font=f, fill=_rgba(fg))
        y += lh
    paste(im, fade(lay, ease((t - t0) / 0.15)), CX - w / 2, cy - h / 2, shadow=False)


def slam(im, text, t0, t1, t, cy=760, size=300, col=WHITE, lh=0.92, role="condensed"):
    """Condensed caps that land from 125 percent scale in 0.12 s and cut out hard."""
    if not (t0 <= t < t1):
        return
    lines = str(text).split("\n")
    f = font(role, size)
    while max(tw(ln, f) for ln in lines) > 880 and size > 100:
        size -= 10
        f = font(role, size)
    s = 1.25 - 0.25 * ease((t - t0) / 0.12)
    y = cy - len(lines) * size * lh / 2
    for ln in lines:
        lay = scale_layer(layer(ln, f, col), s)
        paste(im, lay, CX - lay.width / 2, y + size * lh / 2 - lay.height / 2, shadow=False)
        y += size * lh
