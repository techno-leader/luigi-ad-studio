"""Glyphs for type motion: text shaped by HarfBuzz (the P9.1 shaping module) and kept as one skia path per glyph,
so every letter, word or line can move on its own, follow a path, carry footage or change its variable axes.

    lay = layout("Ritual oil 🌿", Face(lib, "Newsreader", 400), px=96, max_w=900)
    lay.glyphs      # Glyph(gid, x, y (baseline), adv, letter, word, line, emoji, ...) in frame px, origin top-left
    lay.units("glyph" | "word" | "line" | "element")   # reading-order groups (right to left on a Hebrew line)
    draw_glyph(canvas, g, paint, matrix)                # outline (font units, y up) through a matrix, or the emoji bitmap

Reading order is logical order: a Hebrew line staggers right to left, a Czech or Polish word keeps its diacritics in
the letter's cluster (HarfBuzz clusters), and an emoji sequence (skin tone, ZWJ family, flag) is one letter. Every
character is checked against the font's cmap first (P9's `require`), so a missing glyph fails instead of drawing a box.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..contract import CapabilityError
from ..text import bidi, shaping
from ..text.fonts import Library, Spec, cmap


def _skia():
    try:
        import skia
    except ImportError as e:  # pragma: no cover - the motion extra installs it
        raise CapabilityError("typemotion: skia-python is not installed (pip install skia-python; BSD-3-Clause)") from e
    return skia


def need_hb() -> None:
    if not shaping.available():
        raise CapabilityError("typemotion: needs uharfbuzz (in requirements-lock.txt) for glyph outlines")


class _Pen:
    def __init__(self):
        self.p = _skia().Path()

    def moveTo(self, pt):  # noqa: N802 - the fontTools pen protocol HarfBuzz calls
        self.p.moveTo(*pt)

    def lineTo(self, pt):  # noqa: N802
        self.p.lineTo(*pt)

    def curveTo(self, a, b, c):  # noqa: N802
        self.p.cubicTo(*a, *b, *c)

    def qCurveTo(self, a, b):  # noqa: N802
        self.p.quadTo(*a, *b)

    def closePath(self):  # noqa: N802
        self.p.close()


@lru_cache(maxsize=65536)
def outline(path: str, wght: int, wdth: int, opsz: float, gid: int):
    """One glyph's outline in font units (y up) at these axis values."""
    pen = _Pen()
    shaping._hb_font(path, wght, wdth, opsz).draw_glyph_with_pen(gid, pen)
    return pen.p


@lru_cache(maxsize=64)
def axes_of(path: str) -> dict[str, tuple[float, float, float]]:
    """The font's variable axes: tag -> (min, default, max); {} for a static font."""
    face = shaping._hb_face(path)
    if not face.has_var_data:
        return {}
    return {a.tag: (float(a.min_value), float(a.default_value), float(a.max_value)) for a in face.axis_infos}


@lru_cache(maxsize=64)
def font_metrics(path: str) -> tuple[float, float, float]:
    """(ascender, descender (negative), upem) in font units."""
    f = shaping._hb_font(path, 400, 100, 0.0)
    e = f.get_font_extents("ltr")
    return float(e.ascender), float(e.descender), float(shaping._hb_face(path).upem)


@lru_cache(maxsize=4096)
def emoji_skimage(gid: int, chars: str, w: int, h: int):
    sk = _skia()
    im = shaping.emoji_image(gid, chars, w, h).convert("RGBA")
    return sk.Image.fromarray(np.ascontiguousarray(np.asarray(im)), colorType=sk.kRGBA_8888_ColorType)


@dataclass
class Face:
    """A family at a weight (and width) with its file, licence and axes."""
    lib: Library
    family: str
    weight: int = 400
    italic: bool = False
    width: int = 100

    @property
    def spec(self) -> Spec:
        return Spec(self.family, int(self.weight), bool(self.italic), int(self.width))

    @property
    def path(self) -> str:
        self.lib.used.add(self.family)
        return self.lib.path(self.spec)[0]

    def cap(self) -> float:
        return self.lib.cap(self.family)

    def axes(self) -> dict[str, tuple[float, float, float]]:
        return axes_of(self.path)


@dataclass
class Glyph:
    gid: int
    x: float  # pen position plus offset, frame px
    y: float  # baseline, frame px (y down)
    adv: float
    scale: float  # px per font unit
    path: str  # font file
    wght: int
    wdth: int
    opsz: float
    letter: int  # reading-order index of its cluster in the element
    word: int  # reading-order index of its word
    line: int
    emoji: bool = False
    chars: str = ""  # Pillow fallback text (emoji without HarfBuzz)
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # ink box x0, y0, x1, y1 (frame px)
    color: tuple | None = None  # a per-glyph colour (spans); None uses the element's


@dataclass
class Layout:
    glyphs: list[Glyph]
    lines: list[dict]  # {"base", "x0", "x1", "top", "bottom", "rtl"}
    px: float
    w: float
    h: float
    rtl: bool
    words: list[dict] = field(default_factory=list)  # {"text", "line", "box"} in reading order

    def shift(self, dx: float, dy: float) -> None:
        for g in self.glyphs:
            g.x += dx
            g.y += dy
            g.box = (g.box[0] + dx, g.box[1] + dy, g.box[2] + dx, g.box[3] + dy)
        for ln in self.lines:
            ln["x0"] += dx
            ln["x1"] += dx
            for k in ("base", "top", "bottom"):
                ln[k] += dy
        for w in self.words:
            b = w["box"]
            w["box"] = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)

    def bounds(self) -> tuple[float, float, float, float]:
        if not self.glyphs:
            return (0.0, 0.0, 0.0, 0.0)
        bx = np.array([g.box for g in self.glyphs if g.box[2] > g.box[0]] or [(0, 0, 0, 0)])
        return float(bx[:, 0].min()), float(bx[:, 1].min()), float(bx[:, 2].max()), float(bx[:, 3].max())

    def units(self, unit: str) -> list[list[Glyph]]:
        """Glyph groups in reading order: one per letter (cluster), word, line, or the whole element."""
        if unit == "element":
            return [list(self.glyphs)] if self.glyphs else []
        key = {"glyph": "letter", "letter": "letter", "word": "word", "line": "line"}.get(unit)
        if key is None:
            raise CapabilityError("typemotion: unit is glyph, word, line or element")
        groups: dict[int, list[Glyph]] = {}
        for g in self.glyphs:
            groups.setdefault(getattr(g, key), []).append(g)
        return [groups[k] for k in sorted(groups)]


def _box(g: Glyph) -> tuple[float, float, float, float]:
    if g.emoji:
        w, h, top, _ = shaping.EMOJI_BOX
        return (g.x, g.y - top * g.scale, g.x + w * g.scale, g.y + (h - top) * g.scale)
    r = outline(g.path, g.wght, g.wdth, g.opsz, g.gid).computeTightBounds()
    if r.isEmpty():
        return (g.x, g.y, g.x, g.y)
    s = g.scale
    return (g.x + r.left() * s, g.y - r.bottom() * s, g.x + r.right() * s, g.y - r.top() * s)


def check_text(face: Face, text: str) -> None:
    """Fail on a character the font cannot draw (emoji excepted: they come from Noto Color Emoji)."""
    cm = cmap(face.path)
    emo = shaping.emoji_chars(text, lambda o: o in cm) if shaping.emoji_path() and not text.isascii() else set()
    face.lib.require("".join(c for i, c in enumerate(text) if i not in emo), face.spec, text)
    if emo:
        face.lib.used.add(shaping.EMOJI_FAMILY)


def _shape(word: str, face: Face, px: float, wght: int, wdth: int, track_px: float, tabular: bool, features: tuple):
    path = face.path
    ipx = max(6, int(round(px)))
    return shaping.shape(word, path, ipx, int(wght), int(wdth), ipx * 0.75, bidi.has_rtl(word), float(track_px), bool(tabular),
                         features, (path, ipx, int(wght), int(wdth)), True)


def _wrap(words: list[str], widths: list[float], space: float, max_w: float | None) -> list[list[int]]:
    if not max_w:
        return [list(range(len(words)))]
    lines, cur, w = [], [], 0.0
    for i, ww in enumerate(widths):
        add = ww if not cur else w + space + ww
        if cur and add > max_w:
            lines.append(cur)
            cur, w = [i], ww
        else:
            cur.append(i)
            w = add
    if cur:
        lines.append(cur)
    return lines


def layout(text: str, face: Face, px: float, max_w: float | None = None, align: str = "auto", line_height: float = 1.15,
           tracking: float = 0.0, tabular: bool = False, features: dict | None = None, axes: dict | None = None,
           colors: list | None = None) -> Layout:
    """Text -> glyphs laid out from (0, 0) (top-left of the first line's box). `tracking` in em; `axes` overrides the
    variable axes (wght, wdth, opsz) for this layout; `colors` is a per-word colour list (reading order) or None.
    Lines break at newlines and, with max_w, greedily between words. Align auto = right for a Hebrew line."""
    from . import capture

    capture.laid(text)                  # every string the engine turns into glyphs (the guard test reads this)
    need_hb()
    check_text(face, text.replace("\n", " "))
    ax = dict(axes or {})
    wght = int(round(ax.get("wght", face.weight)))
    wdth = int(round(ax.get("wdth", face.width)))
    feats = tuple(sorted((features or {}).items()))
    path = face.path
    asc, desc, upem = font_metrics(path)
    lh = px * line_height
    glyphs: list[Glyph] = []
    lines: list[dict] = []
    words_out: list[dict] = []
    letter = 0
    word_i = 0
    y = 0.0
    any_rtl = bidi.has_rtl(text)
    space = _shape(" ", face, px, wght, wdth, 0.0, False, ()).width + tracking * px  # tracking applies to the word space too
    for para in text.split("\n"):
        words = [w for w in para.split(" ") if w]
        if not words:
            y += lh
            continue
        runs = [_shape(w, face, px, wght, wdth, tracking * px, tabular, feats) for w in words]
        for li_words in _wrap(words, [r.width for r in runs], space, max_w):
            lw = [words[i] for i in li_words]
            base_dir = bidi.base_direction(" ".join(lw))
            vis = bidi.visual_words(lw, base_dir)
            total = sum(runs[li_words[wi]].width for wi, _ in vis) + space * (len(vis) - 1)
            base = y + asc * px / upem
            # reading-order letter numbers for this line's words
            first_letter = {}
            for wi in range(len(lw)):
                first_letter[wi] = letter
                letter += len({g.cluster for g in runs[li_words[wi]].glyphs})
            x = 0.0
            for wi, _s in vis:
                run = runs[li_words[wi]]
                clusters = sorted({g.cluster for g in run.glyphs})
                rank = {c: k for k, c in enumerate(clusters)}
                col = colors[word_i + wi] if colors and word_i + wi < len(colors) else None
                wb = []
                for g in run.glyphs:
                    gg = Glyph(g.gid, x + g.x, base + g.y, g.adv, g.scale, path, wght, wdth, max(6, int(round(px))) * 0.75,
                               first_letter[wi] + rank[g.cluster], word_i + wi, len(lines), g.emoji, g.text, color=col)
                    gg.box = _box(gg)
                    glyphs.append(gg)
                    wb.append(gg.box)
                if wb:
                    a = np.array(wb)
                    words_out.append({"text": lw[wi], "line": len(lines), "word": word_i + wi,
                                      "box": (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 2].max()), float(a[:, 3].max()))})
                x += run.width + space
            lines.append({"base": base, "x0": 0.0, "x1": total, "top": y, "bottom": y + lh, "rtl": base_dir == "rtl",
                          "asc": asc * px / upem, "desc": -desc * px / upem, "first_glyph": len(glyphs)})
            word_i += len(lw)
            y += lh
    width = max([ln["x1"] for ln in lines] + [0.0])
    al = align if align != "auto" else ("right" if any_rtl else "center")
    if al not in ("left", "center", "right"):
        raise CapabilityError("typemotion: align is left, center, right or auto")
    for li, ln in enumerate(lines):
        dx = {"left": 0.0, "center": (width - ln["x1"]) / 2, "right": width - ln["x1"]}[al]
        if dx:
            for g in glyphs:
                if g.line == li:
                    g.x += dx
                    g.box = (g.box[0] + dx, g.box[1], g.box[2] + dx, g.box[3])
            for w in words_out:
                if w["line"] == li:
                    b = w["box"]
                    w["box"] = (b[0] + dx, b[1], b[2] + dx, b[3])
            ln["x0"] += dx
            ln["x1"] += dx
    words_out.sort(key=lambda w: w["word"])
    return Layout(glyphs, lines, px, width, y, any_rtl, words_out)


def restyle(g: Glyph, wght: int | None = None, wdth: int | None = None) -> Glyph:
    """The same glyph at other axis values (the advance read from the varied font)."""
    nw = int(round(wght)) if wght is not None else g.wght
    nd = int(round(wdth)) if wdth is not None else g.wdth
    if (nw, nd) == (g.wght, g.wdth) or g.emoji:
        return g
    f = shaping._hb_font(g.path, nw, nd, g.opsz)
    adv = f.get_glyph_h_advance(g.gid) * g.scale
    out = Glyph(**{**g.__dict__, "wght": nw, "wdth": nd, "adv": adv})
    out.box = _box(out)
    return out


def glyph_matrix(g: Glyph):
    """Font units (y up) -> frame px at the glyph's place."""
    sk = _skia()
    m = sk.Matrix.Translate(g.x, g.y)
    m.preScale(g.scale, -g.scale)
    return m


def draw_glyph(canvas, g: Glyph, paint, matrix=None, alpha: float = 1.0, blur: float = 0.0) -> None:
    """Draw one glyph: its outline with `paint` through `matrix` (frame px -> frame px, applied after the glyph's own
    placement), or its emoji bitmap at `alpha` (blurred by `blur`, a sigma in px)."""
    sk = _skia()
    canvas.save()
    if matrix is not None:
        canvas.concat(matrix)
    if g.emoji:
        w, h, top, _ = shaping.EMOJI_BOX
        dw, dh = w * g.scale, h * g.scale
        im = emoji_skimage(g.gid, g.chars, max(1, int(round(dw))), max(1, int(round(dh))))
        # (the text paint's mask filter cannot be handed on in skia-python: the blur comes as a sigma)
        p = sk.Paint(AntiAlias=True, ImageFilter=sk.ImageFilters.Blur(blur, blur)) if blur > 0.25 else sk.Paint(AntiAlias=True)
        p.setAlphaf(max(0.0, min(1.0, alpha * paint.getAlphaf())))
        canvas.drawImageRect(im, sk.Rect.MakeXYWH(g.x, g.y - top * g.scale, dw, dh), sk.SamplingOptions(sk.FilterMode.kLinear), p)
    else:
        canvas.concat(glyph_matrix(g))
        canvas.drawPath(outline(g.path, g.wght, g.wdth, g.opsz, g.gid), paint)
    canvas.restore()


def glyph_path(g: Glyph, matrix=None):
    """The glyph's outline in frame px (through an optional extra matrix); emoji give their box as a rectangle."""
    sk = _skia()
    if g.emoji:
        p = sk.Path()
        p.addRect(sk.Rect.MakeLTRB(*g.box))
    else:
        p = sk.Path(outline(g.path, g.wght, g.wdth, g.opsz, g.gid))
        p.transform(glyph_matrix(g))
    if matrix is not None:
        p.transform(matrix)
    return p


def group_box(gs: list[Glyph]) -> tuple[float, float, float, float]:
    bx = [g.box for g in gs if g.box[2] > g.box[0]]
    if not bx:
        x = gs[0].x if gs else 0.0
        y = gs[0].y if gs else 0.0
        return (x, y, x, y)
    a = np.array(bx)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 2].max()), float(a[:, 3].max())
