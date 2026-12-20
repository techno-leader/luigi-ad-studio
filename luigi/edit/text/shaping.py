"""Shaping and colour emoji for the text engine.

With uharfbuzz installed (HarfBuzz 15 and its own rasterizer), every word is shaped and drawn from glyph outlines:
kerning from the GPOS table, ligatures (fi, ffi, fl), mark positioning for combining diacritics, the font's own
tabular figures (`tnum`), and Hebrew runs shaped right to left. Without it the engine falls back to Pillow's basic
layout (kern table only, no ligatures), which is what it did before.

Colour emoji come from the bundled Noto Color Emoji (OFL, CBDT bitmaps at 136 x 128 px). HarfBuzz forms the emoji
sequences (skin tones, ZWJ families and professions, flags, keycaps) and hands over each glyph's PNG, scaled to the
text size: the emoji em is EMOJI_EM of the text's em, so an emoji sits from just under the baseline to just over the
cap height. Without uharfbuzz an emoji is still drawn (Pillow reads the same bitmaps), but a sequence shows its first
emoji only.

A word becomes runs: each emoji cluster is its own run, the rest split where the bidi level changes; runs are put in
visual order the UAX #9 way (bidi.py) and each is shaped in its own direction, so a Hebrew word with a number or an
emoji reads correctly. Positions are px from the word's origin on the baseline, y down.
"""
from __future__ import annotations

import io
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...media.typekit import builtin_dir
from . import bidi

try:  # optional: the engine falls back to Pillow's layout without it
    import uharfbuzz as HB
except ImportError:  # pragma: no cover - the fallback is tested by setting HB to None
    HB = None

EMOJI_FILE = "NotoColorEmoji.ttf"
EMOJI_FAMILY = "Noto Color Emoji"
EMOJI_EM = 0.82  # emoji em / text em: about cap height and a little more, as phone keyboards set them in text
EMOJI_PPEM = 109  # Noto's one bitmap strike (what Pillow loads in the fallback)
# Noto Color Emoji's bitmaps in font units (upem 2048): every glyph is 2555 x 2405 with its top 1898 over the baseline
EMOJI_BOX = (2555, 2405, 1898, 2550)  # width, height, top, advance
ZWJ, VS15, VS16, KEYCAP = 0x200D, 0xFE0E, 0xFE0F, 0x20E3
NOT_EMOJI = {0x2605, 0x2606}  # the rating star is drawn as a shape
# Emoji_Presentation code points under U+1F000 (Unicode emoji-data): drawn as emoji without VS16
EMOJI_PRESENTATION = frozenset([0x231A, 0x231B, 0x23E9, 0x23EA, 0x23EB, 0x23EC, 0x23F0, 0x23F3, 0x25FD, 0x25FE, 0x2614, 0x2615,
                                *range(0x2648, 0x2654), 0x267F, 0x2693, 0x26A1, 0x26AA, 0x26AB, 0x26BD, 0x26BE, 0x26C4, 0x26C5,
                                0x26CE, 0x26D4, 0x26EA, 0x26F2, 0x26F3, 0x26F5, 0x26FA, 0x26FD, 0x2705, 0x270A, 0x270B, 0x2728,
                                0x274C, 0x274E, 0x2753, 0x2754, 0x2755, 0x2757, 0x2795, 0x2796, 0x2797, 0x27B0, 0x27BF, 0x2B1B,
                                0x2B1C, 0x2B50, 0x2B55])


def available() -> bool:
    """HarfBuzz shaping is on (uharfbuzz imported)."""
    return HB is not None


@lru_cache(maxsize=1)
def emoji_path() -> str | None:
    """The bundled colour emoji font, or None when the file is missing or is not a font (a saved web page)."""
    p = Path(builtin_dir()) / EMOJI_FILE
    try:
        with open(p, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    return str(p) if head in (b"\x00\x01\x00\x00", b"OTTO", b"true") else None


@lru_cache(maxsize=1)
def emoji_cmap() -> frozenset[int]:
    from .fonts import cmap

    p = emoji_path()
    return cmap(p) if p else frozenset()


def _is_ri(o: int) -> bool:
    return 0x1F1E6 <= o <= 0x1F1FF


def _joiner(o: int) -> bool:
    """Parts of an emoji cluster after its pictograph: VS16, keycap, skin tone, tag characters."""
    return o in (VS16, KEYCAP) or 0x1F3FB <= o <= 0x1F3FF or 0xE0020 <= o <= 0xE007F


def _pictographic(o: int, nxt: int | None, text_has) -> bool:
    """A code point that starts an emoji: in the emoji font, and emoji by default (U+1F000 and up, or Emoji_Presentation),
    asked for with VS16 or a keycap, or a symbol the text font does not have."""
    if o in NOT_EMOJI or o not in emoji_cmap() or nxt == VS15:
        return False
    if nxt in (VS16, KEYCAP):
        return True
    if o < 0x2000:
        return False  # digits, #, *, (c) and (R) stay text unless VS16 or a keycap asks
    if o >= 0x1F000 or o in EMOJI_PRESENTATION:
        return True
    return unicodedata.category(chr(o)) == "So" and not text_has(o)


def segments(text: str, text_has=lambda o: True) -> list[tuple[int, int, bool]]:
    """(start, end, is_emoji) spans of a word in logical order. An emoji span is one cluster: a flag (two regional
    indicators), a keycap, or a pictograph with its VS16, skin tone, tag sequence and any ZWJ-joined pictographs."""
    n = len(text)
    if not n:
        return []
    if not emoji_path():
        return [(0, n, False)]
    cps = [ord(c) for c in text]
    out: list[tuple[int, int, bool]] = []
    i = a = 0
    while i < n:
        o = cps[i]
        j = None
        if _is_ri(o) and i + 1 < n and _is_ri(cps[i + 1]):
            j = i + 2
        elif _pictographic(o, cps[i + 1] if i + 1 < n else None, text_has):
            j = i + 1
            while True:
                while j < n and _joiner(cps[j]):
                    j += 1
                if j + 1 < n and cps[j] == ZWJ and cps[j + 1] in emoji_cmap():
                    j += 2
                    continue
                break
        if j is None:
            i += 1
            continue
        if a < i:
            out.append((a, i, False))
        out.append((i, j, True))
        a = i = j
    if a < n:
        out.append((a, n, False))
    return out


def emoji_chars(text: str, text_has=lambda o: True) -> set[int]:
    """Logical indices of the characters drawn from the emoji font."""
    return {i for a, b, e in segments(text, text_has) if e for i in range(a, b)}


def has_emoji(text: str, text_has=lambda o: True) -> bool:
    return bool(emoji_chars(text, text_has))


def visual_runs(text: str, rtl_base: bool, text_has=lambda o: True) -> list[tuple[int, int, bool, bool]]:
    """(start, end, is_emoji, rtl) runs of a word, left to right on the canvas."""
    if not text:
        return []
    base = "rtl" if rtl_base else "ltr"
    mixed = rtl_base or bidi.has_rtl(text)
    lv = bidi.levels(text, base) if mixed else [0] * len(text)
    runs = []
    for a, b, emo in segments(text, text_has):
        if emo:
            runs.append((a, b, True, lv[a] % 2 == 1))
            continue
        s = a
        for i in range(a + 1, b + 1):
            if i == b or lv[i] != lv[s]:
                runs.append((s, i, False, lv[s] % 2 == 1))
                s = i
    if len(runs) < 2 or not mixed:
        return runs
    pos = {li: vi for vi, li in enumerate(bidi.order(text, base))}
    return sorted(runs, key=lambda r: min(pos[i] for i in range(r[0], r[1])))


# ------------------------------------------------------------------ HarfBuzz fonts
@lru_cache(maxsize=32)
def _hb_face(path: str):
    return HB.Face(HB.Blob.from_file_path(path))


@lru_cache(maxsize=256)
def _hb_font(path: str, wght: int, wdth: int, opsz: float):
    face = _hb_face(path)
    f = HB.Font(face)
    tags = {a.tag for a in face.axis_infos} if face.has_var_data else set()
    var = {k: v for k, v in (("wght", wght), ("wdth", wdth), ("opsz", opsz)) if k in tags}
    if var:
        f.set_variations(var)
    return f


@dataclass(frozen=True)
class Glyph:
    gid: int
    x: float  # pen position plus offset, px from the word's origin
    y: float  # px below the baseline
    adv: float
    cluster: int  # logical index of the cluster's first character
    emoji: bool
    scale: float  # px per font unit
    text: str = ""  # Pillow fallback: the characters drawn instead of a glyph id


@dataclass(frozen=True)
class Run:
    glyphs: tuple[Glyph, ...]
    width: float
    ink: tuple[float, float, float, float]  # x0, y0, x1, y1 from the origin on the baseline (y down)
    path: str
    wght: int
    wdth: int
    opsz: float
    pil_key: tuple | None  # the Pillow face (file, px, wght, wdth) for fallback text pieces
    shaped: bool  # HarfBuzz (True) or the Pillow fallback


def _feats(features: tuple, tabular: bool) -> dict:
    out = {"kern": True, "liga": True, "clig": True}
    if tabular:
        out["tnum"] = True
    for k, v in features:
        out[str(k)] = bool(v) if isinstance(v, bool) else int(v)
    return out


def _shape_hb(font, text: str, rtl: bool, feats: dict):
    buf = HB.Buffer()
    buf.add_codepoints([ord(c) for c in text])
    buf.direction = "rtl" if rtl else "ltr"
    buf.guess_segment_properties()
    HB.shape(font, buf, feats)
    return buf.glyph_infos, buf.glyph_positions


@lru_cache(maxsize=512)
def _digit_cell(path: str, px: int, wght: int, wdth: int, opsz: float, feats_key: tuple) -> float:
    f = _hb_font(path, wght, wdth, opsz)
    s = px / _hb_face(path).upem
    return max(sum(p.x_advance for p in _shape_hb(f, d, False, dict(feats_key))[1]) * s for d in "0123456789")


@lru_cache(maxsize=8192)
def shape(text: str, path: str, px: int, wght: int, wdth: int, opsz: float, rtl_base: bool = False, track: float = 0.0,
          tabular: bool = False, features: tuple = (), pil_key: tuple | None = None, hb_text: bool = True) -> Run:
    """One word (logical text) as glyphs in visual order. `track` is px added between clusters; `tabular` sets digits
    in equal cells (the font's tnum where it has one, centred in the widest digit's cell either way). `hb_text` False
    (style `shaping: off`) leaves the text pieces to Pillow and shapes only the emoji."""
    from .fonts import cmap

    cm = cmap(path)
    feats = _feats(features, tabular)
    glyphs: list[Glyph] = []
    pen = 0.0
    last = None
    for a, b, emo, rtl in visual_runs(text, rtl_base, lambda o: o in cm):
        seg = text[a:b]
        if emo:
            items = _emoji_items(seg, px)
        elif HB is not None and hb_text:
            items = _text_items(seg, path, px, wght, wdth, opsz, rtl, feats, tabular)
        else:
            vis = bidi.visual(seg, "rtl") if rtl else seg
            items = [(0, 0.0, 0.0, _pil_width(pil_key, vis, tabular), 0, 1.0, vis)]
        for gid, dx, dy, adv, cl, sc, chars in items:
            cluster = a + cl
            if last is not None and cluster != last and track:
                pen += track
            glyphs.append(Glyph(gid, pen + dx, dy, adv, cluster, emo, sc, chars))
            pen += adv
            last = cluster
    gs = tuple(glyphs)
    return Run(gs, pen, _ink(gs, path, wght, wdth, opsz, pil_key), path, wght, wdth, opsz, pil_key, HB is not None and hb_text)


def _text_items(seg, path, px, wght, wdth, opsz, rtl, feats, tabular):
    s = px / _hb_face(path).upem
    infos, pos = _shape_hb(_hb_font(path, wght, wdth, opsz), seg, rtl, feats)
    cell = _digit_cell(path, px, wght, wdth, opsz, tuple(sorted(feats.items()))) if tabular else 0.0
    out = []
    for inf, p in zip(infos, pos, strict=True):
        adv, dx = p.x_advance * s, p.x_offset * s
        if tabular and seg[inf.cluster].isdigit():
            dx += (cell - adv) / 2
            adv = cell
        out.append((inf.codepoint, dx, -p.y_offset * s, adv, inf.cluster, s, ""))
    return out


def _emoji_items(seg, px):
    if HB is not None:
        path = emoji_path()
        s = px * EMOJI_EM / _hb_face(path).upem
        infos, pos = _shape_hb(_hb_font(path, 400, 100, 0.0), seg, False, {})
        return [(inf.codepoint, p.x_offset * s, -p.y_offset * s, p.x_advance * s, inf.cluster, s, "") for inf, p in zip(infos, pos, strict=True)]
    # Pillow fallback: one bitmap for the cluster's first pictograph (sequences are not formed), a flag's two letters
    s = px * EMOJI_EM / 2048
    first = seg[:2] if _is_ri(ord(seg[0])) else next((c for c in seg if not _joiner(ord(c)) and ord(c) != ZWJ), seg[0])
    return [(0, 0.0, 0.0, EMOJI_BOX[3] * s, 0, s, first)]


def _pil_width(pil_key, seg: str, tabular: bool) -> float:
    from .runs import width

    return width(pil_face(pil_key), seg, 0.0, tabular)


@lru_cache(maxsize=256)
def pil_face(pil_key) -> ImageFont.FreeTypeFont:
    from .fonts import _face

    return _face(*pil_key)


def _ink(glyphs, path, wght, wdth, opsz, pil_key) -> tuple[float, float, float, float]:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for g in glyphs:
        if g.emoji:
            w, h, top, _ = EMOJI_BOX
            x0, y0, x1, y1 = g.x, g.y - top * g.scale, g.x + w * g.scale, g.y + (h - top) * g.scale
        elif g.text:
            bb = pil_face(pil_key).getbbox(g.text, anchor="ls")
            x0, y0, x1, y1 = g.x + bb[0], g.y + bb[1], g.x + bb[2], g.y + bb[3]
        else:
            e = _hb_font(path, wght, wdth, opsz).get_glyph_extents(g.gid)
            if e is None or (e.width == 0 and e.height == 0):
                continue
            x0 = g.x + e.x_bearing * g.scale
            y0 = g.y - e.y_bearing * g.scale
            x1, y1 = x0 + e.width * g.scale, y0 - e.height * g.scale
        xs0.append(min(x0, x1))
        xs1.append(max(x0, x1))
        ys0.append(min(y0, y1))
        ys1.append(max(y0, y1))
    if not xs0:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs0), min(ys0), max(xs1), max(ys1))


# ------------------------------------------------------------------ drawing
@lru_cache(maxsize=4096)
def mask(run: Run, frac: float, letter: int | None = None) -> tuple[Image.Image | None, int, int]:
    """Coverage (L) of the run's outline glyphs rendered at a sub-pixel x offset `frac`, and where its top-left
    pixel sits from the origin on the baseline. `letter` keeps only the cluster that starts at that character."""
    gs = [g for g in run.glyphs if not g.emoji and not g.text and (letter is None or g.cluster == letter)]
    if not gs or HB is None:
        return None, 0, 0
    f = _hb_font(run.path, run.wght, run.wdth, run.opsz)
    rd = HB.RasterDraw()
    for g in gs:
        rd.transform = (g.scale, 0.0, 0.0, g.scale, g.x + frac, -g.y)
        rd.draw_glyph(f, g.gid)
    img = rd.render()
    if img is None:
        return None, 0, 0
    e = img.extents
    if e.width <= 0 or e.height <= 0:
        return None, 0, 0
    a = np.frombuffer(img.buffer, np.uint8).reshape(e.height, e.stride)[:, : e.width][::-1]
    # extents are pixels with y up: x_origin is the left column, y_origin the bottom row
    return Image.fromarray(np.ascontiguousarray(a), "L"), int(e.x_origin), -int(e.y_origin) - int(e.height)


def stroke_mask(m: Image.Image, r: int) -> Image.Image:
    """The coverage grown by r px with a round brush (what Pillow's stroke_width does around a glyph), padded by r."""
    a = np.asarray(m)
    h, w = a.shape
    out = np.zeros((h + 2 * r, w + 2 * r), np.uint8)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + r:
                v = out[r + dy:r + dy + h, r + dx:r + dx + w]
                np.maximum(v, a, out=v)
    return Image.fromarray(out, "L")


@lru_cache(maxsize=2048)
def stroked(run: Run, frac: float, letter: int | None, r: int) -> tuple[Image.Image | None, int, int]:
    m, x, y = mask(run, frac, letter)
    if m is None or r <= 0:
        return m, x, y
    return stroke_mask(m, r), x - r, y - r


@lru_cache(maxsize=1024)
def emoji_image(gid: int, chars: str, w: int, h: int) -> Image.Image:
    """One emoji's bitmap (RGBA) at w x h px."""
    if HB is not None and not chars:
        png = _hb_font(emoji_path(), 400, 100, 0.0).get_glyph_color_png(gid).data
        im = Image.open(io.BytesIO(png)).convert("RGBA")
    else:
        f = ImageFont.truetype(emoji_path(), EMOJI_PPEM)
        im = Image.new("RGBA", (180, 160), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((0, 0), chars, font=f, embedded_color=True)
        bb = im.getbbox()
        im = im.crop(bb) if bb else im
    return im.resize((max(1, w), max(1, h)), Image.LANCZOS)


def draw(lay: Image.Image, run: Run, x: float, base: float, fill: tuple, stroke: int = 0, scol: tuple = (0, 0, 0, 255),
         letter: int | None = None, alpha: float = 1.0) -> None:
    """Draw a run onto an RGBA layer with its origin at (x, base): the stroke under the fill, then emoji on top.
    `alpha` scales the emoji (the text colours carry their own alpha)."""
    from .render import _paste_clip

    ix = int(np.floor(x))
    frac = round((x - ix) * 4) / 4.0
    by = int(round(base))
    layers = []
    if stroke > 0 and scol[3] > 0:
        layers.append((stroked(run, frac, letter, stroke), scol))
    layers.append((mask(run, frac, letter), fill))
    for (m, mx, my), col in layers:
        if m is None or col[3] <= 0:
            continue
        a = np.asarray(m, np.float32) * (col[3] / 255.0)
        solid = Image.new("RGBA", m.size, col[:3] + (0,))
        solid.putalpha(Image.fromarray(a.clip(0, 255).astype(np.uint8), "L"))
        _paste_clip(lay, solid, ix + mx, by + my)
    for g in run.glyphs:
        if letter is not None and g.cluster != letter:
            continue
        if g.text and not g.emoji:
            ImageDraw.Draw(lay).text((x + g.x, base + g.y), g.text, font=pil_face(run.pil_key), fill=fill, anchor="ls",
                                     stroke_width=stroke, stroke_fill=scol)
        elif g.emoji and alpha > 0.004:
            w, h, top, _ = EMOJI_BOX
            im = emoji_image(g.gid, g.text, int(round(w * g.scale)), int(round(h * g.scale)))
            if alpha < 0.999:
                im = im.copy()
                im.putalpha(Image.fromarray((np.asarray(im.split()[3], np.float32) * alpha).astype(np.uint8), "L"))
            _paste_clip(lay, im, int(round(x + g.x)), int(round(base + g.y - top * g.scale)))
