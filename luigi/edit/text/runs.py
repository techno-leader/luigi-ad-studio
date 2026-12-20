"""Mixed runs: one line of text in which each word can have its own family, weight, italic, size, colour, tracking
and case, set on a shared baseline, with balanced line breaks, right-to-left lines, and per-face metrics (x-height,
cap height, stem width) that drawn strokes need.

Text comes as markup or as spans:

    "Promises without [proof]{voice}"                       markup: [words]{style name}
    [{"text": "Promises without"}, {"text": "proof", "style": "voice"}]

Styles are dicts merged over a base style; sizes are px on a 1080-wide canvas (scaled by k at render time):

    {"family": "Open Sans", "weight": 600, "italic": false, "size": 64, "colour": "#FFFFFF", "tracking": 0,
     "case": "as_is", "width": 100, "stroke": 0, "stroke_colour": "#000000", "role": "statement", "scale": 1.0,
     "opacity": 1.0, "fill": "solid"}

`scale` sizes a style relative to the base (the italic payoff word at 1.08 so its x-height matches the sans).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contract import CapabilityError
from . import bidi, rules, shaping
from .fonts import Library, Spec, cmap

BASE_STYLE = {"family": "Open Sans", "weight": 600, "italic": False, "size": 64, "colour": "#FFFFFF", "tracking": 0, "case": "as_is",
              "width": 100, "stroke": 0, "stroke_colour": "#000000", "role": "statement", "scale": 1.0, "opacity": 1.0, "fill": "solid", "morph_weight": 0,
              "legible": True, "figures": "auto", "shaping": "auto", "features": {}, "text_role": None}
STYLE_KEYS = set(BASE_STYLE)
REF_W = 1080.0
ISOLATES = {c: None for c in (0x2066, 0x2067, 0x2068, 0x2069, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E)}
MARKUP = re.compile(r"\[([^\]]+)\]\{([A-Za-z0-9_]+)\}")


def hexrgba(c, a: int = 255) -> tuple[int, int, int, int]:
    if isinstance(c, (list, tuple)):
        v = [int(x) for x in c]
        return tuple(v[:3]) + ((v[3],) if len(v) > 3 else (a,))
    s = str(c).lstrip("#")
    if len(s) not in (6, 8) or any(ch not in "0123456789abcdefABCDEF" for ch in s):
        raise CapabilityError(f"type: colour {c!r} is not #RRGGBB or #RRGGBBAA")
    v = [int(s[i:i + 2], 16) for i in range(0, len(s), 2)]
    return tuple(v[:3]) + ((v[3],) if len(v) > 3 else (a,))


def style_of(base: dict, over: dict | None) -> dict:
    st = dict(BASE_STYLE)
    st.update(base or {})
    if over:
        bad = set(over) - STYLE_KEYS
        if bad:
            raise CapabilityError(f"type: unknown style key(s) {', '.join(sorted(bad))} (known: {', '.join(sorted(STYLE_KEYS))})")
        st.update(over)
    return st


def spans_of(text, styles: dict) -> list[dict]:
    """Markup string or span list -> spans [{"text", "style": dict-name-or-None}] (newlines kept as their own span)."""
    if isinstance(text, list):
        out = []
        for sp in text:
            if not isinstance(sp, dict) or "text" not in sp:
                raise CapabilityError("type: a span is {text, style?}")
            out.append({"text": str(sp["text"]), "style": sp.get("style")})
        return out
    s = str(text)
    out, pos = [], 0
    for m in MARKUP.finditer(s):
        if m.start() > pos:
            out.append({"text": s[pos:m.start()], "style": None})
        if m.group(2) not in styles:
            raise CapabilityError(f"type: markup style {m.group(2)!r} is not defined (styles: {', '.join(sorted(styles)) or 'none'})")
        out.append({"text": m.group(1), "style": m.group(2)})
        pos = m.end()
    if pos < len(s):
        out.append({"text": s[pos:], "style": None})
    return out


def cased(text: str, case: str) -> str:
    if case == "upper":
        return text.upper()
    if case == "lower":
        return text.lower()
    if case == "title":
        return text.title()
    if case == "sentence":  # the first letter up, the rest as written (words_of applies it to a paragraph's first word only)
        return text[:1].upper() + text[1:]
    return text


@dataclass
class Word:
    text: str  # logical, cased
    vis: str  # visual order (right-to-left words reversed)
    style: dict
    spec: Spec
    px: int
    font: ImageFont.FreeTypeFont
    w: float = 0.0
    slot: float = 0.0  # width reserved in the line (>= w when a weight morph would change it)
    x: float = 0.0
    base: float = 0.0  # baseline y
    line: int = 0
    index: int = 0  # logical index in the element
    meta: dict = field(default_factory=dict)  # times, emphasis, marks
    run: shaping.Run | None = None  # shaped glyphs (HarfBuzz, or the Pillow fallback for a word with emoji)

    @property
    def rtl(self) -> bool:
        return bidi.has_rtl(self.text)


@dataclass
class Block:
    words: list[Word]
    lines: list[dict]  # {"base", "x0", "x1", "asc", "desc", "words": [indices]}
    w: float
    h: float
    rtl: bool


class Typesetter:
    """Lays out spans for one canvas scale (k = canvas width / 1080)."""

    def __init__(self, lib: Library, k: float, styles: dict | None = None, base: dict | None = None, canvas_k: float | None = None):
        """`canvas_k` is the real canvas scale when k is a shrink step (k * 0.85): the text rules' size ranges are
        held against the canvas, so a shrink stops at the role's minimum."""
        self.lib, self.k = lib, k
        self.canvas_k = k if canvas_k is None else canvas_k
        self.base = style_of(base or {}, None)
        # a markup style that brings its own family but no role is an emphasis voice (the italic serif payoff word):
        # it keeps its face under the text rules, as the page's roles govern whole lines, not one marked word
        self.styles = {name: style_of(self.base, {"role": "voice", **st} if "family" in st and not ({"role", "text_role"} & set(st)) else st)
                       for name, st in (styles or {}).items()}

    def resolve(self, name) -> dict:
        if name is None:
            return self.base
        if isinstance(name, dict):
            return style_of(self.base, name)
        if name not in self.styles:
            raise CapabilityError(f"type: style {name!r} is not defined")
        return self.styles[name]

    def spec(self, st: dict) -> Spec:
        st = {**BASE_STYLE, **st}
        return Spec(str(st["family"]), int(st["weight"]), bool(st["italic"]), int(st["width"]))

    def px(self, st: dict) -> int:
        st = {**BASE_STYLE, **st}
        px = float(st["size"]) * float(st["scale"]) * self.k
        return max(6, round(rules.clamp_px(st, px, REF_W * self.canvas_k)))

    def font(self, st: dict, weight: int | None = None) -> ImageFont.FreeTypeFont:
        sp = self.spec(st)
        if weight is not None:
            sp = Spec(sp.family, int(weight), sp.italic, sp.width)
        return self.lib.face(sp, self.px(st))

    def word(self, text: str, st: dict, check: str = "") -> Word:
        st = rules.govern({**BASE_STYLE, **st}, self.lib.has, bidi.has_rtl(text))
        t = cased(text, st["case"]).translate(ISOLATES)  # isolates mark intent; the resolver keeps number groups LTR itself
        if st.get("legible", True):
            st["weight"] = self.legible_weight(st, bidi.has_rtl(t))
        emo = self.emoji_in(t, st)
        self.lib.require("".join(c for i, c in enumerate(t) if i not in emo) if emo else t, self.spec(st), check or t)
        if emo:
            self.lib.used.add(shaping.EMOJI_FAMILY)
        f = self.font(st)
        vis = bidi.visual(t, "rtl") if bidi.has_rtl(t) else t
        tab = st.get("figures") == "tabular"
        run = self.run(t, st)
        w = run.width if run is not None else width(f, vis, self.track_px(st, f), tab)
        slot = w
        morph = int(st.get("morph_weight") or 0)
        if morph:
            mr = self.run(t, st, morph)
            slot = max(w, mr.width if mr is not None else width(self.font(st, morph), vis, self.track_px(st, f), tab))
        return Word(text=t, vis=vis, style=st, spec=self.spec(st), px=self.px(st), font=f, w=w, slot=slot, run=run)

    def emoji_in(self, text: str, st: dict) -> set[int]:
        """Indices of the characters drawn from the colour emoji font (none when the font is not installed)."""
        if not shaping.emoji_path() or text.isascii():
            return set()
        cm = cmap(self.lib.path(self.spec(st))[0])
        return shaping.emoji_chars(text, lambda o: o in cm)

    def run(self, text: str, st: dict, weight: int | None = None) -> shaping.Run | None:
        """The word shaped by HarfBuzz (style `shaping: auto`, uharfbuzz installed), or by the Pillow fallback when it
        has emoji; None when Pillow draws it as one string (shaping off or unavailable, no emoji)."""
        st = {**BASE_STYLE, **st}
        hb_on = shaping.available() and st.get("shaping", "auto") != "off"
        if not hb_on and not self.emoji_in(text, st):
            return None
        sp = self.spec(st)
        if weight is not None:
            sp = Spec(sp.family, int(weight), sp.italic, sp.width)
        path = self.lib.path(sp)[0]
        px = self.px(st)
        wght, wdth = int(round(sp.weight / 10.0) * 10), int(sp.width)
        feats = tuple(sorted((st.get("features") or {}).items()))
        return shaping.shape(text, path, px, wght, wdth, px * 0.75, bidi.has_rtl(text), float(st.get("tracking", 0)) / 1000.0 * px,
                             st.get("figures") == "tabular", feats, (path, px, wght, wdth), hb_on)

    def legible_weight(self, st: dict, rtl: bool = False) -> int:
        """The weight nearest the asked one whose stem / cap height sits in the readable band for its size: text whose
        cap height is under 2% of the frame needs at least 0.13 (thin strokes break up on video), up to 5% at least
        0.11, display sizes 0.09; no text heavier than 0.27; Hebrew under 5% stays within 0.14 to 0.21 (its letters are
        denser: light Hebrew breaks up on video and bold Hebrew closes up). Variable families move in steps of 25; static brand files take the nearest file."""
        sp = self.spec(st)
        px = self.px(st)
        path = self.lib.path(sp)[0]
        cap_frac = px * _cap_em(path) / (1920.0 * self.k)
        lo = 0.13 if cap_frac < 0.02 else 0.11 if cap_frac < 0.05 else 0.09
        if rtl and cap_frac < 0.05:
            lo, hi = max(lo, 0.14), 0.21
        else:
            hi = 0.27
        if st.get("role") == "number":
            hi = 1.0
        w0 = int(st["weight"])
        r = stem_ratio(path, w0, int(sp.width), rtl)
        if lo <= r <= hi:
            return w0
        step = 25 if r < lo else -25
        w = w0
        for _ in range(28):
            w += step
            if not 100 <= w <= 900:
                break
            r = stem_ratio(path, w, int(sp.width), rtl)
            if (step > 0 and r >= lo) or (step < 0 and r <= hi):
                return w
        return max(100, min(900, w - step)) if not 100 <= w <= 900 else w

    def track_px(self, st: dict, f) -> float:
        return float(st.get("tracking", 0)) / 1000.0 * f.size

    def words_of(self, spans: list[dict]) -> list[list[Word]]:
        """Spans -> paragraphs (split on newlines) of words."""
        paras: list[list[Word]] = [[]]
        for sp in spans:
            st = self.resolve(sp["style"])
            parts = re.split(r"(\n)", sp["text"])
            for part in parts:
                if part == "\n":
                    paras.append([])
                    continue
                for tok in re.split(r"[ \t\r\f\v]+", part):  # a no-break space keeps "30 %" and "1299 Kč" together
                    if not tok:
                        continue
                    st_w = st
                    if paras[-1] and rules.govern(st, self.lib.has).get("case") == "sentence":
                        st_w = dict(st, case="sentence_rest")  # sentence case: only a paragraph's first word goes up
                    paras[-1].append(self.word(tok, st_w))
        return [p for p in paras if p] or [[]]

    def layout(self, spans, maxw: float, align: str = "center", line_height: float = 1.12, max_lines: int = 3,
               lines: list[list[int]] | None = None, direction: str = "auto") -> Block:
        """Words into lines inside maxw (px), balanced, then placed on baselines. `lines` forces the breaks (lists of
        word indices). Origin is the block's top-left; x runs 0..maxw."""
        if spans and isinstance(spans[0], Word):
            paras = [list(spans)]
        else:
            paras = self.words_of(spans_of(spans, self.styles))
        allw = [w for p in paras for w in p]
        for i, w in enumerate(allw):
            w.index = i
        rtl = direction == "rtl" or (direction == "auto" and any(w.rtl for w in allw))
        groups: list[list[int]] = []
        if lines is not None:
            groups = [list(g) for g in lines]
        else:
            i0 = 0
            for p in paras:
                idx = list(range(i0, i0 + len(p)))
                i0 += len(p)
                groups += break_lines([allw[i].slot for i in idx], [space_w(allw[i]) for i in idx], maxw, max_lines, idx)
        out_lines = []
        y = 0.0
        for li, g in enumerate(groups):
            ws = [allw[i] for i in g]
            if not ws:
                continue
            asc = max(w.font.getmetrics()[0] for w in ws)
            desc = max(w.font.getmetrics()[1] for w in ws)
            size = max(w.px for w in ws)
            if li == 0:
                y = asc
            else:
                y += max(size * line_height, out_lines[-1]["desc"] + asc * 0.9)
            order = g
            if rtl or any(w.rtl for w in ws):
                vw = bidi.visual_words([w.text for w in ws], "rtl" if rtl else None)
                order = [g[j] for j, _ in vw]
            x = 0.0
            for n, i in enumerate(order):
                w = allw[i]
                if n:
                    x += space_w(allw[order[n - 1]])
                w.x, w.base, w.line = x + (w.slot - w.w) / 2, y, li
                x += w.slot
            lw = x
            a = align
            if a == "start":
                a = "right" if rtl else "left"
            elif a == "end":
                a = "left" if rtl else "right"
            shift = {"left": 0.0, "center": (maxw - lw) / 2, "right": maxw - lw}.get(a, (maxw - lw) / 2)
            for i in g:
                allw[i].x += shift
            out_lines.append({"base": y, "x0": shift, "x1": shift + lw, "asc": asc, "desc": desc, "words": list(order)})
        h = (out_lines[-1]["base"] + out_lines[-1]["desc"]) if out_lines else 0.0
        wmax = max((ln["x1"] - ln["x0"] for ln in out_lines), default=0.0)
        return Block(words=allw, lines=out_lines, w=wmax, h=h, rtl=rtl)


def digit_cell(f) -> float:
    """The widest digit's advance: tabular figures sit centred in cells of this width, so numbers that change
    (prices, counts, timers) and columns of numbers do not shift. Pillow without raqm cannot switch the font's own
    tnum feature on, so the cells are set here (the HarfBuzz path in shaping.py turns tnum on and centres in the same way)."""
    return max(f.getlength(d) for d in "0123456789")


def advances(f, text: str, track: float = 0.0, tabular: bool = False) -> list[float]:
    """Per-character x positions (start of each character) and the total, for tracked or tabular setting."""
    xs, x = [], 0.0
    cell = digit_cell(f) if tabular else 0.0
    for i, ch in enumerate(text):
        xs.append(x)
        adv = cell if (tabular and ch.isdigit()) else f.getlength(ch) if (tabular or track) else 0.0
        x += adv + (track if i + 1 < len(text) else 0.0)
    xs.append(x)
    return xs


def width(f, text: str, track: float = 0.0, tabular: bool = False) -> float:
    if tabular and any(ch.isdigit() for ch in text):
        return advances(f, text, track, True)[-1]
    return f.getlength(text) + track * max(0, len(text) - 1)


def space_w(w: Word) -> float:
    return w.font.getlength(" ") + (float(w.style["tracking"]) / 1000.0 * w.font.size if w.style["tracking"] else 0.0)


def break_lines(widths: list[float], spaces: list[float], maxw: float, max_lines: int, idx: list[int]) -> list[list[int]]:
    """Balanced breaks: the fewest lines that fit, then the split that minimises the widest line. Falls back to greedy
    when more than three lines are needed."""
    n = len(widths)
    if n == 0:
        return []

    def w(a, b):
        return sum(widths[a:b]) + sum(spaces[a:b - 1])

    if w(0, n) <= maxw or n == 1:
        return [idx]
    best = None
    if max_lines >= 2:
        for i in range(1, n):
            c = max(w(0, i), w(i, n))
            if c <= maxw and (best is None or c < best[0] - 0.5 or (abs(c - best[0]) <= 0.5 and w(0, i) >= w(i, n))):
                best = (c, [idx[:i], idx[i:]])
    if best is None and max_lines >= 3:
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                c = max(w(0, i), w(i, j), w(j, n))
                if c <= maxw and (best is None or c < best[0]):
                    best = (c, [idx[:i], idx[i:j], idx[j:]])
    if best is not None:
        return best[1]
    out, cur, cw = [], [], 0.0
    for i in range(n):
        add = widths[i] + (spaces[i - 1] if cur else 0)
        if cur and cw + add > maxw:
            out.append([idx[j] for j in cur])
            cur, cw = [], 0.0
            add = widths[i]
        cur.append(i)
        cw += add
    if cur:
        out.append([idx[j] for j in cur])
    return out


@lru_cache(maxsize=4096)
def stem_ratio(path: str, weight: int, width: int = 100, rtl: bool = False) -> float:
    """Stem width / cap height of a face at a weight, measured at 240 px (Hebrew faces measured on vav and he)."""
    from .fonts import _face

    f = _face(path, 240, int(round(weight / 5.0) * 5), int(width))
    probe, capc = ("ו", "ה") if rtl else ("l", "H")
    bc = f.getbbox(capc, anchor="ls")
    cap = max(1.0, -float(bc[1]))
    bb = f.getbbox(probe, anchor="ls")
    im = Image.new("L", (int(bb[2] - bb[0]) + 8, int(bb[3] - bb[1]) + 8), 0)
    ImageDraw.Draw(im).text((4 - bb[0], 4 - bb[1]), probe, font=f, fill=255, anchor="ls")
    a = np.asarray(im)
    row = a[min(a.shape[0] - 1, max(0, int(4 - bb[1] - cap * 0.35)))]
    return float((row > 127).sum()) / cap


@lru_cache(maxsize=64)
def _cap_em(path: str) -> float:
    from .fonts import _face

    f = _face(path, 200, 400, 100)
    return max(1.0, -float(f.getbbox("H", anchor="ls")[1])) / 200.0


# ---------------------------------------------------------------- face metrics for strokes
@lru_cache(maxsize=256)
def _metrics(font_key: tuple, probe_x: str, probe_cap: str) -> tuple[float, float, float]:
    f = _FONTS[font_key]
    bx = f.getbbox(probe_x, anchor="ls")
    bc = f.getbbox(probe_cap, anchor="ls")
    xh = max(1.0, -float(bx[1]))
    cap = max(1.0, -float(bc[1]))
    # stem: the ink width of a vertical stroke ('l', or the Hebrew vav) at half the x-height
    probe = "l" if probe_x == "x" else "ו"
    bb = f.getbbox(probe, anchor="ls")
    wpx, hpx = int(bb[2] - bb[0]) + 8, int(bb[3] - bb[1]) + 8
    im = Image.new("L", (max(4, wpx), max(4, hpx)), 0)
    ImageDraw.Draw(im).text((4 - bb[0], 4 - bb[1]), probe, font=f, fill=255, anchor="ls")
    row = np.asarray(im)[int(4 - bb[1] - xh / 2)] if 0 <= int(4 - bb[1] - xh / 2) < im.height else np.asarray(im)[im.height // 2]
    stem = float((row > 127).sum()) or max(1.0, f.size * 0.08)
    return xh, cap, stem


_FONTS: dict = {}


def metrics(w: Word) -> tuple[float, float, float]:
    """(x-height, cap height, stem width) in px for the word's face (Hebrew words use the Hebrew letter heights)."""
    key = (id(w.font), w.font.size)
    _FONTS[key] = w.font
    if w.rtl:
        return _metrics(key, "ש", "ה")
    return _metrics(key, "x", "H")


def ink_box(w: Word) -> tuple[float, float, float, float]:
    """The word's ink box in block coordinates (x0, y0, x1, y1)."""
    if w.run is not None:
        s = int(w.style.get("stroke", 0) or 0)
        x0, y0, x1, y1 = w.run.ink
        return w.x + x0 - s, w.base + y0 - s, w.x + x1 + s, w.base + y1 + s
    track = float(w.style["tracking"]) / 1000.0 * w.font.size
    if track or (w.style.get("figures") == "tabular" and any(c.isdigit() for c in w.vis)):
        x0, x1 = w.x, w.x + w.w
        bb = w.font.getbbox(w.vis, anchor="ls")
        return x0 + bb[0], w.base + bb[1], x1, w.base + bb[3]
    bb = w.font.getbbox(w.vis, anchor="ls", stroke_width=int(w.style.get("stroke", 0) or 0))
    return w.x + bb[0], w.base + bb[1], w.x + bb[2], w.base + bb[3]
