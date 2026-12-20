"""type: captions and titles for vertical ads, burned in and as a transparent ProRes 4444 layer for the editor.

TikTok-style karaoke captions from the P1 transcript's word times: words grouped into short pages. By default
(`sentences: timing`) the breaks come from the word times alone, never the ASR's punctuation or capitals (Whisper on
CUDA can return a line with neither), so a clip pages and cases the same on every machine: runs split at cuts and
pauses, then the breaks inside a run chosen together (pages near four words, at the speaker's longest pauses, not on a
weak word such as "and" or "my"); `case: auto` lower-cases all but I and names and capitalises each page.
`sentences: punctuation` keeps the v1 rule (a sentence end, a pause, too many words or too wide starts a new page), each page broken into balanced lines, the word being spoken
highlighted (a colour or a box behind it, with a small pop), chosen keywords set in an accent colour. `breaks`
(the cuts) always end a page, so a caption never runs across a change of speaker. Optional titles
(a call to action as a pill or plain type) for a time range.

Where type may sit comes from safezones.json, per placement (tiktok, reels, shorts, all_916 = safe on all three, and
meta_feed_45). Every rendered frame's type box is measured against the placement's safe rectangle, and against the
other placements of the same aspect for information.

Fonts are the bundled OFL families only (luigi/assets/fonts, each with its OFL text); each one used is checked in the
licence registry like a model. Colour emoji (P9 text engine) come from the bundled Noto Color Emoji (OFL); `emoji` maps
caption words to the emoji set after them.

Outputs: overlay.mov (ProRes 4444, straight alpha, the source's size and rate), burned.mp4 (H.264 with the source
audio), captions.srt, captions.json (pages, lines, words, boxes), safe.json, strip.jpg.

P9 (1.2, luigi/edit/text): `preset` names a caption style (karaoke sub-styles, quiet dim-to-white, weight-only,
Hormozi variants, serif editorial and tracked caps, friend voice, the Kapwing set the atlas keeps; no default), drawn
with mixed runs, Open Sans / Assistant / a serif voice (Newsreader stands in for Larken; brand fonts by path with a
licence entry in `fonts`) and the motion model. `elements` are ad text blocks (line, hook, rating, offer, claim,
callout, counter) with marks (strike, replace, underline, highlight, circle, morph, outline, reveal). `motion` sets the
film's one entrance and one exit. `captions` on | off | auto (auto hands off to an element that already says the words)
and `quiet` ranges decide when not to caption. Every run of text is checked against its font's cmap (a missing glyph
fails the render), Hebrew lines are laid out right to left, and `lint` (warn | fail | off) reports the house library
faults. `width` renders at another width than the source (1440 for ad exports). With no preset and no elements the
P5 renderer runs as before.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ...media import ffmpeg
from ...media.typekit import BUILTIN, builtin_dir
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..text import blocks as TB
from ..text import captions as TC
from ..text import lints as TL
from ..text import motion as TM
from ..text import place as TP
from ..text import render as TR
from ..text import rules as TX
from ..text import scene as SC
from ..text.fonts import Library
from ..text.runs import Typesetter
from ..videoio import Writer, cover

FAMILY = {"Montserrat": "Montserrat", "Montserrat-Italic": "Montserrat", "Inter": "Inter", "PlayfairDisplay": "Playfair Display",
          "PlayfairDisplay-Italic": "Playfair Display", "BebasNeue-Regular": "Bebas Neue", "Fredoka": "Fredoka", "Caveat": "Caveat"}
SENT_END = re.compile(r"[.!?]+[\"')\]]*$")
CLAUSE_END = re.compile(r"[,;:]+[\"')\]]*$")


@lru_cache(maxsize=1)
def zones() -> dict:
    return json.loads(resources.files("luigi.edit").joinpath("safezones.json").read_text(encoding="utf-8"))["placements"]


def safe_rect(placement: str) -> tuple[int, int, int, int, int, int]:
    """(W, H, x0, y0, x1, y1) of the placement's safe rectangle."""
    z = zones()[placement]
    w, h = z["size"]
    return w, h, z["left"], z["top"], w - z["right"], h - z["bottom"]


def scaled_rect(placement: str, w: int, h: int) -> tuple[int, int, int, int]:
    """The placement's safe rectangle scaled to a canvas of w x h (same aspect, other resolution)."""
    zw, zh, x0, y0, x1, y1 = safe_rect(placement)
    sx, sy = w / zw, h / zh
    return round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)


def family(role: str) -> str:
    name = BUILTIN.get(role, BUILTIN["body"])[0]
    stem = name.split("[")[0].replace(".ttf", "")
    return FAMILY.get(stem, stem)


def hexrgb(c, a: int = 255) -> tuple[int, int, int, int]:
    if isinstance(c, (list, tuple)):
        v = [int(x) for x in c]
        return tuple(v[:3]) + ((v[3],) if len(v) > 3 else (a,))
    s = str(c).lstrip("#")
    if len(s) not in (6, 8) or any(ch not in "0123456789abcdefABCDEF" for ch in s):
        raise CapabilityError(f"type: colour {c!r} is not #RRGGBB")
    v = [int(s[i:i + 2], 16) for i in range(0, len(s), 2)]
    return tuple(v[:3]) + ((v[3],) if len(v) > 3 else (a,))


class Face:
    """A bundled font at one size (variable weight set), with stroke-aware measuring."""

    def __init__(self, role: str, size: int, stroke: int):
        path, wght = BUILTIN.get(role, BUILTIN["body"])
        self.f = ImageFont.truetype(str(builtin_dir() / path), int(size))
        if wght:
            try:
                axes = self.f.get_variation_axes()
                vals = []
                for a in axes:
                    nm = a.get("name")
                    nm = (nm.decode() if isinstance(nm, bytes) else str(nm)).lower()
                    vals.append(max(a["minimum"], min(a["maximum"], wght)) if nm in ("weight", "wght") else a["default"])
                self.f.set_variation_by_axes(vals)
            except OSError:
                pass  # static font: keep it
        self.size, self.stroke = int(size), int(stroke)
        d = ImageDraw.Draw(Image.new("L", (1, 1)))
        self.d = d
        bb = d.textbbox((0, 0), "ÉHgjy", font=self.f, stroke_width=self.stroke)
        self.top, self.height = bb[1], bb[3] - bb[1]

    def width(self, text: str) -> float:
        return self.d.textlength(text, font=self.f) + 2 * self.stroke


def _words(p: dict, key: str) -> frozenset:
    """A caption word list of the cut's language (luigi/lang: caption_i_forms, caption_weak_end, caption_object_start)."""
    from ... import lang

    return frozenset(lang.words(p.get("lang"), key))


def clean(word: str, case: str, punct: str) -> str:
    w = str(word).strip()
    if punct == "strip":
        w = re.sub(r"[.,;:]+(?=[\"')\]]*$)", "", w)
    if case == "auto":
        return w  # paginate() sets the casing from the words around it
    if case == "upper":
        w = w.upper()
    elif case == "lower":
        w = w.lower()
    return w


def key(word: str) -> str:
    return re.sub(r"[^\w']+", "", str(word).lower())


def best_lines(widths: list[float], space: float, maxw: float, max_lines: int) -> list[list[int]] | None:
    """Split words into at most max_lines lines no wider than maxw, minimising the widest line (balanced). None if
    they do not fit."""
    n = len(widths)

    def w(a, b):
        return sum(widths[a:b]) + space * (b - a - 1)

    if w(0, n) <= maxw:
        return [list(range(n))]
    best, best_cost = None, None
    if max_lines >= 2:
        for i in range(1, n):
            a, b = w(0, i), w(i, n)
            if a <= maxw and b <= maxw:
                cost = max(a, b) + 0.02 * (a < b) * (b - a)  # prefer the top line the longer one on a tie
                if best_cost is None or cost < best_cost:
                    best, best_cost = [list(range(i)), list(range(i, n))], cost
    if best is None and max_lines >= 3:
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                ws = (w(0, i), w(i, j), w(j, n))
                if max(ws) <= maxw:
                    cost = max(ws)
                    if best_cost is None or cost < best_cost:
                        best, best_cost = [list(range(i)), list(range(i, j)), list(range(j, n))], cost
    return best


def paginate(words: list[dict], p: dict, face_for, maxw: float) -> list[dict]:
    """Group transcript words into caption pages. face_for(size) -> Face. Returns pages with lines and their size."""
    ws = []
    for w in words:
        t = clean(w.get("word", ""), p["case"], p["punctuation"])
        if not t:
            continue
        emo = emoji_for(w.get("word", ""), p.get("emoji") or {})
        if emo:
            t += "\u00a0" + emo  # a no-break space: the emoji stays with its word (one karaoke unit, never alone on a line)
        s, e = float(w["start"]), float(w["end"])
        if e <= s:
            e = s + 0.12
        ws.append({"text": t, "raw": str(w.get("word", "")).strip(), "start": s, "end": e, "name": bool(w.get("name")),
                   "emph": key(w.get("word", "")) in {key(k) for k in p["emphasis"]}})
    ws.sort(key=lambda x: x["start"])
    for i, w in enumerate(ws):
        w["starts"] = i == 0 or SENT_END.search(ws[i - 1]["raw"]) is not None
    if p["case"] == "auto":
        # ASR casing differs between machines (Whisper on CUDA can return none): lower-case every word except I and a
        # capital in mid-sentence (a name); each page's first word is capitalised below
        for i, w in enumerate(ws):
            k = w["text"].lower()
            after_end = i == 0 or SENT_END.search(ws[i - 1]["raw"]) is not None
            if w["name"]:                            # a brand or product name keeps the spelling the lexicon gives it
                continue
            if k in _words(p, "caption_i_forms"):
                w["text"] = "I" + w["text"][1:].lower()
            elif not (w["text"][:1].isupper() and not after_end and w["text"][1:2].islower()):
                w["text"] = w["text"].lower()
    if p["sentences"] == "timing":
        pages = paginate_timing(ws, p, face_for, maxw)
    else:
        pages = paginate_punctuation(ws, p, face_for, maxw)
    if p["case"] == "auto":
        for pg in pages:
            w0 = pg["words"][0]
            if w0.get("name") or (p.get("page_case", "page") == "sentence" and not w0.get("starts")):
                continue                             # a page that starts mid-sentence reads on from the last one: no capital
            t = w0["text"]
            w0["text"] = t[:1].upper() + t[1:]
    return layout(pages, p, face_for, maxw)


def _fits(group, size, p, face_for, maxw):
    f = face_for(size)
    return best_lines([f.width(x["text"]) for x in group], f.width(" ") - 2 * f.stroke, maxw, p["max_lines"])


def in_name(a: dict, b: dict) -> bool:
    """Two words of one name, as the transcript's name correction marked them (each word of a several-word name)."""
    return bool(a.get("name") and b.get("name")) and SENT_END.search(a.get("raw", "")) is None and not str(a.get("raw", "")).rstrip().endswith(",")


def _hard(prev: dict, w: dict, p: dict) -> bool:
    """A cut between the two words, or a pause long enough to end the page whatever else."""
    return any(prev["start"] < b <= w["start"] + 0.02 for b in p["breaks"]) or w["start"] - prev["end"] >= p["pause"]


def paginate_timing(ws: list[dict], p: dict, face_for, maxw: float) -> list[dict]:
    """Pages from timing and words alone, never from the ASR's punctuation, so a clip pages the same wherever it was
    transcribed. Runs are split at cuts and pauses; inside a run the page breaks are chosen together (dynamic
    programming): pages near 4 words, breaks where the speaker paused longest, no page ending on a weak word (and, the,
    my, to...), no one-word page unless the run is one word."""
    runs, cur = [], []
    for w in ws:
        if cur and _hard(cur[-1], w, p):
            runs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        runs.append(cur)
    target = min(4, int(p["max_words"]))
    pages = []
    for r in runs:
        n = len(r)
        best = [0.0] + [float("inf")] * n
        back = [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(max(0, j - int(p["max_words"])), j):
                grp = r[i:j]
                if len(grp) > 1 and sum(len(x["text"]) for x in grp) + len(grp) - 1 > p["max_chars"] * p["max_lines"]:
                    continue  # a single word longer than the limit is still a page of its own (else the whole run became one page)
                if _fits(grp, p["size"], p, face_for, maxw) is None and len(grp) > 1:
                    continue
                c = 0.6 * (len(grp) - target) ** 2
                if len(grp) == 1 and n > 1:
                    c += 6.0
                elif len(grp) == 2 and n > 2:
                    c += 2.0
                if i > 0 and grp[0]["text"].lower() in _words(p, "caption_object_start") and grp[0]["start"] - r[i - 1]["end"] < 0.12:
                    c += 2.0  # "apply / it": an object pronoun right after its verb stays with it
                if j < n:
                    c -= 20.0 * min(r[j]["start"] - r[j - 1]["end"], 0.4)  # break where the speaker paused
                    if in_name(r[j - 1], r[j]):
                        c += 50.0                    # a brand or product name is never split across two pages
                    if r[j - 1]["text"].lower() in _words(p, "caption_weak_end"):
                        c += 4.0
                if best[i] + c < best[j]:
                    best[j], back[j] = best[i] + c, i
        cuts, j = [], n
        while j > 0:
            cuts.append((back[j], j))
            j = back[j]
        pages += [{"words": r[a:b]} for a, b in reversed(cuts)]
    return pages


def paginate_punctuation(ws: list[dict], p: dict, face_for, maxw: float) -> list[dict]:
    """The P5 v1 rule: breaks at the ASR's sentence and clause punctuation, pauses, cuts and the word or width limit."""
    pages, cur = [], []

    def fits(group, size):
        f = face_for(size)
        return best_lines([f.width(x["text"]) for x in group], f.width(" ") - 2 * f.stroke, maxw, p["max_lines"])

    def close():
        if cur:
            pages.append({"words": list(cur)})
            cur.clear()

    for w in ws:
        if cur:
            prev = cur[-1]
            gap = w["start"] - prev["end"]
            hard = any(prev["start"] < b <= w["start"] + 0.02 for b in p["breaks"])  # a cut between the two words
            brk = (hard or gap >= p["pause"] or len(cur) >= p["max_words"] or SENT_END.search(prev["raw"]) is not None
                   or (CLAUSE_END.search(prev["raw"]) is not None and len(cur) >= 3)
                   or sum(len(x["text"]) for x in cur) + len(cur) + len(w["text"]) > p["max_chars"] * p["max_lines"]
                   or fits(cur + [w], p["size"]) is None)
            if brk and not hard and gap < p["pause"] and in_name(prev, w):
                # a brand or product name is never split across two pages: the name's first words move to the next page
                k = len(cur)
                while k > 0 and cur[k - 1].get("name") and (k == len(cur) or in_name(cur[k - 1], cur[k])):
                    k -= 1
                if 0 < k:
                    carry = cur[k:]
                    del cur[k:]
                    close()
                    cur.extend(carry)
                    brk = False
                elif fits(cur + [w], p["size"]) is not None:
                    brk = False
            if brk:
                close()
        cur.append(w)
    close()
    # a one-word page left over by the word or width limit joins the page before (never across a cut, a pause or a sentence end)
    merged: list[dict] = []
    for pg in pages:
        if merged and len(pg["words"]) == 1:
            prev, w = merged[-1]["words"], pg["words"][0]
            hard = any(prev[-1]["start"] < b <= w["start"] + 0.02 for b in p["breaks"])
            if (not hard and w["start"] - prev[-1]["end"] < p["pause"] and SENT_END.search(prev[-1]["raw"]) is None
                    and len(prev) <= p["max_words"] and fits(prev + [w], p["size"]) is not None):
                prev.append(w)
                continue
        merged.append(pg)
    return merged


def layout(pages: list[dict], p: dict, face_for, maxw: float) -> list[dict]:
    """Sizes, balanced lines and times for each page."""
    def fits(group, size):
        return _fits(group, size, p, face_for, maxw)

    # sizes and lines: a page that does not fit at the set size (one very long word) is set smaller, never under min_size
    for pg in pages:
        size = p["size"]
        lines = fits(pg["words"], size)
        while lines is None and size > p["min_size"]:
            size -= 2
            lines = fits(pg["words"], size)
        if lines is None:
            lines = [[i] for i in range(len(pg["words"]))][: p["max_lines"]] or [[0]]
            if sum(len(x) for x in lines) < len(pg["words"]):
                lines[-1] = list(range(lines[-1][0], len(pg["words"])))
        pg["size"], pg["lines"] = size, lines
    # times: a page shows from its first word to the next page (hold after the last word, never over the next page)
    for i, pg in enumerate(pages):
        pg["start"] = pg["words"][0]["start"]
        end = pg["words"][-1]["end"] + p["hold"]
        if i + 1 < len(pages):
            end = min(end, pages[i + 1]["words"][0]["start"])
        pg["end"] = max(end, min(pg["start"] + p["min_page"], pages[i + 1]["words"][0]["start"] if i + 1 < len(pages) else pg["start"] + p["min_page"]))
        cut = [b for b in p["breaks"] if b > pg["words"][-1]["start"]]
        if cut:  # the hold after the last word stops at the next cut: no caption over the next shot
            pg["end"] = min(pg["end"], max(min(cut), pg["words"][-1]["end"]))
    return pages


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


class Renderer:
    """Draws one frame of captions and titles on a transparent canvas; records the type box (without its shadow)."""

    def __init__(self, p: dict, w: int, h: int, rect: tuple[int, int, int, int]):
        self.p, self.w, self.h, self.rect = p, w, h, rect
        self.k = w / 1080.0  # sizes are set for a 1080-wide canvas
        self._faces: dict = {}
        self.col, self.hi, self.acc = hexrgb(p["colour"]), hexrgb(p["highlight"]), hexrgb(p["accent"])
        self.box_text = hexrgb(p["box_text"])
        self.stroke_col = hexrgb(p["stroke_colour"])

    def face(self, size: int, role: str | None = None) -> Face:
        role = role or self.p["font"]
        key = (role, size)
        if key not in self._faces:
            self._faces[key] = Face(role, max(8, round(size * self.k)), max(0, round(self.p["stroke"] * self.k)))
        return self._faces[key]

    def maxw(self) -> float:
        x0, _, x1, _ = self.rect
        return (x1 - x0) - 2 * self.p["pad"] * self.k

    def block_cx(self, frac: float, wid: float) -> float:
        """The middle of a block `wid` wide placed at `frac` of the safe zone's width (0.5: centred), kept inside it."""
        x0, _, x1, _ = self.rect
        return min(max(x0 + (x1 - x0) * frac, x0 + wid / 2), x1 - wid / 2) if wid < x1 - x0 else (x0 + x1) / 2

    def block_y(self, frac: float, hgt: float) -> float:
        _, y0, _, y1 = self.rect
        cy = y0 + (y1 - y0) * frac
        return min(max(cy - hgt / 2, y0), y1 - hgt)

    def page(self, im: Image.Image, pg: dict, t: float) -> tuple[int, int, int, int] | None:
        p = self.p
        f = self.face(pg["size"])
        sp = f.width(" ") - 2 * f.stroke
        lh = f.height * p["line_height"]
        hgt = lh * (len(pg["lines"]) - 1) + f.height
        x0, _, x1, _ = self.rect
        bw = max(sum(f.width(pg["words"][i]["text"]) for i in ln) + sp * (len(ln) - 1) for ln in pg["lines"])
        cx = self.block_cx(float(pg.get("x", 0.5)), bw)   # centred unless the caption pass moved it aside, off a face
        e = ease((t - pg["start"]) / max(p["enter"], 1e-3))
        y = min(self.block_y(float(pg.get("y", p["y"])), hgt) + (1 - e) * 12 * self.k, self.rect[3] - hgt)   # the entrance stays inside the safe zone
        active = None
        for i, w in enumerate(pg["words"]):
            if w["start"] <= t + 1e-6:
                active = i
        if p["style"] == "plain":
            active = None
        m = int(30 * self.k)
        lay = Image.new("RGBA", (int(self.maxw() + 4 * m), int(hgt + 2 * m + 20 * self.k)), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        ox, oy = cx - lay.width / 2, y - m
        boxes = []
        for li, line in enumerate(pg["lines"]):
            widths = [f.width(pg["words"][i]["text"]) for i in line]
            lw = sum(widths) + sp * (len(line) - 1)
            x = lay.width / 2 - lw / 2
            ly = m + li * lh
            for i, ww in zip(line, widths, strict=True):
                boxes.append((i, x, ly, ww))
                x += ww + sp
        # active word box first (under the text)
        pop = 1.0
        if active is not None:
            aw = pg["words"][active]
            pop = 1 + (p["pop"] - 1) * max(0.0, 1 - abs((t - aw["start"]) / max(p["pop_s"], 1e-3) - 1))
            # the popped word (and its box) stays inside the safe zone: a long word on a full line pops less or not at all
            line_of = next((ln for ln in pg["lines"] if active in ln), [active])
            lw_a = sum(f.width(pg["words"][i]["text"]) for i in line_of) + sp * (len(line_of) - 1)
            ww_a = max(f.width(aw["text"]), 1.0)
            room = min(cx - x0, x1 - cx) - lw_a / 2 - (14 * self.k * p["pop"] if p["style"] == "box" else f.stroke)
            pop = max(1.0, min(pop, 1 + 2 * room / ww_a))
            if p["style"] == "box":
                for i, x, ly, ww in boxes:
                    if i == active:
                        padx, pady = 14 * self.k * pop, 6 * self.k * pop
                        cxw, cyw = x + ww / 2, ly + f.height / 2
                        hw, hh = ww * pop / 2 + padx, f.height * pop / 2 + pady
                        d.rounded_rectangle((cxw - hw, cyw - hh, cxw + hw, cyw + hh), radius=int(16 * self.k), fill=self.hi)
        for i, x, ly, ww in boxes:
            w = pg["words"][i]
            is_act = i == active
            col = self.acc if w["emph"] else self.col
            stroke = f.stroke
            if is_act and p["style"] == "colour":
                col = self.hi
            if is_act and p["style"] == "box":
                col, stroke = self.box_text, 0
            if is_act and abs(pop - 1) > 1e-3:
                big = self.face(round(pg["size"] * pop))
                bx = x + ww / 2 - big.width(w["text"]) / 2
                by = ly + f.height / 2 - big.height / 2
                d.text((bx + big.stroke, by - big.top), w["text"], font=big.f, fill=col, stroke_width=0 if stroke == 0 else big.stroke,
                       stroke_fill=self.stroke_col)
            else:
                d.text((x + f.stroke, ly - f.top), w["text"], font=f.f, fill=col, stroke_width=stroke, stroke_fill=self.stroke_col)
        return self._paste(im, lay, ox, oy, e)

    def page_extent(self, pg: dict, frac: float) -> tuple[float, float, float, float]:
        """The box a page's letters take when its block is centred at `frac` of the safe zone's height."""
        f = self.face(pg["size"])
        sp = f.width(" ") - 2 * f.stroke
        lh = f.height * self.p["line_height"]
        hgt = lh * (len(pg["lines"]) - 1) + f.height
        lw = max(sum(f.width(pg["words"][i]["text"]) for i in ln) + sp * (len(ln) - 1) for ln in pg["lines"])
        cx = self.block_cx(float(pg.get("x", 0.5)), lw)
        y = self.block_y(frac, hgt)
        return (cx - lw / 2, y, cx + lw / 2, y + hgt)

    def title_extent(self, ti: dict, frac: float) -> tuple[float, float, float, float]:
        f = self.face(int(ti.get("size", 60)), ti.get("font", "body_bold"))
        padx, pady = (40 * self.k, 22 * self.k) if ti.get("style", "pill") == "pill" else (0, 0)
        tw, th = f.width(str(ti["text"])) + 2 * padx, f.height + 2 * pady
        cx = self.block_cx(float(ti.get("x", 0.5)), tw)
        y = self.block_y(frac, th)
        return (cx - tw / 2, y, cx + tw / 2, y + th)

    def title(self, im: Image.Image, ti: dict, t: float) -> tuple[int, int, int, int] | None:
        role = ti.get("font", "body_bold")
        f = self.face(int(ti.get("size", 60)), role)
        text = str(ti["text"])
        tw = f.width(text)
        e = ease((t - ti["start"]) / 0.18)
        m = int(30 * self.k)
        style = ti.get("style", "pill")
        padx, pady = (40 * self.k, 22 * self.k) if style == "pill" else (0, 0)
        lay = Image.new("RGBA", (int(tw + 2 * padx + 2 * m), int(f.height + 2 * pady + 2 * m)), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        if style == "pill":
            d.rounded_rectangle((m, m, lay.width - m, lay.height - m), radius=int((f.height + 2 * pady) / 2), fill=hexrgb(ti.get("fill", self.p["highlight"])))
            d.text((m + padx + f.stroke, m + pady - f.top), text, font=f.f, fill=hexrgb(ti.get("colour", self.p["box_text"])))
        else:
            d.text((m + f.stroke, m - f.top), text, font=f.f, fill=hexrgb(ti.get("colour", self.p["colour"])), stroke_width=f.stroke,
                   stroke_fill=self.stroke_col)
        s = 0.9 + 0.1 * e
        if abs(s - 1) > 1e-3:
            lay = lay.resize((max(1, int(lay.width * s)), max(1, int(lay.height * s))), Image.BICUBIC)
        cx = self.block_cx(float(ti.get("x", 0.5)), lay.width - 2 * m)
        y = self.block_y(float(ti.get("y", 0.5)), lay.height - 2 * m)
        return self._paste(im, lay, cx - lay.width / 2, y - m, e)

    def _paste(self, im, lay, ox, oy, a):
        al = np.asarray(lay.split()[3])
        ys, xs = np.where(al > 40)
        box = None
        if len(ys):
            box = (int(ox + xs.min()), int(oy + ys.min()), int(ox + xs.max()), int(oy + ys.max()))
        if self.p["shadow"] > 0:
            sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
            sh.putalpha(lay.split()[3].filter(ImageFilter.GaussianBlur(10 * self.k)).point(lambda v: int(v * self.p["shadow"])))
            im.alpha_composite(sh, (int(ox), int(oy + 5 * self.k)))
        if a < 0.999:
            lay = lay.copy()
            lay.putalpha(lay.split()[3].point(lambda v: int(v * a)))
        im.alpha_composite(lay, (int(ox), int(oy)))
        return box

    def frame(self, pages: list[dict], titles: list[dict], t: float) -> tuple[Image.Image, list]:
        im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        boxes = []
        for pg in pages:
            if pg["start"] <= t < pg["end"]:
                b = self.page(im, pg, t)
                if b:
                    boxes.append(b)
        for ti in titles:
            if ti["start"] <= t < ti["end"]:
                b = self.title(im, ti, t)
                if b:
                    boxes.append(b)
        return im, boxes


# Where the standard look may put a block, as a share of the safe zone's height: its own place first, then low, then
# high (a talking head's face is usually in the upper middle of a 9:16 frame).
CLEAR_PLACES = (0.92, 0.98, 0.66, 0.5, 0.36, 0.22, 0.08)


def _core(b, kind: str = "face"):
    """The middle of a keep-clear box: what text must never cross. A face's eyes, nose and mouth (not the hairline or
    the chin, which a caption may touch); a pack's middle, where its label is."""
    w, h = b[2] - b[0], b[3] - b[1]
    if kind == "face":
        return (b[0] + 0.2 * w, b[1] + 0.2 * h, b[2] - 0.2 * w, b[3] - 0.27 * h)
    return (b[0] + 0.2 * w, b[1] + 0.2 * h, b[2] - 0.2 * w, b[3] - 0.2 * h)


def place_order(first: float, band: list | None = None) -> list[float]:
    """The heights a block tries, first its own: a call to action (one with a reach band) tries the places within reach
    before the rest (B6 round three: an end card high on the screen)."""
    rest = [c for c in CLEAR_PLACES if abs(c - first) > 1e-3]
    if band:
        rest.sort(key=lambda c: not band[0] <= c <= band[1])
    return [first, *rest]


def keep_clear(r: Renderer, pages: list[dict], titles: list[dict], scene, avoid: list[str], y0: float, fixed: list[dict] | None = None) -> list[str]:
    """Give each caption page and title a place clear of faces (the whole face, not only the eyes) and of the objects
    to avoid, nearest its usual place and, for pages, the place of the page before (a run of captions keeps one place).
    When no height is clear, it is made smaller (to 72%), then moved to the left or right of the face or label, a caption
    page in narrower lines. When nothing is clear even then (a close-up fills the zone), the block goes where it crosses
    the least of the faces' and objects' middles and is marked with what it still covers, for the critic."""
    notes = []

    def bad(t0, t1):
        out = [("face", b) for b in scene.face_boxes(t0, t1)] if scene is not None else []
        for n in avoid:
            out += [(n, b) for b in (scene.object_boxes(n, t0, t1) if scene is not None else [])]
        return out

    def area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    def hits(box, forb):
        return sorted({k for k, f in forb if SC.overlap(box, f) > 0.02 * area(box)})

    def core_hits(box, forb):
        return sorted({k for k, f in forb if SC.overlap(box, f if k == "caption" else _core(f, k)) > 0.02 * area(box)})

    def core_cover(box, forb):
        return sum(SC.overlap(box, f if k == "caption" else _core(f, k)) for k, f in forb)

    prev = y0
    for kind, items, extent, home in (("caption", pages, r.page_extent, y0), ("title", titles, r.title_extent, None)):
        for it in items:
            forb = bad(float(it["start"]), float(it["end"]))
            if kind == "title":                        # an end card never sits on a caption page either
                forb += [("caption", tuple(pg["box"])) for pg in [*pages, *(fixed or [])] if "box" in pg and pg["start"] < float(it["end"]) and pg["end"] > float(it["start"])]
            first = float(it.get("y", home if home is not None else 0.5)) if kind == "title" else prev
            order = place_order(first, it.get("reach") if kind == "title" else None)
            size0 = it.get("size", 60 if kind == "title" else None)
            chosen = None
            for f in (1.0, 0.85, 0.72):                # smaller before it covers anything (never under 72% of its size)
                if size0 is not None:
                    it["size"] = max(8, round(size0 * f))
                chosen = next((c for c in order if not hits(extent(it, c), forb)), None)
                if chosen is not None:
                    break
            if chosen is None:                         # aside: left or right of the face or the label, a caption page in narrower lines
                chosen = _aside(r, kind, it, order, forb, extent, size0, hits)
            if chosen is None and size0 is not None:
                it["size"] = size0
            if chosen is None:                         # nowhere clear: cross as little of the middles as can be
                chosen = min(order, key=lambda c: (round(core_cover(extent(it, c), forb)), order.index(c)))
                it["covers"] = core_hits(extent(it, chosen), forb)
                if it["covers"]:
                    notes.append(f"{kind} at {float(it['start']):.1f} s covers the {' and the '.join(it['covers'])}: no clear place")
            it["y"] = chosen
            it["box"] = [round(v, 1) for v in extent(it, chosen)]
            if kind == "caption":
                prev = chosen
    return notes


def _aside(r, kind, it, order, forb, extent, size0, hits):
    """Move a block that has no clear place in the middle to the left or right edge of the safe zone, a caption page
    broken into narrower lines (up to three), at its size or smaller (never under 72%). Returns its height place, or
    None with the block as it was."""
    x0, _, x1, _ = r.rect
    lines0, x_0 = it.get("lines"), it.get("x")
    for f in (1.0, 0.85, 0.72):
        if size0 is not None:
            it["size"] = max(8, round(size0 * f))
        for share in ((0.46, 0.36, 0.28) if kind == "caption" else (None,)):
            if share is not None:
                fc = r.face(it["size"])
                ln = best_lines([fc.width(w["text"]) for w in it["words"]], fc.width(" ") - 2 * fc.stroke, share * (x1 - x0), 3)
                if ln is None:
                    continue
                it["lines"] = ln
            for side in (0.0, 1.0):                    # against the left or the right edge of the safe zone
                it["x"] = side
                c = next((c for c in order if not hits(extent(it, c), forb)), None)
                if c is not None:
                    return c
    it["lines"] = lines0
    if x_0 is None:
        it.pop("x", None)
    else:
        it["x"] = x_0
    return None


def srt_time(t: float) -> str:
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def srt(pages: list[dict]) -> str:
    out = []
    for i, pg in enumerate(pages, 1):
        lines = [" ".join(pg["words"][j]["text"] for j in ln) for ln in pg["lines"]]
        out.append(f"{i}\n{srt_time(pg['start'])} --> {srt_time(pg['end'])}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def media_info(path: Path) -> dict:
    info = ffmpeg.probe(path)
    if "width" not in info:
        raise CapabilityError(f"type: {Path(path).name} has no video stream")
    return info


@register
class Type(Capability):
    name = "type"
    version = "1.8"
    summary = "Captions in named styles from the transcript's word times, titles and ad text blocks with motion, inside a placement's safe zone; burned in and ProRes 4444"
    inputs = ("src",)
    optional = ("transcript", "faces")
    defaults = {"placement": "all_916", "style": "colour", "font": "display", "size": 74, "min_size": 48, "stroke": 7,
                "colour": "#FFFFFF", "highlight": "#FFD84D", "accent": "#FF7AB6", "box_text": "#141414", "stroke_colour": "#000000",
                "shadow": 0.55, "case": "auto", "punctuation": "strip", "sentences": "timing", "emphasis": [], "max_words": 5, "max_chars": 16, "max_lines": 2,
                "pause": 0.45, "hold": 0.35, "min_page": 0.5, "line_height": 1.08, "pad": 16, "y": 0.78, "enter": 0.1,
                "pop": 1.1, "pop_s": 0.07, "offset": 0.0, "titles": [], "breaks": [], "fps": 0, "burn": True,
                "preset": "", "caption": {}, "captions": "on", "quiet": [], "elements": [], "motion": {"in": "cut", "out": "cut"},
                "fonts": {}, "roles": {}, "sans": "Open Sans", "serif": "Newsreader", "palette": {"colour": "#FFFFFF", "accent": "#E8B04B"},
                "lang": "en", "lint": "warn", "width": 0, "glossary": {}, "emoji": {},
                "face_rule": "auto", "objects": {}, "read_hold": "reading", "shade": "auto", "page_case": "page",
                "keep_clear": "off"}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["placement"] not in zones():
            raise CapabilityError(f"type: placement must be one of {', '.join(zones())}")
        if p["style"] not in ("colour", "box", "plain"):
            raise CapabilityError("type: style must be colour, box or plain")
        if p["font"] not in BUILTIN:
            raise CapabilityError(f"type: font must be a bundled role ({', '.join(BUILTIN)})")
        if p["case"] not in ("auto", "as_is", "upper", "lower") or p["punctuation"] not in ("keep", "strip"):
            raise CapabilityError("type: case is auto, as_is, upper or lower; punctuation keep or strip")
        if p["sentences"] not in ("timing", "punctuation"):
            raise CapabilityError("type: sentences is timing (pages from word times, the same on every machine) or punctuation (the ASR's)")
        if not (1 <= int(p["max_lines"]) <= 3) or int(p["max_words"]) < 1 or int(p["max_chars"]) < 4:
            raise CapabilityError("type: max_lines 1..3, max_words >= 1, max_chars >= 4")
        if not (40 <= int(p["min_size"]) <= int(p["size"]) <= 200):
            raise CapabilityError("type: sizes must satisfy 40 <= min_size <= size <= 200 (px on a 1080-wide canvas)")
        if not (0.0 <= float(p["y"]) <= 1.0):
            raise CapabilityError("type: y is the block centre as a fraction of the safe zone's height, 0..1")
        for c in ("colour", "highlight", "accent", "box_text", "stroke_colour"):
            hexrgb(p[c])
        if not isinstance(p["breaks"], list) or not all(isinstance(b, (int, float)) for b in p["breaks"]):
            raise CapabilityError("type: breaks is a list of times (s) where a page must end, such as the cuts")
        if not isinstance(p["emphasis"], list):
            raise CapabilityError("type: emphasis is a list of words")
        for ti in p["titles"]:
            if not isinstance(ti, dict) or not {"text", "start", "end"} <= set(ti) or float(ti["end"]) <= float(ti["start"]):
                raise CapabilityError("type: each title needs text, start and end (end after start)")
            if ti.get("font", "body_bold") not in BUILTIN or ti.get("style", "pill") not in ("pill", "plain"):
                raise CapabilityError("type: a title's font is a bundled role and its style pill or plain")

        p9_check(p)
        if p["face_rule"] not in ("auto", "on", "off"):
            raise CapabilityError("type: face_rule is auto (when the local face model is installed), on or off")
        if p.get("keep_clear", "off") not in ("off", "face", "face_product"):
            raise CapabilityError("type: keep_clear is off, face (the standard look moves off faces) or face_product (and off the objects to avoid)")
        if p.get("page_case", "page") not in ("page", "sentence"):
            raise CapabilityError("type: page_case is page (every page starts with a capital) or sentence (only a page that starts a sentence)")
        if p["read_hold"] not in ("reading", "as_given") or p["shade"] not in ("auto", "off"):
            raise CapabilityError("type: read_hold is reading or as_given; shade auto or off")
        if not isinstance(p["objects"], dict) or not all(isinstance(v, dict) and ({"prompt", "box", "points"} & set(v)) for v in p["objects"].values()):
            raise CapabilityError("type: objects maps a name to {prompt | box | points, avoid?} (a product to keep visible or to follow)")

    def models(self, backend, params):
        fams = {family(t.get("font", "body_bold")) for t in params["titles"]}
        if not params["preset"]:
            fams.add(family(params["font"]))
        out = ["luigi/captions", "ffmpeg"] + [f"font:{f}" for f in sorted(fams)]
        if params["preset"] or params["elements"]:
            lib = Library(params["fonts"])
            # the text rules may set a role in any face they allow, so every installed one is licence-checked, and the
            # rules' version is part of the call (a changed rule re-renders)
            fams_p9 = set(p9_families(params)) | {f for f in TX.faces() if lib.has(f)}
            out += sorted({lib.licence(f) for f in fams_p9} - set(out)) + ["luigi/type-motion"] + TX.version()
            from ..text import shaping

            if shaping.emoji_path():
                out.append("font:Noto Color Emoji")  # any caption or element text may carry emoji
            if shaping.available():
                out.append("harfbuzz/uharfbuzz")
        return out

    def execute(self, inputs, params, backend, work):
        from ..workers import cache_root_of

        p = params
        src = inputs["src"]
        info = media_info(src)
        w, h = int(info["width"]), int(info["height"])
        z = zones()[p["placement"]]
        zw, zh = z["size"]
        notes = []
        if abs(w / h - zw / zh) > 0.01:
            notes.append(f"source is {w}x{h}, not {z['aspect']}: it is cover-cropped to the placement's {zw}x{zh}")
            w, h = zw, zh
        if int(p["width"]):
            w, h = int(p["width"]), int(round(int(p["width"]) * zh / zw / 2) * 2)
        fps = float(p["fps"] or round(info.get("fps") or 30))
        dur = float(info.get("duration") or 0.0)
        rect = scaled_rect(p["placement"], w, h)
        p9 = bool(p["preset"] or p["elements"])

        # words
        if "transcript" in inputs:
            doc = json.loads(Path(inputs["transcript"]).read_text(encoding="utf-8"))
        elif p["preset"] or not p9:
            from ..contract import run

            tr = run("transcript", {"src": src}, {}, cache_root=cache_root_of(work))
            doc = json.loads(Path(tr.files["transcript"]).read_text(encoding="utf-8"))
        else:
            doc = {"words": []}
        words = [dict(x, start=float(x["start"]) + p["offset"], end=float(x["end"]) + p["offset"]) for x in doc.get("words", [])]
        words = [x for x in words if x["start"] < dur]
        words = apply_glossary(words, p["glossary"])
        words_for_pages = words
        r = Renderer(p, w, h, rect)
        lib = Library(p["fonts"]) if p9 else None
        cp = TC.preset(p["preset"], p["caption"]) if p["preset"] else None
        if cp is not None:
            ts_cap = Typesetter(lib, w / 1080.0)
            cst = TC.caption_style(cp, p["serif"], lib)
            pp = dict(p, size=max(8, int(round(cst["size"]))), min_size=max(8, int(round(cst["size"] * 0.92))), max_words=int(cp["max_words"]),
                      max_lines=int(cp["max_lines"]), case="auto" if cp["case"] == "auto" else "as_is", punctuation=cp["punctuation"])

            class _Face:
                def __init__(self, size):
                    self.ts = Typesetter(lib, ts_cap.k, base=dict(cst, size=size))
                    self.stroke = 0

                def width(self, text):
                    return self.ts.word(text, self.ts.base).w  # shaped (kerning, ligatures) and emoji-aware, as drawn

            pages = paginate(words_for_pages, pp, lambda s: _Face(s), (rect[2] - rect[0] - 32 * w / 1080) * float(cp["width"]))
            pages = TC.split_hook(pages, float(cp["hook_single"]))
        else:
            pages = paginate(words_for_pages, p, lambda s: r.face(s), r.maxw())
        for pg in pages:
            pg["end"] = min(pg["end"], dur)
        titles = [dict(t, start=float(t["start"]), end=min(float(t["end"]), dur)) for t in p["titles"]]
        reach = zones()[p["placement"]].get("reach")
        for t in titles:                               # a call to action sits where the thumb and the eye reach (placement data)
            if t.get("role") == "cta" and reach:
                t.setdefault("y", float(reach["home"]))
                t["reach"] = [float(v) for v in reach["band"]]

        # P9: the shot (faces, tracked objects, the person, the picture), then elements and caption pages
        elements, cap_els, suppressed = [], [], []
        scene, place_notes, shades = None, [], []
        if p9:
            k = w / 1080.0
            scene = self._scene(src, inputs, p, work, w, h, fps, dur, info, notes, bool(cp is not None or p["elements"]))
            roles = TC.roles(p["sans"], p["serif"], p["palette"].get("colour", "#FFFFFF"))
            for rn, ov in p["roles"].items():
                roles[rn] = dict(roles.get(rn, roles["statement"]), **ov)
            mi, mo = TM.resolve(p["motion"].get("in", "cut"), "in"), TM.resolve(p["motion"].get("out", "cut"), "out")
            ts = Typesetter(lib, k, styles=roles, base=roles["statement"])
            ctx = TB.Ctx(ts, w, h, rect, mi, mo, roles, p["palette"].get("accent", "#E8B04B"), p["palette"].get("colour", "#FFFFFF"))
            ctx.scene = scene
            for i, spec in enumerate(p["elements"]):
                spec = at_word(dict(spec), words)
                spec.setdefault("lang", p["lang"])
                spec.setdefault("id", spec.get("name") if spec.get("kind") != "rating" and spec.get("name") else f"{spec.get('kind', 'line')}{i + 1}")
                if spec.get("kind") == "image":
                    el = TR.Picture.build(spec, ts, w, h, mi, mo)
                else:
                    el = TB.build(ctx, spec)
                el.end = min(el.end, dur) if dur else el.end
                if spec.get("carries_words"):
                    el.info["carries_words"] = True
                if spec.get("role"):
                    el.role = spec["role"]
                if spec.get("behind"):
                    el.info["behind"] = True
                el.info["_spec"] = spec
                elements.append(el)
                fe = TP.split_fine(el, rect, k, h) if spec.get("fine_at", "bottom") == "bottom" else None
                if fe is not None:
                    elements.append(fe)
            if p["read_hold"] == "reading":
                mains = sorted([e for e in elements if e.kind not in ("footnote", "image", "callout")], key=lambda e: e.start)
                for el in mains:
                    later = [e.start for e in mains if e.start > el.start + 1e-3]
                    n_ = TP.hold(el, dur, min(later) if later else None)
                    if n_:
                        place_notes.append(n_)
                for fe in elements:
                    if fe.kind == "footnote" and fe.info.get("fine_of"):
                        fe.end = next(e.end for e in elements if e.name == fe.info["fine_of"])
            avoid_objs = [n for n, v in p["objects"].items() if v.get("avoid", True)]
            placed = []
            # legal lines held in the bottom 20% (text rules) go first, so the other text is placed clear of them
            for el in sorted(elements, key=lambda e: (not e.info.get("legal_bottom"), e.start, e.kind == "footnote")):
                why = TP.place(el, scene, placed, rect, k, avoid_objs)
                if why and el.info.get("blocked") and el.info.get("_spec") is not None:
                    # no clear band at full size: set the block smaller (85%, then 72%) before giving up
                    for f in (0.85, 0.72):
                        ts_f = Typesetter(lib, k * f, styles=roles, base=roles["statement"], canvas_k=k)
                        ctx_f = TB.Ctx(ts_f, w, h, rect, mi, mo, roles, ctx.accent, ctx.colour)
                        ctx_f.scene = scene
                        el2 = TB.build(ctx_f, el.info["_spec"])
                        TP.split_fine(el2, rect, k, h)  # its fine print is already placed as its own element
                        for kk in ("carries_words", "behind"):
                            if el.info.get(kk):
                                el2.info[kk] = el.info[kk]
                        el2.start, el2.end, el2.role = el.start, el.end, el.role
                        why2 = TP.place(el2, scene, placed, rect, k, avoid_objs)
                        if not el2.info.get("blocked"):
                            el2.info["scaled"] = f
                            elements[elements.index(el)] = el2
                            what = el.info.get("blocked")
                            el, why = el2, f"{el2.name}: set at {int(f * 100)}% to clear {what}" + (f" ({why2})" if why2 else "")
                            break
                if why:
                    place_notes.append(why)
                placed.append(el)
            for fe in [e for e in elements if e.info.get("rejoin")]:
                parent = next((e for e in elements if e.name == fe.info["fine_of"]), None)
                if parent is not None:
                    pb = parent.type_box()
                    fb = fe.type_box()
                    gap = 0.3 * fe.items[0].block.words[0].px
                    dy = pb[3] + gap - fb[1]
                    dx = (pb[0] - fb[0]) if not fe.items[0].block.rtl else (pb[2] - fb[2])
                    for it in fe.items:
                        it.ox += dx
                        it.oy += dy
                    parent.items += fe.items
                    elements.remove(fe)
            for el in elements:
                el.info.pop("_spec", None)
            if p["shade"] == "auto":
                for el in elements:
                    sh = TP.shade(el, scene, k, 1.0, h)
                    if sh:
                        shades.append(sh)
            if cp is not None:
                quiet = [q for q in p["quiet"]]
                suppressed = TC.suppress(pages, elements, quiet, p["captions"])
                skip = {s["page"] for s in suppressed}
                voice = roles["voice"]
                last_top = None
                for i, pg in enumerate(pages):
                    if i in skip:
                        continue

                    def make(pg2, i=i):
                        e = TC.page_element(pg2, cp, ts_cap, rect, k, p["serif"], voice, h)
                        e.name = f"page{i + 1}"
                        return e

                    # keep_clear on (a render): the whole face and the product, as the standard look does; with no
                    # room for that, clear of the eyes and marked with what it still covers, for the critic
                    strict = p.get("keep_clear", "off") != "off"
                    avoid_cap = avoid_objs if p.get("keep_clear") == "face_product" or not strict else []
                    el, why = TP.place_caption(make, pg, scene, elements, rect, k, avoid_cap, h, prefer_top=last_top, eyes_only=not strict)
                    if el is None and strict:
                        el, why = TP.place_caption(make, pg, scene, elements, rect, k, [], h, prefer_top=last_top, eyes_only=True)
                        if el is not None and scene is not None:
                            bx = el.type_box()
                            forb = [("face", b) for b in scene.face_boxes(pg["start"], pg["end"])]
                            forb += [(n_, b) for n_ in avoid_cap for b in scene.object_boxes(n_, pg["start"], pg["end"])]
                            pg["covers"] = sorted({kk for kk, f in forb if SC.overlap(bx, _core(f, kk)) > 0.02 * max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))})
                            if pg["covers"]:
                                place_notes.append(f"caption at {float(pg['start']):.1f} s covers the {' and the '.join(pg['covers'])}: no clear place")
                    if el is not None:
                        last_top = el.type_box()[1]
                        if strict:
                            bx = el.type_box()
                            pg["box"], pg["y"] = [round(v, 1) for v in bx], round((bx[1] + bx[3]) / 2 / h, 3)
                    if el is None:
                        suppressed.append({"page": i, "start": pg["start"], "end": pg["end"], "reason": why})
                        continue
                    if why:
                        el.info["note"] = why
                    if p["shade"] == "auto":
                        sh = TP.shade(el, scene, k, 0.6 if cp["mode"] == "dim" else 1.0, h)
                        if sh:
                            shades.append(sh)
                    cap_els.append(el)
        burn_pages = [] if (cp is not None or p["captions"] == "off") else pages
        if p.get("keep_clear", "off") != "off" and (burn_pages or titles):
            # the engine's own caption look and the titles move off faces and the product too (B6 pilot review,
            # 7 Dec 2026: captions and the end card sat on faces and labels); a caption style's pages were placed above
            import os

            if os.environ.get("LUIGI_PICTURE_ML", "on") != "off" and scene is None:
                try:
                    scene = self._scene(src, inputs, p, work, w, h, fps, dur, info, notes, True)
                except CapabilityError as e:            # no local ML here: the blocks keep their places, and the report says so
                    notes.append(f"keep clear skipped: {e}")
            avoid = [n_ for n_, v in p["objects"].items() if v.get("avoid", True)] if p["keep_clear"] == "face_product" else []
            styled = [pg for pg in pages if cp is not None and "box" in pg]   # a styled page is placed; titles stay off it
            place_notes += keep_clear(r, burn_pages, titles, scene, avoid, float(p["y"]), fixed=styled)

        # render: pictures first (backdrops), then elements, then captions; `behind` elements are cut by the person matte
        n = int(round(dur * fps))
        overlay = work / "overlay.mov"
        boxes_all, frames_with, legal_boxes = [], 0, []
        shown = [pg for i, pg in enumerate(pages) if cp is None or i not in {s["page"] for s in suppressed}]
        strip_t = sorted({round((pg["start"] + min(pg["end"], pg["start"] + 0.6)) / 2, 2) for pg in shown[:8]})
        for el in [e for e in elements if e.kind not in ("footnote", "image")][:6]:
            strip_t.append(round(min(el.end - 0.05, el.start + max(1.2, TM.total(el.mi, 4) + 0.6)), 2))
        strip_t = sorted({min(x, dur - 2.0 / fps) for x in strip_t if x >= 0})[:8]
        strip_imgs = {}
        order = [e for e in elements if e.kind == "image"] + [e for e in elements if e.kind != "image"] + cap_els
        with Writer(overlay, w, h, fps, "prores4444") as wr:
            for i in range(n):
                t = i / fps
                im, boxes = r.frame(burn_pages, titles, t)
                for el in order:
                    if el.info.get("behind") and scene is not None and scene.alpha is not None:
                        b = draw_behind(el, im, t, scene)
                    else:
                        b = el.draw(im, t)
                    if b and el.info.get("legal_bottom"):
                        legal_boxes.append((round(t, 3), b))  # the text rules place legal under the app UI on purpose
                    elif b and el.kind != "image":
                        boxes.append(b)
                if boxes:
                    frames_with += 1
                    boxes_all.append((round(t, 3), boxes))
                wr.write(np.asarray(im))
                for st in strip_t:
                    if abs(st - t) < 0.5 / fps and st not in strip_imgs:
                        strip_imgs[st] = im
        if p9:
            unlicensed = {lib.licence(f) for f in lib.used} - set(self.models(B.LOCAL, p))
            if unlicensed:
                raise CapabilityError(f"type: fonts used without a licence check: {', '.join(sorted(unlicensed))}")
        # safe zone: this placement, and every other placement of the same aspect for information
        x0, y0, x1, y1 = rect
        tol = 4
        bad = [(t, b) for t, bs in boxes_all for b in bs if b[0] < x0 - tol or b[1] < y0 - tol or b[2] > x1 + tol or b[3] > y1 + tol]
        also = []
        for name, zz in zones().items():
            if zz["aspect"] != z["aspect"]:
                continue
            ax0, ay0, ax1, ay1 = scaled_rect(name, w, h)
            if all(b[0] >= ax0 - tol and b[1] >= ay0 - tol and b[2] <= ax1 + tol and b[3] <= ay1 + tol for _, bs in boxes_all for b in bs):
                also.append(name)
        safe = {"placement": p["placement"], "rect": [x0, y0, x1, y1], "frames": n, "frames_with_type": frames_with, "outside": len(bad),
                "first_outside": [{"t": t, "box": list(b)} for t, b in bad[:10]], "ok": not bad, "safe_on": also,
                "union_box": [min(b[0] for _, bs in boxes_all for b in bs), min(b[1] for _, bs in boxes_all for b in bs),
                              max(b[2] for _, bs in boxes_all for b in bs), max(b[3] for _, bs in boxes_all for b in bs)] if boxes_all else None}
        if legal_boxes:  # legal and #ad: exempt from the app-UI margins, held to the bottom 20% of the frame instead
            low = [(t, b) for t, b in legal_boxes if b[1] < 0.8 * h - tol or b[3] > h or b[0] < 0 or b[2] > w]
            safe["legal_bottom"] = {"boxes": len(legal_boxes), "outside_bottom_20": len(low), "first_outside": [{"t": t, "box": list(b)} for t, b in low[:5]]}
            if low:
                safe["ok"] = False
        (work / "safe.json").write_text(json.dumps(safe, indent=1), encoding="utf-8")

        # lints
        lint = []
        if p9 and p["lint"] != "off":
            lint = TL.run([e for e in elements if e.kind != "image"] + cap_els, [pg for pg in shown], [float(b) for b in p["breaks"]], h, rect)

        # captions files
        (work / "captions.srt").write_text(srt(pages), encoding="utf-8")
        cj = {"placement": p["placement"], "size": [w, h], "fps": fps, "duration": dur, "titles": titles, "preset": p["preset"] or None,
              "pages": [{"start": round(pg["start"], 3), "end": round(pg["end"], 3), "size": pg["size"],
                         **({"y": round(float(pg["y"]), 3), "box": pg["box"], "covers": pg.get("covers", [])} if "box" in pg else {}),
                         "lines": [" ".join(pg["words"][j]["text"] for j in ln) for ln in pg["lines"]],
                         "words": [{"text": x["text"], "start": round(x["start"], 3), "end": round(x["end"], 3), "emph": x["emph"]} for x in pg["words"]]}
                        for pg in pages],
              "suppressed": suppressed,
              "elements": [{"name": el.name, "kind": el.kind, "role": el.role, "start": round(el.start, 3), "end": round(el.end, 3),
                            "in": el.mi.get("name"), "out": el.mo.get("name"), "box": [round(v, 1) for v in el.type_box()],
                            "text": " ".join(x.text for _, x in el.words()),
                            "info": plain(el.info)} for el in elements],
              "placement_notes": place_notes, "shades": shades,
              "caption_notes": [{"page": e.name, "note": e.info["note"]} for e in cap_els if e.info.get("note")],
              "lints": lint, "fonts": sorted(lib.used) if lib else [family(p["font"])]}
        (work / "captions.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False), encoding="utf-8")

        files = {"overlay": overlay, "srt": work / "captions.srt", "captions": work / "captions.json", "safe": work / "safe.json"}
        if p["burn"]:
            burned = work / "burned.mp4"
            fc = f"[0:v]fps={fps:g},{cover(w, h)},setsar=1[b];[b][1:v]overlay=0:0:format=auto,format=yuv420p[v]"
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-i", media_arg(overlay), "-filter_complex", fc, "-map", "[v]",
                        "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-c:a", "aac", "-b:a", "192k", "-shortest",
                        "-movflags", "+faststart", media_arg(burned)])
            files["burned"] = burned
        if strip_imgs:
            sp = self._strip(src, strip_imgs, w, h, rect, work / "strip.jpg")
            if sp.is_file():
                files["strip"] = sp

        cps = [sum(len(x["text"]) for x in pg["words"]) / max(pg["end"] - pg["start"], 0.05) for pg in pages]
        m = {"pages": len(pages), "words": sum(len(pg["words"]) for pg in pages), "size": [w, h], "fps": fps, "duration": round(dur, 3),
             "min_font_px": min((round(pg["size"] * (r.k if cp is None else 1.0)) for pg in pages), default=0), "max_cps": round(max(cps, default=0.0), 1),
             "max_line_chars": max((len(ln) for pg in cj["pages"] for ln in pg["lines"]), default=0),
             "first_caption": cj["pages"][0]["start"] if pages else None, "safe_ok": safe["ok"], "safe_on": also, "titles": len(titles),
             "elements": len(elements), "suppressed_pages": len(suppressed), "lints": len(lint), "fonts": cj["fonts"],
             **TX.report()}
        if not pages and not elements:
            notes.append("no words in the transcript: only titles rendered")
        if m["max_cps"] > 22:
            notes.append(f"a page reads at {m['max_cps']} characters a second (over 22 is hard to follow)")
        if not safe["ok"]:
            notes.append(f"type outside the {p['placement']} safe zone on {len(bad)} frame boxes")
        notes += [f"lint: {x['msg']}" for x in lint]
        notes += [f"placement: {x}" for x in place_notes]
        on_face = [el.name for el in elements if el.info.get("blocked") == "a face"]
        covered = [f"{pg['start']:.1f} s ({', '.join(pg['covers'])})" for pg in [*burn_pages, *titles] if pg.get("covers")]
        if covered:
            notes.append(f"text over {'/'.join(sorted({c for pg in [*burn_pages, *titles] for c in pg.get('covers', [])}))} with no clear place: {', '.join(covered[:6])}")
        m["covered"] = len(covered)
        if on_face:
            notes.append(f"text over a face: {', '.join(on_face)} (no clear band in this segment)")
        m["shaded"] = len(shades)
        m["placed_moves"] = sum(1 for el in elements if el.info.get("placed"))
        m["face_rule"] = bool(scene is not None and scene.faces)
        ok = safe["ok"] and not (lint and p["lint"] == "fail") and not on_face
        return Output(files=files, metrics=m, qc={"ok": ok, "notes": notes})

    @staticmethod
    def _scene(src, inputs, p, work, w, h, fps, dur, info, notes, has_text):
        """The shot for placement: faces (from the `faces` input, or YuNet when the local ML environment is here),
        named objects and the person matte (local ML only), and the picture for contrast."""
        objects = {n: v for n, v in p["objects"].items()}
        person = any(e.get("behind") for e in p["elements"])
        want_faces = has_text and p["face_rule"] != "off" and "faces" not in inputs
        if want_faces and p["face_rule"] == "auto":
            try:
                SC.local_ml()
                from .faces import model_path

                model_path()
            except CapabilityError as e:
                notes.append(f"face rule skipped: {e}")
                want_faces = False
        sc = SC.build(src, work, w, h, fps, dur, want_faces, objects, person, info, luma=p["shade"] == "auto")
        if "faces" in inputs:
            doc = json.loads(Path(inputs["faces"]).read_text(encoding="utf-8"))
            sc.faces = SC.faces_from(doc, int(info.get("width") or w), int(info.get("height") or h), w, h)
            sc.eyes = SC.eyes_from(doc, int(info.get("width") or w), int(info.get("height") or h), w, h)
        return sc

    @staticmethod
    def _strip(src: Path, imgs: dict, w: int, h: int, rect, out: Path) -> Path:
        tiles = []
        for t, ov in sorted(imgs.items())[:6]:
            tmp = out.with_name(f"_f{t:.2f}.png")
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", media_arg(src), "-frames:v", "1", "-vf", cover(w, h), media_arg(tmp)])
            if not tmp.is_file():  # a moment at the very end of the clip with no frame to seek to: skip it
                continue
            base = Image.open(tmp).convert("RGBA")
            tmp.unlink(missing_ok=True)
            base.alpha_composite(ov)
            d = ImageDraw.Draw(base)
            d.rectangle(rect, outline=(0, 255, 120, 255), width=max(2, w // 270))
            d.text((12, 12), f"{t:.2f}s", fill=(255, 0, 255, 255))
            tiles.append(base.convert("RGB").resize((270, round(270 * h / w))))
        if not tiles:
            return out
        sheet = Image.new("RGB", (len(tiles) * 276, tiles[0].height), (20, 20, 20))
        for i, tl in enumerate(tiles):
            sheet.paste(tl, (i * 276, 0))
        sheet.save(out, quality=86)
        return out


# ---------------------------------------------------------------- P9 parameter checks
def plain(info: dict) -> dict:
    """An element's info, the JSON-able part."""
    out = {}
    for kk, v in info.items():
        if isinstance(v, float):
            out[kk] = round(v, 2)
        elif isinstance(v, (str, int, bool)) or v is None:
            out[kk] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, str)) for x in v):
            out[kk] = [round(x, 2) if isinstance(x, float) else x for x in v]
    return out


def at_word(spec: dict, words: list[dict]) -> dict:
    """`at_word`: the element starts as that word is spoken (nth match, `lead` seconds early) and lasts `dur`."""
    aw = spec.get("at_word")
    if not aw:
        return spec
    key = re.sub(r"[^\w]+", "", str(aw).lower())
    hits = [x for x in words if key and key in re.sub(r"[^\w]+", "", str(x.get("word", x.get("text", ""))).lower())]
    if not hits:
        raise CapabilityError(f"type: at_word {aw!r} is not in the transcript")
    x = hits[min(int(spec.get("nth", 0)), len(hits) - 1)]
    st = max(0.0, float(x["start"]) - float(spec.get("lead", 0.15)))
    spec["start"], spec["end"] = st, st + float(spec.get("dur", 2.5))
    spec["matched"] = {"word": x.get("word", x.get("text")), "t": round(float(x["start"]), 3)}
    return spec


def draw_behind(el, im, t, scene):
    """Draw an element on its own layer and cut it where the person is, so the person passes in front."""
    tmp = Image.new("RGBA", im.size, (0, 0, 0, 0))
    b = el.draw(tmp, t)
    if b is None:
        return None
    a = scene.alpha(t)
    if a is not None:
        arr = np.array(tmp)
        arr[..., 3] = (arr[..., 3].astype(np.float32) * (1.0 - a)).astype(np.uint8)
        tmp = Image.fromarray(arr)
    im.alpha_composite(tmp)
    return b


def p9_families(p: dict) -> set[str]:
    """Every font family a call may draw with (for the licence check before anything runs)."""
    fams = {p["sans"], p["serif"]}
    if p["lang"] == "he" or any(isinstance(e, dict) and e.get("lang") == "he" for e in p["elements"]):
        fams.add("Assistant")
    if p["preset"]:
        cp = TC.preset(p["preset"], p["caption"])
        fams.add(p["serif"] if cp["family"] == "@serif" else cp["family"])
        if cp["two_tier"]:
            fams.add("Open Sans")

    def walk(x):
        if isinstance(x, dict):
            for kk, v in x.items():
                if kk in ("family", "he_family") and isinstance(v, str):
                    fams.add(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(p["elements"])
    walk(p["roles"])
    return fams


def apply_glossary(words: list[dict], glossary: dict) -> list[dict]:
    """Edited, not verbatim: phrases the ASR gets wrong (brand and product names) replaced before paging. A phrase of
    several words becomes one caption word spanning their times; the last word's punctuation is kept."""
    if not glossary:
        return words
    rules = [([key(x) for x in str(k).split()], v) for k, v in glossary.items()]
    rules.sort(key=lambda r: -len(r[0]))
    out, i = [], 0
    while i < len(words):
        for ks, rep in rules:
            n = len(ks)
            if ks and [key(w.get("word", "")) for w in words[i:i + n]] == ks:
                last = str(words[i + n - 1].get("word", ""))
                tail = re.search(r"[.,!?;:]+$", last.strip())
                out.append(dict(words[i], word=str(rep) + (tail.group(0) if tail else ""), end=words[i + n - 1]["end"]))
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return out


def emoji_for(word: str, table: dict) -> str:
    """The emoji a caption word carries (`emoji` maps words to emoji, matched on letters, case-insensitive)."""
    if not table:
        return ""
    k = key(word)
    for w, e in table.items():
        if key(w) == k:
            return e
    return ""


def p9_check(p: dict) -> None:
    from ..text import shaping

    em = p.get("emoji") or {}
    if not isinstance(em, dict) or not all(isinstance(k, str) and k.strip() and isinstance(v, str) and v for k, v in em.items()):
        raise CapabilityError("type: emoji maps a caption word to the emoji set after it, {\"glow\": \"✨\", \"love\": \"❤️\"}")
    if em and not p["preset"]:
        raise CapabilityError("type: emoji in captions need a caption preset (the P9 text engine draws them)")
    if em and not shaping.emoji_path():
        raise CapabilityError("type: emoji need the colour emoji font luigi/assets/fonts/NotoColorEmoji.ttf (missing or not a font)")
    for k, v in em.items():
        if shaping.emoji_chars(v) != set(range(len(v))):
            raise CapabilityError(f"type: emoji for {k!r} must be emoji only, got {v!r}")
    if not isinstance(p["glossary"], dict) or not all(isinstance(k, str) and k.strip() and isinstance(v, str) for k, v in p["glossary"].items()):
        raise CapabilityError("type: glossary maps a heard phrase to its written form, {\"heard\": \"Written\"}")
    if p["preset"]:
        TC.preset(p["preset"], p["caption"])
    elif p["caption"]:
        raise CapabilityError("type: caption overrides need a preset")
    if p["captions"] not in ("on", "off", "auto"):
        raise CapabilityError("type: captions is on, off or auto (auto hands off to an element that says the same words)")
    for q in p["quiet"]:
        if not isinstance(q, dict) or not {"start", "end"} <= set(q) or float(q["end"]) <= float(q["start"]):
            raise CapabilityError("type: each quiet range needs start and end (end after start)")
    if not isinstance(p["motion"], dict) or set(p["motion"]) - {"in", "out"}:
        raise CapabilityError("type: motion is {in, out} (preset names or motion dicts)")
    TM.resolve(p["motion"].get("in", "cut"), "in")
    TM.resolve(p["motion"].get("out", "cut"), "out")
    if p["lint"] not in ("warn", "fail", "off"):
        raise CapabilityError("type: lint is warn, fail or off")
    if not isinstance(p["lang"], str) or not re.fullmatch(r"[a-z]{2,3}", p["lang"]):
        raise CapabilityError("type: lang is a language code such as en, he or de (a language with no luigi/lang file gets no word rules)")
    wd = int(p["width"])
    if wd and not (540 <= wd <= 2160 and wd % 2 == 0):
        raise CapabilityError("type: width is 0 (the source's) or an even number of px from 540 to 2160 (1440 for ad exports)")
    if not isinstance(p["elements"], list) or not all(isinstance(e, dict) for e in p["elements"]):
        raise CapabilityError("type: elements is a list of element dicts")
    for e in p["elements"]:
        if e.get("kind", "line") not in (*TB.BUILDERS, "image"):
            raise CapabilityError(f"type: element kind is one of {', '.join(TB.BUILDERS)}, image")
        if e.get("at_word"):
            if float(e.get("dur", 2.5)) <= 0:
                raise CapabilityError("type: an at_word element needs a positive dur")
        elif not {"start", "end"} <= set(e) or float(e["end"]) <= float(e["start"]):
            raise CapabilityError("type: each element needs start and end (end after start), or at_word and dur")
        if e.get("follow") and e["follow"] not in p["objects"]:
            raise CapabilityError(f"type: element follows {e['follow']!r}; name it in objects with a prompt, box or points")
        for key, kind in (("in", "in"), ("out", "out")):
            if e.get(key):
                TM.resolve(e[key], kind)
    lib = Library(p["fonts"])
    for f in p9_families(p) if (p["preset"] or p["elements"]) else ():
        if not lib.has(f):
            raise CapabilityError(f"type: font family {f!r} is neither bundled ({', '.join(sorted(lib.families()))}) nor a brand font in `fonts`")
