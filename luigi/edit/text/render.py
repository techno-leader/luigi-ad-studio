"""Drawing elements: laid-out text items and shapes, with per-unit motion, marks and word paints.

An Element is what a block, a line or a caption page becomes: text items (a laid-out Block placed in the frame),
shapes (stars, plates, rings, leader lines, calendar cells, scrims), marks on words (strike, underline, highlight,
circle, reveal, replace, weight morph, fill-to-outline), an entrance and an exit. `draw(frame, t)` composes it on a
canvas the size of its bounds, adds the soft shadow and pastes it.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..contract import CapabilityError
from . import motion as M
from . import shaping
from .runs import Block, Typesetter, Word, hexrgba, ink_box, metrics

MARK_KINDS = ("strike", "underline", "highlight", "circle", "reveal", "replace", "morph", "outline")


@dataclass
class TextItem:
    block: Block
    ox: float
    oy: float
    delay: float = 0.0  # seconds after the element's start before this item's entrance begins
    name: str = ""


@dataclass
class Shape:
    kind: str  # star, rect, round_rect, ring, line, cell, scrim, poly
    geom: tuple
    colour: tuple = (255, 255, 255, 255)
    at: float = 0.0  # seconds after the element start
    dur: float = 0.2  # draw-on or fade
    draw_on: bool = False
    behind: bool = True
    width: float = 0.0
    fill: float = 1.0  # star fill fraction, cell fill
    extra: dict = field(default_factory=dict)


@dataclass
class Element:
    start: float
    end: float
    items: list[TextItem]
    ts: Typesetter
    shapes: list[Shape] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)
    mi: dict = field(default_factory=lambda: M.resolve("cut", "in"))
    mo: dict = field(default_factory=lambda: M.resolve("cut", "out"))
    shadow: float = 0.0  # opacity of a soft shadow round the letters; 0 unless the readability check asks for one
    shadow_rgb: tuple = (0, 0, 0)  # tinted to the scene by place.shade (a dark tone of the background, not black)
    shadow_blur: float = 10.0  # px at 1080 wide
    shadow_dy: float = 5.0
    kind: str = "line"
    role: str = "statement"
    paint: object = None  # callable(word, t) -> dict of overrides (captions)
    name: str = ""
    info: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ geometry
    def shift(self, dx: float, dy: float) -> None:
        """Move the whole element (text, shapes); placement uses it to clear faces, products and other text."""
        for it in self.items:
            it.ox += dx
            it.oy += dy
        for s in self.shapes:
            s.geom = shift_geom(s, dx, dy)
        mx, my = self.info.get("moved", (0.0, 0.0))
        self.info["moved"] = (mx + dx, my + dy)

    def words(self) -> list[tuple[TextItem, Word]]:
        return [(it, w) for it in self.items for w in it.block.words]

    def bounds(self) -> tuple[float, float, float, float]:
        xs, ys = [], []
        for it, w in self.words():
            x0, y0, x1, y1 = ink_box(w)
            xs += [it.ox + x0, it.ox + x1]
            ys += [it.oy + y0, it.oy + y1]
        for s in self.shapes:
            g = shape_box(s)
            xs += [g[0], g[2]]
            ys += [g[1], g[3]]
        if not xs:
            return (0, 0, 0, 0)
        return min(xs), min(ys), max(xs), max(ys)

    def type_box(self) -> tuple[float, float, float, float]:
        """Text and shapes, without scrims (what the safe zone is measured on)."""
        sh = self.shapes
        self.shapes = [s for s in sh if s.kind != "scrim"]
        try:
            return self.bounds()
        finally:
            self.shapes = sh

    def find(self, sel) -> list[tuple[TextItem, Word]]:
        """Words a mark points at: an index, a list of indices, or text (matched on letters, case-insensitive)."""
        ws = self.words()
        if isinstance(sel, int):
            return [ws[sel]] if 0 <= sel < len(ws) else []
        if isinstance(sel, list) and all(isinstance(i, int) for i in sel):
            return [ws[i] for i in sel if 0 <= i < len(ws)]
        if isinstance(sel, str):
            target = [_key(x) for x in sel.split()]
            keys = [_key(w.text) for _, w in ws]
            for i in range(len(ws) - len(target) + 1):
                if keys[i:i + len(target)] == target:
                    return ws[i:i + len(target)]
        return []

    # ------------------------------------------------------------------ units and their times
    def units(self) -> list[dict]:
        """Units in reading order with their entrance start times (absolute)."""
        u = self.mi["unit"]
        out = []
        for it in self.items:
            ws = sorted(it.block.words, key=lambda w: w.index)
            if u == "element":
                out.append({"item": it, "words": ws, "letters": None})
                continue
            if u == "line":
                for ln in it.block.lines:
                    out.append({"item": it, "words": [w for w in ws if w.line == it.block.lines.index(ln)], "letters": None})
            elif u == "word":
                for w in ws:
                    out.append({"item": it, "words": [w], "letters": None})
            else:
                for w in ws:
                    for li in range(len(w.text)):
                        out.append({"item": it, "words": [w], "letters": li})
        if u == "element":
            out = [{"item": None, "words": [w for it in self.items for w in it.block.words], "letters": None, "items": self.items}]
        stg = float(self.mi["stagger"])
        sync = self.mi.get("sync") == "words"
        seen: dict = {}
        for un in out:
            it = un["item"]
            j = seen.get(id(it), 0)
            seen[id(it)] = j + 1
            w0 = un["words"][0] if un["words"] else None
            if sync and w0 is not None and "start" in w0.meta:
                un["t0"] = float(w0.meta["start"]) - 0.03
            else:
                un["t0"] = self.start + (it.delay if it is not None else 0.0) + stg * j
        return out

    # ------------------------------------------------------------------ draw
    def draw(self, frame: Image.Image, t: float) -> tuple | None:
        if not (self.start <= t < self.end):
            return None
        W, H = frame.size
        x0, y0, x1, y1 = self.bounds()
        k = self.ts.k
        m = int(0.06 * H + 60 * k)
        cx0, cy0 = int(x0) - m, int(y0) - m
        cw, ch = int(x1 - x0) + 2 * m, int(y1 - y0) + 2 * m
        if cw <= 0 or ch <= 0:
            return None
        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        ex = M.state_out(self.mo, t, self.end - M.total(self.mo, 1)) if self.mo["unit"] in ("element",) else dict(M.IDENTITY)
        el_in = M.state_in(self.mi, t, self.start) if self.mi["unit"] == "element" else dict(M.IDENTITY)
        shape_alpha = ex["opacity"] * (el_in["opacity"] if self.mi["unit"] == "element" else 1.0)
        under = None
        for s in self.shapes:
            if s.kind == "scrim":  # drawn under the element and not counted in its type box
                under = under or Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                draw_shape(under, s, t - self.start, cx0, cy0, k, shape_alpha)
            elif s.behind:
                draw_shape(canvas, s, t - self.start, cx0, cy0, k, shape_alpha)
        if under is not None:
            _paste_clip(frame, under, cx0, cy0)
        self._marks(canvas, t, cx0, cy0, behind=True, alpha=shape_alpha)
        for un in self.units():
            st_in = M.state_in(self.mi, t, un["t0"])
            if self.mo["unit"] == "element":
                st_out = ex
            else:
                idx = un["words"][0].index if un["words"] else 0
                st_out = M.state_out(self.mo, t, self.end - M.total(self.mo, len(self.words())) + float(self.mo["stagger"]) * idx)
            st = M.combine(st_in, st_out)
            if st["opacity"] <= 0.004:
                continue
            self._unit(canvas, un, st, t, cx0, cy0, W, H)
        for s in self.shapes:
            if not s.behind:
                draw_shape(canvas, s, t - self.start, cx0, cy0, k, shape_alpha)
        self._marks(canvas, t, cx0, cy0, behind=False, alpha=shape_alpha)
        box = alpha_box(canvas, cx0, cy0)
        if self.shadow > 0 and box is not None:
            sh = Image.new("RGBA", canvas.size, tuple(int(c) for c in self.shadow_rgb[:3]) + (0,))
            a = canvas.split()[3].filter(ImageFilter.GaussianBlur(self.shadow_blur * k)).point(lambda v: int(min(255, v * self.shadow)))
            sh.putalpha(a)
            _paste_clip(frame, sh, cx0, cy0 + int(self.shadow_dy * k))
        _paste_clip(frame, canvas, cx0, cy0)
        return box

    def _unit(self, canvas, un, st, t, cx0, cy0, W, H):
        k = self.ts.k
        items = un.get("items") or [un["item"]]
        boxes = []
        for it in items:
            for w in un["words"]:
                if un.get("items") and w not in it.block.words:
                    continue
                b = ink_box(w)
                boxes.append((it.ox + b[0], it.oy + b[1], it.ox + b[2], it.oy + b[3]))
        if not boxes:
            return
        bx0, by0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        bx1, by1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        pad = int(3 * st["blur"] * k + 16 * k) + 4
        lw, lh = int(bx1 - bx0) + 2 * pad, int(by1 - by0) + 2 * pad
        lay = Image.new("RGBA", (max(1, lw), max(1, lh)), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        shift = 0.0
        if st.get("mask_p", 1.0) < 1.0:
            shift = (1.0 - st["mask_p"]) * (by1 - by0 + 0.2 * (by1 - by0))
        for it in items:
            for w in un["words"]:
                if un.get("items") and w not in it.block.words:
                    continue
                self._word(d, lay, w, it.ox - bx0 + pad, it.oy - by0 + pad + shift, t, un["letters"])
        if shift:
            clip = Image.new("L", lay.size, 0)
            ImageDraw.Draw(clip).rectangle((0, 0, lay.width, pad + (by1 - by0) + 2 * k), fill=255)
            lay.putalpha(Image.fromarray(np.minimum(np.asarray(lay.split()[3]), np.asarray(clip))))
        if abs(st["scale"] - 1.0) > 1e-3:
            nw, nh = max(1, round(lay.width * st["scale"])), max(1, round(lay.height * st["scale"]))
            big = lay.resize((nw, nh), Image.BICUBIC)
            ox, oy = (lay.width - nw) / 2, (lay.height - nh) / 2
        else:
            big, ox, oy = lay, 0.0, 0.0
        if st["blur"] > 0.3:
            big = big.filter(ImageFilter.GaussianBlur(st["blur"] * k / 2))
        rtl = any(w.rtl for w in un["words"])
        for key in ("wipe_in", "wipe_out"):
            wp = st.get(key)
            if wp:
                direction, r = wp
                big = wipe(big, direction, r, rtl, pad, entering=key == "wipe_in")
        if st["opacity"] < 0.999:
            a = np.asarray(big.split()[3]).astype(np.float32) * max(0.0, st["opacity"])
            big.putalpha(Image.fromarray(a.clip(0, 255).astype(np.uint8)))
        px = int(round(bx0 - pad + ox + st["x"] * W - cx0))
        py = int(round(by0 - pad + oy + st["y"] * H - cy0))
        _paste_clip(canvas, big, px, py)

    def _word(self, d, lay, w: Word, ox, oy, t, letter=None):
        ov = self.paint(w, t) if self.paint else {}
        if ov.get("hidden"):
            return
        weight = ov.get("weight")
        fill_a = 1.0
        outline = w.style["fill"] == "outline"
        colour = ov.get("colour", w.style["colour"])
        alpha = float(ov.get("alpha", 1.0)) * float(w.style["opacity"])
        for mk in self.marks:
            kind = mk["kind"]
            if kind not in ("morph", "outline", "reveal") or w not in [x for _, x in mk["_words"]]:
                continue
            p = _prog(mk, t)
            if kind == "morph":
                fw, tw = int(w.style["weight"]), int(mk.get("weight", w.style.get("morph_weight") or 200))
                weight = int(round(fw + (tw - fw) * p))
            elif kind == "outline":
                fill_a = 1.0 - p
                outline = True
            elif kind == "reveal":
                alpha *= p
        if alpha <= 0.004:
            return
        f = self.ts.font(w.style, weight) if weight is not None and weight != int(w.style["weight"]) else w.font
        rgba = hexrgba(colour)
        rgba = rgba[:3] + (int(rgba[3] * alpha),)
        stroke = int(round(float(w.style["stroke"]) * self.ts.k))
        scol = hexrgba(w.style["stroke_colour"])
        scol = scol[:3] + (int(scol[3] * alpha),)
        run = w.run if (w.run is None or weight is None or weight == int(w.style["weight"])) else self.ts.run(w.text, w.style, weight)
        cx = ox + w.x + w.w / 2
        ww = run.width if run is not None else f.getlength(w.vis) if f is not w.font else w.w
        x = cx - ww / 2
        if ov.get("box"):
            b = ov["box"]
            x0, y0, x1, y1 = ink_box(w)
            px_, py_ = 0.18 * w.px, 0.12 * w.px
            d.rounded_rectangle((ox + x0 - px_, oy + w.base - w.font.getmetrics()[0] * 0.78 - py_, ox + x1 + px_, oy + w.base + w.font.getmetrics()[1] * 0.45 + py_),
                                radius=int(0.22 * w.px), fill=hexrgba(b))
        track = float(w.style["tracking"]) / 1000.0 * f.size
        tab = w.style.get("figures") == "tabular" and any(c.isdigit() for c in w.vis)
        base = oy + w.base
        if outline:
            sw = max(1, int(round(2.5 * self.ts.k)))
            fill = rgba[:3] + (int(rgba[3] * fill_a),)
            if run is not None:
                shaping.draw(lay, run, x, base, fill, sw, rgba, letter, alpha)
            else:
                _text(d, x, base, w.vis, f, fill, track, sw, rgba, letter, w.rtl, tab)
        elif run is not None:
            shaping.draw(lay, run, x, base, rgba, stroke, scol, letter, alpha)
        else:
            _text(d, x, base, w.vis, f, rgba, track, stroke, scol, letter, w.rtl, tab)

    # ------------------------------------------------------------------ marks
    def prepare_marks(self) -> None:
        for mk in self.marks:
            if mk.get("kind") not in MARK_KINDS:
                raise CapabilityError(f"type: mark kind is one of {', '.join(MARK_KINDS)}")
            ws = self.find(mk.get("word", mk.get("text")))
            if not ws:
                raise CapabilityError(f"type: mark {mk['kind']} points at {mk.get('word', mk.get('text'))!r}, which is not in the element")
            mk["_words"] = ws
            mk["_t0"] = self.start + float(mk.get("at", 0.0))
            n = sum(len(w.text) for _, w in ws) + len(ws) - 1
            if "dur" not in mk:
                if mk["kind"] in ("underline", "highlight"):
                    mk["dur"] = max(0.25, n / float(mk.get("cps", 12.0)))
                else:
                    mk["dur"] = {"strike": 0.22, "circle": 0.33, "reveal": 0.2, "replace": 0.22, "morph": 0.7, "outline": 0.5}[mk["kind"]]
            mk.setdefault("ease", {"strike": "out_cubic", "underline": "in_out", "highlight": "out_cubic", "circle": "out_expo",
                                   "reveal": "out_cubic", "replace": "out_cubic", "morph": "in_out", "outline": "in_out"}[mk["kind"]])
            if mk["kind"] == "replace":
                it, w = ws[0]
                rep = mk.get("with")
                if not rep:
                    raise CapabilityError("type: a replace mark needs `with` (the corrected word)")
                st = dict(w.style)
                st["weight"] = int(st["weight"]) + int(mk.get("heavier", 100))
                mk["_new"] = self.ts.word(str(rep), st, check=str(rep))

    def _marks(self, canvas, t, cx0, cy0, behind: bool, alpha: float) -> None:
        d = ImageDraw.Draw(canvas)
        k = self.ts.k
        for mk in self.marks:
            kind = mk["kind"]
            if kind in ("morph", "outline", "reveal"):
                continue
            if (kind == "highlight") != behind:
                continue
            if t < mk["_t0"]:
                continue
            p = _prog(mk, t)
            ws = mk["_words"]
            it = ws[0][0]
            boxes = [ink_box(w) for _, w in ws]
            w0 = ws[0][1]
            xh, cap, stem = metrics(w0)
            em = w0.px
            rtl = w0.rtl
            x0 = it.ox + min(b[0] for b in boxes) - cx0
            x1 = it.ox + max(b[2] for b in boxes) - cx0
            base = it.oy + w0.base - cy0
            col = hexrgba(mk.get("colour", "#E5322D" if kind in ("strike", "replace") else "#F2E58A99" if kind == "highlight" else w0.style["colour"]))
            col = col[:3] + (int(col[3] * alpha),)
            if kind in ("strike", "replace"):
                caps = w0.text.upper() == w0.text and not w0.rtl
                y = base - (0.45 * cap if caps else 0.52 * xh)
                th = max(2.0, stem)
                ov = 0.07 * em
                L = (x1 - x0 + 2 * ov) * p
                if rtl:
                    xa, xb = x1 + ov - L, x1 + ov
                else:
                    xa, xb = x0 - ov, x0 - ov + L
                if L > 0.5:
                    d.rounded_rectangle((xa, y - th / 2, xb, y + th / 2), radius=th / 2, fill=col)
                if kind == "replace":
                    t_new = mk["_t0"] + float(mk["dur"]) + float(mk.get("delay", 0.2))
                    if t >= t_new:
                        q = M.ease_fn("out_cubic")(min(1.0, (t - t_new) / 0.25))
                        nw = mk["_new"]
                        nx = (x0 + x1) / 2 - nw.w / 2
                        lift = w0.px * 1.05 * float(mk.get("above", 1.0))
                        ny = base - lift + (1 - q) * 0.15 * w0.px
                        c2 = hexrgba(mk.get("new_colour", w0.style["colour"]))
                        c2 = c2[:3] + (int(c2[3] * q * alpha),)
                        if nw.run is not None:
                            shaping.draw(canvas, nw.run, nx, ny, c2, int(round(float(nw.style["stroke"]) * k)), hexrgba(nw.style["stroke_colour"]),
                                         None, q * alpha)
                        else:
                            _text(d, nx, ny, nw.vis, nw.font, c2, float(nw.style["tracking"]) / 1000 * nw.font.size,
                                  int(round(float(nw.style["stroke"]) * k)), hexrgba(nw.style["stroke_colour"]), None, nw.rtl)
            elif kind == "underline":
                th = max(2.0, 0.11 * xh)
                y = base + 0.05 * xh + th / 2 + max(b[3] for b in boxes) * 0 + 0.12 * xh
                L = (x1 - x0) * p
                xa, xb = (x1 - L, x1) if rtl else (x0, x0 + L)
                if L > 0.5:
                    d.rounded_rectangle((xa, y - th / 2, xb, y + th / 2), radius=th / 2, fill=col)
            elif kind == "highlight":
                # the bar spans the face's ascender to descender (not the x-height), so it holds the whole word
                pad = 0.12 * em
                asc_, desc_ = extent(w0)
                y0 = base - asc_ - 0.06 * em
                y1 = base + desc_ + 0.05 * em
                L = (x1 - x0 + 2 * pad) * p
                xa, xb = (x1 + pad - L, x1 + pad) if rtl else (x0 - pad, x0 - pad + L)
                if L > 0.5:
                    d.rounded_rectangle((xa, y0, xb, y1), radius=0.08 * em, fill=col)
            elif kind == "circle":
                cy = base - cap / 2
                rx = (x1 - x0) / 2 + 0.28 * em
                ry = cap * 0.95 + 0.12 * em
                cx = (x0 + x1) / 2
                th = max(2.0, 0.22 * cap)
                draw_oval(d, cx, cy, rx, ry, th, col, p)


class Picture(Element):
    """An image layer for word-matched imagery (`kind: image`): cover-fitted to the frame or to `rect` (fractions),
    faded in and out, with a slow push in; with `behind` the person stays in front of it (the subject cut out from
    the person matte), so the picture fills the background while the speaker keeps talking."""

    @classmethod
    def build(cls, spec: dict, ts, w: int, h: int, mi: dict, mo: dict) -> Picture:
        from pathlib import Path

        src = Path(str(spec.get("src", ""))).expanduser()
        if not src.is_file():
            raise CapabilityError(f"type: image element needs `src`, an image file on this machine (got {src})")
        r = spec.get("rect", [0, 0, 1, 1])
        box = (int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h))
        im = Image.open(src).convert("RGBA")
        bw, bh = box[2] - box[0], box[3] - box[1]
        zoom = float(spec.get("zoom", 1.06))
        s_ = max(bw * zoom / im.width, bh * zoom / im.height)
        im = im.resize((max(bw, round(im.width * s_)), max(bh, round(im.height * s_))), Image.LANCZOS)
        el = cls(start=float(spec["start"]), end=float(spec["end"]), items=[], ts=ts, mi=mi, mo=mo, kind="image", role="image",
                 name=str(spec.get("name", "image")))
        el.info.update({"img": im, "box": box, "zoom": zoom, "opacity": float(spec.get("opacity", 1.0)), "fade": float(spec.get("fade", 0.35)),
                        "src": src.name})
        if spec.get("matched"):
            el.info["matched_word"] = spec["matched"]["word"]
            el.info["matched_t"] = spec["matched"]["t"]
        return el

    def bounds(self):
        return tuple(float(v) for v in self.info["box"])

    def type_box(self):
        return self.bounds()

    def draw(self, frame, t):
        if not (self.start <= t < self.end):
            return None
        inf = self.info
        x0, y0, x1, y1 = inf["box"]
        bw, bh = x1 - x0, y1 - y0
        span = max(1e-3, self.end - self.start)
        u = (t - self.start) / span
        fade = inf["fade"]
        a = min(1.0, (t - self.start) / fade, (self.end - t) / fade) if fade > 0 else 1.0
        a = M.ease_fn("in_out")(max(0.0, min(1.0, a))) * inf["opacity"]
        z = 1.0 + (inf["zoom"] - 1.0) * u  # push in from 1.0 to zoom over the element
        im = inf["img"]
        cw, ch = bw * inf["zoom"] / z, bh * inf["zoom"] / z
        sx, sy = im.width / (bw * inf["zoom"]), im.height / (bh * inf["zoom"])
        cx, cy = im.width / 2, im.height / 2
        crop = im.crop((int(cx - cw * sx / 2), int(cy - ch * sy / 2), int(cx + cw * sx / 2), int(cy + ch * sy / 2))).resize((bw, bh), Image.BILINEAR)
        if a < 0.999:
            al = np.asarray(crop.split()[3]).astype(np.float32) * a
            crop.putalpha(Image.fromarray(al.astype(np.uint8)))
        frame.alpha_composite(crop, (x0, y0))
        return (x0, y0, x1, y1)


def extent(w: Word) -> tuple[float, float]:
    """Ascender height and descender depth (px) of the word's face, from its own letters (b d h k l / g j p q y)."""
    f = w.font
    probe_a, probe_d = ("ללדבכ", "ךןףץק") if w.rtl else ("bdhkl", "gjpqy")
    a = -float(f.getbbox(probe_a, anchor="ls")[1])
    d = float(f.getbbox(probe_d, anchor="ls")[3])
    return a, max(0.0, d)


def _key(s: str) -> str:
    return re.sub(r"[^\w%$€£₪]+", "", str(s).lower())


def _prog(mk: dict, t: float) -> float:
    dur = float(mk["dur"])
    if t < mk["_t0"]:
        return 0.0
    if dur <= 0:
        return 1.0
    return M.ease_fn(mk["ease"])(min(1.0, (t - mk["_t0"]) / dur))


def _text(d, x, base, vis, f, fill, track, stroke, scol, letter=None, rtl=False, tabular=False):
    """Draw a word's visual string on its baseline; with tracking or tabular figures letter by letter (digits
    centred in fixed cells); `letter` draws only the n-th letter in reading order."""
    if letter is None and not track and not tabular:
        d.text((x, base), vis, font=f, fill=fill, anchor="ls", stroke_width=stroke, stroke_fill=scol)
        return
    from .runs import advances, digit_cell

    n = len(vis)
    xs = advances(f, vis, track, tabular) if tabular else None
    cell = digit_cell(f) if tabular else 0.0
    for i, ch in enumerate(vis):
        if letter is not None:
            reading = (n - 1 - i) if rtl else i
            if reading != letter:
                continue
        if xs is not None:
            dx = xs[i] + ((cell - f.getlength(ch)) / 2 if ch.isdigit() else 0.0)
        else:
            dx = f.getlength(vis[:i]) + track * i
        d.text((x + dx, base), ch, font=f, fill=fill, anchor="ls", stroke_width=stroke, stroke_fill=scol)


def wipe(im: Image.Image, direction: str, r: float, rtl: bool, pad: int, entering: bool = True) -> Image.Image:
    """Reveal (entering) or hide (leaving) along a direction with a soft edge of 12% of the width."""
    w, h = im.size
    d = direction
    if d in ("start", "end"):
        d = "rtl" if rtl else "ltr"  # in reading direction: a Hebrew line is revealed (and wiped away) from the right
    feather = 0.12
    if d in ("ltr", "rtl"):
        pos = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        if d == "rtl":
            pos = 1 - pos
    else:
        pos = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        if d == "up":
            pos = 1 - pos
    if entering:
        edge = r * (1 + feather)
        m = np.clip((edge - pos) / feather, 0, 1)
    else:
        edge = (1 - r) * (1 + feather) - feather
        m = np.clip((pos - edge) / feather, 0, 1)
    a = np.asarray(im.split()[3]).astype(np.float32) * np.broadcast_to(m, (h, w))
    out = im.copy()
    out.putalpha(Image.fromarray(a.astype(np.uint8)))
    return out


def draw_oval(d, cx, cy, rx, ry, th, col, p, wobble=0.04, start=-100.0, sweep=380.0):
    """An imperfect hand-drawn oval with an overlapping tail, drawn on to progress p."""
    if p <= 0:
        return
    n = 90
    pts = []
    for i in range(int(n * p) + 1):
        a = math.radians(start + sweep * i / n)
        rr = 1 + wobble * math.sin(3 * a + 0.7) + 0.03 * (i / n)
        pts.append((cx + rx * rr * math.cos(a), cy + ry * rr * math.sin(a)))
    if len(pts) > 1:
        d.line(pts, fill=col, width=int(round(th)), joint="curve")
        for px_, py_ in (pts[0], pts[-1]):
            d.ellipse((px_ - th / 2, py_ - th / 2, px_ + th / 2, py_ + th / 2), fill=col)


def star_points(cx, cy, r, inner=0.5, rot=-90.0) -> list[tuple[float, float]]:
    pts = []
    for i in range(10):
        a = math.radians(rot + 36 * i)
        rr = r if i % 2 == 0 else r * inner
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def shift_geom(s: Shape, dx: float, dy: float) -> tuple:
    g = s.geom
    if s.kind in ("star", "ring"):
        return (g[0] + dx, g[1] + dy, g[2])
    if s.kind in ("rect", "round_rect", "cell", "scrim", "line"):
        return (g[0] + dx, g[1] + dy, g[2] + dx, g[3] + dy)
    if s.kind == "poly":
        return tuple((x + dx, y + dy) for x, y in g)
    return g


def shape_box(s: Shape) -> tuple[float, float, float, float]:
    g = s.geom
    if s.kind == "star":
        cx, cy, r = g
        return cx - r, cy - r, cx + r, cy + r
    if s.kind in ("rect", "round_rect", "cell", "scrim"):
        return g[0], g[1], g[2], g[3]
    if s.kind == "ring":
        cx, cy, r = g
        return cx - r - s.width, cy - r - s.width, cx + r + s.width, cy + r + s.width
    if s.kind == "line":
        return min(g[0], g[2]), min(g[1], g[3]), max(g[0], g[2]), max(g[1], g[3])
    if s.kind == "poly":
        xs, ys = [p[0] for p in g], [p[1] for p in g]
        return min(xs), min(ys), max(xs), max(ys)
    raise CapabilityError(f"type: unknown shape {s.kind}")


def draw_shape(canvas: Image.Image, s: Shape, tr: float, cx0: int, cy0: int, k: float, alpha: float) -> None:
    """Draw one shape at time tr after its element's start."""
    if tr < s.at:
        return
    p = 1.0 if s.dur <= 0 else M.ease_fn(s.extra.get("ease", "out_cubic"))(min(1.0, (tr - s.at) / s.dur))
    a = alpha * (1.0 if s.draw_on else p)
    if a <= 0.004:
        return
    col = s.colour[:3] + (int(s.colour[3] * a),)
    d = ImageDraw.Draw(canvas)
    g = s.geom
    if s.kind == "star":
        cx, cy, r = g[0] - cx0, g[1] - cy0, g[2]
        pts = star_points(cx, cy, r)
        empty = s.extra.get("empty")
        if empty is not None:
            d.polygon(pts, fill=hexrgba(empty)[:3] + (int(hexrgba(empty)[3] * a),))
        f = max(0.0, min(1.0, s.fill))
        if f >= 0.999:
            d.polygon(pts, fill=col)
        elif f > 0:
            m = Image.new("L", canvas.size, 0)
            ImageDraw.Draw(m).polygon(pts, fill=255)
            clip = Image.new("L", canvas.size, 0)
            ImageDraw.Draw(clip).rectangle((cx - r, cy - r, cx - r + 2 * r * f, cy + r), fill=255)
            mm = Image.fromarray(np.minimum(np.asarray(m), np.asarray(clip)))
            layer = Image.new("RGBA", canvas.size, col)
            layer.putalpha(Image.fromarray((np.asarray(mm).astype(np.float32) * col[3] / 255).astype(np.uint8)))
            canvas.alpha_composite(layer)
    elif s.kind in ("rect", "round_rect", "cell"):
        x0, y0, x1, y1 = g[0] - cx0, g[1] - cy0, g[2] - cx0, g[3] - cy0
        rad = s.extra.get("radius", 0.0)
        if s.kind == "cell":
            outline = s.extra.get("outline")
            if outline:
                oc = hexrgba(outline)
                d.rounded_rectangle((x0, y0, x1, y1), radius=rad, outline=oc[:3] + (int(oc[3] * a),), width=max(1, int(s.width)))
            fp = s.fill if not s.draw_on else s.fill * p
            if fp > 0:
                d.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=col)
        else:
            if s.draw_on and s.extra.get("grow") == "x":
                x1 = x0 + (x1 - x0) * p
            if x1 - x0 > 0.5:
                d.rounded_rectangle((x0, y0, x1, y1), radius=rad, fill=col, outline=None)
    elif s.kind == "scrim":
        x0, y0, x1, y1 = g[0] - cx0, g[1] - cy0, g[2] - cx0, g[3] - cy0
        m = Image.new("L", canvas.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) / 3, fill=int(255 * s.colour[3] / 255 * a))
        m = m.filter(ImageFilter.GaussianBlur(max(2.0, (y1 - y0) * 0.25)))
        layer = Image.new("RGBA", canvas.size, s.colour[:3] + (255,))
        layer.putalpha(m)
        canvas.alpha_composite(layer)
    elif s.kind == "ring":
        cx, cy, r = g[0] - cx0, g[1] - cy0, g[2]
        if s.draw_on:
            draw_oval(d, cx, cy, r, r, s.width, col, p, wobble=s.extra.get("wobble", 0.0), sweep=s.extra.get("sweep", 360.0))
        else:
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=int(round(s.width)))
    elif s.kind == "line":
        x0, y0, x1, y1 = g[0] - cx0, g[1] - cy0, g[2] - cx0, g[3] - cy0
        q = p if s.draw_on else 1.0
        d.line((x0, y0, x0 + (x1 - x0) * q, y0 + (y1 - y0) * q), fill=col, width=max(1, int(round(s.width))))
        if s.extra.get("dot"):
            r = s.width * 2.2
            d.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=col)
    elif s.kind == "poly":
        d.polygon([(x - cx0, y - cy0) for x, y in g], fill=col)


def alpha_box(canvas: Image.Image, cx0: int, cy0: int):
    al = np.asarray(canvas.split()[3])
    ys, xs = np.where(al > 40)
    if not len(ys):
        return None
    return (int(cx0 + xs.min()), int(cy0 + ys.min()), int(cx0 + xs.max()), int(cy0 + ys.max()))


def _paste_clip(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    """alpha_composite that tolerates a source partly outside the destination."""
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    w = min(src.width - sx0, dst.width - dx0)
    h = min(src.height - sy0, dst.height - dy0)
    if w <= 0 or h <= 0:
        return
    dst.alpha_composite(src.crop((sx0, sy0, sx0 + w, sy0 + h)), (dx0, dy0))
