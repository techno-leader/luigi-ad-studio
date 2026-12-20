"""Split-screen layouts: panel rectangles for a frame, gutters and margins, the per-panel reframe (a crop of the source
around a focus point at the panel's aspect) and the times a panel's content swaps. Our own code.

    rects = panels("2x2", w, h, gutter=0.008, margin=0.0)       # [(x, y, w, h) px], fixed for the whole film
    box = crop_box(src_w, src_h, pw, ph, focus=(0.5, 0.4), zoom=1.1)
    times = swap_times("beat", ctx, start, end, every=0.8)

Layouts: 2v (two stacked), 2h (side by side), 3v (three stacked; more than three rows is too many on a phone), 2x2,
1+2 (one wide on top, two below), 2+1 (two on top, one wide below), or a list of [x, y, w, h] shares.
"""
from __future__ import annotations

from ..contract import CapabilityError
from . import spec as S

LAYOUTS = {
    "2v": [(0, 0, 1, 0.5), (0, 0.5, 1, 0.5)],
    "2h": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)],
    "3v": [(0, 0, 1, 1 / 3), (0, 1 / 3, 1, 1 / 3), (0, 2 / 3, 1, 1 / 3)],
    "2x2": [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    "1+2": [(0, 0, 1, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    "2+1": [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 1, 0.5)],
}


def cells(layout) -> list[tuple[float, float, float, float]]:
    if isinstance(layout, str):
        if layout not in LAYOUTS:
            raise CapabilityError(f"split: layout is one of {', '.join(LAYOUTS)} or a list of [x, y, w, h] shares")
        return [tuple(float(v) for v in c) for c in LAYOUTS[layout]]
    if not isinstance(layout, list) or not layout:
        raise CapabilityError("split: layout is a name or a list of [x, y, w, h] shares")
    out = []
    for c in layout:
        if not isinstance(c, list) or len(c) != 4:
            raise CapabilityError("split: each custom cell is [x, y, w, h] shares of the frame")
        x, y, w, h = (float(v) for v in c)
        if w <= 0 or h <= 0 or x < -1e-6 or y < -1e-6 or x + w > 1 + 1e-6 or y + h > 1 + 1e-6:
            raise CapabilityError("split: a custom cell must lie inside the frame")
        out.append((x, y, w, h))
    return out


def panels(layout, w: int, h: int, gutter: float = 0.008, margin: float = 0.0) -> list[tuple[int, int, int, int]]:
    """Panel rectangles in whole pixels: the cells inside the margin, each inset by half the gutter on every side
    that touches another cell (the outer edges keep the margin only). gutter and margin are shares of the width."""
    g = gutter * w
    mg = margin * w
    iw, ih = w - 2 * mg, h - 2 * mg
    out = []
    for (x, y, cw, ch) in cells(layout):
        x0, y0, x1, y1 = mg + x * iw, mg + y * ih, mg + (x + cw) * iw, mg + (y + ch) * ih
        if x > 1e-6:
            x0 += g / 2
        if y > 1e-6:
            y0 += g / 2
        if x + cw < 1 - 1e-6:
            x1 -= g / 2
        if y + ch < 1 - 1e-6:
            y1 -= g / 2
        out.append((int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))))
    return out


def crop_box(src_w: int, src_h: int, pw: int, ph: int, focus=(0.5, 0.5), zoom: float = 1.0) -> tuple[float, float, float, float]:
    """The crop of a src_w x src_h frame that fills a pw x ph panel: the panel's aspect, as large as the frame allows
    divided by zoom, centred on `focus` (shares) and kept inside the frame."""
    asp = pw / ph
    cw = min(src_w, src_h * asp) / max(zoom, 1.0)
    ch = cw / asp
    cx = min(max(float(focus[0]) * src_w, cw / 2), src_w - cw / 2)
    cy = min(max(float(focus[1]) * src_h, ch / 2), src_h - ch / 2)
    return cx - cw / 2, cy - ch / 2, cw, ch


def swap_times(swap, ctx: dict, start: float, end: float, every: float | None = None) -> list[float]:
    """When a panel's content changes: "beat" or "bar" (every beat or downbeat from start to end), "every" (each
    `every` seconds), a list of anchors, or None (never)."""
    if swap is None:
        return []
    if swap in ("beat", "bar"):
        seq = ctx.get("beats" if swap == "beat" else "downbeats") or []
        if not seq:
            if every:
                swap = "every"
            else:
                raise CapabilityError(f"split: swap {swap} needs beats (give a beats input, or swap_every)")
        else:
            return [float(t) for t in seq if start + 1e-6 < t < end - 1e-6]
    if swap == "every":
        if not every or every <= 0.1:
            raise CapabilityError("split: swap every needs swap_every over 0.1 s")
        out, t = [], start + every
        while t < end - 1e-6:
            out.append(round(t, 6))
            t += every
        return out
    if isinstance(swap, list):
        return sorted(S.anchor(a, ctx) for a in swap)
    raise CapabilityError("split: swap is beat, bar, every, a list of anchors or null")
