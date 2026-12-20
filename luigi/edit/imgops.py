"""Image operations for depth layers and compositing: plain numpy (float32), no OpenCV or SciPy, so the main
package keeps its four light dependencies and every test runs in CI.

    box(a, r)              mean over a (2r+1) square, any number of channels (cumulative sums, O(1) in r)
    gauss(a, sigma)        three box passes, close to a Gaussian of that sigma (fast, coarse steps of sigma)
    gauss_fine(a, sigma)   an exact separable Gaussian, for small blurs
    guided(guide, src, r, eps)   edge-aware smoothing of src along the guide's edges (guided filter)
    dilate(mask, r)        True wherever a True pixel is within r (square)
    fill(rgb, known)       push-pull fill: unknown pixels take the colour of the nearest known ones, smoothly
    resize(a, w, h)        float maps resized bilinear (one channel at a time, through Pillow's F mode)
    luma(rgb)              Rec.709 luma, same scale as the input
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _box1(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r <= 0:
        return a
    n = a.shape[axis]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def box(a, r: int) -> np.ndarray:
    a = np.asarray(a, np.float32)
    return _box1(_box1(a, int(r), 0), int(r), 1)


def gauss(a, sigma: float) -> np.ndarray:
    """Three box blurs whose combined variance matches sigma (Wells 1986); sigma under 0.5 returns the input."""
    a = np.asarray(a, np.float32)
    if sigma < 0.5:
        return a
    r = max(1, int(round((np.sqrt(4 * sigma * sigma + 1) - 1) / 2)))
    for _ in range(3):
        a = box(a, r)
    return a


def gauss_fine(a, sigma: float) -> np.ndarray:
    """An exact separable Gaussian (kernel to 3 sigma, edges extended), for the small blurs gauss() cannot do finely."""
    a = np.asarray(a, np.float32)
    if sigma < 0.05:
        return a
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        ap = np.pad(a, pad, mode="edge")
        n = a.shape[axis]
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            out += w * np.take(ap, np.arange(i, i + n), axis=axis)
        a = out
    return a


def guided(guide, src, r: int, eps: float) -> np.ndarray:
    """Guided filter (He, Sun and Tang 2010) with a grey guide: src smoothed, but its edges snapped to the guide's
    edges. Used to pull a low-resolution depth map's soft edges onto the picture's real outlines."""
    g = np.asarray(guide, np.float32)
    p = np.asarray(src, np.float32)
    mg, mp = box(g, r), box(p, r)
    a = (box(g * p, r) - mg * mp) / (box(g * g, r) - mg * mg + eps)
    b = mp - a * mg
    return box(a, r) * g + box(b, r)


def dilate(mask, r: int) -> np.ndarray:
    m = np.asarray(mask, bool)
    if r <= 0:
        return m
    return box(m.astype(np.float32), int(r)) > 1e-6


def erode(mask, r: int) -> np.ndarray:
    return ~dilate(~np.asarray(mask, bool), r)


def fill(rgb, known) -> np.ndarray:
    """Push-pull: average the known colours down a pyramid, then fill every unknown pixel from the level above."""
    c = np.asarray(rgb, np.float32)
    w = np.asarray(known, np.float32)
    if w.ndim == 2:
        w = w[..., None]
    if w.max() <= 0:
        return c.copy()
    levels = []
    cw, ww = c * w, w
    while min(cw.shape[:2]) > 1:
        levels.append((cw, ww))
        h, wd = cw.shape[:2]
        ph, pw = h % 2, wd % 2
        cw2 = np.pad(cw, ((0, ph), (0, pw), (0, 0)), mode="edge")
        ww2 = np.pad(ww, ((0, ph), (0, pw), (0, 0)), mode="edge")
        cw = cw2.reshape(cw2.shape[0] // 2, 2, cw2.shape[1] // 2, 2, -1).sum(axis=(1, 3))
        ww = ww2.reshape(ww2.shape[0] // 2, 2, ww2.shape[1] // 2, 2, -1).sum(axis=(1, 3))
    cur = cw / np.maximum(ww, 1e-8)
    for cw, ww in reversed(levels):
        h, wd = cw.shape[:2]
        up = np.repeat(np.repeat(cur, 2, axis=0), 2, axis=1)[:h, :wd]
        up = box(up, 1)
        a = np.clip(ww, 0, 1)
        cur = cw / np.maximum(ww, 1e-8) * a + up * (1 - a)
    return cur


def resize(a, w: int, h: int) -> np.ndarray:
    a = np.asarray(a, np.float32)
    if a.shape[:2] == (h, w):
        return a
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a, "F").resize((w, h), Image.BILINEAR))
    return np.stack([resize(a[..., k], w, h) for k in range(a.shape[2])], axis=2)


def luma(rgb) -> np.ndarray:
    a = np.asarray(rgb, np.float32)
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def smoothstep(e0: float, e1: float, x) -> np.ndarray:
    t = np.clip((np.asarray(x, np.float32) - e0) / max(e1 - e0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


TURBO_STOPS = np.array([[48, 18, 59], [70, 107, 227], [41, 187, 236], [49, 242, 153], [163, 253, 61], [237, 208, 58], [251, 128, 34], [122, 4, 3]], np.float32)


def colormap(x) -> np.ndarray:
    """0..1 to a turbo-like ramp (uint8 RGB), for looking at depth: blue far, red near."""
    x = np.clip(np.asarray(x, np.float32), 0, 1) * (len(TURBO_STOPS) - 1)
    i = np.minimum(x.astype(np.int32), len(TURBO_STOPS) - 2)
    f = (x - i)[..., None]
    return (TURBO_STOPS[i] * (1 - f) + TURBO_STOPS[i + 1] * f).astype(np.uint8)
