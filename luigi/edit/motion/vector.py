"""In-engine vector operations on skia-python (BSD-3-Clause): anti-aliased paths, mattes and plates drawn through them.

    path = squircle(x, y, w, h, roundness=0.18, smoothness=0.6)    # a rounded rectangle whose corners flatten into a squircle
    rgba = card(plate, rect, roundness, smoothness, stroke)         # the plate drawn into the card, with alpha
    a = matte(path, w, h)                                           # the path as a float 0..1 coverage mask

Squircle geometry (our own, from the parameters of Ravindra's Squircle Matte reference; no code or assets from it):
roundness is the corner radius r as a share of the card's short edge (0 square, 1 a pill); smoothness 0..1 sets the
handle factor k = 1 + smoothness, the Bezier handles k times a circle's (r x 0.5523), and the corner starts
(1 + (k - 1) / 2) x r along each edge, so the curve meets the straight edge more gently (smoothness 0 is a plain
rounded rectangle, 1 a squircle-like continuous corner).
"""
from __future__ import annotations

import numpy as np

from ..contract import CapabilityError

KAPPA = 0.5522847498


def _skia():
    try:
        import skia
    except ImportError as e:
        raise CapabilityError("motion: skia-python is not installed (pip install skia-python; BSD-3-Clause)") from e
    return skia


def corner(r: float, smoothness: float, half: float) -> tuple[float, float]:
    """(extent along each edge, handle length) for one corner, clamped to the side's half length."""
    k = 1.0 + min(max(smoothness, 0.0), 1.0)
    e = r * (1.0 + (k - 1.0) / 2.0)
    hl = r * KAPPA * k
    if e > half and e > 0:
        s = half / e
        e, hl = half, hl * s
    return e, min(hl, e)


def squircle(x: float, y: float, w: float, h: float, roundness: float, smoothness: float = 0.0):
    sk = _skia()
    r = max(0.0, min(roundness, 1.0)) * min(w, h) / 2.0
    e, hl = corner(r, smoothness, min(w, h) / 2.0)
    p = sk.Path()
    if e <= 0:
        p.addRect(sk.Rect.MakeXYWH(x, y, w, h))
        return p
    x1, y1 = x + w, y + h
    p.moveTo(x + e, y)
    p.lineTo(x1 - e, y)
    p.cubicTo(x1 - e + hl, y, x1, y + e - hl, x1, y + e)
    p.lineTo(x1, y1 - e)
    p.cubicTo(x1, y1 - e + hl, x1 - e + hl, y1, x1 - e, y1)
    p.lineTo(x + e, y1)
    p.cubicTo(x + e - hl, y1, x, y1 - e + hl, x, y1 - e)
    p.lineTo(x, y + e)
    p.cubicTo(x, y + e - hl, x + e - hl, y, x + e, y)
    p.close()
    return p


def matte(path, w: int, h: int) -> np.ndarray:
    sk = _skia()
    surf = sk.Surface(w, h)
    c = surf.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    c.drawPath(path, sk.Paint(AntiAlias=True, Color=sk.ColorWHITE))
    return surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType)[..., 3].astype(np.float32) / 255.0


def card(plate: np.ndarray, rect: tuple[float, float, float, float], roundness: float, smoothness: float,
         stroke: dict | None = None, out_size: tuple[int, int] | None = None) -> np.ndarray:
    """The plate scaled with the card (the full frame fitted to cover the card, centred on it) and clipped by the
    anti-aliased squircle: RGBA uint8 (straight alpha) at out_size (default the plate's size). An optional stroke
    {"width": share of the frame width, "color": [r, g, b]} follows the matte edge."""
    sk = _skia()
    H, W = plate.shape[:2]
    ow, oh = out_size or (W, H)
    x, y, w, h = rect
    rgba = np.concatenate([np.asarray(plate, np.uint8)[..., :3], np.full((H, W, 1), 255, np.uint8)], axis=2)
    img = sk.Image.fromarray(np.ascontiguousarray(rgba), colorType=sk.kRGBA_8888_ColorType)
    s = max(w / W, h / H)
    dw, dh = W * s, H * s
    dst = sk.Rect.MakeXYWH(x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)
    surf = sk.Surface(ow, oh)
    c = surf.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    path = squircle(x, y, w, h, roundness, smoothness)
    c.save()
    c.clipPath(path, doAntiAlias=True)
    c.drawImageRect(img, dst, sk.SamplingOptions(sk.CubicResampler.Mitchell()))
    c.restore()
    if stroke and float(stroke.get("width", 0)) > 0:
        col = stroke.get("color", [255, 255, 255])
        c.drawPath(path, sk.Paint(AntiAlias=True, Style=sk.Paint.kStroke_Style, StrokeWidth=float(stroke["width"]) * ow,
                                  Color=sk.Color(int(col[0]), int(col[1]), int(col[2]))))
    out = surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType)  # premultiplied RGBA
    a = out[..., 3:4].astype(np.float32)
    rgb = np.where(a > 0, np.clip(out[..., :3].astype(np.float32) * 255.0 / np.maximum(a, 1), 0, 255), 0)
    return np.concatenate([rgb, a], axis=2).astype(np.uint8)


def over(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Straight-alpha layer over an RGB base (float32 out)."""
    a = layer[..., 3:4].astype(np.float32) / 255.0
    return base[..., :3].astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32) * a
