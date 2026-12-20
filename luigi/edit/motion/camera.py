"""The virtual camera (P8.4): push, pan, tilt, orbit-feel, drift and macro moves on stills and footage, on the
motion spec's eases, with depth planes from mattes, the shutter's motion blur, a light sweep and a liquid flow for
texture macros. Our own code (numpy and skia-python, BSD).

    keys = move_tracks("push_in", amount=0.12, t0=0.2, t1=3.0)        # tracks for scale, x, y, rotate
    st = cam_state(resolved_layer, t)                                  # {scale, x, y, rotate}
    M = matrix(st, focus, k, W, H, fit)                                # one plane's 3x3 (plate px -> frame px)
    rgba = draw(img_rgba, M, W, H)                                     # skia, Mitchell, premultiplied edges

Camera model: the plate is fitted to cover the frame, then scaled by `scale` about the focus point and rotated about
it, then moved by (x, y) shares of the frame. Every move is uniform in scale (a label is never stretched one way).
Depth planes (background, subject, foreground) take the move times their multiplier k: k 1 for all is a flat 2D move;
a smaller k for the background and a larger one for the foreground give the depth a layered composite has. (A depth
map driven 2.5D parallax is Later on the motion board; the planes here come from mattes.)
"""
from __future__ import annotations

import math

import numpy as np

from .. import imgops as IO
from ..contract import CapabilityError
from . import vector as V
from . import wipes as WP

MOVES = ("push_in", "push_out", "pan_left", "pan_right", "tilt_up", "tilt_down", "orbit", "drift", "macro", "keys", "still")
DEFAULT_AMOUNT = {"push_in": 0.12, "push_out": 0.12, "pan_left": 0.08, "pan_right": 0.08, "tilt_up": 0.06, "tilt_down": 0.06,
                  "orbit": 0.08, "drift": 0.05, "macro": 0.16, "keys": 0.0, "still": 0.0}
# plane multipliers: flat (one plate), layered for push and pan, and the orbit's pivot on the subject
PLANES = {"flat": {"background": 1.0, "subject": 1.0, "foreground": 1.0},
          "layered": {"background": 0.6, "subject": 1.0, "foreground": 1.5},
          "orbit": {"background": -0.45, "subject": 0.2, "foreground": 1.3}}
MAX_ROTATE = 3.0  # degrees: more than this reads as a Dutch tilt, and a label starts to slant


def move_tracks(move: str, amount: float | None, t0: float, t1: float, ease: str = "default_in_out", rotate: float | None = None) -> dict:
    """Keyframe tracks (scale, x, y, rotate) for a named move between t0 and t1 (seconds). Orbit runs a in -1..1 on
    the ease and sets x, rotate and a gentle scale from it, sampled every 1/12 of the move (linear between, so the
    arc stays smooth)."""
    if move not in MOVES:
        raise CapabilityError(f"camera: move is one of {', '.join(MOVES)}")
    a = DEFAULT_AMOUNT[move] if amount is None else float(amount)
    k0, k1 = (lambda v: {"t": t0, "v": v}), (lambda v: {"t": t1, "v": v, "ease": ease})
    if move == "push_in":
        return {"scale": [k0(1.0), k1(1.0 + a)]}
    if move == "push_out":
        return {"scale": [k0(1.0 + a), k1(1.0)]}
    if move in ("pan_left", "pan_right"):
        s = 1.0 if move == "pan_right" else -1.0  # the camera pans right: the picture moves left
        return {"x": [k0(s * a / 2), k1(-s * a / 2)]}
    if move in ("tilt_up", "tilt_down"):
        s = 1.0 if move == "tilt_down" else -1.0
        return {"y": [k0(s * a / 2), k1(-s * a / 2)]}
    if move in ("orbit",):
        rot = 1.0 if rotate is None else float(rotate)
        xs, rs, ss = [], [], []
        from . import eases as E

        n = 12
        for i in range(n + 1):
            u = i / n
            p = E.curve(E.canonical("in_out" if ease in ("default_in_out", "default") else ease, {}), u, t1 - t0)
            w = 2 * p - 1  # -1 .. 1
            t = t0 + u * (t1 - t0)
            xs.append({"t": t, "v": -w * a / 2, "ease": "linear"})
            rs.append({"t": t, "v": w * rot, "ease": "linear"})
            ss.append({"t": t, "v": 1.0 + 0.025 * (1 - w * w), "ease": "linear"})
        return {"x": xs, "rotate": rs, "scale": ss}
    if move == "drift":
        return {"scale": [k0(1.0), k1(1.0 + a)], "x": [k0(0.0), k1(-a * 0.25)], "y": [k0(0.0), k1(-a * 0.15)]}
    if move == "macro":
        rot = 2.0 if rotate is None else float(rotate)
        return {"scale": [k0(1.0), k1(1.0 + a)], "x": [k0(a * 0.12), k1(-a * 0.12)], "rotate": [k0(-rot / 2), k1(rot / 2)]}
    return {}


def cam_state(layer: dict, t: float) -> dict:
    from . import spec as S

    st = S.state(layer, t)
    return {"scale": float(st.get("scale", 1.0)), "x": float(st.get("x", 0.0)), "y": float(st.get("y", 0.0)), "rotate": float(st.get("rotate", 0.0)),
            "blur": float(st.get("blur", 0.0)), "sweep": float(st["sweep"]) if "sweep" in st else -1.0}


def fit_matrix(pw: int, ph: int, W: int, H: int) -> np.ndarray:
    """Plate px -> frame px, the plate scaled to cover the frame and centred."""
    s = max(W / pw, H / ph)
    return np.array([[s, 0, (W - pw * s) / 2], [0, s, (H - ph * s) / 2], [0, 0, 1]], np.float64)


def matrix(st: dict, focus, k: float, W: int, H: int, fit: np.ndarray, cover: float = 1.0) -> np.ndarray:
    """One plane's plate -> frame matrix: fit, the cover margin, then the camera (times k) about the focus."""
    fx, fy = float(focus[0]) * W, float(focus[1]) * H
    s = cover * (1.0 + (st["scale"] - 1.0) * abs(k))
    r = math.radians(st["rotate"] * k)
    c, n = math.cos(r) * s, math.sin(r) * s
    cam = np.array([[c, -n, fx + st["x"] * k * W - (c * fx - n * fy)],
                    [n, c, fy + st["y"] * k * H - (n * fx + c * fy)],
                    [0, 0, 1]], np.float64)
    return cam @ fit


def covers(M: np.ndarray, pw: int, ph: int, W: int, H: int, tol: float = 0.5) -> bool:
    """Whether the plate (pw x ph) drawn through M covers the whole frame."""
    inv = np.linalg.inv(M)
    pts = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float64) @ inv.T
    return bool((pts[:, 0] >= -tol).all() and (pts[:, 0] <= pw + tol).all() and (pts[:, 1] >= -tol).all() and (pts[:, 1] <= ph + tol).all())


def cover_margin(states: list[dict], focus, k: float, W: int, H: int, pw: int, ph: int) -> float:
    """The smallest constant extra scale (applied to every frame, so nothing pumps) that keeps the plate covering the
    frame through the whole move."""
    fit = fit_matrix(pw, ph, W, H)
    lo, hi = 1.0, 2.0
    if all(covers(matrix(st, focus, k, W, H, fit, lo), pw, ph, W, H) for st in states):
        return 1.0
    for _ in range(24):
        mid = (lo + hi) / 2
        if all(covers(matrix(st, focus, k, W, H, fit, mid), pw, ph, W, H) for st in states):
            hi = mid
        else:
            lo = mid
    return hi


class Image:
    """A plate image ready for skia (premultiplied RGBA), kept between frames for stills."""

    def __init__(self, rgba: np.ndarray):
        sk = V._skia()
        a = np.asarray(rgba)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
        pm = a.astype(np.float32)
        pm[..., :3] *= pm[..., 3:4] / 255.0
        self.h, self.w = a.shape[:2]
        self.img = sk.Image.fromarray(np.ascontiguousarray(pm.astype(np.uint8)), colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType)


def draw(im: Image, M: np.ndarray, W: int, H: int) -> np.ndarray:
    """The image drawn through M into a W x H frame: premultiplied float32 RGBA (0..255)."""
    sk = V._skia()
    surf = sk.Surface(W, H)
    c = surf.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    m = sk.Matrix()
    m.setAll(*[float(v) for v in M.reshape(-1)])
    c.concat(m)
    c.drawImage(im.img, 0, 0, sk.SamplingOptions(sk.CubicResampler.Mitchell()))
    return surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32)


def over_pm(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Premultiplied RGBA layer over a premultiplied RGBA base (float32)."""
    a = layer[..., 3:4] / 255.0
    return layer + base * (1 - a)


def fill_behind(rgb: np.ndarray, holes: np.ndarray, grow: int = 6) -> np.ndarray:
    """The background plate with the subject (and foreground) taken out and filled from around them (push-pull), so
    a plane that moves differently never shows a ghost of the subject behind it."""
    hole = IO.dilate(holes > 0.08, grow)
    if not hole.any():
        return np.asarray(rgb, np.float32)
    small = max(1, int(round(max(rgb.shape[:2]) / 640)))
    if small > 1:
        h, w = rgb.shape[:2]
        sw, sh = max(8, w // small), max(8, h // small)
        lo = IO.fill(IO.resize(rgb, sw, sh), IO.resize((~hole).astype(np.float32), sw, sh) > 0.999)
        up = IO.resize(lo, w, h)
        out = np.asarray(rgb, np.float32).copy()
        out[hole] = up[hole]
        return out
    out = np.asarray(rgb, np.float32).copy()
    f = IO.fill(out, ~hole)
    out[hole] = f[hole]
    return out


def sheen(frame: np.ndarray, alpha: np.ndarray, u: float, width: float = 0.22, angle: float = 20.0, strength: float = 0.55,
          color=(255, 244, 224), box=None) -> np.ndarray:
    """A light sweep across a subject: a soft band at u (0..1 across the subject's box, slanted by `angle` degrees
    from vertical) added in screen mode inside the subject's alpha. frame: float RGB 0..255."""
    if u < -0.5 or u > 1.5 or strength <= 0:
        return frame
    H, W = alpha.shape
    if box is None:
        box = WP.bbox(alpha, 0.3)
    if box is None:
        return frame
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = math.tan(math.radians(angle))
    # position across the box along x, slanted: a vertical band leaning by `angle`
    pos = ((xx - x0) + (yy - (y0 + bh / 2)) * t) / (bw + bh * abs(t))
    c = -0.25 + u * 1.5  # the band starts outside the left edge and leaves past the right
    d = (pos - c) / max(width, 1e-3)
    band = np.exp(-0.5 * (d * 2.6) ** 2) * strength * alpha
    add = np.asarray(color, np.float32) * band[..., None]
    return np.clip(frame + add * (1.0 - frame / 255.0), 0, 255)  # screen: light only adds, never greys


class Flow:
    """A slow liquid drift for a texture still (cream, oil): the picture displaced by two smooth noise fields that
    slide over time (sub-pixel, so the drift never steps). amount: displacement (share of the frame width), scale:
    the noise's feature size (share of the width), speed: how far the fields slide per second (share of the width)."""

    def __init__(self, W: int, H: int, amount: float = 0.01, scale: float = 0.3, speed: float = 0.05, seed: int = 3, duration: float = 6.0):
        self.W, self.H = W, H
        self.amount = amount * W
        self.speed = speed * W
        self.pad = int(math.ceil(self.speed * duration)) + 4
        feat = max(8.0, scale * W)
        self.nx = WP.value_noise(H + self.pad, W + self.pad, feat, seed, 3) * 2 - 1
        self.ny = WP.value_noise(H + self.pad, W + self.pad, feat, seed + 1, 3) * 2 - 1
        self.yy, self.xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def warp(self, rgb: np.ndarray, t: float) -> np.ndarray:
        from .blur import bilinear

        off = min(max(t, 0.0) * self.speed, self.pad - 2)
        fx = bilinear(self.nx[..., None], self.xx + off, self.yy + off)[..., 0]
        fy = bilinear(self.ny[..., None], self.xx + off * 0.6, self.yy + off * 0.8)[..., 0]
        return bilinear(np.asarray(rgb, np.float32), self.xx + fx * self.amount, self.yy + fy * self.amount)
