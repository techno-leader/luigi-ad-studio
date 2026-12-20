"""Footage operations for transitions: whip pan, zoom-through, flash and light leak, displacement smear, match-cut
alignment, and a forward-only frame source that serves a clip at any source time (for speed-ramped cuts), with the
shutter's real temporal blur. Our own code (numpy and skia-python, BSD).

    src = Source(path, w, h, rate=fps * 4, start=1.2)       # frames at source times that only move forward
    f = src.at(tau, span)                                    # the frame at tau, averaged over span seconds (shutter)
    f = whip(fa, fb, off, "left", blur_px)                   # both plates offset along the travel, streaked
    f = transform(plate, scale, (cx, cy), shift)             # the plate scaled about a point and moved (skia)
    f = light(f, amount, "leak", t, color)                   # light added in screen mode: flash, leak or burst
    f = smear(f, amount, "left", seed)                       # pixels stretched along the travel by a row noise

Blur shapes: a whip's streak is a tent (two box passes), not a single box smear, so it reads as motion, not as a
slide; its length follows the plate's own speed over the shutter.
"""
from __future__ import annotations

import math

import numpy as np

from .. import imgops as IO
from ..contract import CapabilityError
from ..videoio import Layer
from . import vector as V
from .wipes import hex_rgb, unit


# ------------------------------------------------------------------------------------------------ source
class Source:
    """A clip read forward at `rate` frames per second from `start` (seconds into the clip), at the output size.
    at(tau) returns the frame at source time tau (a blend of the two nearest frames); with `span` (seconds of source
    time the shutter was open) it averages the frames across it, which is the clip's real motion blur at that speed.
    Times must not go backwards by more than the buffer (`keep` frames)."""

    def __init__(self, path, w: int, h: int, rate: float, start: float = 0.0, keep: int = 96):
        self.layer = Layer(path, w, h, rate, start)
        self.rate, self.start, self.keep = float(rate), float(start), keep
        self.buf: dict[int, np.ndarray] = {}
        self.still = self.layer.still

    def _get(self, k: int) -> np.ndarray:
        k = max(int(k), 0)
        if k not in self.buf:
            self.buf[k] = np.asarray(self.layer.frame(k)[..., :3])
            if len(self.buf) > self.keep:
                for old in sorted(self.buf)[: len(self.buf) - self.keep]:
                    del self.buf[old]
        return self.buf[k]

    def at(self, tau: float, span: float = 0.0) -> np.ndarray:
        x = max((tau - self.start) * self.rate, 0.0)
        if self.still:
            return self._get(0)
        n = span * self.rate
        if n < 1.0:
            k = int(math.floor(x))
            f = x - k
            a = self._get(k)
            if f < 1 / 64:
                return a
            b = self._get(k + 1)
            return (a.astype(np.float32) * (1 - f) + b.astype(np.float32) * f).astype(np.uint8)
        k0, k1 = int(math.floor(x - n / 2)), int(math.ceil(x + n / 2))
        acc = None
        for k in range(max(k0, 0), max(k1, 0) + 1):
            f = self._get(k).astype(np.float32)
            acc = f if acc is None else acc + f
        return (acc / (max(k1, 0) - max(k0, 0) + 1)).astype(np.uint8)

    def close(self) -> None:
        self.layer.close()
        self.buf.clear()


def ramp_keys(at: float, peak: float, t_in: float, t_out: float, ease: str = "smooth") -> tuple[list[dict], list[dict]]:
    """Speed keys (P4 time's form, {t, speed, ease}, output time) for a speed-ramped cut at `at`: a runs at 1x, then
    rises to `peak` over the last t_in seconds before the cut; b starts at `peak` on the cut and settles to 1x over
    t_out seconds."""
    ka = [{"t": 0.0, "speed": 1.0}, {"t": max(at - t_in, 0.0), "speed": 1.0, "ease": ease}, {"t": at, "speed": peak, "ease": ease}]
    kb = [{"t": at, "speed": peak}, {"t": at + t_out, "speed": 1.0, "ease": ease}]
    return ka, kb


# ------------------------------------------------------------------------------------------------ geometry
def _sk_image(plate: np.ndarray):
    sk = V._skia()
    rgba = np.concatenate([np.asarray(plate, np.uint8)[..., :3], np.full(plate.shape[:2] + (1,), 255, np.uint8)], axis=2)
    return sk.Image.fromarray(np.ascontiguousarray(rgba), colorType=sk.kRGBA_8888_ColorType)


def transform(plate: np.ndarray, scale: float, center=(0.5, 0.5), shift=(0.0, 0.0), rotate: float = 0.0, image=None,
              fill=(0, 0, 0)) -> np.ndarray:
    """The plate scaled by `scale` about `center` (shares of the frame), rotated (degrees) and moved by `shift`
    (shares): RGB uint8, the same size, drawn with Mitchell resampling. Areas the plate no longer covers take
    `fill`."""
    sk = V._skia()
    h, w = plate.shape[:2]
    img = image or _sk_image(plate)
    surf = sk.Surface(w, h)
    c = surf.getCanvas()
    c.clear(sk.Color(*[int(v) for v in fill]))
    cx, cy = float(center[0]) * w, float(center[1]) * h
    c.translate(cx + float(shift[0]) * w, cy + float(shift[1]) * h)
    if rotate:
        c.rotate(rotate)
    c.scale(scale, scale)
    c.translate(-cx, -cy)
    c.drawImage(img, 0, 0, sk.SamplingOptions(sk.CubicResampler.Mitchell()))
    return surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType)[..., :3]


# ------------------------------------------------------------------------------------------------ whip
def tent_blur(img: np.ndarray, axis: int, length: float) -> np.ndarray:
    """A streak along one axis whose total length is about `length` px: two box passes (a tent), not a box smear."""
    r = int(round(length / 4))
    if r < 1:
        return img
    a = img.astype(np.float32)
    return IO._box1(IO._box1(a, r, axis), r, axis)


def whip(fa: np.ndarray, fb: np.ndarray, off: float, direction: str, blur_px: float) -> np.ndarray:
    """A simulated whip pan at `off` (0..1 of the way): the content moves along `direction` (left, right, up, down);
    a leaves by off of the frame while b arrives from the opposite side; both streaked along the travel by blur_px."""
    if direction not in ("left", "right", "up", "down"):
        raise CapabilityError("transition: whip direction is left, right, up or down")
    h, w = fa.shape[:2]
    horiz = direction in ("left", "right")
    ext = w if horiz else h
    sign = -1 if direction in ("left", "up") else 1
    sh = int(round(off * ext))
    out = np.empty_like(fa[..., :3])
    # a moves by sign * sh; b sits one frame behind it (on the side a came from... the side it is moving away from)
    if horiz:
        if sign < 0:
            out[:, : w - sh] = fa[:, sh:, :3]
            out[:, w - sh:] = fb[:, : sh, :3]
        else:
            out[:, sh:] = fa[:, : w - sh, :3]
            out[:, :sh] = fb[:, w - sh:, :3]
    else:
        if sign < 0:
            out[: h - sh] = fa[sh:, :, :3]
            out[h - sh:] = fb[:sh, :, :3]
        else:
            out[sh:] = fa[: h - sh, :, :3]
            out[:sh] = fb[h - sh:, :, :3]
    return np.clip(tent_blur(out, 1 if horiz else 0, blur_px), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ light
def light(frame: np.ndarray, amount: float, kind: str, progress: float, color="#ffe3bf", center=(0.5, 0.5), direction="right",
          seed: int = 3) -> np.ndarray:
    """Light added in screen mode, so highlights never clip harshly: flash (an even veil, a little brighter in the
    middle), leak (two warm blobs drifting across along `direction` with progress) or burst (a soft disc opening
    from `center`). amount 0..1 is the peak strength (keep it under about 0.85: a full white flash is harsh on a
    phone)."""
    h, w = frame.shape[:2]
    if amount <= 0:
        return frame[..., :3]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx + 0.5) / w, (yy + 0.5) / h
    asp = w / h
    if kind == "flash":
        d = np.hypot((nx - 0.5) * asp, ny - 0.5)
        lmap = 0.8 + 0.2 * np.exp(-(d / 0.6) ** 2)
    elif kind == "leak":
        dx, dy = unit(direction)
        rng = np.random.default_rng(seed)
        lmap = np.zeros((h, w), np.float32)
        for k in range(2):
            ph = rng.uniform(-0.1, 0.1)
            px = 0.5 + dx * (progress * 1.8 - 0.9 + 0.3 * k) - dy * (0.3 - 0.6 * k + ph)
            py = 0.5 + dy * (progress * 1.8 - 0.9 + 0.3 * k) + dx * (0.3 - 0.6 * k + ph)
            r = 0.26 + 0.1 * k
            d = np.hypot((nx - px) * asp, ny - py)
            lmap += np.exp(-(d / r) ** 2) * (1.0 - 0.3 * k)
        lmap = np.clip(lmap, 0, 1) ** 1.3  # blobs with a bright core and a soft fall-off, the frame between them untouched
    elif kind == "burst":
        d = np.hypot((nx - float(center[0])) * asp, ny - float(center[1]))
        rad = 0.15 + 1.2 * progress
        lmap = np.exp(-(np.maximum(d - rad * 0.4, 0) / (rad * 0.6 + 1e-3)) ** 2)
    else:
        raise CapabilityError("transition: light kind is flash, leak or burst")
    col = np.array(hex_rgb(color), np.float32) / 255.0
    add = (amount * lmap)[..., None] * col
    f = frame[..., :3].astype(np.float32) / 255.0
    return np.clip((1 - (1 - f) * (1 - add)) * 255, 0, 255).astype(np.uint8)


def envelope(t: float, cut: float, rise: float, decay: float) -> float:
    """A light's strength over time: eases up over `rise` seconds to 1 on the cut, then decays over `decay`."""
    if t <= cut - rise or t >= cut + decay:
        return 0.0
    if t <= cut:
        u = (t - (cut - rise)) / max(rise, 1e-6)
        return u * u * (3 - 2 * u)
    u = (t - cut) / max(decay, 1e-6)
    return (1 - u) ** 2


# ------------------------------------------------------------------------------------------------ smear
def smear(frame: np.ndarray, amount: float, direction: str, seed: int = 5) -> np.ndarray:
    """Displacement smear: every row (or column, for up and down) is stretched along the travel by `amount` of the
    frame times a row noise (0.35..1): each pixel becomes the exact average of the run of pixels behind it, that
    long (a running sum per row, so a long smear stays continuous, with no stepped copies), and the picture streaks
    sideways and can settle back."""
    if direction not in ("left", "right", "up", "down"):
        raise CapabilityError("transition: smear direction is left, right, up or down")
    if amount <= 1e-4:
        return frame[..., :3]
    f = frame[..., :3].astype(np.float32)
    vert = direction in ("up", "down")
    if vert:
        f = f.transpose(1, 0, 2)
    if direction in ("left", "up"):
        f = f[:, ::-1]  # smear toward the start of the row: mirror, smear forward, mirror back
    h, w = f.shape[:2]
    rng = np.random.default_rng(seed)
    g = rng.random(max(4, h // 24) + 2).astype(np.float32)
    rows = np.interp(np.linspace(0, len(g) - 1, h), np.arange(len(g)), g).astype(np.float32)
    length = np.maximum(1, np.round(amount * w * (0.35 + 0.65 * rows))).astype(np.int64)  # px per row
    cs = np.concatenate([np.zeros((h, 1, 3), np.float64), np.cumsum(f, axis=1, dtype=np.float64)], axis=1)  # cs[:, k] = sum of f[:, :k]
    hi = np.arange(1, w + 1)[None, :].repeat(h, 0)
    lo = np.maximum(hi - length[:, None], 0)
    num = np.take_along_axis(cs, hi[..., None].repeat(3, 2), axis=1) - np.take_along_axis(cs, lo[..., None].repeat(3, 2), axis=1)
    out = (num / (hi - lo)[..., None]).astype(np.float32)
    if direction in ("left", "up"):
        out = out[:, ::-1]
    if vert:
        out = out.transpose(1, 0, 2)
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ match
def align(b_point, b_size: float, a_point, a_size: float) -> tuple[float, tuple[float, float]]:
    """The scale and shift (shares) that put b's subject (point, size) onto a's: drawn as transform(b, scale,
    center=b_point, shift=a_point - b_point)."""
    if b_size <= 0 or a_size <= 0:
        raise CapabilityError("transition: match sizes must be positive")
    s = float(a_size) / float(b_size)
    return s, (float(a_point[0]) - float(b_point[0]), float(a_point[1]) - float(b_point[1]))


def cover_ok(scale: float, center, shift) -> bool:
    """Whether a plate scaled about center and shifted still covers the whole frame (no empty border)."""
    cx, cy = float(center[0]), float(center[1])
    x0 = cx + shift[0] - cx * scale
    y0 = cy + shift[1] - cy * scale
    return x0 <= 1e-6 and y0 <= 1e-6 and x0 + scale >= 1 - 1e-6 and y0 + scale >= 1 - 1e-6


def min_cover_scale(center, shift) -> float:
    """The smallest scale about `center` that keeps a shifted plate covering the frame."""
    cx, cy = float(center[0]), float(center[1])
    need = 1.0
    for c, s in ((cx, shift[0]), (cy, shift[1])):
        if s > 0 and c > 1e-6:
            need = max(need, (c + s) / c)
        if s < 0 and c < 1 - 1e-6:
            need = max(need, (1 - c - s) / (1 - c))
    return need
