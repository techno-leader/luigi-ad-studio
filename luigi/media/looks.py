"""Looks: grades on the picture (before type) and finishing passes on the whole frame (grain, vignette, halation,
stop-motion boil, gate weave). Deterministic: every random choice comes from a seeded numpy generator, so two
renders of the same film are identical."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .typekit import H, W


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB")).astype(np.float32)


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ grades (picture only)
def grade_warm(im: Image.Image, warm: float = 6, lift: float = 3) -> Image.Image:
    a = _arr(im)
    a[..., 0] += warm
    a[..., 2] -= warm / 2
    return _img(a + lift)


def grade_luxe(im: Image.Image) -> Image.Image:
    a = (_arr(im) - 18) * 1.08
    a[..., 0] *= 1.04
    a[..., 2] *= 0.93
    return _img(a)


def grade_past(im: Image.Image) -> Image.Image:
    a = _arr(im)
    g = a.mean(axis=2, keepdims=True)
    a = g + (a - g) * 0.8
    a = a * 0.86 + 22
    a[..., 0] += 12
    a[..., 1] += 4
    a[..., 2] -= 12
    return _img(a)


def grade_pop(im: Image.Image) -> Image.Image:
    return ImageEnhance.Contrast(ImageEnhance.Color(im).enhance(1.12)).enhance(1.05)


def grade_highkey(im: Image.Image) -> Image.Image:
    """Bright kitchen look: lifted shadows, clean whites, a touch of saturation."""
    a = _arr(im)
    a = 255 - (255 - a) * 0.88
    out = _img(a * 1.02)
    return ImageEnhance.Color(out).enhance(1.08)


def grade_clay(im: Image.Image) -> Image.Image:
    """Warm, saturated, slightly crushed: a lit miniature set."""
    a = _arr(im)
    a[..., 0] *= 1.05
    a[..., 2] *= 0.94
    out = ImageEnhance.Color(_img(a)).enhance(1.15)
    return ImageEnhance.Contrast(out).enhance(1.06)


def grade_film(im: Image.Image) -> Image.Image:
    """Soft warm film: gentle S-curve, warm mids, cool-ish shadows."""
    a = _arr(im) / 255.0
    a = a + 0.06 * np.sin(2 * math.pi * a) * -0.5
    a[..., 0] = a[..., 0] * 1.03 + 0.01
    a[..., 2] = a[..., 2] * 0.97 + 0.015 * (1 - a[..., 2])
    return _img(a * 255)


GRADES = {"none": lambda im: im, "warm": grade_warm, "luxe": grade_luxe, "past": grade_past, "pop": grade_pop,
          "highkey": grade_highkey, "clay": grade_clay, "film": grade_film}


def grade(name: str):
    if name not in GRADES:
        raise ValueError(f"unknown grade {name!r} (known: {', '.join(GRADES)})")
    return GRADES[name]


# ------------------------------------------------------------------ finishing passes (frame, t) -> frame
def grain(strength: float = 8.0, fps: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    plates = [rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
    up = [np.asarray(Image.fromarray(((p * 40) + 128).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) - 128
          for p in plates]

    def fx(im: Image.Image, t: float) -> Image.Image:
        n = up[int(t * fps) % len(up)]
        a = _arr(im)
        a += (n * strength / 40)[..., None]
        return _img(a)
    return fx


def vignette(strength: float = 0.4):
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    m = (np.clip(r - 0.55, 0, 1) / 0.45) ** 1.6
    mask = np.asarray(Image.fromarray((m * 255).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255

    def fx(im: Image.Image, t: float) -> Image.Image:
        return _img(_arr(im) * (1 - strength * mask)[..., None])
    return fx


def halation(strength: float = 0.35, threshold: int = 200, radius: int = 18):
    """Film halation: highlights bloom with a warm red-orange fringe."""
    def fx(im: Image.Image, t: float) -> Image.Image:
        small = im.resize((W // 4, H // 4), Image.BILINEAR)
        a = _arr(small)
        lum = a.mean(axis=2)
        hi = np.clip((lum - threshold) / (255 - threshold), 0, 1)
        glow = Image.fromarray((hi * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius / 4)).resize((W, H), Image.BILINEAR)
        g = np.asarray(glow).astype(np.float32) / 255
        out = _arr(im) + (g * 255 * strength)[..., None] * np.array([1.0, 0.55, 0.35], np.float32)
        return _img(out)
    return fx


def boil(px: float = 2.0, flicker: float = 0.025, step: float = 1 / 12, seed: int = 3):
    """Stop-motion boil: each held step shifts by a pixel or two and its exposure flickers slightly."""
    rng = np.random.default_rng(seed)
    table = [(float(rng.uniform(-px, px)), float(rng.uniform(-px, px)), float(1 + rng.uniform(-flicker, flicker))) for _ in range(997)]

    def fx(im: Image.Image, t: float) -> Image.Image:
        dx, dy, ex = table[int(t / step + 1e-6) % len(table)]
        out = im.transform(im.size, Image.AFFINE, (1.004, 0, dx - W * 0.002, 0, 1.004, dy - H * 0.002), resample=Image.BILINEAR)
        return _img(_arr(out) * ex)
    return fx


def gate_weave(px: float = 2.5, seed: int = 5):
    rng = np.random.default_rng(seed)
    table = [(float(rng.uniform(-px, px)), float(rng.uniform(-px, px))) for _ in range(503)]

    def fx(im: Image.Image, t: float) -> Image.Image:
        dx, dy = table[int(t * 24) % len(table)]
        return im.transform(im.size, Image.AFFINE, (1.005, 0, dx - W * 0.0025, 0, 1.005, dy - H * 0.0025), resample=Image.BILINEAR)
    return fx


def drift_card(col, strength: float = 26):
    """A solid colour with a soft light drifting across it: an end card that keeps moving, never a held frame."""
    yy, xx = np.mgrid[0:H:8, 0:W:8]

    def frame(p: float) -> Image.Image:
        cx, cy = W * (0.25 + 0.5 * p), H * (0.35 + 0.15 * math.sin(p * math.pi))
        g = np.exp(-(((xx - cx) / 620) ** 2 + ((yy - cy) / 900) ** 2))
        g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255
        a = np.ones((H, W, 3), np.float32) * np.array(col, np.float32) + (g * strength)[..., None]
        return _img(a)
    return frame


def paper_texture(base=(236, 226, 206), seed: int = 9) -> Image.Image:
    """Warm paper / card stock, used for cut-paper type and title cards."""
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
    n = np.asarray(Image.fromarray(((n * 30) + 128).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)).resize((W, H), Image.BILINEAR)).astype(np.float32) - 128
    a = np.ones((H, W, 3), np.float32) * np.array(base, np.float32) + (n * 0.18)[..., None]
    return _img(a)
