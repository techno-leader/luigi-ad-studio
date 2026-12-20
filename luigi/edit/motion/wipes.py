"""Wipes: the next plate revealed through a moving matte. Foreground wipes (a subject in the shot, or a cut-out flown
across, carries the cut), mask and shape wipes (brand stripes, a growing shape, luma and ink). Our own code (numpy and
skia-python, BSD); nothing from After Effects presets, Shadertoy or easings.net.

    u = travel_map(h, w, direction)            # every pixel's place along the direction of travel, 0..1
    lead = leading_edge(alpha, u)              # how far the subject's front has got, 0..1
    r = sweep(u, lead, feather)                # 1 behind the leading edge (already crossed), soft at the edge
    q = matte_quality(alphas)                  # coverage, empty frames, jumps: is the matte good enough to carry the cut
    path = bbox_path(alphas)                   # the subject's box per frame, gaps filled and smoothed (the fallback)

Reveal for a foreground wipe: R = max(sweep behind the subject's leading edge, the subject's feathered matte when
`subject` is "window"). The leading edge never retreats, and a forced line (eased over the move) makes sure the wipe
finishes even when the subject stops short. The reveal is smeared along the travel by the motion blur pass (its own
speed over the shutter), so the edge has the blur a real pass would have.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .. import imgops as IO
from ..contract import CapabilityError
from . import vector as V
from .blur import bilinear

DIRS = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}


def unit(direction) -> tuple[float, float]:
    """A direction: left, right, up, down, an angle in degrees (0 = right, 90 = down) or [dx, dy]."""
    if isinstance(direction, str):
        if direction not in DIRS:
            raise CapabilityError(f"wipe: direction is one of {', '.join(DIRS)}, an angle or [dx, dy]")
        return DIRS[direction]
    if isinstance(direction, (int, float)) and not isinstance(direction, bool):
        a = math.radians(float(direction))
        return math.cos(a), math.sin(a)
    if isinstance(direction, (list, tuple)) and len(direction) == 2:
        dx, dy = float(direction[0]), float(direction[1])
        n = math.hypot(dx, dy)
        if n < 1e-9:
            raise CapabilityError("wipe: a direction vector cannot be zero")
        return dx / n, dy / n
    raise CapabilityError("wipe: direction is left, right, up, down, an angle or [dx, dy]")


def travel_map(h: int, w: int, direction) -> np.ndarray:
    """u: each pixel's position along the travel direction, 0 at the frame's back corner and 1 at its front."""
    dx, dy = unit(direction)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = (xx + 0.5) * dx + (yy + 0.5) * dy
    corners = [0 * dx + 0 * dy, w * dx, h * dy, w * dx + h * dy]
    lo, hi = min(corners), max(corners)
    return ((s - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def leading_edge(alpha: np.ndarray, u: np.ndarray, thr: float = 0.5, q: float = 0.995) -> float | None:
    """The front of the subject along the travel (a high percentile of u inside the matte, so a stray pixel does
    not count); None when the matte is empty."""
    m = alpha > thr
    if m.sum() < 16:
        return None
    return float(np.quantile(u[m], q))


def sweep(u: np.ndarray, lead: float, feather: float) -> np.ndarray:
    """1 where the subject has already passed (u behind the leading edge), easing to 0 over `feather` (a share of
    the travel) just behind the edge, so the soft part sits under the subject."""
    if feather <= 0:
        return (u < lead).astype(np.float32)
    return 1.0 - IO.smoothstep(lead - feather, lead, u)


def behind(mask: np.ndarray, direction) -> np.ndarray:
    """Everything behind a subject along its travel (snapped to the nearest axis): for a subject moving left, every
    pixel right of it in its rows; moving up, every pixel below it in its columns. 0..1, the max over the run."""
    dx, dy = unit(direction)
    m = mask.astype(np.float32)
    if abs(dy) >= abs(dx):
        return np.maximum.accumulate(m, axis=0) if dy < 0 else np.maximum.accumulate(m[::-1], axis=0)[::-1]
    return np.maximum.accumulate(m, axis=1) if dx < 0 else np.maximum.accumulate(m[:, ::-1], axis=1)[:, ::-1]


def signed_distance(mask: np.ndarray, max_points: int = 4000) -> np.ndarray:
    """Signed distance to a mask's edge in px of the mask's own grid: positive outside, negative inside (exact
    Euclidean distance to the edge pixels, brute force, so keep the grid small: about 100 px wide). An empty mask
    gives +inf everywhere, a full one -inf."""
    m = mask > 0.5
    h, w = m.shape
    if not m.any():
        return np.full((h, w), np.inf, np.float32)
    if m.all():
        return np.full((h, w), -np.inf, np.float32)
    inner = m & ~IO.erode(m, 1)
    outer = ~m & IO.dilate(m, 1)
    edge = inner | outer
    ys, xs = np.nonzero(edge)
    if len(xs) > max_points:
        k = np.linspace(0, len(xs) - 1, max_points).astype(int)
        ys, xs = ys[k], xs[k]
    pts = np.stack([ys, xs], 1).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grid = np.stack([yy.ravel(), xx.ravel()], 1)
    best = np.full(len(grid), np.inf, np.float32)
    for c in range(0, len(pts), 512):
        p = pts[c:c + 512]
        d = (grid[:, None, 0] - p[None, :, 0]) ** 2 + (grid[:, None, 1] - p[None, :, 1]) ** 2
        best = np.minimum(best, d.min(axis=1))
    d = np.sqrt(best).reshape(h, w) - 0.5
    return np.where(m, -np.maximum(d, 0.0), np.maximum(d, 0.0)).astype(np.float32)


def trail_grid(w: int, h: int, cols: int = 96) -> tuple[int, int]:
    """The small grid the trail reveal is worked out on (its width `cols`, the frame's aspect)."""
    return cols, max(8, int(round(cols * h / w)))


def trail_reveal(region: np.ndarray, reach: float, soft: float) -> np.ndarray:
    """The trail reveal on the small grid: 1 deep inside `region` (where the subject has been and what lies behind
    it), easing to 0 across `soft` px, the whole edge pushed `reach` px outward. At reach 0 the soft part sits just
    inside the region, under the subject; as reach grows the reveal spreads out from the subject's trail, so the edge
    always has the subject's own shape and never becomes a straight line."""
    d = signed_distance(region)
    x = np.clip((reach - d) / max(soft, 1e-3), 0.0, 1.0)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def streak(mask: np.ndarray, direction, length: float, samples: int = 8) -> np.ndarray:
    """Directional motion blur of a mask: the average of `samples` copies shifted along the direction over `length`
    px (centred). Under a pixel it returns the mask."""
    if length < 1.0:
        return mask
    dx, dy = unit(direction)
    h, w = mask.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = np.zeros_like(mask, dtype=np.float32)
    for i in range(samples):
        k = ((i + 0.5) / samples - 0.5) * length
        acc += bilinear(mask[..., None].astype(np.float32), xx - dx * k, yy - dy * k)[..., 0]
    return acc / samples


def feather_matte(alpha: np.ndarray, px: float) -> np.ndarray:
    """A matte softened by about px (box passes close to a Gaussian), keeping its core solid."""
    if px < 0.5:
        return alpha
    soft = IO.gauss(alpha, px / 2)
    return np.maximum(alpha * (alpha > 0.98), soft)


# ------------------------------------------------------------------------------------------------ matte quality
def matte_quality(alphas: list[np.ndarray], min_cover: float = 0.004, jump: float = 0.5, centroid_jump: float = 0.15) -> dict:
    """How well a matte can carry a wipe: coverage per frame, empty frames, coverage jumps (more than `jump` of the
    larger frame) and centroid jumps (over `centroid_jump` of the frame's diagonal in one frame). `weak` when over a
    fifth of the frames are empty or jump, or the subject is never more than a sliver."""
    cov, cen, empty, jumps = [], [], [], []
    for i, a in enumerate(alphas):
        h, w = a.shape[:2]
        c = float(a.mean())
        cov.append(c)
        if c < min_cover:
            empty.append(i)
            cen.append(None)
            continue
        yy, xx = np.mgrid[0:h, 0:w]
        m = a.sum()
        cen.append((float((a * xx).sum() / m / w), float((a * yy).sum() / m / h)))
    for i in range(1, len(alphas)):
        a0, a1 = cov[i - 1], cov[i]
        if max(a0, a1) >= min_cover and abs(a1 - a0) > jump * max(a0, a1):
            jumps.append(i)
        elif cen[i] and cen[i - 1] and math.hypot(cen[i][0] - cen[i - 1][0], cen[i][1] - cen[i - 1][1]) > centroid_jump:
            jumps.append(i)
    n = max(len(alphas), 1)
    bad = len(set(empty) | set(jumps))
    weak = bad > 0.2 * n or max(cov + [0.0]) < 0.02
    return {"frames": len(alphas), "coverage_max": round(max(cov + [0.0]), 4), "coverage_mean": round(float(np.mean(cov)) if cov else 0.0, 4),
            "empty_frames": empty, "jumps": jumps, "bad_share": round(bad / n, 3), "weak": bool(weak)}


def bbox(alpha: np.ndarray, thr: float = 0.5) -> tuple[float, float, float, float] | None:
    """The subject's box as shares of the frame (x0, y0, x1, y1), from the 1st and 99th percentile of its pixels."""
    ys, xs = np.nonzero(alpha > thr)
    if len(xs) < 16:
        return None
    h, w = alpha.shape[:2]
    return (float(np.quantile(xs, 0.01)) / w, float(np.quantile(ys, 0.01)) / h, float(np.quantile(xs, 0.99) + 1) / w, float(np.quantile(ys, 0.99) + 1) / h)


def bbox_path(alphas: list[np.ndarray], smooth: int = 3) -> list[tuple[float, float, float, float] | None]:
    """The subject's box per frame with gaps (empty frames) filled by linear interpolation between the frames
    around them and every edge smoothed by a moving average over 2 x smooth + 1 frames. Frames before the first
    or after the last box stay None (the subject is not in the shot)."""
    raw = [bbox(a) for a in alphas]
    idx = [i for i, b in enumerate(raw) if b is not None]
    if not idx:
        return raw
    arr = np.full((len(raw), 4), np.nan, np.float64)
    for i in idx:
        arr[i] = raw[i]
    for k in range(4):
        arr[idx[0]:idx[-1] + 1, k] = np.interp(np.arange(idx[0], idx[-1] + 1), idx, [raw[i][k] for i in idx])
    out = arr.copy()
    for i in range(idx[0], idx[-1] + 1):
        lo, hi = max(idx[0], i - smooth), min(idx[-1], i + smooth)
        out[i] = arr[lo:hi + 1].mean(axis=0)
    return [tuple(float(v) for v in out[i]) if idx[0] <= i <= idx[-1] else None for i in range(len(raw))]


def shape_from_box(box: tuple[float, float, float, float], w: int, h: int, grow: float = 1.1, roundness: float = 1.0,
                   smoothness: float = 0.6) -> np.ndarray:
    """The fallback matte: a squircle around the box (grown by `grow`), anti-aliased, 0..1."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    bw, bh = (x1 - x0) * w * grow, (y1 - y0) * h * grow
    return V.matte(V.squircle(cx - bw / 2, cy - bh / 2, bw, bh, roundness, smoothness), w, h)


# ------------------------------------------------------------------------------------------------ added object
def place(asset: np.ndarray, w: int, h: int, cx: float, cy: float, height: float, rotate: float = 0.0) -> np.ndarray:
    """An RGBA cut-out drawn with its centre at (cx, cy) (shares of the frame), `height` its height as a share of
    the frame's height, rotated (degrees): straight-alpha RGBA uint8 at w x h, anti-aliased (skia)."""
    sk = V._skia()
    a = np.ascontiguousarray(np.asarray(asset, np.uint8))
    if a.shape[2] == 3:
        a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
    pm = a.astype(np.float32)
    pm[..., :3] *= pm[..., 3:4] / 255.0
    img = sk.Image.fromarray(np.ascontiguousarray(pm.astype(np.uint8)), colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType)
    s = height * h / a.shape[0]
    surf = sk.Surface(w, h)
    c = surf.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    c.translate(cx * w, cy * h)
    c.rotate(rotate)
    c.scale(s, s)
    c.drawImage(img, -a.shape[1] / 2, -a.shape[0] / 2, sk.SamplingOptions(sk.CubicResampler.Mitchell()))
    out = surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32)
    al = out[..., 3:4]
    rgb = np.where(al > 0, np.clip(out[..., :3] * 255.0 / np.maximum(al, 1), 0, 255), 0)
    return np.concatenate([rgb, al], axis=2).astype(np.uint8)


def trim(asset: np.ndarray, pad: int = 4) -> np.ndarray:
    """A cut-out cropped to its alpha (plus pad px)."""
    al = asset[..., 3] > 8
    ys, xs = np.nonzero(al)
    if not len(xs):
        raise CapabilityError("wipe: the cut-out asset has no opaque pixels")
    y0, y1 = max(0, ys.min() - pad), min(asset.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(asset.shape[1], xs.max() + pad + 1)
    return asset[y0:y1, x0:x1]


# ------------------------------------------------------------------------------------------------ stripes
def _band_edge(u0: float, w: int, h: int, dx: float, dy: float, wave: float, waves: float, phase: float):
    """Points along one band edge: the line perpendicular to the travel at travel position u0 (0..1), bent by a sine
    of amplitude `wave` (share of the travel) and `waves` periods across the frame."""
    corners = [0.0, w * dx, h * dy, w * dx + h * dy]
    lo, hi = min(corners), max(corners)
    s = lo + u0 * (hi - lo)
    px, py = -dy, dx  # perpendicular
    ext = math.hypot(w, h)
    cx, cy = w / 2 + dx * (s - (w / 2 * dx + h / 2 * dy)), h / 2 + dy * (s - (w / 2 * dx + h / 2 * dy))
    pts = []
    n = 48
    for i in range(n + 1):
        k = (i / n - 0.5) * ext * 1.2
        off = wave * (hi - lo) * math.sin(2 * math.pi * waves * (i / n) + phase)
        pts.append((cx + px * k + dx * off, cy + py * k + dy * off))
    return pts


def band_path(u_back: float, u_front: float, w: int, h: int, direction, wave: float = 0.0, waves: float = 1.0, phase: float = 0.0):
    """A skia path covering the travel between u_back and u_front (a stripe, or the whole revealed region when
    u_back is far behind the frame)."""
    sk = V._skia()
    dx, dy = unit(direction)
    front = _band_edge(u_front, w, h, dx, dy, wave, waves, phase)
    back = _band_edge(u_back, w, h, dx, dy, wave, waves, phase)
    p = sk.Path()
    p.moveTo(*front[0])
    for q in front[1:]:
        p.lineTo(*q)
    for q in reversed(back):
        p.lineTo(*q)
    p.close()
    return p


def hex_rgb(c) -> tuple[int, int, int]:
    if isinstance(c, str):
        s = c.lstrip("#")
        if len(s) != 6:
            raise CapabilityError(f"wipe: colour {c!r} is #rrggbb")
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return int(c[0]), int(c[1]), int(c[2])


def stripes_layers(h: int, w: int, progress: float, colors: list, direction, band: float, stagger: float, wave: float, waves: float,
                   ease) -> tuple[np.ndarray, np.ndarray]:
    """Brand stripes at one moment: (reveal, bands). reveal (h, w) is 1 where the next plate shows (behind the last
    band); bands is the bands' premultiplied RGBA (float32). len(colors) bands of width `band` (share of the travel)
    sweep across one after another (`stagger` of the move apart), each on `ease`. Returned apart so the motion blur
    pass can average them over the shutter before the plates are mixed once."""
    sk = V._skia()
    n = len(colors)
    span = 1.0 - stagger * (n - 1)
    if span <= 0.05:
        raise CapabilityError("wipe: too much stagger for that many stripes")
    total = 1.0 + band * n + 0.02  # every band leaves the frame by the end
    fronts = []
    for i in range(n):
        p = min(max((progress - i * stagger) / span, 0.0), 1.0)
        fronts.append(ease(p) * total)
    back_last = fronts[-1] - band
    reveal = V.matte(band_path(-2.0, back_last, w, h, direction, wave, waves), w, h) if back_last > 0 else np.zeros((h, w), np.float32)
    surf = sk.Surface(w, h)
    c = surf.getCanvas()
    c.clear(sk.ColorTRANSPARENT)
    for i in reversed(range(n)):  # the first band leads and is drawn last, on top
        f = fronts[i]
        if f <= 0:
            continue
        r, g, b = hex_rgb(colors[i])
        c.drawPath(band_path(f - band - 0.003, f, w, h, direction, wave, waves), sk.Paint(AntiAlias=True, Color=sk.Color(r, g, b)))
    lay = surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32)
    return reveal, lay


def stripes_compose(fa: np.ndarray, fb: np.ndarray, reveal: np.ndarray, lay: np.ndarray) -> np.ndarray:
    base = mix(fa, fb, reveal)
    a = lay[..., 3:4] / 255.0
    return np.clip(base * (1 - a) + lay[..., :3], 0, 255).astype(np.uint8)  # premultiplied over


def stripes_frame(fa: np.ndarray, fb: np.ndarray, progress: float, colors: list, direction, band: float, stagger: float, wave: float,
                  waves: float, ease) -> np.ndarray:
    """Brand stripes in one go (no motion blur): the next plate shows behind the last band."""
    h, w = fa.shape[:2]
    reveal, lay = stripes_layers(h, w, progress, colors, direction, band, stagger, wave, waves, ease)
    return stripes_compose(fa, fb, reveal, lay)


# ------------------------------------------------------------------------------------------------ shape (iris)
def cover_scale(cx: float, cy: float, w: int, h: int, half_w: float, half_h: float, shape: str) -> float:
    """How far a unit shape centred at (cx, cy) px with half extents (half_w, half_h) must scale to cover the frame."""
    need = 0.0
    for x, y in ((0, 0), (w, 0), (0, h), (w, h)):
        ddx, ddy = abs(x - cx) / half_w, abs(y - cy) / half_h
        need = max(need, math.hypot(ddx, ddy) if shape in ("circle", "squircle") else ddx + ddy if shape == "diamond" else max(ddx, ddy))
    return need * 1.04


def shape_path(shape: str, cx: float, cy: float, half_w: float, half_h: float, svg: str | None = None, roundness: float = 0.5, smoothness: float = 0.6):
    sk = V._skia()
    if shape == "circle":
        p = sk.Path()
        p.addOval(sk.Rect.MakeLTRB(cx - half_w, cy - half_h, cx + half_w, cy + half_h))
        return p
    if shape == "squircle":
        return V.squircle(cx - half_w, cy - half_h, 2 * half_w, 2 * half_h, roundness, smoothness)
    if shape == "diamond":
        p = sk.Path()
        p.moveTo(cx, cy - half_h)
        p.lineTo(cx + half_w, cy)
        p.lineTo(cx, cy + half_h)
        p.lineTo(cx - half_w, cy)
        p.close()
        return p
    if shape == "svg":
        p = svg_path(svg or "")
        m = sk.Matrix()
        m.setScaleTranslate(2 * half_w, 2 * half_h, cx - half_w, cy - half_h)
        p.transform(m)
        return p
    raise CapabilityError("wipe: shape is circle, squircle, diamond or svg")


SVG_RX = re.compile(r"[MmLlHhVvCcQqZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE]-?\d+)?")


def svg_path(d: str):
    """An SVG path string (M, L, H, V, C, Q, Z, absolute or relative) as a skia path: our own small parser, as
    skia-python has none. Coordinates are in a 0..1 box."""
    sk = V._skia()
    toks = SVG_RX.findall(d)
    p = sk.Path()
    i, cmd, x, y, sx, sy = 0, None, 0.0, 0.0, 0.0, 0.0

    def num():
        nonlocal i
        if i >= len(toks) or toks[i].isalpha():
            raise CapabilityError(f"wipe: svg path {d!r} is missing a number")
        i += 1
        return float(toks[i - 1])

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
        if cmd is None:
            raise CapabilityError("wipe: an svg path starts with M")
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if c == "M":
            x, y = ox + num(), oy + num()
            p.moveTo(x, y)
            sx, sy = x, y
            cmd = "l" if rel else "L"
        elif c == "L":
            x, y = ox + num(), oy + num()
            p.lineTo(x, y)
        elif c == "H":
            x = ox + num()
            p.lineTo(x, y)
        elif c == "V":
            y = oy + num()
            p.lineTo(x, y)
        elif c == "C":
            x1, y1, x2, y2 = ox + num(), oy + num(), ox + num(), oy + num()
            x, y = ox + num(), oy + num()
            p.cubicTo(x1, y1, x2, y2, x, y)
        elif c == "Q":
            x1, y1 = ox + num(), oy + num()
            x, y = ox + num(), oy + num()
            p.quadTo(x1, y1, x, y)
        elif c == "Z":
            p.close()
            x, y = sx, sy
            cmd = None
        else:
            raise CapabilityError(f"wipe: svg command {cmd} is not supported (M L H V C Q Z)")
    if p.countPoints() < 3:
        raise CapabilityError("wipe: svg is a closed path in a 0..1 box (M 0.5 0 L 1 1 L 0 1 Z)")
    return p


def shape_matte(shape: str, size: float, w: int, h: int, center, aspect: float = 1.0, svg: str | None = None, roundness: float = 0.5,
                smoothness: float = 0.6, rotate: float = 0.0) -> np.ndarray:
    """A shape (circle, squircle, diamond, svg) of `size` (its half height as a share of the frame height) at
    `center` (shares), aspect = width / height of the shape, rotated (degrees): an anti-aliased matte."""
    sk = V._skia()
    cx, cy = float(center[0]) * w, float(center[1]) * h
    hh = size * h
    p = shape_path(shape, cx, cy, hh * aspect, hh, svg, roundness, smoothness)
    if rotate:
        m = sk.Matrix()
        m.setRotate(rotate, cx, cy)
        p.transform(m)
    return V.matte(p, w, h)


# ------------------------------------------------------------------------------------------------ luma and ink
def value_noise(h: int, w: int, scale: float, seed: int, octaves: int = 4) -> np.ndarray:
    """Fractal value noise (our own: random grids, bilinear up, summed over octaves), 0..1, normalised by rank so
    the wipe moves at an even rate."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(round(h / scale * 2 ** o))) + 1, max(2, int(round(w / scale * 2 ** o))) + 1
        g = rng.random((gh, gw)).astype(np.float32)
        acc += amp * IO.resize(g, w, h)
        tot += amp
        amp *= 0.5
    return rank(acc / tot)


def rank(x: np.ndarray, bins: int = 1024) -> np.ndarray:
    """Values mapped to their rank (0..1) through a histogram, so a threshold sweeping 0..1 reveals area evenly."""
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-6:
        return np.full_like(x, 0.5, dtype=np.float32)
    q = ((x - lo) / (hi - lo) * (bins - 1)).astype(np.int32)
    cdf = np.cumsum(np.bincount(q.ravel(), minlength=bins)).astype(np.float32)
    cdf /= cdf[-1]
    return cdf[q]


def luma_key(source: str, fa: np.ndarray, fb: np.ndarray, u: np.ndarray, noise: np.ndarray | None, blur_px: float, invert: bool) -> np.ndarray:
    """The grey map a luma wipe follows (0 goes first): ramp (the travel), a or b (that plate's own luma, so its
    highlights go first), noise (fractal, ink-like) or ink (noise bent by the next plate's luma)."""
    if source == "ramp":
        k = u
    elif source in ("a", "b"):
        k = rank(IO.gauss(IO.luma((fa if source == "a" else fb)[..., :3]) / 255.0, max(blur_px, 0.5)))
        k = 1.0 - k  # bright first
    elif source == "noise":
        k = noise
    elif source == "ink":
        lb = rank(IO.gauss(IO.luma(fb[..., :3]) / 255.0, max(blur_px * 4, 0.5)))  # the plate's broad light, not its detail
        k = rank(IO.gauss(0.75 * noise + 0.25 * (1 - lb), max(blur_px, 0.5)))
    else:
        raise CapabilityError("wipe: luma source is ramp, a, b, noise or ink")
    return 1.0 - k if invert else k


def luma_reveal(key: np.ndarray, progress: float, softness: float) -> np.ndarray:
    """1 where the key is under the threshold: the threshold runs from -softness to 1 so the move starts and ends
    clean."""
    th = progress * (1.0 + softness) - softness
    return 1.0 - IO.smoothstep(th, th + softness, key) if softness > 0 else (key < th).astype(np.float32)


def mix(fa: np.ndarray, fb: np.ndarray, r: np.ndarray) -> np.ndarray:
    r = r[..., None].astype(np.float32)
    return fa[..., :3].astype(np.float32) * (1 - r) + fb[..., :3].astype(np.float32) * r
