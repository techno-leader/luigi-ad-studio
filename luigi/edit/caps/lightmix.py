"""Mixed light for the colour capability: when one LUT per shot is not enough.

A shot lit by two lights of different colour (a window's daylight and a tungsten lamp, a subject under one light and a
background under another) has no single white balance: one LUT that fixes one light pushes the other further off.
This module measures the light per region and per time segment, and when they disagree, `colour` grades each region
with its own LUT and blends them with soft masks.

Measuring the light. The light's colour is estimated in linear RGB as the mean of a region's lowest-chroma pixels
(relative to the region's own mean, iterated; clipped and near-black pixels left out): a local grey world. The
spatial "light field" is the local space-average colour (Ebner, Color Constancy Using Local Color Space Averaging,
2007): each pixel's log-chromaticity, with saturated content clipped so a red label or a blue shirt cannot dominate,
blurred over about a tenth of the frame. A real second light shows as a wide spread of that field along one axis; the
two ends of the spread are the two light zones, and the field's position between them is the zone weight, feathered
by construction. A subject matte (P2) gives the other split: subject against background.

Time: the shot's overall white per analysis frame; a change of light within the shot (a lamp switched on, a cloud,
a camera that turns to the window) splits the shot into segments, each graded on its own, crossfaded.

Limits, stated: every single-image estimate of the light confuses the light with the colour of what is in the frame.
The clipping and the blur reduce that, the spread threshold is set above what single-light golden clips show, and the
decision is reported with its numbers so the editor can force one LUT or several (`lighting`).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .. import imgops as ops

EPS = 1e-4


def to_linear(v):
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def from_linear(v):
    v = np.clip(np.asarray(v, np.float64), 0, None)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def angle(a, b) -> float:
    """Angle in degrees between two light colours (linear RGB): the colour-constancy literature's error measure."""
    return float(np.degrees(np.arccos(np.clip(float(unit(a) @ unit(b)), -1.0, 1.0))))


def usable(rgb) -> np.ndarray:
    """Pixels that say something about the light: not clipped, not near black (display RGB 0..1)."""
    return (rgb.max(axis=-1) < 0.96) & (rgb.min(axis=-1) > 0.03)


def robust_white(lin: np.ndarray, w: np.ndarray | None = None, share: float = 0.35, rounds: int = 3) -> np.ndarray | None:
    """The light's colour over N x 3 linear pixels (optionally weighted 0..1): the weighted mean of the `share` of pixels
    closest in chromaticity to the running estimate, starting from the weighted mean (grey world). Normalised to luma 1."""
    lin = np.asarray(lin, np.float64).reshape(-1, 3)
    w = np.ones(len(lin)) if w is None else np.asarray(w, np.float64).reshape(-1)
    keep = w > 0.05
    if keep.sum() < 50:
        return None
    lin, w = lin[keep], w[keep]
    est = (lin * w[:, None]).sum(axis=0) / w.sum()
    for _ in range(rounds):
        c = unit(lin) @ unit(est)
        cut = np.quantile(c, 1 - share)
        sel = c >= cut
        if (w[sel]).sum() < 1e-6:
            break
        est = (lin[sel] * w[sel, None]).sum(axis=0) / w[sel].sum()
    y = est @ np.array([0.2126, 0.7152, 0.0722])
    return est / max(y, 1e-9)


def log_chroma(lin: np.ndarray) -> np.ndarray:
    lin = np.asarray(lin, np.float64) + EPS
    return np.stack([np.log(lin[..., 0] / lin[..., 1]), np.log(lin[..., 2] / lin[..., 1])], axis=-1)


def chroma_to_white(lc) -> np.ndarray:
    """A log-chromaticity (log r/g, log b/g) back to a linear RGB colour with luma 1."""
    lc = np.asarray(lc, np.float64)
    v = np.array([np.exp(lc[0]), 1.0, np.exp(lc[1])])
    return v / (v @ np.array([0.2126, 0.7152, 0.0722]))


def small(rgb: np.ndarray, height: int = 240) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h <= height:
        return np.asarray(rgb, np.float64)
    return ops.resize(np.asarray(rgb, np.float32), max(8, round(w * height / h)), height).astype(np.float64)


def light_field(rgb: np.ndarray, sigma: float = 0.1, clip: float = 0.25, height: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(field h x w x 2, support h x w, centre 2) at `height` rows: each pixel's log-chromaticity relative to the frame's
    robust centre, clipped to `clip` (saturated content), averaged locally with a Gaussian of sigma * height pixels
    (normalised by the support of usable pixels)."""
    s = small(rgb, height)
    lin = to_linear(s)
    ok = usable(s).astype(np.float64)
    lc = log_chroma(lin)
    centre = np.array([np.average(lc[..., k], weights=ok + 1e-9) for k in range(2)])
    dev = lc - centre
    mag = np.linalg.norm(dev, axis=-1, keepdims=True)
    dev = dev * np.minimum(1.0, clip / np.maximum(mag, 1e-9))
    sg = max(1.0, sigma * s.shape[0])
    den = ops.gauss(ok.astype(np.float32), sg).astype(np.float64)
    num = np.stack([ops.gauss((dev[..., k] * ok).astype(np.float32), sg).astype(np.float64) for k in range(2)], axis=-1)
    field = num / np.maximum(den, 1e-3)[..., None] + centre
    return field, den, centre


def zone_axis(fields: list[np.ndarray], supports: list[np.ndarray], lo_q: float = 10, hi_q: float = 90) -> dict:
    """The principal axis of the pooled light fields and the projections at the lo and hi percentiles: the two light
    zones' log-chromaticities (`lo`, `hi`), and their angle in degrees (the spread)."""
    xs = [f[s > 0.3] for f, s in zip(fields, supports, strict=True)]
    x = np.concatenate([v.reshape(-1, 2) for v in xs if len(v)]) if any(len(v) for v in xs) else np.zeros((0, 2))
    if len(x) < 100:
        return {"axis": [1.0, 0.0], "mean": [0.0, 0.0], "lo": 0.0, "hi": 0.0, "spread": 0.0}
    mu = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    ax = vt[0] if vt[0][1] >= 0 else -vt[0]  # pointing towards blue (log b/g up): "cool" is the hi end
    pr = (x - mu) @ ax
    lo, hi = float(np.percentile(pr, lo_q)), float(np.percentile(pr, hi_q))
    spread = angle(chroma_to_white(mu + lo * ax), chroma_to_white(mu + hi * ax))
    return {"axis": ax.tolist(), "mean": mu.tolist(), "lo": lo, "hi": hi, "spread": round(spread, 2)}


def zone_weight(field: np.ndarray, zone: dict) -> np.ndarray:
    """The weight of the hi ("cool") zone, 0..1 per pixel of the small field: a smoothstep between the zone ends."""
    pr = (field - np.asarray(zone["mean"])) @ np.asarray(zone["axis"])
    return ops.smoothstep(zone["lo"], zone["hi"], pr).astype(np.float64)


def feather(mask: np.ndarray, sigma_frac: float, height: int = 240) -> np.ndarray:
    """A subject mask as a soft weight at `height` rows: downsampled and blurred by sigma_frac of the height."""
    m = small(np.asarray(mask, np.float64)[..., None].repeat(3, axis=-1), height)[..., 0]
    return np.clip(ops.gauss(m.astype(np.float32), max(1.0, sigma_frac * m.shape[0])).astype(np.float64), 0, 1)


LUMA = np.array([0.2126, 0.7152, 0.0722])


def white_surfaces(lin: np.ndarray, ok: np.ndarray, mask: np.ndarray | None = None, tol: float = 25.0, bright: float = 0.5,
                   min_px: int = 30) -> tuple[np.ndarray | None, float]:
    """(the colour white surfaces take here, the share of the region they cover): the brighter half of the usable
    pixels whose colour is within `tol` degrees of the frame's own light. Under one light every white or grey surface
    has the same colour wherever it is; under two, they differ by zone. Coloured surfaces (skin, a red label) are left
    out, so they are not mistaken for a light. None when the region has fewer than min_px of them."""
    w0 = robust_white(lin[ok])
    if w0 is None:
        return None, 0.0
    a = np.degrees(np.arccos(np.clip(unit(lin) @ unit(w0), -1, 1)))
    y = lin @ LUMA
    sel = ok & (y >= np.quantile(y[ok], bright)) & (a < tol)
    region = ok if mask is None else ok & mask
    sel = sel & region
    if sel.sum() < max(min_px, 0.02 * max(region.sum(), 1)):
        return None, float(sel.sum() / max(region.sum(), 1))
    return robust_white(lin[sel], share=0.6), float(sel.sum() / max(region.sum(), 1))


def frame_mix(rgb_small: np.ndarray, sigma: float = 0.1) -> dict:
    """One frame's two cues for a second light: the spread of its light field (degrees) and the angle between the
    white surfaces of its two zones (degrees, None when one zone has no white surfaces)."""
    lin, ok = to_linear(rgb_small), usable(rgb_small)
    f, sup, _ = light_field(rgb_small, sigma)
    z = zone_axis([f], [sup])
    w = zone_weight(f, z)
    a, ea = white_surfaces(lin, ok, w < 0.3)
    b, eb = white_surfaces(lin, ok, w > 0.7)
    return {"spread": z["spread"], "white_angle": angle(a, b) if a is not None and b is not None else None, "evidence": min(ea, eb)}


def drift(smalls: list[np.ndarray], static: float = 0.05) -> tuple[list[np.ndarray], list[float]]:
    """The shot's colour drift over time, from the pixels that did not change between consecutive frames: the median
    change of their log-chromaticity, accumulated (a light change or the camera's white balance moving, not an object
    entering). Still means the same brightness relative to the frame (an exposure change or a brighter light moves every
    pixel alike). Also the static share per step (near 0 at a cut)."""
    out, shares = [np.zeros(2)], []
    prev = None
    for s in smalls:
        lin = to_linear(np.asarray(ops.gauss(np.asarray(s, np.float32), 1.5), np.float64))
        ok = usable(s)
        ly = np.log(lin @ LUMA + EPS)
        ly = ly - np.median(ly[ok]) if ok.any() else ly  # relative to the frame: an exposure or light change moves all of it
        lc = log_chroma(lin)
        if prev is not None:
            ok2 = ok & prev[2]
            st = ok2 & (np.abs(ly - prev[0]) < static)
            share = float(st.sum() / max(ok2.sum(), 1))
            shares.append(share)
            step = np.median((lc - prev[1])[st], axis=0) if st.sum() > 200 else np.zeros(2)
            out.append(out[-1] + step)
        prev = (ly, lc, ok)
    return out, shares


def segments(whites: list[np.ndarray | None], times: list[float], threshold: float, min_len: float) -> list[tuple[float, float]]:
    """Split [first, last] time into segments where the overall light changes: binary segmentation on the per-frame
    white's log-chromaticity, splitting where the two sides' mean whites differ most, while that is above `threshold`
    degrees and both sides last at least `min_len` seconds."""
    pts = [(t, log_chroma(w)) for t, w in zip(times, whites, strict=True) if w is not None]
    if len(pts) < 4:
        return [(times[0], times[-1])] if times else []
    ts = np.array([p[0] for p in pts])
    xs = np.array([p[1] for p in pts])

    def split(a: int, b: int) -> list[int]:
        best, at = 0.0, None
        for k in range(a + 1, b):
            if ts[k] - ts[a] < min_len or ts[b - 1] - ts[k] < min_len:
                continue
            d = angle(chroma_to_white(xs[a:k].mean(axis=0)), chroma_to_white(xs[k:b].mean(axis=0)))
            if d > best:
                best, at = d, k
        if at is None or best < threshold:
            return []
        return split(a, at) + [at] + split(at, b)

    cuts = split(0, len(ts))
    edges = [times[0]] + [float((ts[k - 1] + ts[k]) / 2) for k in cuts] + [times[-1]]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def gains_towards(white: np.ndarray, target: np.ndarray, balance: float, limit: float) -> np.ndarray:
    """Von Kries gains (linear RGB) that move a light `balance` of the way to the target light (in log space),
    luminance kept, each gain within [1/limit, limit]."""
    g = np.exp(balance * (np.log(np.maximum(target, 1e-9)) - np.log(np.maximum(white, 1e-9))))
    g = g / (g @ np.array([0.2126, 0.7152, 0.0722]))
    return np.clip(g, 1 / limit, limit)


def prewb(gains):
    """A display-RGB function: white balance by linear gains (the region's step before the shot's match)."""
    g = np.asarray(gains, np.float64)

    def f(rgb):
        return np.clip(from_linear(to_linear(rgb) * g), 0, 1)

    return f


def dense_table(lut: dict, cube_apply, chunk: int = 1 << 21) -> np.ndarray:
    """A parsed .cube expanded to every 8-bit RGB input (256^3 x 3 uint8, 48 MB): a per-frame lookup is then one gather."""
    out = np.empty((1 << 24, 3), np.uint8)
    for s in range(0, 1 << 24, chunk):
        i = np.arange(s, min(s + chunk, 1 << 24), dtype=np.int64)
        rgb = np.stack([(i >> 16) & 255, (i >> 8) & 255, i & 255], axis=-1).astype(np.float64) / 255.0
        out[s:s + len(i)] = np.clip(cube_apply(rgb, lut) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def lookup(table: np.ndarray, rgb8: np.ndarray) -> np.ndarray:
    a = rgb8[..., :3].astype(np.int64)
    return table[(a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]]


def upsample(w: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(Image.fromarray(np.asarray(w, np.float32), "F").resize((width, height), Image.BILINEAR), np.float32)


def overlay(rgb8: np.ndarray, w: np.ndarray, colour=(80, 170, 255), amount: float = 0.55) -> np.ndarray:
    """The zone weight shown over the picture: the weighted region tinted, plus a contour at 0.5."""
    a = rgb8[..., :3].astype(np.float32)
    k = (amount * w)[..., None]
    out = a * (1 - k) + np.asarray(colour, np.float32) * k
    edge = np.abs(np.diff((w > 0.5).astype(np.int8), axis=0, prepend=0)) | np.abs(np.diff((w > 0.5).astype(np.int8), axis=1, prepend=0))
    edge = ops.dilate(edge.astype(bool), 1)
    out[edge] = (255, 255, 255)
    return np.clip(out, 0, 255).astype(np.uint8)
