"""colour: one clip graded to sit with another. Device normalisation, a shot match to a hero, a .cube grade, and a
skin-line check on the face, in that order:

  1 normalise  ingest's per-device transform (HLG / PQ / Apple Log / full range to Rec.709 SDR tv range); colour starts
               from ingest's proxy and never repeats that step
  2 match      (when a `hero` clip or still is given) a colour transfer from this clip to the hero, measured on masked
               regions so the subject does not skew it (see `region`), in CIELAB:
                 neutral   white balance from near-neutral pixels (von Kries gains in linear light), a monotone tone curve
                           through the 5/50/95th percentiles of L, and one saturation gain; robust when the two scenes hold
                           different things (the default)
                 mkl       mean and full covariance (Monge-Kantorovich linear map, Pitie and Kokaram 2007): also matches
                           colour casts that are not white balance, but follows scene content more
                 reinhard  mean and spread per channel (Reinhard et al. 2001)
                 look      the reference's stylised grade, measured on both whole frames: a monotone tone curve that
                           matches the luminance percentiles (slopes held to 0.45 to 2.2, so no posterising), per
                           tonal band (shadows, mids, highlights; soft weights) a tint and a saturation gain, and per
                           hue sector a saturation gain (`look_hues`; e.g. muted greens). Skin keeps the neutral match:
                           a soft skin-colour qualifier from this clip's face skin blends it back (`skin_protect` 0..1),
                           so it bakes into the .cube; `strength` scales the whole look
               Our own code: color-matcher (the obvious library) is GPL-3.0, so it is not embedded.
  3 skin line  a hue-qualified rotation (skin hues only, neutrals untouched) that moves the face's mean skin hue
               `skin_correct` of the way to the skin tone line (`skin_line`, 123 degrees on a Rec.709 vectorscope, the
               I-line). 0 measures only
  4 lut        (when a `lut` .cube is given) a creative grade on top

Mixed light (1.1, lightmix.py). One LUT per shot cannot fix a shot lit by two lights of different colour, so before
the match the light is measured per region and per time segment:
  regions  `split` zones: the local average colour field (Ebner 2007) gives two light zones and a soft weight between
           them; subject: a matte (`mask`, or the P2 matte run on an ML backend) splits subject from background
  time     cuts (TransNetV2 shots, or the still pixels collapsing) and, within a shot, the drift of the still pixels'
           colour (a lamp switched on, the camera's white balance moving); pieces whose white surfaces agree are merged
  decide   zones are mixed when both cues agree: the field spreads by `mixed_threshold` degrees and the white surfaces
           of the two zones differ by `white_threshold` degrees (subject split: the field spread and the subject's and the
           background's white surfaces `subject_threshold` apart). `lighting` auto | single
           | multi lets the editor overrule it
  grade    each region is first white balanced `balance` of the way to the key light (the zone that holds the face;
           with no face the lights meet half way), then the shot's one match and skin line apply to all of it: one .cube
           per region and segment (regions/seg<k>_<zone>.cube), blended by the feathered weights (time-smoothed), segments
           crossfaded over `transition` seconds. The second region's weight is exported as a luma matte video and
           STACKING.md says how to rebuild the grade in Premiere and Resolve. Uniform light keeps the one-LUT path.

Steps 2 and 3 are one per-pixel function of the colour, so they are baked into match.cube (33 points, Rec.709 in and
out, the convention Premiere's Lumetri uses for Rec.709 clips) and the graded video is that LUT applied by ffmpeg: what
the editor reuses is exactly what was reviewed. With a `lut`, graded.cube is match and lut in one.

The skin check: face boxes (faces capability, YuNet) intersected with the face-seeded skin-chroma mask, on the analysis
frames; the mean (Cb, Cr) vector of those pixels gives the skin hue, and the error is its angle to the skin line.
Measured before and after, on the same pixels.

Inputs: src; optional hero (a clip or a still), lut (.cube), mask and hero_mask (matte videos or stills of the subject,
white or alpha = subject, used by region "surround" and "subject").
Outputs: graded.mp4, match.cube (+ graded.cube), compare.jpg (hero, before, after per row), compare.mp4 (side by side),
vectorscope.png (before, after, hero), colour.json (the transfer, the regions, the skin per frame, the lighting).
With mixed light also: regions/ (a .cube per region and segment, one_lut.cube, matte_<zone>.mp4), STACKING.md,
graded_single.mp4 (the best one LUT, for comparison), regions.jpg and compare_regions.mp4 (before, one LUT, multi-LUT,
mask overlay).
Metrics: method, region share, mean colour difference to the hero before and after (CIE76 dE on the region), skin hue
and error before and after, the hero's own skin hue; lighting (single or multi), the split, the two cues, the number of
time segments, and the angle between the two lights before and after the per-region balance.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from .. import imgops as ops
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import STILL, Layer, Writer, to_alpha
from ..workers import frame_list, ingested, sub
from . import lightmix
from .ingest import filter_path

METHODS = ("neutral", "mkl", "reinhard", "look", "none")
REGIONS = ("auto", "surround", "all", "subject", "skin")
LIGHTING = ("auto", "single", "multi")
SPLITS = ("auto", "zones", "subject")
SKIN_LINE = 123.0

# --------------------------------------------------------------------------- colour science (Rec.709 / sRGB, D65)
M_RGB_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
M_XYZ_RGB = np.linalg.inv(M_RGB_XYZ)
WHITE = M_RGB_XYZ @ np.ones(3)
KR, KB = 0.2126, 0.0722


def to_linear(v):
    v = np.clip(np.asarray(v, np.float64), 0, 1)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def from_linear(v):
    v = np.clip(np.asarray(v, np.float64), 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def _f(t):
    d = 6 / 29
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)


def _finv(t):
    d = 6 / 29
    return np.where(t > d, t ** 3, 3 * d * d * (t - 4 / 29))


def lin_to_lab(lin):
    xyz = (np.asarray(lin, np.float64) @ M_RGB_XYZ.T) / WHITE
    fx, fy, fz = _f(xyz[..., 0]), _f(xyz[..., 1]), _f(xyz[..., 2])
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], -1)


def lab_to_lin(lab):
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    xyz = np.stack([_finv(fy + lab[..., 1] / 500), _finv(fy), _finv(fy - lab[..., 2] / 200)], -1) * WHITE
    return xyz @ M_XYZ_RGB.T


def rgb_to_lab(rgb):
    return lin_to_lab(to_linear(rgb))


def lab_to_rgb(lab):
    return from_linear(fit_gamut(lab_to_lin(lab)))


def fit_gamut(lin):
    """Linear RGB into 0..1 without a hue shift: negatives lifted toward the pixel's own grey, overs scaled down."""
    lin = np.asarray(lin, np.float64)
    y = np.clip(lin @ M_RGB_XYZ[1], 0, None)[..., None]
    lo = lin.min(axis=-1, keepdims=True)
    k = np.where(lo < 0, y / np.maximum(y - lo, 1e-9), 1.0)
    lin = y + (lin - y) * np.clip(k, 0, 1)
    hi = lin.max(axis=-1, keepdims=True)
    return np.clip(lin / np.maximum(hi, 1.0), 0, 1)


def ycbcr(rgb):
    """Rec.709 Y, Cb, Cr (Cb and Cr in -0.5..0.5) of display RGB 0..1: the axes of a vectorscope."""
    rgb = np.asarray(rgb, np.float64)
    y = KR * rgb[..., 0] + (1 - KR - KB) * rgb[..., 1] + KB * rgb[..., 2]
    return y, (rgb[..., 2] - y) / (2 * (1 - KB)), (rgb[..., 0] - y) / (2 * (1 - KR))


def from_ycbcr(y, cb, cr):
    r = y + 2 * (1 - KR) * cr
    b = y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / (1 - KR - KB)
    return np.stack([r, g, b], -1)


def hue_deg(cb, cr):
    """Vectorscope angle, counter-clockwise from the +Cb axis (red sits near 103, the skin line near 123, yellow 175)."""
    return np.degrees(np.arctan2(cr, cb)) % 360


def wrap(d):
    return (np.asarray(d, np.float64) + 180) % 360 - 180


# --------------------------------------------------------------------------- the transfer
def monotone(xk, yk):
    """A monotone piecewise-cubic (Fritsch-Carlson) through the knots, as a function of an array."""
    xk, yk = np.asarray(xk, np.float64), np.asarray(yk, np.float64)
    d = np.diff(yk) / np.maximum(np.diff(xk), 1e-9)
    m = np.concatenate([[d[0]], (d[:-1] + d[1:]) / 2, [d[-1]]])
    for i, di in enumerate(d):
        if di == 0:
            m[i] = m[i + 1] = 0.0
        else:
            a, b = m[i] / di, m[i + 1] / di
            s = a * a + b * b
            if s > 9:
                t = 3 / np.sqrt(s)
                m[i], m[i + 1] = t * a * di, t * b * di

    def f(x):
        x = np.asarray(x, np.float64)
        i = np.clip(np.searchsorted(xk, x) - 1, 0, len(xk) - 2)
        h = xk[i + 1] - xk[i]
        t = np.clip((x - xk[i]) / h, 0, 1)
        h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * yk[i] + h10 * h * m[i] + h01 * yk[i + 1] + h11 * h * m[i + 1]

    return f


def _sqrtm(c):
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.sqrt(np.clip(w, 1e-9, None))) @ v.T


def mkl(cs, ch):
    """Monge-Kantorovich linear map A with A cs A^T = ch (Pitie and Kokaram 2007)."""
    rs = _sqrtm(cs)
    rsi = np.linalg.inv(rs)
    return rsi @ _sqrtm(rs @ ch @ rs) @ rsi


def clamp_map(a, lo, hi):
    """A symmetric linear map with its eigenvalues held to [lo, hi] (no extreme stretch or collapse)."""
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.clip(w, lo, hi)) @ v.T


def neutral_set(lab, weights=None, share=0.25):
    """Indices of the near-neutral pixels: the lowest-chroma `share` of mid-tone pixels."""
    c = np.hypot(lab[:, 1], lab[:, 2])
    mid = (lab[:, 0] > 15) & (lab[:, 0] < 97)
    if mid.sum() < 50:
        mid = np.ones(len(lab), bool)
    cut = np.quantile(c[mid], share)
    return mid & (c <= cut)


def neutral_chroma(lab: np.ndarray) -> float:
    """Median CIELAB chroma of the near-neutral set: low (under ~10) when the frame holds real whites or greys; high on a
    macro that is all product (golden oil, amber glass), where the 'neutrals' are just its palest pixels."""
    return float(np.median(np.hypot(lab[neutral_set(lab)][:, 1], lab[neutral_set(lab)][:, 2])))


def hue_focus(lab: np.ndarray, min_chroma: float = 15.0) -> tuple[float, float]:
    """(resultant length of the hues of pixels over min_chroma, their share of the frame): near 1 and a large share when
    the whole frame is one colour family (a macro of oil or skin), lower in a scene with a cast but other colours."""
    c = np.hypot(lab[:, 1], lab[:, 2])
    w = c > min_chroma
    if not w.any():
        return 0.0, 0.0
    h = np.arctan2(lab[w, 2], lab[w, 1])
    return float(np.hypot(np.cos(h).mean(), np.sin(h).mean())), float(w.mean())


def no_neutrals(lab: np.ndarray, max_chroma: float) -> tuple[bool, str]:
    """True when the frame has nothing to white-balance on: the near-neutral set is itself coloured (over max_chroma)
    AND the frame is one colour family (hue resultant >= 0.95 over >= 70% of the pixels). Calibrated on the 14 golden
    clips: tex_k oil (24, 0.99), the application macro (14 to 27, 0.97) and the pump on its orange wall (11.8, 0.96)
    have none; Cleo under tungsten (12 to 16, 0.83) and Lena at dusk (8, 0.8) keep their white balance."""
    ch = neutral_chroma(lab)
    r, share = hue_focus(lab)
    return ch > max_chroma and r >= 0.95 and share >= 0.7, f"neutral chroma {ch:.1f}, hue focus {r:.2f} over {share:.0%}"


def fit_transfer(method: str, src_rgb: np.ndarray, hero_rgb: np.ndarray, limit: float = 1.6, src_skin: np.ndarray | None = None,
                 hero_skin: np.ndarray | None = None, tone_limit: float = 1.35, look: dict | None = None, wb: dict | None = None) -> dict:
    """The transfer from src pixels to hero pixels (N x 3 display RGB each). limit bounds the white-balance gains and the
    mkl / reinhard maps to [1/limit, limit]; tone_limit bounds the exposure curve's slopes.

    neutral is skin-referenced, because two creators' scenes hold different things (a white closet, a dark wall) and
    scene statistics would drag the match: white balance from the near-neutral pixels, exposure as a monotone curve
    through black, the median skin lightness (src's to hero's) and white, and saturation as the ratio of skin chroma.
    Without skin pixels on both sides the scene median and scene chroma stand in, with tighter limits.

    wb (P7): {"src_white": display rgb or None, "hero_white": ..., "max_chroma": 10}. A declared white point replaces the
    neutral set; a side whose neutral set is not neutral (chroma over max_chroma, a macro of the product) gives no
    white balance at all, so the gains never chase the product colour."""
    t: dict = {"method": method}
    if method == "none":
        return t
    if method == "look":
        t.update(fit_look(src_rgb, hero_rgb, bool(look.get("hues", True)) if look else True))
        t["neutral"] = fit_transfer("neutral", src_rgb, hero_rgb, limit, src_skin, hero_skin, tone_limit, wb=wb)
        t["skin"] = skin_window(src_skin, bool(look.get("skin_fallback", False)) if look else False)
        t["skin_protect"] = float(look.get("skin_protect", 0.8)) if look else 0.8
        t["protect"] = list(look.get("protect", [])) if look else []  # P7: product colours (Lab, radius) kept on the neutral match
        t["protect_strength"] = float(look.get("protect_strength", 0.0)) if look else 0.0
        return t
    lo, hi = 1 / limit, limit
    if method == "neutral":
        ls, lh = to_linear(src_rgb), to_linear(hero_rgb)
        ns, nh = neutral_set(lin_to_lab(ls)), neutral_set(lin_to_lab(lh))
        ws, wh = ls[ns].mean(axis=0), lh[nh].mean(axis=0)
        wb = wb or {}
        mc = float(wb.get("max_chroma", 1e9))
        why = []
        (ns_bad, ns_why), (nh_bad, nh_why) = no_neutrals(lin_to_lab(ls), mc), no_neutrals(lin_to_lab(lh), mc)
        cs_, ch_ = neutral_chroma(lin_to_lab(ls)), neutral_chroma(lin_to_lab(lh))
        if wb.get("src_white") is not None:
            ws = to_linear(np.asarray(wb["src_white"], np.float64))
            why.append("src white point declared")
        elif ns_bad:
            why.append(f"src has no neutrals ({ns_why})")
        if wb.get("hero_white") is not None:
            wh = to_linear(np.asarray(wb["hero_white"], np.float64))
            why.append("hero white point declared")
        elif nh_bad:
            why.append(f"hero has no neutrals ({nh_why})")
        gains = (wh / max(wh @ M_RGB_XYZ[1], 1e-6)) / np.maximum(ws / max(ws @ M_RGB_XYZ[1], 1e-6), 1e-6)
        gains = np.clip(gains / (gains @ M_RGB_XYZ[1]), lo, hi)  # white balance only: luminance kept, the curve does exposure
        kept = any("no neutrals" in w for w in why)
        if kept:
            gains = np.ones(3)  # P7: no trustworthy white on one side: keep the source's white balance
        t.update(wb_source="kept (no neutrals)" if kept else ("declared" if why else "neutral set"), wb_notes=why,
                 neutral_chroma_src=round(cs_, 2), neutral_chroma_hero=round(ch_, 2))
        a = lin_to_lab(fit_gamut(ls * gains))
        b = lin_to_lab(lh)
        skin = src_skin is not None and hero_skin is not None and len(src_skin) > 200 and len(hero_skin) > 200
        if skin:
            sa, sb = lin_to_lab(fit_gamut(to_linear(src_skin) * gains)), rgb_to_lab(hero_skin)
            ks, kh = float(np.median(sa[:, 0])), float(np.median(sb[:, 0]))
            ca, cb = float(np.median(np.hypot(sa[:, 1], sa[:, 2]))), float(np.median(np.hypot(sb[:, 1], sb[:, 2])))
            sat_lim, anchor = 1.25, "face skin"
        else:
            ks, kh = float(np.median(a[:, 0])), float(np.median(b[:, 0]))
            ca, cb = (float(np.sqrt(np.mean(np.minimum(c, np.percentile(c, 99)) ** 2))) for c in (np.hypot(a[:, 1], a[:, 2]), np.hypot(b[:, 1], b[:, 2])))
            sat_lim, anchor = 1.1, "scene median"
        tl = float(tone_limit)
        ks = float(np.clip(ks, 5, 95))
        kh = float(np.clip(kh, ks / tl, ks * tl))  # shadows' slope within [1/tl, tl] ...
        kh = float(np.clip(kh, 100 - (100 - ks) * tl, 100 - (100 - ks) / tl))  # ... and the highlights' too
        sat = float(np.clip(cb / max(ca, 1e-6), 1 / sat_lim, sat_lim))
        t.update(gains=gains.tolist(), tone_x=[0.0, ks, 100.0], tone_y=[0.0, kh, 100.0], tone_anchor=anchor, sat=sat,
                 neutral_src=ws.tolist(), neutral_hero=wh.tolist())
        return t
    a, b = rgb_to_lab(src_rgb), rgb_to_lab(hero_rgb)
    ms, mh = a.mean(axis=0), b.mean(axis=0)
    if method == "reinhard":
        m = np.diag(np.clip(b.std(axis=0) / np.maximum(a.std(axis=0), 1e-6), lo, hi))
    else:
        m = clamp_map(mkl(np.cov(a.T) + 1e-3 * np.eye(3), np.cov(b.T) + 1e-3 * np.eye(3)), lo, hi)
    t.update(A=m.tolist(), mu_src=ms.tolist(), mu_hero=mh.tolist())
    return t


def apply_transfer(rgb, t: dict):
    """rgb (..., 3) display 0..1 through a fitted transfer."""
    rgb = np.asarray(rgb, np.float64)
    m = t.get("method", "none")
    if m == "none":
        return rgb
    if m == "look":
        return apply_look(rgb, t)
    if m == "neutral":
        lab = lin_to_lab(fit_gamut(to_linear(rgb) * np.asarray(t["gains"])))
        lab[..., 0] = monotone(t["tone_x"], t["tone_y"])(lab[..., 0])
        lab[..., 1:] *= float(t["sat"])
        return lab_to_rgb(lab)
    lab = rgb_to_lab(rgb)
    out = (lab - np.asarray(t["mu_src"])) @ np.asarray(t["A"]).T + np.asarray(t["mu_hero"])
    return lab_to_rgb(out)


# --------------------------------------------------------------------------- look: a reference's stylised grade
LOOK_Q = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
BANDS = ("shadows", "mids", "highlights")
SKIN_DEFAULT = {"hue": 55.0, "hue_sd": 18.0, "chroma": 22.0, "chroma_sd": 12.0}


def band_weights(L):
    """Soft shadow / mid / highlight weights from CIELAB L (they sum to 1)."""
    L = np.asarray(L, np.float64)
    s = 1 - ops.smoothstep(20, 45, L).astype(np.float64)
    h = ops.smoothstep(55, 80, L).astype(np.float64)
    return np.stack([s, np.clip(1 - s - h, 0, 1), h], axis=-1)


def fit_tone(ls: np.ndarray, lh: np.ndarray, lo: float = 0.45, hi: float = 2.2) -> tuple[list[float], list[float]]:
    """A monotone tone curve on L that maps the source's luminance percentiles onto the reference's (lifted or crushed
    blacks, film contrast, rolled highlights), with every segment's slope held to [lo, hi] so it cannot posterise or
    clip a range, lightly smoothed. Returns the knots."""
    xs, ys = np.percentile(ls, LOOK_Q), np.percentile(lh, LOOK_Q)
    xk, yk = [float(xs[0])], [float(ys[0])]
    for x, y in zip(xs[1:], ys[1:], strict=True):
        if x - xk[-1] >= 1.0:
            xk.append(float(x))
            yk.append(float(y))
    if len(xk) < 2:
        return [0.0, 100.0], [0.0, 100.0]
    s0 = float(np.clip((yk[1] - yk[0]) / (xk[1] - xk[0]), lo, hi))
    s1 = float(np.clip((yk[-1] - yk[-2]) / (xk[-1] - xk[-2]), lo, hi))
    xk = [0.0] + xk + [100.0]
    yk = [max(0.0, yk[0] - xk[1] * s0)] + yk + [min(100.0, yk[-1] + (100 - xk[-1]) * s1)]
    y = np.asarray(yk)
    y[1:-1] = 0.25 * y[:-2] + 0.5 * y[1:-1] + 0.25 * y[2:]
    dx = np.diff(xk)
    for _ in range(6):  # slopes within [lo, hi] and the curve inside 0..100: forward and backward passes
        y[0] = max(y[0], 0.0)
        for i in range(len(y) - 1):
            y[i + 1] = np.clip(y[i + 1], y[i] + lo * dx[i], y[i] + hi * dx[i])
        y[-1] = min(y[-1], 100.0)
        for i in range(len(y) - 2, -1, -1):
            y[i] = np.clip(y[i], y[i + 1] - hi * dx[i], y[i + 1] - lo * dx[i])
    return xk, np.clip(y, 0, 100).tolist()


def _ab_stats(lab: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float, float]:
    ws = w.sum()
    if ws < 1e-9:
        return np.zeros(2), 0.0, 0.0
    m = (lab[:, 1:] * w[:, None]).sum(axis=0) / ws
    c = float(np.sqrt((w * (lab[:, 1] ** 2 + lab[:, 2] ** 2)).sum() / ws))
    return m, c, float(ws / len(w))


def sector_weights(h: np.ndarray, n: int = 6) -> np.ndarray:
    """Raised-cosine weights of hue angle (degrees) over n sectors; they sum to 1."""
    out = []
    for j in range(n):
        d = np.abs(wrap(h - j * 360 / n)) / (360 / n)
        out.append(np.where(d < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(d, 1))), 0.0))
    return np.stack(out, axis=-1)


def fit_look(src_rgb: np.ndarray, hero_rgb: np.ndarray, hues: bool = True) -> dict:
    """The look of a reference: the tone curve, then per tonal band (shadows, mids, highlights) a tint and a saturation
    gain, then optional per hue-sector saturation. All measured on the whole frames (N x 3 display RGB)."""
    a, b = rgb_to_lab(src_rgb), rgb_to_lab(hero_rgb)
    tx, ty = fit_tone(a[:, 0], b[:, 0])
    a2 = a.copy()
    a2[:, 0] = monotone(tx, ty)(a[:, 0])
    wa, wb = band_weights(a2[:, 0]), band_weights(b[:, 0])
    bands = []
    for k, name in enumerate(BANDS):
        ms, cs, ss = _ab_stats(a2, wa[:, k])
        mh, ch, sh = _ab_stats(b, wb[:, k])
        if ss < 0.03 or sh < 0.03 or cs < 1e-3:
            bands.append({"band": name, "gain": 1.0, "offset": [0.0, 0.0], "used": False})
            continue
        g = float(np.clip(ch / cs, 0.5, 1.6))
        off = np.clip(mh - g * ms, -15, 15)
        bands.append({"band": name, "gain": round(g, 4), "offset": [round(float(v), 3) for v in off], "used": True})
    t = {"tone_x": tx, "tone_y": ty, "bands": bands, "sectors": None}
    if hues:
        x = _look_bands(a2, bands)
        cs_, ch_ = np.hypot(x[:, 1], x[:, 2]), np.hypot(b[:, 1], b[:, 2])
        hs_, hh_ = sector_weights(np.degrees(np.arctan2(x[:, 2], x[:, 1]))), sector_weights(np.degrees(np.arctan2(b[:, 2], b[:, 1])))
        hs_ = hs_ * (cs_ > 5)[:, None]
        hh_ = hh_ * (ch_ > 5)[:, None]
        gains = []
        for j in range(hs_.shape[1]):
            ss, sh = hs_[:, j].mean(), hh_[:, j].mean()
            if ss < 0.03 or sh < 0.03:
                gains.append(1.0)
                continue
            gains.append(round(float(np.clip((ch_ * hh_[:, j]).sum() / hh_[:, j].sum() / max((cs_ * hs_[:, j]).sum() / hs_[:, j].sum(), 1e-6), 0.6, 1.3)), 4))
        t["sectors"] = gains
    return t


def _look_bands(lab: np.ndarray, bands: list[dict]) -> np.ndarray:
    w = band_weights(lab[..., 0])
    ab = np.zeros(lab.shape[:-1] + (2,))
    for k, bd in enumerate(bands):
        ab += w[..., k:k + 1] * (bd["gain"] * lab[..., 1:] + np.asarray(bd["offset"]))
    out = lab.copy()
    out[..., 1:] = ab
    return out


def skin_qualifier(lab: np.ndarray, skin: dict) -> np.ndarray:
    """0..1: how skin-like each colour is (a soft hue and chroma window from this clip's face skin)."""
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    c = np.hypot(lab[..., 1], lab[..., 2])
    return np.exp(-0.5 * ((wrap(h - skin["hue"]) / skin["hue_sd"]) ** 2 + ((c - skin["chroma"]) / skin["chroma_sd"]) ** 2))


def skin_window(skin_rgb: np.ndarray | None, fallback: bool = False) -> dict | None:
    """The skin qualifier's hue and chroma window, from this clip's skin (face or skin matte). Without skin there is
    nothing to protect (P7): None, unless `fallback` asks for the v1 default range (which also held amber oil, gold and
    wood back from the look)."""
    if skin_rgb is None or len(skin_rgb) < 200:
        return dict(SKIN_DEFAULT, source="default skin range (no face skin)") if fallback else None
    lab = rgb_to_lab(skin_rgb)
    h = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    c = np.hypot(lab[:, 1], lab[:, 2])
    hm = float(np.degrees(np.arctan2(np.sin(np.radians(h)).mean(), np.cos(np.radians(h)).mean())))
    return {"hue": round(hm, 2), "hue_sd": round(float(max(np.std(wrap(h - hm)), 8.0) * 1.5), 2),
            "chroma": round(float(np.median(c)), 2), "chroma_sd": round(float(max(np.std(c), 5.0) * 1.5), 2), "source": "this clip's face skin"}


def apply_look(rgb, t: dict):
    rgb = np.asarray(rgb, np.float64)
    lab = rgb_to_lab(rgb)
    k = skin_qualifier(lab, t["skin"]) * float(t["skin_protect"]) if t.get("skin") else np.zeros(lab.shape[:-1])
    if t.get("protect") and t.get("protect_strength", 0) > 0:
        k = np.maximum(k, protect_weight(lab, t["protect"]) * float(t["protect_strength"]))
    x = lab.copy()
    x[..., 0] = monotone(t["tone_x"], t["tone_y"])(lab[..., 0])
    x = _look_bands(x, t["bands"])
    if t.get("sectors"):
        c = np.hypot(x[..., 1], x[..., 2])
        g = (sector_weights(np.degrees(np.arctan2(x[..., 2], x[..., 1]))) * np.asarray(t["sectors"])).sum(axis=-1)
        x[..., 1:] *= (np.where(c > 1e-6, g, 1.0))[..., None]
    look = lab_to_rgb(x)
    base = apply_transfer(rgb, t["neutral"])
    return look * (1 - k[..., None]) + base * k[..., None]


def look_report(src_rgb: np.ndarray, hero_rgb: np.ndarray) -> dict:
    """How close a frame set is to the reference's look: the mean absolute difference of the luminance percentiles
    (5 to 95), and per tonal band the distance of the mean (a, b) tint and the chroma ratio."""
    a, b = rgb_to_lab(src_rgb), rgb_to_lab(hero_rgb)
    q = LOOK_Q[1:-1]
    lum = float(np.mean(np.abs(np.percentile(a[:, 0], q) - np.percentile(b[:, 0], q))))
    wa, wb = band_weights(a[:, 0]), band_weights(b[:, 0])
    out = {"lum_percentile_error": round(lum, 2), "bands": {}}
    for k, name in enumerate(BANDS):
        ms, cs, _ = _ab_stats(a, wa[:, k])
        mh, ch, _ = _ab_stats(b, wb[:, k])
        out["bands"][name] = {"tint_difference": round(float(np.linalg.norm(ms - mh)), 2), "chroma_ratio": round(cs / max(ch, 1e-6), 3)}
    out["tint_difference_mean"] = round(float(np.mean([v["tint_difference"] for v in out["bands"].values()])), 2)
    return out

def protect_weight(lab: np.ndarray, protect: list) -> np.ndarray:
    """0..1: how close each colour is to a protected product colour ([L, a, b, radius] in CIELAB; 1 inside the radius,
    falling to 0 at twice it)."""
    w = np.zeros(lab.shape[:-1])
    for q in protect:
        d = np.linalg.norm(lab - np.asarray(q[:3], np.float64), axis=-1)
        w = np.maximum(w, np.clip(2 - d / max(float(q[3]), 1e-6), 0, 1))
    return w


def skin_rotation(rgb, delta: float, centre: float, half_width: float = 32.0, chroma: float | None = None, chroma_sd: float | None = None,
                  protect: list | None = None):
    """Rotate hues within half_width degrees of centre by up to delta (raised-cosine weight), keeping luma; near-neutral
    pixels (chroma under 0.015) are left alone, full effect from 0.04. A 'hue vs hue' secondary on the skin range.

    P7: with the skin's own chroma (`chroma`, `chroma_sd`, vectorscope units) colours far more saturated than the skin
    (an orange label, amber oil) fade out of the rotation, and `protect` ([L, a, b, radius] product colours) are never
    rotated, so the skin-line fix does not move label colours."""
    rgb = np.asarray(rgb, np.float64)
    if abs(delta) < 1e-6:
        return rgb
    y, cb, cr = ycbcr(rgb)
    h = hue_deg(cb, cr)
    c = np.hypot(cb, cr)
    d = np.abs(wrap(h - centre)) / half_width
    w = np.where(d < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(d, 1))), 0.0) * np.clip((c - 0.015) / 0.025, 0, 1)
    if chroma is not None:
        top = chroma + 2.5 * max(float(chroma_sd or 0), 0.01)
        w = w * np.where(c <= top, 1.0, np.exp(-0.5 * ((c - top) / max(float(chroma_sd or 0), 0.01)) ** 2))
    if protect:
        w = w * (1 - protect_weight(rgb_to_lab(np.clip(rgb, 0, 1)), protect))
    ang = np.radians(delta * w)
    ca, sa = np.cos(ang), np.sin(ang)
    return np.clip(from_ycbcr(y, cb * ca - cr * sa, cb * sa + cr * ca), 0, 1)


def grade_fn(t: dict, skin: dict | None):
    def f(rgb):
        out = apply_transfer(rgb, t)
        if skin and skin.get("delta"):
            out = skin_rotation(out, skin["delta"], skin["centre"], skin.get("half_width", 32.0), skin.get("chroma"), skin.get("chroma_sd"), skin.get("protect"))
        return out

    return f


# --------------------------------------------------------------------------- .cube files
def cube_write(path: Path, fn, size: int = 33, title: str = "luigi colour") -> Path:
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")  # red changes fastest in a .cube file
    out = np.clip(fn(np.stack([r, gg, b], -1).reshape(-1, 3)), 0, 1)
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
    return Path(path)


def cube_read(path: Path) -> dict:
    """{size, table (b, g, r, 3), lo, hi} of a 3D .cube (a 1D LUT is refused)."""
    size, lo, hi, rows = 0, np.zeros(3), np.ones(3), []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        k = s.split()
        if k[0] == "LUT_3D_SIZE":
            size = int(k[1])
        elif k[0] == "LUT_1D_SIZE":
            raise CapabilityError("colour: 1D .cube files are not supported; export a 3D LUT")
        elif k[0] == "DOMAIN_MIN":
            lo = np.array([float(v) for v in k[1:4]])
        elif k[0] == "DOMAIN_MAX":
            hi = np.array([float(v) for v in k[1:4]])
        elif k[0][0].isdigit() or k[0][0] in "-.":
            rows.append([float(v) for v in k[:3]])
    if not 2 <= size <= 256 or len(rows) != size ** 3:
        raise CapabilityError(f"colour: {Path(path).name} is not a valid 3D .cube (size {size}, {len(rows)} rows)")
    return {"size": size, "table": np.asarray(rows).reshape(size, size, size, 3), "lo": lo, "hi": hi}


def cube_apply(rgb, lut: dict):
    """Trilinear lookup of display RGB through a parsed .cube."""
    rgb = np.asarray(rgb, np.float64)
    n, tab = lut["size"], lut["table"]
    x = np.clip((rgb - lut["lo"]) / np.maximum(lut["hi"] - lut["lo"], 1e-9), 0, 1) * (n - 1)
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    f = x - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    out = 0
    for db, wb in ((0, 1 - fb), (1, fb)):
        for dg, wg in ((0, 1 - fg), (1, fg)):
            for dr, wr in ((0, 1 - fr), (1, fr)):
                out = out + wb * wg * wr * tab[b0 + db, g0 + dg, r0 + dr]
    return out


# --------------------------------------------------------------------------- regions and the skin check
def unpack_skin(npz: Path) -> np.ndarray:
    z = np.load(npz)
    n, h, w = (int(v) for v in z["shape"])
    return np.unpackbits(z["skin"], axis=-1)[..., :w].astype(bool).reshape(n, h, w)


def resize_mask(m: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127


def face_region(faces: list[dict], w: int, h: int, inner: float = 0.8) -> np.ndarray:
    """The inner part of each face box (cheeks, nose, forehead; less hair and background)."""
    m = np.zeros((h, w), bool)
    for f in faces:
        x, y, bw, bh = f["box"]
        cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
        hw, hh = bw * w * inner / 2, bh * h * inner / 2
        m[max(0, int(cy - hh)):min(h, int(cy + hh)), max(0, int(cx - hw)):min(w, int(cx + hw))] = True
    return m


def person_region(faces: list[dict], w: int, h: int) -> np.ndarray:
    """A coarse person box from each face: 3.4 face widths wide, from just above the head to the bottom of the frame."""
    m = np.zeros((h, w), bool)
    for f in faces:
        x, y, bw, bh = f["box"]
        cx = (x + bw / 2) * w
        m[max(0, int((y - 0.45 * bh) * h)):, max(0, int(cx - 1.7 * bw * w)):min(w, int(cx + 1.7 * bw * w))] = True
    return m


def skin_stats(frames: list[np.ndarray], masks: list[np.ndarray | None], target: float = SKIN_LINE) -> dict:
    """Mean skin chroma vector over all frames' masked pixels, its hue, the error to the skin line, and per-frame hues."""
    cbs, crs, per = [], [], []
    for rgb, m in zip(frames, masks, strict=True):
        if m is None or m.sum() < 30:
            per.append(None)
            continue
        _, cb, cr = ycbcr(rgb[m])
        cbs.append(cb)
        crs.append(cr)
        per.append(round(float(hue_deg(cb.mean(), cr.mean())), 2))
    if not cbs:
        return {"pixels": 0, "hue": None, "error": None, "frames": per}
    cb, cr = np.concatenate(cbs), np.concatenate(crs)
    hue = float(hue_deg(cb.mean(), cr.mean()))
    hs = np.asarray([p for p in per if p is not None])
    return {"pixels": int(len(cb)), "hue": round(hue, 2), "error": round(float(wrap(hue - target)), 2),
            "chroma": round(float(np.hypot(cb.mean(), cr.mean())), 4), "frame_spread": round(float(np.std(wrap(hs - hue))), 2) if len(hs) else None,
            "frames": per}


def skin_de(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """CIE76 difference between the median skin colours of two pixel sets (None without skin on both)."""
    if a is None or b is None or len(a) < 50 or len(b) < 50:
        return None
    return round(float(np.linalg.norm(np.median(rgb_to_lab(a), axis=0) - np.median(rgb_to_lab(b), axis=0))), 2)


def de2000(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference between CIELAB arrays (..., 3) (Sharma, Wu and Dalal 2005)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]
    cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cm ** 7 / (cm ** 7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1 + g), a2 * (1 + g)
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dl, dc = L2 - L1, c2p - c1p
    dh = np.where(c1p * c2p == 0, 0.0, wrap(h2p - h1p))
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lm, cmp_ = (L1 + L2) / 2, (c1p + c2p) / 2
    hs = h1p + h2p
    hm = np.where(c1p * c2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    t = 1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63))
    sl = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    sc, sh = 1 + 0.045 * cmp_, 1 + 0.015 * cmp_ * t
    rt = -2 * np.sqrt(cmp_ ** 7 / (cmp_ ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dH / sh) ** 2 + rt * (dc / sc) * (dH / sh))


def hex_rgb(h: str) -> np.ndarray:
    h = str(h).lstrip("#")
    if len(h) != 6:
        raise CapabilityError(f"colour: {h!r} is not a #RRGGBB colour")
    return np.asarray([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64) / 255


def box_pixels(frames: list[np.ndarray], box: list[float]) -> list[np.ndarray]:
    """Masks of a box [x0, y0, x1, y1] (fractions of the frame) on each frame, unclipped pixels only."""
    out = []
    for rgb in frames:
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), bool)
        m[int(box[1] * h):max(int(box[1] * h) + 1, int(box[3] * h)), int(box[0] * w):max(int(box[0] * w) + 1, int(box[2] * w))] = True
        out.append(m & (rgb.max(axis=-1) < 0.985) & (rgb.min(axis=-1) > 0.015))
    return out


def product_masks(frames: list[np.ndarray], spec: dict, radius: float) -> list[np.ndarray]:
    """Where a declared product colour is in the source frames: its `box`, or the pixels within `radius` (CIE76) of
    its `hex` (the source label colour)."""
    if spec.get("box"):
        return box_pixels(frames, spec["box"])
    ref = rgb_to_lab(hex_rgb(spec["hex"]))
    return [np.linalg.norm(rgb_to_lab(f) - ref, axis=-1) <= radius for f in frames]


def auto_product_colours(frames: list[np.ndarray], skins: list[np.ndarray | None], k: int = 3, min_share: float = 0.01) -> list[dict]:
    """The frame's dominant saturated colours that are not face skin (chroma over 20): k-means on (a, b), the clusters
    over min_share of the pixels. What a label, an oil or a product body most likely is, when none is declared."""
    px, total = [], 0
    for rgb, sk in zip(frames, skins, strict=True):
        lab = rgb_to_lab(rgb[::4, ::4])
        m = np.hypot(lab[..., 1], lab[..., 2]) > 20
        if sk is not None:
            m &= ~sk[::4, ::4]
        px.append(lab[m])
        total += m.size
    x = np.concatenate(px) if px else np.zeros((0, 3))
    if len(x) < 200:
        return []
    rng = np.random.default_rng(0)
    xs = x[rng.choice(len(x), min(len(x), 20000), replace=False)]
    c = xs[rng.choice(len(xs), k, replace=False)][:, 1:]
    for _ in range(20):
        lab_ = np.argmin(((xs[:, None, 1:] - c[None]) ** 2).sum(-1), axis=1)
        c = np.stack([xs[lab_ == j, 1:].mean(axis=0) if (lab_ == j).any() else c[j] for j in range(k)])
    out = []
    for j in range(k):
        sel = xs[lab_ == j]
        share = len(sel) / len(xs) * len(x) / max(total, 1)
        if share >= min_share:
            mu = sel.mean(axis=0)
            rgb = np.clip(lab_to_rgb(mu), 0, 1)
            out.append({"name": f"auto{j + 1}", "hex": "#" + "".join(f"{int(round(v * 255)):02X}" for v in rgb), "share": round(float(share), 3), "auto": True})
    return out


def product_report(before: list[np.ndarray], after: list[np.ndarray], specs: list[dict], radius: float, tol: float) -> list[dict]:
    """Each product colour measured on the same source pixels before and after the grade: the shift (CIEDE2000) and,
    with a reference swatch (`ref` hex, or the `hex` of a declared colour), the distance to it before and after.
    ok: the shift is within tol, or the grade moved it toward its reference."""
    out = []
    for sp in specs:
        ms = product_masks(before, sp, radius)
        n = int(sum(int(m.sum()) for m in ms))
        if n < 50:
            out.append({"name": sp.get("name", "?"), "pixels": n, "ok": True, "note": "not found in the frames"})
            continue
        lb = rgb_to_lab(np.concatenate([f[m] for f, m in zip(before, ms, strict=True)])).mean(axis=0)
        la = rgb_to_lab(np.concatenate([f[m] for f, m in zip(after, ms, strict=True)])).mean(axis=0)
        shift = float(de2000(lb, la))
        r = {"name": sp.get("name", "?"), "pixels": n, "lab_before": [round(float(v), 2) for v in lb], "lab_after": [round(float(v), 2) for v in la],
             "shift_de00": round(shift, 2), "hue_shift_deg": round(float(wrap(np.degrees(np.arctan2(la[2], la[1]) - np.arctan2(lb[2], lb[1])))), 2),
             "auto": bool(sp.get("auto")), "hex": sp.get("hex"), "share": sp.get("share")}
        ref = sp.get("ref") or (sp.get("hex") if not sp.get("auto") and not sp.get("box") else None)
        if ref:
            lr = rgb_to_lab(hex_rgb(ref))
            r["ref"] = ref
            r["ref_de00_before"], r["ref_de00_after"] = round(float(de2000(lb, lr)), 2), round(float(de2000(la, lr)), 2)
        toward = ref is not None and r["ref_de00_after"] <= r["ref_de00_before"] + 0.5
        r["ok"] = shift <= tol or toward
        out.append(r)
    return out


def neutral_ab(px: np.ndarray) -> list[float]:
    """Mean (a, b) of the near-neutral pixels: the cast a white or grey wall carries (0, 0 is neutral)."""
    lab = rgb_to_lab(px)
    return [round(float(v), 2) for v in lab[neutral_set(lab)][:, 1:].mean(axis=0)]


# --------------------------------------------------------------------------- pictures
def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):
        return ImageFont.load_default()


def vectorscope(rgb_frames: list[np.ndarray], skin_masks: list[np.ndarray | None], title: str, size: int = 360,
                target: float = SKIN_LINE, zoom: float = 2.0) -> Image.Image:
    """A vectorscope (Cb right, Cr up, zoomed `zoom` x so skin is readable): pixel density in grey, skin pixels in
    orange, the 75% colour targets, the skin line and the mean skin vector with its angle."""
    px = np.concatenate([f.reshape(-1, 3)[:: max(1, f.shape[0] * f.shape[1] // 60000)] for f in rgb_frames])
    _, cb, cr = ycbcr(px)
    c = size / 2
    rad = c * 0.92
    sx = np.clip(c + cb * 2 * rad * zoom, 0, size - 1).astype(int)
    sy = np.clip(c - cr * 2 * rad * zoom, 0, size - 1).astype(int)
    hist = np.zeros((size, size))
    np.add.at(hist, (sy, sx), 1)
    hist = ops.gauss_fine(hist, 1.2)  # 8-bit sources fall on a lattice of chroma values; soften it so scopes compare
    dens = np.log1p(hist * 4) / max(np.log1p(hist * 4).max(), 1e-9)
    img = np.zeros((size, size, 3))
    img += (dens ** 0.7)[..., None] * np.array([210, 220, 210])
    sk = [f[m] for f, m in zip(rgb_frames, skin_masks, strict=True) if m is not None and m.any()]
    mean_vec = None
    if sk:
        s = np.concatenate(sk)
        s = s[:: max(1, len(s) // 20000)]
        _, kb, kr = ycbcr(s)
        hx = np.clip(c + kb * 2 * rad * zoom, 0, size - 1).astype(int)
        hy = np.clip(c - kr * 2 * rad * zoom, 0, size - 1).astype(int)
        img[hy, hx] = (255, 150, 40)
        mean_vec = (float(kb.mean()), float(kr.mean()))
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.ellipse([c - rad, c - rad, c + rad, c + rad], outline=(70, 70, 70))
    d.line([c - rad, c, c + rad, c], fill=(55, 55, 55))
    d.line([c, c - rad, c, c + rad], fill=(55, 55, 55))
    for name, rgb in (("R", (1, 0, 0)), ("Mg", (1, 0, 1)), ("B", (0, 0, 1)), ("Cy", (0, 1, 1)), ("G", (0, 1, 0)), ("Yl", (1, 1, 0))):
        _, b_, r_ = ycbcr(np.asarray(rgb, float) * 0.75)
        tx, ty = c + b_ * 2 * rad * zoom, c - r_ * 2 * rad * zoom
        if abs(tx - c) < c - 6 and abs(ty - c) < c - 6:
            d.rectangle([tx - 5, ty - 5, tx + 5, ty + 5], outline=(160, 160, 160))
            d.text((tx + 7, ty - 7), name, fill=(170, 170, 170), font=font(11))
    a = np.radians(target)
    d.line([c, c, c + rad * np.cos(a), c - rad * np.sin(a)], fill=(80, 200, 255), width=1)
    d.text((c + rad * np.cos(a) - 30, c - rad * np.sin(a) - 16), f"skin line {target:g}", fill=(80, 200, 255), font=font(12))
    if mean_vec is not None:
        h = float(hue_deg(*mean_vec))
        mx, my = c + mean_vec[0] * 2 * rad * zoom, c - mean_vec[1] * 2 * rad * zoom
        d.line([c, c, mx, my], fill=(255, 60, 60), width=2)
        d.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=(255, 60, 60))
        d.text((8, size - 22), f"skin {h:.1f} deg, {wrap(h - target):+.1f} off the line", fill=(255, 120, 100), font=font(13))
    d.text((8, 6), title, fill=(235, 235, 235), font=font(15))
    d.text((size - 128, 6), f"zoom {zoom:g}x (targets 75%)", fill=(120, 120, 120), font=font(11))
    return im


def label(im: np.ndarray, text: str, scale: float = 1.0) -> np.ndarray:
    p = Image.fromarray(np.asarray(im, np.uint8))
    d = ImageDraw.Draw(p)
    f = font(max(12, int(22 * scale)))
    x0, y0, x1, y1 = d.textbbox((10, 8), text, font=f)
    d.rectangle([x0 - 6, y0 - 4, x1 + 6, y1 + 4], fill=(0, 0, 0))
    d.text((10, 8), text, fill=(255, 255, 255), font=f)
    return np.asarray(p)


def sheet(rows: list[list[np.ndarray]], labels: list[str], out: Path, tw: int = 300, gap: int = 6) -> Path:
    th = round(tw * rows[0][0].shape[0] / rows[0][0].shape[1])
    cols = max(len(r) for r in rows)
    top = 34
    s = Image.new("RGB", (cols * tw + (cols - 1) * gap, top + len(rows) * th + (len(rows) - 1) * gap), (20, 20, 20))
    d = ImageDraw.Draw(s)
    for i, lab in enumerate(labels):
        d.text((i * (tw + gap) + 6, 8), lab, fill=(235, 235, 235), font=font(16))
    for r, row in enumerate(rows):
        for i, a in enumerate(row):
            s.paste(Image.fromarray(np.asarray(a, np.uint8)).resize((tw, th), Image.LANCZOS), (i * (tw + gap), top + r * (th + gap)))
    s.save(out, quality=90)
    return out


# --------------------------------------------------------------------------- the capability
def load_rgb(p: Path, w: int | None = None) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if w and im.width != w:
        im = im.resize((w, round(im.height * w / im.width)), Image.BILINEAR)
    return np.asarray(im, np.float64) / 255.0


def pick_idx(n: int, k: int) -> list[int]:
    k = max(1, min(k, n))
    return sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})


def mask_frames(path: Path, times: list[float], w: int, h: int, fps: float) -> list[np.ndarray]:
    """A subject mask per analysis time (a matte video or a still; alpha or luma above 0.5)."""
    lay = Layer(path, w, h, fps)
    try:
        out = []
        for t in times:
            out.append(to_alpha(lay.frame(int(round(t * fps))), lay.has_alpha) > 0.5)
        return out
    finally:
        lay.close()


class MaskReader:
    """A subject matte read in increasing time order as a 0..1 weight at w x h, linearly interpolated between the
    matte's own frames (it may run at a lower rate than the clip). mask: {path, offset (s), fps}."""

    def __init__(self, mask: dict, w: int, h: int):
        self.lay = Layer(mask["path"], w, h, mask["fps"])
        self.offset, self.fps = float(mask["offset"]), float(mask["fps"])
        self.still = self.lay.still
        self.frames: dict[int, np.ndarray] = {}

    def _get(self, i: int) -> np.ndarray:
        if self.still:
            return to_alpha(self.lay.frame(0), self.lay.has_alpha)
        while self.lay.i < i and self.lay.p is not None:
            k = self.lay.i + 1
            self.frames[k] = to_alpha(self.lay.frame(k), self.lay.has_alpha)
            if self.lay.i < k:  # the matte ended: hold its last frame
                break
            for old in [j for j in self.frames if j < k - 2]:
                del self.frames[old]
        if not self.frames:
            self.frames[max(self.lay.i, 0)] = to_alpha(self.lay.frame(0), self.lay.has_alpha)
        return self.frames.get(i, self.frames[max(j for j in self.frames if j <= i)] if any(j <= i for j in self.frames) else self.frames[min(self.frames)])

    def at(self, t: float) -> np.ndarray:
        f = max(0.0, (t - self.offset) * self.fps)
        i = int(np.floor(f))
        a, b = self._get(i), self._get(i + 1)
        u = np.float32(f - i)
        return a if u < 1e-4 or b is a else (a * (1 - u) + b * u).astype(np.float32)

    def close(self) -> None:
        self.lay.close()


@register
class Colour(Capability):
    name = "colour"
    version = "1.2"
    summary = "Device normalisation (ingest), shot match to a hero on masked regions, .cube grade and export, skin-line check, multi-LUT grade for mixed light, product-colour QC"
    optional = ("hero", "lut", "mask", "hero_mask", "skin_mask")
    defaults = {"start": 0.0, "end": None, "hero_time": None, "method": "neutral", "region": "auto", "strength": 1.0, "limit": 1.6,
                "skin_line": SKIN_LINE, "skin_correct": 1.0, "skin_max": 15.0, "skin_tolerance": 5.0, "samples": 10,
                "lut_size": 33, "crf": 16, "ingest": {}, "skin_protect": 0.8, "look_hues": True,
                # mixed light (1.1): one LUT per light region and time segment when the light disagrees
                "lighting": "auto", "split": "auto", "mixed_threshold": 9.5, "white_threshold": 13.0, "subject_threshold": 13.0, "time_threshold": 6.0,
                "min_segment": 1.0, "balance": 0.8, "feather": 0.04, "field_sigma": 0.1, "transition": 0.4,
                "matte_fps": 12, "matte_scale": 0.5,
                # product-safe (1.2): skin protection only where there is skin, a skin-line window measured on the skin, white
                # balance that never chases the product, and the product's colours checked before and after
                "skin_fallback": False, "skin_window": "measured", "white_point": None, "hero_white_point": None, "neutral_max_chroma": 10.0,
                "product_colours": "auto", "product_radius": 12.0, "product_tolerance": 8.0, "product_protect": 0.0}
    backends = (*B.ML_LOCAL, B.LOCAL)

    def check(self, p):
        if not (1 <= int(p["matte_fps"]) <= 60) or not (0.1 <= float(p["matte_scale"]) <= 1.0):
            raise CapabilityError("colour: matte_fps 1 to 60 and matte_scale 0.1 to 1 (the subject matte for split subject)")
        if p["method"] not in METHODS:
            raise CapabilityError(f"colour: method must be one of {', '.join(METHODS)}")
        if p["region"] not in REGIONS:
            raise CapabilityError(f"colour: region must be one of {', '.join(REGIONS)}")
        for k, lo, hi in (("strength", 0, 1), ("limit", 1.0, 4.0), ("skin_line", 0, 360), ("skin_correct", 0, 1), ("skin_max", 0, 45),
                          ("skin_tolerance", 0.1, 45), ("samples", 1, 60), ("lut_size", 9, 65), ("crf", 0, 51), ("start", 0, 1e6)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"colour: {k} must be {lo} to {hi}")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("colour: end must be after start")
        if not 0 <= float(p["skin_protect"]) <= 1:
            raise CapabilityError("colour: skin_protect must be 0 to 1")
        if p["skin_window"] not in ("measured", "wide") or not isinstance(p["skin_fallback"], bool):
            raise CapabilityError("colour: skin_window is measured or wide; skin_fallback true or false")
        for k in ("white_point", "hero_white_point"):
            v = p[k]
            if v is not None and not (isinstance(v, str) and re.fullmatch(r"#?[0-9A-Fa-f]{6}", v)) and not (
                    isinstance(v, list) and len(v) == 4 and 0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
                raise CapabilityError(f"colour: {k} is null, a #RRGGBB colour or a box [x0, y0, x1, y1] in frame fractions")
        pc = p["product_colours"]
        if pc not in ("auto", "off") and not (isinstance(pc, list) and all(isinstance(c, dict) and ("hex" in c or "box" in c) for c in pc)):
            raise CapabilityError("colour: product_colours is auto, off or a list of {name, hex | box, ref?}")
        if isinstance(pc, list):
            for c in pc:
                for k in ("hex", "ref"):
                    if k in c and not re.fullmatch(r"#?[0-9A-Fa-f]{6}", str(c[k])):
                        raise CapabilityError(f"colour: product colour {c.get('name', '?')} {k} must be #RRGGBB")
                if "box" in c and not (isinstance(c["box"], list) and len(c["box"]) == 4 and 0 <= c["box"][0] < c["box"][2] <= 1 and 0 <= c["box"][1] < c["box"][3] <= 1):
                    raise CapabilityError("colour: a product colour box is [x0, y0, x1, y1] in frame fractions")
        for k, lo, hi in (("neutral_max_chroma", 2, 60), ("product_radius", 2, 40), ("product_tolerance", 0.5, 30), ("product_protect", 0, 1)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"colour: {k} must be {lo} to {hi}")
        if not isinstance(p["look_hues"], bool):
            raise CapabilityError("colour: look_hues must be true or false")
        if p["lighting"] not in LIGHTING:
            raise CapabilityError(f"colour: lighting must be one of {', '.join(LIGHTING)}")
        if p["split"] not in SPLITS:
            raise CapabilityError(f"colour: split must be one of {', '.join(SPLITS)}")
        for k, lo, hi in (("mixed_threshold", 0, 90), ("white_threshold", 0, 90), ("subject_threshold", 0, 90), ("time_threshold", 0.1, 90), ("min_segment", 0.2, 600),
                          ("balance", 0, 1), ("feather", 0, 0.5), ("field_sigma", 0.02, 0.5), ("transition", 0, 5)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"colour: {k} must be {lo} to {hi}")

    def models(self, backend, params):
        from ..registry import get

        m = ["ffmpeg", "luigi/colour-transfer"] + (["luigi/look-transfer"] if params.get("method") == "look" else [])
        if backend.device:
            m += get("faces").models(backend, get("faces").validate({}))
        return m

    # ---- analysis frames and masks for one clip
    def _clip(self, src: Path, work: Path, params: dict, backend, start: float, end: float | None, at: float | None, mask: Path | None,
              skin_mask: Path | None = None):
        ing = ingested(src, work, params["ingest"])
        frames, times = frame_list(ing)
        sel = [i for i, t in enumerate(times) if t >= start - 1e-6 and (end is None or t <= end + 1e-6)] or [0]
        if at is not None:
            sel = [min(sel, key=lambda i: abs(times[i] - at))]
        idx = [sel[i] for i in pick_idx(len(sel), int(params["samples"]))]
        rgbs = [load_rgb(frames[i]) for i in idx]
        h, w = rgbs[0].shape[:2]
        faces, skin = [[] for _ in idx], [None for _ in idx]
        if backend.device:
            fr = sub("faces", src, work, {"ingest": params["ingest"]}, backend)
            doc = json.loads(Path(fr.files["faces"]).read_text(encoding="utf-8"))
            sk = unpack_skin(Path(fr.files["skin"]))
            faces = [doc["frames"][i]["faces"] for i in idx]
            skin = [face_region(faces[k], w, h) & resize_mask(sk[i], w, h) if faces[k] else None for k, i in enumerate(idx)]
        subj = None
        meta = json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))
        if mask is not None:
            subj = mask_frames(mask, [times[i] for i in idx], w, h, float(meta.get("fps") or 30))
        skin_src = ["face" if m is not None else None for m in skin]
        if skin_mask is not None:  # P7: skin without a face (a shoulder, a palm) from a skin matte
            sm = mask_frames(skin_mask, [times[i] for i in idx], w, h, float(meta.get("fps") or 30))
            skin = [m if m is not None else (q if q.sum() >= 30 else None) for m, q in zip(skin, sm, strict=True)]
            skin_src = [s_ or ("matte" if m is not None else None) for s_, m in zip(skin_src, skin, strict=True)]
        return {"skin_source": skin_src, "ingest": ing, "idx": idx, "times": [times[i] for i in idx], "rgb": rgbs, "faces": faces, "skin": skin, "subject": subj, "size": (w, h)}

    def _region(self, clip: dict, region: str) -> list[np.ndarray]:
        out = []
        for k, rgb in enumerate(clip["rgb"]):
            h, w = rgb.shape[:2]
            ok = (rgb.max(axis=-1) < 0.985) & (rgb.min(axis=-1) > 0.015)  # clipped pixels say nothing about the light
            subj = clip["subject"][k] if clip["subject"] is not None else None
            if region in ("auto", "surround", "subject") and subj is None:
                subj = person_region(clip["faces"][k], w, h) if clip["faces"][k] else None
            if region in ("auto", "surround") and subj is not None:
                m = ok & ~subj
                out.append(m if m.mean() > 0.12 or region == "surround" else ok)  # a close-up leaves too little surround: whole frame
            elif region == "subject" and subj is not None:
                out.append(ok & subj)
            elif region == "skin":
                out.append(ok & clip["skin"][k] if clip["skin"][k] is not None else ok)
            else:
                out.append(ok)
        return out

    @staticmethod
    def _skin_pixels(clip: dict) -> np.ndarray | None:
        px = [rgb[m] for rgb, m in zip(clip["rgb"], clip["skin"], strict=True) if m is not None and m.any()]
        return np.concatenate(px) if px else None

    @staticmethod
    def _pixels(clip: dict, masks: list[np.ndarray], cap: int = 400000) -> np.ndarray:
        px = np.concatenate([rgb[m] for rgb, m in zip(clip["rgb"], masks, strict=True)])
        if len(px) < 500:
            raise CapabilityError("colour: the measuring region is nearly empty (check region and the masks)")
        return px[:: max(1, len(px) // cap)]

    def _fit(self, clip: dict, rgbs: list[np.ndarray], hero: dict | None, params: dict, region: str, notes: list[str]) -> dict:
        """Steps 2 and 3 on a set of analysis frames (the clip's own, or the clip's after the per-region balance): the
        transfer to the hero, then the skin-line rotation measured after it. Returns the grade as a function too."""
        c = {**clip, "rgb": rgbs}
        if params["method"] == "look" and region == "auto":
            region = "all"  # a look is the whole frame's: measure all of both
        regions = self._region(c, region)
        t = {"method": "none"}
        protect = self._protect(clip, params)
        if hero is not None and params["method"] != "none":
            wb = {"src_white": self._white(clip, params["white_point"]), "hero_white": self._white(hero, params["hero_white_point"]),
                  "max_chroma": float(params["neutral_max_chroma"])}
            t = fit_transfer(params["method"], self._pixels(c, regions), self._pixels(hero, self._region(hero, region)), float(params["limit"]),
                             self._skin_pixels(c), self._skin_pixels(hero),
                             look={"skin_protect": float(params["skin_protect"]), "hues": bool(params["look_hues"]), "skin_fallback": bool(params["skin_fallback"]),
                                   "protect": protect, "protect_strength": float(params["product_protect"])}, wb=wb)
            for w_ in (t.get("neutral", t).get("wb_notes") or []):
                if w_ not in notes:
                    notes.append(f"white balance: {w_}" + ("; the source's white balance is kept" if "no neutrals" in w_ else ""))
            t["strength"] = float(params["strength"])
        s = float(params.get("strength", 1.0))

        def matched(rgb):
            out = apply_transfer(rgb, t)
            return rgb + s * (out - rgb) if s < 1 else out

        target = float(params["skin_line"])
        after_match = skin_stats([matched(r) for r in rgbs], clip["skin"], target)
        skin = None
        if after_match["hue"] is not None and float(params["skin_correct"]) > 0:
            delta = float(np.clip(-after_match["error"] * float(params["skin_correct"]), -float(params["skin_max"]), float(params["skin_max"])))
            skin = {"delta": round(delta, 3), "centre": after_match["hue"], "half_width": 32.0}
            if params["skin_window"] == "measured":  # P7: the window the skin itself spans, so labels and oils stay put
                win = self._skin_spread([matched(r) for r in rgbs], clip["skin"])
                if win:
                    skin.update(win)
                if protect:
                    skin["protect"] = protect
            if abs(after_match["error"]) * float(params["skin_correct"]) > float(params["skin_max"]):
                notes.append(f"skin correction capped at {params['skin_max']} degrees (the skin was {after_match['error']:+.1f} off the line)")

        def full(rgb):
            out = matched(rgb)
            if skin:
                out = skin_rotation(out, skin["delta"], skin["centre"], skin["half_width"])
            return out

        return {"t": t, "skin": skin, "full": full, "after_match": after_match, "regions": regions}

    @staticmethod
    def _skin_spread(frames: list[np.ndarray], masks: list[np.ndarray | None]) -> dict | None:
        """The skin's own spread on the vectorscope: half width 2.5 hue SDs (12 to 32 degrees), and its chroma."""
        px = [f[m] for f, m in zip(frames, masks, strict=True) if m is not None and m.sum() >= 30]
        if not px:
            return None
        _, cb, cr = ycbcr(np.concatenate(px))
        h = hue_deg(cb, cr)
        hm = float(hue_deg(cb.mean(), cr.mean()))
        c = np.hypot(cb, cr)
        return {"half_width": round(float(np.clip(2.5 * np.std(wrap(h - hm)), 12, 32)), 2), "chroma": round(float(np.median(c)), 4),
                "chroma_sd": round(float(max(np.std(c), 0.01)), 4)}

    @staticmethod
    def _white(clip: dict, wp) -> list[float] | None:
        """A declared white point as display RGB: a #RRGGBB colour, or the mean of a box (frame fractions) on the frames."""
        if wp is None:
            return None
        if isinstance(wp, str):
            return hex_rgb(wp).tolist()
        px = np.concatenate([f[m] for f, m in zip(clip["rgb"], box_pixels(clip["rgb"], wp), strict=True)])
        if len(px) < 20:
            raise CapabilityError("colour: the white point box holds no usable pixels")
        return px.mean(axis=0).tolist()

    @staticmethod
    def _protect(clip: dict, params: dict) -> list:
        """Declared product colours as [L, a, b, radius] (measured in the source frames), kept out of the skin rotation."""
        pc = params["product_colours"]
        if not isinstance(pc, list):
            return []
        out = []
        for sp in pc:
            ms = product_masks(clip["rgb"], sp, float(params["product_radius"]))
            px = [f[m] for f, m in zip(clip["rgb"], ms, strict=True) if m.any()]
            if px:
                lab = rgb_to_lab(np.concatenate(px)).mean(axis=0)
                out.append([round(float(v), 2) for v in lab] + [float(params["product_radius"])])
        return out

    def execute(self, inputs, params, backend, work):
        src = inputs["src"]
        start = float(params["start"])
        end = None if params["end"] is None else float(params["end"])
        clip = self._clip(src, work, params, backend, start, end, None, inputs.get("mask"), inputs.get("skin_mask"))
        meta = json.loads(Path(clip["ingest"].files["ingest"]).read_text(encoding="utf-8"))
        files: dict[str, Path] = {}
        notes: list[str] = []
        region = "all" if params["method"] == "look" and params["region"] == "auto" else params["region"]
        hero = None
        if "hero" in inputs:
            hp = inputs["hero"]
            if hp.suffix.lower() in STILL:
                w, h = clip["size"]
                im = Image.open(hp).convert("RGB")
                im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
                rgb = np.asarray(im, np.float64) / 255
                hsub = None
                if "hero_mask" in inputs:
                    hsub = [to_alpha(np.asarray(Image.open(inputs["hero_mask"]).convert("RGBA").resize((rgb.shape[1], rgb.shape[0]))), True) > 0.5]
                hero = {"rgb": [rgb], "faces": [[]], "skin": [None], "subject": hsub, "times": [0.0], "size": (rgb.shape[1], rgb.shape[0])}
            else:
                hero = self._clip(hp, work, params, backend, 0.0, None, params["hero_time"], inputs.get("hero_mask"))
        elif params["method"] != "neutral":
            notes.append("no hero given: no match, method ignored")

        # ---- 2 and 3: the one-LUT grade (always made: match.cube, and the comparison when the light is mixed)
        g1 = self._fit(clip, clip["rgb"], hero, params, region, notes)
        t, skin, full, regions = g1["t"], g1["skin"], g1["full"], g1["regions"]
        target = float(params["skin_line"])
        before = skin_stats(clip["rgb"], clip["skin"], target)
        if g1["after_match"]["hue"] is None:
            notes.append("no face skin found: skin line not checked" if backend.device else "local backend: faces not run, skin line not checked")

        n = int(params["lut_size"])
        files["match"] = cube_write(work / "match.cube", full, n, "luigi colour match")
        lut = cube_read(files["match"])
        user = cube_read(inputs["lut"]) if "lut" in inputs else None
        if user is not None:
            files["graded_cube"] = cube_write(work / "graded.cube", lambda x: cube_apply(full(x), user), n, "luigi colour match + grade")
        final = cube_read(files.get("graded_cube", files["match"]))

        proxy = Path(clip["ingest"].files["proxy"])
        fps = float(meta.get("fps") or 30)
        cube = files.get("graded_cube", files["match"])
        trim = ["-ss", f"{start:.3f}"] + (["-t", f"{end - start:.3f}"] if end is not None else [])

        def ffgrade(out: Path, cube: Path = cube) -> Path:
            vf = (f"scale=in_color_matrix=bt709:in_range=tv,format=rgb48le,lut3d=file={filter_path(cube)}:interp=tetrahedral,"
                  "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
            ffmpeg.run(["-y", "-loglevel", "error", *trim, "-i", media_arg(proxy), "-map", "0:v:0", "-map", "0:a:0?", "-vf", vf, "-c:v", "libx264",
                        "-preset", "medium", "-crf", str(int(params["crf"])), "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
                        "-color_trc", "bt709", "-c:a", "copy", "-movflags", "+faststart", media_arg(out)])
            return out

        # ---- mixed light: measure per region and per time segment, then decide one LUT or several
        light = self._lighting(clip, params, inputs, backend, work, start, end, fps)
        lut_for = {}  # (segment, zone) -> parsed .cube
        if light["multi"]:
            self._balance(clip, light, params)
            g2 = self._fit(clip, light["balanced"], hero, params, region, [])
            t, skin, full_m = g2["t"], g2["skin"], g2["full"]
            rdir = work / "regions"
            rdir.mkdir(exist_ok=True)
            for k, seg in enumerate(light["segments"]):
                for z in seg["zones"]:
                    pre = lightmix.prewb(z["gains"])
                    fn = (lambda x, pre=pre: cube_apply(full_m(pre(x)), user)) if user is not None else (lambda x, pre=pre: full_m(pre(x)))
                    p = cube_write(rdir / f"seg{k + 1}_{z['name']}.cube", fn, n, f"luigi colour seg{k + 1} {z['name']}")
                    z["cube"] = f"regions/{p.name}"
                    lut_for[(k, z["name"])] = cube_read(p)
            # the fair comparison: the same intent with one LUT, the region gains averaged by area and duration
            zs = [(z["gains"], z["share"] * max(s_["t1"] - s_["t0"], 0.1)) for s_ in light["segments"] for z in s_["zones"]]
            g_one = np.exp(np.average([np.log(np.asarray(g)) for g, _ in zs], axis=0, weights=[a for _, a in zs]))
            g_one = g_one / (g_one @ lightmix.LUMA)
            light["one_lut_gains"] = g_one.tolist()
            pre1 = lightmix.prewb(g_one)
            files["one_lut"] = cube_write(rdir / "one_lut.cube", (lambda x: cube_apply(full_m(pre1(x)), user)) if user is not None else (lambda x: full_m(pre1(x))),
                                          n, "luigi colour one LUT (for comparison)")
            final = cube_read(files["one_lut"])
            files["graded_single"] = ffgrade(work / "graded_single.mp4", files["one_lut"])
            files["graded"] = work / "graded.mp4"
            self._render_multi(proxy, light, lut_for, final, start, end, fps, work, files)
            files["regions"] = rdir
            files["stacking"] = self._stacking(light, work / "STACKING.md", start)
            after = [np.clip(self._multi_frame(r, k, light, lut_for), 0, 1) for k, r in enumerate(clip["rgb"])]
        else:
            files["graded"] = ffgrade(work / "graded.mp4")
            after = [np.clip(cube_apply(r, final), 0, 1) for r in clip["rgb"]]  # measured through the LUT the video gets
        if light["multi"]:
            after_skin = skin_stats([np.clip(self._multi_frame(r, k, light, lut_for), 0, 1) for k, r in enumerate(clip["rgb"])], clip["skin"], target) \
                if user is None else skin_stats([np.clip(full_m(self._bal_frame(r, k, light)), 0, 1) for k, r in enumerate(clip["rgb"])], clip["skin"], target)
        else:
            after_skin = skin_stats([np.clip(cube_apply(r, lut), 0, 1) for r in clip["rgb"]], clip["skin"], target)

        # ---- 5 pictures
        hero_skin = skin_stats(hero["rgb"], hero["skin"], target) if hero is not None else None
        rows = []
        for k in pick_idx(len(clip["rgb"]), 3):
            row = []
            if hero is not None:
                row.append(hero["rgb"][min(k, len(hero["rgb"]) - 1)] * 255)
            row += [clip["rgb"][k] * 255, after[k] * 255]
            rows.append(row)
        labs = (["hero"] if hero is not None else []) + ["before (normalised)", "after" + (" (multi-LUT)" if light["multi"] else "")]
        files["compare"] = sheet(rows, labs, work / "compare.jpg")
        scopes = [vectorscope(clip["rgb"], clip["skin"], "before"), vectorscope(after, clip["skin"], "after")]
        if hero is not None:
            scopes.append(vectorscope(hero["rgb"], hero["skin"], "hero"))
        vs = Image.new("RGB", (sum(s.width for s in scopes) + 8 * (len(scopes) - 1), scopes[0].height), (20, 20, 20))
        for i, s_ in enumerate(scopes):
            vs.paste(s_, (i * (s_.width + 8), 0))
        files["vectorscope"] = work / "vectorscope.png"
        vs.save(files["vectorscope"])
        files["compare_video"] = self._compare_video(proxy, files["graded"], hero, start, end, fps, work / "compare.mp4")
        if light["multi"]:
            single = [np.clip(cube_apply(r, final), 0, 1) for r in clip["rgb"]]
            rows = []
            for k in pick_idx(len(clip["rgb"]), 3):
                w = self._weight_at(k, light, clip["rgb"][k].shape[1], clip["rgb"][k].shape[0])
                rows.append([clip["rgb"][k] * 255, single[k] * 255, after[k] * 255, lightmix.overlay((clip["rgb"][k] * 255).astype(np.uint8), w)])
            hi = next((s_["zones"][1]["name"] for s_ in light["segments"] if len(s_["zones"]) > 1), "region")
            files["regions_sheet"] = sheet(rows, ["before", "one LUT", "multi-LUT", f"mask: {hi} region"], work / "regions.jpg")

        # ---- numbers
        de = None
        if hero is not None:
            sk_b, sk_h = self._skin_pixels(clip), self._skin_pixels(hero)
            sk_a = self._skin_pixels({"rgb": after, "skin": clip["skin"]})
            hp_ = self._pixels(hero, self._region(hero, region))
            lab_h = rgb_to_lab(hp_).mean(axis=0)
            lab_b = rgb_to_lab(self._pixels(clip, regions)).mean(axis=0)
            aft = {"rgb": after, "faces": clip["faces"], "skin": clip["skin"], "subject": clip["subject"]}
            lab_a = rgb_to_lab(self._pixels(aft, regions)).mean(axis=0)
            de = {"before": round(float(np.linalg.norm(lab_b - lab_h)), 2), "after": round(float(np.linalg.norm(lab_a - lab_h)), 2),
                  "skin_before": skin_de(sk_b, sk_h), "skin_after": skin_de(sk_a, sk_h),
                  "neutral_ab_hero": neutral_ab(hp_), "neutral_ab_before": neutral_ab(self._pixels(clip, regions)),
                  "neutral_ab_after": neutral_ab(self._pixels(aft, regions)),
                  "mean_lab_hero": [round(float(v), 2) for v in lab_h], "mean_lab_before": [round(float(v), 2) for v in lab_b],
                  "mean_lab_after": [round(float(v), 2) for v in lab_a]}
        report = self._light_report(light, clip, after)
        look_doc = None
        if t["method"] == "look" and hero is not None:
            allm = self._region({**clip}, "all")
            hp_all = self._pixels(hero, self._region(hero, "all"))
            look_doc = {"before": look_report(self._pixels(clip, allm), hp_all),
                        "after": look_report(self._pixels({**clip, "rgb": after}, allm), hp_all),
                        "tone": {"x": t["tone_x"], "y": t["tone_y"]}, "bands": t["bands"], "sectors": t["sectors"],
                        "skin_window": t["skin"], "skin_protect": t["skin_protect"]}
        doc = {"transfer": t, "skin_correction": skin, "region": region, "region_share": [round(float(m.mean()), 3) for m in regions],
               "sample_times": clip["times"], "skin": {"before": before, "after_match": g1["after_match"], "after": after_skin, "hero": hero_skin},
               "ingest": {"transform": meta.get("transform"), "reason": meta.get("reason")}, "delta_e": de, "lighting": report, "look": look_doc}
        if light["multi"]:
            doc["match_cube_transfer"] = g1["t"]  # match.cube: the one-LUT grade without the light balance (v1)
            doc["match_cube_skin_correction"] = g1["skin"]
            doc["one_lut_gains"] = light.get("one_lut_gains")
        # ---- product colours (1.2): the same source pixels before and after the grade
        pc = params["product_colours"]
        specs = [] if pc == "off" else (auto_product_colours(clip["rgb"], clip["skin"]) if pc == "auto" else list(pc))
        prod = product_report(clip["rgb"], after, specs, float(params["product_radius"]), float(params["product_tolerance"])) if specs else []
        doc["product_colours"] = prod
        doc["skin_source"] = sorted({s_ for s_ in clip.get("skin_source", []) if s_})
        files["colour"] = work / "colour.json"
        files["colour"].write_text(json.dumps(doc, indent=1), encoding="utf-8")
        tol = float(params["skin_tolerance"])
        m = {"method": t["method"], "region": region, "region_share": round(float(np.mean(doc["region_share"])), 3),
             "ingest_transform": meta.get("transform"), "lut": "lut" in inputs, "delta_e": de,
             "skin_delta_e_before": de["skin_before"] if de else None, "skin_delta_e_after": de["skin_after"] if de else None,
             "skin_hue_before": before["hue"], "skin_error_before": before["error"], "skin_hue_after": after_skin["hue"],
             "skin_error_after": after_skin["error"], "skin_rotation": skin["delta"] if skin else 0.0, "skin_pixels": after_skin["pixels"],
             "hero_skin_hue": hero_skin["hue"] if hero_skin else None, "hero_skin_error": hero_skin["error"] if hero_skin else None,
             "lighting": report["mode"], "light_split": report["split"], "light_spread": report["spread"], "light_white_angle": report["white_angle"],
             "light_subject_angle": report["subject_angle"], "light_segments": len(report["segments"]),
             "light_angle_before": report.get("angle_before"), "light_angle_after": report.get("angle_after")}
        meas = [r_ for r_ in prod if "shift_de00" in r_]
        m.update(product_colours=len(meas), product_shift_max=max((r_["shift_de00"] for r_ in meas), default=None),
                 product_failed=[r_["name"] for r_ in prod if not r_["ok"] and not r_.get("auto")],
                 wb_source=(t.get("neutral", t)).get("wb_source"), skin_source=doc["skin_source"],
                 skin_window=(skin or {}).get("half_width"))
        if look_doc:
            m.update(look_lum_error_before=look_doc["before"]["lum_percentile_error"], look_lum_error_after=look_doc["after"]["lum_percentile_error"],
                     look_tint_difference_before=look_doc["before"]["tint_difference_mean"],
                     look_tint_difference_after=look_doc["after"]["tint_difference_mean"])
        ok = True
        for r_ in prod:
            if "shift_de00" not in r_:
                continue
            if not r_["ok"] and not r_["auto"]:
                ok = False
                notes.append(f"product colour {r_['name']} moved {r_['shift_de00']} dE00 (hue {r_['hue_shift_deg']:+.1f} deg), over {params['product_tolerance']:g}"
                             + (f", away from its reference ({r_['ref_de00_before']} to {r_['ref_de00_after']})" if "ref" in r_ else ""))
            elif not r_["ok"]:
                notes.append(f"information: the auto-found colour {r_.get('hex', '')} ({r_['name']}) moved {r_['shift_de00']} dE00; declare product_colours to check it")
        if t["method"] == "look" and not t.get("skin"):
            notes.append("no face or skin matte: skin protection off, every colour takes the look" if not params["skin_fallback"] else "no face skin: default skin range protected")
        if after_skin["error"] is not None and abs(after_skin["error"]) > tol:
            ok = False
            notes.append(f"skin hue {after_skin['hue']} is {after_skin['error']:+.1f} degrees off the skin line (tolerance {tol:g})")
        if user is not None:
            notes.append("skin numbers are measured through the match (before the creative LUT, which may move skin on purpose)")
        if t.get("tone_anchor") == "scene median":
            notes.append("no face skin on both clips: exposure and saturation matched on the scene (less reliable)")
        notes += report["notes"]
        return Output(files=files, metrics=m, qc={"ok": ok, "notes": notes})

    # ---- mixed light (see lightmix.py)
    def _lighting(self, clip: dict, params: dict, inputs: dict, backend, work: Path, start: float, end: float | None, fps: float) -> dict:
        """Measure the light per region and per time segment and decide one LUT or several. The result holds what the
        balance, the render and the report need."""
        mode = params["lighting"]
        light = {"multi": False, "mode": "single", "split": "none", "spread": None, "white_angle": None, "subject_angle": None, "segments": [], "notes": [],
                 "feather": float(params["feather"]), "transition": float(params["transition"]), "start": start}
        if mode == "single":
            light["notes"].append("lighting single: one LUT, mixed light not measured")
            return light
        frames, times = frame_list(clip["ingest"])
        sel = [i for i, t in enumerate(times) if t >= start - 1e-6 and (end is None or t <= end + 1e-6)] or [0]
        sel = sel[:: max(1, len(sel) // 80)]
        ts = [times[i] for i in sel]
        smalls = [lightmix.small(load_rgb(frames[i])) for i in sel]
        sh, sw = smalls[0].shape[:2]
        fl = [lightmix.light_field(s, float(params["field_sigma"])) for s in smalls]
        fields = [f[0] for f in fl]
        sups = [f[1] for f in fl]
        if len(fields) >= 3:  # a 1-2-1 filter in time: the field moves no faster than the light does
            fields = [(fields[max(k - 1, 0)] + 2 * fields[k] + fields[min(k + 1, len(fields) - 1)]) / 4 for k in range(len(fields))]
        lins = [lightmix.to_linear(s) for s in smalls]
        oks = [lightmix.usable(s) for s in smalls]

        split = params["split"]
        if split == "auto":
            split = "subject" if "mask" in inputs else "zones"
        mask = None
        if split == "subject":
            if "mask" in inputs:
                mask = {"path": Path(inputs["mask"]), "offset": 0.0, "fps": fps}
            elif backend.device:
                pw, ph = (json.loads(Path(clip["ingest"].files["ingest"]).read_text(encoding="utf-8")).get("proxy_size") or [1080, 1920])
                # the light-split weight is feathered and smoothed in time anyway: the matte runs at matte_fps and
                # matte_scale of the proxy (Cleo, 60 fps: 360 frames at 1080x1920 took 801 s on the Mac and 4,058 s
                # and 15.4 GB on the laptop's 6 GB card), and is read back interpolated between its frames
                mfps = int(min(max(1, round(fps)), int(params["matte_fps"])))
                pw = max(16, int(round(pw * float(params["matte_scale"]) / 2)) * 2)
                ph = max(16, int(round(ph * float(params["matte_scale"]) / 2)) * 2)
                mr = sub("matte", inputs["src"], work, {"start": start, "end": end, "fps": mfps, "width": int(pw), "height": int(ph),
                                                       "cutout": False, "foreground": False, "qc": False}, backend)
                mask = {"path": Path(mr.files["mask"]), "offset": start, "fps": float(mfps)}
            else:
                light["notes"].append("split subject needs a mask (or an ML backend for the matte): light zones used instead")
                split = "zones"
        light.update(split=split, mask=mask, times=ts, fields=fields, size=(sw, sh))
        subj = self._mask_small(mask, ts, sw, sh, light["feather"]) if mask else None

        # time: cuts (TransNetV2 shots on an ML backend, else the static share collapsing), then within each shot the
        # colour drift of the pixels that stayed still; pieces across a cut stay apart only when their white surfaces differ
        tt, tmin, sig = float(params["time_threshold"]), float(params["min_segment"]), float(params["field_sigma"])
        dr, shares = lightmix.drift(smalls)
        cut_idx = {k + 1 for k, sh_ in enumerate(shares) if sh_ < 0.12}
        if backend.device:
            try:
                sr = sub("shots", inputs["src"], work, {"ingest": params["ingest"]}, backend)
                for c in json.loads(Path(sr.files["shots"]).read_text(encoding="utf-8")).get("cuts", []):
                    k = next((i for i, t in enumerate(ts) if t >= float(c["time"]) - 1e-6), None)
                    if k:
                        cut_idx.add(k)
            except Exception as e:  # noqa: BLE001  # shots is a refinement: the static-share cuts stand without it
                light["notes"].append(f"shots not run ({type(e).__name__}): cuts from the static share only")
        bounds = sorted({0, len(ts), *cut_idx})
        pieces = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            st = ts[a:b]
            ws = [lightmix.chroma_to_white(c - dr[a]) for c in dr[a:b]]
            for t0, t1 in (lightmix.segments(ws, st, tt, tmin) if b - a > 3 else [(st[0], st[-1])]):
                pieces.append([t0, t1])

        def stack(t0: float, t1: float):
            idx = [k for k, t in enumerate(ts) if t0 - 1e-6 <= t <= t1 + 1e-6] or [min(range(len(ts)), key=lambda k: abs(ts[k] - t0))]
            return idx, np.concatenate([lins[k] for k in idx]), np.concatenate([oks[k] for k in idx])

        def piece_white(p):
            _, lin_, ok_ = stack(*p)
            w_, _ = lightmix.white_surfaces(lin_, ok_)
            return w_ if w_ is not None else lightmix.robust_white(lin_[ok_])

        merged = [pieces[0]]
        for p in pieces[1:]:
            q = merged[-1]
            if p[1] - p[0] < tmin or q[1] - q[0] < tmin or lightmix.angle(piece_white(q), piece_white(p)) < tt:
                q[1] = p[1]
            else:
                merged.append(p)
        cuts = [(ts[0] if i == 0 else (merged[i - 1][1] + p[0]) / 2, ts[-1] if i == len(merged) - 1 else (p[1] + merged[i + 1][0]) / 2)
                for i, p in enumerate(merged)]

        mix_all = [lightmix.frame_mix(s, sig) for s in smalls]  # the field cue, for either split
        segs = []
        for t0, t1 in cuts:
            idx, lin, ok = stack(t0, t1)
            seg = {"t0": t0, "t1": t1, "frames": idx, "zone": None, "spread": None, "white_angle": None, "subject_angle": None}
            if split == "zones":
                z = lightmix.zone_axis([fields[k] for k in idx], [sups[k] for k in idx])
                seg["zone"] = z
                wts = [lightmix.zone_weight(fields[k], z) for k in idx]
                fm = [mix_all[k] for k in idx]
                wa_ = [f["white_angle"] for f in fm if f["white_angle"] is not None]
                seg["spread"] = round(float(np.median([f["spread"] for f in fm])), 2)
                seg["white_angle"] = round(float(np.median(wa_)), 2) if len(wa_) >= max(1, len(fm) // 2) else None
                seg["mixed"] = seg["spread"] >= float(params["mixed_threshold"]) and seg["white_angle"] is not None \
                    and seg["white_angle"] >= float(params["white_threshold"])
                names = ("warm", "cool") if z["axis"][0] < 0 else ("light_a", "light_b")
            else:
                wts = [subj[k] for k in idx]
                names = ("background", "subject")
            w = np.concatenate(wts)
            wa, _ = lightmix.white_surfaces(lin, ok, w < 0.3)
            wb, _ = lightmix.white_surfaces(lin, ok, w > 0.7)
            wa = wa if wa is not None else lightmix.robust_white(lin[ok], 1 - w[ok])
            wb = wb if wb is not None else lightmix.robust_white(lin[ok], w[ok])
            if split == "subject":  # both cues here too: a beige towel against a grey wall differs without a second light
                seg["spread"] = round(float(np.median([mix_all[k]["spread"] for k in idx])), 2)
                seg["subject_angle"] = round(lightmix.angle(wa, wb), 2) if wa is not None and wb is not None else None
                seg["mixed"] = seg["subject_angle"] is not None and seg["subject_angle"] >= float(params["subject_threshold"]) \
                    and seg["spread"] >= float(params["mixed_threshold"])
            if mode == "multi" and wa is not None and wb is not None:
                seg["mixed"] = True
            if seg["mixed"] and wa is not None and wb is not None:
                seg["zones"] = [{"name": names[0], "white": wa, "share": round(float(1 - w[ok].mean()), 3)},
                                {"name": names[1], "white": wb, "share": round(float(w[ok].mean()), 3)}]
            else:
                seg["mixed"] = False
                seg["zones"] = [{"name": "all", "white": piece_white((t0, t1)), "share": 1.0}]
            segs.append(seg)
        light["segments"] = segs
        if split == "zones":
            wa_ = [f["white_angle"] for f in mix_all if f["white_angle"] is not None]
            light["spread"] = round(float(np.median([f["spread"] for f in mix_all])), 2)
            light["white_angle"] = round(float(np.median(wa_)), 2) if wa_ else None
        else:
            angs = [s["subject_angle"] for s in segs if s["subject_angle"] is not None]
            light["subject_angle"] = max(angs) if angs else None
            light["spread"] = round(float(np.median([f["spread"] for f in mix_all])), 2)
        light["multi"] = any(s["mixed"] for s in segs) or len(segs) > 1
        light["mode"] = "multi" if light["multi"] else "single"
        if not light["multi"]:
            what = (f"light-field spread {light['spread']} deg (threshold {float(params['mixed_threshold']):g}) and white surfaces "
                    f"{light['white_angle']} deg apart (threshold {float(params['white_threshold']):g})" if split == "zones"
                    else f"subject against background {light['subject_angle']} deg (threshold {float(params['subject_threshold']):g}), "
                    f"light-field spread {light['spread']} deg (threshold {float(params['mixed_threshold']):g})")
            light["notes"].append(f"lighting uniform: one LUT ({what}; one time segment)")
            return light

        # sample frames (the grade's analysis frames): their segment and the second zone's weight
        light["sample_seg"] = [min(range(len(segs)), key=lambda s: 0 if segs[s]["t0"] - 1e-6 <= t <= segs[s]["t1"] + 1e-6
                                   else min(abs(t - segs[s]["t0"]), abs(t - segs[s]["t1"]))) for t in clip["times"]]
        ssub = self._mask_small(mask, clip["times"], sw, sh, light["feather"]) if mask else None
        light["sample_w"] = []
        for k, rgb in enumerate(clip["rgb"]):
            seg = segs[light["sample_seg"][k]]
            if len(seg["zones"]) < 2:
                light["sample_w"].append(None)
            elif split == "zones":
                light["sample_w"].append(lightmix.zone_weight(lightmix.light_field(rgb, float(params["field_sigma"]))[0], seg["zone"]))
            else:
                light["sample_w"].append(ssub[k])

        # the target light: the key light (the zone that holds the face) when there is a face, else the shot's mean light
        votes: dict[tuple[int, int], float] = {}
        for k, m in enumerate(clip["skin"]):
            if m is None or not m.any():
                continue
            s = light["sample_seg"][k]
            if light["sample_w"][k] is None:
                votes[(s, 0)] = votes.get((s, 0), 0) + float(m.sum())
            else:
                wk = lightmix.upsample(light["sample_w"][k], m.shape[1], m.shape[0])[m]
                votes[(s, 0)] = votes.get((s, 0), 0) + float((1 - wk).sum())
                votes[(s, 1)] = votes.get((s, 1), 0) + float(wk.sum())
        # per segment: the key light is the zone holding the face skin in that segment; with no face the segment's lights
        # meet half way; a one-light segment with no face is left as it is (only the mix is fixed)
        bal, lim = float(params["balance"]), float(params["limit"])
        light["key"] = []
        for i, s in enumerate(segs):
            sv = {z: v for (si, z), v in votes.items() if si == i and z < len(s["zones"])}
            if sv:
                kz = max(sv, key=sv.get)
                tgt = s["zones"][kz]["white"]
                light["key"].append({"segment": i + 1, "zone": s["zones"][kz]["name"], "why": "the zone that holds the face skin"})
            else:
                lw = np.array([np.log(np.maximum(z["white"], 1e-9)) for z in s["zones"]])
                tgt = np.exp(np.average(lw, axis=0, weights=[max(z["share"], 1e-3) for z in s["zones"]]))
                light["key"].append({"segment": i + 1, "zone": None, "why": "no face: the lights meet half way" if len(s["zones"]) > 1 else "one light, no face: left alone"})
            s["target"] = tgt
            for z in s["zones"]:
                z["gains"] = lightmix.gains_towards(z["white"], tgt, bal, lim).tolist()
        target = segs[0]["target"]
        light["target"] = target
        return light

    @staticmethod
    def _mask_small(mask: dict, times: list[float], w: int, h: int, feather: float) -> list[np.ndarray]:
        """The subject mask at each time (in increasing order), as a feathered weight at the light-field size."""
        rd = MaskReader(mask, w, h)
        try:
            return [lightmix.feather(rd.at(t), feather, h) for t in times]
        finally:
            rd.close()

    def _bal_frame(self, rgb: np.ndarray, k: int, light: dict) -> np.ndarray:
        zones = light["segments"][light["sample_seg"][k]]["zones"]
        if len(zones) < 2:
            return lightmix.prewb(zones[0]["gains"])(rgb)
        w = lightmix.upsample(light["sample_w"][k], rgb.shape[1], rgb.shape[0])[..., None]
        return lightmix.prewb(zones[0]["gains"])(rgb) * (1 - w) + lightmix.prewb(zones[1]["gains"])(rgb) * w

    def _balance(self, clip: dict, light: dict, params: dict) -> None:
        light["balanced"] = [self._bal_frame(r, k, light) for k, r in enumerate(clip["rgb"])]

    @staticmethod
    def _weight_at(k: int, light: dict, w: int, h: int) -> np.ndarray:
        sw = light["sample_w"][k]
        return np.zeros((h, w), np.float32) if sw is None else lightmix.upsample(sw, w, h)

    def _multi_frame(self, rgb: np.ndarray, k: int, light: dict, lut_for: dict) -> np.ndarray:
        s = light["sample_seg"][k]
        zones = light["segments"][s]["zones"]
        if len(zones) < 2:
            return cube_apply(rgb, lut_for[(s, zones[0]["name"])])
        w = self._weight_at(k, light, rgb.shape[1], rgb.shape[0])[..., None]
        return cube_apply(rgb, lut_for[(s, zones[0]["name"])]) * (1 - w) + cube_apply(rgb, lut_for[(s, zones[1]["name"])]) * w

    def _render_multi(self, proxy: Path, light: dict, lut_for: dict, single: dict, start: float, end: float | None, fps: float,
                      work: Path, files: dict) -> None:
        """graded.mp4 (each frame through every active region LUT, blended by the feathered weights, segments
        crossfaded), the second region's matte video for the editor, and compare_regions.mp4 (before, one LUT,
        multi-LUT, mask)."""
        from ...media.ffmpeg import probe as fprobe

        info = fprobe(proxy)
        pw, ph = int(info.get("width") or 1080), int(info.get("height") or 1920)
        dur = float(info.get("duration") or 0)
        n = max(1, int(round(((end if end is not None else dur) - start) * fps)))
        i0 = int(round(start * fps))
        segs = light["segments"]
        tables = {key: lightmix.dense_table(lut, cube_apply) for key, lut in lut_for.items()}
        t_single = lightmix.dense_table(single, cube_apply)
        sw, sh = light["size"]
        ts = np.asarray(light["times"])
        mask_lay = MaskReader(light["mask"], sw, sh) if light["split"] == "subject" else None
        ema = None
        hi_name = next((s["zones"][1]["name"] for s in segs if len(s["zones"]) > 1), "region")
        hw, hh = pw // 2 // 2 * 2, ph // 2 // 2 * 2
        T = max(light["transition"], 1e-3)
        tmp = work / "graded_noaudio.mp4"
        lay = Layer(proxy, pw, ph, fps)
        matte_path = work / "regions" / f"matte_{hi_name}.mp4"
        try:
            with Writer(tmp, pw, ph, fps, crf=14) as out, Writer(matte_path, pw, ph, fps, kind="gray") as mw, \
                    Writer(work / "compare_regions.mp4", hw * 4, hh, fps) as cw:
                for j in range(n):
                    x = np.ascontiguousarray(lay.frame(i0 + j)[..., :3])
                    t = start + j / fps
                    sub_w = None
                    if mask_lay is not None:
                        m = lightmix.feather(mask_lay.at(t), light["feather"], sh)
                        ema = m if ema is None else 0.6 * m + 0.4 * ema
                        sub_w = ema
                    acc = np.zeros(x.shape, np.float32)
                    wsum = np.zeros(x.shape[:2], np.float32)
                    for s, seg in enumerate(segs):
                        a = 1.0
                        if s > 0:
                            a *= float(ops.smoothstep(seg["t0"] - T / 2, seg["t0"] + T / 2, t))
                        if s < len(segs) - 1:
                            a *= 1 - float(ops.smoothstep(seg["t1"] - T / 2, seg["t1"] + T / 2, t))
                        if a <= 1e-4:
                            continue
                        zones = seg["zones"]
                        lo = lightmix.lookup(tables[(s, zones[0]["name"])], x).astype(np.float32)
                        if len(zones) < 2:
                            acc += a * lo
                            continue
                        if sub_w is not None:
                            w_small = sub_w
                        else:
                            k = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)) if len(ts) > 1 else 0
                            if len(ts) > 1:
                                u = float(np.clip((t - ts[k - 1]) / max(ts[k] - ts[k - 1], 1e-6), 0, 1))
                                f = light["fields"][k - 1] * (1 - u) + light["fields"][k] * u
                            else:
                                f = light["fields"][0]
                            w_small = lightmix.zone_weight(f, seg["zone"])
                        w = lightmix.upsample(w_small, pw, ph)
                        hi = lightmix.lookup(tables[(s, zones[1]["name"])], x).astype(np.float32)
                        acc += a * (lo + (hi - lo) * w[..., None])
                        wsum += a * w
                    y = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
                    out.write(y)
                    mw.write(np.clip(wsum * 255 + 0.5, 0, 255).astype(np.uint8))
                    one = lightmix.lookup(t_single, x)
                    small_w = np.asarray(Image.fromarray(np.clip(wsum, 0, 1)).resize((hw, hh), Image.BILINEAR))
                    tiles = [np.asarray(Image.fromarray(v).resize((hw, hh), Image.BILINEAR)) for v in (x, one, y)]
                    tiles.append(lightmix.overlay(tiles[0], small_w))
                    labs = ["before", "one LUT", "multi-LUT", f"mask: {hi_name}"]
                    cw.write(np.concatenate([label(v, s_, hw / 540) for v, s_ in zip(tiles, labs, strict=True)], axis=1))
        finally:
            lay.close()
            if mask_lay is not None:
                mask_lay.close()
        trim = ["-ss", f"{start:.3f}"] + (["-t", f"{end - start:.3f}"] if end is not None else [])
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(tmp), *trim, "-i", media_arg(proxy), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
                    "-c:a", "copy", "-shortest", "-movflags", "+faststart", media_arg(files["graded"])])
        tmp.unlink(missing_ok=True)
        files["matte"] = matte_path
        files["compare_regions"] = work / "compare_regions.mp4"

    @staticmethod
    def _stacking(light: dict, out: Path, start: float) -> Path:
        """How to rebuild the multi-LUT grade in an editor, with this run's files and times."""
        segs = light["segments"]
        hi = next((s["zones"][1]["name"] for s in segs if len(s["zones"]) > 1), None)
        lines = ["# Multi-LUT grade: how to stack it", "",
                 f"The light in this shot is mixed ({light['split']} split), so it is graded with one LUT per light region"
                 + (" and per time segment" if len(segs) > 1 else "") + ". graded.mp4 is the result; these files rebuild it in an editor.", ""]
        for k, s in enumerate(segs):
            t0, t1 = max(0.0, s["t0"] - start), s["t1"] - start
            z = s["zones"]
            lines.append(f"Segment {k + 1}: {t0:.2f} s to {t1:.2f} s of the clip" if len(segs) > 1 else "The whole clip:")
            if len(z) == 1:
                lines.append(f"- one LUT: `{z[0]['cube']}`")
            else:
                lines.append(f"- base (everything): `{z[0]['cube']}` ({z[0]['name']} light)")
                lines.append(f"- over it, inside the matte: `{z[1]['cube']}` ({z[1]['name']} light)")
            lines.append("")
        if hi:
            lines += [f"Matte: `regions/matte_{hi}.mp4`, white where the {hi} LUT applies, soft at the edges, the clip's length and frame rate.", ""]
        lines += ["Premiere Pro",
                  "1. V1: the clip. Lumetri Color > Basic Correction > Input LUT: the base .cube.",
                  "2. V2: the same clip again (Alt-drag up), same in point. Input LUT: the second .cube.",
                  "3. V3: the matte .mp4, aligned to the clip's first frame. Turn its eye off.",
                  "4. On V2: Effects > Track Matte Key, Matte: Video 3, Composite Using: Matte Luma.",
                  "5. With segments: razor the three tracks at each segment's start and swap the LUTs per piece; a 10-frame cross-dissolve on V1 and V2 at the cut hides the change.",
                  "", "DaVinci Resolve",
                  "1. Add the matte .mp4 to the Media Pool, right-click the clip > Add as Matte (or drag it into the Color page's Media Pool as an external matte).",
                  "2. Node 1: the base .cube (right-click the node > LUTs, or the LUT browser).",
                  "3. Add a Layer Mixer: Node 2 on top with the second .cube, its key input fed by the external matte.",
                  "4. With segments: split the clip with the blade at each segment's start and grade each piece with its pair.",
                  "", "Both LUTs are Rec.709 in and out (the same convention as match.cube). match.cube is still the one-LUT grade."]
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    def _light_report(self, light: dict, clip: dict, after: list[np.ndarray]) -> dict:
        r = {"mode": light["mode"], "split": light["split"], "spread": light["spread"], "white_angle": light["white_angle"], "subject_angle": light["subject_angle"],
             "segments": [], "notes": list(light["notes"])}
        if not light.get("segments"):
            return r
        start = light["start"]
        for s in light["segments"]:
            r["segments"].append({"t0": round(s["t0"] - start, 3), "t1": round(s["t1"] - start, 3), "mixed": s["mixed"], "spread": s["spread"], "white_angle": s["white_angle"],
                                  "subject_angle": s["subject_angle"],
                                  "zones": [{"name": z["name"], "share": z["share"], "white": [round(float(v), 4) for v in z["white"]],
                                             **({"gains": [round(float(v), 4) for v in z["gains"]], "cube": z.get("cube")} if "gains" in z else {})}
                                            for z in s["zones"]]})
        if not light["multi"]:
            return r
        r["key"] = light["key"]
        r["target_white"] = [round(float(v), 4) for v in light["target"]]
        # the angle between the two lights, before and after, on the grade's analysis frames
        bef, aft = [], []
        for k, (rgb, a) in enumerate(zip(clip["rgb"], after, strict=True)):
            sw = light["sample_w"][k]
            if sw is None:
                continue
            w = lightmix.upsample(sw, rgb.shape[1], rgb.shape[0])
            ok = lightmix.usable(rgb)
            for src, acc in ((rgb, bef), (a, aft)):
                lin = lightmix.to_linear(src)[ok]
                acc.append((lin, w[ok]))
        if bef:
            def ang(pairs):
                lin = np.concatenate([p[0] for p in pairs])
                w = np.concatenate([p[1] for p in pairs])
                a, b = lightmix.robust_white(lin, 1 - w), lightmix.robust_white(lin, w)
                return round(lightmix.angle(a, b), 2) if a is not None and b is not None else None
            r["angle_before"], r["angle_after"] = ang(bef), ang(aft)
            r["notes"].append(f"mixed light: {len(r['segments'])} segment(s), {light['split']} split; the two lights were {r['angle_before']} deg "
                              f"apart, {r['angle_after']} deg after the per-region balance")
        elif len(r["segments"]) > 1:
            r["notes"].append(f"light changes over time: {len(r['segments'])} segments, one LUT each, crossfaded")
        return r

    @staticmethod
    def _compare_video(proxy: Path, graded: Path, hero: dict | None, start: float, end: float | None, fps: float, out: Path) -> Path:
        """Before and after side by side at half size (with the hero still on the left when there is one), labelled."""
        from ...media.ffmpeg import probe as fprobe

        info = fprobe(graded)
        vw, vh = int(info.get("width") or 1080), int(info.get("height") or 1920)
        hw, hh = vw // 2 // 2 * 2, vh // 2 // 2 * 2
        tiles = []
        if hero is not None:
            tiles.append(label(np.asarray(Image.fromarray((hero["rgb"][len(hero["rgb"]) // 2] * 255).astype(np.uint8)).resize((hw, hh), Image.LANCZOS)),
                               "hero", hw / 540))
        a = Layer(graded, hw, hh, fps)
        b_path = out.with_name("before.mp4")
        trim = ["-ss", f"{start:.3f}"] + (["-t", f"{end - start:.3f}"] if end is not None else [])
        ffmpeg.run(["-y", "-loglevel", "error", *trim, "-i", media_arg(proxy), "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", media_arg(b_path)])
        b = Layer(b_path, hw, hh, fps)
        n = int(round(float(fprobe(graded).get("duration") or 0) * fps)) or 1
        try:
            with Writer(out, hw * (len(tiles) + 2), hh, fps) as wr:
                for i in range(n):
                    row = tiles + [label(b.frame(i)[..., :3], "before", hw / 540), label(a.frame(i)[..., :3], "after", hw / 540)]
                    wr.write(np.concatenate(row, axis=1))
        finally:
            a.close()
            b.close()
            b_path.unlink(missing_ok=True)
        return out
