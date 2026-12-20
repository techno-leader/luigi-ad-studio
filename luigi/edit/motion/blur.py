"""Motion blur: a shutter for Luigi's own footage operations, a flow-directed smear for footage, and a check that
fast movers in a rendered layer (HyperFrames or anything else) actually carry blur.

    frame = accumulate(lambda t: draw(t), t, fps, shutter=180, samples=12)   # exact: renders sub-frames and averages
    frame = flow_blur(img, flow, shutter=180)                                 # footage: smear along a flow field (px/frame)
    rep = check_layer(rgba_frames, fps, shutter=180)                          # a layer's movers vs their edge smear

Shutter in degrees of a frame (180 is film; research: over 180 smears text), centred on the frame time, so a blurred
frame is still where the unblurred one would be. Our own code (numpy).
"""
from __future__ import annotations

import numpy as np


def offsets(fps: float, shutter: float = 180.0, samples: int = 12) -> list[float]:
    """Sub-frame time offsets (seconds) spread over the open shutter, centred on the frame."""
    if shutter <= 0 or samples <= 1:
        return [0.0]
    span = shutter / 360.0 / fps
    return [span * ((i + 0.5) / samples - 0.5) for i in range(samples)]


def accumulate(render_at, t: float, fps: float, shutter: float = 180.0, samples: int = 12) -> np.ndarray:
    """Average render_at(t + o) over the shutter (float32). render_at returns an (h, w, c) array; with an alpha
    channel the colour is averaged premultiplied, so edges do not darken."""
    acc = None
    for o in offsets(fps, shutter, samples):
        f = np.asarray(render_at(t + o), dtype=np.float32)
        if f.shape[-1] == 4:
            a = f[..., 3:4] / 255.0
            f = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=2)
        acc = f if acc is None else acc + f
    n = len(offsets(fps, shutter, samples))
    acc /= n
    if acc.shape[-1] == 4:
        a = acc[..., 3:4] / 255.0
        acc[..., :3] = np.where(a > 1e-4, acc[..., :3] / np.maximum(a, 1e-4), 0)
    return acc


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def flow_blur(img: np.ndarray, flow: np.ndarray, shutter: float = 180.0, samples: int = 9, min_px: float = 0.75) -> np.ndarray:
    """Smear each pixel along its motion (flow: (h, w, 2) px per frame, as the `flow` capability writes): the
    average of samples taken over shutter/360 of the motion, centred. Pixels moving under min_px stay sharp."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f = flow.astype(np.float32) * (shutter / 360.0)
    still = np.hypot(f[..., 0], f[..., 1]) < min_px
    acc = np.zeros_like(img)
    for i in range(samples):
        k = (i + 0.5) / samples - 0.5
        acc += bilinear(img, xx + f[..., 0] * k, yy + f[..., 1] * k)
    out = acc / samples
    out[still] = img[still]
    return out


def transform_flow(h: int, w: int, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The flow field of a known 2x3 affine move (output px -> output px) between two frames: exact flow for the
    footage operations that move a whole plate (squircle card, virtual camera)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pts = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    inv = np.linalg.inv(np.vstack([before, [0, 0, 1]]))[:2]
    src = pts @ inv.T  # where each output pixel came from in the plate
    nxt = np.concatenate([src, np.ones_like(xx)[..., None]], axis=-1) @ np.asarray(after, np.float32).T
    return (nxt - pts[..., :2]).astype(np.float32)


def check_layer(frames: np.ndarray, fps: float, shutter: float = 180.0, fast_px: float = 10.0, mass_change: float = 0.1) -> dict:
    """For each frame pair: the alpha centroid's speed (px per frame at 1080 wide) and the edge smear (px). A frame
    whose mover is fast (over fast_px) but whose edge smear is under a quarter of what the shutter should give is a
    fast mover without blur. Frames where the layer's total alpha changes by more than mass_change (something fading
    or appearing, which moves the centroid without motion) are not judged. frames: (n, h, w, 4) uint8."""
    n, h, w = frames.shape[:3]
    norm = 1080.0 / w
    rows = []
    prev = None
    for i in range(n):
        a = frames[i, ..., 3].astype(np.float32) / 255.0
        mass = float(a.sum())
        if mass < 1:
            rows.append({"frame": i, "speed": 0.0, "smear": 0.0})
            prev = None
            continue
        yy, xx = np.mgrid[0:h, 0:w]
        c = (float((a * xx).sum() / mass), float((a * yy).sum() / mass))
        hard = a > 0.5
        edge = float((hard[:, 1:] != hard[:, :-1]).sum() + (hard[1:] != hard[:-1]).sum())
        semi = float(((a > 0.04) & (a < 0.96)).sum())
        smear = semi / max(edge, 1.0) * norm
        steady = prev is not None and abs(mass - prev[2]) <= mass_change * max(mass, prev[2])
        speed = float(np.hypot(c[0] - prev[0], c[1] - prev[1]) * norm) if steady else 0.0
        rows.append({"frame": i, "speed": round(speed, 2), "smear": round(smear, 2)})
        prev = (c[0], c[1], mass)
    want = shutter / 360.0
    bad = [r["frame"] for r in rows if r["speed"] > fast_px and r["smear"] < 0.25 * r["speed"] * want]
    fast = [r for r in rows if r["speed"] > fast_px]
    return {"frames": rows, "fast_frames": len(fast), "unblurred_fast_frames": bad,
            "max_speed": max([r["speed"] for r in rows] + [0.0]),
            "mean_smear_when_fast": round(float(np.mean([r["smear"] for r in fast])), 2) if fast else 0.0}
