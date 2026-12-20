"""Match-cut finder: what each shot looks like and how it moves at its head and tail, and which tail-to-head pairs
would make a graphic, action or scale match. Our own code (numpy): spectral-residual saliency (Hou and Zhang 2007,
the published method), the subject blob's centroid, size and roundness, phase-correlation camera motion, the blob's
own velocity and its size change.

    d = describe(frames, fps)                   # frames: (n, h, w, 3) uint8, small (about 180 px wide is plenty)
    cands = pairs({"v1": tail_desc, ...}, {"v2": head_desc, ...})
    whips = whip_peaks(frames, fps)             # frames whose camera motion peaks (real whips to cut on)

A candidate: {a, b, style (graphic|action|scale), score 0..1, a_point, a_size, b_point, b_size, why}; the transition's
match kind takes a_point/a_size/b_point/b_size and puts b's subject on a's at the cut.
"""
from __future__ import annotations

import math

import numpy as np

from .. import imgops as IO


def saliency(rgb: np.ndarray) -> np.ndarray:
    """Spectral-residual saliency of a small frame, 0..1, smoothed: what stands out from the frame's own average
    spectrum."""
    g = IO.luma(rgb.astype(np.float32)) / 255.0
    h, w = g.shape
    f = np.fft.fft2(g)
    amp = np.log(np.abs(f) + 1e-6)
    ph = np.angle(f)
    resid = amp - IO.box(amp, 1)
    s = np.abs(np.fft.ifft2(np.exp(resid + 1j * ph))) ** 2
    s = IO.gauss(s.astype(np.float32), max(1.0, w / 40))
    s -= s.min()
    return s / max(float(s.max()), 1e-9)


def blob(sal: np.ndarray, top: float = 0.12) -> dict | None:
    """The salient blob (the top share of saliency): centroid and size as shares of the frame (size = the blob's
    radius over the frame height), roundness (area over the area of its bounding ellipse) and aspect."""
    h, w = sal.shape
    th = np.quantile(sal, 1 - top)
    m = sal >= th
    if m.sum() < 8:
        return None
    ys, xs = np.nonzero(m)
    wts = sal[m]
    cx, cy = float((xs * wts).sum() / wts.sum()) / w, float((ys * wts).sum() / wts.sum()) / h
    x0, x1 = np.quantile(xs, 0.05), np.quantile(xs, 0.95) + 1
    y0, y1 = np.quantile(ys, 0.05), np.quantile(ys, 0.95) + 1
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    area = float(((xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)).sum())
    return {"point": [round(cx, 4), round(cy, 4)], "size": round(float(math.sqrt(bw * bh) / 2 / h), 4),
            "roundness": round(min(area / (math.pi * bw * bh / 4), 1.0), 3), "aspect": round(float(bw / bh), 3)}


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Global translation from frame a to frame b (px, phase correlation on luma, with a Hann window)."""
    ga, gb = IO.luma(a.astype(np.float32)), IO.luma(b.astype(np.float32))
    h, w = ga.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa, fb = np.fft.fft2((ga - ga.mean()) * win), np.fft.fft2((gb - gb.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.abs(np.fft.ifft2(r))
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    if y > h // 2:
        y -= h
    if x > w // 2:
        x -= w
    return float(x), float(y)


def describe(frames: np.ndarray, fps: float) -> dict:
    """A window of a shot: the subject blob at its middle, the blob's velocity and size change (shares of the frame
    per second), the camera's motion (shares per second) and how still the shot is."""
    n, h, w = frames.shape[:3]
    blobs = [blob(saliency(f)) for f in frames]
    ok = [(i, b) for i, b in enumerate(blobs) if b]
    mid = ok[len(ok) // 2][1] if ok else None
    vel, grow = [0.0, 0.0], 0.0
    if len(ok) >= 2:
        (i0, b0), (i1, b1) = ok[0], ok[-1]
        dt = max((i1 - i0) / fps, 1e-6)
        vel = [(b1["point"][0] - b0["point"][0]) / dt, (b1["point"][1] - b0["point"][1]) / dt]
        grow = (b1["size"] - b0["size"]) / dt / max(b0["size"], 1e-3)
    cam = [0.0, 0.0]
    if n >= 2:
        sx = [shift(frames[i], frames[i + 1]) for i in range(n - 1)]
        cam = [float(np.median([s[0] for s in sx])) * fps / w, float(np.median([s[1] for s in sx])) * fps / h]
    diff = float(np.mean([np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean() for i in range(n - 1)])) if n >= 2 else 0.0
    return {"blob": mid, "velocity": [round(v, 4) for v in vel], "grow": round(grow, 4), "camera": [round(c, 4) for c in cam],
            "activity": round(diff / 255.0, 4)}


def _motion(d: dict) -> tuple[float, float]:
    v = d["velocity"]
    c = d["camera"]
    return v[0] - c[0], v[1] - c[1]  # on-screen motion of the subject (blob velocity relative to the frame) plus pan


def score(tail: dict, head: dict) -> list[dict]:
    """Scores for cutting from a shot's tail to another's head, one per style that applies."""
    out = []
    ta, hb = tail.get("blob"), head.get("blob")
    if ta and hb:
        dist = math.hypot(ta["point"][0] - hb["point"][0], ta["point"][1] - hb["point"][1])
        size = min(ta["size"], hb["size"]) / max(ta["size"], hb["size"], 1e-6)
        shape = 1.0 - min(abs(ta["roundness"] - hb["roundness"]) + 0.5 * abs(math.log(max(ta["aspect"], 1e-3) / max(hb["aspect"], 1e-3))), 1.0)
        g = max(0.0, 1.0 - dist / 0.35) * (0.4 + 0.3 * size + 0.3 * shape)
        out.append({"style": "graphic", "score": round(g, 3), "why": f"subjects {dist:.2f} apart, size ratio {size:.2f}, shape {shape:.2f}"})
    ma, mb = (tail["velocity"][0] + tail["camera"][0], tail["velocity"][1] + tail["camera"][1]), (head["velocity"][0] + head["camera"][0], head["velocity"][1] + head["camera"][1])
    na, nb = math.hypot(*ma), math.hypot(*mb)
    if na > 0.05 and nb > 0.05:
        cos = (ma[0] * mb[0] + ma[1] * mb[1]) / (na * nb)
        speed = min(na, nb) / max(na, nb)
        a = max(0.0, cos) * (0.5 + 0.5 * speed)
        out.append({"style": "action", "score": round(a, 3), "why": f"motion directions agree (cos {cos:.2f}), speed ratio {speed:.2f}"})
    if tail["grow"] > 0.03 and head["grow"] > -0.02:
        s = min(1.0, tail["grow"] / 0.3) * (0.6 + 0.4 * (1.0 if head["grow"] > 0.03 else 0.5))
        out.append({"style": "scale", "score": round(s, 3), "why": f"tail pushes in ({tail['grow']:.2f}/s), head {head['grow']:.2f}/s"})
    return out


def pairs(tails: dict[str, dict], heads: dict[str, dict], top: int = 8, min_score: float = 0.25) -> list[dict]:
    """Every ordered pair of different shots, every style that applies, best first."""
    out = []
    for a, td in tails.items():
        for b, hd in heads.items():
            if a == b:
                continue
            for s in score(td, hd):
                if s["score"] < min_score:
                    continue
                c = {"a": a, "b": b, **s}
                if td.get("blob") and hd.get("blob"):
                    c.update(a_point=td["blob"]["point"], a_size=td["blob"]["size"], b_point=hd["blob"]["point"], b_size=hd["blob"]["size"])
                out.append(c)
    out.sort(key=lambda c: -c["score"])
    return out[:top]


def whip_peaks(frames: np.ndarray, fps: float, min_speed: float = 0.6) -> list[dict]:
    """Frames where the camera's motion peaks above min_speed frame widths per second: real whips, where a cut at the
    peak blur hides best."""
    n, h, w = frames.shape[:3]
    sp = [0.0]
    for i in range(n - 1):
        x, y = shift(frames[i], frames[i + 1])
        sp.append(math.hypot(x / w, y / h) * fps)
    out = []
    for i in range(1, n - 1):
        if sp[i] >= min_speed and sp[i] >= sp[i - 1] and sp[i] >= sp[i + 1]:
            out.append({"frame": i, "t": round(i / fps, 4), "speed": round(sp[i], 3)})
    return out
