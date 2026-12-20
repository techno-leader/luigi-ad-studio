"""saliency: where the eye goes on each analysis frame, as one focus point, for eye-trace scoring of cuts later (a cut
reads smoothly when the focus point of the outgoing shot is near the focus point of the incoming one).

No saliency network: the published ones we checked have unclear or research-only licences. The map is a fusion of
four cues computed here, each normalised to 0..1:
    faces     a soft blob on each face's eye line (faces capability), weighted by size and score    0.45
    motion    subject motion: flow magnitude after removing the camera's motion (flow capability)  0.25
    contrast  spectral residual (Hou and Zhang, CVPR 2007) on the grey frame                        0.20
    centre    a wide Gaussian a little above centre (viewers start there)                           0.10
A missing cue drops out and the rest are reweighted. The focus point is the weighted centroid of the top of the map,
smoothed over time and reset at shot cuts (shots capability).

Outputs saliency.json (per frame: t, x, y in 0..1, confidence, which cue led), saliency.npz (maps, float16) and
strip.jpg (frames with the focus point and face boxes, for a look). Metrics: travel of the focus point, mean
confidence, share of frames led by each cue.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import frame_list, ingested, sub

WEIGHTS = {"faces": 0.45, "motion": 0.25, "contrast": 0.20, "centre": 0.10}
GRID_LONG = 64


def gauss1d(sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with edge padding."""
    k = gauss1d(sigma)
    r = len(k) // 2
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    a = np.stack([np.convolve(row, k, mode="valid") for row in p])
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(col, k, mode="valid") for col in p.T]).T


def norm(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(a)


def spectral_residual(gray: np.ndarray) -> np.ndarray:
    """Hou and Zhang 2007: log amplitude minus its local mean, back with the original phase, squared, blurred."""
    f = np.fft.fft2(gray.astype(np.float64))
    amp = np.log(np.abs(f) + 1e-8)
    pad = np.pad(amp, 1, mode="wrap")
    local = sum(pad[i:i + amp.shape[0], j:j + amp.shape[1]] for i in range(3) for j in range(3)) / 9.0
    s = np.abs(np.fft.ifft2(np.exp(amp - local + 1j * np.angle(f)))) ** 2
    return norm(blur(s, 2.0))


def face_map(faces: list[dict], gw: int, gh: int) -> np.ndarray | None:
    if not faces:
        return None
    yy, xx = np.mgrid[0:gh, 0:gw]
    m = np.zeros((gh, gw))
    for f in faces:
        x, y, w, h = f["box"]
        cx, cy = (x + w / 2) * gw, (y + 0.4 * h) * gh  # the eye line, not the box centre
        sx, sy = max(w * gw * 0.45, 0.8), max(h * gh * 0.35, 0.8)
        m = np.maximum(m, f.get("score", 1.0) * np.sqrt(max(w * h, 1e-4)) * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)))
    return norm(m)


def centre_map(gw: int, gh: int) -> np.ndarray:
    yy, xx = np.mgrid[0:gh, 0:gw]
    return np.exp(-0.5 * (((xx - (gw - 1) / 2) / (0.3 * gw)) ** 2 + ((yy - 0.45 * (gh - 1)) / (0.3 * gh)) ** 2))


def motion_map(mag: np.ndarray, camera: np.ndarray, gw: int, gh: int, floor: float = 0.3) -> np.ndarray | None:
    """Residual motion (minus the camera's own) resized to the grid; None when nothing moves more than floor px/frame."""
    res = np.abs(mag.astype(np.float64) - float(np.linalg.norm(camera)))
    if float(np.percentile(res, 99)) < floor:
        return None
    im = Image.fromarray(res.astype(np.float32)).resize((gw, gh), Image.BILINEAR)
    return norm(np.asarray(im, dtype=np.float64))


def fuse(cues: dict[str, np.ndarray | None]) -> tuple[np.ndarray, str]:
    """Weighted sum of the cues that are present, and the cue that contributes most at the peak."""
    present = {k: v for k, v in cues.items() if v is not None}
    total = sum(WEIGHTS[k] for k in present)
    s = sum(WEIGHTS[k] / total * v for k, v in present.items())
    iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)
    lead = max(present, key=lambda k: WEIGHTS[k] * present[k][iy, ix])
    return s, lead


def focus(s: np.ndarray, top: float = 0.9) -> tuple[float, float, float]:
    """(x, y) in 0..1 as the weighted centroid of the cells above top * max, and a confidence (peak over mean, 0..1)."""
    gh, gw = s.shape
    m = s >= top * s.max()
    w = s * m
    yy, xx = np.mgrid[0:gh, 0:gw]
    x = float((w * xx).sum() / max(w.sum(), 1e-9) + 0.5) / gw
    y = float((w * yy).sum() / max(w.sum(), 1e-9) + 0.5) / gh
    conf = float(1 - s.mean() / max(s.max(), 1e-9))
    return round(x, 4), round(y, 4), round(conf, 3)


def smooth(points: list[tuple[float, float]], resets: set[int], alpha: float = 0.5) -> list[tuple[float, float]]:
    """Exponential smoothing of the focus point, restarted on frames in resets (shot starts)."""
    out: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(points):
        if not out or i in resets:
            out.append((x, y))
        else:
            px, py = out[-1]
            out.append((round(alpha * x + (1 - alpha) * px, 4), round(alpha * y + (1 - alpha) * py, 4)))
    return out


def draw_strip(frames: list[Path], points: list[dict], faces: list[list[dict]], out: Path, n: int = 6, tw: int = 180) -> Path:
    n = max(1, min(n, len(frames)))
    idx = [round(i * (len(frames) - 1) / max(n - 1, 1)) for i in range(n)]
    tiles = []
    for i in idx:
        im = Image.open(frames[i]).convert("RGB")
        im = im.resize((tw, round(tw * im.height / im.width)), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for f in faces[i] if i < len(faces) else []:
            x, y, w, h = f["box"]
            d.rectangle([x * im.width, y * im.height, (x + w) * im.width, (y + h) * im.height], outline=(80, 200, 255), width=1)
        px, py = points[i]["x"] * im.width, points[i]["y"] * im.height
        r = 9
        d.ellipse([px - r, py - r, px + r, py + r], outline=(255, 60, 60), width=3)
        d.line([px - r - 4, py, px + r + 4, py], fill=(255, 60, 60), width=1)
        d.line([px, py - r - 4, px, py + r + 4], fill=(255, 60, 60), width=1)
        d.text((4, 4), f"{points[i]['t']:.1f}s", fill=(255, 255, 255))
        tiles.append(im)
    sheet = Image.new("RGB", (tw * n + 4 * (n - 1), tiles[0].height), (20, 20, 20))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * (tw + 4), 0))
    sheet.save(out, quality=88)
    return out


@register
class Saliency(Capability):
    name = "saliency"
    version = "1"
    summary = "Focus point per analysis frame: faces, subject motion, spectral-residual contrast and a centre prior, fused"
    defaults = {"cues": ["faces", "motion", "contrast", "centre"], "smooth": 0.5, "strip": 6, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if not p["cues"] or any(c not in WEIGHTS for c in p["cues"]):
            raise CapabilityError(f"saliency: cues must be a non-empty list from {', '.join(WEIGHTS)}")
        if not 0 < float(p["smooth"]) <= 1:
            raise CapabilityError("saliency: smooth must be above 0 and at most 1")

    def models(self, backend, params):
        from ..registry import get

        m = ["luigi/saliency-fusion"]
        if "faces" in params["cues"]:
            m += get("faces").models(backend, get("faces").validate({}))
        if "motion" in params["cues"]:
            m += get("flow").models(backend, get("flow").validate({}))
        m += get("shots").models(backend, get("shots").validate({}))
        return m

    def execute(self, inputs, params, backend, work):
        src = inputs["src"]
        ing = ingested(src, work, params["ingest"])
        frames, times = frame_list(ing)
        cues_on = set(params["cues"])
        sh = json.loads(Path(sub("shots", src, work, {"ingest": params["ingest"]}, backend).files["shots"]).read_text(encoding="utf-8"))
        faces_doc = None
        if "faces" in cues_on:
            faces_doc = json.loads(Path(sub("faces", src, work, {"ingest": params["ingest"]}, backend).files["faces"]).read_text(encoding="utf-8"))
        flow = None
        if "motion" in cues_on:
            fr = sub("flow", src, work, {"ingest": params["ingest"]}, backend)
            z = np.load(fr.files["flow"])
            flow = {"mag": z["mag"], "camera": z["camera"], "times": json.loads(Path(fr.files["summary"]).read_text(encoding="utf-8"))["times"]}
        w0, h0 = Image.open(frames[0]).size
        gw, gh = (GRID_LONG, max(8, round(GRID_LONG * h0 / w0))) if w0 >= h0 else (max(8, round(GRID_LONG * w0 / h0)), GRID_LONG)
        cmap = centre_map(gw, gh)
        maps, raw_pts, leads, confs = [], [], [], []
        for i, (fp, t) in enumerate(zip(frames, times, strict=True)):
            cues: dict[str, np.ndarray | None] = {"faces": None, "motion": None, "contrast": None, "centre": None}
            if "contrast" in cues_on:
                g = np.asarray(Image.open(fp).convert("L").resize((gw, gh), Image.BILINEAR), dtype=np.float64)
                cues["contrast"] = spectral_residual(g)
            if "centre" in cues_on:
                cues["centre"] = cmap
            if faces_doc is not None:
                cues["faces"] = face_map(faces_doc["frames"][i]["faces"], gw, gh)
            if flow is not None and len(flow["times"]):
                k = int(np.argmin(np.abs(np.asarray(flow["times"]) - t)))
                cues["motion"] = motion_map(flow["mag"][k], flow["camera"][k], gw, gh)
            if all(v is None for v in cues.values()):
                cues["centre"] = cmap
            s, lead = fuse(cues)
            x, y, c = focus(s)
            maps.append(s.astype(np.float16))
            raw_pts.append((x, y))
            leads.append(lead)
            confs.append(c)
        starts = {int(np.argmin(np.abs(np.asarray(times) - s_["start_s"]))) for s_ in sh["shots"][1:]}
        pts = smooth(raw_pts, starts, float(params["smooth"]))
        doc = {"grid": [gw, gh], "weights": {k: WEIGHTS[k] for k in cues_on},
               "frames": [{"t": t, "x": p[0], "y": p[1], "raw": list(r), "confidence": c, "lead": ld, "shot_start": i in starts}
                          for i, (t, p, r, c, ld) in enumerate(zip(times, pts, raw_pts, confs, leads, strict=True))]}
        (work / "saliency.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        np.savez_compressed(work / "saliency.npz", maps=np.stack(maps), times=np.asarray(times, np.float32))
        files = {"saliency": work / "saliency.json", "maps": work / "saliency.npz"}
        if params["strip"]:
            fl = [f["faces"] for f in faces_doc["frames"]] if faces_doc else []
            files["strip"] = draw_strip(frames, doc["frames"], fl, work / "strip.jpg", int(params["strip"]))
        p = np.asarray(pts)
        travel = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0
        m = {"frames": len(pts), "travel": round(travel, 3), "travel_per_s": round(travel / max(times[-1], 1e-6), 3) if len(times) > 1 else 0.0,
             "confidence_mean": round(float(np.mean(confs)), 3), "lead_share": {k: round(leads.count(k) / len(leads), 3) for k in sorted(set(leads))},
             "focus_mean": [round(float(p[:, 0].mean()), 3), round(float(p[:, 1].mean()), 3)], "shot_starts": sorted(starts)}
        return Output(files=files, metrics=m, qc={"ok": True, "notes": []})
