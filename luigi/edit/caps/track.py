"""track: planar and point tracking, corner pin, stabilise and tracked callouts (OpenCV, Apache-2.0).

    run("track", {"src": shot, "graphic": "label.png"},
        {"mode": "planar", "start": 3, "end": 5, "frame": 0, "quad": [[x, y], [x, y], [x, y], [x, y]]})
    run("track", {"src": shot}, {"mode": "points", "points": [[520, 900]], "labels": ["Cold-pressed"]})
    run("track", {"src": shot}, {"mode": "stabilise", "stab_smooth": 12})

Frames are taken exactly as matte takes them (start, end, fps, width, height, cover crop), so a pinned graphic, a
callout layer and a matte from the same values line up frame for frame in composite. Coordinates (quad, points) are
in that output frame, on frame `frame` (0 = the first frame after start). The quad goes clockwise from the top left.

Modes and outputs (every mode: track.npz, track.json, qc.mp4 with the track drawn and its confidence, strip.jpg):
  planar     homography per frame of the region `quad`; the graphic goes on `pin_quad` (default: quad), so a large
             textured region can carry a small insert. Each frame's pin area is then re-fitted by ECC against the
             reference frame's own pixels of the panel (ecc, on by default), so the insert sits on the panel's edges
             rather than on features around it; strips and rows above 1 cut the panel into a grid of cells, each
             re-fitted by ECC, and warp the graphic as a mesh, so it follows a round bottle as it turns and tilts; pin_grow covers the old
             panel's border; bend (degrees) wraps the graphic on a cylinder within that; (drift-free: refined against the reference frame), smoothed corners;
             with a `graphic` input: pinned.mov (the graphic corner-pinned, ProRes 4444 straight alpha, motion
             blurred) and preview.mp4 (the pin over the shot)
  points     a path per point (a small patch tracked with a similarity) and its confidence; callout.mov (ring,
             leader line and label per point, fading out while its point is lost; ProRes 4444) and preview.mp4
  stabilise  stabilised.mp4 (smoothed camera path, or locked to `frame` with stab_smooth 0, zoomed just enough to
             hide the borders) and compare.mp4 (before | after)

CoTracker 3 (Meta) would track through longer occlusions, but it is CC BY-NC 4.0, so it is in the licence registry as
non-commercial and is not offered here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...media import ffmpeg, typekit
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import Writer, extract, pick, strip
from ..workers import call

MODEL = "opencv/opencv"
MODES = ("planar", "points", "stabilise")


def draw_track(frame: Path, mode: str, conf: float, corners=None, points=None, labels=None, pin=None) -> np.ndarray:
    im = Image.open(frame).convert("RGB")
    d = ImageDraw.Draw(im)
    col = (40, 230, 90) if conf >= 0.5 else (255, 170, 0) if conf >= 0.2 else (255, 40, 40)
    if corners is not None:
        pts = [tuple(map(float, p)) for p in corners]
        d.line(pts + [pts[0]], fill=col, width=5)
        for k, p in enumerate(pts):
            d.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], outline=(255, 255, 255), width=3)
            d.text((p[0] + 12, p[1] + 6), str(k + 1), fill=(255, 255, 255))
    if pin is not None:
        q = [tuple(map(float, p)) for p in pin]
        d.line(q + [q[0]], fill=(80, 200, 255), width=3)
    if points is not None:
        for k, p in enumerate(points):
            x, y = float(p[0]), float(p[1])
            d.ellipse([x - 14, y - 14, x + 14, y + 14], outline=col, width=4)
            d.line([x - 22, y, x + 22, y], fill=col, width=2)
            d.line([x, y - 22, x, y + 22], fill=col, width=2)
            if labels and k < len(labels):
                d.text((x + 18, y - 30), labels[k], fill=(255, 255, 255))
    d.rectangle([0, 0, im.width, 46], fill=(0, 0, 0))
    d.text((12, 14), f"{mode}  confidence {conf:.2f}", fill=col)
    return np.asarray(im)


def visibility(conf: np.ndarray, fps: float, lost: float = 0.15, ramp: float = 0.25) -> np.ndarray:
    """Per frame and point, 0..1: a callout fades out over `ramp` seconds once its point is lost (confidence under
    `lost`) and back in when it is found again, so a label never sticks to a place the object has left."""
    conf = np.asarray(conf, np.float32)
    seen = (conf >= lost).astype(np.float32)
    step = 1.0 / max(ramp * fps, 1.0)
    out = np.empty_like(seen)
    cur = seen[0].copy()
    for t in range(len(seen)):
        cur = np.clip(cur + np.where(seen[t] > 0, step, -step), 0, 1) if t else cur
        out[t] = cur
    return out


def callout_layer(w: int, h: int, points: list, labels: list[str], t: float, style: dict, vis=None) -> np.ndarray:
    """One frame of callouts: a ring on each tracked point, a leader line and a label pill, easing in over style['in']
    seconds; vis (per point, 0..1) fades a point's callout out while it is lost."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = min(1.0, max(0.0, t / max(float(style["in"]), 1e-3)))
    f = typekit.font("ui_bold", int(style["size"]))
    for i, p in enumerate(points):
        e = (1 - (1 - k) ** 3) * (1.0 if vis is None else float(vis[i]))
        if e <= 0:
            continue
        fill = tuple(style["color"]) + (round(255 * e),)
        ink = tuple(style["ink"]) + (round(255 * e),)
        x, y = float(p[0]), float(p[1])
        r = float(style["ring"]) * (0.6 + 0.4 * e)
        d.ellipse([x - r, y - r, x + r, y + r], outline=fill, width=max(2, int(style["line"])))
        if i >= len(labels) or not labels[i]:
            continue
        dx, dy = style["offset"]
        pad = int(style["size"] * 0.45)
        need = typekit.tw(labels[i], f) + 2 * pad + 24
        if x + abs(dx) + need <= w:  # the label goes on whichever side it fits, right first
            dx = abs(dx)
        elif x - abs(dx) - need >= 0:
            dx = -abs(dx)
        else:
            dx = abs(dx) if x < w / 2 else -abs(dx)
        dy = dy if 120 < y + dy < h - 120 else -dy
        ex, ey = x + dx * e, y + dy * e
        ux, uy = np.array([dx, dy], np.float64) / max(float(np.hypot(dx, dy)), 1e-6)
        d.line([x + ux * r, y + uy * r, ex, ey], fill=fill, width=max(2, int(style["line"])))
        tw = typekit.tw(labels[i], f)
        x0 = ex if dx > 0 else ex - tw - 2 * pad
        x0 = min(max(x0, 12), w - tw - 2 * pad - 12)  # never past the frame edge
        box = [x0, ey - style["size"] * 0.75 - pad / 2, x0 + tw + 2 * pad, ey + style["size"] * 0.75 + pad / 2]
        d.rounded_rectangle(box, radius=int(style["size"] * 0.6), fill=fill)
        d.text((x0 + pad, ey), labels[i], font=f, fill=ink, anchor="lm")
    return np.asarray(im)


def alpha_over(base: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return (rgba[..., :3].astype(np.float32) * a + base[..., :3].astype(np.float32) * (1 - a)).clip(0, 255).astype(np.uint8)


def jitter(path: np.ndarray) -> float:
    """Mean size of the second difference of a path (pixels): what a viewer sees as shake or chatter."""
    if len(path) < 3:
        return 0.0
    return float(np.linalg.norm(np.diff(path, 2, axis=0), axis=-1).mean())


@register
class Track(Capability):
    name = "track"
    version = "1.1"
    summary = "Planar and point tracking (OpenCV LK + RANSAC, drift-free), corner-pinned graphic with motion blur, stabilise, tracked callouts"
    optional = ("graphic",)
    defaults = {"mode": "planar", "start": 0.0, "end": None, "fps": 30, "width": 1080, "height": 1920, "frame": 0,
                "quad": None, "points": [], "labels": [], "radius": 40, "pin_quad": None, "graphic_quad": None, "pin_grow": 0.0, "ecc": True, "pin_smooth": 0.8, "bend": 0.0, "strips": 1, "rows": 1,
                "features": 600, "quality": 0.005, "min_distance": 6, "win": 25, "levels": 4, "fb_max": 1.5, "ransac": 2.5,
                "refine": True, "smooth": 1.5, "stab_smooth": 12, "max_zoom": 1.25, "blur_samples": 5, "shutter": 0.5,
                "callout": {"size": 40, "ring": 22, "line": 4, "offset": [150, -150], "in": 0.4, "color": [255, 255, 255], "ink": [24, 18, 14]},
                "strip": 4}
    backends = (B.LOCAL_CPU,)  # OpenCV in the ML environment; it runs on the CPU on every machine

    def check(self, p):
        if p["mode"] not in MODES:
            raise CapabilityError(f"track: mode must be one of {', '.join(MODES)}")
        if p["mode"] == "planar" and not (isinstance(p["quad"], list) and len(p["quad"]) == 4 and all(len(q) == 2 for q in p["quad"])):
            raise CapabilityError("track: planar needs quad, four [x, y] corners clockwise from the top left")
        if p["mode"] == "points" and not (isinstance(p["points"], list) and p["points"] and all(len(q) == 2 for q in p["points"])):
            raise CapabilityError("track: points needs points, a list of [x, y]")
        if not isinstance(p["labels"], list) or not all(isinstance(s, str) for s in p["labels"]):
            raise CapabilityError("track: labels is a list of strings")
        if p["pin_quad"] is not None and not (isinstance(p["pin_quad"], list) and len(p["pin_quad"]) == 4):
            raise CapabilityError("track: pin_quad is four [x, y] corners on the reference frame (null = quad)")
        if p["graphic_quad"] is not None and not (isinstance(p["graphic_quad"], list) and len(p["graphic_quad"]) == 4):
            raise CapabilityError("track: graphic_quad is four [x, y] corners in the graphic's pixels")
        if not 1 <= int(p["fps"]) <= 60:
            raise CapabilityError("track: fps must be 1 to 60")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("track: end must be after start")
        if not (16 <= int(p["width"]) <= 4096 and 16 <= int(p["height"]) <= 4096):
            raise CapabilityError("track: width and height must be 16 to 4096")
        for k, lo, hi in (("frame", 0, 100000), ("radius", 4, 400), ("features", 20, 5000), ("quality", 1e-4, 0.5), ("min_distance", 1, 100),
                          ("win", 5, 101), ("levels", 0, 8), ("fb_max", 0.1, 20), ("ransac", 0.5, 20), ("smooth", 0, 30), ("stab_smooth", 0, 200),
                          ("max_zoom", 1.0, 2.0), ("pin_grow", -20, 40), ("pin_smooth", 0, 10), ("bend", 0, 80), ("strips", 1, 8), ("rows", 1, 8), ("blur_samples", 1, 16), ("shutter", 0.0, 1.0), ("strip", 0, 12)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"track: {k} must be {lo} to {hi}")
        for k in ("size", "ring", "line", "offset", "in", "color", "ink"):
            if k not in p["callout"]:
                raise CapabilityError(f"track: callout needs {k}")

    def models(self, backend, params):
        return [MODEL]

    def execute(self, inputs, params, backend, work):
        w, h, fps = int(params["width"]), int(params["height"]), int(params["fps"])
        mode = params["mode"]
        frames = extract(inputs["src"], float(params["start"]), params["end"], fps, w, h, work / "frames", "track")
        n = len(frames)
        ref = int(params["frame"])
        if ref >= n:
            raise CapabilityError(f"track: frame {ref} is past the last frame ({n - 1})")
        rel = lambda x: Path(x).relative_to(work).as_posix()  # noqa: E731
        job = {k: params[k] for k in ("mode", "quad", "points", "radius", "features", "quality", "min_distance", "win", "levels", "fb_max",
                                       "ransac", "refine", "smooth", "stab_smooth", "max_zoom", "blur_samples", "shutter", "pin_quad", "graphic_quad", "pin_grow", "ecc", "pin_smooth", "bend", "strips", "rows")}
        job.update({"frames": [rel(f) for f in frames], "ref": ref, "out": "track.npz", "stab_out": "stab", "pin_out": "pin", "graphic": ""})
        if mode == "planar" and "graphic" in inputs:
            g = work / ("graphic" + inputs["graphic"].suffix.lower())
            g.write_bytes(inputs["graphic"].read_bytes())
            job["graphic"] = rel(g)
        elif "graphic" in inputs:
            raise CapabilityError("track: a graphic is corner-pinned in planar mode only")
        st = call("track", "track_cv.py", job, work)
        z = np.load(work / "track.npz")
        conf = z["confidence"].astype(float)
        doc = {"mode": mode, "size": [w, h], "fps": fps, "start": float(params["start"]), "frames": n, "ref": ref,
               "confidence": [round(c, 3) for c in conf]}
        files = {"track": work / "track.npz", "summary": work / "track.json", "log": work / "worker.log"}
        m = {"frames": n, "confidence_mean": round(float(conf.mean()), 3), "confidence_min": round(float(conf.min()), 3),
             "low_confidence_frames": [int(i) for i in np.flatnonzero(conf < (0.05 if mode == "stabilise" else 0.2))], **{k: st[k] for k in ("track_s", "pin_s", "total_s", "features", "zoom", "ecc_frames", "ecc_cc_mean", "ecc_cc_min") if k in st}}
        views = []
        if mode == "planar":
            corners = z["corners"]
            doc["corners"] = np.round(corners, 2).tolist()
            doc["homography"] = np.round(z["H"], 6).tolist()
            doc["pin_corners"] = np.round(z["pin_corners"], 2).tolist()
            m["jitter_px"] = round(jitter(corners.mean(axis=1)), 3)
            views = [draw_track(f, mode, conf[i], corners=corners[i], pin=z["pin_corners"][i] if params["pin_quad"] else None) for i, f in enumerate(frames)]
            if job["graphic"]:
                pins = sorted((work / "pin").glob("p*.png"))
                files["pinned"] = self.prores(work / "pin" / "p%05d.png", work / "pinned.mov", fps)
                with Writer(work / "preview.mp4", w, h, fps) as wr:
                    for f, p in zip(frames, pins, strict=True):
                        wr.write(alpha_over(np.asarray(Image.open(f).convert("RGB")), np.asarray(Image.open(p).convert("RGBA"))))
                files["preview"] = work / "preview.mp4"
        elif mode == "points":
            pts = z["points"]
            doc["points"] = np.round(pts, 2).tolist()
            doc["labels"] = params["labels"]
            m["jitter_px"] = round(float(np.mean([jitter(pts[:, k]) for k in range(pts.shape[1])])), 3)
            views = [draw_track(f, mode, conf[i], points=pts[i], labels=params["labels"]) for i, f in enumerate(frames)]
            pc = z["point_confidence"]
            vis = visibility(pc, fps)
            doc["point_confidence"] = np.round(pc, 3).tolist()
            m["point_confidence_mean"] = [round(float(v), 3) for v in pc.mean(axis=0)]
            with Writer(work / "callout.mov", w, h, fps, "prores4444") as cw, Writer(work / "preview.mp4", w, h, fps) as pw:
                for i, f in enumerate(frames):
                    lay = callout_layer(w, h, pts[i], params["labels"], i / fps, params["callout"], vis[i])
                    cw.write(lay)
                    pw.write(alpha_over(np.asarray(Image.open(f).convert("RGB")), lay))
            files.update(callout=work / "callout.mov", preview=work / "preview.mp4")
        else:
            stabs = sorted((work / "stab").glob("s*.jpg"))
            doc["stab"] = np.round(z["stab"], 6).tolist()
            path = z["path"][:, :2].astype(float)
            m["shake_before_px"] = round(jitter(path), 3)
            with Writer(work / "stabilised.mp4", w, h, fps) as sw, Writer(work / "compare.mp4", w, h // 2, fps) as cw:
                for f, s in zip(frames, stabs, strict=True):
                    a, b = Image.open(f).convert("RGB"), Image.open(s).convert("RGB")
                    sw.write(np.asarray(b))
                    side = Image.new("RGB", (w, h // 2))
                    side.paste(a.resize((w // 2, h // 2)), (0, 0))
                    side.paste(b.resize((w // 2, h // 2)), (w // 2, 0))
                    cw.write(np.asarray(side))
            files.update(stabilised=work / "stabilised.mp4", compare=work / "compare.mp4")
            views = [np.asarray(Image.open(s).convert("RGB")) for s in stabs]
        (work / "track.json").write_text(json.dumps(doc), encoding="utf-8")
        with Writer(work / "qc.mp4", w, h, fps) as wr:
            for v in views:
                wr.write(v)
        files["qc_video"] = work / "qc.mp4"
        if params["strip"]:
            idx = pick(n, int(params["strip"]))
            files["strip"] = strip([[views[i] for i in idx]], work / "strip.jpg", tw=270)
        notes = []
        low = len(m["low_confidence_frames"])
        if low > 0.1 * n:
            notes.append(f"{low} of {n} frames tracked with low confidence (first {m['low_confidence_frames'][:8]}): look at qc.mp4")
        return Output(files=files, metrics=m, qc={"ok": not notes, "notes": notes})

    @staticmethod
    def prores(pattern: Path, out: Path, fps: int) -> Path:
        ffmpeg.run(["-y", "-loglevel", "error", "-framerate", str(fps), "-i", media_arg(pattern), "-c:v", "prores_ks", "-profile:v", "4444",
                    "-pix_fmt", "yuva444p10le", "-vendor", "apl0", media_arg(out)])
        return out
