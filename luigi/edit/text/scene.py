"""What the shot holds while text is on screen: faces, tracked objects (a product), a person matte and the picture.

Placement reads it so that no text sits on a face or over a product that has to stay visible (a placement rule,
not a lint): an element or caption page that would cover one moves to the nearest clear band of the safe zone;
when there is none, captions hand off and an element is reported (`no room`), so the edit picks another segment.
`free_bands()` scores a clip's windows by the room the faces leave, which is how a segment gets picked.

Followers ride a tracked object (a callout's ring stays on the jar as the hand moves it). Elements marked `behind`
are cut by the person matte, so the person passes in front of them. The picture also sets legibility: the
luminance and busyness under a text box decide whether it needs a shade behind it.

All of it is optional and local: faces (YuNet), objects and the person (matte on the local ML backend, never the
hosted one). A Scene built from plain data (tests, a caller with its own tracks) needs none of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

Box = tuple[float, float, float, float]


def cover_map(sw: int, sh: int, w: int, h: int):
    """Normalised source coordinates -> output px under a cover crop of a sw x sh source to w x h."""
    s = max(w / sw, h / sh)
    ox, oy = (sw * s - w) / 2, (sh * s - h) / 2

    def f(x: float, y: float) -> tuple[float, float]:
        return x * sw * s - ox, y * sh * s - oy

    return f


def grow(b: Box, px: float) -> Box:
    return (b[0] - px, b[1] - px, b[2] + px, b[3] + px)


def overlap(a: Box, b: Box) -> float:
    """Intersection area of two boxes."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


class Scene:
    """faces: [(t, [box px])]; objects: {name: [(t, box px | None)]}; alpha: callable(t) -> float32 (h, w) person
    matte or None; luma: (times, gray frames at low resolution) for contrast."""

    def __init__(self, w: int, h: int, faces=None, objects=None, alpha=None, luma=None, face_pad: float = 0.02, eyes=None, shapes=None):
        self.w, self.h = w, h
        self.faces = sorted(faces or [], key=lambda x: x[0])
        self.eyes = sorted(eyes or [], key=lambda x: x[0])  # (t, [eye band boxes]): captions keep off the eyes only
        self.shapes = shapes or {}  # name -> [(t, [strip boxes])]: the object's mask as horizontal strips
        self.objects = {k: smooth(sorted(v, key=lambda x: x[0]), 5) for k, v in (objects or {}).items()}
        self.alpha = alpha
        self.luma = luma
        self.face_pad = face_pad

    # ---------------------------------------------------------------- boxes over time
    def face_boxes(self, t0: float, t1: float) -> list[Box]:
        pad = self.face_pad * self.h
        out = [grow(b, pad) for t, bs in self.faces if t0 - 0.2 <= t <= t1 + 0.2 for b in bs]
        if not out and self.faces:  # sparse analysis frames: the nearest one stands in
            t, bs = min(self.faces, key=lambda x: abs(x[0] - (t0 + t1) / 2))
            out = [grow(b, pad) for b in bs]
        return out

    def eye_boxes(self, t0: float, t1: float) -> list[Box]:
        """The band across each face from the brows to below the eyes (review round 3: captions may cross hair, chin
        and neck, never the eyes)."""
        pad = 0.01 * self.h
        out = [grow(b, pad) for t, bs in self.eyes if t0 - 0.2 <= t <= t1 + 0.2 for b in bs]
        if not out and self.eyes:
            t, bs = min(self.eyes, key=lambda x: abs(x[0] - (t0 + t1) / 2))
            out = [grow(b, pad) for b in bs]
        return out

    def object_boxes(self, name: str, t0: float, t1: float, pad: float = 0.025) -> list[Box]:
        """The object's keep-clear boxes over a span: its mask as strips when known (a diagonal arm does not block its
        whole bounding box), else its box."""
        if name in self.shapes:
            return [grow(b, pad * self.h) for t, bs in self.shapes[name] if t0 - 0.1 <= t <= t1 + 0.1 for b in bs]
        return [grow(b, pad * self.h) for t, b in self.objects.get(name, []) if b is not None and t0 - 0.5 <= t <= t1 + 0.5]  # sampled at 2 fps or more

    def box_at(self, name: str, t: float) -> Box | None:
        """The object's box at t, interpolated between tracked frames; None while it is lost."""
        full = self.objects.get(name, [])
        if not full:
            return None
        near = min(full, key=lambda x: abs(x[0] - t))
        if near[1] is None:  # lost at this moment: the rider waits rather than drifting across the gap
            return None
        tr = [(tt, b) for tt, b in full if b is not None]
        ts = [x[0] for x in tr]
        i = int(np.searchsorted(ts, t))
        if i <= 0:
            return tr[0][1]
        if i >= len(tr):
            return tr[-1][1]
        (ta, a), (tb, b) = tr[i - 1], tr[i]
        u = 0.0 if tb <= ta else (t - ta) / (tb - ta)
        return tuple(a[j] + (b[j] - a[j]) * u for j in range(4))

    # ---------------------------------------------------------------- picture
    def under(self, box: Box, t0: float, t1: float) -> dict | None:
        """Luminance (0..1, mean and 90th percentile) and busyness (std) of the picture under a box over a time span."""
        if self.luma is None:
            return None
        times, frames = self.luma
        if not len(times):
            return None
        sel = [i for i, t in enumerate(times) if t0 <= t <= t1] or [int(np.argmin(np.abs(np.asarray(times) - (t0 + t1) / 2)))]
        fh, fw = frames.shape[1], frames.shape[2]
        sx, sy = fw / self.w, fh / self.h
        x0, y0 = max(0, int(box[0] * sx)), max(0, int(box[1] * sy))
        x1, y1 = min(fw, int(np.ceil(box[2] * sx))), min(fh, int(np.ceil(box[3] * sy)))
        if x1 <= x0 or y1 <= y0:
            return None
        reg = np.concatenate([frames[i, y0:y1, x0:x1].reshape(-1, frames.shape[3]) if frames.ndim == 4 else frames[i, y0:y1, x0:x1].reshape(-1, 1)
                              for i in sel]).astype(np.float32)
        rgb = reg.mean(axis=0)
        g = (reg @ np.asarray([0.299, 0.587, 0.114], np.float32) if reg.shape[1] == 3 else reg[:, 0]) / 255.0
        rgb3 = tuple(float(v) for v in (rgb if len(rgb) == 3 else np.repeat(rgb, 3)))
        return {"mean": float(g.mean()), "p90": float(np.percentile(g, 90)), "std": float(g.std()), "rgb": rgb3}


def smooth(track: list, n: int = 2) -> list:
    """A centred moving average over each visible run (n frames either side), so a ring does not shake with the
    matte's edge noise; lost frames stay lost."""
    out = list(track)
    i = 0
    while i < len(track):
        if track[i][1] is None:
            i += 1
            continue
        j = i
        while j < len(track) and track[j][1] is not None:
            j += 1
        run_ = np.asarray([b for _, b in track[i:j]], np.float64)
        for q in range(i, j):
            a, b = max(i, q - n), min(j, q + n + 1)
            out[q] = (track[q][0], tuple(float(v) for v in run_[a - i:b - i].mean(axis=0)))
        i = j
    return out


def blocked(box: Box, forbidden: list[Box], share: float = 0.0) -> bool:
    a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    return any(overlap(box, f) > share * a for f in forbidden)


def clear_shift(box: Box, forbidden: list[Box], rect: tuple, step: float, prefer: float = 0.0) -> float | None:
    """The smallest vertical move that takes `box` clear of every forbidden box while staying inside rect; None if
    there is none."""
    h = box[3] - box[1]
    lo, hi = rect[1] - box[1], rect[3] - box[3]
    if lo > hi:
        return None
    cands = sorted(set([0.0] + [float(d) for d in np.arange(lo, hi + 1e-6, step)] + [hi, lo]
                       + [f[1] - box[3] - 1 for f in forbidden] + [f[3] - box[1] + 1 for f in forbidden]),
                   key=lambda d: (abs(d - prefer), d))
    for d in cands:
        if d < lo - 1e-6 or d > hi + 1e-6:
            continue
        b = (box[0], box[1] + d, box[2], box[1] + d + h)
        if not blocked(b, forbidden):
            return d
    return None


def clear_move(box: Box, forbidden: list[Box], rect: tuple, step: float) -> tuple[float, float] | None:
    """The smallest move (vertical first, then sideways with any vertical) that clears every forbidden box inside rect."""
    d = clear_shift(box, forbidden, rect, step)
    if d is not None:
        return 0.0, d
    w = box[2] - box[0]
    lo, hi = rect[0] - box[0], rect[2] - box[2]
    if lo > hi:
        return None
    xs = sorted(set([float(x) for x in np.arange(lo, hi + 1e-6, step * 2)] + [lo, hi] + [f[0] - box[2] - 1 for f in forbidden] + [f[2] - box[0] + 1 for f in forbidden]),
                key=abs)
    best = None
    for dx in xs:
        if dx < lo - 1e-6 or dx > hi + 1e-6 or dx == 0:
            continue
        b = (box[0] + dx, box[1], box[0] + dx + w, box[3])
        dy = clear_shift(b, forbidden, rect, step)
        if dy is not None and (best is None or abs(dx) + abs(dy) < abs(best[0]) + abs(best[1])):
            best = (dx, dy)
    return best


def free_bands(faces: list[tuple[float, list[Box]]], rect: tuple, need: float, pad: float = 0.0) -> list[dict]:
    """Per analysis frame, the tallest clear band (px) inside rect that no face touches, and whether it is >= need."""
    out = []
    for t, bs in faces:
        edges = [rect[1]]
        spans = sorted((max(rect[1], b[1] - pad), min(rect[3], b[3] + pad)) for b in bs if b[3] + pad > rect[1] and b[1] - pad < rect[3])
        best, top = 0.0, rect[1]
        for a, b in spans:
            best = max(best, a - top)
            top = max(top, b)
        best = max(best, rect[3] - top)
        edges.append(best)
        out.append({"t": t, "room": best, "ok": best >= need})
    return out


def best_window(faces: list[tuple[float, list[Box]]], rect: tuple, need: float, length: float) -> tuple[float, float] | None:
    """Start time and the worst room of the `length`-second window with the most room for a block `need` px tall."""
    fb = free_bands(faces, rect, need)
    if not fb:
        return None
    ts = np.asarray([x["t"] for x in fb])
    rooms = np.asarray([x["room"] for x in fb])
    best = None
    for t0 in ts:
        sel = (ts >= t0) & (ts <= t0 + length)
        if ts[-1] - t0 < length - 0.05:
            break
        worst = float(rooms[sel].min())
        if best is None or worst > best[1]:
            best = (float(t0), worst)
    return best


# ---------------------------------------------------------------- building a scene from the clip
def local_ml() -> str:
    """The first local ML backend available here (never the hosted one: no paid calls from type)."""
    from .. import backends as B

    for b in B.ML_LOCAL:
        if B.available(b)[0]:
            return b.name
    from ..contract import CapabilityError

    raise CapabilityError("type: face and object placement need a local ML backend (luigi-ml); none is available")


def faces_from(doc: dict, sw: int, sh: int, w: int, h: int) -> list[tuple[float, list[Box]]]:
    f = cover_map(sw, sh, w, h)
    out = []
    for fr in doc["frames"]:
        bs = []
        for fc in fr["faces"]:
            x, y, bw, bh = fc["box"]
            # YuNet's box runs from the upper forehead to the chin; the hairline above it is face too
            ax, ay = f(x, y - 0.15 * bh)
            bx, by = f(x + bw, y + bh)
            bs.append((ax, ay, bx, by))
        out.append((float(fr["t"]), bs))
    return out


def eyes_from(doc: dict, sw: int, sh: int, w: int, h: int) -> list[tuple[float, list[Box]]]:
    """Eye bands from YuNet's landmarks (right eye, left eye first): face width, brows to just under the eyes."""
    f = cover_map(sw, sh, w, h)
    out = []
    for fr in doc["frames"]:
        bs = []
        for fc in fr["faces"]:
            x, y, bw, bh = fc["box"]
            lm = fc.get("landmarks") or []
            if len(lm) >= 2:
                ey = (lm[0][1] + lm[1][1]) / 2
            else:
                ey = y + 0.38 * bh
            ax, ay = f(x, ey - 0.2 * bh)
            bx, by = f(x + bw, ey + 0.14 * bh)
            bs.append((ax, ay, bx, by))
        out.append((float(fr["t"]), bs))
    return out


def strips_from_mattes(folder: Path, fps: float, w: int, h: int, n: int = 12, thr: int = 128, start: float = 0.0) -> list:
    """Per matte frame, the mask as up to n horizontal strips (each the mask's x extent in that band)."""
    out = []
    for i, p in enumerate(sorted(Path(folder).glob("*.png"))):
        a = np.asarray(Image.open(p).convert("L")) >= thr
        hh, ww = a.shape
        bs = []
        if a.mean() <= 0.55:
            for k in range(n):
                y0, y1 = k * hh // n, (k + 1) * hh // n
                cols = np.where(a[y0:y1].any(axis=0))[0]
                if len(cols):
                    bs.append((float(cols.min() * w / ww), float(y0 * h / hh), float((cols.max() + 1) * w / ww), float(y1 * h / hh)))
        out.append((start + i / fps, bs))
    return out


def track_from_mattes(folder: Path, fps: float, w: int, h: int, start: float = 0.0, thr: int = 128, min_share: float = 0.0005,
                      max_share: float = 0.55) -> list:
    """Per matte frame, the object's box (px in the w x h output), None when it is not visible."""
    out = []
    for i, p in enumerate(sorted(Path(folder).glob("*.png"))):
        a = np.asarray(Image.open(p).convert("L"))
        ys, xs = np.where(a >= thr)
        t = start + i / fps
        if len(ys) < min_share * a.size:
            out.append((t, None))
            continue
        bw, bh = (xs.max() - xs.min() + 1) / a.shape[1], (ys.max() - ys.min() + 1) / a.shape[0]
        if bw * bh > max_share:  # the tracker grabbed the whole scene (after a cut it can latch on a large object): treat as lost
            out.append((t, None))
            continue
        sx, sy = w / a.shape[1], h / a.shape[0]
        out.append((t, (float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy))))
    return out


class MatteAlpha:
    """Person matte at time t, scaled to the output (frames at fps from 0), one frame cached."""

    def __init__(self, folder: Path, fps: float, w: int, h: int):
        self.files = sorted(Path(folder).glob("*.png"))
        self.fps, self.w, self.h = fps, w, h
        self.i, self.cur = -1, None

    def __call__(self, t: float) -> np.ndarray | None:
        if not self.files:
            return None
        i = min(len(self.files) - 1, max(0, int(round(t * self.fps))))
        if i != self.i:
            im = Image.open(self.files[i]).convert("L")
            if im.size != (self.w, self.h):
                im = im.resize((self.w, self.h), Image.BILINEAR)
            self.cur, self.i = np.asarray(im, np.float32) / 255.0, i
        return self.cur


def build(src: Path, work: Path, w: int, h: int, fps: float, dur: float, want_faces: bool, objects: dict, person: bool,
          info: dict, luma: bool = True) -> Scene:
    """Run what the call asked for (cached like any capability) and assemble the Scene."""
    from ..contract import run
    from ..workers import cache_root_of

    cache = cache_root_of(work)
    sw, sh = int(info.get("width") or w), int(info.get("height") or h)
    faces, eyes = [], []
    if want_faces:
        r = run("faces", {"src": src}, {}, backend=local_ml(), cache_root=cache)
        fdoc = json.loads(Path(r.files["faces"]).read_text(encoding="utf-8"))
        faces, eyes = faces_from(fdoc, sw, sh, w, h), eyes_from(fdoc, sw, sh, w, h)
    mw, mh = (w // 4) * 2, (h // 4) * 2  # mattes at half size: boxes and the behind cut do not need more
    mfps = min(30, max(10, int(round(fps))))
    objs, shapes = {}, {}
    for name, spec in (objects or {}).items():
        if spec.get("detect") and spec.get("prompt"):   # found frame by frame (it may come and go), not tracked from one frame
            r = run("detect", {"src": src}, {"phrases": [spec["prompt"]], "fps": 2.0}, backend=local_ml(), cache_root=cache)
            ddoc = json.loads(Path(r.files["detect"]).read_text(encoding="utf-8"))
            kx, ky = w / max(1, ddoc["size"][0]), h / max(1, ddoc["size"][1])
            objs[name] = [(f["t"], (b["box"][0] * kx, b["box"][1] * ky, b["box"][2] * kx, b["box"][3] * ky)) for f in ddoc["frames"] for b in f["boxes"][:2]
                          if (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) < 0.6 * ddoc["size"][0] * ddoc["size"][1]]
            continue
        ob = {k: v for k, v in spec.items() if k in ("prompt", "box", "points", "labels", "frame")}
        if "box" in ob:  # boxes and points come in output px; the matte runs at half size
            ob["box"] = [v * mw / w for v in ob["box"]]
        if "points" in ob:
            ob["points"] = [[x * mw / w, y * mh / h] for x, y in ob["points"]]
        r = run("matte", {"src": src}, {"objects": [ob], "width": mw, "height": mh, "fps": mfps, "end": dur or None, "matting": "guided", "flow": "off",
                                        "temporal": False, "cutout": False, "strip": 0, "qc": False, "foreground": False},
                backend=local_ml(), cache_root=cache)
        objs[name] = track_from_mattes(Path(r.files["mattes"]), mfps, w, h)
        shapes[name] = strips_from_mattes(Path(r.files["mattes"]), mfps, w, h)
    alpha = None
    if person:
        r = run("matte", {"src": src}, {"objects": [{"prompt": "person"}], "width": mw, "height": mh, "fps": mfps, "end": dur or None,
                                        "matting": "vitmatte-small", "flow": "raft_small", "cutout": False, "strip": 0, "qc": False}, backend=local_ml(), cache_root=cache)
        alpha = MatteAlpha(Path(r.files["mattes"]), mfps, w, h)
    lum = None
    if luma:
        lum = picture(src, w, h)
    return Scene(w, h, faces, objs, alpha, lum, eyes=eyes, shapes=shapes)


def picture(src: Path, w: int, h: int, fps: float = 5.0, long: int = 320) -> tuple[list[float], np.ndarray] | None:
    """Colour frames at low resolution and 5 fps, for contrast, busyness and the shadow's tint under text."""
    from ..videoio import decode

    gw = max(16, int(round(long * w / max(w, h))) // 2 * 2)
    gh = max(16, int(round(long * h / max(w, h))) // 2 * 2)
    try:
        g = decode(Path(src), gw, gh, fps=fps, pix="rgb24")
    except Exception:  # noqa: BLE001  a still or an unreadable clip: no contrast data, text keeps its own shade
        return None
    return [i / fps for i in range(len(g))], g
