"""depth: a depth map per frame, a layer split for 2.5D parallax, and the depth that composite uses to put a layer
behind part of the scene ("text behind subject" by depth).

    r = run("depth", {"src": shot}, {"start": 0, "end": 3, "parallax": {"frame": 0, "move": "orbit", "seconds": 3}})
    np.load(r.files["depth"])["disparity"]    # float16 (n, h, w), 0 = far, 1 = near, at the model's working size
    r.files["layers"], r.files["parallax"]   # far-to-near RGBA layers of one frame, and the 2.5D camera move

Model: Depth Anything V2 Small (Apache-2.0; the Base, Large and Giant sizes are CC BY-NC 4.0 and blocked in client
work). Video Depth Anything Small is Apache-2.0 too and in the licence registry, but needs its own repository code;
here the per-frame maps are aligned (scale and shift) and filtered over time instead, which removes most flicker.

Frames are taken as matte, track and composite take them (start, end, fps, width, height, cover crop), so depth.npz
lines up frame for frame with a matte or a composite made with the same values.

Outputs: depth.npz, depth.mp4 (grey, white = near, at the output size: usable as a luma matte anywhere), strip.jpg
(frame | depth in colour), layers/ (L1 = far ... Ln = near, RGBA PNG; each layer extends behind the nearer ones with
filled colour so a camera move does not open holes), layers.jpg, and parallax.mp4 when `parallax` is set.
Metrics: flicker before and after the temporal filter, layer thresholds and shares, timings, GPU memory peak.

Parallax moves (one frame, a few seconds): push (dolly in: near layers grow faster), pan (everything slides, near
layers further), orbit (the nearest layer stays put and the background swings past it). amount scales the move.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ...resources.packs import pins
from .. import backends as B
from .. import imgops as ops
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import Writer, extract, pick, strip
from ..workers import call

MODELS = {"small": "depth-anything/Depth-Anything-V2-Small-hf"}
REVISIONS = {"depth-anything/Depth-Anything-V2-Small-hf": "5426e4f0f36572d16453bbda7a8389317b1bef99"}
MOVES = ("push", "pan", "orbit")


def thresholds(d: np.ndarray, k: int, bins: int = 64) -> list[float]:
    """k-1 cut points that split the disparity histogram into k classes with the least spread inside each (Otsu,
    searched exhaustively for k up to 4)."""
    if k <= 1:
        return []
    hist, edges = np.histogram(np.asarray(d, np.float32).ravel(), bins=bins, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    centre = (edges[:-1] + edges[1:]) / 2
    w = np.concatenate([[0], np.cumsum(p)])
    mu = np.concatenate([[0], np.cumsum(p * centre)])

    def between(a, b):  # class of bins a..b-1
        ww = w[b] - w[a]
        return 0.0 if ww <= 0 else (mu[b] - mu[a]) ** 2 / ww

    import itertools

    scored = []
    for c in itertools.combinations(range(1, bins), k - 1):
        b = (0, *c, bins)
        scored.append((sum(between(b[i], b[i + 1]) for i in range(k)), c))
    best = max(v for v, _ in scored)
    ties = np.array([c for v, c in scored if v >= best - 1e-9])  # an empty gap gives many equal cuts: take the middle
    cut = [int(round(x)) for x in np.median(ties, axis=0)]
    return [float(edges[i]) for i in cut]


def snap(rgb: np.ndarray, d: np.ndarray, r: int = 8, eps: float = 1e-3) -> np.ndarray:
    """The depth map with its edges pulled onto the picture's outlines (guided filter, luma guide). The model's map
    is about half the output size and soft at object edges; without this an object's edge pixels get in-between
    depths and smear when the layers move."""
    if r <= 0:
        return d
    return np.clip(ops.guided(ops.luma(rgb) / 255.0, d, r, eps), 0, 1)


def split_layers(rgb: np.ndarray, d: np.ndarray, cuts: list[float], feather: float = 1.5, margin: int = 48, seam: float = 0.08,
                 slope: float = 0.012) -> list[np.ndarray]:
    """RGBA float layers, far to near. Each layer's own pixels are opaque (soft edge of `feather` px); it also extends
    `margin` px into the area the nearer layers cover, and the farthest layer covers everything, so moving the layers
    apart reveals plausible colour instead of holes. In that extension the colour is the real picture where the
    nearer pixel is within `seam` of the cut and the depth around it changes by less than `slope` a pixel (one surface
    running across the cut: an arm, a counter top, so the seam does not show), and filled from the layer's own pixels
    everywhere else (behind an object's outline, so no ghost of the object is left behind when it moves)."""
    rgb = np.asarray(rgb, np.float32)
    k = len(cuts) + 1
    idx = np.digitize(d, cuts)  # 0 = far
    ds = ops.gauss(d, 1.5)
    grad = np.maximum(np.abs(np.diff(ds, axis=1, append=ds[:, -1:])), np.abs(np.diff(ds, axis=0, append=ds[-1:])))
    smooth = ops.box((grad < slope).astype(np.float32), 3) > 0.999  # no depth step anywhere within 3 px
    # behind[p]: for a pixel of layer m, the farther layer j < m whose own pixels are nearest to it in the picture
    # (staged dilations, ties to the nearer layer). A layer extends only under the pixels it is behind, so a hand
    # over the sink leaves the sink, not a hand-shaped patch of arm, when it moves away.
    steps = [r for r in (2, 4, 8, 16, 32, 64, 128) if r < margin] + [margin]
    dist = np.full((k,) + d.shape, np.inf, np.float32)
    for j in range(k):
        own_j = idx == j
        for r in reversed(steps):
            dist[j][ops.dilate(own_j, r)] = r
        dist[j][own_j] = 0
    behind = np.full(d.shape, -1, np.int32)
    best = np.full(d.shape, np.inf, np.float32)
    for j in range(k):
        better = (idx > j) & (dist[j] <= best)
        behind[better] = j
        best[better] = dist[j][better]
    out = []
    for i in range(k):
        own = idx == i
        nearer = idx > i
        if i == 0:
            area = np.ones_like(own)
        else:
            area = own | ((behind == i) & nearer & ops.dilate(own, margin))
            area = ops.dilate(area, 1)  # a pixel of overlap with the layer behind, so seams never show the back colour
        col = ops.fill(rgb, own) if own.any() else rgb
        if i < k - 1:
            cont = nearer & smooth & (np.abs(d - cuts[i]) < seam)  # just across the cut on a smooth surface: keep the real colour
            col = np.where(cont[..., None], rgb, col)
        a = np.ones(own.shape, np.float32) if i == 0 else np.maximum(ops.gauss(area.astype(np.float32), feather), ops.gauss(own.astype(np.float32), feather))
        out.append(np.concatenate([np.where(own[..., None], rgb, col), a[..., None]], axis=2))
    return out


def layer_depths(d: np.ndarray, cuts: list[float]) -> list[float]:
    idx = np.digitize(d, cuts)
    return [float(np.median(d[idx == i])) if (idx == i).any() else (cuts[i - 1] if i else 0.0) for i in range(len(cuts) + 1)]


def ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def move_at(move: str, u: float, depth, focus: float, amount: float, w: int):
    """(scale, x shift in px) at this disparity (a number or a per-pixel map), at progress u (0..1) of the move."""
    e = ease(u)
    if move == "push":
        return 1.0 + amount * 0.10 * e * (0.25 + depth), 0.0 * depth
    if move == "pan":
        return 1.0 + 0.0 * depth, amount * 0.05 * w * (e - 0.5) * 2 * (0.2 + depth)
    return 1.0 + amount * 0.015 * e + 0.0 * depth, amount * 0.06 * w * (e - 0.5) * 2 * (depth - focus)  # orbit


def sample(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Bilinear lookup of img (h, w, c) at float coordinates; outside the frame is transparent black."""
    h, w = img.shape[:2]
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    out = np.zeros(sx.shape + (img.shape[2],), np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            ok = ((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h))[..., None]
            out += np.where(ok, img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)], 0) * wx * wy
    return out


def place(layer: np.ndarray, d: np.ndarray, move: str, u: float, focus: float, amount: float, zoom: float) -> np.ndarray:
    """A layer moved per pixel by its own depth (scale about the centre and a sideways shift), premultiplied out.
    Moving each pixel by its own depth keeps a slanted surface (a counter top, an arm) in one piece instead of
    tearing it where the layer cuts run across it."""
    h, w = layer.shape[:2]
    s, dx = move_at(move, u, d, focus, amount, w)
    s = s * zoom
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    pm = np.concatenate([layer[..., :3] * layer[..., 3:4], layer[..., 3:4]], axis=2)
    return sample(pm, (xx - cx - dx) / s + cx, (yy - cy) / s + cy)


def render_parallax(layers: list[np.ndarray], ldepth: list[np.ndarray], depths: list[float], move: str, amount: float, n: int, w: int, h: int, zoom: float):
    focus = depths[-1]
    for t in range(n):
        u = t / max(n - 1, 1)
        acc = np.zeros((h, w, 3), np.float32)
        for lay, dmap in zip(layers, ldepth, strict=True):
            p = place(lay, dmap, move, u, focus, amount, zoom)
            acc = p[..., :3] + acc * (1 - p[..., 3:4])
        yield acc.clip(0, 255).astype(np.uint8)


def layer_depth_maps(d: np.ndarray, cuts: list[float]) -> list[np.ndarray]:
    """Per layer, the disparity of its own pixels, carried (filled) into the area it extends over."""
    idx = np.digitize(d, cuts)
    return [ops.fill(d[..., None], idx == i)[..., 0] if (idx == i).any() else np.full(d.shape, float(cuts[i - 1] if i else 0.0), np.float32)
            for i in range(len(cuts) + 1)]


def overscan(depths: list[float], move: str, amount: float, w: int) -> float:
    """The zoom that keeps the farthest layer covering the frame at the far ends of the move."""
    focus = depths[-1]
    worst = max(abs(float(move_at(move, u, d, focus, amount, w)[1])) for u in (0.0, 1.0) for d in (0.0, 1.0, *depths))
    return 1.0 + 2 * worst / w + 0.01


@register
class Depth(Capability):
    name = "depth"
    version = "1.0"
    summary = "Depth per frame (Depth Anything V2 Small, temporally aligned and filtered), far-to-near layer split, 2.5D parallax move"
    defaults = {"start": 0.0, "end": None, "fps": 30, "width": 1080, "height": 1920, "model": "small", "temporal": 0.6, "batch": 4,
                "layers": 3, "layer_frame": 0, "feather": 1.5, "margin": 48, "snap": 8, "parallax": None, "strip": 4}
    backends = B.ML_LOCAL

    def check(self, p):
        if p["model"] not in MODELS:
            raise CapabilityError(f"depth: model must be one of {', '.join(MODELS)} (the larger Depth Anything sizes are non-commercial)")
        if not 1 <= int(p["fps"]) <= 60:
            raise CapabilityError("depth: fps must be 1 to 60")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("depth: end must be after start")
        if not (16 <= int(p["width"]) <= 4096 and 16 <= int(p["height"]) <= 4096):
            raise CapabilityError("depth: width and height must be 16 to 4096")
        for k, lo, hi in (("temporal", 0.0, 0.95), ("batch", 1, 32), ("layers", 0, 4), ("layer_frame", 0, 100000), ("feather", 0, 20), ("margin", 0, 400), ("snap", 0, 64), ("strip", 0, 12)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"depth: {k} must be {lo} to {hi}")
        px = p["parallax"]
        if px is not None:
            if not isinstance(px, dict) or px.get("move", "orbit") not in MOVES:
                raise CapabilityError(f"depth: parallax is {{'move': one of {', '.join(MOVES)}, 'frame', 'seconds', 'amount'}}")
            if not 0.5 <= float(px.get("seconds", 3)) <= 20 or not 0 < float(px.get("amount", 1)) <= 4:
                raise CapabilityError("depth: parallax seconds must be 0.5 to 20 and amount above 0, at most 4")
            if int(p["layers"]) < 2:
                raise CapabilityError("depth: parallax needs layers of 2 or more")

    def models(self, backend, params):
        return [MODELS[params["model"]]]

    def execute(self, inputs, params, backend, work):
        w, h, fps = int(params["width"]), int(params["height"]), int(params["fps"])
        frames = extract(inputs["src"], float(params["start"]), params["end"], fps, w, h, work / "frames", "depth")
        n = len(frames)
        mid = MODELS[params["model"]]
        rev = pins(REVISIONS)[mid]
        job = {"frames": [f.relative_to(work).as_posix() for f in frames], "model": mid, "revision": rev, "device": backend.device,
               "batch": int(params["batch"]), "temporal": float(params["temporal"]), "out": "depth.npz"}
        st = call("depth", "depth_da2.py", job, work, {mid: rev})
        z = np.load(work / "depth.npz")
        disp = z["disparity"]
        files = {"depth": work / "depth.npz", "stats": work / "stats.json", "log": work / "worker.log"}
        with Writer(work / "depth.mp4", w, h, fps, "gray") as wr:
            for t in range(n):
                wr.write((ops.resize(disp[t].astype(np.float32), w, h) * 255 + 0.5).clip(0, 255).astype(np.uint8))
        files["depth_video"] = work / "depth.mp4"
        if params["strip"]:
            rows = []
            for i in pick(n, int(params["strip"])):
                rows.append([np.asarray(Image.open(frames[i]).convert("RGB")), ops.colormap(ops.resize(disp[i].astype(np.float32), w, h))])
            files["strip"] = strip([list(c) for c in zip(*rows, strict=True)], work / "strip.jpg", tw=240, labels=None)
        m = {"frames": n, "size": st.get("size"), "flicker_raw": round(float(np.mean(z["raw_flicker"][1:])) if n > 1 else 0.0, 5),
             "flicker": round(float(np.mean(z["flicker"][1:])) if n > 1 else 0.0, 5),
             **{k: st[k] for k in ("device", "torch", "load_model_s", "infer_s", "total_s", "fps_processed", "peak_gpu_mb") if k in st}}
        k = int(params["layers"])
        if k >= 2:
            px = params["parallax"] or {}
            fi = min(int(px.get("frame", params["layer_frame"])), n - 1)
            rgb = np.asarray(Image.open(frames[fi]).convert("RGB"), np.float32)
            d = snap(rgb, ops.resize(disp[fi].astype(np.float32), w, h), int(params["snap"]))
            cuts = thresholds(d, k)
            layers = split_layers(rgb, d, cuts, float(params["feather"]), int(params["margin"]))
            ldir = work / "layers"
            ldir.mkdir()
            for i, lay in enumerate(layers):
                Image.fromarray(np.concatenate([lay[..., :3], lay[..., 3:4] * 255], axis=2).clip(0, 255).astype(np.uint8), "RGBA").save(ldir / f"L{i + 1}.png")
            idx = np.digitize(d, cuts)
            m.update({"layer_frame": fi, "layer_cuts": [round(c, 3) for c in cuts], "layer_shares": [round(float((idx == i).mean()), 3) for i in range(k)]})
            from .composite import checker

            views = [rgb.astype(np.uint8)] + [(lay[..., :3] * lay[..., 3:4] + checker(w, h) * (1 - lay[..., 3:4])).astype(np.uint8) for lay in layers]
            files["layers"] = ldir
            files["layers_sheet"] = strip([views], work / "layers.jpg", tw=200, labels=["frame"] + [f"L{i + 1}" for i in range(k)])
            if params["parallax"]:
                move, amount = px.get("move", "orbit"), float(px.get("amount", 1.0))
                nn = max(2, round(float(px.get("seconds", 3.0)) * fps))
                depths = layer_depths(d, cuts)
                zoom = overscan(depths, move, amount, w)
                with Writer(work / "parallax.mp4", w, h, fps) as wr:
                    for im in render_parallax(layers, layer_depth_maps(d, cuts), depths, move, amount, nn, w, h, zoom):
                        wr.write(im)
                files["parallax"] = work / "parallax.mp4"
                m.update({"parallax_frames": nn, "parallax_move": move, "parallax_zoom": round(zoom, 4)})
        (work / "depth.json").write_text(json.dumps({"fps": fps, "size": [w, h], "start": float(params["start"]), "frames": n,
                                                      "model": mid, "near": 1.0, "far": 0.0}), encoding="utf-8")
        files["summary"] = work / "depth.json"
        notes = []
        if n > 2 and m["flicker"] > 0.03:
            notes.append(f"depth flickers ({m['flicker']:.3f} mean change per frame): raise temporal, or check for cuts in the range")
        return Output(files=files, metrics=m, qc={"ok": not notes, "notes": notes})


def load_disparity(path: Path) -> np.ndarray:
    return np.load(path)["disparity"]
