"""composite: a layer stack over a plate, with alpha and blend modes, light wrap, edge despill, shading from the
plate, and grain and sharpness matched to the plate. Our own code (numpy and Pillow), no model.

    run("composite", {"plate": shot, "l1": "pinned.mov", "holdout": "cutout.mov", "depth": "depth.npz"},
        {"start": 3, "end": 5, "layers": [{"src": "l1", "shade": 0.6, "grain": True, "sharpness": True},
                                          {"text": "GLOW", "y": 520, "behind": True, "z": 0.55}]})

Inputs: plate (the background shot; a cleanplate output works), optional l1 to l4 (videos with alpha, for example
matte's cutout.mov or track's pinned.mov and callout.mov, or stills), holdout (a matte: matte's cutout.mov, whose
alpha is used, or a mask video, whose luma is used), depth (depth.npz from depth).

The plate is taken as matte, track and depth take their frames (start, end, fps, width, height, cover crop); layer
videos are read from their own first frame at the same rate and size. So a matte, a pin and a depth map made with the
same start, end and fps as the composite line up frame for frame.

Layers, bottom to top, each {"src": "l1"} or {"text": "...", ...}, with:
  blend      normal, multiply, screen, add, overlay, soft_light, lighten, darken; opacity 0..1
  in, out, fade        seconds into the composite the layer shows, and its fade in and out
  behind     true: the layer goes behind the holdout (the subject's soft matte edge cuts it)
  z          a depth plane 0 (far) .. 1 (near): the layer is hidden wherever the scene is nearer than z, with a soft
             step of z_soft. With behind as well, only the matted parts that are nearer than z cover the layer (the
             bottle in front of the text, the woman behind it)
  light_wrap 0..1 the plate's light spilling over the layer's edge (wrap_radius px)
  despill    0..1 edge decontamination: semi-transparent edge pixels take the colour of the layer's solid interior,
             so a fringe of the old background does not show over the new one
  relight    0..2 the original surface's light on the layer: the plate's luma, opened by relight_detail px so an
             old label's text does not print, divided by its blur (relight_radius px) inside the layer and multiplied
             on; highlights 0..2 screens the gloss above that blur back on top
  levels     true: the layer's black and white land on the plate's black and white under it (2nd and 99.7th
             percentiles per channel, smoothed over time): contrast, white balance and colour cast of the print
  match_under  true: grain and edge softness are measured on the plate under the layer (the print it replaces),
             not the whole frame
  shade      0..2 the plate's light and shadow under the layer applied to it (an insert on a bottle picks up its
             highlights and falloff); shade_radius (px) blurs that light first, so detail under the layer (the old
             label's text) does not print through
  grain, sharpness     true: the layer's grain and edge softness are measured and matched to the plate (a layer
             is only softened, never sharpened)
  text layers: text, font (a typekit role: display, condensed, serif_bold ...), size, color, x, y, anchor (Pillow
  anchor, "mm" = centre), tracking (px between letters), stroke, stroke_color

Outputs: composite.mp4 (H.264), composite.mov (ProRes 422 HQ, when master is true), strip.jpg (plate over
composite, four frames), qc_sheet.jpg (plate, composite, layer coverage, edge zoom), qc.mp4 (plate | composite).
Metrics: grain (robust spread of the fine detail in flat areas) and edge sigma (the blur, in px, that makes a clean
step edge as soft as the strongest edges) of the plate and of each matched layer, before and after; frames.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ...media import typekit
from .. import backends as B
from .. import imgops as ops
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import Layer, Writer, extract, pick, strip, to_alpha

SLOTS = ("l1", "l2", "l3", "l4")
BLENDS = ("normal", "multiply", "screen", "add", "overlay", "soft_light", "lighten", "darken")
LAYER = {"src": None, "text": None, "blend": "normal", "opacity": 1.0, "in": 0.0, "out": None, "fade": 0.0,
         "behind": False, "z": None, "z_soft": 0.04, "light_wrap": 0.0, "wrap_radius": 24, "despill": 0.0, "shade": 0.0, "shade_radius": 2.0,
         "relight": 0.0, "relight_detail": 5, "relight_radius": 30, "highlights": 0.0, "levels": False, "match_under": False,
         "grain": False, "sharpness": False,
         "font": "display", "size": 200, "color": [255, 255, 255], "x": 540, "y": 700, "anchor": "mm", "tracking": 0,
         "stroke": 0, "stroke_color": [0, 0, 0]}


def checker(w: int, h: int, cell: int = 40) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((xx // cell + yy // cell) % 2)[..., None] == 0, 205.0, 150.0).astype(np.float32).repeat(3, 2)


def blend(mode: str, b: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Blend colour (0..1) of layer f over base b, before alpha."""
    if mode == "normal":
        return f
    if mode == "multiply":
        return b * f
    if mode == "screen":
        return 1 - (1 - b) * (1 - f)
    if mode == "add":
        return np.minimum(b + f, 1.0)
    if mode == "overlay":
        return np.where(b < 0.5, 2 * b * f, 1 - 2 * (1 - b) * (1 - f))
    if mode == "soft_light":
        return (1 - 2 * f) * b * b + 2 * f * b  # pegtop
    if mode == "lighten":
        return np.maximum(b, f)
    if mode == "darken":
        return np.minimum(b, f)
    raise CapabilityError(f"composite: unknown blend {mode}")


def over(base: np.ndarray, rgb: np.ndarray, a: np.ndarray, mode: str = "normal") -> np.ndarray:
    """Straight colour rgb with alpha a over base (all 0..1)."""
    a = a[..., None]
    return base * (1 - a) + blend(mode, base, rgb) * a


def light_wrap(rgb: np.ndarray, a: np.ndarray, base: np.ndarray, strength: float, radius: int) -> np.ndarray:
    """The background's light bleeding over the inside of the layer's edge (screened in, strongest at the edge)."""
    if strength <= 0:
        return rgb
    sig = max(1.0, radius / 2)
    band = a * (1 - ops.gauss(a, sig))  # inside the layer, near its edge
    light = ops.gauss(base, sig)
    k = np.clip(band * 2 * strength, 0, 1)[..., None]
    return rgb + (1 - (1 - rgb) * (1 - light) - rgb) * k


def despill_edges(rgb: np.ndarray, a: np.ndarray, strength: float) -> np.ndarray:
    """Edge decontamination: the colour of the solid interior pushed out into the soft edge, weighted by transparency."""
    if strength <= 0:
        return rgb
    solid = ops.erode(a > 0.97, 1)
    if not solid.any():
        return rgb
    h, w = a.shape
    hs, ws = max(1, h // 2), max(1, w // 2)
    filled = ops.resize(ops.fill(ops.resize(rgb, ws, hs), ops.resize(solid.astype(np.float32), ws, hs) > 0.99), w, h)
    k = (strength * np.clip((1 - a) * 2, 0, 1) * (a > 0.002))[..., None]
    return rgb * (1 - k) + filled * k


def shade_from(rgb: np.ndarray, a: np.ndarray, plate: np.ndarray, amount: float, radius: float = 2.0) -> np.ndarray:
    """Multiply the layer by the plate's light under it, relative to its mean there (Mocha-style illumination).
    radius (px) blurs the plate's light first: raise it when the plate has detail under the layer (an old label's
    text) so only the falloff and highlights carry over, not the detail."""
    if amount <= 0:
        return rgb
    under = a > 0.5
    if not under.any():
        return rgb
    L = ops.gauss(ops.luma(plate), max(float(radius), 0.5))
    g = np.clip((L / max(float(L[under].mean()), 1e-4)) ** amount, 0.25, 2.5)
    return np.clip(rgb * g[..., None], 0, 1)


def opened(lum: np.ndarray, detail: int) -> np.ndarray:
    """Grey opening (min then max filter of 2 x detail + 1 px): thin bright strokes (an old label's text) go, broad
    light (gloss, falloff) stays."""
    if detail <= 0:
        return lum
    k = 2 * int(detail) + 1
    im = Image.fromarray((np.clip(lum, 0, 1) * 255).astype(np.uint8))
    out = np.asarray(im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k)), np.float32) / 255.0
    return ops.gauss(out, detail / 2)  # the square filter's blocky corners smoothed away


def relight(rgb: np.ndarray, a: np.ndarray, plate: np.ndarray, amount: float, detail: int, radius: float, highlights: float):
    """The original surface's light carried onto the layer: shading = the plate's luma (opened, so the old text does
    not print) divided by its blur inside the layer (normalised, so the surroundings do not darken the rim), raised
    to `amount` and multiplied on; then the bright gloss above that blur screened back on top (highlights)."""
    if amount <= 0 and highlights <= 0:
        return rgb
    lum = opened(ops.luma(plate) / 255.0, detail)
    w = (a > 0.5).astype(np.float32)
    base = ops.gauss(lum * w, radius) / np.maximum(ops.gauss(w, radius), 1e-4)
    out = rgb
    if amount > 0:
        g = np.clip(lum / np.maximum(base, 1e-3), 0.4, 2.0) ** amount
        out = np.clip(out * g[..., None], 0, 1)
    if highlights > 0:
        hl = np.clip((lum - base) * highlights * 2.0, 0, 1)[..., None]
        out = 1 - (1 - out) * (1 - hl)
    return out


def levels(rgb: np.ndarray, a: np.ndarray, plate: np.ndarray, prev=None, keep: float = 0.8):
    """Black and white points (per channel) of the plate under the layer: its 2nd and 99.7th percentiles. The
    layer's 0 and 1 map onto them (contrast, white balance and colour cast of the original print). prev smooths the
    points over time. Returns (rgb, (black, white))."""
    sel = ops.erode(a > 0.6, 2)
    if sel.sum() < 200:
        return rgb, prev
    px = plate[sel] / 255.0
    bw = (np.percentile(px, 2, axis=0), np.percentile(px, 99.7, axis=0))
    if prev is not None:
        bw = (keep * prev[0] + (1 - keep) * bw[0], keep * prev[1] + (1 - keep) * bw[1])
    black, white = bw
    return np.clip(black + rgb * np.maximum(white - black, 0.05), 0, 1), bw


def grain_level(rgb: np.ndarray, mask: np.ndarray | None = None, flat_share: float = 0.3) -> float:
    """Grain: the robust spread (1.4826 x median absolute deviation) of the fine detail (luma minus its 1.5 px blur)
    in the flattest 30% of the pixels, so edges and texture do not count as grain."""
    y = ops.luma(rgb)
    b = ops.gauss(y, 1.5)
    hp = y - b
    flat = np.abs(b - ops.gauss(y, 4.0))
    sel = np.ones(y.shape, bool) if mask is None else mask
    if sel.sum() < 64:
        return 0.0
    pick_ = sel & (flat <= np.quantile(flat[sel], flat_share)) if flat_share < 1 else sel
    if pick_.sum() < 32:
        return 0.0
    v = hp[pick_]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def sharpness(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Edge crispness: fine detail over mid detail summed around the strongest edges (wherever the mid detail is at
    least 30% of its 99.9th percentile, widened 4 px so the edge centres count). A crisp edge scores high, a soft one
    low; edge_sigma() turns it into a blur size that compares across pictures."""
    y = ops.luma(rgb)
    b1, b4 = ops.gauss_fine(y, 1.0), ops.gauss_fine(y, 3.0)
    sel = np.ones(y.shape, bool) if mask is None else mask
    if sel.sum() < 64:
        return 0.0
    mid = np.abs(b1 - b4)
    top = float(np.quantile(mid[sel], 0.999))
    if top <= 1e-4:
        return 0.0
    near = sel & ops.dilate(mid >= 0.3 * top, 4)
    return float(np.abs(y - b1)[near].sum() / max(mid[near].sum(), 1e-6))


def edge_view(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A layer over mid grey and the area around its edges and inside it: what its sharpness is measured on (a text
    layer's sharpness is all in its outline)."""
    a = rgba[..., 3]
    rgb = rgba[..., :3] * a[..., None] + 0.5 * (1 - a[..., None])
    return rgb, ops.dilate(a > 0.5, 3)


SIGMAS = np.round(np.arange(0.0, 4.01, 0.1), 2)


def _edge_lut() -> np.ndarray:
    step = np.zeros((48, 96, 3), np.float32)
    step[:, 48:] = 1.0
    return np.array([sharpness(ops.gauss_fine(step, s)) for s in SIGMAS])


EDGE_LUT = None


def edge_sigma(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """The blur (Gaussian sigma, px) that makes a clean step edge as soft as this picture's strongest edges."""
    global EDGE_LUT
    if EDGE_LUT is None:
        EDGE_LUT = _edge_lut()
    v = sharpness(rgb, mask)
    lut = EDGE_LUT  # falls as sigma grows
    if v >= lut[0]:
        return 0.0
    if v <= lut[-1]:
        return float(SIGMAS[-1])
    return float(np.interp(-v, -lut, SIGMAS))


def soften(rgb: np.ndarray, s: float) -> np.ndarray:
    """A Gaussian blur of sigma s (0 = none)."""
    return ops.gauss_fine(rgb, s) if s > 0.05 else rgb


def match_sharpness(rgb: np.ndarray, mask: np.ndarray, plate_sigma: float) -> tuple[float, float, float]:
    """(blur, layer sigma before, after): the blur that brings the layer's edges to the plate's softness. A layer is
    only ever softened, never sharpened (sharpening a clean graphic only adds halos)."""
    before = edge_sigma(rgb, mask)
    add = float(np.sqrt(max(plate_sigma ** 2 - before ** 2, 0.0)))
    add = round(add, 2)
    after = edge_sigma(soften(rgb, add), mask) if add > 0 else before
    return add, before, after


def grain_field(h: int, w: int, std: float, seed: int) -> np.ndarray:
    """Film-like grain: mostly luma (shared by the channels), a little colour, slightly soft."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((h, w, 1)).astype(np.float32) + 0.3 * rng.standard_normal((h, w, 3)).astype(np.float32)
    g = ops.gauss(g, 0.6)
    return g * (std / max(float(g.std()), 1e-6))


def text_layer(spec: dict, w: int, h: int) -> np.ndarray:
    """A text layer as straight RGBA float (0..1 colour, alpha)."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = typekit.font(spec["font"], int(spec["size"]))
    col = tuple(int(c) for c in spec["color"]) + (255,)
    kw = {"font": f, "fill": col}
    if int(spec["stroke"]):
        kw.update(stroke_width=int(spec["stroke"]), stroke_fill=tuple(int(c) for c in spec["stroke_color"]) + (255,))
    text, tr = str(spec["text"]), float(spec["tracking"])
    if tr:
        widths = [typekit.tw(c, f) for c in text]
        total = sum(widths) + tr * (len(text) - 1)
        anchor = spec["anchor"]
        x = float(spec["x"]) - (total / 2 if anchor[0] == "m" else total if anchor[0] == "r" else 0)
        for c, cw in zip(text, widths, strict=True):
            d.text((x, float(spec["y"])), c, anchor="l" + anchor[1], **kw)
            x += cw + tr
    else:
        d.text((float(spec["x"]), float(spec["y"])), text, anchor=spec["anchor"], **kw)
    a = np.asarray(im, np.float32) / 255.0
    return a


def fade_at(t: float, spec: dict) -> float:
    t0, t1, f = float(spec["in"]), spec["out"], float(spec["fade"])
    if t < t0 or (t1 is not None and t >= float(t1)):
        return 0.0
    k = 1.0
    if f > 0:
        k = min(k, (t - t0) / f)
        if t1 is not None:
            k = min(k, (float(t1) - t) / f)
    return float(np.clip(k, 0, 1))


@register
class Composite(Capability):
    name = "composite"
    version = "1.0"
    summary = "Layer stack over a plate: alpha and blend modes, holdout and depth planes, light wrap, edge despill, shading, grain and sharpness match"
    inputs = ("plate",)
    optional = (*SLOTS, "holdout", "depth")
    defaults = {"start": 0.0, "end": None, "fps": 30, "width": 1080, "height": 1920, "layers": [], "match_frames": 3, "seed": 7,
                "master": False, "strip": 4}
    backends = (B.LOCAL,)

    def check(self, p):
        if not isinstance(p["layers"], list) or not p["layers"]:
            raise CapabilityError("composite: layers is a non-empty list")
        for i, lay in enumerate(p["layers"]):
            if not isinstance(lay, dict):
                raise CapabilityError(f"composite: layer {i} is not an object")
            bad = sorted(set(lay) - set(LAYER))
            if bad:
                raise CapabilityError(f"composite: layer {i} has unknown key(s) {', '.join(bad)}")
            if (lay.get("src") is None) == (lay.get("text") is None):
                raise CapabilityError(f"composite: layer {i} needs exactly one of src (an input slot) or text")
            if lay.get("src") is not None and lay["src"] not in SLOTS:
                raise CapabilityError(f"composite: layer {i} src must be one of {', '.join(SLOTS)}")
            if lay.get("blend", "normal") not in BLENDS:
                raise CapabilityError(f"composite: layer {i} blend must be one of {', '.join(BLENDS)}")
            for k, lo, hi in (("opacity", 0, 1), ("light_wrap", 0, 1), ("despill", 0, 1), ("shade", 0, 2), ("shade_radius", 0, 200), ("relight", 0, 2), ("relight_detail", 0, 30), ("relight_radius", 1, 200), ("highlights", 0, 2), ("z_soft", 0.001, 0.5), ("wrap_radius", 1, 200)):
                if k in lay and not lo <= float(lay[k]) <= hi:
                    raise CapabilityError(f"composite: layer {i} {k} must be {lo} to {hi}")
            if lay.get("z") is not None and not 0 <= float(lay["z"]) <= 1:
                raise CapabilityError(f"composite: layer {i} z must be 0 (far) to 1 (near)")
        if not 1 <= int(p["fps"]) <= 60:
            raise CapabilityError("composite: fps must be 1 to 60")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("composite: end must be after start")
        if not (16 <= int(p["width"]) <= 4096 and 16 <= int(p["height"]) <= 4096):
            raise CapabilityError("composite: width and height must be 16 to 4096")

    def models(self, backend, params):
        return ["luigi/composite"]

    def execute(self, inputs, params, backend, work):
        w, h, fps = int(params["width"]), int(params["height"]), int(params["fps"])
        specs = [{**LAYER, **lay} for lay in params["layers"]]
        for i, s in enumerate(specs):
            if s["src"] is not None and s["src"] not in inputs:
                raise CapabilityError(f"composite: layer {i} uses {s['src']}, which was not given as an input")
            if s["behind"] and "holdout" not in inputs:
                raise CapabilityError(f"composite: layer {i} is behind the subject but there is no holdout input")
            if s["z"] is not None and "depth" not in inputs:
                raise CapabilityError(f"composite: layer {i} has a depth plane z but there is no depth input")
        frames = extract(inputs["plate"], float(params["start"]), params["end"], fps, w, h, work / "frames", "composite")
        n = len(frames)
        srcs = {s: Layer(inputs[s], w, h, fps) for s in SLOTS if s in inputs}
        hold = Layer(inputs["holdout"], w, h, fps) if "holdout" in inputs else None
        disp = np.load(inputs["depth"])["disparity"] if "depth" in inputs else None
        texts = {i: text_layer(s, w, h) for i, s in enumerate(specs) if s["text"] is not None}
        try:
            match = self.calibrate(specs, frames, srcs, texts, params, w, h)
            files, m = self.render(specs, frames, srcs, texts, hold, disp, match, params, work, w, h, fps)
        finally:
            for s in list(srcs.values()) + ([hold] if hold else []):
                s.close()
        m.update({"frames": n, "layers": len(specs)})
        for i, mm in match.items():
            for k, v in mm.items():
                if k != "grain_add":
                    m[f"layer{i}_{k}"] = round(float(v), 5)
        if match:
            m["plate_grain"] = round(next(iter(match.values()))["plate_grain"], 5)
            m["plate_edge_sigma"] = round(next(iter(match.values()))["plate_edge_sigma"], 3)
        if disp is not None and len(disp) < n:
            notes = [f"depth has {len(disp)} frames for a {n}-frame composite (the last depth frame is held)"]
        else:
            notes = []
        return Output(files=files, metrics=m, qc={"ok": not notes, "notes": notes})

    def calibrate(self, specs, frames, srcs, texts, params, w, h) -> dict:
        """Grain and sharpness of the plate and of each layer that asks for a match, over a few sample frames."""
        want = [i for i, s in enumerate(specs) if s["grain"] or s["sharpness"]]
        if not want:
            return {}
        idx = pick(len(frames), int(params["match_frames"]))
        plates = [np.asarray(Image.open(frames[i]).convert("RGB"), np.float32) / 255 for i in idx]
        pg = float(np.mean([grain_level(p) for p in plates]))
        ps = float(np.mean([edge_sigma(p) for p in plates]))
        out = {}
        # layer frames for the sample: stills and text are fixed; videos are measured on their first frame (the
        # stream is read in order, so later samples would skip frames the render needs)
        for i in want:
            s = specs[i]
            rgba = texts[i] if i in texts else srcs[s["src"]].frame(0).astype(np.float32) / 255
            rgb, a = rgba[..., :3], rgba[..., 3]
            mm = {"plate_grain": pg, "plate_edge_sigma": ps}
            if s["match_under"] and (a > 0.5).sum() > 400:  # the plate measured only where the layer goes (the print it replaces)
                p0 = np.asarray(Image.open(frames[0]).convert("RGB"), np.float32) / 255
                region = ops.dilate(a > 0.5, 2)
                mm = {"plate_grain": grain_level(p0, region), "plate_edge_sigma": edge_sigma(p0, region), "measured_under": 1}
            if s["sharpness"]:
                view, emask = edge_view(rgba)
                sv, before, after = match_sharpness(view, emask, mm["plate_edge_sigma"])
                mm.update(blur=sv, edge_sigma_before=before, edge_sigma_after=after)
                rgb = soften(rgb, sv)
            if s["grain"]:
                mask = ops.erode(a > 0.9, 2)
                lg = grain_level(rgb, mask)
                add = float(np.sqrt(max(mm["plate_grain"] ** 2 - lg * lg, 0.0)))
                if add > 0:  # the field's std is not what grain_level reads (it is blurred and high-passed): calibrate
                    probe = grain_field(256, 256, 1.0, 1)
                    add /= max(grain_level(np.full((256, 256, 3), 0.5, np.float32) + probe), 1e-6)
                # after = the layer's own grain plus the added field's, read the same way on a flat grey (reading it on
                # the layer itself mixes in the layer's texture, a small motion-blurred insert most of all)
                added = grain_level(np.full((256, 256, 3), 0.5, np.float32) + grain_field(256, 256, add, 2)) if add > 0 else 0.0
                mm.update(grain_before=lg, grain_add=add, grain_after=float(np.hypot(lg, added)))
            out[i] = mm
        return out

    def render(self, specs, frames, srcs, texts, hold, disp, match, params, work, w, h, fps):
        n = len(frames)
        strip_idx = set(pick(n, int(params["strip"]))) if params["strip"] else set()
        samples = {}
        out_mp4 = work / "composite.mp4"
        writers = [Writer(out_mp4, w, h, fps), Writer(work / "qc.mp4", w, h // 2, fps)]
        if params["master"]:
            writers.append(Writer(work / "composite.mov", w, h, fps, "prores422"))
        seed = int(params["seed"])
        lv = {}
        try:
            for t, fp in enumerate(frames):
                plate = np.asarray(Image.open(fp).convert("RGB"), np.float32) / 255
                comp = plate.copy()
                coverage = np.zeros((h, w), np.float32)
                ho = to_alpha(hold.frame(t), hold.has_alpha) if hold is not None else None
                dd = ops.resize(disp[min(t, len(disp) - 1)].astype(np.float32), w, h) if disp is not None else None
                for i, s in enumerate(specs):
                    k = fade_at(t / fps, s)
                    if k <= 0:
                        continue
                    rgba = texts[i] if i in texts else srcs[s["src"]].frame(t).astype(np.float32) / 255
                    rgb, a = rgba[..., :3], rgba[..., 3] * float(s["opacity"]) * k
                    if not a.any():
                        continue
                    if i in match and match[i].get("blur", 0) > 0:
                        rgb = soften(rgb, match[i]["blur"])
                    rgb = despill_edges(rgb, a, float(s["despill"]))
                    if s["levels"]:
                        rgb, lv[i] = levels(rgb, a, plate * 255, lv.get(i))
                    rgb = shade_from(rgb, a, plate, float(s["shade"]), float(s["shade_radius"]))
                    rgb = relight(rgb, a, plate * 255, float(s["relight"]), int(s["relight_detail"]), float(s["relight_radius"]), float(s["highlights"]))
                    rgb = light_wrap(rgb, a, comp, float(s["light_wrap"]), int(s["wrap_radius"]))
                    if i in match and match[i].get("grain_add", 0) > 0:
                        rgb = np.clip(rgb + grain_field(h, w, match[i]["grain_add"], seed + 1000 * i + t), 0, 1)
                    occl = np.ones((h, w), np.float32) if (s["behind"] or s["z"] is not None) else None
                    if s["behind"]:
                        occl = occl * ho
                    if s["z"] is not None:
                        occl = occl * ops.smoothstep(float(s["z"]) - float(s["z_soft"]), float(s["z"]) + float(s["z_soft"]), dd)
                    if occl is not None:
                        a = a * (1 - occl)
                    comp = over(comp, rgb, a, s["blend"])
                    coverage = np.maximum(coverage, a)
                out8 = (comp * 255 + 0.5).clip(0, 255).astype(np.uint8)
                p8 = (plate * 255 + 0.5).clip(0, 255).astype(np.uint8)
                writers[0].write(out8)
                side = np.concatenate([np.asarray(Image.fromarray(p8).resize((w // 2, h // 2))), np.asarray(Image.fromarray(out8).resize((w // 2, h // 2)))], axis=1)
                writers[1].write(side)
                if len(writers) > 2:
                    writers[2].write(out8)
                if t in strip_idx:
                    samples[t] = (p8, out8, coverage)
            for wr in writers:
                wr.close()
        except BaseException:
            for wr in writers:
                wr.__exit__(RuntimeError, None, None)
            raise
        files = {"composite": out_mp4, "qc_video": work / "qc.mp4"}
        if params["master"]:
            files["master"] = work / "composite.mov"
        if samples:
            ts = sorted(samples)
            files["strip"] = strip([[samples[t][0] for t in ts], [samples[t][1] for t in ts]], work / "strip.jpg", tw=240)
            files["qc_sheet"] = self.qc_sheet(samples, work / "qc_sheet.jpg")
        return files, {}

    @staticmethod
    def qc_sheet(samples: dict, out: Path) -> Path:
        """Per sample frame: plate, composite, coverage of the layers (magenta over the composite), and a 3x zoom of
        the composite where the layer's edge is softest (fringes, wrap and grain show there)."""
        from .. import qc

        rows = []
        for t in sorted(samples):
            p8, c8, cov = samples[t]
            h, w = cov.shape
            tint = (c8.astype(np.float32) * (1 - 0.55 * cov[..., None]) + np.array([255, 0, 200], np.float32) * 0.55 * cov[..., None]).astype(np.uint8)
            x0, y0, x1, y1 = qc.edge_box(cov, max(64, w // 3))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            zw, zh = w / 3, h / 3  # a third of the frame, same shape as the frame
            zx = int(min(max(cx - zw / 2, 0), w - zw))
            zy = int(min(max(cy - zh / 2, 0), h - zh))
            zoom = np.asarray(Image.fromarray(c8[zy:zy + int(zh), zx:zx + int(zw)]).resize((w, h), Image.NEAREST))
            rows.append([p8, c8, tint, zoom])
        return strip(rows, out, tw=220, labels=["plate", "composite", "layer coverage", "edge zoom"])
