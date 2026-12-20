"""lift: the subject lifted off its background for a 2.5D move, the way a phone's photo widget or depth wallpaper
does it. Two clean layers instead of depth bands:

  subject     the matte's soft alpha (matte 1.0: tracker, then ViTMatte) and its foreground colour, so the edge
              follows the real outline (hair included) and never comes out wavy
  background  the frame with the subject removed: the matte grown by `grow` px (so no halo of the subject is left)
              and filled by LaMa (big-lama, Apache-2.0), so what the move uncovers is plausible background, not
              smeared colour

    m = run("matte", {"src": shot}, {"objects": [{"prompt": "woman"}], "start": 0, "end": 0.2})
    run("lift", {"src": shot, "matte": m.files["cutout"]}, {"start": 0, "move": "push", "seconds": 3})

The frame is taken at `start` seconds, cover-cropped to width x height like every P3 capability; `matte_frame` is
the frame of the matte video that belongs to it (0 when the matte was made from the same start). A depth map
(depth's depth.npz, same frame) is optional: with `depth_push` above 0 the background also gets a gentle push by
its own depth (near parts of the room grow a little faster than the far wall).

Moves (the subject and the background move by different amounts; the background is over-scanned so its edges
never show):
  push   dolly in: the subject grows from the bottom centre (where a person is cut by the frame), the background less
  orbit  the background swings sideways behind a nearly still subject (no sideways move at all when the subject
         runs off a side of the frame)
  pan    both slide the same way, the subject further
bg_blur (px, reached at the end of the move) softens the background as the subject comes forward.

Outputs: lift.mp4, subject.png (straight RGBA), background.png (filled), fill_mask.png, strip.jpg (frame, subject,
background, then the move), qc_sheet.jpg (the fill region outlined, and a 3x zoom of the subject's edge at the start and
end of the move). Metrics: filled share of the frame, inpaint time and GPU peak, the move's scales and shifts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ...resources.packs import checkpoint as active_checkpoint
from .. import backends as B
from .. import imgops as ops
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import Layer, Writer, extract, strip
from ..workers import call

MODEL = "advimman/big-lama"
CHECKPOINT = {"name": "big-lama.pt", "url": "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
              "sha256": "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"}
MOVES = ("push", "orbit", "pan")


def ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def move_at(move: str, u: float, amount: float, w: int) -> dict:
    """Scales and x shifts (px) of the subject and the background at progress u (0..1)."""
    e = ease(u)
    if move == "push":
        return {"s_sub": 1 + 0.07 * amount * e, "s_bg": 1 + 0.025 * amount * e, "x_sub": 0.0, "x_bg": 0.0}
    side = (e - 0.5) * 2
    if move == "orbit":
        return {"s_sub": 1 + 0.01 * amount * e, "s_bg": 1.0, "x_sub": 0.006 * w * amount * side, "x_bg": -0.035 * w * amount * side}
    return {"s_sub": 1.0, "s_bg": 1.0, "x_sub": 0.03 * w * amount * side, "x_bg": 0.012 * w * amount * side}  # pan


def overscan(move: str, amount: float, w: int) -> float:
    worst = max(abs(move_at(move, u, amount, w)["x_bg"]) for u in (0.0, 1.0))
    return 1.0 + 2 * worst / w + 0.005


def warp(img: np.ndarray, s, dx: float, cx: float, cy: float) -> np.ndarray:
    """img (h, w, c) scaled by s (a number or a per-pixel map) about (cx, cy) and shifted dx px; bilinear."""
    from .depth import sample

    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return sample(img, (xx - cx - dx) / s + cx, (yy - cy) / s + cy)


def touches_sides(alpha: np.ndarray) -> bool:
    """True when the subject runs off the left or right edge of the frame (an arm coming in from the side): it must
    not slide sideways then, or it would come away from the edge."""
    return bool(alpha[:, :2].max() > 0.5 or alpha[:, -2:].max() > 0.5)


def render(subject: np.ndarray, background: np.ndarray, params: dict, n: int, bg_depth: np.ndarray | None = None):
    """The move, frame by frame (uint8 RGB). subject is straight RGBA float (colour 0..255, alpha 0..1)."""
    h, w = background.shape[:2]
    pinned = touches_sides(subject[..., 3])
    move, amount = params["move"], float(params["amount"])
    z = overscan(move, amount, w)
    pm = np.concatenate([subject[..., :3] * subject[..., 3:4], subject[..., 3:4]], axis=2)
    push = float(params["depth_push"])
    for t in range(n):
        u = t / max(n - 1, 1)
        mv = move_at(move, u, amount, w)
        s_bg = mv["s_bg"] * z
        if bg_depth is not None and push > 0:
            s_bg = s_bg * (1 + 0.04 * push * ease(u) * (bg_depth - float(np.median(bg_depth))))
        bg = warp(background, s_bg, mv["x_bg"], w / 2, h / 2)
        blur = float(params["bg_blur"]) * ease(u)
        if blur >= 0.5:
            bg = ops.gauss(bg, blur)
        sub = warp(pm, mv["s_sub"], 0.0 if pinned else mv["x_sub"], w / 2, h)  # grows from the bottom centre
        out = sub[..., :3] + bg * (1 - sub[..., 3:4])
        yield out.clip(0, 255).astype(np.uint8)


@register
class Lift(Capability):
    name = "lift"
    version = "1.0"
    summary = "Subject lift for a 2.5D move: matte cut-out over a LaMa-filled background (push, orbit, pan), as in a phone photo widget"
    inputs = ("src", "matte")
    optional = ("depth",)
    defaults = {"start": 0.0, "matte_frame": 0, "fps": 30, "width": 1080, "height": 1920, "grow": 16, "threshold": 0.02,
                "move": "push", "seconds": 3.0, "amount": 1.0, "bg_blur": 0.0, "depth_push": 0.0, "strip": 4}
    backends = B.ML_LOCAL

    def check(self, p):
        if p["move"] not in MOVES:
            raise CapabilityError(f"lift: move must be one of {', '.join(MOVES)}")
        for k, lo, hi in (("matte_frame", 0, 100000), ("fps", 1, 60), ("grow", 0, 200), ("threshold", 0.0, 0.5), ("seconds", 0.5, 20),
                          ("amount", 0.05, 4), ("bg_blur", 0, 40), ("depth_push", 0, 4), ("strip", 0, 8), ("start", 0, 100000)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"lift: {k} must be {lo} to {hi}")
        if not (16 <= int(p["width"]) <= 4096 and 16 <= int(p["height"]) <= 4096):
            raise CapabilityError("lift: width and height must be 16 to 4096")

    def models(self, backend, params):
        return [MODEL]

    def execute(self, inputs, params, backend, work):
        w, h, fps = int(params["width"]), int(params["height"]), int(params["fps"])
        start = float(params["start"])
        frame = extract(inputs["src"], start, start + 1.0 / fps, fps, w, h, work / "frame", "lift")[0]
        rgb = np.asarray(Image.open(frame).convert("RGB"), np.float32)
        lay = Layer(inputs["matte"], w, h, fps)
        try:
            m = lay.frame(int(params["matte_frame"])).astype(np.float32)
            has_alpha = lay.has_alpha
        finally:
            lay.close()
        alpha = m[..., 3] / 255 if has_alpha else m[..., :3].mean(axis=2) / 255
        if alpha.max() < 0.5:
            raise CapabilityError("lift: the matte is empty on that frame (check matte_frame)")
        colour = m[..., :3] if has_alpha else rgb  # matte's cut-out carries the unmultiplied, despilled foreground
        hole = ops.dilate(alpha > float(params["threshold"]), int(params["grow"]))
        Image.fromarray((hole * 255).astype(np.uint8)).save(work / "fill_mask.png")
        Image.fromarray(rgb.astype(np.uint8)).save(work / "frame.png")
        ck = active_checkpoint(CHECKPOINT)
        ckpt = Path(ck["path"])
        if not ckpt.is_file():
            raise CapabilityError(f"lift: LaMa checkpoint missing at {ckpt} (luigi edit fetch-weights)")
        st = call("lift", "inpaint_lama.py", {"image": "frame.png", "mask": "fill_mask.png", "checkpoint": str(ckpt), "sha256": ck["sha256"],
                                               "device": backend.device, "out": "background.png"}, work)
        bg = np.asarray(Image.open(work / "background.png").convert("RGB"), np.float32)
        subject = np.concatenate([colour, alpha[..., None]], axis=2)
        Image.fromarray(np.concatenate([colour, alpha[..., None] * 255], axis=2).clip(0, 255).astype(np.uint8), "RGBA").save(work / "subject.png")
        depth = None
        if "depth" in inputs:
            from .depth import snap

            disp = np.load(inputs["depth"])["disparity"]
            depth = snap(bg, ops.resize(disp[min(int(params["matte_frame"]), len(disp) - 1)].astype(np.float32), w, h))
        n = max(2, round(float(params["seconds"]) * fps))
        keep = {0, n // 2, n - 1}
        kept = {}
        with Writer(work / "lift.mp4", w, h, fps) as wr:
            for t, im in enumerate(render(subject, bg, params, n, depth)):
                wr.write(im)
                if t in keep:
                    kept[t] = im
        files = {"lift": work / "lift.mp4", "subject": work / "subject.png", "background": work / "background.png", "fill_mask": work / "fill_mask.png",
                 "stats": work / "stats.json", "log": work / "worker.log"}
        checker = np.where(((np.mgrid[0:h, 0:w][0] // 40 + np.mgrid[0:h, 0:w][1] // 40) % 2)[..., None] == 0, 205.0, 150.0)
        sub_view = (colour * alpha[..., None] + checker * (1 - alpha[..., None])).astype(np.uint8)
        if params["strip"]:
            row = [rgb.astype(np.uint8), sub_view, bg.astype(np.uint8)] + [kept[t] for t in sorted(kept)]
            files["strip"] = strip([row], work / "strip.jpg", tw=200, labels=["frame", "subject", "background (filled)", "start", "middle", "end"])
        files["qc_sheet"] = self.qc(rgb, hole, bg, kept, alpha, work / "qc_sheet.jpg")
        mv0, mv1 = move_at(params["move"], 0.0, float(params["amount"]), w), move_at(params["move"], 1.0, float(params["amount"]), w)
        metrics = {"frames": n, "filled_share": st.get("filled_share"), "inpaint_s": st.get("inpaint_s"), "total_s": st.get("total_s"),
                   "peak_gpu_mb": st.get("peak_gpu_mb"), "device": st.get("device"), "overscan": round(overscan(params["move"], float(params["amount"]), w), 4),
                   "move_start": {k: round(v, 4) for k, v in mv0.items()}, "move_end": {k: round(v, 4) for k, v in mv1.items()},
                   "subject_share": round(float((alpha > 0.5).mean()), 4)}
        notes = []
        if metrics["filled_share"] and metrics["filled_share"] > 0.6:  # information: a close portrait is normal, look at the fill
            notes.append(f"the fill covers {metrics['filled_share']:.0%} of the frame: look at the filled background in qc_sheet.jpg")
        return Output(files=files, metrics=metrics, qc={"ok": True, "notes": notes})

    @staticmethod
    def qc(rgb, hole, bg, kept, alpha, out):
        """The fill region outlined on the frame and on the filled background, and a 3x zoom of the subject's edge at
        the start and the end of the move (the cut must be smooth, the uncovered area real-looking)."""
        h, w = hole.shape
        edge = hole & ~ops.erode(hole, 3)
        a = rgb.copy().astype(np.uint8)
        b = bg.copy().astype(np.uint8)
        for im in (a, b):
            im[edge] = (255, 0, 200)
        soft = (alpha > 0.05) & (alpha < 0.95)
        ys, xs = np.nonzero(soft) if soft.any() else (np.array([h // 2]), np.array([w // 2]))
        k = len(ys) // 2
        cx, cy = int(np.median(xs)), int(ys[k])
        zw, zh = w // 3, h // 3
        x0, y0 = min(max(cx - zw // 2, 0), w - zw), min(max(cy - zh // 2, 0), h - zh)
        zooms = [np.asarray(Image.fromarray(kept[t][y0:y0 + zh, x0:x0 + zw]).resize((w, h), Image.NEAREST)) for t in (min(kept), max(kept))]
        return strip([[a, b] + zooms], out, tw=240, labels=["fill region", "filled background", "edge zoom, start", "edge zoom, end"])
