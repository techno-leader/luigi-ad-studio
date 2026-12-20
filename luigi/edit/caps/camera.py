"""camera: a virtual camera on a still or on footage, on the motion spec's eases, with depth planes from mattes.

    run("camera", {"plate": "product.jpg", "subject": "product_alpha.png"},
        {"move": "push_in", "amount": 0.12, "duration": 3.5, "planes": "layered", "defocus": 6})
    run("camera", {"plate": "product.jpg", "subject": "product_alpha.png", "between": "headline.mov"},
        {"move": "orbit", "planes": "orbit", "sweep": {"at": 1.0, "dur": 1.2}})
    run("camera", {"plate": "oil_macro.mp4"}, {"move": "macro", "speed": 0.5})            # texture macro, slow
    run("camera", {"plate": "cream_still.png"}, {"move": "macro", "flow": {"amount": 0.008}})  # liquid drift on a still

Moves (luigi.edit.motion.camera): push_in, push_out, pan_left, pan_right, tilt_up, tilt_down, orbit (an arc: the
picture slides across with a slight roll and comes a little closer in the middle), drift (slow push and slide), macro
(push with a slow roll, for texture), still, or keys (your own tracks: scale, x, y, rotate). `amount` sizes the move,
`at` (an anchor: seconds, beat:N, word:N, cut:N) starts it and `dur` runs it (default to the end); the ease is the
register's in-out (calm by default here: Ravindra asked for smooth, never jittery motion).

Depth layering (`planes`): with a `subject` matte (matte's cutout.mov or mask.mp4, or an alpha PNG for a still) and
optionally a `foreground` matte, the plate splits into background (the subject filled out of it, so nothing ghosts),
subject and foreground planes, each taking the move times its multiplier: "flat" (all 1), "layered" (background 0.6,
foreground 1.5), "orbit" (the subject is the pivot: background -0.45, subject 0.2, foreground 1.3) or your own
{"background", "subject", "foreground"}. `between` (an RGBA motion render, e.g. a headline) is laid between the
background and the subject, moving with the background, so type can sit behind the product. `defocus` softens the
background plane (px at 1440 wide). With a `depth` input (the depth capability's depth.npz, Depth Anything V2 Small)
the softening follows depth: the focus sits where the subject meets its surface (the bottom band of its matte), so the
platform it stands on stays sharp near it and softens with distance, up to `defocus` (`depth_falloff`: the share of
the frame's depth range over which the blur builds). No depth-map 2.5D parallax (Later on the motion board).

Light sweep (`sweep`: {at, dur, width, angle, strength, color}): a soft band crosses the subject's matte in screen
mode. Texture macro: `speed` plays footage slower with frame blending; `flow` ({amount, scale, speed}) drifts a still
like liquid.

Motion blur: every frame averages `samples` sub-frames over a 180 degree shutter (adaptive: a frame that moves under
half a pixel takes one sample). The plate always covers the frame: one constant cover scale is found for the whole
move (no pumping). Product-safe: scale is always uniform, the roll stays within 3 degrees, and the metrics report the
share of the subject inside the frame (under 98% is a note: the product leaves the frame) and the upscale at the
tightest point.

Outputs: camera.mp4, strip.jpg, curve.json (the camera per frame), hits.json. Metrics: frames, move, max scale, max
roll, cover scale, subject in frame (min), upscale, blur samples, seconds per frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import backends as B
from .. import imgops as IO
from ..contract import Capability, CapabilityError, Output
from ..motion import blur as MB
from ..motion import camera as CM
from ..motion import spec as S
from ..motion import wipes as WP
from ..motion.plates import Source
from ..registry import register
from ..videoio import STILL, Layer, Writer, pick, strip, to_alpha
from .motion import context


@register
class Camera(Capability):
    name = "camera"
    version = "1.1"
    summary = ("Virtual camera on stills and footage (push, pan, tilt, orbit-feel, drift, macro or keys) on the spec's eases with sub-frame motion "
               "blur; depth planes from mattes (background filled behind the subject, graphics between planes, background defocus); light sweep "
               "over the subject; texture macro (slow footage, liquid drift on stills); uniform scale and a cover guard (product-safe)")
    inputs = ("plate",)
    optional = ("subject", "foreground", "between", "depth", "beats", "transcript", "edl")
    defaults = {"move": "push_in", "amount": None, "rotate": None, "at": 0.0, "dur": None, "duration": 3.0, "focus": "auto", "keys": None,
                "planes": "flat", "defocus": 0.0, "depth_falloff": 0.45, "sweep": None, "flow": None, "speed": 1.0, "start": 0.0, "register": "calm",
                "ease": "default_in_out", "shutter": 180, "samples": 8, "between_moves": "background", "fps": 30, "width": 1440, "height": 2560}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["move"] not in CM.MOVES:
            raise CapabilityError(f"camera: move is one of {', '.join(CM.MOVES)}")
        if p["move"] == "keys" and not isinstance(p["keys"], dict):
            raise CapabilityError("camera: move keys needs keys {scale, x, y, rotate: [keyframes]}")
        if isinstance(p["keys"], dict) and any(k in p["keys"] for k in ("scale_x", "scale_y")):
            raise CapabilityError("camera: scale is uniform only (a product is never stretched one way)")
        pl = p["planes"]
        if isinstance(pl, str) and pl not in CM.PLANES:
            raise CapabilityError(f"camera: planes is one of {', '.join(CM.PLANES)} or a dict")
        if not 0.25 <= float(p["speed"]) <= 4:
            raise CapabilityError("camera: speed 0.25 to 4")
        if int(p["width"]) % 2 or int(p["height"]) % 2 or float(p["duration"]) <= 0:
            raise CapabilityError("camera: width and height even, duration > 0")
        S.register_of({"register": p["register"]})

    def models(self, backend, params):
        return ["luigi/motion", "ffmpeg", "skia-python", "asset:client-footage"]

    # ------------------------------------------------------------------------------------------------ plan
    def _tracks(self, p, ctx, fps, dur):
        t0 = S.anchor(p["at"], ctx)
        t1 = t0 + (S.seconds(p["dur"], fps) if p["dur"] is not None else max(dur - t0, 0.1))
        if p["move"] == "keys":
            return p["keys"], t0, t1
        tr = CM.move_tracks(p["move"], p["amount"], t0, t1, p["ease"], p["rotate"])
        sw = p.get("sweep")
        if sw:
            a = S.anchor(sw.get("at", t0), ctx)
            tr["sweep"] = [{"t": a, "v": 0.0}, {"t": a + S.seconds(sw.get("dur", 1.2), fps), "v": 1.0, "ease": sw.get("ease", "power1.inOut")}]
        return tr, t0, t1

    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps, dur = int(p["width"]), int(p["height"]), float(p["fps"]), float(p["duration"])
        ctx = context(inputs, fps, dur)
        tracks, t0, t1 = self._tracks(p, ctx, fps, dur)
        lay = S.resolve({"fps": fps, "width": W, "height": H, "register": p["register"], "duration": dur,
                         "layers": [{"id": "cam", "kind": "none", "tracks": tracks}]}, ctx)
        cam = lay["layers"][0]
        n = int(round(dur * fps))
        planes = CM.PLANES[p["planes"]] if isinstance(p["planes"], str) else {**CM.PLANES["flat"], **p["planes"]}
        if p["planes"] == "orbit" and Path(inputs["plate"]).suffix.lower() not in STILL:
            # Ravindra (P8.4 round 3): the orbit pivot with its sweep is for stills; on footage the planes push in (layered)
            raise CapabilityError("camera: orbit planes are for stills; on footage use planes layered (push in, a headline between planes)")

        # ---- the plate: a still at a resolution that holds the tightest framing, or footage at the frame size
        plate_path = Path(inputs["plate"])
        still = plate_path.suffix.lower() in STILL
        max_s = max([CM.cam_state(cam, i / fps)["scale"] for i in range(n)] + [CM.cam_state(cam, dur)["scale"], 1.0])
        if still:
            im = Image.open(plate_path).convert("RGB")
            cover = max(W / im.width, H / im.height)
            want = min(1.0, cover * max_s * 1.1)  # source px per frame px at the tightest point, never above 1:1
            if want < 1.0:
                im = im.resize((max(2, round(im.width * want)), max(2, round(im.height * want))), Image.LANCZOS)
            plate_still = np.asarray(im)
            ph, pw = plate_still.shape[:2]
            src = None
        else:
            pw, ph = W, H
            src = Source(plate_path, W, H, rate=fps, start=float(p["start"]))
            plate_still = None
        upscale = max_s * max(W / pw, H / ph) if still else max_s * self._src_upscale(plate_path, W, H)
        fit = CM.fit_matrix(pw, ph, W, H)

        # ---- mattes
        def alpha_src(slot):
            if slot not in inputs:
                return None
            path = Path(inputs[slot])
            if path.suffix.lower() in STILL:
                a = np.asarray(Image.open(path).convert("RGBA").resize((pw, ph), Image.LANCZOS))
                al = a[..., 3].astype(np.float32) / 255.0 if (a[..., 3] < 255).any() else a[..., :3].mean(axis=2) / 255.0
                return ("still", al)
            L = Layer(path, pw, ph, fps, 0.0)
            return ("video", L)

        subj, fgm = alpha_src("subject"), alpha_src("foreground")
        layered = subj is not None or fgm is not None
        between = Layer(Path(inputs["between"]), W, H, fps, 0.0) if "between" in inputs else None
        depth = np.load(inputs["depth"])["disparity"] if "depth" in inputs else None  # (n, h, w): 0 far, 1 near

        def alpha_at(m, i):
            if m is None:
                return None
            kind, v = m
            if kind == "still":
                return v
            f = v.frame(i)
            return to_alpha(f, v.has_alpha)

        # ---- focus: the subject's centre, the saliency peak or a given point
        focus = p["focus"]
        if focus in ("auto", "subject"):
            a0 = alpha_at(subj, 0)
            box = WP.bbox(a0, 0.3) if a0 is not None else None
            if box is not None:
                focus = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
            else:
                focus = [0.5, 0.45]
        states_all = [CM.cam_state(cam, i / fps) for i in range(n)]
        # one constant cover scale over the whole move, for the plane that needs it most (the background)
        ks = [planes["background"]] + ([planes["subject"], planes["foreground"]] if not layered else [])
        cover = max(CM.cover_margin(states_all[:: max(1, n // 40)] + [states_all[-1]], focus, k, W, H, pw, ph) for k in ks)
        rows, rows_idx, curve = [], [], []
        sel = set(pick(n, 6))
        out = work / "camera.mp4"
        sweep_cfg = p.get("sweep") or {}
        flow = CM.Flow(W, H, **{"amount": 0.008, "scale": 0.3, "speed": 0.04, "duration": dur, **(p["flow"] or {})}) if p["flow"] else None
        in_frame_min, max_rot, samples_used, t_all = 1.0, 0.0, 0, 0.0
        defocus = float(p["defocus"]) * W / 1440.0
        cache_still: dict = {}
        with Writer(out, W, H, fps, "h264") as wr:
            for i in range(n):
                t = i / fps
                tic = time.time()
                st = states_all[i]
                # ---- the source pictures of this frame
                if still:
                    rgb = plate_still
                else:
                    tau = float(p["start"]) + t * float(p["speed"])
                    span = float(p["speed"]) * float(p["shutter"]) / 360.0 / fps if float(p["speed"]) > 1.5 else 0.0
                    rgb = src.at(tau, span)
                sa, fa = alpha_at(subj, i), alpha_at(fgm, i)
                key = "planes"
                if not still or key not in cache_still:
                    dm = None
                    if depth is not None:
                        dm = np.asarray(Image.fromarray(depth[min(i, len(depth) - 1)].astype(np.float32)).resize(
                            (np.asarray(rgb).shape[1], np.asarray(rgb).shape[0]), Image.BILINEAR))
                    imgs = self._planes(rgb, sa, fa, defocus, dm, float(p["depth_falloff"]))
                    if still:
                        cache_still[key] = imgs
                else:
                    imgs = cache_still[key]
                bet = None
                if between is not None:
                    bet = CM.Image(np.asarray(between.frame(i)))
                # ---- sub-frames over the shutter (adaptive)
                offs = MB.offsets(fps, float(p["shutter"]), int(p["samples"]))
                a_, b_ = CM.cam_state(cam, t + offs[0]), CM.cam_state(cam, t + offs[-1])
                move_px = self._move_px(a_, b_, focus, W, H, fit, cover, max(abs(k) for k in planes.values()))
                if move_px < 0.5 or float(p["shutter"]) <= 0:
                    offs = [0.0]
                samples_used = max(samples_used, len(offs))
                acc = None
                for o in offs:
                    so = CM.cam_state(cam, t + o) if o else st
                    f = self._compose(imgs, bet, so, focus, planes, W, H, fit, cover, p["between_moves"])
                    acc = f if acc is None else acc + f
                frame = acc / len(offs)
                a = frame[..., 3:4] / 255.0
                rgbf = np.where(a > 1e-4, frame[..., :3] / np.maximum(a, 1e-4), 0)
                if flow is not None:
                    rgbf = flow.warp(rgbf, t)
                # ---- light sweep over the subject (its matte, moved with the subject plane)
                if sweep_cfg and sa is not None and st["sweep"] >= 0:
                    Ms = CM.matrix(st, focus, planes["subject"], W, H, fit, cover)
                    am = CM.draw(CM.Image(np.dstack([np.zeros(sa.shape + (3,), np.uint8), (sa * 255).astype(np.uint8)])), Ms, W, H)[..., 3] / 255.0
                    rgbf = CM.sheen(rgbf, am, st["sweep"], float(sweep_cfg.get("width", 0.22)), float(sweep_cfg.get("angle", 20)),
                                    float(sweep_cfg.get("strength", 0.5)), tuple(WP.hex_rgb(sweep_cfg.get("color", "#fff4e0"))))
                # ---- product-safe measures
                if sa is not None and i % 3 == 0:
                    in_frame_min = min(in_frame_min, self._in_frame(sa, st, focus, planes["subject"], W, H, fit, cover))
                max_rot = max(max_rot, abs(st["rotate"]) * max(abs(k) for k in planes.values()))
                out_f = np.clip(rgbf, 0, 255).astype(np.uint8)
                t_all += time.time() - tic
                wr.write(out_f)
                curve.append({"t": round(t, 4), **{k: round(v, 5) for k, v in st.items()}})
                if i in sel:
                    rows.append(out_f)
                    rows_idx.append(i)
        for m in (subj, fgm):
            if m and m[0] == "video":
                m[1].close()
        if between is not None:
            between.close()
        if src is not None:
            src.close()
        strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        (work / "curve.json").write_text(json.dumps(curve, indent=0), encoding="utf-8")
        hits = [{"t": round(t0, 4), "kind": "move"}, {"t": round(t1, 4), "kind": "settle"}]
        (work / "hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        notes = []
        if in_frame_min < 0.98:
            notes.append(f"the subject leaves the frame (only {100 * in_frame_min:.0f}% inside at the worst): ease the move or reframe")
        if max_rot > CM.MAX_ROTATE + 1e-6:
            notes.append(f"roll {max_rot:.1f} degrees: over {CM.MAX_ROTATE} slants the label")
        if upscale > 1.6:
            notes.append(f"the tightest framing enlarges the source {upscale:.2f}x: soft; use a sharper source or a smaller move")
        m = {"frames": n, "move": p["move"], "max_scale": round(max_s, 4), "max_roll": round(max_rot, 3), "cover_scale": round(cover, 4),
             "subject_in_frame_min": round(in_frame_min, 4) if subj is not None else None, "upscale": round(upscale, 3), "planes": planes,
             "layered": layered, "defocus_by": "depth" if depth is not None else "uniform", "blur_samples": samples_used, "seconds_per_frame": round(t_all / max(n, 1), 3), "focus": [round(v, 4) for v in focus]}
        return Output(files={"video": out, "strip": work / "strip.jpg", "curve": work / "curve.json", "hits": work / "hits.json"},
                      metrics=m, qc={"ok": not notes, "notes": notes})

    # ------------------------------------------------------------------------------------------------ pieces
    @staticmethod
    def _src_upscale(path: Path, W: int, H: int) -> float:
        from .probe import read

        try:
            f = read(path)
            return max(W / float(f["width"]), H / float(f["height"]))
        except Exception:  # noqa: BLE001
            return 1.0

    @staticmethod
    def _planes(rgb, sa, fa, defocus, dm=None, falloff=0.45):
        """(background, subject, foreground) skia images: the subject and foreground cut from the plate, the
        background with them filled out (and softened)."""
        rgb = np.asarray(rgb)
        if sa is None and fa is None:
            bg = rgb if defocus <= 0 else IO.gauss(rgb.astype(np.float32), defocus).astype(np.uint8)
            return {"background": CM.Image(bg), "subject": None, "foreground": None}
        holes = np.zeros(rgb.shape[:2], np.float32)
        for a in (sa, fa):
            if a is not None:
                holes = np.maximum(holes, a)
        bg = CM.fill_behind(rgb, holes)
        if defocus > 0 and dm is not None:
            bg = Camera._depth_blur(bg, dm, sa, defocus, falloff)
        elif defocus > 0:
            bg = IO.gauss(bg, defocus)
        out = {"background": CM.Image(np.clip(bg, 0, 255).astype(np.uint8)), "subject": None, "foreground": None}
        for name, a in (("subject", sa), ("foreground", fa)):
            if a is not None:
                out[name] = CM.Image(np.dstack([rgb, (np.clip(a, 0, 1) * 255).astype(np.uint8)]))
        return out

    @staticmethod
    def focus_depth(dm, sa):
        """The disparity where the subject meets its surface: the median under the bottom fifth of its matte."""
        if sa is None or (sa > 0.5).sum() < 20:
            return float(np.median(dm))
        ys = np.where((sa > 0.5).any(axis=1))[0]
        y0 = ys[-1] - max(2, (ys[-1] - ys[0]) // 5)
        band = np.zeros_like(sa, bool)
        band[y0:ys[-1] + 1] = sa[y0:ys[-1] + 1] > 0.5
        return float(np.median(dm[band]))

    @staticmethod
    def _depth_blur(bg, dm, sa, defocus, falloff):
        """Blur by depth: none at the focus depth, rising smoothly to `defocus` px over `falloff` of the frame's depth
        range (5th to 95th percentile), mixed from four blur levels."""
        d0 = Camera.focus_depth(dm, sa)
        lo, hi = np.percentile(dm, [5, 95])
        delta = np.abs(dm - d0) / max(float(hi - lo), 1e-3)
        w = np.clip((delta - 0.04) / max(falloff, 1e-3), 0.0, 1.0)
        w = (w * w * (3 - 2 * w))[..., None].astype(np.float32)  # smoothstep
        bgf = bg.astype(np.float32)
        levels = [bgf] + [IO.gauss(bgf, defocus * k / 3.0).astype(np.float32) for k in (1, 2, 3)]
        x = w * 3.0
        out = np.zeros_like(bgf)
        for k in range(4):
            out += levels[k] * np.clip(1.0 - np.abs(x - k), 0.0, 1.0)
        return out

    @staticmethod
    def _compose(imgs, bet, st, focus, planes, W, H, fit, cover, between_moves):
        base = CM.draw(imgs["background"], CM.matrix(st, focus, planes["background"], W, H, fit, cover), W, H)
        if bet is not None:
            Mb = CM.matrix(st, focus, planes["background"], W, H, np.eye(3), cover) if between_moves == "background" else np.eye(3)
            base = CM.over_pm(base, CM.draw(bet, Mb, W, H))
        for name in ("subject", "foreground"):
            if imgs.get(name) is not None:
                base = CM.over_pm(base, CM.draw(imgs[name], CM.matrix(st, focus, planes[name], W, H, fit, cover), W, H))
        return base

    @staticmethod
    def _move_px(a, b, focus, W, H, fit, cover, k):
        pts = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1], [W / 2, H / 2, 1]], np.float64)
        Ma, Mb = CM.matrix(a, focus, k, W, H, np.eye(3), cover), CM.matrix(b, focus, k, W, H, np.eye(3), cover)
        return float(np.abs(pts @ Ma.T - pts @ Mb.T)[:, :2].max())

    @staticmethod
    def _in_frame(sa, st, focus, k, W, H, fit, cover):
        """Share of the subject's matte area that lands inside the frame (sampled on a coarse grid)."""
        ys, xs = np.nonzero(sa[::8, ::8] > 0.5)
        if not len(xs):
            return 1.0
        pts = np.stack([xs * 8.0, ys * 8.0, np.ones(len(xs))], axis=1) @ CM.matrix(st, focus, k, W, H, fit, cover).T
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        return float(inside.mean())
