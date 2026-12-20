"""motion: graphic motion rendered by HyperFrames from Luigi's motion spec, as ProRes 4444 with straight alpha.

    run("motion", {"plate": "shot.mov", "beats": "beats.json", "transcript": "transcript.json"},
        {"spec": {"register": "calm", "duration": 3.0, "layers": [
            {"id": "line", "kind": "text", "text": "Made for slow mornings", "box": [0.08, 0.7, 0.84, 0.08],
             "style": {"font": "Newsreader", "size": 0.034, "color": "#fff8ee"},
             "tracks": {"opacity": [{"t": "word:1", "v": 0}, {"t": "word:1+0.4", "v": 1}],
                        "y": [{"t": "word:1", "v": 0.02}, {"t": "word:1+0.5", "v": 0, "ease": "default"}]}}]}})

The spec is luigi.edit.motion.spec's (keyframes, eases, springs, anchors beat:N / bar:N / word:N / cut:N, register,
anticipation, overshoot, lag, stagger). Luigi resolves it once; the resolved spec drives the HyperFrames composition
(luigi_motion.js evaluates the same curves as the Python side) and is written next to the render, so footage
operations and later phases read the same seconds.

Inputs (all optional): plate (the render takes its fps and size, so the layer lines up with it frame for frame),
beats (beats.json), transcript (transcript.json: words), edl (an EDL: its cuts become cut:N), i1 to i8 (images for
image and sprite layers, named by slot in `src`), m1 to m4 (GLB products for model layers, P8.4: drawn by three.js in
the same HyperFrames render, see runtime/luigi_three.js).

Hand-off: the .mov goes to composite as l1 to l4 (behind, holdout, depth planes, light wrap and grain match apply) or
to deliver as a motion layer (its own track in the Premiere package). The render is cached by the spec's hash like
every capability.

Outputs: motion.mov (ProRes 4444, straight alpha, yuva444p10le), preview.mp4 (over a checkerboard, or over the plate
when given), strip.jpg, resolved.json, hits.json (hit points for sound, laid later), project/index.html (the
composition, to open in HyperFrames Studio). Metrics: frames, fps, size, duration, layers, hits, motion blur check.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import blur as MB
from ..motion import cutplan as CP
from ..motion import hyperframes as HF
from ..motion import spec as S
from ..registry import register
from ..videoio import Layer, Writer, decode, pick, strip

IMAGES = ("i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8")
MODELS = ("m1", "m2", "m3", "m4")  # P8.4: GLB products for model layers (luigi_three.js)


def checker(w: int, h: int, cell: int = 48) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((xx // cell + yy // cell) % 2)[..., None] == 0, 70.0, 45.0).astype(np.float32).repeat(3, 2)


def context(inputs: dict, fps: float, duration: float) -> dict:
    ctx = {"fps": fps, "duration": duration}
    if "beats" in inputs:
        b = json.loads(Path(inputs["beats"]).read_text(encoding="utf-8"))
        ctx["beats"], ctx["downbeats"] = b.get("beats", []), b.get("downbeats", [])
    if "transcript" in inputs:
        tr = json.loads(Path(inputs["transcript"]).read_text(encoding="utf-8"))
        ctx["words"] = [{"start": float(w["start"]), "end": float(w["end"]), "word": w.get("word", "")} for w in tr.get("words", [])]
    if "edl" in inputs:
        ctx["cuts"] = CP.edl_cuts(json.loads(Path(inputs["edl"]).read_text(encoding="utf-8")))
    return ctx


@register
class Motion(Capability):
    name = "motion"
    version = "1.1"
    summary = "Graphic motion from Luigi's motion spec rendered by HyperFrames (headless Chrome) to ProRes 4444 with straight alpha at the plate's fps and size"
    inputs = ()
    optional = ("plate", "beats", "transcript", "edl", *IMAGES, *MODELS)
    defaults = {"spec": {}, "workers": 4, "blur_check": True}
    backends = (B.LOCAL,)

    def check(self, p):
        sp = p["spec"]
        if not isinstance(sp, dict) or not sp.get("layers"):
            raise CapabilityError("motion: spec is a motion spec with at least one layer")
        if not 1 <= int(p["workers"]) <= 8:
            raise CapabilityError("motion: workers 1 to 8")
        S.register_of(sp)

    def models(self, backend, params):
        fonts = sorted({(L.get("style") or {}).get("font") for L in _flat(params["spec"].get("layers", [])) if (L.get("style") or {}).get("font")})
        return ["heygen-com/hyperframes", "greensock/gsap", "luigi/motion", "ffmpeg"] + [f"font:{f.replace(' Italic', '')}" for f in fonts]

    def execute(self, inputs, params, backend, work):
        sp = json.loads(json.dumps(params["spec"]))
        if "plate" in inputs:
            pw, ph, pfps = probe_plate(inputs["plate"])
            sp.update({"width": pw, "height": ph, "fps": pfps})
        fps = float(sp.get("fps", 30))
        resolved = S.resolve(sp, context(inputs, fps, float(sp.get("duration") or 0.0)))
        W, H, T = resolved["width"], resolved["height"], resolved["duration"]
        if W % 2 or H % 2 or T <= 0:
            raise CapabilityError("motion: width and height even, duration > 0")
        (work / "resolved.json").write_text(json.dumps(resolved, indent=1), encoding="utf-8")
        (work / "hits.json").write_text(json.dumps(resolved["hits"], indent=1), encoding="utf-8")
        images = {k: Path(v) for k, v in inputs.items() if k in IMAGES}
        models = {k: Path(v) for k, v in inputs.items() if k in MODELS}
        raw = work / "_hf.mov"
        facts = HF.render(resolved, raw, work, images, int(params["workers"]), models=models)
        proj = work / "project"
        shutil.copytree(work / "hf_project", proj)
        shutil.rmtree(work / "hf_project", ignore_errors=True)
        shutil.rmtree(work / "_bin", ignore_errors=True)
        frames = decode(raw, W, H, fps, "rgba")
        out = work / "motion.mov"
        st = HF.straighten(raw, out, W, H, fps)
        raw.unlink()
        want = int(round(T * fps))
        notes, ok = [], True
        if abs(len(frames) - want) > 1:
            ok = False
            notes.append(f"{len(frames)} frames rendered, {want} expected at {fps:g} fps")
        if not st["alpha"]:
            ok = False
            notes.append("the render has no transparent pixels: alpha was lost")
        if st["premultiplied"]:
            notes.append("HyperFrames' alpha looked premultiplied; un-premultiplied to straight alpha")
        m = {"frames": len(frames), "fps": fps, "width": W, "height": H, "duration": T, "layers": len(resolved["layers"]),
             "hits": len(resolved["hits"]), "register": resolved["register"], **facts}
        if params["blur_check"]:
            shutter = float((resolved.get("motion_blur") or {}).get("shutter", 0))
            chk = MB.check_layer(frames[:, ::2, ::2], fps, shutter or 180.0)
            m["blur_max_speed_px"] = chk["max_speed"]
            m["blur_fast_frames"] = chk["fast_frames"]
            m["blur_unblurred_fast_frames"] = len(chk["unblurred_fast_frames"])
            if chk["unblurred_fast_frames"]:
                notes.append(f"{len(chk['unblurred_fast_frames'])} frames move fast with little blur (frames {chk['unblurred_fast_frames'][:8]}): "
                             "turn motion blur on in the spec or slow the move")
        prev = work / "preview.mp4"
        bg = Layer(inputs["plate"], W, H, fps) if "plate" in inputs else None
        chk_bg = checker(W, H)
        rows = []
        idx = set(pick(len(frames), 4))
        with Writer(prev, W, H, fps, "h264") as wr:
            for i, f in enumerate(frames):
                base = bg.frame(i)[..., :3].astype(np.float32) if bg else chk_bg
                a = f[..., 3:4].astype(np.float32) / 255.0
                comp = base * (1 - a) + f[..., :3].astype(np.float32) * a
                wr.write(comp)
                if i in idx:
                    rows.append(comp.astype(np.uint8))
        if bg:
            bg.close()
        strip([rows], work / "strip.jpg", tw=270)
        return Output(files={"motion": out, "preview": prev, "strip": work / "strip.jpg", "resolved": work / "resolved.json",
                             "hits": work / "hits.json", "project": proj / "index.html", "log": work / "hyperframes.log"},
                      metrics=m, qc={"ok": ok, "notes": notes})


def _flat(layers):
    for L in layers:
        if "group" in L:
            yield from _flat(L.get("layers") or [])
        else:
            yield L


def probe_plate(path) -> tuple[int, int, float]:
    from .probe import read

    f = read(Path(path))
    if not f.get("width") or not f.get("fps"):
        raise CapabilityError(f"motion: cannot read the plate's size and rate from {Path(path).name}")
    return int(f["width"]) // 2 * 2, int(f["height"]) // 2 * 2, float(f["fps"])
