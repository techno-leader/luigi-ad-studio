"""detect: where named things are in a clip, frame by frame: boxes from Grounding DINO (local, Apache-2.0) for text
phrases on frames sampled a few times a second.

    run("detect", {"src": "cut.mp4"}, {"phrases": ["bottle"], "fps": 2})

Used by the caption pass to keep captions and the end card off the product and its label, and by the editor to find
text already burned into a source shot (a creator's own captions or watermark). It draws nothing.

Output detect.json: {"fps", "size": [w, h], "phrases", "frames": [{"t": s, "boxes": [{"box": [x0, y0, x1, y1] px of
the source, "score", "phrase"}]}]}.
"""
from __future__ import annotations

import json
from pathlib import Path

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register


@register
class Detect(Capability):
    name = "detect"
    version = "1.0"
    summary = "Boxes for text phrases (a product, a bottle, on-screen text) on frames sampled a few times a second (Grounding DINO, local)"
    inputs = ("src",)
    defaults = {"phrases": ["bottle"], "fps": 2.0, "threshold": 0.35, "long": 640, "start": 0.0, "end": None}
    backends = B.ML_LOCAL

    def check(self, p):
        if not isinstance(p["phrases"], list) or not p["phrases"] or not all(isinstance(x, str) and x.strip() for x in p["phrases"]):
            raise CapabilityError("detect: phrases is a list of short noun phrases, such as bottle or text")
        if not 0.1 <= float(p["fps"]) <= 10:
            raise CapabilityError("detect: fps is 0.1 to 10 frames a second")
        if not 0.05 <= float(p["threshold"]) <= 0.95:
            raise CapabilityError("detect: threshold is 0.05 to 0.95")

    def models(self, backend, params):
        from .matte import DETECTOR
        return [DETECTOR]

    def estimate(self, inputs, params, backend):
        return 0.0

    def execute(self, inputs, params, backend, work):
        from ...resources.packs import pins
        from ..workers import call
        from .matte import DETECTOR, REVISIONS, local_device

        src = Path(inputs["src"])
        info = ffmpeg.probe(src)
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
        dur = float(info.get("duration") or 0.0)
        a = max(0.0, float(params["start"]))
        b = min(dur, float(params["end"])) if params["end"] is not None else dur
        fps = float(params["fps"])
        long = int(params["long"])
        sw, sh = (long, round(long * h / w / 2) * 2) if w >= h else (round(long * w / h / 2) * 2, long)
        fdir = work / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-t", f"{max(0.05, b - a):.3f}", "-i", media_arg(src),
                    "-vf", f"fps={fps:g},scale={sw}:{sh}", media_arg(fdir / "f%05d.png")])
        frames = sorted(fdir.glob("f*.png"))
        if not frames:
            raise CapabilityError("detect: no frames could be read from the clip")
        job = {"frames": [p.relative_to(work).as_posix() for p in frames], "phrases": [x.strip() for x in params["phrases"]], "model": DETECTOR,
               "revision": pins(REVISIONS)[DETECTOR], "device": getattr(backend, "device", None) or local_device(),
               "threshold": float(params["threshold"]), "out": "detect_raw.json", "stats": "stats.json"}
        call("detect", "detect_gdino.py", job, work, pins={DETECTOR: pins(REVISIONS)[DETECTOR]}, timeout=1800)
        raw = json.loads((work / "detect_raw.json").read_text(encoding="utf-8"))
        kx, ky = (w / sw if sw else 1.0), (h / sh if sh else 1.0)
        out = {"fps": fps, "size": [w, h], "phrases": job["phrases"],
               "frames": [{"t": round(a + i / fps, 3), "boxes": [{"box": [round(d["box"][0] * kx), round(d["box"][1] * ky), round(d["box"][2] * kx), round(d["box"][3] * ky)],
                                                             "score": d["score"], "phrase": d.get("phrase")} for d in f["boxes"]]} for i, f in enumerate(raw)]}
        (work / "detect.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        found = sum(1 for f in out["frames"] if f["boxes"])
        for f in fdir.glob("f*.png"):
            f.unlink()
        return Output(files={"detect": work / "detect.json"}, metrics={"frames": len(out["frames"]), "frames_with_boxes": found},
                      qc={"ok": True, "notes": []})
