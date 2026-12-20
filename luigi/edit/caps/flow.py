"""flow: optical flow between consecutive frames, RAFT large (torchvision, BSD-3-Clause, weights trained on
FlyingChairs + FlyingThings3D only). P1 uses it for motion per frame (pacing, saliency, cut points); P2 reuses the
fields for temporal matte filtering and P3 for tracking, so the fields are saved, not only the statistics.

    r = run("flow", {"src": clip}, {"long": 512, "fps": 0})   # fps 0 = the clip's own rate
    np.load(r.files["flow"])["flow"]   # float16 (N-1, 2, h, w), pixels at the analysis size (r.metrics["size"])

Outputs flow.npz (flow, mag, mean, p95, camera, residual; see ml/flow_raft.py), flow.json (times and per-pair
statistics). Metrics: mean and peak motion (as a share of the frame width per second, so sizes and rates compare),
camera share (how much of the motion is the camera), timings, GPU memory peak.
"""
from __future__ import annotations

import json
import subprocess  # nosec B404: argv lists only, fixed binary
from pathlib import Path

import numpy as np

from ...media import ffmpeg
from ...resources.packs import checkpoint as active_checkpoint
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import call, ingested

MODEL = "torchvision/raft_large_C_T_V2"
CHECKPOINT = {"name": "raft_large_C_T_V2-1bb1363a.pth", "url": "https://download.pytorch.org/models/raft_large_C_T_V2-1bb1363a.pth",
              "sha256": "1bb1363a43b40f8dea96c530217a7e8b1804ffc77506058db2ec0afa428ad4f6"}


def frames_rgb(video, w: int, h: int, fps: float = 0.0) -> np.ndarray:
    vf = (f"fps={fps:g}," if fps else "") + f"scale={w}:{h}:flags=area"
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-i", media_arg(video), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=3600)  # noqa: S603  # nosec B603: fixed binary, argv list
    if r.returncode != 0:
        raise CapabilityError("flow: frame decode failed: " + r.stderr.decode("utf-8", "replace")[-400:])
    a = np.frombuffer(r.stdout, np.uint8)
    return a[: len(a) // (w * h * 3) * (w * h * 3)].reshape(-1, h, w, 3)


def analysis_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(w, h)
    return max(8, round(w * s / 8) * 8), max(8, round(h * s / 8) * 8)


@register
class Flow(Capability):
    name = "flow"
    version = "1"
    summary = "Optical flow fields and motion per frame: RAFT large (torchvision), camera vs subject motion"
    defaults = {"long": 512, "fps": 0, "iters": 12, "field_scale": 0.25, "batch": 4, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if not 64 <= int(p["long"]) <= 2048:
            raise CapabilityError("flow: long must be 64 to 2048")
        if not 0 <= float(p["fps"]) <= 120:
            raise CapabilityError("flow: fps must be 0 (native) to 120")
        if not 1 <= int(p["iters"]) <= 32:
            raise CapabilityError("flow: iters must be 1 to 32")
        if not 0.05 <= float(p["field_scale"]) <= 1:
            raise CapabilityError("flow: field_scale must be 0.05 to 1")

    def models(self, backend, params):
        return [MODEL]

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        pw, ph = ing.metrics["proxy_size"]
        w, h = analysis_size(pw, ph, int(params["long"]))
        fps = float(params["fps"]) or float(ing.metrics.get("fps") or 30.0)
        frames = frames_rgb(ing.files["proxy"], w, h, float(params["fps"]))
        if len(frames) < 2:
            raise CapabilityError("flow: need at least two frames")
        np.save(work / "frames.npy", frames)
        ck = active_checkpoint(CHECKPOINT)
        ckpt = Path(ck["path"])
        if not ckpt.is_file():
            raise CapabilityError(f"flow: RAFT checkpoint missing at {ckpt} (download {CHECKPOINT['url']})")
        job = {"frames": "frames.npy", "device": backend.device, "checkpoint": str(ckpt), "sha256": ck["sha256"], "iters": int(params["iters"]),
               "batch": int(params["batch"]), "field_scale": float(params["field_scale"]), "out": "flow.npz"}
        st = call("flow", "flow_raft.py", job, work, {})
        (work / "frames.npy").unlink()
        z = np.load(work / "flow.npz")
        times = [round((i + 0.5) / fps, 4) for i in range(len(z["mean"]))]  # each pair sits between its two frames
        per_s = fps / w  # pixels per frame -> frame widths per second
        cam = np.linalg.norm(z["camera"], axis=1)
        doc = {"fps": fps, "size": [w, h], "field_size": st.get("field_size"), "times": times,
               "mean": [round(float(v), 3) for v in z["mean"]], "p95": [round(float(v), 3) for v in z["p95"]],
               "camera": [[round(float(a), 3), round(float(b), 3)] for a, b in z["camera"]], "residual": [round(float(v), 3) for v in z["residual"]]}
        (work / "flow.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        mean = z["mean"].astype(float)
        m = {"pairs": len(mean), "size": [w, h], "fps": fps, "motion_mean": round(float(mean.mean() * per_s), 4), "motion_peak": round(float(z["p95"].max() * per_s), 4),
             "camera_share": round(float(cam.sum() / max(mean.sum(), 1e-6)), 3), "still_pairs": int((mean < 0.25).sum()),
             **{k: st[k] for k in ("device", "total_s", "flow_s", "pairs_per_s", "peak_gpu_mb") if k in st}}
        return Output(files={"flow": work / "flow.npz", "summary": work / "flow.json", "log": work / "worker.log"}, metrics=m, qc={"ok": True, "notes": []})
