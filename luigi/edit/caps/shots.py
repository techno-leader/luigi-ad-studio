"""shots: where the cuts and transitions are, so an edit can respect or reuse them (and footage can be split into shots
for the registry). TransNetV2 (MIT) reads 48x27 thumbnails at the clip's own frame rate; it finds hard cuts and the
frames of gradual transitions (dissolves, wipes, fades), which a histogram detector misses.

Output shots.json: {fps, frames, cuts: [{frame, time, p}], shots: [{start, end, start_s, end_s}], transitions: [[s, e]]}
and shots.npz (per-frame cut and transition probabilities). Metrics: shots, cuts, mean shot length, timings.
"""
from __future__ import annotations

import json
import subprocess  # nosec B404: argv lists only, fixed binary

import numpy as np

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import call, ingested

MODEL = "soCzech/TransNetV2"


def thumbs(video, fps: float | None = None) -> np.ndarray:
    """(N, 27, 48, 3) uint8 frames, the network's input size."""
    vf = (f"fps={fps:g}," if fps else "") + "scale=48:27:flags=area"
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-i", media_arg(video), "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=1800)  # noqa: S603  # nosec B603: fixed binary, argv list
    if r.returncode != 0:
        raise CapabilityError("shots: frame decode failed: " + r.stderr.decode("utf-8", "replace")[-400:])
    a = np.frombuffer(r.stdout, np.uint8)
    return a[: len(a) // (27 * 48 * 3) * (27 * 48 * 3)].reshape(-1, 27, 48, 3)


def to_shots(single: np.ndarray, many: np.ndarray, fps: float, threshold: float = 0.5, min_len: int = 6) -> dict:
    """Cuts at local peaks of the cut probability above threshold, at least min_len frames apart. Transition regions
    are runs where the many-hot probability is above threshold."""
    n = len(single)
    above = np.where(single > threshold)[0]
    cuts: list[int] = []
    for i in above:
        lo, hi = max(0, i - 1), min(n, i + 2)
        if single[i] < single[lo:hi].max() or i == 0:
            continue
        if cuts and i - cuts[-1] < min_len:
            if single[i] > single[cuts[-1]]:
                cuts[-1] = int(i)
            continue
        cuts.append(int(i))
    bounds = [0] + cuts + [n]
    shots = [{"start": a, "end": b - 1, "start_s": round(a / fps, 3), "end_s": round(b / fps, 3)} for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]
    trans, run_start = [], None
    for i, v in enumerate(list(many > threshold) + [False]):
        if v and run_start is None:
            run_start = i
        elif not v and run_start is not None:
            if i - run_start > 2:
                trans.append([run_start, i - 1])
            run_start = None
    return {"fps": fps, "frames": n, "cuts": [{"frame": c, "time": round(c / fps, 3), "p": round(float(single[c]), 3)} for c in cuts],
            "shots": shots, "transitions": trans}


@register
class Shots(Capability):
    name = "shots"
    version = "1"
    summary = "Shot boundaries and gradual transitions: TransNetV2 at the clip's own frame rate"
    defaults = {"threshold": 0.5, "min_shot_frames": 6, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if not 0 < float(p["threshold"]) < 1:
            raise CapabilityError("shots: threshold must be between 0 and 1")

    def models(self, backend, params):
        return [MODEL]

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        fps = float(ing.metrics.get("fps") or 30.0)
        frames = thumbs(ing.files["proxy"])
        if len(frames) == 0:
            raise CapabilityError("shots: no frames")
        np.save(work / "thumbs.npy", frames)
        st = call("shots", "shots_transnet.py", {"frames": "thumbs.npy", "device": backend.device, "out": "shots.npz"}, work, {})
        (work / "thumbs.npy").unlink()
        pr = np.load(work / "shots.npz")
        doc = to_shots(pr["single"], pr["many"], fps, float(params["threshold"]), int(params["min_shot_frames"]))
        (work / "shots.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        lens = [s["end_s"] - s["start_s"] for s in doc["shots"]]
        m = {"shots": len(doc["shots"]), "cuts": len(doc["cuts"]), "transitions": len(doc["transitions"]), "frames": doc["frames"],
             "mean_shot_s": round(float(np.mean(lens)), 3) if lens else 0.0, "max_cut_p": round(float(pr["single"].max()), 3),
             **{k: st[k] for k in ("device", "total_s", "predict_s", "peak_gpu_mb") if k in st}}
        return Output(files={"shots": work / "shots.json", "probs": work / "shots.npz", "log": work / "worker.log"}, metrics=m,
                      qc={"ok": True, "notes": []})
