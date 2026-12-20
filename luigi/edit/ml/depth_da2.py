"""depth worker: Depth Anything V2 Small (Apache-2.0) per frame, then aligned and filtered over time.

Runs inside the ML environment: python -I depth_da2.py JOB.json
Job: {"frames": [jpg, ...] (relative to the job file), "model": HF id, "revision": commit, "device": cuda|mps|cpu,
      "batch": 4, "temporal": 0.6, "out": npz, "stats": json}

Depth Anything V2 predicts relative inverse depth (disparity: larger = nearer) one image at a time, so its scale and
offset wander from frame to frame. Each frame is fitted (scale and shift, least squares with the worst 20% of pixels
left out) to the filtered previous frame, then blended with it where the two agree (a moving subject keeps its new
depth). The clip is normalised once at the end: 0 = far, 1 = near (1st and 99th percentiles).

Writes out.npz: "disparity" float16 (n, h, w) at the model's working size, "raw_flicker" and "flicker" (n,) the mean
absolute change from the previous frame before and after the filter.
"""
import json
import os
import sys
import time

import numpy as np


def fit_scale_shift(src, ref, trim=0.2):
    """s, b minimising |s * src + b - ref| over the pixels, refitted once without the worst `trim` share."""
    x, y = src.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    keep = np.ones(len(x), bool)
    s, b = 1.0, 0.0
    for _ in range(2):
        A = np.c_[x[keep], np.ones(keep.sum())]
        (s, b), *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        r = np.abs(s * x + b - y)
        keep = r <= np.quantile(r, 1 - trim)
    return float(s), float(b)


def stabilise(raw, temporal=0.6):
    """Align every frame to the filtered one before it and blend where they agree; returns (filtered, raw flicker, flicker)."""
    raw = np.asarray(raw, np.float32)
    out = np.empty_like(raw)
    out[0] = raw[0]
    span = float(np.quantile(raw[0], 0.99) - np.quantile(raw[0], 0.01)) or 1.0
    tau = 0.05 * span
    for t in range(1, len(raw)):
        s, b = fit_scale_shift(raw[t], out[t - 1])
        cur = s * raw[t] + b
        w = temporal * np.exp(-np.abs(out[t - 1] - cur) / tau)
        out[t] = cur + w * (out[t - 1] - cur)
    lo, hi = np.quantile(out, 0.01), np.quantile(out, 0.99)
    out = np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1)
    rlo, rhi = np.quantile(raw, 0.01), np.quantile(raw, 0.99)
    rn = np.clip((raw - rlo) / max(rhi - rlo, 1e-6), 0, 1)
    flick = lambda a: [0.0] + [float(np.abs(a[t] - a[t - 1]).mean()) for t in range(1, len(a))]  # noqa: E731
    return out, flick(rn), flick(out)


def main(job_path):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    j = lambda p: os.path.join(base, p)  # noqa: E731
    dev = job["device"]
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(job["model"], revision=job["revision"])
    model = AutoModelForDepthEstimation.from_pretrained(job["model"], revision=job["revision"]).to(dev).eval()
    load_s = time.time() - t0
    t1 = time.time()
    raw = []
    frames = [j(p) for p in job["frames"]]
    bs = int(job.get("batch", 4))
    with torch.inference_mode():
        for i in range(0, len(frames), bs):
            ims = [Image.open(p).convert("RGB") for p in frames[i:i + bs]]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
            pred = model(pixel_values=x).predicted_depth.float()
            raw += list(pred.cpu().numpy())
    infer_s = time.time() - t1
    filt, rf, f = stabilise(np.stack(raw), float(job.get("temporal", 0.6)))
    np.savez_compressed(j(job["out"]), disparity=filt.astype(np.float16), raw_flicker=np.array(rf, np.float32), flicker=np.array(f, np.float32))
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else (round(torch.mps.driver_allocated_memory() / 2**20) if dev == "mps" else 0)
    st = {"device": dev, "torch": torch.__version__, "frames": len(frames), "size": [int(filt.shape[2]), int(filt.shape[1])], "load_model_s": round(load_s, 2),
          "infer_s": round(infer_s, 2), "total_s": round(time.time() - t0, 2), "fps_processed": round(len(frames) / max(infer_s, 1e-6), 2), "peak_gpu_mb": peak}
    json.dump(st, open(j(job["stats"]), "w", encoding="utf-8"), indent=1)
    print(f"  depth: {len(frames)} frames in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
