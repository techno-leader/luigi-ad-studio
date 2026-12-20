"""flow worker: RAFT large (torchvision, weights C_T_V2) optical flow between consecutive frames.

Runs inside the ML environment: python -I flow_raft.py JOB.json
Job: {"frames": npy uint8 (N, H, W, 3), H and W multiples of 8, "device", "checkpoint": .pth path, "sha256",
      "iters": 12, "batch": 4, "field_scale": 0.25, "out": npz, "stats": json}
Writes out.npz: "flow" float16 (N-1, 2, h, w) at field_scale (pixels of the analysis size, dx then dy), "mag" float16
(N-1, h, w), "mean", "p95", "camera" (N-1, 2: median dx, dy), "residual" (N-1: mean magnitude after removing camera).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(job_path):
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import raft_large

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("frames", "out", "stats"):
        job[k] = os.path.join(base, job[k])
    if sha256(job["checkpoint"]) != job["sha256"]:
        raise SystemExit("RAFT checkpoint hash does not match the pinned one")
    dev = job["device"]
    t0 = time.time()
    frames = np.load(job["frames"])
    n, h, w = frames.shape[:3]
    model = raft_large(weights=None, progress=False)
    model.load_state_dict(torch.load(job["checkpoint"], map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    load_s = time.time() - t0
    s = float(job.get("field_scale", 0.25))
    fh, fw = max(1, round(h * s)), max(1, round(w * s))
    flows, mags, means, p95s, cams, resid = [], [], [], [], [], []
    bs = int(job.get("batch", 4))
    t = time.time()

    def prep(x):
        return (torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 127.5) - 1.0

    with torch.inference_mode():
        for i in range(0, n - 1, bs):
            j = min(i + bs, n - 1)
            a, b = prep(frames[i:j]), prep(frames[i + 1:j + 1])
            fl = model(a, b, num_flow_updates=int(job.get("iters", 12)))[-1].float()
            mag = torch.linalg.vector_norm(fl, dim=1)
            cam = fl.flatten(2).median(dim=2).values
            res = torch.linalg.vector_norm(fl - cam[:, :, None, None], dim=1)
            means += mag.flatten(1).mean(1).cpu().tolist()
            p95s += torch.quantile(mag.flatten(1)[:, ::7], 0.95, dim=1).cpu().tolist()
            cams += cam.cpu().tolist()
            resid += res.flatten(1).mean(1).cpu().tolist()
            small = F.interpolate(fl, size=(fh, fw), mode="area") * s
            flows.append(small.half().cpu().numpy())
            mags.append(F.interpolate(mag[:, None], size=(fh, fw), mode="area")[:, 0].half().cpu().numpy())
    flow = np.concatenate(flows) if flows else np.zeros((0, 2, fh, fw), np.float16)
    mag = np.concatenate(mags) if mags else np.zeros((0, fh, fw), np.float16)
    np.savez_compressed(job["out"], flow=flow, mag=mag, mean=np.array(means, np.float32), p95=np.array(p95s, np.float32),
                        camera=np.array(cams, np.float32).reshape(-1, 2), residual=np.array(resid, np.float32))
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else (round(torch.mps.driver_allocated_memory() / 2**20) if dev == "mps" else 0)
    st = {"device": dev, "torch": torch.__version__, "pairs": n - 1, "size": [w, h], "field_size": [fw, fh], "load_model_s": round(load_s, 2),
          "flow_s": round(time.time() - t, 2), "total_s": round(time.time() - t0, 2), "pairs_per_s": round((n - 1) / max(time.time() - t, 1e-6), 2),
          "peak_gpu_mb": peak}
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    print(f"  {n - 1} flow fields in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
