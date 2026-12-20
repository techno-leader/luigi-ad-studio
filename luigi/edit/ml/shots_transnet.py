"""shots worker: TransNetV2 (MIT, PyTorch port transnetv2-pytorch) shot-boundary probabilities per frame.

Runs inside the ML environment: python -I shots_transnet.py JOB.json
Job: {"frames": npy of uint8 (N, 27, 48, 3) at the clip's own frame rate, "device", "out": npz, "stats": json}
Writes out.npz with "single" (cut probability per frame) and "many" (transition-region probability per frame).
The port warns that MPS gives results that differ from CPU, and the network is tiny at 48x27, so on a Mac it runs on CPU.
"""
import json
import os
import sys
import time

import numpy as np


def main(job_path):
    import torch
    from transnetv2_pytorch import TransNetV2

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("frames", "out", "stats"):
        job[k] = os.path.join(base, job[k])
    dev = "cuda" if job["device"] == "cuda" else "cpu"
    t0 = time.time()
    frames = np.load(job["frames"])
    torch.manual_seed(0)
    model = TransNetV2(device=dev)
    load_s = time.time() - t0
    t = time.time()
    with torch.inference_mode():
        single, many = model.predict_frames(torch.from_numpy(frames).to(dev), quiet=True)
    np.savez_compressed(job["out"], single=single.float().cpu().numpy(), many=many.float().cpu().numpy())
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else 0
    st = {"device": dev, "torch": torch.__version__, "frames": int(len(frames)), "load_model_s": round(load_s, 2),
          "predict_s": round(time.time() - t, 2), "total_s": round(time.time() - t0, 2), "peak_gpu_mb": peak}
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    print(f"  {len(frames)} frames in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
