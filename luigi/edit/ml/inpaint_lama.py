"""inpaint worker: LaMa (big-lama, Apache-2.0; TorchScript export from IOPaint, Apache-2.0) on one image.

Runs inside the ML environment: python -I inpaint_lama.py JOB.json
Job: {"image": png/jpg, "mask": png (white = fill), "checkpoint": .pt path, "sha256", "device": cuda|mps|cpu,
      "out": png, "stats": json}
The image is padded to a multiple of 8 (LaMa's Fourier blocks need it); only the masked pixels are taken from the
model, everything else is the input unchanged.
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


def pad8(a):
    h, w = a.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    return np.pad(a, ((0, ph), (0, pw)) + ((0, 0),) * (a.ndim - 2), mode="edge"), h, w


def main(job_path):
    import torch
    from PIL import Image

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    j = lambda p: os.path.join(base, p)  # noqa: E731
    if sha256(job["checkpoint"]) != job["sha256"]:
        raise SystemExit("LaMa checkpoint hash does not match the pinned one")
    dev = job["device"]
    t0 = time.time()
    model = torch.jit.load(job["checkpoint"], map_location="cpu").to(dev).eval()  # nosec B614: sha256-pinned TorchScript, not a pickle
    load_s = time.time() - t0
    img = np.asarray(Image.open(j(job["image"])).convert("RGB")).copy()
    mask = (np.asarray(Image.open(j(job["mask"])).convert("L")) > 127).astype(np.float32)
    ip, h, w = pad8(img)
    mp, _, _ = pad8(mask)
    t1 = time.time()
    with torch.inference_mode():
        x = torch.from_numpy(ip).permute(2, 0, 1)[None].float().div(255).to(dev)
        k = torch.from_numpy(mp)[None, None].to(dev)
        y = model(x, k)[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()[:h, :w]
    out = np.where(mask[..., None] > 0, y, img)
    Image.fromarray(out).save(j(job["out"]))
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else (round(torch.mps.driver_allocated_memory() / 2**20) if dev == "mps" else 0)
    st = {"device": dev, "torch": torch.__version__, "size": [w, h], "filled_share": round(float(mask.mean()), 4), "load_model_s": round(load_s, 2),
          "inpaint_s": round(time.time() - t1, 2), "total_s": round(time.time() - t0, 2), "peak_gpu_mb": peak}
    json.dump(st, open(j(job["stats"]), "w", encoding="utf-8"), indent=1)
    print(f"  inpaint {w}x{h} in {st['inpaint_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
