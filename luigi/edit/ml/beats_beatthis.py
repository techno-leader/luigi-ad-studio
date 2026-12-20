"""beats worker: Beat This! (CPJKU, MIT code and weights) beat and downbeat times.

Runs inside the ML environment: python -I beats_beatthis.py JOB.json
Job: {"audio": wav 22.05 kHz mono, "device", "checkpoint": path to the .ckpt, "sha256": expected hash, "out": json, "stats": json}
The checkpoint is loaded from a local file whose sha256 must match, so an upstream change can never alter results.
No DBN post-processing (that needs madmom); Beat This! is designed to work without it.
"""
import hashlib
import json
import os
import sys
import time
import wave

import numpy as np


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    return a, sr


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(job_path):
    import torch
    from beat_this.inference import Audio2Beats

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("audio", "out", "stats"):
        job[k] = os.path.join(base, job[k])
    ckpt = job["checkpoint"]
    if not os.path.isfile(ckpt):
        raise SystemExit(f"Beat This! checkpoint missing: {ckpt} (see luigi/edit/ml/requirements.txt)")
    if sha256(ckpt) != job["sha256"]:
        raise SystemExit("Beat This! checkpoint hash does not match the pinned one")
    dev = job["device"]
    t0 = time.time()
    a, sr = read_wav(job["audio"])
    model = Audio2Beats(checkpoint_path=ckpt, device=dev, float16=False, dbn=False)
    load_s = time.time() - t0
    t = time.time()
    with torch.inference_mode():
        beats, downbeats = model(a, sr)
    res = {"beats": [round(float(x), 4) for x in beats], "downbeats": [round(float(x), 4) for x in downbeats]}
    json.dump(res, open(job["out"], "w", encoding="utf-8"), indent=1)
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else (round(torch.mps.driver_allocated_memory() / 2**20) if dev == "mps" else 0)
    st = {"device": dev, "torch": torch.__version__, "load_model_s": round(load_s, 2), "predict_s": round(time.time() - t, 2),
          "total_s": round(time.time() - t0, 2), "peak_gpu_mb": peak, "audio_s": round(len(a) / sr, 3)}
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    print(f"  {len(beats)} beats, {len(downbeats)} downbeats in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
