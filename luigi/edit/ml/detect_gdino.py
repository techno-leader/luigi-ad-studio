"""detect worker: Grounding DINO (Apache-2.0) boxes for a text phrase on a few frames, and how much of each box lies
inside a mask. cleanplate uses it to check that the removed object is really gone from the clean plate.

Runs inside the ML environment: python -I detect_gdino.py JOB.json
Job: {"frames": [png...], "masks": [png...] (same count, white = the removed area), "phrase": "person",
      "model": HF id, "revision": commit, "device": cuda|mps|cpu, "threshold": 0.35, "out": json, "stats": json}
Out: [{"frame": i, "boxes": [{"box": [x0, y0, x1, y1], "score": s, "inside": fraction of the box in the mask}]}]
"""
import json
import os
import sys
import time

import numpy as np


def inside_fraction(mask, box):
    """Fraction (0..1) of box [x0, y0, x1, y1] covered by the white part of a boolean mask."""
    h, w = mask.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def main(job_path):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    j = lambda p: os.path.join(base, p)  # noqa: E731
    dev = job["device"]
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(job["model"], revision=job["revision"])
    model = AutoModelForZeroShotObjectDetection.from_pretrained(job["model"], revision=job["revision"]).to(dev).eval()
    phrases = job.get("phrases") or [job["phrase"]]    # several phrases: each frame is asked once per phrase, and each box says which
    thr = float(job.get("threshold", 0.35))
    masks = job.get("masks") or [None] * len(job["frames"])
    out = []
    for i, (fp, mp) in enumerate(zip(job["frames"], masks, strict=True)):
        im = Image.open(j(fp)).convert("RGB")
        mask = np.asarray(Image.open(j(mp)).convert("L").resize(im.size, Image.NEAREST)) >= 128 if mp else None
        boxes = []
        for ph in phrases:
            text = ph.strip().lower().rstrip(".") + "."
            inputs = proc(images=im, text=text, return_tensors="pt").to(dev)
            with torch.no_grad():
                o = model(**inputs)
            res = proc.post_process_grounded_object_detection(o, inputs["input_ids"], threshold=thr, text_threshold=0.25,
                                                              target_sizes=[(im.height, im.width)])[0]
            for b, s in zip(res["boxes"], res["scores"], strict=True):
                bb = [round(float(v)) for v in b]
                boxes.append({"box": bb, "score": round(float(s), 3), "phrase": ph, **({"inside": round(inside_fraction(mask, bb), 3)} if mask is not None else {})})
        out.append({"frame": i, "boxes": sorted(boxes, key=lambda d: -d["score"])})
    json.dump(out, open(j(job["out"]), "w", encoding="utf-8"), indent=1)
    st = {"device": dev, "torch": torch.__version__, "frames": len(out), "total_s": round(time.time() - t0, 2)}
    json.dump(st, open(j(job["stats"]), "w", encoding="utf-8"), indent=1)
    print(f"  detect: {len(out)} frames in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
