"""faces worker: YuNet face boxes and five landmarks (OpenCV Zoo, MIT) per analysis frame, and a skin mask from a
colour model seeded on each face's cheeks (YCrCb chroma, Mahalanobis distance). No skin segmentation network: the
clean ones we found are trained on non-commercial face-parsing data, so the mask is ours and deterministic.

Runs inside the ML environment: python -I faces_yunet.py JOB.json
Job: {"frames": [jpg...], "model": onnx path, "score": 0.7, "mask_long": 320, "skin_sigma": 2.5, "out": json, "masks": npz, "stats": json}
Top-level imports are stdlib and numpy only, so the skin model is unit-tested without OpenCV.
"""
import json
import os
import sys
import time

import numpy as np

# a generic skin chroma prior (Cr, Cb), used before any face has been seen
PRIOR_MEAN = np.array([150.0, 112.0])
PRIOR_COV = np.array([[120.0, -40.0], [-40.0, 90.0]])


def ycrcb(rgb):
    """BT.601 full-range YCrCb of an RGB uint8 image, float32 (the JPEG convention)."""
    x = rgb.astype(np.float32)
    y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    cr = (x[..., 0] - y) * 0.713 + 128.0
    cb = (x[..., 2] - y) * 0.564 + 128.0
    return y, cr, cb


def cheek_samples(rgb, face):
    """Cr, Cb pixels from the two cheek patches of a face {box: [x, y, w, h] px, landmarks: [[x, y] * 5] px}."""
    _, cr, cb = ycrcb(rgb)
    h, w = cr.shape
    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = face["landmarks"]
    size = max(2, int(face["box"][2] * 0.08))
    pts = []
    for ex, ey, mx, my in ((rex, rey, rmx, rmy), (lex, ley, lmx, lmy)):
        cx, cy = int((ex + mx + nx) / 3), int((ey + my + ny) / 3)
        x0, x1 = max(0, cx - size), min(w, cx + size)
        y0, y1 = max(0, cy - size), min(h, cy + size)
        if x1 > x0 and y1 > y0:
            pts.append(np.stack([cr[y0:y1, x0:x1].ravel(), cb[y0:y1, x0:x1].ravel()], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 2), np.float32)


def skin_model(samples, prev=None, alpha=0.5):
    """(mean, cov) of skin chroma; blended with the previous frame's model so it does not flicker."""
    if len(samples) < 20:
        return prev if prev is not None else (PRIOR_MEAN, PRIOR_COV)
    mean = samples.mean(0)
    cov = np.cov(samples.T) + np.eye(2) * 4.0
    if prev is not None:
        mean = alpha * mean + (1 - alpha) * prev[0]
        cov = alpha * cov + (1 - alpha) * prev[1]
    return mean, cov


def skin_mask(rgb, model, sigma=2.5, y_range=(35, 245)):
    """Boolean mask of pixels within sigma Mahalanobis distance of the skin chroma model and in a sane luma range."""
    y, cr, cb = ycrcb(rgb)
    mean, cov = model
    inv = np.linalg.inv(cov)
    d0, d1 = cr - mean[0], cb - mean[1]
    md = inv[0, 0] * d0 * d0 + 2 * inv[0, 1] * d0 * d1 + inv[1, 1] * d1 * d1
    return (md <= sigma * sigma) & (y >= y_range[0]) & (y <= y_range[1])


def main(job_path):
    import cv2
    from PIL import Image

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    frames = [os.path.join(base, p) for p in job["frames"]]
    for k in ("out", "masks", "stats"):
        job[k] = os.path.join(base, job[k])
    t0 = time.time()
    first = np.asarray(Image.open(frames[0]).convert("RGB"))
    h, w = first.shape[:2]
    det = cv2.FaceDetectorYN.create(job["model"], "", (w, h), float(job.get("score", 0.7)), 0.3, 5000)
    ml = int(job.get("mask_long", 320))
    ms = ml / max(w, h)
    mw, mh = max(2, round(w * ms)), max(2, round(h * ms))
    per_frame, masks, prev, seeded = [], [], None, False
    for p in frames:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        _, found = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        faces = []
        for f in (found if found is not None else []):
            x, y, fw, fh = (float(v) for v in f[:4])
            lm = [[float(f[4 + 2 * i]), float(f[5 + 2 * i])] for i in range(5)]
            faces.append({"box": [x, y, fw, fh], "landmarks": lm, "score": float(f[14])})
        faces.sort(key=lambda f: -f["box"][2] * f["box"][3])
        small = np.asarray(Image.fromarray(rgb).resize((mw, mh), Image.BILINEAR))
        samples = np.concatenate([cheek_samples(rgb, f) for f in faces]) if faces else np.zeros((0, 2))
        prev = skin_model(samples, prev)
        seeded = seeded or len(samples) >= 20
        m = skin_mask(small, prev, float(job.get("skin_sigma", 2.5)))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masks.append(m.astype(bool))
        per_frame.append({"faces": [{"box": [round(f["box"][0] / w, 4), round(f["box"][1] / h, 4), round(f["box"][2] / w, 4), round(f["box"][3] / h, 4)],
                                     "landmarks": [[round(a / w, 4), round(b / h, 4)] for a, b in f["landmarks"]], "score": round(f["score"], 3)} for f in faces],
                          "skin": round(float(m.mean()), 4), "seeded": seeded})
    np.savez_compressed(job["masks"], skin=np.packbits(np.stack(masks), axis=-1), shape=np.array([len(masks), mh, mw]))
    json.dump({"size": [w, h], "mask_size": [mw, mh], "frames": per_frame}, open(job["out"], "w", encoding="utf-8"), indent=1)
    st = {"device": "cpu", "opencv": cv2.__version__, "frames": len(frames), "total_s": round(time.time() - t0, 2), "peak_gpu_mb": 0}
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    print(f"  {len(frames)} frames in {st['total_s']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
