"""track worker: OpenCV (Apache-2.0) point and planar tracking, stabilisation and the corner-pinned graphic.

Runs inside the ML environment: python -I track_cv.py JOB.json
Job: {"frames": [jpg, ...] (paths relative to the job file), "mode": "planar" | "points" | "stabilise",
      "ref": frame index the region and points are drawn on, "quad": [[x, y] x 4] (clockwise from top left) or null,
      "pin_quad": where the graphic goes on the reference frame (null = quad; the region tracked can be larger),
      "points": [[x, y], ...], "radius": half size of the patch tracked around each point,
      "features": 600, "quality": 0.005, "min_distance": 6, "win": 25, "levels": 4, "fb_max": 1.5, "ransac": 2.5,
      "smooth": 1.5 (Gaussian sigma in frames for the corners; 0 = off), "refine": true,
      "stab_smooth": 12 (sigma in frames; 0 = lock to the reference frame), "max_zoom": 1.25, "stab_out": dir,
      "pin_grow": px the pin area is grown by, "ecc": true (refine the pin area per frame by ECC), "pin_smooth": 0.8,
      "bend": degrees of cylinder the graphic wraps (0 = flat), "strips": 1 and "rows": 1 (more: the panel is cut into a
      grid of cells, each re-fitted by ECC, and the graphic warped as a mesh that follows a curved, tilting surface),
      "graphic": png path or "", "graphic_quad": [[x, y] x 4] in the graphic's pixels or null (its full rectangle),
      "blur_samples": 5, "shutter": 0.5, "pin_out": dir, "out": npz, "stats": json}

Planar tracking, drift-free: features inside the region on the reference frame are followed frame to frame with
pyramidal Lucas-Kanade and a forward-backward check; each frame's homography from the reference (RANSAC) predicts
where every reference feature should be, and a second Lucas-Kanade pass straight from the reference frame refines them
(points lost behind a finger come back as soon as they are visible). Corners are smoothed over time and the
homography is rebuilt from them, so the pin does not jitter. Works both ways from the reference frame.

Writes out.npz: "H" (n, 3, 3) reference -> frame, "corners" (n, 4, 2), "pin_corners" (n, 4, 2), "confidence" (n,) inlier share,
"points" (n, k, 2) and "point_confidence" (n, k) for mode points, "stab" (n, 2, 3) the stabilising affine for mode stabilise.
"""
import json
import os
import sys
import time

import numpy as np


# ---------------------------------------------------------------- pure numpy helpers (tested without OpenCV)
def gauss_smooth(x, sigma, weights=None):
    """Smooth along axis 0 with a Gaussian of sigma frames; weights down-weight bad frames. The ends are padded by
    point reflection (odd), so a steady move is kept right up to the first and last frame instead of easing off."""
    x = np.asarray(x, np.float64)
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    r = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w = np.ones(len(x)) if weights is None else np.clip(np.asarray(weights, np.float64), 1e-3, None)
    r = min(r, len(x) - 1)
    k = k[len(k) // 2 - r: len(k) // 2 + r + 1]
    pad = lambda a, odd: np.pad(a, [(r, r)] + [(0, 0)] * (a.ndim - 1), mode="reflect", reflect_type="odd" if odd else "even")  # noqa: E731
    xp, wp = pad(x, True), pad(w, False)
    wx = wp.reshape((-1,) + (1,) * (x.ndim - 1))
    num = np.stack([np.tensordot(k, (xp * wx)[i:i + 2 * r + 1], axes=(0, 0)) for i in range(len(x))])
    den = np.array([np.dot(k, wp[i:i + 2 * r + 1]) for i in range(len(x))])
    return num / den.reshape((-1,) + (1,) * (x.ndim - 1))


def apply_h(H, pts):
    """Points (k, 2) through a 3x3 homography."""
    p = np.asarray(pts, np.float64)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


def quad_h(src, dst):
    """The homography taking four points src to four points dst (direct linear transform, no OpenCV)."""
    a = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        a.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        a.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(a, np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def shrink_quad(quad, frac):
    """The quad pulled towards its centre by frac (features too close to the edge often sit on the background)."""
    q = np.asarray(quad, np.float64)
    c = q.mean(axis=0)
    return c + (q - c) * (1 - frac)


def square(pt, r):
    x, y = pt
    return [[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]]


def stab_zoom(corrections, w, h, max_zoom):
    """The smallest zoom (about the centre, at most max_zoom) that keeps every corrected frame's borders out of view."""
    need = 1.0
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    c = np.array([w / 2, h / 2])
    for A in corrections:
        A = np.asarray(A, np.float64)
        Ai = np.linalg.inv(np.r_[A, [[0, 0, 1]]])[:2]  # output pixel -> source pixel
        for z in np.arange(1.0, max_zoom + 1e-9, 0.005):
            src = (c + (corners - c) / z) @ Ai[:, :2].T + Ai[:, 2]
            if (src[:, 0] >= -0.5).all() and (src[:, 0] <= w + 0.5).all() and (src[:, 1] >= -0.5).all() and (src[:, 1] <= h + 0.5).all():
                need = max(need, z)
                break
        else:
            need = max_zoom
    return float(min(need, max_zoom))


def similarity_params(A):
    """(dx, dy, angle, log scale) of a 2x3 similarity."""
    A = np.asarray(A, np.float64)
    s = np.hypot(A[0, 0], A[1, 0])
    return np.array([A[0, 2], A[1, 2], np.arctan2(A[1, 0], A[0, 0]), np.log(max(s, 1e-9))])


def similarity_matrix(p):
    dx, dy, a, ls = p
    s = np.exp(ls)
    return np.array([[s * np.cos(a), -s * np.sin(a), dx], [s * np.sin(a), s * np.cos(a), dy]])


def compose(A, B):
    """2x3 affine A after B."""
    return (np.r_[A, [[0, 0, 1]]] @ np.r_[B, [[0, 0, 1]]])[:2]


# ---------------------------------------------------------------- OpenCV parts
def lk(cv2, a, b, pts, job, init=None):
    """Lucas-Kanade a -> b with a forward-backward check. Returns (new points, ok mask)."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    kw = {"winSize": (job["win"], job["win"]), "maxLevel": job["levels"], "criteria": crit}
    if init is not None:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, init.reshape(-1, 1, 2).astype(np.float32).copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
    else:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **kw)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
    fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < job["fb_max"])
    return p1.reshape(-1, 2), ok


def fit(cv2, src, dst, model, thr):
    """Model fit with RANSAC: homography or a 4-dof similarity. Returns (3x3, inlier mask) or (None, None)."""
    if len(src) < (4 if model == "homography" else 3):
        return None, None
    s, d = src.astype(np.float32), dst.astype(np.float32)
    if model == "homography":
        H, m = cv2.findHomography(s, d, cv2.RANSAC, thr, maxIters=2000, confidence=0.995)
    else:
        A, m = cv2.estimateAffinePartial2D(s, d, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=2000, confidence=0.995)
        H = None if A is None else np.r_[A, [[0, 0, 1]]]
    if H is None:
        return None, None
    return H, m.ravel().astype(bool)


def track_region(cv2, gray, ref, quad, job, model):
    """Reference -> frame transforms for one region, both directions from ref. Returns (H list, confidence list)."""
    n = len(gray)
    mask = np.zeros(gray[ref].shape, np.uint8)
    cv2.fillPoly(mask, [np.round(shrink_quad(quad, 0.04)).astype(np.int32)], 255)
    feats = cv2.goodFeaturesToTrack(gray[ref], maxCorners=job["features"], qualityLevel=job["quality"], minDistance=job["min_distance"], mask=mask, blockSize=7)
    if feats is None or len(feats) < 6:
        raise SystemExit(f"too few features inside the region on frame {ref} ({0 if feats is None else len(feats)}): draw a larger or more textured region")
    P0 = feats.reshape(-1, 2).astype(np.float64)
    H = [None] * n
    conf = [0.0] * n
    H[ref], conf[ref] = np.eye(3), 1.0
    min_pts = max(6, int(0.08 * len(P0)))
    for step in (1, -1):
        cur_ids, cur = np.arange(len(P0)), P0.copy()
        Hprev = np.eye(3)
        t = ref + step
        while 0 <= t < n:
            prev = t - step
            nxt, ok = lk(cv2, gray[prev], gray[t], cur, job)
            Hs, inl = fit(cv2, P0[cur_ids[ok]], nxt[ok], model, job["ransac"])
            if Hs is None or inl.sum() < min_pts:
                Hs = Hprev  # lost: hold the last good transform, flagged by a low confidence
            Ht, c = Hs, (0.0 if Hs is Hprev else float(inl.sum()) / len(P0))
            if job.get("refine", True):
                pred = apply_h(Hs, P0)
                ref_pts, ok2 = lk(cv2, gray[ref], gray[t], P0, job, init=pred)
                Hr, inl2 = fit(cv2, P0[ok2], ref_pts[ok2], model, job["ransac"])
                if Hr is not None and inl2.sum() >= min_pts and inl2.sum() >= 0.8 * (inl.sum() if inl is not None else 0):
                    Ht, c = Hr, float(inl2.sum()) / len(P0)
                    keep = np.flatnonzero(ok2)[inl2]
                    cur_ids, cur = keep, ref_pts[keep]
                else:
                    keep = np.flatnonzero(ok)[inl] if inl is not None and Hs is not Hprev else np.flatnonzero(ok)
                    cur_ids, cur = cur_ids[keep], nxt[keep]
            else:
                keep = np.flatnonzero(ok)[inl] if inl is not None and Hs is not Hprev else np.flatnonzero(ok)
                cur_ids, cur = cur_ids[keep], nxt[keep]
            if len(cur) < min_pts:  # re-seed every reference feature at its predicted place
                cur_ids, cur = np.arange(len(P0)), apply_h(Ht, P0)
            H[t], conf[t] = Ht, c
            Hprev = Ht
            t += step
    return H, conf, len(P0)


def grow_quad(quad, px):
    """The quad pushed outward by px along each corner's diagonal from the centre."""
    q = np.asarray(quad, np.float64)
    c = q.mean(axis=0)
    v = q - c
    return c + v * (1 + px / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6))


def bend_columns(width, bend_deg):
    """Source column for each output column of a flat graphic wrapped on a cylinder seen head-on: the graphic spans
    +-bend degrees of the cylinder, so its columns crowd together towards both sides (x ~ sin(angle))."""
    u = (np.arange(width, dtype=np.float64) + 0.5) / width
    if bend_deg <= 0:
        return u * width - 0.5
    phi = np.radians(bend_deg)
    a = np.arcsin(np.clip((2 * u - 1) * np.sin(phi), -1, 1))
    return (a + phi) / (2 * phi) * width - 0.5


def ecc_refine(cv2, gray, ref, region, Hs, iters=80, max_move=15.0, pad=40):
    """Each frame's homography re-fitted by ECC (enhanced correlation) on the pixels of `region` (the pin area and a
    small margin) of the reference frame: the panel itself is aligned, not the features around it. Works on a crop
    around the panel (fast), half size first, then full size; a fit that moves a corner more than max_move px from
    the track, or fails, keeps the track. Returns (homographies, correlation per frame, frames ECC changed)."""
    h, w = gray[ref].shape
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    out, cc_all, changed = [], [], 0
    for t, H in enumerate(Hs):
        if t == ref:
            out.append(np.eye(3))
            cc_all.append(1.0)
            continue
        pts = np.r_[region, apply_h(H, region)]
        x0, y0 = (np.floor(pts.min(axis=0)) - pad).astype(int).clip(0)
        x1, y1 = np.minimum(np.ceil(pts.max(axis=0)) + pad, [w, h]).astype(int)
        tmpl = gray[ref][y0:y1, x0:x1].astype(np.float32) / 255.0
        img = gray[t][y0:y1, x0:x1].astype(np.float32) / 255.0
        mask = np.zeros(tmpl.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(region - [x0, y0]).astype(np.int32)], 255)
        T = np.array([[1.0, 0, x0], [0, 1.0, y0], [0, 0, 1.0]])
        Hc = np.linalg.inv(T) @ H @ T
        S = np.diag([0.5, 0.5, 1.0])
        half = lambda a: cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)  # noqa: E731
        try:
            wh = (S @ Hc @ np.linalg.inv(S)).astype(np.float32)
            _, wh = cv2.findTransformECC(half(tmpl), half(img), wh, cv2.MOTION_HOMOGRAPHY, crit, (half(mask) > 127).astype(np.uint8) * 255, 3)
            wf = (np.linalg.inv(S) @ wh.astype(np.float64) @ S).astype(np.float32)
            cc, wf = cv2.findTransformECC(tmpl, img, wf, cv2.MOTION_HOMOGRAPHY, crit, mask, 3)
            Hn = T @ wf.astype(np.float64) @ np.linalg.inv(T)
            Hn = Hn / Hn[2, 2]
            if np.abs(apply_h(Hn, region) - apply_h(H, region)).max() > max_move:
                raise ValueError("ECC jumped")
            out.append(Hn)
            cc_all.append(float(cc))
            changed += 1
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            out.append(H)
            cc_all.append(0.0)
    return out, cc_all, changed


def grid_cells(quad, rows, cols):
    """The quad cut into rows x cols cells (bilinear in its corners), and the grid of their corners (rows+1, cols+1, 2)."""
    q = np.asarray(quad, np.float64)
    g = np.zeros((rows + 1, cols + 1, 2))
    for i in range(rows + 1):
        v = i / rows
        left, right = q[0] + (q[3] - q[0]) * v, q[1] + (q[2] - q[1]) * v
        for k in range(cols + 1):
            g[i, k] = left + (right - left) * k / cols
    cells = [np.array([g[i, k], g[i, k + 1], g[i + 1, k + 1], g[i + 1, k]]) for i in range(rows) for k in range(cols)]
    return cells, g


def mesh_points(Hcells, grid, rows, cols):
    """Per frame, every grid corner where its (up to four) neighbouring cells put it, averaged so the mesh never
    tears: (n_frames, rows+1, cols+1, 2)."""
    n = len(Hcells[0])
    out = np.zeros((n, rows + 1, cols + 1, 2))
    for t in range(n):
        for i in range(rows + 1):
            for k in range(cols + 1):
                hs = [Hcells[r * cols + c][t] for r in (i - 1, i) for c in (k - 1, k) if 0 <= r < rows and 0 <= c < cols]
                out[t, i, k] = np.mean([apply_h(h, [grid[i, k]])[0] for h in hs], axis=0)
    return out


def smooth_quad(H, quad, conf, sigma):
    corners = np.stack([apply_h(h, quad) for h in H])
    if sigma > 0:
        corners = gauss_smooth(corners, sigma, weights=np.asarray(conf) + 0.05)
    return corners, [quad_h(quad, c) for c in corners]


def stabilise(cv2, gray, job, quad):
    """Frame-to-frame similarity from background features, the camera path, its smoothed version, and the correction."""
    n = len(gray)
    h, w = gray[0].shape
    mask = None
    if quad is not None:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(quad)).astype(np.int32)], 255)
    steps = [np.array([[1.0, 0, 0], [0, 1.0, 0]])]
    conf = [1.0]
    for t in range(1, n):
        f = cv2.goodFeaturesToTrack(gray[t - 1], maxCorners=job["features"], qualityLevel=job["quality"], minDistance=job["min_distance"] * 3, mask=mask, blockSize=7)
        A, c = np.array([[1.0, 0, 0], [0, 1.0, 0]]), 0.0
        if f is not None and len(f) >= 8:
            p0 = f.reshape(-1, 2)
            p1, ok = lk(cv2, gray[t - 1], gray[t], p0, job)
            Hs, inl = fit(cv2, p0[ok], p1[ok], "similarity", job["ransac"])
            if Hs is not None:
                A, c = Hs[:2], float(inl.sum()) / len(p0)
        steps.append(A)
        conf.append(c)
    # camera path: frame 0 -> frame t, as similarity parameters
    path = [np.array([[1.0, 0, 0], [0, 1.0, 0]])]
    for A in steps[1:]:
        path.append(compose(A, path[-1]))
    params = np.stack([similarity_params(P) for P in path])
    params[:, 2] = np.unwrap(params[:, 2])
    ref = int(job["ref"])
    if job["stab_smooth"] > 0:
        target = gauss_smooth(params, job["stab_smooth"])
    else:
        target = np.repeat(params[ref:ref + 1], n, axis=0)
    corr = [compose(similarity_matrix(target[t]), np.linalg.inv(np.r_[path[t], [[0, 0, 1]]])[:2]) for t in range(n)]
    return corr, conf, params


def main(job_path):
    import cv2

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    j = lambda p: os.path.join(base, p)  # noqa: E731
    t0 = time.time()
    frames = [j(p) for p in job["frames"]]
    gray = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in frames]
    n = len(gray)
    h, w = gray[0].shape
    ref = min(max(int(job["ref"]), 0), n - 1)
    mode = job["mode"]
    out = {"confidence": np.zeros(n, np.float32)}
    stats = {"opencv": cv2.__version__, "frames": n, "mode": mode, "ref": ref}
    if mode == "planar":
        quad = np.asarray(job["quad"], np.float64)
        H, conf, nf = track_region(cv2, gray, ref, quad, job, "homography")
        corners, Hs = smooth_quad(H, quad, conf, float(job["smooth"]))
        pq = grow_quad(np.asarray(job.get("pin_quad") or quad, np.float64), float(job.get("pin_grow", 0)))
        Hp = Hs
        if job.get("ecc", True):
            region = grow_quad(pq, 0.08 * float(np.linalg.norm(pq[2] - pq[0])))  # the panel and a thin margin of label around it
            Hp, cc, changed = ecc_refine(cv2, gray, ref, region, Hs)
            stats.update(ecc_frames=changed, ecc_cc_mean=round(float(np.mean(cc)), 4), ecc_cc_min=round(float(np.min(cc)), 4))
            out["ecc_cc"] = np.asarray(cc, np.float32)
        pin_c = np.stack([apply_h(hh, pq) for hh in Hp])
        ns, nr = int(job.get("strips", 1)), int(job.get("rows", 1))
        mesh = None
        if ns > 1 or nr > 1:  # each cell of the panel re-fitted on its own: the mesh follows the bottle's curve and tilt
            cells, grid = grid_cells(pq, nr, ns)
            Hcells = []
            for k, cq in enumerate(cells):
                Hk, cck, nk = ecc_refine(cv2, gray, ref, grow_quad(cq, 4.0), Hp, max_move=float(job.get("cell_move", 8.0)))
                Hcells.append(Hk)
                stats[f"cell{k}_cc_mean"], stats[f"cell{k}_frames"] = round(float(np.mean(cck)), 4), nk
            mesh = mesh_points(Hcells, grid, nr, ns)
            if float(job.get("pin_smooth", 0.8)) > 0:
                mesh = gauss_smooth(mesh, float(job.get("pin_smooth", 0.8)))
            pin_c = np.stack([mesh[:, 0, 0], mesh[:, 0, -1], mesh[:, -1, -1], mesh[:, -1, 0]], axis=1)
            out["mesh"] = mesh.astype(np.float32)
        elif float(job.get("pin_smooth", 0.8)) > 0:
            pin_c = gauss_smooth(pin_c, float(job.get("pin_smooth", 0.8)))
        out.update(H=np.stack(Hs).astype(np.float64), corners=corners.astype(np.float32), confidence=np.asarray(conf, np.float32),
                   pin_corners=pin_c.astype(np.float32))
        stats["features"] = nf
    elif mode == "points":
        pts_all, conf_all = [], []
        for p in job["points"]:
            q = np.asarray(square(p, float(job["radius"])), np.float64)
            H, conf, _ = track_region(cv2, gray, ref, q, job, "similarity")
            path = np.stack([apply_h(hh, [p])[0] for hh in H])
            if float(job["smooth"]) > 0:
                path = gauss_smooth(path, float(job["smooth"]), weights=np.asarray(conf) + 0.05)
            pts_all.append(path)
            conf_all.append(conf)
        out["points"] = np.stack(pts_all, axis=1).astype(np.float32)
        out["point_confidence"] = np.asarray(conf_all, np.float32).T  # (n, k)
        out["confidence"] = np.mean(np.asarray(conf_all), axis=0).astype(np.float32)
    elif mode == "stabilise":
        corr, conf, params = stabilise(cv2, gray, job, job.get("quad"))
        z = stab_zoom(corr, w, h, float(job["max_zoom"]))
        Z = np.array([[z, 0, (1 - z) * w / 2], [0, z, (1 - z) * h / 2]])
        final = [compose(Z, A) for A in corr]
        os.makedirs(j(job["stab_out"]), exist_ok=True)
        for t, A in enumerate(final):
            im = cv2.imread(frames[t], cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(j(job["stab_out"]), f"s{t + 1:05d}.jpg"), cv2.warpAffine(im, A, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        out.update(stab=np.stack(final).astype(np.float32), confidence=np.asarray(conf, np.float32), path=params.astype(np.float32))
        stats["zoom"] = round(z, 4)
    else:
        raise SystemExit(f"unknown mode {mode}")
    stats["track_s"] = round(time.time() - t0, 2)
    if mode == "planar" and job.get("graphic"):
        t1 = time.time()
        stats["pinned"] = pin(cv2, j(job["graphic"]), job.get("graphic_quad"), out["pin_corners"], (w, h), int(job["blur_samples"]), float(job["shutter"]), j(job["pin_out"]),
                              float(job.get("bend", 0)), out.get("mesh"))
        stats["pin_s"] = round(time.time() - t1, 2)
    np.savez_compressed(j(job["out"]), **out)
    stats["total_s"] = round(time.time() - t0, 2)
    json.dump(stats, open(j(job["stats"]), "w", encoding="utf-8"), indent=1)
    print(f"  track {mode}: {n} frames in {stats['total_s']} s", flush=True)


def pin(cv2, graphic, gquad, corners, size, samples, shutter, out_dir, bend=0.0, mesh=None):
    """The graphic corner-pinned on every frame (premultiplied warp, so no dark fringe), with motion blur: the
    average of `samples` warps spread over the shutter (a share of the frame interval, centred on the frame).
    bend (degrees) first wraps the graphic on a cylinder (columns crowd towards the sides), for a round bottle.
    mesh (n, rows + 1, cols + 1, 2): the graphic is cut into the same cells and each one pinned to its own quad
    (cells overlap by 2 px and go down with "over", so no seam shows)."""
    g = cv2.imread(graphic, cv2.IMREAD_UNCHANGED)
    if g is None:
        raise SystemExit(f"cannot read the graphic {graphic}")
    if g.ndim == 2:
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGRA)
    elif g.shape[2] == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2BGRA)
    g = g.astype(np.float32) / 255.0
    g[..., :3] *= g[..., 3:4]
    gh, gw = g.shape[:2]
    if bend > 0:
        mx = np.tile(bend_columns(gw, bend).astype(np.float32), (gh, 1))
        my = np.tile(np.arange(gh, dtype=np.float32)[:, None], (1, gw))
        g = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    os.makedirs(out_dir, exist_ok=True)
    n = len(corners)
    w, h = size
    if mesh is None:
        src = np.asarray(gquad if gquad else [[0, 0], [gw, 0], [gw, gh], [0, gh]], np.float64)
        pieces = [(g, src, lambda c: c)]
        geo = np.asarray(corners, np.float64)
    else:
        nr, ns = mesh.shape[1] - 1, mesh.shape[2] - 1
        pieces = []
        cols, rws = np.arange(gw), np.arange(gh)
        for i in range(nr):
            for k in range(ns):
                x0, x1, y0, y1 = gw * k / ns, gw * (k + 1) / ns, gh * i / nr, gh * (i + 1) / nr
                sl = g.copy()
                sl[:, (cols < x0 - 2) | (cols > x1 + 2)] = 0
                sl[(rws < y0 - 2) | (rws > y1 + 2)] = 0
                src = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
                pieces.append((sl, src, (lambda ii, kk: lambda m: np.array([m[ii, kk], m[ii, kk + 1], m[ii + 1, kk + 1], m[ii + 1, kk]]))(i, k)))
        geo = np.asarray(mesh, np.float64)
    for t in range(n):
        acc = np.zeros((h, w, 4), np.float32)
        offs = [0.0] if samples <= 1 or n < 2 else list(np.linspace(-shutter / 2, shutter / 2, samples))
        for o in offs:
            a, b = (t, t + 1) if o >= 0 else (t, t - 1)
            b = min(max(b, 0), n - 1)
            c = geo[a] + (geo[b] - geo[a]) * abs(o)
            layer = np.zeros((h, w, 4), np.float32)
            for img, src, dst_of in pieces:
                wp = cv2.warpPerspective(img, quad_h(src, dst_of(c)), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                layer = wp + layer * (1 - wp[..., 3:4])
            acc += layer
        acc /= len(offs)
        a = acc[..., 3:4]
        rgb = np.where(a > 1e-4, acc[..., :3] / np.maximum(a, 1e-4), 0)
        im = np.concatenate([rgb, a], axis=2)
        cv2.imwrite(os.path.join(out_dir, f"p{t + 1:05d}.png"), np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return n


if __name__ == "__main__":
    main(sys.argv[1])
