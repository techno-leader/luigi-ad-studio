"""matte worker v1 (P2): track, re-prompt on keyframes, clean, motion-adaptive trimap, matting model, flow-warped
temporal filter, foreground colour and despill.

Runs inside the ML environment: python -I matte_v1.py JOB.json   (paths in the job are relative to the job file)

Stages, each freeing its model before the next so the 6 GB laptop card holds one model at a time:
  1. detect    Grounding DINO turns text into a box on the prompt frame, looks again on every keyframe, finds hair
  2. track     SAM 2.1 / EdgeTAM (box or point prompts), SAM 3 (text, local, gated weights) or masks from outside
               (the fal SAM 3.1 backend decodes them before the worker runs). Re-prompt: a keyframe where the track
               and the detection disagree (IoU under the threshold) or where a new instance of the prompt appears
               is seeded and tracked again both ways. Low-confidence frames are logged
  3. flow      RAFT (C_T_V2 weights) at half resolution, both directions between neighbours, with a forward-backward confidence
  4. clean     per object: drop specks (components under a share of the largest); fill pockets in the union (a held
               product the tracker left out; at the frame edge only if it moves against the background)
  5. trimap    unknown band = edge_band + flow_gain x flow magnitude, at least hair_band inside hair boxes
  6. matting   ViTMatte on the trimap (tiled on small GPUs), BiRefNet HR matting without a trimap, or the P0
               guided filter
  7. temporal  each frame is blended with its two neighbours warped by the flow, only inside the unknown band and
               weighted by warp confidence (no lag, no ghost where the flow is wrong)
  8. colour    foreground colour by blur fusion (straight, unmultiplied) and a despill of the background's tint
"""
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image


def log(msg):
    print(msg, flush=True)


def free(dev):
    import gc

    import torch
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    elif dev == "mps":
        torch.mps.empty_cache()


def peak_mb(dev):
    """Peak memory since the last call (CUDA: allocated by tensors, reset after reading so each stage has its own;
    MPS: what the driver holds now)."""
    import torch
    if dev == "cuda":
        v = round(torch.cuda.max_memory_allocated() / 2**20)
        torch.cuda.reset_peak_memory_stats()
        return v
    if dev == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**20)
    return 0


# ------------------------------------------------------------------ geometry helpers (numpy, no model)
def bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def clean_object(mask, min_component):
    """Keep the largest connected component and any other at least min_component of its size (1.0 = largest only)."""
    import cv2
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return m.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(1, min_component * big)
    keep[1 + int(areas.argmax())] = True
    return keep[lab]


def fill_holes(mask, hole_max, close_px=15, edge_share=0.9, motion=None, min_motion=8.0, speck_px=2000, log_list=None):
    """Fill background pockets inside the subject: a held product the tracker left out, a gap a fast hand opened.
    A pocket is a background region of the mask after a closing of close_px (which seals thin gaps between
    fingers) that is smaller than hole_max x the subject's area and touches the frame edge along less than
    edge_share of its outline. Pockets over speck_px must also move against the background: the median of motion
    (flow magnitude relative to the background's own flow) over the pocket at least min_motion px. A still pocket
    is real background seen between an arm and the body or the frame edge. Without motion, enclosed pockets are
    filled and edge pockets are left alone. Returns the filled mask and the number of pixels added."""
    import cv2
    m = mask.astype(np.uint8)
    h, w = m.shape
    area = int(m.sum())
    if area == 0:
        return mask.astype(bool), 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k) if close_px > 0 else m
    inv = (1 - closed).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = closed.copy()  # the closing itself only seals gaps; it is kept only where a pocket is filled
    keep_close = np.zeros_like(m)
    border = np.zeros((h, w), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    for c in range(1, n):
        a = int(st[c, cv2.CC_STAT_AREA])
        if a > hole_max * area:
            continue
        comp = lab == c
        x, y, bw, bh = st[c, 0], st[c, 1], st[c, 2], st[c, 3]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        share = 0.0
        if touches:
            sub = comp[max(0, y - 1):y + bh + 1, max(0, x - 1):x + bw + 1].astype(np.uint8)
            outline = int(sub.sum() - cv2.erode(sub, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1).sum())
            share = int((comp & border).sum()) / max(outline, 1)
        mv = float(np.median(motion[comp])) if motion is not None else -1.0
        if touches:
            ok = share < edge_share and mv >= min_motion
        else:
            ok = a <= speck_px or motion is None or mv >= min_motion
        if log_list is not None and a > speck_px:
            log_list.append({"area": a, "edge": bool(touches), "edge_share": round(float(share), 3), "motion": round(mv, 1), "filled": bool(ok)})
        if not ok:
            continue
        keep_close |= cv2.dilate(comp.astype(np.uint8), k)
        out[comp] = 1
    # pockets are filled; elsewhere the original edge stands (the closing must not round off real concave edges)
    res = np.where(keep_close > 0, out, m).astype(bool) | mask.astype(bool)
    # specks: small enclosed holes of the original mask (the closing swallowed them above) always close
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats((~res).astype(np.uint8), connectivity=4)
    for c in range(1, n2):
        x, y, bw, bh, a = st2[c]
        if a <= speck_px and x > 0 and y > 0 and x + bw < w and y + bh < h:
            res[lab2 == c] = True
    return res, int(res.sum()) - area


# ------------------------------------------------------------------ detection
class Detector:
    def __init__(self, model_id, rev, dev):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_id, revision=rev)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, revision=rev).to(dev).eval()
        self.dev = dev

    def __call__(self, frame, phrase, threshold=0.3):
        """All boxes for phrase on frame, best first: [(box, score)]."""
        import torch
        text = phrase.strip().lower().rstrip(".") + "."
        inputs = self.proc(images=Image.fromarray(frame), text=text, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            out = self.model(**inputs)
        res = self.proc.post_process_grounded_object_detection(out, inputs["input_ids"], threshold=threshold, text_threshold=0.25,
                                                               target_sizes=[frame.shape[:2]])[0]
        dets = [([round(float(v)) for v in b], float(s)) for b, s in zip(res["boxes"], res["scores"], strict=True)]
        return sorted(dets, key=lambda d: -d[1])


# ------------------------------------------------------------------ tracking
def nearest_choice(f, prompts):
    """For frame f and an object's prompt frames, which pass owns it: 'fwd' (a prompt at or before f is nearer),
    'bwd', or 'both' on a tie."""
    before = [p for p in prompts if p <= f]
    after = [p for p in prompts if p >= f]
    df = f - max(before) if before else math.inf
    db = min(after) - f if after else math.inf
    return "fwd" if df < db else "bwd" if db < df else "both"


def track_sam2(job, frames, objs, dev, dt, st):
    """SAM 2.1 or EdgeTAM video tracking. objs carry 'prompts': [{'frame', 'box' | 'points', 'labels'}].
    Returns probs[obj][frame] (uint8 0..255 numpy or None) and scores[obj][frame] (object presence 0..1)."""
    import torch
    from transformers import Sam2VideoProcessor
    if job["tracker"] == "edgetam":
        from transformers import EdgeTamVideoModel as VideoModel
    else:
        from transformers import Sam2VideoModel as VideoModel
    mid = job["tracker_model"]
    t = time.time()
    model = VideoModel.from_pretrained(mid, revision=job["revisions"][mid]).to(dev, dtype=dt).eval()
    proc = Sam2VideoProcessor.from_pretrained(mid, revision=job["revisions"][mid])
    sess = proc.init_video_session(video=frames, inference_device=dev, video_storage_device=job.get("storage", "cpu"), dtype=dt)
    st["load_model_s"] = round(time.time() - t, 2)
    n, (h, w) = len(frames), frames[0].shape[:2]
    no = len(objs)
    passes = {"fwd": [[None] * n for _ in range(no)], "bwd": [[None] * n for _ in range(no)]}
    scores = {"fwd": [[None] * n for _ in range(no)], "bwd": [[None] * n for _ in range(no)]}
    cond = [[None] * n for _ in range(no)]

    def keep(store, sc, out, ids):
        m = proc.post_process_masks([out.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
        p = torch.sigmoid(m.float())[:, 0]
        s = torch.sigmoid(out.object_score_logits.float().reshape(-1)) if out.object_score_logits is not None else torch.ones(p.shape[0])
        for k, oid in enumerate(ids):
            store[oid - 1][out.frame_idx] = (p[k] * 255).round().byte().cpu().numpy()
            sc[oid - 1][out.frame_idx] = float(s[min(k, len(s) - 1)])

    prompt_frames = sorted({p["frame"] for o in objs for p in o["prompts"]})
    with torch.inference_mode():
        for f in prompt_frames:
            for oid, o in enumerate(objs, 1):
                for p in o["prompts"]:
                    if p["frame"] != f:
                        continue
                    if "box" in p:
                        proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=f, obj_ids=oid, input_boxes=[[p["box"]]])
                    else:
                        proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=f, obj_ids=oid,
                                                             input_points=[[[list(q) for q in p["points"]]]],
                                                             input_labels=[[list(p.get("labels", [1] * len(p["points"])))]])
                    # run the frame after each object's seed: two objects added to one frame before a run break
                    # transformers 5.x SAM 2 ("maskmem_features ... cannot be empty")
                    out = model(inference_session=sess, frame_idx=f)
                    keep(cond, scores["fwd"], out, list(sess.obj_ids))
        for direction, start, rev in (("fwd", prompt_frames[0], False), ("bwd", prompt_frames[-1], True)):
            if rev and prompt_frames[-1] == 0:
                continue
            for out in model.propagate_in_video_iterator(sess, start_frame_idx=start, reverse=rev):
                keep(passes[direction], scores[direction], out, list(sess.obj_ids))
                if out.frame_idx % 30 == 0:
                    log(f"  {direction} frame {out.frame_idx} / {n}")
    del model, sess
    free(dev)
    probs = [[None] * n for _ in range(no)]
    pres = [[0.0] * n for _ in range(no)]
    for k, o in enumerate(objs):
        pf = sorted({p["frame"] for p in o["prompts"]})
        for f in range(n):
            if cond[k][f] is not None and f in pf:
                probs[k][f], pres[k][f] = cond[k][f], 1.0
                continue
            c = nearest_choice(f, pf)
            a, b = passes["fwd"][k][f], passes["bwd"][k][f]
            if c == "fwd" and a is not None:
                probs[k][f], pres[k][f] = a, scores["fwd"][k][f]
            elif c == "bwd" and b is not None:
                probs[k][f], pres[k][f] = b, scores["bwd"][k][f]
            else:
                cand = [(x, s) for x, s in ((a, scores["fwd"][k][f]), (b, scores["bwd"][k][f])) if x is not None]
                if cand:
                    probs[k][f] = np.maximum.reduce([x for x, _ in cand])
                    pres[k][f] = max(s or 0.0 for _, s in cand)
    return probs, pres


def merge_corrections(objs, probs, pres, keep_n, n):
    """Objects past keep_n are corrections of objs[k]["parent"]: each frame takes the member (parent or one of its
    corrections) whose seed frame is nearest, so a correction owns the frames around its keyframe."""
    for k in range(keep_n):
        fam = [k] + [j for j in range(keep_n, len(objs)) if objs[j].get("parent") == k]
        if len(fam) == 1:
            continue
        seeds = {j: [p["frame"] for p in objs[j]["prompts"]] for j in fam}
        for f in range(n):
            best = min(fam, key=lambda j: (min(abs(f - s) for s in seeds[j]), j))
            if probs[best][f] is not None:
                probs[k][f], pres[k][f] = probs[best][f], pres[best][f]
    return probs[:keep_n], pres[:keep_n]


def track_sam3(job, frames, objs, dev, dt, st):
    """SAM 3 video: text prompts detect and track every instance on every frame (gated weights; needs the licence
    accepted on Hugging Face and a token). Objects given as boxes or points are not supported here."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    mid = job["tracker_model"]
    t = time.time()
    model = Sam3VideoModel.from_pretrained(mid, revision=job["revisions"][mid]).to(dev, dtype=dt).eval()
    proc = Sam3VideoProcessor.from_pretrained(mid, revision=job["revisions"][mid])
    sess = proc.init_video_session(video=frames, inference_device=dev, video_storage_device=job.get("storage", "cpu"), dtype=dt)
    st["load_model_s"] = round(time.time() - t, 2)
    texts = [o["prompt"] for o in objs]
    proc.add_text_prompt(sess, texts)
    n = len(frames)
    probs = [[None] * n for _ in objs]
    pres = [[0.0] * n for _ in objs]
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(sess, start_frame_idx=0):
            pp = proc.postprocess_outputs(sess, out)
            ids = [int(i) for i in pp["object_ids"]]
            for k, txt in enumerate(texts):
                mine = [ids.index(i) for i in pp["prompt_to_obj_ids"].get(txt, []) if i in ids]
                if mine:
                    m = pp["masks"][mine].float().amax(0)
                    probs[k][out.frame_idx] = (m * 255).round().byte().cpu().numpy()
                    pres[k][out.frame_idx] = float(pp["scores"][mine].max())
    del model, sess
    free(dev)
    return probs, pres


def load_external(job, n, h, w):
    """Masks decoded from a hosted tracker (one combined mask per frame)."""
    probs = [[None] * n]
    for i, p in enumerate(job["masks_in"]):
        a = np.asarray(Image.open(p).convert("L").resize((w, h), Image.BILINEAR))
        probs[0][i] = a
    return probs, [[1.0 if probs[0][i] is not None and probs[0][i].max() > 127 else 0.0 for i in range(n)]]


# ------------------------------------------------------------------ flow
def compute_flow(frames, dev, model_name, st):
    """RAFT both directions between neighbours at half size. Returns per pair t: fw (t->t+1) and bw (t+1->t) as
    float16 [2, h2, w2] in full-resolution pixels, plus confidence of each in 0..1 (forward-backward check and
    photometric error)."""
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, Raft_Small_Weights, raft_large, raft_small
    # C_T_V2: trained on FlyingChairs + FlyingThings3D only (the default C_T_SKHT_V2 adds KITTI and Sintel, whose
    # data licences are non-commercial); the same checkpoint the P1 flow capability pins
    fn, wts = (raft_small, Raft_Small_Weights.C_T_V2) if model_name == "raft_small" else (raft_large, Raft_Large_Weights.C_T_V2)
    model = fn(weights=wts).to(dev).eval()
    n, (h, w) = len(frames), frames[0].shape[:2]
    h2, w2 = max(8, round(h / 2 / 8) * 8), max(8, round(w / 2 / 8) * 8)
    sx, sy = w / w2, h / h2

    def small(i):
        x = torch.from_numpy(frames[i]).to(dev).permute(2, 0, 1)[None].float() / 255.0
        return F.interpolate(x, size=(h2, w2), mode="bilinear", align_corners=False)

    fw, bw, cfw, cbw = [], [], [], []
    t0 = time.time()
    with torch.inference_mode():
        prev = small(0)
        for t in range(n - 1):
            nxt = small(t + 1)
            fl = model(torch.cat([prev, nxt]) * 2 - 1, torch.cat([nxt, prev]) * 2 - 1, num_flow_updates=12)[-1]
            f_fw, f_bw = fl[0:1], fl[1:2]
            c_fw = warp_confidence(f_fw, f_bw, prev, nxt)
            c_bw = warp_confidence(f_bw, f_fw, nxt, prev)
            scale = torch.tensor([sx, sy], device=dev).view(1, 2, 1, 1)
            fw.append((f_fw * scale)[0].half().cpu())
            bw.append((f_bw * scale)[0].half().cpu())
            cfw.append(c_fw[0, 0].half().cpu())
            cbw.append(c_bw[0, 0].half().cpu())
            prev = nxt
            if t % 30 == 0:
                log(f"  flow {t} / {n - 1}")
    st["flow_s"] = round(time.time() - t0, 2)
    st["flow_size"] = [w2, h2]
    del model
    free(dev)
    return fw, bw, cfw, cbw


def warp(x, flow):
    """Sample x [B,C,H,W] at p + flow(p); flow [B,2,H,W] in pixels of x."""
    import torch
    import torch.nn.functional as F
    b, _, hh, ww = x.shape
    yy, xx = torch.meshgrid(torch.arange(hh, device=x.device, dtype=x.dtype), torch.arange(ww, device=x.device, dtype=x.dtype), indexing="ij")
    gx = (xx + flow[:, 0]) / max(ww - 1, 1) * 2 - 1
    gy = (yy + flow[:, 1]) / max(hh - 1, 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def warp_confidence(f_ab, f_ba, a, b):
    """Confidence of warping b into a's frame with f_ab: forward-backward consistency (Sundaram et al. 2010) times a
    photometric check. [1,1,H,W] in 0..1."""
    import torch
    back = warp(f_ba, f_ab)
    err = ((f_ab + back) ** 2).sum(1, keepdim=True)
    mag = (f_ab ** 2).sum(1, keepdim=True) + (back ** 2).sum(1, keepdim=True)
    c_fb = torch.exp(-err / (0.01 * mag + 0.5))
    pe = (a - warp(b, f_ab)).abs().mean(1, keepdim=True)
    c_pe = torch.exp(-((pe / 0.08) ** 2))
    return c_fb * c_pe


def up(x, h, w, dev):
    """[C,h2,w2] half tensor on cpu -> [1,C,h,w] float on dev."""
    import torch.nn.functional as F
    t = x.to(dev).float()[None]
    return F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)


# ------------------------------------------------------------------ trimap
def trimap(hard, mag, hair_boxes, p):
    """hard: bool mask. mag: flow magnitude in pixels (full size). Unknown = within r(x) of the edge, where
    r = edge_band + flow_gain * magnitude, at least hair_band inside hair boxes, at most band_max. 0/128/255."""
    import cv2
    h, w = hard.shape
    r = np.full((h, w), float(p["edge_band"]), np.float32)
    if mag is not None:
        r += float(p["flow_gain"]) * mag
    for b in hair_boxes:
        x0, y0, x1, y1 = (max(0, int(v)) for v in b)
        r[y0:y1, x0:x1] = np.maximum(r[y0:y1, x0:x1], float(p["hair_band"]))
    r = cv2.blur(r, (31, 31))  # no step where a hair box ends
    r = np.minimum(r, float(p["band_max"]))
    m = hard.astype(np.uint8)
    d_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)  # background pixels: distance to the subject
    d_in = cv2.distanceTransform(m, cv2.DIST_L2, 5)  # subject pixels: distance to the background
    tri = np.where(m > 0, 255, 0).astype(np.uint8)
    r_in = float(p["edge_band"]) + 0.5 * (r - float(p["edge_band"]))  # motion widens the outside more than the inside
    unknown = ((m == 0) & (d_out <= r)) | ((m > 0) & (d_in <= r_in))
    tri[unknown] = 128
    return tri


# ------------------------------------------------------------------ matting
def bucket_span(a, b, size, step=256):
    """Grow [a, b) to a multiple of step (or the whole axis), staying inside [0, size). Matting crops then come in
    a few sizes: on MPS every new input shape compiles and caches another Metal graph, and a crop that changed size
    every frame (pump_macro) held 24 GB and swapped."""
    want = min(size, -(-(b - a) // step) * step)
    a = max(0, min(a - (want - (b - a)) // 2, size - want))
    return a, a + want


class VitMatte:
    def __init__(self, model_id, rev, dev, dtype, tile):
        from transformers import VitMatteForImageMatting
        self.model = VitMatteForImageMatting.from_pretrained(model_id, revision=rev).to(dev, dtype=dtype).eval()
        self.dev, self.dtype, self.tile = dev, dtype, tile

    def _run(self, img, tri):
        """img uint8 HxWx3, tri uint8 HxW; dims padded to 32. Returns alpha float32 HxW."""
        import torch
        import torch.nn.functional as F
        h, w = tri.shape
        x = torch.from_numpy(img).to(self.dev).permute(2, 0, 1).float() / 255.0
        x = (x - 0.5) / 0.5
        t = torch.from_numpy(tri).to(self.dev).float()[None] / 255.0
        inp = torch.cat([x, t], 0)[None]
        ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
        inp = F.pad(inp, (0, pw, 0, ph), mode="reflect" if min(h, w) > max(ph, pw) else "constant")
        with torch.inference_mode():
            a = self.model(pixel_values=inp.to(self.dtype)).alphas
        return a[0, 0, :h, :w].float().cpu().numpy()

    def __call__(self, img, tri):
        unk = tri == 128
        out = (tri == 255).astype(np.float32)
        b = bbox(unk)
        if b is None:
            return out
        h, w = tri.shape
        pad = 64
        x0, y0, x1, y1 = max(0, b[0] - pad), max(0, b[1] - pad), min(w, b[2] + pad), min(h, b[3] + pad)
        x0, x1 = bucket_span(x0, x1, w)
        y0, y1 = bucket_span(y0, y1, h)
        ci, ct = img[y0:y1, x0:x1], tri[y0:y1, x0:x1]
        if not self.tile or max(ct.shape) <= self.tile:
            a = self._run(ci, ct)
        else:
            a = self._tiled(ci, ct)
        sub = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = np.where(ct == 128, np.clip(a, 0, 1), sub)
        return out

    def _tiled(self, img, tri):
        """Overlapping tiles with a linear feather, so a small GPU never holds the whole frame's attention."""
        h, w = tri.shape
        T, ov = self.tile, 128
        step = T - ov
        acc = np.zeros((h, w), np.float32)
        wsum = np.zeros((h, w), np.float32)
        ys = list(range(0, max(h - T, 0) + 1, step)) or [0]
        xs = list(range(0, max(w - T, 0) + 1, step)) or [0]
        if ys[-1] + T < h:
            ys.append(h - T)
        if xs[-1] + T < w:
            xs.append(w - T)
        for y in ys:
            for x in xs:
                y1, x1 = min(h, y + T), min(w, x + T)
                tt = tri[y:y1, x:x1]
                if not (tt == 128).any():
                    continue
                a = self._run(img[y:y1, x:x1], tt)
                wy = np.minimum(np.arange(y1 - y) + 1, np.arange(y1 - y)[::-1] + 1).clip(max=ov).astype(np.float32)
                wx = np.minimum(np.arange(x1 - x) + 1, np.arange(x1 - x)[::-1] + 1).clip(max=ov).astype(np.float32)
                wt = np.outer(wy, wx)
                acc[y:y1, x:x1] += a * wt
                wsum[y:y1, x:x1] += wt
        return np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), (tri == 255).astype(np.float32))


class BiRefNetMatte:
    """BiRefNet HR matting: trimap-free, used only inside the unknown band (the trimap still decides what is sure)."""

    def __init__(self, model_id, rev, dev, dtype):
        from transformers import AutoModelForImageSegmentation
        self.model = AutoModelForImageSegmentation.from_pretrained(model_id, revision=rev, trust_remote_code=True).to(dev).eval()  # nosec B615: pinned revision
        if dtype is not None and dev != "cpu":
            self.model = self.model.half()
        self.dev = dev
        self.half = dev != "cpu"

    def __call__(self, img, tri):
        import torch
        import torch.nn.functional as F
        h, w = tri.shape
        x = torch.from_numpy(img).to(self.dev).permute(2, 0, 1).float()[None] / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        x = F.interpolate((x - mean) / std, size=(2048, 2048), mode="bilinear", align_corners=False)
        with torch.inference_mode():
            pred = self.model(x.half() if self.half else x)[-1].sigmoid().float()
        a = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return np.where(tri == 128, a, (tri == 255).astype(np.float32))


def guided(img, prob, band, radius, dev):
    """The P0 edge: a guided filter of the tracker's probability inside a thin band."""
    import torch
    import torch.nn.functional as F

    def box(x, r):
        return F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]

    gray = torch.from_numpy(img.copy()).to(dev).float().mean(-1) / 255.0
    p = torch.from_numpy(prob).to(dev).float() / 255.0
    hard = (p > 0.5).float()
    k = 2 * band + 1
    bd = F.max_pool2d(hard[None, None], k, 1, band)[0, 0] - (1 - F.max_pool2d((1 - hard)[None, None], k, 1, band)[0, 0])
    mI, mp = box(gray, radius), box(p, radius)
    A = (box(gray * p, radius) - mI * mp) / (box(gray * gray, radius) - mI * mI + 1e-4)
    q = (box(A, radius) * gray + box(mp - A * mI, radius)).clamp(0, 1)
    return torch.where(bd > 0, q, hard).cpu().numpy()


# ------------------------------------------------------------------ foreground colour
def box_sep(x, r):
    """Separable box blur of [B,C,H,W] with radius r (edges averaged over what is inside the frame)."""
    import torch.nn.functional as F
    if r <= 0:
        return x
    x = F.avg_pool2d(x, (1, 2 * r + 1), 1, (0, r), count_include_pad=False)
    return F.avg_pool2d(x, (2 * r + 1, 1), 1, (r, 0), count_include_pad=False)


def foreground(img, alpha, dev, despill, r1=90, r2=6):
    """Blur-fusion foreground estimation (Forte and Pitie 2021, two passes), then despill: inside the soft edge,
    remove the part of the foreground's chroma that points along the local background's chroma.
    Returns straight (unmultiplied) RGB uint8."""
    import torch
    im = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float() / 255.0
    a = torch.from_numpy(alpha).to(dev)[None, None].float()
    eps = 1e-5

    def fuse(F0, B0, r):
        ba = box_sep(a, r)
        bF = box_sep(F0 * a, r) / (ba + eps)
        bB = box_sep(B0 * (1 - a), r) / (1 - ba + eps)
        Fn = (bF + a * (im - a * bF - (1 - a) * bB)).clamp(0, 1)
        return Fn, bB

    F1, B1 = fuse(im, im, r1)
    F2, B2 = fuse(F1, B1, r2)
    if despill > 0:
        lumF = (F2 * torch.tensor([0.2126, 0.7152, 0.0722], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
        lumB = (B2 * torch.tensor([0.2126, 0.7152, 0.0722], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
        u = B2 - lumB
        u = u / (u.norm(dim=1, keepdim=True) + 1e-4)
        spill = ((F2 - lumF) * u).sum(1, keepdim=True).clamp(min=0)
        edge = ((a > 0.002) & (a < 0.98)).float() * (1 - a).sqrt()
        F2 = (F2 - despill * spill * u * edge).clamp(0, 1)
    return (F2[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()


# ------------------------------------------------------------------ main
def main(job_path):
    import torch
    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("frames", "out", "fg_out", "masks_in"):
        job[k] = [os.path.join(base, p) for p in job.get(k) or []]
    job["stats"] = os.path.join(base, job["stats"])
    P = job["params"]
    dev = job["device"]
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    st = {"device": dev, "torch": torch.__version__, "tracker": job["tracker"], "matting": P["matting"], "peak_mb": {}}
    t0 = time.time()
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in job["frames"]]
    n, (h, w) = len(frames), frames[0].shape[:2]
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[job.get("dtype") or ("bf16" if dev in ("cuda", "mps") else "fp32")]
    objs = job["objects"]
    st["load_frames_s"] = round(time.time() - t0, 2)

    # ---- 1. detection on the prompt frames and keyframes
    t = time.time()
    det = None
    text_objs = [k for k, o in enumerate(objs) if "prompt" in o]
    need_det = job["tracker"] in ("sam2.1", "edgetam") and (
        any("prompt" in o and "box" not in o and "points" not in o for o in objs) or P["reprompt_every"] > 0) or P["hair"] == "auto"
    if need_det:
        det = Detector(job["detector"], job["revisions"][job["detector"]], dev)
    scores = {}
    for o in objs:
        o["frame"] = int(min(max(o.get("frame", 0), 0), n - 1))
        p = {"frame": o["frame"]}
        if "box" in o:
            p["box"] = o["box"]
        elif "points" in o:
            p["points"], p["labels"] = o["points"], o.get("labels", [1] * len(o["points"]))
        elif job["tracker"] in ("sam2.1", "edgetam"):
            d = det(frames[o["frame"]], o["prompt"])
            if not d:
                raise SystemExit(f'no "{o["prompt"]}" found on frame {o["frame"]}; give a box or points instead')
            p["box"], scores[o["prompt"]] = d[0]
            log(f"  {o['prompt']} -> box {p['box']} (score {d[0][1]:.2f})")
        o["prompts"] = [p]
    keyframes = list(range(0, n, int(P["reprompt_every"]))) if P["reprompt_every"] > 0 else []
    if keyframes and keyframes[-1] != n - 1:
        keyframes.append(n - 1)
    kdet = {}
    if det is not None and job["tracker"] in ("sam2.1", "edgetam"):
        for f in keyframes:
            kdet[f] = {o["prompt"]: det(frames[f], o["prompt"], threshold=0.35) for o in objs if "prompt" in o}
    hair = {}
    if P["hair"] == "auto" and det is not None:
        for f in (keyframes or [0, n - 1]):
            hair[f] = [b for b, s in det(frames[f], "hair", threshold=0.35)[:3]]
    st["detect_s"] = round(time.time() - t, 2)
    st["detect_scores"] = scores
    if det is not None:
        del det
        free(dev)

    # ---- 2. track, then re-prompt where the keyframe detection disagrees, and track again
    t = time.time()
    if job["tracker"] == "external":
        objs = [{"prompt": "+".join(o.get("prompt", "object") for o in objs), "prompts": []}]
        probs, pres = load_external(job, n, h, w)
    elif job["tracker"] == "sam3":
        probs, pres = track_sam3(job, frames, objs, dev, dt, st)
    else:
        probs, pres = track_sam2(job, frames, objs, dev, dt, st)
    st["peak_mb"]["track"] = peak_mb(dev)
    reprompts, new_objs, iou_log = [], [], {}
    if kdet:
        for f in keyframes:
            boxes_track = [bbox(probs[k][f] > 127) if probs[k][f] is not None else None for k in range(len(objs))]
            union = np.zeros((h, w), bool)
            for k in range(len(objs)):
                if probs[k][f] is not None:
                    union |= probs[k][f] > 127
            for k in text_objs:
                o = objs[k]
                d = kdet[f].get(o["prompt"], [])
                if not d:
                    continue
                best = max(d, key=lambda x: box_iou(x[0], boxes_track[k]))
                iou = box_iou(best[0], boxes_track[k])
                iou_log.setdefault(o["prompt"], {})[f] = round(iou, 3)
                if iou < P["reprompt_iou"] and best[1] >= 0.4 and all(abs(f - q["frame"]) > 2 for q in o["prompts"]):
                    reprompts.append({"object": k, "frame": f, "box": best[0], "iou": round(iou, 3), "score": round(best[1], 3)})
                if P["new_instances"]:
                    for b, sc in d:
                        x0, y0, x1, y1 = (max(0, int(v)) for v in b)
                        covered = float(union[y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 1.0
                        seen = any(box_iou(b, x["prompts"][0]["box"]) >= 0.2 for x in new_objs)
                        if sc >= 0.45 and covered < 0.5 and not seen:
                            new_objs.append({"prompt": o["prompt"] + " (new instance)", "frame": f, "prompts": [{"frame": f, "box": b}],
                                             "score": round(sc, 3), "covered": round(covered, 3)})
        reprompts = sorted(reprompts, key=lambda r: r["iou"])[: int(P["max_reprompts"])]
        new_objs = new_objs[: max(0, int(P["max_reprompts"]) - len(reprompts))]
        if reprompts or new_objs:
            # a correction is tracked as its own object seeded on its keyframe (SAM 2 in transformers 5.x takes one
            # conditioning frame per object before propagation), then merged back into its parent frame by frame
            corr = [{"prompt": objs[r["object"]].get("prompt", "") + " (correction)", "prompts": [{"frame": r["frame"], "box": r["box"]}],
                     "parent": r["object"]} for r in reprompts]
            log(f"  re-prompt: {len(reprompts)} corrections at {[r['frame'] for r in reprompts]}, {len(new_objs)} new instances at "
                f"{[o['frame'] for o in new_objs]}; tracking again")
            base_n = len(objs)
            allobjs = objs + new_objs + corr
            probs, pres = track_sam2(job, frames, allobjs, dev, dt, st)
            probs, pres = merge_corrections(allobjs, probs, pres, base_n + len(new_objs), n)
            objs = objs + new_objs
    st["reprompts"] = reprompts
    st["new_instances"] = [{k: o[k] for k in ("prompt", "frame", "score", "covered")} | {"box": o["prompts"][0]["box"]} for o in new_objs]
    st["keyframe_iou"] = iou_log
    st["track_s"] = round(time.time() - t, 2)
    st["objects"] = [{"prompt": o.get("prompt", ""), "prompts": o["prompts"]} for o in objs]
    missing = [i for i in range(n) if all(probs[k][i] is None for k in range(len(objs)))]
    st["untracked_frames"] = missing

    # ---- 3. optical flow (before cleaning: a moving pocket is a held object)
    flows = None
    if P["flow"] != "off" and n > 1:
        flows = compute_flow(frames, dev, P["flow"], st)
        st["peak_mb"]["flow"] = peak_mb(dev)

    def rel_motion(i):
        """Flow magnitude relative to the background's median flow (handheld camera shake cancels out), full size."""
        if flows is None or i >= n - 1:
            return None
        import torch
        import torch.nn.functional as F
        f = flows[0][i].float()
        m = F.interpolate(torch.from_numpy(hard_small[i]).float()[None, None], size=f.shape[1:], mode="nearest")[0, 0] > 0.5
        bg = f[:, ~m]
        med = bg.median(dim=1).values if bg.shape[1] > 100 else torch.zeros(2)
        r = (f - med.view(2, 1, 1)).norm(dim=0)[None, None]
        return F.interpolate(r, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()

    # ---- 4. clean, and log low-confidence frames
    hard_small = []
    for i in range(n):
        u0 = np.zeros((h, w), bool)
        for k in range(len(objs)):
            if probs[k][i] is not None:
                u0 |= probs[k][i] > 127
        hard_small.append(u0)
    t = time.time()
    hard, rawp, filled, low, pockets = [], [], [], [], {}
    for i in range(n):
        u = np.zeros((h, w), bool)
        pu = np.zeros((h, w), np.uint8)
        unsure = 0
        for k in range(len(objs)):
            pk = probs[k][i]
            if pk is None:
                continue
            m = pk > 127
            unsure += int(((pk > 50) & (pk < 205)).sum())
            if P["clean"] and m.any():
                m = clean_object(m, float(P["min_component"]))
            u |= m
            pu = np.maximum(pu, pk)
        fill = 0
        if P["clean"] and u.any():
            u, fill = fill_holes(u, float(P["hole_max"]), motion=rel_motion(i) if i < n - 1 else rel_motion(i - 1) if i > 0 else None,
                                 log_list=pockets.setdefault(i, []))
        hard.append(u)
        rawp.append(pu)
        filled.append(fill)
        area = max(int(u.sum()), 1)
        pr = [pres[k][i] for k in range(len(objs)) if probs[k][i] is not None and probs[k][i].max() > 127]
        if (pr and min(pr) < 0.6) or unsure / area > 0.12:
            low.append(i)
    del probs
    st["clean_s"] = round(time.time() - t, 2)
    st["filled_px"] = filled
    st["pockets"] = {i: v for i, v in pockets.items() if v}
    st["low_confidence_frames"] = low

    def mag_at(i):
        if flows is None:
            return None
        import torch
        import torch.nn.functional as F
        ms = []
        if i < n - 1:
            ms.append(flows[0][i].float().norm(dim=0))
        if i > 0:
            ms.append(flows[1][i - 1].float().norm(dim=0))
        m = torch.stack(ms).amax(0)[None, None]
        m = F.max_pool2d(m, 15, 1, 7)  # spread the motion to the edge it belongs to
        return F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()

    # ---- 5 + 6. trimap and matting
    t = time.time()
    hair_keys = sorted(hair)
    mdt = torch.float16 if dev in ("cuda", "mps") else torch.float32
    if P["matting"].startswith("vitmatte"):
        mid = job["matting_model"]
        mat = VitMatte(mid, job["revisions"][mid], dev, mdt, int(job["tile"]))
    elif P["matting"] == "birefnet":
        mid = job["matting_model"]
        mat = BiRefNetMatte(mid, job["revisions"][mid], dev, mdt)
    else:
        mat = None
    alphas, tris, mags = [], [], []
    for i in range(n):
        mag = mag_at(i)
        hb = hair[min(hair_keys, key=lambda f: abs(f - i))] if hair_keys else []
        tri = trimap(hard[i], mag, hb, P)
        if mat is None:
            a = guided(frames[i], np.where(hard[i], np.maximum(rawp[i], 128), np.minimum(rawp[i], 127)).astype(np.uint8),
                       int(P["edge_band"]), int(P["edge_radius"]), dev)
        else:
            a = mat(frames[i], tri)
        alphas.append(a.astype(np.float32))
        tris.append(tri)
        mags.append(float(mag.max()) if mag is not None else 0.0)
        if i % 30 == 0:
            log(f"  matte {i} / {n}")
    st["peak_mb"]["matting"] = peak_mb(dev)
    del mat
    free(dev)
    st["matting_s"] = round(time.time() - t, 2)
    st["flow_max_px"] = [round(m, 1) for m in mags]
    st["unknown_share"] = [round(float((x == 128).mean()), 4) for x in tris]

    # ---- 7. flow-warped temporal filter, chatter score
    t = time.time()
    raw_chatter = chatter_scores(alphas, tris, flows, dev, h, w)
    if P["temporal"] and flows is not None and n > 2:
        alphas = temporal(alphas, tris, flows, dev, h, w, float(P["temporal_strength"]))
    elif P["temporal"] and n > 2:
        A = np.stack(alphas)
        Bl = A.copy()
        Bl[1:-1] = 0.25 * A[:-2] + 0.5 * A[1:-1] + 0.25 * A[2:]
        band = np.stack([x == 128 for x in tris])
        alphas = list(np.where(band, Bl, A))
    st["chatter_raw"] = raw_chatter
    st["chatter"] = chatter_scores(alphas, tris, flows, dev, h, w)
    st["temporal_s"] = round(time.time() - t, 2)

    # ---- 8. foreground colour, write
    t = time.time()
    for i in range(n):
        a8 = (np.clip(alphas[i], 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(a8, "L").save(job["out"][i], optimize=False, compress_level=3)
        if job["fg_out"]:
            fg = foreground(frames[i], a8.astype(np.float32) / 255.0, dev, float(P["despill"])) if P["foreground"] else frames[i]
            Image.fromarray(fg).save(job["fg_out"][i], quality=95, subsampling=0)
    if job.get("trimap_dir"):
        d = os.path.join(base, job["trimap_dir"])
        for i in range(0, n, max(1, n // 8)):
            Image.fromarray(tris[i], "L").save(os.path.join(d, f"t{i + 1:05d}.png"))
    st["colour_s"] = round(time.time() - t, 2)
    st["peak_mb"]["colour"] = peak_mb(dev)
    st["peak_mb"]["max"] = max(st["peak_mb"].values())
    st["total_s"] = round(time.time() - t0, 2)
    st["frames"] = n
    st["fps_processed"] = round(n / max(st["total_s"], 1e-6), 2)
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    log(f"  {n} mattes in {st['total_s']} s on {dev}")


def _flow_pair(flows, i, j, dev, h, w):
    """Flow from frame i to neighbour j (j = i +- 1) at full size, and its confidence."""
    fw, bw, cfw, cbw = flows
    if j == i + 1:
        return up(fw[i], h, w, dev), up(cfw[i][None], h, w, dev)
    return up(bw[j], h, w, dev), up(cbw[j][None], h, w, dev)


def temporal(alphas, tris, flows, dev, h, w, strength):
    """out_t = (a_t + s*(c_p*W(a_{t-1}) + c_n*W(a_{t+1}))) / (1 + s*(c_p + c_n)), inside the unknown band only.
    W warps a neighbour into frame t along the flow, c is that warp's confidence. Uses the unfiltered neighbours, so
    there is no lag and no recursion."""
    import torch
    n = len(alphas)
    out = []
    for i in range(n):
        a = torch.from_numpy(alphas[i]).to(dev)[None, None]
        num, den = a.clone(), torch.ones_like(a)
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                f, c = _flow_pair(flows, i, j, dev, h, w)
                aw = warp(torch.from_numpy(alphas[j]).to(dev)[None, None], f)
                num += strength * c * aw
                den += strength * c
        res = (num / den)[0, 0].cpu().numpy()
        band = tris[i] == 128
        out.append(np.where(band, res, alphas[i]))
    return out


def chatter_scores(alphas, tris, flows, dev, h, w):
    """Per frame: confidence-weighted mean |a_t - W(a_{t-1})| over the unknown band (motion-compensated, so a moving
    edge scores low and boil scores high). Without flow, the plain difference. Frame 0 scores 0."""
    import torch
    out = [0.0]
    for i in range(1, len(alphas)):
        a = torch.from_numpy(alphas[i]).to(dev)[None, None]
        p = torch.from_numpy(alphas[i - 1]).to(dev)[None, None]
        band = torch.from_numpy((tris[i] == 128) | (tris[i - 1] == 128)).to(dev)[None, None].float()
        if flows is not None:
            f, c = _flow_pair(flows, i, i - 1, dev, h, w)
            p = warp(p, f)
            wgt = band * c
        else:
            wgt = band
        s = float(((a - p).abs() * wgt).sum() / wgt.sum().clamp(min=1))
        out.append(round(s, 5))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
