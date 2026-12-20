"""matte: a per-frame alpha matte of the subjects in a shot, from a text prompt, a box or points on one frame.

v1 (P2) chain, all MIT/Apache in client mode: detect and track (SAM 2.1 + Grounding DINO on the Mac, EdgeTAM as a
fast proxy, SAM 3 locally where its gated weights are installed, or fal SAM 3.1 hosted), re-prompt on keyframes,
clean the mask, a motion-adaptive trimap, a matting model on it (ViTMatte, or BiRefNet HR matting without a trimap),
a flow-warped temporal filter (RAFT), foreground colour (unmultiplied) with a despill. matting "guided" is the P0 edge.

Outputs: mattes/ (alpha PNG per frame), frames/, fg/ (straight foreground colour), cutout.mov (ProRes 4444,
straight alpha, foreground colour), mask.mp4 (the hard mask, for cleanplate), strip.jpg, qc_sheet.jpg, qc.mp4
(overlay | matte | over grey), trimaps/ (a sample). Metrics: coverage, edge change (P0's boil indicator), chatter
per frame (motion-compensated boil inside the unknown band), low-confidence frames, re-prompts, timings, memory peaks.

    params = {"objects": [{"prompt": "woman"}, {"prompt": "bottle", "frame": 120}], "start": 6.0, "end": 11.0}
    objects: {"prompt": "woman"} | {"box": [x0, y0, x1, y1]} | {"points": [[x, y]], "labels": [1]}, optional "frame"
             (an object that enters mid-shot needs the frame where it is clearly visible; tracking runs both ways)
    coordinates are in the output frame (width x height after the cover crop)
"""
from __future__ import annotations

import json
import math
import os
import subprocess  # nosec B404: argv lists only, fixed binaries
from pathlib import Path

import numpy as np
from PIL import Image

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from .. import devices, qc
from ..contract import Capability, CapabilityError, Output
from ..registry import register

SAM = {"large": "facebook/sam2.1-hiera-large", "small": "facebook/sam2.1-hiera-small", "tiny": "facebook/sam2.1-hiera-tiny"}
DETECTOR = "IDEA-Research/grounding-dino-base"
EDGETAM = "yonigozlan/EdgeTAM-hf"
SAM3 = "facebook/sam3"
FAL_SAM31 = "fal-ai/sam-3-1/video"
MATTING = {"vitmatte-base": "hustvl/vitmatte-base-distinctions-646", "vitmatte-small": "hustvl/vitmatte-small-distinctions-646",
           "birefnet": "ZhengPeng7/BiRefNet_HR-matting", "guided": ""}
FLOW = {"raft_large": "torchvision/raft_large_C_T_V2", "raft_small": "torchvision/raft_small_C_T_V2", "off": ""}  # as P1 flow
TRACKERS = ("auto", "sam2.1", "edgetam", "sam3")
# Exact Hugging Face commits, so an upstream change can never silently change a matte. Bump Matte.version when one
# of these changes (the version is part of the cache key). torchvision's RAFT weights are pinned by torchvision.
REVISIONS = {
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "facebook/sam2.1-hiera-small": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
    "facebook/sam2.1-hiera-tiny": "de431c4043854a71d8101e17995dfe596bf101a5",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "yonigozlan/EdgeTAM-hf": "c266ce53b3fc00f0f495b583f6a116c4e57f53bb",
    "facebook/sam3": "3c879f39826c281e95690f02c7821c4de09afae7",
    # SAM 3.1 (Object Multiplex): checkpoint only (sam3.1_multiplex.pt), no transformers port; Meta's sam3 package
    # runs it on CUDA only. Pinned for the laptop CUDA path; on Apple MPS the local "sam3" tracker uses facebook/sam3.
    "facebook/sam3.1": "daa63191845a41281374e725f4c9e51c7a824460",
    "hustvl/vitmatte-base-distinctions-646": "b58373f8dbbfbeb58157456e2e4949f9f872aa18",
    "hustvl/vitmatte-small-distinctions-646": "6a0e75d7214b01f4d1163ede0f15b23afbbd480b",
    "ZhengPeng7/BiRefNet_HR-matting": "5d6b6f8adcb5b417c871b1d84ceaae9871355b7f",
}
WORKER = Path(__file__).resolve().parent.parent / "ml" / "matte_v1.py"
FAL_USD_PER_16_FRAMES = 0.01


def extract(src: Path, start: float, end: float | None, fps: int, w: int, h: int, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    args = ["-y", "-loglevel", "error", "-ss", f"{start:.3f}"]
    if end is not None:
        args += ["-t", f"{end - start:.3f}"]
    vf = f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    ffmpeg.run(args + ["-i", media_arg(src), "-vf", vf, "-q:v", "2", media_arg(out / "f%05d.jpg")])
    frames = sorted(out.glob("f*.jpg"))
    if not frames:
        raise CapabilityError("matte: no frames extracted (check start and end against the clip's duration)")
    return frames


def checker(w: int, h: int, cell: int = 40) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.where(((xx // cell + yy // cell) % 2)[..., None] == 0, 205, 150).astype(np.uint8).repeat(3, 2)
    return Image.fromarray(a)


def strip(frames: list[Path], mattes: list[Path], out: Path, n: int = 4, tw: int = 270) -> Path:
    n = max(1, min(n, len(frames)))
    idx = [round(i * (len(frames) - 1) / max(n - 1, 1)) for i in range(n)]
    tiles = []
    for i in idx:
        im = Image.open(frames[i]).convert("RGB")
        m = Image.open(mattes[i]).convert("L")
        bg = checker(*im.size)
        bg.paste(im, (0, 0), m)
        tiles.append(bg.resize((tw, round(tw * im.height / im.width)), Image.LANCZOS))
    sheet = Image.new("RGB", (tw * n + 6 * (n - 1), tiles[0].height), (20, 20, 20))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * (tw + 6), 0))
    sheet.save(out, quality=88)
    return out


def cutout(frames: list[Path], mattes: list[Path], out: Path, fps: int) -> Path:
    w, h = Image.open(frames[0]).size
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0", media_arg(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603  # nosec B603: fixed binary, argv list
    for f, m in zip(frames, mattes, strict=True):
        im = Image.open(f).convert("RGBA")
        im.putalpha(Image.open(m).convert("L"))
        p.stdin.write(im.tobytes())
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise CapabilityError(f"matte: cut-out encode failed: {err[-600:]}")
    return out


def matte_metrics(mattes: list[Path]) -> dict:
    """coverage: share of the frame that is subject. edge_change: mean alpha change between consecutive frames inside
    the soft edge band, 0 to 1 (motion raises it too; a jump with no motion is boil)."""
    cov, change, prev, edges = [], [], None, []
    for p in mattes:
        a = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        cov.append(float((a > 0.5).mean()))
        hard = a > 0.5
        edges.append("".join(k for k, v in (("t", hard[:3].any()), ("b", hard[-3:].any()), ("l", hard[:, :3].any()), ("r", hard[:, -3:].any())) if v))
        if prev is not None:
            band = ((a > 0.03) & (a < 0.97)) | ((prev > 0.03) & (prev < 0.97))
            change.append(float(np.abs(a - prev)[band].mean()) if band.any() else 0.0)
        prev = a
    c = np.array(cov)
    ch = np.array(change) if change else np.zeros(1)
    jumps = [i for i in range(1, len(cov)) if max(cov[i], cov[i - 1]) > 0 and abs(cov[i] - cov[i - 1]) / max(cov[i], cov[i - 1]) > 0.5]
    return {"frames": len(mattes), "coverage_mean": round(float(c.mean()), 4), "coverage_min": round(float(c.min()), 4),
            "empty_frames": [i for i, v in enumerate(cov) if v == 0.0], "coverage_jumps": jumps,
            "edge_change_mean": round(float(ch.mean()), 4), "edge_change_p95": round(float(np.percentile(ch, 95)), 4),
            "coverage": [round(v, 5) for v in cov], "edges": edges}


def picture_cuts(frames: list[Path], long: int = 96) -> list[int]:
    """Frame indices where the picture cuts (a hard cut between i - 1 and i): the mean luma change between frames jumps
    over 0.1 and over 4 times the clip's median change. A matte's coverage may change there without a lost track."""
    prev, d = None, []
    for p in frames:
        im = Image.open(p).convert("L")
        im = im.resize((long, max(8, round(long * im.height / im.width))), Image.BILINEAR)
        a = np.asarray(im, np.float32) / 255
        if prev is not None:
            d.append(float(np.abs(a - prev).mean()))
        prev = a
    if not d:
        return []
    med = float(np.median(d))
    return [i + 1 for i, v in enumerate(d) if v > max(0.1, 4 * med)]


def presence(cov: list[float], edges: list[str], mode: str = "may_leave", sliver: float = 0.02, cuts: list[int] | None = None) -> dict:
    """Which empty frames and coverage jumps are a subject entering or leaving the frame (P7), not a lost track.

    An empty run is an exit and entry when each side of it is the clip's start or end, a picture cut (`cuts`, frame
    indices: the shot changed), or shows the subject at the frame's edge: the frame next to the run touches a border
    and is a sliver (at most `sliver` of the frame), or the end of a real shrink toward it (at most 10% of the frame
    and under 0.9 of the frame before). A jump is excused when it borders an excused run, sits on a picture cut, or both
    frames touch the same border and the smaller is a sliver (the subject half in, half out). A subject that vanishes
    from the middle of the frame mid-shot is still a failure. mode "always": nothing is excused (matte 1.0)."""
    n = len(cov)
    empty = [i for i, v in enumerate(cov) if v == 0.0]
    runs, i = [], 0
    while i < n:
        if cov[i] == 0.0:
            j = i
            while j + 1 < n and cov[j + 1] == 0.0:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    def leaving(k, far):  # frame k is next to a run, frame far one step further from it
        if not edges[k]:
            return False
        if cov[k] <= sliver:
            return True
        return cov[k] <= 0.1 and 0 <= far < n and cov[k] < 0.9 * cov[far]

    ok_runs = []
    if mode != "always":
        for a, b in runs:
            before = a == 0 or a in (cuts or []) or leaving(a - 1, a - 2)  # gone at the start, on a cut, or out at an edge
            after = b == n - 1 or b + 1 in (cuts or []) or leaving(b + 1, b + 2)
            if before and after and not (a == 0 and b == n - 1):
                ok_runs.append((a, b))
    excused = {i for a, b in ok_runs for i in range(a, b + 1)}
    jumps = [i for i in range(1, n) if max(cov[i], cov[i - 1]) > 0 and abs(cov[i] - cov[i - 1]) / max(cov[i], cov[i - 1]) > 0.5]
    ok_jumps = set()
    if mode != "always":
        for i in jumps:
            if i in excused or i - 1 in excused or i in (cuts or []):
                ok_jumps.add(i)
            elif min(cov[i], cov[i - 1]) <= sliver and set(edges[i]) & set(edges[i - 1]):
                ok_jumps.add(i)
    return {"empty_frames": [i for i in empty if i not in excused], "coverage_jumps": [i for i in jumps if i not in ok_jumps],
            "absent_runs": [[a, b] for a, b in ok_runs], "excused_jumps": sorted(ok_jumps)}


def mask_video(mattes: list[Path], out: Path, fps: int, threshold: int = 128) -> Path:
    """The hard mask (white = subject) as an H.264 video, the input cleanplate and hosted removers take."""
    w, h = Image.open(mattes[0]).size
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p", media_arg(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603  # nosec B603: fixed binary, argv list
    try:
        for m in mattes:
            a = np.asarray(Image.open(m).convert("L"))
            p.stdin.write(np.where(a >= threshold, 255, 0).astype(np.uint8).tobytes())
    finally:
        p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise CapabilityError(f"matte: mask video encode failed: {err[-600:]}")
    return out


def chatter_summary(chatter: list[float]) -> dict:
    c = np.array(chatter[1:] or [0.0])
    return {"chatter_mean": round(float(c.mean()), 5), "chatter_p95": round(float(np.percentile(c, 95)), 5), "chatter_max": round(float(c.max()), 5)}


def is_binary_mask(paths: list[Path], tolerance: float = 0.05) -> bool:
    """True when decoded frames are a mask (nearly every pixel near black or white), not an overlay on the picture."""
    mids = []
    for p in paths[:: max(1, len(paths) // 8)]:
        a = np.asarray(Image.open(p).convert("L"))
        mids.append(float(((a > 40) & (a < 215)).mean()))
    return bool(mids) and float(np.mean(mids)) < tolerance


@register
class Matte(Capability):
    name = "matte"
    version = "1.1"
    summary = "Alpha matte from a text prompt, box or points: track + keyframe re-prompt, trimap, ViTMatte, RAFT temporal filter, foreground colour"
    defaults = {"objects": [{"prompt": "person"}], "start": 0.0, "end": None, "fps": 30, "width": 1080, "height": 1920,
                "model": "large", "precision": "auto", "edge_band": 10, "edge_radius": 6, "temporal": True, "cutout": True, "strip": 4,
                # v1
                "tracker": "auto", "reprompt_every": 12, "reprompt_iou": 0.7, "max_reprompts": 8, "new_instances": True,
                "clean": True, "hole_max": 0.25, "min_component": 0.02,
                "flow": "raft_large", "flow_gain": 0.5, "band_max": 80, "hair": "auto", "hair_band": 30,
                "matting": "vitmatte-base", "matting_tile": 0, "temporal_strength": 0.5,
                "foreground": True, "despill": 0.5, "qc": True, "presence": "may_leave"}
    backends = (*B.ML_LOCAL, B.FAL)

    def check(self, p):
        objs = p["objects"]
        if not isinstance(objs, list) or not objs:
            raise CapabilityError("matte: objects must be a non-empty list")
        for o in objs:
            if not isinstance(o, dict) or not ({"prompt", "box", "points"} & set(o)):
                raise CapabilityError("matte: each object needs a prompt, a box or points")
            if "box" in o and (not isinstance(o["box"], list) or len(o["box"]) != 4):
                raise CapabilityError("matte: a box is [x0, y0, x1, y1]")
        if p["precision"] not in ("auto", "fp32", "bf16"):
            raise CapabilityError("matte: precision must be auto, fp32 or bf16")
        if p["model"] not in SAM:
            raise CapabilityError(f"matte: model must be one of {', '.join(SAM)}")
        if not 1 <= int(p["fps"]) <= 60:
            raise CapabilityError("matte: fps must be 1 to 60")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("matte: end must be after start")
        if not (16 <= int(p["width"]) <= 4096 and 16 <= int(p["height"]) <= 4096):
            raise CapabilityError("matte: width and height must be 16 to 4096")
        if p["tracker"] not in TRACKERS:
            raise CapabilityError(f"matte: tracker must be one of {', '.join(TRACKERS)}")
        if p["tracker"] == "sam3" and any("prompt" not in o for o in objs):
            raise CapabilityError("matte: the sam3 tracker takes text prompts only")
        if p["matting"] not in MATTING:
            raise CapabilityError(f"matte: matting must be one of {', '.join(MATTING)}")
        if p["flow"] not in FLOW:
            raise CapabilityError(f"matte: flow must be one of {', '.join(FLOW)}")
        if p["presence"] not in ("may_leave", "always"):
            raise CapabilityError("matte: presence is may_leave (subjects may enter and leave the frame) or always")
        if p["hair"] not in ("auto", "off"):
            raise CapabilityError("matte: hair must be auto or off")
        for k, lo, hi in (("reprompt_every", 0, 1000), ("reprompt_iou", 0.0, 1.0), ("max_reprompts", 0, 64), ("hole_max", 0.0, 1.0),
                          ("min_component", 0.0, 1.0), ("flow_gain", 0.0, 4.0), ("edge_band", 1, 200), ("band_max", 1, 400),
                          ("hair_band", 0, 200), ("temporal_strength", 0.0, 4.0), ("despill", 0.0, 1.0), ("matting_tile", 0, 4096)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"matte: {k} must be {lo} to {hi}")
        if 0 < int(p["matting_tile"]) < 256:
            raise CapabilityError("matte: matting_tile is 0 (auto) or at least 256")

    def tracker(self, backend, params) -> str:
        if backend.hosted:
            return "fal"
        return "sam2.1" if params["tracker"] == "auto" else params["tracker"]

    def models(self, backend, params):
        tr = self.tracker(backend, params)
        m = [{"sam2.1": SAM[params["model"]], "edgetam": EDGETAM, "sam3": SAM3, "fal": FAL_SAM31}[tr]]
        text = any("prompt" in o and "box" not in o and "points" not in o for o in params["objects"])
        if (tr in ("sam2.1", "edgetam") and (text or int(params["reprompt_every"]) > 0)) or params["hair"] == "auto":
            m.append(DETECTOR)
        if MATTING[params["matting"]]:
            m.append(MATTING[params["matting"]])
        if FLOW[params["flow"]]:
            m.append(FLOW[params["flow"]])
        return m

    def estimate(self, inputs, params, backend):
        if not backend.hosted:
            return 0.0
        dur = (float(params["end"]) - float(params["start"])) if params["end"] is not None else probe_duration(inputs["src"]) - float(params["start"])
        frames = max(1, math.ceil(max(dur, 0.0) * int(params["fps"])))
        return round(math.ceil(frames / 16) * FAL_USD_PER_16_FRAMES, 4)

    def execute(self, inputs, params, backend, work):
        py = devices.ml_python()
        if py is None:
            raise CapabilityError("matte: no ML environment (set LUIGI_ML_PY)")
        w, h, fps = int(params["width"]), int(params["height"]), int(params["fps"])
        frames = extract(inputs["src"], float(params["start"]), params["end"], fps, w, h, work / "frames")
        n = len(frames)
        mdir, fdir, tdir = work / "mattes", work / "fg", work / "trimaps"
        for d in (mdir, fdir, tdir):
            d.mkdir()
        mattes = [mdir / f"m{i + 1:05d}.png" for i in range(n)]
        fgs = [fdir / f"f{i + 1:05d}.jpg" for i in range(n)] if params["cutout"] or params["qc"] else []
        tr = self.tracker(backend, params)
        dev = backend.device or local_device()
        p = devices.probe()
        small_gpu = dev == "cuda" and 0 < int(p.get("cuda_mem_mb") or 0) < 10_000
        tile = int(params["matting_tile"]) or (1024 if small_gpu else 0)
        storage = dev if dev != "cpu" and not small_gpu and n <= int(os.environ.get("LUIGI_MATTE_GPU_FRAMES", "360")) else "cpu"
        rel = lambda x: x.relative_to(work).as_posix()  # noqa: E731
        from ...resources.packs import pins

        revs = pins(REVISIONS)
        job = {"frames": [rel(f) for f in frames], "out": [rel(m) for m in mattes], "fg_out": [rel(f) for f in fgs],
               "objects": params["objects"], "device": dev, "tracker": tr if tr != "fal" else "external",
               "tracker_model": {"sam2.1": SAM[params["model"]], "edgetam": EDGETAM, "sam3": SAM3}.get(tr, ""),
               "detector": DETECTOR, "matting_model": MATTING[params["matting"]], "revisions": revs, "stats": "stats.json",
               "dtype": "" if params["precision"] == "auto" else params["precision"], "storage": storage, "tile": tile,
               "trimap_dir": rel(tdir), "params": {k: params[k] for k in params if k not in ("objects",)}}
        usd = 0.0
        if tr == "fal":
            job["masks_in"], usd = self.fal_track(frames, params, work, fps)
            job["masks_in"] = [rel(x) for x in job["masks_in"]]
        (work / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
        env = devices.ml_env()
        local = [m for m in self.models(backend, params) if m in revs]
        if all(devices.has_snapshot(m, revs[m]) for m in local):
            env["HF_HUB_OFFLINE"] = "1"  # every pinned weight is on disk: no network call at all
        r = subprocess.run([str(py), "-I", str(WORKER), str(work / "job.json")], env=env, capture_output=True, timeout=7200)  # noqa: S603  # nosec B603
        (work / "worker.log").write_bytes(r.stdout + b"\n--- stderr ---\n" + r.stderr)
        if r.returncode != 0 or not all(m.exists() for m in mattes):
            tail = r.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
            raise CapabilityError("matte: worker failed: " + " | ".join(tail))
        stats = json.loads((work / "stats.json").read_text(encoding="utf-8"))
        files = {"mattes": mdir, "frames": work / "frames", "trimaps": tdir, "stats": work / "stats.json", "log": work / "worker.log"}
        if fgs:
            files["fg"] = fdir
        rgb = fgs or frames
        if params["strip"]:
            files["strip"] = strip(rgb, mattes, work / "strip.jpg", int(params["strip"]))
        if params["cutout"]:
            files["cutout"] = cutout(rgb, mattes, work / "cutout.mov", fps)
        files["mask"] = mask_video(mattes, work / "mask.mp4", fps)
        if params["qc"]:
            files["qc_sheet"] = qc.qc_sheet(frames, mattes, fgs or None, stats["chatter"], work / "qc_sheet.jpg",
                                            title=f"matte {self.version}  {tr} + {params['matting']}  ({n} frames)")
            files["qc_video"] = qc.qc_video(frames, mattes, fgs or None, work / "qc.mp4", fps)
        m = matte_metrics(mattes)
        cuts = picture_cuts(frames)
        pr = presence(m.pop("coverage"), m.pop("edges"), params["presence"], cuts=cuts)
        m["picture_cuts"] = cuts
        m["empty_frames_all"], m["coverage_jumps_all"] = m["empty_frames"], m["coverage_jumps"]
        m.update(empty_frames=pr["empty_frames"], coverage_jumps=pr["coverage_jumps"], absent_runs=pr["absent_runs"], excused_jumps=pr["excused_jumps"])
        m.update(chatter_summary(stats["chatter"]))
        m["chatter_raw_mean"] = chatter_summary(stats["chatter_raw"])["chatter_mean"]
        m.update({k: stats[k] for k in ("device", "torch", "tracker", "matting", "total_s", "fps_processed", "detect_s", "track_s", "clean_s",
                                         "matting_s", "temporal_s", "colour_s", "detect_scores", "untracked_frames", "low_confidence_frames",
                                         "reprompts", "new_instances", "peak_mb") if k in stats})
        for k in ("load_model_s", "flow_s"):
            if k in stats:
                m[k] = stats[k]
        m["filled_frames"] = sum(1 for x in stats.get("filled_px", []) if x)
        m["tile"] = tile
        notes = []
        if m["empty_frames"]:
            notes.append(f"{len(m['empty_frames'])} frames with no subject (first {m['empty_frames'][:5]})")
        if m["coverage_jumps"]:
            notes.append(f"coverage jumps over 50% at frames {m['coverage_jumps'][:8]}: check for a lost or swapped object")
        if m["untracked_frames"]:
            notes.append(f"{len(m['untracked_frames'])} frames the tracker never reached")
        info = []
        if pr["absent_runs"]:
            info.append(f"subject out of frame (entered or left at an edge) on frames {pr['absent_runs'][:6]}: allowed (presence {params['presence']})")
        if m.get("low_confidence_frames"):
            info.append(f"{len(m['low_confidence_frames'])} low-confidence frames (first {m['low_confidence_frames'][:8]}): look at them in qc.mp4")
        if m.get("reprompts") or m.get("new_instances"):
            info.append(f"re-prompted {len(m.get('reprompts', []))} keyframes, added {len(m.get('new_instances', []))} new instances")
        return Output(files=files, metrics=m, qc={"ok": not notes, "notes": notes + info}, usd=usd)

    def fal_track(self, frames: list[Path], params: dict, work: Path, fps: int) -> tuple[list[Path], float]:
        """Track on fal SAM 3.1: upload the extracted frames as a clip, ask for the mask video (apply_mask off), decode
        it to one PNG per frame. Text prompts go as one comma-separated prompt; boxes and points only on frame 0."""
        from ...net import download
        from ...providers.fal import FalProvider
        objs = params["objects"]
        if any(("box" in o or "points" in o) and int(o.get("frame", 0)) != 0 for o in objs):
            raise CapabilityError("matte: on fal, boxes and points can only be given on frame 0 (use a text prompt)")
        clip = work / "fal_in.mp4"
        ffmpeg.run(["-y", "-loglevel", "error", "-framerate", str(fps), "-i", media_arg(work / "frames" / "f%05d.jpg"), "-c:v", "libx264",
                    "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", media_arg(clip)])
        body = {"prompt": ", ".join(o["prompt"] for o in objs if "prompt" in o and "box" not in o and "points" not in o),
                "box_prompts": [{"x_min": o["box"][0], "y_min": o["box"][1], "x_max": o["box"][2], "y_max": o["box"][3], "object_id": k}
                                for k, o in enumerate(objs, 1) if "box" in o],
                "point_prompts": [{"x": q[0], "y": q[1], "label": lab, "object_id": k} for k, o in enumerate(objs, 1) if "points" in o
                                  for q, lab in zip(o["points"], o.get("labels", [1] * len(o["points"])), strict=False)],
                "apply_mask": False, "video_output_type": "X264 (.mp4)", "detection_threshold": 0.5}
        fal = FalProvider()
        body["video_url"] = fal.upload(clip)
        res = fal.run(FAL_SAM31, body)
        (work / "fal_response.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        url = (res.get("video") or {}).get("url", "")
        if not url.startswith("https://"):
            raise CapabilityError("matte: fal SAM 3.1 returned no video url", usd=round(math.ceil(len(frames) / 16) * FAL_USD_PER_16_FRAMES, 4))
        got = work / "fal_mask.mp4"
        download(url, got)
        mdir = work / "fal_masks"
        mdir.mkdir()
        w, h = Image.open(frames[0]).size
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(got), "-vf", f"scale={w}:{h}:flags=bilinear,format=gray", media_arg(mdir / "k%05d.png")])
        masks = sorted(mdir.glob("k*.png"))
        usd = round(math.ceil(len(frames) / 16) * FAL_USD_PER_16_FRAMES, 4)
        if not masks:
            raise CapabilityError("matte: fal SAM 3.1 video decoded to no frames", usd=usd)
        if not is_binary_mask(masks):
            raise CapabilityError("matte: fal SAM 3.1 returned a picture, not a mask (see fal_response.json); the call was charged", usd=usd)
        masks = (masks + [masks[-1]] * len(frames))[: len(frames)]  # a frame short or long at the end
        return masks, usd


def local_device() -> str:
    """The best local device for the refinement stages when tracking runs hosted."""
    for d in ("cuda", "mps"):
        if devices.has(d):
            return d
    return "cpu"


def probe_duration(src: Path) -> float:
    return float(ffmpeg.duration(src) or 0.0)
