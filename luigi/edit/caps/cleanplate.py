"""cleanplate: remove an object from a shot, given the shot and a mask video of the object (white = remove).

The mask usually comes from matte (its mask.mp4). Hosted engines only, both behind the ledger:
  bria   (default) Bria Video Eraser by mask (commercial licence via fal): plain erase, clips under 5 s, USD 0.14 a
         second. Removed a whole person cleanly on the ava test (P2, 20 Nov 2026).
  ltx    LTX 2.3 inpaint on fal (Lightricks, commercial use via fal): regenerates the masked area from a short text
         for the background left behind. Sent at 720 px on the short side and 24 fps, up to 6 s (fal's 720p budget);
         USD 0.0024075 per megapixel of generated video, about USD 0.27 for 5 s of 9:16. Opt-in only: on its first
         live run (ava, 24 Nov 2026) it painted a different person into a person-shaped mask instead of the empty
         room, whatever the prompt said. Untested on small objects.

Removal check: pass `remove` (what was taken out, e.g. "person" or "bottle") and the clean plate's QC frames are run
through Grounding DINO (local, Apache-2.0); a detection of that phrase lying mostly inside the mask fails QC, because
the engine put the object (or a new one like it) back. Needs the ML environment; without it the check is skipped and
the metrics say so.

fal retired VOID (fal-ai/void-video-inpainting) by 20 Nov 2026: calls end in HTTP 410. "void" is refused with that
reason; use ltx.

A local Wan 2.1 VACE (Apache-2.0, in the licence registry) path is left out for now, not benchmarked: it is a video
diffusion model that works at 480p to 720p, so a 1080x1920 plate would need tiling or an upscale, and the laptop's
6 GB card is below what its 1.3B model is documented to need. Revisit with a measured run.

    run("cleanplate", {"src": "take.mp4", "mask": "mask.mp4"}, {"remove": "person"},
        backend="fal", ledger=ledger)

Outputs: cleanplate.mp4 (the shot without the object, at the source size and frame rate), mask_sent.mp4 (the
grown mask in the engine's polarity), strip.jpg (source over clean plate for four frames), response.json.
Metrics: frames, seconds, change outside the mask (how much the engine altered what it should have kept), and the
removal check (removal_checked, still_there: best score of a `remove` detection inside the mask, frames_still_there).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register

ENGINES = {"ltx": "fal-ai/ltx-2.3-quality/inpaint", "bria": "bria/bria_video_eraser"}
ENDPOINT = {"ltx": "fal-ai/ltx-2.3-quality/inpaint", "bria": "bria/bria_video_eraser/erase/mask"}
USD = {"ltx_per_mp": 0.0024075, "bria_per_s": 0.14}  # fal's listed prices (pricing API, 20 Nov 2026)
GONE_THRESHOLD, GONE_INSIDE = 0.35, 0.5  # a detection this confident with this much of its box in the mask = not gone
RETIRED = {"void": "fal retired VOID (fal-ai/void-video-inpainting answers HTTP 410 since Nov 2026); use engine ltx or bria"}
LTX_FPS, LTX_SHORT, LTX_MAX_S = 24.0, 720, 6.0  # LTX 2.3's native rate; fal's 720p budget is about 6 s


def ltx_frames(n: int) -> int:
    """LTX lengths are 8k + 1 frames (9 to 481): the nearest one to n."""
    return min(481, max(9, 8 * round((n - 1) / 8) + 1))


def ltx_size(w: int, h: int) -> tuple[int, int]:
    """The source size scaled to 720 px on the short side (even numbers), never up."""
    s = min(1.0, LTX_SHORT / min(w, h))
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


def ltx_usd(w: int, h: int, frames: int) -> float:
    """fal bills generated megapixels (width x height x frames), rounded up to a whole megapixel."""
    return round(math.ceil(w * h * frames / 1e6) * USD["ltx_per_mp"], 4)


def clip_seconds(params: dict, src_dur: float) -> float:
    end = params["end"] if params["end"] is not None else src_dur
    return max(0.0, min(float(end), src_dur) - float(params["start"]))


def removal_verdict(dets: list[dict], threshold: float = GONE_THRESHOLD, min_inside: float = GONE_INSIDE) -> dict:
    """From the detect worker's per-frame boxes: the best score of a box mostly inside the mask, and on how many frames
    one was found. Boxes mostly outside the mask are other things in the shot and do not count."""
    best, hit = 0.0, 0
    for f in dets:
        s = [b["score"] for b in f["boxes"] if b["score"] >= threshold and b["inside"] >= min_inside]
        if s:
            hit += 1
            best = max(best, max(s))
    return {"still_there": round(best, 3), "frames_still_there": hit, "frames_checked": len(dets)}


def grow_filter(px: int, invert: bool) -> str:
    """ffmpeg filter: grow the white area by about px pixels (3x3 dilation px times), threshold to a hard mask and
    optionally invert (for an engine that wants black = remove; both current engines take white = remove)."""
    chain = ["format=gray"] + ["dilation"] * max(0, int(px)) + ["lut=y='if(gt(val,127),255,0)'"]
    if invert:
        chain.append("negate")
    return ",".join(chain)


def change_outside(src_frames: list[Path], out_frames: list[Path], mask_frames: list[Path]) -> float:
    """Mean absolute change (0..1) between source and clean plate where the mask keeps the picture (mask < 128)."""
    vals = []
    for s, o, m in zip(src_frames, out_frames, mask_frames, strict=False):
        a = np.asarray(Image.open(s).convert("RGB"), np.float32)
        b = np.asarray(Image.open(o).convert("RGB").resize((a.shape[1], a.shape[0])), np.float32)
        k = np.asarray(Image.open(m).convert("L").resize((a.shape[1], a.shape[0]))) < 128
        if k.any():
            vals.append(float(np.abs(a - b)[k].mean() / 255.0))
    return round(float(np.mean(vals)), 4) if vals else 0.0


@register
class CleanPlate(Capability):
    name = "cleanplate"
    version = "1.2"
    summary = "Remove an object from a shot given a mask video (Bria Video Eraser, or LTX 2.3 inpaint opt-in, on fal; on the ledger)"
    inputs = ("src", "mask")
    defaults = {"engine": "bria", "remove": None, "prompt": "the empty background, same light and camera", "start": 0.0, "end": None, "grow": 8, "steps": 15, "seed": None}
    backends = (B.FAL,)

    def check(self, p):
        if p["engine"] in RETIRED:
            raise CapabilityError(f"cleanplate: {RETIRED[p['engine']]}")
        if p["engine"] not in ENGINES:
            raise CapabilityError(f"cleanplate: engine must be one of {', '.join(ENGINES)}")
        if p["engine"] == "ltx" and not str(p["prompt"]).strip():
            raise CapabilityError("cleanplate: ltx needs a prompt describing the background left behind (e.g. 'an empty white wall')")
        if p["end"] is not None and float(p["end"]) <= float(p["start"]):
            raise CapabilityError("cleanplate: end must be after start")
        if p["remove"] is not None and not (isinstance(p["remove"], str) and p["remove"].strip()):
            raise CapabilityError("cleanplate: remove must be a short phrase for what is taken out (e.g. 'person'), or None")
        if not 0 <= int(p["grow"]) <= 64:
            raise CapabilityError("cleanplate: grow must be 0 to 64 pixels")
        if not 1 <= int(p["steps"]) <= 30:
            raise CapabilityError("cleanplate: steps must be 1 to 30")

    def models(self, backend, params):
        from .matte import DETECTOR
        return [ENGINES[params["engine"]]] + ([DETECTOR] if params["remove"] else [])

    def estimate(self, inputs, params, backend):
        info = ffmpeg.probe(inputs["src"])
        secs = clip_seconds(params, float(info.get("duration") or 0.0))
        if params["engine"] == "bria":
            return round(min(secs, 5.0) * USD["bria_per_s"], 4)
        w, h = ltx_size(int(info.get("width") or 1080), int(info.get("height") or 1920))
        return ltx_usd(w, h, ltx_frames(math.floor(min(secs, LTX_MAX_S) * LTX_FPS + 0.5)))

    def execute(self, inputs, params, backend, work):
        from ...net import download
        from ...providers.fal import FalProvider
        src, mask = inputs["src"], inputs["mask"]
        info = ffmpeg.probe(src)
        if not info.get("width"):
            raise CapabilityError("cleanplate: src has no video stream")
        w, h, fps = int(info["width"]), int(info["height"]), float(info.get("fps") or 30.0)
        secs = clip_seconds(params, float(info.get("duration") or 0.0))
        eng = params["engine"]
        if eng == "bria" and secs > 5.0:
            raise CapabilityError(f"cleanplate: Bria takes clips under 5 s; this one is {secs:.2f} s (set start and end)")
        if eng == "ltx" and secs > LTX_MAX_S:
            raise CapabilityError(f"cleanplate: ltx takes up to {LTX_MAX_S:.0f} s at 720p; this one is {secs:.2f} s (set start and end)")
        cut = ["-ss", f"{float(params['start']):.3f}", "-t", f"{secs:.3f}"]
        clip, msk = work / "src_clip.mp4", work / "mask_sent.mp4"
        # Bria takes 20 to 30 fps only (a 60 fps phone take comes back as HTTP 500); send it 30 fps and re-time the
        # result. LTX gets its native 24 fps at 720 px short side, 8k + 1 frames.
        if eng == "ltx":
            send_fps, (sw, sh) = LTX_FPS, ltx_size(w, h)
            n = ltx_frames(math.floor(secs * send_fps + 0.5))
        else:
            send_fps, (sw, sh) = min(fps, 30.0), (w, h)
            n = max(1, math.floor(secs * send_fps + 0.5))
        # Clip and mask must have the same frame count (Bria refuses "Video lengths do not match"): pin both to n
        # frames, padded with the last frame when rounding comes up short
        frames = ["-frames:v", str(n)]
        pad = f"tpad=stop_mode=clone:stop={n}"
        ffmpeg.run(["-y", "-loglevel", "error", *cut, "-i", media_arg(src), "-an", "-vf", f"scale={sw}:{sh}:flags=lanczos,fps={send_fps:.6f},{pad}",
                    *frames, "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", media_arg(clip)])
        vf = f"scale={sw}:{sh}:flags=neighbor,fps={send_fps:.6f},{pad}," + grow_filter(int(params["grow"]), invert=False)
        ffmpeg.run(["-y", "-loglevel", "error", *cut, "-i", media_arg(mask), "-an", "-vf", vf, *frames, "-c:v", "libx264", "-preset", "medium",
                    "-crf", "10", "-pix_fmt", "yuv420p", media_arg(msk)])
        fal = FalProvider()
        if eng == "ltx":
            # prompt expansion off: the prompt says what is behind the object, and an expanded one may invent more
            body = {"video_url": fal.upload(clip), "mask_video_url": fal.upload(msk), "prompt": params["prompt"],
                    "num_inference_steps": int(params["steps"]), "num_frames": n, "frames_per_second": send_fps,
                    "generate_audio": False, "enable_prompt_expansion": False, "video_quality": "high"}
            if params["seed"] is not None:
                body["seed"] = int(params["seed"])
            usd = ltx_usd(sw, sh, n)
        else:
            body = {"video_url": fal.upload(clip), "mask_video_url": fal.upload(msk), "auto_trim": True, "preserve_audio": False,
                    "output_container_and_codec": "mp4_h264"}
            usd = round(secs * USD["bria_per_s"], 4)
        res = fal.run(ENDPOINT[eng], body)
        (work / "response.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        url = (res.get("video") or {}).get("url", "")
        if not url.startswith("https://"):
            raise CapabilityError(f"cleanplate: {eng} returned no video url", usd=usd)
        raw = work / "engine_out.mp4"
        download(url, raw)
        out = work / "cleanplate.mp4"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(raw), "-an", "-vf", f"scale={w}:{h}:flags=lanczos,fps={fps:.6f}", "-c:v", "libx264",
                    "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", media_arg(out)])
        got = float(ffmpeg.duration(out) or 0.0)
        # QC: four frames of source over clean plate, and how much the engine changed what the mask keeps
        qdir = work / "qc"
        qdir.mkdir()
        sf, of, mf = [], [], []
        for k in range(4):
            t = (k + 0.5) * min(secs, got or secs) / 4
            for name, srcv, lst in (("s", clip, sf), ("o", out, of), ("m", msk, mf)):
                p = qdir / f"{name}{k}.png"
                ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", media_arg(srcv), "-frames:v", "1", media_arg(p)])
                lst.append(p)
        tw = 240
        tiles = [Image.open(p).convert("RGB") for p in sf + of]
        th = round(tw * tiles[0].height / tiles[0].width)
        sheet = Image.new("RGB", (4 * tw + 18, 2 * th + 6), (20, 20, 20))
        for i, t in enumerate(tiles):
            sheet.paste(t.resize((tw, th), Image.LANCZOS), ((i % 4) * (tw + 6), (i // 4) * (th + 6)))
        sheet.save(work / "strip.jpg", quality=88)
        metrics = {"engine": eng, "endpoint": ENDPOINT[eng], "frames_in": n, "seconds_in": round(secs, 3), "seconds_out": round(got, 3),
                   "change_outside_mask": change_outside(sf, of, mf), "seed": res.get("seed")}
        notes = []
        if got and abs(got - secs) > 0.25:
            notes.append(f"clean plate is {got:.2f} s against {secs:.2f} s in (the engine trimmed or re-timed it)")
        if metrics["change_outside_mask"] > 0.06:
            notes.append(f"the engine changed the picture outside the mask by {metrics['change_outside_mask']:.3f}: comp only the masked area back")
        metrics.update(self.removal_check(params["remove"], of, mf, backend, work))
        if metrics.get("frames_still_there"):
            notes.append(f"the {params['remove']} is still in the masked area on {metrics['frames_still_there']} of {metrics['frames_checked']} "
                         f"frames (score {metrics['still_there']:.2f}): the engine filled the hole with the object or a new one like it")
        return Output(files={"cleanplate": out, "mask_sent": msk, "strip": work / "strip.jpg", "response": work / "response.json"},
                      metrics=metrics, qc={"ok": not notes, "notes": notes}, usd=usd)

    def removal_check(self, phrase, out_frames: list[Path], mask_frames: list[Path], backend, work: Path) -> dict:
        """Run Grounding DINO for `phrase` on the clean plate's QC frames (see removal_verdict)."""
        if not phrase:
            return {"removal_checked": False}
        from ...resources.packs import pins
        from .. import devices
        from ..workers import call
        from .matte import DETECTOR, REVISIONS, local_device
        if devices.ml_python() is None:
            return {"removal_checked": False, "removal_skipped": "no ML environment (LUIGI_ML_PY)"}
        job = {"frames": [p.relative_to(work).as_posix() for p in out_frames], "masks": [p.relative_to(work).as_posix() for p in mask_frames],
               "phrase": phrase, "model": DETECTOR, "revision": pins(REVISIONS)[DETECTOR], "device": getattr(backend, "device", None) or local_device(),
               "threshold": GONE_THRESHOLD, "out": "qc/detect.json", "stats": "qc/detect_stats.json"}
        call("cleanplate", "detect_gdino.py", job, work, pins={DETECTOR: pins(REVISIONS)[DETECTOR]}, timeout=1800)
        dets = json.loads((work / "qc" / "detect.json").read_text(encoding="utf-8"))
        return {"removal_checked": True, "remove": phrase, **removal_verdict(dets)}
