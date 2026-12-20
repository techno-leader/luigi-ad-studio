"""analyse: everything P1 knows about a clip, in one call and one JSON.

    luigi edit run analyse --in src=take.mov
    luigi edit run analyse --in src=take.mov --params '{"parts": ["shots", "beats"], "params": {"shots": {"threshold": 0.4}}}'

Runs ingest and then each part as its own capability (each is cached on its own, so asking again for one more part
only runs that part): transcript, shots, beats, faces, flow, saliency, tags. A part that fails is reported in qc
and the rest still run.

Outputs analysis.json (clip facts and input transform, shots, beats, words, faces summary and main-face track, flow
per frame, saliency focus points, tags, the file paths of every array, timings per part) and timeline.png (frames,
shots, beats, words, motion and focus point on one time axis, for a look).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .. import backends as B
from ..contract import Capability, CapabilityError, Output, Result
from ..registry import get, register
from ..workers import frame_list, ingested, sub

PARTS = ("transcript", "shots", "beats", "faces", "flow", "saliency", "tags")


def _read(r: Result, key: str) -> dict:
    return json.loads(Path(r.files[key]).read_text(encoding="utf-8"))


def merge(clip: dict, results: dict[str, Result]) -> dict:
    """The analysis document from the parts that ran."""
    doc: dict = {"clip": clip, "files": {k: {f: str(p) for f, p in r.files.items()} for k, r in results.items()}}
    if "shots" in results:
        s = _read(results["shots"], "shots")
        doc["shots"] = {"cuts": s["cuts"], "shots": s["shots"], "transitions": s["transitions"], "fps": s["fps"]}
    if "beats" in results:
        b = _read(results["beats"], "beats")
        doc["beats"] = {k: b.get(k) for k in ("bpm", "beats", "downbeats", "beats_per_bar", "interval_cv", "music")}
    if "transcript" in results:
        t = _read(results["transcript"], "transcript")
        doc["transcript"] = {k: t.get(k) for k in ("language", "speech", "aligned", "text", "words", "segments")}
    if "faces" in results:
        f = _read(results["faces"], "faces")
        doc["faces"] = {**{k: v for k, v in results["faces"].metrics.items() if k not in ("device", "total_s", "peak_gpu_mb")},
                        "main_face": [{"t": fr.get("t"), "box": fr["faces"][0]["box"] if fr["faces"] else None, "count": len(fr["faces"]),
                                       "skin": fr["skin"]} for fr in f["frames"]]}
    if "flow" in results:
        fl = _read(results["flow"], "summary")
        doc["flow"] = {k: fl[k] for k in ("fps", "size", "times", "mean", "residual", "camera")}
        doc["flow"].update({k: results["flow"].metrics[k] for k in ("motion_mean", "motion_peak", "camera_share")})
    if "saliency" in results:
        sa = _read(results["saliency"], "saliency")
        doc["saliency"] = {"points": [{k: p[k] for k in ("t", "x", "y", "confidence", "lead")} for p in sa["frames"]],
                           **{k: results["saliency"].metrics[k] for k in ("travel_per_s", "confidence_mean", "lead_share")}}
    if "tags" in results:
        tg = _read(results["tags"], "tags")
        doc["tags"] = {k: tg.get(k) for k in ("summary", "tags", "subjects", "products", "setting", "shot_type", "camera", "lighting",
                                              "people", "actions", "text_on_screen")}
    return doc


def timeline(doc: dict, frames: list[Path], times: list[float], out: Path, width: int = 1200) -> Path:
    """One picture of the clip on a time axis: thumbnails, shots, beats, words, motion, focus point x and y."""
    dur = max(float(doc["clip"].get("duration") or 0.0), times[-1] if times else 0.0, 0.1)
    pad, lab = 10, 70
    w = width - lab - pad

    def X(t):
        return lab + w * min(max(t, 0.0), dur) / dur

    n = 8
    th_w = w // n
    im0 = Image.open(frames[0])
    th_h = round(th_w * im0.height / im0.width)
    rows = [("frames", th_h), ("shots", 26), ("beats", 26), ("words", 34), ("motion", 60), ("focus x", 40), ("focus y", 40)]
    H = pad + sum(h + 8 for _, h in rows) + 18
    img = Image.new("RGB", (width, H), (250, 250, 248))
    d = ImageDraw.Draw(img)
    y = pad
    grid = (215, 215, 210)
    ink = (40, 40, 40)
    for name, h in rows:
        d.text((6, y + h / 2 - 6), name, fill=ink)
        d.rectangle([lab, y, lab + w, y + h], outline=grid)
        if name == "frames":
            for k in range(n):
                t = dur * (k + 0.5) / n
                i = int(np.argmin(np.abs(np.asarray(times) - t)))
                tim = Image.open(frames[i]).convert("RGB").resize((th_w - 2, th_h), Image.LANCZOS)
                img.paste(tim, (lab + k * th_w + 1, y))
        elif name == "shots" and "shots" in doc:
            cols = [(120, 160, 220), (170, 200, 240)]
            for k, s in enumerate(doc["shots"]["shots"]):
                d.rectangle([X(s["start_s"]), y + 3, X(s["end_s"]), y + h - 3], fill=cols[k % 2])
            for c in doc["shots"]["cuts"]:
                d.line([X(c["time"]), y, X(c["time"]), y + h], fill=(200, 40, 40), width=2)
        elif name == "beats" and "beats" in doc:
            for b in doc["beats"]["beats"] or []:
                d.line([X(b), y + h * 0.45, X(b), y + h - 2], fill=ink, width=1)
            for b in doc["beats"]["downbeats"] or []:
                d.line([X(b), y + 2, X(b), y + h - 2], fill=(200, 40, 40), width=2)
            if doc["beats"].get("bpm"):
                d.text((lab + w - 70, y + 2), f"{doc['beats']['bpm']} bpm", fill=ink)
        elif name == "words" and "transcript" in doc:
            for k, wd in enumerate(doc["transcript"]["words"] or []):
                x0, x1 = X(wd["start"]), max(X(wd["end"]), X(wd["start"]) + 2)
                d.rectangle([x0, y + 3 + (k % 2) * 14, x1, y + 15 + (k % 2) * 14], fill=(250, 214, 140) if wd.get("aligned") else (230, 230, 230))
                d.text((x0 + 1, y + 3 + (k % 2) * 14), wd["word"][:12], fill=ink)
        elif name == "motion" and "flow" in doc:
            fl = doc["flow"]
            for key, col in (("mean", (60, 120, 200)), ("residual", (220, 110, 40))):
                v = np.asarray(fl[key], dtype=float)
                if len(v) > 1:
                    top = max(float(np.percentile(np.asarray(fl["mean"]), 99)), 1e-6)
                    pts = [(X(t), y + h - 2 - (h - 4) * min(val / top, 1.0)) for t, val in zip(fl["times"], v, strict=True)]
                    d.line(pts, fill=col, width=2)
        elif name.startswith("focus") and "saliency" in doc:
            key = "x" if name.endswith("x") else "y"
            pts = [(X(p["t"]), y + 2 + (h - 4) * p[key]) for p in doc["saliency"]["points"]]
            if len(pts) > 1:
                d.line(pts, fill=(200, 40, 40), width=2)
        y += h + 8
    for k in range(int(dur) + 1):
        d.line([X(k), y - 4, X(k), y], fill=ink)
        d.text((X(k) - 6, y + 1), f"{k}s", fill=ink)
    img.save(out)
    return out


@register
class Analyse(Capability):
    name = "analyse"
    version = "1"
    summary = "All of P1 in one call: transcript, shots, beats, faces and skin, flow, saliency, tags; analysis.json and a timeline"
    defaults = {"parts": list(PARTS), "params": {}, "ingest": {}, "timeline": True}
    backends = B.ML_LOCAL

    def check(self, p):
        bad = [x for x in p["parts"] if x not in PARTS]
        if not p["parts"] or bad:
            raise CapabilityError(f"analyse: parts must be from {', '.join(PARTS)} (unknown: {bad})")
        extra = [k for k in p["params"] if k not in PARTS]
        if extra:
            raise CapabilityError(f"analyse: params has keys that are not parts: {extra}")

    def part_params(self, part: str, params: dict) -> dict:
        return {**params["params"].get(part, {}), "ingest": params["ingest"]}

    def models(self, backend, params):
        out = ["ffmpeg"]
        for part in params["parts"]:
            cap = get(part)
            out += cap.models(backend, cap.validate(self.part_params(part, params)))
        return list(dict.fromkeys(out))

    def execute(self, inputs, params, backend, work):
        src = inputs["src"]
        t0 = time.time()
        ing = ingested(src, work, params["ingest"])
        timings = {"ingest": {"seconds": ing.seconds, "cached": ing.cached}}
        results: dict[str, Result] = {}
        notes = list(ing.qc.get("notes", []))
        failed = []
        for part in params["parts"]:
            try:
                r = sub(part, src, work, self.part_params(part, params), backend)
            except CapabilityError as e:
                failed.append(part)
                notes.append(f"{part} failed: {str(e)[:300]}")
                continue
            results[part] = r
            timings[part] = {"seconds": r.seconds, "cached": r.cached, "device": r.metrics.get("device", ""), "peak_gpu_mb": r.metrics.get("peak_gpu_mb", 0)}
            notes += [f"{part}: {n}" for n in r.qc.get("notes", [])]
        meta = json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))
        clip = {"name": Path(src).name, "duration": meta["duration"], "fps": meta["fps"], "size": meta["probe"].get("width") and [meta["probe"]["width"], meta["probe"]["height"]],
                "proxy_size": meta["proxy_size"], "transform": meta["transform"], "reason": meta["reason"], "levels": meta["levels"],
                "has_audio": meta["has_audio"], "probe": meta["probe"]}
        doc = merge(clip, results)
        doc["files"]["ingest"] = {k: str(v) for k, v in ing.files.items()}
        doc["timings"] = timings
        doc["failed"] = failed
        (work / "analysis.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        files = {"analysis": work / "analysis.json"}
        if params["timeline"]:
            frames, times = frame_list(ing)
            files["timeline"] = timeline(doc, frames, times, work / "timeline.png")
        if "saliency" in results and "strip" in results["saliency"].files:
            strip = work / "saliency_strip.jpg"
            strip.write_bytes(Path(results["saliency"].files["strip"]).read_bytes())
            files["saliency_strip"] = strip
        run_s = round(sum(v["seconds"] for v in timings.values() if not v["cached"]), 2)
        peaks = [v.get("peak_gpu_mb", 0) or 0 for v in timings.values()]
        m = {"parts": list(results), "failed": failed, "duration": meta["duration"], "transform": meta["transform"],
             "shots": len(doc.get("shots", {}).get("shots", [])), "cuts": len(doc.get("shots", {}).get("cuts", [])),
             "words": len((doc.get("transcript") or {}).get("words") or []), "bpm": (doc.get("beats") or {}).get("bpm", 0.0),
             "face_share": (doc.get("faces") or {}).get("face_share", 0.0), "motion_mean": (doc.get("flow") or {}).get("motion_mean", 0.0),
             "tags": (doc.get("tags") or {}).get("tags", []), "timings": timings, "parts_s": run_s, "wall_s": round(time.time() - t0, 2),
             "peak_gpu_mb": max(peaks) if peaks else 0}
        return Output(files=files, metrics=m, qc={"ok": not failed, "notes": notes})
