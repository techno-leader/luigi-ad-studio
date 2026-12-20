"""beats: the music's beats and downbeats, so cuts can land on the beat and sections on the bar.

Beat This! (CPJKU, ISMIR 2024; MIT code and weights) from the clip's own audio at 22.05 kHz. The checkpoint is a
pinned file (sha256 below) in the ML weights folder, downloaded once from the authors' server.

Output beats.json: {beats: [s], downbeats: [s], bpm, beats_per_bar, music}. Metrics: counts, bpm, steadiness
(coefficient of variation of the beat interval), whether music was found, timings.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...resources.packs import checkpoint as active_checkpoint
from .. import backends as B
from ..contract import Capability, Output
from ..registry import register
from ..workers import call, ingested, rel

MODEL = "CPJKU/beat_this"
CHECKPOINT = {"name": "beat_this-final0.ckpt", "url": "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
              "sha256": "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"}


def tempo(beats: list[float], downbeats: list[float]) -> dict:
    """bpm from the median beat interval, steadiness as the interval's coefficient of variation, beats per bar."""
    b = np.asarray(beats, dtype=float)
    if len(b) < 4:
        return {"bpm": 0.0, "interval_cv": 0.0, "beats_per_bar": 0, "music": False}
    iv = np.diff(b)
    med = float(np.median(iv))
    cv = float(np.std(iv) / max(np.mean(iv), 1e-6))
    per_bar = 0
    if len(downbeats) >= 2:
        counts = [int(((b >= s) & (b < e)).sum()) for s, e in zip(downbeats[:-1], downbeats[1:], strict=True)]
        per_bar = int(np.bincount(counts).argmax()) if counts else 0
    return {"bpm": round(60.0 / med, 1) if med > 0 else 0.0, "interval_cv": round(cv, 3), "beats_per_bar": per_bar, "music": cv < 0.25}


@register
class Beats(Capability):
    name = "beats"
    version = "1"
    summary = "Beats and downbeats with Beat This! (MIT), bpm and steadiness"
    defaults = {"ingest": {}}
    backends = B.ML_LOCAL

    def models(self, backend, params):
        return [MODEL]

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        out = work / "beats.json"
        if "audio22k" not in ing.files:
            out.write_text(json.dumps({"beats": [], "downbeats": [], "bpm": 0.0, "music": False}, indent=1), encoding="utf-8")
            return Output(files={"beats": out}, metrics={"beats": 0, "downbeats": 0, "bpm": 0.0, "music": False, "has_audio": False},
                          qc={"ok": True, "notes": ["no audio track"]})
        ck = active_checkpoint(CHECKPOINT)
        ckpt = Path(ck["path"])
        job = {"audio": rel(ing.files["audio22k"], work), "device": backend.device, "checkpoint": str(ckpt), "sha256": ck["sha256"],
               "out": "beats.json"}
        st = call("beats", "beats_beatthis.py", job, work, {})
        doc = json.loads(out.read_text(encoding="utf-8"))
        doc.update(tempo(doc["beats"], doc["downbeats"]))
        out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        m = {"beats": len(doc["beats"]), "downbeats": len(doc["downbeats"]), "bpm": doc["bpm"], "interval_cv": doc["interval_cv"],
             "beats_per_bar": doc["beats_per_bar"], "music": doc["music"], **{k: st[k] for k in ("device", "total_s", "predict_s", "peak_gpu_mb") if k in st}}
        notes = [] if doc["music"] else ["no steady beat found (speech, silence or free-time audio)"]
        return Output(files={"beats": out, "log": work / "worker.log"}, metrics=m, qc={"ok": True, "notes": notes})
