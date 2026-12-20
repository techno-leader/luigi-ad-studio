"""tags: a short description and search tags for a clip, for the footage registry ("woman holding bottle in closet,
close-up, handheld"). A small local vision-language model looks at a few frames in order.

    model "qwen3-vl-2b"  Qwen/Qwen3-VL-2B-Instruct, Apache-2.0, about 4.7 GB on the Mac's GPU, 5 s a clip
          "qwen3-vl-4b"  Qwen/Qwen3-VL-4B-Instruct, Apache-2.0, sharper, about twice the memory

A hosted model would be another entry here with a hosted backend (B.FAL or an API backend), an estimate() and a
licences.json entry with status "api"; the parsed fields stay the same. Not needed while a clean local model fits.
Qwen2.5-VL-3B is not offered: its licence is Qwen Research (non-commercial).

Output tags.json: {summary, tags, subjects, products, setting, shot_type, camera, lighting, people, actions,
text_on_screen, raw}. Metrics: tag count, parsed or not, timings, GPU memory peak.
"""
from __future__ import annotations

import json
import re

from ...resources.packs import pins
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import call, frame_list, ingested, rel

MODELS = {"qwen3-vl-2b": "Qwen/Qwen3-VL-2B-Instruct", "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct"}
REVISIONS = {"Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
             "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17"}
SHOT_TYPES = ("extreme close-up", "close-up", "medium", "wide", "macro")
CAMERA = ("static", "handheld", "pan", "tilt", "zoom", "tracking")
PROMPT = ('These are {n} frames, in order, from one video clip that may be used in a short-form ad. Reply with JSON only, no prose: '
          '{{"summary": "one plain sentence", "tags": ["8 to 15 lowercase search tags"], "subjects": [], "products": [], "setting": "", '
          '"shot_type": "extreme close-up|close-up|medium|wide|macro", "camera": "static|handheld|pan|tilt|zoom|tracking", '
          '"lighting": "", "people": 0, "actions": [], "text_on_screen": false}}')
LIST_FIELDS = ("tags", "subjects", "products", "actions")


def parse(raw: str) -> dict | None:
    """The JSON object in a model reply (fenced or not), with list fields normalised; None if there is none."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    for k in LIST_FIELDS:
        v = d.get(k, [])
        if isinstance(v, str):
            v = [x for x in re.split(r"[,;\n]", v)]
        d[k] = list(dict.fromkeys(str(x).strip().lower() for x in (v or []) if str(x).strip()))
    for k, allowed in (("shot_type", SHOT_TYPES), ("camera", CAMERA)):
        v = str(d.get(k, "")).strip().lower()
        d[k] = next((a for a in allowed if a == v), next((a for a in allowed if a in v), v))
    try:
        d["people"] = int(d.get("people", 0) or 0)
    except (TypeError, ValueError):
        d["people"] = 0
    d["text_on_screen"] = bool(d.get("text_on_screen", False))
    d["summary"] = str(d.get("summary", "")).strip()
    return d


@register
class Tags(Capability):
    name = "tags"
    version = "1"
    summary = "Description and search tags for the footage registry from a local vision-language model (Qwen3-VL, Apache-2.0)"
    defaults = {"model": "qwen3-vl-2b", "frames": 6, "max_new_tokens": 400, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if p["model"] not in MODELS:
            raise CapabilityError(f"tags: model must be one of {', '.join(MODELS)}")
        if not 1 <= int(p["frames"]) <= 16:
            raise CapabilityError("tags: frames must be 1 to 16")

    def models(self, backend, params):
        return [MODELS[params["model"]]]

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        frames, times = frame_list(ing)
        k = min(int(params["frames"]), len(frames))
        idx = [round(i * (len(frames) - 1) / max(k - 1, 1)) for i in range(k)]
        mid = MODELS[params["model"]]
        revs = pins(REVISIONS)
        job = {"frames": [rel(frames[i], work) for i in idx], "device": backend.device, "model": mid, "revisions": revs,
               "prompt": PROMPT.format(n=k), "max_new_tokens": int(params["max_new_tokens"]), "out": "raw.json"}
        st = call("tags", "tags_vlm.py", job, work, {mid: revs[mid]})
        raw = json.loads((work / "raw.json").read_text(encoding="utf-8"))["raw"]
        d = parse(raw)
        doc = dict(d or {}, raw=raw, frames_used=[times[i] for i in idx], model=mid)
        (work / "tags.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        m = {"parsed": d is not None, "tags": len(doc.get("tags", [])), "summary": doc.get("summary", ""),
             **{x: st[x] for x in ("device", "total_s", "generate_s", "prompt_tokens", "peak_gpu_mb") if x in st}}
        notes = [] if d else ["model reply was not JSON; raw text kept"]
        return Output(files={"tags": work / "tags.json", "log": work / "worker.log"}, metrics=m, qc={"ok": d is not None, "notes": notes})
