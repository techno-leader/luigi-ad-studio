"""faces: where the faces are on every analysis frame, the main face's track, and a skin mask.

YuNet (OpenCV Zoo, MIT) finds faces and five landmarks (eyes, nose tip, mouth corners). The skin mask is a chroma
model seeded on each face's cheeks, so it follows the person's own skin tone under the scene's light; it is a guide
for grading and retouch masks, not a matte. Runs on the CPU in the ML environment (OpenCV); fast at 640 px.

Outputs faces.json (per frame: faces with normalised boxes, landmarks and scores, skin share), skin.npz (bit-packed
masks, unpack with numpy.unpackbits(skin, axis=-1)[..., :w]). Metrics: frames with a face, faces per frame, main face
size and centre, skin share, timings.
"""
from __future__ import annotations

import json

import numpy as np

from ...resources.packs import pins as _pins
from .. import backends as B
from .. import devices
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import call, frame_list, ingested, rel

MODEL = "opencv/face_detection_yunet"
REVISIONS = {MODEL: "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"}
ONNX = "face_detection_yunet_2023mar.onnx"


def model_path() -> str:
    from ...resources.packs import pins

    rev = pins(REVISIONS)[MODEL]
    p = devices.ml_home() / "hf_home" / "hub" / ("models--" + MODEL.replace("/", "--")) / "snapshots" / rev / ONNX
    if not p.is_file():
        raise CapabilityError(f"faces: YuNet weights missing at {p} (hf download {MODEL} {ONNX} --revision {rev})")
    return str(p)


def summarise(doc: dict) -> dict:
    fr = doc["frames"]
    with_face = [f for f in fr if f["faces"]]
    main = [f["faces"][0] for f in with_face]
    areas = [f["box"][2] * f["box"][3] for f in main]
    cx = [f["box"][0] + f["box"][2] / 2 for f in main]
    cy = [f["box"][1] + f["box"][3] / 2 for f in main]
    return {"frames": len(fr), "face_frames": len(with_face), "face_share": round(len(with_face) / max(len(fr), 1), 3),
            "max_faces": max((len(f["faces"]) for f in fr), default=0),
            "main_face_area": round(float(np.median(areas)), 4) if areas else 0.0,
            "main_face_centre": [round(float(np.median(cx)), 3), round(float(np.median(cy)), 3)] if main else None,
            "skin_share": round(float(np.mean([f["skin"] for f in fr])), 4) if fr else 0.0,
            "skin_seeded": bool(fr and fr[-1]["seeded"])}


@register
class Faces(Capability):
    name = "faces"
    version = "1"
    summary = "Faces and landmarks per analysis frame (YuNet, MIT) and a face-seeded skin mask"
    defaults = {"score": 0.7, "mask_long": 320, "skin_sigma": 2.5, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if not 0 < float(p["score"]) < 1:
            raise CapabilityError("faces: score must be between 0 and 1")
        if not 32 <= int(p["mask_long"]) <= 2048:
            raise CapabilityError("faces: mask_long must be 32 to 2048")

    def models(self, backend, params):
        return [MODEL, "luigi/skin-chroma"]

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        frames, times = frame_list(ing)
        job = {"frames": [rel(f, work) for f in frames], "model": model_path(), "score": float(params["score"]), "mask_long": int(params["mask_long"]),
               "skin_sigma": float(params["skin_sigma"]), "out": "faces.json", "masks": "skin.npz"}
        st = call("faces", "faces_yunet.py", job, work, _pins(REVISIONS))
        doc = json.loads((work / "faces.json").read_text(encoding="utf-8"))
        for f, t in zip(doc["frames"], times, strict=True):
            f["t"] = t
        (work / "faces.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        m = summarise(doc)
        m.update({k: st[k] for k in ("device", "total_s", "peak_gpu_mb") if k in st})
        notes = []
        if m["face_frames"] and not m["skin_seeded"]:
            notes.append("skin model never seeded from a face: generic prior used")
        if not m["face_frames"]:
            notes.append("no faces found")
        return Output(files={"faces": work / "faces.json", "skin": work / "skin.npz", "log": work / "worker.log"}, metrics=m, qc={"ok": True, "notes": notes})
