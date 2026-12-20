"""Write luigi/resources/packs/*.json version 1.0.0 from the capabilities' own pins and the files on this machine.

    .venv/bin/python scripts/b2_make_packs.py          (needs the pinned weights on disk: luigi edit fetch-weights)

Version 1.0.0 keeps exactly today's commits and checkpoints (tests/test_b2_packs.py checks that). The file list of
each Hugging Face model is what is in its pinned snapshot here (the allow patterns the capabilities download with);
an LFS blob's name is its sha256, other files are hashed. `needs` are estimates until qualification measures them.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from luigi.edit import devices  # noqa: E402
from luigi.edit.caps import beats, depth, faces, flow, lift, matte, retime, tags, transcript  # noqa: E402
from luigi.edit.motion import hyperframes  # noqa: E402

OUT = ROOT / "luigi" / "resources" / "packs"
RAFT_SMALL = {"name": "raft_small_C_T_V2-01064c6d.pth", "url": "https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hf(model: str, rev: str) -> list[dict]:
    snap = devices.ml_home() / "hf_home" / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / rev
    if not snap.is_dir():
        raise SystemExit(f"missing on this machine: {model}@{rev[:8]} (luigi edit fetch-weights first)")
    out = []
    for p in sorted(x for x in snap.rglob("*") if x.is_file()):
        real = p.resolve()
        digest = real.name if len(real.name) == 64 else sha(real)
        out.append({"kind": "hf", "model": model, "rev": rev, "path": p.relative_to(snap).as_posix(), "sha256": digest,
                    "bytes": real.stat().st_size, "licence": model})
    return out


def url(ck: dict, licence: str) -> dict:
    p = devices.ml_home() / "torch_home" / "hub" / "checkpoints" / ck["name"]
    if not p.is_file():
        raise SystemExit(f"missing checkpoint {p}")
    digest = sha(p)
    if ck.get("sha256") and digest != ck["sha256"]:
        raise SystemExit(f"{ck['name']}: file on disk does not match the code's sha256")
    return {"kind": "url", "name": ck["name"], "url": ck["url"], "sha256": digest, "bytes": p.stat().st_size, "licence": licence, "v1": True}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, tg, dp, mt = transcript.REVISIONS, tags.REVISIONS, depth.REVISIONS, matte.REVISIONS
    packs = {
        "runtime": {"summary": "the ML environment: torch 2.15 and the pinned requirements (TransNetV2 weights ship inside its wheel)",
                    "capabilities": ["shots", "track"], "provides": ["soCzech/TransNetV2", "opencv/opencv"], "runtime_gb": 1.0,
                    "files": [{"kind": "runtime", "name": "ml-env", "torch": "2.15"}],
                    "needs": {"shots": {"ram_gb": 1.5, "accel_gb": 0.5}, "track": {"ram_gb": 1.5, "accel_gb": 0}}, "cpu_only": True},
        "analysis": {"summary": "transcript, shots, beats, faces", "capabilities": ["transcript", "beats", "faces"],
                     "files": hf("openai/whisper-large-v3-turbo", tr["openai/whisper-large-v3-turbo"]) + hf("facebook/wav2vec2-base-960h", tr["facebook/wav2vec2-base-960h"])
                     + hf(faces.MODEL, faces.REVISIONS[faces.MODEL]) + [url(beats.CHECKPOINT, "CPJKU/beat_this")],
                     "needs": {"transcript": {"ram_gb": 4.0, "accel_gb": 3.0}, "beats": {"ram_gb": 1.5, "accel_gb": 0.5},
                               "faces": {"ram_gb": 1.0, "accel_gb": 0.3}}, "cpu_only": True},
        "motion": {"summary": "motion layers, transitions, type motion: HyperFrames, Node and headless Chrome", "capabilities": ["motion", "transition", "typemotion", "sting"],
                   "provides": ["heygen-com/hyperframes"], "runtime_gb": 1.5,
                   "files": [{"kind": "runtime", "name": "motion-runtime", "version": hyperframes.VERSION}],
                   "needs": {"motion": {"ram_gb": 2.0, "accel_gb": 0}}, "cpu_only": True},
        "analysis-plus": {"summary": "visual tags (Qwen3-VL-2B), depth, optical flow, retime (RIFE), saliency",
                          "capabilities": ["tags", "depth", "flow", "time", "saliency"],
                          "files": hf("Qwen/Qwen3-VL-2B-Instruct", tg["Qwen/Qwen3-VL-2B-Instruct"]) + hf("depth-anything/Depth-Anything-V2-Small-hf", dp["depth-anything/Depth-Anything-V2-Small-hf"])
                          + [url(flow.CHECKPOINT, "torchvision/raft_large_C_T_V2"), url(retime.CHECKPOINT, "hzwer/Practical-RIFE-v4.25")],
                          "needs": {"tags": {"ram_gb": 9.0, "accel_gb": 6.0}, "depth": {"ram_gb": 2.0, "accel_gb": 1.0},
                                    "flow": {"ram_gb": 3.0, "accel_gb": 2.0}, "time": {"ram_gb": 2.5, "accel_gb": 1.5}}, "cpu_only": False},
        "compositing": {"summary": "matte and local clean plate: SAM 3, SAM 2.1, EdgeTAM, ViTMatte, BiRefNet, Grounding DINO, LaMa",
                        "capabilities": ["matte", "cleanplate", "lift"],
                        "files": sum((hf(m, mt[m]) for m in ("facebook/sam3", "facebook/sam2.1-hiera-tiny", "facebook/sam2.1-hiera-large", "yonigozlan/EdgeTAM-hf",
                                                             "hustvl/vitmatte-small-distinctions-646", "hustvl/vitmatte-base-distinctions-646",
                                                             "ZhengPeng7/BiRefNet_HR-matting", "IDEA-Research/grounding-dino-base")), [])
                        + [url(lift.CHECKPOINT, "advimman/big-lama"), url(RAFT_SMALL, "torchvision/raft_small_C_T_V2")],
                        "needs": {"matte": {"ram_gb": 10.0, "accel_gb": 7.0}, "matte:small": {"ram_gb": 4.0, "accel_gb": 2.5},
                                  "cleanplate": {"ram_gb": 3.0, "accel_gb": 2.0}, "lift": {"ram_gb": 3.0, "accel_gb": 2.0}}, "cpu_only": False},
        "generation": {"summary": "hosted only (fal); no local video generation model is qualified", "capabilities": [], "files": [], "needs": {}, "cpu_only": True},
    }
    for name, p in packs.items():
        m = {"pack": name, "version": "1.0.0", **p, "needs_measured": {}}
        (OUT / f"{name}.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        gb = sum(f.get("bytes", 0) for f in m["files"]) / 1024 ** 3 + m.get("runtime_gb", 0)
        print(f"{name:14s} {len(m['files']):3d} files {gb:5.2f} GB")


if __name__ == "__main__":
    main()
