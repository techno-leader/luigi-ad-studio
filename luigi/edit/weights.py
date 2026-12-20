"""Fetch the pinned weights the P1, P3 and P4 capabilities use, once per machine, into LUIGI_ML_HOME (never OneDrive).

    luigi edit fetch-weights            Hugging Face snapshots at their pinned commits + two hash-checked checkpoints
    luigi edit fetch-weights --check    only report what is missing

Hugging Face downloads run in the ML environment (it has huggingface_hub); the plain checkpoints (RAFT, Beat This!, LaMa,
RIFE) come through luigi.net.download and must match their sha256 before they are moved into place.
"""
from __future__ import annotations

import hashlib
import json
import subprocess  # nosec B404: argv lists only, fixed interpreter path
from pathlib import Path

from .. import net
from . import devices

HF_SCRIPT = (
    "import json, sys\n"
    "from huggingface_hub import snapshot_download\n"
    "for m in json.loads(sys.argv[1]):\n"
    "    print(snapshot_download(m['id'], revision=m['rev'], allow_patterns=m['allow']), flush=True)\n"
)


def plan() -> tuple[list[dict], list[dict]]:
    """(Hugging Face snapshots, plain checkpoints) the P1 and P3 capabilities pin."""
    from .caps import beats, depth, faces, flow, lift, retime, tags, transcript

    hf = [{"id": m, "rev": r, "allow": ["*.json", "*.txt", "model.safetensors"]} for m, r in transcript.REVISIONS.items()]
    hf.append({"id": faces.MODEL, "rev": faces.REVISIONS[faces.MODEL], "allow": [faces.ONNX, "LICENSE"]})
    m2b = tags.MODELS["qwen3-vl-2b"]
    hf.append({"id": m2b, "rev": tags.REVISIONS[m2b], "allow": ["*.json", "*.txt", "model.safetensors"]})
    hf += [{"id": m, "rev": r, "allow": ["*.json", "model.safetensors"]} for m, r in depth.REVISIONS.items()]  # P3
    return hf, [flow.CHECKPOINT, beats.CHECKPOINT, lift.CHECKPOINT, retime.CHECKPOINT]  # P4: RIFE 4.25


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def missing() -> list[str]:
    hf, ck = plan()
    out = [f"{m['id']}@{m['rev'][:8]}" for m in hf if not devices.has_snapshot(m["id"], m["rev"])]
    folder = devices.ml_home() / "torch_home" / "hub" / "checkpoints"
    out += [c["name"] for c in ck if not (folder / c["name"]).is_file()]
    return out


def fetch(log=print) -> list[str]:
    """Download what is missing; returns what is still missing afterwards."""
    hf, ck = plan()
    todo = [m for m in hf if not devices.has_snapshot(m["id"], m["rev"])]
    if todo:
        py = devices.ml_python()
        if py is None:
            raise RuntimeError("no ML environment (set LUIGI_ML_PY); see luigi/edit/ml/requirements.txt")
        log(f"  Hugging Face: {', '.join(m['id'] for m in todo)}")
        r = subprocess.run([str(py), "-I", "-c", HF_SCRIPT, json.dumps(todo)], env=devices.ml_env(), capture_output=True, timeout=7200)  # noqa: S603  # nosec B603
        if r.returncode != 0:
            raise RuntimeError("Hugging Face download failed: " + r.stderr.decode("utf-8", "replace")[-600:])
    folder = devices.ml_home() / "torch_home" / "hub" / "checkpoints"
    for c in ck:
        dst = folder / c["name"]
        if dst.is_file():
            continue
        log(f"  {c['name']} from {c['url']}")
        tmp = net.download(c["url"], folder / (c["name"] + ".download"))
        if sha256(tmp) != c["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{c['name']}: sha256 does not match the pinned hash; not installed")
        tmp.replace(dst)
    return missing()
