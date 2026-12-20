"""Where heavy ML runs: a separate Python environment with torch, so the main package keeps four light dependencies.

The ML environment is found from LUIGI_ML_PY, else `~/Claude code/luigi-ml/.venv` (bin/python or Scripts/python.exe).
Model weights go to LUIGI_ML_HOME (default `~/Claude code/luigi-ml`), never into a cloud-synced folder: OneDrive
syncs every small file and stalls. probe() asks that environment once which devices it can use (cuda, mps, cpu).
"""
from __future__ import annotations

import json
import os
import platform
import subprocess  # nosec B404: argv lists only, fixed interpreter path
from functools import lru_cache
from pathlib import Path

PROBE = (
    "import json\n"
    "try:\n"
    "    import torch\n"
    "    cuda = bool(torch.cuda.is_available())\n"
    "    mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
    "    print(json.dumps({'torch': torch.__version__, 'cuda': cuda, 'mps': mps,\n"
    "                      'cuda_name': torch.cuda.get_device_name(0) if cuda else '',\n"
    "                      'cuda_mem_mb': torch.cuda.get_device_properties(0).total_memory // 2**20 if cuda else 0}))\n"
    "except Exception as e:\n"
    "    print(json.dumps({'torch': '', 'cuda': False, 'mps': False, 'error': str(e)[:200]}))\n"
)


def ml_home() -> Path:
    env = os.environ.get("LUIGI_ML_HOME")
    return Path(env).expanduser() if env else Path.home() / "Claude code" / "luigi-ml"


def ml_python() -> Path | None:
    env = os.environ.get("LUIGI_ML_PY")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    venv = ml_home() / ".venv"
    for rel in (("Scripts", "python.exe"), ("bin", "python")):
        p = venv.joinpath(*rel)
        if p.is_file():
            return p
    return None


def ml_env() -> dict:
    """Environment for a worker process: weights and temp files under ml_home(), MPS falls back to CPU per op."""
    home = ml_home()
    env = dict(os.environ)
    env.update({
        "HF_HOME": str(home / "hf_home"),
        "TORCH_HOME": str(home / "torch_home"),
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "PYTHONIOENCODING": "utf-8",
        "TOKENIZERS_PARALLELISM": "false",
    })
    return env


def has_snapshot(model_id: str, revision: str) -> bool:
    """True when that exact commit of a Hugging Face model is already in the weights folder."""
    return (ml_home() / "hf_home" / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision).is_dir()


@lru_cache(maxsize=1)
def probe() -> dict:
    """{'python': path or '', 'torch': version, 'cuda': bool, 'mps': bool, 'cuda_name': str}. Cached per process."""
    py = ml_python()
    if py is None:
        return {"python": "", "torch": "", "cuda": False, "mps": False, "error": "no ML environment (set LUIGI_ML_PY)"}
    try:
        r = subprocess.run([str(py), "-I", "-c", PROBE], capture_output=True, timeout=120, env=ml_env())  # noqa: S603  # nosec B603
        d = json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError) as e:
        d = {"torch": "", "cuda": False, "mps": False, "error": str(e)[:200]}
    d["python"] = str(py)
    d["platform"] = f"{platform.system()} {platform.machine()}"
    return d


def has(device: str) -> bool:
    """LUIGI_FORCE_CPU=1 hides every GPU, so a GPU machine runs (and qualifies) the CPU-only tier."""
    if device != "cpu" and os.environ.get("LUIGI_FORCE_CPU", "") == "1":
        return False
    p = probe()
    if device == "cpu":
        return bool(p.get("torch"))
    return bool(p.get(device))
