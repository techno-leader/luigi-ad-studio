"""Shared plumbing for capabilities that run a model in the ML environment, or that build on another capability.

    stats = call("transcript", "transcript_whisper.py", job, work, pins)    # job.json -> worker -> stats.json
    ing = ingested(src, work, params["ingest"])                               # the cached ingest of this clip

A worker is a self-contained script under luigi/edit/ml/, run as `python -I script job.json` in the ML environment.
Paths in a job are relative to the job file. The worker writes the job's "stats" file (JSON) and any arrays next to
it. When every pinned weight is already on disk the worker runs with HF_HUB_OFFLINE=1, so it never touches the network.
"""
from __future__ import annotations

import json
import subprocess  # nosec B404: argv lists only, fixed interpreter path
from pathlib import Path

from . import devices
from .contract import CapabilityError, Result

ML_DIR = Path(__file__).resolve().parent / "ml"


def cache_root_of(work: Path) -> Path:
    """The cache root a running capability was called with: work is <root>/edit/<capability>/.<key>.partial-<pid>."""
    return Path(work).parent.parent.parent


def ingested(src: Path, work: Path, params: dict | None = None) -> Result:
    """The ingest of this clip (proxy, frame cache, audio), from the same cache the calling capability uses."""
    from .contract import run

    return run("ingest", {"src": src}, params or {}, cache_root=cache_root_of(work))


def sub(name: str, src: Path, work: Path, params: dict | None, backend) -> Result:
    """Another capability on the same clip, same cache, same backend when it has one of that name."""
    from .contract import run
    from .registry import get

    names = [b.name for b in get(name).backends]
    return run(name, {"src": src}, params or {}, backend=backend.name if backend.name in names else "auto", cache_root=cache_root_of(work))


def call(cap: str, script: str, job: dict, work: Path, pins: dict[str, str] | None = None, timeout: int = 7200) -> dict:
    """Run one worker. pins: Hugging Face model id -> commit (all on disk means offline). Returns the stats dict."""
    py = devices.ml_python()
    if py is None:
        raise CapabilityError(f"{cap}: no ML environment (set LUIGI_ML_PY)")
    job = dict(job)
    job.setdefault("stats", "stats.json")
    (work / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    env = devices.ml_env()
    if pins is not None and all(devices.has_snapshot(m, r) for m, r in pins.items()):
        env["HF_HUB_OFFLINE"] = "1"
    r = subprocess.run([str(py), "-I", str(ML_DIR / script), str(work / "job.json")], env=env, capture_output=True, timeout=timeout)  # noqa: S603  # nosec B603
    (work / "worker.log").write_bytes(r.stdout + b"\n--- stderr ---\n" + r.stderr)
    stats_path = work / job["stats"]
    if r.returncode != 0 or not stats_path.is_file():
        tail = r.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
        raise CapabilityError(f"{cap}: worker failed: " + " | ".join(tail))
    return json.loads(stats_path.read_text(encoding="utf-8"))


def frame_list(ing: Result) -> tuple[list[Path], list[float]]:
    """The ingest's analysis frames and their times in seconds."""
    meta = json.loads(Path(ing.files["ingest"]).read_text(encoding="utf-8"))
    folder = Path(ing.files["frames"])
    return [folder / f for f in meta["frames"]], list(meta["times"])


def rel(p: Path, work: Path) -> str:
    """A path for a job file: relative to the work folder when inside it, else absolute (the ingest cache)."""
    p = Path(p).resolve()
    w = Path(work).resolve()
    return p.relative_to(w).as_posix() if w in p.parents else str(p)
