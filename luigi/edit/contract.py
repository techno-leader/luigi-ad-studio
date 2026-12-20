"""The capability contract: every editing capability is called the same way and returns the same shape.

    from luigi.edit import run
    r = run("matte", {"src": "take.mov"}, {"objects": [{"prompt": "woman"}], "start": 6, "end": 11})
    r.files["cutout"], r.metrics["chatter"], r.qc["ok"], r.backend, r.licence, r.usd

What `run` guarantees, for every capability:
  - parameters are plain JSON, merged over the capability's defaults; an unknown key is an error, not ignored
  - the backend is picked by the router (laptop CUDA, Mac MPS, CPU or a hosted API) unless one is named
  - every model the call would use is checked against the licence registry before anything runs
  - the result is content-addressed: inputs' bytes + parameters + capability version + backend + models.
    A repeat call returns the cached result without running anything
  - a paid call is estimated and reserved against the project ledger first, and recorded after
  - outputs are written to a temporary folder and moved into place only when the call finished, so a killed run
    never leaves a half-written result under its final key
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..providers.base import file_sha256
from . import backends as B
from . import licences as L

CLOUD_MARKERS = ("CloudStorage", "OneDrive", "Dropbox", "Google Drive", "iCloud")


class CapabilityError(RuntimeError):
    """usd: money already spent when the call failed after a paid step (recorded on the ledger all the same)."""

    def __init__(self, msg: str = "", usd: float = 0.0):
        super().__init__(msg)
        self.usd = float(usd or 0.0)


@dataclass
class Result:
    capability: str
    key: str
    backend: str
    models: list[str]
    licence: str
    files: dict[str, Path] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    qc: dict = field(default_factory=lambda: {"ok": True, "notes": []})
    usd: float = 0.0
    seconds: float = 0.0
    cached: bool = False

    def to_json(self) -> dict:
        d = asdict(self)
        d["files"] = {k: str(v) for k, v in self.files.items()}
        return d


@dataclass
class Output:
    """What a capability's execute() hands back. Paths are inside the work folder it was given."""
    files: dict[str, Path] = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    qc: dict = field(default_factory=lambda: {"ok": True, "notes": []})
    usd: float = 0.0


class Capability:
    """Subclass, set the class attributes, implement execute(). Register with registry.register()."""

    name: str = ""
    version: str = "1"
    summary: str = ""
    inputs: tuple[str, ...] = ("src",)  # named file slots, all required
    optional: tuple[str, ...] = ()  # named file slots a call may add (each one given is hashed into the cache key)
    defaults: dict = {}
    backends: tuple[B.Backend, ...] = (B.LOCAL,)

    def check(self, params: dict) -> None:
        """Raise CapabilityError for a bad value. Called after defaults are merged."""

    def cache_extra(self, params: dict, inputs: dict | None = None) -> dict | None:
        """Anything besides inputs and params that the result depends on (a data file it reads at run time), for the
        cache key. None, the default, leaves the key as it always was."""
        return None

    def models(self, backend: B.Backend, params: dict) -> list[str]:
        """Every model id this call would use on this backend (each must be in the licence registry)."""
        return []

    def estimate(self, inputs: dict[str, Path], params: dict, backend: B.Backend) -> float:
        """USD this call would cost. Local backends cost nothing."""
        return 0.0

    def execute(self, inputs: dict[str, Path], params: dict, backend: B.Backend, work: Path) -> Output:
        raise NotImplementedError

    # ---------------------------------------------------------------- helpers the engine uses
    def validate(self, params: dict | None) -> dict:
        params = dict(params or {})
        unknown = sorted(set(params) - set(self.defaults))
        if unknown:
            raise CapabilityError(f"{self.name}: unknown parameter(s) {', '.join(unknown)} (known: {', '.join(sorted(self.defaults)) or 'none'})")
        merged = json.loads(json.dumps(self.defaults))
        merged.update(params)
        try:
            merged = json.loads(json.dumps(merged, sort_keys=True))
        except (TypeError, ValueError) as e:
            raise CapabilityError(f"{self.name}: parameters must be plain JSON ({e})") from e
        self.check(merged)
        return merged


def retry(fn, tries: int = 8, first: float = 0.1):
    """Run fn, retrying on PermissionError with backoff (0.1, 0.2, 0.4 ... about 11 s in all). On Windows a virus
    scanner or an indexer can hold a file in a just-written result for a moment, and the folder rename then fails with
    "Access is denied" (WinError 5); seen twice in the P5 laptop check."""
    wait = first
    for attempt in range(tries):
        try:
            return fn()
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 5.0)


def default_cache_root() -> Path:
    from ..pipeline import default_cache_root as root

    return root()


def in_cloud_folder(p: Path) -> bool:
    s = str(Path(p).resolve())
    return any(m in s for m in CLOUD_MARKERS)


_SHA_MEMO: dict[tuple, str] = {}


def _sha(p: Path) -> str:
    """file_sha256, remembered per (path, size, mtime) within this process (a large original is hashed once)."""
    st = Path(p).stat()
    k = (str(p), st.st_size, st.st_mtime_ns)
    if k not in _SHA_MEMO:
        if len(_SHA_MEMO) > 4096:
            _SHA_MEMO.clear()
        _SHA_MEMO[k] = file_sha256(p)
    return _SHA_MEMO[k]


def cache_key(cap: Capability, inputs: dict[str, Path], params: dict, backend: B.Backend, models: list[str]) -> str:
    extra = cap.cache_extra(params, inputs)
    sig = {
        "capability": cap.name,
        "version": cap.version,
        "backend": backend.name,
        "models": sorted(models),
        "params": params,
        "inputs": {k: _sha(v) for k, v in sorted(inputs.items())},
        **({"extra": extra} if extra is not None else {}),
    }
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:20]


def _load(folder: Path) -> Result:
    d = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    d["files"] = {k: folder / v for k, v in d["files"].items()}
    d["cached"] = True
    return Result(**d)


# B2 resources: a running job installs a hook (luigi.resources.scheduler.Resources). plan() may change the params or
# backend (the fallback ladder) or stop the call with a visible blocker; lease() holds the GPU lease, checks the floors
# and guards the network while the capability computes. Outside a job the hook is None and nothing changes.
RESOURCES: contextvars.ContextVar = contextvars.ContextVar("luigi_resources", default=None)
_PLANNED: contextvars.ContextVar = contextvars.ContextVar("luigi_planned", default=None)


def run(name: str, inputs: dict[str, str | os.PathLike], params: dict | None = None, backend: str = "auto",
        mode: str = "client", cache_root: str | os.PathLike | None = None, ledger=None, force: bool = False) -> Result:
    """Run one capability. `mode` is "client" (only commercially clean models) or "rd" (anything, flagged)."""
    from .registry import get

    cap = get(name)
    missing = [s for s in cap.inputs if s not in inputs]
    extra = sorted(set(inputs) - set(cap.inputs) - set(cap.optional))
    if missing or extra:
        allowed = f"exactly {', '.join(cap.inputs)}" + (f" plus any of {', '.join(cap.optional)}" if cap.optional else "")
        raise CapabilityError(f"{name}: inputs must be {allowed} (missing {missing or '-'}, unexpected {extra or '-'})")
    files = {}
    for slot, p in inputs.items():
        fp = Path(p).expanduser().resolve()
        if not fp.is_file():
            raise CapabilityError(f"{name}: input {slot} not found: {fp}")
        files[slot] = fp
    params = cap.validate(params)
    be = B.choose(cap, backend)
    models = cap.models(be, params)
    licence = L.check(models, mode)
    key = cache_key(cap, files, params, be, models)

    root = Path(cache_root).expanduser() if cache_root else default_cache_root()
    if in_cloud_folder(root):
        raise CapabilityError(f"cache folder {root} is inside a cloud-synced folder; set LUIGI_CACHE to a local folder")
    final = root / "edit" / cap.name / key
    if (final / "result.json").is_file() and not force:
        with contextlib.suppress(OSError):
            os.utime(final)  # last use, for the storage view's "unused for 30 days" (B2.7)
        return _load(final)
    hook = RESOURCES.get()
    if hook is not None and _PLANNED.get() != name:
        p2, b2 = hook.plan(cap, params, backend)
        if p2 != params or b2 != backend:
            tok = _PLANNED.set(name)
            try:
                return run(name, inputs, p2, b2, mode, cache_root, ledger, force)
            finally:
                _PLANNED.reset(tok)
    # one computation per cache key at a time: a second identical call (another thread or process) waits here and then
    # gets the first one's result as a cache hit, instead of computing it again into a colliding work folder
    from ..ledger import _file_lock

    with _file_lock(root / "edit" / ".locks" / f"{cap.name}-{key}.lock"):
        if (final / "result.json").is_file() and not force:
            return _load(final)
        return _execute(cap, name, files, params, be, models, licence, key, root, final, ledger)


def _execute(cap, name, files, params, be, models, licence, key, root, final, ledger) -> Result:
    usd_est = float(cap.estimate(files, params, be) or 0.0)
    if usd_est > 0:
        if ledger is None:
            raise CapabilityError(f"{name} on {be.name} costs about USD {usd_est:.3f}; pass a project ledger to spend")
        rid = ledger.reserve(usd_est, f"edit:{name} {key}")  # the key lets a job link the hold to this exact call
    work = final.with_name(f".{key}.partial-{os.getpid()}-{threading.get_ident()}")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    hook = RESOURCES.get()
    try:
        with (hook.lease(cap, be, params) if hook is not None else contextlib.nullcontext()):
            out = cap.execute(files, params, be, work)
        for k, p in out.files.items():
            p = Path(p)
            if not p.exists() or work not in p.resolve().parents:
                raise CapabilityError(f"{name}: output {k} is missing or outside the work folder: {p}")
        res = Result(capability=cap.name, key=key, backend=be.name, models=models, licence=licence,
                     files={k: Path(p).resolve().relative_to(work.resolve()) for k, p in out.files.items()},
                     metrics=out.metrics, qc=out.qc, usd=round(float(out.usd), 4), seconds=round(time.time() - t0, 2))
        doc = res.to_json()
        # B2.7: what this entry was made from, so cleanup can tell whether its originals still exist
        (work / "sources.json").write_text(json.dumps({k: {"path": str(v), "sha256": _sha(v), "bytes": v.stat().st_size} for k, v in files.items()}),
                                           encoding="utf-8")
        (work / "result.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        if final.exists():
            retry(lambda: shutil.rmtree(final))
        retry(lambda: os.replace(work, final))
    except BaseException as e:
        spent = float(getattr(e, "usd", 0.0) or 0.0)
        if spent > 0 and ledger is not None:
            if usd_est > 0:  # charge recorded and hold dropped together
                ledger.settle(rid, f"edit:{name} (failed)", spent, provider=be.name, model=",".join(models), note=str(e)[:200])
                usd_est = 0.0
            else:
                ledger.record(f"edit:{name} (failed)", spent, provider=be.name, model=",".join(models), note=str(e)[:200])
            keep = root / "edit" / "_failed" / f"{key}-{os.getpid()}"  # what the paid call returned, for a look
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(work), str(keep))
        shutil.rmtree(work, ignore_errors=True)
        if usd_est > 0:
            ledger.release(rid)  # failed with no charge reported: drop the hold
        raise
    if usd_est > 0:
        ledger.settle(rid, f"edit:{name}", res.usd, provider=be.name, model=",".join(models))
    elif ledger is not None and res.usd > 0:
        ledger.record(f"edit:{name}", res.usd, provider=be.name, model=",".join(models))
    out_res = _load(final)
    out_res.cached = False
    return out_res
