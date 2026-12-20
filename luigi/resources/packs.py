"""Model and runtime packs (B2.2): versioned manifests with checksums, licences and needs; resumable install,
integrity checks and rollback.

    luigi resources packs                     what is installed, active, broken or missing, with sizes
    luigi resources install analysis-plus     download what is missing, verify every file, then make it active
    luigi resources verify [--deep]           sizes (fast) or sha256 (deep) of every active file
    luigi resources rollback compositing      back to the previous version (kept until the next one has run a job)

A manifest lives in luigi/resources/packs/<name>.json. Each file is one of:
    hf       a file of a Hugging Face model at a pinned commit, in <ml_home>/hf_home (huggingface_hub resumes)
    url      a plain checkpoint, in <ml_home>/torch_home/hub/checkpoints (HTTP Range resume through luigi.net)
    runtime  an environment (the ML venv, the motion runtime) installed by its own installer and checked by version

Every hf and url file has a sha256, a size and a licence registry key; a file whose key the registry would block in
client work cannot be in a pack (tests/test_b2_packs.py). Installed state is <ml_home>/packs/state.json:
{pack: {"active": v, "previous": v, "versions": {v: manifest}}}. Nothing becomes active until every file of that
version verifies. Capabilities ask `pins()` and `checkpoint()` for the active version's commits and files, so a
rollback changes what runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess  # nosec B404: argv lists only, fixed interpreter path
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path

from ..edit import devices

STARTER = ("runtime", "analysis", "motion")  # Decision D1: the 4.5 GB starter; the rest on first use
ORDER = ("runtime", "analysis", "motion", "analysis-plus", "compositing", "generation")
NO_PACK = {"ffmpeg"}  # models served by the main package or a system tool


class PackError(RuntimeError):
    pass


# ---------------- manifests
def manifest(name: str) -> dict:
    try:
        text = resources.files("luigi.resources").joinpath("packs", f"{name}.json").read_text(encoding="utf-8")
    except (FileNotFoundError, OSError) as e:
        raise PackError(f"no pack {name!r} (packs: {', '.join(ORDER)})") from e
    return json.loads(text)


def manifests() -> dict[str, dict]:
    return {n: manifest(n) for n in ORDER}


def size_gb(m: dict) -> float:
    return round(sum(int(f.get("bytes", 0)) for f in m["files"]) / 1024 ** 3 + float(m.get("runtime_gb", 0)), 2)


def model_pack(model: str) -> str | None:
    """The pack that carries this model (registry key), or None when it needs no pack."""
    if model in NO_PACK or model.startswith(("luigi/", "font:", "asset:", "photo:")):
        return None
    for n, m in manifests().items():
        if model in m.get("provides", []) or any(f.get("model") == model for f in m["files"]):
            return n
    return None


# ---------------- installed state
def state_path() -> Path:
    return devices.ml_home() / "packs" / "state.json"


_CACHE: dict = {"mtime": None, "state": None}


def state() -> dict:
    p = state_path()
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        return {}
    if _CACHE["mtime"] != mt:
        try:
            _CACHE["state"], _CACHE["mtime"] = json.loads(p.read_text(encoding="utf-8")), mt
        except (OSError, ValueError):
            return {}
    return _CACHE["state"] or {}


def _write_state(s: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    _CACHE["mtime"] = None


def active(name: str) -> dict | None:
    """The active manifest of an installed pack (None when not installed)."""
    e = state().get(name)
    return e["versions"].get(e["active"]) if e and e.get("active") else None


# ---------------- what capabilities ask
def pins(defaults: dict[str, str]) -> dict[str, str]:
    """{model: commit} with the active pack version's commit for each model a pack carries; the code's pin otherwise."""
    out = dict(defaults)
    for e in state().values():
        m = e.get("versions", {}).get(e.get("active") or "")
        for f in (m or {}).get("files", []):
            if f.get("kind") == "hf" and f.get("model") in out:
                out[f["model"]] = f["rev"]
    return out


def checkpoint(default: dict) -> dict:
    """A capability's CHECKPOINT dict with the active pack's url, sha256 and path for that file name."""
    out = dict(default)
    out.setdefault("path", str(checkpoints_dir() / default["name"]))
    for e in state().values():
        m = e.get("versions", {}).get(e.get("active") or "")
        for f in (m or {}).get("files", []):
            if f.get("kind") == "url" and f.get("name") == default["name"]:
                out.update({"url": f["url"], "sha256": f["sha256"], "path": str(file_path(f))})
    return out


# ---------------- where files live
def checkpoints_dir() -> Path:
    return devices.ml_home() / "torch_home" / "hub" / "checkpoints"


def file_path(f: dict) -> Path:
    if f["kind"] == "hf":
        return devices.ml_home() / "hf_home" / "hub" / ("models--" + f["model"].replace("/", "--")) / "snapshots" / f["rev"] / f["path"]
    if f["kind"] == "url":
        # Version 1 files sit under their own name, where the capabilities always looked. A later version's file goes
        # to a content-addressed folder, so the previous version stays on disk for rollback.
        if f.get("v1"):
            return checkpoints_dir() / f["name"]
        return devices.ml_home() / "packs" / "files" / f["sha256"][:16] / f["name"]
    raise PackError(f"no path for a {f['kind']} file")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- checks
def check_file(f: dict, deep: bool = False) -> str | None:
    """None when the file is right; else a short reason."""
    if f["kind"] == "runtime":
        return check_runtime(f)
    p = file_path(f)
    if not p.exists():
        return "missing"
    try:
        size = p.stat().st_size
    except OSError:
        return "unreadable"
    if "bytes" in f and size != int(f["bytes"]):
        return f"size {size} != {f['bytes']}"
    if deep:
        rp = p.resolve()
        name = rp.name
        # A Hugging Face LFS blob is named by its sha256, so the name already proves the content unless it is altered
        # in place; deep mode hashes anyway.
        if sha256(rp) != f["sha256"]:
            return "sha256 mismatch" + (" (blob renamed?)" if len(name) == 64 and name != f["sha256"] else "")
    return None


def check_runtime(f: dict) -> str | None:
    if f["name"] == "ml-env":
        p = devices.probe()
        if not p.get("torch"):
            return "ML environment missing (" + (p.get("error") or "no torch") + ")"
        want = f.get("torch")
        if want and not str(p["torch"]).startswith(want):
            return f"torch {p['torch']} != {want}"
        return None
    if f["name"] == "motion-runtime":
        try:
            from ..edit.motion import hyperframes

            v = hyperframes.installed_version()
        except Exception as e:  # noqa: BLE001 (reported, not raised)
            return f"motion runtime unavailable ({str(e)[:80]})"
        if not v:
            return "motion runtime not installed"
        if f.get("version") and v != f["version"]:
            return f"motion runtime {v} != {f['version']}"
        return None
    return f"unknown runtime {f['name']}"


def verify(name: str, deep: bool = False, m: dict | None = None) -> dict[str, str]:
    """{file label: problem} for the given manifest (default: the active one, else the shipped one)."""
    m = m or active(name) or manifest(name)
    bad = {}
    for f in m["files"]:
        why = check_file(f, deep)
        if why:
            bad[label(f)] = why
    return bad


def label(f: dict) -> str:
    return f"{f['model']}/{f['path']}" if f["kind"] == "hf" else f["name"]


def status() -> list[dict]:
    """One row per pack: installed and active version, shipped version, problems, size, whether it is in the starter."""
    rows = []
    st = state()
    for n in ORDER:
        m = manifest(n)
        e = st.get(n, {})
        act = active(n)
        bad = verify(n, m=act or m)
        rows.append({"pack": n, "summary": m.get("summary", ""), "shipped": m["version"], "active": e.get("active"), "previous": e.get("previous"),
                     "installed": act is not None and not bad, "problems": bad, "size_gb": size_gb(m), "starter": n in STARTER,
                     "capabilities": m.get("capabilities", []), "needs": m.get("needs", {})})
    return rows


def ready(name: str) -> tuple[bool, str]:
    """Is this pack usable now? A pack never marked installed still counts when its files are all present and right
    (machines provisioned before B2, by `luigi edit fetch-weights`)."""
    m = active(name) or manifest(name)
    bad = verify(name, m=m)
    if not bad:
        return True, f"{name} {m['version']} ready"
    first = next(iter(bad.items()))
    return False, f"pack {name} is not ready: {first[0]} {first[1]}" + (f" (+{len(bad) - 1} more)" if len(bad) > 1 else "") + \
        f"; run: luigi resources install {name}"


def models_ready(models: list[str]) -> tuple[bool, list[str]]:
    """For a capability's model list: (all ready, reasons for the packs that are not)."""
    why = []
    for n in dict.fromkeys(p for p in (model_pack(m) for m in models) if p):
        ok, r = ready(n)
        if not ok:
            why.append(r)
    return not why, why


# ---------------- install, rollback
Fetcher = Callable[[list[dict], Callable], None]


def _hf_fetch(files: list[dict], log) -> None:
    py = devices.ml_python()
    if py is None:
        raise PackError("no ML environment yet: install the runtime pack first (luigi resources install runtime)")
    by: dict[tuple[str, str], list[str]] = {}
    for f in files:
        by.setdefault((f["model"], f["rev"]), []).append(f["path"])
    todo = [{"id": k[0], "rev": k[1], "allow": v} for k, v in by.items()]
    script = ("import json, sys\nfrom huggingface_hub import snapshot_download\n"
              "for m in json.loads(sys.argv[1]):\n    print(snapshot_download(m['id'], revision=m['rev'], allow_patterns=m['allow']), flush=True)\n")
    log(f"  Hugging Face: {', '.join(m['id'] for m in todo)}")
    r = subprocess.run([str(py), "-I", "-c", script, json.dumps(todo)], env=devices.ml_env(), capture_output=True, timeout=14400)  # noqa: S603  # nosec B603
    if r.returncode != 0:
        raise PackError("Hugging Face download failed (run install again: it resumes): " + r.stderr.decode("utf-8", "replace")[-400:])


def _url_fetch(files: list[dict], log) -> None:
    from .. import net

    for f in files:
        dst = file_path(f)
        log(f"  {f['name']} ({int(f['bytes']) / 1e6:.0f} MB) from {f['url']}")
        net.download(f["url"], dst.with_name(dst.name + ".download"), resume=True, cap=int(f["bytes"]) + 1024)
        tmp = dst.with_name(dst.name + ".download")
        if sha256(tmp) != f["sha256"]:
            tmp.unlink(missing_ok=True)
            raise PackError(f"{f['name']}: sha256 does not match the pack; the download was discarded")
        tmp.replace(dst)


def _runtime_install(files: list[dict], log) -> None:
    for f in files:
        if f["name"] == "ml-env":
            install_ml_env(log)
        elif f["name"] == "motion-runtime":
            from ..edit.motion import hyperframes

            log("  motion runtime (HyperFrames, Node, headless Chrome)")
            hyperframes.setup()


def install_ml_env(log=print) -> None:
    """Create the ML venv under ml_home with uv and the pinned requirements (CUDA machines get the CUDA torch wheel)."""
    import shutil

    from ..edit.ml import __file__ as ml_init

    uv = shutil.which("uv")
    if not uv:
        raise PackError("uv is not installed; install it under your home folder (https://docs.astral.sh/uv/), then run install runtime again")
    venv = devices.ml_home() / ".venv"
    req = Path(ml_init).with_name("requirements.txt")
    log(f"  ML environment at {venv}")
    if not venv.exists():
        subprocess.run([uv, "venv", "-p", "3.12", str(venv)], check=True, timeout=1800)  # noqa: S603  # nosec B603
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if os.name == "nt" and shutil.which("nvidia-smi"):
        subprocess.run([uv, "pip", "install", "-p", str(py), "torch==2.15.0", "torchvision==0.29.2", "--index-url",  # noqa: S603  # nosec B603
                        "https://download.pytorch.org/whl/cu128"], check=True, timeout=7200)
    subprocess.run([uv, "pip", "install", "-p", str(py), "-r", str(req)], check=True, timeout=7200)  # noqa: S603  # nosec B603
    subprocess.run([uv, "pip", "install", "-p", str(py), "--no-deps", "transnetv2-pytorch==1.0.5"], check=True, timeout=1800)  # noqa: S603  # nosec B603
    devices.probe.cache_clear()


FETCHERS: dict[str, Fetcher] = {"hf": _hf_fetch, "url": _url_fetch, "runtime": _runtime_install}


def install(name: str, m: dict | None = None, log=print, fetchers: dict[str, Fetcher] | None = None, policy: str | None = None) -> dict:
    """Bring a pack version to disk and make it active. Resumable: run it again after a break. Returns the status row.
    Under the Local only policy nothing is downloaded outside an explicit install (this call is that install)."""
    from ..edit import licences

    m = m or manifest(name)
    blocked = [f["licence"] for f in m["files"] if f.get("licence") and (licences.lookup(f["licence"]) or {}).get("status") not in licences.CLIENT_OK]
    if blocked:
        raise PackError(f"pack {name} names models the licence registry blocks in client work: {', '.join(blocked)}")
    fx = {**FETCHERS, **(fetchers or {})}
    todo = [f for f in m["files"] if check_file(f) is not None]
    t0 = time.time()
    for kind in ("runtime", "hf", "url"):
        group = [f for f in todo if f["kind"] == kind]
        if group:
            fx[kind](group, log)
    bad = verify(name, deep=True, m=m)
    if bad:
        raise PackError(f"pack {name} {m['version']} did not verify; not activated: " + "; ".join(f"{k} {v}" for k, v in list(bad.items())[:4]))
    s = state()
    e = s.setdefault(name, {"versions": {}})
    if e.get("active") != m["version"]:
        e["previous"] = e.get("active")
        e["active"] = m["version"]
    e["versions"][m["version"]] = m
    e["installed"] = time.time()
    e.setdefault("used", {})
    _write_state(s)
    log(f"  {name} {m['version']} active ({size_gb(m)} GB, {time.time() - t0:.0f} s)")
    return next(r for r in status() if r["pack"] == name) if name in ORDER else {"pack": name, "active": m["version"]}


def rollback(name: str) -> str:
    s = state()
    e = s.get(name)
    if not e or not e.get("previous"):
        raise PackError(f"pack {name} has no previous version to roll back to")
    prev = e["versions"].get(e["previous"])
    if prev is None:
        raise PackError(f"pack {name}: previous version {e['previous']} is no longer on record")
    bad = verify(name, m=prev)
    if bad:
        raise PackError(f"pack {name} {e['previous']} is incomplete on disk ({next(iter(bad))}); reinstall it instead")
    e["active"], e["previous"] = e["previous"], e["active"]
    _write_state(s)
    return e["active"]


def mark_used(models: list[str]) -> None:
    """Record that the active versions of these models' packs ran a job (a superseded version may then be cleaned)."""
    s = state()
    changed = False
    for n in {p for p in (model_pack(x) for x in models) if p}:
        e = s.get(n)
        if e and e.get("active"):
            e.setdefault("used", {})[e["active"]] = time.time()
            changed = True
    if changed:
        _write_state(s)


def superseded() -> list[tuple[str, str, list[Path]]]:
    """Old pack versions that may be removed: not active, and either not the rollback target or the active one has
    already run a job. Only files no active version also uses are listed."""
    out = []
    s = state()
    keep = {file_path(f) for e in s.values() for f in (e["versions"].get(e.get("active") or "", {}) or {}).get("files", []) if f["kind"] != "runtime"}
    for n, e in s.items():
        used_active = bool(e.get("used", {}).get(e.get("active")))
        for v, m in e.get("versions", {}).items():
            if v == e.get("active") or (v == e.get("previous") and not used_active):
                continue
            files = [file_path(f) for f in m["files"] if f["kind"] != "runtime" and file_path(f) not in keep and file_path(f).exists()]
            out.append((n, v, files))
    return out
