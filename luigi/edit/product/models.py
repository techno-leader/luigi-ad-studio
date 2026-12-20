"""The model registry: product SKUs to 3D models (GLB), fetched from the shared OneDrive to the local cache,
converted once from .blend when that is all there is, and checked before any product move uses them.

    python -m luigi.edit.product.models list
    python -m luigi.edit.product.models check [sku ...]      # scale, label direction, stretch, mirroring
    python -m luigi.edit.product.models convert <sku>   # .blend -> GLB with headless Blender (conversion only)
    python -m luigi.edit.product.models register sku         # re-measure aspect and front_yaw into its brand pack's models.json

Roots (environment overrides): download = OneDrive/Download (LUIGI_DOWNLOAD_ROOT), models =
OneDrive/Luigi_Video_Studio/models (LUIGI_MODELS_ROOT). Local cache: LUIGI_MODELS (default ~/Claude code/luigi_models).
Blender: LUIGI_BLENDER (default ~/Applications/Blender.app/Contents/MacOS/Blender, then `blender` on PATH).

A check (see glb.py for the measurements):
- scale: the model's aspect (height over the wider of width and depth) within 2% of the registered aspect (a swapped
  or re-scaled model fails), no mirrored node (a negative scale flips the label), plausible units;
- label: the label texture is found by its hint; its front yaw is measured from front_u and must agree with the
  registered front_yaw within 4 degrees; the artwork is not stretched more than 6% round a round pack; it is not
  mirrored or upside down.
The product capability refuses a model whose check fails unless the call says `allow_unchecked` (R&D only).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404: argv lists only, a fixed Blender binary
import sys
from pathlib import Path

from ..contract import CapabilityError
from ..golden import onedrive
from ..golden import roots as golden_roots
from . import glb

EXPORT_SCRIPT = Path(__file__).with_name("blender_export.py")
ASPECT_TOL = 0.02
YAW_TOL = 4.0


def registry(root=None) -> dict:
    """The model registry: every brand pack's models.json (brands/<id>/models.json), read through the packs of the
    workspace `root` (luigi/brandpack.py: its brand_packs/, LUIGI_BRANDS, the repository's brands/ unless setup said no).
    A pack read first wins for a SKU two packs list. Each entry keeps the file it came from (`_file`) for `register`."""
    from ... import brandpack

    out: dict = {}
    for base in reversed(brandpack.dirs(root)):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            f = d / "models.json"
            if d.is_dir() and f.is_file():
                for k, v in (json.loads(f.read_text(encoding="utf-8")).get("models") or {}).items():
                    out[k] = {**v, "_file": str(f)}
    return {"models": out}


def entries(root=None) -> dict[str, dict]:
    return registry(root)["models"]


def entry(sku: str, root=None) -> dict:
    e = entries(root).get(sku)
    if e is None:
        raise CapabilityError(f"product: SKU {sku!r} is not in the model registry of the brand packs ({', '.join(entries(root)) or 'none'})")
    return e


def roots() -> dict[str, Path]:
    r = dict(golden_roots())
    r["models"] = Path(os.environ.get("LUIGI_MODELS_ROOT") or onedrive() / "Luigi_Video_Studio" / "models")
    return r


def cache_dir() -> Path:
    return Path(os.environ.get("LUIGI_MODELS") or Path.home() / "Claude code" / "luigi_models")


def od_path(sku: str, root=None) -> str:
    """The SKU's GLB as a path under the OneDrive root (forward slashes), for a job another machine runs: each machine
    resolves it under its own OneDrive folder."""
    src = _src(entry(sku, root)["glb"])
    od = onedrive()
    try:
        return src.relative_to(od).as_posix()
    except ValueError:
        return src.as_posix()


def _src(ref: dict) -> Path:
    base = roots().get(ref["root"])
    if base is None:
        raise CapabilityError(f"product: unknown model root {ref['root']!r}")
    return base / ref["path"]


def local_path(sku: str, fetch: bool = True, root=None) -> Path:
    """The GLB on this machine's disk: the cached copy, fetched from OneDrive when missing (or converted from the
    .blend when the GLB was never exported)."""
    e = entry(sku, root)
    dst = cache_dir() / f"{sku}.glb"
    if dst.is_file():
        return dst
    if not fetch:
        raise CapabilityError(f"product: {sku} is not in the local model cache {cache_dir()}")
    src = _src(e["glb"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copyfile(src, dst)  # reading an online-only OneDrive file downloads it
        return dst
    s = e.get("source") or {}
    if str(s.get("path", "")).endswith(".blend"):
        convert_blend(_src(s), dst, s.get("blend_root"))
        return dst
    raise CapabilityError(f"product: {sku}'s model {src} is missing")


def blender() -> Path:
    env = os.environ.get("LUIGI_BLENDER")
    for c in ([Path(env)] if env else []) + [Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
                                              Path("/Applications/Blender.app/Contents/MacOS/Blender")]:
        if c.is_file():
            return c
    w = shutil.which("blender")
    if w:
        return Path(w)
    raise CapabilityError("product: Blender not found (set LUIGI_BLENDER); it is needed once to export a .blend to GLB")


def convert_blend(blend: Path, out: Path, root: str | None = None, timeout: int = 900) -> Path:
    """One-time headless Blender export of a .blend's product to GLB (conversion only, no rendering)."""
    if not Path(blend).is_file():
        raise CapabilityError(f"product: {blend} not found")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / f".{out.stem}_src.blend"
    shutil.copyfile(blend, work)  # Blender may write next to the file; never touch the shared source
    try:
        cmd = [str(blender()), "-b", str(work), "--python", str(EXPORT_SCRIPT), "--", str(out)] + ([root] if root else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)  # noqa: S603  # nosec B603
    finally:
        work.unlink(missing_ok=True)
    if r.returncode != 0 or not out.is_file() or "LUIGI_EXPORTED" not in r.stdout:
        tail = (r.stderr or r.stdout).strip().splitlines()[-5:]
        raise CapabilityError("product: Blender export failed: " + " | ".join(tail))
    return out


def measure(path: Path, e: dict) -> dict:
    m = glb.load(path)
    lo, hi = glb.bounds(m)
    size = hi - lo
    aspect = float(size[1] / max(size[0], size[2]))
    lab = None
    if e.get("label") and e["label"].get("hint"):
        fu = e["label"].get("front_u")
        lab = glb.label_report(m, e["label"]["hint"], 0.5 if fu is None else float(fu))
        lab["front_u_set"] = fu is not None
    return {"size": [round(float(v), 5) for v in size], "aspect": round(aspect, 3), "label": lab, **glb.uniform_scale(m)}


def check(sku: str, path: Path | None = None, root=None) -> dict:
    """The registry check of one SKU (see the module notes). Returns {sku, ok, notes, measured, ...}."""
    e = entry(sku, root)
    path = Path(path) if path else local_path(sku, root=root)
    me = measure(path, e)
    notes, warn = [], []
    if e.get("aspect"):
        d = me["aspect"] / float(e["aspect"]) - 1
        if abs(d) > ASPECT_TOL:
            notes.append(f"aspect {me['aspect']} is {100 * d:+.1f}% off the registered {e['aspect']}: wrong or re-scaled model")
    if me["mirrored_nodes"]:
        notes.append(f"mirrored nodes {me['mirrored_nodes'][:4]}: a negative scale flips the label")
    tall = max(me["size"])
    if not 1e-3 < tall < 1e3:
        warn.append(f"units look odd (largest side {tall:g}); the product is normalised to its height, so this only matters for side-by-side scale")
    lab = me["label"]
    front_yaw = e.get("front_yaw")
    if lab is not None:
        if not lab.get("found"):
            notes.append(f"label {e['label']['hint']!r} not found (texture images: {', '.join(lab.get('images', []))})")
        else:
            if e.get("shape") in ("tube", "jar"):
                lab["notes"] = [n for n in lab.get("notes", []) if "stretched" not in n]
                warn.append(f"{e['shape']}: the wrap stretch check does not apply")
            notes.extend(lab.get("notes", []))
            if not lab.get("front_u_set"):
                warn.append("front_u not set: read the front panel's place off the label artwork before a spin ends on the front")
            elif front_yaw is not None and abs(((lab["front_yaw"] - float(front_yaw) + 180) % 360) - 180) > YAW_TOL:
                notes.append(f"front yaw measured {lab['front_yaw']} vs registered {front_yaw}: the label turned in the model")
    return {"sku": sku, "name": e.get("name"), "path": str(path), "ok": not notes, "notes": notes, "warnings": warn,
            "front_yaw": front_yaw if front_yaw is not None else (lab or {}).get("front_yaw"), "measured": me}


def register(sku: str, root=None) -> dict:
    """Measure a SKU and write its aspect and front_yaw into its brand pack's models.json (after a human has set
    label.front_u)."""
    e = entry(sku, root)
    me = measure(local_path(sku, root=root), e)
    f = Path(e["_file"])
    doc = json.loads(f.read_text(encoding="utf-8"))
    doc["models"][sku]["aspect"] = me["aspect"]
    lab = me["label"]
    if lab and lab.get("found") and lab.get("front_u_set"):
        doc["models"][sku]["front_yaw"] = lab["front_yaw"]
    f.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc["models"][sku]


def layer(sku: str, root=None, **kw) -> dict:
    """A model layer for the motion spec from the registry (front yaw, material overrides); kw adds box, tracks..."""
    e = entry(sku, root)
    L = {"kind": "model", "sku": sku, "front_yaw": float(e.get("front_yaw") or 0.0)}
    if e.get("materials"):
        L["materials"] = e["materials"]
    L.update(kw)
    return L


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "list"
    args = sys.argv[2:]
    if what == "list":
        for k, v in entries().items():
            print(f"{k:18} {v.get('shape', ''):10} {v['name']}")
    elif what == "check":
        for k in args or list(entries()):
            print(json.dumps(check(k), indent=1, default=str))
    elif what == "convert":
        e = entry(args[0])
        out = Path(args[1]) if len(args) > 1 else cache_dir() / f"{args[0]}.glb"
        print(convert_blend(_src(e["source"]), out, e["source"].get("blend_root")))
    elif what == "register":
        print(json.dumps(register(args[0]), indent=1))
