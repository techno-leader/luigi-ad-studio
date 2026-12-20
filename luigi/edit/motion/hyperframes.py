"""HyperFrames (HeyGen, Apache-2.0) as Luigi's motion renderer: a resolved motion spec in, ProRes 4444 with alpha out.

The runtime lives outside the repository and outside OneDrive, installed under the home folder with no sudo:

    LUIGI_MOTION_RUNTIME (default ~/Claude code/luigi_motion_runtime)
      node_modules/hyperframes 0.9.94 (Apache-2.0), gsap 3 (GSAP Standard no-charge licence)
      chrome/ and cache/  headless Chrome and HyperFrames' caches (downloaded by HyperFrames on first render)

    python -m luigi.edit.motion.hyperframes setup     # npm install the pinned versions there
    python -m luigi.edit.motion.hyperframes doctor    # what is installed

Every render builds its own project folder (index.html, gsap.min.js, luigi_motion.js, fonts, images), runs
`hyperframes render --format mov` with telemetry off (HYPERFRAMES_NO_TELEMETRY, DO_NOT_TRACK), the engine's own
ffmpeg and the ffprobe shim, and checks the result: frame count, size, rate, and that alpha is present and straight.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess  # nosec B404: argv lists only, fixed binaries
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from ...media import ffmpeg
from ..contract import CapabilityError

VERSION = "0.9.94"
GSAP = "3.15.1"
THREE = "0.180.0"  # P8.4: three.js (MIT) for GLB products, bundled once into luigi_three_bundle.js
RUNTIME_JS = Path(__file__).with_name("runtime") / "luigi_motion.js"
THREE_JS = Path(__file__).with_name("runtime") / "luigi_three.js"
THREE_ENTRY = """import * as T from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
window.THREE = Object.assign({}, T, { GLTFLoader, RoomEnvironment });
"""
FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
FONT_FILES = {"Newsreader": "Newsreader[opsz,wght].ttf", "Newsreader Italic": "Newsreader-Italic[opsz,wght].ttf",
              "Inter": "Inter[opsz,wght].ttf", "Montserrat": "Montserrat[wght].ttf", "Open Sans": "OpenSans[wdth,wght].ttf",
              "Playfair Display": "PlayfairDisplay[wght].ttf", "Bebas Neue": "BebasNeue-Regular.ttf", "Assistant": "Assistant[wght].ttf",
              "Fredoka": "Fredoka[wdth,wght].ttf", "Caveat": "Caveat[wght].ttf"}



def skia_font(family: str, weight: int, px: float):
    """A skia Font for one of FONT_FILES at a weight on its wght axis (the typeface made through FontMgr, which is
    what applies variable axes) and a size in px."""
    import skia as sk

    tf = sk.FontMgr().makeFromFile(str(FONTS_DIR / FONT_FILES[family]))
    if tf is None:
        raise CapabilityError(f"font {family!r} could not be loaded")
    try:
        axes = [a.axis for a in tf.getVariationDesignPosition()]
    except RuntimeError:  # a static face: no axes
        axes = []
    tag = int.from_bytes(b"wght", "big")
    if tag in axes:
        C = sk.FontArguments.VariationPosition.Coordinate
        coords = sk.FontArguments.VariationPosition.Coordinates([C(tag, float(weight))])  # kept referenced: skia holds a pointer
        pos = sk.FontArguments.VariationPosition(coords)
        fa = sk.FontArguments()
        fa.setVariationDesignPosition(pos)
        tf = tf.makeClone(fa)
    return sk.Font(tf, float(px))

def runtime_dir() -> Path:
    return Path(os.environ.get("LUIGI_MOTION_RUNTIME") or Path.home() / "Claude code" / "luigi_motion_runtime").expanduser()


def cli() -> Path:
    return runtime_dir() / "node_modules" / ".bin" / "hyperframes"


def three_bundle() -> Path:
    return runtime_dir() / "luigi_three_bundle.js"


def three_available() -> bool:
    return three_bundle().is_file()


def bundle_three() -> Path:
    """Bundle three.js, its GLTFLoader and RoomEnvironment into one script that sets window.THREE (esbuild, which
    HyperFrames already installs)."""
    d = runtime_dir()
    entry = d / "luigi_three_entry.js"
    entry.write_text(THREE_ENTRY, encoding="utf-8")
    esb = d / "node_modules" / ".bin" / "esbuild"
    if not esb.is_file():
        raise CapabilityError("motion: esbuild is missing from the runtime (it comes with HyperFrames)")
    subprocess.run([str(esb), str(entry), "--bundle", "--minify", "--format=iife", f"--outfile={three_bundle()}"], cwd=d, check=True,  # noqa: S603  # nosec B603
                   capture_output=True, timeout=300)
    return three_bundle()


def available() -> bool:
    return cli().is_file() and (runtime_dir() / "node_modules" / "gsap" / "dist" / "gsap.min.js").is_file() and shutil.which("node") is not None


def installed_version() -> str | None:
    p = runtime_dir() / "node_modules" / "hyperframes" / "package.json"
    return json.loads(p.read_text())["version"] if p.is_file() else None


def setup() -> Path:
    """npm install the pinned HyperFrames and GSAP into the runtime folder (home folder, no sudo, nothing global)."""
    d = runtime_dir()
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "package.json").is_file():
        (d / "package.json").write_text('{"name": "luigi-motion-runtime", "private": true}\n')
    npm = shutil.which("npm")
    if not npm:
        raise CapabilityError("motion: npm not found (Node 22 or later is needed for HyperFrames)")
    subprocess.run([npm, "install", "--no-fund", "--no-audit", f"hyperframes@{VERSION}", f"gsap@{GSAP}", f"three@{THREE}"], cwd=d, check=True,  # noqa: S603  # nosec B603
                   timeout=900)
    bundle_three()
    return d


def env(work: Path) -> dict:
    """The render's environment: telemetry off, caches in the runtime folder, the engine's ffmpeg, the ffprobe shim."""
    d = runtime_dir()
    b = work / "_bin"
    b.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    probe = b / "ffprobe"
    probe.write_text(f"#!/bin/sh\nPYTHONPATH={json.dumps(str(root))} exec {json.dumps(sys.executable)} -m luigi.edit.motion.ffprobe_shim \"$@\"\n")
    probe.chmod(0o755)
    ff = b / "ffmpeg"
    if ff.exists() or ff.is_symlink():
        ff.unlink()
    ff.symlink_to(ffmpeg.exe())
    e = dict(os.environ)
    e.update({"HYPERFRAMES_NO_TELEMETRY": "1", "DO_NOT_TRACK": "1", "HYPERFRAMES_CACHE_DIR": str(d / "cache"),
              "PUPPETEER_CACHE_DIR": str(d / "chrome"), "HYPERFRAMES_FFMPEG_PATH": str(ff), "HYPERFRAMES_FFPROBE_PATH": str(probe),
              "PATH": f"{b}{os.pathsep}{e.get('PATH', '')}"})
    return e


def fps_arg(fps: float) -> str:
    f = Fraction(fps).limit_denominator(1001)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def fonts_used(resolved: dict) -> list[str]:
    out = []
    for L in resolved["layers"]:
        f = (L.get("style") or {}).get("font")
        if f and f not in out:
            if f not in FONT_FILES:
                raise CapabilityError(f"motion: font {f!r} is not one of {', '.join(FONT_FILES)}")
            out.append(f)
    return out


def project(resolved: dict, d: Path, images: dict[str, Path] | None = None, models: dict[str, Path] | None = None) -> Path:
    """Write the HyperFrames project for a resolved spec: index.html and everything it loads, inside d. Image and
    sprite layers name an image slot (i1..), model layers a GLB slot (m1..)."""
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(runtime_dir() / "node_modules" / "gsap" / "dist" / "gsap.min.js", d / "gsap.min.js")
    shutil.copy(RUNTIME_JS, d / "luigi_motion.js")
    faces = []
    for f in fonts_used(resolved):
        shutil.copy(FONTS_DIR / FONT_FILES[f], d / FONT_FILES[f])
        faces.append(f"@font-face{{font-family:'{f}';src:url('{FONT_FILES[f]}');font-weight:100 900;}}")
    spec = json.loads(json.dumps(resolved))
    three = False
    for L in spec["layers"]:
        if L.get("kind") in ("image", "sprite"):
            slot = L.get("src")
            if not images or slot not in images:
                raise CapabilityError(f"motion: {L.get('kind')} layer {L['id']} names {slot!r}, which is not an input")
            name = f"img_{slot}{Path(images[slot]).suffix.lower()}"
            shutil.copy(images[slot], d / name)
            L["src"] = name
        if L.get("kind") == "model" and isinstance(L.get("set"), dict) and L["set"].get("wall"):
            slot = L["set"]["wall"]  # the set's wall picture is an image slot too
            if not images or slot not in images:
                raise CapabilityError(f"motion: the set on {L['id']} names wall {slot!r}, which is not an input")
            name = f"img_{slot}{Path(images[slot]).suffix.lower()}"
            shutil.copy(images[slot], d / name)
            L["set"] = {**L["set"], "wall": name}
        if L.get("kind") == "model":
            slot = L.get("src")
            if not models or slot not in models:
                raise CapabilityError(f"motion: model layer {L['id']} names {slot!r}, which is not a model input")
            name = f"model_{slot}.glb"
            shutil.copy(models[slot], d / name)
            L["src"] = name
        three = three or L.get("kind") in ("model", "sprite")
    if three:
        if not three_available():
            raise CapabilityError(f"motion: three.js is not bundled in {runtime_dir()} (run python -m luigi.edit.motion.hyperframes setup)")
        shutil.copy(three_bundle(), d / "luigi_three_bundle.js")
        shutil.copy(THREE_JS, d / "luigi_three.js")
    W, H, T = int(spec["width"]), int(spec["height"]), float(spec["duration"])
    mb = spec.get("motion_blur") or {}
    blur = (f' data-motion-blur="on" data-motion-blur-shutter="{int(mb.get("shutter", 180))}" data-motion-blur-samples="{int(mb.get("samples", 16))}"'
            ' data-motion-blur-events="on"') if mb and mb.get("shutter", 180) > 0 else ""
    bg = spec.get("background") or "transparent"
    three_tags = '\n<script src="luigi_three_bundle.js"></script>\n<script src="luigi_three.js"></script>' if three else ""
    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<style>{''.join(faces)}
html,body{{margin:0;padding:0;background:transparent}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;background:{bg}}}
#luigi-stage{{position:absolute;left:0;top:0;width:{W}px;height:{H}px}}
.luigi-layer{{position:absolute;box-sizing:border-box;will-change:transform,opacity}}
</style>
<script src="gsap.min.js"></script>
</head><body>
<div id="root" data-composition-id="root" data-width="{W}" data-height="{H}" data-start="0" data-duration="{T:.6f}"{blur}>
<div id="luigi-stage" class="clip" data-start="0" data-duration="{T:.6f}"></div>
</div>
<script>window.LUIGI_SPEC = {json.dumps(spec, separators=(",", ":"))};</script>
<script src="luigi_motion.js"></script>{three_tags}
</body></html>
"""
    (d / "index.html").write_text(html, encoding="utf-8")
    return d / "index.html"


def render(resolved: dict, out: Path, work: Path, images: dict[str, Path] | None = None, workers: int = 4, timeout: int = 3600,
           models: dict[str, Path] | None = None) -> dict:
    """Render a resolved spec to `out` (ProRes 4444 with alpha). Returns facts about the render."""
    if not available():
        raise CapabilityError(f"motion: HyperFrames is not installed in {runtime_dir()} (run python -m luigi.edit.motion.hyperframes setup)")
    proj = work / "hf_project"
    project(resolved, proj, images, models)
    cmd = [str(cli()), "render", str(proj), "--format", "mov", "--prores-profile", "4444", "--fps", fps_arg(resolved["fps"]),
           "--workers", str(int(workers)), "-o", str(out), "--quiet", "--no-wait"]
    r = subprocess.run(cmd, cwd=runtime_dir(), env=env(work), capture_output=True, text=True, timeout=timeout)  # noqa: S603  # nosec B603
    (work / "hyperframes.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0 or not Path(out).is_file():
        tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
        raise CapabilityError("motion: HyperFrames render failed: " + " | ".join(tail))
    return {"hyperframes": installed_version(), "command": "hyperframes render --format mov --prores-profile 4444"}


def straighten(src: Path, out: Path, w: int, h: int, fps: float) -> dict:
    """Re-encode HyperFrames' MOV through Luigi's own writer (straight alpha, yuva444p10le), un-premultiplying if the
    source was premultiplied. Returns {frames, alpha, premultiplied}."""
    from ..videoio import Writer, decode

    a = decode(src, w, h, fps, "rgba")
    rgb = a[..., :3].astype(np.float32)
    al = a[..., 3:4].astype(np.float32)
    semi = (al[..., 0] > 8) & (al[..., 0] < 247)
    premult = bool(semi.any() and float((rgb[semi] <= al[semi] + 1).mean()) > 0.995 and float(rgb[semi].max()) < 250)
    if premult:
        rgb = np.where(al > 0, np.clip(rgb * 255.0 / np.maximum(al, 1), 0, 255), 0)
    with Writer(out, w, h, fps, "prores4444") as wr:
        for i in range(len(a)):
            wr.write(np.concatenate([rgb[i], al[i]], axis=2).astype(np.uint8))
    return {"frames": int(len(a)), "alpha": bool((a[..., 3] < 255).any()), "premultiplied": premult}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "doctor"
    if what == "setup":
        print(setup())
    elif what == "three":
        print(bundle_three())
    else:
        print(json.dumps({"runtime": str(runtime_dir()), "available": available(), "hyperframes": installed_version(),
                          "three": three_available(), "node": shutil.which("node")}, indent=1))
