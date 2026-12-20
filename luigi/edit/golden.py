"""Golden clips: the short segments every capability is tested on (see golden.json for what each one tests).

The clips are private media, so the repo holds only the manifest. fetch() cuts them from the shared OneDrive into a
local folder (never inside OneDrive) as H.264 1080x1920, keeping each source's frame rate, plus index.json with the
source's size and each clip's sha256 on this machine.

    LUIGI_FOOTAGE_ROOT   Luigi_Video_Studio/footage   (default: the OneDrive path for this OS)
    LUIGI_STUDIO_ROOT    Video_Studio                 (default: the OneDrive path for this OS)
    LUIGI_DOWNLOAD_ROOT  Download                     (default: the OneDrive path for this OS)
    LUIGI_GOLDEN         where the clips go           (default: ~/Claude code/luigi_golden)
"""
from __future__ import annotations

import json
import os
import platform
from functools import lru_cache
from importlib import resources
from pathlib import Path

from ..media import ffmpeg
from ..providers.base import file_sha256
from ..safety import media_arg


def onedrive() -> Path:
    if platform.system() == "Windows":
        return Path("D:/OneDrive - Transformative Ventures Pvt. Ltd")
    return Path.home() / "Library" / "CloudStorage" / "OneDrive-TransformativeVenturesPvt.Ltd"


def roots() -> dict[str, Path]:
    return {"footage": Path(os.environ.get("LUIGI_FOOTAGE_ROOT") or onedrive() / "Luigi_Video_Studio" / "footage"),
            "studio": Path(os.environ.get("LUIGI_STUDIO_ROOT") or onedrive() / "Video_Studio"),
            "download": Path(os.environ.get("LUIGI_DOWNLOAD_ROOT") or onedrive() / "Download")}


def internal_only(clip_id: str) -> bool:
    """True when the clip's rights are unconfirmed: gates and internal tests only, never a client-facing demo."""
    return next(c for c in manifest() if c["id"] == clip_id).get("rights") == "internal-test"


def folder() -> Path:
    return Path(os.environ.get("LUIGI_GOLDEN") or Path.home() / "Claude code" / "luigi_golden")


@lru_cache(maxsize=1)
def manifest() -> list[dict]:
    return json.loads(resources.files("luigi.edit").joinpath("golden.json").read_text(encoding="utf-8"))["clips"]


def ids() -> list[str]:
    return [c["id"] for c in manifest()]


def path(clip_id: str) -> Path | None:
    """The local clip, or None when it has not been fetched on this machine (tests skip)."""
    if clip_id not in ids():
        raise KeyError(f"unknown golden clip {clip_id!r}")
    p = folder() / f"{clip_id}.mp4"
    return p if p.is_file() else None


def fetch(force: bool = False, log=print) -> dict:
    dest = folder()
    if any(m in str(dest.resolve()) for m in ("CloudStorage", "OneDrive")):
        raise RuntimeError(f"golden folder {dest} is inside OneDrive; set LUIGI_GOLDEN to a local folder")
    dest.mkdir(parents=True, exist_ok=True)
    rt = roots()
    index = {}
    for c in manifest():
        src = rt[c["root"]] / c["source"]
        out = dest / f"{c['id']}.mp4"
        if not src.is_file():
            log(f"  missing source for {c['id']}: {src}")
            index[c["id"]] = {"ok": False, "source": str(src)}
            continue
        if force or not out.is_file():
            w, h = c.get("size", [1080, 1920])  # vertical 1080x1920 unless the clip names its own size (a 16:9 source)
            vf = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},format=yuv420p"
            with ffmpeg.atomic_output(out) as tmp:
                ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{c['start']:.3f}", "-t", f"{c['dur']:.3f}", "-i", media_arg(src),
                            "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart", media_arg(tmp)])
            log(f"  {c['id']}: cut {c['dur']} s from {Path(c['source']).name}")
        index[c["id"]] = {"ok": True, "rights": c.get("rights", ""), "source": str(src), "source_bytes": src.stat().st_size, "sha256": file_sha256(out),
                          "bytes": out.stat().st_size}
    (dest / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index
