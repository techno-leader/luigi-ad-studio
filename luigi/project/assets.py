"""Describe a media file as a project asset: checksum, rate, frames, size, audio layout, rights."""
from __future__ import annotations

import os
from pathlib import Path

from ..edit import licences as L
from ..media import ffmpeg
from ..providers.base import file_sha256
from .timebase import Rate

IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
AUDIO = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff"}


class AssetError(ValueError):
    pass


def describe_file(path: str | os.PathLike, licence: str = "asset:client-footage", owner: str = "", declared_by: str = "", note: str = "") -> dict:
    """An asset record for a file. Rights name a licence registry id; an unknown id is refused here, not at render."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise AssetError(f"not a file: {p}")
    if L.lookup(licence) is None:
        raise AssetError(f"rights licence {licence!r} is not in the licence registry (luigi/edit/licences.json)")
    ext = p.suffix.lower()
    kind = "image" if ext in IMAGE else "audio" if ext in AUDIO else "video"
    rec = {"kind": kind, "name": p.name, "sha256": file_sha256(p), "bytes": p.stat().st_size, "original": str(p), "stored": None,
           "rights": {"licence": licence, "owner": owner, "declared_by": declared_by, "note": note}, "proxy": None}
    if kind == "image":
        from PIL import Image

        with Image.open(p) as im:
            rec["size"] = [im.width, im.height]
        return rec
    info = ffmpeg.probe(p)
    dur = float(info.get("duration") or 0.0)
    if kind == "video":
        if not info.get("fps") or not info.get("width"):
            raise AssetError(f"{p.name}: no video stream found")
        rate = Rate.parse(info["fps"])
        rec.update(rate=str(rate), frames=max(1, rate.frames(dur)), size=[info["width"], info["height"]],
                   vfr=False, audio={"channels": 2 if info.get("has_audio") else 0, "rate": 48000} if info.get("has_audio") else None)
    else:
        rec.update(seconds=round(dur, 4), audio={"channels": 2, "rate": 48000})
    return rec
