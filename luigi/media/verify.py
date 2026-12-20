"""Checks on the delivered file, never on the plan: frozen frames, black frames, loudness on the muxed master and
every crop, type inside the safe band, a frame strip at phone size for a human look."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..safety import media_arg, open_image
from . import ffmpeg
from .typekit import MIN_PX, SAFE_BOT, SAFE_TOP, W


def freezes(path, min_s: float = 1.2) -> list[float]:
    r = ffmpeg.run(["-i", media_arg(path), "-vf", f"freezedetect=n=0.002:d={min_s}", "-map", "0:v", "-f", "null", "-"], check=False)
    return [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", r.stderr.decode("utf-8", "replace"))]


def freeze_spans(path, min_s: float = 1.2) -> list[tuple[float, float]]:
    """(start, end) seconds of every frozen stretch over min_s; a freeze still running at the end ends at the duration."""
    r = ffmpeg.run(["-i", media_arg(path), "-vf", f"freezedetect=n=0.002:d={min_s}", "-map", "0:v", "-f", "null", "-"], check=False)
    err = r.stderr.decode("utf-8", "replace")
    starts = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", err)]
    if len(ends) < len(starts):
        ends.append(ffmpeg.duration(path))
    return list(zip(starts, ends, strict=False))


def inside_holds(a: float, b: float, holds: list[tuple[float, float]], tol: float = 0.07) -> bool:
    """True when the frozen stretch a..b lies inside one declared hold (a still or a packshot meant to sit)."""
    return any(a >= h0 - tol and b <= h1 + tol for h0, h1 in holds)


def blacks(path, min_s: float = 0.3) -> list[float]:
    r = ffmpeg.run(["-i", media_arg(path), "-vf", f"blackdetect=d={min_s}:pix_th=0.06", "-an", "-f", "null", "-"], check=False)
    return [float(x) for x in re.findall(r"black_start:([\d.]+)", r.stderr.decode("utf-8", "replace"))]


def strip(path, out, n: int = 12, width: int = 180, times: list[float] | None = None) -> Path:
    dur = ffmpeg.duration(path)
    ts = times or [round(dur * (i + 0.5) / n, 2) for i in range(n)]
    tiles = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(ts):
            p = Path(td) / f"f{i}.jpg"
            ffmpeg.frame_at(path, t, p, width)
            with open_image(p) as im:
                tile = im.convert("RGB")
            ImageDraw.Draw(tile).text((4, 4), f"{t:.1f}s", fill=(255, 0, 255))
            tiles.append(tile)
    cols = min(6, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    th = tiles[0].height
    sheet = Image.new("RGB", (cols * (width + 4), rows * (th + 4)), (255, 255, 255))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * (width + 4), (i // cols) * (th + 4)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=82)
    return Path(out)


def type_bounds(timeline, times: list[float], alpha_min: int = 90) -> list[dict]:
    """Bounding box of the drawn type at each sample time (from the type layer alone)."""
    out = []
    for t in times:
        lay = timeline.gfx_frame(t)
        a = np.asarray(lay.split()[3])
        ys, xs = np.where(a >= alpha_min)
        if len(ys) == 0:
            continue
        out.append({"t": round(t, 2), "x0": int(xs.min()), "x1": int(xs.max()), "y0": int(ys.min()), "y1": int(ys.max())})
    return out


def safe_zone(timeline, step: float = 0.5, top: int = SAFE_TOP, bot: int = SAFE_BOT, margin: int = 24, exempt: list[tuple[float, float]] | None = None) -> dict:
    """Type must sit inside y top..bot and inside the frame width with a margin. exempt: time ranges (full-screen
    title cards are allowed to use the whole frame)."""
    times = [i * step for i in range(int(timeline.dur / step))]
    ex = exempt or []
    times = [t for t in times if not any(a <= t < b for a, b in ex)]
    boxes = type_bounds(timeline, times)
    bad = [b for b in boxes if b["y0"] < top - margin or b["y1"] > bot + margin or b["x0"] < 16 or b["x1"] > W - 16]
    return {"samples": len(times), "with_type": len(boxes), "outside": bad[:20], "ok": not bad}


def check_min_size(sizes: list[int]) -> list[int]:
    return [s for s in sizes if s < MIN_PX]
