"""QC views for mattes: what a compositor looks at before a matte goes into a film. Plain numpy and Pillow (no ML).

    overlay(frame, alpha)        the frame with the background tinted magenta: a missed or extra region shows at once
    grey_comp(fg, alpha)         the straight foreground over mid grey: halos, fringes and spill show at once
    matte_view(alpha)            the matte itself
    qc_video(...)                the three views side by side for every frame (H.264)
    qc_sheet(...)                chosen frames x the views plus an edge zoom, and the chatter curve under them
    compare_sheet(...)           two mattes of the same frames (old against new) on the same views
"""
from __future__ import annotations

import subprocess  # nosec B404: argv lists only, fixed binaries
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..media import ffmpeg
from ..safety import media_arg

MAGENTA = np.array([255, 0, 200], np.float32)
GREY = 128.0


def _a(alpha) -> np.ndarray:
    a = np.asarray(alpha, np.float32)
    return a / 255.0 if a.max() > 1.0 else a


def overlay(frame, alpha, strength: float = 0.6) -> np.ndarray:
    f = np.asarray(frame, np.float32)
    a = _a(alpha)[..., None]
    tint = (1 - strength) * f + strength * MAGENTA
    return (a * f + (1 - a) * tint).clip(0, 255).astype(np.uint8)


def grey_comp(fg, alpha) -> np.ndarray:
    f = np.asarray(fg, np.float32)
    a = _a(alpha)[..., None]
    return (a * f + (1 - a) * GREY).clip(0, 255).astype(np.uint8)


def matte_view(alpha) -> np.ndarray:
    a = (_a(alpha) * 255).round().astype(np.uint8)
    return np.repeat(a[..., None], 3, 2)


def _thumb(arr: np.ndarray, tw: int) -> Image.Image:
    im = Image.fromarray(arr)
    return im.resize((tw, round(tw * im.height / im.width)), Image.LANCZOS)


def edge_box(alpha, size: int) -> tuple[int, int, int, int]:
    """A square around the part of the edge with the most soft alpha (hair, blur), for a zoomed look."""
    a = _a(alpha)
    h, w = a.shape
    soft = ((a > 0.05) & (a < 0.95)).astype(np.float32)
    s = min(size, h, w)
    if soft.sum() == 0:
        return (w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s
    # coarse grid search for the window with the most soft pixels
    step = max(8, s // 4)
    ii = soft.cumsum(0).cumsum(1)
    ii = np.pad(ii, ((1, 0), (1, 0)))
    best, bx, by = -1.0, 0, 0
    for y in range(0, h - s + 1, step):
        for x in range(0, w - s + 1, step):
            v = ii[y + s, x + s] - ii[y, x + s] - ii[y + s, x] + ii[y, x]
            if v > best:
                best, bx, by = v, x, y
    return bx, by, bx + s, by + s


def pick_frames(n: int, chatter: list[float] | None, k: int = 4) -> list[int]:
    """Two evenly spaced frames plus the frames that chatter most (no repeats), in order."""
    base = [0, n - 1] if n > 1 else [0]
    out = list(dict.fromkeys(base))
    if chatter:
        for i in np.argsort(chatter)[::-1]:
            if len(out) >= k:
                break
            if all(abs(int(i) - j) > 2 for j in out):
                out.append(int(i))
    for i in np.linspace(0, n - 1, k + 2).round().astype(int)[1:-1]:
        if len(out) >= k:
            break
        if int(i) not in out:
            out.append(int(i))
    return sorted(out)[:k]


def _label(im: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def _curve(values: list[float], w: int, h: int, label: str, marks: list[int] | None = None, ymax: float | None = None,
           colour=(255, 200, 0)) -> Image.Image:
    im = Image.new("RGB", (w, h), (24, 24, 24))
    d = ImageDraw.Draw(im)
    if values:
        top = ymax or max(max(values), 1e-6)
        pts = [(round(i * (w - 1) / max(len(values) - 1, 1)), round(h - 4 - (h - 24) * min(v / top, 1.0))) for i, v in enumerate(values)]
        if len(pts) > 1:
            d.line(pts, fill=colour, width=2)
        for m in marks or []:
            x = round(m * (w - 1) / max(len(values) - 1, 1))
            d.line([(x, 18), (x, h)], fill=(90, 90, 90))
    d.text((4, 2), label, fill=(230, 230, 230))
    return im


def qc_sheet(frames: list[Path], mattes: list[Path], fgs: list[Path] | None, chatter: list[float], out: Path,
             tw: int = 240, title: str = "") -> Path:
    """Rows: chosen frames. Columns: overlay, matte, comp over grey, a 2x zoom on the softest edge."""
    idx = pick_frames(len(frames), chatter)
    rows = []
    for i in idx:
        fr = np.asarray(Image.open(frames[i]).convert("RGB"))
        al = np.asarray(Image.open(mattes[i]).convert("L"))
        fg = np.asarray(Image.open(fgs[i]).convert("RGB")) if fgs else fr
        gc = grey_comp(fg, al)
        x0, y0, x1, y1 = edge_box(al, max(64, fr.shape[1] // 4))
        zoom = gc[y0:y1, x0:x1]
        tiles = [_label(_thumb(overlay(fr, al), tw), f"frame {i + 1} overlay"), _label(_thumb(matte_view(al), tw), "matte"),
                 _label(_thumb(gc, tw), "over grey"), _label(_thumb(zoom, tw), f"edge zoom {x1 - x0}px")]
        rows.append(tiles)
    th = max(t.height for r in rows for t in r)
    W = 4 * tw + 3 * 6
    curve = _curve(chatter, W, 90, f"chatter per frame (mean {np.mean(chatter):.4f}, max {max(chatter):.4f})" if chatter else "chatter: none",
                   marks=idx)
    head = 22 if title else 0
    sheet = Image.new("RGB", (W, head + len(rows) * (th + 6) + curve.height), (20, 20, 20))
    if title:
        ImageDraw.Draw(sheet).text((4, 4), title, fill=(255, 255, 255))
    for r, tiles in enumerate(rows):
        for c, t in enumerate(tiles):
            sheet.paste(t, (c * (tw + 6), head + r * (th + 6)))
    sheet.paste(curve, (0, head + len(rows) * (th + 6)))
    sheet.save(out, quality=90)
    return Path(out)


def compare_sheet(frames: list[Path], old: list[Path], new: list[Path], new_fg: list[Path] | None, idx: list[int], out: Path,
                  old_name: str = "old", new_name: str = "new", tw: int = 220, curves: dict | None = None) -> Path:
    """Per chosen frame: old overlay, new overlay, old over grey, new over grey, old and new edge zoom."""
    rows = []
    for i in idx:
        fr = np.asarray(Image.open(frames[i]).convert("RGB"))
        ao = np.asarray(Image.open(old[i]).convert("L"))
        an = np.asarray(Image.open(new[i]).convert("L"))
        fg = np.asarray(Image.open(new_fg[i]).convert("RGB")) if new_fg else fr
        x0, y0, x1, y1 = edge_box(an, max(64, fr.shape[1] // 4))
        go, gn = grey_comp(fr, ao), grey_comp(fg, an)
        rows.append([_label(_thumb(overlay(fr, ao), tw), f"{i + 1} {old_name}"), _label(_thumb(overlay(fr, an), tw), f"{i + 1} {new_name}"),
                     _label(_thumb(go, tw), f"{old_name} over grey"), _label(_thumb(gn, tw), f"{new_name} over grey"),
                     _label(_thumb(go[y0:y1, x0:x1], tw), f"{old_name} edge"), _label(_thumb(gn[y0:y1, x0:x1], tw), f"{new_name} edge")])
    th = max(t.height for r in rows for t in r)
    W = 6 * tw + 5 * 6
    extra = []
    for name, (vals, colour) in (curves or {}).items():
        extra.append(_curve(vals, W, 70, name, ymax=max(max(v) for v, _ in curves.values()), colour=colour))
    sheet = Image.new("RGB", (W, len(rows) * (th + 6) + sum(e.height for e in extra)), (20, 20, 20))
    for r, tiles in enumerate(rows):
        for c, t in enumerate(tiles):
            sheet.paste(t, (c * (tw + 6), r * (th + 6)))
    y = len(rows) * (th + 6)
    for e in extra:
        sheet.paste(e, (0, y))
        y += e.height
    sheet.save(out, quality=90)
    return Path(out)


def qc_video(frames: list[Path], mattes: list[Path], fgs: list[Path] | None, out: Path, fps: int, scale: float = 0.5) -> Path:
    """overlay | matte | over grey for every frame, H.264."""
    w0, h0 = Image.open(frames[0]).size
    w, h = max(2, round(w0 * scale) // 2 * 2), max(2, round(h0 * scale) // 2 * 2)
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", media_arg(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603  # nosec B603: fixed binary, argv list
    try:
        for i, (f, m) in enumerate(zip(frames, mattes, strict=True)):
            fr = np.asarray(Image.open(f).convert("RGB"))
            al = np.asarray(Image.open(m).convert("L"))
            fg = np.asarray(Image.open(fgs[i]).convert("RGB")) if fgs else fr
            row = np.hstack([np.asarray(Image.fromarray(v).resize((w, h), Image.BILINEAR)) for v in (overlay(fr, al), matte_view(al), grey_comp(fg, al))])
            p.stdin.write(row.tobytes())
    finally:
        p.stdin.close()
    err = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0:
        raise RuntimeError(f"qc video encode failed: {err[-400:]}")
    return Path(out)
