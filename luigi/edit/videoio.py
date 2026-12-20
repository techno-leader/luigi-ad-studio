"""Frames in and out for the P3 capabilities (track, depth, composite): plain numpy, Pillow and the ffmpeg binary.

    frames = extract(src, start, end, fps, w, h, work / "frames")    # JPEG per frame, cover crop to w x h (as matte)
    src = Layer(path, w, h, fps)                                      # a video (alpha kept, streamed) or a still image
    rgba = src.frame(i)                                               # uint8 (h, w, 4); a still repeats, a video holds its last frame
    with Writer(out, w, h, fps, "h264") as wr: wr.write(rgb_or_rgba)  # h264 | prores4444 (straight alpha) | prores422 | gray

Every P3 capability extracts its frames the same way as matte (start, end, fps, width, height, cover crop), so the
outputs of matte, track, depth and composite line up frame for frame when they are called with the same values.
"""
from __future__ import annotations

import subprocess  # nosec B404: argv lists only, fixed binary
from pathlib import Path

import numpy as np
from PIL import Image

from ..media import ffmpeg
from ..safety import media_arg
from .contract import CapabilityError

STILL = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def cover(w: int, h: int) -> str:
    return f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"


def extract(src: Path, start: float, end: float | None, fps: int, w: int, h: int, out: Path, cap: str = "edit") -> list[Path]:
    """The shot as JPEG frames at fps, cover-cropped to w x h, from start to end (seconds; None = the end)."""
    out.mkdir(parents=True, exist_ok=True)
    args = ["-y", "-loglevel", "error", "-ss", f"{float(start):.3f}"]
    if end is not None:
        args += ["-t", f"{float(end) - float(start):.3f}"]
    ffmpeg.run(args + ["-i", media_arg(src), "-vf", f"fps={fps},{cover(w, h)}", "-q:v", "2", media_arg(out / "f%05d.jpg")])
    frames = sorted(out.glob("f*.jpg"))
    if not frames:
        raise CapabilityError(f"{cap}: no frames extracted (check start and end against the clip's duration)")
    return frames


def decode(path: Path, w: int, h: int, fps: float = 0, pix: str = "rgba", limit: int = 0) -> np.ndarray:
    """All frames of a video as (n, h, w, c), cover-cropped to w x h; fps 0 keeps the clip's own rate."""
    c = {"rgba": 4, "rgb24": 3, "gray": 1}[pix]
    vf = (f"fps={fps:g}," if fps else "") + cover(w, h)
    cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-i", media_arg(path), "-vf", vf]
    if limit:
        cmd += ["-frames:v", str(int(limit))]
    cmd += ["-f", "rawvideo", "-pix_fmt", pix, "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=3600)  # noqa: S603  # nosec B603: fixed binary, argv list
    if r.returncode != 0:
        raise CapabilityError(f"decode failed for {Path(path).name}: " + r.stderr.decode("utf-8", "replace")[-400:])
    a = np.frombuffer(r.stdout, np.uint8)
    n = len(a) // (w * h * c)
    if n == 0:
        raise CapabilityError(f"decode: no frames in {Path(path).name}")
    out = a[: n * w * h * c].reshape(n, h, w, c)
    return out[..., 0] if c == 1 else out


class Layer:
    """A layer source at the composite's size and rate, read in order: a still image (repeats) or a video, streamed
    from ffmpeg one frame at a time (memory stays one frame per layer) and holding its last frame at the end.
    `start` seeks into a video first (seconds)."""

    def __init__(self, path: Path, w: int, h: int, fps: float, start: float = 0.0):
        self.path, self.w, self.h = Path(path), w, h
        self.still = self.path.suffix.lower() in STILL
        self.i, self.cur, self.p = -1, None, None
        if self.still:
            im = Image.open(self.path).convert("RGBA")
            s = max(w / im.width, h / im.height)
            im = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.LANCZOS)
            x0, y0 = (im.width - w) // 2, (im.height - h) // 2
            self.cur = np.asarray(im.crop((x0, y0, x0 + w, y0 + h)))
        else:
            seek = ["-ss", f"{float(start):.4f}"] if start else []
            cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", *seek, "-i", media_arg(self.path), "-vf", f"fps={fps:g},{cover(w, h)}",
                   "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
            self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # noqa: S603  # nosec B603: fixed binary, argv list
            if not self._next():
                self.close()
                raise CapabilityError(f"decode: no frames in {self.path.name}")
        self.has_alpha = bool((self.cur[..., 3] < 255).any())

    def _next(self) -> bool:
        size = self.w * self.h * 4
        buf = self.p.stdout.read(size) if self.p else b""
        if len(buf) < size:
            return False
        self.cur = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)
        self.i += 1
        return True

    def frame(self, i: int) -> np.ndarray:
        """Frame i (frames are read in increasing order; asking again for the same or an earlier one repeats the last read)."""
        if not self.still:
            while self.i < i and self.p is not None:
                if not self._next():
                    self.close()
                    break
        return self.cur

    def close(self) -> None:
        if self.p is not None:
            self.p.stdout.close()
            self.p.kill()
            self.p.wait()
            self.p = None


def to_alpha(rgba: np.ndarray, has_alpha: bool) -> np.ndarray:
    """A matte as float32 0..1: the alpha channel when the source has one (matte's cut-out), else luma (a mask video)."""
    if has_alpha:
        return rgba[..., 3].astype(np.float32) / 255.0
    return rgba[..., :3].astype(np.float32).mean(axis=2) / 255.0


class Writer:
    """Pipe frames into ffmpeg. kind: h264 (yuv420p, crf 14), prores4444 (straight alpha, 10 bit) or gray (h264 mask)."""

    def __init__(self, out: Path, w: int, h: int, fps: float, kind: str = "h264", crf: int = 14):
        self.out, self.kind = Path(out), kind
        pix = {"h264": "rgb24", "prores4444": "rgba", "prores422": "rgb24", "gray": "gray"}[kind]
        enc = {"h264": ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
               "gray": ["-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p"],
               "prores4444": ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"],
               "prores422": ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"]}[kind]
        self.cmd = [ffmpeg.exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", f"{fps:g}",
                    "-i", "-", *enc, media_arg(self.out)]
        self.c = {"rgb24": 3, "rgba": 4, "gray": 1}[pix]
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603  # nosec B603: fixed binary, argv list

    def write(self, a: np.ndarray) -> None:
        a = np.asarray(a)
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        if self.c == 1 and a.ndim == 3:
            a = a[..., :3].mean(axis=2).astype(np.uint8)
        elif self.c == 3 and a.shape[-1] == 4:
            a = a[..., :3]
        elif self.c == 4 and a.shape[-1] == 3:
            a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
        self.p.stdin.write(np.ascontiguousarray(a).tobytes())

    def close(self) -> Path:
        self.p.stdin.close()
        err = self.p.stderr.read().decode("utf-8", "replace")
        if self.p.wait() != 0:
            raise CapabilityError(f"encode failed for {self.out.name}: {err[-600:]}")
        return self.out

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.close()
        else:
            try:
                self.p.stdin.close()
            finally:
                self.p.kill()
                self.p.wait()


def strip(rows: list[list[np.ndarray]], out: Path, tw: int = 240, labels: list[str] | None = None, gap: int = 6) -> Path:
    """A contact sheet: rows of images (each row the same frame through several views), thumbnails tw wide."""
    from PIL import ImageDraw

    thumbs = [[Image.fromarray(np.asarray(a)[..., :3] if np.asarray(a).ndim == 3 else np.asarray(a)).convert("RGB") for a in r] for r in rows]
    th = round(tw * thumbs[0][0].height / thumbs[0][0].width)
    cols = max(len(r) for r in thumbs)
    top = 26 if labels else 0
    sheet = Image.new("RGB", (cols * tw + (cols - 1) * gap, top + len(thumbs) * th + (len(thumbs) - 1) * gap), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for c, lab in enumerate(labels or []):
        d.text((c * (tw + gap) + 6, 6), lab, fill=(230, 230, 230))
    for r, row in enumerate(thumbs):
        for c, im in enumerate(row):
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (c * (tw + gap), top + r * (th + gap)))
    sheet.save(out, quality=88)
    return out


def pick(n: int, k: int = 4) -> list[int]:
    k = max(1, min(k, n))
    return [round(i * (n - 1) / max(k - 1, 1)) for i in range(k)]
