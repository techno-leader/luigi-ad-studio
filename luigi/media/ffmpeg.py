"""ffmpeg access: one resolver, argv lists only (never a shell), absolute paths for every file argument."""
from __future__ import annotations

import os
import re
import shutil
import subprocess  # nosec B404: argv lists only, binary resolved below, no shell
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from ..safety import media_arg


class FFmpegError(RuntimeError):
    pass


def replace_file(src: str | os.PathLike, dst: str | os.PathLike, tries: int = 20, wait_s: float = 0.25) -> None:
    """os.replace, retried briefly: on Windows a sync client or virus scanner can hold the target for a moment."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(wait_s)


@contextmanager
def atomic_output(dst: str | os.PathLike) -> Iterator[Path]:
    """Yield a temporary path next to dst (same extension, so ffmpeg picks the same muxer). On success it replaces dst
    in one step; on any failure it is removed. The content-addressed cache treats an existing file as finished, so a run
    killed mid-encode must never leave a truncated file under the final name (16 Oct 2026: five clips were)."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.partial-{os.getpid()}{dst.suffix}")
    try:
        yield tmp
        replace_file(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def exe() -> str:
    """LUIGI_FFMPEG, then the imageio-ffmpeg wheel's static binary, then ffmpeg on PATH."""
    env = os.environ.get("LUIGI_FFMPEG")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    p = None
    try:
        import imageio_ffmpeg  # type: ignore

        p = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        p = None  # wheel missing or no binary for this platform: fall back to PATH
    if p and os.path.isfile(p):
        return p
    p = shutil.which("ffmpeg")
    if p:
        return p
    raise FFmpegError("ffmpeg not found: pip install imageio-ffmpeg, or install ffmpeg, or set LUIGI_FFMPEG")


def run(args: list[str], timeout: float = 1800, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [exe(), "-hide_banner", "-nostdin"] + [str(a) for a in args]
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)  # noqa: S603  # nosec B603: fixed binary, argv list
    if check and r.returncode != 0:
        raise FFmpegError(f"ffmpeg failed ({' '.join(map(str, args[:6]))}): {r.stderr.decode('utf-8', 'replace')[-1200:]}")
    return r


def probe(path: str | os.PathLike) -> dict:
    r = run(["-i", media_arg(path)], check=False)
    err = r.stderr.decode("utf-8", "replace")
    out: dict = {}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if m:
        out["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = re.search(r"Video: [^\n]*?, (\d{2,5})x(\d{2,5})", err)
    if v:
        out["width"], out["height"] = int(v.group(1)), int(v.group(2))
    f = re.search(r"([\d.]+) fps", err)
    if f:
        out["fps"] = float(f.group(1))
    out["has_audio"] = "Audio:" in err
    return out


def duration(path: str | os.PathLike) -> float:
    return float(probe(path).get("duration") or 0.0)


def to_wav(src: str | os.PathLike, dst: str | os.PathLike, sr: int = 48000) -> Path:
    with atomic_output(dst) as tmp:
        run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vn", "-ar", str(sr), "-ac", "2", media_arg(tmp)])
    return Path(dst)


def normalise_clip(src: str | os.PathLike, dst: str | os.PathLike, w: int = 1080, h: int = 1920, fps: int = 30) -> Path:
    """Any generated clip -> exact canvas size (cover + centre crop), constant fps, H.264 crf 16, no audio."""
    vf = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},fps={fps},format=yuv420p"
    with atomic_output(dst) as tmp:
        run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "16",
             "-an", "-movflags", "+faststart", media_arg(tmp)])
    return Path(dst)


def last_frame(src: str | os.PathLike, dst_png: str | os.PathLike) -> Path:
    with atomic_output(dst_png) as tmp:
        run(["-y", "-loglevel", "error", "-sseof", "-0.08", "-i", media_arg(src), "-frames:v", "1", "-update", "1", media_arg(tmp)])
    return Path(dst_png)


def frame_at(src: str | os.PathLike, t: float, dst: str | os.PathLike, width: int | None = None) -> Path:
    args = ["-y", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", media_arg(src), "-frames:v", "1"]
    if width:
        args += ["-vf", f"scale={int(width)}:-2"]
    run(args + [media_arg(dst)])
    return Path(dst)
