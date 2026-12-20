"""Frame-layer taste checks: deterministic checks on rendered stills, video and audio.

    from luigi.judge.frame_lint import lint_image, lint_video
    lint_image("board.png")      # ED4 letterbox or banded layout
    lint_video("master.mp4")     # ED2 frozen picture, ED3 dead air
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..media import ffmpeg, verify
from ..safety import media_arg, open_image
from .spec_lint import Finding

BAND_MIN_FRAC = 0.08
BAND_ROW_STD = 6.0
PAGE_WHITE = 235.0
DARK_BAND = 70.0
FREEZE_S = 1.2
FROZEN_END_S = 0.8
SILENCE_DB = -40
SILENCE_S = 0.6
TAIL_S = 0.4


def flat_band(rows: np.ndarray) -> int:
    """How many leading rows are flat colour of one tone (row std and tone drift under the threshold)."""
    std = rows.std(axis=1).max(axis=1)
    tone = rows.mean(axis=(1, 2))
    n = 0
    for s, t in zip(std, tone, strict=True):
        if s > BAND_ROW_STD or abs(t - tone[0]) > 10:
            break
        n += 1
    return n


def lint_image(path: str | Path) -> list[Finding]:
    with open_image(Path(path)) as im:
        a = np.asarray(im.convert("RGB").resize((270, 480)), dtype=np.float32)
    h = a.shape[0]
    top, bot = flat_band(a), flat_band(a[::-1])
    body = a[top:h - bot] if top + bot < h else a
    if body.std() < BAND_ROW_STD * 2:
        return []
    bands = [(side, n, float(rows.mean())) for side, n, rows in (("top", top, a[:top]), ("bottom", bot, a[h - bot:]))
             if n / h >= BAND_MIN_FRAC and rows.mean() < PAGE_WHITE]
    if not (len(bands) == 2 and abs(bands[0][2] - bands[1][2]) < 20):
        bands = [b for b in bands if b[2] < DARK_BAND]
    return [Finding("ED4", f"{Path(path).name} {side}", f"flat band over {100 * n / h:.0f}% of the height", layer="frame")
            for side, n, _ in bands]


def silences(path: str | Path, db: int = SILENCE_DB, min_s: float = SILENCE_S) -> list[tuple[float, float]]:
    r = ffmpeg.run(["-i", media_arg(path), "-af", f"silencedetect=n={db}dB:d={min_s}", "-vn", "-f", "null", "-"],
                   check=False)
    err = r.stderr.decode("utf-8", "replace")
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    dur = ffmpeg.duration(path)
    return [(max(0.0, s), ends[i] if i < len(ends) else dur) for i, s in enumerate(starts)]


def lint_video(path: str | Path) -> list[Finding]:
    name = Path(path).name
    out: list[Finding] = []
    dur = ffmpeg.duration(path)
    for t in verify.freezes(path, FREEZE_S):
        out.append(Finding("ED2", f"{name} @{t:.1f}s", f"picture frozen for over {FREEZE_S} s", layer="frame"))
    tail = [t for t in verify.freezes(path, FROZEN_END_S) if t > dur - FROZEN_END_S - 0.3]
    if tail and not any(f.rule == "ED2" and abs(float(f.where.split("@")[1][:-1]) - tail[0]) < 0.05 for f in out):
        out.append(Finding("ED2", f"{name} @{tail[0]:.1f}s", "film ends on a held frozen frame", layer="frame"))
    if ffmpeg.probe(path).get("has_audio"):
        gaps = silences(path)
        first_sound = 0.0 if not gaps or gaps[0][0] > 0.05 else gaps[0][1]
        for s, e in gaps:
            if e >= dur - 0.05 and e - s >= TAIL_S and s > first_sound:
                out.append(Finding("ED3", f"{name} @{s:.1f}s", f"silent tail of {e - s:.1f} s", layer="frame"))
            elif s > first_sound and e - s >= SILENCE_S:
                out.append(Finding("ED3", f"{name} @{s:.1f}s", f"dead air for {e - s:.1f} s", layer="frame"))
    return out
