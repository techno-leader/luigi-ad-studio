"""Proxies that keep their mapping to the original (B2.6, Decision D8: every video source).

    luigi resources proxies <project> [--apply]

The edit proxy is the `ingest` capability's proxy.mp4 (H.264, the source's own frames, tagged bt709). For each video
asset this measures the mapping and records it on the asset (`asset.proxy`, one change batch, undoable):

    {"path", "sha256", "made_by": "ingest:<cache key>", "mapping": {
        "source_sha256", "source_frames", "proxy_frames", "source_rate", "proxy_rate", "start_offset_frames",
        "audio_offset_ms", "colour": {"source": {...}, "proxy": "bt709 tv"}, "source_size", "proxy_size", "aspect_ok"},
     "verified": true, "problems": []}

Verified means: the same number of frames (or a duration within one frame), audio within 1 ms of the original (by
cross-correlating the first seconds of sound), and the same aspect. Analysis may use a verified proxy; renders always
use the original, or an asset explicitly marked as an approved derived source (`render_from: "proxy"`), never this.
"""
from __future__ import annotations

import re
import subprocess  # nosec B404: argv lists only, the bundled ffmpeg
from pathlib import Path

import numpy as np

from ..media import ffmpeg
from ..safety import media_arg

AUDIO_TOLERANCE_MS = 1.0
SR = 8000


def frame_count(path: Path) -> int:
    r = ffmpeg.run(["-i", media_arg(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], check=False)
    hits = re.findall(r"frame=\s*(\d+)", r.stderr.decode("utf-8", "replace"))
    return int(hits[-1]) if hits else 0


def audio(path: Path, seconds: float = 12.0) -> np.ndarray:
    r = subprocess.run([ffmpeg.exe(), "-v", "error", "-i", media_arg(path), "-t", f"{seconds}", "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],  # noqa: S603  # nosec B603
                       capture_output=True, timeout=300)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32)


def audio_offset_ms(a: np.ndarray, b: np.ndarray, max_ms: float = 200.0) -> float | None:
    """How far b lags a, in ms (cross-correlation of the envelopes); None when there is no usable sound."""
    n = min(len(a), len(b))
    if n < SR // 2 or float(np.std(a[:n])) < 1.0 or float(np.std(b[:n])) < 1.0:
        return None
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    lag = int(max_ms * SR / 1000)
    best, best_k = -np.inf, 0
    for k in range(-lag, lag + 1):
        x = a[max(0, -k): n - max(0, k)]
        y = b[max(0, k): n - max(0, -k)]
        c = float(np.dot(x, y))
        if c > best:
            best, best_k = c, k
    return round(best_k * 1000.0 / SR, 3)


def mapping(original: Path, proxy: Path, source_sha: str) -> dict:
    from ..edit.caps.probe import read

    s, p = read(original), read(proxy)
    sf, pf = frame_count(original), frame_count(proxy)
    rate = float(s.get("fps") or 0.0)
    off = None
    if s.get("has_audio") and p.get("has_audio"):
        off = audio_offset_ms(audio(original), audio(proxy))
    sa = (s.get("width", 0) / max(1, s.get("height", 1))) if s.get("width") else 0
    rot = abs(int(s.get("rotation", 0) or 0)) % 180 == 90
    if rot:
        sa = 1 / sa if sa else 0
    pa = p.get("width", 0) / max(1, p.get("height", 1))
    aspect_ok = bool(sa) and abs(sa - pa) / sa < 0.01
    problems = []
    frames_ok = sf == pf or (rate and abs(sf - pf) <= 1)
    if not frames_ok:
        problems.append(f"frame count differs: original {sf}, proxy {pf}")
    if off is not None and abs(off) > AUDIO_TOLERANCE_MS:
        problems.append(f"audio is {off:+.2f} ms off the original")
    if not aspect_ok:
        problems.append(f"aspect differs: original {sa:.4f}, proxy {pa:.4f}")
    return {"mapping": {"source_sha256": source_sha, "source_frames": sf, "proxy_frames": pf, "source_rate": s.get("fps"), "proxy_rate": p.get("fps"),
                        "start_offset_frames": 0, "audio_offset_ms": off, "audio": "measured" if off is not None else "no usable sound to compare",
                        "colour": {"source": {k: s.get(k, "") for k in ("primaries", "transfer", "range", "pix_fmt")}, "proxy": "bt709 tv (tagged)"},
                        "source_size": [s.get("width"), s.get("height")], "proxy_size": [p.get("width"), p.get("height")], "aspect_ok": aspect_ok},
            "verified": not problems, "problems": problems}


def make(store, project: str, apply: bool = False, log=print) -> list[dict]:
    """Ingest each video asset (cached), measure its proxy mapping, and record it on the project (with --apply)."""
    from ..edit.contract import run
    from ..project.service import Service

    svc = Service(store)
    p = store.project(project)
    rev = store.revision(p["id"], None)
    doc = rev["doc"]
    out, ops = [], []
    for aid, a in sorted(doc["assets"].items()):
        if a.get("kind") != "video":
            continue
        src = Path(a.get("original") or "")
        if not src.is_file():
            out.append({"asset": aid, "skipped": "original offline"})
            continue
        res = run("ingest", {"src": src})
        proxy = Path(res.files["proxy"])
        m = mapping(src, proxy, a.get("sha256", ""))
        from ..providers.base import file_sha256

        rec = {"path": str(proxy), "sha256": file_sha256(proxy), "made_by": f"ingest:{res.key}", **m, "use": "analysis"}
        out.append({"asset": aid, "name": src.name, **rec})
        log(f"  {aid} {src.name}: {'verified' if m['verified'] else 'NOT verified: ' + '; '.join(m['problems'])}")
        ops.append({"op": "asset.proxy", "id": aid, "proxy": rec})
    if apply and ops:
        svc.apply(project, rev["rev"], ops, actor={"kind": "system", "name": "luigi resources"}, reason="B2.6: edit proxies with their verified mapping to the originals")
    return out


def render_source(asset: dict) -> str:
    """The file a render must read for this asset: the original, unless the asset says a derived source is approved."""
    if asset.get("render_from") == "proxy" and (asset.get("proxy") or {}).get("verified"):
        return asset["proxy"]["path"]
    return asset.get("original") or asset.get("stored") or ""
