"""ingest: a clip made ready for analysis and editing. One input transform per device, chosen from probe's metrics,
so footage from different phones lands in the same space: Rec.709 SDR, tv (limited) range, H.264 proxy.

    transform  when (auto)                                         chain
    none       bt709 or untagged, tv range                         scale only
    range      full (pc) range, e.g. iPhone yuvj420p               pc -> tv levels
    hlg        transfer arib-std-b67 (iPhone HDR, Android HLG)     zscale to linear, BT.2020 -> 709, Hable tone map
    pq         transfer smpte2084 (HDR10, Dolby Vision base)       as hlg
    apple_log  BT.2020 primaries with no HDR or 709 transfer       Apple Log curve -> linear -> 709 -> tone map (3D LUT)
               (iPhone 15 Pro and later, ProRes Log)               written from Apple's published curve, no vendor LUT

Outputs: proxy.mp4 (H.264, tagged bt709/tv), frames/ (JPEG analysis frames at `frames_fps`, long side `frames_long`),
audio16k.wav (speech) and audio22k.wav (music) when the clip has sound, ingest.json (probe, transform, frame times).
Metrics: the transform and why, the proxy's luma levels (YMIN/YAVG/YMAX over the clip) and a legal-range check.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from .probe import read as probe_read

TRANSFORMS = ("auto", "none", "range", "hlg", "pq", "apple_log")
SDR_TRANSFERS = {"bt709", "bt470bg", "smpte170m", "bt2020-10", "bt2020-12", "iec61966-2-1", "gamma22", "gamma28", "smpte240m", "linear"}
TAGS = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]

# Apple Log (Apple Log Profile white paper, 2023): scene-linear reflectance R <-> normalised code value P.
AL_R0, AL_RT, AL_C, AL_BETA, AL_GAMMA, AL_DELTA = -0.05641088, 0.01, 47.28711236, 0.00964052, 0.08550479, 0.69336945
BT2020_TO_709 = np.array([[1.660491, -0.587641, -0.072850], [-0.124550, 1.132900, -0.008349], [-0.018151, -0.100579, 1.118730]])


def choose_transform(info: dict, want: str = "auto") -> tuple[str, str]:
    """(transform, reason) for a clip's probe metrics."""
    if want != "auto":
        return want, "asked for"
    trc, prim, rng = info.get("transfer", ""), info.get("primaries", ""), info.get("range", "tv")
    if trc == "arib-std-b67":
        return "hlg", "transfer arib-std-b67 (HLG HDR)"
    if trc == "smpte2084":
        return "pq", "transfer smpte2084 (PQ HDR)"
    if prim == "bt2020" and trc not in SDR_TRANSFERS:
        return "apple_log", f"BT.2020 primaries with transfer {trc or 'unset'}: treated as Apple Log (pass transform to override)"
    if rng == "pc":
        return "range", f"full range ({info.get('pix_fmt', '')}) to tv range"
    if not trc:
        return "none", "untagged: assumed Rec.709 tv range"
    return "none", f"already Rec.709-like ({trc}, tv range)"


def apple_log_to_linear(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    pt = AL_C * (AL_RT - AL_R0) ** 2
    lin = np.where(p >= pt, np.exp2((p - AL_DELTA) / AL_GAMMA) - AL_BETA, np.sqrt(np.clip(p, 0, None) / AL_C) + AL_R0)
    return np.where(p <= 0, AL_R0, lin)


def linear_to_apple_log(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64)
    hi = AL_GAMMA * np.log2(np.clip(r, AL_RT, None) + AL_BETA) + AL_DELTA
    lo = AL_C * (np.clip(r, AL_R0, AL_RT) - AL_R0) ** 2
    return np.where(r >= AL_RT, hi, np.where(r >= AL_R0, lo, 0.0))


def _hable(x):
    a, b, c, d, e, f = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f


def tone_map(lin: np.ndarray, grey_out: float = 0.20, white: float = 11.2) -> np.ndarray:
    """Scene linear (18% grey = 0.18) to display linear 0..1: Hable curve, exposure set so grey lands on grey_out."""
    lo, hi = 0.01, 50.0
    for _ in range(60):  # bisection for the exposure that puts 0.18 at grey_out
        k = (lo + hi) / 2
        if _hable(0.18 * k) / _hable(white) < grey_out:
            lo = k
        else:
            hi = k
    return np.clip(_hable(np.clip(lin, 0, None) * k) / _hable(white), 0, 1)


def bt709_oetf(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    return np.where(lin < 0.018, 4.5 * lin, 1.099 * np.power(lin, 0.45) - 0.099)


def apple_log_lut(path: Path, size: int = 33) -> Path:
    """A .cube 3D LUT: Apple Log / BT.2020 RGB code values in, Rec.709 SDR RGB out."""
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")  # red changes fastest in a .cube file
    rgb = np.stack([r, gg, b], -1).reshape(-1, 3)
    lin = apple_log_to_linear(rgb) @ BT2020_TO_709.T
    out = bt709_oetf(tone_map(lin))
    lines = ["TITLE \"Apple Log to Rec.709 (luigi)\"", f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def proxy_size(info: dict, long_side: int) -> tuple[int, int]:
    w, h = int(info.get("width", 0)), int(info.get("height", 0))
    if abs(int(info.get("rotation", 0))) % 180 == 90:
        w, h = h, w
    if not w or not h:
        raise CapabilityError("ingest: no video stream")
    s = min(1.0, long_side / max(w, h))
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


@lru_cache(maxsize=8)
def has_filter(name: str) -> bool:
    """True when this ffmpeg build has the filter (zscale is missing from some static builds)."""
    r = ffmpeg.run(["-filters"], check=False)
    return any(line.split()[1:2] == [name] for line in r.stdout.decode("utf-8", "replace").splitlines() if line.strip())


def filter_path(p: Path) -> str:
    """A file path as a filtergraph option value. Two escaping levels (ffmpeg-filters "Notes on filtergraph escaping"):
    the option parser needs \\ ' : backslash-escaped, the graph parser gets the result single-quoted. Without it a
    Windows path (C:\\...) breaks the filter: backslashes are escapes and the drive colon starts a new option."""
    s = str(media_arg(p)).replace("\\", "/")
    s = s.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    return "'" + s.replace("'", "'\\''") + "'"


def chain(transform: str, info: dict, w: int, h: int, lut: Path | None = None) -> str:
    """The ffmpeg filter chain for one transform; always ends in yuv420p, Rec.709, tv range."""
    rng = info.get("range", "tv")
    size = f"scale={w}:{h}:flags=lanczos"
    if transform == "none":
        return f"{size}:in_range={rng}:out_range=tv,format=yuv420p"
    if transform == "range":
        return f"{size}:in_range=pc:out_range=tv,format=yuv420p"
    if transform in ("hlg", "pq"):
        if not has_filter("zscale"):
            raise CapabilityError(f"ingest: {transform} needs ffmpeg with zscale (libzimg); set LUIGI_FFMPEG to a full build")
        tin = "arib-std-b67" if transform == "hlg" else "smpte2084"
        rin = "full" if rng == "pc" else "limited"
        return (f"{size},zscale=tin={tin}:min=bt2020nc:pin=bt2020:rin={rin}:t=linear:npl=203,format=gbrpf32le,"
                "zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709,format=gbrp16le,"
                # the RGB -> YUV and range step is swscale's, as for apple_log: zscale's own m=/r= output was read with
                # the wrong range by the Linux and Windows ffmpeg builds (proxy luma outside 16..235, Mac build fine)
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    if transform == "apple_log":
        if lut is None:
            raise CapabilityError("ingest: apple_log needs its LUT")
        return (f"{size}:in_color_matrix=bt2020:in_range={rng},format=rgb48le,lut3d=file={filter_path(lut)}:interp=tetrahedral,"
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    raise CapabilityError(f"ingest: unknown transform {transform}")


def levels(proxy: Path) -> dict:
    """Luma levels of the proxy per frame (signalstats on a box-downscaled copy, so a single pixel of codec overshoot does
    not count): mean of YMIN, YAVG, YMAX and their extremes, 8-bit codes."""
    r = ffmpeg.run(["-i", media_arg(proxy), "-vf", "scale=iw/8:-2:flags=area,signalstats,metadata=mode=print", "-an", "-f", "null", "-"], check=False)
    txt = r.stderr.decode("utf-8", "replace")
    vals = {k: [float(v) for v in re.findall(rf"lavfi\.signalstats\.{k}=([\d.]+)", txt)] for k in ("YMIN", "YAVG", "YMAX", "YLOW", "YHIGH")}
    if not vals["YAVG"]:
        return {}
    out = {f"{k.lower()}_mean": round(float(np.mean(v)), 1) for k, v in vals.items() if v}
    out["ymin_min"] = round(min(vals["YMIN"]), 1)
    out["ymax_max"] = round(max(vals["YMAX"]), 1)
    return out


@register
class Ingest(Capability):
    name = "ingest"
    version = "1"
    summary = "Proxy, analysis frame cache and audio, with a per-device input transform to Rec.709 SDR tv range"
    defaults = {"transform": "auto", "proxy_long": 1920, "proxy_crf": 18, "frames_fps": 10, "frames_long": 640, "audio": True}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["transform"] not in TRANSFORMS:
            raise CapabilityError(f"ingest: transform must be one of {', '.join(TRANSFORMS)}")
        if not 64 <= int(p["proxy_long"]) <= 7680 or not 64 <= int(p["frames_long"]) <= 3840:
            raise CapabilityError("ingest: proxy_long must be 64 to 7680 and frames_long 64 to 3840")
        if not 0 < float(p["frames_fps"]) <= 60:
            raise CapabilityError("ingest: frames_fps must be above 0 and at most 60")
        if not 0 <= int(p["proxy_crf"]) <= 51:
            raise CapabilityError("ingest: proxy_crf must be 0 to 51")

    def models(self, backend, params):
        return ["ffmpeg"]

    def execute(self, inputs, params, backend, work):
        src = inputs["src"]
        info = probe_read(src)
        if "width" not in info:
            raise CapabilityError("ingest: no video stream found")
        transform, why = choose_transform(info, params["transform"])
        w, h = proxy_size(info, int(params["proxy_long"]))
        lut = apple_log_lut(work / "apple_log_to_709.cube") if transform == "apple_log" else None
        proxy = work / "proxy.mp4"
        args = ["-y", "-loglevel", "error", "-i", media_arg(src), "-map", "0:v:0", "-map", "0:a:0?", "-vf", chain(transform, info, w, h, lut),
                "-c:v", "libx264", "-preset", "medium", "-crf", str(int(params["proxy_crf"])), *TAGS, "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", media_arg(proxy)]
        ffmpeg.run(args)

        fdir = work / "frames"
        fdir.mkdir()
        fl = int(params["frames_long"])
        fw, fh = (round(w * fl / max(w, h) / 2) * 2, round(h * fl / max(w, h) / 2) * 2) if max(w, h) > fl else (w, h)
        fps = float(params["frames_fps"])
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(proxy), "-vf", f"fps={fps:g},scale={fw}:{fh}:flags=area", "-q:v", "2",
                    media_arg(fdir / "f%05d.jpg")])
        frames = sorted(p.name for p in fdir.glob("f*.jpg"))
        if not frames:
            raise CapabilityError("ingest: no frames extracted")
        files = {"proxy": proxy, "frames": fdir}
        has_audio = bool(info.get("has_audio")) and bool(params["audio"])
        if has_audio:
            for rate in (16000, 22050):
                out = work / f"audio{rate // 1000}k.wav"
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", media_arg(out)])
                files[out.stem] = out
        if lut is not None:
            files["lut"] = lut
        lv = levels(proxy)
        meta = {"probe": info, "transform": transform, "reason": why, "proxy_size": [w, h], "frames_size": [fw, fh], "frames_fps": fps,
                "frames": frames, "times": [round(i / fps, 4) for i in range(len(frames))], "duration": info.get("duration", 0.0),
                "fps": info.get("fps", 0.0), "has_audio": has_audio, "levels": lv}
        (work / "ingest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        files["ingest"] = work / "ingest.json"
        notes = []
        legal = bool(lv) and lv["ymin_min"] >= 8 and lv["ymax_max"] <= 247
        if not lv:
            notes.append("could not read the proxy's levels")
        elif not legal:
            notes.append(f"proxy luma {lv['ymin_min']}..{lv['ymax_max']} is outside tv range 16..235 (check the transform)")
        if transform == "apple_log" and params["transform"] == "auto":
            notes.append("Apple Log was inferred from BT.2020 primaries; confirm on a frame")
        metrics = {"transform": transform, "reason": why, "source_range": info.get("range", ""), "source_transfer": info.get("transfer", ""),
                   "source_primaries": info.get("primaries", ""), "hdr": bool(info.get("hdr")), "proxy_size": [w, h], "frames": len(frames),
                   "frames_fps": fps, "duration": info.get("duration", 0.0), "fps": info.get("fps", 0.0), "has_audio": has_audio,
                   "levels": lv, "tv_legal": legal}
        return Output(files=files, metrics=metrics, qc={"ok": legal and not [n for n in notes if "outside" in n], "notes": notes})
