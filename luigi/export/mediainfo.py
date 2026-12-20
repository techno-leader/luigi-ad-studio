"""What a media file holds, read from ffmpeg's own report (there is no ffprobe on every machine).

    info("IMG_7523.mov") -> {"duration": 31.2, "vcodec": "hevc", "width": 3840, "height": 2160, "rotation": -90,
                             "display": [2160, 3840], "fps": 29.97, "rate": "30000/1001", "has_video": True,
                             "has_audio": True, "acodec": "aac", "channels": 1, "sample_rate": 44100, "long_gop": True}
"""
from __future__ import annotations

import os
import re
from fractions import Fraction

from ..media import ffmpeg
from ..safety import media_arg

LAYOUTS = {"mono": 1, "stereo": 2, "2.1": 3, "3.0": 3, "quad": 4, "4.0": 4, "4.1": 5, "5.0": 5, "5.0(side)": 5, "5.1": 6, "5.1(side)": 6,
           "6.1": 7, "7.1": 8}
INTRA = {"prores", "dnxhd", "mjpeg", "png", "qtrle", "rawvideo", "v210", "ffv1", "cfhd"}
# rates ffmpeg prints rounded: the exact rational behind each
NTSC = {23.98: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001", 47.95: "48000/1001", 119.88: "120000/1001"}


def rate_of(fps: float | None) -> str | None:
    """A frame rate as a rational string, exact for the NTSC rates ffmpeg rounds."""
    if not fps:
        return None
    fps = round(float(fps), 2)
    if fps in NTSC:
        return NTSC[fps]
    f = Fraction(fps).limit_denominator(1001)
    return f"{f.numerator}/{f.denominator}"


def parse(err: str) -> dict:
    """Parse ffmpeg -i's report (the first video and first audio stream)."""
    out: dict = {"has_video": False, "has_audio": False}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if m:
        out["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = re.search(r"Stream #\d+:\d+[^\n]*?: Video: (\w+)([^\n]*)", err)
    if v:
        out["has_video"] = True
        out["vcodec"] = v.group(1)
        rest = v.group(2)
        sz = re.search(r", (\d{2,5})x(\d{2,5})", rest)
        if sz:
            out["width"], out["height"] = int(sz.group(1)), int(sz.group(2))
        f = re.search(r"([\d.]+) fps", rest) or re.search(r"([\d.]+) tbr", rest)
        if f:
            out["fps"] = float(f.group(1))
            out["rate"] = rate_of(out["fps"])
        col = re.search(r", (?:yuva?\w+)\((?:tv|pc)?,?\s*([\w-]+)/([\w-]+)/([\w-]+)", rest) or re.search(r", (?:yuva?\w+)\((?:tv|pc)?,?\s*([\w-]+)[,)]", rest)
        if col:
            g = col.groups()
            out["colour"] = {"matrix": g[0], "primaries": g[1] if len(g) > 1 else g[0], "transfer": g[2] if len(g) > 2 else g[0]}
        out["hdr"] = "HLG" if "arib-std-b67" in rest else "PQ" if "smpte2084" in rest else None
        out["dolby_vision"] = "DOVI configuration" in err
        pix = re.search(r", (yuva?\w+|rgba?\w*|gbrap?\w*|argb|bgra)[,( ]", rest)
        out["pix_fmt"] = pix.group(1) if pix else None
        out["alpha"] = bool(out["pix_fmt"] and ("a" in out["pix_fmt"].replace("yuv", "").replace("gbr", "") or out["pix_fmt"] in ("argb", "bgra")))
    rot = re.search(r"rotation of (-?[\d.]+) degrees", err) or re.search(r"rotate\s*:\s*(-?\d+)", err)
    out["rotation"] = int(round(float(rot.group(1)))) % 360 if rot else 0
    if out.get("width"):
        w, h = out["width"], out["height"]
        out["display"] = [h, w] if out["rotation"] in (90, 270) else [w, h]
    out["audio_streams"] = len(re.findall(r"Stream #\d+:\d+[^\n]*?: Audio:", err))
    a = re.search(r"Stream #\d+:\d+[^\n]*?: Audio: (\w+)[^,\n]*, (\d+) Hz, ([^,\n]+)", err)
    if a:
        out["has_audio"] = True
        out["acodec"] = a.group(1)
        out["sample_rate"] = int(a.group(2))
        lay = a.group(3).strip()
        n = re.match(r"(\d+) channels", lay)
        out["channels"] = int(n.group(1)) if n else LAYOUTS.get(lay, 2)
        out["layout"] = lay
    else:
        out["channels"] = 0
    out["long_gop"] = bool(out.get("vcodec")) and out["vcodec"] not in INTRA
    return out


def info(path: str | os.PathLike) -> dict:
    r = ffmpeg.run(["-hide_banner", "-i", media_arg(path)], check=False)
    return parse(r.stderr.decode("utf-8", "replace"))


def heavy(i: dict) -> bool:
    """Decision D6: a proxy only for an original above 1080p (either side over 1920 or both over 1080) or long-GOP HEVC."""
    w, h = (i.get("display") or [0, 0])
    big = max(w, h) > 1920 or min(w, h) > 1080
    return big or (i.get("vcodec") == "hevc")
