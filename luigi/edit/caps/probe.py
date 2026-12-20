"""probe: what a clip is. Size, frame rate, duration, codec, pixel format, colour range, primaries and transfer
(so P1 can pick an input transform per device), rotation and audio. Pure ffmpeg, no cost, always local."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, Output
from ..registry import register

HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


def read(path: Path) -> dict:
    r = ffmpeg.run(["-i", media_arg(path)], check=False)
    err = r.stderr.decode("utf-8", "replace")
    out: dict = {"duration": 0.0, "has_audio": "Audio:" in err}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if m:
        out["duration"] = round(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 3)
    line = next((ln for ln in err.splitlines() if "Video:" in ln), "")
    if line:
        v = re.search(r"Video: (\w+)", line)
        out["codec"] = v.group(1) if v else ""
        s = re.search(r", (\d{2,5})x(\d{2,5})", line)
        if s:
            out["width"], out["height"] = int(s.group(1)), int(s.group(2))
        f = re.search(r"([\d.]+) fps", line)
        if f:
            out["fps"] = float(f.group(1))
        # pixel format and the colour block, e.g. "yuv420p(tv, bt2020nc/bt2020/arib-std-b67)" or "yuvj420p(pc, bt709)"
        p = re.search(r", (yuv\w+|rgb\w+|gbr\w+|gray\w*|nv12|p010\w*)(?:\(([^)]*)\))?", line)
        if p:
            out["pix_fmt"] = p.group(1)
            parts = [x.strip() for x in (p.group(2) or "").split(",")]
            rng = next((x for x in parts if x in ("tv", "pc")), "pc" if p.group(1).startswith("yuvj") else "tv")
            out["range"] = rng
            colour = next((x for x in parts if "/" in x or x.startswith("bt") or x.startswith("smpte")), "")
            bits = colour.split("/")
            out["matrix"] = bits[0] if bits and bits[0] else ""
            out["primaries"] = bits[1] if len(bits) > 1 else out["matrix"]
            out["transfer"] = bits[2] if len(bits) > 2 else out["matrix"]
    rot = re.search(r"rotate\s*:\s*(-?\d+)|rotation of (-?[\d.]+) degrees", err)
    out["rotation"] = int(float(rot.group(1) or rot.group(2))) if rot else 0
    out["hdr"] = out.get("transfer", "") in HDR_TRANSFERS
    out["vertical"] = bool(out.get("height", 0) > out.get("width", 0)) if "width" in out else False
    return out


@register
class Probe(Capability):
    name = "probe"
    version = "1"
    summary = "Clip facts: size, fps, duration, codec, pixel format, colour range, primaries, transfer, HDR, audio"
    defaults: dict = {}
    backends = (B.LOCAL,)

    def models(self, backend, params):
        return ["ffmpeg"]

    def execute(self, inputs, params, backend, work):
        info = read(inputs["src"])
        out = work / "probe.json"
        out.write_text(json.dumps(info, indent=1), encoding="utf-8")
        notes = []
        if "width" not in info:
            notes.append("no video stream found")
        if info.get("hdr"):
            notes.append(f"HDR transfer {info['transfer']}: needs an input transform before the grade")
        if info.get("rotation"):
            notes.append(f"rotation metadata {info['rotation']} degrees")
        return Output(files={"probe": out}, metrics=info, qc={"ok": "width" in info, "notes": notes})
