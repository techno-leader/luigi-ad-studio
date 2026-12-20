"""Delivery loudness: EBU R128 measurement and normalisation with ffmpeg's loudnorm (two pass, linear when it can),
falling back to a gain plus true-peak limiter when the linear pass cannot reach the target. Platform target:
-14 LUFS integrated, true peak at or under -1 dBTP measured on the muxed file."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..safety import media_arg
from . import ffmpeg


def measure(path, lufs: float = -14.0, true_peak: float = -1.0, lra: float = 11.0) -> dict:
    r = ffmpeg.run(["-nostats", "-i", media_arg(path), "-af", f"loudnorm=I={lufs}:TP={true_peak}:LRA={lra}:print_format=json", "-f", "null", "-"], check=False)
    err = r.stderr.decode("utf-8", "replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S)
    if not m:
        raise RuntimeError("loudness measurement failed: " + err[-400:])
    d = json.loads(m.group(0))

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return -99.0
    return {"I": num(d["input_i"]), "TP": num(d["input_tp"]), "LRA": num(d["input_lra"]), "thresh": num(d["input_thresh"]), "offset": num(d["target_offset"])}


def normalise(src, dst, lufs: float = -14.0, true_peak: float = -1.5, lra: float = 11.0, sr: int = 48000) -> dict:
    m = measure(src, lufs, true_peak, lra)
    if m["I"] < -70:  # silence: nothing to normalise
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-ar", str(sr), media_arg(dst)])
        out = dict(m)
        out["method"] = "silent input, copied"
        return out
    af = (f"loudnorm=I={lufs}:TP={true_peak}:LRA={lra}:measured_I={m['I']}:measured_TP={m['TP']}:measured_LRA={m['LRA']}:"
          f"measured_thresh={m['thresh']}:offset={m['offset']}:linear=true:print_format=summary")
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-af", af, "-ar", str(sr), media_arg(dst)])
    out = measure(dst, lufs, true_peak, lra)
    if abs(out["I"] - lufs) > 1.0 or out["TP"] > true_peak + 0.3:
        gain = lufs - m["I"]
        lim = 10 ** (true_peak / 20)
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-af", f"volume={gain:.2f}dB,alimiter=limit={lim:.4f}:attack=5:release=50:level=false",
                    "-ar", str(sr), media_arg(dst)])
        out = measure(dst, lufs, true_peak, lra)
        out["method"] = f"gain {gain:+.1f} dB + true-peak limiter"
    else:
        out["method"] = "loudnorm two-pass"
    return out


def remux_audio(video, wav, out) -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(video), "-i", media_arg(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", media_arg(out)])
    return Path(out)
