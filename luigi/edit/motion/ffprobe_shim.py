"""A minimal ffprobe for HyperFrames on a Mac with no system ffmpeg (Luigi ships imageio-ffmpeg, which has no ffprobe).

HyperFrames asks ffprobe three things during a render of a Luigi composition (seen in its call log, 25 Nov 2026):
`-version`, `-hide_banner -demuxers`, and `-print_format json -show_format -show_streams -- <file>` on its own output
(the duration check). This answers those from `ffmpeg -i` and refuses anything else, loudly.

    python -m luigi.edit.motion.ffprobe_shim <ffprobe args>
"""
from __future__ import annotations

import json
import re
import subprocess  # nosec B404: argv lists only, fixed binary
import sys

from ...media import ffmpeg


def probe(path: str) -> dict:
    r = subprocess.run([ffmpeg.exe(), "-hide_banner", "-i", path], capture_output=True, text=True, timeout=120)  # noqa: S603  # nosec B603
    err = r.stderr
    if "No such file" in err or "Invalid data" in err:
        raise SystemExit(1)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    streams = []
    for i, line in enumerate(re.findall(r"Stream #\d+:\d+.*", err)):
        if "Video:" in line:
            codec = re.search(r"Video: (\w+)", line)[1]
            wh = re.search(r", (\d{2,5})x(\d{2,5})", line)
            fps = re.search(r"([\d.]+) fps", line)
            pix = re.search(r"Video: \w+[^,]*, (\w+)", line)
            rate = f"{round(float(fps[1]) * 1000)}/1000" if fps else "0/1"
            streams.append({"index": i, "codec_type": "video", "codec_name": codec, "width": int(wh[1]) if wh else 0,
                            "height": int(wh[2]) if wh else 0, "pix_fmt": pix[1] if pix else "", "r_frame_rate": rate,
                            "avg_frame_rate": rate, "duration": f"{dur:.6f}"})
        elif "Audio:" in line:
            codec = re.search(r"Audio: (\w+)", line)[1]
            sr = re.search(r"(\d+) Hz", line)
            streams.append({"index": i, "codec_type": "audio", "codec_name": codec, "sample_rate": sr[1] if sr else "0",
                            "channels": 2 if "stereo" in line else 1, "duration": f"{dur:.6f}"})
    return {"streams": streams, "format": {"filename": path, "nb_streams": len(streams), "duration": f"{dur:.6f}"}}


def main(argv: list[str]) -> int:
    if argv[:1] == ["-version"]:
        print("ffprobe version 7.1 (luigi shim over imageio-ffmpeg)")
        return 0
    if "-demuxers" in argv:
        r = subprocess.run([ffmpeg.exe(), "-hide_banner", "-demuxers"], capture_output=True, text=True, timeout=60)  # noqa: S603  # nosec B603
        sys.stdout.write(r.stdout)
        return r.returncode
    if "-show_format" in argv and "-show_streams" in argv:
        print(json.dumps(probe(argv[-1]), indent=1))
        return 0
    sys.stderr.write("luigi ffprobe shim: unsupported call: " + " ".join(argv) + "\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
