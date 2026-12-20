"""The reference picture for shots with moves, speed changes and transitions (B7.3).

deliver's master is the reference Premiere's export is compared with, so where the EDL asks for a move, a constant
speed or a transition, the master's picture is made here, frame by frame, the way Premiere draws the native form:

- a clip's picture (the conformed copy, at the sequence size) is scaled about its centre, turned clockwise, and its
  centre placed at the position (moves.matrix), then laid over what is below at its opacity; outside the picture is
  transparent (black on V1). Sampling is bilinear;
- a constant speed shows source frame in + floor(frame x speed) (no frame blending, as the XML asks);
- a transition is centred on its cut: both clips run into their handles, and at its frame k of D the cross dissolve
  shows (k + 0.5) / D of the incoming clip; a dip shows the outgoing clip fading to the colour over the first half
  and the incoming one rising from it over the second;
- cutaways (V2) lie over V1 the same way.

Moves come from `moves.value_at`, the same evaluation that writes the keys, so the reference and the XML agree on
every frame. The same renderer makes a single element alone (`render(... only=...)`) when it falls back to a
rendered clip. Colour stays BT.709, limited range, 10 bit through 16-bit RGB.
"""
from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import numpy as np

from ..media import ffmpeg as FF
from ..safety import media_arg
from . import moves as MV

DIP = {"transition.dip_black": 0.0, "transition.dip_white": 1.0}


class Source:
    """Frames of one file, read forward from a start frame as 16-bit RGB (0..1 floats). The seek lands half a frame
    early so the wanted frame is the first decoded; passthrough timing keeps ffmpeg from repeating that first frame to
    fill the half frame (which would put every later read one frame late). Frame n is the n-th video frame, as
    deliver's trim counts it: ffmpeg's -ss counts from the file's start, which is the audio's when the video starts
    later, so the seek adds the video stream's own start (`video_offset`)."""

    def __init__(self, path: Path, w: int, h: int, fps: float, start: int):
        self.path, self.w, self.h, self.fps = Path(path), w, h, fps
        self.start, self.pos, self.last = max(0, start), None, None
        self.proc = None
        self.offset = video_offset(self.path)

    def _open(self, at: int) -> None:
        self.close()
        args = [FF.exe(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, self.offset + (at - 0.5) / self.fps):.6f}", "-i", media_arg(self.path), "-an",
                "-vf", f"scale={self.w}:{self.h}:in_color_matrix=bt709:in_range=tv,format=rgb48le", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # noqa: S603  # nosec B603: our own argument list
        self.pos = at

    def get(self, n: int) -> np.ndarray:
        n = max(0, n)
        if self.pos is None or n < self.pos - (1 if self.last is not None else 0):
            self._open(n)
        if self.last is not None and n == self.pos - 1:
            return self.last
        size = self.w * self.h * 3 * 2
        while self.pos <= n:
            buf = self.proc.stdout.read(size)
            if len(buf) < size:  # past the end: the last frame holds
                if self.last is None:
                    raise ValueError(f"{self.path.name}: no frame {n}")
                self.pos = n + 1
                return self.last
            self.last = np.frombuffer(buf, "<u2").reshape(self.h, self.w, 3).astype(np.float32) / 65535.0
            self.pos += 1
        return self.last

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdout.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None
            self.last = None


def video_offset(path: Path) -> float:
    """Seconds from the file's start to its first video frame (0 when they start together), from ffmpeg's own report:
    the video stream's `start` less the container's."""
    r = FF.run(["-i", media_arg(path)], check=False)
    err = r.stderr.decode("utf-8", "replace")
    c = re.search(r"Duration: [^\n]*?, start: (-?[\d.]+)", err)
    v = re.search(r"Stream #\d+:\d+[^\n]*?: Video: [^\n]*?, start (-?[\d.]+)", err)
    if not v:
        return 0.0
    return max(0.0, float(v.group(1)) - (float(c.group(1)) if c else 0.0))


def warp(img: np.ndarray, v: dict, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(colour premultiplied by coverage, coverage) of a picture moved by values v, in the sequence frame."""
    if v["scale"] == 100.0 and v["rotation"] == 0.0 and tuple(v["position"]) == (0.5, 0.5):
        return img, np.ones(img.shape[:2], np.float32)
    inv = MV.inverse(MV.matrix(v, w, h))
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs += 0.5
    ys += 0.5
    sx = inv[0] * xs + inv[1] * ys + inv[2] - 0.5 + 1.0  # index space of the padded picture (pixel i's centre at i + 1)
    sy = inv[3] * xs + inv[4] * ys + inv[5] - 0.5 + 1.0
    pad = np.zeros((h + 2, w + 2, 4), np.float32)
    pad[1:-1, 1:-1, :3] = img
    pad[1:-1, 1:-1, 3] = 1.0
    sx = np.clip(sx, 0, w + 1 - 1e-4)
    sy = np.clip(sy, 0, h + 1 - 1e-4)
    x0, y0 = np.floor(sx).astype(np.int32), np.floor(sy).astype(np.int32)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    x1, y1 = np.minimum(x0 + 1, w + 1), np.minimum(y0 + 1, h + 1)
    out = (pad[y0, x0] * (1 - fx) * (1 - fy) + pad[y0, x1] * fx * (1 - fy) + pad[y1, x0] * (1 - fx) * fy + pad[y1, x1] * fx * fy)
    return out[..., :3], out[..., 3]


class Reference:
    """The picture of one aspect's V1 and V2, frame by frame. `media[(aspect, slot)]` are the conformed copies."""

    def __init__(self, edl: dict, aspect: str, media: dict, fps: float, w: int, h: int, clip_for):
        self.edl, self.fps, self.w, self.h = edl, fps, w, h
        self.path = {id(e): Path(media[(aspect, clip_for(e, aspect))]) for e in edl["events"] + edl["cutaways"]}
        self.src: dict = {}

    def _source(self, e: dict, n: int) -> np.ndarray:
        k = id(e)
        if k not in self.src:
            self.src[k] = Source(self.path[k], self.w, self.h, self.fps, n)
        return self.src[k].get(n)

    def _picture(self, e: dict, j: int, dur: int) -> tuple[np.ndarray, np.ndarray]:
        """Event or cutaway e at its own frame j (negative: into its head handle; past dur: into its tail)."""
        sp = e.get("speed", 1.0)
        if j < 0:
            n = e["in_f"] + j
        elif j >= dur and "speed" not in e:
            n = e["in_f"] + j
        else:
            n = e["in_f"] + int(math.floor(min(j, dur - 1) * sp + 1e-9))
        img = self._source(e, n)
        mv = e.get("move")
        if not mv:
            return img, np.ones(img.shape[:2], np.float32)
        v = MV.values_at(mv, min(max(j, 0), dur), self.fps)
        c, a = warp(img, v, self.w, self.h)
        op = v["opacity"] / 100.0
        return c * op, a * op

    def _event(self, k: int, n: int) -> np.ndarray:
        e = self.edl["events"][k]
        c, a = self._picture(e, n - e["tl_f"], e["dur_f"])
        return c  # over black: premultiplied colour is the picture

    def v1(self, n: int, only: set | None = None) -> np.ndarray:
        evs = self.edl["events"]
        k = next((i for i, e in enumerate(evs) if e["tl_f"] <= n < e["tl_f"] + e["dur_f"]), len(evs) - 1)
        if only is not None:  # one shot alone: no transition into or out of it
            return self._event(k, n) if id(evs[k]) in only else np.zeros((self.h, self.w, 3), np.float32)
        blend = None
        for kk in (k, k + 1):  # a transition into this event, or into the next one, may cover frame n
            if 0 < kk < len(evs) and evs[kk].get("transition"):
                t = evs[kk]["transition"]
                cut, half = evs[kk]["tl_f"], t["frames"] // 2
                if cut - half <= n < cut + half:
                    blend = (kk, t, (n - (cut - half) + 0.5) / t["frames"])
        if blend is None:
            return self._event(k, n)
        kk, t, p = blend
        a, b = self._event(kk - 1, n), self._event(kk, n)
        if t["effect"] in DIP:
            col = DIP[t["effect"]]
            return a * (1 - 2 * p) + col * 2 * p if p < 0.5 else col * (2 - 2 * p) + b * (2 * p - 1)
        return a * (1 - p) + b * p

    def frame(self, n: int, only: set | None = None, v1: bool = True, v2: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(colour, alpha) of frame n: V1 and the cutaways over it (each when asked); `only` limits the elements
        drawn (by id() of their EDL entries), and an element drawn alone keeps its alpha."""
        col = self.v1(n, only) if v1 else np.zeros((self.h, self.w, 3), np.float32)
        alpha = np.ones((self.h, self.w), np.float32) if v1 else np.zeros((self.h, self.w), np.float32)
        for c in self.edl["cutaways"] if v2 else []:
            if (only is None or id(c) in only) and c["tl_f"] <= n < c["tl_f"] + c["dur_f"]:
                cc, ca = self._picture(c, n - c["tl_f"], c["dur_f"])
                col = cc + col * (1 - ca[..., None])
                alpha = ca + alpha * (1 - ca)
        return col, alpha

    def close(self) -> None:
        for s in self.src.values():
            s.close()


def render(ref: Reference, out: Path, start: int, end: int, *, only: set | None = None, v1: bool = True, v2: bool = True, alpha: bool = False) -> Path:
    """Frames start..end-1 as ProRes: 422 HQ, or 4444 with alpha when `alpha` (an element alone, over nothing)."""
    w, h = ref.w, ref.h
    enc = ([FF.exe(), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgba64le" if alpha else "rgb48le", "-s", f"{w}x{h}", "-r", f"{ref.fps:g}", "-i", "-"]
           + ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=" + ("yuva444p10le" if alpha else "yuv422p10le"), "-c:v", "prores_ks",
              "-profile:v", "4" if alpha else "3", "-vendor", "apl0", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
              media_arg(out)])
    p = subprocess.Popen(enc, stdin=subprocess.PIPE)  # noqa: S603  # nosec B603: our own argument list
    try:
        for n in range(start, end):
            col, a = ref.frame(n, only, v1, v2)
            if alpha:  # straight alpha in the file: un-premultiply where anything is drawn
                c = np.where(a[..., None] > 1e-6, col / np.maximum(a[..., None], 1e-6), 0.0)
                px = np.concatenate([c, a[..., None]], axis=2)
            else:
                px = col
            p.stdin.write((np.clip(px, 0, 1) * 65535 + 0.5).astype("<u2").tobytes())
    finally:
        p.stdin.close()
        rc = p.wait()
        ref.close()
    if rc != 0 or not Path(out).is_file():
        raise RuntimeError(f"moverender: the encoder stopped ({rc}) writing {Path(out).name}")
    return Path(out)
