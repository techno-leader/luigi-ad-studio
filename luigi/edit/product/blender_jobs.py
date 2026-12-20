"""Blender render jobs for the product capability (P8.4 round 3: 3D renders are Blender's, run on the laptop).

Luigi plans the move; Blender renders it. A job is one JSON file a Blender host turns into an RGBA render:

    {"job": "p84_spin_A", "frames": 120, "fps": 30, "size": [1440, 2560], "output": {...},
     "camera": {...}, "lights": {...}, "product": {...}, "pieces": [...], "per_frame": [...]}

Conventions (so Blender reproduces exactly what Luigi timed):
- World units are product heights: the pack is scaled to height 1, its base centred on the origin. three.js is y-up with
  +z toward the camera; in Blender (z-up) a point (x, y, z) here is (x, -z, y), and a spin about +y here is a spin about
  +z there.
- The camera looks straight down -z (no tilt) from `distance` at `height`, with a vertical field of view `fov_v_deg`,
  and is framed by lens shift only (`shift_x`, `shift_y` are Blender units: fractions of the larger frame side), so
  verticals stay vertical and the label is shot square on.
- per_frame[i] gives the product's state at frame i (on the motion spec's eases, already sampled): position (world),
  spin and tilt (degrees), scale, opacity, light (0..1, multiplies every light), reveal (0..1, the clip plane's height
  share; 1 is no clip), sweep (0..1 band position, -1 off). pieces carry their own per-frame transforms in the
  product's frame.
- The render is RGBA with straight alpha (PNG sequence or ProRes 4444), 1440 px wide, motion blur on (Cycles or
  EEVEE motion blur over a 180 degree shutter); the composite (background, type) happens in Luigi, which takes the
  render back as the product capability's `render` input and refuses one whose frame count or frame rate is not the job's.
- The light sweep: with lights.sweep.spot true Blender renders it (a narrow spot crossing the pack) and Luigi adds no
  2D sheen; with spot false Blender renders no sweep and Luigi's sheen band (sweep.sheen) lights the pack instead.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..motion import spec as S

TRACKS = ("x", "y", "scale", "spin", "tilt", "opacity", "light", "reveal", "sweep")
PIECE = ("px", "py", "pz", "rx", "ry", "rz", "scale", "opacity")


def camera(box: list[float], fov: float, W: int, H: int, height: float = 0.0) -> dict:
    """The camera that frames a unit-tall product in `box` (frame fractions), as luigi_three.js sets it up."""
    bh = float(box[3])
    dist = 1.0 / (2.0 * bh * math.tan(math.radians(fov) / 2.0))
    vis_h = 1.0 / bh
    cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
    big = float(max(W, H))
    return {"fov_v_deg": float(fov), "distance": round(dist, 6), "height": round(0.5 + height * vis_h, 6), "look": "straight down -z (three.js)",
            "shift_x": round((0.5 - cx) * W / big, 6), "shift_y": round((cy - 0.5) * H / big, 6),
            "frame_world": {"height": round(vis_h, 6), "width": round(vis_h * W / H, 6)},
            "sensor_fit": "VERTICAL", "box": [round(float(v), 6) for v in box]}


def _sample(layer: dict, n: int, fps: float, names) -> list[dict]:
    out = []
    for i in range(n):
        st = S.state(layer, i / fps)
        out.append({k: round(float(st.get(k, 0.0)), 6) for k in names if k in layer["tracks"] or k in ("scale", "opacity")})
    return out


def build(job_id: str, resolved: dict, product: dict, glb_od: str, W: int, H: int, fps: float, dur: float, out_od: str,
          set_: dict | None = None, notes: list[str] | None = None) -> dict:
    """A job from the resolved 3D spec (product layer `p` plus any ingredient pieces). glb_od and out_od are OneDrive
    paths relative to the OneDrive root (the laptop resolves them under its own OneDrive folder)."""
    layers = {L["id"]: L for L in resolved["layers"]}
    p = layers["p"]
    n = int(round(dur * fps))
    box = p.get("box") or [0.25, 0.25, 0.5, 0.5]
    cam = camera(box, float((p.get("camera") or {}).get("fov", 20.0)), W, H, float((p.get("camera") or {}).get("height", 0.0)))
    vis_h, vis_w = cam["frame_world"]["height"], cam["frame_world"]["width"]
    frames = []
    for i in range(n):
        st = S.state(p, i / fps)
        frames.append({"frame": i, "t": round(i / fps, 5),
                       "position": [round(float(st.get("x", 0.0)) * vis_w, 6), round(-float(st.get("y", 0.0)) * vis_h, 6), 0.0],
                       "spin_deg": round(float(st.get("spin", 0.0)), 4), "tilt_deg": round(float(st.get("tilt", 0.0)), 4),
                       "scale": round(float(st.get("scale", 1.0)), 6), "opacity": round(float(st.get("opacity", 1.0)), 4),
                       "light": round(float(st.get("light", 1.0)), 4), "reveal": round(float(st.get("reveal", 1.0)), 4),
                       "sweep": round(float(st.get("sweep", -1.0)), 4) if "sweep" in p["tracks"] else -1.0})
    pieces = []
    for L in resolved["layers"]:
        if L.get("parent"):
            pieces.append({"id": L["id"], "model": L.get("src"), "size": L.get("size"), "frames": _sample(L, n, fps, PIECE)})
    return {"job": job_id, "kind": "luigi.product.blender/1", "frames": n, "fps": fps, "size": [W, H], "duration": dur,
            "camera": cam,
            "lights": {"key": {"type": "area (sun or large softbox)", "position": [-1.3, 4.2, 2.6], "intensity_three": 1.6, "shadow": "soft"},
                       "rim": {"position": [2.6, 1.8, -2.4], "colour": "#fff1de", "intensity_three": 1.1},
                       "env": "studio HDRI, neutral", "exposure": float(p.get("exposure", 1.0)),
                       "sweep": {"kind": "a narrow spot crossing left to right in front of the pack as sweep goes 0 to 1",
                                 "spot": p.get("sweep_spot", True) is not False}},
            "product": {"sku": product.get("sku"), "name": product.get("name"), "glb": glb_od, "front_yaw_deg": float(p.get("front_yaw") or 0.0),
                        "height_mm": product.get("height_mm"), "material_overrides": p.get("materials") or {}, "shadow": p.get("shadow"),
                        "normalise": "scale to height 1, base centred on the origin, then turn by front_yaw about the vertical"},
            "set": set_ or None,
            "pieces": pieces,
            "per_frame": frames,
            "output": {"dir": out_od, "format": "PNG sequence, RGBA straight alpha, 16 bit (or ProRes 4444 with alpha)", "width": W, "height": H,
                       "motion_blur": "on, 180 degree shutter", "name": f"{job_id}_####.png"},
            "notes": notes or []}


def sequence_to_mov(folder: Path, out: Path, fps: float = 30.0) -> tuple[Path, int]:
    """A Blender PNG sequence (<job>_0000.png ...) as one lossless RGBA .mov (PNG codec, 16-bit, straight alpha), the
    product capability's `render` input. Nothing is re-graded: the frames' pixels go in unchanged. Returns the file and
    its frame count; a gap in the numbering is refused (a missing frame would silently hold the one before)."""
    import re

    from ...media import ffmpeg
    from ...safety import media_arg
    from ..contract import CapabilityError

    allp = sorted(Path(folder).glob("*.png"))
    if not allp:
        raise CapabilityError(f"product: no PNG frames in {folder}")
    m = re.fullmatch(r"(.*?)(\d+)\.png", allp[0].name)
    if not m:
        raise CapabilityError(f"product: {allp[0].name} is not a numbered frame")
    prefix, digits, first = m.group(1), len(m.group(2)), int(m.group(2))
    pat = re.compile(re.escape(prefix) + r"(\d{" + str(digits) + r"})\.png")
    pngs = [p for p in allp if pat.fullmatch(p.name)]
    stray = [p.name for p in allp if not pat.fullmatch(p.name)]
    if stray:  # another sequence or an unnumbered still in the folder: ffmpeg would read only the first pattern
        raise CapabilityError(f"product: {folder} holds PNGs outside the sequence {prefix}{'#' * digits}.png: {stray[:3]}")
    nums = [int(pat.fullmatch(p.name).group(1)) for p in pngs]
    if nums != list(range(first, first + len(pngs))):
        missing = sorted(set(range(first, first + len(pngs))) - set(nums))[:5]
        raise CapabilityError(f"product: the sequence in {folder} has gaps (missing {missing})")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-start_number", str(first), "-i",
                media_arg(Path(folder) / f"{prefix}%0{digits}d.png"), "-c:v", "png", "-pix_fmt", "rgba64be", media_arg(out)])
    return out, len(pngs)


def render_frames(path: Path) -> int:
    """The exact number of video frames in a render (a still image counts as one), read by decoding the stream headers
    with a stream copy; the container's duration is not trusted (rounding lets a render one frame short through)."""
    import re

    from ...media import ffmpeg
    from ...safety import media_arg

    r = ffmpeg.run(["-i", media_arg(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], check=False)
    hits = re.findall(r"frame=\s*(\d+)", r.stderr.decode("utf-8", "replace"))
    return int(hits[-1]) if hits else 0


def render_fps(path: Path) -> float | None:
    """The render's frame rate as its stream declares it (None when ffmpeg reports none, as for a single still)."""
    from ...media import ffmpeg

    f = ffmpeg.probe(path).get("fps")
    return float(f) if f else None


def write(job: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    return path
