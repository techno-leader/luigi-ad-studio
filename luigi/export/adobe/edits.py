"""The maths and checks behind the edits Luigi makes in Premiere, testable without Premiere.

Ripple (decision D5, B1's D4): Premiere 27 does not ripple a scripted extend or trim, and TrackItem.move() moves
only the item it is called on, never its linked partner. So Luigi plans the whole ripple itself: the edited shot and
its partners (its linked dialogue) change length at their tail, and every clip on every track that starts at or
after the edit point moves by the same number of frames. Clips that straddle the edit point (a full-length music
stem) stay where they are and are reported.

Relink (ADOBE-00): changeMediaPath to a file with fewer audio channels raises a blocking modal in Premiere. Before
any relink Luigi compares the two files' audio layouts; when they differ it writes a stream-copied rewrap of the new
file with the old file's layout and relinks to that instead.
"""
from __future__ import annotations

import os
from pathlib import Path

from ...media import ffmpeg
from ...safety import media_arg
from .. import mediainfo as MI


class EditRefused(ValueError):
    """The edit cannot be made as asked (no handle left, clip not found): nothing was changed."""


def ripple_plan(clips: list[dict], targets: list[str], delta: int, tick: int, handles: dict | None = None) -> dict:
    """Plan a ripple at the tail of the target clips.

    clips: Premiere's clips for one sequence (jsx.INSPECT: kind, track, name, start, end, inPoint, outPoint in
    ticks), in track order as Premiere lists them. targets: the names of the shot and its partners (first one is
    the shot). delta: frames, + extends into the handle, - trims. tick: ticks per frame. handles: name -> frames
    of tail handle left in the media (an extend past it is refused).

    Returns {"ops": [...], "moved": [...], "straddling": [...], "point": ticks, "delta": frames}, where each op is
    {kind, track, index, op: "extend"|"move", by: ticks}, ordered so that no clip ever lands on another.
    """
    if delta == 0:
        raise EditRefused("a ripple of 0 frames changes nothing")
    idx = {}
    for c in clips:
        idx.setdefault((c["kind"], c["track"]), []).append(c)
    pos = {}
    for key, cs in idx.items():
        for i, c in enumerate(cs):
            pos[id(c)] = (key[0], key[1], i)
    tg = [c for c in clips if c["name"] in targets]
    missing = [n for n in targets if n not in {c["name"] for c in tg}]
    if missing:
        raise EditRefused(f"no clip named {', '.join(missing)} in the sequence")
    shot = next(c for c in tg if c["name"] == targets[0])
    point = shot["end"]
    if any(c["end"] != point for c in tg):
        raise EditRefused("the shot and its partners do not end on the same frame: ripple them one at a time")
    by = delta * tick
    if delta < 0 and any(c["end"] + by <= c["start"] for c in tg):
        raise EditRefused(f"trimming {-delta} frames would remove {targets[0]} entirely")
    for c in tg:
        left = (handles or {}).get(c["name"])
        if delta > 0 and left is not None and delta > left:
            raise EditRefused(f"{c['name']} has {left} frames of handle after its out point; asked for {delta}")
    if len({c["name"] for c in tg}) != len(tg):
        raise EditRefused(f"more than one clip is named {targets[0]}: name the shots uniquely")
    tid = {id(c) for c in tg}
    later = [c for c in clips if id(c) not in tid and c["start"] >= point]
    straddling = [c for c in clips if id(c) not in tid and c["start"] < point < c["end"]]
    ext = [{"kind": pos[id(c)][0], "track": pos[id(c)][1], "index": pos[id(c)][2], "op": "extend", "by": by, "name": c["name"]} for c in tg]
    mv = [{"kind": pos[id(c)][0], "track": pos[id(c)][1], "index": pos[id(c)][2], "op": "move", "by": by, "name": c["name"]}
          for c in sorted(later, key=lambda c: c["start"], reverse=delta > 0)]
    ops = mv + ext if delta > 0 else ext + mv  # make room first when extending; trim first when shortening
    return {"ops": ops, "moved": [c["name"] for c in later], "straddling": [c["name"] for c in straddling], "point": point, "delta": delta}


def expected_after(clips: list[dict], plan: dict) -> list[dict]:
    """Where every clip should be after the plan: the check run against Premiere's own inspect afterwards."""
    by = plan["delta"]
    out = []
    ext = {(o["kind"], o["track"], o["index"]) for o in plan["ops"] if o["op"] == "extend"}
    mv = {(o["kind"], o["track"], o["index"]) for o in plan["ops"] if o["op"] == "move"}
    tick = abs(plan["ops"][0]["by"] // by)
    seen: dict = {}
    for c in clips:
        key = (c["kind"], c["track"])
        pos = (*key, seen.get(key, 0))  # clips are matched by place (kind, track, index), never by name: names repeat
        seen[key] = seen.get(key, 0) + 1
        d = dict(c)
        if pos in ext:
            d["end"] += by * tick
            d["outPoint"] += by * tick
        elif pos in mv:
            d["start"] += by * tick
            d["end"] += by * tick
        out.append(d)
    return out


def layout(path: str | os.PathLike) -> tuple[int, int]:
    """(audio channels, sample rate) of a file; (0, 0) when it has no sound."""
    i = MI.info(path)
    return (i.get("channels") or 0, i.get("sample_rate") or 0) if i.get("has_audio") else (0, 0)


def audio_layout_ok(old: str | os.PathLike, new: str | os.PathLike) -> bool:
    """True when relinking old -> new keeps the audio channel count (the modal in ADOBE-00 came from fewer channels)."""
    return layout(old)[0] == layout(new)[0]


def relink_mismatches(old: str | os.PathLike, new: str | os.PathLike) -> list[str]:
    """What differs between two files in the ways Premiere checks on Link Media / changeMediaPath. Any difference can
    raise a blocking modal (ADOBE-00: fewer audio channels; B3: 30 fps relinked to 29.97 fps), so Luigi relinks only
    when this is empty and otherwise swaps the clip on the timeline instead."""
    a, b = MI.info(old), MI.info(new)
    out = []
    for k, label in (("has_video", "picture"), ("has_audio", "sound"), ("channels", "audio channels"), ("sample_rate", "sample rate"), ("rate", "frame rate")):
        if k in ("sample_rate", "rate") and not (a.get("has_audio" if k == "sample_rate" else "has_video")):
            continue
        if a.get(k) != b.get(k):
            out.append(f"{label} {a.get(k)} vs {b.get(k)}")
    return out


def rewrap(src: str | os.PathLike, dst: str | os.PathLike, channels: int = 2) -> Path:
    """The picture stream copied bit for bit, the first audio stream as `channels`-channel PCM 48 kHz (or no audio
    when channels is 0): a file Premiere can relink without the channel-count modal. Rotation and the colour tags
    travel with the copied stream."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    i = MI.info(src)
    args = ["-y", "-loglevel", "error", "-i", media_arg(src), "-map", "0:v:0", "-c:v", "copy"]
    if channels and i.get("has_audio"):
        args += ["-map", "0:a:0", "-c:a", "pcm_s24le", "-ar", "48000", "-ac", str(int(channels))]
    elif channels:
        args = ["-y", "-loglevel", "error", "-i", media_arg(src), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=" + ("mono" if channels == 1 else "stereo"),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "pcm_s24le", "-shortest"]
    else:
        args += ["-an"]
    with ffmpeg.atomic_output(dst) as tmp:
        ffmpeg.run(args + ["-map_metadata", "0", "-movflags", "+use_metadata_tags", "-f", "mov", media_arg(tmp)])
    return dst


def safe_relink_target(old: str | os.PathLike, new: str | os.PathLike, work: str | os.PathLike) -> tuple[Path, bool]:
    """The file to relink to: `new` itself when its audio layout matches `old`, else a rewrap of `new` with old's
    channel count under `work`. Returns (path, rewrapped)."""
    if audio_layout_ok(old, new):
        return Path(new), False
    ch = layout(old)[0]
    out = Path(work) / f"{Path(new).stem}_{ch}ch.mov"
    return rewrap(new, out, ch), True
