"""What Premiere itself stored for a sequence's clips, read from a project file it saved (B7.3).

Premiere's scripting in and out points of a clip at a constant speed echo the FCP7 XML's own `<in>` and `<out>` (its
speed-scaled frames), so they cannot show where in the file the clip really starts. The project Premiere saves can:
each clip's source in and out are stored there in media ticks, with its playback speed. The second probe of 14 Dec 2026
showed it (in 30 written at 0.4 was stored as source 12).

A .prproj is gzipped XML: a flat list of objects with an ObjectID or ObjectUID, joined by ObjectRef and ObjectURef.
A sequence (by its Name) reaches its track items (VideoClipTrackItem: Start and End on the timeline), each its
SubClip (Name), each its Clip (InPoint, OutPoint, PlaybackSpeed). Only objects reachable from that sequence are read,
without walking into another sequence. Nothing here writes; callers pass only their own scratch project's path.
"""
from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_BYTES = 64 * 1024 * 1024  # a probe or check project is a few MB unpacked; anything larger is not one of ours


def _root(path: str | Path) -> ET.Element:
    try:
        with gzip.open(Path(path), "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except EOFError as e:  # a gzip cut off part way
        raise ValueError(f"{Path(path).name} ends part way through ({e})") from e
    if len(data) > MAX_BYTES:
        raise ValueError(f"{Path(path).name} unpacks to more than {MAX_BYTES} bytes: not read")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError(f"{Path(path).name} declares a DOCTYPE or entities: not read")
    try:
        return ET.fromstring(data)  # noqa: S314  # nosec B314: a project Luigi's own probe or check saved, size-capped, DOCTYPE and entities refused
    except ET.ParseError as e:
        raise ValueError(f"{Path(path).name} is not well-formed XML ({e})") from e


def _int(x, default: int | None = None) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def video_clips(path: str | Path, sequence: str) -> list[dict]:
    """[{name, start, end, in, out, speed}] for each video track item of `sequence` (ticks; in and out are the source's
    media ticks, speed 1.0 when none is stored). Raises LookupError when no single sequence has that name, ValueError
    (also for a cut-off gzip or XML that does not parse) or OSError (also for a file that is not gzip) when the file is not
    one to read."""
    root = _root(path)
    byid = {el.get("ObjectID"): el for el in root if el.get("ObjectID")}
    byuid = {el.get("ObjectUID"): el for el in root if el.get("ObjectUID")}

    def ref(x: ET.Element | None) -> ET.Element | None:
        if x is None:
            return None
        return byid.get(x.get("ObjectRef")) if x.get("ObjectRef") else byuid.get(x.get("ObjectURef"))

    seqs = [el for el in root if el.tag == "Sequence" and el.findtext("Name") == sequence]
    if len(seqs) != 1:
        raise LookupError(f"{len(seqs)} sequences named {sequence} in {Path(path).name}")
    seen: set[int] = set()
    stack, items = [seqs[0]], []
    while stack:
        el = stack.pop()
        if el is None or id(el) in seen:
            continue
        seen.add(id(el))
        if el.tag == "Sequence" and el is not seqs[0]:
            continue
        if el.tag == "VideoClipTrackItem":
            items.append(el)
        for x in el.iter():
            if x.get("ObjectRef") or x.get("ObjectURef"):
                stack.append(ref(x))
    out = []
    for it in items:
        sub = ref(it.find("ClipTrackItem/SubClip"))
        clip = ref(sub.find("Clip")) if sub is not None else None
        c = clip.find("Clip") if clip is not None else None
        if c is None:
            continue
        sp = c.findtext("PlaybackSpeed")
        out.append({"name": sub.findtext("Name"), "start": _int(it.findtext("ClipTrackItem/TrackItem/Start"), 0),
                    "end": _int(it.findtext("ClipTrackItem/TrackItem/End")), "in": _int(c.findtext("InPoint")),
                    "out": _int(c.findtext("OutPoint")), "speed": float(sp) if sp else 1.0})
    return sorted(out, key=lambda d: (d["start"], d["name"] or ""))
