"""A small FCP7 XML (xmeml 4) writer for the E1 Premiere assembly.

OpenTimelineIO's FCP7 adapter writes cuts only. The E1 package also needs, per clip: a native Scale (the cover crop
of an original to 9:16 or 4:5 as Premiere's own Motion > Scale, decision D1), audio clip levels, clips switched off,
links between a shot's picture and its dialogue, and sequence markers. This writer does exactly that and nothing
else. Times are integer frames at the sequence rate (B1's timebase rule); the sequence rate is rational
("30/1", "30000/1001").

    seq = Sequence(name="ad_9x16", width=1080, height=1920, rate="30/1", frames=420)
    f = seq.add_file(File(id="orig-v1", path="originals/IMG_7523.mov", frames=900, rate="30000/1001", width=1080, height=1920,
                          has_audio=True, channels=2))
    seq.add(Clip(id="shot-1", name="hook", file="orig-v1", kind="video", track=0, tl_in=0, tl_out=210, src_in=12, scale=100.0, link="g1"))
    xml = to_xml(seq, root="/Volumes/Media/pkg")      # or root="D:/Media/pkg" for Windows

Audio (B7, 14 Dec 2026). Every audio track is written the way Premiere writes a stereo track in its own FCP7 export:
two `<track>`s (an "exploded" pair: premiereTrackType Stereo, currentExplodedTrackIndex 0 and 1, outputs 1 and 2),
and every audio clip as two linked clipitems, `<sourcetrack>` 1 on the first and 2 on the second, each carrying the
clip's level. Premiere folds the pair back into one stereo track holding one stereo clip, so the track and clip
counts an editor (and B3's adapters) see are unchanged. The older form, one clipitem per file on a plain track, plays
only each file's left channel, on both sides, 3 dB down (probe rows xml.audio.stereo.*); it is kept only so the
probe can show the difference (`audio_layout="single"`). A file that is not two-channel is written on the same pair,
channel 1 on both sides; that is its own row on the tested list and is not probed.
"""
from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction

from .adobe import jsx as J


def fcp7_url(path: str) -> str:
    """An absolute path as an FCP7 pathurl in the form Premiere writes itself: `file://localhost/D%3a/...` for a
    Windows drive (Premiere on Windows reads `file:///D:/...` as `\\\\\\D:\\...` and leaves the media offline), and
    `file:///Users/...` elsewhere; the rest of the path percent-encoded as UTF-8 (spaces, `#`, `%`, `&`, Hebrew,
    Devanagari...)."""
    path = path.replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", path)
    if m:
        return f"file://localhost/{m.group(1)}%3a/" + urllib.parse.quote(m.group(2), safe="/")
    return "file://" + urllib.parse.quote(path if path.startswith("/") else "/" + path, safe="/")


def url_path(url: str) -> str:
    """The inverse of fcp7_url: a pathurl back to the path it names (`D:/...` or `/...`)."""
    m = re.match(r"^file://localhost/([A-Za-z])%3[aA]/(.*)$", url)
    if m:
        return f"{m.group(1)}:/" + urllib.parse.unquote(m.group(2))
    if url.startswith("file://localhost/"):
        return "/" + urllib.parse.unquote(url[len("file://localhost/"):])
    if url.startswith("file://"):
        return urllib.parse.unquote(url[len("file://"):])
    return url


def timebase(rate: str) -> tuple[int, bool]:
    """FCP7's (timebase, ntsc) for a rational rate: 30000/1001 is (30, TRUE)."""
    r = Fraction(rate)
    if r.denominator == 1001:
        return int(round(r * Fraction(1001, 1000))), True
    return int(round(r)), False


@dataclass
class File:
    id: str
    path: str                # relative to the package root, forward slashes
    frames: int              # length in sequence frames
    rate: str = "30/1"       # the file's own rate, rational
    width: int = 0           # display size (after rotation)
    height: int = 0
    has_video: bool = True
    has_audio: bool = False
    channels: int = 2
    alpha: bool = False


@dataclass
class Clip:
    id: str                  # the stable element id (handoff.json): also the clipitem's name suffix
    name: str
    file: str
    kind: str                # "video" or "audio"
    track: int               # 0-based within its kind
    tl_in: int
    tl_out: int              # exclusive
    src_in: int              # in sequence frames from the file's start
    enabled: bool = True
    scale: float | None = None     # percent (Motion > Scale); None leaves Premiere's default
    level: float | None = None     # linear gain (Audio Levels), 1.0 = 0 dB
    level_keys: list | None = None  # [(frame in the file, linear gain)]: Volume keyframes (B7); `level` is then the value before the first
    link: str | None = None        # clips sharing a link id are linked (picture with its dialogue)
    motion: dict | None = None     # B7.3: Basic Motion as Param per "scale", "center", "rotation" (center already in the XML's encoding)
    opacity: Param | None = None   # B7.3: the Opacity filter, percent
    speed: float | None = None     # B7.3: constant speed (0.5 is half speed), as Premiere's Time Remap filter


@dataclass
class Param:
    """One parameter of a filter (B7.3): its value, and keys [(frame in the file, value, in handle, out handle)],
    a handle being (frames, value change) relative to its key, or None for a linear key. A center's value is
    (horiz, vert); its keys carry no handles."""
    value: object
    keys: list = field(default_factory=list)


@dataclass
class Transition:
    """A video transition centred on the cut at `cut` (sequence frames) on `track`, `frames` long, between the clip
    that ends at the cut and the one that starts there. `effect`: name, effectid and effectcategory (mapping.json)."""
    track: int
    cut: int
    frames: int
    effect: dict


@dataclass
class Sequence:
    name: str
    width: int
    height: int
    rate: str
    frames: int
    files: dict = field(default_factory=dict)
    clips: list = field(default_factory=list)
    markers: list = field(default_factory=list)   # (frame, name, comment)
    video_tracks: list = field(default_factory=list)  # names, in order (V1 first)
    audio_tracks: list = field(default_factory=list)
    transitions: list = field(default_factory=list)   # Transition, video only (B7.3)

    def add_file(self, f: File) -> File:
        self.files.setdefault(f.id, f)
        return self.files[f.id]

    def add(self, c: Clip) -> Clip:
        if c.file not in self.files:
            raise ValueError(f"clip {c.id}: unknown file {c.file}")
        if c.tl_out <= c.tl_in or c.src_in < 0:
            raise ValueError(f"clip {c.id}: empty or negative range")
        if c.src_in + (c.tl_out - c.tl_in) * _k(c) > self.files[c.file].frames + 1e-6:
            raise ValueError(f"clip {c.id}: source range runs past the end of {self.files[c.file].path}")
        self.clips.append(c)
        return c

    def track_clips(self, kind: str, track: int) -> list:
        return sorted((c for c in self.clips if c.kind == kind and c.track == track), key=lambda c: c.tl_in)

    def check(self) -> list[str]:
        """Overlaps on one track (FCP7 has no layering inside a track) and clips past the sequence end."""
        out = []
        for kind in ("video", "audio"):
            for t in sorted({c.track for c in self.clips if c.kind == kind}):
                cs = self.track_clips(kind, t)
                for a, b in zip(cs, cs[1:], strict=False):
                    if b.tl_in < a.tl_out:
                        out.append(f"{kind} track {t + 1}: {a.id} overlaps {b.id}")
        out += [f"{c.id} ends after the sequence" for c in self.clips if c.tl_out > self.frames]
        for t in self.transitions:
            a, b = self.around(t)
            if a is None or b is None:
                out.append(f"video track {t.track + 1}: the transition at frame {t.cut} is not between two clips that meet there")
            elif t.frames < 2 or t.frames % 2:
                out.append(f"video track {t.track + 1}: the transition at frame {t.cut} must be an even number of frames, at least 2")
            elif b.src_in < t.frames // 2 * _k(b) or a.src_in + (a.tl_out - a.tl_in + t.frames // 2) * _k(a) > self.files[a.file].frames + 1e-6:
                out.append(f"video track {t.track + 1}: the transition at frame {t.cut} needs {t.frames // 2} frames of handle on both clips")
        return out

    def around(self, t: Transition) -> tuple:
        """The clips a transition sits between: the one ending at its cut and the one starting there."""
        cs = self.track_clips("video", t.track)
        return (next((c for c in cs if c.tl_out == t.cut), None), next((c for c in cs if c.tl_in == t.cut), None))


def _rate(parent, rate: str) -> None:
    tb, ntsc = timebase(rate)
    r = ET.SubElement(parent, "rate")
    ET.SubElement(r, "timebase").text = str(tb)
    ET.SubElement(r, "ntsc").text = "TRUE" if ntsc else "FALSE"


def _text(parent, tag: str, value) -> ET.Element:
    e = ET.SubElement(parent, tag)
    e.text = str(value)
    return e


def _vchar(parent, w: int, h: int, rate: str) -> None:
    sc = ET.SubElement(parent, "samplecharacteristics")
    _rate(sc, rate)
    _text(sc, "width", w)
    _text(sc, "height", h)
    _text(sc, "anamorphic", "FALSE")
    _text(sc, "pixelaspectratio", "square")
    _text(sc, "fielddominance", "none")


def _achar(parent, channels: int = 2) -> None:
    sc = ET.SubElement(parent, "samplecharacteristics")
    _text(sc, "depth", 24)
    _text(sc, "samplerate", 48000)
    _text(parent, "channelcount", max(1, channels))


def _file(parent, f: File, root: str, seq_rate: str, written: set) -> None:
    if f.id in written:
        ET.SubElement(parent, "file", id=f.id)
        return
    written.add(f.id)
    fe = ET.SubElement(parent, "file", id=f.id)
    _text(fe, "name", f.path.rsplit("/", 1)[-1])
    _text(fe, "pathurl", fcp7_url(root.replace("\\", "/").rstrip("/") + "/" + f.path))
    _rate(fe, seq_rate)
    _text(fe, "duration", f.frames)
    m = ET.SubElement(fe, "media")
    if f.has_video:
        v = ET.SubElement(m, "video")
        _vchar(v, f.width, f.height, f.rate)
    if f.has_audio:
        a = ET.SubElement(m, "audio")
        _achar(a, f.channels)


BEZIER_INTERPOLATION = "FCPCurve"  # mapping.json xml.bezier.interpolation; the probe row xml.keyframes.bezier checks this form


def _num(v) -> str:
    return f"{float(v):.6f}".rstrip("0").rstrip(".") if float(v) != int(float(v)) else str(int(float(v)))


def _point(parent, tag: str, hv) -> None:
    v = ET.SubElement(parent, tag)
    _text(v, "horiz", _num(hv[0]))
    _text(v, "vert", _num(hv[1]))


def _keys(p, param: Param, fmt) -> None:
    """A parameter's keyframes; a key with handles is a bezier key (mapping.json's form), one without is linear."""
    for when, value, hin, hout in param.keys:
        k = ET.SubElement(p, "keyframe")
        _text(k, "when", int(when))
        if isinstance(value, tuple):
            _point(k, "value", value)
        else:
            _text(k, "value", fmt(value))
        if hin is not None or hout is not None:
            it = ET.SubElement(k, "interpolation")
            _text(it, "name", BEZIER_INTERPOLATION)
            if hin is not None:
                _point(k, "inbhd", hin)
            if hout is not None:
                _point(k, "outbhd", hout)


def _motion(parent, scale: float | None, motion: dict | None = None) -> None:
    motion = motion or {}
    fl = ET.SubElement(parent, "filter")
    ef = ET.SubElement(fl, "effect")
    _text(ef, "name", "Basic Motion")
    _text(ef, "effectid", "basic")
    _text(ef, "effectcategory", "motion")
    _text(ef, "effecttype", "motion")
    _text(ef, "mediatype", "video")
    sp = motion.get("scale") or Param(scale if scale is not None else 100.0)
    p = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
    _text(p, "parameterid", "scale")
    _text(p, "name", "Scale")
    _text(p, "valuemin", 0)
    _text(p, "valuemax", 1000)
    _text(p, "value", f"{float(sp.value):.4f}")
    _keys(p, sp, lambda v: f"{float(v):.4f}")
    if "rotation" in motion:
        r = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
        _text(r, "parameterid", "rotation")
        _text(r, "name", "Rotation")
        _text(r, "valuemin", -8640)
        _text(r, "valuemax", 8640)
        _text(r, "value", _num(motion["rotation"].value))
        _keys(r, motion["rotation"], _num)
    cp = motion.get("center") or Param((0, 0))
    c = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
    _text(c, "parameterid", "center")
    _text(c, "name", "Center")
    _point(c, "value", cp.value)
    _keys(c, cp, _num)


def _opacity(parent, param: Param) -> None:
    fl = ET.SubElement(parent, "filter")
    ef = ET.SubElement(fl, "effect")
    for tag, val in (("name", "Opacity"), ("effectid", "opacity"), ("effectcategory", "motion"), ("effecttype", "motion"), ("mediatype", "video")):
        _text(ef, tag, val)
    p = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
    _text(p, "parameterid", "opacity")
    _text(p, "name", "Opacity")
    _text(p, "valuemin", 0)
    _text(p, "valuemax", 100)
    _text(p, "value", _num(param.value))
    _keys(p, param, _num)


def _k(c) -> float:
    """Source frames a clip plays per frame of the timeline: its speed (picture only), else 1."""
    return c.speed if c.kind == "video" and c.speed else 1.0


def scaled_frame(src: int, speed: float | None) -> int:
    """The in point a clip at `speed` is written with so it starts at source frame `src`: FCP7 XML counts a sped clip's
    in and out in speed-scaled frames, and Premiere starts it at source frame in x speed. Off by at most speed / 2
    source frames when src / speed is not whole (`speed_error`)."""
    return src if not speed else int(round(src / speed))


def speed_error(src: int, speed: float) -> float:
    """How many source frames from `src` a clip at `speed` really starts, once its in point is a whole scaled frame."""
    return abs(scaled_frame(src, speed) * speed - src)


def _speed(parent, speed: float) -> None:
    """A constant speed, as the Time Remap filter Premiere writes for a clip speed change (the probe's xml.speed form)."""
    fl = ET.SubElement(parent, "filter")
    ef = ET.SubElement(fl, "effect")
    for tag, val in (("name", "Time Remap"), ("effectid", "timeremap"), ("effectcategory", "motion"), ("effecttype", "motion"), ("mediatype", "video")):
        _text(ef, tag, val)
    for pid, val in (("variablespeed", "0"), ("speed", _num(speed * 100)), ("reverse", "FALSE"), ("frameblending", "FALSE")):
        p = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
        _text(p, "parameterid", pid)
        _text(p, "name", pid)
        _text(p, "value", val)


def _transition(t: Transition, rate: str) -> ET.Element:
    """A centred `<transitionitem>` in the form the probe's xml.transition.dissolve passed with."""
    half = t.frames // 2
    ti = ET.Element("transitionitem")
    _text(ti, "start", t.cut - half)
    _text(ti, "end", t.cut + half)
    _text(ti, "alignment", "center")
    _rate(ti, rate)
    ef = ET.SubElement(ti, "effect")
    for tag, val in (("name", t.effect["name"]), ("effectid", t.effect["effectid"]), ("effectcategory", t.effect["effectcategory"]), ("effecttype", "transition"),
                     ("mediatype", "video"), ("wipecode", "0"), ("wipeaccuracy", "100"), ("startratio", "0"), ("endratio", "1"), ("reverse", "FALSE")):
        _text(ef, tag, val)
    if t.effect.get("color") is not None:  # FCP7's Dip to Color Dissolve carries its colour as a parameter
        p = ET.SubElement(ef, "parameter", {"authoringApp": "PremierePro"})
        _text(p, "parameterid", "color")
        _text(p, "name", "Color")
        v = ET.SubElement(p, "value")
        for tag, val in zip(("alpha", "red", "green", "blue"), (255, *t.effect["color"]), strict=True):
            _text(v, tag, int(val))
    return ti


LEVEL_MAX = 3.98109  # the most the Audio Levels parameter holds, as Premiere itself writes it (a gain)
LEVEL_MAX_DB = round(J.db_from_gain(LEVEL_MAX), 2)  # +12 dB; dB only through jsx.py


def _levels(parent, level: float, keys: list | None = None) -> None:
    fl = ET.SubElement(parent, "filter")
    ef = ET.SubElement(fl, "effect")
    _text(ef, "name", "Audio Levels")
    _text(ef, "effectid", "audiolevels")
    _text(ef, "effectcategory", "audiolevels")
    _text(ef, "effecttype", "audiolevels")
    _text(ef, "mediatype", "audio")
    p = ET.SubElement(ef, "parameter", authoringApp="PremierePro")
    _text(p, "parameterid", "level")
    _text(p, "name", "Level")
    _text(p, "valuemin", 0)
    _text(p, "valuemax", f"{LEVEL_MAX:g}")
    _text(p, "value", f"{level:.6f}")
    for when, value in keys or []:
        k = ET.SubElement(p, "keyframe")
        _text(k, "when", int(when))
        _text(k, "value", f"{float(value):.6f}")


AUDIO_LAYOUTS = ("pair", "single")


def pair_track(side: int) -> dict:
    """The attributes of one half of a stereo track, in Premiere's own order, less its timeline-view attributes
    (TL.SQTrack*, MZ.TrackTargeted) and its panner's start keyframe."""
    return {"PannerCurrentValue": "0.5", "PannerIsInverted": "true", "PannerName": "Balance", "currentExplodedTrackIndex": str(side),
            "totalExplodedTrackCount": "2", "premiereTrackType": "Stereo"}


def _outputs(parent) -> None:
    """Two output channels, one per side, as Premiere writes them."""
    o = ET.SubElement(parent, "outputs")
    for n in (1, 2):
        g = ET.SubElement(o, "group")
        _text(g, "index", n)
        _text(g, "numchannels", 1)
        _text(g, "downmix", 0)
        ch = ET.SubElement(g, "channel")
        _text(ch, "index", n)


def _source(parent, channel: int) -> None:
    st = ET.SubElement(parent, "sourcetrack")
    _text(st, "mediatype", "audio")
    _text(st, "trackindex", channel)


def to_xml(seq: Sequence, root: str, audio_layout: str = "pair") -> str:
    """The sequence as FCP7 XML with every pathurl under `root` (where the package lives on that machine).
    `audio_layout`: "pair" (what ships, see the module's note) or "single" (the older form, for the probe only)."""
    if audio_layout not in AUDIO_LAYOUTS:
        raise ValueError(f"audio_layout is one of {AUDIO_LAYOUTS}, not {audio_layout!r}")
    problems = seq.check()
    if problems:
        raise ValueError("; ".join(problems))
    pair = audio_layout == "pair"
    x = ET.Element("xmeml", version="4")
    se = ET.SubElement(x, "sequence", id="sequence-1")
    _text(se, "name", seq.name)
    _text(se, "duration", seq.frames)
    _rate(se, seq.rate)
    tc = ET.SubElement(se, "timecode")
    _rate(tc, seq.rate)
    _text(tc, "string", "00:00:00:00")
    _text(tc, "frame", 0)
    _text(tc, "displayformat", "NDF")
    media = ET.SubElement(se, "media")
    written: set = set()
    ids = {c.id: f"clipitem-{i + 1}" for i, c in enumerate(seq.clips)}
    # an audio clip's second channel, in the pair layout: its own clipitem, numbered after every other
    ids2 = {c.id: f"clipitem-{len(seq.clips) + i + 1}" for i, c in enumerate(c for c in seq.clips if c.kind == "audio")} if pair else {}
    # place of every clipitem (track index and clip index are 1-based in FCP7 links; in the pair layout a logical audio
    # track t is the written tracks 2t+1 and 2t+2)
    place: dict = {}
    for kind in ("video", "audio"):
        for t in sorted({c.track for c in seq.clips if c.kind == kind}):
            for j, c in enumerate(seq.track_clips(kind, t)):
                if kind == "audio" and pair:
                    place[ids[c.id]] = (kind, 2 * t + 1, j + 1)
                    place[ids2[c.id]] = (kind, 2 * t + 2, j + 1)
                else:
                    place[ids[c.id]] = (kind, t + 1, j + 1)

    def items_of(c) -> list[str]:  # the clipitems one clip is written as
        return [ids[c.id], ids2[c.id]] if c.id in ids2 else [ids[c.id]]
    groups: dict = {}
    for c in seq.clips:
        if c.link:
            groups.setdefault(c.link, []).append(c)

    for kind in ("video", "audio"):
        km = ET.SubElement(media, kind)
        if kind == "video":
            fmt = ET.SubElement(km, "format")
            _vchar(fmt, seq.width, seq.height, seq.rate)
        else:
            _text(km, "numOutputChannels", 2)
            fmt = ET.SubElement(km, "format")
            sc = ET.SubElement(fmt, "samplecharacteristics")
            _text(sc, "depth", 24)
            _text(sc, "samplerate", 48000)
            if pair:
                _outputs(km)
        names = seq.video_tracks if kind == "video" else seq.audio_tracks
        n_tracks = max([c.track + 1 for c in seq.clips if c.kind == kind] + [len(names)])
        sides = (0, 1) if kind == "audio" and pair else (None,)
        for t in range(n_tracks):
            for side in sides:  # one written track, or the two of a stereo pair
                tr = ET.SubElement(km, "track", pair_track(side) if side is not None else {})
                trans = [x for x in seq.transitions if x.track == t] if kind == "video" else []
                for c in seq.track_clips(kind, t):
                    t_in = next((x for x in trans if x.cut == c.tl_in), None)    # a transition into this clip: it starts inside it
                    t_out = next((x for x in trans if x.cut == c.tl_out), None)  # and one out of it
                    if t_in is not None:
                        tr.append(_transition(t_in, seq.rate))
                    f = seq.files[c.file]
                    me = ids2[c.id] if side == 1 else ids[c.id]
                    ci = ET.SubElement(tr, "clipitem", {"id": me, "frameBlend": "FALSE", **({"premiereChannelType": "stereo"} if side is not None else {})})
                    _text(ci, "masterclipid", f"masterclip-{f.id}")
                    _text(ci, "name", c.name)
                    _text(ci, "enabled", "TRUE" if c.enabled else "FALSE")
                    # a clip at a constant speed counts its in, out and this clipitem's own <duration> in its speed-scaled
                    # frames, as FCP7 XML does (the <file> keeps its own duration in source frames): Premiere plays from
                    # source frame in x speed (the second probe of 14 Dec 2026, read from the project Premiere saved), so
                    # the written in is the source frame divided by the speed
                    k = c.speed if kind == "video" and c.speed else None
                    s_in = scaled_frame(c.src_in, k)
                    _text(ci, "duration", f.frames if k is None else int(round(f.frames / k)))
                    _rate(ci, seq.rate)
                    # a clip beside a centred transition gives that cut as -1 and carries the transition's half in extra
                    # source, as Premiere writes it (the probe's xml.transition.dissolve form)
                    _text(ci, "start", -1 if t_in is not None else c.tl_in)
                    _text(ci, "end", -1 if t_out is not None else c.tl_out)
                    _text(ci, "in", s_in - (t_in.frames // 2 if t_in is not None else 0))
                    _text(ci, "out", s_in + c.tl_out - c.tl_in + (t_out.frames // 2 if t_out is not None else 0))
                    if kind == "video":
                        _text(ci, "alphatype", "straight" if f.alpha else "none")
                        _text(ci, "pixelaspectratio", "square")
                        _text(ci, "anamorphic", "FALSE")
                    _file(ci, f, root, seq.rate, written)
                    if side is not None:  # which channel of the file this clipitem plays: 1 and 2 (a one-channel file: 1 on both sides)
                        _source(ci, 1 if f.channels < 2 else side + 1)
                    if kind == "video" and (c.scale is not None or c.motion):
                        _motion(ci, c.scale, c.motion)
                    if kind == "video" and c.opacity is not None:
                        _opacity(ci, c.opacity)
                    if kind == "video" and c.speed is not None:
                        _speed(ci, c.speed)
                    if kind == "audio" and (c.level is not None or c.level_keys):  # on both clipitems of a pair: Premiere folds them into one clip
                        _levels(ci, c.level if c.level is not None else float(c.level_keys[0][1]), c.level_keys)
                    refs = [r for o in (groups[c.link] if c.link else [c]) for r in items_of(o)]  # the group's clipitems, a pair's two included
                    if len(refs) > 1:
                        for r in refs:
                            k2, ti, cj = place[r]
                            lk = ET.SubElement(ci, "link")
                            _text(lk, "linkclipref", r)
                            _text(lk, "mediatype", k2)
                            _text(lk, "trackindex", ti)
                            _text(lk, "clipindex", cj)
                            if k2 == "audio":
                                _text(lk, "groupindex", 1)
                if side is not None:
                    _text(tr, "enabled", "TRUE")
                    _text(tr, "locked", "FALSE")
                    _text(tr, "outputchannelindex", side + 1)
    for fr, name, comment in seq.markers:
        mk = ET.SubElement(se, "marker")
        _text(mk, "comment", comment or "")
        _text(mk, "name", name)
        _text(mk, "in", int(fr))
        _text(mk, "out", -1)
    ET.indent(x, space=" ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(x, encoding="unicode") + "\n"


def _read_keys(p) -> list:
    """[(when, value, bezier)] of a parameter's keyframes; a center's value is (horiz, vert)."""
    out = []
    for k in p.findall("keyframe"):
        v = k.find("value")
        val = (float(v.findtext("horiz")), float(v.findtext("vert"))) if v.find("horiz") is not None else float(v.text)
        out.append((int(k.findtext("when")), val, k.findtext("interpolation/name") == BEZIER_INTERPOLATION))
    return out


def read(text: str) -> dict:
    """Read back what a written XML holds, for the package checks: {name, frames, width, height, clips: [{name,
    kind, track, start, end, in, out, pathurl, enabled, scale, level, links}], markers: [(in, name)]}. `links` and
    the audio clips are counted as Premiere shows them: a stereo pair (B7) is one clip."""
    # our own package XML; Python's expat resolves no external entities and caps entity expansion
    x = ET.fromstring(text.split("<!DOCTYPE xmeml>", 1)[-1] if "<!DOCTYPE" in text else text)  # noqa: S314  # nosec B314
    se = x.find("sequence")
    files = {}
    for fe in se.iter("file"):
        if fe.find("pathurl") is not None:
            files[fe.get("id")] = fe.findtext("pathurl")
    out = {"name": se.findtext("name"), "frames": int(se.findtext("duration")),
           "width": int(se.find("media/video/format/samplecharacteristics/width").text),
           "height": int(se.find("media/video/format/samplecharacteristics/height").text), "clips": [], "markers": []}
    atracks = se.find("media/audio").findall("track") if se.find("media/audio") is not None else []
    firsts = [tr for tr in atracks if tr.get("currentExplodedTrackIndex") != "1"]
    paired = [tr.get("totalExplodedTrackCount") == "2" for tr in atracks]
    out["audio_layout"] = "none" if not atracks else "pair" if all(paired) else "single" if not any(paired) else "mixed"
    seconds = {}  # a first track's clipitems -> the channel each of its partner clipitems plays (the pair's second half)
    logical: dict = {}  # clipitem id -> the clip it is part of: a pair's second half counts as its first
    for i, tr in enumerate(atracks):
        if tr.get("currentExplodedTrackIndex") == "1" and i > 0:
            for a, b in zip(atracks[i - 1].findall("clipitem"), tr.findall("clipitem"), strict=False):
                if (a.findtext("start"), a.findtext("end"), a.findtext("in")) == (b.findtext("start"), b.findtext("end"), b.findtext("in")):
                    seconds[id(a)] = b.findtext("sourcetrack/trackindex")
                    logical[b.get("id")] = a.get("id")

    def links(ci) -> int:
        """The clips this one is linked with, itself included, as Premiere shows them once it folds the pairs (0 when
        it is linked with nothing else): a shot and its dialogue are 2, whether the dialogue is one clipitem or a pair."""
        n = len({logical.get(r, r) for r in (k.findtext("linkclipref") for k in ci.findall("link"))})
        return n if n > 1 else 0
    out["transitions"] = []
    for kind in ("video", "audio"):
        tracks = se.find(f"media/{kind}").findall("track") if kind == "video" else firsts
        for t, tr in enumerate(tracks):
            items = list(tr)
            for ci in items:
                if ci.tag == "transitionitem":
                    a, b = int(ci.findtext("start")), int(ci.findtext("end"))
                    col = next((p.find("value") for p in ci.iter("parameter") if p.findtext("parameterid") == "color"), None)
                    out["transitions"].append({"track": t, "cut": (a + b) // 2, "frames": b - a, "name": ci.findtext("effect/name"),
                                               **({"color": [int(col.findtext(k)) for k in ("red", "green", "blue")]} if col is not None else {})})
            for n, ci in enumerate(items):
                if ci.tag != "clipitem":
                    continue
                fid = ci.find("file").get("id")
                start, end, cin, cout = (int(ci.findtext(k)) for k in ("start", "end", "in", "out"))
                before = items[n - 1] if n and items[n - 1].tag == "transitionitem" else None
                after = items[n + 1] if n + 1 < len(items) and items[n + 1].tag == "transitionitem" else None
                if start == -1 and before is not None:  # the clip starts at the transition's centre; its extra source is the transition's half
                    a, b = int(before.findtext("start")), int(before.findtext("end"))
                    start, cin = (a + b) // 2, cin + (b - a) // 2
                if end == -1 and after is not None:
                    a, b = int(after.findtext("start")), int(after.findtext("end"))
                    end, cout = (a + b) // 2, cout - (b - a) // 2
                sc = next((p.findtext("value") for p in ci.iter("parameter") if p.findtext("parameterid") == "scale"), None)
                lp = next((p for p in ci.iter("parameter") if p.findtext("parameterid") == "level"), None)
                lv = lp.findtext("value") if lp is not None else None
                lk = [(int(k.findtext("when")), float(k.findtext("value"))) for k in lp.findall("keyframe")] if lp is not None else []
                params = {p.findtext("parameterid"): p for p in ci.iter("parameter")}
                motion = {k: _read_keys(params[k]) for k in ("scale", "center", "rotation", "opacity") if k in params and params[k].find("keyframe") is not None}
                spd = params.get("speed")
                out["clips"].append({"name": ci.findtext("name"), "kind": kind, "track": t, "start": start,
                                     "end": end, "in": cin, "out": cout,
                                     **({"keys": motion} if motion else {}), **({"speed": (sp := float(spd.findtext("value")) / 100), "src_in": cin * sp, "src_out": cout * sp} if spd is not None else {}),
                                     "pathurl": files[fid], "enabled": ci.findtext("enabled") != "FALSE",
                                     "scale": float(sc) if sc else None, "level": float(lv) if lv else None, "level_keys": lk,
                                     "links": links(ci),
                                     **({"channels": [x for x in (ci.findtext("sourcetrack/trackindex"), seconds.get(id(ci))) if x]} if kind == "audio" else {})})
    out["markers"] = [(int(m.findtext("in")), m.findtext("name")) for m in se.findall("marker")]
    return out
