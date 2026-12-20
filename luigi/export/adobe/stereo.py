"""B7: does a stereo file placed by FCP7 XML play in stereo in Premiere? A part of the probe (probe.Probe.run).

Why: the live check of 11 Dec 2026 showed that the form Luigi writes (one clip per stereo file, no channel element)
plays the file's left channel only, centre panned 3 dB down, on both sides. This probe tries several ways of writing
a stereo file and records, per way, what comes out of Premiere's own export: one row each on the tested list.

The test files have different sound on each side, so nothing has to be judged by ear:

  probe_lr.wav      left: 520 Hz at -6 dB        right: 1250 Hz at -12 dB
  probe_lonly.wav   left: 830 Hz at -6 dB        right: silence
  probe_mono.wav    one channel: 980 Hz at -6 dB

(Tones the probe's other media do not carry: its picture clips hold 440 and 660 Hz, its music 220 Hz.)

A form passes when each tone comes out of its own side at the file's level and is absent from the other side. The
one-channel file passes when its tone comes out of both sides at the file's level.

The writer's own rows (B7 step two): `writer` is the XML Luigi's writer makes (fcp7.to_xml, as it ships), not a copy
of it, so its row proves what packages are made with; `writer_keys` is that XML with level keys on both clipitems of
the pair; `writer_mono` places the one-channel file the way the writer does. In all three the left/right clip is
linked to its shot, as a package's dialogue is (the picture's clipitem then links to both halves of the pair), and
their rows fail when Premiere shows the two unlinked. The earlier forms are made from the
writer's older layout (`audio_layout="single"`, byte for byte what it wrote before B7), so their rows stay comparable.

Everything sent to Premiere goes through the probe's guarded `call`, into the probe's own scratch project. New
scripts here: one read (LAYOUT) and two that make something: NATIVE (a sequence in the scratch project, from the test
file) and XML_OUT (Premiere's own FCP7 XML of that sequence, written into the probe's folder and nowhere else).

Premiere's own sequence is exported first, as the control: if it does not come out in stereo, the measure itself is
in doubt, and no form is recorded as a fail on it (each is an error, saying why).
"""
from __future__ import annotations

import copy
import datetime
import wave
import xml.etree.ElementTree as ET  # noqa: S405  # nosec B405: the probe's own XML, and Premiere's export of the probe's own sequence
from pathlib import Path

import numpy as np

from .. import fcp7 as X
from . import bridge as B
from . import jsx as J

SR = 48000
L_HZ, R_HZ, LONLY_HZ, MONO_HZ = 520, 1250, 830, 980
L_GAIN, R_GAIN = 0.5, 0.25          # the tones' peak levels in the test files
TOL_DB = 1.0                        # how far a tone in the export may sit from its level in the file
SEPARATION_DB = 30.0                # how far below its own side a tone must be on the other side
SILENT_DB = -50.0                   # under this on both sides: no sound arrived at all
EDGE_S = 0.5                        # seconds left out at each end of a clip when its tones are read (priming, fades)

# form -> (row, what the row says). The order is the order they are imported in.
FORMS = {
    "single": "xml.audio.stereo.single_clip",
    "sourcetrack": "xml.audio.stereo.sourcetrack_only",
    "tracktype": "xml.audio.stereo.track_type_only",
    "pair": "xml.audio.stereo.track_pair",
    "monopair": "xml.audio.stereo.mono_pair_panned",
    "writer": "xml.audio.stereo.writer",
}
KEYED = {"pair_keys": ("pair", "xml.audio.stereo.track_pair.level_keys"), "monopair_keys": ("monopair", "xml.audio.stereo.mono_pair_panned.level_keys"),
         "writer_keys": ("writer", "xml.audio.stereo.writer.level_keys")}
MONO = {"writer_mono": "xml.audio.stereo.writer.mono_file"}
NATIVE_ROW = "xml.audio.stereo.premiere_form"
ROWS = tuple(FORMS.values()) + tuple(r for _f, r in KEYED.values()) + tuple(MONO.values()) + (NATIVE_ROW,)
TONES = {"lr": (L_HZ, R_HZ), "lonly": (LONLY_HZ,), "mono": (MONO_HZ,)}  # the tones read in each clip's window
KEY_GAINS = (0.5, 0.25)             # the level keys of the keyed forms, as the XML's gains, at frames 0 and 60


# ---------------------------------------------------------------- the test files (pure: no Premiere, no ffmpeg)
def _wav(path: Path, *channels: np.ndarray) -> None:
    pcm = np.round(np.stack(channels, axis=1) * (2 ** 23 - 1)).astype("<i4")
    b = np.frombuffer(pcm.tobytes(), dtype=np.uint8).reshape(-1, 4)[:, :3].tobytes()  # 24 bit little endian
    with wave.open(str(path), "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(b)


def make_media(work: Path, frames: int, fps: int) -> dict:
    m = work / "media"
    m.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(frames / fps * SR)) / SR
    out = {"lr": m / "probe_lr.wav", "lonly": m / "probe_lonly.wav", "mono": m / "probe_mono.wav"}
    if not out["lr"].is_file():
        _wav(out["lr"], L_GAIN * np.sin(2 * np.pi * L_HZ * t), R_GAIN * np.sin(2 * np.pi * R_HZ * t))
    if not out["lonly"].is_file():
        _wav(out["lonly"], L_GAIN * np.sin(2 * np.pi * LONLY_HZ * t), np.zeros(len(t)))
    if not out["mono"].is_file():
        _wav(out["mono"], L_GAIN * np.sin(2 * np.pi * MONO_HZ * t))
    return out


# ---------------------------------------------------------------- the XML forms (pure)
def sequence(name: str, frames: int, fps: int, media_frames: int, keyed: bool = False, mono: bool = False, linked: bool = False) -> X.Sequence:
    """One shot on V1 (so the export has a picture) and, on A1, the left/right file for the first half and the
    left-only file for the second half (`mono`: the one-channel file instead). `linked`: the picture is two shots, the
    first linked to the left/right clip, as every package's dialogue is a shot linked to its stereo sound."""
    s = X.Sequence(name, 1080, 1920, f"{fps}/1", frames, video_tracks=["V1 shots"], audio_tracks=["A1 stereo"])
    s.add_file(X.File("a", "media/probe_a.mp4", media_frames, f"{fps}/1", 1080, 1920, has_audio=True))
    s.add_file(X.File("lr", "media/probe_lr.wav", media_frames, has_video=False, has_audio=True))
    if mono:
        s.add_file(X.File("mono", "media/probe_mono.wav", media_frames, has_video=False, has_audio=True, channels=1))
    else:
        s.add_file(X.File("lonly", "media/probe_lonly.wav", media_frames, has_video=False, has_audio=True))
    half = frames // 2
    if linked:
        s.add(X.Clip("shot-a", "probe a", "a", "video", 0, 0, half, 0, scale=100.0, link="g-lr"))
        s.add(X.Clip("shot-a2", "probe a2", "a", "video", 0, half, frames, 0, scale=100.0))
    else:
        s.add(X.Clip("shot-a", "probe a", "a", "video", 0, 0, frames, 0, scale=100.0))
    s.add(X.Clip("lr", "probe lr", "lr", "audio", 0, 0, half, 0, level=KEY_GAINS[0] if keyed else None, link="g-lr" if linked else None))
    s.add(X.Clip("mono", "probe mono", "mono", "audio", 0, half, frames, 0) if mono else X.Clip("lonly", "probe lonly", "lonly", "audio", 0, half, frames, 0))
    return s


def _split(xml: str) -> tuple[str, ET.Element]:
    head, body = xml.split("<!DOCTYPE xmeml>", 1)
    return head + "<!DOCTYPE xmeml>\n", ET.fromstring(body)  # noqa: S314  # nosec B314: see the import


def _join(head: str, x: ET.Element) -> str:
    ET.indent(x, space=" ")
    return head + ET.tostring(x, encoding="unicode") + "\n"


def _audio(x: ET.Element) -> ET.Element:
    return next(x.iter("sequence")).find("media/audio")


def _source(ci: ET.Element, channel: int) -> None:
    """`<sourcetrack>`: which channel of the file this clip plays. Right after `<file>`."""
    st = ET.Element("sourcetrack")
    ET.SubElement(st, "mediatype").text = "audio"
    ET.SubElement(st, "trackindex").text = str(channel)
    ci.insert(list(ci).index(ci.find("file")) + 1, st)


def _pan(ci: ET.Element, pan: int) -> None:
    fl = ET.SubElement(ci, "filter")
    ef = ET.SubElement(fl, "effect")
    for k, v in (("name", "Audio Pan"), ("effectid", "audiopan"), ("effectcategory", "audiopan"), ("effecttype", "audiopan"), ("mediatype", "audio")):
        ET.SubElement(ef, k).text = v
    p = ET.SubElement(ef, "parameter")
    for k, v in (("parameterid", "pan"), ("name", "Pan"), ("valuemin", "-1"), ("valuemax", "1"), ("value", str(pan))):
        ET.SubElement(p, k).text = v


def with_sourcetrack(xml: str) -> str:
    """Today's one clip per file, each carrying `<sourcetrack>` for channel 1 and nothing else new."""
    head, x = _split(xml)
    for ci in _audio(x).iter("clipitem"):
        _source(ci, 1)
    return _join(head, x)


def with_track_type(xml: str) -> str:
    """Today's one clip per file, on a track marked `premiereTrackType="Stereo"` and nothing else new."""
    head, x = _split(xml)
    _audio(x).find("track").set("premiereTrackType", "Stereo")
    return _join(head, x)


def with_pair(xml: str, typed: bool) -> str:
    """Each file as two linked clips on two tracks, channel 1 on the first and channel 2 on the second.
    typed: the tracks are one stereo track written as a pair (the attributes Premiere's own FCP7 export carries), and
    the clips say they are stereo. Not typed: two plain tracks, sent to output 1 and 2, each clip panned hard to its side."""
    head, x = _split(xml)
    au = _audio(x)
    t1 = au.find("track")
    t2 = copy.deepcopy(t1)
    au.insert(list(au).index(t1) + 1, t2)
    for n, tr in enumerate((t1, t2)):
        if typed:
            tr.attrib.update({"PannerCurrentValue": "0.5", "PannerName": "Balance", "currentExplodedTrackIndex": str(n), "totalExplodedTrackCount": "2",
                              "premiereTrackType": "Stereo"})
        for j, ci in enumerate(tr.findall("clipitem")):
            base = ci.get("id")
            ci.set("id", f"{base}-{'LR'[n]}")
            if typed:
                ci.set("premiereChannelType", "stereo")
            if n == 1:  # the file is written out once; the second clip of the pair refers to it
                f = ci.find("file")
                fid = f.get("id")
                f.clear()
                f.set("id", fid)
            _source(ci, n + 1)
            if not typed:
                _pan(ci, (-1, 1)[n])
            for m in (0, 1):
                lk = ET.SubElement(ci, "link")
                for k, v in (("linkclipref", f"{base}-{'LR'[m]}"), ("mediatype", "audio"), ("trackindex", m + 1), ("clipindex", j + 1), ("groupindex", 1)):
                    ET.SubElement(lk, k).text = str(v)
        ET.SubElement(tr, "outputchannelindex").text = str(n + 1)
    return _join(head, x)


def with_level_keys(xml: str) -> str:
    """Level keys (KEY_GAINS at frames 0 and 60) on every clip of the left/right file: on both clips of a pair."""
    head, x = _split(xml)
    for ci in _audio(x).iter("clipitem"):
        if ci.findtext("name") != "probe lr":
            continue
        level = next(p for p in ci.iter("parameter") if p.findtext("parameterid") == "level")
        for when, value in zip((0, 60), KEY_GAINS, strict=True):
            k = ET.SubElement(level, "keyframe")
            ET.SubElement(k, "when").text = str(when)
            ET.SubElement(k, "value").text = f"{value:g}"
    return _join(head, x)


def _older(fn):
    """A form made from the writer's older layout (one clipitem per file on a plain track), changed by `fn`."""
    return lambda seq, root: fn(X.to_xml(seq, root, audio_layout="single"))


# form -> (Sequence, root) -> the XML imported for it
BUILD = {"single": _older(lambda x: x), "sourcetrack": _older(with_sourcetrack), "tracktype": _older(with_track_type),
         "pair": _older(lambda x: with_pair(x, True)), "monopair": _older(lambda x: with_pair(x, False)),
         "writer": X.to_xml,  # what ships
         "pair_keys": _older(lambda x: with_level_keys(with_pair(x, True))), "monopair_keys": _older(lambda x: with_level_keys(with_pair(x, False))),
         "writer_keys": lambda seq, root: with_level_keys(X.to_xml(seq, root)),
         "writer_mono": X.to_xml}
WRITER = ("writer", "writer_keys", "writer_mono")  # the forms made as packages are: the left/right clip linked to its shot


def seq_name(form: str) -> str:
    return f"luigi_probe_st_{form}"


def form_xml(form: str, frames: int, fps: int, media_frames: int, root: str) -> str:
    return BUILD[form](sequence(seq_name(form), frames, fps, media_frames, keyed=form in KEYED, mono=form in MONO, linked=form in WRITER), root)


def write_xmls(work: Path, frames: int, fps: int, media_frames: int) -> dict[str, Path]:
    out = {}
    (work / "xml").mkdir(parents=True, exist_ok=True)
    for form in BUILD:
        p = work / "xml" / f"{seq_name(form)}.xml"
        p.write_text(form_xml(form, frames, fps, media_frames, str(work.resolve())), encoding="utf-8")
        out[form] = p
    return out


def _shape(el: ET.Element, depth: int = 4) -> dict:
    """An element as plain data (tag, attributes, text, children), `depth` levels down, at most 40 children each."""
    out: dict = {"tag": el.tag}
    if el.attrib:
        out["attributes"] = dict(el.attrib)
    if (el.text or "").strip():
        out["text"] = el.text.strip()[:80]
    kids = list(el)
    if kids and depth > 0:
        out["children"] = [_shape(k, depth - 1) for k in kids[:40]]
    elif kids:
        out["children_tags"] = sorted({k.tag for k in kids})
    return out


def describe_audio(xml: str) -> dict:
    """What an FCP7 XML says about its sequence's audio: the elements and attributes that place a stereo file.
    Used on the XML Premiere itself writes, so the record shows the form to copy. Never raises."""
    try:
        _head, x = _split(xml) if "<!DOCTYPE xmeml>" in xml else ("", ET.fromstring(xml))  # noqa: S314  # nosec B314: see the import
        au = _audio(x)
        out = {"numOutputChannels": au.findtext("numOutputChannels"), "audio_attributes": dict(au.attrib), "tracks": [],
               # everything in <audio> but its tracks: <outputs> (one <group> per output channel) and <format> among them
               "audio_children": [_shape(c) for c in au if c.tag != "track"]}
        for tr in au.findall("track"):
            out["tracks"].append({"attributes": dict(tr.attrib), "outputchannelindex": tr.findtext("outputchannelindex"),
                                  "children": sorted({c.tag for c in tr}),
                                  "clips": [{"name": ci.findtext("name"), "attributes": {k: v for k, v in ci.attrib.items() if k != "id"},
                                             "sourcetrack": ci.findtext("sourcetrack/trackindex"), "links": len(ci.findall("link")),
                                             "children": [c.tag for c in ci], "filters": [f.findtext("effect/name") for f in ci.findall("filter")]}
                                            for ci in tr.findall("clipitem")]})
        return out
    except Exception as e:  # noqa: BLE001  whatever Premiere wrote, the probe records that it could not be read
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def renamed(xml: str, old: str, new: str) -> str | None:
    """Premiere's XML with its sequence given another name, so that importing it back makes a sequence the probe can
    tell from the one it was exported from. None when the name is not there exactly once as a sequence's name."""
    tag = f"<name>{old}</name>"
    return xml.replace(tag, f"<name>{new}</name>") if xml.count(tag) == 1 else None


# ---------------------------------------------------------------- measuring an export (no Premiere)
def decode(path: Path) -> np.ndarray:
    from ...media import ffmpeg
    from ...safety import media_arg

    r = ffmpeg.run(["-loglevel", "error", "-i", media_arg(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], timeout=300)
    return np.frombuffer(r.stdout, dtype="<f4").reshape(-1, 2)


def tone_db(x: np.ndarray, hz: float) -> float:
    """The level of one tone in one channel, in dB against full scale (-99 when there are no samples)."""
    if not len(x):
        return -99.0
    t = np.arange(len(x)) / SR
    a = 2 * abs(np.mean(x * np.exp(-2j * np.pi * hz * t)))
    return round(J.db_from_gain(max(float(a), 10 ** (-99 / 20))), 2)


def windows(frames: int, fps: int, second: str = "lonly") -> dict:
    """Where each clip's tones are read, in seconds of the export: inside each half of the sequence, EDGE_S in.
    `second`: the clip in the second half ("lonly", or "mono" in the one-channel form)."""
    half, end = frames // 2 / fps, frames / fps
    if half - 2 * EDGE_S < 1.0:  # measure() reads at least a second per clip
        raise ValueError(f"a {end:g} s sequence is too short to read: each half needs at least {1.0 + 2 * EDGE_S:g} s")
    return {"lr": (EDGE_S, half - EDGE_S), second: (half + EDGE_S, end - EDGE_S)}


def measure(x: np.ndarray, wins: dict) -> dict:
    """Each tone's level on each side of an export, per clip window. `x` is (n, 2) at 48 kHz."""
    out = {"seconds": round(len(x) / SR, 3)}
    for name, (a, b) in wins.items():
        w = x[int(a * SR):int(b * SR)]
        tones = TONES[name]
        out[name] = {side: {str(hz): tone_db(w[:, ch], hz) for hz in tones} for ch, side in enumerate(("left", "right"))} if len(w) >= SR else None
    return out


def judge(m: dict, lonly: bool = True) -> dict:
    """pass: each tone comes out of its own side at the file's level and is absent from the other. Otherwise fail,
    saying what came out. `lonly`: the export also holds the left-only file (the native sequence does not)."""
    want_l, want_r = J.db_from_gain(L_GAIN), J.db_from_gain(R_GAIN)
    lr = m.get("lr")
    if not lr:
        return {"status": "fail", "detail": f"the export is {m.get('seconds')} s long: too short to hold the test clip", "measured": m}
    l_own, l_other, r_other, r_own = lr["left"][str(L_HZ)], lr["left"][str(R_HZ)], lr["right"][str(L_HZ)], lr["right"][str(R_HZ)]
    said = (f"left out: {L_HZ} Hz {l_own:.1f}, {R_HZ} Hz {l_other:.1f} dB; right out: {L_HZ} Hz {r_other:.1f}, {R_HZ} Hz {r_own:.1f} dB "
            f"(file: {L_HZ} Hz {want_l:.1f} left only, {R_HZ} Hz {want_r:.1f} right only)")
    if max(l_own, l_other, r_other, r_own) < SILENT_DB:
        return {"status": "fail", "detail": "no sound in the export: the audio clips did not arrive. " + said, "measured": m, "heard": "nothing"}
    apart = l_other <= r_own - SEPARATION_DB and r_other <= l_own - SEPARATION_DB
    ok = abs(l_own - want_l) <= TOL_DB and abs(r_own - want_r) <= TOL_DB and apart
    heard = "stereo" if ok else _heard(l_own, l_other, r_other, r_own, want_l, want_r, apart)
    extra = ""
    if lonly:
        lo = m.get("lonly")
        if not lo:
            ok, extra = False, "; the export ends before the left-only clip"
        else:
            a, b = lo["left"][str(LONLY_HZ)], lo["right"][str(LONLY_HZ)]
            lo_ok = abs(a - want_l) <= TOL_DB and b <= a - SEPARATION_DB
            if ok and not lo_ok:  # the left/right file is right, the left-only file is not: say which
                heard = (f"stereo for the left/right file, but the left-only file leaks to the right ({b - a:+.1f} dB)" if b > a - SEPARATION_DB
                         else f"stereo for the left/right file, but the left-only file is {a - want_l:+.1f} dB from its level")
            ok = ok and lo_ok
            extra = f"; left-only file: left out {a:.1f} dB, right out {b:.1f} dB"
    return {"status": "pass" if ok else "fail", "detail": (f"{heard}. " if heard != "other" else "") + said + extra, "measured": m, "heard": heard}


def judge_mono(m: dict) -> dict:
    """pass: the one-channel file's tone comes out of both sides at the file's level. Otherwise fail, saying what came out."""
    want = J.db_from_gain(L_GAIN)
    mo = m.get("mono")
    if not mo:
        return {"status": "fail", "detail": f"the export is {m.get('seconds')} s long: it ends before the one-channel clip", "measured": m}
    a, b = mo["left"][str(MONO_HZ)], mo["right"][str(MONO_HZ)]
    said = f"left out {a:.1f} dB, right out {b:.1f} dB (file: {MONO_HZ} Hz {want:.1f} dB, one channel)"
    if max(a, b) < SILENT_DB:
        heard = "nothing"
    elif min(a, b) < SILENT_DB:
        heard = f"on the {'left' if a > b else 'right'} only"
    elif abs(a - want) <= TOL_DB and abs(b - want) <= TOL_DB:
        heard = "both sides at the file's level"
    elif abs(a - b) <= TOL_DB:
        heard = f"both sides, {a - want:+.1f} dB from the file's level"
    else:
        heard = f"both sides, unequal (left {a - want:+.1f}, right {b - want:+.1f} dB from the file)"
    ok = heard == "both sides at the file's level"
    return {"status": "pass" if ok else "fail", "detail": f"{heard}. {said}", "measured": m, "heard": heard}


def _heard(l_own: float, l_other: float, r_other: float, r_own: float, want_l: float, want_r: float, apart: bool) -> str:
    """In words, what came out when it was not the file as it is."""
    quiet = SILENT_DB
    if abs(l_own - r_other) <= 0.5 and abs(l_other - r_own) <= 0.5:  # the same sound on both sides
        return ("the file's left channel only, on both sides" if l_other < quiet else "the file's right channel only, on both sides" if l_own < quiet
                else "both channels summed to mono")
    if l_own < quiet and r_own < quiet and l_other >= quiet and r_other >= quiet:
        return "left and right swapped"
    if r_own < quiet and r_other < quiet and l_own >= quiet:
        return "the right channel missing" + ("" if l_other < quiet else ", with the right channel's sound on the left")
    if l_own < quiet and l_other < quiet and r_own >= quiet:
        return "the left channel missing" + ("" if r_other < quiet else ", with the left channel's sound on the right")
    if apart:
        return f"stereo, at the wrong level (left {l_own - want_l:+.1f} dB, right {r_own - want_r:+.1f} dB from the file)"
    if abs(l_own - want_l) <= TOL_DB and abs(r_own - want_r) <= TOL_DB:
        return f"stereo with crosstalk {max(l_other - r_own, r_other - l_own):.0f} dB"
    return "other"


def judge_keys(audio: list[dict], judge_level) -> dict:
    """Level keys on every clip of the left/right file that arrived. The XML of a pair has two; Premiere may fold a
    pair back into one stereo clip on import, which is as good: one clip or two, every one must carry the keys.
    `audio` is SEQ_DETAIL's list; `judge_level` is the probe's own."""
    clips = [c for c in audio if c.get("name") == "probe lr"]
    if len(clips) not in (1, 2):
        return {"status": "fail", "detail": f"{len(clips)} clips of the left/right file arrived; the XML has 2 (one stereo clip back is also right)", "clips": len(clips)}
    came = "folded into one stereo clip" if len(clips) == 1 else "as two clips"
    each = [judge_level({"found": True, **(c.get("level") or {})}, J.db_from_gain(KEY_GAINS[0]), J.db_from_gain(KEY_GAINS[1])) for c in clips]
    bad = [e for e in each if e["status"] != "pass"]
    return {"status": "fail" if bad else "pass", "clips": len(clips), "came": came,
            "detail": f"the pair arrived {came}; " + ((f"{len(bad)} of {len(clips)} without the keys: " + bad[0]["detail"]) if bad else
                                                      f"{'it carries' if len(clips) == 1 else 'both carry'} the keys: " + each[0]["detail"])}


# ---------------------------------------------------------------- scripts
# A read. What Premiere made of the audio: tracks, their clips, and how each clip's file is mapped.
LAYOUT = r"""
var s=_seq(@seq@);var out={found:!!s,tracks:[]};
if(s){for(var t=0;t<s.audioTracks.numTracks;t++){var tr=s.audioTracks[t];var o={name:null,clips:[]};try{o.name=tr.name;}catch(e){}
 for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];var q={name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),type:null,channels:null,linked:null};
  try{var m=k.projectItem.getAudioChannelMapping;if(m){q.type=m.audioChannelsType;q.channels=m.audioClipsNumber;}}catch(e1){q.error=String(e1);}
  try{var l=k.getLinkedItems();q.linked=l?l.numItems:0;}catch(e2){}
  o.clips.push(q);}out.tracks.push(o);}}
_j(out);"""

# Makes a sequence in the active (scratch) project from the test file, with Premiere's own track layout for it. The
# project item is found by its media path (an XML import may have named it after its clip), and imported from the
# probe's own folder only when no item has that path.
NATIVE = r"""
function _is(c){var m='';try{m=_p(c.getMediaPath());}catch(e){}var t=@tail@;return m.length>=t.length&&m.substring(m.length-t.length)===t;}
var it=_find(app.project.rootItem,_is);var imported=false,s=null,err=null;
if(!it){try{imported=app.project.importFiles([@path@],true,app.project.rootItem,false);}catch(e0){err=String(e0);}it=_find(app.project.rootItem,_is);}
if(it){try{s=app.project.createNewSequenceFromClips(@seq@,[it],app.project.rootItem);}catch(e){err=String(e);}}
_j({item:!!it,imported:imported,made:!!s,name:s?s.name:null,error:err});"""

# Writes Premiere's own FCP7 XML of one sequence to a file. The path is the probe's own, made in Python. The second
# argument, 1, is suppressUI: no dialog.
XML_OUT = r"""
var s=_seq(@seq@);var ok=null,err=null;
if(s){try{ok=s.exportAsFinalCutProXML(@out@,1);}catch(e){err=String(e);}}
_j({found:!!s,ok:ok,error:err});"""


def shot_link(lay: dict) -> str | None:
    """In the writer's forms the left/right clip is linked to its shot. None when Premiere shows it linked, else why
    not. getLinkedItems counts the clip itself (the live run of 14 Dec read 2 on each clip of a linked mono pair and 0
    on a clip linked with nothing), so linked to its shot is 2 or more on every clip of the left/right file."""
    lr = [c for t in (lay or {}).get("tracks") or [] for c in t.get("clips") or [] if c.get("name") == "probe lr"]
    if not lr:
        return "Premiere shows no clip of the left/right file, so its link to the shot could not be read"
    off = [c.get("linked") for c in lr if not isinstance(c.get("linked"), int) or c["linked"] < 2]
    return None if not off else f"the left/right clip is not linked to its shot in Premiere (linked items: {off})"


def with_link(j: dict, lay: dict, form: str) -> dict:
    """A writer form's verdict, failed when the shot and its sound arrived unlinked: a package's dialogue is linked."""
    why = shot_link(lay) if form in WRITER else None
    if why is None or j["status"] not in ("pass", "fail"):
        return j
    return {**j, "status": "fail", "detail": f"{why}; {j['detail']}", "linked": False}


def layout_words(lay: dict) -> str:
    tracks = [t for t in (lay or {}).get("tracks") or [] if t.get("clips")]
    kinds = sorted({f"type {c.get('type')}, {c.get('channels')} channel clips" for t in tracks for c in t["clips"] if c.get("type") is not None})
    return f"Premiere made {sum(len(t['clips']) for t in tracks)} audio clips on {len(tracks)} tracks" + (f" ({'; '.join(kinds)})" if kinds else "")


# ---------------------------------------------------------------- the step
def run(pr, fill, seq_detail: str, judge_level, frames: int, fps: int, media_frames: int, find_preset=None, measure_file=None) -> None:
    """Every stereo row, on the probe `pr` (its guarded `call`, `step` and `put`). `fill` is the probe's snippet filler.
    Every part runs inside one of the probe's steps, the setup too: a full disk or a script that does not answer is
    recorded on these rows and never takes the earlier rows with it."""
    from .. import e1 as E1

    read = measure_file or (lambda p, w: measure(decode(p), w))
    ctx: dict = {}
    wins: dict = {}
    wins_mono: dict = {}

    def setup():
        wins.update(windows(frames, fps))  # a sequence too short to read is recorded on every row, like any setup failure
        wins_mono.update(windows(frames, fps, second="mono"))
        media = make_media(pr.work, media_frames, fps)
        xmls = write_xmls(pr.work, frames, fps, media_frames)
        (pr.work / "stereo").mkdir(parents=True, exist_ok=True)
        (pr.work / "from_premiere").mkdir(parents=True, exist_ok=True)
        ctx.update(preset=(find_preset or E1.find_preset)(), media=media, xmls=xmls, stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    pr.step(list(ROWS), setup, label="the stereo test files")
    if not ctx:
        return  # every stereo row holds what went wrong
    for r in ROWS:  # the setup records none of them; the step marked them not run, and each is recorded below
        pr.results.pop(r, None)

    def arrived(name: str, path: Path) -> bool:
        r = pr.call(J.import_files([str(path)]))
        return name in (r.get("sequences") or [])

    def exported(seq: str, tag: str, lonly: bool = True, mono: bool = False) -> dict:
        if not ctx["preset"]:
            return {"status": "not_run", "detail": "Adobe's H.264 Match Source preset was not found here, so nothing could be exported to measure"}
        out = pr.work / "stereo" / f"{ctx['stamp']}_{tag}.mp4"
        out.unlink(missing_ok=True)  # the probe's own file name: what is measured is what this call made, and Premiere never asks about overwriting
        e = pr.call(J.export(seq, str(out), str(ctx["preset"])))
        if not out.is_file() or out.stat().st_size == 0:
            return {"status": "error", "detail": f"the export did not make a file (exportAsMediaDirect returned {e.get('ok')!r}; {e.get('error')})"}
        return judge_mono(read(out, wins_mono)) if mono else judge(read(out, wins), lonly=lonly)

    def trusted(j: dict) -> dict:
        """A measured result, as recorded: when the control did not come out in stereo it is an error, never a fail or a pass."""
        c = ctx.get("control")
        if j["status"] not in ("pass", "fail") or (c or {}).get("status") == "pass":
            return j
        if c is None:
            return {**j, "status": "error", "detail": f"the control step did not finish (its cause is on {NATIVE_ROW}), so this measure is not trusted: {j['detail']}"}
        why = c.get("heard") or c.get("status")
        return {**j, "status": "error", "detail": f"the control (Premiere's own stereo sequence) came out as {why}, so this measure is not trusted: {j['detail']}"}

    # 1. the control: Premiere's own sequence from the test file, exported and measured
    def control():
        seq = seq_name("native")
        n = pr.call(fill(NATIVE, tail="/media/probe_lr.wav", path=str(ctx["media"]["lr"]), seq=seq))
        if not n.get("made"):
            pr.put(NATIVE_ROW, "error", f"Premiere did not make a sequence from the test file (item found: {n.get('item')}, imported: {n.get('imported')}; {n.get('error')})")
            ctx["control"] = {"status": "error", "heard": "no sequence"}
            return
        ctx["native"], ctx["imported"] = seq, n.get("imported")
        ctx["layout_native"] = pr.call(fill(LAYOUT, seq=seq)).get("tracks")
        try:
            ctx["control"] = exported(seq, "native", lonly=False)
        except (B.BridgeError, B.BridgeUnavailable):
            raise  # the step records it (a timeout stops the run)
        except Exception as e:  # noqa: BLE001  exported, but the file could not be read: the control is not known, and says so
            ctx["control"] = {"status": "error", "heard": "exported but could not be measured", "detail": f"{type(e).__name__}: {e}"[:200]}
    pr.step([NATIVE_ROW], control)
    if "control" in ctx and ctx.get("native"):  # the control is known: the row is recorded in step 4, so the step's own "not run" is taken back
        pr.results.pop(NATIVE_ROW, None)

    # 2. the forms Luigi could write
    for form, row in FORMS.items():
        def one(form=form, row=row):
            if not arrived(seq_name(form), ctx["xmls"][form]):
                pr.put(row, "fail", "the XML did not import as a sequence")
                return
            lay = pr.call(fill(LAYOUT, seq=seq_name(form)))
            j = with_link(trusted(exported(seq_name(form), form)), lay, form)
            pr.put(row, j["status"], f"{j['detail']}. {layout_words(lay)}"[:300], **{k: v for k, v in j.items() if k in ("measured", "heard", "linked")},
                   said=j["detail"], layout=lay.get("tracks"))
        pr.step([row], one)

    # 2b. a one-channel file, as the writer places it
    for form, row in MONO.items():
        def one_channel(form=form, row=row):
            if not arrived(seq_name(form), ctx["xmls"][form]):
                pr.put(row, "fail", "the XML did not import as a sequence")
                return
            lay = pr.call(fill(LAYOUT, seq=seq_name(form)))
            j = with_link(trusted(exported(seq_name(form), form, mono=True)), lay, form)
            pr.put(row, j["status"], f"{j['detail']}. {layout_words(lay)}"[:300], **{k: v for k, v in j.items() if k in ("measured", "heard", "linked")},
                   said=j["detail"], layout=lay.get("tracks"))
        pr.step([row], one_channel)

    # 3. level keys on both clips of each pair (read from the project: no export)
    for form, (_of, row) in KEYED.items():
        def keyed(form=form, row=row):
            if not arrived(seq_name(form), ctx["xmls"][form]):
                pr.put(row, "fail", "the XML did not import as a sequence")
                return
            d = pr.call(fill(seq_detail, seq=seq_name(form)))
            j = judge_keys(d.get("audio") or [], judge_level)
            if form in WRITER:
                j = with_link(j, pr.call(fill(LAYOUT, seq=seq_name(form))), form)
            pr.put(row, j["status"], j["detail"], **{k: j[k] for k in ("clips", "came", "linked") if k in j})
        pr.step([row], keyed)

    # 4. Premiere's own form: its FCP7 XML of the control sequence, imported back and measured
    def native():
        if not ctx.get("native") or "control" not in ctx:
            return  # the control step recorded why
        seq, back, control_ = ctx["native"], seq_name("roundtrip"), ctx["control"]
        xml_path = pr.work / "from_premiere" / f"{ctx['stamp']}_native.xml"
        xml_path.unlink(missing_ok=True)
        w = pr.call(fill(XML_OUT, seq=seq, out=str(xml_path)))
        if not xml_path.is_file():
            pr.put(NATIVE_ROW, "error", f"Premiere wrote no FCP7 XML (exportAsFinalCutProXML returned {w.get('ok')!r}; {w.get('error')}). Its own sequence "
                   f"exported as: {control_.get('heard') or control_['status']}", control=control_.get("heard"), control_measured=control_.get("measured"))
            return
        text = xml_path.read_text(encoding="utf-8", errors="replace")
        form = describe_audio(text)
        again = renamed(text, seq, back)
        if again is None:
            pr.put(NATIVE_ROW, "error", "Premiere's XML does not name the sequence the way the probe expects, so it was not imported back", premiere_xml=form,
                   control=control_.get("heard"))
            return
        back_path = pr.work / "xml" / f"{back}.xml"
        back_path.write_text(again, encoding="utf-8")
        if not arrived(back, back_path):
            pr.put(NATIVE_ROW, "fail", "Premiere's own FCP7 XML did not import back as a sequence", premiere_xml=form, control=control_.get("heard"))
            return
        lay2 = pr.call(fill(LAYOUT, seq=back))
        j = trusted(exported(back, "roundtrip", lonly=False))
        tr = form.get("tracks") or []
        wrote = (f"its XML: {len(tr)} audio tracks, track attributes {sorted({k for t in tr for k in t['attributes']})}, "
                 f"sourcetrack {[c['sourcetrack'] for t in tr for c in t['clips']]}, also in <audio>: {[c['tag'] for c in form.get('audio_children') or []]}"
                 ) if "error" not in form else f"its XML could not be read ({form['error']})"
        head = "control not stereo" if j["status"] == "error" and control_.get("status") != "pass" else f"imported back: {j.get('heard') or j['status']}"
        pr.put(NATIVE_ROW, j["status"], f"{head}; control: {control_.get('heard') or control_['status']}; {wrote}"[:300], said=j["detail"],
               measured=j.get("measured"), heard=j.get("heard"), control=control_.get("heard"), control_measured=control_.get("measured"),
               control_why=control_.get("detail") if control_.get("status") != "pass" else None, imported=ctx.get("imported"),
               premiere_xml=form, layout_native=ctx.get("layout_native"), layout=lay2.get("tracks"))
    pr.step([NATIVE_ROW], native)
    pr.step([], lambda: pr.call(J.SAVE), label="saving after the stereo forms")
