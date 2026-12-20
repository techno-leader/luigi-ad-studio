"""deliver: an edit decision list in, a finished ad out, in the aspect ratios asked for, with the editor's package.

Aspect ratios are rendered only when asked (Ravindra, 27 Nov 2026): `aspects` defaults to ["9:16"]; pass ["9:16", "4:5"]
or others explicitly, and an agent asks the user when the brief does not say.

    run("deliver", {"edl": "edl.json", "v1": "cleo_graded.mov", "v2": "bea_graded.mov", "v3": "pump.mov",
                    "v4": "cleo_4x5.mov"},
        {"name": "my_project", "sound": {"sfx": {"events": [{"at": "cut:2", "kind": "hit"}]}},
         "type": {"emphasis": ["soft"], "titles": [{"text": "Shop now", "start": 9.5, "end": 11.5}]}})

The EDL (JSON): {"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 5.8, "audio": "v1", "label": "hook"}, ...],
"cutaways": [{"clip": "v3", "in": 0.5, "at": 3.2, "dur": 1.4, "label": "macro"}]}. Events play one after another on
V1; cutaways sit on V2 over them (picture only). A clip may differ per aspect: {"9:16": "v1", "4:5": "v4"} (for
instance a `time` reframe to 4:5); otherwise the clip is cover-cropped to the aspect. In and out points snap to frames.

What it does:
1. conforms every clip once per aspect to the sequence size and rate (ProRes 422, its own sound kept): the editor's
   media, and the source of the picture
2. assembles the picture per aspect, and the dialogue from each event's `audio` slot (8 ms fades at every edit)
3. words: the `transcript` input (timeline time), else P1 `transcript` per source clip, mapped through the EDL
4. `sound` on the cut: music (input, or the synthesised placeholder bed), ducking, SFX at the cuts, stems, master
5. `type` per aspect with that aspect's placement (default all_916 for 9:16, meta_feed_45 for 4:5)
6. masters per aspect: H.264 (AAC 320k) and ProRes 422 HQ (PCM 24 bit), loudness measured on each muxed file and
   corrected (gain and limiter ceiling) until every master is within 0.5 LU of -14 LUFS with true peak <= -1 dBTP
7. layers: the captions as ProRes 4444 per aspect, and motion layers (P8.1: `motion` renders in slots m1 to m4,
   placed by `motion` [{"slot": "m1" or {"9:16": "m1", "4:5": "m2"}, "at": seconds, "label"}], burned into the
   masters under the captions and laid on their own track); stems (dialogue, music, sfx)
8. the editable Premiere assembly (E1, B3; luigi/export/e1.py): the originals copied whole (picture untouched, sound
   rewrapped to stereo), proxies for heavy ones, per-shot dialogue cleaned from each whole source, one clip per sound
   effect, caption pages and titles as separate rendered clips, markers per shot; FCP7 XML per aspect and per media
   root in `xml_roots` (where the package will live on each machine), on the originals with the crop as a native
   Scale, and a `_conformed` XML on the conformed copies; plus the timeline in OpenTimelineIO (.otio, relative paths)
   and FCPXML (untested in Final Cut)
9. captions.srt (and captions/<name>_<aspect>.srt for the native caption track), handoff.json (the manifest: every
   asset, file and element with its level, native or rendered, handles and the known limits; `luigi package verify`),
   verification.json (every model and asset with its licence from the registry, loudness per master, safe-zone
   checks, durations, frozen and black frames, the package checks) and a frame strip per master

EDL events and cutaways may carry an `id` (B1's item ids): it becomes the element id in handoff.json and stays the
same across re-exports. `handoff` passes B1's project id, slug, revision, project sha256, job id and policy into the
manifest (B1's `luigi.handoff/1` shape, which handoff.json follows).
`package` (1.9, B7.4): {"music": "keys"} puts the music file itself on A4, switched on, with its level, fades and
ducking as Volume keyframes, and switches the ducked stem off as the reference (default "stem": the ducked stem on,
as before; a looped music or one needing more than +12 dB keeps the stem and says why). {"grades": {slot: {"cube":
path, "state": "baked" or "to_apply"}}} ships each slot's grade file in grade/ and records it, with how each original
is to be read, under `colour` in handoff.json. No grade is applied by script. {"titles": "template"} (B7.2) puts each title in an approved
style (luigi/export/adobe/title_styles.json) on a title templates track as its Motion Graphics template, with a fill plan from the
title's own definition, and keeps the rendered title on its track as the reference; a title stays rendered, and says why, when
its style has no built template or a recorded Premiere table does not prove every row it relies on.

Moves, constant speed and transitions (B7.3; docs/B7_MOTION.md): an event takes `speed` (0.1 to 10, with "audio":
null), `move` ({"keys": [{"at": seconds from the clip's start, "scale", "position": [x, y], "rotation", "opacity",
"ease"}]}) and `transition` ({"kind": "dissolve", "dip_black" or "dip_white", "dur": seconds} into this event); a
cutaway takes a `move`. The master is drawn from them frame by frame. In the package each one is written as
Premiere's own keys, speed or transition where export/adobe/mapping.json and a recorded capability table prove it,
else as a rendered clip in layers/ in its place, with the reason in handoff.json and IMPORT.md.

OpenTimelineIO (Apache-2.0) is optional: without it (Python 3.14 has no wheel yet) the XML step is skipped and said so.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shutil
from pathlib import Path

from ...export import e1 as E1
from ...export import fcp7 as X
from ...export import handoff as HO
from ...export import levelkeys as LK
from ...export import mediainfo as MI
from ...export import moverender as MR
from ...export import moves as MV
from ...export import nativemotion as NM
from ...export import regen_element as RE
from ...export.adobe import capability as CAPS
from ...export.adobe import jsx as J
from ...export.adobe import mapping as MAP
from ...export.fcp7 import fcp7_url  # noqa: F401  (moved to luigi.export.fcp7; kept importable here)
from ...media import audio as A
from ...media import ffmpeg, verify
from ...safety import media_arg
from .. import backends as B
from .. import licences as L
from .. import synth as S
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..videoio import cover
from .sound import master as master_audio
from .typeset import zones

SLOTS = tuple(f"v{i}" for i in range(1, 13))
MOTION_SLOTS = ("m1", "m2", "m3", "m4")
ASPECT_TAG = {"9:16": "9x16", "4:5": "4x5", "1:1": "1x1", "16:9": "16x9"}
DEFAULT_PLACEMENT = {"9:16": "all_916", "4:5": "meta_feed_45"}
ROLES = ("auto", "dialogue", "product", "ambience", "none")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def streams(path: Path) -> dict:
    """Codec names, size, rate, duration and audio format of a file, from ffmpeg's own report."""
    info = ffmpeg.probe(path)
    err = ffmpeg.run(["-i", media_arg(path)], check=False).stderr.decode("utf-8", "replace")
    v = re.search(r"Video: (\w+)(?: \(([^)]*)\))?", err)
    a = re.search(r"Audio: (\w+)[^,]*, (\d+) Hz, ([^,]+), (\w+)", err)
    info["vcodec"] = v.group(1) + (f" ({v.group(2)})" if v and v.group(2) else "") if v else None
    info["acodec"] = f"{a.group(1)} {a.group(2)} Hz {a.group(3)}" if a else None
    pix = re.search(r"Video: [^\n]*?, (yuva?\w+|rgba?\w*|gbrap?\w*)[,(]", err)
    info["pix_fmt"] = pix.group(1) if pix else None
    return info


def shot_words(words: list[dict], a_in: float, a_out: float, at: float) -> list[dict]:
    """A source clip's words that belong to a shot cut from a_in to a_out and placed at `at` on the timeline: a word
    is kept when most of it lies inside the shot (two machines' alignments differ by tens of ms at the edges), and
    its times are clipped to the shot and moved to timeline time."""
    out = []
    for wd in words:
        s0, s1 = float(wd["start"]), float(wd["end"])
        inside = min(s1, a_out) - max(s0, a_in)
        if inside <= 0 or inside < 0.5 * max(s1 - s0, 1e-6):
            continue
        out.append(dict(wd, start=round(at + max(s0, a_in) - a_in, 3), end=round(at + min(s1, a_out) - a_in, 3)))
    return out


# Every delivery is SDR Rec.709 and says so in the stream and in every frame (B6 pilot review, 7 Dec 2026: a cut made
# from HLG phone footage was tagged BT.2020/HLG, and players showed it wrong). The encoder's own tags alone are not
# enough: the frames carry the source's colour tags through the filter graph, and those are what get written.
SDR_TAGS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"


def to_sdr(src) -> str:
    """The filters that bring a source clip to SDR Rec.709 before it is cut in: HLG and PQ are tone-mapped (the same
    chain as ingest's proxies), BT.2020 SDR is converted to the Rec.709 gamut, a BT.601 matrix is converted; Rec.709
    sources pass as they are. Ends with a comma, or ''. A source that needs zscale on an ffmpeg without it stops here,
    as ingest does, rather than being labelled Rec.709 unconverted."""
    from .ingest import has_filter
    from .probe import read

    try:
        info = read(Path(src))
    except Exception:  # noqa: BLE001 (an unreadable clip fails later with its own error)
        return ""
    trc, prim, mat = info.get("transfer", ""), info.get("primaries", ""), info.get("matrix", "")
    rin = "full" if info.get("range") == "pc" else "limited"
    to709 = "zscale=p=bt709,{tm}zscale=t=bt709,format=gbrp16le,scale=out_color_matrix=bt709:out_range=tv,"
    if trc in ("arib-std-b67", "smpte2084") or prim == "bt2020" or mat in ("bt2020nc", "bt2020c"):
        if not has_filter("zscale"):
            raise CapabilityError(f"deliver: {Path(src).name} is {trc or prim or mat} (BT.2020/HDR) and needs ffmpeg with zscale (libzimg) "
                                  "to become SDR Rec.709; set LUIGI_FFMPEG to a full build")
        if trc in ("arib-std-b67", "smpte2084"):
            return (f"zscale=tin={trc}:min=bt2020nc:pin=bt2020:rin={rin}:t=linear:npl=203,format=gbrpf32le,"
                    + to709.format(tm="tonemap=tonemap=hable:desat=0,"))
        tin = trc if trc in ("bt709", "bt2020-10", "bt2020-12", "smpte170m", "bt470bg") else "bt709"
        pin = prim if prim in ("bt2020", "bt709", "smpte170m", "bt470bg", "smpte431", "smpte432") else "bt2020"   # "unknown": the matrix says BT.2020
        mn = "bt2020c" if mat == "bt2020c" else "bt2020nc"
        return f"zscale=tin={tin}:min={mn}:pin={pin}:rin={rin}:t=linear,format=gbrpf32le," + to709.format(tm="")
    if mat in ("bt470bg", "smpte170m") or prim in ("bt470bg", "smpte170m"):
        return f"scale=in_color_matrix=bt601:out_color_matrix=bt709:in_range={'pc' if rin == 'full' else 'tv'}:out_range=tv,"
    return ""


def frames(t: float, fps: float) -> int:
    return int(round(float(t) * fps))


def clip_for(ev: dict, aspect: str) -> str:
    c = ev["clip"]
    return c.get(aspect) or c.get("9:16") or next(iter(c.values())) if isinstance(c, dict) else c


def parse_edl(doc: dict, slots: dict[str, Path], aspects: list[str], fps: float) -> dict:
    evs = doc.get("events") or []
    if not evs:
        raise CapabilityError("deliver: the EDL has no events")
    durs: dict[str, float] = {}

    def dur_of(slot):
        if slot not in slots:
            raise CapabilityError(f"deliver: the EDL uses {slot}, which was not given as an input")
        if slot not in durs:
            durs[slot] = ffmpeg.duration(slots[slot])
        return durs[slot]

    tl, out_ev = 0, []
    for i, e in enumerate(evs):
        if "clip" not in e or "in" not in e or "out" not in e:
            raise CapabilityError(f"deliver: event {i + 1} needs clip, in and out")
        fi, fo = frames(e["in"], fps), frames(e["out"], fps)
        if fo <= fi:
            raise CapabilityError(f"deliver: event {i + 1} ends before it starts")
        for a in aspects:
            s = clip_for(e, a)
            if fo / fps > dur_of(s) + 0.5 / fps:
                raise CapabilityError(f"deliver: event {i + 1} runs past the end of {s} ({dur_of(s):.2f} s)")
        au = e.get("audio", clip_for(e, "9:16"))
        if au:
            dur_of(au)
        role = e.get("role", "auto")
        if role not in ROLES:
            raise CapabilityError(f"deliver: event {i + 1} role must be one of {', '.join(ROLES)}")
        sp = e.get("speed")
        if sp is not None:  # B7.3: a constant speed; the shot then runs (out - in) / speed on the timeline
            if isinstance(sp, bool) or not isinstance(sp, (int, float)) or not 0.1 <= float(sp) <= 10:
                raise CapabilityError(f"deliver: event {i + 1} speed is a number from 0.1 to 10 (0.5 is half speed)")
            if au:
                raise CapabilityError(f"deliver: event {i + 1} has a speed change: give it \"audio\": null (speech at another speed is not offered)")
            sp = float(sp)
        dur = fo - fi if sp is None or sp == 1.0 else max(1, int(round((fo - fi) / sp)))
        ev = {"i": i, "clip": e["clip"], "in_f": fi, "out_f": fo, "tl_f": tl, "dur_f": dur, "audio": au, "label": str(e.get("label") or f"event {i + 1}"),
              "hold": bool(e.get("hold", False)), "role": role, **({"id": str(e["id"])} if e.get("id") else {})}
        if sp is not None and sp != 1.0:
            ev["speed"] = sp
        if e.get("move") is not None:
            ev["move"] = MV.parse(e["move"], dur, fps, f"event {i + 1}")
        if e.get("transition") is not None:
            ev["transition"] = _transition(e["transition"], i, fps)
        out_ev.append(ev)
        tl += dur
    for k, ev in enumerate(out_ev):  # a transition is centred on its cut: both sides need half its length of handle
        t = ev.get("transition")
        if not t:
            continue
        prev, half = out_ev[k - 1], t["frames"] // 2
        if "speed" in ev or "speed" in prev:
            raise CapabilityError(f"deliver: event {k + 1}: a transition beside a speed change is not offered")
        if ev["in_f"] < half or any(prev["out_f"] + half > int(dur_of(clip_for(prev, a)) * fps + 1e-6) for a in aspects):
            raise CapabilityError(f"deliver: event {k + 1}: its {t['frames']}-frame transition needs {half} frames of source before this "
                                  f"event's in and after the previous event's out")
    cuts = []
    for j, c in enumerate(doc.get("cutaways") or []):
        if not {"clip", "in", "at", "dur"} <= set(c):
            raise CapabilityError(f"deliver: cutaway {j + 1} needs clip, in, at and dur")
        if c.get("speed") is not None or c.get("transition") is not None:
            raise CapabilityError(f"deliver: cutaway {j + 1}: speed and transitions are for events; a cutaway takes a move")
        fi, at, d = frames(c["in"], fps), frames(c["at"], fps), frames(c["dur"], fps)
        if d <= 0 or at < 0 or at + d > tl:
            raise CapabilityError(f"deliver: cutaway {j + 1} must sit inside the timeline (0 to {tl / fps:.2f} s)")
        for a in aspects:
            s = clip_for(c, a)
            if (fi + d) / fps > dur_of(s) + 0.5 / fps:
                raise CapabilityError(f"deliver: cutaway {j + 1} runs past the end of {s}")
        cuts.append({"j": j, "clip": c["clip"], "in_f": fi, "tl_f": at, "dur_f": d, "label": str(c.get("label") or f"cutaway {j + 1}"),
                     "hold": bool(c.get("hold", False)), **({"id": str(c["id"])} if c.get("id") else {}),
                     **({"move": MV.parse(c["move"], d, fps, f"cutaway {j + 1}")} if c.get("move") is not None else {})})
    return {"events": out_ev, "cutaways": cuts, "frames": tl}


TRANSITIONS = {"dissolve": "transition.dissolve", "dip_black": "transition.dip_black", "dip_white": "transition.dip_white"}


def _transition(t, i: int, fps: float) -> dict:
    """An event's transition in from the previous event: {"kind": dissolve, dip_black or dip_white, "dur": seconds},
    centred on the cut, an even number of frames (rounded up)."""
    if i == 0:
        raise CapabilityError("deliver: event 1 has no event before it to make a transition from")
    if not isinstance(t, dict) or t.get("kind") not in TRANSITIONS:
        raise CapabilityError(f"deliver: event {i + 1} transition kind is one of {', '.join(TRANSITIONS)} (designed transitions are rendered by "
                              "the transition capability and placed as footage)")
    d = t.get("dur")
    if isinstance(d, bool) or not isinstance(d, (int, float)) or d <= 0:
        raise CapabilityError(f"deliver: event {i + 1} transition dur is seconds above 0")
    n = max(2, int(round(float(d) * fps)))
    return {"kind": t["kind"], "effect": TRANSITIONS[t["kind"]], "frames": n + (n % 2)}


def _motion_recipe(e: dict, fps: float) -> dict:
    """What the master drew for an event or cutaway beyond a plain cut (B7.3): its speed, move and transition in."""
    out: dict = {}
    if e.get("speed"):
        out["speed"], out["dur"] = e["speed"], e["dur_f"] / fps
    if e.get("move"):
        out["move"] = MV.summary(e["move"])
    if e.get("transition"):
        out["transition"] = {"kind": e["transition"]["kind"], "frames": e["transition"]["frames"], "seconds": e["transition"]["frames"] / fps}
    return out


def motion_features(edl: dict) -> bool:
    """Whether the EDL asks for any B7.3 feature (a move, a speed change or a transition)."""
    return any(k in e for e in edl["events"] for k in ("move", "speed", "transition")) or any("move" in c for c in edl["cutaways"])


def declared_holds(edl: dict, fps: float) -> list[tuple[float, float]]:
    """Timeline ranges (seconds) the EDL declares as a hold or still packshot (`"hold": true` on an event or a cutaway):
    a frozen picture there is intended, so the freeze check lets it pass."""
    out = [(e["tl_f"] / fps, (e["tl_f"] + e["dur_f"]) / fps) for e in edl["events"] if e.get("hold")]
    out += [(c["tl_f"] / fps, (c["tl_f"] + c["dur_f"]) / fps) for c in edl["cutaways"] if c.get("hold")]
    return sorted(out)


def sound_roles(edl: dict, fps: float) -> list[dict]:
    """Per-event source roles for sound (dialogue, product, ambience) on timeline time; auto events are left out."""
    return [{"start": round(e["tl_f"] / fps, 4), "end": round((e["tl_f"] + e["dur_f"]) / fps, 4), "role": e["role"]}
            for e in edl["events"] if e.get("role", "auto") != "auto"]


def sized_xml(text: str, adapter: str, w: int, h: int, fps: float, video_only: set[str] | frozenset[str] = frozenset()) -> str:
    """The OTIO adapters leave the frame size out (Premiere would open a 9:16 cut in a 16:9 sequence): put the
    sequence's size, rate and square pixels into the FCP7 sequence format and every video file, and into FCPXML's
    format resource. The FCP7 adapter also declares every file as video and audio; a file whose pathurl is in
    `video_only` (no audio stream) loses its `<audio/>`, or Premiere refuses to relink it ("type (video) does not
    match ... (audio and video)")."""
    tb = int(round(fps))
    if adapter == "fcp_xml":
        if video_only:
            def drop_audio(m: re.Match) -> str:
                blk = m.group(0)
                pu = re.search(r"<pathurl>(.*?)</pathurl>", blk)
                if pu and pu.group(1) in video_only:
                    blk = re.sub(r"\s*<audio/>(\s*</media>)", r"\1", blk, count=1)
                return blk
            text = re.sub(r'<file id="[^"]+">(?:(?!<file id=).)*?</file>', drop_audio, text, flags=re.S)
        sc = (f"<samplecharacteristics><rate><timebase>{tb}</timebase><ntsc>FALSE</ntsc></rate><width>{w}</width><height>{h}</height>"
              "<anamorphic>FALSE</anamorphic><pixelaspectratio>square</pixelaspectratio><fielddominance>none</fielddominance></samplecharacteristics>")
        text = text.replace("<format/>", f"<format>{sc}</format>", 1)
        text = re.sub(r"<media>(\s*)<video/>", lambda m: f"<media>{m.group(1)}<video>{sc}</video>", text)
        text = re.sub(r"<audio/>(\s*)</media>", lambda m: "<audio><samplecharacteristics><depth>24</depth><samplerate>48000</samplerate>"
                      f"</samplecharacteristics><channelcount>2</channelcount></audio>{m.group(1)}</media>", text)
    else:
        text = re.sub(r'<format id="r1" frameDuration="([^"]+)" name=""/>',
                      lambda m: f'<format id="r1" frameDuration="{m.group(1)}" name="FFVideoFormat{h}p{tb}" width="{w}" height="{h}"/>', text, count=1)
    return text


def otio_available() -> bool:
    try:
        import opentimelineio  # noqa: F401
    except ImportError:
        return False
    return True


@register
class Deliver(Capability):
    name = "deliver"
    version = "2.1"
    summary = ("EDL to masters (9:16, 4:5; H.264 and ProRes) and an editable Premiere assembly (E1): originals with handles, per-shot dialogue, "
               "SFX clips, caption pages and titles, FCP7 XML per machine, handoff.json, SRT, verification.json")
    inputs = ("edl",)
    optional = SLOTS + ("music", "transcript", "beats", "ambience", "product") + MOTION_SLOTS   # ambience, product: layers of a designed mix (B6.5)
    defaults = {"name": "ad", "aspects": ["9:16"], "placements": {}, "fps": 30, "type": {}, "sound": {}, "prores": True,
                "xml_roots": {}, "lufs": -14.0, "true_peak": -1.0, "tolerance": 0.5, "upstream": [], "h264_crf": 16, "review_picture": False,
                "motion": [], "handoff": {}, "package": {}}
    backends = (B.LOCAL,)

    def check(self, p):
        if not p["aspects"] or any(a not in ASPECT_TAG for a in p["aspects"]):
            raise CapabilityError(f"deliver: aspects from {', '.join(ASPECT_TAG)}")
        for a in p["aspects"]:
            pl = p["placements"].get(a, DEFAULT_PLACEMENT.get(a))
            if pl not in zones() or zones()[pl]["aspect"] != a:
                raise CapabilityError(f"deliver: placement for {a} must be a {a} placement in safezones.json")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", str(p["name"])):
            raise CapabilityError("deliver: name is 1 to 40 letters, digits, - or _")
        for k in ("placement",):
            if k in p["type"]:
                raise CapabilityError("deliver: set placements per aspect in `placements`, not type.placement")
        if "cuts" in p["sound"]:
            raise CapabilityError("deliver: cuts come from the EDL; do not set sound.cuts")
        for u in p["upstream"]:
            if L.lookup(u) is None:
                raise CapabilityError(f"deliver: upstream model {u!r} is not in licences.json")
        for k, v in p["xml_roots"].items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", k) or not isinstance(v, str) or not v:
                raise CapabilityError("deliver: xml_roots maps a short name to the folder the package will live in")
        if not 12 <= float(p["fps"]) <= 120:
            raise CapabilityError("deliver: fps 12 to 120")
        pk = p["package"]
        if not isinstance(pk, dict) or set(pk) - {"music", "grades", "titles"} or pk.get("music", "stem") not in ("stem", "keys") \
                or pk.get("titles", "rendered") not in ("rendered", "template"):
            raise CapabilityError("deliver: package takes music (stem, or keys: ducking as Volume keyframes on the music file), grades and titles "
                                  "(rendered, or template: a title in an approved style as its Motion Graphics template)")
        for slot, gr in (pk.get("grades") or {}).items() if isinstance(pk.get("grades", {}), dict) else [(None, None)]:
            if slot not in SLOTS or not isinstance(gr, dict) or gr.get("state") not in ("baked", "to_apply") or not str(gr.get("cube", "")).lower().endswith(".cube") \
                    or not Path(gr["cube"]).is_file():
                raise CapabilityError("deliver: package.grades maps a slot to {cube: an existing .cube file, state: baked (already in the slot's picture) or to_apply}")
        if set(p["handoff"]) - {"project_id", "slug", "revision", "project_sha256", "job_id", "policy", "policy_version"}:
            raise CapabilityError("deliver: handoff takes project_id, slug, revision, project_sha256, job_id, policy and policy_version")
        for m in p["motion"]:
            if set(m) - {"slot", "at", "label"} or "slot" not in m:
                raise CapabilityError("deliver: a motion layer is {slot, at, label}")
            slots = m["slot"].values() if isinstance(m["slot"], dict) else [m["slot"]]
            if any(s not in MOTION_SLOTS for s in slots) or float(m.get("at", 0)) < 0:
                raise CapabilityError(f"deliver: motion slot is one of {', '.join(MOTION_SLOTS)} (or a map per aspect), at >= 0")

    def cache_extra(self, params: dict, inputs: dict | None = None) -> dict | None:
        """Keyed music (B7.4), title templates (B7.2) and the moves, speed changes and transitions of B7.3 are written
        natively only where a recorded Premiere table proves their rows, and B7.3 reads the mapping table: a package
        that asks for any of them depends on those files, so their hash is in the cache key, and a changed table makes
        a new package rather than handing back one made under the old table. Title templates also depend on the styles
        data and the built templates: their hash is in the key too. Any other package's key is as it always was."""
        pk = (params or {}).get("package") or {}
        keys, tpl = pk.get("music") == "keys", pk.get("titles") == "template"
        moves = False
        edl = (inputs or {}).get("edl")
        if edl is not None:
            try:
                doc = json.loads(Path(edl).read_text(encoding="utf-8"))
                moves = any(k in e for e in doc.get("events") or [] for k in ("move", "speed", "transition")) or any("move" in c for c in doc.get("cutaways") or [])
            except (OSError, ValueError, AttributeError, TypeError):
                moves = False  # deliver itself reports an EDL it cannot read
        if not (keys or tpl or moves):
            return None
        h = hashlib.sha256()
        for f in sorted(CAPS.DIR.glob("*.json")):
            h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
        out = {"capability_tables": h.hexdigest()[:20]}
        if tpl:
            from ...export.adobe import titles as TT

            out["title_templates"] = TT.store_digest()
        if moves:
            out["mapping"] = hashlib.sha256(MAP.PATH.read_bytes()).hexdigest()[:20]
        return out

    def models(self, backend, params):
        out = ["ffmpeg", "luigi/conform", "asset:client-footage"] + list(params["upstream"])
        if params["motion"]:
            out += ["luigi/motion", "heygen-com/hyperframes"]
        if (params.get("package") or {}).get("titles") == "template" and params["type"].get("titles"):
            out += ["luigi/title-templates"]
        if otio_available():
            out += ["AcademySoftwareFoundation/OpenTimelineIO", "OpenTimelineIO/otio-fcp-adapter", "OpenTimelineIO/otio-fcpx-xml-adapter"]
        return sorted(set(out))

    # ------------------------------------------------------------------ steps
    def execute(self, inputs, params, backend, work):
        from ..contract import run
        from ..workers import cache_root_of

        p = params
        fps = float(p["fps"])
        root = cache_root_of(work)
        slots = {k: v for k, v in inputs.items() if k in SLOTS}
        edl = parse_edl(json.loads(Path(inputs["edl"]).read_text(encoding="utf-8")), slots, p["aspects"], fps)
        T = edl["frames"] / fps
        holds = declared_holds(edl, fps)
        notes: list[str] = []
        subruns: list = []
        pkg = work / "package"
        (pkg / "media").mkdir(parents=True)
        (pkg / "layers").mkdir()
        (pkg / "stems").mkdir()
        (pkg / "xml").mkdir()
        mdir = work / "masters"
        mdir.mkdir()
        tmp = work / "_tmp"
        tmp.mkdir()

        # 1. conform media per aspect (each clip slot used in that aspect, once)
        media: dict[tuple[str, str], Path] = {}
        sizes = {}
        for a in p["aspects"]:
            pl = p["placements"].get(a, DEFAULT_PLACEMENT[a])
            w, h = zones()[pl]["size"]
            sizes[a] = (w, h, pl)
            used = {clip_for(e, a) for e in edl["events"]} | {clip_for(c, a) for c in edl["cutaways"]}
            for s in sorted(used):
                label = next((e["label"] for e in edl["events"] if clip_for(e, a) == s), None) or next(c["label"] for c in edl["cutaways"] if clip_for(c, a) == s)
                safe = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()[:24] or s
                out = pkg / "media" / f"{s}_{safe}_{ASPECT_TAG[a]}.mov"
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(slots[s]), "-vf", f"fps={fps:g},{to_sdr(slots[s])}{cover(w, h)},setsar=1,{SDR_TAGS},format=yuv422p10le",
                            "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "prores_ks", "-profile:v", "2", "-vendor", "apl0",
                            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                            "-c:a", "pcm_s24le", "-ar", "48000", "-ac", "2", media_arg(out)])
                media[(a, s)] = out
        e1 = E1.E1(pkg, p["name"], fps, edl["frames"], p["aspects"], sizes, ASPECT_TAG)
        used_all = {clip_for(e, a) for e in edl["events"] for a in p["aspects"]} | {clip_for(c, a) for c in edl["cutaways"] for a in p["aspects"]}
        e1.originals(slots, used_all)
        for (a, s), f in media.items():
            e1.conformed(a, s, f)

        # 2. picture per aspect; dialogue once
        pictures = {}
        for a in p["aspects"]:
            out_pic = tmp / f"picture_{ASPECT_TAG[a]}.mov"
            if motion_features(edl):  # B7.3: moves, speed and transitions drawn the way Premiere draws the native form
                MR.render(MR.Reference(edl, a, media, fps, *sizes[a][:2], clip_for), out_pic, 0, edl["frames"])
                pictures[a] = out_pic
            else:
                pictures[a] = self._assemble(edl, a, media, fps, out_pic)
        dlg = self._dialogue(edl, slots, fps, tmp / "dialogue_src.wav")
        a0 = p["aspects"][0]
        cut = tmp / "cut.mov"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(pictures[a0]), "-i", media_arg(dlg), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "pcm_s24le", media_arg(cut)])

        # 3. words in timeline time
        if "transcript" in inputs:
            words_path = inputs["transcript"]
        else:
            words = []
            for e in edl["events"]:
                if not e["audio"]:
                    continue
                tr = run("transcript", {"src": slots[e["audio"]]}, {}, cache_root=root)
                subruns.append(("transcript", tr))
                words += shot_words(json.loads(Path(tr.files["transcript"]).read_text(encoding="utf-8")).get("words", []),
                                    e["in_f"] / fps, e["out_f"] / fps, e["tl_f"] / fps)
            words_path = tmp / "transcript_timeline.json"
            words_path.write_text(json.dumps({"words": words, "source": "P1 transcript per clip, mapped through the EDL"}, indent=1), encoding="utf-8")
        shutil.copy(words_path, pkg / "words.json")

        # 4. sound
        cuts_s = sorted({e["tl_f"] / fps for e in edl["events"][1:]} | {c["tl_f"] / fps for c in edl["cutaways"]}
                        | {(c["tl_f"] + c["dur_f"]) / fps for c in edl["cutaways"] if c["tl_f"] + c["dur_f"] < edl["frames"]})
        sp = dict(p["sound"], cuts=[round(c, 4) for c in cuts_s], lufs=p["lufs"], true_peak=p["true_peak"], end=round(T, 4))
        if sound_roles(edl, fps) and "roles" not in p["sound"]:
            sp["roles"] = sound_roles(edl, fps)  # P7: the EDL's per-event source roles
        s_in = {"src": cut, "transcript": words_path}
        for k in ("music", "beats", "ambience", "product"):
            if k in inputs:
                s_in[k] = inputs[k]
        snd = run("sound", s_in, sp, cache_root=root)
        subruns.append(("sound", snd))
        for k in ("dialogue", "music", "sfx"):
            shutil.copy(snd.files[f"stem_{k}"], pkg / "stems" / f"{p['name']}_{k}.wav")
        for k in ("ambience", "product"):            # the room tone and the b-roll's own sound, each on its own: PARTS of the sfx stem,
            if k in inputs and f"stem_{k}" in snd.files:   # kept apart so dialogue + music + sfx stays the mix (a sum of every file would count them twice)
                (pkg / "stems" / "parts_of_sfx").mkdir(exist_ok=True)
                shutil.copy(snd.files[f"stem_{k}"], pkg / "stems" / "parts_of_sfx" / f"{p['name']}_{k}.wav")
        shutil.copy(snd.files["plot"], work / "mix.png")
        from ..registry import get as _get
        from .sound import role_chains

        sj0 = json.loads(Path(snd.files["report"]).read_text(encoding="utf-8"))
        e1.sfx_clips(sj0, Path(snd.files["stem_sfx"]).parent)
        e1.dialogue(edl, slots, role_chains(_get("sound").validate({k: v for k, v in sp.items() if k in ("highpass", "compress")})),
                    sj0["roles"]["src"] if sj0["roles"]["src"] in ("dialogue", "product", "ambience") else "dialogue",
                    {k: Path(snd.files[f"stem_{k}"]) for k in ("dialogue", "product", "ambience") if f"stem_{k}" in snd.files})
        if "music" in inputs:
            (pkg / "music").mkdir(exist_ok=True)
            e1.music_src = pkg / "music" / Path(inputs["music"]).name
            shutil.copy(inputs["music"], e1.music_src)
            mi = MI.info(e1.music_src)
            if E1.needs_two_channel(mi):  # B7: the XML places only plain two-channel files; the original stays as given
                rel = f"music/derived/{e1.music_src.stem}_2ch.wav"
                (pkg / "music" / "derived").mkdir(exist_ok=True)
                e1.derived[rel] = {"params": E1.two_channel(e1.music_src, pkg / rel, mi), "from": f"music/{e1.music_src.name}"}
                e1.music_play = pkg / rel
            if p["package"].get("music") == "keys":
                # B7.4: the ducking as Volume keyframes on the music file itself. Only when that is the same sound as the
                # stem: not looped, and no gain above what a clip's level can hold; otherwise the stem stays, and says why
                mk = sj0.get("music_gain") or {}
                stem = "music as level keys was asked for, but the ducked stem is used: "
                if not mk.get("gain"):
                    e1.notes.append(stem + str(mk.get("why") or "the mix reported no gain curve for the music"))
                else:
                    ft = LK.fit(mk["gain"], float(mk["step"]), fps, edl["frames"])
                    top = max((g for _f, g in ft["keys"]), default=0.0)
                    if top > X.LEVEL_MAX:
                        e1.notes.append(stem + f"the music needs {J.db_from_gain(top):+.1f} dB, more than a clip's level holds ({X.LEVEL_MAX_DB:+.0f} dB)")
                    elif not ft["ok"]:
                        e1.notes.append(stem + ft["why"])
                    elif E1.unproven_rows(E1.keyed_music_rows(int(round(float(mk.get("source_start", 0.0)) * fps)))):
                        # keys only where a recorded Premiere proves every row they rely on; otherwise the package opens
                        # with the stem on (A2) and the music file off and unkeyed (A4), and says so
                        miss = E1.unproven_rows(E1.keyed_music_rows(int(round(float(mk.get("source_start", 0.0)) * fps))))
                        e1.notes.append(stem + f"no recorded Premiere proves {', '.join(miss)} (luigi premiere capabilities)")
                    else:
                        start = float(mk.get("source_start", 0.0))
                        s0 = int(round(start * fps))
                        e1.music_keys = {"src_in": s0, "keys": [(s0 + f, g) for f, g in ft["keys"]], "fit": {k: ft[k] for k in ("worst_db", "worst_at_s", "brief", "rules")},
                                         "start_offset_ms": round((s0 / fps - start) * 1000, 2)}
                        if abs(e1.music_keys["start_offset_ms"]) >= 0.05:
                            e1.notes.append(f"the music starts {abs(e1.music_keys['start_offset_ms']):.1f} ms off a frame in its file: the keyed music clip plays that much "
                                            f"{'later' if e1.music_keys['start_offset_ms'] > 0 else 'earlier'} in the song than the stem (under half a frame)")

        # 5. type per aspect
        types, regen = {}, {}
        title_layers, cap_jsons = {}, {}
        for a in p["aspects"]:
            tp = dict(p["type"], placement=sizes[a][2], fps=fps, burn=False,
                      breaks=sorted(set(p["type"].get("breaks", [])) | {round(e["tl_f"] / fps, 4) for e in edl["events"][1:]}))
            ty = run("type", {"src": pictures[a], "transcript": words_path}, tp, cache_root=root)
            subruns.append((f"type {a}", ty))
            types[a] = ty
            shutil.copy(ty.files["overlay"], pkg / "layers" / f"{p['name']}_captions_{ASPECT_TAG[a]}_4444.mov")
            (pkg / "captions").mkdir(exist_ok=True)
            shutil.copy(ty.files["srt"], pkg / "captions" / f"{p['name']}_{ASPECT_TAG[a]}.srt")
            # E1: caption pages and titles as separate clips (B3); with no titles the layer above is captions only
            cap_file, cap_json = pkg / "layers" / f"{p['name']}_captions_{ASPECT_TAG[a]}_4444.mov", ty.files["captions"]
            if p["type"].get("titles"):
                tc = run("type", {"src": pictures[a], "transcript": words_path}, dict(tp, titles=[]), cache_root=root)
                subruns.append((f"type {a} caption pages", tc))
                cap_file = pkg / "layers" / f"{p['name']}_caption_pages_{ASPECT_TAG[a]}_4444.mov"
                shutil.copy(tc.files["overlay"], cap_file)
                cap_json = tc.files["captions"]
                no_words = tmp / "no_words.json"
                no_words.write_text(json.dumps({"words": []}), encoding="utf-8")
                tt = run("type", {"src": pictures[a], "transcript": no_words}, tp, cache_root=root)
                subruns.append((f"type {a} titles", tt))
                tfile = pkg / "layers" / f"{p['name']}_titles_{ASPECT_TAG[a]}_4444.mov"
                shutil.copy(tt.files["overlay"], tfile)
                e1.title_clips(a, tfile, p["type"]["titles"])
                title_layers[a] = tfile
                if p["package"].get("titles") == "template":
                    self._title_templates(e1, a, tt.files["captions"], tp, sizes[a], pkg)
            cap_jsons[a] = cap_json
            e1.caption_pages(a, cap_file, json.loads(Path(cap_json).read_text(encoding="utf-8")))
            regen[a] = {"type": dict(tp, titles=[]), "picture": f"../masters/{p['name']}_{ASPECT_TAG[a]}_h264.mp4"}
        motion = self._motion_layers(inputs, p, sizes, fps, T, pkg)
        shutil.copy(types[a0].files["srt"], work / f"{p['name']}.srt")
        shutil.copy(types[a0].files["srt"], pkg / f"{p['name']}.srt")

        # 6. masters, loudness on every muxed file
        mix = Path(snd.files["mix"])
        masters, loud_fix = {}, []
        for attempt in range(4):
            masters = {}
            for a in p["aspects"]:
                tag = ASPECT_TAG[a]
                ov = pkg / "layers" / f"{p['name']}_captions_{tag}_4444.mov"
                fc = "[0:v][1:v]overlay=0:0:format=auto[v]"
                mins, mfc = [], "[0:v]"
                for j, ml in enumerate(motion.get(a, [])):
                    mins += ["-itsoffset", f"{ml['at']:.4f}", "-i", media_arg(ml["file"])]
                    mfc += f"[{3 + j}:v]overlay=0:0:format=auto:eof_action=pass[m{j}];[m{j}]"
                if mins:
                    fc = mfc + "[1:v]overlay=0:0:format=auto[v]"
                h264 = mdir / f"{p['name']}_{tag}_h264.mp4"
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(pictures[a]), "-i", media_arg(ov), "-i", media_arg(mix), *mins, "-filter_complex", fc + f";[v]{SDR_TAGS},format=yuv420p[o]",
                            "-map", "[o]", "-map", "2:a", "-c:v", "libx264", "-preset", "slow", "-crf", str(int(p["h264_crf"])), "-profile:v", "high",
                            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-r", f"{fps:g}",
                            "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-t", f"{T:.4f}", "-movflags", "+faststart", media_arg(h264)])
                masters[(a, "h264")] = h264
                if p["prores"]:
                    pr = mdir / f"{p['name']}_{tag}_prores422hq.mov"
                    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(pictures[a]), "-i", media_arg(ov), "-i", media_arg(mix), *mins, "-filter_complex", fc + f";[v]{SDR_TAGS},format=yuv422p10le[o]",
                                "-map", "[o]", "-map", "2:a", "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
                                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-r", f"{fps:g}",
                                "-c:a", "pcm_s24le", "-ar", "48000", "-t", f"{T:.4f}", media_arg(pr)])
                    masters[(a, "prores")] = pr
            loud = {k: A.measure(v, p["lufs"], p["true_peak"]) for k, v in masters.items()}
            worst_tp = max(m["TP"] for m in loud.values())
            off = [m["I"] - p["lufs"] for m in loud.values()]
            if worst_tp <= p["true_peak"] and max(abs(o) for o in off) <= p["tolerance"]:
                break
            # correct the mix: the AAC encode can add a few tenths of a dB of peak
            x = S.decode(snd.files["mix"])
            tp_goal = p["true_peak"] - max(0.0, worst_tp - p["true_peak"]) - 0.2 * (attempt + 1)
            y, rep = master_audio(x, tmp, p["lufs"], tp_goal, tp_goal - 0.4)
            ceiling = tp_goal - 0.4
            mix = S.write_wav(tmp / f"mix_fix{attempt}.wav", y)
            loud_fix.append({"attempt": attempt + 1, "worst_tp": worst_tp, "offsets": [round(o, 2) for o in off], "new_ceiling": round(ceiling, 2), "mix": rep})
        shutil.copy(mix, pkg / "stems" / f"{p['name']}_mix.wav")
        # 6b. `review_picture`: the same picture and mix with everything but the captions (titles and motion stay), as a
        # small H.264, and the caption pages as they were set. The review page draws the captions over it live, so a
        # change of words or of caption style shows without a render. Not a master: it is never delivered.
        review = {}
        if p["review_picture"]:
            (work / "review").mkdir(exist_ok=True)
            for a in p["aspects"]:
                tag = ASPECT_TAG[a]
                ins, chain, last, k = ["-i", media_arg(pictures[a]), "-i", media_arg(mix)], [], "[0:v]", 2
                for ml in motion.get(a, []):
                    ins += ["-itsoffset", f"{ml['at']:.4f}", "-i", media_arg(ml["file"])]
                    chain.append(f"{last}[{k}:v]overlay=0:0:format=auto:eof_action=pass[r{k}]")
                    last, k = f"[r{k}]", k + 1
                if a in title_layers:
                    ins += ["-i", media_arg(title_layers[a])]
                    chain.append(f"{last}[{k}:v]overlay=0:0:format=auto[r{k}]")
                    last, k = f"[r{k}]", k + 1
                chain.append(f"{last}{SDR_TAGS},format=yuv420p[o]")
                clean = work / "review" / f"{p['name']}_{tag}_nocaptions.mp4"
                ffmpeg.run(["-y", "-loglevel", "error", *ins, "-filter_complex", ";".join(chain), "-map", "[o]", "-map", "1:a", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "20", "-profile:v", "high", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-colorspace", "bt709", "-r", f"{fps:g}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{T:.4f}",
                            "-movflags", "+faststart", media_arg(clean)])
                layout = work / "review" / f"{p['name']}_{tag}_caption_layout.json"
                lay = json.loads(Path(cap_jsons[a]).read_text(encoding="utf-8"))
                lay["titles"] = json.loads(Path(types[a].files["captions"]).read_text(encoding="utf-8")).get("titles", [])   # where the titles were placed
                layout.write_text(json.dumps(lay, indent=1, ensure_ascii=False), encoding="utf-8")
                review[a] = (clean, layout)
        if loud_fix:
            notes.append(f"loudness corrected {len(loud_fix)} time(s) after measuring the muxed masters")

        # 7. checks per master
        checks, mrep = [], []
        for (a, kind), f in masters.items():
            info = streams(f)
            lm = loud[(a, kind)]
            w, h, pl = sizes[a]
            ok_l = abs(lm["I"] - p["lufs"]) <= p["tolerance"] and lm["TP"] <= p["true_peak"]
            ok_d = abs(float(info.get("duration") or 0) - T) <= 1.5 / fps
            ok_s = info.get("width") == w and info.get("height") == h
            spans = verify.freeze_spans(f, 1.2) if kind == "h264" else []
            fz_all = [round(a, 3) for a, _ in spans]
            fz = [round(a, 3) for a, b in spans if not verify.inside_holds(a, b, holds, 2.0 / fps)]
            bl = verify.blacks(f, 0.3) if kind == "h264" else []
            mrep.append({"file": f"masters/{f.name}", "aspect": a, "kind": kind, "size": [info.get("width"), info.get("height")], "fps": info.get("fps"),
                         "duration": round(float(info.get("duration") or 0), 3), "video": info.get("vcodec"), "pix_fmt": info.get("pix_fmt"), "audio": info.get("acodec"),
                         "loudness": {"I": lm["I"], "TP": lm["TP"], "LRA": lm["LRA"]}, "freezes": fz, "freezes_declared": sorted(set(fz_all) - set(fz)), "blacks": bl, "bytes": f.stat().st_size,
                         "sha256": sha256(f)})
            checks += [{"check": f"loudness {a} {kind}", "ok": ok_l, "detail": f"{lm['I']} LUFS, {lm['TP']} dBTP (target {p['lufs']} +/- {p['tolerance']}, TP <= {p['true_peak']})"},
                       {"check": f"duration {a} {kind}", "ok": ok_d, "detail": f"{info.get('duration')} s vs timeline {T:.3f} s"},
                       {"check": f"size {a} {kind}", "ok": ok_s, "detail": f"{info.get('width')}x{info.get('height')} for {pl}"}]
            if kind == "h264":
                held = sorted(set(fz_all) - set(fz))
                checks.append({"check": f"frozen or black frames {a}", "ok": not fz and not bl,
                               "detail": f"freezes over 1.2 s at {fz}, black over 0.3 s at {bl}" + (f"; declared holds frozen at {held} (allowed)" if held else "")})
        for a, ty in types.items():
            sj = json.loads(Path(ty.files["safe"]).read_text(encoding="utf-8"))
            checks.append({"check": f"safe zone {a} ({sj['placement']})", "ok": sj["ok"], "detail": f"{sj['frames_with_type']} frames with type, {sj['outside']} boxes outside; also safe on {', '.join(sj['safe_on'])}"})
        srt_text = (work / f"{p['name']}.srt").read_text(encoding="utf-8")
        ends = [self._srt_s(x) for x in re.findall(r"--> (\d\d:\d\d:\d\d,\d\d\d)", srt_text)]
        # P7: a film with no words (b-roll, a packshot) has no cues, and that is not a failure; cues past the end still are
        checks.append({"check": "srt inside the film", "ok": not ends or max(ends) <= T + 1e-3,
                       "detail": f"{len(ends)} cues, last ends {max(ends) if ends else 0:.3f} s of {T:.3f} s" + ("" if ends else " (no words: no captions)")})
        for k in ("dialogue", "music", "sfx", "mix"):
            d = ffmpeg.duration(pkg / "stems" / f"{p['name']}_{k}.wav")
            checks.append({"check": f"stem {k} length", "ok": abs(d - T) <= 0.05, "detail": f"{d:.3f} s"})

        # 8. the editable Premiere assembly (E1, B3): our own FCP7 writer, always; with OpenTimelineIO also .otio and FCPXML
        final = work.parent / work.name.split(".partial")[0].lstrip(".")
        roots = dict(p["xml_roots"]) or {"local": str(final / "package")}
        self._motion_plans(e1, edl, media, sizes, fps, p, pkg, notes)
        e1.build(edl, media, clip_for, motion, {})
        xml_files = {}
        for (a, variant, rn), f in e1.write_xml(roots).items():
            xml_files[f"fcp7 {a} {rn}" + ("" if variant == "originals" else " conformed")] = f
            seq = e1.seqs[(a, variant)]
            back = X.read(f.read_text(encoding="utf-8"))
            want = (len(seq.clips), edl["frames"], seq.width, seq.height)
            got = (len(back["clips"]), back["frames"], back["width"], back["height"])
            checks.append({"check": f"fcp7 xml {a} {rn} {variant} reads back", "ok": got == want, "detail": f"clips, frames and size {got}, written {want}"})
        if otio_available():
            for a in p["aspects"]:
                tl = self._timeline(edl, a, media, fps, p["name"], T, motion.get(a, []))
                tag = ASPECT_TAG[a]
                self._write_otio(tl, pkg, None, pkg / "xml" / f"{p['name']}_{tag}.otio", "otio_json")
                for rn, rp in roots.items():
                    out = pkg / "xml" / f"{p['name']}_{tag}_{rn}.fcpxml"
                    try:
                        self._write_otio(tl, pkg, rp, out, "fcpx_xml", sizes[a][:2], fps)
                        xml_files[f"fcpx_xml {a} {rn}"] = out
                    except Exception as e:  # noqa: BLE001  an adapter limit must not lose the masters; reported in the notes
                        notes.append(f"FCPXML export for {a} ({rn}) failed: {str(e)[:160]}")
        else:
            notes.append("OpenTimelineIO is not installed here: no .otio or FCPXML (the Premiere XML does not need it)")
        preset = e1.preset()
        # B7 (manifest 2): how every rendered layer on the timeline was made, and each element's mode
        recipes = self._recipes(p, pkg, inputs, sizes, fps, edl["frames"], regen, e1, motion, _get("type").version, pictures)
        elements = HO.with_modes(e1.element_records(edl, motion, clip_for), recipes)
        (pkg / "IMPORT.md").write_text(self._import_note(p, edl, fps, T, roots, e1, preset, HO.rendered_only({"elements": elements, "recipes": recipes})),
                                       encoding="utf-8")
        fonts = sorted({f for ty in types.values() for f in json.loads(Path(ty.files["captions"]).read_text(encoding="utf-8")).get("fonts", [])})
        seq_recs = [{"aspect": a, "name": e1.seqs[(a, "originals")].name, "size": list(sizes[a][:2]), "rate": e1.rate, "frames": edl["frames"],
                     "roots": roots, "xml": {rn: {"originals": f"xml/{p['name']}_{ASPECT_TAG[a]}_{rn}.xml", "conformed": f"xml/{p['name']}_{ASPECT_TAG[a]}_{rn}_conformed.xml"}
                                         for rn in roots},
                     "tracks": {"video": e1.seqs[(a, "originals")].video_tracks, "audio": e1.seqs[(a, "originals")].audio_tracks},
                     "captions_srt": f"captions/{p['name']}_{ASPECT_TAG[a]}.srt"} for a in p["aspects"]]
        assets = [{"id": r["slot"], "name": Path(r["original_path"]).name, "sha256": HO.sha256(Path(r["original_path"])), "original": r["original_path"],
                   "slots": [r["slot"]], "conformed": sorted(r["conformed"].values()),
                   # B3 additions: the package's own copy of the original, its layout and proxy
                   "file": r["file"], "file_sha256": HO.sha256(pkg / r["file"]), "conformed_by_aspect": r["conformed"], "display": r["display"],
                   "rate": r["rate"], "vcodec": r["vcodec"], "rotation": r["rotation"], "channels": r["channels"],
                   "source_channels": r["source_channels"], "frames": r["frames"], "proxy": r["proxy"], "hdr": r["hdr"],
                   "dolby_vision": r["dolby_vision"]} for r in e1.assets.values()]
        a0c = e1.captions.get(p["aspects"][0], {"pages": []})
        cap_rec = {"srt": f"captions/{p['name']}_{ASPECT_TAG[p['aspects'][0]]}.srt",
                   "srt_by_aspect": {a: f"captions/{p['name']}_{ASPECT_TAG[a]}.srt" for a in p["aspects"]},
                   "pages": [{"id": cid, "timeline_frames": [x0, x1], "text": tx} for (x0, x1, tx, cid) in a0c["pages"]]}
        rendered = {"titles": [str(t_.get("text", "")) for t_ in p["type"].get("titles", [])],
                    "motion": [str(m_.get("label") or m_["slot"]) for m_ in p["motion"]]}
        masters_rec = {f"master_{ASPECT_TAG[a]}_{k}": f"../masters/{f.name}" for (a, k), f in masters.items()}
        HO.build(pkg, name=p["name"], engine=f"luigi.edit deliver {self.version}", fps=fps, frames=edl["frames"], sequences=seq_recs, assets=assets,
                 elements=elements, fonts=fonts, preset=preset, handoff=p["handoff"], notes=e1.notes,
                 regenerate={"words": "words.json", "captions": regen}, masters=masters_rec, captions=cap_rec, rendered=rendered, recipes=recipes,
                 colour=self._colour(p, pkg, e1, masters_rec), sound=self._sound_record(p, e1, sj0))
        rep = HO.verify(pkg, deep=False)
        checks += [dict(c, check="package: " + c["check"]) for c in rep["checks"]] + e1.checks
        notes += e1.notes + [f"package: {w}" for w in rep["warnings"]]

        # 9. verification.json
        used = {}
        for m in self.models(backend, p):
            used.setdefault(m, set()).add("deliver")
        for nm, r in subruns:
            for m in r.models:
                used.setdefault(m, set()).add(nm.split()[0])
        lic = []
        for m in sorted(used):
            e = L.lookup(m) or {}
            lic.append({"id": m, "licence": e.get("licence", "NOT REGISTERED"), "status": e.get("status", "missing"), "kind": e.get("kind", "model or tool"),
                        "used_by": sorted(used[m])})
        lic_ok = all(x["status"] in L.CLIENT_OK for x in lic)
        checks.append({"check": "licences cleared for client work", "ok": lic_ok, "detail": f"{len(lic)} models, tools and assets, all ok or api" if lic_ok else "see licences"})
        # every sub-run's own QC is a required check: a failed caption/type, sound or transcript run fails the package,
        # and a sub-run that reported no QC result counts as not checked (failed), never as passed
        for nm, r in subruns:
            state = r.qc.get("ok")
            checks.append({"check": f"{nm} sub-run QC", "ok": state is True,
                           "detail": "passed" if state is True else "no QC result reported (not checked)" if state is None
                           else "failed: " + ("; ".join(r.qc.get("notes", [])) or "no notes")})
        ins = [{"slot": k, "file": Path(v).name, "sha256": sha256(Path(v)), "bytes": Path(v).stat().st_size,
                "licence": "asset:client-footage" if k in SLOTS else (p["sound"].get("music_licence") if k == "music" else
                                                                         (p["sound"].get("licences") or {}).get(k, "derived") if k in ("ambience", "product") else "derived")}
               for k, v in sorted(inputs.items())]
        sj = json.loads(Path(snd.files["report"]).read_text(encoding="utf-8"))
        ver = {"name": p["name"], "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "engine": f"luigi.edit deliver {self.version}",
               "timeline": {"fps": fps, "frames": edl["frames"], "seconds": round(T, 3),
                            "events": [{"label": e["label"], "clip": e["clip"], "in": e["in_f"] / fps, "out": e["out_f"] / fps, "at": e["tl_f"] / fps,
                                        "audio": e["audio"], **_motion_recipe(e, fps)} for e in edl["events"]],
                            "cutaways": [{"label": c["label"], "clip": c["clip"], "in": c["in_f"] / fps, "at": c["tl_f"] / fps, "dur": c["dur_f"] / fps,
                                          **_motion_recipe(c, fps)} for c in edl["cutaways"]], "cuts": [round(c, 3) for c in cuts_s]},
               "masters": mrep,
               "loudness_target": {"I": p["lufs"], "TP_max": p["true_peak"], "tolerance_LU": p["tolerance"], "measured_on": "each muxed master file (ffmpeg EBU R128 / BS.1770 true peak)"},
               "loudness_corrections": loud_fix,
               "sound": {"mix": sj["master"], "speech_source": sj["speech_source"], "beats_source": sj["beats_source"], "sfx": sj["sfx"],
                         "music": sj["music"], "music_licence": sj["music_licence"], "stems_null_db": sj["stems_null_db"],
                         # B6.5: what the critic's sound rules read (levels where they matter, the dip, the layers delivered)
                         "duck": sj.get("duck"), "audibility": sj.get("audibility"), "levels": (sj.get("roles") or {}).get("levels"),
                         "speech_s": round(sum(b - a for a, b in sj.get("speech") or []), 2),
                         "stems": sorted(f.name[len(p["name"]) + 1:-4] for f in (pkg / "stems").glob(f"{p['name']}_*.wav")),
                         "parts_of_sfx": sorted(f.name[len(p["name"]) + 1:-4] for f in (pkg / "stems" / "parts_of_sfx").glob(f"{p['name']}_*.wav"))},
               "captions": {a: {"placement": sizes[a][2], **{k: types[a].metrics[k] for k in ("pages", "words", "min_font_px", "max_cps", "safe_ok", "safe_on")}}
                            for a in p["aspects"]},
               "safe_zones": {a: json.loads(Path(types[a].files["safe"]).read_text(encoding="utf-8")) for a in p["aspects"]},
               "licences": lic, "inputs": ins,
               "subruns": [{"capability": nm, "key": r.key, "backend": r.backend, "seconds": r.seconds, "cached": r.cached, "qc": r.qc} for nm, r in subruns],
               "checks": checks, "ok": all(c["ok"] for c in checks), "notes": notes + [f"{nm}: {n}" for nm, r in subruns for n in r.qc.get("notes", [])]}
        (work / "verification.json").write_text(json.dumps(ver, indent=1), encoding="utf-8")
        shutil.copy(work / "verification.json", pkg / "verification.json")

        # 10. strips
        files = {"verification": work / "verification.json", "srt": work / f"{p['name']}.srt", "package": pkg, "masters": mdir, "mix_plot": work / "mix.png",
                 "handoff": pkg / "handoff.json"}
        for (a, kind), f in masters.items():
            files[f"master_{ASPECT_TAG[a]}_{kind}"] = f
            if kind == "h264":
                files[f"strip_{ASPECT_TAG[a]}"] = verify.strip(f, work / f"strip_{ASPECT_TAG[a]}.jpg", n=12, width=180)
        for k, f in xml_files.items():
            files["xml_" + re.sub(r"[^a-z0-9]+", "_", k.lower())] = f
        for a, (clean, layout) in review.items():
            files[f"review_picture_{ASPECT_TAG[a]}"] = clean
            files[f"review_layout_{ASPECT_TAG[a]}"] = layout
        shutil.rmtree(tmp, ignore_errors=True)
        m = {"seconds": round(T, 3), "events": len(edl["events"]), "cutaways": len(edl["cutaways"]), "masters": len(masters),
             "lufs": {f"{a} {k}": v["I"] for (a, k), v in loud.items()}, "true_peak": {f"{a} {k}": v["TP"] for (a, k), v in loud.items()},
             "checks": len(checks), "failed": [c["check"] for c in checks if not c["ok"]], "xml": len(xml_files)}
        sub_notes = [f"{nm}: {n}" for nm, r in subruns for n in r.qc.get("notes", [])]
        return Output(files=files, metrics=m, qc={"ok": ver["ok"], "notes": notes + sub_notes + [f"failed: {c['check']}" for c in checks if not c["ok"]]})

    @staticmethod
    def _srt_s(s: str) -> float:
        h, m, rest = s.split(":")
        sec, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000

    @staticmethod
    def _motion_plans(e1, edl, media, sizes, fps, p, pkg, notes) -> None:
        """B7.3: per aspect, which moves, speed changes and transitions are written natively, and for each one that
        falls back, its clip rendered from the EDL into layers/ (the shot or the transition alone; a cutaway with its
        alpha)."""
        if not motion_features(edl):
            return
        hashed: dict = {}  # each conformed file hashed once, however many fallback recipes name it
        for a in p["aspects"]:
            w, h = sizes[a][:2]
            plans = NM.plan(edl, a, w, h, fps)
            byid = {(e.get("id") or f"shot-{e['i'] + 1}"): e for e in edl["events"]} | {(c.get("id") or f"cutaway-{c['j'] + 1}"): c for c in edl["cutaways"]}
            for pl in plans.values():  # the XML's speed form puts the out point at in + the timeline length: the file must reach it
                e = byid.get(pl["id"])
                if pl["native"] and e is not None and e.get("speed"):
                    rec = e1.assets.get(clip_for(e, a)) or {}
                    room = min([rec.get("frames") or 10**9] + [int(round(ffmpeg.duration(media[(a, clip_for(e, a))]) * fps))])
                    if e["in_f"] + e["dur_f"] > room:
                        pl.update(native=False, why=f"the XML's speed form gives the clip's out point as its in point plus its timeline length ({e['in_f'] + e['dur_f']} "
                                                    f"frames), past the end of the file ({room} frames)")
            for pl in plans.values():  # a transition beside a clip that just fell back falls back too
                if pl["kind"] == "transition" and pl["native"]:
                    beside = [i for i in pl["between"] if i in plans and not plans[i]["native"]]
                    if beside:
                        pl.update(native=False, why=f"the clip beside it is rendered ({', '.join(beside)}): a rendered clip has no handles to make a transition with")
            for eid, pl in plans.items():
                if pl["native"]:
                    continue
                rel = f"layers/{p['name']}_{ASPECT_TAG[a]}_{re.sub(r'[^A-Za-z0-9_-]+', '-', eid)}" + ("_4444.mov" if pl["kind"] == "cutaway" else ".mov")
                ref = MR.Reference(edl, a, media, fps, w, h, clip_for)
                if pl["kind"] == "transition":
                    MR.render(ref, pkg / rel, pl["tl"]["in"], pl["tl"]["out"], v2=False)
                else:
                    e = byid[eid]
                    MR.render(ref, pkg / rel, e["tl_f"], e["tl_f"] + e["dur_f"], only={id(e)}, v1=pl["kind"] == "shot", v2=pl["kind"] == "cutaway",
                              alpha=pl["kind"] == "cutaway")
                e1.fallback[(a, eid)] = rel
                rng = [pl["tl"]["in"], pl["tl"]["out"]] if pl["kind"] == "transition" else [byid[eid]["tl_f"], byid[eid]["tl_f"] + byid[eid]["dur_f"]]
                used = sorted({clip_for(x, a) for x in edl["events"] + edl["cutaways"]})
                for s_ in used:
                    if (a, s_) not in hashed:
                        hashed[(a, s_)] = sha256(Path(media[(a, s_)]))
                e1.fallback_recipes[f"layer:{rel}"] = HO.recipe(
                    capability="deliver", version=Deliver.version,
                    params={"step": "move render", "element": eid, "kind": pl["kind"], "aspect": a, "range": rng, "size": [w, h], "fps": fps,
                            "edl": RE.edl_json(edl)},
                    inputs={s: {"file": f"media/{Path(media[(a, s)]).name}", "sha256": hashed[(a, s)], "in_package": True} for s in used},
                    output=rel, frames=rng[1] - rng[0], size=[w, h], replay=RE.REPLAY)
                notes.append(f"{a} {eid}: rendered, not native: {pl['why']}")
            e1.plans[a] = plans

    @staticmethod
    def _assemble(edl, aspect, media, fps, out: Path) -> Path:
        ins, idx = [], {}
        for e in edl["events"]:
            s = clip_for(e, aspect)
            if s not in idx:
                idx[s] = len(ins)
                ins.append(media[(aspect, s)])
        for c in edl["cutaways"]:
            s = clip_for(c, aspect)
            if s not in idx:
                idx[s] = len(ins)
                ins.append(media[(aspect, s)])
        parts, labels = [], []
        for k, e in enumerate(edl["events"]):
            parts.append(f"[{idx[clip_for(e, aspect)]}:v]trim=start_frame={e['in_f']}:end_frame={e['out_f']},setpts=PTS-STARTPTS[e{k}]")
            labels.append(f"[e{k}]")
        parts.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0,settb=1/{int(round(fps * 1000))},setpts=N/({fps:g}*TB)[b0]")
        last = "b0"
        for j, c in enumerate(edl["cutaways"]):
            at = c["tl_f"] / fps
            parts.append(f"[{idx[clip_for(c, aspect)]}:v]trim=start_frame={c['in_f']}:end_frame={c['in_f'] + c['dur_f']},setpts=PTS-STARTPTS+{at:.6f}/TB[c{j}]")
            parts.append(f"[{last}][c{j}]overlay=0:0:eof_action=pass:enable='between(n,{c['tl_f']},{c['tl_f'] + c['dur_f'] - 1})'[b{j + 1}]")
            last = f"b{j + 1}"
        args = ["-y", "-loglevel", "error"]
        for f in ins:
            args += ["-i", media_arg(f)]
        args += ["-filter_complex", ";".join(parts), "-map", f"[{last}]", "-frames:v", str(edl["frames"]), "-r", f"{fps:g}",
                 "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le", media_arg(out)]
        ffmpeg.run(args)
        return out

    @staticmethod
    def _dialogue(edl, slots, fps, out: Path):
        import numpy as np

        n = int(round(edl["frames"] / fps * S.SR))
        x = np.zeros((n, 2), np.float32)
        f = int(0.008 * S.SR)
        for e in edl["events"]:
            if not e["audio"]:
                continue
            i0 = int(round(e["tl_f"] / fps * S.SR))
            ln = int(round((e["out_f"] - e["in_f"]) / fps * S.SR))
            seg = S.fit_len(S.decode(slots[e["audio"]], start=e["in_f"] / fps, dur=ln / S.SR + 0.01), ln)
            if len(seg) > 2 * f:
                seg[:f] *= np.linspace(0, 1, f)[:, None]
                seg[-f:] *= np.linspace(1, 0, f)[:, None]
            x[i0:i0 + ln] += seg[: max(0, min(ln, n - i0))]
        return S.write_wav(out, x)

    @staticmethod
    def _colour(p, pkg, e1, masters_rec) -> dict:
        """What an editor needs to see the master's colour in Premiere (B7.4): how each original is to be interpreted,
        and the grade files given for the slots. Nothing here is applied by script: no scripted way to apply a grade
        is on the tested list, so a grade marked to_apply is applied by hand from the guide."""
        interp = []
        for r in e1.assets.values():
            hdr = r.get("hdr")
            interp.append({"asset": r["slot"], "file": r["file"], "transfer": hdr or "SDR", "dolby_vision": bool(r.get("dolby_vision")),
                           "premiere": ("Colour Space Override: Rec. 709 (set by `luigi premiere open`; by hand: Modify > Interpret Footage)" if hdr
                                        else "as it is: no override")})
        grades = []
        for slot, gr in sorted((p["package"].get("grades") or {}).items()):
            (pkg / "grade").mkdir(exist_ok=True)
            dst = pkg / "grade" / f"{slot}.cube"
            if not dst.is_file():
                shutil.copy(gr["cube"], dst)
            grades.append({"asset": slot, "cube": f"grade/{slot}.cube", "sha256": sha256(dst), "state": gr["state"], "note": CAPS._scrub(str(gr.get("note", "")))[:200],
                           "apply": ("already in this slot's picture: do not apply it again" if gr["state"] == "baked"
                                     else "by hand: Lumetri Color > Creative > Look > Browse, on every clip of this slot")})
        return {"interpretation": interp, "grades": grades, "applied_by_script": False,
                "why_by_hand": "no scripted way to apply a grade is on the tested list (B7 capability table)",
                "reference": {k: v for k, v in masters_rec.items() if k.endswith("_h264")},
                "check": "luigi premiere compare <your export> <the reference master>"}

    @staticmethod
    def _sound_record(p, e1, sj0) -> dict:
        keyed = bool(e1.music_src and e1.music_keys)
        return {"music": {"mode": "keys" if keyed else "stem", "asked": p["package"].get("music", "stem"),
                          "on": "music-source" if keyed else "music", "reference_off": "music" if keyed else ("music-source" if e1.music_src else None),
                          "keys": len(e1.music_keys["keys"]) if keyed else 0, "fit": e1.music_keys["fit"] if keyed else None,
                          "start_offset_ms": e1.music_keys["start_offset_ms"] if keyed else None,
                          "why_stem": next((n.split("the ducked stem is used: ", 1)[1] for n in e1.notes if "the ducked stem is used: " in n), None),
                          "duck": sj0.get("duck")},
                "loudness": {"target_lufs": p["lufs"], "true_peak": p["true_peak"], "master": sj0.get("master")}}

    def _recipes(self, p, pkg, inputs, sizes, fps, frames, regen, e1, motion, type_version, pictures) -> dict:
        """One recipe per rendered layer that sits on the timeline, keyed "layer:<file>" (luigi.handoff/2): the
        capability and its version, its parameters, its inputs with their sha256, and whether Luigi can replay it."""
        def file_in(rel: str) -> dict:
            f = (pkg / rel)
            return {"file": rel, "sha256": sha256(f) if f.is_file() else None}

        def type_inputs(a: str, transcript: dict) -> dict:
            # `src` is what a replay reads (the H.264 master beside the package, as `luigi package regen` does).
            # The layer in the package was made from deliver's own picture of the same frames before the master was
            # encoded; that file is not kept, so its sha256 is recorded for the same-bytes question (B7 PR 6)
            return {"src": dict(file_in(regen[a]["picture"]), role="what a replay reads"),
                    "src_at_build": {"file": None, "sha256": sha256(Path(pictures[a])), "kept": False,
                                     "note": "deliver's picture before the master was encoded: what the layer in the package was made from"},
                    "transcript": transcript}

        out = {}
        for a in p["aspects"]:
            size = list(sizes[a][:2])
            cap = e1.captions.get(a)
            if cap and cap.get("file") and a in regen:
                rel = Path(cap["file"]).relative_to(pkg).as_posix() if Path(cap["file"]).is_absolute() else str(cap["file"])
                out[f"layer:{rel}"] = HO.recipe(capability="type", version=type_version, params=regen[a]["type"],
                                                inputs=type_inputs(a, file_in("words.json")),
                                                output=rel, frames=frames, size=size, replay=RE.REPLAY)  # new words: luigi premiere captions
            ti = e1.titles.get(a)
            if ti and ti.get("file"):
                rel = Path(ti["file"]).relative_to(pkg).as_posix() if Path(ti["file"]).is_absolute() else str(ti["file"])
                out[f"layer:{rel}"] = HO.recipe(capability="type", version=type_version, params=dict(regen[a]["type"], titles=p["type"].get("titles", [])),
                                                inputs=type_inputs(a, {"file": None, "sha256": None, "note": "no words: titles only"}),
                                                output=rel, frames=frames, size=size, replay=RE.REPLAY)
            for ml in motion.get(a, []):
                rel = Path(ml["file"]).relative_to(pkg).as_posix()
                src = Path(inputs[ml["slot"]])
                out[f"layer:{rel}"] = HO.recipe(capability="deliver", version=self.version,
                                                params={"step": "motion layer conform", "fps": fps, "at": ml["at"], "seconds": ml["seconds"], "codec": "ProRes 4444 with alpha"},
                                                inputs={ml["slot"]: {"file": src.name, "sha256": sha256(src), "in_package": False,
                                                                     "note": "the motion file given to deliver: not carried by the package; a replay is given it again"}},
                                                output=rel, frames=ml["frames"], size=ml.get("size") or size, replay=RE.REPLAY)
        out.update(e1.fallback_recipes)  # B7.7: each PR 4 fallback clip, drawn again from its EDL over the media the package carries
        for rel, d in e1.derived.items():  # B7: two-channel copies of audio the XML could not place as it is
            out[f"audio:{rel}"] = HO.recipe(capability="deliver", version=self.version, params=d["params"],
                                            inputs={"src": dict(file_in(d["from"]), in_package=True)}, output=rel, replay=None,
                                            why="made once with the package from a file it carries: the original is beside it, unchanged")
        return out

    @staticmethod
    def _motion_layers(inputs, p, sizes, fps, T, pkg) -> dict:
        """Each motion layer conformed per aspect to the sequence size and rate (ProRes 4444, alpha kept), cut to
        the film's end: {aspect: [{file, at, at_f, frames, label}]}."""
        out: dict = {}
        for k, m in enumerate(p["motion"], 1):
            for a in p["aspects"]:
                slot = m["slot"].get(a) if isinstance(m["slot"], dict) else m["slot"]
                if slot is None:
                    continue
                if slot not in inputs:
                    raise CapabilityError(f"deliver: motion slot {slot} is not an input")
                w, h, _ = sizes[a]
                at = round(float(m.get("at", 0.0)) * fps) / fps
                if at >= T:
                    raise CapabilityError(f"deliver: motion layer {k} starts at {at:.2f} s, after the film's end")
                label = re.sub(r"[^A-Za-z0-9]+", "_", str(m.get("label") or f"motion{k}")).strip("_").lower()[:24] or f"motion{k}"
                f = pkg / "layers" / f"{p['name']}_{label}_{ASPECT_TAG[a]}_4444.mov"
                RE.conform_motion(inputs[slot], f, w, h, fps, T - at)  # the one function the replay uses (B7.7)
                frames = max(1, int(round(ffmpeg.duration(f) * fps)))
                out.setdefault(a, []).append({"file": f, "at": at, "at_f": int(round(at * fps)), "frames": frames, "label": str(m.get("label") or f"motion {k}"),
                                              "slot": slot, "size": [w, h], "seconds": T - at})
        return out

    @staticmethod
    def _timeline(edl, aspect, media, fps, name, T, motion=()):
        import opentimelineio as otio

        R = otio.opentime.RationalTime
        TR = otio.opentime.TimeRange

        def ref(path: Path, dur_f: int | None = None, rate=fps):
            mr = otio.schema.ExternalReference(target_url=f"__ROOT__/{path.parent.name}/{path.name}")
            if dur_f is not None:
                mr.available_range = TR(R(0, rate), R(dur_f, rate))
            return mr

        dur_cache = {}

        def media_frames(pth: Path) -> int:
            if pth not in dur_cache:
                dur_cache[pth] = max(1, int(round(ffmpeg.duration(pth) * fps)))
            return dur_cache[pth]

        tl = otio.schema.Timeline(name=f"{name}_{ASPECT_TAG[aspect]}")
        tl.global_start_time = R(0, fps)
        v1 = otio.schema.Track(name="V1 picture", kind=otio.schema.TrackKind.Video)
        for e in edl["events"]:
            pth = media[(aspect, clip_for(e, aspect))]
            v1.append(otio.schema.Clip(name=e["label"], media_reference=ref(pth, media_frames(pth)),
                                       source_range=TR(R(e["in_f"], fps), R(e["dur_f"], fps))))
        v2 = otio.schema.Track(name="V2 cutaways", kind=otio.schema.TrackKind.Video)
        pos = 0
        for c in sorted(edl["cutaways"], key=lambda c: c["tl_f"]):
            if c["tl_f"] > pos:
                v2.append(otio.schema.Gap(source_range=TR(R(0, fps), R(c["tl_f"] - pos, fps))))
            pth = media[(aspect, clip_for(c, aspect))]
            v2.append(otio.schema.Clip(name=c["label"], media_reference=ref(pth, media_frames(pth)), source_range=TR(R(c["in_f"], fps), R(c["dur_f"], fps))))
            pos = c["tl_f"] + c["dur_f"]
        if pos < edl["frames"]:
            v2.append(otio.schema.Gap(source_range=TR(R(0, fps), R(edl["frames"] - pos, fps))))
        v3 = otio.schema.Track(name="V3 captions", kind=otio.schema.TrackKind.Video)
        cap = Path("layers") / f"{name}_captions_{ASPECT_TAG[aspect]}_4444.mov"
        v3.append(otio.schema.Clip(name="captions (ProRes 4444, alpha)", media_reference=ref(cap, edl["frames"]), source_range=TR(R(0, fps), R(edl["frames"], fps))))
        if motion:
            vm = otio.schema.Track(name="V3 motion", kind=otio.schema.TrackKind.Video)
            pos = 0
            for ml in sorted(motion, key=lambda m: m["at_f"]):
                if ml["at_f"] > pos:
                    vm.append(otio.schema.Gap(source_range=TR(R(0, fps), R(ml["at_f"] - pos, fps))))
                lp = Path("layers") / ml["file"].name
                vm.append(otio.schema.Clip(name=f"{ml['label']} (ProRes 4444, alpha)", media_reference=ref(lp, ml["frames"]),
                                           source_range=TR(R(0, fps), R(ml["frames"], fps))))
                pos = ml["at_f"] + ml["frames"]
            if pos < edl["frames"]:
                vm.append(otio.schema.Gap(source_range=TR(R(0, fps), R(edl["frames"] - pos, fps))))
            v3.name = "V4 captions"
            tl.tracks.extend([v1, v2, vm, v3])
        else:
            tl.tracks.extend([v1, v2, v3])
        for i, k in enumerate(("dialogue", "music", "sfx"), 1):
            a = otio.schema.Track(name=f"A{i} {k}", kind=otio.schema.TrackKind.Audio)
            st = Path("stems") / f"{name}_{k}.wav"
            a.append(otio.schema.Clip(name=f"{k} stem", media_reference=ref(st, edl["frames"]), source_range=TR(R(0, fps), R(edl["frames"], fps))))
            tl.tracks.append(a)
        return tl

    @staticmethod
    def _read_back(path: Path, adapter: str) -> tuple[int, int]:
        """Read the written XML back through OpenTimelineIO: (clip count, sequence length in frames)."""
        import opentimelineio as otio

        t = otio.adapters.read_from_file(str(path), adapter_name=adapter)
        if isinstance(t, otio.schema.SerializableCollection):
            t = next(iter(t.find_children(descended_from_type=otio.schema.Timeline)))
        return len(list(t.find_clips())), int(round(t.duration().to_frames()))

    @staticmethod
    def _write_otio(tl, pkg: Path, root: str | None, out: Path, adapter: str, size: tuple[int, int] = (1080, 1920), fps: float = 30) -> None:
        import copy

        import opentimelineio as otio

        t2 = copy.deepcopy(tl)
        video_only = set()
        for clip in t2.find_clips():
            mr = clip.media_reference
            rel = mr.target_url.replace("__ROOT__/", "")
            if root is None:
                mr.target_url = rel  # .otio: relative to the package folder
            else:
                base = root.replace("\\", "/").rstrip("/")
                url = base + "/" + rel
                if adapter == "fcp_xml":
                    url = fcp7_url(url)
                    if rel.endswith(".mov") and not ffmpeg.probe(pkg / rel).get("has_audio"):
                        video_only.add(url)
                elif adapter == "fcpx_xml":  # untested in Final Cut or Resolve: left in the form it had
                    url = "file://" + ("/" if not url.startswith("/") else "") + url.replace(" ", "%20")
                mr.target_url = url
        otio.adapters.write_to_file(t2, str(out), adapter_name=adapter)
        if adapter in ("fcp_xml", "fcpx_xml"):
            out.write_text(sized_xml(out.read_text(encoding="utf-8"), adapter, *size, fps, video_only), encoding="utf-8")

    @staticmethod
    def _title_templates(e1, a: str, placed_json, tp: dict, size: tuple, pkg: Path) -> None:
        """B7.2: which of this aspect's titles go to Premiere as their style's template, each with its rows proven. A
        title stays the rendered layer it is, and the package says why, when its look is not an approved style, no
        template is built for the style (or the style changed since), the template was built at another frame size,
        or no recorded Premiere table proves every row it relies on for that very template file. The template, its
        .aep and (when its licence lets it travel) the font go into the package."""
        from ...export.adobe import titles as TT

        doc = TT.styles()
        w, h, placement = size[0], size[1], size[2]
        placed = {(str(t.get("text", "")), round(float(t.get("start", 0.0)), 3)): t for t in json.loads(Path(placed_json).read_text(encoding="utf-8")).get("titles", [])}
        out = {}
        for (_t0, _t1, text, tid, t) in e1.titles[a]["titles"]:
            stay = f"title {tid} ({a}) stays rendered: "
            sid = TT.style_for(t, doc)
            if sid is None:
                e1.notes.append(stay + "its look is not an approved template style (luigi/export/adobe/title_styles.json)")
                continue
            st = doc["styles"][sid]
            why = TT.unfit(t, st, tp)
            if why:
                e1.notes.append(stay + why)
                continue
            rec, why = TT.built(sid, st, w, h)
            if rec is None:
                e1.notes.append(stay + why)
                continue
            font = TT.font_proven(rec["mogrt_sha256"], st["look"]["postscript"])
            rows = TT.rows(st, text, font)
            miss = TT.unproven(*rows, rec["mogrt_sha256"])
            if miss:
                e1.notes.append(stay + f"no recorded Premiere proves {', '.join(miss)} for the {sid} template at {w}x{h} (luigi premiere capabilities)")
                continue
            rel = f"templates/{sid}/{w}x{h}"
            (pkg / rel).mkdir(parents=True, exist_ok=True)
            for k in ("mogrt", "aep"):
                if not (pkg / rel / Path(rec[k]).name).is_file():
                    shutil.copy(rec[k], pkg / rel / Path(rec[k]).name)
            lk = st["look"]
            lic = L.lookup(lk.get("licence") or "") or {}
            if lic.get("status") in L.CLIENT_OK and "Open Font License" in str(lic.get("licence")):  # decision 9: an open-licence font travels with its licence
                from ...media.typekit import builtin_dir

                (pkg / "fonts").mkdir(exist_ok=True)
                for fn in (lk["font_file"], lk.get("licence_file")):
                    if fn and (builtin_dir() / fn).is_file() and not (pkg / "fonts" / fn).is_file():
                        shutil.copy(builtin_dir() / fn, pkg / "fonts" / fn)
            key = (str(t.get("text", "")), round(float(t.get("start", 0.0)), 3))
            out[tid] = {"style": sid, "style_data": st, "rows": rows, "font": font, "unit": TT.point_unit(rec["mogrt_sha256"]) or "fraction", "type_params": dict(tp),
                        "template": {"mogrt": f"{rel}/{Path(rec['mogrt']).name}", "aep": f"{rel}/{Path(rec['aep']).name}", "sha256": rec["mogrt_sha256"],
                                     "aep_sha256": rec["aep_sha256"], "built_with": rec.get("aftereffects"), "text_control": st["controls"]["text"]["name"]},
                        "placed": TT.placed_centre(placed.get(key, t), st, w, h, placement, tp)}
        if out:
            e1.title_templates[a] = out

    @staticmethod
    def _import_note(p, edl, fps, T, roots, e1, preset, rendered_only=()) -> str:
        """IMPORT.md: the editor's guide to the package (B3)."""
        n = p["name"]
        any_seq = e1.seqs[(p["aspects"][0], "originals")]
        heavy = [r["file"] for r in e1.assets.values() if r["proxy"]]
        lines = [f"# {n}: Premiere package (E1, an editable assembly)", "",
                 f"{T:.2f} s at {fps:g} fps. {len(edl['events'])} shots, {len(edl['cutaways'])} cutaways. Aspects: {', '.join(p['aspects'])}. "
                 "Made by Luigi for Premiere Pro (tested on Premiere Pro 2027, 27.0).", "",
                 "## Open it", "",
                 "1. Keep this folder together. It can live anywhere (a separate media drive is fine).",
                 f"2. In Premiere: File > Import, and pick `xml/{n}_<aspect>_<machine>.xml`. Machines in this package: {', '.join(roots)}. "
                 "Pick the one for the computer you are on; its media paths point at this folder there.",
                 "3. If Premiere says media is offline (the folder moved), choose Locate and point at the first missing file; the rest relink by name.",
                 "4. Captions: File > Import the aspect's `captions/<name>_<aspect>.srt`, then drag it onto the sequence to make a caption track. "
                 "With the Luigi bridge, `luigi premiere open` does all of this for you, and attaches the proxies.",
                 "5. If something goes wrong with the originals, `xml/..._conformed.xml` is the same cut on the conformed copies in `media/`.", "",
                 "## What is on the timeline", "",
                 "| Track | What | Editable |", "|---|---|---|",
                 "| V1 | One clip per shot, on the original camera file. The crop to the aspect is Motion > Scale, so you can reframe | Native: trim and extend into the handles, replace, reframe |",
                 "| V2 | Cutaways, also on originals | Native |"]
        vt = any_seq.video_tracks
        for name in vt[2:]:
            k = name.split(" ", 1)[1]
            lines.append({"motion": f"| {name.split()[0]} | Motion layers (ProRes 4444 with alpha), one clip each | Rendered: move, trim, fade or remove; change through Luigi |",
                          "titles": (f"| {name.split()[0]} | Titles and offer cards, one clip each (ProRes 4444). A title that has a template on the track above is its "
                                     "reference: `luigi premiere titles` switches it off once the template is placed and filled | Rendered: move, trim or remove; change words or style through Luigi |"
                                     if any(e1.title_templates.values()) else
                                     f"| {name.split()[0]} | Titles and offer cards, one clip each (ProRes 4444) | Rendered: move, trim or remove; change words or style through Luigi |"),
                          "title templates": (f"| {name.split()[0]} | Empty on import. `luigi premiere titles` places each title in an approved style here as its Motion Graphics "
                                              "template, filled from the title's own words, colours, size and place (`handoff.json` > the title's `fill`) | Template: change the words, "
                                              "colours, size and position in Essential Graphics (the font stays the template's own unless the package says otherwise) |"),
                          "captions": f"| {name.split()[0]} | Styled captions, one clip per caption page (ProRes 4444), on | Rendered: move, trim or remove a page; change words through Luigi |"}[k])
        lines += ["| C1 | The native caption track from the SRT (made on import) | Native: edit words, timing and style by hand in Premiere |",
                  "| A1 | Dialogue, one clip per shot, linked to its picture: each source's sound cleaned and levelled as in the master, with handles | Native |",
                  ("| A2 | The music as mixed (ducked under speech), switched off: the reference for A4 | Native |" if e1.music_keys else
                   "| A2 | The music as mixed (ducked under speech) | Native: change its level |"),
                  "| A3 | Sound effects, one clip per effect | Native: move, change level, remove |"]
        if e1.music_src and e1.music_keys:
            lines.append(f"| A4 | The music file itself, on. Its level, fades and ducking are {len(e1.music_keys['keys'])} Volume keyframes "
                         "(Effect Controls > Volume > Level) | Native: move a key, change the duck, change the level |")
        elif e1.music_src:
            lines.append("| A4 | The music source, unducked, switched off (for extending the music) | Native |")
        tpl_files = sorted({i["template"]["mogrt"] for d in e1.title_templates.values() for i in d.values()})
        if tpl_files:
            fams = sorted({i["style_data"]["look"]["family"] for d in e1.title_templates.values() for i in d.values()})
            lines += ["", "Title templates: " + ", ".join(f"`{f}`" for f in tpl_files) + " (each with its After Effects project beside it, for deeper changes). "
                      f"Their font must be installed before the project opens: {', '.join(fams)}" + (" (in `fonts/` with its licence)" if (Path(e1.pkg) / "fonts").is_dir() else "")
                      + ". `luigi package preflight` fails while it is not."]
        stays = [n for n in e1.notes if " stays rendered: " in n and n.startswith("title ")]
        if stays:
            lines += ["", "Titles that stay rendered here, and why:"] + [f"- {n}" for n in stays]
        for n in e1.notes:
            if "the ducked stem is used: " in n:
                lines += ["", "Music as level keys was asked for and is not in this package: " + n.split("the ducked stem is used: ", 1)[1] + ". The ducked stem on A2 plays."]
        lines += ["", "Markers sit on every shot (its EDL label) and every title.", "",
                  "## Captions: which to keep", "",
                  "The styled caption pages (Luigi's look, the master's captions) are on when the package opens. The native caption track is "
                  "made from the SRT on import and is editable by hand; Premiere 27 does not let a script hide it, so hide one of the two "
                  "(the eye on the track). The package's export preset leaves caption tracks out of the file (Adobe's own preset burns them in). To change caption words and keep "
                  "the styled look, ask Luigi: it regenerates the SRT and the caption pages and puts them back (`luigi premiere captions`).", "",
                  "## Media", "",
                  "- `originals/`: the source files whole, so every frame is a handle. The picture is the camera's own stream, untouched; the "
                  "sound is rewrapped to stereo 48 kHz so originals, proxies and the conformed copies relink to each other without Premiere's "
                  "channel-count dialog.",
                  f"- `proxies/`: ProRes Proxy for the heavy originals ({', '.join(f'`{h}`' for h in heavy) if heavy else 'none here'}); attached on "
                  "import with the bridge, else Proxy > Attach Proxies.",
                  "- `media/`: the conformed copies per aspect (the sequence's size and rate).",
                  "- `dialogue/`: the cleaned sound of each source, whole. `stems/`: dialogue, music, sfx and mix stems of the master, and the SFX clips. "
                  "`music/`: the music source as given; `music/derived/`: a two-channel copy of it when it is not two-channel (the copy is what the timeline places). "
                  "`stems/parts_of_sfx/` (a designed mix): the room tone and the b-roll's own sound on their own; they are already inside the sfx stem, so do not add them to it.",
                  "- `layers/`: captions, caption pages, titles and motion as ProRes 4444 with alpha.", "",
                  "## Export", "",
                  (f"Use `{preset}` (Adobe's H.264 Match Source - High bitrate with captions left out): it exports at the sequence's own size, 1080 wide." if preset else
                   "Use H.264 Match Source - High bitrate with Captions set to None: it exports at the sequence's own size, 1080 wide."),
                  "Luigi's own masters are in `masters/` beside this package, for comparing.", "",
                  "## Colour", "",
                  "`handoff.json` > `colour` says how each original is to be read (an HDR original needs Colour Space Override: Rec. 709; "
                  "`luigi premiere open` sets it) and lists any grade files in `grade/`. A grade marked `baked` is already in the picture. "
                  "A grade marked `to_apply` is applied by hand: Lumetri Color > Creative > Look > Browse. "
                  "To check an export against Luigi's master: `luigi premiere compare <your export> <the master>`.", "",
                  "## What is native and what is not", "",
                  "`handoff.json` lists every element with its mode (native or rendered), what that mode relies on, its handles and the known limits. "
                  "Check the package where it sits now with `luigi package verify <this folder>`, and before opening it on another machine "
                  "`luigi package preflight <this folder>` (is that Premiere version on Luigi's tested list, fonts, media).", "",
                  "## Rendered only", ""]
        if rendered_only:
            lines += ["These are pictures, not live Premiere graphics. In Premiere you can move, trim, fade or remove them; their words and look change through Luigi.", "",
                      "| Aspect | Track | Element | Frames | File | To change it |", "|---|---|---|---|---|---|"]
            for r in rendered_only:
                fr = f"{r['timeline_frames'][0]} to {r['timeline_frames'][1]}" if r.get("timeline_frames") else ""
                label = str(r.get("name") or r["id"]).replace("|", "/")
                lines.append(f"| {r['aspect']} | {r['track']} | {label} (`{r['id']}`) | {fr} | `{r['file']}` | {r['change']} |")
            lines.append("")
        else:
            lines += ["Nothing in this package is rendered only.", ""]
        return "\n".join(lines)
