"""The E1 Premiere assembly inside deliver's package (B3): what an editor opens in Premiere and keeps cutting in.

Built from what deliver already made (the conformed media, the sound run, the type runs, the motion layers) plus:

- originals/   every source the shots use, whole (decision D2): the picture stream copied untouched, the sound
               rewrapped to stereo PCM 48 kHz, so originals, proxies and conformed copies share one audio layout and a
               relink between them never raises Premiere's channel-count modal
- proxies/     a ProRes Proxy for each heavy original (D6: above 1080p, or HEVC), attached on import
- dialogue/    each source's sound cleaned whole (the sound capability's own chain for its role) and levelled to the
               master (D3): A1 holds one clip per shot cut from these, linked to its picture, with handles
- stems/sfx_NN one file per sound effect: A3 holds one clip per effect
- layers/      captions only and titles only (when the ad has titles), so caption pages and titles are separate clips;
               and (B7.3) a rendered clip for each move, speed change or transition no recorded Premiere proves
- xml/         per aspect and machine root: `<name>_<aspect>_<root>.xml` on the originals with the crop as a native
               Scale (D1), and `..._conformed.xml` on the conformed copies (the route ADOBE-00 proved)

Every element gets a stable id (the EDL's `id` when given, as B1 passes its item ids), a level (native, rendered,
missing, relink) and its handles, for handoff.json.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..edit import synth as S
from ..media import ffmpeg
from ..safety import media_arg
from . import fcp7 as X
from . import mediainfo as MI
from . import moves as MV
from . import nativemotion as NM
from .adobe import mapping as MAP
from .adobe.edits import rewrap

AUDIO_TRACKS = ("A1 dialogue (per shot)", "A2 music", "A3 sfx (per effect)", "A4 music source (off)")
AUDIO_TRACKS_KEYS = ("A1 dialogue (per shot)", "A2 music stem (reference, off)", "A3 sfx (per effect)", "A4 music source (level keys)")


PRESET_NAMES = ("00 - Match Source - High bitrate.epr", "H264 Match Source - High bitrate.epr")


def safe_name(name: str, used: set) -> str:
    """A file name kept as the source had it (spaces and non-Latin letters stay), minus path separators and
    characters Windows refuses; made unique."""
    stem, ext = Path(name).stem, ".mov"
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .") or "source"
    out, k = stem + ext, 2
    while out.lower() in used:
        out, k = f"{stem} ({k}){ext}", k + 1
    used.add(out.lower())
    return out


def find_preset() -> Path | None:
    """Adobe's own H.264 "Match Source - High bitrate" preset on this machine (the sequence's frame size: 1080 wide)."""
    roots = [Path("/Applications"), Path("C:/Program Files/Adobe")]
    for r in roots:
        if not r.is_dir():
            continue
        for app in sorted(r.glob("Adobe Media Encoder*"), reverse=True) + sorted(r.glob("Adobe Premiere Pro*"), reverse=True):
            for name in PRESET_NAMES:
                hits = sorted(app.rglob(name))
                if hits:
                    return hits[0]
    return None


def proxy(src: Path, dst: Path) -> Path:
    """ProRes 422 Proxy, upright, half the display size (even sides), source rate and timing kept, stereo PCM."""
    i = MI.info(src)
    args = ["-y", "-loglevel", "error", "-i", media_arg(src), "-map", "0:v:0"]
    if i.get("has_audio"):
        args += ["-map", "0:a:0", "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"]
    args += ["-vf", "scale=trunc(iw/4)*2:trunc(ih/4)*2:flags=bicubic,format=yuv422p10le", "-fps_mode", "passthrough",
             "-c:v", "prores_ks", "-profile:v", "0", "-vendor", "apl0"]
    with ffmpeg.atomic_output(dst) as tmp:
        ffmpeg.run(args + ["-f", "mov", media_arg(tmp)])
    return dst


def clean_source(src: Path, chain: list[str], out: Path) -> Path:
    """A source's whole sound through a role's filter chain, stereo float WAV at 48 kHz (no level yet)."""
    with ffmpeg.atomic_output(out) as tmp:
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-map", "0:a:0", "-af", ",".join(chain), "-ac", "2", "-ar", str(S.SR),
                    "-c:a", "pcm_f32le", "-f", "wav", media_arg(tmp)])
    return out


def keyed_music_rows(src_in: int) -> list[str]:
    """The tested operations keyed music relies on: the stereo pair (writer), keys on the pair, level keys, and keys on
    a clip that starts inside its file when it does."""
    return ["xml.import", "xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.keyframes.level"] + (
        ["xml.keyframes.level.in_point"] if src_in else [])


def unproven_rows(rows: list[str], folder=None) -> list[str]:
    """The rows no recorded Premiere table holds as a pass together: [] when one table proves them all, else the rows
    the best table lacks (every row when there is no table). Preflight still checks the Premiere a package opens on."""
    from .adobe import capability as CAPS

    best = list(rows)
    for doc in CAPS.all_tables(folder):
        if doc.get("app") != "premiere":
            continue
        ops = doc.get("operations") or {}
        miss = [r for r in rows if (ops.get(r) or {}).get("status") != "pass"]
        if len(miss) < len(best):
            best = miss
    return best


def needs_two_channel(info: dict) -> str | None:
    """Why an audio file cannot go into the XML as it is, or None. Premiere plays a one-channel file placed by FCP7 XML
    on the left only (live probe, 14 Dec 2026); a file with other streams beside its sound (a picture, or more than one
    sound) leaves which sound Premiere takes to Premiere, where Luigi's render takes ffmpeg's pick."""
    n, k = info.get("channels"), info.get("audio_streams", 1)
    if not n:
        return None
    if n != 2:
        return f"{n} channel{'s' if n != 1 else ''}"
    if k > 1:
        return f"{k} sound streams"
    if info.get("has_video"):
        return "a picture beside its sound"
    return None


def two_channel(src: Path, dst: Path, info: dict) -> dict:
    """A two-channel copy of an audio file the XML cannot place as it is (needs_two_channel), made exactly as Luigi's
    render reads the same file (synth.decode): ffmpeg's own choice of sound stream, `-ac 2`, 32-bit float, at the
    file's rate and length. So the copy is the very samples the master was mixed from, and a level or keys set from
    the render's gain curve sound in Premiere as in the master. One channel: on both sides, 3 dB down each (ffmpeg's
    -ac 2); more than two: ffmpeg's standard mix. Returns the recipe's parameters."""
    with ffmpeg.atomic_output(dst) as tmp:
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vn", "-sn", "-dn", "-ac", "2", "-c:a", "pcm_f32le", "-f", "wav", media_arg(tmp)])
    return {"step": "two-channel copy", "why": needs_two_channel(info), "channels_in": info.get("channels"), "streams_in": info.get("audio_streams", 1),
            "codec": "pcm_f32le", "sample_rate": info.get("sample_rate"), "how": "ffmpeg -ac 2 to 32-bit float, as Luigi's render reads the file"}


def fit_gain(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """The one gain g minimising |target - g * cand| over all (cand, target) pairs."""
    num = sum(float(np.sum(c * t)) for c, t in pairs)
    den = sum(float(np.sum(c * c)) for c, _ in pairs)
    return num / den if den > 1e-12 else 1.0


def db(x: float) -> float:
    return float(20 * np.log10(max(abs(x), 1e-9)))


class E1:
    """Collects the package's files and elements while deliver builds them; `xml()` writes the sequences."""

    def __init__(self, pkg: Path, name: str, fps: float, frames: int, aspects: list[str], sizes: dict, tags: dict):
        self.pkg, self.name, self.fps, self.frames = pkg, name, fps, frames
        self.rate = MI.rate_of(fps) or f"{int(round(fps))}/1"
        self.aspects, self.sizes, self.tags = aspects, sizes, tags
        self.assets: dict = {}       # slot -> asset record
        self.elements: list = []
        self.notes: list = []
        self.checks: list = []
        self.seqs: dict = {}         # (aspect, variant) -> X.Sequence
        self.audio: dict = {}        # per-shot dialogue {(slot, role): {"file", "gain"}}
        self.sfx: list = []
        self.captions: dict = {}     # aspect -> {"file", "pages": [(in, out, text)]}
        self.titles: dict = {}       # aspect -> {"file", "titles": [(in, out, text, id)]}
        self.music_src: Path | None = None
        self.music_play: Path | None = None     # what the XML places for the music source: itself, or its two-channel copy
        self.derived: dict = {}                 # package-relative path -> recipe params of each derived audio file
        self.music_keys: dict | None = None  # B7: {"src_in": frames, "keys": [(file frame, gain)]}: ducking as Volume keyframes on the music source
        self.slot_of: dict = {}      # shot / cutaway id -> its slot in the aspect last built
        # B7.2: titles placed as templates. aspect -> {title id: {"style", "style_data", "template", "placed", "font", "rows"}},
        # set by deliver only for titles every row of which a recorded table proves; build() turns each into a fill plan
        self.title_templates: dict = {}
        self.title_plans: dict = {}  # aspect -> {title id: fill plan}
        self.plans: dict = {}        # B7.3: aspect -> {element id: nativemotion.plan entry}
        self.fallback: dict = {}     # B7.3: (aspect, element id) -> package-relative rendered clip of an element that fell back
        self.fallback_recipes: dict = {}  # B7.7: "layer:<file>" -> the recipe of each fallback clip (deliver fills it)
        self.motion_written: dict = {}  # B7.3: (aspect, element id, variant) -> what was written per property

    # ------------------------------------------------------------------ media
    def originals(self, slots: dict[str, Path], used: set[str]) -> None:
        """Copy every used source whole into originals/ (D2) and make proxies for the heavy ones (D6)."""
        names: set = set()
        (self.pkg / "originals").mkdir(exist_ok=True)
        for s in sorted(used):
            src = Path(slots[s])
            inf = MI.info(src)
            if not inf.get("has_video"):
                continue
            out = self.pkg / "originals" / safe_name(src.name, names)
            rewrap(src, out, 2 if inf.get("has_audio") else 0)
            oi = MI.info(out)
            rec = {"slot": s, "original_path": str(src), "file": f"originals/{out.name}", "display": oi.get("display"),
                   "rate": oi.get("rate"), "vcodec": oi.get("vcodec"), "rotation": oi.get("rotation", 0), "channels": oi.get("channels", 0),
                   "source_channels": inf.get("channels", 0), "frames": int(np.floor(float(oi.get("duration") or 0) * self.fps + 1e-6)),
                   "conformed": {}, "proxy": None, "hdr": oi.get("hdr"), "dolby_vision": oi.get("dolby_vision", False)}
            if MI.heavy(oi):
                (self.pkg / "proxies").mkdir(exist_ok=True)
                pr = proxy(out, self.pkg / "proxies" / f"{out.stem}_proxy.mov")
                rec["proxy"] = f"proxies/{pr.name}"
            self.assets[s] = rec

    def conformed(self, aspect: str, slot: str, path: Path) -> None:
        if slot in self.assets:
            self.assets[slot]["conformed"][aspect] = f"media/{path.name}"
            self.assets[slot].setdefault("conformed_frames", {})[aspect] = max(1, int(round(ffmpeg.duration(path) * self.fps)))

    def dialogue(self, edl: dict, slots: dict, chains: dict, roles_auto: str, stems: dict[str, Path]) -> None:
        """Per-shot dialogue (D3): each (source, role) cleaned whole, levelled so the shots sum to the master's
        dialogue, product and ambience stems; a per-clip level carries what one gain cannot."""
        (self.pkg / "dialogue").mkdir(exist_ok=True)
        tgt = None
        for k in ("dialogue", "product", "ambience"):
            if k in stems and Path(stems[k]).is_file():
                x = S.decode(stems[k])
                tgt = x if tgt is None else tgt[: min(len(tgt), len(x))] + x[: min(len(tgt), len(x))]
        n = int(round(self.frames / self.fps * S.SR))
        tgt = S.fit_len(tgt, n) if tgt is not None else np.zeros((n, 2), np.float32)
        groups: dict = {}
        for e in edl["events"]:
            if not e["audio"] or not MI.info(slots[e["audio"]]).get("has_audio"):
                continue
            role = e.get("role", "auto")
            role = roles_auto if role == "auto" else role
            if role not in chains:
                continue
            groups.setdefault((e["audio"], role), []).append(e)
        rebuilt = np.zeros_like(tgt)
        for (slot, role), evs in groups.items():
            src = Path(slots[slot])
            raw_f = self.pkg / "dialogue" / f"_{slot}_{role}_raw.wav"
            clean_source(src, chains[role], raw_f)
            x = S.decode(raw_f)
            pairs = []
            for e in evs:
                a, b = int(round(e["in_f"] / self.fps * S.SR)), int(round(e["out_f"] / self.fps * S.SR))
                t0 = int(round(e["tl_f"] / self.fps * S.SR))
                seg = S.fit_len(x[a:b], b - a)
                pairs.append((seg, tgt[t0:t0 + (b - a)]))
            g = fit_gain(pairs)
            g = g if 1e-4 < g < 100 else 1.0
            name = f"{slot}_{role}_{re.sub(r'[^A-Za-z0-9]+', '_', src.stem).strip('_').lower()[:24] or slot}.wav"
            S.write_wav(self.pkg / "dialogue" / name, x * g)
            raw_f.unlink(missing_ok=True)
            for e, (seg, t) in zip(evs, pairs, strict=True):
                lv = fit_gain([(seg * g, t)])
                lv = 1.0 if not (0.05 < lv < 3.9) or abs(db(lv)) < 0.5 else lv
                t0 = int(round(e["tl_f"] / self.fps * S.SR))
                rebuilt[t0:t0 + len(seg)] += seg * g * lv
                self.audio[e["i"]] = {"file": f"dialogue/{name}", "level": None if lv == 1.0 else round(lv, 4), "role": role,
                                      "frames": int(np.floor(len(x) / S.SR * self.fps + 1e-6))}
        rms = float(np.sqrt(np.mean(tgt ** 2)))
        if rms > 1e-6:
            null = db(float(np.sqrt(np.mean((tgt - rebuilt) ** 2))) / rms)
            ok = null <= -10.0
            self.checks.append({"check": "per-shot dialogue sums to the master's dialogue stems", "ok": ok,
                                "detail": f"null {null:.1f} dB (A1's clips against the dialogue, product and ambience stems; at most -10 dB)"})

    def sfx_clips(self, report: dict, sound_dir: Path) -> None:
        (self.pkg / "stems").mkdir(exist_ok=True)
        for j, s in enumerate(report.get("sfx", [])):
            if not s.get("file"):
                continue
            src = sound_dir / s["file"]
            x = S.decode(src)
            start = float(s["start"])
            f0 = int(np.floor(start * self.fps + 1e-9))
            pad = int(round((start - f0 / self.fps) * S.SR))  # sample accurate: the clip starts on a frame, its sound a few samples in
            y = np.concatenate([np.zeros((pad, 2), np.float32), x]) if pad > 0 else x
            name = f"{self.name}_sfx_{j:02d}_{re.sub(r'[^a-z0-9]+', '_', s['kind'].lower())}.wav"
            S.write_wav(self.pkg / "stems" / name, y)
            frames = max(1, int(np.ceil(len(y) / S.SR * self.fps)))
            frames = min(frames, self.frames - f0)
            if frames > 0:
                self.sfx.append({"id": f"sfx-{j + 1}", "file": f"stems/{name}", "at": f0, "frames": frames,
                                 "file_frames": max(frames, int(np.ceil(len(y) / S.SR * self.fps))), "kind": s["kind"], "why": s.get("why", "")})

    def caption_pages(self, aspect: str, file: Path, captions_json: dict) -> None:
        pages = []
        for k, pg in enumerate(captions_json.get("pages", [])):
            a, b = int(round(float(pg["start"]) * self.fps)), int(round(float(pg["end"]) * self.fps))
            b = min(b, self.frames)
            if pages and a < pages[-1][1]:
                a = pages[-1][1]
            if b > a:
                text = pg.get("text") or " ".join(w.get("word", w.get("text", "")) for w in pg.get("words", []))
                pages.append((a, b, text.strip(), f"cap-{k + 1}"))
        self.captions[aspect] = {"file": f"layers/{file.name}", "pages": pages}

    def title_clips(self, aspect: str, file: Path, titles: list[dict]) -> None:
        out = []
        for k, t in enumerate(sorted(titles, key=lambda t: float(t["start"]))):
            a, b = int(round(float(t["start"]) * self.fps)), min(self.frames, int(round(float(t["end"]) * self.fps)))
            if out and a < out[-1][1]:
                a = out[-1][1]
            if b > a:
                out.append((a, b, str(t.get("text", "")), str(t.get("id") or f"title-{k + 1}"), t))
        self.titles[aspect] = {"file": f"layers/{file.name}", "titles": out}

    # ------------------------------------------------------------------ sequences
    def build(self, edl: dict, media: dict, clip_for, motion: dict, stems: dict[str, Path]) -> None:
        for a in self.aspects:
            w, h = self.sizes[a][:2]
            for variant in ("originals", "conformed"):
                seq = X.Sequence(name=f"{self.name}_{self.tags[a]}" + ("" if variant == "originals" else "_conformed"),
                                 width=w, height=h, rate=self.rate, frames=self.frames)
                tpl = self.title_templates.get(a) or {}
                vt = ["shots", "cutaways"] + (["motion"] if motion.get(a) else []) + (["titles"] if self.titles.get(a, {}).get("titles") else []) + \
                    (["title templates"] if tpl else []) + ["captions"]
                seq.video_tracks = [f"V{i + 1} {n}" for i, n in enumerate(vt)]
                lanes = self._sfx_lanes()
                keyed = bool(self.music_src and self.music_keys)
                names = AUDIO_TRACKS_KEYS if keyed else AUDIO_TRACKS
                seq.audio_tracks = list(names[:3]) + ([names[3]] if self.music_src else [])
                extra = max(lanes.values(), default=0)
                seq.audio_tracks += [f"A{len(seq.audio_tracks) + k} sfx (overlapping)" for k in range(1, extra + 1)]
                self._shots(seq, a, edl, media, clip_for, variant)
                ti = 2
                for ml in motion.get(a, []):
                    f = self._file(seq, f"layers/{ml['file'].name}", ml["frames"], alpha=True, audio=False)
                    seq.add(X.Clip(id=f"motion-{re.sub(r'[^a-z0-9]+', '-', ml['label'].lower()).strip('-')}", name=f"{ml['label']} (rendered)", file=f.id, kind="video",
                                   track=ti, tl_in=ml["at_f"], tl_out=min(self.frames, ml["at_f"] + ml["frames"]), src_in=0))
                if motion.get(a):
                    ti += 1
                if self.titles.get(a, {}).get("titles"):
                    f = self._file(seq, self.titles[a]["file"], self.frames, alpha=True, audio=False)
                    for (t0, t1, text, tid, t) in self.titles[a]["titles"]:
                        seq.add(X.Clip(id=tid, name=f"title: {text[:40]}", file=f.id, kind="video", track=ti, tl_in=t0, tl_out=t1, src_in=t0))
                        if tid in tpl and variant == "originals":  # B7.2: the template goes on the track above, this clip is its reference
                            self.title_plans.setdefault(a, {})[tid] = self._title_plan(a, tid, t, t0, t1, f"title: {text[:40]}", ti, ti + 1)
                    ti += 1 + (1 if tpl else 0)  # the title templates track stays empty in the XML: the bridge places each template there
                cp = self.captions.get(a)
                if cp:
                    f = self._file(seq, cp["file"], self.frames, alpha=True, audio=False)
                    for (p0, p1, text, cid) in cp["pages"]:
                        seq.add(X.Clip(id=cid, name=f"caption: {text[:40]}", file=f.id, kind="video", track=ti, tl_in=p0, tl_out=p1, src_in=p0))
                # A2 music, A3 sfx, A4 music source
                mf = self._file(seq, f"stems/{self.name}_music.wav", self.frames, video=False)
                seq.add(X.Clip(id="music", name="music (mixed, ducked)" + (" reference, off" if keyed else ""), file=mf.id, kind="audio", track=1, tl_in=0,
                               tl_out=self.frames, src_in=0, enabled=not keyed))
                for s in self.sfx:
                    f = self._file(seq, s["file"], s["file_frames"], video=False)
                    ln = lanes[s["id"]]
                    tr = 2 if ln == 0 else (3 if self.music_src else 2) + ln
                    seq.add(X.Clip(id=s["id"], name=f"sfx {s['kind']} {s['id'].split('-')[-1]}", file=f.id, kind="audio", track=tr, tl_in=s["at"], tl_out=s["at"] + s["frames"], src_in=0))
                if self.music_src:
                    play = self.music_play or self.music_src
                    mfr = int(np.floor(ffmpeg.duration(play) * self.fps))
                    f = self._file(seq, play.relative_to(self.pkg).as_posix(), mfr, video=False)
                    if keyed:  # the music itself, on, with its level, fades and ducking as Volume keyframes an editor can move
                        s0 = self.music_keys["src_in"]
                        seq.add(X.Clip(id="music-source", name="music source (ducking as level keys)", file=f.id, kind="audio", track=3, tl_in=0,
                                       tl_out=min(self.frames, mfr - s0), src_in=s0, level=self.music_keys["keys"][0][1], level_keys=self.music_keys["keys"]))
                    else:
                        seq.add(X.Clip(id="music-source", name="music source (unducked, off)", file=f.id, kind="audio", track=3, tl_in=0,
                                       tl_out=min(self.frames, mfr), src_in=0, enabled=False))
                for e in edl["events"]:
                    seq.markers.append((e["tl_f"], e["label"], f"shot {e['i'] + 1}"))
                for (t0, _t1, text, _tid, _t) in self.titles.get(a, {}).get("titles", []):
                    seq.markers.append((t0, f"title: {text[:40]}", ""))
                seq.markers.sort()
                self.seqs[(a, variant)] = seq

    def _sfx_lanes(self) -> dict:
        """Effects that overlap in time go on further SFX tracks (an FCP7 track holds one clip at a time)."""
        ends: list[int] = []
        out = {}
        for s in sorted(self.sfx, key=lambda s: s["at"]):
            k = next((i for i, e in enumerate(ends) if e <= s["at"]), None)
            if k is None:
                ends.append(0)
                k = len(ends) - 1
            ends[k] = s["at"] + s["frames"]
            out[s["id"]] = k
        return out

    def _file(self, seq: X.Sequence, rel: str, frames: int, video: bool = True, audio: bool | None = None, alpha: bool = False) -> X.File:
        fid = "f-" + re.sub(r"[^A-Za-z0-9]+", "-", rel).strip("-")[:60]
        if fid in seq.files:
            return seq.files[fid]
        p = self.pkg / rel
        inf = MI.info(p) if p.exists() else {}
        disp = inf.get("display") or [seq.width, seq.height]
        has_a = inf.get("has_audio", False) if audio is None else audio
        return seq.add_file(X.File(id=fid, path=rel, frames=frames, rate=inf.get("rate") or self.rate, width=disp[0], height=disp[1],
                                   has_video=video and inf.get("has_video", True), has_audio=has_a, channels=inf.get("channels") or 2, alpha=alpha))

    def _picture_clip(self, seq, a, e, eid, kind, track, tl_in, tl_out, media, clip_for, variant, link=None) -> X.Clip:
        """A shot's or cutaway's picture clip: on its media as before, with its native move or speed (B7.3), or the
        rendered clip it fell back to."""
        pl = self.plans.get(a, {}).get(eid)
        if pl is not None and not pl["native"]:
            rel = self.fallback[(a, eid)]
            f = self._file(seq, rel, tl_out - tl_in, alpha=kind == "cutaway", audio=False)
            return seq.add(X.Clip(id=eid, name=f"{e['label']} (rendered)", file=f.id, kind="video", track=track, tl_in=tl_in, tl_out=tl_out, src_in=0, link=link))
        f, scale = self._media_file(seq, a, clip_for(e, a), media, variant)
        c = X.Clip(id=eid, name=e["label"], file=f.id, kind="video", track=track, tl_in=tl_in, tl_out=tl_out, src_in=e["in_f"], scale=scale, link=link)
        if pl is not None:
            if e.get("speed"):
                c.speed = e["speed"]
            if e.get("move"):
                motion, opacity, written = NM.params(e["move"], pl["ease"], e["in_f"], scale if scale is not None else 100.0, self.fps, (seq.width, seq.height))
                c.motion, c.opacity = motion, opacity
                self.motion_written[(a, eid, variant)] = written  # the two XMLs can differ: bezier keys only at the proven fit
        return seq.add(c)

    def _transitions(self, seq, a) -> None:
        """Each transition: native (a centred transitionitem), or its rendered clip on V1 between the two shots, each
        trimmed back by half its length (B7.3)."""
        for tid, pl in self.plans.get(a, {}).items():
            if pl["kind"] != "transition":
                continue
            half = pl["frames"] // 2
            if pl["native"]:
                seq.transitions.append(X.Transition(0, pl["cut"], pl["frames"], dict(MAP.effect(pl["effects"][0])["xml"])))
                continue
            ca, cb = (next(c for c in seq.clips if c.id == i and c.kind == "video") for i in pl["between"])
            ca.tl_out, cb.tl_in, cb.src_in = ca.tl_out - half, cb.tl_in + half, cb.src_in + half
            f = self._file(seq, self.fallback[(a, tid)], pl["frames"], audio=False)
            seq.add(X.Clip(id=tid, name=f"{pl['effects'][0].split('.')[-1].replace('_', ' ')} (rendered)", file=f.id, kind="video", track=0,
                           tl_in=pl["cut"] - half, tl_out=pl["cut"] + half, src_in=0))

    def _shots(self, seq, a, edl, media, clip_for, variant) -> None:
        w, h = seq.width, seq.height
        for e in edl["events"]:
            s = clip_for(e, a)
            eid = e.get("id") or f"shot-{e['i'] + 1}"
            link = f"g-{eid}" if e["i"] in self.audio else None
            self.slot_of[eid] = s
            self._picture_clip(seq, a, e, eid, "shot", 0, e["tl_f"], e["tl_f"] + e["dur_f"], media, clip_for, variant, link)
            if e["i"] in self.audio:
                d = self.audio[e["i"]]
                df = self._file(seq, d["file"], d["frames"], video=False)
                seq.add(X.Clip(id=f"{eid}-dialogue", name=f"{e['label']} dialogue", file=df.id, kind="audio", track=0, tl_in=e["tl_f"],
                               tl_out=e["tl_f"] + e["out_f"] - e["in_f"], src_in=e["in_f"], level=d["level"], link=link))
        for c in edl["cutaways"]:
            s = clip_for(c, a)
            cid = c.get("id") or f"cutaway-{c['j'] + 1}"
            self.slot_of[cid] = s
            self._picture_clip(seq, a, c, cid, "cutaway", 1, c["tl_f"], c["tl_f"] + c["dur_f"], media, clip_for, variant)
        self._transitions(seq, a)
        del w, h

    def _media_file(self, seq, a, slot, media, variant):
        rec = self.assets.get(slot)
        if variant == "originals" and rec:
            dw, dh = rec["display"]
            scale = max(seq.width / dw, seq.height / dh) * 100.0
            f = seq.add_file(X.File(id=f"orig-{slot}", path=rec["file"], frames=rec["frames"], rate=rec["rate"] or self.rate, width=dw, height=dh,
                                    has_audio=rec["channels"] > 0, channels=rec["channels"] or 2))
            return f, round(scale, 4)
        pth = media[(a, slot)]
        frames = max(1, int(round(ffmpeg.duration(pth) * self.fps)))
        return self._file(seq, f"media/{pth.name}", frames), None

    # ------------------------------------------------------------------ out
    def write_xml(self, roots: dict[str, str]) -> dict:
        out = {}
        (self.pkg / "xml").mkdir(exist_ok=True)
        for (a, variant), seq in self.seqs.items():
            for rn, rp in roots.items():
                name = f"{self.name}_{self.tags[a]}_{rn}" + ("" if variant == "originals" else "_conformed") + ".xml"
                (self.pkg / "xml" / name).write_text(X.to_xml(seq, rp), encoding="utf-8")
                out[(a, variant, rn)] = self.pkg / "xml" / name
        return out

    def preset(self) -> str | None:
        """Adobe's H.264 Match Source - High bitrate preset with captions left out of the export (DoCaptions false): the
        styled caption pages are the picture's captions; with Adobe's default the native caption track is burned in too
        (found in the Premiere 2027 acceptance)."""
        p = find_preset()
        if p is None:
            self.notes.append("Adobe's H.264 Match Source - High bitrate preset was not found here: export with it from Premiere's own list, "
                              "with Captions set to None")
            return None
        (self.pkg / "presets").mkdir(exist_ok=True)
        dst = self.pkg / "presets" / "Luigi H264 Match Source - High bitrate (no captions).epr"
        text = p.read_text(encoding="utf-8", errors="replace")
        if "<DoCaptions>true</DoCaptions>" in text:
            text = text.replace("<DoCaptions>true</DoCaptions>", "<DoCaptions>false</DoCaptions>", 1)
        else:
            self.notes.append("the export preset has no DoCaptions switch: set Captions to None when exporting")
        dst.write_text(text, encoding="utf-8")
        return f"presets/{dst.name}"

    def _title_plan(self, a: str, tid: str, t: dict, t0: int, t1: int, ref_name: str, ref_track: int, track: int) -> dict:
        from .adobe import titles as TT

        info = self.title_templates[a][tid]
        w, h = self.sizes[a][:2]
        return TT.fill_plan(t, title_id=tid, style_id=info["style"], style=info["style_data"], template=info["template"], w=w, h=h, fps=self.rate,
                            tl_in=t0, tl_out=t1, placed=info["placed"], reference={"name": ref_name, "track": ref_track, "start": t0}, track=track,
                            font=info["font"], tp=info.get("type_params"), unit=info.get("unit", "fraction"))

    def _template_element(self, a: str, c, ref: dict, vt: list[str]) -> dict:
        """B7.2: the placed template clip as its own element (the contract in docs/B7_TITLES.md). It is not in the XML:
        `luigi premiere titles` places it on the title templates track, named `title template: <title id>`."""
        info, plan = self.title_templates[a][c.id], self.title_plans[a][c.id]
        return {"id": ref["template_element"], "kind": "title_template", "aspect": a, "name": f"title template: {c.id}",
                "track": vt[plan["track"]].split(" ")[0], "tl": {"in": c.tl_in, "out": c.tl_out}, "level": "template", "mode": "template",
                "enabled": True, "relies_on": list(info["rows"][0]) + list(info["rows"][1]),
                "template": dict(info["template"], style=info["style"]), "fill": plan, "fonts": [info["style_data"]["look"]["family"]],
                "definition": dict(ref.get("definition") or {}), "reference": c.id, "regen": None,
                "regen_why": "a Motion Graphics template: change it in Essential Graphics, or rebuild its style (luigi premiere title-build)",
                "note": "placed by `luigi premiere titles`, not by the XML; words, colours, size and place in Essential Graphics"}

    def _motion_record(self, a, pl: dict, edl: dict) -> dict:
        """What handoff.json says of an element's B7.3 effects: the mapping entries, the rows they rely on, and for a
        native move the keys written per property; for one that fell back, why, and its mode."""
        rec: dict = {"effects": list(pl["effects"]), "relies_on": ["xml.import"] + [r for r in pl["relies_on"] if r != "xml.import"]}
        if pl["kind"] == "transition":
            rec.update(cut=pl["cut"], frames=pl["frames"], between=list(pl["between"]))
        else:
            e = next(x for x in edl["events"] + edl["cutaways"] if (x.get("id") or (f"shot-{x['i'] + 1}" if "i" in x else f"cutaway-{x['j'] + 1}")) == pl["id"])
            if e.get("move"):
                rec["move"] = MV.summary(e["move"])
                if pl["native"]:
                    rec["move_written"] = self.motion_written.get((a, pl["id"], "originals"), {})
                    conf = self.motion_written.get((a, pl["id"], "conformed"))
                    if conf is not None and conf != rec["move_written"]:
                        rec["move_written_conformed"] = conf
            if e.get("speed"):
                rec["speed"] = e["speed"]
        if pl["native"]:
            rec["mode"] = "native"
        else:
            key = f"layer:{self.fallback.get((a, pl['id']))}"
            if key in self.fallback_recipes:
                rec.update(mode="rendered", why=pl["why"], relies_on=["xml.import"], regen=key)
            else:
                rec.update(mode="rendered", why=pl["why"], relies_on=["xml.import"],
                           regen=None, regen_why="a clip deliver renders from the EDL in place of the native form (B7.3): deliver again to change it")
        return rec

    @staticmethod
    def _slot(a, cid, edl, clip_for):
        for e in edl["events"]:
            if (e.get("id") or f"shot-{e['i'] + 1}") == cid:
                return clip_for(e, a)
        for c in edl["cutaways"]:
            if (c.get("id") or f"cutaway-{c['j'] + 1}") == cid:
                return clip_for(c, a)
        return None

    def element_records(self, edl: dict, motion: dict, clip_for) -> list[dict]:
        """One record per element per aspect for handoff.json, read from the originals sequences."""
        out = []
        for a in self.aspects:
            seq = self.seqs[(a, "originals")]
            vt, at = seq.video_tracks, seq.audio_tracks
            for c in seq.clips:
                f = seq.files[c.file]
                kind = ("transition" if c.id.startswith("transition-") else "shot" if c.kind == "video" and c.track == 0 else "cutaway" if c.kind == "video" and c.track == 1
                        else "dialogue" if c.kind == "audio" and c.track == 0 else "music" if c.id == "music" else "music_source" if c.id == "music-source"
                        else "sfx" if c.id.startswith("sfx-") else "audio" if c.kind == "audio" else "caption_page" if c.id.startswith("cap-") else "motion" if c.id.startswith("motion-") else "title")
                rendered = kind in ("caption_page", "title", "motion")
                src_out = c.src_in + (c.tl_out - c.tl_in) * X._k(c)  # a sped clip plays its length times its speed of source
                src_out = int(src_out) if float(src_out).is_integer() else round(src_out, 3)
                rec = {"id": c.id, "kind": kind, "aspect": a, "name": c.name, "track": (vt if c.kind == "video" else at)[c.track].split(" ")[0],
                       "tl": {"in": c.tl_in, "out": c.tl_out}, "src": {"file": f.path, "in": c.src_in, "out": src_out},
                       "handles": {"head": c.src_in, "tail": max(0, f.frames - src_out)},
                       "level": "rendered" if rendered else "native", "enabled": c.enabled}
                if kind in ("shot", "cutaway"):
                    rec["slot"] = self._slot(a, c.id, edl, clip_for)
                pl = self.plans.get(a, {}).get(c.id)
                if pl is not None:  # B7.3: the element's moves, speed or transition, native or the clip it fell back to
                    rec.update(self._motion_record(a, pl, edl))
                    if not pl["native"]:
                        rec["level"] = "rendered"
                if c.scale is not None:
                    rec["scale"] = c.scale
                if c.level is not None:
                    rec["audio_level"] = c.level
                if c.kind == "audio":  # B7: a stereo pair in the XML (fcp7's note); proven only by the writer's own probe row
                    rec["relies_on"] = ["xml.import", "xml.audio.stereo.writer"] + (["xml.audio.stereo.writer.mono_file"] if f.channels < 2 else [])
                if c.link:
                    rec["link"] = c.link
                if kind == "title":
                    t = next((x[4] for x in self.titles[a]["titles"] if x[3] == c.id), {})
                    rec["definition"] = {k: t[k] for k in ("text", "font", "size", "colour", "color", "start", "end", "role", "style") if k in t}
                    plan = (self.title_plans.get(a) or {}).get(c.id)
                    if plan:  # B7.2: this rendered clip is the reference of a template element (below), switched off once that is placed
                        rec["template_element"] = f"{c.id}-template"
                        rec["switch_off_when_placed"] = True
                        rec["note"] = (f"the rendered reference of {c.id}-template (the Motion Graphics template on the title templates track): "
                                       "on as imported; `luigi premiere titles` switches it off once the template is placed and every control read back")
                if kind in ("caption_page",):
                    rec["note"] = "styled caption page (rendered); the words are also on the native caption track"
                keyed = bool(self.music_src and self.music_keys)
                if kind == "music":
                    rec["note"] = ("the mixed music stem, ducking baked in: the reference for the keyed music source on A4, switched off" if keyed else
                                   "the mixed music stem, ducking baked in; no tail past the film's end (the unducked source is on A4)")
                if kind == "music_source" and keyed:
                    rec["level_keys"] = len(c.level_keys or [])
                    rec["relies_on"] = keyed_music_rows(self.music_keys["src_in"])  # extends the audio rows above
                    rec["note"] = "the music file itself with its level, fades and ducking as Volume keyframes: move a key or change the level in Premiere"
                out.append(rec)
                if kind == "title" and rec.get("template_element"):
                    out.append(self._template_element(a, c, rec, vt))
            for tid, pl in self.plans.get(a, {}).items():  # a native transition is no clip: its own record
                if pl["kind"] == "transition" and pl["native"]:
                    out.append({"id": tid, "kind": "transition", "aspect": a, "name": pl["effects"][0].split(".")[-1].replace("_", " "), "track": "V1",
                                "tl": dict(pl["tl"]), "level": "native", "enabled": True, **self._motion_record(a, pl, edl)})
            out.append({"id": f"captions-{self.tags[a]}", "kind": "captions", "aspect": a, "track": "C1", "level": "native",
                        "src": {"file": f"captions/{self.name}_{self.tags[a]}.srt"},
                        "note": "native caption track, editable by hand in Premiere (E1); created from the SRT on import"})
        return out
