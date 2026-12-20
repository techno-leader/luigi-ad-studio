"""sound: the mix of a cut. Dialogue cleaned and levelled, music ducked under speech, sound effects at the cuts and on
beats, three stems out (dialogue, music, sfx) and a master at -14 LUFS integrated with true peak under -1 dBTP.

    run("sound", {"src": cut.mp4, "music": bed.wav, "transcript": words.json},
        {"music_licence": "luigi/synth-music", "cuts": [5.7, 8.9], "sfx": {"events": [{"at": "downbeat:4", "kind": "hit"}]}})

- source roles (1.1): every source is dialogue, product or ambience, and each is treated as what it is.
    dialogue  high-passed at 80 Hz, gently compressed (ffmpeg), levelled to `dialogue_lufs`; its speech ducks the music
    product   pump clicks, pours, rubs, ASMR: only a 30 Hz rumble cut, no compression, levelled to `product_lufs` (1.2: measured while it plays); each
              product sound dips the music by `duck.product_db` (-12 dB, 1.2) so it is heard, except under speech, and sounds closer than `product_merge`
              seconds share one dip (the bed does not pump between clicks). 1.2: with a video src and `product_follow`
              "motion", the product sound follows the picture's local motion (the 95th percentile block change over the
              median, so a slow camera drift does not count): it fades out when the movement stops and is louder where
              there is more movement, over `follow_range_db`
    ambience  room tone: rumble cut, levelled to `ambience_lufs` and at least `ambience_below_music_lu` under the music
              (1.2: room tone never masks the bed), never ducks anything
  The src's own sound takes `role` (auto: dialogue when the transcript has words or the sound is voiced like speech,
  else product), and `roles` spans [{"start", "end", "role"}] override it in time (deliver passes the EDL's per-event
  roles). Separate stems may come in as `voice` (dialogue), `product` and `ambience` inputs, each with its licence in
  `licences` ({"voice": "<licences.json entry>", ...}).
- speech regions: from the transcript's words when given (exact), else an energy voice detector (VAD) on the dialogue
  role only (b-roll with no transcript never ducks the music on pump clicks and pours)
- music: the `music` input (its licence must be registered: `music_licence` names its entry in licences.json), or with
  no music input and `bed` set, our own synthesised placeholder bed (luigi/synth-music); levelled to `music_lufs`,
  faded in and out, ducked by `duck.db` under speech with attack and release, never below the floor under speech:
  `duck.floor_lufs` (-29) and at most `duck.max_below_lu` (6 LU, 1.2) under the speech, whichever is higher (measured;
  the dip is made shallower until the bed stays audible)
- beats: the `beats` input (P1 beats.json), else P1 `beats` on the music (needs the ML environment), else the bed's grid
- sfx: our own synthesised placeholders (luigi/synth-sfx); a whoosh peaking on each cut, optional effects on every beat
  or downbeat, and events at seconds, `beat:N`, `downbeat:N` or `cut:N`, snapped to the nearest beat within `snap`
- stems: dialogue (dialogue role and voice), music, sfx (the effects stem: synthesised SFX, product and ambience), so
  dialogue + music + effects is the mix; product.wav and ambience.wav are also written as parts of the effects stem
- master: one gain to the target loudness, then a look-ahead true-peak limiter (4x oversampled peak detection) to
  `ceiling`, measured again (ffmpeg's EBU R128 meter) and corrected until within 0.3 LU. The stems carry the same gain
  (before the limiter), so they sum to the mix within the limiter's gain reduction, which is reported.

1.3: every sound effect is also written on its own (stems/sfx_NN.wav, with the stem gain; `start` and `file` in the
report's sfx list), so deliver can lay one clip per effect for the editor.

Loudness that matters is the loudness of the delivered file: `deliver` measures again on every muxed master. With a
video src, preview.mp4 (the picture with the mix) is measured here too.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...media import audio as A
from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from .. import synth as S
from ..contract import Capability, CapabilityError, Output
from ..registry import register

SR = S.SR
ROLES = ("auto", "dialogue", "product", "ambience", "none")
STEMS = ("voice", "product", "ambience")


def role_chains(p: dict) -> dict:
    """The ffmpeg filter chain for each source role (deliver uses the same chains on whole sources for the editor's
    per-shot dialogue clips)."""
    return {"dialogue": [f"highpass=f={int(p['highpass'])}", "lowpass=f=16000"] + (["acompressor=threshold=0.125:ratio=2.5:attack=10:release=150:makeup=1"] if p["compress"] else []),
            "product": ["highpass=f=30"], "ambience": ["highpass=f=30", "lowpass=f=16000"]}


def measure_arr(x: np.ndarray, work: Path, name: str = "_m.wav") -> dict:
    p = S.write_wav(work / name, x, bits=24)
    try:
        return A.measure(p)
    finally:
        p.unlink(missing_ok=True)


def true_peak_env(x: np.ndarray, over: int = 4) -> np.ndarray:
    """Per-sample peak of the 4x oversampled signal (both channels): what a true-peak meter sees, sample by sample."""
    n = len(x)
    if n == 0:
        return np.zeros(0, np.float32)
    X = np.fft.rfft(x, axis=0)
    up = np.fft.irfft(X, n=n * over, axis=0) * over
    a = np.abs(up).max(axis=1).reshape(n, over).max(axis=1)
    return np.maximum(a, np.abs(x).max(axis=1)).astype(np.float32)


def limit(x: np.ndarray, ceiling_db: float, look: float = 0.005, release: float = 0.08) -> tuple[np.ndarray, float]:
    """Look-ahead limiter on 1 ms blocks: the gain needed for the oversampled peak to stay under the ceiling, spread
    over the look-ahead before each peak and released smoothly. Returns (signal, max gain reduction dB)."""
    c = 10 ** (ceiling_db / 20)
    tp = true_peak_env(x)
    blk = SR // 1000
    nb = int(math.ceil(len(x) / blk))
    pad = np.zeros(nb * blk, np.float32)
    pad[: len(tp)] = tp
    need = np.minimum(1.0, c / np.maximum(pad.reshape(nb, blk).max(axis=1), 1e-9))
    k = max(1, int(look * 1000))
    ahead = need.copy()
    for j in range(1, k + 1):  # the gain must be down before the peak arrives
        ahead[:-j] = np.minimum(ahead[:-j], need[j:])
    g = np.empty(nb, np.float64)
    cur = 1.0
    rel = 1 - math.exp(-0.001 / release)
    for i in range(nb):
        cur = ahead[i] if ahead[i] < cur else cur + (ahead[i] - cur) * rel
        g[i] = cur
    gs = np.interp(np.arange(len(x)), np.arange(nb) * blk + blk / 2, g).astype(np.float32)
    gs = np.minimum(gs, np.repeat(ahead, blk)[: len(x)])  # never above the block's own need (interp can overshoot)
    gr = float(-20 * np.log10(max(float(gs.min()), 1e-9))) if len(gs) else 0.0
    return (x * gs[:, None]).astype(np.float32), round(gr, 2)


def master(x: np.ndarray, work: Path, lufs: float, tp: float, ceiling: float, tries: int = 5) -> tuple[np.ndarray, dict]:
    """Gain to the target, limit, measure, correct. Returns (mastered signal, report with the stem gain)."""
    m0 = measure_arr(x, work)
    if m0["I"] < -70:
        return x, {"I": m0["I"], "TP": m0["TP"], "LRA": m0["LRA"], "gain_db": 0.0, "limiter_gr_db": 0.0, "silent": True}
    gain = lufs - m0["I"]
    for _ in range(tries):
        y, gr = limit(x * (10 ** (gain / 20)), ceiling)
        m = measure_arr(y, work)
        if abs(m["I"] - lufs) <= 0.3 and m["TP"] <= tp:
            break
        gain += lufs - m["I"]
        if m["TP"] > tp:
            ceiling -= (m["TP"] - tp) + 0.2
    return y, {"I": m["I"], "TP": m["TP"], "LRA": m["LRA"], "gain_db": round(gain, 2), "limiter_gr_db": gr, "ceiling_db": round(ceiling, 2),
               "input_I": m0["I"]}


def merge(iv: list[tuple[float, float]], gap: float) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def subtract(iv: list[tuple[float, float]], cut: list[tuple[float, float]]) -> list[list[float]]:
    """The parts of the intervals `iv` outside every interval in `cut` (pieces shorter than 50 ms dropped)."""
    out = []
    for a, b in iv:
        pieces = [[a, b]]
        for c, e in cut:
            nxt = []
            for x, y in pieces:
                if e <= x or c >= y:
                    nxt.append([x, y])
                    continue
                if c > x:
                    nxt.append([x, c])
                if e < y:
                    nxt.append([e, y])
            pieces = nxt
        out += [[round(x, 3), round(y, 3)] for x, y in pieces if y - x >= 0.05]
    return out


def speech_from_words(words: list[dict], pre: float, hold: float) -> list[list[float]]:
    return merge([(max(0.0, float(w["start"]) - pre), float(w["end"]) + hold) for w in words], 0.3)


def vad(x: np.ndarray, frame: float = 0.02, above: float = 12.0, floor_db: float = -50.0, hang: float = 0.2, min_len: float = 0.12) -> list[list[float]]:
    """Energy voice activity: 20 ms frames louder than the noise floor (10th percentile) by `above` dB and over floor_db."""
    if len(x) == 0:
        return []
    m = x.mean(axis=1)
    fl = int(frame * SR)
    nf = len(m) // fl
    if nf == 0:
        return []
    e = 10 * np.log10(np.mean(m[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-12)
    noise = float(np.percentile(e, 10))
    on = (e > max(noise + above, floor_db))
    h = int(hang / frame)
    act = on.copy()
    for i in np.where(on)[0]:
        act[i:i + h + 1] = True
    iv, start = [], None
    for i, a in enumerate(act):
        if a and start is None:
            start = i
        if not a and start is not None:
            iv.append((start * frame, i * frame))
            start = None
    if start is not None:
        iv.append((start * frame, nf * frame))
    return [list(v) for v in merge(iv, 0.25) if v[1] - v[0] >= min_len]


def speech_score(x: np.ndarray, frame: float = 0.04) -> tuple[float, float]:
    """(voiced share, active share): of the frames louder than the noise floor by 12 dB, the share whose normalised
    autocorrelation peaks over 0.5 at a pitch lag (80 to 400 Hz). Speech is mostly voiced; clicks, pours and rubs are
    not (they are noise-like or transient)."""
    if len(x) < SR // 4:
        return 0.0, 0.0
    m = x.mean(axis=1)[:: SR // 16000] if SR % 16000 == 0 else x.mean(axis=1)
    sr = 16000 if SR % 16000 == 0 else SR
    fl = int(frame * sr)
    nf = len(m) // fl
    fr = m[: nf * fl].reshape(nf, fl)
    e = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)
    act = (e > float(np.percentile(e, 10)) + 12) & (e > -55)
    if not act.any():
        return 0.0, 0.0
    lo, hi = sr // 400, sr // 80
    voiced = 0
    for f in fr[act]:
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[fl - 1:]
        if ac[0] <= 0:
            continue
        voiced += int(ac[lo:hi].max() / ac[0] > 0.5)
    return voiced / int(act.sum()), float(act.mean())


def steadiness(x: np.ndarray, frame: float = 0.02) -> tuple[float, float]:
    """(level spread dB, median level dBFS) over 20 ms frames: music or a finished mix runs steady (median minus 10th
    percentile under 8 dB at a real level); product sounds and speech come and go."""
    m = x.mean(axis=1)
    fl = int(frame * SR)
    nf = len(m) // fl
    if nf < 10:
        return 99.0, -120.0
    e = 10 * np.log10(np.mean(m[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-12)
    p10, p50 = np.percentile(e, [10, 50])
    return float(p50 - p10), float(p50)


def span_env(n: int, spans: list[tuple[float, float]], ramp: float = 0.01) -> np.ndarray:
    """1 inside the spans, 0 outside, with `ramp` second linear edges (no clicks where a role changes)."""
    env = np.zeros(n, np.float32)
    r = max(1, int(ramp * SR))
    for a, b in spans:
        i0, i1 = max(0, int(round(a * SR))), min(n, int(round(b * SR)))
        if i1 <= i0:
            continue
        seg = np.ones(i1 - i0, np.float32)
        k = min(r, (i1 - i0) // 2)
        if k > 0:
            seg[:k] = np.linspace(0, 1, k)
            seg[-k:] = np.minimum(seg[-k:], np.linspace(1, 0, k))
        env[i0:i1] = np.maximum(env[i0:i1], seg)
    return env


def local_motion(video, fps: float = 24.0, long: int = 160, block: int = 16) -> tuple[np.ndarray, list[int]]:
    """Per frame, how much something moves in part of the picture: the 95th percentile of the mean luma change over
    `block` px blocks minus their median (a slow camera drift moves every block alike and cancels). Frames on a hard
    cut (mean change over 0.1 and 4x the median) take their neighbour's value. Returns (motion per frame, cut frames)."""
    from .flow import frames_rgb

    info = ffmpeg.probe(video)
    w0, h0 = int(info.get("width") or 0), int(info.get("height") or 0)
    if not w0 or not h0:
        return np.zeros(0, np.float32), []
    s = long / max(w0, h0)
    w, h = max(block, round(w0 * s / block) * block), max(block, round(h0 * s / block) * block)
    f = frames_rgb(video, w, h, fps).astype(np.float32).mean(-1) / 255
    if len(f) < 2:
        return np.zeros(len(f), np.float32), []
    d = np.abs(np.diff(f, axis=0))
    d = np.concatenate([d[:1], d])
    whole = d.mean((1, 2))
    med = float(np.median(whole))
    cuts = [i for i, v in enumerate(whole) if i and v > max(0.1, 4 * med)]
    b = d.reshape(len(d), h // block, block, w // block, block).mean((2, 4)).reshape(len(d), -1)
    loc = (np.percentile(b, 95, axis=1) - np.median(b, axis=1)).astype(np.float32)
    for i in cuts:
        loc[i] = loc[i - 1]
    return loc, cuts


def motion_follow(video, n: int, dur: float, range_db: float = 18.0, fps: float = 24.0, attack: float = 0.03, release: float = 0.2,
                  hold: float = 0.1) -> tuple[np.ndarray | None, dict | None]:
    """A gain for the product sound that follows the picture (1.2): the local motion scaled between its 20th and 90th
    percentile, held `hold` s, smoothed (fast attack, slower release), mapped to 0 dB at full movement and -range_db at
    none, and silent (-60 dB) where the picture is still. A pump click or a grain fall is heard while it moves and
    stops when it stops."""
    loc, cuts = local_motion(video, fps)
    if len(loc) < 3 or float(loc.max()) <= 1e-6:
        return None, None
    lo, hi = float(np.percentile(loc, 20)), float(np.percentile(loc, 90))
    if hi - lo < 1e-4:
        return None, None
    e = np.clip((loc - lo) / (hi - lo), 0, 1)
    k = max(1, int(round(hold * fps)))
    e = np.array([e[max(0, i - k):i + 1].max() for i in range(len(e))], np.float32)  # hold: a sound may outlast its motion briefly
    still = e < 0.08
    db = np.where(still, -60.0, -range_db * (1 - e))
    blk = SR // 100
    nb = n // blk + 1
    tgt = np.interp(np.arange(nb) * blk / SR, np.arange(len(db)) / fps, db)
    ka, kr = 1 - math.exp(-0.01 / attack), 1 - math.exp(-0.01 / release)
    g, out = float(tgt[0]), np.empty(nb, np.float32)
    for i in range(nb):
        g += (tgt[i] - g) * (ka if tgt[i] > g else kr)
        out[i] = g
    gain = (10 ** (np.interp(np.arange(n), np.arange(nb) * blk, out) / 20)).astype(np.float32)
    t_still = float(still.mean())
    return gain, {"mode": "motion", "range_db": range_db, "still_share": round(t_still, 3), "cuts": len(cuts), "frames": len(loc)}


def region_mask(n: int, regions: list[list[float]]) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in regions:
        m[max(0, int(a * SR)):min(n, int(b * SR))] = True
    return m


def duck_gain(n: int, regions: list[list[float]], db: float, attack: float, release: float) -> np.ndarray:
    """1.0 in the clear and 10^(db/20) inside the regions, smoothed per 10 ms (attack going down, release coming up)."""
    blk = SR // 100
    nb = n // blk + 1
    tb = np.arange(nb) * blk / SR
    under = np.zeros(nb, bool)
    for a, b in regions:
        under |= (tb >= a) & (tb <= b)
    target = np.where(under, 10 ** (db / 20), 1.0)
    ka = 1 - math.exp(-0.01 / max(attack, 0.005))
    kr = 1 - math.exp(-0.01 / max(release, 0.005))
    g, out = 1.0, np.empty(nb, np.float32)
    for i in range(nb):
        tg = target[i]
        g += (tg - g) * (ka if tg < g else kr)
        out[i] = g
    return np.interp(np.arange(n), np.arange(nb) * blk, out).astype(np.float32)


GAIN_STEP = 0.005   # seconds between the values of music_gain in the report (1.7)


def carrier(music: Path, work: Path) -> Path:
    """P1 ingest wants a video stream: an audio-only music file rides in a tiny black picture (the sound is copied
    as PCM, so the beats are found on the same samples)."""
    if ffmpeg.probe(music).get("width"):
        return music
    out = work / "_music_carrier.mov"
    dur = ffmpeg.duration(music)
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=black:s=64x64:r=10:d={dur:.3f}", "-i", media_arg(music), "-map", "0:v", "-map", "1:a",
                "-c:v", "mjpeg", "-q:v", "5", "-c:a", "pcm_s16le", "-shortest", media_arg(out)])
    return out


AT = re.compile(r"^(beat|downbeat|cut):(\d+)$")


def resolve_at(at, beats: list[float], downs: list[float], cuts: list[float]) -> float:
    if isinstance(at, (int, float)):
        return float(at)
    m = AT.match(str(at))
    if not m:
        raise CapabilityError(f"sound: event time {at!r} is seconds, beat:N, downbeat:N or cut:N")
    seq = {"beat": beats, "downbeat": downs, "cut": cuts}[m.group(1)]
    i = int(m.group(2)) - 1
    if not 0 <= i < len(seq):
        raise CapabilityError(f"sound: {at} does not exist (have {len(seq)} {m.group(1)}s)")
    return float(seq[i])


def snap(t: float, beats: list[float], within: float) -> float:
    if within <= 0 or not beats:
        return t
    b = min(beats, key=lambda x: abs(x - t))
    return b if abs(b - t) <= within else t


def place(track: np.ndarray, x: np.ndarray, t0: float, gain_db: float) -> None:
    i0 = int(round(t0 * SR))
    if i0 < 0:
        x = x[-i0:]
        i0 = 0
    i1 = min(len(track), i0 + len(x))
    if i1 > i0:
        track[i0:i1] += x[: i1 - i0] * (10 ** (gain_db / 20))


MIN_TAIL_S = 0.025   # the shortest end fade: no click, and too short to hear as a fade on a word


@register
class Sound(Capability):
    name = "sound"
    version = "1.7"
    summary = "Mix: source roles (dialogue, product, ambience), music ducked under speech with an audible floor, SFX at cuts and beats, stems, -14 LUFS / -1 dBTP master"
    inputs = ("src",)
    optional = ("music", "transcript", "beats", "voice", "product", "ambience")
    defaults = {"dialogue_lufs": -18.0, "highpass": 80, "compress": True, "music_licence": "", "music_lufs": -23.0, "music_start": 0.0,
                "role": "auto", "roles": [], "product_lufs": -18.0, "ambience_lufs": -36.0, "ambience_below_music_lu": 10.0, "licences": {},
                "product_follow": "motion", "follow_range_db": 18.0, "product_merge": 0.6,
                "bed": {"bpm": 100, "seed": 1}, "fade_in": 0.25, "fade_out": 0.8, "tail_fade": 0.0, "tail_from": None,
                "duck": {"db": -6.0, "attack": 0.08, "release": 0.4, "pre": 0.12, "hold": 0.15, "source": "auto", "floor_lufs": -29.0, "max_below_lu": 6.0,
                         "product_db": -12.0, "product_attack": 0.02, "product_release": 0.3},
                "cuts": [], "beats": "auto",
                "sfx": {"cuts": "whoosh", "cut_db": -15.0, "cut_len": 0.5, "beats": "", "beat_db": -28.0, "downbeats": "", "downbeat_db": -24.0,
                        "events": [], "snap": 0.0},
                "lufs": -14.0, "true_peak": -1.0, "ceiling": -1.6, "end": 0.0}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["role"] not in ROLES:
            raise CapabilityError(f"sound: role must be one of {', '.join(ROLES)}")
        for r in p["roles"]:
            if not isinstance(r, dict) or r.get("role") not in ROLES[1:] or not 0 <= float(r.get("start", -1)) < float(r.get("end", -1)):
                raise CapabilityError(f"sound: each roles span needs start < end and a role ({', '.join(ROLES[1:])})")
        if not isinstance(p["licences"], dict) or any(k not in STEMS for k in p["licences"]):
            raise CapabilityError(f"sound: licences maps {', '.join(STEMS)} to licences.json entries")
        for k, v in p["licences"].items():
            from .. import licences as L

            if L.lookup(str(v)) is None:
                raise CapabilityError(f"sound: licences.{k} {v!r} is not in licences.json; register it first")
        for k, lo, hi in (("product_lufs", -40, -6), ("ambience_lufs", -60, -12)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"sound: {k} must be {lo} to {hi}")
        if p["product_follow"] not in ("motion", "none"):
            raise CapabilityError("sound: product_follow is motion or none")
        for k, lo, hi in (("follow_range_db", 6, 40), ("product_merge", 0, 3), ("ambience_below_music_lu", 0, 30)):
            if not lo <= float(p[k]) <= hi:
                raise CapabilityError(f"sound: {k} must be {lo} to {hi}")
        if not isinstance(p["duck"], dict):
            raise CapabilityError("sound: duck is an object")
        p["duck"] = d = {**self.defaults["duck"], **p["duck"]}  # 1.1: a partial duck keeps the other defaults
        if d.get("source") not in ("auto", "transcript", "vad", "none"):
            raise CapabilityError("sound: duck.source is auto, transcript, vad or none")
        if not -40 <= float(d.get("db", -9)) <= 0 or not -40 <= float(d.get("product_db", -6)) <= 0:
            raise CapabilityError("sound: duck.db and duck.product_db are between -40 and 0")
        if d.get("floor_lufs") is not None and not -60 <= float(d["floor_lufs"]) <= -10:
            raise CapabilityError("sound: duck.floor_lufs is null or -60 to -10")
        if d.get("max_below_lu") is not None and not 3 <= float(d["max_below_lu"]) <= 40:
            raise CapabilityError("sound: duck.max_below_lu is null or 3 to 40")
        sx = p["sfx"]
        for k in ("cuts", "beats", "downbeats"):
            if sx.get(k, "") and sx[k] not in S.SFX:
                raise CapabilityError(f"sound: sfx.{k} is empty or one of {', '.join(S.SFX)}")
        for e in sx.get("events", []):
            if not isinstance(e, dict) or "at" not in e or e.get("kind") not in S.SFX:
                raise CapabilityError(f"sound: each sfx event needs at and a kind ({', '.join(S.SFX)})")
        if not all(isinstance(c, (int, float)) and c >= 0 for c in p["cuts"]):
            raise CapabilityError("sound: cuts are times in seconds")
        if p["bed"] is not None and not (isinstance(p["bed"], dict) and 50 <= float(p["bed"].get("bpm", 100)) <= 200):
            raise CapabilityError("sound: bed is null or {bpm 50..200, seed}")
        if p["true_peak"] > -0.5 or p["ceiling"] > p["true_peak"]:
            raise CapabilityError("sound: true_peak must be -0.5 dBTP or lower and the limiter ceiling at or under it")
        if p["music_licence"]:
            from .. import licences as L

            if L.lookup(p["music_licence"]) is None:
                raise CapabilityError(f"sound: music_licence {p['music_licence']!r} is not in licences.json; register the music first")

    def models(self, backend, params):
        out = ["ffmpeg", "luigi/mixer", "luigi/vad"]
        sx = params["sfx"]
        if sx.get("cuts") or sx.get("beats") or sx.get("downbeats") or sx.get("events"):
            out.append("luigi/synth-sfx")
        out += sorted(set(params["licences"].values()))
        if params["music_licence"]:
            out.append(params["music_licence"])
        elif params["bed"] is not None:
            out.append("luigi/synth-music")
        return out

    def execute(self, inputs, params, backend, work):
        from ..contract import run
        from ..workers import cache_root_of

        p = params
        notes = []
        src = inputs["src"]
        info = ffmpeg.probe(src)
        dur = float(p["end"] or info.get("duration") or 0.0)
        if dur <= 0:
            raise CapabilityError("sound: src has no duration")
        n = int(round(dur * SR))

        # sources by role (1.1): the src's own sound split in time by role, plus separate voice / product / ambience stems
        d = {**self.defaults["duck"], **p["duck"]}
        words = []
        if "transcript" in inputs:
            words = json.loads(Path(inputs["transcript"]).read_text(encoding="utf-8")).get("words", [])
        raw = S.fit_len(S.decode(src, dur=dur), n) if info.get("has_audio") else np.zeros((n, 2), np.float32)
        silent_src = not info.get("has_audio") or float(np.abs(raw).max()) < 1e-5
        role, why = p["role"], "given"
        voiced, active = speech_score(raw) if not silent_src else (0.0, 0.0)
        if role == "auto":
            if words:
                role, why = "dialogue", "the transcript has words"
            elif voiced >= 0.3 and active >= 0.15:
                role, why = "dialogue", f"voiced like speech ({voiced:.0%} of active frames)"
            elif steadiness(raw)[0] < 8 and steadiness(raw)[1] > -45:
                role, why = "ambience", "steady sound (music or a finished mix?): kept low as ambience; set role to change it"
            else:
                role, why = "product", f"not speech ({voiced:.0%} voiced): b-roll sound"
        spans = [(float(r["start"]), float(r["end"])) for r in p["roles"]]
        rest = 1.0 - np.clip(span_env(n, spans), 0, 1)
        tracks = {k: np.zeros((n, 2), np.float32) for k in ("dialogue", "product", "ambience")}
        if not silent_src:
            if role in tracks:
                tracks[role] += raw * rest[:, None]
            for r in p["roles"]:
                if r["role"] in tracks:
                    tracks[r["role"]] += raw * span_env(n, [(float(r["start"]), float(r["end"]))])[:, None]
        else:
            notes.append("src has no audio: no source sound" if not info.get("has_audio") else "src sound is silent: no source sound")
        stem_in = {"voice": "dialogue", "product": "product", "ambience": "ambience"}
        for k, tk in stem_in.items():
            if k in inputs:
                if k not in p["licences"]:
                    raise CapabilityError(f"sound: a {k} input needs licences.{k}, its entry in licences.json")
                tracks[tk] += S.fit_len(S.decode(inputs[k], dur=dur), n)
        lev = {}
        chains = role_chains(p)
        has_music = "music" in inputs or p["bed"] is not None
        amb_target = min(float(p["ambience_lufs"]), float(p["music_lufs"]) - float(p["ambience_below_music_lu"])) if has_music else float(p["ambience_lufs"])
        target = {"dialogue": p["dialogue_lufs"], "product": p["product_lufs"], "ambience": amb_target}
        follow = None
        for k, x in tracks.items():
            if float(np.abs(x).max()) < 1e-6:
                continue
            y = self._filter(x, chains[k], work, k)
            if k == "product" and p["product_follow"] == "motion" and info.get("width"):
                g_m, follow = motion_follow(src, n, dur, float(p["follow_range_db"]))
                if g_m is not None:
                    y = y * g_m[:, None]
            mk = measure_arr(y, work)
            basis = "integrated"
            if k == "product":  # 1.2: sparse clicks are levelled by their loudness while they play, not diluted by the silence between
                act = region_mask(n, [[a_, b_ + 0.05] for a_, b_ in vad(y, above=10.0, floor_db=-60.0, hang=0.05, min_len=0.02)])
                if act.sum() >= int(0.45 * SR):
                    ma = measure_arr(y[act], work)
                    if ma["I"] > -70:
                        mk, basis = ma, "active"
            if mk["I"] > -70:
                y *= 10 ** ((target[k] - mk["I"]) / 20)
            tracks[k] = y
            lev[k] = {"input_I": mk["I"], "target": target[k], "basis": basis}
        dlg = tracks["dialogue"]
        prod_track, amb_track = tracks["product"], tracks["ambience"]

        # speech regions: the transcript, else the VAD on the dialogue role only
        src_kind = d["source"]
        if src_kind == "auto":
            src_kind = "transcript" if "transcript" in inputs else "vad"
        if src_kind == "transcript":
            if "transcript" not in inputs:
                raise CapabilityError("sound: duck.source transcript needs the transcript input")
            regions = speech_from_words(words, d["pre"], d["hold"])
        elif src_kind == "vad":
            regions = [[max(0.0, a - d["pre"]), b + d["hold"]] for a, b in vad(dlg)]
        else:
            regions = []
        regions = [[round(a, 3), round(min(b, dur), 3)] for a, b in regions if a < dur]
        # product sounds: short events (clicks are tens of ms), each dips the music so it is heard
        prod_regions = []
        if float(np.abs(prod_track).max()) > 1e-6 and d.get("product_db", 0) < 0:
            prod_regions = [[round(max(0.0, a - 0.03), 3), round(min(b + 0.08, dur), 3)] for a, b in vad(prod_track, above=10.0, floor_db=-60.0, hang=0.12, min_len=0.02)]
            prod_regions = [[round(a, 3), round(b, 3)] for a, b in merge([tuple(r) for r in prod_regions], float(p["product_merge"]))]

        # music and beats
        mus = np.zeros((n, 2), np.float32)
        beats, downs, beat_src = [], [], "none"
        music_name = ""
        m_gain, m_why = None, "no music input (a synthesised bed has no source file to put keys on)"  # 1.7: the music's whole gain over time
        if "music" in inputs:
            if not p["music_licence"]:
                raise CapabilityError("sound: a music input needs music_licence, its entry in licences.json")
            raw = S.decode(inputs["music"], start=p["music_start"], dur=dur + 0.5)
            music_name = Path(inputs["music"]).name
            if len(raw) == 0:
                notes.append("music input has no sound")
            else:
                reps = int(math.ceil(n / len(raw)))
                mus = np.tile(raw, (reps, 1))[:n] if reps > 1 else S.fit_len(raw, n)
                if reps > 1:
                    notes.append(f"music is shorter than the cut: looped {reps} times without a crossfade")
                    m_why = "the music is looped: one clip of the source cannot play it"
                else:
                    m_gain, m_why = np.ones(n, np.float32), None
            if "beats" in inputs:
                bj = json.loads(Path(inputs["beats"]).read_text(encoding="utf-8"))
                beats, downs, beat_src = bj.get("beats", []), bj.get("downbeats", []), "beats input"
            elif p["beats"] == "auto":
                try:
                    br = run("beats", {"src": carrier(inputs["music"], work)}, {}, cache_root=cache_root_of(work))
                    bj = json.loads(Path(br.files["beats"]).read_text(encoding="utf-8"))
                    beats, downs, beat_src = bj.get("beats", []), bj.get("downbeats", []), f"P1 beats ({br.backend})"
                except Exception as e:  # noqa: BLE001  no ML environment here: SFX on beats are skipped, said in the notes
                    notes.append(f"no beats: P1 beats could not run ({str(e)[:120]})")
            shift = float(p["music_start"])
            beats = [b - shift for b in beats if 0 <= b - shift < dur]
            downs = [b - shift for b in downs if 0 <= b - shift < dur]
        elif p["bed"] is not None:
            bed, beats, downs = S.music_bed(dur, bpm=float(p["bed"].get("bpm", 100)), seed=int(p["bed"].get("seed", 1)),
                                            transpose=int(p["bed"].get("transpose", 0)))
            mus = S.fit_len(bed, n)
            beats, downs = [b for b in beats if b < dur], [b for b in downs if b < dur]
            beat_src, music_name = "synth bed grid", "luigi synth bed (placeholder)"
            if "beats" in inputs:
                bj = json.loads(Path(inputs["beats"]).read_text(encoding="utf-8"))
                beats, downs, beat_src = bj.get("beats", []), bj.get("downbeats", []), "beats input"
        if np.abs(mus).max() > 0:
            mm = measure_arr(mus, work)
            if mm["I"] > -70:
                mus *= 10 ** ((p["music_lufs"] - mm["I"]) / 20)
                if m_gain is not None:
                    m_gain *= 10 ** ((p["music_lufs"] - mm["I"]) / 20)
            env = np.ones(n, np.float32)
            fi, fo = int(p["fade_in"] * SR), int(p["fade_out"] * SR)
            if fi > 1:
                env[:fi] = np.linspace(0, 1, fi)
            if fo > 1:
                env[-fo:] *= np.linspace(1, 0, fo)
            mus = mus * env[:, None]
            sp_l = measure_arr(dlg[region_mask(n, regions)], work)["I"] if regions and region_mask(n, regions).sum() >= 0.5 * SR else None
            duck, floor = self._duck(mus, n, regions, prod_regions, d, work, None if sp_l is None or sp_l < -70 else sp_l)
            mus = mus * duck[:, None]
            if m_gain is not None:
                m_gain = m_gain * env * duck
        else:
            duck, floor = np.ones(n, np.float32), {"db_set": d["db"], "db_used": d["db"], "raised_db": 0.0, "music_under_speech_lufs": None, "floor_lufs": d.get("floor_lufs")}

        # sound effects
        sfx = np.zeros((n, 2), np.float32)
        sx = p["sfx"]
        cuts = sorted(float(c) for c in p["cuts"] if 0 < float(c) < dur)
        placed, pieces = [], []  # 1.3: each effect also kept on its own (x, start seconds, dB) for the editor's SFX clips
        if sx.get("cuts"):
            ln = float(sx.get("cut_len", 0.5))
            x = S.sfx(sx["cuts"], ln if sx["cuts"] in ("whoosh", "riser") else None, seed=11)
            for i, c in enumerate(cuts):
                lead = 0.7 * ln if sx["cuts"] == "whoosh" else (ln if sx["cuts"] == "riser" else 0.0)
                xc = S.sfx(sx["cuts"], ln, seed=11 + i) if sx["cuts"] == "whoosh" else x
                place(sfx, xc, c - lead, float(sx.get("cut_db", -15)))
                pieces.append((xc, c - lead, float(sx.get("cut_db", -15))))
                placed.append({"at": round(c, 3), "kind": sx["cuts"], "why": f"cut {i + 1}"})
        for k, seq in (("beats", beats), ("downbeats", downs)):
            if sx.get(k):
                x = S.sfx(sx[k], seed=21)
                for b in seq:
                    place(sfx, x, b, float(sx.get(f"{k[:-1]}_db", -26)))
                    pieces.append((x, b, float(sx.get(f"{k[:-1]}_db", -26))))
                    placed.append({"at": round(b, 3), "kind": sx[k], "why": k[:-1]})
        for j, e in enumerate(sx.get("events", [])):
            t = snap(resolve_at(e["at"], beats, downs, cuts), beats, float(e.get("snap", sx.get("snap", 0.0))))
            ln = e.get("dur")
            x = S.sfx(e["kind"], float(ln) if ln else None, seed=31 + j)
            lead = len(x) / SR if e["kind"] == "riser" else (0.7 * len(x) / SR if e["kind"] == "whoosh" else 0.0)
            place(sfx, x, t - lead, float(e.get("db", -12)))
            pieces.append((x, t - lead, float(e.get("db", -12))))
            placed.append({"at": round(t, 3), "kind": e["kind"], "why": f"event {e['at']}"})

        # master: one gain on the sum, then the limiter; the stems carry the gain
        fx = sfx + prod_track + amb_track  # the effects stem (D/M/E): synthesised SFX, product and ambience
        tf = int(float(p.get("tail_fade", 0.0)) * SR)
        if p.get("tail_from") is not None and tf > 0:  # 1.5: the fade starts after the last word ends, never on the last syllable
            tf = max(min(tf, max(0, n - int(float(p["tail_from"]) * SR))), int(MIN_TAIL_S * SR))   # but never an abrupt stop
        if tf > 1 and n > tf:                          # the end fades out, never a loud cut (B6 pilot review): on every stem alike, so they still sum to the mix
            env = np.linspace(1.0, 0.0, tf, dtype=np.float32) ** 1.5
            for arr in (dlg, mus, fx):
                arr[-tf:] *= env[:, None]
            if m_gain is not None:
                m_gain[-tf:] *= env
        mix = dlg + mus + fx
        ceiling, tp_goal, mux, refits = p["ceiling"], p["true_peak"], None, 0
        for attempt in range(3):  # 1.1: the AAC encode can overshoot a limited mix; master again under a lower ceiling
            y, rep = master(mix, work, p["lufs"], tp_goal, ceiling)
            files = {"mix": S.write_wav(work / "mix.wav", y)}
            if not info.get("width"):
                break
            prev = work / "preview.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-i", media_arg(files["mix"]), "-map", "0:v:0", "-map", "1:a", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-t", f"{dur:.3f}", "-movflags", "+faststart", media_arg(prev)])
            files["preview"] = prev
            mux = A.measure(prev)
            if mux["TP"] <= p["true_peak"] or attempt == 2:
                break
            over = mux["TP"] - p["true_peak"]
            ceiling, tp_goal, refits = ceiling - over - 0.3, tp_goal - over - 0.3, refits + 1
        if refits:
            notes.append(f"the AAC preview overshot the true peak: mastered again {refits} time(s), ceiling {ceiling:.2f} dBTP")
        g = 10 ** (rep["gain_db"] / 20)
        stems = {"dialogue": dlg * g, "music": mus * g, "sfx": fx * g}
        sdir = work / "stems"
        for k, v in stems.items():
            files[f"stem_{k}"] = S.write_wav(sdir / f"{k}.wav", v)
        for k, v in (("product", prod_track), ("ambience", amb_track)):
            if float(np.abs(v).max()) > 1e-6:
                files[f"stem_{k}"] = S.write_wav(sdir / f"{k}.wav", v * g)
        # 1.3: every effect as its own file (with the stem gain), so an editor gets one clip per effect: `start` is
        # where its first sample sits on the timeline (it may begin before 0, then it is cut there)
        for j, (x, t0, db) in enumerate(pieces):
            i0 = int(round(t0 * SR))
            y_ = x * (10 ** (db / 20)) * g
            if i0 < 0:
                y_, i0 = y_[-i0:], 0
            y_ = y_[: max(0, n - i0)]
            if len(y_):
                files[f"sfx_clip_{j:02d}"] = S.write_wav(sdir / f"sfx_{j:02d}.wav", y_)
                placed[j]["start"] = round(i0 / SR, 6)
                placed[j]["file"] = f"sfx_{j:02d}.wav"
        aud = self._audibility(dlg * g, mus * g, prod_track * g, regions, prod_regions, n, work)
        resid = y - sum(stems.values())
        null_db = float(20 * np.log10(np.sqrt(np.mean(resid ** 2)) + 1e-12) - 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12))

        lanes = {"dialogue": stems["dialogue"], "music": stems["music"], "sfx": sfx * g}
        for k, v in (("product", prod_track), ("ambience", amb_track)):
            if float(np.abs(v).max()) > 1e-6:
                lanes[k] = v * g
        files["plot"] = self._plot(lanes, duck, regions + prod_regions, cuts, beats, placed, dur, work / "mix.png")
        doc = {"duration": round(dur, 3), "speech": regions, "speech_source": src_kind, "beats": [round(b, 3) for b in beats],
               "downbeats": [round(b, 3) for b in downs], "beats_source": beat_src, "cuts": cuts, "sfx": placed, "music": music_name,
               "music_licence": p["music_licence"] or ("luigi/synth-music" if music_name.startswith("luigi synth") else ""),
               "master": rep, "muxed_preview": mux, "stems_null_db": round(null_db, 1),
               "roles": {"src": role, "why": why, "voiced_share": round(voiced, 3), "active_share": round(active, 3), "spans": p["roles"],
                         "stems": sorted(k for k in STEMS if k in inputs), "levels": lev},
               "product_regions": prod_regions, "product_follow": follow, "duck": floor, "audibility": aud,
               # 1.7: the gain the music stem has over the music file itself (level, fades, ducking, the master's gain) at
               # every GAIN_STEP of the film: the file played from `source_start` times this curve is the stem. What an
               # editor's timeline can hold of it (keys on frames) is worked out where the frame rate is known (deliver)
               "music_gain": ({"source_start": float(p["music_start"]), "step": GAIN_STEP,
                               "gain": [round(float(v), 6) for v in (m_gain * g)[::int(GAIN_STEP * SR)]]} if m_gain is not None else {"gain": None, "why": m_why})}
        (work / "sound.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        files["report"] = work / "sound.json"

        ok_mix = abs(rep["I"] - p["lufs"]) <= 0.5 and rep["TP"] <= p["true_peak"]
        ok_mux = mux is None or (abs(mux["I"] - p["lufs"]) <= 0.5 and mux["TP"] <= p["true_peak"])
        if not ok_mix:
            notes.append(f"mix measures {rep['I']} LUFS / {rep['TP']} dBTP, target {p['lufs']} / {p['true_peak']}")
        if not ok_mux:
            notes.append(f"muxed preview measures {mux['I']} LUFS / {mux['TP']} dBTP (AAC); deliver re-checks its masters")
        floor_lufs = floor.get("floor_lufs")
        ok_floor, ok_prod = True, True
        if floor_lufs is not None and floor.get("music_under_speech_lufs") is not None and floor["music_under_speech_lufs"] < float(floor_lufs) - 1.0:
            ok_floor = False
            notes.append(f"music under speech measures {floor['music_under_speech_lufs']} LUFS, under the audible floor {floor_lufs} "
                         "(the music is too quiet even undipped: raise music_lufs)")
        if floor.get("raised_db"):
            notes.append(f"duck made {floor['raised_db']} dB shallower ({floor['db_set']} to {floor['db_used']} dB) to keep the bed audible under speech")
        if aud["product_over_music_lu"] is not None and aud["product_over_music_lu"] < 0:
            ok_prod = False
            notes.append(f"product sound sits {aud['product_over_music_lu']} LU under the music where it plays: not heard")
        if role == "auto" and not words and not silent_src:
            notes.append(f"src role auto: {role} ({why})")
        m = {"lufs": rep["I"], "true_peak": rep["TP"], "lra": rep["LRA"], "limiter_gr_db": rep["limiter_gr_db"], "speech_regions": len(regions),
             "speech_source": src_kind, "beats": len(beats), "beats_source": beat_src, "sfx": len(placed), "stems_null_db": doc["stems_null_db"],
             "muxed_lufs": mux["I"] if mux else None, "muxed_tp": mux["TP"] if mux else None, "duration": round(dur, 3),
             "src_role": role, "voiced_share": round(voiced, 3), "product_events": len(prod_regions), "duck_db_used": floor["db_used"],
             "duck_floor_raised_db": floor["raised_db"], "ambience_target_lufs": round(amb_target, 2) if "ambience" in lev else None,
             "product_follow": follow, **aud}
        return Output(files=files, metrics=m, qc={"ok": ok_mix and ok_mux and ok_floor and ok_prod, "notes": notes})

    @staticmethod
    def _filter(x: np.ndarray, chain: list[str], work: Path, name: str) -> np.ndarray:
        a, b = work / f"_{name}_in.wav", work / f"_{name}_out.wav"
        S.write_wav(a, x, bits=24)
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(a), "-af", ",".join(chain), "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", media_arg(b)])
        y = S.fit_len(S.decode(b), len(x))
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)
        return y

    @staticmethod
    def _duck(mus: np.ndarray, n: int, regions: list, prod_regions: list, d: dict, work: Path, speech_lufs: float | None = None) -> tuple[np.ndarray, dict]:
        """The music's gain: duck.db under speech, made shallower until the bed under speech measures at least the floor
        (duck.floor_lufs, and no more than duck.max_below_lu under the speech itself, whichever is higher), and
        duck.product_db under each product sound (the deeper of the two where both apply)."""
        db = float(d["db"])
        fl = [float(d["floor_lufs"])] if d.get("floor_lufs") is not None else []
        if d.get("max_below_lu") is not None and speech_lufs is not None:
            fl.append(speech_lufs - float(d["max_below_lu"]))
        floor_lufs = round(max(fl), 2) if fl else None
        mask = region_mask(n, regions)
        clear = subtract([tuple(r) for r in prod_regions], [tuple(r) for r in regions])  # 1.2: under speech the speech dip (with its floor) rules
        g_prod = duck_gain(n, clear, float(d.get("product_db", -6.0)), float(d.get("product_attack", 0.02)),
                           float(d.get("product_release", 0.3))) if clear else np.ones(n, np.float32)
        raised, under = 0.0, None
        for k in range(5):
            g = duck_gain(n, regions, db, d["attack"], d["release"]) if regions else np.ones(n, np.float32)
            if floor_lufs is None or mask.sum() < 0.5 * SR:
                break
            under = measure_arr(mus[mask] * g[mask, None], work)["I"]
            if under >= float(floor_lufs) - 0.3 or db >= 0 or under < -70 or k == 4:
                break
            step = min(-db, float(floor_lufs) - under)
            db += step
            raised += step
        return np.minimum(g, g_prod), {"db_set": float(d["db"]), "db_used": round(db, 2), "raised_db": round(raised, 2),
                                       "music_under_speech_lufs": None if under is None else round(under, 2), "floor_lufs": floor_lufs,
                                       "speech_lufs": None if speech_lufs is None else round(speech_lufs, 2)}

    @staticmethod
    def _audibility(dlg, mus, prod, regions, prod_regions, n, work) -> dict:
        """Loudness of each layer where it matters (after the master gain): the music under speech against the speech,
        the product sounds against the music while they play. Integrated (gated) loudness on the concatenated regions."""
        def lufs(x):
            if len(x) < int(0.45 * SR) or float(np.abs(x).max()) < 1e-6:
                return None
            v = measure_arr(x, work)["I"]
            return None if v < -70 else round(v, 2)
        ms, mp = region_mask(n, regions), region_mask(n, prod_regions)
        out = {"speech_lufs": lufs(dlg[ms]) if ms.any() else None, "music_under_speech_lufs": lufs(mus[ms]) if ms.any() else None,
               "product_lufs": lufs(prod[mp]) if mp.any() else None, "music_under_product_lufs": lufs(mus[mp]) if mp.any() else None}
        out["music_below_speech_lu"] = round(out["speech_lufs"] - out["music_under_speech_lufs"], 2) if out["speech_lufs"] is not None and out["music_under_speech_lufs"] is not None else None
        out["product_over_music_lu"] = round(out["product_lufs"] - out["music_under_product_lufs"], 2) if out["product_lufs"] is not None and out["music_under_product_lufs"] is not None else None
        return out

    @staticmethod
    def _plot(stems, duck, regions, cuts, beats, placed, dur, out: Path) -> Path:
        W, lane = 1400, 110
        names = list(stems)
        im = Image.new("RGB", (W, 40 + lane * (len(names) + 1)), (18, 18, 20))
        d = ImageDraw.Draw(im)
        cols = {"dialogue": (120, 200, 255), "music": (255, 190, 90), "sfx": (240, 110, 160), "product": (140, 230, 140), "ambience": (160, 160, 200)}

        def X(t):
            return 60 + (W - 80) * t / max(dur, 1e-6)
        for a, b in regions:
            d.rectangle((X(a), 30, X(b), im.height - 10), fill=(34, 44, 40))
        for b in beats:
            d.line((X(b), 30, X(b), im.height - 10), fill=(50, 50, 60))
        for c in cuts:
            d.line((X(c), 20, X(c), im.height - 10), fill=(230, 230, 230), width=2)
        for i, k in enumerate(names):
            y0 = 40 + i * lane
            mono = np.abs(stems[k]).max(axis=1)
            cols_n = W - 80
            per = max(1, len(mono) // cols_n)
            env = mono[: per * cols_n].reshape(cols_n, per).max(axis=1) if len(mono) >= cols_n else mono
            for j, v in enumerate(env):
                hh = min(1.0, float(v)) * (lane / 2 - 6)
                d.line((60 + j, y0 + lane / 2 - hh, 60 + j, y0 + lane / 2 + hh), fill=cols.get(k, (200, 200, 200)))
            d.text((6, y0 + lane / 2 - 6), k, fill=(230, 230, 230))
        y0 = 40 + len(names) * lane
        g = duck[:: max(1, len(duck) // (W - 80))][: W - 80]
        pts = [(60 + j, y0 + 10 + (1 - float(v)) * (lane - 20)) for j, v in enumerate(g)]
        if len(pts) > 1:
            d.line(pts, fill=(255, 190, 90), width=2)
        d.text((6, y0 + lane / 2 - 6), "duck", fill=(230, 230, 230))
        for e in placed:
            d.text((X(e["at"]) + 2, 22), e["kind"][0].upper(), fill=cols["sfx"])
        d.text((60, 4), f"{dur:.2f} s   grey bands: speech   white: cuts   dark lines: beats   letters: sfx", fill=(200, 200, 200))
        im.save(out)
        return out
