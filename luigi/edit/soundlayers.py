"""Sound layers made from the footage itself, for the designed mix (B6.5): a room tone bed per location and the b-roll's
own production sound as foley. No model and no provider is involved and nothing leaves the machine: a room tone is noise
shaped to the spectrum of the quiet between a speaker's words; foley is what the camera recorded while the cutaway was
shot.

Both are normalised before they are mixed (a bed to a fixed RMS, each foley piece to a fixed peak), so the level that
`sound` gives the layer is the level that is heard, whatever the recording's own level was. `sound` then places the
layers against the voice (`ambience_lufs`, `product_lufs`).

    ambience_stem([{"path": talking.mov, "start": 0.0, "end": 12.4}, ...], 31.2, out_wav)   -> report
    foley_stem([{"path": broll.mov, "src_in": 3.0, "at": 14.2, "dur": 2.5}], 31.2, out_wav) -> report
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import synth as S

SR = S.SR
FRAME_S = 0.05
TONE_RMS_DB = -50.0      # every bed is brought to this before mixing
FOLEY_PEAK_DB = -12.0    # every foley piece is brought to this peak before mixing
MAX_DECODE_S = 240.0


def _db(v: float) -> float:
    return 20 * math.log10(max(float(v), 1e-9))


def _frames_db(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=1)
    n = int(FRAME_S * SR)
    k = len(m) // n
    if k == 0:
        return np.zeros(0, np.float32)
    return (20 * np.log10(np.sqrt((m[: k * n].reshape(k, n).astype(np.float64) ** 2).mean(axis=1)) + 1e-9)).astype(np.float32)


def quiet_spans(x: np.ndarray, min_s: float = 0.3, margin_db: float = 5.0) -> list[tuple[float, float]]:
    """Stretches where nothing is said or handled: frames within `margin_db` of the recording's own quiet level (its
    15th percentile), not digital silence, at least `min_s` long, with one frame trimmed at each end. A recording whose
    level never drops 12 dB under its loud moments has no quiet to take."""
    d = _frames_db(x)
    if len(d) < 8:
        return []
    live = d[d > -85]
    if len(live) < 8:
        return []
    quiet = float(np.percentile(live, 15))
    if float(np.percentile(live, 95)) - quiet < 12.0:  # the level never drops (wall-to-wall speech, or music): nothing here is the room
        return []
    thr = quiet + margin_db
    ok = (d < thr) & (d > -85)
    out, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            a, b = (i + 1) * FRAME_S, (j - 1) * FRAME_S
            if b - a >= min_s:
                out.append((round(a, 3), round(b, 3)))
            i = j
        else:
            i += 1
    return out


N_FFT = 4096
GATED_DB = -62.0         # a recording whose quiet sits under this was gated or denoised: there is no room in it to match


def tone_print(x: np.ndarray, spans: list[tuple[float, float]]) -> tuple[np.ndarray | None, int, float]:
    """The room's noise print: the median magnitude spectrum, per channel, of the windows that fall inside the quiet
    stretches. The median leaves out what happens once (a breath, a click, a chair) and keeps what is always there (hum,
    hiss, the room). Returns (magnitudes [bins, 2], windows used, their median level in dB)."""
    win = np.hanning(N_FFT).astype(np.float32)
    mags, levels = [], []
    for a, b in spans:
        i0, i1 = int(a * SR), int(b * SR)
        for k in range(i0, i1 - N_FFT + 1, N_FFT // 2):
            fr = x[k:k + N_FFT]
            mags.append(np.abs(np.fft.rfft(fr * win[:, None], axis=0)))
            levels.append(_db(float(np.sqrt((fr.astype(np.float64) ** 2).mean()))))
    if len(mags) < 6:
        return None, len(mags), -120.0
    return np.median(np.stack(mags), axis=0).astype(np.float32), len(mags), float(np.median(levels))


def room_tone(x: np.ndarray, seconds: float, seed: int = 1) -> tuple[np.ndarray | None, dict]:
    """A bed `seconds` long that sounds like the room a recording was made in, or None when the recording has no room to
    match. It is not a loop of the recording: the quiet between the words gives the room's noise print (`tone_print`),
    and the bed is noise shaped to that print, so it is steady, never repeats and carries no breath or click. It is
    brought to TONE_RMS_DB; the two channels are made apart, so the bed has some width."""
    spans = quiet_spans(x)
    quiet_s = round(sum(b - a for a, b in spans), 2)
    if not spans:
        return None, {"quiet_s": 0.0, "windows": 0, "why": "no stretch of quiet 0.3 s or longer"}
    mag, n_win, level = tone_print(x, spans)
    if mag is None:
        return None, {"quiet_s": quiet_s, "windows": n_win, "why": "under half a second of usable quiet"}
    if level < GATED_DB:
        return None, {"quiet_s": quiet_s, "windows": n_win, "source_level_db": round(level, 1),
                      "why": "its quiet is near silence (a noise gate or a denoiser was on): there is no room in it to match"}
    n = int(math.ceil(seconds * SR))
    rng = np.random.default_rng(seed)
    f_bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    f_out = np.fft.rfftfreq(n, 1 / SR)
    bed = np.empty((n, 2), np.float32)
    for ch in range(2):
        shape = np.interp(f_out, f_bins, mag[:, ch]).astype(np.float32)
        shape[f_out < 40.0] = 0.0                      # rumble under 40 Hz is not the room
        spec = np.fft.rfft(rng.standard_normal(n).astype(np.float32)) * shape
        bed[:, ch] = np.fft.irfft(spec, n=n).astype(np.float32)
    rms = float(np.sqrt((bed.astype(np.float64) ** 2).mean()))
    if rms < 1e-12:
        return None, {"quiet_s": quiet_s, "windows": n_win, "why": "the quiet stretches are digital silence"}
    bed = (bed * (10 ** (TONE_RMS_DB / 20) / rms)).astype(np.float32)
    return bed, {"quiet_s": quiet_s, "windows": n_win, "source_level_db": round(level, 1), "normalised_rms_db": TONE_RMS_DB, "method": "noise shaped to the room's own spectrum"}


def _edge(n: int, fade_in: int, fade_out: int) -> np.ndarray:
    e = np.ones(n, np.float32)
    if fade_in > 1:
        k = min(fade_in, n)
        e[:k] = np.sin(np.linspace(0, math.pi / 2, k))
    if fade_out > 1:
        k = min(fade_out, n)
        e[-k:] *= np.cos(np.linspace(0, math.pi / 2, k))
    return e


def ambience_stem(spans: list[dict], total_s: float, out: Path, xfade: float = 0.4) -> dict:
    """One room tone bed per location span ({path, start, end, label}), each crossfaded into the next with equal power, so
    the background never cuts. A span whose recording has no usable quiet borrows the nearest span's bed. Writes a 48 kHz
    stereo wav of the film's length and returns what it did per span."""
    n = int(round(total_s * SR))
    track = np.zeros((n, 2), np.float32)
    cache: dict[str, np.ndarray] = {}
    rows, tones = [], []
    for sp in spans:
        key = str(sp["path"])
        if key not in cache:
            cache[key] = S.decode(sp["path"], dur=MAX_DECODE_S)
        need = float(sp["end"]) - float(sp["start"]) + 2 * xfade
        bed, rep = room_tone(cache[key], need, seed=len(rows) + 1) if len(cache[key]) else (None, {"why": "the source has no sound"})
        tones.append(bed)
        rows.append({"label": sp.get("label") or Path(key).name, "start": round(float(sp["start"]), 3), "end": round(float(sp["end"]), 3), "made": bed is not None, **rep})
    have = [i for i, b in enumerate(tones) if b is not None]
    for i, sp in enumerate(spans):
        bed = tones[i]
        if bed is None and have:
            j = min(have, key=lambda k: abs(k - i))
            rows[i]["borrowed_from"] = rows[j]["label"]
            need = float(sp["end"]) - float(sp["start"]) + 2 * xfade
            bed, _ = room_tone(cache[str(spans[j]["path"])], need, seed=i + 7)
        if bed is None:
            continue
        a = float(sp["start"]) - (xfade if i else 0.0)
        b = float(sp["end"]) + (xfade if i < len(spans) - 1 else 0.0)
        i0, i1 = max(0, int(round(a * SR))), min(n, int(round(b * SR)))
        if i1 - i0 < 2:
            continue
        seg = bed[: i1 - i0]
        if len(seg) < i1 - i0:
            seg = np.vstack([seg, np.zeros((i1 - i0 - len(seg), 2), np.float32)])
        fi = int(2 * xfade * SR) if i else int(0.05 * SR)
        fo = int(2 * xfade * SR) if i < len(spans) - 1 else int(0.3 * SR)
        track[i0:i1] += seg * _edge(len(seg), fi, fo)[:, None]
    S.write_wav(out, track)
    return {"file": str(out), "spans": rows, "made": sum(1 for r in rows if r["made"] or r.get("borrowed_from")), "normalised_rms_db": TONE_RMS_DB}


def foley_stem(pieces: list[dict], total_s: float, out: Path) -> dict:
    """The b-roll's own sound, each piece ({path, src_in, at, dur, label}) cut from its source, rumble removed, brought to
    FOLEY_PEAK_DB and placed where the cutaway plays, with a 10 ms fade in and an 80 ms fade out. A piece with no sound
    is left out and said so."""
    n = int(round(total_s * SR))
    track = np.zeros((n, 2), np.float32)
    rows = []
    for p in pieces:
        x = S.decode(p["path"], start=float(p["src_in"]), dur=float(p["dur"]))
        row = {"label": p.get("label") or Path(str(p["path"])).name, "at": round(float(p["at"]), 3), "dur": round(float(p["dur"]), 3)}
        if len(x) < int(0.1 * SR):
            rows.append({**row, "placed": False, "why": "the source has no sound here"})
            continue
        x = S.hp_fast(x, 60.0)
        pk = float(np.abs(x).max())
        level = _db(float(np.sqrt((x.astype(np.float64) ** 2).mean())))
        if level < -55.0:                              # only a recording's own hiss: nothing was handled, poured or pressed
            rows.append({**row, "placed": False, "source_level_db": round(level, 1), "why": "the b-roll is silent here"})
            continue
        x = (x * (10 ** (FOLEY_PEAK_DB / 20) / pk)).astype(np.float32)
        x = x * _edge(len(x), int(0.01 * SR), int(0.08 * SR))[:, None]
        i0 = int(round(float(p["at"]) * SR))
        if i0 >= n:
            continue
        m = min(len(x), n - i0)
        track[i0:i0 + m] += x[:m]
        rows.append({**row, "placed": True, "source_peak_db": round(_db(pk), 1), "normalised_peak_db": FOLEY_PEAK_DB})
    S.write_wav(out, track)
    return {"file": str(out), "pieces": rows, "placed": sum(1 for r in rows if r.get("placed")), "normalised_peak_db": FOLEY_PEAK_DB}
