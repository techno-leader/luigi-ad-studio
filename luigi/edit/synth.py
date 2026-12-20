"""Our own placeholder sounds, synthesised from oscillators and noise (no samples, nothing downloaded): sound effects
for cuts and beats, and a simple music bed with a known beat grid. They stand in until licensed music and SFX are
chosen for a film, and are registered as luigi/synth-sfx and luigi/synth-music.

    x = sfx("whoosh", 0.6)                      # float32 (n, 2) at 48 kHz, peak about -1 dBFS
    bed, beats, downbeats = music_bed(12.0, bpm=100, seed=1)

Also the audio file helpers the sound and deliver capabilities share: decode (any file to float32 stereo 48 kHz
through ffmpeg) and write_wav (16 or 24 bit PCM).
"""
from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from ..media import ffmpeg
from ..safety import media_arg

SR = 48000
SFX = ("whoosh", "pop", "hit", "riser", "tick")


# ------------------------------------------------------------------ audio files
def decode(path, sr: int = SR, start: float | None = None, dur: float | None = None) -> np.ndarray:
    """Any audio or video file's sound as float32 (n, 2) at sr; (0, 2) when it has no audio stream. `start` is
    sample-accurate: the seek is made on the decoded sound, not in the container (B6 round two: a container seek in an
    AAC track landed 2.4 ms off, so a shot's sound in the master no longer matched the same range cut from the whole
    source, and the package's dialogue check failed)."""
    args = ["-loglevel", "error", "-i", media_arg(path)]
    if start is not None:
        args += ["-ss", f"{max(0.0, start):.6f}"]          # to the sample: 4 decimals is 4.8 samples at 48 kHz
    if dur is not None:
        args += ["-t", f"{max(0.001, dur):.6f}"]
    args += ["-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    r = ffmpeg.run(args, timeout=900, check=False)
    if r.returncode != 0 and b"does not contain any stream" not in r.stderr and b"Output file does not contain" not in r.stderr:
        if b"matches no streams" not in r.stderr and r.stdout == b"":
            raise RuntimeError("decode failed: " + r.stderr.decode("utf-8", "replace")[-400:])
    x = np.frombuffer(r.stdout, dtype=np.float32)
    return x.reshape(-1, 2).copy() if x.size else np.zeros((0, 2), np.float32)


def write_wav(path, x: np.ndarray, sr: int = SR, bits: int = 24) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    x = np.clip(x, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setframerate(sr)
        if bits == 16:
            w.setsampwidth(2)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        else:
            w.setsampwidth(3)
            v = (x * 8388607).astype("<i4").reshape(-1)
            b = v.view(np.uint8).reshape(-1, 4)[:, :3]
            w.writeframes(np.ascontiguousarray(b).tobytes())
    return path


def fit_len(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.vstack([x, np.zeros((n - len(x), x.shape[1]), np.float32)])


# ------------------------------------------------------------------ building blocks
def _rng(seed: int):
    return np.random.default_rng(seed)


def onepole_lp(x: np.ndarray, fc) -> np.ndarray:
    """One-pole low-pass; fc a number or an array per sample (time-varying)."""
    fc = np.broadcast_to(np.asarray(fc, np.float64), x.shape[:1])
    a = np.exp(-2 * math.pi * fc / SR)
    y = np.empty_like(x, dtype=np.float64)
    s = np.zeros(x.shape[1:], np.float64)
    for i in range(len(x)):
        s = (1 - a[i]) * x[i] + a[i] * s
        y[i] = s
    return y.astype(np.float32)


def lp_fast(x: np.ndarray, fc: float) -> np.ndarray:
    """Fixed low-pass through the FFT (fast for long signals): a gentle 2nd-order-like roll-off."""
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    g = 1 / np.sqrt(1 + (f / max(fc, 1.0)) ** 4)
    X = np.fft.rfft(x, axis=0)
    return np.fft.irfft(X * (g[:, None] if x.ndim == 2 else g), n=n, axis=0).astype(np.float32)


def hp_fast(x: np.ndarray, fc: float) -> np.ndarray:
    return (x - lp_fast(x, fc)).astype(np.float32)


def env_ad(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-4))
    return (a * d).astype(np.float32)


def norm(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    m = float(np.abs(x).max()) + 1e-9
    return (x * (10 ** (peak_db / 20) / m)).astype(np.float32)


def stereo(m: np.ndarray, pan=0.0) -> np.ndarray:
    pan = np.broadcast_to(np.asarray(pan, np.float32), m.shape)
    th = (pan + 1) * math.pi / 4
    return np.stack([m * np.cos(th), m * np.sin(th)], axis=1).astype(np.float32) * math.sqrt(2)


def tail(x: np.ndarray, seconds: float = 0.6, mix: float = 0.25, seed: int = 7) -> np.ndarray:
    """A small reverb: convolution with decaying noise (FFT), mixed under the dry sound."""
    n = int(seconds * SR)
    ir = _rng(seed).standard_normal((n, 2)).astype(np.float32) * np.exp(-np.arange(n) / (0.25 * n))[:, None]
    ir = lp_fast(ir, 6000) / math.sqrt(n)
    L = len(x) + n
    out = np.fft.irfft(np.fft.rfft(np.vstack([x, np.zeros((n, 2), np.float32)]), axis=0) * np.fft.rfft(np.vstack([ir, np.zeros((len(x), 2), np.float32)]), axis=0),
                       n=L, axis=0)
    wet = out.astype(np.float32)
    wet *= (np.abs(x).max() + 1e-9) / (np.abs(wet).max() + 1e-9)
    return np.vstack([x, np.zeros((n, 2), np.float32)]) * (1 - mix) + wet * mix


# ------------------------------------------------------------------ sound effects
def sfx(kind: str, dur: float | None = None, seed: int = 1) -> np.ndarray:
    """A placeholder effect, float32 (n, 2), peak -1 dBFS. whoosh: its loudest point is at 70% of its length."""
    r = _rng(seed)
    if kind == "whoosh":
        d = dur or 0.6
        n = int(d * SR)
        t = np.linspace(0, 1, n)
        noise = r.standard_normal(n).astype(np.float32)
        fc = 400 + 5200 * np.sin(np.pi * np.clip(t / 0.7, 0, 1) / 2) ** 2 * np.where(t < 0.7, 1, 1 - (t - 0.7) / 0.3 * 0.6)
        bright = onepole_lp(noise[:, None], fc)[:, 0]
        body = onepole_lp(noise[:, None], fc * 0.35)[:, 0]
        e = np.where(t < 0.7, (t / 0.7) ** 2.2, np.exp(-(t - 0.7) / 0.08)).astype(np.float32)
        m = (bright - 0.6 * body) * e
        return norm(stereo(m, np.linspace(-0.6, 0.6, n)), -1.0)
    if kind == "pop":
        d = dur or 0.12
        n = int(d * SR)
        tt = np.arange(n) / SR
        f = 300 + 700 * np.exp(-tt / 0.012)
        m = np.sin(2 * math.pi * np.cumsum(f) / SR) * env_ad(n, 0.002, 0.035)
        m[: int(0.003 * SR)] += r.standard_normal(int(0.003 * SR)) * 0.3
        return norm(stereo(m.astype(np.float32)), -1.0)
    if kind == "hit":
        d = dur or 1.2
        n = int(d * SR)
        tt = np.arange(n) / SR
        f = 48 + 90 * np.exp(-tt / 0.05)
        boom = np.sin(2 * math.pi * np.cumsum(f) / SR) * env_ad(n, 0.003, 0.35)
        crack = onepole_lp(r.standard_normal((n, 1)).astype(np.float32), 3500)[:, 0] * env_ad(n, 0.001, 0.06)
        m = (boom + 0.5 * crack).astype(np.float32)
        out = tail(stereo(m), 0.8, 0.3, seed)
        return norm(out[:n], -1.0)
    if kind == "riser":
        d = dur or 1.5
        n = int(d * SR)
        t = np.linspace(0, 1, n)
        f = 200 * (2 ** (3 * t))
        tone = np.sin(2 * math.pi * np.cumsum(f) / SR) * 0.4
        noise = onepole_lp(r.standard_normal((n, 1)).astype(np.float32), 300 + 7000 * t)[:, 0]
        m = ((tone + noise) * t ** 2).astype(np.float32)
        m[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
        return norm(stereo(m), -1.0)
    if kind == "tick":
        d = dur or 0.05
        n = int(d * SR)
        tt = np.arange(n) / SR
        m = np.sin(2 * math.pi * 2200 * tt) * env_ad(n, 0.0005, 0.008)
        return norm(stereo(m.astype(np.float32)), -1.0)
    raise ValueError(f"unknown sound effect {kind!r} (have {', '.join(SFX)})")


# ------------------------------------------------------------------ music bed
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PROG = [(9, "m"), (5, ""), (0, ""), (7, "")]  # vi IV I V in C: Am F C G


def midi_hz(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def chord(root: int, q: str, octave: int = 4) -> list[int]:
    base = 12 * (octave + 1) + root
    return [base, base + (3 if q == "m" else 4), base + 7]


def music_bed(seconds: float, bpm: float = 100.0, seed: int = 1, transpose: int = 0) -> tuple[np.ndarray, list[float], list[float]]:
    """A four-chord bed in 4/4 (kick, clap, hats, bass, pad, pluck) a little longer than seconds, with its beats and
    downbeats in seconds. Deterministic for a seed."""
    r = _rng(seed)
    beat = 60.0 / bpm
    bars = int(math.ceil(seconds / (4 * beat))) + 1
    n = int(bars * 4 * beat * SR) + SR
    mix = np.zeros((n, 2), np.float32)

    def put(x, t0, gain=1.0, pan=0.0):
        i0 = int(t0 * SR)
        x = x if x.ndim == 2 else stereo(x, pan)
        i1 = min(n, i0 + len(x))
        if i1 > i0:
            mix[i0:i1] += x[: i1 - i0] * gain

    kn = int(0.3 * SR)
    tt = np.arange(kn) / SR
    kick = (np.sin(2 * math.pi * np.cumsum(50 + 70 * np.exp(-tt / 0.03)) / SR) * env_ad(kn, 0.002, 0.12)).astype(np.float32)
    cn = int(0.25 * SR)
    clap_noise = r.standard_normal((cn, 1)).astype(np.float32)
    clap = (onepole_lp(clap_noise, 2500)[:, 0] - onepole_lp(clap_noise, 700)[:, 0]) * env_ad(cn, 0.001, 0.06)
    clap = tail(stereo(clap.astype(np.float32)), 0.5, 0.35, seed + 3)
    hn = int(0.05 * SR)
    hat_noise = r.standard_normal((hn, 1)).astype(np.float32)
    hat = (hat_noise[:, 0] - onepole_lp(hat_noise, 7000)[:, 0]) * env_ad(hn, 0.0005, 0.012)

    beats, downs = [], []
    for b in range(bars):
        root, q = PROG[b % 4]
        root = (root + transpose) % 12
        t_bar = b * 4 * beat
        downs.append(round(t_bar, 4))
        # pad: the bar's chord, slow attack, detuned left and right
        pn = int(4 * beat * SR)
        tp = np.arange(pn) / SR
        pe = np.clip(tp / 0.35, 0, 1) * np.clip((4 * beat - tp) / 0.3, 0, 1)
        padL = sum(np.sin(2 * math.pi * midi_hz(m) * 0.998 * tp) for m in chord(root, q, 4))
        padR = sum(np.sin(2 * math.pi * midi_hz(m) * 1.002 * tp) for m in chord(root, q, 4))
        pad = np.stack([padL, padR], 1).astype(np.float32) * pe[:, None].astype(np.float32)
        put(lp_fast(pad, 1800), t_bar, 0.05)
        for k in range(4):
            tb = t_bar + k * beat
            beats.append(round(tb, 4))
            if k in (0, 2):
                put(kick, tb, 0.9)
            if k in (1, 3):
                put(clap, tb, 0.35)
            for h in (0, 0.5):
                put(hat, tb + h * beat, 0.16 if h else 0.1, 0.25)
            # bass: root on 8ths, a short pluck
            for h in (0, 0.5):
                bn = int(0.45 * beat * SR)
                tb2 = np.arange(bn) / SR
                f0 = midi_hz(12 * 3 + root)
                saw = sum(np.sin(2 * math.pi * f0 * j * tb2) / j for j in range(1, 6))
                put((saw * env_ad(bn, 0.004, 0.18)).astype(np.float32), tb + h * beat, 0.16)
            # pluck: arpeggio of the chord, one octave up
            notes = chord(root, q, 5)
            for h, m in zip((0, 0.5), (notes[k % 3], notes[(k + 1) % 3]), strict=True):
                pn2 = int(0.5 * beat * SR)
                tb3 = np.arange(pn2) / SR
                tone = (np.sin(2 * math.pi * midi_hz(m) * tb3) + 0.3 * np.sin(4 * math.pi * midi_hz(m) * tb3)) * env_ad(pn2, 0.002, 0.09)
                put(tone.astype(np.float32), tb + h * beat, 0.06, -0.35 if k % 2 else 0.35)
    mix = np.tanh(mix * 1.2) / 1.2
    keep = int((seconds + 2 * beat) * SR)
    mix = norm(mix[:keep], -3.0)
    beats = [b for b in beats if b < keep / SR]
    downs = [d for d in downs if d < keep / SR]
    return mix, beats, downs
