"""B7: is an export from Premiere still the reference's stereo? A pure check on two decoded signals.

The live check of 11 Dec 2026 found a Luigi package exporting dual mono (each stereo file's left channel on both
sides): the loudness compare could not see it. This matches each channel of the export against the reference:

    own / other    each export channel's correlation with its own reference channel and with the other one. Its
                   mismatch with the other (1 - other) must be at least own_ratio times its mismatch with its own
                   (1 - own), and own at least own_min: dual mono (one side copied to both), sides summed and swapped
                   sides fail, whatever the levels, and an encoder's own small errors do not.
    balance        each channel's level against the reference's same channel; the two differences must agree. A
                   level change on one side fails; the same change on both is the loudness compare's to judge.

The export is first aligned to the reference (best lag of the mid signal within max_lag_ms: AAC's priming frame,
1024 samples, shifts it). A reference whose sides are nearly identical (L/R correlation at or above mono_corr) has no
sides to tell apart: each export channel must still follow it (own_min) and keep the balance, but which side is which
is not judged. Signals are (n, 2) at one sample rate. The limits are data
(stereo_limits.json); the compare step (PR 49's compare.py) calls `check`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LIMITS = Path(__file__).with_name("stereo_limits.json")
KEYS = ("max_lag_ms", "mono_corr", "own_min", "own_ratio", "balance_tol_db")


def limits(path: Path = LIMITS) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(d[k]) for k in KEYS}


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = a - a.mean(), b - b.mean()
    n = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return round(float(np.sum(a * b)) / n, 4) if n > 0 else None


def _db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    return round(20 * np.log10(r), 2) if r > 1e-9 else -180.0


def lag(reference: np.ndarray, export: np.ndarray, max_lag: int) -> int:
    """Samples the export runs late against the reference (negative: early), by the mid signals' cross-correlation."""
    a, b = reference.mean(axis=1), export.mean(axis=1)
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    vals = np.r_[c[:max_lag + 1], c[n - max_lag:]] if max_lag else c[:1]
    return int(lags[int(np.argmax(vals))])


def check(reference: np.ndarray, export: np.ndarray, lim: dict | None = None, rate: int = 48000) -> dict:
    """{"ok", "detail", "lag", "own", "other", "levels", "reference_corr"}: the export's channels against the reference's."""
    lim = lim or limits()
    ref, out = np.asarray(reference, dtype=np.float64), np.asarray(export, dtype=np.float64)
    for x in (ref, out):
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"a stereo signal is (n, 2), not {x.shape}")
    k = lag(ref, out, int(lim["max_lag_ms"] * rate / 1000)) if len(ref) and len(out) else 0
    out = out[k:] if k > 0 else np.vstack([np.zeros((-k, 2)), out])
    n = min(len(ref), len(out))
    ref, out = ref[:n], out[:n]
    lv_ref, lv_out = [_db(ref[:, c]) for c in (0, 1)], [_db(out[:, c]) for c in (0, 1)]
    base = {"lag": k, "levels": {"reference": lv_ref, "export": lv_out}}
    if max(lv_ref) <= -180:
        return {**base, "ok": True, "detail": "the reference is silent: nothing to compare"}
    if max(lv_out) <= -180:
        return {**base, "ok": False, "detail": "the export is silent where the reference has sound"}
    bad = []
    side = ("left", "right")
    for c in (0, 1):
        if (lv_ref[c] > -180) != (lv_out[c] > -180):
            bad.append(f"the export's {side[c]} is {'silent' if lv_out[c] <= -180 else 'sounding'} where the reference's is {'not' if lv_ref[c] <= -180 else ''}".rstrip())
    d = [lv_out[c] - lv_ref[c] for c in (0, 1) if lv_ref[c] > -180 and lv_out[c] > -180]
    if len(d) == 2 and abs(d[0] - d[1]) > lim["balance_tol_db"]:
        bad.append(f"the balance moved: left {d[0]:+.1f} dB, right {d[1]:+.1f} dB against the reference (limit {lim['balance_tol_db']:g} dB apart)")
    rc = _corr(ref[:, 0], ref[:, 1])
    own = [_corr(out[:, c], ref[:, c]) for c in (0, 1)]
    other = [_corr(out[:, c], ref[:, 1 - c]) for c in (0, 1)]
    res = {**base, "reference_corr": rc, "own": own, "other": other}
    sided = rc is not None and rc < lim["mono_corr"]
    for c in (0, 1):
        o, x = own[c], other[c]
        if o is None or x is None:
            continue
        if o < lim["own_min"]:
            bad.append(f"the export's {side[c]} does not follow the reference's {side[c]} (correlation {o:.4f}, needs at least {lim['own_min']:g})")
        elif sided and (1 - x) < lim["own_ratio"] * (1 - o):
            bad.append(f"the export's {side[c]} does not follow the reference's {side[c]} alone (own {o:.4f}, other {x:.4f}; needs the mismatch with "
                       f"the other side {lim['own_ratio']:g} times the mismatch with its own)")
    if bad:
        return {**res, "ok": False, "detail": "; ".join(bad)}
    if sided:
        return {**res, "ok": True, "detail": f"each side follows its own (own {own[0]}, {own[1]}; other {other[0]}, {other[1]}), lag {k} samples"}
    return {**res, "ok": True, "detail": f"the reference is nearly mono (L/R correlation {rc}): each side follows it (correlation {own[0]}, {own[1]}) "
                                         f"and the balance holds, lag {k} samples"}
