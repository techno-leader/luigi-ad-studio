"""`luigi premiere compare` (B7.4): an export from Premiere against Luigi's reference master.

Four questions, each answered with a number and held to a limit from `compare_limits.json` (a data file: no limit
lives in this code):

- layout: the same frame size, frame rate, length and sound layout;
- colour: the mean colour difference (CIE76 delta E, frame by frame at a small size) over the whole film;
- loudness: integrated loudness within the limit of the reference's, or, when a change was made on purpose, within
  the limit of what that change should give (`expected_change`, worked out from the package's own stems);
- A/V offset: how far the export's sound sits from its picture, measured as (sound lag) - (picture lag) against the
  reference, so an export that is late as a whole is not called out of sync; in ms, with the AAC encoder's priming
  (1024 samples) taken off an AAC export's sound lag first;
- stereo: each side of the export follows the same side of the reference, at the same balance (stereocheck, with
  its own limits file), after the export's sound is lined up by its measured lag.

Nothing here touches Premiere: it reads two files. The colour difference treats both files as Rec. 709 pictures and
reads their code values as sRGB; that is a measure of how far two SDR exports are apart, not a colour-managed one.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ...edit import synth as S
from ...media import audio as A
from ...media import ffmpeg
from ...safety import media_arg
from .. import mediainfo as MI
from . import jsx as J
from . import stereocheck as SC

LIMITS = Path(__file__).with_name("compare_limits.json")
SCHEMA = "luigi.premiere.compare.limits/1"
NEEDED = {"layout": ("duration_frames", "fps", "channels", "sample_rate"), "picture": ("width", "search_frames", "flat_below", "blocks_across", "block_frames"),
          "colour": ("mean_delta_e", "worst_frame_delta_e", "worst_block_delta_e", "mean_lightness_shift"), "loudness": ("integrated_lu", "expected_change_lu"),
          "av": ("offset_ms", "aac_priming_samples", "start_frames", "search_seconds", "min_correlation", "sample_rate")}


def limits(path: str | Path | None = None) -> dict:
    """The limits file, refused when a figure is missing or not a positive number."""
    p = Path(path) if path else LIMITS
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"compare limits: {p.name} cannot be read ({e})") from e
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise ValueError(f"compare limits: {p.name} is not a {SCHEMA} file")
    for group, keys in NEEDED.items():
        g = d.get(group)
        for k in keys:
            v = g.get(k) if isinstance(g, dict) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ValueError(f"compare limits: {group}.{k} must be a number above 0")
    return d


# ---------------------------------------------------------------- picture
def frames(path: str | Path, fps: float, w: int, h: int) -> np.ndarray:
    """The whole film as small RGB frames (n, h, w, 3), float32 0..1, read at `fps`."""
    r = ffmpeg.run(["-loglevel", "error", "-i", media_arg(path), "-an", "-vf", f"fps={fps:g},scale={w}:{h}:flags=area,format=rgb24",
                    "-f", "rawvideo", "-"], timeout=1800, check=True)
    buf = np.frombuffer(r.stdout, np.uint8)
    n = len(buf) // (w * h * 3)
    return buf[: n * w * h * 3].reshape(n, h, w, 3).astype(np.float32) / 255.0


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB code values (0..1) to CIE L*a*b* (D65)."""
    x = np.asarray(rgb, np.float64)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def picture_lag(got: np.ndarray, ref: np.ndarray, search: int, flat_below: float) -> dict:
    """How many frames late the export's picture is (+ = late): the shift with the least difference. On a film whose
    frames barely change no shift can be told from another: `measurable` is then False and the lag is 0."""
    g, r = got.mean(axis=-1) * 255, ref.mean(axis=-1) * 255
    n = min(len(g), len(r))
    errs = {}
    for k in range(-search, search + 1):
        a, b = max(0, k), min(n, n + k)
        if b - a < max(2, n // 2):
            continue
        errs[k] = float(np.mean((g[a:b] - r[a - k:b - k]) ** 2))
    if not errs:
        return {"frames": 0, "measurable": False, "why": "too few frames"}
    best = min(errs, key=lambda k: (errs[k], abs(k)))
    spread = max(errs.values()) - errs[best]
    ok = spread >= flat_below
    return {"frames": best if ok else 0, "measurable": ok, "mse": {str(k): round(v, 2) for k, v in sorted(errs.items())},
            **({} if ok else {"why": "the picture barely changes from frame to frame"})}


def colour_difference(got: np.ndarray, ref: np.ndarray, lag: int = 0, blocks_across: int = 8, block_frames: int = 8) -> dict:
    """Delta E (CIE76) with the export shifted by its picture lag: the mean per frame, the worst frame, the worst
    block (the frame cut into squares, `blocks_across` across; for each, the mean over its worst `block_frames`
    frames), and the mean lightness shift (export less reference)."""
    n = min(len(got), len(ref))
    a, b = max(0, lag), min(n, n + lag)
    if b <= a:
        return {"frames": 0, "mean": None, "worst": None, "worst_frame": None, "worst_block": None, "lightness_shift": None}
    h, w = ref.shape[1:3]
    side = max(1, w // max(1, int(blocks_across)))
    by, bx = max(1, h // side), max(1, w // side)
    per, shift, blk = np.zeros(b - a), np.zeros(b - a), np.zeros((b - a, by, bx))
    for j, i in enumerate(range(a, b)):
        lg, lr = lab(got[i]), lab(ref[i - lag])
        de = np.linalg.norm(lg - lr, axis=-1)
        per[j], shift[j] = de.mean(), (lg[..., 0] - lr[..., 0]).mean()
        blk[j] = de[: by * side, : bx * side].reshape(by, side, bx, side).mean(axis=(1, 3))
    k = int(np.argmax(per))
    top = np.sort(blk, axis=0)[-min(int(block_frames), len(blk)):].mean(axis=0)
    wy, wx = np.unravel_index(int(np.argmax(top)), top.shape)
    return {"frames": int(len(per)), "mean": round(float(per.mean()), 3), "worst": round(float(per[k]), 3), "worst_frame": a + k,
            "worst_block": round(float(top[wy, wx]), 3), "worst_block_at": [round(float((wx + 0.5) / bx), 3), round(float((wy + 0.5) / by), 3)],
            "lightness_shift": round(float(shift.mean()), 3)}


# ---------------------------------------------------------------- sound
def sound_lag(got: np.ndarray, ref: np.ndarray, sr: int, search_s: float) -> tuple[float, float]:
    """Seconds the export's sound is late (+ = late) and the correlation at that lag (-1..1; negative: polarity turned)."""
    L = int(search_s * sr)
    n = min(len(got), len(ref))
    if n < 4 * L or not np.any(got[:n]) or not np.any(ref[:n]):
        return 0.0, 0.0
    g, r = got[:n].astype(np.float64), ref[:n].astype(np.float64)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(g, size) * np.conj(np.fft.rfft(r, size)), size)  # cc[k] = sum g[i + k] r[i]
    lags = np.concatenate([np.arange(0, L + 1), np.arange(-L, 0)])
    vals = np.concatenate([cc[: L + 1], cc[-L:]])
    k = int(np.argmax(np.abs(vals)))  # the strongest match either way up: a negative one is the same sound with its polarity turned
    return float(lags[k]) / sr, float(vals[k] / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))


def expected_change(pkg: str | Path, levels: dict[str, float]) -> dict:
    """What a level change should do to the film's loudness, from the package's own stems: the loudness of
    dialogue + music + sfx with `levels` (dB per stem) applied, less their loudness as they are."""
    pkg = Path(pkg)
    try:
        doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
        name = doc["name"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{pkg.name} is not a package with a readable handoff.json") from e
    if not isinstance(levels, dict) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in levels.values()):
        raise ValueError("a level change is a number of dB")
    bad = sorted(set(levels) - {"dialogue", "music", "sfx"})
    if bad:
        raise ValueError("a level change names a stem: dialogue, music or sfx (not " + ", ".join(bad) + ")")
    missing = [k for k in ("dialogue", "music", "sfx") if not (pkg / "stems" / f"{name}_{k}.wav").is_file()]
    if missing:
        raise ValueError("the package has no " + ", ".join(missing) + " stem")
    stems = {k: S.decode(pkg / "stems" / f"{name}_{k}.wav") for k in ("dialogue", "music", "sfx")}
    n = max(len(x) for x in stems.values())
    if n == 0:
        raise ValueError("the package's stems are empty")
    with tempfile.TemporaryDirectory(prefix="luigi_cmp_") as d:
        out = {}
        for tag, lv in (("as_is", {}), ("changed", levels)):
            mix = sum(S.fit_len(x, n) * J.gain_from_db(lv.get(k, 0.0)) for k, x in stems.items())
            out[tag] = A.measure(S.write_wav(Path(d) / f"{tag}.wav", mix.astype(np.float32)))["I"]
    return {"levels_db": {k: float(v) for k, v in levels.items()}, "as_is_lufs": out["as_is"], "changed_lufs": out["changed"],
            "change_lu": round(out["changed"] - out["as_is"], 2)}


# ---------------------------------------------------------------- the comparison
def _atoms(b: bytes, start: int, end: int):
    """The boxes of an MP4/QuickTime file between `start` and `end`: (type, body start, body end)."""
    i = start
    while i + 8 <= end:
        size, kind = int.from_bytes(b[i:i + 4], "big"), bytes(b[i + 4:i + 8])
        head = 8
        if size == 1 and i + 16 <= end:
            size, head = int.from_bytes(b[i + 8:i + 16], "big"), 16
        elif size == 0:
            size = end - i
        if size < head or i + size > end:
            return
        yield kind, i + head, i + size
        i += size


def priming_left(path: Path, samples: int) -> int:
    """How many of an AAC track's `samples` of encoder priming a decoder still plays: the priming less what the sound
    track's edit list skips (`elst` media time, in the track's own time scale). A file with no edit list keeps it all
    (Premiere's exports, live 11 Dec 2026: the sound 21.3 ms late); ffmpeg's own MP4s skip it. Unreadable: all of it."""
    try:
        b = path.read_bytes()
    except OSError:
        return samples
    for kind, s, e in _atoms(b, 0, len(b)):
        if kind != b"moov":
            continue
        for k2, s2, e2 in _atoms(b, s, e):
            if k2 != b"trak":
                continue
            kids = {k: (a, z) for k, a, z in _atoms(b, s2, e2)}
            mdia = {k: (a, z) for k, a, z in _atoms(b, *kids[b"mdia"])} if b"mdia" in kids else {}
            if b"hdlr" not in mdia or b[mdia[b"hdlr"][0] + 8:mdia[b"hdlr"][0] + 12] != b"soun":
                continue
            if b"edts" not in kids:
                return samples
            el = next(((a, z) for k, a, z in _atoms(b, *kids[b"edts"]) if k == b"elst"), None)
            if el is None:
                return samples
            a = el[0]
            v, n = b[a], int.from_bytes(b[a + 4:a + 8], "big")
            if not n:
                return samples
            w = 8 if v == 1 else 4
            entries = [(int.from_bytes(b[a + 8 + j * (2 * w + 4):a + 8 + j * (2 * w + 4) + w], "big"),
                        int.from_bytes(b[a + 8 + j * (2 * w + 4) + w:a + 8 + j * (2 * w + 4) + 2 * w], "big", signed=True)) for j in range(n)]
            media_time = next((mt for _d, mt in entries if mt >= 0), 0)  # an empty edit (-1) delays; the first real one says where the sound starts
            return max(0, samples - media_time)
    return samples


def _info(p: Path) -> dict:
    try:
        i = MI.info(p)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as e:
        raise ValueError(f"{p.name} cannot be read as a film") from e
    if not i.get("has_video") or not i.get("width") or not float(i.get("fps") or 0) > 0:
        raise ValueError(f"{p.name} has no picture")
    if not i.get("has_audio"):
        raise ValueError(f"{p.name} has no sound")
    return i


def compare(export: str | Path, reference: str | Path, *, limits_path: str | Path | None = None, expect_lu: float | None = None) -> dict:
    """`export` against `reference`: a list of checks, each with its value and the limit it was held to.
    `expect_lu` is a loudness change made on purpose: the export must then differ by that much, not match.
    Raises ValueError when it cannot run (a file that is missing, not a film, or without picture or sound)."""
    lim = limits(limits_path)
    if expect_lu is not None and (isinstance(expect_lu, bool) or not isinstance(expect_lu, (int, float)) or not math.isfinite(expect_lu)):
        raise ValueError("the expected loudness change is a number of LU")
    export, reference = Path(export), Path(reference)
    for p in (export, reference):
        if not p.is_file():
            raise ValueError(f"no such file: {p.name}")
    ge, gr = _info(export), _info(reference)
    try:
        return _compare(export, reference, ge, gr, lim, expect_lu)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"the two films could not be read through: {str(e)[-200:]}") from e


def _compare(export: Path, reference: Path, ge: dict, gr: dict, lim: dict, expect_lu: float | None) -> dict:
    fps = float(gr["fps"])
    checks: list[dict] = []

    def add(check: str, ok: bool, value, limit, detail: str = "") -> None:
        checks.append({"check": check, "ok": bool(ok), "value": value, "limit": limit, **({"detail": detail} if detail else {})})

    L = lim["layout"]
    add("frame size", [ge.get("width"), ge.get("height")] == [gr.get("width"), gr.get("height")], [ge.get("width"), ge.get("height")], [gr.get("width"), gr.get("height")])
    add("frame rate", abs(float(ge.get("fps") or 0) - fps) <= L["fps"], ge.get("fps"), f"{fps:g} within {L['fps']:g}")
    dd = (float(ge.get("duration") or 0) - float(gr.get("duration") or 0)) * fps
    add("length", abs(dd) <= L["duration_frames"], round(dd, 2), f"within {L['duration_frames']:g} frames of the reference")
    add("sound layout", (ge.get("channels"), ge.get("sample_rate")) == (gr.get("channels"), gr.get("sample_rate")),
        [ge.get("channels"), ge.get("sample_rate")], [gr.get("channels"), gr.get("sample_rate")])

    P = lim["picture"]
    w = int(P["width"])
    h = max(2, int(round(w * gr["height"] / gr["width"] / 2)) * 2)
    fe, fr = frames(export, fps, w, h), frames(reference, fps, w, h)
    if not len(fe) or not len(fr):
        raise ValueError("a film gave no frames")
    lag = picture_lag(fe, fr, int(P["search_frames"]), float(P["flat_below"]))
    C = lim["colour"]
    cd = colour_difference(fe, fr, lag["frames"], int(P["blocks_across"]), int(P["block_frames"]))
    if cd["mean"] is None:
        add("colour difference (mean delta E)", False, None, C["mean_delta_e"], "no frames in common")
    else:
        add("colour difference (mean delta E)", cd["mean"] <= C["mean_delta_e"], cd["mean"], C["mean_delta_e"], f"{cd['frames']} frames")
        add("colour difference (worst frame)", cd["worst"] <= C["worst_frame_delta_e"], cd["worst"], C["worst_frame_delta_e"], f"frame {cd['worst_frame']}")
        add("colour difference (worst part of the picture)", cd["worst_block"] <= C["worst_block_delta_e"], cd["worst_block"], C["worst_block_delta_e"],
            f"around {cd['worst_block_at'][0]:.0%} across, {cd['worst_block_at'][1]:.0%} down")
        add("lightness shift", abs(cd["lightness_shift"]) <= C["mean_lightness_shift"], cd["lightness_shift"], f"within {C['mean_lightness_shift']:g} L*")

    Lo = lim["loudness"]
    le, lr = A.measure(export), A.measure(reference)
    d_i = round(le["I"] - lr["I"], 2)
    if expect_lu is None:
        add("loudness matches the reference", abs(d_i) <= Lo["integrated_lu"], d_i, f"within {Lo['integrated_lu']:g} LU")
    else:
        add("loudness moved by the expected amount", abs(d_i - expect_lu) <= Lo["expected_change_lu"], d_i,
            f"{expect_lu:+.2f} LU within {Lo['expected_change_lu']:g}")

    V = lim["av"]
    sr = int(V["sample_rate"])
    s_lag, corr = sound_lag(S.decode(export, sr=sr).mean(axis=1), S.decode(reference, sr=sr).mean(axis=1), sr, float(V["search_seconds"]))
    aac = str(ge.get("acodec") or "").lower() == "aac"
    priming = priming_left(export, int(V["aac_priming_samples"])) / float(ge.get("sample_rate") or 48000) if aac else 0.0
    net = s_lag - priming  # the sound's lag less the AAC priming a decoder plays as silence when the file has no edit list
    off_ms = (net - lag["frames"] / fps) * 1000
    where = (f"sound {s_lag * 1000:+.1f} ms" + (f" less {priming * 1000:.1f} ms AAC priming" if aac else "") + f", picture {lag['frames']:+d} frames"
             + ("" if lag["measurable"] else " (picture lag not measurable: " + lag["why"] + ")"))
    stereo = None
    if abs(corr) < V["min_correlation"]:
        add("A/V offset", False, None, f"within {V['offset_ms']:g} ms", f"the two soundtracks do not line up (correlation {corr:.2f})")
    else:
        add("sound polarity", corr > 0, round(corr, 3), "the same way up as the reference")
        add("A/V offset", abs(off_ms) <= V["offset_ms"], round(off_ms, 2), f"within {V['offset_ms']:g} ms", where)
        start = max(abs(lag["frames"]), abs(net * fps))
        add("starts with the reference", start <= V["start_frames"], round(start, 2), f"within {V['start_frames']:g} frame", where)
        # stereo, judged on its own: the export lined up by its measured lag (stereocheck searches only a few ms more)
        # and turned the right way up, so a late or inverted export is called out once, by the checks above
        if expect_lu is not None:  # changed on purpose: the sides no longer match the reference; the untouched export is where stereo is judged
            add("stereo: each side follows the reference's", True, None, "stereo_limits.json",
                "not judged: this export differs from the reference on purpose (an expected loudness change)")
        else:
            rate = 48000  # stereocheck's limits were measured at 48 kHz
            er, rr = S.decode(export, sr=rate), S.decode(reference, sr=rate)
            k = int(round(s_lag * rate))
            er = er[k:] if k > 0 else np.vstack([np.zeros((-k, 2), np.float32), er])
            stereo = SC.check(rr, er * (1.0 if corr > 0 else -1.0), rate=rate)
            add("stereo: each side follows the reference's", stereo["ok"], stereo.get("own"), "stereo_limits.json", stereo["detail"])
    return {"ok": all(c["ok"] for c in checks), "export": export.name, "reference": reference.name, "checks": checks,
            "picture_lag": lag, "colour": cd, "loudness": {"export": {"I": le["I"], "TP": le["TP"]}, "reference": {"I": lr["I"], "TP": lr["TP"]},
                                                           "difference_lu": d_i, "expected_lu": expect_lu},
            "sound_lag_ms": round(s_lag * 1000, 1), "aac_priming_ms": round(priming * 1000, 2), "correlation": round(corr, 3),
            "stereo": stereo, "limits": {k: lim[k] for k in NEEDED}}
