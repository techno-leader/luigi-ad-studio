"""B3 acceptance: an E1 package from seeded random library clips, opened and edited in the real Premiere Pro 2027
through the Luigi bridge, then checked on its exports.

    PYTHONPATH=. .venv/bin/python scripts/b3_premiere_acceptance.py            # everything (needs Premiere open)
    PYTHONPATH=. .venv/bin/python scripts/b3_premiere_acceptance.py --stage    # only pick clips and build the package

Steps:
 1. picks: two speakers (raw, English) and three product clips from the footage registry, seeded (recorded in
    picks.json), never the ADOBE-00 clips, no clip twice; one speaker and one product file renamed to Hebrew and
    Devanagari (with spaces), so the package carries non-Latin names
 2. deliver 9:16 and 4:5 (engine test), the package written onto a separate media volume (a disk image mounted at
    /Volumes/Luigi Media Ñ, no admin rights), Mac and Windows roots; `luigi package verify` there
 3. Premiere: a new project on the internal disk, both sequences imported, caption tracks made, proxies attached;
    a baseline export of each aspect, compared with Luigi's own master
 4. edits: extend the hook 15 frames into its handle with ripple; replace the second cutaway with another take
    (audio layout checked first); change two caption words (Luigi regenerates, the pages go back); music -6 dB
 5. save, close, reopen; every edit still there; export each aspect again (H.264 Match Source - High bitrate)
 6. checks on the exports: size, rate, length; picture frame-exact against the original at mid-shot; every cut on its
    frame; dialogue against the expected per-shot dialogue at every shot (within one frame, no drift)

Luigi never quits Premiere and never answers its dialogs: a step that blocks is reported and the run stops.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from luigi.edit import run
from luigi.edit import synth as S
from luigi.export import fcp7 as X
from luigi.export import handoff as HO
from luigi.export import mediainfo as MI
from luigi.export.adobe import bridge
from luigi.export.adobe import jsx as J
from luigi.export.adobe import premiere as P
from luigi.export.regen import regenerate_captions
from luigi.media import audio as A
from luigi.media import ffmpeg
from luigi.safety import media_arg

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
REG = OD / "Luigi_Video_Studio/video-studio/registry/footage/footage.json"
RUN = Path.home() / "Claude code/luigi_b3_run"
CACHE = Path.home() / "Claude code/luigi_b3_cache"
VOL_NAME = "Luigi Media Ñ"
VOL = Path("/Volumes") / VOL_NAME
IMG = RUN / "luigi_media.sparseimage"
SEED = "b3-acceptance-1"
NAME = "b3_accept"
FPS = 30
TICK = J.TICKS // FPS
NOT_AGAIN = {"cc_cream_cora_dale_ugc_1_a7f1e6", "img_7523_803265"}  # ADOBE-00's clips
LOG: list = []


def log(step: str, **kw) -> dict:
    rec = {"step": step, "t": round(time.time() - T0, 1), **kw}
    LOG.append(rec)
    print(json.dumps(rec, ensure_ascii=False, default=str)[:600], flush=True)
    return rec


def seed_of(key: str) -> int:
    return int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:8], 16)


def local(c: dict) -> Path | None:
    p = OD / "Luigi_Video_Studio/footage" / c["rel"] if c.get("rel") else None
    return p if p and p.is_file() else None


# ------------------------------------------------------------------ 1. picks
def picks() -> dict:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    speech = [c for c in reg if local(c) and c["id"] not in NOT_AGAIN and c.get("stage") == "raw" and (c.get("speech") or {}).get("has_speech")
              and (c.get("speech") or {}).get("language") == "en" and c["probe"]["duration"] >= 16]
    product = [c for c in reg if local(c) and c["id"] not in NOT_AGAIN and c.get("stage") in ("raw", "other")
               and not (c.get("speech") or {}).get("has_speech") and c["probe"]["duration"] >= 6]
    rnd = random.Random(seed_of("speech"))  # nosec B311: a seeded test pick, not security
    rnd.shuffle(speech)
    sp = [speech[0]] + [next(c for c in speech[1:] if c.get("creator") != speech[0].get("creator"))]
    rnd = random.Random(seed_of("product"))  # nosec B311
    rnd.shuffle(product)
    pr = [c for c in product if c["id"] not in {x["id"] for x in sp}][:2]
    # the replacement take: the next product clip, preferring one whose sound has a different channel count from the
    # stereo package files (so the audio-layout check has something to do)
    rest = [c for c in product if c["id"] not in {x["id"] for x in sp + pr}]
    repl = next((c for c in rest[:12] if MI.info(local(c)).get("channels") not in (2,)), rest[0])
    out = {"seed": SEED, "speech": [{"id": c["id"], "creator": c.get("creator"), "file": str(local(c))} for c in sp],
           "product": [{"id": c["id"], "creator": c.get("creator"), "file": str(local(c))} for c in pr],
           "replacement": {"id": repl["id"], "creator": repl.get("creator"), "file": str(local(repl))}}
    return out


def stage_sources(pk: dict) -> dict:
    """The picks under staged names: one speaker and one product clip in Hebrew and Devanagari with spaces."""
    d = RUN / "sources"
    d.mkdir(parents=True, exist_ok=True)
    names = {"v1": "שיחה ראשונה " + Path(pk["speech"][0]["file"]).stem[:12] + Path(pk["speech"][0]["file"]).suffix,
             "v2": Path(pk["speech"][1]["file"]).name,
             "v3": "उत्पाद शॉट & glow" + Path(pk["product"][0]["file"]).suffix,
             "v4": Path(pk["product"][1]["file"]).name}
    srcs = {"v1": pk["speech"][0]["file"], "v2": pk["speech"][1]["file"], "v3": pk["product"][0]["file"], "v4": pk["product"][1]["file"]}
    out = {}
    for k, n in names.items():
        dst = d / n
        if not dst.exists():
            shutil.copyfile(srcs[k], dst)
        out[k] = dst
    return out


def segments(words: list[dict], dur: float, n: int = 2, want: float = 4.5, tail: float = 2.0) -> list[tuple[float, float]]:
    """n speech segments of about `want` seconds, each starting on a word and ending on a word followed by a pause,
    with at least `tail` seconds of the clip after it (a handle to extend into)."""
    out, i = [], 0
    ws = [w for w in words if float(w["end"]) > float(w["start"])]
    while len(out) < n and i < len(ws):
        a = float(ws[i]["start"])
        j = i
        while j + 1 < len(ws) and float(ws[j]["end"]) - a < want:
            j += 1
        k = j
        while k + 1 < len(ws) and float(ws[k + 1]["start"]) - float(ws[k]["end"]) < 0.12 and float(ws[k]["end"]) - a < want + 2.0:
            k += 1
        b = float(ws[k]["end"]) + 0.05
        if b - a >= 2.5 and dur - b >= tail and (not out or a >= out[-1][1] + 0.5):
            out.append((round(max(0.0, a - 0.05), 3), round(b, 3)))
            i = k + 1
            while i < len(ws) and float(ws[i]["start"]) < b + 1.0:
                i += 1
        else:
            i += 1
    if len(out) < n:
        raise SystemExit(f"could not find {n} speech segments with handles")
    return out


def build(pk: dict, src: dict) -> dict:
    words = {}
    for k in ("v1", "v2"):
        tr = run("transcript", {"src": src[k]}, {}, cache_root=CACHE)
        words[k] = json.loads(Path(tr.files["transcript"]).read_text(encoding="utf-8")).get("words", [])
    s1 = segments(words["v1"], ffmpeg.duration(src["v1"]), 2)
    s2 = segments(words["v2"], ffmpeg.duration(src["v2"]), 1)
    ev = [{"clip": "v1", "in": s1[0][0], "out": s1[0][1], "label": "hook", "id": "itm_hook"},
          {"clip": "v2", "in": s2[0][0], "out": s2[0][1], "label": "claim", "id": "itm_claim"},
          {"clip": "v1", "in": s1[1][0], "out": s1[1][1], "label": "close", "id": "itm_close"}]
    d1, d2 = ev[0]["out"] - ev[0]["in"], ev[1]["out"] - ev[1]["in"]
    p3, p4 = ffmpeg.duration(src["v3"]), ffmpeg.duration(src["v4"])
    cut = [{"clip": "v3", "in": round(min(1.0, p3 - 2.2), 2), "at": round(min(1.5, d1 - 2.0), 2), "dur": 1.8, "label": "product A", "id": "itm_productA"},
           {"clip": "v4", "in": round(min(1.0, p4 - 2.2), 2), "at": round(d1 + min(1.0, d2 - 2.0), 2), "dur": 1.8, "label": "product B", "id": "itm_productB"}]
    total = sum(e["out"] - e["in"] for e in ev)
    edl = {"fps": FPS, "events": ev, "cutaways": cut}
    (RUN / "edl.json").write_text(json.dumps(edl, indent=1), encoding="utf-8")
    pkg_root = VOL / "b3 acceptance" / f"{NAME}_package"
    r = run("deliver", {"edl": RUN / "edl.json", **{k: v for k, v in src.items()}},
            {"name": NAME, "aspects": ["9:16", "4:5"],
             "xml_roots": {"mac": str(pkg_root), "win": "D:/Luigi Media/b3 acceptance/b3_accept_package"},
             "type": {"titles": [{"text": "Shop now", "start": round(total - 2.2, 2), "end": round(total - 0.2, 2)}]},
             "handoff": {"project_id": "prj_B3ACCEPTANCE", "revision": 1}},
            cache_root=CACHE)
    return {"result": r, "edl": edl, "pkg_root": pkg_root, "words": words}


def mount_volume() -> None:
    if VOL.is_dir():
        return
    RUN.mkdir(parents=True, exist_ok=True)
    if not IMG.exists():
        cmd = ["/usr/bin/hdiutil", "create", "-size", "12g", "-fs", "APFS", "-volname", VOL_NAME, "-type", "SPARSE", str(IMG.with_suffix(""))]
        subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603  (fixed tool, our own image)
    subprocess.run(["/usr/bin/hdiutil", "attach", str(IMG), "-nobrowse"], check=True, capture_output=True)  # noqa: S603  (fixed tool, our own image)


def place_package(res: dict) -> Path:
    mount_volume()
    dst = res["pkg_root"]
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(res["result"].files["package"], dst)
    masters = dst.parent / "masters"
    if masters.exists():
        shutil.rmtree(masters)
    shutil.copytree(res["result"].files["masters"], masters)
    return dst


# ------------------------------------------------------------------ checks on an export
def gray_frames(path: str | Path, t0: float, n: int, w: int = 96, crop: tuple[float, float] | None = None, cover: tuple[int, int] | None = None,
                fps: float | None = None) -> np.ndarray:
    """n frames from t0 as small grey arrays; with `fps`, resampled to that rate first (a 60 fps source read at the
    sequence's 30 fps steps, the way Premiere shows it)."""
    vf = [f"fps={fps:g}"] if fps else []
    if cover:
        vf.append(f"scale={cover[0]}:{cover[1]}:force_original_aspect_ratio=increase:flags=bicubic,crop={cover[0]}:{cover[1]}")
    vf.append(f"scale={w}:-2:flags=area,format=gray")
    r = ffmpeg.run(["-loglevel", "error", "-ss", f"{max(0.0, t0):.4f}", "-i", media_arg(path), "-frames:v", str(n), "-vf", ",".join(vf),
                    "-f", "rawvideo", "-"], check=True)
    buf = np.frombuffer(r.stdout, np.uint8)
    h = len(buf) // (w * n) if n else 0
    fr = buf[: w * h * n].reshape(n, h, w).astype(np.float32) if h else np.zeros((0, 1, w), np.float32)
    if crop and len(fr):
        fr = fr[:, int(crop[0] * h):int(crop[1] * h)]
    return fr


def clear_frame(seq: dict, clip: dict) -> int:
    """A frame inside the clip that no clip on a higher picture track (except caption and title layers, which sit
    outside the compared band) covers: the middle of the longest uncovered stretch."""
    a, b = clip["start"] // TICK, clip["end"] // TICK
    covers = sorted((c["start"] // TICK, c["end"] // TICK) for c in seq["video"] if c["track"] > clip["track"]
                    and not c["name"].startswith(("caption:", "title:")) and c["start"] // TICK < b and c["end"] // TICK > a)
    gaps, cur = [], a
    for s, e in covers:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < b:
        gaps.append((cur, b))
    g = max(gaps, key=lambda x: x[1] - x[0]) if gaps else (a, b)
    return (g[0] + g[1]) // 2


def frame_match(export: Path, seq: dict, clip: dict, fps: float = FPS, k_max: int = 4) -> dict:
    """The exported frame inside a clip (where nothing covers it) against the clip's media at the expected source
    time and its neighbours, read at the sequence's frame steps: the best match must be the expected frame. Compared
    on the frame's upper band (clear of captions)."""
    f = clear_frame(seq, clip)
    src_t = (clip["inPoint"] + f * TICK - clip["start"]) / J.TICKS
    band = (0.06, 0.42)
    e = gray_frames(export, f / fps, 1, crop=band)
    cand = gray_frames(clip["media"], src_t - k_max / fps, 2 * k_max + 1, crop=band, cover=(seq["w"], seq["h"]), fps=fps)
    if not len(e) or not len(cand):
        return {"clip": clip["name"], "ok": False, "detail": "no frames"}
    errs = [float(np.mean((cand[i] - e[0]) ** 2)) for i in range(len(cand))]
    best = int(np.argmin(errs)) - k_max
    return {"clip": clip["name"], "at_frame": f, "best_offset_frames": best, "mse_best": round(min(errs), 1),
            # within one frame (the acceptance bar; a 60 fps or variable-rate phone source sampled at 30 fps has two
            # equally right frames, and Luigi's own master picks the same one as Premiere), or a static shot where the
            # expected frame is visually the same as the best (RMS under 4 grey levels)
            "mse_at_expected": round(errs[k_max], 1), "ok": abs(best) <= 1 or errs[k_max] <= 15.0}


def cut_positions(export: Path, frames: list[int], fps: float = FPS) -> list[dict]:
    out = []
    for b in frames:
        fr = gray_frames(export, (b - 5) / fps, 10)
        if len(fr) < 10:
            continue
        d = [float(np.mean(np.abs(fr[i] - fr[i - 1]))) for i in range(1, len(fr))]
        found = b - 5 + 1 + int(np.argmax(d))
        out.append({"expected": b, "found": found, "offset": found - b, "ok": abs(found - b) <= 1, "jump": round(max(d), 1)})
    return out


def expected_dialogue(seq: dict, n: int, sr: int) -> np.ndarray:
    x = np.zeros(n, np.float32)
    zero_db = 0.17782799899578
    for c in seq["audio"]:
        if c["track"] != 0 or not c["media"] or c.get("disabled"):
            continue
        a, b = c["start"] * sr // J.TICKS, c["end"] * sr // J.TICKS
        s0 = c["inPoint"] / J.TICKS
        seg = S.decode(c["media"], sr=sr, start=s0, dur=(b - a) / sr + 0.01).mean(axis=1)
        g = (c["level"] / zero_db) if c.get("level") else 1.0
        seg = S.fit_len(seg[:, None], b - a)[:, 0] * g
        x[a:a + len(seg)] += seg[: max(0, n - a)]
    return x


def lag_of(ref: np.ndarray, got: np.ndarray, sr: int, max_lag: float = 0.25) -> tuple[float, float]:
    """Lag (seconds, + = export late) maximising the normalised cross-correlation, and the peak value."""
    L = int(max_lag * sr)
    n = len(ref) + 2 * L
    f = np.fft.rfft(np.pad(got, (0, max(0, n - len(got)))), n)
    g = np.fft.rfft(np.pad(ref, (L, max(0, n - len(ref) - L))), n)
    cc = np.fft.irfft(f * np.conj(g), n)
    cc = np.concatenate([cc[-L:], cc[: L + 1]])
    k = int(np.argmax(cc))
    peak = float(cc[k] / (np.linalg.norm(ref) * np.linalg.norm(got[: len(ref) + 2 * L]) + 1e-9))
    return (k - L) / sr, peak


def av_alignment(export: Path, seq: dict, sr: int = 8000) -> dict:
    dur = ffmpeg.duration(export)
    n = int(dur * sr)
    exp = expected_dialogue(seq, n, sr)
    got = S.fit_len(S.decode(export, sr=sr).mean(axis=1)[:, None], n)[:, 0]
    rows = []
    for c in sorted([c for c in seq["audio"] if c["track"] == 0], key=lambda c: c["start"]):
        a, b = c["start"] * sr // J.TICKS, c["end"] * sr // J.TICKS
        m0, m1 = a + (b - a) // 4, b - (b - a) // 4
        L = int(0.25 * sr)
        ref = exp[m0:m1]
        if np.linalg.norm(ref) < 1e-4:
            continue
        lag, peak = lag_of(ref, got[max(0, m0 - L):m1 + L] if m0 >= L else np.pad(got[: m1 + L], (L - m0, 0)), sr)
        rows.append({"clip": c["name"], "at_s": round(c["start"] / J.TICKS, 3), "lag_ms": round(lag * 1000, 1), "corr": round(peak, 3)})
    lags = [r["lag_ms"] for r in rows]
    frame_ms = 1000 / FPS
    ok = bool(rows) and all(abs(x) < frame_ms for x in lags) and (max(lags) - min(lags) < frame_ms) and all(r["corr"] > 0.3 for r in rows)
    return {"rows": rows, "max_abs_lag_ms": max(abs(x) for x in lags) if lags else None, "drift_ms": round(max(lags) - min(lags), 1) if lags else None,
            "ok": ok}


def check_export(export: Path, seq: dict, label: str, master: Path | None = None) -> dict:
    inf = MI.info(export)
    want_s = seq["end"] / J.TICKS
    basic = {"size": [inf.get("width"), inf.get("height")], "fps": inf.get("fps"), "duration": inf.get("duration"), "audio": inf.get("layout"),
             "rate": inf.get("sample_rate"), "ok_size": [inf.get("width"), inf.get("height")] == [seq["w"], seq["h"]],
             "ok_fps": abs(float(inf.get("fps") or 0) - FPS) < 0.01, "ok_duration": abs(float(inf.get("duration") or 0) - want_s) <= 1.5 / FPS,
             "ok_audio": inf.get("channels") == 2 and inf.get("sample_rate") == 48000}
    v1 = sorted([c for c in seq["video"] if c["track"] == 0], key=lambda c: c["start"])
    frames = [frame_match(export, seq, c) for c in v1] + [frame_match(export, seq, c) for c in seq["video"] if c["track"] == 1]
    if master is not None and master.is_file():
        for fr in frames:  # the look: Premiere's frame against Luigi's master at the same frame (both full frames, small)
            a_, b_ = gray_frames(export, fr["at_frame"] / FPS, 1), gray_frames(master, fr["at_frame"] / FPS, 1)
            fr["mse_vs_luigi_master"] = round(float(np.mean((a_[0] - b_[0]) ** 2)), 1) if len(a_) and len(b_) else None
    bounds = sorted({c["start"] // TICK for c in v1[1:]} | {c["start"] // TICK for c in seq["video"] if c["track"] == 1}
                    | {c["end"] // TICK for c in seq["video"] if c["track"] == 1})
    cuts = cut_positions(export, bounds)
    av = av_alignment(export, seq)
    loud = A.measure(export)
    ok = all(v for k, v in basic.items() if k.startswith("ok_")) and all(f["ok"] for f in frames) and all(c["ok"] for c in cuts) and av["ok"]
    return {"label": label, "file": str(export), **basic, "frames": frames, "cuts": cuts, "av": av, "loudness": {"I": loud["I"], "TP": loud["TP"]}, "ok": ok}


def stills(export: Path, seq: dict, out: Path, tag: str) -> list[str]:
    """Frames for the results page: the middle of every shot and cutaway, and either side of each cut."""
    out.mkdir(parents=True, exist_ok=True)
    names = []
    pts = []
    for c in sorted(seq["video"], key=lambda c: c["start"]):
        if c["track"] in (0, 1):
            pts.append(((c["start"] + c["end"]) // 2 // TICK, f"mid {c['name']}"))
    for i, (f, lab) in enumerate(sorted(pts)):
        p = out / f"{tag}_{i:02d}.jpg"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{f / FPS:.4f}", "-i", media_arg(export), "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "3", media_arg(p)])
        names.append((p.name, f"{lab} (frame {f})"))
    return names


# ------------------------------------------------------------------ main
def main() -> int:
    global T0
    T0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true", help="only pick and build the package")
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    out = RUN / "results"
    out.mkdir(exist_ok=True)
    res_doc: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": LOG}
    try:
        pk = picks()
        (RUN / "picks.json").write_text(json.dumps(pk, indent=1, ensure_ascii=False), encoding="utf-8")
        log("picks", **pk)
        src = stage_sources(pk)
        log("staged sources", files={k: v.name for k, v in src.items()})
        b = build(pk, src)
        r = b["result"]
        ver = json.loads(Path(r.files["verification"]).read_text(encoding="utf-8"))
        log("deliver", ok=ver["ok"], failed=[c["check"] for c in ver["checks"] if not c["ok"]], seconds=r.seconds, edl=b["edl"])
        pkg = place_package(b)
        vr = HO.verify(pkg)
        log("verify on the media volume", ok=vr["ok"], failed=[c for c in vr["checks"] if not c["ok"]], warnings=vr["warnings"], levels=vr["levels"], where=str(pkg))
        res_doc.update({"package": str(pkg), "verify": vr, "deliver_failed": [c["check"] for c in ver["checks"] if not c["ok"]], "edl": b["edl"]})
        if args.stage:
            return 0
        if not bridge.available():
            log("premiere", error="Premiere with the Luigi bridge is not running")
            return 2
        log("premiere", **P.state())
        proj = P.fresh_project(RUN / "premiere", "b3_acceptance")  # a new file per run: nothing rewrites a .prproj Premiere has open
        op = P.open_package(pkg, proj)
        ins = op["inspect"]
        seqs = {s["name"]: s for s in ins["sequences"]}
        doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
        imp = []
        for s in doc["sequences"]:
            q = seqs.get(s["name"])
            xr = X.read((pkg / s["xml"]["mac"]["originals"]).read_text(encoding="utf-8"))
            imp.append({"sequence": s["name"], "size_ok": q is not None and [q["w"], q["h"]] == s["size"],
                        "clips": len(q["video"]) + len(q["audio"]) if q else 0, "clips_in_xml": len(xr["clips"]),
                        "offline": [c["name"] for c in (q["video"] + q["audio"] if q else []) if c["offline"]],
                        "markers": len(q["markers"]) if q else 0, "markers_in_xml": len(xr["markers"]),
                        "proxies": sorted({c["media"].split("/")[-1] for c in (q["video"] if q else []) if c.get("proxy")}),
                        "scales": sorted({c["scale"] for c in (q["video"] if q else []) if c["track"] == 0}),
                        "audio_rate": q["audio_rate"] if q else None})
        cap_steps = [s for s in op["steps"] if s["step"].startswith("caption track")]
        log("import", sequences=imp, caption_tracks=[{"seq": s["step"], "made": s.get("made"), "error": s.get("error")} for s in cap_steps],
            proxies=[s for s in op["steps"] if s["step"].startswith("attach proxy")])
        res_doc["import"] = {"sequences": imp, "caption_tracks": cap_steps}
        preset = pkg / doc["export_preset"] if doc.get("export_preset") else None
        if preset is None or not preset.is_file():
            raise SystemExit("no export preset in the package")
        # baseline exports, before any edit
        ex_dir = RUN / "exports"
        ex_dir.mkdir(exist_ok=True)
        res_doc["baseline"] = {}
        for s in doc["sequences"]:
            f = ex_dir / f"{s['name']}_baseline.mp4"
            f.unlink(missing_ok=True)
            e = P.export(s["name"], f, preset)
            master = pkg.parent / "masters" / f"{NAME}_{s['name'].split('_')[-1]}_h264.mp4"
            chk = check_export(f, P.seq_of(s["name"]), f"baseline {s['aspect']}", master)
            if master.is_file():
                lm = A.measure(master)
                chk["luigi_master_loudness"] = {"I": lm["I"], "TP": lm["TP"]}
                mfr = [frame_match(master, P.seq_of(s["name"]), c) for c in P.seq_of(s["name"])["video"] if c["track"] == 0]
                chk["luigi_master_frames"] = mfr
            res_doc["baseline"][s["aspect"]] = chk
            log(f"baseline export {s['aspect']}", export=e.get("ok"), error=e.get("error"), ok=chk["ok"], av=chk["av"], cuts=chk["cuts"],
                frames=[(x["clip"], x["best_offset_frames"]) for x in chk["frames"]])
        seq9, seq45 = f"{NAME}_9x16", f"{NAME}_4x5"
        # 4. edits
        edits = {}
        edits["extend"] = P.ripple(seq9, "hook", 15, pkg)
        log("extend hook +15 frames with ripple (9:16)", ok=edits["extend"]["ok"], moved=edits["extend"]["plan"]["moved"],
            straddling=edits["extend"]["plan"]["straddling"], wrong=edits["extend"]["wrong"], error=edits["extend"]["result"].get("error"))
        rp = Path(pk["replacement"]["file"])
        edits["replace"] = P.replace(seq9, "product B", rp, RUN / "replacements")
        log("replace product B with another take", **{k: v for k, v in edits["replace"].items() if k != "scales_set"},
            layout_old=list(map(int, P.E.layout(edits["replace"]["old"]))), layout_new=list(map(int, P.E.layout(rp))))
        edits["captions"] = {}
        changes = pick_caption_changes(pkg)
        for asp, sq in (("9:16", seq9), ("4:5", seq45)):
            rg = regenerate_captions(pkg, asp, changes, RUN / "premiere" / "captions_regenerated", CACHE, rev=1)
            s = P.seq_of(sq)
            top = max(c["track"] for c in s["video"])
            rt = P.replace_track(sq, "video", top, rg["layer"], [(a_, b_) for a_, b_, _ in rg["pages"]])
            ct = bridge.jsx(J.caption_track(sq, str(rg["srt"])))
            edits["captions"][asp] = {"changes": changes, "pages": len(rg["pages"]), "replaced": rt["ok"], "removed": rt["removed"],
                                      "caption_track": ct, "srt": str(rg["srt"]), "texts": [t for _, _, t in rg["pages"]]}
            log(f"captions regenerated and reimported ({asp})", **{k: v for k, v in edits["captions"][asp].items() if k != "texts"})
        edits["music"] = {}
        for sq in (seq9, seq45):
            edits["music"][sq] = P.set_level(sq, "music (mixed, ducked)", -6.0)
            log(f"music -6 dB ({sq})", **edits["music"][sq])
        before = P.inspect()
        sv = P.save()
        log("save", **sv)
        ro = P.reopen(proj)
        after = P.inspect()
        same = compare_states(before, after)
        log("close and reopen", **ro, edits_kept=same["ok"], differences=same["diff"][:10])
        res_doc["edits"] = edits
        res_doc["reopen"] = same
        res_doc["final"] = {}
        for s in doc["sequences"]:
            f = ex_dir / f"{s['name']}_edited.mp4"
            f.unlink(missing_ok=True)
            e = P.export(s["name"], f, preset)
            chk = check_export(f, P.seq_of(s["name"]), f"edited {s['aspect']}")  # the cut changed: no frame-for-frame look against the master
            chk["stills"] = stills(f, P.seq_of(s["name"]), out / "frames", f"edited_{s['name'].split('_')[-1]}")
            res_doc["final"][s["aspect"]] = chk
            log(f"export after reopen {s['aspect']}", export=e.get("ok"), error=e.get("error"), ok=chk["ok"], size=chk["size"], duration=chk["duration"],
                av=chk["av"], cuts=chk["cuts"], frames=[(x["clip"], x["best_offset_frames"]) for x in chk["frames"]], loudness=chk["loudness"])
        for s in doc["sequences"]:
            chk = res_doc["baseline"][s["aspect"]]
            chk["stills"] = stills(Path(chk["file"]), P.seq_of(s["name"]), out / "frames", f"baseline_{s['name'].split('_')[-1]}")
        res_doc["ok"] = bool(vr["ok"] and all(i["size_ok"] and not i["offline"] for i in imp) and edits["extend"]["ok"] and edits["replace"]["ok"]
                             and all(v["replaced"] for v in edits["captions"].values()) and same["ok"]
                             and all(c["ok"] for c in res_doc["final"].values()) and all(c["ok"] for c in res_doc["baseline"].values()))
        log("done", ok=res_doc["ok"])
        return 0 if res_doc["ok"] else 1
    except Exception as e:  # noqa: BLE001  the run reports what stopped it
        log("stopped", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        res_doc["ok"] = False
        return 1
    finally:
        res_doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (out / "results.json").write_text(json.dumps(res_doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def pick_caption_changes(pkg: Path) -> dict:
    """Two words from the captions to change (seeded): each replaced by an upper-case marker word, so the change is
    visible on the regenerated pages."""
    words = json.loads((pkg / "words.json").read_text(encoding="utf-8")).get("words", [])
    cands = sorted({w["word"].strip(".,!?").lower() for w in words if len(w["word"].strip(".,!?")) >= 5 and w["word"].strip(".,!?").isalpha()})
    rnd = random.Random(seed_of("captions"))  # nosec B311
    two = rnd.sample(cands, 2)
    return {two[0]: "RADIANT", two[1]: "GLOWING"}


def compare_states(before: dict, after: dict) -> dict:
    diff = []
    b = {s["name"]: s for s in before["sequences"]}
    for s in after["sequences"]:
        o = b.get(s["name"])
        if o is None:
            diff.append(f"{s['name']} missing before")
            continue
        for kind in ("video", "audio"):
            for x, y in zip(o[kind], s[kind], strict=False):
                kx = (x["name"], x["start"], x["end"], x["inPoint"], x["outPoint"], x["media"], x.get("level"), x.get("scale"))
                ky = (y["name"], y["start"], y["end"], y["inPoint"], y["outPoint"], y["media"], y.get("level"), y.get("scale"))
                if kx != ky:
                    diff.append(f"{s['name']} {kind}: {kx} -> {ky}")
            if len(o[kind]) != len(s[kind]):
                diff.append(f"{s['name']} {kind}: {len(o[kind])} clips -> {len(s[kind])}")
    return {"ok": not diff and len(before["sequences"]) == len(after["sequences"]), "diff": diff}


T0 = time.time()

if __name__ == "__main__":
    sys.exit(main())
