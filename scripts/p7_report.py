"""P7 gate report: reads <stage>/main/results.json and <stage>/p7/results.json (scripts/p7_gate.py run) and writes the
gate pack into <stage>/pack: README.md, summary.json, sheets per capability, the three Technique Reel sound cards as
A/B clips (main, then this branch), MANIFEST.tsv. Every number here is measured on the delivered files."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from luigi.edit import synth as S
from luigi.edit.caps import colour as C
from luigi.edit.caps import retime as R
from luigi.edit.caps import sound as SO
from luigi.edit.caps.matte import matte_metrics, picture_cuts, presence
from luigi.media import audio as A
from luigi.media import ffmpeg
from luigi.safety import media_arg

INTERNAL = {"tex_k_oil", "lv0_shoulder"}  # rights unconfirmed: internal gate only
CARDS = {"sound_asmr": ("30", "asmr_texture_sfx", "ASMR texture SFX at the peak"), "sound_ducking": ("31", "ducking", "Music ducking under speech"),
         "sound_layered": ("34", "layered_sound_mix", "Layered sound mix (room tone, foley, ducked bed)")}


def frame(path: Path, t: float, w: int = 360) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f.png"
        ffmpeg.frame_at(path, t, p, w)
        return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255


def jpg(rows, labels, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    return C.sheet(rows, labels, out)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- matte
def matte_rows(p7: dict, pack: Path) -> list[dict]:
    rows = []
    for k, r in p7.items():
        if r["cap"] != "matte":
            continue
        name = k.removeprefix("matte_")
        if r.get("error"):
            rows.append({"clip": name, "error": r["error"]})
            continue
        m = r["metrics"]
        # QC is a function of the mattes: both rules are re-applied to the saved mattes with this code
        mattes = sorted(Path(r["files"]["mattes"]).glob("*.png"))
        frames = sorted(Path(r["files"]["frames"]).glob("*.jpg")) or sorted(Path(r["files"]["frames"]).glob("*.png"))
        mm = matte_metrics(mattes)
        cuts = picture_cuts(frames) if len(frames) == len(mattes) else []
        pr = presence(mm["coverage"], mm["edges"], "may_leave", cuts=cuts)
        untracked = bool(m.get("untracked_frames"))
        main_ok = not mm["empty_frames"] and not mm["coverage_jumps"] and not untracked
        p7_ok = not pr["empty_frames"] and not pr["coverage_jumps"] and not untracked
        rows.append({"clip": name, "prompt": r["params"]["objects"][0]["prompt"], "frames": mm["frames"], "coverage_mean": mm["coverage_mean"],
                     "empty_all": len(mm["empty_frames"]), "jumps_all": len(mm["coverage_jumps"]), "absent_runs": pr["absent_runs"], "picture_cuts": cuts,
                     "empty_left": len(pr["empty_frames"]), "jumps_left": len(pr["coverage_jumps"]), "excused_jumps": pr["excused_jumps"],
                     "main_ok": main_ok, "p7_ok": p7_ok, "low_confidence": len(m.get("low_confidence_frames", [])), "chatter": m.get("chatter_mean")})
        for f in ("qc_sheet", "strip"):
            if f in r["files"]:
                shutil.copy(r["files"][f], pack / "01_matte" / f"{name}_{f}.jpg")
    return rows


# ---------------------------------------------------------------- colour
def colour_rows(main: dict, p7: dict, pack: Path) -> list[dict]:
    rows = []
    for k, r7 in p7.items():
        if r7["cap"] != "colour" or k.removesuffix("_protect") not in main:
            continue
        rm = main[k.removesuffix("_protect")]  # a P7-only variant is compared with main's plain job
        if r7.get("error") or rm.get("error"):
            rows.append({"job": k, "error": r7.get("error") or rm.get("error")})
            continue
        doc7 = json.loads(Path(r7["files"]["colour"]).read_text())
        times = doc7["sample_times"]
        src = Path(r7["inputs"]["src"])
        pick = times[:: max(1, len(times) // 4)][:4]
        before = [frame(src, t) for t in pick]
        aft_m = [frame(Path(rm["files"]["graded"]), t) for t in pick]
        aft_7 = [frame(Path(r7["files"]["graded"]), t) for t in pick]
        specs = [dict(sp, auto=False) for sp in C.auto_product_colours(before, [None] * len(before), k=3, min_share=0.02)]
        pm = C.product_report(before, aft_m, specs, 12.0, 5.0)
        pp = C.product_report(before, aft_7, specs, 12.0, 5.0)
        tm, t7 = rm["metrics"], r7["metrics"]
        docm = json.loads(Path(rm["files"]["colour"]).read_text())

        def gains(doc):
            t = doc["transfer"]
            t = t.get("neutral", t)
            return [round(g, 3) for g in t["gains"]] if "gains" in t else None
        rows.append({"job": k, "colours": [{"hex": a["hex"], "share": sp.get("share"), "main_shift": a.get("shift_de00"), "p7_shift": b.get("shift_de00"),
                                            "main_hue": a.get("hue_shift_deg"), "p7_hue": b.get("hue_shift_deg")} for sp, a, b in zip(specs, pm, pp, strict=True)],
                     "main_max": max((a.get("shift_de00") or 0 for a in pm), default=None), "p7_max": max((b.get("shift_de00") or 0 for b in pp), default=None),
                     "main_gains": gains(docm), "p7_gains": gains(doc7), "p7_wb": t7.get("wb_source"),
                     "main_skin_window": (docm["transfer"].get("skin") or {}).get("source") if isinstance(docm["transfer"].get("skin"), dict) else None,
                     "p7_skin_window": (doc7["transfer"].get("skin") or {}).get("source") if isinstance(doc7["transfer"].get("skin"), dict) else "none (no skin)",
                     "main_rotation": tm.get("skin_rotation"), "p7_rotation": t7.get("skin_rotation"), "p7_window_deg": t7.get("skin_window"),
                     "main_ok": rm["qc"]["ok"], "p7_ok": r7["qc"]["ok"], "p7_notes": r7["qc"]["notes"]})
        rows_im = [[b * 255, m * 255, q * 255] for b, m, q in zip(before[:2], aft_m[:2], aft_7[:2], strict=True)]
        jpg(rows_im, ["source", "main", "P7"], pack / "02_colour" / f"{k}.jpg")
    return rows


# ---------------------------------------------------------------- time
def time_rows(main: dict, p7: dict, pack: Path) -> list[dict]:
    rows = []
    for k, r7 in p7.items():
        if r7["cap"] != "time":
            continue
        rm = main.get(k)
        if r7.get("error"):
            rows.append({"job": k, "error": r7["error"]})
            continue
        m7 = r7["metrics"]
        row = {"job": k, "p7_ok": r7["qc"]["ok"], "p7_notes": r7["qc"]["notes"], "interest_kept": m7.get("interest_kept"), "interest_kept_min": m7.get("interest_kept_min"),
               "pane_cut": m7.get("pane_cut_share"), "panes": m7.get("panes"), "modes": m7.get("shot_modes"), "face_led": m7.get("face_led_share"),
               "target_kept": m7.get("target_kept"), "landings": m7.get("landings")}
        if rm and not rm.get("error"):
            mm = rm["metrics"]
            row.update(main_ok=rm["qc"]["ok"], main_interest_kept=mm.get("interest_kept"), main_interest_kept_min=mm.get("interest_kept_min"), main_modes=mm.get("shot_modes"))
            if m7.get("panes"):
                tm = json.loads(Path(rm["files"]["timemap"]).read_text())["frames"]
                fw, fh = m7["source_size"]
                cr = [tuple(f["crop"]) for f in tm]
                tot = 0.0
                for q in m7["panes"]:
                    tot += R.pane_cut_share(cr, q["x"], q["y"], fw, fh)
                row["main_pane_cut"] = round(tot / len(m7["panes"]), 3)
            shutil.copy(rm["files"]["reframe_sheet"], pack / "03_reframe" / f"{k}_main.jpg")
        shutil.copy(r7["files"]["reframe_sheet"], pack / "03_reframe" / f"{k}_P7.jpg")
        if k.startswith("target_") or k == "reframe_rosh_grid":
            shutil.copy(r7["files"]["video"], pack / "03_reframe" / f"{k}_P7.mp4")
        rows.append(row)
    return rows


# ---------------------------------------------------------------- sound
def regions_from(tr: str | None) -> list[list[float]]:
    if not tr:
        return []
    return SO.speech_from_words(json.loads(Path(tr).read_text()).get("words", []), 0.12, 0.15)


def product_regions(wav: str | None, speech: list[list[float]] | None = None) -> list[list[float]]:
    """Product sound events from the raw SFX stem; with `speech`, only those clear of speech (where a premixed
    dialogue stem holds the product alone)."""
    if not wav:
        return []
    x = S.decode(Path(wav))
    reg = [[max(0.0, a - 0.03), b + 0.08] for a, b in SO.vad(x, above=10.0, floor_db=-60.0, hang=0.12, min_len=0.02)]
    return [r for r in reg if not any(r[0] < b and r[1] > a for a, b in (speech or []))]


def loud(x: np.ndarray, regions: list[list[float]], work: Path) -> float | None:
    if not regions or len(x) == 0:
        return None
    m = SO.region_mask(len(x), regions)
    if m.sum() < int(0.45 * S.SR) or np.abs(x[m]).max() < 1e-6:
        return None
    v = SO.measure_arr(x[m], work)["I"]
    return None if v < -70 else round(v, 2)


def sound_rows(main: dict, p7: dict, sources: dict, pack: Path) -> list[dict]:
    rows = []
    work = Path(tempfile.mkdtemp())
    for k, r7 in p7.items():
        if r7["cap"] != "sound" or k not in main:
            continue
        rm = main[k]
        if r7.get("error") or rm.get("error"):
            rows.append({"job": k, "error": r7.get("error") or rm.get("error")})
            continue
        win = k.removeprefix("sound_")
        srcs = sources.get(win, {})
        speech = regions_from(r7["inputs"].get("transcript"))
        prod_all = product_regions(srcs.get("sfx")) if win in ("asmr", "layered") else []
        prod_clear = product_regions(srcs.get("sfx"), speech) if win in ("asmr", "layered") else []
        row = {"job": k, "product_events": len(prod_all), "product_events_clear_of_speech": len(prod_clear)}
        for tag, r in (("main", rm), ("p7", r7)):
            prod = prod_all if tag == "p7" else prod_clear  # main's product rides in the dialogue stem: measurable only clear of speech
            f = r["files"]
            mus = S.decode(Path(f["stem_music"]))
            dlg = S.decode(Path(f["stem_dialogue"]))
            if tag == "p7" and "stem_product" in f:
                pr = S.decode(Path(f["stem_product"]))
            elif tag == "p7":
                pr = S.decode(Path(f["stem_sfx"]))
            else:
                pr = dlg  # main: the product sound rides in the src, the dialogue stem
            sp_l, mu_s = loud(dlg, speech, work), loud(mus, speech, work)
            pr_l, mu_p = loud(pr, prod, work), loud(mus, prod, work)
            mx = A.measure(Path(f["mix"]))
            rep = json.loads(Path(f["report"]).read_text())
            row[tag] = {"ok": r["qc"]["ok"], "mix_lufs": mx["I"], "mix_tp": mx["TP"], "speech_lufs": sp_l, "music_under_speech_lufs": mu_s,
                        "music_below_speech_lu": None if sp_l is None or mu_s is None else round(sp_l - mu_s, 2),
                        "product_lufs": pr_l, "music_under_product_lufs": mu_p, "product_over_music_lu": None if pr_l is None or mu_p is None else round(pr_l - mu_p, 2),
                        "speech_regions": len(rep.get("speech", [])), "speech_source": rep.get("speech_source"), "role": (rep.get("roles") or {}).get("src", "dialogue (v1)"),
                        "notes": r["qc"]["notes"]}
            shutil.copy(f["plot"], pack / "04_sound" / f"{k}_{tag}_mix.png")
        rows.append(row)
    return rows


def label_png(text: str, w: int, h: int, out: Path) -> Path:
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = C.font(44)
    tw = d.textlength(text, font=f)
    d.rounded_rectangle((40, 150, 40 + tw + 48, 150 + 76), radius=18, fill=(0, 0, 0, 170))
    d.text((64, 162), text, font=f, fill=(255, 255, 255, 255))
    im.save(out)
    return out


def reel_cards(main: dict, p7: dict, sources: dict, pack: Path) -> list[dict]:
    out = []
    cdir = pack / "05_reel_cards"
    cdir.mkdir(parents=True, exist_ok=True)
    for k, (n, slug, title) in CARDS.items():
        if k not in p7 or k not in main or p7[k].get("error") or main[k].get("error"):
            continue
        pic = Path(sources[k.removeprefix("sound_")]["picture"])
        parts = []
        with tempfile.TemporaryDirectory() as td:
            for tag, r, lab in (("main", main[k], "A  main today (sound 1)"), ("p7", p7[k], "B  P7 (sound 1.2, after review)")):
                lp = label_png(lab, 1080, 1920, Path(td) / f"{tag}.png")
                o = Path(td) / f"{tag}.mp4"
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(pic), "-i", media_arg(lp), "-i", media_arg(Path(r["files"]["mix"])),
                            "-filter_complex", "[0:v]scale=1080:1920,setsar=1[b];[b][1:v]overlay=0:0,format=yuv420p[v]", "-map", "[v]", "-map", "2:a",
                            "-c:v", "libx264", "-crf", "19", "-r", "30", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-shortest", media_arg(o)])
                parts.append(o)
                if tag == "p7":
                    shutil.copy(o, cdir / f"{n}_{slug}_P7.mp4")
            lst = Path(td) / "list.txt"
            lst.write_text("".join(f"file '{p}'\n" for p in parts))
            ab = cdir / f"{n}_{slug}_A_main_B_P7.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", media_arg(lst), "-c", "copy", "-movflags", "+faststart", media_arg(ab)])
        out.append({"card": n, "slug": slug, "title": title, "ab": ab.name, "p7": f"{n}_{slug}_P7.mp4"})
    return out


# ---------------------------------------------------------------- deliver
def deliver_rows(main: dict, p7: dict, pack: Path) -> list[dict]:
    rows = []
    for code, res in (("main", main), ("p7", p7)):
        for k, r in res.items():
            if r["cap"] != "deliver" or not k.startswith("deliver_still"):
                continue
            if r.get("error"):
                rows.append({"code": code, "job": k, "error": r["error"]})
                continue
            ver = json.loads(Path(r["files"]["verification"]).read_text())
            fz = [c for c in ver.get("checks", []) if c["check"].startswith("frozen")]
            rows.append({"code": code, "job": k, "ok": r["qc"]["ok"], "freeze_check": fz[0] if fz else None,
                         "failed": [c["check"] for c in ver.get("checks", []) if not c["ok"]]})
            for f in (f for f in r["files"] if f.startswith("strip_")):
                shutil.copy(r["files"][f], pack / "06_deliver" / f"{code}_{k}_{f}.jpg")
    return rows


def report(stage: Path) -> None:
    main = json.loads((stage / "main" / "results.json").read_text())
    p7 = json.loads((stage / "p7" / "results.json").read_text())
    sources = json.loads((stage / "sources" / "sources.json").read_text())
    pack = stage / "pack"
    if pack.exists():
        shutil.rmtree(pack)
    for d in ("01_matte", "02_colour", "03_reframe", "04_sound", "05_reel_cards", "06_deliver"):
        (pack / d).mkdir(parents=True)
    summary = {"matte": matte_rows(p7, pack), "colour": colour_rows(main, p7, pack), "time": time_rows(main, p7, pack),
               "sound": sound_rows(main, p7, sources, pack), "deliver": deliver_rows(main, p7, pack)}
    summary["cards"] = reel_cards(main, p7, sources, pack)
    (pack / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in summary.items()}))


def manifest(pack: Path) -> Path:
    lines = ["path\tsize\tsha256"]
    for p in sorted(pack.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.tsv":
            lines.append(f"{p.relative_to(pack).as_posix()}\t{p.stat().st_size}\t{sha(p)}")
    out = pack / "MANIFEST.tsv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    st = Path(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "manifest":
        print(manifest(st))
    else:
        report(st)
