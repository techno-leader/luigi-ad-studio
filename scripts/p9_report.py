"""P9 gate report: reads <stage>/main/results.json and <stage>/p9/results.json (scripts/p9_gate.py run) and writes the
gate pack into <stage>/pack: masters (1440 wide), review clips (A main / B P9 side by side where main can render the
same thing), frame sheets, caption preset tiles and the picker catalogue, glyph checks, lints, summary.json, README.md
and MANIFEST.tsv. Every number is read from the results or measured on the delivered files."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from luigi.edit.caps import typeset as T
from luigi.edit.text import captions as TC
from luigi.edit.text.fonts import Library
from luigi.edit.text.runs import Typesetter
from luigi.media import ffmpeg
from luigi.media.typekit import builtin_dir
from luigi.safety import media_arg

INTERNAL = {"amber_unboxing"}
CARD_TIMES = {"captions": (1.2, 4.0, 7.5, 11.0), "handoff": (0.6, 1.8, 3.4, 5.5, 9.0), "offer": (1.0, 3.8, 5.0, 7.0, 9.5), "rating": (0.4, 1.5, 3.5, 5.5, 7.5),
              "imagery": (4.6, 5.6, 7.0, 8.4, 10.0), "bright": (1.0, 4.0, 6.0, 9.0),
              "premium": (0.25, 0.6, 1.9, 3.2, 4.2), "marks": (0.3, 0.9, 1.6, 3.2, 3.8, 4.5), "wellness": (0.4, 1.2, 4.3, 6.4, 8.5),
              "hebrew": (0.15, 0.4, 1.5, 3.0, 4.2), "cee": (0.5, 1.8, 3.0, 4.2), "lints": (2.0,)}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frame(v: Path, t: float, w: int = 360) -> Image.Image:
    dur = float(ffmpeg.probe(v).get("duration") or 0.0)
    if dur:
        t = min(t, dur - 0.08)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f.png"
        ffmpeg.frame_at(v, t, p, w)
        return Image.open(p).convert("RGB")


def label_font(px: int = 16):
    return ImageFont.truetype(str(builtin_dir() / "Inter[opsz,wght].ttf"), px)


def sheet(rows: list[tuple[str, Path]], times, out: Path, w: int = 300) -> Path:
    """Rows of (label, video) x times, labelled."""
    tiles = [[frame(v, t, w) for t in times] for _, v in rows]
    h = tiles[0][0].height
    lw = 150
    im = Image.new("RGB", (lw + len(times) * (w + 4), len(rows) * (h + 4) + 24), (18, 18, 18))
    d = ImageDraw.Draw(im)
    f = label_font(15)
    for j, t in enumerate(times):
        d.text((lw + j * (w + 4) + 4, 4), f"{t:.1f} s", fill=(200, 200, 200), font=f)
    for i, ((lab, _), row) in enumerate(zip(rows, tiles, strict=True)):
        y = 24 + i * (h + 4)
        for line_i, part in enumerate(lab.split("\n")):
            d.text((6, y + 6 + 18 * line_i), part, fill=(235, 235, 235), font=f)
        for j, tl in enumerate(row):
            im.paste(tl, (lw + j * (w + 4), y))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=86)
    return out


def review_clip(out: Path, b: Path, a: Path | None = None, w: int = 540) -> Path:
    """B alone, or A | B side by side (each w wide), H.264 small enough for the review page, B's audio."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if a is None:
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(b), "-vf", f"scale={w}:-2:flags=lanczos", "-c:v", "libx264", "-crf", "24", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", media_arg(out)])
    else:
        fc = (f"[0:v]scale={w}:{w * 16 // 9}:flags=lanczos,setsar=1,drawtext=text='A main':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.5[a];"
              f"[1:v]scale={w}:{w * 16 // 9}:flags=lanczos,setsar=1,drawtext=text='B P9':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.5[b];[a][b]hstack=inputs=2[v]")
        try:
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(a), "-i", media_arg(b), "-filter_complex", fc, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
                        "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", media_arg(out)])
        except Exception:  # noqa: BLE001  ffmpeg built without drawtext: no labels
            fc = f"[0:v]scale={w}:{w * 16 // 9}:flags=lanczos,setsar=1[a];[1:v]scale={w}:{w * 16 // 9}:flags=lanczos,setsar=1[b];[a][b]hstack=inputs=2[v]"
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(a), "-i", media_arg(b), "-filter_complex", fc, "-map", "[v]", "-map", "1:a?", "-c:v", "libx264",
                        "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", media_arg(out)])
    return out


def preset_tiles(stage: Path, out: Path) -> Path:
    """The picker's tiles: every caption preset drawn on the same frame of the Mirasadi talking head, its name and fit."""
    src = json.loads((stage / "sources" / "sources.json").read_text())["tess_mirasadi"]["path"]
    base = frame(Path(src), 2.4, 1080).convert("RGBA")
    W, H = base.size
    rect = T.scaled_rect("all_916", W, H)
    lib = Library()
    tiles = []
    words = [{"text": "it's", "start": 0.0, "end": 0.3}, {"text": "powered", "start": 0.3, "end": 0.7, "emph": True}, {"text": "by", "start": 0.7, "end": 0.8},
             {"text": "saffron", "start": 0.8, "end": 1.4, "emph": True}]
    for pid, pr in TC.PRESETS.items():
        cp = TC.preset(pid)
        mw = int(cp["max_words"])
        ws = words[:max(1, min(mw, 4))]
        pg = {"words": ws, "start": 0.0, "end": 2.0, "lines": None}
        ts = Typesetter(lib, W / 1080)
        el = TC.page_element(pg, cp, ts, rect, W / 1080, "Newsreader", TC.roles()["voice"], H)
        im = base.copy()
        el.draw(im, 0.75 if cp["mode"] != "none" else 1.9)
        tile = im.convert("RGB").resize((270, 480))
        d = ImageDraw.Draw(tile)
        d.rectangle((0, 400, 270, 480), fill=(12, 12, 12))
        f = label_font(13)
        d.text((8, 406), pid, fill=(255, 255, 255), font=f)
        d.text((8, 424), pr["family"], fill=(170, 200, 190), font=f)
        fit = " ".join(f"{k.split('_')[0][:4]}:{v[0].upper()}" for k, v in pr["fit"].items())
        d.text((8, 442), fit, fill=(200, 200, 200), font=f)
        tiles.append(tile)
    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    sheet_im = Image.new("RGB", (cols * 274, rows * 484), (18, 18, 18))
    for i, tl in enumerate(tiles):
        sheet_im.paste(tl, ((i % cols) * 274, (i // cols) * 484))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet_im.save(out, quality=88)
    return out


TITLES = {
    "captions": ("01_captions", "Caption styles on a premium skincare talking head (Mirasadi)"),
    "handoff": ("02_handoff", "Caption or not: a designed title carries the words, captions hand off"),
    "offer": ("03_offer", "Offer-led BFCM: Hormozi classic captions, loud offer, struck anchor price"),
    "rating": ("04_rating", "Rating block: quote leads, stars at cap height, count at 65%"),
    "premium": ("05_premium", "Premium b-roll: sans + serif-italic payoff, premium entrance, claim tiers, highlight"),
    "marks": ("06_marks", "Weight morph on a fixed word, strike and replace"),
    "wellness": ("07_wellness_INTERNAL", "Wellness (internal test): callout, 28-day calendar, claim"),
    "hebrew": ("08_hebrew", "Hebrew: right to left in Assistant"),
    "cee": ("09_cee", "Czech and Polish: EU mid offer, locale price, diacritics"),
    "lints": ("10_lints", "Lints on a deliberately faulty layout"),
    "imagery": ("14_imagery", "Word-matched imagery (minimal proof): saffron and rose plates behind her, Glow behind her"),
    "bright": ("15_bright_wall", "Dim-to-white captions on a bright wall, with the measured shade"),
}


def report(stage: Path) -> None:
    from p9_gate import glyph_checks  # scripts/

    main = json.loads((stage / "main" / "results.json").read_text()) if (stage / "main" / "results.json").is_file() else {}
    p9 = json.loads((stage / "p9" / "results.json").read_text())
    srcs = json.loads((stage / "sources" / "sources.json").read_text())
    pack = stage / "pack"
    shutil.rmtree(pack, ignore_errors=True)
    pack.mkdir(parents=True)
    review = stage / "review_media"
    shutil.rmtree(review, ignore_errors=True)
    review.mkdir()
    summary: dict = {"jobs": {}, "cards": {}}
    for name, r in p9.items():
        card = r["card"]
        folder, title = TITLES[card]
        d = pack / folder
        d.mkdir(exist_ok=True)
        if r.get("error"):
            summary["jobs"][name] = {"error": r["error"]}
            continue
        burned = Path(r["files"]["burned"])
        shutil.copy(burned, d / f"{name}_P9_1440x2560.mp4")
        cj = json.loads(Path(r["files"]["captions"]).read_text())
        (d / f"{name}_captions.json").write_text(json.dumps(cj, indent=1, ensure_ascii=False), encoding="utf-8")
        shutil.copy(r["files"]["srt"], d / f"{name}.srt")
        m = main.get(name)
        a = Path(m["files"]["burned"]) if m and not m.get("error") else None
        if a is not None:
            shutil.copy(a, d / f"{name}_main_1080x1920.mp4")
        times = CARD_TIMES[card]
        rows = ([("main", a)] if a is not None else []) + [("P9", burned)]
        sheet(rows, times, d / f"{name}_sheet.jpg")
        shutil.copy(d / f"{name}_sheet.jpg", review / f"{name}_sheet.jpg")
        review_clip(review / f"{name}{'_A_main_B_P9' if a is not None else '_P9'}.mp4", burned, a)
        summary["jobs"][name] = {"card": card, "clip": r["clip"], "rights": srcs[r["clip"]]["rights"], "qc": r["qc"], "seconds": r["seconds"],
                                 "metrics": {k: r["metrics"].get(k) for k in ("pages", "elements", "suppressed_pages", "lints", "safe_ok", "safe_on", "fonts", "size", "max_cps", "shaded", "placed_moves", "face_rule")},
                                 "suppressed": cj.get("suppressed"), "elements": cj.get("elements"), "lints": cj.get("lints"), "models": r["models"],
                                 "placement": cj.get("placement_notes"), "shades": cj.get("shades"), "caption_notes": cj.get("caption_notes"),
                                 "main": ({"qc": m["qc"], "seconds": m["seconds"]} if m and not m.get("error") else None)}
    # caption presets side by side at the same moments
    caps = [(n.removeprefix("cap_tess_").replace("_", ".", 1) if n != "cap_tess_karaoke" else "karaoke.colour_swap", Path(r["files"]["burned"]))
            for n, r in p9.items() if r["card"] == "captions" and not r.get("error")]
    mk = main.get("cap_tess_karaoke")
    if mk and not mk.get("error"):
        caps.insert(0, ("main karaoke\n(type 1.1)", Path(mk["files"]["burned"])))
    sheet(caps, (1.2, 4.0, 7.5, 11.0), pack / "01_captions" / "presets_compared.jpg", w=240)
    shutil.copy(pack / "01_captions" / "presets_compared.jpg", review / "presets_compared.jpg")
    # the picker catalogue and its tiles
    cat = pack / "11_catalogue"
    cat.mkdir()
    (cat / "catalogue.json").write_text(json.dumps(TC.catalogue(), indent=1), encoding="utf-8")
    preset_tiles(stage, cat / "caption_tiles.jpg")
    shutil.copy(cat / "caption_tiles.jpg", review / "caption_tiles.jpg")
    # glyph checks
    g = glyph_checks()
    (pack / "12_glyph_checks.json").write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")
    summary["glyph_checks"] = g
    (pack / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: (v.get("qc") if isinstance(v, dict) else v) for k, v in summary["jobs"].items()}, indent=1, default=str))


def manifest(folder: Path) -> Path:
    rows = ["path\tbytes\tsha256"]
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.tsv" and not p.name.startswith("."):
            rows.append(f"{p.relative_to(folder)}\t{p.stat().st_size}\t{sha(p)}")
    out = folder / "MANIFEST.tsv"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out
