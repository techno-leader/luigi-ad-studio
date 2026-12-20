"""P8.3 gate review page: one card per gate item with its A / B / C videos and contact sheet, Pick A / B / C and a
comment, saved in the artifact's db collection `review` as {pick, comment, by, updatedAt} (the P9 review pattern).

    PYTHONPATH=. .venv/bin/python scripts/p8_3_review_page.py     # writes <stage>/review/index.html and review/m/*

The page shows web copies (720 px wide, H.264 crf 23); the 1440 px renders are in the OneDrive gate pack.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from luigi.media import ffmpeg
from luigi.safety import media_arg

ROUND_ENV = int(os.environ.get("LUIGI_P83_ROUND") or 1)
STAGE = Path(os.environ.get("LUIGI_P83_STAGE") or Path.home() / ("Claude code/luigi_p83_gate" + ("" if ROUND_ENV == 1 else f"_r{ROUND_ENV}")))
OUT = STAGE / "review"
M = OUT / "m"
ROUND = ROUND_ENV
INTRO = {1: ("Every type pick from the motion board on our own footage: premium entrances, the per-letter system in four languages, text on "
             "paths for offer and gift ads, type as image, variable fonts, callouts, hand-drawn annotation, data motion for claims and UI "
             "mockups. Every item has three variants; pick the one to keep as the default and say what to change."),
         2: ("Only the items you sent back in round 1, rebuilt to your picks and comments. The jitter is found and fixed (the round 1 pack shot "
             "moved only every other frame, so smooth type slid over a stuttering picture; renders now follow the footage's own cadence). The "
             "premium serif is Newsreader, the OFL stand-in for Larken; Larken itself appears only as R&D options while its licence update is "
             "pending. Per-letter and variable font were kept as they are. Every item now uses different footage, picked at random (seeded) from "
             "the wider NOVA library and suited to the effect; no clip twice and none of round 1's. Pick a default where there are options, or "
             "approve the single ones."),
         3: ("Only the items you sent back in round 2, rebuilt from references. The gift ring is now a rotating text badge (the sticker seals "
             "of ecommerce and motion templates), in English and Hebrew; the Hebrew arc is an arched ribbon banner with the offer line in a "
             "pill; callouts are product feature cards (target point, leader, solid card, one per moment) on a still product shot; the lock "
             "screen follows Apple's HIG with message and mail notifications on a wallpaper of its own; the Czech bars show less. Everything "
             "else from round 2 stands as you approved it (premium and type-as-image picks C: Larken, R&D until its licence is confirmed)."),
         4: ("Only the items you sent back in round 3. The badges are rebuilt from the offer ads in the strip below (our BFCM swipe file and our "
             "own Black Friday work), not from templates: the words are set at the text rules' ribbon size and the badge is sized to them, every "
             "word reads upright (Hebrew right to left on both arcs), a die-cut edge and a soft shadow sit it on the picture, it pops, settles and "
             "then turns slowly, and the engine keeps it off the face and the product on every frame. All new footage. The lock screen has a happy "
             "photo with the clock behind her, or a gradient in the manner of the phone's own. White cards are now the callout default and the "
             "Czech bars are approved. Main is merged: every type-motion text follows your text rules.")}
PACK = f"OneDrive Luigi_Editing_Engine_P8_25Nov26/p8_3_round{ROUND}"


def web(src: Path, name: str) -> str:
    dst = M / name
    if not dst.is_file():
        args = ["-y", "-loglevel", "error", "-i", media_arg(src), "-vf", "scale=720:-2:flags=lanczos", "-c:v", "libx264", "-crf", "23",
                "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        args += ["-c:a", "aac", "-b:a", "128k"] if ffmpeg.probe(src).get("has_audio") else ["-an"]
        ffmpeg.run(args + [media_arg(dst)])
    return name


def still(src: Path, name: str) -> str:
    from PIL import Image

    dst = M / name
    im = Image.open(src).convert("RGB")
    if im.width > 1600:
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    im.save(dst, quality=84)
    return name


def main() -> None:
    M.mkdir(parents=True, exist_ok=True)
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    cards = []
    refs = STAGE / "references"
    if refs.is_dir():
        notes = {ln.split(":", 1)[0][2:]: ln.split(":", 1)[1].strip() for ln in (STAGE / "REFERENCES.md").read_text(encoding="utf-8").splitlines()
                 if ln.startswith("- ")}
        imgs = [{"i": still(f, f"ref_{f.name}"), "c": notes.get(f.name, f.stem)} for f in sorted(refs.glob("*.jpg"))]
        cards.append({"id": f"p83r{ROUND}_references", "refs": True, "title": "References this round was built from",
                      "ask": "Offer and gift badges in real ads: a solid disc or scalloped sticker, one big offer in the centre, small upper-case words "
                             "round it at most, a slight tilt, beside the product or on its corner, never over its label or a face.",
                      "media": [], "imgs": imgs})
    for it in items:
        media = []
        for k, v in it["variants"].items():
            media.append({"v": web(STAGE / v["file"], f"{it['id']}_{k}.mp4"), "c": f"{k}: {v['label']}"})
        imgs = [{"i": still(STAGE / it["sheet"], f"{it['id']}_sheet.jpg"), "c": "contact sheet: rows A, B, C at the same moments"}]
        picks = sorted(it["variants"])
        if len(picks) == 1:
            picks = ["Approve", "Change it"]
        cards.append({"id": it["id"], "picks": picks, "title": it["title"], "aspect": it["aspect"], "size": it["size"], "ask": it["what"], "media": media, "imgs": imgs,
                      "labels": {k: v["label"] for k, v in it["variants"].items()}})
    cards.append({"id": "p83_decision" if ROUND == 1 else f"p83_decision_r{ROUND}", "title": f"Round {ROUND} decision", "final": True,
                  "ask": "Merge P8.3 into main now, or another round?",
                  "picks": ["Merge P8.3", "Rework"], "media": [], "imgs": []})
    tpl = (Path(__file__).with_name("p8_3_review_page.html")).read_text(encoding="utf-8")
    html = tpl.replace("__CARDS__", json.dumps(cards).replace("<", "\\u003c")).replace("__PACK__", PACK).replace("__ROUND__", str(ROUND))
    dec = "p83_decision" if ROUND == 1 else f"p83_decision_r{ROUND}"
    html = html.replace("__TITLE__", f"R{ROUND}").replace("__INTRO__", INTRO[ROUND]).replace("__DECISION__", json.dumps(dec))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(OUT / "index.html", len(cards), "cards", sum(f.stat().st_size for f in M.iterdir()) // 1_000_000, "MB of media")


if __name__ == "__main__":
    main()
