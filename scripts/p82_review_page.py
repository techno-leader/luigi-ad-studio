"""P8.2 gate review page: one card per gate item with its A / B / C videos and contact sheet, Pick A / B / C and a
comment, saved in the artifact's db collection `review` as {pick, comment, by, updatedAt} (the P9 review pattern).

    PYTHONPATH=. .venv/bin/python scripts/p82_review_page.py     # writes <stage>/review/index.html and review/m/*

The page shows web copies (720 px wide, H.264 crf 23); the 1440 px renders are in the OneDrive gate pack.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from luigi.media import ffmpeg
from luigi.safety import media_arg

STAGE = Path(os.environ.get("LUIGI_P82_STAGE") or Path.home() / "Claude code/luigi_p82_gate")
OUT = STAGE / "review"
M = OUT / "m"
ROUND = int(os.environ.get("LUIGI_P82_ROUND") or 2)
PACK = f"OneDrive Luigi_Editing_Engine_P8_25Nov26/p8_2_round{ROUND}"
INTRO = {1: ("The transition set on our own Solaaya shoot: the foreground wipe (found on a real subject's matte, and added cut-outs), mask and shape "
             "wipes, match cuts, whip and zoom-through, smear, flash and light leak, the new glitch, ink and streak ports, speed-ramped cuts and split "
             "screens. Every item has three variants; pick the one to keep as the default and say what to change."),
         2: ("Only the items sent back in round 1. The found wipe is now a trail: the next shot opens where the subject has been and behind it, then "
             "spreads out from that path on a soft edge, with no straight line and no forced finishing layer (hands with subject over, and the woman's "
             "walk). The sunflower flies slower. The speed ramps sit on clips with real motion. Mask wipe B is shown without its border as the new "
             "default. Defaults already set from your round 1 picks: shape wipe B, warm light leak, InkBleed; whip A and zoom B approved; match and "
             "split keep every style."),
         3: ("P8.2 is merged. Your one round 2 note: the sunflower would read better turning as it flies. Here is your pick (A, 0.9 s) with a "
             "steady roll at three rates, in both aspects. Pick one; it becomes the gate's sunflower setting.")}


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
    for it in items:
        media = []
        for k, v in it["variants"].items():
            media.append({"v": web(STAGE / v["file"], f"{it['id']}_{k}.mp4"), "c": f"{k}: {v['label']}"})
        imgs = [{"i": still(STAGE / it["sheet"], f"{it['id']}_sheet.jpg"), "c": "contact sheet: rows A, B, C at the same moments"}]
        for extra in it.get("extra_files", []):
            imgs.append({"i": still(STAGE / extra, Path(extra).stem + ".jpg"), "c": "the match finder's candidates: a's last frame, b's first, subjects ringed"})
        picks = sorted(it["variants"])
        if picks == ["B"]:
            picks = ["Confirm B", "Change it"]
        cards.append({"id": it["id"], "picks": picks, "title": it["title"], "aspect": it["aspect"], "size": it["size"], "ask": it["what"], "media": media, "imgs": imgs,
                      "labels": {k: v["label"] for k, v in it["variants"].items()}})
    cards.append({"id": "p82_decision", "title": f"Round {ROUND} decision", "final": True, "ask": ("Merge the sunflower spin into main, or another round?" if ROUND >= 3 else "Merge P8.2 into main now, or another round?"),
                  "picks": ["Merge the spin" if ROUND >= 3 else "Merge P8.2", "Rework"], "media": [], "imgs": []})
    tpl = (Path(__file__).with_name("p82_review_page.html")).read_text(encoding="utf-8")
    html = tpl.replace("__CARDS__", json.dumps(cards).replace("<", "\\u003c")).replace("__PACK__", PACK).replace("__ROUND__", str(ROUND))
    html = html.replace("__INTRO__", INTRO[ROUND]).replace("__TITLE__", f"R{ROUND}")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(OUT / "index.html", len(cards), "cards", sum(f.stat().st_size for f in M.iterdir()) // 1_000_000, "MB of media")


if __name__ == "__main__":
    main()
