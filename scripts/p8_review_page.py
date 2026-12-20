"""P8.1 gate review page: one card per gate item with its A / B / C videos and contact sheet, Pick A / B / C and a
comment, saved in the artifact's db collection `review` as {pick, comment, by, updatedAt} (the P9 review pattern).

    PYTHONPATH=. .venv/bin/python scripts/p8_review_page.py     # writes <stage>/review/index.html and review/m/*

The page shows web copies (720 px wide, H.264 crf 23); the 1440 px renders are in the OneDrive gate pack.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from luigi.media import ffmpeg
from luigi.safety import media_arg

STAGE = Path(os.environ.get("LUIGI_P8_STAGE") or Path.home() / "Claude code/luigi_p8_gate")
OUT = STAGE / "review"
M = OUT / "m"
PACK = "OneDrive Luigi_Editing_Engine_P8_25Nov26/round1"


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
        for k, v in it["variants"].items():
            if v.get("timeline"):
                imgs.append({"i": still(STAGE / v["timeline"], f"{it['id']}_{k}_timeline.jpg"), "c": f"{k}: beats, holds, cuts before (grey) and after (orange)"})
        cards.append({"id": it["id"], "title": it["title"], "aspect": it["aspect"], "size": it["size"], "ask": it["what"], "media": media, "imgs": imgs,
                      "labels": {k: v["label"] for k, v in it["variants"].items()}})
    cards.append({"id": "p8_decision", "title": "Round 1 decision", "final": True, "ask": "Merge P8.1 into main now, or another round?",
                  "picks": ["Merge P8.1", "Rework"], "media": [], "imgs": []})
    tpl = (Path(__file__).with_name("p8_review_page.html")).read_text(encoding="utf-8")
    html = tpl.replace("__CARDS__", json.dumps(cards).replace("<", "\\u003c")).replace("__PACK__", PACK)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(OUT / "index.html", len(cards), "cards", sum(f.stat().st_size for f in M.iterdir()) // 1_000_000, "MB of media")


if __name__ == "__main__":
    main()
