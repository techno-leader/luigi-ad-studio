"""P8.4 gate review page: one card per gate item with its A / B / C videos and contact sheet, Pick A / B / C and a
comment, saved in the artifact's db collection `review` as {pick, comment, by, updatedAt} (the P9 review pattern).

    PYTHONPATH=. .venv/bin/python scripts/p84_review_page.py     # writes <stage>/review/index.html and review/m/*

The page shows web copies (720 px wide, H.264 crf 23); the 1440 px renders are in the OneDrive gate pack.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from luigi.media import ffmpeg
from luigi.safety import media_arg

ROUND = int(os.environ.get("LUIGI_P84_ROUND") or 1)
STAGE = Path(os.environ.get("LUIGI_P84_STAGE") or Path.home() / ("Claude code/luigi_p84_gate" + ("" if ROUND == 1 else f"_r{ROUND}")))
OUT = STAGE / "review"
M = OUT / "m"
PACK = f"OneDrive Luigi_Editing_Engine_P8_25Nov26/p8_4_round{ROUND}"
INTRO = {1: ("Product and camera. Footage is new in every item: picked at random (seeded, listed under each item's sources) from the footage "
             "registry, NOVA's stills and stock textures, across brands and SKUs. The virtual camera on stills and creator footage, depth "
             "layering from local mattes (type set behind the product), Solaaya and Mirasadi as real 3D models (GLB, registry checked) spinning, "
             "rising and settling and revealed, black lentil seeds as a 3D ingredient orbiting, falling and settling, texture macros, the light sweep, "
             "the before and after slider (it sets the claim_review flag), packshot endcards and Vyora logo stings. Main is merged in, so every "
             "word (endcard, tagline, before and after labels, the headline behind the product) is set under its text role. Pick the variant to keep as the default and say what to change. The last card before the decision is the model "
             "registry: say whether the products look right."),
         2: ("Round 2, after your round 1 review. Only the reworked items are here; the camera (A by default), rise and settle, texture "
             "macro and the before and after slider are done, and the product spin's realism waits on the renderer choice. New this "
             "round: the Vyora logo follows a brand rule (top centre or top right inside the safe zone, nothing else allowed); the "
             "background softens by depth (sharp where the product stands, softer with distance, much lighter on footage); black lentil at "
             "true scale, and C is a rigid-body pour (real gravity, bounce, roll, rest); the reveal plays in a lit set built from a real "
             "tiled wall; the sweep without the round highlight; the sting without A; and the registry is now a picture of every product "
             "with its checks drawn on. New footage was picked at random where an item needed it, with no repeats."),
         3: ("Round 3, after your round 2 review. Four items to check: the Vyora logo now sits at the top of the screen itself (72 px in "
             "from the top and side edges, not inside the platform safe area) on every packshot and on the logo sting, top centre or top "
             "right; and depth on footage has a new clip where every product rests on its surface (the bottle in its base cup and the "
             "tube on a bath edge), with the depth-graded softening you approved. Depth on a still, the 4:5 packshot look, the sting, the "
             "sweep and ingredients are done (more black lentil by default from now on); reveal keeps B and C. 3D is now Blender's: the "
             "spin (A, B, C) and the model registry are queued as Blender jobs on the laptop, and will be added here when they render."),
         4: ("The product spin rendered in Blender on the laptop (Cycles: real amber glass with oil inside, a clear overcap, the label "
             "as printed paper with its gold foil, motion blur, the contact shadow in the render), composited by Luigi with the motion "
             "the jobs carried, frame for frame. A sits over cream like the three.js spin you saw in round 1, so the two compare "
             "directly; B and C sit over calm footage picked at random and softened. Pick the spins to keep and say what to change. "
             "The last card is the model registry rendered in Blender: __REGISTRY_FAILS__")}


def registry_fails(items: list[dict]) -> str:
    """The intro's line on the Blender registry, counted from the card's verdicts (no number written in by hand)."""
    reg = next((it for it in items if it["id"] == "p84_blender_registry"), None)
    verdicts = ((reg or {}).get("metrics") or {}).get("verdicts") or []
    if not verdicts:
        return "its checks are on the card."
    bad = [v["sku"] for v in verdicts if v.get("verdict") != "PASS"]
    if not bad:
        return f"all {len(verdicts)} models pass their checks."
    return (f"{len(verdicts) - len(bad)} of {len(verdicts)} models pass; {len(bad)} fail ({', '.join(bad)}), "
            "each failed check named on the card.")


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
        if it.get("info"):
            picks = ["Looks right", "Something is wrong"]
            imgs[0]["c"] = "front, three-quarter and side of every registered model, with its check"
        cards.append({"id": it["id"] if ROUND == 1 else f"{it['id']}_r{ROUND}", "picks": picks, "title": it["title"], "aspect": it["aspect"], "size": it["size"], "ask": it["what"], "media": media, "imgs": imgs,
                      "labels": {k: v["label"] for k, v in it["variants"].items()}})
    dec = "p84_decision" if ROUND == 1 else f"p84_decision_r{ROUND}"
    cards.append({"id": dec, "title": f"Round {ROUND} decision", "final": True, "ask": "Merge P8.4 into main now, or another round?",
                  "picks": ["Merge P8.4", "Rework"], "media": [], "imgs": []})
    tpl = (Path(__file__).with_name("p84_review_page.html")).read_text(encoding="utf-8")
    html = tpl.replace("__CARDS__", json.dumps(cards).replace("<", "\\u003c")).replace("__PACK__", PACK).replace("__ROUND__", str(ROUND))
    html = html.replace("__INTRO__", INTRO[ROUND].replace("__REGISTRY_FAILS__", registry_fails(items))).replace("__TITLE__", f"R{ROUND}").replace("__DECISION__", json.dumps(dec))
    # a complete document (the publisher no longer adds the skeleton): doctype, charset, viewport, the search line
    search = ('<meta name="claude:search" content="A gate review page for a video engine: each card plays three short ad '
              'renders side by side with a contact sheet, a pick per item, a comment box with dictation and an overall decision.">')
    html = html.replace("</title>", "</title>\n" + search, 1)
    head, sep, body = html.partition("</style>\n")  # the template's head ends with its style block
    if not sep:
        raise SystemExit("the page template lost its </style>")
    html = ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n' + head + sep + "</head>\n<body>\n" + body
            + "\n</body>\n</html>\n")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(OUT / "index.html", len(cards), "cards", sum(f.stat().st_size for f in M.iterdir()) // 1_000_000, "MB of media")


if __name__ == "__main__":
    main()
