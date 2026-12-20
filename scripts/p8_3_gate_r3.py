"""P8.3 gate round 3 (type motion): only the items Ravindra sent back in round 2 (review page p83r2_*, 26 Nov 2026),
rebuilt from references. Everything else in round 2 was approved or kept as it is.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p83_cache .venv/bin/python scripts/p8_3_gate_r3.py run [item ...]
    PYTHONPATH=. .venv/bin/python scripts/p8_3_gate_r3.py report

What changed, by his round 2 comments:
- Gift ring (path offer B; Hebrew B): "still feels weird, get an actual reference". It is now the rotating text badge
  of ecommerce stickers and motion templates (Framer "Rotating Text Badge", Envato offer seals): a solid disc with the
  text all the way round, no seam, a gift icon or a word in the centre, a pop entrance and a constant turn.
- Hebrew C (arc): an arched ribbon banner with folded tails, drawing on from its right end, and the offer line in a
  backing pill (readable over the busy film).
- Callouts: "research better reference and rework". The product feature callout of callout packs and explainer
  guides (Filmora, Envato, Dreamina): a target point with a ripple, a leader and a solid text card, one label per
  moment, larger type; on a still product moment (Solaaya and its tube on a yoga mat), never on moving footage.
- UI C: messages and mail notifications instead of store notifications, an iOS lock screen after Apple's HIG
  (Dynamic Island, date and clock, platters in the lower half, flashlight and camera), on a wallpaper of its own.
- Data CS/PL C: "too much info": two bars instead of three.
Footage: the round 2 picks for the items that keep their plates (seeds in picks.json); the callout plate is a freeze of
Sue Lee's product shot (registry cff39ac0..., 20.5 s), chosen by eye as the one still product moment in the library.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

STAGE = Path(os.environ.get("LUIGI_P83_STAGE") or Path.home() / "Claude code/luigi_p83_gate_r3")
os.environ["LUIGI_P83_STAGE"] = str(STAGE)
os.environ["LUIGI_P83_PICKS_FIXED"] = "1"
sys.path.insert(0, str(Path(__file__).parent))

import p8_3_gate_r2 as R2  # noqa: E402  (plates, renders, sheets; STAGE set above)

R2_STAGE = Path.home() / "Claude code/luigi_p83_gate_r2b"
GOLD, INK, SHADOW = R2.GOLD, R2.INK, R2.SHADOW
MAT = "cff39ac04fd2469faa6391ae9dcd68cc_d20805"
REUSE = {"p83r3_path_offer_9x16": "p83r2_path_offer_9x16", "p83r3_path_he_4x5": "p83r2_path_he_4x5", "p83r3_ui_9x16": "p83r2_ui_9x16",
         "p83r3_data_cee_4x5": "p83r2_data_cee_4x5"}


def seed_picks() -> None:
    """Round 3 picks: the round 2 plates for the items that keep them, and the product still for the callouts."""
    path = STAGE / "picks.json"
    if path.is_file():
        return
    r2 = json.loads((R2_STAGE / "picks.json").read_text(encoding="utf-8"))
    out = {new: {"plate": {**r2[old]["plate"], "reused_from": old}} for new, old in REUSE.items()}
    src = next(p for p in R2.FT.library() if p["id"] == MAT)
    out["p83r3_callout_9x16"] = {"still": {"seed": None, "role": "still", "id": MAT, "path": str(src["path"]), "start": 20.0, "length": 1.0,
                                           "shot": "product_on_mat_end", "product": "solaaya", "fps": src["fps"],
                                           "chosen": "by eye: the one still product moment in the library (bottle and tube on a yoga mat)"}}
    STAGE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    (STAGE / "plates").mkdir(parents=True, exist_ok=True)
    shutil.copy2(R2_STAGE / "plates" / "ui_wallpaper.png", STAGE / "plates" / "ui_wallpaper.png")  # run_all expects it; unused now


pk = R2.pk


# ------------------------------------------------------------------------------------------------ items
def badge(text: str, c, r, ring: str, inner: str, txt: str, centre: dict, he: bool = False, edge=None, spin=26) -> dict:
    face = {"family": "Assistant", "weight": 800} if he else {}
    return {"kind": "path", "id": "badge", "text": text, **face, "mode": "rotate", "spin": spin, "size": 0.024, "entrance": "pop",
            "entrance_dur": 0.6, "exit": "fade", "shape": {"shape": "circle", "c": c, "r": r}, "ribbon": {"color": ring, "height": 2.5, "shadow": False},
            "color": txt, "badge": {"ring": ring, "inner": inner, "edge": edge, **centre}, "in": 0.3}


def path_offer(v: str) -> dict:
    if v == "A":
        els = [badge("FREE GIFT WITH EVERY ORDER", [0.66, 0.31], 0.15, "#111111", GOLD, GOLD, {"icon": "gift", "icon_color": "#111111"}, edge=GOLD)]
    elif v == "B":
        els = [badge("BLACK FRIDAY • FREE GIFT", [0.66, 0.31], 0.15, GOLD, "#111111", "#111111",
                     {"label": {"text": "FREE", "family": "Montserrat", "weight": 900, "size": 0.2, "color": GOLD}})]
    else:
        els = [badge("FREE GIFT WITH EVERY ORDER", [0.66, 0.3], 0.13, "#1E3B2F", "#FFF3DC", "#FFF3DC", {"icon": "gift", "icon_color": "#1E3B2F"},
                     edge="#FFF3DC"),
               {"kind": "text", "id": "line", "text": "25% off everything", "family": "Montserrat", "weight": 800, "size": 0.03, "at": [0.5, 0.56],
                "color": "#FFFFFF", "box": {"color": "#1E3B2F"}, "entrance": "word_rise", "in": 1.0}]
    return {"plate": pk("p83r3_path_offer_9x16"), "register": "standard", "elements": els}


def path_he(v: str) -> dict:
    he = {"family": "Assistant", "weight": 800}
    if v == "A":
        els = [badge("מתנה בכל הזמנה", [0.7, 0.3], 0.15, "#111111", GOLD, GOLD, {"icon": "gift", "icon_color": "#111111"}, he=True, edge=GOLD)]
    elif v == "B":
        els = [badge("בלאק פריידי • מתנה בכל הזמנה", [0.7, 0.3], 0.15, GOLD, "#111111", "#111111",
                     {"label": {"text": "מתנה", "family": "Assistant", "weight": 800, "size": 0.24, "color": GOLD}}, he=True)]
    else:
        els = [{"kind": "path", "id": "arc", "text": "מבצע בלאק פריידי", **he, "mode": "static", "size": 0.04,
                "shape": {"shape": "arc", "c": [0.5, 0.5], "r": 0.34, "start": -150, "sweep": 120}, "color": "#111111",
                "ribbon": {"color": GOLD, "height": 2.3, "tails": True}, "entrance": "draw", "entrance_dur": 0.8, "in": 0.3},
               {"kind": "text", "id": "sub", "text": "25% הנחה ומתנה בכל הזמנה", **he, "size": 0.028, "at": [0.5, 0.88], "color": "#FFFFFF",
                "box": {"color": "#111111"}, "entrance": "word_rise", "in": 1.2}]
    return {"plate": pk("p83r3_path_he_4x5"), "register": "standard", "elements": els}


def callouts(v: str) -> dict:
    dark = {"card": {"color": "#1A1410"}, "color": "#FFFFFF", "sub_color": "#E8DCCB"} if v == "B" else {}
    base = {"kind": "callout", "style": "card", "size": 0.037, "sub_size": 0.025, **dark}
    els = [{**base, "id": "pump", "anchor": [0.64, 0.425], "elbow_at": [0.61, 0.27], "side": "left", "label": "Mess-free pump",
            "sub": "Press, warm, apply", "in": 0.4, "out": 1.95},
           {**base, "id": "tube", "anchor": [0.25, 0.34], "elbow_at": [0.25, 0.2], "side": "right", "label": "Gift-ready tube",
            "sub": "Keep it or give it", "in": 2.05, "out": 3.55},
           {**base, "id": "oil", "anchor": [0.71, 0.6], "elbow_at": [0.79, 0.27], "side": "left", "label": "Black Lentil body oil",
            "sub": "100 ml, amber glass", "in": 3.65, "out": 5.0}]
    return {"plate": pk("p83r3_callout_9x16", "still"), "register": "standard", "elements": els}


NOTES = [{"icon": "chat", "title": "The Nova Experience", "body": "Your Black Friday order is on its way 🎁 A free Mirasadi mini is inside."},
         {"icon": "mail", "title": "The Nova Experience", "subtitle": "Out for delivery today", "body": "Solaaya Black Lentil Body Booster and your free gift"},
         {"icon": "chat", "title": "The Nova Experience", "body": "Tonight: warm 5 drops between your palms ✨"}]


def ui(v: str) -> dict:
    wall = {"A": ["#2E2347", "#9C4F63", "#F0A36B"], "B": ["#1E3B2F", "#5E8A6E", "#EBDDC3"]}[v]
    els = [{"kind": "ui", "id": "lock", "screen": "notification", "at": [0.5, 0.5], "width": 0.74, "in": 0.1,
            "data": {"each": 0.9, "wall": wall, "items": NOTES}}]
    return {"plate": pk("p83r3_ui_9x16"), "register": "standard", "elements": els}


def data_cee() -> dict:
    job = R2.data("C", "cs")
    el = job["elements"][0]
    el["items"] = [{"label": "1. týden", "value": 21, "hi": False}, {"label": "4. týden", "value": 64, "hi": True}]
    el["box"] = [0.14, 0.1, 0.62, 0.26]  # on the clean wall, clear of the hand
    el["size"] = 0.028
    job["plate"] = pk("p83r3_data_cee_4x5")
    return job


ITEMS = [
    ("p83r3_path_offer_9x16", "Gift ring, rebuilt as a rotating badge", "9:16",
     "Round 2: A and C kept; B (the ring) felt weird. Rebuilt from the rotating text badges of ecommerce stickers and motion templates "
     "(Framer Rotating Text Badge, Envato offer seals): a solid disc, the text all the way round with no seam, a centre icon or word, a "
     "pop entrance and a constant slow turn. Three colourings and centres.",
     {"A": ("black badge, gift icon", lambda: path_offer("A")), "B": ("gold badge, FREE in the centre", lambda: path_offer("B")),
      "C": ("green and cream badge with the offer line in a pill", lambda: path_offer("C"))}, [0.4, 0.7, 1.4, 2.8, 4.4]),
    ("p83r3_path_he_4x5", "Hebrew gift badge and arched banner", "4:5",
     "Round 2: A kept; B and C needed references and work. A and B are the same rotating badge in Hebrew (the text reads right to left "
     "round the ring and turns the other way). C is an arched ribbon banner with folded tails that draws on from its right end, with "
     "the offer line in a backing pill over the busy film. Wording for a native read.",
     {"A": ("Hebrew badge, gift icon", lambda: path_he("A")), "B": ("Hebrew badge, a gift (מתנה) in the centre", lambda: path_he("B")),
      "C": ("arched banner and the offer line in a pill", lambda: path_he("C"))}, [0.4, 0.7, 1.4, 2.8, 4.4]),
    ("p83r3_callout_9x16", "Callouts: product feature cards", "9:16",
     "Round 2: not good enough. Rebuilt from product feature callout packs and explainer guides: a target point with one ripple, a "
     "leader that draws on, and a solid text card with the label bold and large and a quieter second line; one callout per moment, "
     "on a still product moment (a freeze of Solaaya and its tube on a yoga mat), so nothing moves under a pointer.",
     {"A": ("white cards", lambda: callouts("A")), "B": ("dark cards", lambda: callouts("B"))}, [0.6, 1.4, 2.9, 3.9, 4.7]),
    ("p83r3_ui_9x16", "Lock screen: messages and mail, after Apple's HIG", "9:16",
     "Round 2: A and B kept; C should show message and mail notifications, follow Apple's HIG with the Dynamic Island, and use a "
     "different lock screen picture. Rebuilt: Dynamic Island and status icons, date over a large clock, notifications arriving in the "
     "lower half on light platters (icon, sender, subject for mail, message, now), flashlight and camera, the home indicator, on a "
     "gradient wallpaper of its own. Icons are WhatsApp and Gmail look-alikes drawn in-engine; real app icons can be passed as images "
     "once their use is cleared.",
     {"A": ("plum and amber wallpaper", lambda: ui("A")), "B": ("green and cream wallpaper", lambda: ui("B"))}, [0.6, 1.3, 2.2, 3.1, 4.4]),
    ("p83r3_data_cee_4x5", "Czech bars, less information", "4:5",
     "Round 2: C showed too much. Two bars instead of three (week 1 and week 4), larger. Example figures, labelled on screen.",
     {"C": ("two bars", data_cee)}, [0.3, 0.6, 1.0, 2.0, 3.2]),
]


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    lines = ["# Luigi editing engine P8.3 (type motion): gate pack, round 3", "",
             "26 Nov 2026. Branch claude/p8-3-type-motion-b7f834, PR #16 (not merged). Only the items sent back in round 2; the rest of round",
             "2 is approved or kept as it is (premium C and type-as-image faces C: Larken, R&D until its video licence is confirmed).", "",
             "Renders are 1440 px wide (9:16 1440 x 2560, 4:5 1440 x 1800), H.264 previews of the typemotion overlay over its plate.", "",
             "References used: rotating text badges (Framer Rotating Text Badge and Spin Text Badge components, Envato offer seals),",
             "product feature callouts (Filmora callout guide, Envato and MotionElements callout packs, Dreamina: one label per moment),",
             "Apple's Human Interface Guidelines (notifications, Live Activities and the Dynamic Island).", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            q = it.get("qc", {}).get(k, {})
            note = "" if q.get("ok", True) else f" (qc fails: {'; '.join(n for n in q.get('notes', []) if 'claim_review' not in n)})"
            lines.append(f"- {k}: {v['label']}: `{v['file']}`{note}")
        lines.append("")
    (STAGE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for f in sorted(STAGE.rglob("*")):
        rel = f.relative_to(STAGE)
        if f.is_file() and f.name != "MANIFEST.tsv" and not f.name.startswith(".") and rel.parts[0] not in ("review", "plates"):
            rows.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
    (STAGE / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(len(rows) - 1, "files in the manifest")


R2.ITEMS = ITEMS

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "run":
        seed_picks()
        R2.run_all(sys.argv[2:])
    else:
        report()
