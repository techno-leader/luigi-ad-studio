"""P8.3 gate round 4 (type motion): the items Ravindra sent back in round 3 (review page p83r3_*, 27 Nov 2026; brief in
OneDrive Luigi_Editing_Engine_P8_25Nov26/P8_3_REVIEW3_DECISIONS.md).

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p83_cache .venv/bin/python scripts/p8_3_gate_r4.py picks
    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p83_cache .venv/bin/python scripts/p8_3_gate_r4.py run [item ...]
    PYTHONPATH=. .venv/bin/python scripts/p8_3_gate_r4.py report

What changed:
- Gift badge (9:16) and Hebrew badge and banner (4:5), "this work all too sloppy": a new `badge` element built from
  offer ads (the BFCM swipe file's Meta ads and our own Vyora and NOVA Black Friday work, on the page as a reference
  strip): set at the text rules' text_on_path_band size (63 to 90 px at 1440), words upright (top and bottom arcs, or
  a crawl over the top arc only; Hebrew right to left), a white die-cut edge and a contact shadow, a pop that settles
  then a slow constant turn, and kept clear of the faces and the product over its whole life (keep_clear).
- Lock screen: the wallpaper is a happy photo of a person from another clip with the clock behind her (the depth
  effect), or a gradient in the manner of the phone's own (bloom presets, drawn in-engine, no Apple artwork).
- Callouts: white cards are the default (A picked); Czech bars approved: neither is re-rendered.
- Engine: main merged (text rules, PR #19); every type-motion text is set under a text role.
Footage: new seeded picks from the whole library, none used in rounds 1 to 3 (picks.json, items.json `footage`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

STAGE = Path(os.environ.get("LUIGI_P83_STAGE") or Path.home() / "Claude code/luigi_p83_gate_r4")
os.environ["LUIGI_P83_STAGE"] = str(STAGE)
os.environ["LUIGI_P83_PICKS_FIXED"] = "1"
sys.path.insert(0, str(Path(__file__).parent))

import p8_3_footage as FT  # noqa: E402
import p8_3_gate_r2 as R2  # noqa: E402  (plates, renders, sheets; STAGE set above)

HOME = Path.home() / "Claude code"
EARLIER = [HOME / "luigi_p83_gate_r2b" / "picks.json", HOME / "luigi_p83_gate_r3" / "picks.json"]
# round 4 picks: (item, slot, role, seed, face rule)
PLAN = [("p83r4_offer_9x16", "plate", "product", 83401, "any"),
        # the Hebrew films left in the library are the round 3 presenters or carry burned-in captions: the Hebrew offer
        # sits on any product footage (seed 83402 picked an Vyora b-roll with captions, rejected in picks.json)
        # 83412 picked a seated woman who fills the 4:5 frame (no room clear of her, rejected): a product shot with nobody in it
        ("p83r4_he_4x5", "plate", "calm", 83422, "none"),
        ("p83r4_ui_9x16", "plate", "lifestyle", 83403, "not_top")]
pk = R2.pk


def used_ids() -> set[str]:
    import re

    out: set[str] = set(FT.ROUND1)
    for f in EARLIER:
        d = json.loads(f.read_text(encoding="utf-8"))
        out |= {p["id"] for k, v in d.items() if not k.startswith("_") for p in v.values()}
        out |= set(d.get("_rejected", {}).get("ids", []))
    out |= {re.sub(r"\d*_[0-9a-f]{6}$", "", u) for u in out}
    return out


def seed_picks() -> dict:
    """The seeded picks of PLAN; picks.json also records the by-eye picks that replaced rejected ones (`chosen`, `_rejected`):
    the offer plates are from the seeded sheet of 40 unused clips (seed 83404), because the seeded product picks were close
    selfies with no badge-sized spot clear of the face and the product."""
    path = STAGE / "picks.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if all(slot in out.get(item, {}) for item, slot, *_ in PLAN):
        return out
    lib, cache, used = FT.library(), {}, used_ids()
    used |= {p["id"] for k, v in out.items() if not k.startswith("_") for p in v.values()}
    used |= set(out.get("_rejected", {}).get("ids", []))
    for item, slot, role, seed, rule in PLAN:
        if slot in out.get(item, {}):
            continue
        p = None
        for r in [role, *FT.FALLBACK[role]]:
            try:
                p = FT.pick(seed, r, 5.0, used, lib, cache, face_rule=rule, asked=role)
                if r != role:
                    p["role_asked"] = role
                break
            except RuntimeError:
                continue
        if p is None:
            raise RuntimeError(f"{item} {slot}: nothing in the library passed for {role}")
        out.setdefault(item, {})[slot] = p
        print(item, slot, role, p["id"], p["start"], p["shot"], p["measure"], flush=True)
    STAGE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ lock screen photo
WALL_ID = "cc_cream_cora_dale_ugc_41fe3c"  # by eye from a seeded sheet of 40 unused clips (seed 83404): a wide smile, plain wall
WALL_AT = 0.4  # share of the clip


def wall_photo() -> tuple[Path, Path]:
    """The lock-screen photo (a happy face from another day: a different clip from the plate) and the same picture with
    only the person kept (matte, local), drawn over the clock for the depth effect."""
    from PIL import Image

    from luigi.edit import run
    from luigi.edit.text import scene as TS
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    d = STAGE / "plates"
    d.mkdir(parents=True, exist_ok=True)
    png, cut = d / "ui_wall.png", d / "ui_wall_cut.png"
    if png.is_file() and cut.is_file():
        return png, cut
    src = next(c for c in FT.library() if c["id"] == WALL_ID)
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{src['dur'] * WALL_AT:.2f}", "-i", media_arg(Path(src["path"])), "-frames:v", "1",
                "-vf", "scale=1080:-2:flags=lanczos", media_arg(png)])
    clip = d / "ui_wall_still.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-framerate", "10", "-t", "1.0", "-i", media_arg(png), "-c:v", "libx264", "-crf", "10",
                "-pix_fmt", "yuv420p", media_arg(clip)])
    im = Image.open(png).convert("RGB")
    w, h = im.size
    r = run("matte", {"src": str(clip)}, {"objects": [{"prompt": "person"}], "width": w // 2 * 2, "height": h // 2 * 2, "fps": 10, "flow": "off",
                                          "temporal": False, "cutout": False, "strip": 0, "qc": False}, backend=TS.local_ml())
    mats = sorted(Path(r.files["mattes"]).glob("*.png"))
    a = Image.open(mats[len(mats) // 2]).convert("L").resize((w, h), Image.LANCZOS)
    rgba = im.convert("RGBA")
    rgba.putalpha(a)
    rgba.save(cut)
    return png, cut


# ------------------------------------------------------------------------------------------------ items
DARK, GOLDB, CREAMB, RED, LILAC = "#1E1A17", "#E3B65B", "#F6E7C8", "#9E2A2B", "#C9B6F2"
HE = {"family": "Assistant", "label_family": "Assistant"}
# the ring words at the ribbon role's floor (63 px at 1440) and the arcs wide (240 and 200 degrees, still upright), so
# the badge reads and stays about a third of the frame: room to sit clear of the product and the person
SIZE = {"size": 0.001, "tracking": 0.05, "arc": 240, "arc_bottom": 200}


def offer(v: str) -> dict:
    common = {"kind": "badge", "id": "badge", "at": [0.72, 0.25], "in": 0.4, "spin": 9, **SIZE, "candidates": [[0.28, 0.62], [0.72, 0.6]]}
    if v == "A":
        el = {**common, "style": "seal", "text": "BLACK FRIDAY", "bottom": "LIMITED TIME", "label": "FREE GIFT", "icon": "gift",
              "colors": {"fill": DARK, "ink": CREAMB, "accent": GOLDB}}
    elif v == "B":
        el = {**common, "style": "crawl", "arc": 230, "text": "BLACK FRIDAY", "label": "25%", "label_size": 0.2, "sub": "OFF", "speed": 0.07,
              "colors": {"fill": LILAC, "band": DARK, "band_ink": "#FFFFFF", "ink": DARK, "label": DARK, "accent": DARK}}
    else:
        el = {**common, "style": "ribbon", "text": "BLACK FRIDAY", "bottom": "FREE GIFT", "icon": "gift",
              "colors": {"fill": CREAMB, "ink": DARK, "accent": RED, "ribbon": RED, "ribbon_ink": CREAMB}}
    return {"plate": pk("p83r4_offer_9x16"), "register": "standard", "elements": [el],
            "params": {"keep_clear": {"person": True, "objects": {"product": {"prompt": "bottle"}}}}}


def offer_he(v: str) -> dict:
    common = {"kind": "badge", "id": "badge", "at": [0.3, 0.26], "in": 0.4, "spin": 9, **HE, **SIZE, "candidates": [[0.7, 0.26]]}
    if v == "A":
        el = {**common, "style": "seal", "text": "הטבה מיוחדת", "bottom": "לזמן מוגבל", "label": "מתנה", "icon": "gift",
              "colors": {"fill": DARK, "ink": CREAMB, "accent": GOLDB}}
    elif v == "B":
        el = {**common, "style": "crawl", "arc": 230, "text": "מתנה בכל הזמנה", "label": "20%", "label_size": 0.2, "sub": "הנחה", "speed": 0.07,
              "colors": {"fill": DARK, "band": GOLDB, "band_ink": DARK, "ink": CREAMB, "label": CREAMB, "accent": GOLDB}}
    else:
        el = {**common, "style": "banner", "size": 0.05, "tracking": 0.04, "at": [0.5, 0.16], "text": "בלאק פריידי", "label": "עד 20% הנחה ומתנה",
              "colors": {"fill": DARK, "ink": CREAMB, "ribbon": GOLDB, "ribbon_ink": DARK, "pill": DARK, "label": CREAMB},
              "candidates": [[0.5, 0.25]]}
    return {"plate": pk("p83r4_he_4x5"), "register": "standard", "elements": [el], "params": {"keep_clear": {"person": True, "objects": {"product": {"prompt": "bottle"}}}}}


NOTES = [{"icon": "chat", "title": "The Nova Experience", "body": "Your Black Friday order is on its way 🎁 A free Mirasadi mini is inside."},
         {"icon": "mail", "title": "The Nova Experience", "subtitle": "Out for delivery today", "body": "Solaaya Black Lentil Body Booster and your free gift"},
         {"icon": "chat", "title": "The Nova Experience", "body": "Tonight: warm 5 drops between your palms ✨"}]


def ui(v: str) -> dict:
    data = {"each": 0.9, "items": NOTES}
    images = {}
    if v == "A":
        png, cut = wall_photo()
        # the list starts under her chin and holds two notifications, so the face stays clear
        data.update({"wallpaper": "i1", "wallpaper_depth": "i2", "wallpaper_scale": 0.895, "list_top": 150.0, "items": NOTES[:2]})
        images = {"i1": str(png), "i2": str(cut)}
    else:
        data["wall"] = {"B": "bloom_blue", "C": "bloom_sunset"}[v]
    els = [{"kind": "ui", "id": "lock", "screen": "notification", "at": [0.5, 0.5], "width": 0.74, "in": 0.1, "data": data}]
    return {"plate": pk("p83r4_ui_9x16"), "register": "standard", "elements": els, "images": images}


TIMES = [0.45, 0.7, 1.4, 2.8, 4.6]
ITEMS = [
    ("p83r4_offer_9x16", "Gift badge, rebuilt from offer ads", "9:16",
     "Round 3: none picked, \"this work all too sloppy\". Rebuilt from the offer ads in the BFCM swipe file and our own Black Friday work "
     "(reference strip above): the words are set at the text rules' ribbon size (63 to 90 px at 1440) and the badge is sized to them, about a "
     "third of the frame; every word reads upright; a white die-cut edge and a contact shadow; it pops, settles, then turns slowly; and it is "
     "placed clear of the person and the bottle for its whole life (moved by the engine if the asked spot is covered). New footage: a "
     "bedside shot with the product small in frame (the seeded product picks were close selfies with no badge-sized spot clear of the "
     "face and the product).",
     {"A": ("seal: scalloped die-cut, top and bottom arcs, gift and FREE GIFT in the centre", lambda: offer("A")),
      "B": ("crawl: BLACK FRIDAY travels over the top arc only, a big 25% in the centre, lilac sticker", lambda: offer("B")),
      "C": ("ribbon seal: cream seal with a red FREE GIFT banner", lambda: offer("C"))}, TIMES),
    ("p83r4_he_4x5", "Hebrew gift badge and banner, rebuilt", "4:5",
     "Round 3: none picked. The same badge in Hebrew, right to left on both arcs (the bottom line no longer reads upside down), and the "
     "arched banner rebuilt: solid from its first frame, the offer line on a solid pill at a readable size, and the whole banner kept off "
     "the person, hands included, and the products. New footage (the Hebrew films left in the library carry captions or are round 3's "
     "presenters, so the Hebrew offer sits on product footage). Wording for a native read: הטבה מיוחדת (special offer), לזמן מוגבל (for a limited time), מתנה (gift), מתנה בכל הזמנה "
     "(a gift with every order), הנחה (off), בלאק פריידי (Black Friday), עד 20% הנחה ומתנה (up to 20% off and a gift).",
     {"A": ("Hebrew seal, gift in the centre", lambda: offer_he("A")), "B": ("Hebrew crawl over the top arc, a big 20% in the centre", lambda: offer_he("B")),
      "C": ("arched banner and the offer on a solid pill", lambda: offer_he("C"))}, TIMES),
    ("p83r4_ui_9x16", "Lock screen: photo or gradient wallpaper", "9:16",
     "Round 3: the wallpaper was dull. A is a happy photo of a person from another clip as the lock-screen photo, the clock behind her "
     "(the depth effect: her cut-out is drawn over the clock). B and C are gradients in the manner of the phone's own wallpapers, drawn in "
     "the engine (no Apple artwork). Notification text now follows the text rules' UI sizes.",
     {"A": ("photo wallpaper with the depth effect", lambda: ui("A")), "B": ("blue bloom gradient", lambda: ui("B")),
      "C": ("sunset bloom gradient", lambda: ui("C"))}, [0.6, 1.3, 2.2, 3.1, 4.4]),
]


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    lines = ["# Luigi editing engine P8.3 (type motion): gate pack, round 4", "",
             "27 Nov 2026. Branch claude/p8-3-type-motion-b7f834, PR #16 (not merged). Only the items sent back in round 3 (brief:",
             "Luigi_Editing_Engine_P8_25Nov26/P8_3_REVIEW3_DECISIONS.md). Callouts A (white cards) is now the default and Czech bars are",
             "approved: neither is re-rendered. Main is merged: every type-motion text is set under a text role of the text rules.", "",
             "Renders are 1440 px wide (9:16 1440 x 2560, 4:5 1440 x 1800), H.264 previews of the typemotion overlay over its plate.", "",
             "References: references/ holds the offer ads this round was built from (BFCM swipe file Meta ads and our own Black Friday",
             "work); REFERENCES.md lists them with what each one shows.", "", "## Items", ""]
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
    if what == "picks":
        seed_picks()
    elif what == "run":
        seed_picks()
        png, _cut = wall_photo()
        shutil.copy2(png, STAGE / "plates" / "ui_wallpaper.png")  # run_all expects round 2's wallpaper still; unused now
        R2.run_all(sys.argv[2:])
    else:
        report()
