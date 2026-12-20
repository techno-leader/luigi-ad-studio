"""P9 gate (Part 1.5, type and layout): the new caption styles, ad text blocks, motion, marks, Hebrew and CEE lines on
real NOVA footage, run on today's main (where main can render something comparable) and on this branch, staged on this
machine's disk.

    python scripts/p9_gate.py prep                 # cut the segments, transcribe them, contact frames
    PYTHONPATH=<main checkout> LUIGI_CACHE=<cache_main> python scripts/p9_gate.py run main
    PYTHONPATH=<this checkout> LUIGI_CACHE=<cache_p9>   python scripts/p9_gate.py run p9
    python scripts/p9_gate.py report               # sheets, cards, catalogue tiles, README, MANIFEST

Stage: LUIGI_P9_STAGE (default ~/Claude code/luigi_p9_gate). No paid calls. Footage: creators under signed content
agreements (Tess Hale, Kit Ross, Sia Brook), SM Studio's Solaaya shoot (own), and the Amber Resin unboxing,
whose creator rights are not on file: internal gate only, never a client-facing demo.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
CR = OD / "Luigi_Video_Studio/footage/Content Rights/BFCM"
STAGE = Path(os.environ.get("LUIGI_P9_STAGE") or Path.home() / "Claude code/luigi_p9_gate")
GOLDEN = Path(os.environ.get("LUIGI_GOLDEN") or Path.home() / "Claude code/luigi_golden")

# name -> (source, start, duration, rights, category)
SEGMENTS = {
    "tess_mirasadi": (CR / "Tess Hale (tesshale)/Content/Raw Footages/copy_2865CBB9-F5DE-4D56-B837-166491D282B2.mov", 52.4, 13.0,
                        "signed content agreement (Tess Hale)", "premium_skincare"),
    "kit_bfcm": (CR / "Kit Ross (kitross)/Content/Raw Footages/4ab528f0671541e2ae3753ee6e2e0425.mp4", 0.0, 8.4,
                  "signed content agreement (Kit Ross)", "offer_led"),
    "sia_reviews": (CR / "Sia Brook (siabrook_)/Content/Raw Footages/60f31cfcc82a4ab496c751186ce0f228.MP4", 47.4, 14.5,
                       "signed content agreement (Sia Brook)", "premium_skincare"),
    # rework round 1: segments picked by the room the face leaves (scene.free_bands over the whole clip)
    "sia_room": (CR / "Sia Brook (siabrook_)/Content/Raw Footages/60f31cfcc82a4ab496c751186ce0f228.MP4", 56.8, 14.0,
                    "signed content agreement (Sia Brook)", "premium_skincare"),
    "kit_offer": (CR / "Kit Ross (kitross)/Content/Raw Footages/4ab528f0671541e2ae3753ee6e2e0425.mp4", 13.0, 12.6,
                   "signed content agreement (Kit Ross)", "offer_led"),
    "amber_unboxing": (OD / "AmberResin_Plain_Shots_30Oct26/01_Real_Product_Shots/raw_unboxing_creator_full_35s.mp4", 12.0, 10.0,
                       "INTERNAL TEST ONLY: creator rights not on file", "wellness"),
    "pump_macro": (GOLDEN / "pump_macro.mp4", 0.0, 0.0, "own shoot (SM Studio, Solaaya)", "premium_skincare"),
    "packshot_6b": (GOLDEN / "full_shot_6b_5fe4e6.mp4", 0.0, 0.0, "own shoot (SM Studio, Solaaya)", "premium_skincare"),
    "pump_hands": (GOLDEN / "solaaya_pump_vertical_acc964.mp4", 0.0, 0.0, "own shoot (SM Studio, Solaaya)", "premium_skincare"),
}
SPEECH = ("tess_mirasadi", "kit_bfcm", "sia_reviews", "sia_room", "kit_offer")
LARKEN = OD / "Luigi_Video_Studio_2/workspace/brands/solaaya/assets/fonts"


def src(name: str) -> Path:
    return STAGE / "sources" / f"{name}.mp4"


def prep() -> None:
    from luigi.edit import run
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    d = STAGE / "sources"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (path, start, dur, rights, cat) in SEGMENTS.items():
        o = src(name)
        if not o.is_file():
            if dur:
                ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start}", "-t", f"{dur}", "-i", media_arg(path), "-vf",
                            "scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,crop=1080:1920,fps=30", "-c:v", "libx264", "-crf", "14",
                            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", media_arg(o)])
            else:
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(path), "-c", "copy", media_arg(o)])
        rec = {"path": str(o), "source": str(path), "start": start, "rights": rights, "category": cat}
        if name in SPEECH:
            tr = run("transcript", {"src": o}, {})
            rec["transcript"] = str(tr.files["transcript"])
            ws = json.loads(Path(rec["transcript"]).read_text())["words"]
            rec["text"] = " ".join(w["word"] for w in ws)
            print(name, len(ws), rec["text"][:160], flush=True)
        for t in (0.5, 2.0, 4.0):
            ffmpeg.frame_at(o, t, d / f"{name}_{t:.1f}.jpg", 360)
        out[name] = rec
    (d / "sources.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def S() -> dict:
    return json.loads((STAGE / "sources" / "sources.json").read_text())


def words_of(name: str) -> list[dict]:
    return json.loads(Path(S()[name]["transcript"]).read_text())["words"]


def at_word(name: str, word: str, nth: int = 0) -> float:
    hits = [w for w in words_of(name) if word.lower() in w["word"].lower()]
    return float(hits[min(nth, len(hits) - 1)]["start"]) if hits else 0.0


# ---------------------------------------------------------------- jobs
def jobs(code: str) -> list[dict]:
    s = S()
    p9 = code == "p9"
    J: list[dict] = []
    tr = {n: s[n]["transcript"] for n in SPEECH}
    W = {"width": 1440} if p9 else {}

    def job(name, clip, params, card, with_tr=True, main_params=None):
        ins = {"src": s[clip]["path"]}
        if with_tr and clip in tr:
            ins["transcript"] = tr[clip]
        if p9:
            extra = {"glossary": gl[clip]} if clip in gl and params.get("preset") else {}
            J.append({"cap": "type", "name": name, "inputs": ins, "params": dict(params, **W, **extra), "card": card, "clip": clip})
        elif main_params is not None:
            J.append({"cap": "type", "name": name, "inputs": ins, "params": main_params, "card": card, "clip": clip})

    # 1. caption styles on a premium skincare talking head (Mirasadi): main's karaoke vs four P9 registers
    gl = {"tess_mirasadi": {"Vyura Mirasati": "Botanica Mirasadi", "Mirasati": "Mirasadi"}, "kit_bfcm": {"y 'all,": "y'all,"},
          "sia_reviews": {"are you beta based": "Botanica-based", "are you beta": "Botanica"},
          "sia_room": {"are you beta based": "Botanica-based", "are you beta": "Botanica"}, "kit_offer": {"Serolia": "Serolia"}}
    main_k = {"style": "colour"}
    job("cap_tess_karaoke", "tess_mirasadi", {"preset": "karaoke.colour_swap"}, "captions", main_params=main_k)
    for pid in ("karaoke.dim_to_white", "hormozi.quiet", "serif.editorial", "friend_voice", "tablet.premium", "serif.spaced_caps"):
        job(f"cap_tess_{pid.replace('.', '_')}", "tess_mirasadi", {"preset": pid, "motion": {"in": "soft_fade", "out": "fade"}}, "captions")
    # 2. caption or not: the product name as a designed title carries the words; captions hand off and come back
    t_name = at_word("tess_mirasadi", "Daily") or 1.5
    job("handoff_tess", "tess_mirasadi", {
        "preset": "karaoke.dim_to_white", "captions": "auto", "motion": {"in": "premium_drift", "out": "premium_reverse"},
        "elements": [{"kind": "hook", "text": "Botanica [Mirasadi]{voice} Daily Glow Oil", "start": max(0.0, t_name - 1.6), "end": t_name + 2.2, "y": 0.2,
                      "align": "center", "width": 1.0, "max_lines": 2},
                     ]}, "handoff")
    # word-matched imagery (minimal proof): as she says saffron and rose, a plate fills the background behind her
    pl = fal_plates() if p9 else None
    if pl:  # real plates only (review round 3: never drawn placeholders); made by scripts/p9_plates.py
        job("imagery_tess", "tess_mirasadi", {
            "preset": "karaoke.dim_to_white", "captions": "auto", "motion": {"in": "soft_fade", "out": "fade"},
            "elements": [{"kind": "image", "src": str(pl["saffron"]), "at_word": "saffron", "dur": 2.2, "behind": True, "opacity": 0.92},
                         {"kind": "image", "src": str(pl["rose"]), "at_word": "rose", "dur": 2.2, "behind": True, "opacity": 0.92},
                         {"kind": "line", "text": "[Glow]{voice}", "at_word": "turmeric", "lead": 0.1, "dur": 2.4, "y": 0.3, "behind": True,
                          "style": {"size": 260, "weight": 700}}]}, "imagery")
    # 3. offer-led BFCM talking head: Hormozi classic with the hook split, a loud offer, the anchor price struck
    # the bottle fills the middle of the product shot: a badge beside it while it is on screen (the product stays
    # visible), then the full offer on a solid band over the arm shot, which has no face and no product
    job("offer_kit", "kit_offer", {
        "preset": "hormozi.classic", "captions": "auto", "motion": {"in": "pop", "out": "fade"},
        "objects": {"bottle": {"box": [430, 360, 980, 2170], "frame": 150}, "arm": {"prompt": "arm", "frame": 315}},  # keep clear what she shows  # a box on the frame at 5 s (the prompt alone latched on the hand)
        "elements": [{"kind": "line", "name": "badge", "text": "[BLACK]{kicker}\n[FRIDAY]{kicker}\n[-50%]{big}", "align": "right", "width": 0.34,
                      "styles": {"big": {"family": "Open Sans", "weight": 800, "size": 120, "colour": "#FFE84A", "role": "number"}},
                      "start": 3.8, "end": 9.5, "y": 0.1, "in": "pop"},
                     {"kind": "offer", "variant": "loud", "upto": "up to", "percent": 50, "price": 34, "was": 68, "number_cap": 0.1,
                      "legal": "*On selected sets while stocks last.", "start": 9.55, "end": 12.6, "y": 0.0, "width": 0.62, "align": "left"}]},
        "offer", main_params={"style": "colour", "titles": [{"text": "UP TO 50% OFF  $34", "start": 4.0, "end": 12.6, "style": "pill"}]})
    job("dim_bright_kit", "kit_offer", {"preset": "karaoke.dim_to_white", "motion": {"in": "soft_fade", "out": "fade"}}, "bright")
    # 4. rating: the reviews line of a creator film; main's pill title with a star glyph vs the rating block
    job("rating_sia", "sia_room", {
        "preset": "karaoke.colour_swap", "captions": "auto", "motion": {"in": "soft_fade", "out": "fade"},
        "elements": [{"kind": "rating", "variant": "compact", "stars": 4.8, "reviews": 12400, "start": 0.6, "end": 6.4, "y": 0.0}]},  # round 4: A shipped
        "rating", main_params={"style": "colour", "titles": [{"text": "★★★★★ 4.8 (12,400 reviews)", "start": 0.6, "end": 6.4,
                                                               "style": "plain", "y": 0.2, "font": "body_bold", "size": 56}]})
    # 5. premium b-roll: sans statement + serif-italic payoff in the premium entrance, a weight morph, a highlight on a proof beat
    job("premium_pump", "pump_macro", {
        "motion": {"in": "premium_drift", "out": "premium_reverse"},
        "elements": [{"kind": "hook", "text": "Softer skin starts with one [ritual]{voice}", "payoff": "ritual", "start": 0.0, "end": 2.3, "y": 0.22},
                     {"kind": "claim", "claim": "Visibly firmer in 28 days", "qualifier": "self-assessed firmness",
                      "fine": "Consumer study, 52 women, twice-daily use.", "start": 2.4, "end": 5.0, "y": 0.4,
                      "marks": [{"kind": "highlight", "text": "28 days", "at": 0.5}]}]}, "premium", with_tr=False)
    job("morph_packshot", "packshot_6b", {
        "motion": {"in": "premium_settle", "out": "fade"},
        "elements": [{"kind": "line", "text": "Clinically [proven]{heavy}", "styles": {"heavy": {"weight": 800, "morph_weight": 300}},
                      "start": 0.0, "end": 2.6, "y": 0.2, "marks": [{"kind": "morph", "text": "proven", "at": 0.9, "weight": 300, "dur": 0.7}]},
                     {"kind": "line", "text": "Not a [miracle]{voice} oil", "start": 2.7, "end": 5.0, "y": 0.25,
                      "marks": [{"kind": "replace", "text": "miracle", "at": 0.8, "with": "daily"}]}]}, "marks", with_tr=False)
    # 6. wellness (internal test): 28-day calendar, claim with qualifier, a circle-and-label on the jar
    job("wellness_amber", "amber_unboxing", {
        "motion": {"in": "word_cascade", "out": "fade"}, "palette": {"colour": "#FFFFFF", "accent": "#E9A23B"},
        "objects": {"jar": {"prompt": "jar", "avoid": False}},
        "elements": [  # round 4: the circle callout is removed ("we can just remove the circle effect"); the counter stays
                     {"kind": "counter", "variant": "calendar", "from": 0, "to": 28, "count_dur": 2.2, "label": "one spoon a day", "start": 3.8, "end": 7.0, "y": 0.3},
                     {"kind": "claim", "claim": "Calmer evenings in 4 weeks", "qualifier": "self-reported, 120 adults", "fine": "Food supplement. Not a substitute for a varied diet.",
                      "start": 7.2, "end": 9.9, "y": 0.18}]},
        "wellness", with_tr=False)
    # 7. Hebrew: an RTL hook revealed right to left and a quiet offer in Assistant; the Latin brand word stays left to right
    job("hebrew_packshot", "packshot_6b", {
        "lang": "he", "motion": {"in": "wipe", "out": "fade"},
        "objects": {"bottle": {"box": [158, 845, 691, 1997], "frame": 30}, "pack": {"box": [749, 435, 1339, 2048], "frame": 30}},  # keep the product clear
        "elements": [{"kind": "hook", "text": "שמן הגוף Solaaya שכולן מדברות עליו", "start": 0.0, "end": 2.6, "y": 0.2, "width": 0.5, "align": "left"},
                     {"kind": "offer", "variant": "eu_mid", "upto": "עד", "percent": 50, "benefit": "על כל סדרת הגוף", "legal": "*בתוקף עד 30.11", "start": 2.6, "end": 5.0, "y": 0.25, "width": 0.5, "align": "left"}]},
        "hebrew", with_tr=False)
    # 8. Czech and Polish: EU mid offer with the kicker, locale price, diacritics in Open Sans
    job("cee_pump", "pump_hands", {
        "lang": "cs", "motion": {"in": "soft_fade", "out": "fade"},
        "elements": [{"kind": "offer", "variant": "eu_mid", "upto": "až", "percent": 30, "benefit": "na celou péči o tělo", "legal": "Platí do 30. 11. 2026", "start": 0.0, "end": 2.6, "y": 0.25, "width": 1.0},
                     {"kind": "line", "text": "Olejek do ciała [teraz]{voice} 24,99 zł · Zażółć gęślą jaźń", "lang": "pl", "start": 2.6, "end": 5.0, "y": 0.2}]},
        "cee", with_tr=False)
    # 9. lints: a deliberately faulty layout (tiny footnote, CTA under the platform line, two styles for one role, two entrances)
    if p9:
        J.append({"cap": "type", "name": "lints_demo", "inputs": {"src": s["packshot_6b"]["path"]}, "card": "lints", "clip": "packshot_6b",
                  "params": {"width": 1440, "placement": "reels", "lint": "warn", "elements": [
                      {"kind": "line", "text": "Glow oil", "start": 0, "end": 4, "y": 0.2, "in": "pop"},
                      {"kind": "line", "text": "Glow serum", "start": 0, "end": 4, "y": 0.35, "style": {"weight": 800}, "in": "premium_drift"},
                      {"kind": "claim", "claim": "Brighter look", "fine": "Results vary.", "fine_cap": 0.015, "start": 0, "end": 4, "y": 0.6,
                       "styles": {}, "marks": []},
                      {"kind": "line", "role": "cta", "text": "Shop now", "start": 0, "end": 4, "y": 1.0}]}})
    return J


def fal_plates() -> dict | None:
    """The fal plates from scripts/p9_plates.py, or None when they have not been made yet."""
    d = STAGE / "extra"
    for src in ("adobe", "fal", "web"):  # licensed Adobe Stock plates (round 4), else fal, else the free-licence stock plates
        out = {w: d / f"plate_{w}_{src}.png" for w in ("saffron", "rose")}
        if all(p.is_file() for p in out.values()):
            return out
    return None


def plates() -> dict:
    """Placeholder imagery for the word-matched layer proof, drawn here (no stock, no paid generation): a saffron
    field and a rose field. Real plates would come from fal (needs a yes for the spend) or a licensed library."""
    import math
    import random

    from PIL import Image, ImageDraw, ImageFilter

    out = {}
    d = STAGE / "extra"
    d.mkdir(parents=True, exist_ok=True)
    for name, bg, cols in (("saffron", (58, 22, 40), [(196, 64, 32), (226, 120, 30), (245, 170, 40)]),
                           ("rose", (52, 10, 24), [(190, 30, 62), (222, 70, 96), (240, 128, 150)])):
        p = d / f"plate_{name}.png"
        out[name] = p
        if p.is_file():
            continue
        rnd = random.Random(7 if name == "rose" else 11)
        W, H = 1080, 1920
        im = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(im, "RGBA")
        for _ in range(140 if name == "rose" else 420):
            x, y = rnd.uniform(-60, W + 60), rnd.uniform(-60, H + 60)
            c = rnd.choice(cols)
            if name == "rose":
                r = rnd.uniform(60, 150)
                for k in range(9):  # a spiral of petals
                    rr = r * (1 - k / 10)
                    a = k * 0.9
                    dr.ellipse((x - rr + 8 * math.cos(a), y - rr * 0.85 + 8 * math.sin(a), x + rr + 8 * math.cos(a), y + rr * 0.85 + 8 * math.sin(a)),
                               fill=tuple(max(0, v - 14 * k) for v in c) + (235,), outline=(30, 0, 10, 90), width=3)
            else:
                a = rnd.uniform(0, math.pi)
                L = rnd.uniform(70, 160)
                dr.line((x, y, x + L * math.cos(a), y + L * math.sin(a)), fill=c + (230,), width=int(rnd.uniform(5, 11)))
                dr.ellipse((x + L * math.cos(a) - 9, y + L * math.sin(a) - 9, x + L * math.cos(a) + 9, y + L * math.sin(a) + 9), fill=(250, 200, 60, 230))
        im = im.filter(ImageFilter.GaussianBlur(1.2))
        im.save(p)
    return out


def run_code(code: str) -> None:
    from luigi.edit import run

    out_dir = STAGE / code
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "results.json"
    res = json.loads(res_p.read_text()) if res_p.is_file() else {}
    force = {x for x in os.environ.get("LUIGI_P9_FORCE", "").split(",") if x}
    for j in jobs(code):
        if j["name"] in res and not res[j["name"]].get("error") and j["name"] not in force and "*" not in force:
            continue
        t0 = time.time()
        try:
            r = run(j["cap"], {k: Path(v) for k, v in j["inputs"].items()}, j["params"], force=j["name"] in force or "*" in force)
            res[j["name"]] = {"cap": j["cap"], "params": j["params"], "inputs": j["inputs"], "card": j["card"], "clip": j["clip"],
                              "files": {k: str(v) for k, v in r.files.items()}, "metrics": r.metrics, "qc": r.qc, "seconds": round(time.time() - t0, 1),
                              "cached": r.cached, "models": r.models, "licence": r.licence}
            print(f"{code} {j['name']}: ok={r.qc.get('ok')} {time.time() - t0:.0f}s {r.qc.get('notes')[:3]}", flush=True)
        except Exception as e:  # noqa: BLE001  a failed job is recorded and the gate goes on
            res[j["name"]] = {"cap": j["cap"], "params": j["params"], "inputs": j["inputs"], "card": j["card"], "clip": j["clip"],
                              "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            print(f"{code} {j['name']}: ERROR {e}", flush=True)
        res_p.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


def glyph_checks() -> dict:
    """What the glyph check says on the cases the research measured (no render needed: the check runs first)."""
    from luigi.edit.text.fonts import Library, Spec, coverage

    out = {}
    lib = Library()
    for label, text, spec in (("Czech caption in Fredoka", "Přírodní péče, která funguje", Spec("Fredoka", 500)),
                              ("Polish line in Fredoka", "Zażółć gęślą jaźń", Spec("Fredoka", 500)),
                              ("Romanian line in Open Sans", "Îngrijire naturală, ș și ț", Spec("Open Sans", 600)),
                              ("Hebrew line in Montserrat", "שמן גוף", Spec("Montserrat", 600))):
        try:
            lib.require(text, spec, label)
            out[label] = "passes"
        except Exception as e:  # noqa: BLE001
            out[label] = str(e)
    lk = sorted(LARKEN.glob("Larken-Regular.otf"))
    if lk:
        brand = Library({"Larken": {"files": {"400": str(lk[0])}, "licence": "font:Larken"}})
        try:
            brand.require("Îngrijire naturală, ș și ț", Spec("Larken", 400), "Romanian line in Larken (brand font loaded from its path, not bundled)")
            out["Romanian line in Larken"] = "passes"
        except Exception as e:  # noqa: BLE001
            out["Romanian line in Larken"] = str(e)
        out["Larken coverage (cmap)"] = {k: "".join(v) or "all" for k, v in coverage(str(lk[0])).items()}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prep":
        prep()
    elif cmd == "run":
        run_code(sys.argv[2])
    elif cmd == "glyphs":
        print(json.dumps(glyph_checks(), indent=1, ensure_ascii=False))
    elif cmd == "report":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from p9_report import report

        report(STAGE)
    else:
        raise SystemExit(__doc__)
