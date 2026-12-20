"""P8.3 gate round 2 (type motion): the items Ravindra sent back in round 1, rebuilt to his picks and comments
(~/Claude code/motion_research/P8_3_REVIEW1_DECISIONS.md). Same layout as round 1 (A / B / C per item, contact sheets,
1440 px wide), staged in ~/Claude code/luigi_p83_gate_r2.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p83_cache .venv/bin/python scripts/p8_3_gate_r2.py run [item ...]
    PYTHONPATH=. .venv/bin/python scripts/p8_3_gate_r2.py report

Round 2 changes the gate itself in two ways:
- No stepping footage under moving type (the round 1 jitter): every plate renders at its own cadence (50 fps to 25,
  24 stays 24) and a candidate whose frames repeat is rejected.
- Footage (Ravindra, 26 Nov 2026: no more repeats of the same clips): every item's plate is a seeded random pick from
  the footage library (scripts/p8_3_footage.py: the Luigi registry plus NOVA b-roll folders on OneDrive), suited to the
  effect, no clip twice in the gate; seeds, clip paths and windows are in items.json under `footage`.
- Solaaya is a body booster (thenovaexperience.com): round 1's "hair ritual" copy is corrected.
Larken (NOVA's brand serif) appears only in R&D renders: its video licence update is pending (licences.json `agreement`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

STAGE = Path(os.environ.get("LUIGI_P83_STAGE") or Path.home() / "Claude code/luigi_p83_gate_r2b")
os.environ["LUIGI_P83_STAGE"] = str(STAGE)
sys.path.insert(0, str(Path(__file__).parent))

import p8_3_footage as FT  # noqa: E402  (seeded picks from the footage registry)
import p8_3_gate as R1  # noqa: E402  (shares plates, sheets and helpers; STAGE set above)

from luigi.edit.videoio import decode  # noqa: E402
from luigi.media import ffmpeg  # noqa: E402
from luigi.safety import media_arg  # noqa: E402

GOLDEN = R1.GOLDEN
OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
LARKEN = OD / "Download/Larken-Regular.otf"
CUTOUT = R1.CUTOUT
SIZES = R1.SIZES
CREAM, INK, GOLD = R1.CREAM, R1.INK, R1.GOLD
SHADOW = {"alpha": 0.32, "blur": 34}
EXAMPLE = R1.EXAMPLE
BRAND = {"Larken": {"files": {"400": str(LARKEN)}, "licence": "font:Larken"}}


_PICKS: dict = {}


def picks() -> dict:
    if not _PICKS:
        fixed = STAGE / "picks.json"
        if os.environ.get("LUIGI_P83_PICKS_FIXED") and fixed.is_file():
            _PICKS.update(json.loads(fixed.read_text(encoding="utf-8")))  # round 3: the picks are written by hand, not by the plan
        else:
            _PICKS.update(FT.pick_all(STAGE))
    return _PICKS


def plate(name: str) -> Path:
    """Round 2 plates at their own cadence: `pick:<item>:<slot>` is that item's seeded pick from the footage library
    (a freeze frame for the callout still), cut at the clip's own rate."""
    if name.startswith("pick:"):
        _, item, slot = name.split(":")
        p = picks()[item][slot]
        out = STAGE / "plates" / f"{item}_{slot}.mp4"
        return FT.freeze(p, out, 5.0) if slot == "still" else FT.cut(p, out)
    out = STAGE / "plates" / f"{name}.mp4"
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-an"]
    if name == "pack_still":
        # a still of the pack shot at its sharpest, framed as round 1 (the source's push-in steps at 12 fps)
        png = STAGE / "plates" / "pack_still.png"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", "0.5", "-i", media_arg(GOLDEN / "full_shot_6b_5fe4e6.mp4"), "-frames:v", "1", media_arg(png)])
        ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-t", "5.4", "-i", media_arg(png), *enc, media_arg(out)])
    elif name == "pump":
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(GOLDEN / "pump_macro.mp4"), "-vf", "fps=25", *enc, media_arg(out)])
    elif name == "oil":
        vf = "[0:v]trim=0:2.8,setpts=PTS-STARTPTS,split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0,fps=24[v]"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(GOLDEN / "tex_k_11_759904.mp4"), "-filter_complex", vf, "-map", "[v]", "-r", "24", *enc,
                    media_arg(out)])
    elif name == "pack_moving":
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(GOLDEN / "full_shot_6b_5fe4e6.mp4"), *enc, media_arg(out)])
    else:
        raise KeyError(name)
    return out


DUR = {"pack_still": 5.0, "pump": 4.2, "oil": 5.4, "pack_moving": 5.0}


def dur(name: str) -> float:
    if name.startswith("pick:"):
        _, item, slot = name.split(":")
        return 5.0 if slot == "still" else round(min(5.0, picks()[item][slot]["length"]) - 0.05, 2)
    return DUR[name]


def pk(item: str, slot: str = "plate") -> str:
    return f"pick:{item}:{slot}"


# ------------------------------------------------------------------------------------------------ items
def premium(variant: str, aspect: str) -> dict:
    fam, size, mode = {"A": ("Newsreader", 0.05, "client"), "B": ("Newsreader", 0.06, "client"), "C": ("Larken", 0.056, "rd")}[variant]
    y = 0.3 if aspect == "9:16" else 0.2
    mw = 0.64 if aspect == "9:16" else 0.86  # 9:16: the action rail leaves 65% of the width for centred type
    # 9:16 sits over a light wall (ink); 4:5 over warm skin close-ups (cream with a soft shadow)
    col, sh = (INK, None) if aspect == "9:16" else (CREAM, SHADOW)
    els = [{"kind": "text", "id": "line", "text": "Made for slow mornings", "family": fam, "weight": 400, "size": size, "at": [0.5, y], "anchor": "bottom",
            "max_width": mw, "color": col, "shadow": sh, "entrance": "mask_rise", "exit": "focus_out", "in": 0.35, "out": 4.4},
           {"kind": "text", "id": "sub", "text": "Your daily Botanical ritual", "family": "Open Sans", "weight": 600, "size": size * 0.42, "anchor": "top",
            "at": [0.5, y + 0.022], "color": col, "shadow": sh, "entrance": "mask_rise", "exit": "focus_out", "in": 0.95, "out": 4.4}]
    return {"plate": pk(f"p83r2_premium_{'9x16' if aspect == '9:16' else '4x5'}"), "register": "calm", "elements": els, "mode": mode,
            "fonts": BRAND if fam == "Larken" else {}}


def path_offer(v: str) -> dict:
    if v == "A":
        els = [{"kind": "path", "id": "t1", "text": "BLACK FRIDAY • 25% OFF", "mode": "ticker", "speed": 0.2, "kick": 0.45, "size": 0.032,
                "shape": {"shape": "band", "y": 0.63, "angle": -8}, "ribbon": {"color": GOLD, "height": 2.7, "edge": {"color": "#111111", "width": 3}},
                "color": "#111111", "entrance": "draw", "exit": "retract", "in": 0.2},
               {"kind": "path", "id": "t2", "text": "FREE MINI WITH EVERY ORDER", "mode": "ticker", "speed": 0.16, "kick": 0.4, "size": 0.026,
                "shape": {"shape": "band", "y": 0.71, "angle": 6}, "ribbon": {"color": "#111111", "height": 2.7}, "color": "#FFFFFF", "direction": "forward",
                "entrance": "draw", "exit": "retract", "in": 0.55, "z": -1}]
    elif v == "B":
        els = [{"kind": "path", "id": "ring", "text": "FREE GIFT • FREE GIFT • FREE GIFT", "mode": "rotate", "spin": 22, "size": 0.025, "copies": 1,
                "shape": {"shape": "circle", "c": [0.66, 0.3], "r": 0.17, "start": -90}, "ribbon": {"color": "#111111", "height": 2.7},
                "color": GOLD, "entrance": "draw", "entrance_dur": 0.9, "exit": "fade", "in": 0.2},
               {"kind": "text", "id": "with", "text": "with every order", "family": "Montserrat", "weight": 800, "size": 0.026, "at": [0.66, 0.3],
                "color": "#FFFFFF", "shadow": SHADOW, "entrance": "word_rise", "in": 1.35}]
    else:
        els = [{"kind": "path", "id": "wave", "text": "GIFT SEASON • 25% OFF EVERYTHING", "mode": "ticker", "speed": 0.15, "kick": 0.35, "size": 0.028,
                "shape": {"shape": "wave", "y": 0.66, "amp": 0.03, "waves": 0.9, "drift": 0.18},
                "ribbon": {"color": "#FFF3DC", "height": 2.7, "edge": {"color": "#B8862F", "width": 3}},
                "color": "#3A230F", "entrance": "draw", "entrance_dur": 0.8, "exit": "retract", "in": 0.2}]
    return {"plate": pk("p83r2_path_offer_9x16"), "register": "standard", "elements": els}


def path_he(v: str) -> dict:
    he = {"family": "Assistant", "weight": 800}
    if v == "A":
        els = [{"kind": "path", "id": "t1", "text": "בלאק פריידי • 25% הנחה", **he, "mode": "ticker", "speed": 0.2, "kick": 0.45, "size": 0.032,
                "shape": {"shape": "band", "y": 0.66, "angle": -6}, "ribbon": {"color": GOLD, "height": 2.7, "edge": {"color": "#111111", "width": 3}},
                "color": "#111111", "entrance": "draw", "exit": "retract", "in": 0.2}]
    elif v == "B":
        els = [{"kind": "path", "id": "ring", "text": "מתנה בכל הזמנה • מתנה בכל הזמנה", **he, "mode": "rotate", "spin": 22, "size": 0.025, "copies": 1,
                "shape": {"shape": "circle", "c": [0.68, 0.3], "r": 0.2}, "ribbon": {"color": "#111111", "height": 2.7}, "color": GOLD,
                "entrance": "draw", "entrance_dur": 0.9, "in": 0.2}]
    else:
        els = [{"kind": "path", "id": "arc", "text": "מבצע בלאק פריידי", **he, "mode": "static", "size": 0.045,
                "shape": {"shape": "arc", "c": [0.5, 0.56], "r": 0.38, "start": -145, "sweep": 110}, "color": INK, "baseline": "on",
                "entrance": "sweep", "entrance_dur": 1.0, "in": 0.3},
               {"kind": "text", "id": "sub", "text": "25% הנחה ומתנה בכל הזמנה", **he, "size": 0.026, "at": [0.5, 0.88], "color": INK,
                "entrance": "word_rise", "in": 1.2}]
    return {"plate": pk("p83r2_path_he_4x5"), "register": "standard", "elements": els}


def matte(v: str) -> dict:
    if v == "A":
        els = [{"kind": "matte", "id": "word", "text": "PURE\nRITUAL", "family": "Playfair Display", "weight": 900, "mode": "window", "bg": "#F3EDE4",
                "size": 0.1, "line_height": 0.95, "at": [0.5, 0.44], "entrance": "mask_rise",
                "fill_tracks": {"scale": [{"t": 0, "v": 1.18}, {"t": 5, "v": 1.0, "ease": "out_quint"}]}, "in": 0.2},
               {"kind": "text", "id": "cap", "text": "An Botanical body ritual", "family": "Open Sans", "weight": 600, "size": 0.022,
                "at": [0.5, 0.62], "color": INK, "entrance": "letter_fade", "in": 1.2, "z": 1}]
        return {"plate": pk("p83r2_matte_9x16", "fill"), "fill": pk("p83r2_matte_9x16", "fill"), "register": "calm", "elements": els}
    if v == "B":
        els = [{"kind": "matte", "id": "card", "text": "PURE\nOIL", "family": "Montserrat", "weight": 900, "mode": "knockout", "bg": "#1E3B2F",
                "size": 0.12, "line_height": 0.95, "at": [0.5, 0.45], "entrance": "letter_fade",
                "tracks": {"opacity": [{"t": 4.2, "v": 1}, {"t": 5.0, "v": 0, "ease": "in_cubic"}]}, "in": 0.0}]
        return {"plate": pk("p83r2_matte_9x16", "fill"), "register": "calm", "elements": els}
    els = [{"kind": "matte", "id": "zoom", "text": "PURE", "family": "Playfair Display", "weight": 900, "mode": "zoom", "bg": "#F3EDE4", "size": 0.2,
            "at": [0.5, 0.5], "pivot": [0.5, 0.5], "entrance": "mask_rise", "zoom": {"start": 1.9, "dur": 1.1, "to": 45}, "in": 0.2}]
    return {"plate": pk("p83r2_matte_9x16", "fill"), "fill": pk("p83r2_matte_9x16", "fill"), "register": "standard", "elements": els}


def matte_faces(v: str) -> dict:
    fam, wt, mode, size = {"A": ("Playfair Display", 900, "client", 0.135), "B": ("Montserrat", 900, "client", 0.12), "C": ("Larken", 400, "rd", 0.15)}[v]
    els = [{"kind": "matte", "id": "word", "text": "GLOW", "family": fam, "weight": wt, "mode": "window", "bg": "#F3EDE4", "size": size,
            "at": [0.5, 0.45], "entrance": "mask_rise", "fill_tracks": {"scale": [{"t": 0, "v": 1.18}, {"t": 5, "v": 1.0, "ease": "out_quint"}]}, "in": 0.2}]
    return {"plate": pk("p83r2_matte_faces_9x16", "fill"), "fill": pk("p83r2_matte_faces_9x16", "fill"), "register": "calm", "elements": els, "mode": mode,
            "fonts": BRAND if fam == "Larken" else {}}


def callouts(v: str) -> dict:
    # anchors placed by eye on the freeze frame (a woman raising her arm after the shower): the upper arm, then the
    # crook of the arm; labels in ink over the white tiles, one callout at a time
    els = [{"kind": "callout", "id": "arm", "anchor": [0.7, 0.43], "label": "Massage into upper arms", "style": "line", "side": "left", "in": 0.4,
            "out": 2.5, "elbow": [0.06, -0.2], "size": 0.026, "color": INK},
           {"kind": "callout", "id": "soak", "anchor": [0.6, 0.38], "label": "Let it soak in", "sub": "one minute, then dress", "style": "line",
            "side": "left", "in": 2.6, "elbow": [0.08, -0.18], "size": 0.026, "sub_size": 0.018, "color": INK}]
    return {"plate": pk("p83r2_callout_9x16", "still" if v == "A" else "moving"), "register": "standard", "elements": els}


def handdrawn(v: str) -> dict:
    els = [{"kind": "text", "id": "h", "text": "5 drops. Every night.", "family": "Montserrat", "weight": 800, "size": 0.034, "at": [0.5, 0.19],
            "max_width": 0.8, "color": "#FFFFFF", "shadow": SHADOW, "entrance": "word_rise", "in": 0.2, "z": 1},
           {"kind": "draw", "shape": "circle", "around": {"id": "h", "words": [2, 3], "pad": 0.3}, "texture": "pen", "color": "#FFFFFF", "width": 9,
            "passes": 2, "in": 0.9, "dur": 0.65, "z": 2},
           {"kind": "draw", "shape": "underline", "around": {"id": "h", "words": [0, 1], "pad": 0.1}, "texture": "pen", "color": "#FFFFFF", "width": 9,
            "in": 1.55, "dur": 0.4, "z": 2},
           {"kind": "draw", "shape": "arrow", "from": [0.74, 0.3], "to": [0.62, 0.42], "bend": 0.3, "texture": "pen", "color": "#FFFFFF", "width": 9,
            "in": 2.0, "dur": 0.5, "label": "warm it first", "label_at": [0.62, 0.265], "label_size": 0.05, "z": 2}]
    return {"plate": pk("p83r2_handdrawn_9x16"), "register": "standard", "elements": els}


def data(v: str, lang: str = "en") -> dict:
    L = {"en": {"src": EXAMPLE, "c_label": "said their skin felt softer", "r_label": "would buy again", "o_label": "five-star reviews"},
         "cs": {"src": "Ilustrační údaj pro tuto kontrolu, nejde o tvrzení značky", "c_label": "uvedlo jemnější pokožku", "r_label": "by si koupilo znovu",
                "o_label": "pětihvězdičkových recenzí", "bars": [("1. týden", 21), ("2. týden", 38), ("4. týden", 64)]},
         "pl": {"src": "Przykładowe dane do tego przeglądu, nie deklaracja marki", "c_label": "zauważyło gładszą skórę", "r_label": "kupiłoby ponownie",
                "o_label": "opinii z pięcioma gwiazdkami"}}[lang]
    # round 1: colours change per element; each variant shows another palette
    pal = {"A": ("#22160C", "#22160C"), "B": ("#173A2C", "#173A2C"), "C": ("#22160C", "#C2611F")}[v]
    col, accent = pal
    if v == "A":
        els = [{"kind": "counter", "id": "n", "to": 87, "suffix": "%", "locale": lang, "mode": "count", "size": 0.09, "at": [0.5, 0.35], "color": col,
                "label": L["c_label"], "label_color": col, "source": L["src"], "source_color": col, "in": 0.3, "appear": "blur"}]
    elif v == "B":
        els = [{"kind": "counter", "id": "n", "to": 12400, "locale": lang, "mode": "roll", "dur": 1.8, "size": 0.075, "at": [0.5, 0.35], "color": col,
                "label": L["o_label"], "label_color": col, "source": L["src"], "source_color": col, "in": 0.3}]
    elif lang == "cs" and v == "C":
        els = [{"kind": "bars", "id": "b", "items": [{"label": a, "value": b, "hi": i == 2} for i, (a, b) in enumerate(L["bars"])], "suffix": "%",
                "locale": lang, "box": [0.12, 0.24, 0.76, 0.34], "color": col, "bar_color": col, "hi_color": accent, "label_color": col, "num_color": col,
                "size": 0.024, "source": L["src"], "source_color": col, "in": 0.3}]
    else:
        els = [{"kind": "ring", "id": "r", "value": 0.92, "locale": lang, "at": [0.5, 0.33], "radius": 0.19, "thickness": 0.05, "size": 0.055,
                "color": col, "ring_color": accent, "track_color": col, "label": L["r_label"], "label_color": col, "source": L["src"], "source_color": col,
                "in": 0.3}]
    return {"plate": pk("p83r2_data_9x16" if lang == "en" else "p83r2_data_cee_4x5"), "register": "standard", "elements": els}


def ui(v: str) -> dict:
    if v == "A":
        els = [{"kind": "ui", "id": "phone", "screen": "review", "at": [0.5, 0.5], "width": 0.62, "scroll": True, "in": 0.1, "accent": "#2F6F5E",
                "data": {"rating": 4.8, "count": 12400, "each": 0.5, "reviews": [
                    {"name": "Maya R.", "stars": 5, "title": "My new after-shower ritual", "text": "Soaks in fast, never greasy, and my skin feels soft all day. The scent is light and warm."},
                    {"name": "Jen K.", "stars": 5, "title": "Worth every drop", "text": "I warm a few drops in my palms after the shower. Love the pump."},
                    {"name": "Priya S.", "stars": 4, "title": "Lovely gift too", "text": "Bought one for my mum as well. The box is beautiful."},
                    {"name": "Dana L.", "stars": 5, "title": "Glowing skin", "text": "My legs and arms look smoother after two weeks of using it every night."}]}}]
        return {"plate": pk("p83r2_ui_9x16"), "register": "standard", "elements": els}
    if v == "B":
        els = [{"kind": "ui", "id": "phone", "screen": "checkout", "at": [0.5, 0.5], "width": 0.62, "tap": 3.0, "in": 0.1,
                "data": {"store": "The Nova Experience", "product": "Solaaya Black Lentil Body Booster", "variant": "100 ml", "price": 45,
                         "gift": "Mirasadi mini", "code": "BFCM25", "off": 0.25, "currency": "$", "image": "i1"}}]
        return {"plate": pk("p83r2_ui_9x16"), "register": "standard", "elements": els, "images": {"i1": str(CUTOUT)}}
    els = [{"kind": "ui", "id": "lock", "screen": "notification", "at": [0.5, 0.5], "width": 0.62, "in": 0.1, "accent": "#2F6F5E",
            "data": {"wallpaper": "i2", "each": 0.9, "items": [
                {"app": "VYORA", "title": "Your order is on its way 🎁", "body": "Solaaya Black Lentil Body Booster + a free Mirasadi mini"},
                {"app": "VYORA", "title": "Arriving today", "body": "Your parcel is out for delivery"},
                {"app": "VYORA", "title": "Ritual reminder", "body": "Tonight: warm 5 drops between your palms"}]}}]
    return {"plate": pk("p83r2_ui_9x16"), "register": "standard", "elements": els, "images": {"i2": str(STAGE / "plates" / "ui_wallpaper.png")}}


ITEMS = [
    ("p83r2_premium_9x16", "Premium entrance: mask rise, larger type", "9:16",
     "Round 1 pick B (mask rise), now larger, with the second line in sentence case. The serif is Newsreader (OFL), the stand-in for NOVA's Larken; the second line is Open Sans. C shows Larken itself (R&D only: its video licence update is pending).",
     {"A": ("Newsreader at 5% of the width", lambda: premium("A", "9:16")), "B": ("Newsreader at 6% of the width", lambda: premium("B", "9:16")),
      "C": ("Larken (R&D only, licence pending)", lambda: premium("C", "9:16"))}, [0.5, 1.0, 1.6, 2.6, 3.9]),
    ("p83r2_premium_4x5", "Premium entrance in 4:5: mask rise, larger type", "4:5", "The same three in 4:5.",
     {"A": ("Newsreader at 5% of the width", lambda: premium("A", "4:5")), "B": ("Newsreader at 6% of the width", lambda: premium("B", "4:5")),
      "C": ("Larken (R&D only, licence pending)", lambda: premium("C", "4:5"))}, [0.5, 1.0, 1.6, 2.6, 3.9]),
    ("p83r2_path_offer_9x16", "Text on path: offer and gift, smooth", "9:16",
     "All three kept. The jitter is gone (the round 1 plate moved only every other frame, so the type slid over a stuttering push-in; type now runs over footage at its own cadence). Wider bands, slower text; the gift ring draws first and then turns, and its line now sits under it and arrives after it; the wave moves like cloth and is shaded.",
     {"A": ("tape tickers: wider, slower", lambda: path_offer("A")), "B": ("gift ring: draws, then turns; line under it", lambda: path_offer("B")),
      "C": ("cloth wave ribbon", lambda: path_offer("C"))}, [0.4, 1.0, 1.8, 3.0, 4.6]),
    ("p83r2_path_he_4x5", "Text on path in Hebrew: Black Friday offer", "4:5",
     "The same fixes, on an Israeli Black Friday offer over the Vyora Hebrew Mirasadi and Madra film (the Rosh Hashanah film was the wrong context). Wording for a native read: Black Friday, 25% off; a gift with every order.",
     {"A": ("Hebrew tape ticker: Black Friday, 25% off", lambda: path_he("A")), "B": ("Hebrew gift ring: a gift with every order", lambda: path_he("B")),
      "C": ("Hebrew arc: Black Friday sale, with the offer line", lambda: path_he("C"))}, [0.4, 1.0, 1.8, 3.0, 4.6]),
    ("p83r2_matte_9x16", "Type as image: heavier faces, calmer footage", "9:16",
     "All three kept. Heavier faces (Playfair Display Black, a bold serif; Montserrat Black), and every plate is calm footage from the library. The typeface is a parameter (family, weight) on every element.",
     {"A": ("window: PURE RITUAL in Playfair Display Black", lambda: matte("A")), "B": ("knockout: PURE OIL in Montserrat Black over calm footage", lambda: matte("B")),
      "C": ("zoom-through: PURE in Playfair Display Black", lambda: matte("C"))}, [0.4, 1.0, 1.9, 2.6, 3.4]),
    ("p83r2_matte_faces_9x16", "Type as image: choose the face", "9:16",
     "The same window in three faces, to show the typeface is yours to change. Larken is R&D only until its video licence is confirmed.",
     {"A": ("Playfair Display Black (OFL)", lambda: matte_faces("A")), "B": ("Montserrat Black (OFL)", lambda: matte_faces("B")),
      "C": ("Larken Regular (R&D only, licence pending; only the regular weight is on file)", lambda: matte_faces("C"))}, [0.4, 1.0, 1.9, 3.0, 4.6]),
    ("p83r2_callout_9x16", "Callouts: line, on still parts only", "9:16",
     "Round 1 pick A (line). Callouts now belong on still parts: the engine measures how far the picture under each anchor moves and fails the render past 1.5% of the width (or warns, or follows keyed anchor tracks). A is on a freeze frame of a steady moment, one callout at a time; B is the same callouts on live handheld footage, which the engine now flags (qc fails).",
     {"A": ("line callouts on a freeze frame", lambda: callouts("A")), "B": ("the guard: same callouts on moving footage, flagged", lambda: callouts("B"))},
     [0.5, 1.0, 1.6, 2.4, 4.6]),
    ("p83r2_handdrawn_9x16", "Hand drawn: pen, larger handwriting", "9:16", "Round 1 pick B (pen), with the handwritten note set larger.",
     {"B": ("pen, larger note", lambda: handdrawn("B"))}, [0.6, 1.2, 1.8, 2.5, 3.9]),
    ("p83r2_data_9x16", "Data motion: blur-in, spacing, colours", "9:16",
     "All three kept. The number now arrives smoothly out of a soft blur; the ring is wider with clear space to its label; every colour is a parameter (each variant shows another palette). Example figures, labelled on screen.",
     {"A": ("count up with blur-in (brown)", lambda: data("A")), "B": ("slot roll (deep green)", lambda: data("B")),
      "C": ("wider ring, clear spacing (orange ring)", lambda: data("C"))}, [0.3, 0.6, 1.0, 2.0, 3.2]),
    ("p83r2_data_cee_4x5", "Data motion in Czech and Polish", "4:5", "The same changes in Czech and Polish (wording for a native read).",
     {"A": ("Czech count with blur-in: 87 %", lambda: data("A", "cs")), "B": ("Polish ring: 92%", lambda: data("C", "pl")),
      "C": ("Czech bars, spacing fixed", lambda: data("C", "cs"))}, [0.3, 0.6, 1.0, 2.0, 3.2]),
    ("p83r2_ui_9x16", "UI mockups rebuilt from real screens", "9:16",
     "Rebuilt from real references: NOVA's own review widget (beige panel, italic serif heading, orange stars, quoted titles) in a mobile browser, the standard Shopify mobile checkout (order summary with quantity badges, discount code typed and applied as a tag, Total in USD, Pay now, thank-you), and a phone lock screen with stacked order notifications. Generic phone, no device or app trademarks.",
     {"A": ("NOVA review widget in a mobile browser, then a scroll", lambda: ui("A")), "B": ("Shopify-style checkout: gift, code, total, pay", lambda: ui("B")),
      "C": ("lock screen with stacked order notifications", lambda: ui("C"))}, [0.6, 1.6, 2.6, 3.6, 4.6]),
]


def render_variant(id_: str, aspect: str, key: str, label: str, job: dict) -> dict:
    from luigi.edit import run

    w, h = SIZES[aspect]
    inputs = {"plate": str(plate(job["plate"]))}
    if job.get("fill"):
        inputs["fill"] = str(plate(job["fill"]))
    for k, v in (job.get("images") or {}).items():
        inputs[k] = v
    t0 = time.time()
    params = {"width": w, "height": h, "fps": 0, "duration": dur(job["plate"]), "register": job["register"], "elements": job["elements"]}
    if job.get("fonts"):
        params["fonts"] = job["fonts"]
    params.update(job.get("params") or {})  # round 4: keep_clear and the like
    r = run("typemotion", inputs, params, mode=job.get("mode", "client"), force=bool(os.environ.get("LUIGI_P83_FORCE")))
    d = STAGE / "items" / id_
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{id_}_{key}.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(r.files["preview"]), "-c", "copy", "-movflags", "+faststart", media_arg(dst)])
    return {"key": key, "label": label, "file": str(dst.relative_to(STAGE)), "seconds": round(time.time() - t0, 1), "qc": r.qc, "licence": r.licence,
            "metrics": {k: r.metrics.get(k) for k in ("frames", "fps", "blurred_frames", "fonts", "claims", "claim_review", "safe_ok", "placement",
                                                      "plate_repeat_share", "register", "keep_clear_ok")}}


def sheet(vids, times, w, h, out, title):
    fps = 30
    tw = 220
    th = round(tw * h / w)
    from PIL import Image, ImageDraw

    rows = []
    for _lab, v in vids.items():
        fr = decode(v, w // 4, h // 4, fps, "rgb24")
        rows.append([fr[min(len(fr) - 1, int(round(t * fps)))] for t in times])
    gap, top, left = 6, 44, 34
    im = Image.new("RGB", (left + len(times) * (tw + gap), top + len(rows) * (th + gap)), (18, 18, 20))
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill=(235, 235, 235))
    for c, t in enumerate(times):
        d.text((left + c * (tw + gap) + 4, 26), f"{t:.2f} s", fill=(170, 170, 170))
    for r, (lab, row) in enumerate(zip(vids, rows, strict=True)):
        d.text((10, top + r * (th + gap) + th // 2), lab, fill=(240, 150, 80))
        for c, f in enumerate(row):
            im.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), (left + c * (tw + gap), top + r * (th + gap)))
    im.save(out, quality=90)
    return out


def run_all(only: list[str]) -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    P = picks()
    for item, slots in [(k, v) for k, v in P.items() if not k.startswith("_")]:
        for slot in slots:
            plate(f"pick:{item}:{slot}")
    wp = STAGE / "plates" / "ui_wallpaper.png"
    if not wp.is_file():
        u = P["p83r2_ui_9x16"]["plate"]
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{u['start'] + 0.5:.3f}", "-i", media_arg(Path(u["path"])), "-frames:v", "1", "-vf", "scale=1080:-2",
                    media_arg(wp)])
    path = STAGE / "items.json"
    items = {i["id"]: i for i in json.loads(path.read_text(encoding="utf-8"))} if path.is_file() else {}
    todo = [it for it in ITEMS if not only or it[0] in only]
    done: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("LUIGI_P83_WORKERS", "6"))) as ex:
        jobs = [ex.submit(render_variant, id_, aspect, k, label, fn()) for id_, _t, aspect, _w, variants, _ts in todo for k, (label, fn) in variants.items()]
        for f in as_completed(jobs):
            try:
                v = f.result()
            except Exception:  # noqa: BLE001 - report every failure, keep the rest
                traceback.print_exc()
                continue
            iid = Path(v["file"]).parent.name
            done.setdefault(iid, {})[v["key"]] = v
            print(iid, v["key"], v["seconds"], "s", v["metrics"]["fps"], "fps", "qc ok" if v["qc"]["ok"] else "qc FAIL", v["qc"]["notes"], flush=True)
    for id_, title, aspect, what, variants, times in todo:
        got = done.get(id_, {})
        if len(got) != len(variants):
            print("missing variants for", id_, sorted(got))
            continue
        w, h = SIZES[aspect]
        vids = {k: STAGE / got[k]["file"] for k in sorted(got)}
        sh = sheet(vids, times, w, h, STAGE / "items" / id_ / f"{id_}_sheet.jpg", f"{title} ({aspect}, {w} x {h}): rows {', '.join(sorted(got))}")
        items[id_] = {"id": id_, "title": title, "aspect": aspect, "size": [w, h], "what": what, "sheet": str(sh.relative_to(STAGE)),
                      "variants": {k: {"label": got[k]["label"], "file": got[k]["file"]} for k in sorted(got)},
                      "qc": {k: got[k]["qc"] for k in sorted(got)}, "metrics": {k: got[k]["metrics"] for k in sorted(got)},
                      "licence": {k: got[k]["licence"] for k in sorted(got)},
                      "footage": {slot: {k: v for k, v in pp.items() if k != "candidates_tried"} | {"candidates_tried": pp.get("candidates_tried")}
                                  for slot, pp in P.get(id_, {}).items()}}
        (STAGE / "items" / id_ / "metrics.json").write_text(json.dumps(items[id_], indent=1, ensure_ascii=False), encoding="utf-8")
    order = [i[0] for i in ITEMS]
    out = sorted(items.values(), key=lambda i: order.index(i["id"]) if i["id"] in order else 99)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    lines = ["# Luigi editing engine P8.3 (type motion): gate pack, round 2", "",
             "26 Nov 2026. Branch claude/p8-3-type-motion-b7f834, PR #16 (not merged). Only the items sent back in round 1, rebuilt to the picks and",
             "comments in ~/Claude code/motion_research/P8_3_REVIEW1_DECISIONS.md. Per-letter system and variable font were kept as they are.", "",
             "Renders are 1440 px wide (9:16 1440 x 2560, 4:5 1440 x 1800), H.264 previews of the typemotion overlay over its plate, each at the",
             "plate's own cadence (the pump macro, shot at 50 fps, at 25; the oil texture at 24; stills at 30).", "",
             "## What the jitter was", "",
             "Not the type: measured on the round 1 overlay, the tape text moved exactly 16 px every frame at 1440. The Solaaya pack shot is a",
             "24 fps file whose camera push moves only every other frame (12 fps motion); converted to the gate's 30 fps it changed on 2 frames of",
             "every 5, so smooth type slid over a stepping picture. The Rosh Hashanah film (24 fps forced to 30) repeated every 4th frame. Fixes:",
             "the engine renders at the plate's own cadence by default (50 to 25, 60 to 30), notes any plate that repeats frames under moving type,",
             "and keeps glyphs on a moving wave anchored to the frame's centre (a reshaping wave used to push letters back and forth).", "",
             "## Footage", "",
             "Every item's plate is a seeded random pick from the footage library (the Luigi registry and NOVA b-roll on OneDrive), suited to the",
             "effect: calm and face-free inside type and behind numbers, a steady product moment (frozen) under callouts, no faces where the type",
             "sits, the Israeli Hebrew films for the Hebrew offer; no clip twice in the gate and none of round 1's clips. Seeds, source paths,",
             "windows and measurements per item are in items.json (`footage`); scripts/p8_3_footage.py makes the picks.", "",
             "## Typeface", "",
             "Premium entrance: Newsreader (OFL serif, the stand-in for NOVA's Larken), second line Open Sans. Larken renders are R&D only until",
             "its video licence update lands; only Larken Regular is on file (OneDrive Download/Larken-Regular.otf).", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            q = it.get("qc", {}).get(k, {})
            note = "" if q.get("ok", True) else f" (qc fails: {'; '.join(n for n in q.get('notes', []) if 'claim_review' not in n)})"
            rd = " (R&D only)" if "R&D" in (it.get("licence", {}).get(k) or "") else ""
            lines.append(f"- {k}: {v['label']}{rd}: `{v['file']}`{note}")
        lines.append("")
    (STAGE / "README.md").write_text("\n".join(lines), encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for f in sorted(STAGE.rglob("*")):
        rel = f.relative_to(STAGE)
        if f.is_file() and f.name != "MANIFEST.tsv" and not f.name.startswith(".") and rel.parts[0] not in ("review", "plates"):
            rows.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}")
    (STAGE / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(len(rows) - 1, "files in the manifest")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "run":
        run_all(sys.argv[2:])
    else:
        {"report": report}[what]()
