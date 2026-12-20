"""P8.3 gate (type motion): every Build-now type pick on NOVA's own footage at 1440 px wide (9:16 1440 x 2560, 4:5
1440 x 1800), each item as A / B / C variants with a contact sheet, staged on this machine's disk.

    PYTHONPATH=. LUIGI_CACHE=~/Claude\\ code/luigi_p83_cache .venv/bin/python scripts/p8_3_gate.py run [item ...]
    PYTHONPATH=. .venv/bin/python scripts/p8_3_gate.py report     # README, items.json order, MANIFEST (path, size, sha256)

Stage: LUIGI_P83_STAGE (default ~/Claude code/luigi_p83_gate). No paid calls. Footage: the Solaaya own shoot (SM
Studio: pack shot, pump macro, application split), the Mirasadi oil texture and the Rosh Hashanah film (own
production); the Solaaya cut-out from the mini free gift statics. Sources are 1080 wide: footage is scaled up (Lanczos), every glyph, stroke and card is drawn at
1440. Numbers on data items are example figures for the review, labelled so on screen; they are not brand claims.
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

from PIL import Image, ImageDraw

from luigi.edit.videoio import decode
from luigi.media import ffmpeg
from luigi.safety import media_arg

STAGE = Path(os.environ.get("LUIGI_P83_STAGE") or Path.home() / "Claude code/luigi_p83_gate")
GOLDEN = Path(os.environ.get("LUIGI_GOLDEN") or Path.home() / "Claude code/luigi_golden")
CUTOUT = Path.home() / "Claude code/mini_free_gift_24Nov26/cut/solaaya.png"
SIZES = {"9:16": (1440, 2560), "4:5": (1440, 1800)}
TAG = {"9:16": "9x16", "4:5": "4x5"}
FPS = 30
CREAM, INK, GOLD = "#FFF8EE", "#22160C", "#F2C94C"
EXAMPLE = "Example figure for this review, not a brand claim"
SHADOW = {"alpha": 0.32, "blur": 34}

PLATES = {  # name: (source, start, duration, boomerang)
    "pump": ("pump_macro.mp4", 0.0, 4.2, False),
    "pack": ("full_shot_6b_5fe4e6.mp4", 0.0, 5.3, False),
    "split": ("application_split.mp4", 0.0, 4.6, False),
    "rosh": ("solaaya_rosh_hashannah_video_bal_mirasa_1e64e1.mp4", 0.0, 4.2, False),
    "oil": ("tex_k_11_759904.mp4", 0.0, 2.8, True),
}


def plate(name: str) -> Path:
    src, ss, dur, boom = PLATES[name]
    out = STAGE / "plates" / f"{name}.mp4"
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    if boom:
        vf = f"[0:v]trim=0:{dur},setpts=PTS-STARTPTS,fps={FPS},split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(GOLDEN / src), "-filter_complex", vf, "-map", "[v]", "-c:v", "libx264", "-crf", "12",
                    "-pix_fmt", "yuv420p", "-an", media_arg(out)])
    else:
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", media_arg(GOLDEN / src), "-vf", f"fps={FPS}",
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-an", media_arg(out)])
    return out


# ------------------------------------------------------------------------------------------------ items
def premium(entrance: str, aspect: str) -> dict:
    if aspect == "9:16":
        els = [{"kind": "text", "id": "line", "text": "Made for slow mornings", "family": "Newsreader", "weight": 400, "size": 0.036, "at": [0.5, 0.27],
                "max_width": 0.74, "color": CREAM, "shadow": SHADOW, "entrance": entrance, "exit": "focus_out", "in": 0.35, "out": 4.05},
               {"kind": "text", "id": "sub", "text": "THE SOLAAYA HAIR RITUAL", "family": "Open Sans", "weight": 600, "size": 0.017, "tracking": 0.2,
                "at": [0.5, 0.35], "color": CREAM, "shadow": SHADOW, "entrance": entrance, "exit": "focus_out", "in": 1.0, "out": 4.05}]
        return {"plate": "pump", "register": "calm", "elements": els}
    els = [{"kind": "text", "id": "line", "text": "Your evening hair ritual", "family": "Newsreader", "weight": 400, "size": 0.034, "at": [0.5, 0.11],
            "max_width": 0.8, "color": CREAM, "shadow": SHADOW, "entrance": entrance, "exit": "focus_out", "in": 0.3, "out": 4.0},
           {"kind": "text", "id": "sub", "text": "SOLAAYA BLACK LENTIL BOOSTER", "family": "Open Sans", "weight": 600, "size": 0.015, "tracking": 0.2,
            "at": [0.5, 0.18], "color": CREAM, "shadow": SHADOW, "entrance": entrance, "exit": "focus_out", "in": 0.9, "out": 4.0}]
    return {"plate": "pump", "register": "calm", "elements": els}


def letters(entrance: str, register: str) -> dict:
    base = {"kind": "text", "family": "Montserrat", "weight": 800, "size": 0.034, "color": "#FFFFFF", "shadow": SHADOW, "entrance": entrance, "out": 4.4,
            "exit": "word_out"}
    els = [dict(base, id="en", text="Glow, naturally ✨", at=[0.5, 0.17], **{"in": 0.3}),
           dict(base, id="he", text="זוהר טבעי ✨", family="Assistant", at=[0.5, 0.25], **{"in": 0.95}),
           dict(base, id="pl", text="Naturalny blask", at=[0.5, 0.33], **{"in": 1.6}),
           dict(base, id="cs", text="Přirozený lesk", at=[0.5, 0.41], **{"in": 2.25})]
    return {"plate": "pump", "register": register, "elements": els}


def path_offer(v: str) -> dict:
    if v == "A":
        els = [{"kind": "path", "id": "t1", "text": "BLACK FRIDAY • 30% OFF", "mode": "ticker", "speed": 0.32, "kick": 0.7, "size": 0.03,
                "shape": {"shape": "band", "y": 0.62, "angle": -8}, "ribbon": {"color": GOLD, "edge": {"color": "#111111", "width": 3}},
                "color": "#111111", "entrance": "draw", "exit": "retract", "in": 0.2},
               {"kind": "path", "id": "t2", "text": "FREE MINI WITH EVERY ORDER", "mode": "ticker", "speed": 0.26, "kick": 0.6, "size": 0.024,
                "shape": {"shape": "band", "y": 0.69, "angle": 6}, "ribbon": {"color": "#111111"}, "color": "#FFFFFF", "direction": "forward",
                "entrance": "draw", "exit": "retract", "in": 0.55, "z": -1}]
    elif v == "B":
        els = [{"kind": "path", "id": "ring", "text": "FREE GIFT • FREE GIFT • FREE GIFT", "mode": "rotate", "spin": 32, "size": 0.024, "copies": 1,
                "shape": {"shape": "circle", "c": [0.295, 0.5], "r": 0.215}, "ribbon": {"color": "#111111", "height": 2.0, "shadow": True},
                "color": GOLD, "entrance": "draw", "entrance_dur": 0.8, "exit": "fade", "in": 0.2},
               {"kind": "text", "id": "with", "text": "with every Solaaya order", "family": "Montserrat", "weight": 700, "size": 0.026, "at": [0.5, 0.17],
                "color": "#FFFFFF", "shadow": SHADOW, "entrance": "word_rise", "in": 1.0}]
    else:
        els = [{"kind": "path", "id": "wave", "text": "GIFT SEASON • 30% OFF EVERYTHING", "mode": "ticker", "speed": 0.22, "kick": 0.5, "size": 0.026,
                "shape": {"shape": "wave", "y": 0.66, "amp": 0.022, "waves": 1.1, "drift": 0.22}, "ribbon": {"color": "#FFF3DC", "height": 2.0,
                                                                                                         "edge": {"color": "#B8862F", "width": 3}},
                "color": "#3A230F", "entrance": "draw", "entrance_dur": 0.7, "exit": "retract", "in": 0.2}]
    return {"plate": "pack", "register": "standard", "elements": els}


def path_he(v: str) -> dict:
    if v == "A":
        els = [{"kind": "path", "id": "t1", "text": "מתנה לראש השנה • 30% הנחה", "family": "Assistant", "weight": 800, "mode": "ticker", "speed": 0.3,
                "kick": 0.6, "size": 0.03, "shape": {"shape": "band", "y": 0.64, "angle": -6}, "ribbon": {"color": GOLD, "edge": {"color": "#111111", "width": 3}},
                "color": "#111111", "entrance": "draw", "exit": "retract", "in": 0.2}]
    elif v == "B":
        els = [{"kind": "path", "id": "ring", "text": "מתנה • מתנה • מתנה • מתנה", "family": "Assistant", "weight": 800, "mode": "rotate", "spin": 30,
                "size": 0.022, "copies": 1, "shape": {"shape": "circle", "c": [0.5, 0.5], "r": 0.2}, "ribbon": {"color": "#8C1D40", "height": 2.0},
                "color": "#FFFFFF", "entrance": "draw", "entrance_dur": 0.8, "in": 0.2}]
    else:
        els = [{"kind": "path", "id": "arc", "text": "שנה טובה ומתוקה", "family": "Assistant", "weight": 800, "mode": "static", "size": 0.04,
                "shape": {"shape": "arc", "c": [0.5, 0.62], "r": 0.3, "start": -150, "sweep": 120}, "color": "#FFFFFF", "baseline": "on",
                "entrance": "sweep", "entrance_dur": 1.0, "in": 0.3}]
    return {"plate": "rosh", "register": "standard", "elements": els}


def matte(v: str) -> dict:
    if v == "A":
        els = [{"kind": "matte", "id": "word", "text": "GOLDEN\nOIL", "mode": "window", "bg": "#F3EDE4", "size": 0.19, "at": [0.5, 0.45],
                "entrance": "mask_rise", "fill_tracks": {"scale": [{"t": 0, "v": 1.18}, {"t": 4.5, "v": 1.0, "ease": "out_quint"}]}, "in": 0.2},
               {"kind": "text", "id": "cap", "text": "MIRASADI HAIR OIL", "family": "Open Sans", "weight": 700, "size": 0.017, "tracking": 0.22,
                "at": [0.5, 0.64], "color": INK, "entrance": "letter_fade", "in": 1.2, "z": 1}]
        return {"plate": "oil", "fill": "oil", "register": "calm", "elements": els}
    if v == "B":
        els = [{"kind": "matte", "id": "card", "text": "PURE\nOIL", "mode": "knockout", "bg": "#1E3B2F", "size": 0.23, "at": [0.5, 0.45],
                "entrance": "letter_fade", "tracks": {"opacity": [{"t": 3.6, "v": 1}, {"t": 4.4, "v": 0, "ease": "in_cubic"}]}, "in": 0.0}]
        return {"plate": "pack", "register": "calm", "elements": els}
    els = [{"kind": "matte", "id": "zoom", "text": "OIL", "mode": "zoom", "bg": "#F3EDE4", "size": 0.2, "at": [0.5, 0.5], "pivot": [0.5, 0.5],
            "entrance": "mask_rise", "zoom": {"start": 1.9, "dur": 1.1, "to": 45}, "in": 0.2}]
    return {"plate": "oil", "fill": "oil", "register": "standard", "elements": els}


def variable(v: str) -> dict:
    if v == "A":
        els = [{"kind": "text", "id": "w", "text": "SOFTER", "family": "Montserrat", "weight": 300, "size": 0.06, "at": [0.5, 0.3], "color": "#FFFFFF",
                "shadow": SHADOW, "entrance": "fade", "wave": {"axis": "wght", "lo": 150, "hi": 900, "period": 1.7, "spread": 0.7, "start": 0.4}}]
    elif v == "B":
        els = [{"kind": "text", "id": "w", "text": "Hair ritual", "family": "Open Sans", "weight": 300, "width": 75, "size": 0.05, "at": [0.5, 0.3],
                "color": "#FFFFFF", "shadow": SHADOW, "entrance": "letter_fade",
                "axes": {"wdth": [{"t": 0.6, "v": 75}, {"t": 1.8, "v": 100, "ease": "out_expo"}], "wght": [{"t": 0.6, "v": 300}, {"t": 1.8, "v": 800, "ease": "out_expo"}]}}]
    else:
        els = [{"kind": "text", "id": "w", "text": "Slow beauty", "family": "Newsreader", "weight": 200, "size": 0.05, "at": [0.5, 0.3], "color": CREAM,
                "shadow": SHADOW, "entrance": "focus_settle",
                "axes": {"wght": [{"t": 0.3, "v": 200}, {"t": 2.2, "v": 560, "ease": "out_quint"}]}}]
    return {"plate": "pump", "register": "calm" if v == "C" else "standard", "elements": els}


def callouts(style: str) -> dict:
    els = [{"kind": "callout", "id": "pump", "anchor": [0.3, 0.262], "label": "Pump top, no mess", "style": style, "side": "right", "in": 0.4,
            "elbow": [0.12, -0.06], "size": 0.026 if style != "hand" else 0.034},
           {"kind": "callout", "id": "label", "anchor": [0.27, 0.58], "label": "Black Lentil booster", "sub": "the Solaaya hair ritual", "style": style,
            "side": "right", "in": 1.3, "elbow": [0.14, 0.02], "size": 0.026 if style != "hand" else 0.034, "pill": "#111111"}]
    return {"plate": "pack", "register": "standard", "elements": els}


def handdrawn(texture: str) -> dict:
    col = {"marker": "#FF6B3D", "pen": "#FFFFFF", "highlighter": "#FFD84A"}[texture]
    els = [{"kind": "text", "id": "h", "text": "5 drops. Every night.", "family": "Montserrat", "weight": 800, "size": 0.034, "at": [0.5, 0.22],
            "max_width": 0.8, "color": "#FFFFFF", "shadow": SHADOW, "entrance": "word_rise", "in": 0.2, "z": 1}]
    if texture == "highlighter":
        els += [{"kind": "draw", "shape": "scribble", "around": {"id": "h", "words": [2, 3], "pad": 0.05}, "texture": "highlighter", "color": col,
                 "in": 0.9, "dur": 0.7, "z": 0},
                {"kind": "draw", "shape": "check", "box": [0.16, 0.19, 0.06, 0.035], "color": "#7BE38E", "width": 10, "in": 1.6, "dur": 0.4, "z": 2}]
    else:
        els += [{"kind": "draw", "shape": "circle", "around": {"id": "h", "words": [2, 3], "pad": 0.3}, "texture": texture, "color": col, "width": 9,
                 "passes": 2 if texture == "pen" else 1, "in": 0.9, "dur": 0.65, "z": 2},
                {"kind": "draw", "shape": "underline", "around": {"id": "h", "words": [0, 1], "pad": 0.1}, "texture": texture, "color": col, "width": 9,
                 "in": 1.55, "dur": 0.4, "z": 2}]
    els.append({"kind": "draw", "shape": "arrow", "from": [0.7, 0.36], "to": [0.58, 0.5], "bend": 0.3, "texture": "pen" if texture == "highlighter" else texture,
                "color": "#FFFFFF" if texture == "highlighter" else col, "width": 9, "in": 2.0, "dur": 0.5, "label": "warm it first",
                "label_at": [0.66, 0.335], "label_size": 0.03, "z": 2})
    return {"plate": "pump", "register": "standard", "elements": els}


def data(v: str, lang: str = "en") -> dict:
    L = {"en": {"src": EXAMPLE, "c_label": "said their hair felt softer", "r_label": "would buy again", "o_label": "five-star reviews",
                "bars": [("Week 1", 21), ("Week 2", 38), ("Week 4", 64)]},
         "cs": {"src": "Ilustrační údaj pro tuto kontrolu, nejde o tvrzení značky", "c_label": "uvedlo jemnější vlasy", "r_label": "by si koupilo znovu",
                "o_label": "pětihvězdičkových recenzí", "bars": [("1. týden", 21), ("2. týden", 38), ("4. týden", 64)]},
         "pl": {"src": "Przykładowe dane do tego przeglądu, nie deklaracja marki", "c_label": "zauważyło miękkie włosy", "r_label": "kupiłoby ponownie",
                "o_label": "opinii z pięcioma gwiazdkami", "bars": [("Tydzień 1", 21), ("Tydzień 2", 38), ("Tydzień 4", 64)]}}[lang]
    col = INK
    if v == "A":
        els = [{"kind": "counter", "id": "n", "to": 87, "suffix": "%", "locale": lang, "mode": "count", "size": 0.09, "at": [0.5, 0.36], "color": col,
                "label": L["c_label"], "label_color": col, "source": L["src"], "in": 0.3}]
    elif v == "B":
        els = [{"kind": "counter", "id": "n", "to": 12400, "locale": lang, "mode": "roll", "dur": 1.8, "size": 0.075, "at": [0.5, 0.36], "color": col,
                "label": L["o_label"], "label_color": col, "source": L["src"], "in": 0.3}]
    else:
        if lang == "cs":
            els = [{"kind": "bars", "id": "b", "items": [{"label": a, "value": b, "hi": i == 2} for i, (a, b) in enumerate(L["bars"])], "suffix": "%",
                    "locale": lang, "box": [0.12, 0.26, 0.76, 0.3], "color": col, "bar_color": col, "hi_color": "#8C3B12", "label_color": col,
                    "size": 0.022, "source": L["src"], "in": 0.3}]
        else:
            els = [{"kind": "ring", "id": "r", "value": 0.92, "locale": lang, "at": [0.5, 0.36], "radius": 0.17, "size": 0.05, "color": col,
                    "ring_color": "#8C3B12", "track_color": col, "label": L["r_label"], "label_color": col, "source": L["src"], "in": 0.3}]
    return {"plate": "oil", "register": "standard", "elements": els}


def ui(v: str) -> dict:
    if v == "A":
        els = [{"kind": "ui", "id": "phone", "screen": "review", "at": [0.5, 0.5], "width": 0.6, "scroll": True, "in": 0.1, "accent": "#2F6F5E",
                "data": {"title": "Reviews", "rating": 4.8, "count": 12400, "each": 0.45, "reviews": [
                    {"name": "Maya R.", "stars": 5, "text": "My hair feels so soft after a few weeks. The scent is lovely and calm."},
                    {"name": "Jen K.", "stars": 5, "text": "Finally an oil that does not weigh my hair down. The pump is a nice touch."},
                    {"name": "Priya S.", "stars": 4, "text": "Love the ritual. I warm a few drops in my hands every night."},
                    {"name": "Dana L.", "stars": 5, "text": "Bought one for my mum too. Lovely gift box."}]}}]
    elif v == "B":
        els = [{"kind": "ui", "id": "phone", "screen": "checkout", "at": [0.5, 0.5], "width": 0.6, "tap": 2.6, "in": 0.1, "accent": "#2F6F5E",
                "data": {"product": "Solaaya Black Lentil Booster", "variant": "100 ml", "price": 34, "gift": "Mirasadi mini", "code": "BFCM30", "off": 0.3,
                         "currency": "$", "button": "Pay now", "image": "i1"}}]
    else:
        els = [{"kind": "ui", "id": "notes", "screen": "notification", "device": "none", "at": [0.5, 0.12], "width": 0.84, "in": 0.2, "accent": "#2F6F5E",
                "data": {"each": 0.8, "items": [{"app": "VYORA", "title": "Your order is on its way 🎁", "body": "Solaaya Black Lentil Booster + a free Mirasadi mini"},
                                                {"app": "VYORA", "title": "Ritual reminder", "body": "Tonight: warm 5 drops between your palms"}]}}]
    return {"plate": "pack", "register": "standard", "elements": els, "images": {"i1": str(CUTOUT)}}


ITEMS = [
    ("p83_premium_9x16", "Premium entrance on Solaaya", "9:16", "Calm, restrained reveals for premium skincare: the serif line and its small caps sub line enter on one of three premium entrances (calm register, no overshoot).",
     {"A": ("focus settle: lines come into focus from a soft blur, a touch large", lambda: premium("focus_settle", "9:16")),
      "B": ("mask rise: lines rise from under their own line", lambda: premium("mask_rise", "9:16")),
      "C": ("tracking settle: letters close in from wide spacing", lambda: premium("tracking_settle", "9:16"))}, [0.5, 1.0, 1.6, 2.6, 3.9]),
    ("p83_premium_4x5", "Premium entrance in 4:5", "4:5", "The same premium set in 4:5 on the Solaaya pump shot: the serif line and the product line over the wall.",
     {"A": ("letter fade: letters fade up in reading order", lambda: premium("letter_fade", "4:5")),
      "B": ("mask rise", lambda: premium("mask_rise", "4:5")),
      "C": ("focus settle", lambda: premium("focus_settle", "4:5"))}, [0.4, 0.9, 1.5, 2.4, 3.4]),
    ("p83_letters_9x16", "Per-letter system in four languages", "9:16", "Glyph, word and line units on the shared eases over the Solaaya pump shot. English with an emoji, Hebrew (enters right to left), Polish and Czech diacritics, each line a beat apart.",
     {"A": ("letter rise: letters rise from under the line, 1.5 frames apart (standard)", lambda: letters("letter_rise", "standard")),
      "B": ("letter pop: letters pop with overshoot (bouncy register)", lambda: letters("letter_pop", "bouncy")),
      "C": ("word rise: whole words rise and sharpen (standard)", lambda: letters("word_rise", "standard"))}, [0.6, 1.3, 2.0, 2.7, 4.0]),
    ("p83_path_offer_9x16", "Text on path: offer and gift", "9:16", "Fast, impactful offer messages on the Solaaya pack shot: tape tickers, a turning gift ring, a flowing ribbon. Each tape draws on, arrives fast and settles to its cruise.",
     {"A": ("crossed tape tickers: BLACK FRIDAY and FREE MINI, opposite directions", lambda: path_offer("A")),
      "B": ("gift ring: FREE GIFT turning around the bottle", lambda: path_offer("B")),
      "C": ("wave ribbon: GIFT SEASON flowing across the frame", lambda: path_offer("C"))}, [0.4, 0.9, 1.8, 3.0, 4.8]),
    ("p83_path_he_4x5", "Text on path in Hebrew (Rosh Hashanah gift)", "4:5", "Hebrew on paths: the ticker runs the other way so its first word arrives first, the ring reads right to left, the arc sweeps in from the reading start.",
     {"A": ("Hebrew tape ticker: gift for Rosh Hashanah, 30% off", lambda: path_he("A")),
      "B": ("Hebrew ring: gift, turning", lambda: path_he("B")),
      "C": ("Hebrew arc: a sweet new year, sweeping in", lambda: path_he("C"))}, [0.4, 0.9, 1.6, 2.6, 4.0]),
    ("p83_matte_9x16", "Type as image", "9:16", "Text as a window onto footage: Mirasadi oil inside the letters on a cream page, letters cut from a green card over the pack shot, and a zoom through the letter I into the oil.",
     {"A": ("window: GOLDEN OIL filled with the oil footage on cream", lambda: matte("A")),
      "B": ("knockout: PURE OIL cut from a green card, the pack shot behind", lambda: matte("B")),
      "C": ("zoom-through: OIL grows until the oil fills the frame", lambda: matte("C"))}, [0.4, 1.0, 1.9, 2.6, 3.4]),
    ("p83_variable_9x16", "Variable font animation", "9:16", "Axis animation on licensed OFL variable fonts only (Montserrat wght, Open Sans wdth and wght, Newsreader wght); a static font refuses.",
     {"A": ("weight wave: SOFTER, a weight swell travelling across the letters", lambda: variable("A")),
      "B": ("width and weight open: Hair ritual from condensed light to full bold", lambda: variable("B")),
      "C": ("serif weight settle: Slow beauty from hairline to regular (calm)", lambda: variable("C"))}, [0.3, 0.9, 1.5, 2.2, 3.6]),
    ("p83_callout_9x16", "Callouts with leader lines", "9:16", "A point pops, the leader draws on, the label rises from under its line as the leader arrives; the second callout follows on the next beat.",
     {"A": ("line: dot, diagonal leader running under the label", lambda: callouts("line")),
      "B": ("pill: pulsing ring, straight leader, label in a dark pill", lambda: callouts("pill")),
      "C": ("hand: a hand-drawn leader with an arrowhead, label in Caveat", lambda: callouts("hand"))}, [0.5, 1.0, 1.6, 2.4, 4.6]),
    ("p83_handdrawn_9x16", "Hand-drawn annotation", "9:16", "Strokes drawn on with a pen's taper (the draw-on that becomes the trim-path base): a loop around Every night, an underline, an arrow with a note.",
     {"A": ("marker: orange, one loop", lambda: handdrawn("marker")),
      "B": ("pen: thin white, two loops", lambda: handdrawn("pen")),
      "C": ("highlighter: yellow scribble behind the words, a check, a pen arrow", lambda: handdrawn("highlighter"))}, [0.6, 1.2, 1.8, 2.5, 3.9]),
    ("p83_data_9x16", "Data motion for claims", "9:16", "Counters in tabular figures that never jitter, a slot roll, a ring; each carries its source line and sets the claim review flag. The numbers are examples, labelled on screen.",
     {"A": ("count up: 87% with its label and source", lambda: data("A")),
      "B": ("slot roll: 12,400, each column turning up to its digit, landing left to right", lambda: data("B")),
      "C": ("ring: 92% drawn round, the count inside", lambda: data("C"))}, [0.4, 0.8, 1.3, 2.0, 3.0]),
    ("p83_data_cee_4x5", "Data motion in Czech and Polish", "4:5", "Number formats by locale: Czech 87 % and 12 400 with no-break spaces, Polish 87% and kupiłoby ponownie. Wording to be read by a native speaker.",
     {"A": ("Czech count: 87 % (cs)", lambda: data("A", "cs")),
      "B": ("Polish ring: 92% (pl)", lambda: data("C", "pl")),
      "C": ("Czech bars: weeks 1, 2 and 4 (cs)", lambda: data("C", "cs"))}, [0.4, 0.8, 1.3, 2.0, 3.0]),
    ("p83_ui_9x16", "UI mockups", "9:16", "App and phone screens drawn in-engine (a generic phone, no device trademarks): a review stack that scrolls, a checkout with the free gift and a tap, order notifications over the footage.",
     {"A": ("review stack in a phone, then a scroll", lambda: ui("A")),
      "B": ("checkout: gift line pops, code applies, total counts down, tap, confirmed", lambda: ui("B")),
      "C": ("notifications dropping in over the pack shot", lambda: ui("C"))}, [0.6, 1.4, 2.2, 3.4, 4.6]),
]
DURATION = {"pump": 4.2, "pack": 5.3, "split": 4.6, "rosh": 4.2, "oil": 5.6}


def render_variant(id_: str, aspect: str, key: str, label: str, job: dict) -> dict:
    from luigi.edit import run

    w, h = SIZES[aspect]
    inputs = {"plate": str(plate(job["plate"]))}
    if job.get("fill"):
        inputs["fill"] = str(plate(job["fill"]))
    for k, v in (job.get("images") or {}).items():
        inputs[k] = v
    dur = min(DURATION[job["plate"]], 4.6)
    t0 = time.time()
    r = run("typemotion", inputs, {"width": w, "height": h, "fps": FPS, "duration": dur, "register": job["register"], "elements": job["elements"]},
            force=bool(os.environ.get("LUIGI_P83_FORCE")))
    d = STAGE / "items" / id_
    d.mkdir(parents=True, exist_ok=True)
    dst = d / f"{id_}_{key}.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(r.files["preview"]), "-c", "copy", "-movflags", "+faststart", media_arg(dst)])
    return {"key": key, "label": label, "file": str(dst.relative_to(STAGE)), "seconds": round(time.time() - t0, 1), "qc": r.qc,
            "metrics": {k: r.metrics.get(k) for k in ("frames", "blurred_frames", "fonts", "claims", "claim_review", "safe_ok", "placement", "hits", "register")},
            "overlay": str(r.files["overlay"]), "scene": str(r.files["scene"])}


def sheet(videos: dict[str, Path], times: list[float], w: int, h: int, out: Path, title: str) -> Path:
    tw = 220
    th = round(tw * h / w)
    rows = []
    for _lab, v in videos.items():
        fr = decode(v, w // 4, h // 4, FPS, "rgb24")
        rows.append([fr[min(len(fr) - 1, int(round(t * FPS)))] for t in times])
    gap, top, left = 6, 44, 34
    im = Image.new("RGB", (left + len(times) * (tw + gap), top + len(rows) * (th + gap)), (18, 18, 20))
    d = ImageDraw.Draw(im)
    d.text((8, 6), title, fill=(235, 235, 235))
    for c, t in enumerate(times):
        d.text((left + c * (tw + gap) + 4, 26), f"{t:.2f} s", fill=(170, 170, 170))
    for r, (lab, row) in enumerate(zip(videos, rows, strict=True)):
        d.text((10, top + r * (th + gap) + th // 2), lab, fill=(240, 150, 80))
        for c, f in enumerate(row):
            im.paste(Image.fromarray(f).resize((tw, th), Image.LANCZOS), (left + c * (tw + gap), top + r * (th + gap)))
    im.save(out, quality=90)
    return out


def run_all(only: list[str]) -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    for name in PLATES:
        plate(name)
    path = STAGE / "items.json"
    items = {i["id"]: i for i in json.loads(path.read_text(encoding="utf-8"))} if path.is_file() else {}
    todo = [it for it in ITEMS if not only or it[0] in only]
    jobs = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("LUIGI_P83_WORKERS", "4"))) as ex:
        for id_, _title, aspect, _what, variants, _times in todo:
            for k, (label, fn) in variants.items():
                jobs.append(ex.submit(render_variant, id_, aspect, k, label, fn()))
        done: dict[str, dict] = {}
        for f in as_completed(jobs):
            try:
                v = f.result()
            except Exception:  # noqa: BLE001 - report every failure, keep the rest
                traceback.print_exc()
                continue
            iid = Path(v["file"]).parent.name
            done.setdefault(iid, {})[v["key"]] = v
            print(iid, v["key"], v["seconds"], "s", "qc ok" if v["qc"]["ok"] else f"qc notes {v['qc']['notes']}", flush=True)
    for id_, title, aspect, what, variants, times in todo:
        got = done.get(id_, {})
        if len(got) != len(variants):
            print("missing variants for", id_, sorted(got))
            continue
        w, h = SIZES[aspect]
        vids = {k: STAGE / got[k]["file"] for k in sorted(got)}
        sh = sheet(vids, times, w, h, STAGE / "items" / id_ / f"{id_}_sheet.jpg", f"{title} ({aspect}, {w} x {h}): rows A, B, C")
        items[id_] = {"id": id_, "title": title, "aspect": aspect, "size": [w, h], "what": what, "sheet": str(sh.relative_to(STAGE)),
                      "variants": {k: {"label": got[k]["label"], "file": got[k]["file"]} for k in sorted(got)},
                      "qc": {k: got[k]["qc"] for k in sorted(got)}, "metrics": {k: got[k]["metrics"] for k in sorted(got)}}
        (STAGE / "items" / id_ / "metrics.json").write_text(json.dumps(items[id_], indent=1, ensure_ascii=False), encoding="utf-8")
    order = [i[0] for i in ITEMS]
    out = sorted(items.values(), key=lambda i: order.index(i["id"]) if i["id"] in order else 99)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def sample_overlay() -> None:
    """One ProRes 4444 overlay in the pack, to show the alpha hand-off (the rest are in the cache)."""
    from luigi.edit import run

    job = path_offer("A")
    r = run("typemotion", {"plate": str(plate(job["plate"]))}, {"width": 1440, "height": 2560, "fps": FPS, "duration": 4.6, "register": job["register"],
                                                                 "elements": job["elements"]})
    dst = STAGE / "overlay_sample" / "p83_path_offer_9x16_A_overlay.mov"
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(r.files["overlay"]), "-c", "copy", media_arg(dst)])
    (dst.parent / "scene.json").write_text(Path(r.files["scene"]).read_text(encoding="utf-8"), encoding="utf-8")
    (dst.parent / "hits.json").write_text(Path(r.files["hits"]).read_text(encoding="utf-8"), encoding="utf-8")


def contact() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    ims = [Image.open(STAGE / i["sheet"]) for i in items]
    w = max(i.width for i in ims)
    hh = sum(int(i.height * w / i.width) for i in ims)
    out = Image.new("RGB", (w, hh), (10, 10, 10))
    y = 0
    for i in ims:
        r = i.resize((w, int(i.height * w / i.width)))
        out.paste(r, (0, y))
        y += r.height
    out.save(STAGE / "contact_all.jpg", quality=85)


def report() -> None:
    items = json.loads((STAGE / "items.json").read_text(encoding="utf-8"))
    lines = ["# Luigi editing engine P8.3 (type motion): gate pack, round 1", "",
             "26 Nov 2026. Branch claude/p8-3-type-motion-b7f834 (PR not merged). Review page: link in the PR. Every item has variants A, B, C;",
             "pick one as the default and comment.", "",
             "Renders are 1440 px wide: 9:16 at 1440 x 2560, 4:5 at 1440 x 1800, 30 fps, H.264 previews of the typemotion overlay over its plate.",
             "One ProRes 4444 overlay with straight alpha is in overlay_sample/ (with its scene.json and hits.json) to show the hand-off.",
             "Footage: Solaaya own shoot (SM Studio: pack shot, pump macro, application split), the Mirasadi oil texture and the Rosh Hashanah",
             "film (own production), the Solaaya cut-out from the mini free gift statics.",
             "Sources are 1080 wide; footage is scaled up with Lanczos, every glyph, stroke and card is drawn at 1440. No paid calls.",
             "Numbers on the data items are example figures, labelled on screen; they are not brand claims. Hebrew, Czech and Polish lines",
             "still need a native read.", "", "## Items", ""]
    for it in items:
        lines += [f"### {it['id']}: {it['title']} ({it['aspect']})", "", it["what"], "", f"Contact sheet: `{it['sheet']}`", ""]
        for k, v in it["variants"].items():
            q = it.get("qc", {}).get(k, {})
            note = "" if q.get("ok", True) and not q.get("notes") else f" (qc: {'; '.join(q.get('notes', []))})"
            lines.append(f"- {k}: {v['label']}: `{v['file']}`{note}")
        lines.append("")
    lines += ["## Engine", "",
              "- New capability typemotion 1.0 (luigi/edit/caps/typemotion.py) on the new kit luigi/edit/typemotion (glyphs, units, scene, onpath,",
              "  matte, annotate, data, ui): skia drawing on HarfBuzz glyph outlines, timed by the P8.1 motion spec (anchors, eases, registers).",
              "- Docs: README engine status, docs/ENGINE_REFERENCE.md regenerated. Licences: luigi/typemotion (our code); no new fonts or assets.",
              "- Not built (as decided): Lottie, tracked text on surfaces (P3 label insert), camera shake, word build/flash, liquid text, 3D type.", ""]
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
        {"report": report, "contact": contact, "overlay": sample_overlay}[what]()
