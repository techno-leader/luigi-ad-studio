"""Caption styles as named presets, the text roles, and caption pages as elements.

There is no default caption style: a film names one (`preset`), chosen for the brand's category and the ad's motive.
Each preset carries its atlas item, its picker family, fit tags per category and motive, and the numbers from the
round 2 research. `catalogue()` is the machine-readable list the Ad Studio picker shows as tiles.

Highlight modes (how the spoken word shows):
    colour    the active word turns the accent (instant)
    box       a rounded box sits behind the active word
    dim       upcoming words at 60%, each fades to full over 170 ms as it is spoken (quiet premium); a shade comes
              under the page where the wall behind is bright
    fill      spoken words take the accent and keep it (progressive, for slow voice-over)
    weight    the active word is two weight steps heavier, same size and colour
    none      no karaoke; emphasis words (the `emphasis` list) still get the preset's emphasis
"""
from __future__ import annotations

import re

from ..contract import CapabilityError
from . import motion as M
from .blocks import size_for_cap
from .render import Element, TextItem
from .runs import Typesetter

WEAK = {"a", "an", "the", "and", "or", "but", "to", "of", "for", "with", "my", "your", "our", "is", "are", "was", "it", "in", "on", "at", "so", "i",
        "this", "that", "be", "just", "me", "you", "we", "if", "as", "by", "from", "has", "have", "had", "do", "did", "not", "no"}


def roles(sans: str = "Open Sans", serif: str = "Newsreader", colour: str = "#FFFFFF") -> dict:
    """The text roles of the house pair: sans for statements, numbers, labels and qualifiers; serif for the voice."""
    c = colour
    return {
        "statement": {"family": sans, "weight": 600, "size": size_for_cap(0.03), "colour": c, "role": "statement"},
        "hook": {"family": sans, "weight": 700, "size": size_for_cap(0.032), "colour": c, "role": "hook"},
        # the serif voice and quote are set heavier and larger than a book serif (review round 1: light serif read thin
        # on video; Larken's heavier cuts are the target once licensed, Newsreader stands in)
        "voice": {"family": serif, "weight": 560, "italic": True, "scale": 1.16, "colour": c, "role": "voice"},
        "quote": {"family": serif, "weight": 700, "size": size_for_cap(0.03, 0.715), "colour": c, "role": "quote"},
        "label": {"family": sans, "weight": 600, "case": "upper", "tracking": 220, "size": size_for_cap(0.02), "colour": c, "role": "label"},
        "kicker": {"family": sans, "weight": 700, "case": "upper", "tracking": 120, "size": size_for_cap(0.02), "colour": c, "role": "kicker"},
        "number": {"family": sans, "weight": 800, "size": size_for_cap(0.07), "colour": c, "role": "number"},
        "qualifier": {"family": sans, "weight": 400, "size": size_for_cap(0.018), "colour": c, "role": "qualifier"},
        "footnote": {"family": sans, "weight": 400, "size": size_for_cap(0.015), "colour": c, "role": "footnote"},
        "cta": {"family": sans, "weight": 700, "size": size_for_cap(0.026), "colour": c, "role": "cta"},
        "caption": {"family": sans, "weight": 700, "size": size_for_cap(0.026), "colour": c, "role": "caption"},
    }


def _p(**kw) -> dict:
    base = {"family": "Open Sans", "weight": 700, "italic": False, "case": "auto", "tracking": 0, "cap": 0.026, "colour": "#FFFFFF",
            "mode": "colour", "hi": "#FFE84A", "box_text": "#141414", "emph": "colour", "emph_colour": "#FFE84A", "max_words": 5,
            "max_lines": 2, "y": 0.72, "stroke": 0, "stroke_colour": "#000000", "shadow": 0.5, "in": "cut", "out": "cut",
            "tablet": None, "two_tier": False, "hook_single": 0.0, "punctuation": "strip", "line_height": 1.08, "width": 0.86}
    base.update(kw)
    return base


# id -> preset. fit: premium_skincare, wellness, offer_led, ugc (strong | ok | avoid); motive: hook, story, claim, offer, social_proof, demo
PRESETS: dict[str, dict] = {
    "karaoke.colour_swap": {"name": "Karaoke colour swap", "atlas": "karaoke_active_word", "family": "Bold creator",
                            "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                            "motive": {"story": "strong", "social_proof": "strong", "offer": "ok", "hook": "ok", "claim": "ok", "demo": "ok"},
                            "params": _p(weight=800, stroke=6, mode="colour")},
    "karaoke.box_jump": {"name": "Karaoke box jump", "atlas": "karaoke_active_word", "family": "Native",
                         "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                         "motive": {"story": "ok", "social_proof": "strong", "offer": "strong", "hook": "ok", "claim": "ok", "demo": "ok"},
                         "params": _p(weight=800, mode="box", hi="#2ED3A0", shadow=0.35)},
    "karaoke.dim_to_white": {"name": "Quiet dim to white", "atlas": "karaoke_active_word", "family": "Quiet premium",
                             "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "ok"},
                             "motive": {"story": "strong", "social_proof": "strong", "claim": "ok", "hook": "ok", "offer": "avoid", "demo": "ok"},
                             "params": _p(weight=600, cap=0.022, mode="dim", shadow=0.45, emph="none", **{"in": "fade", "out": "fade"})},
    "karaoke.progressive_fill": {"name": "Progressive fill", "atlas": "karaoke_active_word", "family": "Native",
                                 "fit": {"premium_skincare": "ok", "wellness": "ok", "offer_led": "ok", "ugc": "ok"},
                                 "motive": {"story": "strong", "social_proof": "ok", "claim": "ok", "hook": "avoid", "offer": "ok", "demo": "ok"},
                                 "params": _p(weight=700, stroke=4, mode="fill", hi="#FFD27A")},
    "hormozi.quiet": {"name": "Hormozi now (quiet, weight only)", "atlas": "hormozi_bold", "family": "Bold creator",
                      "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "ok", "ugc": "strong"},
                      "motive": {"hook": "ok", "story": "strong", "claim": "strong", "social_proof": "strong", "offer": "ok", "demo": "ok"},
                      "params": _p(weight=500, case="lower", cap=0.02, max_words=3, max_lines=1, y=0.55, mode="none", emph="weight", shadow=0.45)},
    "hormozi.classic": {"name": "Hormozi classic (yellow active word)", "atlas": "hormozi_bold", "family": "Bold creator",
                        "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                        "motive": {"hook": "strong", "offer": "strong", "story": "ok", "claim": "ok", "social_proof": "ok", "demo": "ok"},
                        "params": _p(weight=800, case="upper", cap=0.03, max_words=3, max_lines=2, y=0.58, stroke=7, mode="colour", hi="#FFE84A", hook_single=2.5)},
    "hormozi.capcut": {"name": "CapCut heavy italic", "atlas": "hormozi_bold", "family": "Bold creator",
                       "fit": {"premium_skincare": "avoid", "wellness": "avoid", "offer_led": "ok", "ugc": "ok"},
                       "motive": {"hook": "strong", "offer": "ok", "story": "ok", "claim": "avoid", "social_proof": "ok", "demo": "ok"},
                       "params": _p(weight=800, italic=True, case="lower", cap=0.028, max_words=3, stroke=4, y=0.6, mode="colour", hi="#7FE3FF",
                                    hook_single=2.5, **{"in": "pop"})},
    "hormozi.word_build": {"name": "Heavy word build", "atlas": "hormozi_bold", "family": "Bold creator",
                           "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                           "motive": {"hook": "strong", "offer": "strong", "story": "ok", "claim": "ok", "social_proof": "ok", "demo": "ok"},
                           "params": _p(weight=800, case="upper", cap=0.028, max_words=6, max_lines=3, y=0.6, stroke=6, mode="none",
                                        **{"in": "word_build"})},
    "friend_voice": {"name": "Friend voice lowercase", "atlas": "friend_voice_lowercase", "family": "Native",
                     "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "strong"},
                     "motive": {"story": "strong", "social_proof": "strong", "hook": "ok", "claim": "ok", "offer": "avoid", "demo": "ok"},
                     "params": _p(weight=600, case="lower", cap=0.021, max_words=3, max_lines=1, y=0.7, mode="none", emph="none", shadow=0.55)},
    "friend_voice.round": {"name": "Friend voice, rounded (Latin and Western languages only)", "atlas": "friend_voice_lowercase", "family": "Native",
                           "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "ok", "ugc": "strong"},
                           "motive": {"story": "strong", "social_proof": "strong", "hook": "ok", "claim": "ok", "offer": "avoid", "demo": "ok"},
                           "params": _p(family="Fredoka", weight=500, case="lower", cap=0.021, max_words=3, max_lines=1, y=0.7, mode="none", emph="none", shadow=0.55)},
    "serif.editorial": {"name": "Serif editorial line", "atlas": "serif_editorial_caption", "family": "Quiet premium",
                        "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "avoid"},
                        "motive": {"story": "strong", "claim": "strong", "hook": "ok", "offer": "ok", "social_proof": "ok", "demo": "ok"},
                        "params": _p(family="@serif", weight=400, case="as_is", cap=0.03, max_words=6, max_lines=2, y=0.22, mode="none", emph="voice",
                                     shadow=0.4, punctuation="keep", **{"in": "word_fade", "out": "fade"})},
    "serif.spaced_caps": {"name": "Micro tracked caps", "atlas": "serif_editorial_caption", "family": "Quiet premium",
                          "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "avoid"},
                          "motive": {"story": "ok", "claim": "strong", "hook": "ok", "offer": "ok", "social_proof": "ok", "demo": "ok"},
                          "params": _p(weight=600, case="upper", tracking=250, cap=0.022, max_words=4, max_lines=1, y=0.8, mode="none", emph="none",
                                       shadow=0.3, **{"in": "soft_fade", "out": "fade"})},
    "minimal.native": {"name": "Small clean (native look)", "atlas": "minimal_bold", "family": "Native",
                       "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "strong"},
                       "motive": {"story": "strong", "claim": "strong", "social_proof": "strong", "demo": "strong", "hook": "ok", "offer": "ok"},
                       "params": _p(weight=500, case="as_is", cap=0.022, max_words=4, max_lines=1, y=0.7, mode="none", emph="none", punctuation="keep", shadow=0.5)},
    "minimal.weight_only": {"name": "Small clean, one bold word", "atlas": "weight_contrast", "family": "Quiet premium",
                            "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "ok"},
                            "motive": {"story": "strong", "claim": "strong", "social_proof": "ok", "demo": "ok", "hook": "ok", "offer": "ok"},
                            "params": _p(weight=400, case="auto", cap=0.022, max_words=4, max_lines=1, y=0.7, mode="none", emph="weight", shadow=0.5)},
    "tiktok_style": {"name": "TikTok style, keyword box", "atlas": "tiktok_style", "family": "Native",
                     "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                     "motive": {"hook": "strong", "offer": "strong", "social_proof": "strong", "story": "ok", "claim": "ok", "demo": "ok"},
                     "params": _p(weight=600, case="auto", cap=0.023, max_words=4, max_lines=2, y=0.75, mode="none", emph="box", emph_colour="#FF5A5F", shadow=0.5)},
    "heavy.condensed": {"name": "Heavy condensed caps", "atlas": "heavy_font_caption", "family": "Bold creator",
                        "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "strong"},
                        "motive": {"hook": "strong", "offer": "strong", "story": "ok", "claim": "ok", "social_proof": "ok", "demo": "ok"},
                        "params": _p(family="Bebas Neue", weight=400, case="upper", cap=0.032, max_words=4, max_lines=2, y=0.76, mode="colour", hi="#FFE84A", shadow=0.55)},
    "tablet.premium": {"name": "Caption tablet", "atlas": "caption_tablets", "family": "Quiet premium",
                       "fit": {"premium_skincare": "ok", "wellness": "ok", "offer_led": "ok", "ugc": "ok"},
                       "motive": {"story": "strong", "hook": "ok", "claim": "ok", "offer": "ok", "social_proof": "ok", "demo": "ok"},
                       "params": _p(weight=600, case="auto", cap=0.023, max_words=8, max_lines=3, y=0.74, mode="none", emph="none", colour="#1B1714",
                                    tablet="#FFFFFFF0", shadow=0.0, punctuation="keep", width=0.7, **{"in": "fade", "out": "fade"})},
    "brutalist.two_tier": {"name": "Two-tier size rhythm", "atlas": "brutalist_subtitle", "family": "Quiet premium",
                           "fit": {"premium_skincare": "ok", "wellness": "ok", "offer_led": "ok", "ugc": "ok"},
                           "motive": {"hook": "strong", "story": "ok", "claim": "ok", "offer": "avoid", "social_proof": "avoid", "demo": "avoid"},
                           "params": _p(family="@serif", weight=500, case="lower", cap=0.034, max_words=3, max_lines=2, y=0.3, mode="none", emph="none",
                                        two_tier=True, shadow=0.4, **{"in": "word_fade"})},
    "retro_tv": {"name": "Retro TV subtitle (heritage beat)", "atlas": "retro_tv_subtitle", "family": "Native",
                 "fit": {"premium_skincare": "ok", "wellness": "ok", "offer_led": "avoid", "ugc": "ok"},
                 "motive": {"story": "strong", "hook": "avoid", "claim": "avoid", "offer": "avoid", "social_proof": "avoid", "demo": "avoid"},
                 "params": _p(family="Montserrat", weight=600, italic=True, case="as_is", cap=0.022, colour="#F3E9B5", stroke=3, stroke_colour="#2A2418",
                              max_words=7, max_lines=2, y=0.84, mode="none", emph="none", shadow=0.8, punctuation="keep")},
    "single_word.hook": {"name": "Single-word hook pages", "atlas": "single_word_pop", "family": "Bold creator",
                         "fit": {"premium_skincare": "avoid", "wellness": "avoid", "offer_led": "ok", "ugc": "ok"},
                         "motive": {"hook": "ok", "offer": "ok", "story": "avoid", "claim": "avoid", "social_proof": "avoid", "demo": "avoid"},
                         "params": _p(weight=800, case="upper", cap=0.034, max_words=3, max_lines=1, y=0.6, stroke=6, mode="colour", hook_single=3.0)},
}
NOT_OFFERED = {"neon": "Neon captions: the atlas says do not use for the house look (parody beats only)",
               "crunchyroll": "Crunchyroll subtitle: only for an animated or skit story ad that borrows the look on purpose"}
MODES = ("colour", "box", "dim", "fill", "weight", "none")


def preset(pid: str, overrides: dict | None = None) -> dict:
    if pid not in PRESETS:
        hint = f" ({NOT_OFFERED[pid]})" if pid in NOT_OFFERED else ""
        raise CapabilityError(f"type: caption preset {pid!r} is not one of {', '.join(PRESETS)}{hint}")
    p = dict(PRESETS[pid]["params"])
    for k, v in (overrides or {}).items():
        if k not in p:
            raise CapabilityError(f"type: caption override {k!r} is not a preset parameter ({', '.join(sorted(p))})")
        p[k] = v
    if p["mode"] not in MODES:
        raise CapabilityError(f"type: caption mode is one of {', '.join(MODES)}")
    return p


def caption_style(cp: dict, serif: str, lib=None) -> dict:
    from .fonts import Library

    fam = serif if cp["family"] == "@serif" else cp["family"]
    cap = (lib or Library()).cap(fam)
    return {"family": fam, "weight": int(cp["weight"]), "italic": bool(cp["italic"]), "case": "as_is" if cp["case"] == "auto" else cp["case"],
            "tracking": int(cp["tracking"]), "size": size_for_cap(float(cp["cap"]), cap), "colour": cp["colour"], "stroke": float(cp["stroke"]),
            "stroke_colour": cp["stroke_colour"], "role": "caption"}


def page_element(pg: dict, cp: dict, ts: Typesetter, rect: tuple, k: float, serif: str, voice_style: dict, frame_h: int) -> Element:
    """One caption page -> an element: words with their times, the preset's lines, highlight paint, motion."""
    st = caption_style(cp, serif, ts.lib)
    if pg.get("size") and float(pg["size"]) < float(st["size"]) - 0.5:  # pagination set a long page smaller to fit
        st["size"] = float(pg["size"])
    words = []
    for w in pg["words"]:
        s = dict(st)
        if cp["two_tier"] and w["text"].lower().strip(".,!?") in WEAK:
            s.update(scale=0.45, italic=True, family="Open Sans", weight=500)
        if w.get("emph") and cp["emph"] == "voice":
            s.update({kk: v for kk, v in voice_style.items() if kk in ("family", "italic", "weight", "scale")})
        if w.get("emph") and cp["emph"] == "weight":
            s["weight"] = min(800, int(s["weight"]) + 300)
            s["morph_weight"] = 0
        if cp["mode"] == "weight":
            s["morph_weight"] = min(800, int(s["weight"]) + 200)
        ww = ts.word(w["text"], s)
        ww.meta = {"start": float(w["start"]), "end": float(w["end"]), "emph": bool(w.get("emph"))}
        words.append(ww)
    x0, y0, x1, y1 = rect
    pad = 16 * k
    maxw = ((x1 - x0) - 2 * pad) * float(cp["width"])
    blk = ts.layout(words, maxw, "center", float(cp["line_height"]), int(cp["max_lines"]), lines=pg.get("lines"))
    if blk.w > maxw + 1:  # forced breaks that do not fit: break again, one more line allowed
        blk = ts.layout(words, maxw, "center", float(cp["line_height"]), int(cp["max_lines"]) + 1)
    padv = 0.35 * words[0].px if cp["tablet"] else 0.0
    cy = float(cp["y"]) * frame_h  # preset y is a share of the frame height (as the research measured it), kept inside the safe zone
    top = min(max(cy - blk.h / 2, y0 + padv), y1 - blk.h - padv)
    ox = (x0 + x1) / 2 - maxw / 2
    el = Element(start=float(pg["start"]), end=float(pg["end"]), items=[TextItem(blk, ox, top)], ts=ts, mi=M.resolve(cp["in"], "in"),
                 mo=M.resolve(cp["out"], "out"), shadow=0.0, kind="caption", role="caption")
    el.info["shadow_max"] = float(cp["shadow"])  # the preset's shadow is a ceiling the readability check may use, never a default
    nxt = [float(w["start"]) for w in pg["words"][1:]] + [float(pg["end"])]
    for ww, n in zip(words, nxt, strict=True):
        ww.meta["next"] = n
    if cp["tablet"]:
        from .render import Shape
        from .runs import hexrgba

        bx0, by0, bx1, by1 = el.type_box()
        px_, py_ = min(0.5 * words[0].px, (x1 - x0 - (bx1 - bx0)) / 2), 0.35 * words[0].px
        el.shapes.append(Shape("round_rect", (bx0 - px_, by0 - py_, bx1 + px_, by1 + py_), colour=hexrgba(cp["tablet"]), at=0.0, dur=0.12,
                               extra={"radius": 0.4 * words[0].px}))
    mode, hi, emph = cp["mode"], cp["hi"], cp["emph"]

    def paint(w, t):
        m = w.meta
        if not m:
            return {}
        ov: dict = {}
        active = m["start"] <= t + 1e-6 < m["next"]
        spoken = t + 1e-6 >= m["start"]
        if m.get("emph"):
            if emph == "colour":
                ov["colour"] = cp["emph_colour"]
            elif emph == "box":
                ov["box"] = cp["emph_colour"]
        if mode == "colour" and active:
            ov["colour"] = hi
        elif mode == "box" and active:
            ov["box"] = hi
            ov["colour"] = cp["box_text"]
        elif mode == "dim":
            fl = float(el.info.get("dim_floor", 0.6))
            ov["alpha"] = fl if not spoken else fl + (1 - fl) * min(1.0, (t - m["start"]) / 0.17)
        elif mode == "fill" and spoken:
            ov["colour"] = hi
        elif mode == "weight" and active:
            ov["weight"] = int(w.style["morph_weight"] or w.style["weight"])
        return ov

    el.paint = paint
    return el


def split_hook(pages: list[dict], seconds: float) -> list[dict]:
    """Single-word pages for the first seconds (the hook), as the Hormozi and CapCut recipes do."""
    if seconds <= 0:
        return pages
    out = []
    for pg in pages:
        if pg["words"][0]["start"] < seconds and len(pg["words"]) > 1:
            ws = pg["words"]
            for i, w in enumerate(ws):
                end = ws[i + 1]["start"] if i + 1 < len(ws) else pg["end"]
                out.append({"words": [w], "start": w["start"] if i else pg["start"], "end": end, "size": pg["size"], "lines": [[0]]})
        else:
            out.append(pg)
    return out


# ---------------------------------------------------------------- caption or not
def _keys(text: str) -> list[str]:
    return [re.sub(r"[^\w']+", "", x.lower()) for x in str(text).split() if re.sub(r"[^\w']+", "", x)]


def suppress(pages: list[dict], elements: list, quiet: list[dict], mode: str) -> list[dict]:
    """Mark pages that should not be burned: inside a quiet range, or (mode auto) while an on-screen element already
    says the words (a hero line or title carries them) or is flagged `carries_words`. Returns the reasons."""
    out = []
    for i, pg in enumerate(pages):
        reason = None
        mid = (pg["start"] + pg["end"]) / 2
        for q in quiet:
            if float(q["start"]) <= mid < float(q["end"]):
                reason = "quiet: " + str(q.get("reason", "range"))
        if reason is None and mode == "off":
            reason = "captions off"
        if reason is None and mode == "auto":
            pk = set(_keys(" ".join(w["text"] for w in pg["words"])))
            for el in elements:
                if not (el.start <= mid < el.end) or el.kind == "caption":
                    continue
                if el.info.get("carries_words"):
                    reason = f"handoff: {el.name} carries the words"
                    break
                ek = set(_keys(" ".join(w.text for _, w in el.words())))
                if pk and len(pk & ek) / len(pk) >= 0.6:
                    reason = f"handoff: {el.name} says the same words"
                    break
        if reason:
            out.append({"page": i, "start": pg["start"], "end": pg["end"], "reason": reason})
    return out


def avoid(cap: Element, elements: list, rect: tuple, k: float) -> str | None:
    """Keep a caption page clear of the on-screen elements it shares time with: move it just above or below the
    element (whichever is nearer and fits the safe zone); None when clear or moved, else the reason it hands off."""
    gap = 24 * k
    for _ in range(3):
        cx0, cy0, cx1, cy1 = cap.type_box()
        hit = None
        for el in elements:
            if el.end <= cap.start or el.start >= cap.end:
                continue
            ex0, ey0, ex1, ey1 = el.type_box()
            if cx0 < ex1 + gap and ex0 - gap < cx1 and cy0 < ey1 + gap and ey0 - gap < cy1:
                hit = (el, ey0, ey1)
                break
        if hit is None:
            return None
        el, ey0, ey1 = hit
        h = cy1 - cy0
        up = (ey0 - gap) - cy1  # move by this (negative) to sit above
        down = (ey1 + gap) - cy0  # or by this to sit below
        options = [d for d in (up, down) if rect[1] <= cy0 + d and cy0 + d + h <= rect[3]]
        if not options:
            return f"handoff: no room clear of {el.name}"
        d = min(options, key=abs)
        for it in cap.items:
            it.oy += d
        for s in cap.shapes:
            g = s.geom
            s.geom = (g[0], g[1] + d, g[2], g[3] + d)
    return f"handoff: no room clear of {el.name}"


def catalogue() -> dict:
    """The picker's catalogue: every caption preset, block, entrance and exit, with fit tags and preview params."""
    caps = []
    for pid, pr in PRESETS.items():
        p = pr["params"]
        caps.append({"id": pid, "name": pr["name"], "kind": "caption", "family": pr["family"], "atlas": pr["atlas"],
                     "sub_style": pid.split(".", 1)[1] if "." in pid else "default", "fit": pr["fit"], "motive": pr["motive"],
                     "preview": {"words": ["the", "glow", "starts", "here"], "active": 1, "font": p["family"], "weight": p["weight"], "italic": p["italic"],
                                 "case": p["case"], "colour": p["colour"], "highlight": p["hi"] if p["mode"] in ("colour", "box", "fill") else None,
                                 "mode": p["mode"], "cap": p["cap"], "y": p["y"], "in": p["in"]}})
    blocks = [
        {"id": "rating", "name": "Review quote + stars + count", "kind": "block", "family": "Social proof", "atlas": ["rating_count_line", "review_quote_block"],
         "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "strong", "ugc": "ok"}, "motive": {"social_proof": "strong"}},
        {"id": "offer.loud", "name": "Offer, loud", "kind": "block", "family": "Offer", "atlas": ["offer_block", "offer_hierarchy"],
         "fit": {"premium_skincare": "avoid", "wellness": "ok", "offer_led": "strong", "ugc": "ok"}, "motive": {"offer": "strong"}},
        {"id": "offer.eu_mid", "name": "Offer, EU mid (kicker + giant percent)", "kind": "block", "family": "Offer", "atlas": ["offer_block"],
         "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "strong", "ugc": "ok"}, "motive": {"offer": "strong"}},
        {"id": "offer.quiet", "name": "Offer, quiet premium", "kind": "block", "family": "Quiet premium", "atlas": ["offer_block"],
         "fit": {"premium_skincare": "strong", "wellness": "ok", "offer_led": "ok", "ugc": "avoid"}, "motive": {"offer": "strong"}},
        {"id": "claim", "name": "Claim + qualifier + fine print", "kind": "block", "family": "Proof", "atlas": ["claim_line_qualifier"],
         "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "ok"}, "motive": {"claim": "strong"}},
        {"id": "hook.statement", "name": "Hook line (sans + serif payoff)", "kind": "block", "family": "Quiet premium", "atlas": ["hook_overlay", "sans_serif_italic_payoff", "two_step_payoff"],
         "fit": {"premium_skincare": "strong", "wellness": "strong", "offer_led": "ok", "ugc": "avoid"}, "motive": {"hook": "strong"}},
        {"id": "hook.native_box", "name": "Hook, native text box", "kind": "block", "family": "Native", "atlas": ["hook_overlay", "native_caption_look"],
         "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "strong", "ugc": "strong"}, "motive": {"hook": "strong"}},
        {"id": "callout", "name": "Circle + label callout", "kind": "block", "family": "Proof", "atlas": ["ingredient_callout", "drawn_underline"],
         "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "ok", "ugc": "ok"}, "motive": {"demo": "strong", "claim": "ok"}},
        {"id": "counter.calendar", "name": "28-day calendar counter", "kind": "block", "family": "Proof", "atlas": ["counting_numbers", "text_persistent_devices"],
         "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "ok", "ugc": "ok"}, "motive": {"claim": "strong", "story": "ok"}},
        {"id": "counter.number", "name": "Counting number", "kind": "block", "family": "Proof", "atlas": ["counting_numbers", "proof_numbers"],
         "fit": {"premium_skincare": "ok", "wellness": "strong", "offer_led": "strong", "ugc": "ok"}, "motive": {"social_proof": "strong", "claim": "strong"}},
    ]
    marks = [{"id": f"mark.{m}", "name": m, "kind": "mark"} for m in ("strike", "replace", "underline", "highlight", "circle", "morph", "outline", "reveal")]
    return {"version": 1, "families": ["Native", "Quiet premium", "Bold creator", "Offer", "Proof", "Social proof", "Localised"],
            "categories": ["premium_skincare", "wellness", "offer_led", "ugc"], "motives": ["hook", "story", "claim", "offer", "social_proof", "demo"],
            "captions": caps, "not_offered": NOT_OFFERED, "blocks": blocks, "marks": marks,
            "entrances": sorted(M.ENTRANCES), "exits": sorted(M.EXITS),
            "first": FIRST,
            "note": "No default: pick by brand category and the ad's motive. Fit tags are guidelines from the round 2 research, not rules. "
                    "`first` is the preset the picker shows first per category (decided at the P9 gate review)."}


# the picker's first tile per category (P9 gate review, 25 Nov 2026: serif editorial leads for premium skincare)
FIRST = {"premium_skincare": "serif.editorial", "wellness": "karaoke.dim_to_white", "offer_led": "hormozi.classic", "ugc": "karaoke.colour_swap"}
