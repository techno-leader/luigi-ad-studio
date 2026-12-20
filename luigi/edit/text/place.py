"""Placement rules that run after the blocks are built: fine print to the lower part of the frame, holds long
enough to read, no text on a face or over a product that must stay visible, and a shade where the picture behind
the text is too bright or too busy for it.

    split_fine     disclaimers and legal lines become their own element in the bottom 20% of the frame (text rules;
                   the foot of the safe zone when the rules are off)
    hold           an element stays up for its reading time (entrance + 0.6 s + words at 3 a second)
    place          moves each element to the nearest band clear of faces, avoided objects and earlier text
    place_caption  the same for a caption page; it shrinks (80%, then 65%, never under the 1.8% caption minimum)
                   before it hands off, so a block on screen does not blank the captions for seconds
    shade          a soft dark shade under light text whose background measures too bright or too busy
"""
from __future__ import annotations

from . import motion as M
from . import rules
from .render import Element, TextItem
from .scene import Scene, blocked, clear_move, clear_shift

FINE = ("fine", "legal", "footnote")
READ_WPS = 3.0  # words a second for on-screen text (about 180 wpm, slower than speech: the viewer also watches)


def split_fine(el: Element, rect: tuple, k: float, frame_h: float = 0.0) -> Element | None:
    """Take the element's fine-print items out into their own element, set at the bottom of the safe zone (above
    it by the entrance's travel, so a drift-in stays inside)."""
    fine = [it for it in el.items if it.name in FINE]
    if not fine or len(fine) == len(el.items):
        return None
    el.items = [it for it in el.items if it.name not in FINE]
    travel = max(0.0, float(el.mi.get("from", {}).get("y", 0.0))) * frame_h
    legal_low = bool(frame_h) and rules.legal_bottom()
    # the text rules: #ad and legal lines sit in the bottom 20% of the frame on every aspect (on 9:16 the one text
    # allowed under the app's own buttons); otherwise at the foot of the safe zone
    y = (frame_h * (1.0 - rules.LEGAL_MARGIN) - travel) if legal_low else rect[3] - 12 * k - travel
    for it in reversed(fine):
        h = it.block.h
        it.oy = y - h
        y -= h + 0.3 * it.block.words[0].px
        it.delay = max(it.delay, 0.15)
    fe = Element(start=el.start, end=el.end, items=fine, ts=el.ts, mi=el.mi, mo=el.mo, shadow=el.shadow, kind="footnote",
                 role="footnote", name=f"{el.name}.fine")
    fe.info["fine_of"] = el.name
    if legal_low:
        fe.info["legal_bottom"] = True
    return fe


SKIM = ("count", "reviewer", "kicker", "label", "event", "deadline", "upto")  # glanced at, not read: half weight


def words_in(el: Element) -> float:
    return sum(len(it.block.words) * (0.5 if it.name in SKIM else 1.0) for it in el.items)


def reading_time(el: Element) -> float:
    n = words_in(el)
    return M.total(el.mi, max(1, int(n))) + 0.6 + n / READ_WPS


def hold(el: Element, dur: float, limit: float | None = None) -> str | None:
    """Extend the element to its reading time, inside the clip and before the next block (`limit`); a note when
    there is not that much time."""
    if el.kind in ("callout", "counter", "image", "caption"):
        return None
    need = reading_time(el)
    if el.end - el.start >= need - 1e-3:
        return None
    cap = min(x for x in (dur or None, limit) if x is not None) if (dur or limit is not None) else el.start + need
    new_end = max(el.end, min(el.start + need, cap))
    old = el.end
    el.end = new_end
    if new_end - el.start < need - 0.05:
        why = "before the next block" if limit is not None and new_end >= limit - 1e-3 else "in the clip"
        return f"{el.name}: {need:.1f} s to read, only {new_end - el.start:.1f} s {why}"
    return f"{el.name}: held {new_end - old:.1f} s longer to read ({need:.1f} s)"


def forbidden(scene: Scene | None, t0: float, t1: float, avoid_objects: list[str], eyes_only: bool = False) -> list:
    if scene is None:
        return []
    out = scene.eye_boxes(t0, t1) if (eyes_only and scene.eyes) else scene.face_boxes(t0, t1)
    for name in avoid_objects:
        out += scene.object_boxes(name, t0, t1)
    return out


def text_boxes(others: list[Element], t0: float, t1: float, gap: float) -> list:
    out = []
    for o in others:
        if o.end <= t0 or o.start >= t1:
            continue
        b = o.type_box()
        out.append((b[0] - gap, b[1] - gap, b[2] + gap, b[3] + gap))
    return out


def place(el: Element, scene: Scene | None, placed: list[Element], rect: tuple, k: float, avoid_objects: list[str]) -> str | None:
    """Move the element clear of faces, avoided objects and the text already placed; the reason when it cannot."""
    if el.info.get("legal_bottom"):
        return None  # legal lines keep their place in the bottom 20% (text rules)
    if el.info.get("follows") or el.kind == "image" or el.info.get("behind"):
        return None  # riders follow their object; pictures and type set behind the person may pass behind a face
    box = el.type_box()
    if box[2] - box[0] > rect[2] - rect[0] + 1 or box[3] - box[1] > rect[3] - rect[1] + 1:
        el.info["blocked"] = "the safe zone"
        return f"{el.name}: larger than the safe zone"
    dx = (rect[0] - box[0]) if box[0] < rect[0] else (rect[2] - box[2]) if box[2] > rect[2] else 0.0
    dy = (rect[1] - box[1]) if box[1] < rect[1] else (rect[3] - box[3]) if box[3] > rect[3] else 0.0
    if dx or dy:  # pull it back inside the safe zone first (a band or plate can reach past the text's own box)
        el.shift(dx, dy)
        box = el.type_box()
    faces = forbidden(scene, el.start, el.end, avoid_objects)
    texts = text_boxes(placed, el.start, el.end, 20 * k)
    if not blocked(box, faces + texts):
        return None
    mv = clear_move(box, faces + texts, rect, 8 * k)
    d = None if mv is None else mv[1]
    if mv is not None and mv[0]:
        el.shift(mv[0], mv[1])
        el.info["placed"] = [round(mv[0], 1), round(mv[1], 1)]
        return None
    if d is None:
        if el.kind == "footnote" and el.info.get("fine_of"):
            el.info["rejoin"] = True  # no band of its own: it goes back under its block (typeset rejoins it)
            return f"{el.name}: no band of its own, set under its block"
        d2 = clear_shift(box, faces, rect, 8 * k)  # at least off the face, if text has to share a band
        if d2 is not None:
            el.shift(0, d2)
            el.info["placed"] = round(d2, 1)
            return f"{el.name}: off the face, but no band is clear of the other text"
        what = "a face" if scene is not None and blocked(box, scene.face_boxes(el.start, el.end)) else "a product" if faces else "the other text"
        el.info["blocked"] = what
        return f"{el.name}: no room in the safe zone clear of {what}; pick a segment where it leaves room"
    el.shift(0, d)
    el.info["placed"] = round(d, 1)
    return None


def place_caption(make, pg: dict, scene: Scene | None, elements: list[Element], rect: tuple, k: float, avoid_objects: list[str],
                  frame_h: int, min_cap: float = 0.018, prefer_top: float | None = None, eyes_only: bool = True) -> tuple[Element | None, str | None]:
    """make(page) -> caption element. Try the page as styled, then 80% and 65% size, at the clear band nearest the
    previous page's (`prefer_top`), so a run of captions keeps one position instead of hopping."""
    base = None
    for f in (1.0, 0.8, 0.65):
        p2 = dict(pg)
        if f < 1.0:
            p2["size"] = float(pg.get("size") or base) * f
        cap = make(p2)
        if base is None:
            base = cap.items[0].block.words[0].px / k if cap.items and cap.items[0].block.words else 64
        w0 = cap.items[0].block.words[0]
        capfrac = -w0.font.getbbox("H", anchor="ls")[1] / frame_h
        if f < 1.0 and capfrac < min_cap - 1e-4:
            break
        box = cap.type_box()
        bad = forbidden(scene, cap.start, cap.end, avoid_objects, eyes_only=eyes_only) + text_boxes([e for e in elements if e.kind != "caption"], cap.start, cap.end, 80 * k)
        if not blocked(box, bad):
            return cap, None if f == 1.0 else f"shrunk to {int(f * 100)}% to stay clear"
        d = clear_shift(box, bad, rect, 8 * k, prefer=0.0 if prefer_top is None else prefer_top - box[1])
        if d is not None:
            cap.shift(0, d)
            return cap, None if f == 1.0 else f"shrunk to {int(f * 100)}% to stay clear"
    box0 = make(dict(pg)).type_box()
    rect_free = clear_shift(box0, text_boxes([e for e in elements if e.kind != "caption"], pg["start"], pg["end"], 24 * k), rect, 8 * k) is not None
    eyes = (scene.eye_boxes(pg["start"], pg["end"]) or scene.face_boxes(pg["start"], pg["end"])) if scene is not None else []
    if scene is not None and clear_shift(box0, eyes, rect, 8 * k) is None:
        why = "the eyes"
    elif scene is not None and avoid_objects and clear_shift(box0, forbidden(scene, pg["start"], pg["end"], avoid_objects, eyes_only=True), rect, 8 * k) is None:
        why = "the eyes and the product" if blocked(box0, eyes) else "the product"
    else:
        why = "the on-screen text" if not rect_free else "the face, product and on-screen text together"
    return None, "handoff: no room clear of " + why


def luminance(c) -> float:
    """Relative luminance of an sRGB colour tuple."""
    out = []
    for v in c[:3]:
        v = v / 255.0
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2]


BOLD = 700  # bold and loud text (this weight and up, numbers, stroked text) never gets a shadow


def shade(el: Element, scene: Scene | None, k: float, text_alpha: float = 1.0, frame_h: float = 0.0) -> dict | None:
    """Readability from the picture under the text (review round 2: shadows only when needed, and then with finesse).

        bold or loud text (weight 700+, numbers, a stroke)   never a shadow; recorded if the contrast is short
        light text that reads (4.5 : 1 under 3% cap height,  no shadow
          3 : 1 above, on a calm background)
        light text that does not                             a soft wide shadow round the letters, tinted to a dark
                                                             tone of the scene (not black), at the lowest opacity that
                                                             reaches the target (at most 0.4); no boxes, no scrims

    Dim caption words count at their dimmed alpha. Placement and weight are fixed first (place, legible_weight);
    this runs last. Without a measured picture nothing is added."""
    if scene is None or el.kind in ("callout", "image") or any(s.kind in ("round_rect", "scrim") for s in el.shapes):
        return None
    from .runs import hexrgba, metrics

    ws = [w for _, w in el.words()]
    if not ws:
        return None
    lt = luminance(hexrgba(ws[0].style["colour"]))
    if lt < 0.5:  # dark text: its own business (a box or plate brings the background)
        return None
    box = el.type_box()
    u = scene.under(box, el.start, el.end)
    if u is None:
        return None
    lb = luminance((u["p90"] * 255,) * 3)
    lt_eff = lt * text_alpha + lb * (1 - text_alpha)
    contrast = (lt_eff + 0.05) / (lb + 0.05)
    busy = u["std"] > 0.18
    cap = max(metrics(w)[1] for w in ws)
    large = frame_h and cap / frame_h >= 0.03
    target = 3.0 if large else 4.5
    rec = {"element": el.name, "contrast": round(contrast, 2), "busy": round(u["std"], 3), "target": target}
    el.shadow = 0.0
    bold = max(int(w.style["weight"]) for w in ws) >= BOLD or el.role == "number" or any(float(w.style.get("stroke") or 0) > 0 for w in ws)
    if bold:
        mean_l = luminance((u["mean"] * 255,) * 3)
        # dark ink only for blocks on a picture that is bright as a whole (captions keep their colour: a page that
        # straddles a bright wall and a dark top must stay light)
        if contrast < target and el.kind != "caption" and mean_l > 0.45 and not any(s.kind in ("round_rect",) for s in el.shapes):
            return dict(rec, treatment="no shadow (bold); " + recolour(el, lb, target))
        return dict(rec, treatment="none (bold)" + ("" if contrast >= target else ", below target"))
    if contrast >= target and not busy:
        return dict(rec, treatment="none")
    # the soft shadow darkens the picture right round the letters toward a dark tone of the scene itself
    r, g, b = u.get("rgb", (u["mean"] * 255,) * 3)
    tint = (int(r * 0.28), int(g * 0.26), int(b * 0.24))
    lt_tint = luminance(tint)
    cover = 0.75  # a wide soft shadow covers about this much of the background between the strokes
    a_max = min(0.4, float(el.info.get("shadow_max", 0.4)) or 0.4)
    best = a_max
    for a in [x / 100 for x in range(6, int(a_max * 100) + 1, 2)]:
        lb2 = lb * (1 - a * cover) + lt_tint * a * cover
        c2 = (lt * text_alpha + lb2 * (1 - text_alpha) + 0.05) / (lb2 + 0.05)
        if c2 >= target and (not busy or a >= 0.12):
            best = a
            break
    lb2 = lb * (1 - best * cover) + lt_tint * best * cover
    c2 = (lt * text_alpha + lb2 * (1 - text_alpha) + 0.05) / (lb2 + 0.05)
    if c2 < target:
        # a shadow that cannot make it read only darkens the picture (review round 3): none; dimmed caption words are
        # brightened instead, and the note says placement or colour is the fix
        if text_alpha < 1.0:
            el.info["dim_floor"] = 0.85
        return dict(rec, treatment="none (a shadow would not reach the target; " + ("upcoming words brightened" if text_alpha < 1.0 else "placement or colour is the fix") + ")")
    el.shadow, el.shadow_rgb, el.shadow_blur, el.shadow_dy = best, tint, 22.0, 1.5
    return dict(rec, treatment="soft tinted shadow", shadow=round(best, 2), tint="#{:02x}{:02x}{:02x}".format(*tint), after=round(c2, 2))


INK = "#16120F"  # the dark ink light text turns to on a bright picture
ACCENT_DARK = {"#FFE84A": "#8A5A00", "#E8B04B": "#8A5A00", "#FFD84D": "#8A5A00", "#E9A23B": "#7A4A00"}


def recolour(el: Element, lb: float, target: float) -> str:
    """Bold text that does not read on a bright picture takes dark ink instead of a shadow (review round 3: fix the
    colour, not with a shadow); accent colours take their dark tone."""
    from .runs import hexrgba

    ink_c = (luminance(hexrgba(INK)) + 0.05)
    if (lb + 0.05) / ink_c < target:
        return "too mid-toned for light or dark text: placement is the fix"
    for _, w in el.words():
        c = str(w.style.get("colour", "#FFFFFF")).upper()
        if luminance(hexrgba(c)) >= 0.35:
            w.style["colour"] = ACCENT_DARK.get(c[:7], INK)
            w.style["stroke"] = 0
    return "recoloured to dark ink"


def item_names(el: Element) -> list[str]:
    return [it.name for it in el.items if isinstance(it, TextItem)]
