"""Ad text blocks: each element spec becomes an Element (text items placed in the frame, shapes, marks, motion).

Kinds and what sets them (sizes are cap heights as a share of the frame height, from the round 2 research):

    line      any text with markup and marks: {"kind": "line", "text": "Promises without [proof]{voice}"}
    hook      3 to 8 words on frame 0, top third, a voice apart from the captions; variant statement | native_box;
              `payoff` (a word or words) arrives 0.5 s later in the voice style (two-step payoff)
    rating    quote leads (serif, 2.4%); stars drawn as shapes at the quote's cap height in one accent; score and count
              at 65% of the quote size on the stars row; reviewer in small tracked caps; one left-aligned block
    offer     variant loud (number 11%, price 6%, struck anchor price 2%, "up to" small and attached above the
              number), eu_mid (small kicker beside a giant -30 % at 13%, benefit light, legal 1.5%), quiet (serif
              sentence with a small tracked-caps offer line)
    claim     claim 3.6% / qualifier 1.8% / fine print 1.5% stacked (3 : 1.5 : 1 by height, never under 1.5%)
    callout   a ring drawn round a point, a leader line, and a label tablet (kicker / name / latin name)
    counter   variant calendar (day cells fill one by one, "Day N" counts) or number (counts up with ease-out in
              fixed digit columns, locale separators)

Common keys: start, end, y (block centre, 0..1 of the safe zone), align (start | center | end | left | right),
width (share of the safe zone's width), in / out (motion), shadow, scrim, accent, colour, lang, styles, marks.
"""
from __future__ import annotations

import math

from ..contract import CapabilityError
from . import motion as M
from .render import Element, Shape, TextItem, shift_geom
from .runs import Typesetter, Word, hexrgba

H_REF = 1920.0  # sizes below are written for a 1080 x 1920 frame (k scales them)
CAP = 0.714  # Open Sans cap height / em (measured: Newsreader 0.715, Assistant 0.657, Bebas Neue 0.70); Ctx.size() measures the family


def size_for_cap(pct: float, family_cap: float = CAP) -> float:
    """Font size (px at 1080 wide) whose cap height is pct of a 1920-high frame."""
    return pct * H_REF / family_cap


LOCALE = {
    "en": {"group": ",", "decimal": ".", "percent": "{n}%", "currency": "${n}"},
    "cs": {"group": " ", "decimal": ",", "percent": "{n} %", "currency": "{n} Kč"},
    "pl": {"group": " ", "decimal": ",", "percent": "{n}%", "currency": "{n} zł"},
    "ro": {"group": ".", "decimal": ",", "percent": "{n}%", "currency": "{n} lei"},
    "hu": {"group": " ", "decimal": ",", "percent": "{n}%", "currency": "{n} Ft"},
    "he": {"group": ",", "decimal": ".", "percent": "{n}%", "currency": "₪{n}"},
}


def fmt_number(v: float, lang: str = "en", decimals: int = 0) -> str:
    L = LOCALE.get(lang, LOCALE["en"])
    neg = v < 0
    s = f"{abs(v):,.{decimals}f}"
    s = s.replace(",", "\x00").replace(".", L["decimal"]).replace("\x00", L["group"])
    if lang in ("cs", "pl", "hu") and abs(v) < 10000 and decimals == 0:
        s = s.replace(L["group"], "")  # four-digit numbers stay unbroken in CZ/PL/HU (1299 Kč)
    return ("-" if neg else "") + s


MINUS = "\u2212"
LRI, PDI = "\u2066", "\u2069"  # left-to-right isolate: a number group inside a Hebrew line never flips


def he_percent(v: float, with_word: bool) -> str:
    """Hebrew offers (gate review round 3): "50% הנחה" when the word fits, else "−50%" with the minus directly before
    the number; never "50%−". The number group is isolated left to right."""
    n = fmt_number(abs(v), "he", 0 if float(v).is_integer() else 1)
    return f"{LRI}{n}%{PDI} הנחה" if with_word else f"{LRI}{MINUS}{n}%{PDI}"


def fmt_percent(v: float, lang: str = "en", sign: bool = True) -> str:
    n = fmt_number(abs(v), lang, 0 if float(v).is_integer() else 1)
    s = LOCALE.get(lang, LOCALE["en"])["percent"].format(n=n)
    return ("-" if v < 0 and sign else "") + s


def fmt_price(v: float, lang: str = "en") -> str:
    dec = 0 if float(v).is_integer() else 2
    return LOCALE.get(lang, LOCALE["en"])["currency"].format(n=fmt_number(v, lang, dec))


class Ctx:
    """What a block needs from the render: the typesetter, frame size, safe rectangle and the film's motion."""

    def __init__(self, ts: Typesetter, w: int, h: int, rect: tuple, mi: dict, mo: dict, roles: dict, accent: str, colour: str):
        self.ts, self.w, self.h, self.rect = ts, w, h, rect
        self.mi, self.mo, self.roles, self.accent, self.colour = mi, mo, roles, accent, colour
        self.k = ts.k

    def size(self, pct: float, family: str) -> float:
        """Font size (px at 1080 wide) whose measured cap height is pct of the frame height."""
        return size_for_cap(pct, self.ts.lib.cap(family))

    def role(self, name: str, **over) -> dict:
        st = dict(self.roles.get(name, self.roles["statement"]))
        st.update(over)
        return st


def _box(ctx: Ctx, spec: dict) -> tuple[float, float, float]:
    """(x0, x1, maxw) of the block inside the safe zone."""
    x0, _, x1, _ = ctx.rect
    pad = 16 * ctx.k
    full = (x1 - x0) - 2 * pad
    maxw = full * float(spec.get("width", 0.86))
    return x0 + pad, x1 - pad, maxw


def _place_x(ctx: Ctx, spec: dict, maxw: float, rtl: bool) -> float:
    x0, x1, _ = _box(ctx, spec)
    al = spec.get("align", "start")
    if al == "start":
        al = "right" if rtl else "left"
    elif al == "end":
        al = "left" if rtl else "right"
    return {"left": x0, "right": x1 - maxw, "center": (x0 + x1) / 2 - maxw / 2}.get(al, (x0 + x1) / 2 - maxw / 2)


def _align(spec: dict, default: str = "start") -> str:
    a = spec.get("align", default)
    return a


def _stack(ctx: Ctx, spec: dict, rows: list[tuple], gap_px: float) -> float:
    """Rows of (item, extra_height) stacked top to bottom; returns the total height. Items are TextItems whose oy is
    set here relative to 0 (moved by _centre)."""
    y = 0.0
    for i, (it, hgt) in enumerate(rows):
        it.oy = y
        y += hgt + (gap_px if i + 1 < len(rows) else 0)
    return y


def _centre(ctx: Ctx, spec: dict, el: Element, total_h: float) -> None:
    _, y0, _, y1 = ctx.rect
    cy = y0 + (y1 - y0) * float(spec.get("y", 0.5))
    top = min(max(cy - total_h / 2, y0), y1 - total_h)
    for it in el.items:
        it.oy += top
    for s in el.shapes:
        s.geom = _shift(s, 0, top)


def _shift(s: Shape, dx: float, dy: float) -> tuple:
    return shift_geom(s, dx, dy)


def el_name(spec: dict, kind: str) -> str:
    """The element's id: `id`, else `name` (except on a rating, where name is the reviewer), else the kind."""
    if spec.get("id"):
        return str(spec["id"])
    if kind != "rating" and spec.get("name"):
        return str(spec["name"])
    return kind


def _motions(ctx: Ctx, spec: dict) -> tuple[dict, dict]:
    mi = M.resolve(spec["in"], "in") if spec.get("in") else ctx.mi
    mo = M.resolve(spec["out"], "out") if spec.get("out") else ctx.mo
    return mi, mo


def _el(ctx: Ctx, spec: dict, kind: str, role: str) -> Element:
    mi, mo = _motions(ctx, spec)
    return Element(start=float(spec["start"]), end=float(spec["end"]), items=[], ts=ctx.ts, mi=mi, mo=mo,
                   shadow=float(spec.get("shadow", 0.0)), kind=kind, role=role, name=el_name(spec, kind))


def _scrim(ctx: Ctx, spec: dict, el: Element) -> None:
    if not spec.get("scrim"):
        return
    x0, y0, x1, y1 = el.type_box()
    pad = 60 * ctx.k
    el.shapes.insert(0, Shape("scrim", (x0 - pad, y0 - pad, x1 + pad, y1 + pad), colour=(0, 0, 0, int(255 * float(spec.get("scrim_alpha", 0.35)))), at=0.0, dur=0.3))


def _lang_family(ctx: Ctx, spec: dict, st: dict) -> dict:
    """Hebrew lines take the Hebrew face (no tracking, no italic). Footnotes and qualifiers keep their cap height
    (Assistant's caps are smaller than Open Sans's, so the size is raised to hold the 1.5% legal minimum)."""
    if spec.get("lang") == "he" and st.get("family") not in ("Assistant",):
        fam = spec.get("he_family", "Assistant")
        new = dict(st, family=fam, tracking=0, italic=False)
        if st.get("role") in ("footnote", "qualifier") and "size" in st:
            new["size"] = float(st["size"]) * ctx.ts.lib.cap(st.get("family", "Open Sans")) / min(ctx.ts.lib.cap(fam), ctx.ts.lib.cap(fam, "ה")) * 1.03  # 3% headroom for px rounding
        return new
    return st


# ---------------------------------------------------------------- line and hook
def line(ctx: Ctx, spec: dict) -> Element:
    role = spec.get("role", "statement")
    st = _lang_family(ctx, spec, ctx.role(role, **spec.get("style", {})))
    ts = Typesetter(ctx.ts.lib, ctx.k, styles={**{n: _lang_family(ctx, spec, ctx.role(n)) for n in ctx.roles}, **spec.get("styles", {})}, base=st, canvas_k=ctx.ts.canvas_k)
    _, _, maxw = _box(ctx, spec)
    b = ts.layout(spec["text"], maxw, _align(spec, "center"), float(spec.get("line_height", 1.12)), int(spec.get("max_lines", 3)))
    el = _el(ctx, spec, spec.get("kind", "line"), role)
    el.ts = ts
    it = TextItem(b, _place_x(ctx, spec, maxw, b.rtl), 0.0)
    el.items = [it]
    payoff = spec.get("payoff")
    if payoff:
        # the payoff words arrive later on the same baseline: a reveal mark per word, after the setup has landed
        delay = float(spec.get("payoff_delay", 0.5))
        for w in el.find(payoff):
            el.marks.append({"kind": "reveal", "word": w[1].index, "at": M.total(el.mi, len(b.words)) + delay, "dur": 0.3})
    el.marks += [dict(m) for m in spec.get("marks", [])]
    _stack(ctx, spec, [(it, b.h)], 0)
    _centre(ctx, spec, el, b.h)
    if spec.get("variant") == "native_box":
        _native_boxes(ctx, el, it)
    _scrim(ctx, spec, el)
    el.prepare_marks()
    return el


def hook(ctx: Ctx, spec: dict) -> Element:
    spec = dict(spec)
    spec.setdefault("y", 0.18)
    spec.setdefault("role", "hook")
    spec.setdefault("max_lines", 3)
    spec["kind"] = "hook"
    if spec.get("variant") == "native_box":
        spec.setdefault("style", {"family": "Open Sans", "weight": 600, "colour": "#141414", "size": size_for_cap(0.024)})
        spec.setdefault("shadow", 0.0)
    return line(ctx, spec)


def _native_boxes(ctx: Ctx, el: Element, it: TextItem) -> None:
    """White rounded box per line, as the platforms' own text tool draws it."""
    b = it.block
    for ln in b.lines:
        ws = [b.words[i] for i in ln["words"]]
        px = max(w.px for w in ws)
        x0, x1 = it.ox + ln["x0"] - 0.35 * px, it.ox + ln["x1"] + 0.35 * px
        y0, y1 = it.oy + ln["base"] - ln["asc"] * 0.92, it.oy + ln["base"] + ln["desc"] * 0.95
        el.shapes.append(Shape("round_rect", (x0, y0, x1, y1), colour=(255, 255, 255, 255), at=0.0, dur=0.12, extra={"radius": 0.28 * px}))


# ---------------------------------------------------------------- rating
def rating_compact(ctx: Ctx, spec: dict) -> Element:
    """One line: five drawn stars and "4.8 (12,400 reviews)" in the bold sans, the stars at the text's cap height
    (review round 4: Ravindra preferred main's single rating line to the quote block on a talking head)."""
    k = ctx.k
    lang = spec.get("lang", "en")
    score = float(spec.get("stars", 5.0))
    cap = float(spec.get("cap", 0.022))
    st = _lang_family(ctx, spec, ctx.role("statement", size=ctx.size(cap, ctx.roles["statement"]["family"]), weight=700,
                                          colour=spec.get("colour", ctx.colour), text_role="rating_and_count"))
    ts = Typesetter(ctx.ts.lib, k, base=st, canvas_k=ctx.ts.canvas_k)
    txt = spec.get("count") or f"{fmt_number(score, lang, 1)} ({fmt_number(int(spec.get('reviews', 0)), lang)} {spec.get('reviews_word', 'reviews')})"
    _, _, maxw = _box(ctx, spec)
    b = ts.layout(str(txt), 10 * maxw, "start", direction="rtl" if lang == "he" else "auto")
    w0 = b.words[0]
    capx = -w0.font.getbbox("H", anchor="ls")[1]
    r = capx / (1 + math.cos(math.radians(36)))
    spacing = 2 * r * 1.12
    row_w = spacing * 4 + 2 * r
    gap = 0.45 * w0.px
    total_w = row_w + gap + b.w
    x0s, _, x1s, _ = ctx.rect
    al = spec.get("align", "center")
    x = (x0s + x1s) / 2 - total_w / 2 if al == "center" else _place_x(ctx, spec, total_w, False)
    el = _el(ctx, spec, "rating", "label")
    el.ts = ts
    base = b.lines[0]["base"]
    star_y = base - capx / 2
    accent = hexrgba(spec.get("accent", ctx.accent))
    for i in range(5):
        el.shapes.append(Shape("star", (x + r + spacing * i, star_y, r), colour=accent, at=0.1 + 0.05 * i, dur=0.15,
                               fill=max(0.0, min(1.0, score - i)), extra={"empty": spec.get("empty_star", "#FFFFFF55")}))
    el.items = [TextItem(b, x + row_w + gap - b.lines[0]["x0"], 0.0, delay=0.2, name="count")]
    _centre(ctx, spec, el, b.h)
    el.prepare_marks()
    el.info = {"variant": "compact", "star_h_px": r * (1 + math.cos(math.radians(36))), "cap_px": capx}
    return el


def rating(ctx: Ctx, spec: dict) -> Element:
    if spec.get("variant") == "compact":
        return rating_compact(ctx, spec)
    k = ctx.k
    lang = spec.get("lang", "en")
    quote_cap = float(spec.get("quote_cap", 0.03))
    qst = ctx.role("quote", **spec.get("quote_style", {}))
    qst = _lang_family(ctx, spec, dict(qst, size=ctx.size(quote_cap, qst["family"])))
    ts = Typesetter(ctx.ts.lib, k, styles={"strong": dict(qst, weight=min(800, int(qst["weight"]) + 200))}, base=qst, canvas_k=ctx.ts.canvas_k)
    _, _, maxw = _box(ctx, spec)
    q = str(spec["quote"])
    if spec.get("quote_marks", True) and lang != "he":
        q = "“" + q + "”"
    qb = ts.layout(q, maxw, "start", 1.18, int(spec.get("max_lines", 4)), direction="rtl" if lang == "he" else "auto")
    el = _el(ctx, spec, "rating", "quote")
    el.ts = ts
    rtl = qb.rtl
    x = _place_x(ctx, spec, maxw, rtl)
    qi = TextItem(qb, x, 0.0, name="quote")
    # stars: height = the quote's cap height
    w0 = qb.words[0]
    capq = -w0.font.getbbox("H", anchor="ls")[1] if not w0.rtl else -w0.font.getbbox("ל", anchor="ls")[1]
    r = capq / (1 + math.cos(math.radians(36))) * float(spec.get("star_scale", 1.0))
    score = float(spec.get("stars", 5.0))
    gap_q = 0.55 * w0.px
    count_st = _lang_family(ctx, spec, ctx.role("label", size=qst["size"] * float(spec.get("count_scale", 0.72)), tracking=0, case="as_is", weight=700, text_role="rating_and_count",
                                                 colour=spec.get("colour", ctx.colour)))
    cts = Typesetter(ctx.ts.lib, k, base=count_st, canvas_k=ctx.ts.canvas_k)
    count_txt = spec.get("count")
    if count_txt is None and "reviews" in spec:
        count_txt = f"{fmt_number(score, lang, 1)} · {fmt_number(int(spec['reviews']), lang)} {spec.get('reviews_word', 'reviews')}"
    accent = hexrgba(spec.get("accent", ctx.accent))
    star_y = qb.h + gap_q + capq / 2 + r * 0.1
    star_w = 2 * r * 1.0
    spacing = star_w * 1.12
    row_w = spacing * 4 + star_w
    stars = []
    for i in range(5):
        cx = (x + r + spacing * i) if not rtl else (x + maxw - r - spacing * i)
        fill = max(0.0, min(1.0, score - i))
        stars.append(Shape("star", (cx, star_y, r), colour=accent, at=0.25 + 0.06 * i, dur=0.17, fill=fill,
                           extra={"empty": spec.get("empty_star", "#FFFFFF55")}))
    el.shapes += stars
    below = 0.0
    if count_txt:
        avail = maxw - row_w - 0.45 * w0.px
        cb = cts.layout(str(count_txt), 10 * maxw, "start", direction="rtl" if rtl else "auto")
        if cb.w <= avail:  # on the stars row, its baseline on the stars' bottom
            cx0 = (x + row_w + 0.45 * w0.px) if not rtl else (x + maxw - row_w - 0.45 * w0.px - cb.w)
            cy0 = star_y + capq / 2 - cb.lines[0]["base"]
        else:  # too long for the row: directly under the stars, same left edge
            cb = cts.layout(str(count_txt), maxw, "start", direction="rtl" if rtl else "auto")
            cx0 = x if not rtl else x + maxw - cb.w
            cy0 = star_y + r + 0.3 * w0.px
            below = cy0 + cb.h - (star_y + r)
        ci = TextItem(cb, cx0 - cb.lines[0]["x0"], cy0, delay=0.35, name="count")
        el.items.append(ci)
    el.items.insert(0, qi)
    name = spec.get("name")
    nh = 0.0
    if name:
        nsize = max(qst["size"] * 0.55, ctx.size(0.018, ctx.roles["label"]["family"]))  # caps, never under 1.8% cap height
        # review round 3: heavier, and capitals set close (tight tracking reads better than spaced caps at this size)
        nst = _lang_family(ctx, spec, ctx.role("label", size=nsize, weight=700, tracking=int(spec.get("name_tracking", 40)), colour=spec.get("name_colour", ctx.colour), text_role="reviewer_name"))
        nts = Typesetter(ctx.ts.lib, k, base=nst, canvas_k=ctx.ts.canvas_k)
        nb = nts.layout(str(name), maxw, "start", direction="rtl" if rtl else "auto")
        ny = star_y + r + below + 0.55 * w0.px
        el.items.append(TextItem(nb, x, ny, delay=0.5, name="reviewer"))
        nh = ny + nb.h
    total_h = max(star_y + r + below, nh)
    _centre(ctx, spec, el, total_h)
    _scrim(ctx, spec, el)
    el.marks += [dict(m) for m in spec.get("marks", [])]
    el.prepare_marks()
    el.info = {"quote_cap_px": capq, "star_h_px": r * (1 + math.cos(math.radians(36))), "count_px": count_st["size"] * k,
               "quote_px": w0.px}
    return el


# ---------------------------------------------------------------- offer
def offer(ctx: Ctx, spec: dict) -> Element:
    variant = spec.get("variant", "loud")
    if variant not in ("loud", "eu_mid", "quiet"):
        raise CapabilityError("type: offer variant is loud, eu_mid or quiet")
    lang = spec.get("lang", "en")
    k = ctx.k
    acc = spec.get("accent", ctx.accent)
    col = spec.get("colour", ctx.colour)
    el = _el(ctx, spec, "offer", "number")
    _, _, maxw = _box(ctx, spec)
    rtl = lang == "he"
    num_txt = spec.get("number")
    if num_txt is None and "percent" in spec:
        if lang == "he":
            # the giant number keeps its true minus; with a benefit line the word goes there: "הנחה על ..." reads
            # "50% הנחה על ..." across the two rows
            num_txt = he_percent(-abs(float(spec["percent"])), False) if not spec.get("benefit") else f"{LRI}{fmt_number(abs(float(spec['percent'])), 'he')}%{PDI}"
            if spec.get("benefit") and not str(spec["benefit"]).startswith("הנחה"):
                spec = dict(spec, benefit="הנחה " + str(spec["benefit"]))
        else:
            num_txt = fmt_percent(-abs(float(spec["percent"])), lang)
    rows: list = []

    def T(role: str, text: str, size: float, delay: float = 0.0, **over) -> TextItem:
        st = _lang_family(ctx, spec, ctx.role(role, size=size, **over))
        ts = Typesetter(ctx.ts.lib, k, base=st, styles={n: _lang_family(ctx, spec, ctx.role(n)) for n in ctx.roles}, canvas_k=ctx.ts.canvas_k)
        b = ts.layout(text, maxw, "start", 1.05, 3, direction="rtl" if rtl else "auto")
        return TextItem(b, 0.0, 0.0, delay=delay, name=role)

    if variant == "loud":
        if spec.get("event"):
            rows.append(("event", T("label", str(spec["event"]), size_for_cap(0.022), 0.0, colour=col, text_role="offer_kicker_event")))
        num = T("number", str(num_txt), size_for_cap(float(spec.get("number_cap", 0.11))), 0.12, colour=acc)
        if spec.get("upto"):
            up = T("kicker", str(spec["upto"]), num.block.words[0].px / k * 0.42 * 0.5, 0.12, colour=col)
            rows.append(("upto", up))
        rows.append(("number", num))
        if spec.get("price") is not None:
            ptxt = fmt_price(float(spec["price"]), lang)
            pr = T("number", ptxt, size_for_cap(0.06), 0.3, colour=col, text_role="price")
            rows.append(("price", pr))
            if spec.get("was") is not None:
                was = T("qualifier", fmt_price(float(spec["was"]), lang), size_for_cap(0.022), 0.3, colour=col, opacity=0.8, text_role="struck_price")
                rows.append(("was", was))
        if spec.get("deadline"):
            rows.append(("deadline", T("label", str(spec["deadline"]), size_for_cap(0.035) * 0.6, 0.45, colour=col, text_role="qualifier")))
    elif variant == "eu_mid":
        size_n = size_for_cap(float(spec.get("number_cap", 0.13)))
        num = T("number", str(num_txt), size_n, 0.1, colour=acc)
        kick = T("kicker", str(spec["upto"]), size_for_cap(0.03), 0.1, colour=col) if spec.get("upto") else None
        room = maxw - ((kick.block.w + 0.25 * kick.block.words[0].px) if kick else 0.0)
        if num.block.w > room or len(num.block.lines) > 1:  # the giant number shrinks to fit beside its kicker, never wraps
            nw_one = Typesetter(ctx.ts.lib, k, base=_lang_family(ctx, spec, ctx.role("number", size=size_n)), canvas_k=ctx.ts.canvas_k).layout(str(num_txt), 10 * maxw, "start").w
            num = T("number", str(num_txt), size_n * min(1.0, 0.98 * room / max(1.0, nw_one)), 0.1, colour=acc)
        rows.append(("number", num))
        if kick:
            rows.append(("upto", kick))
        if spec.get("benefit"):
            rows.append(("benefit", T("qualifier", str(spec["benefit"]), size_for_cap(0.03), 0.35, colour=col, weight=300, text_role="statement_line")))
    else:
        sent = str(spec.get("sentence", f"[{num_txt}]{{number}} off the ritual"))
        st = _lang_family(ctx, spec, ctx.role("quote", size=ctx.size(0.03, ctx.roles["quote"]["family"]), colour=col))
        ts = Typesetter(ctx.ts.lib, k, base=st, styles={"number": dict(st, weight=600, scale=1.35, italic=False, colour=acc), "voice": _lang_family(ctx, spec, ctx.role("voice"))}, canvas_k=ctx.ts.canvas_k)
        b = ts.layout(sent, maxw, "start", 1.15, 3, direction="rtl" if rtl else "auto")
        rows.append(("sentence", TextItem(b, 0.0, 0.0, name="sentence")))
        if spec.get("line"):
            rows.append(("line", T("label", str(spec["line"]), size_for_cap(0.019), 0.4, colour=col)))
    if spec.get("legal"):
        rows.append(("legal", T("footnote", str(spec["legal"]), size_for_cap(float(spec.get("legal_cap", 0.015))), 0.45, colour=col)))
    x = _place_x(ctx, spec, maxw, rtl)
    names = [n for n, _ in rows]
    items = {n: it for n, it in rows}
    y = 0.0
    gap = 0.22 * size_for_cap(0.03) * k
    order = names
    if variant == "loud" and "upto" in items:
        order = [n for n in names if n != "upto"]
    for n in order:
        it = items[n]
        it.ox = x
        if n == "was" and "price" in items:
            continue
        it.oy = y
        y += it.block.h + gap
    if "upto" in items and variant == "loud":
        # "up to" sits directly above the number, attached (its baseline a small gap over the numeral's cap height)
        num, up = items["number"], items["upto"]
        nw = num.block.words[0]
        cap = -nw.font.getbbox("8", anchor="ls")[1]
        up.ox = x + num.block.lines[0]["x0"] - up.block.lines[0]["x0"] if not rtl else x + num.block.lines[0]["x1"] - up.block.lines[0]["x1"]
        up.oy = num.oy + num.block.lines[0]["base"] - cap - 0.12 * cap - up.block.lines[0]["base"] - up.block.lines[0]["desc"] * 0.2
        if up.oy < 0:
            shift = -up.oy
            for it in items.values():
                it.oy += shift
            y += shift
    if "upto" in items and variant == "eu_mid":
        # kicker beside the giant number, top-aligned to its cap height
        num, up = items["number"], items["upto"]
        nw = num.block.words[0]
        cap = -nw.font.getbbox("8", anchor="ls")[1]
        ub = up.block
        if not rtl:
            up.ox = x
            num.ox = x + ub.w + 0.25 * ub.words[0].px
        else:
            up.ox = x
            num.ox = x - (ub.w + 0.25 * ub.words[0].px)
        up.oy = num.oy + num.block.lines[0]["base"] - cap - up.block.lines[0]["base"] + up.block.lines[0]["asc"] * 0.75
        # move the rows under the number down below it (the kicker took no row)
        y2 = num.oy + num.block.h + gap
        for n in names[names.index("upto") + 1:]:
            items[n].oy = y2
            y2 += items[n].block.h + gap
        y = y2
    if "was" in items and "price" in items:
        pr, was = items["price"], items["was"]
        pb = pr.block
        was.oy = pr.oy + pb.lines[0]["base"] - was.block.lines[0]["base"]
        was.ox = x + pb.lines[0]["x1"] + 0.35 * was.block.words[0].px if not rtl else x - 0.35 * was.block.words[0].px - was.block.w
        el.marks.append({"kind": "strike", "word": None, "_item": "was", "at": 0.55, "colour": spec.get("strike_colour", col)})
    el.items = [it for n, it in rows]
    total_h = max((it.oy + it.block.h for it in el.items), default=0.0)
    if variant == "loud" and spec.get("band"):
        x0, y0, x1, y1 = (x - 40 * k, -30 * k, x + maxw + 40 * k, total_h + 30 * k)
        el.shapes.append(Shape("round_rect", (x0, y0, x1, y1), colour=hexrgba(spec["band"]), at=0.0, dur=0.2, extra={"radius": 18 * k}))
    _centre(ctx, spec, el, total_h)
    # the strike on the anchor price points at the was item's first word
    for mk in el.marks:
        if mk.get("_item") == "was":
            ws = el.words()
            mk["word"] = next(i for i, (it, _) in enumerate(ws) if it is items["was"])
            mk.pop("_item")
    el.marks += [dict(m) for m in spec.get("marks", [])]
    _scrim(ctx, spec, el)
    el.prepare_marks()
    el.info = {"number_px": items["number"].block.words[0].px if "number" in items else None, "rows": names}
    return el


# ---------------------------------------------------------------- claim + qualifier
def claim(ctx: Ctx, spec: dict) -> Element:
    k = ctx.k
    lang = spec.get("lang", "en")
    rtl = lang == "he"
    _, _, maxw = _box(ctx, spec)
    el = _el(ctx, spec, "claim", "statement")
    caps = (float(spec.get("claim_cap", 0.036)), float(spec.get("qualifier_cap", 0.018)), max(0.015, float(spec.get("fine_cap", 0.015))))
    rows = []
    for key, role, cap, delay in (("claim", "statement", caps[0], 0.0), ("qualifier", "qualifier", caps[1], 0.25), ("fine", "footnote", caps[2], 0.25)):
        if not spec.get(key):
            continue
        st = _lang_family(ctx, spec, ctx.role(role, size=size_for_cap(cap), colour=spec.get("colour", ctx.colour), **({"text_role": "claim"} if key == "claim" else {})))
        ts = Typesetter(ctx.ts.lib, k, base=st, styles={n: _lang_family(ctx, spec, ctx.role(n)) for n in ctx.roles}, canvas_k=ctx.ts.canvas_k)
        b = ts.layout(str(spec[key]), maxw, _align(spec, "start"), 1.1, 3, direction="rtl" if rtl else "auto")
        rows.append(TextItem(b, _place_x(ctx, spec, maxw, b.rtl), 0.0, delay=delay, name=key))
    if not rows:
        raise CapabilityError("type: a claim needs `claim`")
    y = 0.0
    for i, it in enumerate(rows):
        it.oy = y
        y += it.block.h + (0.35 if i == 0 else 0.25) * it.block.words[0].px
    el.items = rows
    _centre(ctx, spec, el, y)
    el.marks += [dict(m) for m in spec.get("marks", [])]
    _scrim(ctx, spec, el)
    el.prepare_marks()
    return el


# ---------------------------------------------------------------- tagged callout
def ring_radius(b, scale: float) -> float:
    """A ring that goes round the object: half its longer side, times `ring_scale` (1.1 leaves a margin)."""
    return 0.5 * max(b[2] - b[0], b[3] - b[1]) * float(scale)


class Follower(Element):
    """A callout that rides a tracked object: the ring stays centred on it and scales with its size, the leader runs
    from the ring's edge to the label tablet, and the tablet follows the object inside the safe zone. While the
    object is lost the callout waits (nothing drawn) and comes back with it."""

    def _steady(self, t: float, b) -> tuple[float, float, float]:
        """The ring's centre and radius, steadied (review round 3: the ring must not chase every jitter): the centre
        moves only when the object has moved more than a deadband (2% of the frame height), then eases there; the
        radius eases and changes only by more than 6%. A jump (a cut) resets it."""
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        r = ring_radius(b, self.info["ring_scale"])
        st = self.info.get("_st")
        H = self.info["frame_h"]
        if st is None or t < st["t"] or t - st["t"] > 0.25 or abs(cx - st["cx"]) + abs(cy - st["cy"]) > 0.25 * H:
            st = {"cx": cx, "cy": cy, "r": r, "tcx": cx, "tcy": cy, "tr": r, "t": t}
        else:
            dead = 0.02 * H
            if abs(cx - st["tcx"]) > dead or abs(cy - st["tcy"]) > dead:
                st["tcx"], st["tcy"] = cx, cy
            if abs(r - st["tr"]) > 0.06 * st["tr"]:
                st["tr"] = r
            dt = max(0.0, t - st["t"])
            a = 1 - math.exp(-dt / 0.18)  # about 0.18 s to settle
            st["cx"] += (st["tcx"] - st["cx"]) * a
            st["cy"] += (st["tcy"] - st["cy"]) * a
            st["r"] += (st["tr"] - st["r"]) * (1 - math.exp(-dt / 0.3))
            st["t"] = t
        self.info["_st"] = st
        return st["cx"], st["cy"], st["r"]

    def _place(self, t: float) -> bool:
        inf = self.info
        b = inf["scene"].box_at(inf["follow"], t)
        if b is None:
            inf.pop("_st", None)
            return False
        cx, cy, r = self._steady(t, b)
        ring, line_, tab = inf["parts"]
        tx0, ty0, tx1, ty1 = inf["tab0"]
        tw, th = tx1 - tx0, ty1 - ty0
        x0s, y0s, x1s, y1s = inf["rect"]
        gap = inf["gap"]
        obj = (b[0], b[1], b[2], b[3])

        def clear(x, y):
            return x0s <= x and x + tw <= x1s and y0s <= y and y + th <= y1s and not (x < obj[2] and obj[0] < x + tw and y < obj[3] and obj[1] < y + th)

        yc = min(max(cy - th / 2, y0s), y1s - th)
        order = ["right", "left"] if inf["side"] == "right" else ["left", "right"]
        cands = {"right": (cx + r + gap, yc), "left": (cx - r - gap - tw, yc),
                 "below": (min(max(cx - tw / 2, x0s), x1s - tw), cy + r + gap), "above": (min(max(cx - tw / 2, x0s), x1s - tw), cy - r - gap - th)}
        side = next((s_ for s_ in order + ["below", "above"] if clear(*cands[s_])), None)
        if side is None:  # nowhere clear of the object: the side with more room, kept inside the zone
            side = order[0] if (x1s - (cx + r)) >= ((cx - r) - x0s) else order[1]
        nx, ny = cands[side]
        nx, ny = min(max(nx, x0s), x1s - tw), min(max(ny, y0s), y1s - th)
        dx, dy = nx - tx0, ny - ty0
        for it, (ox, oy) in zip(self.items, inf["items0"], strict=True):
            it.ox, it.oy = ox + dx, oy + dy
        ring.geom = (cx, cy, r)
        tab.geom = (nx, ny, nx + tw, ny + th)
        if side in ("right", "left"):
            ly = min(max(cy, ny + 0.2 * th), ny + 0.8 * th)
            line_.geom = ((cx + r * 1.02) if side == "right" else (cx - r * 1.02), ly, nx if side == "right" else nx + tw, ly)
        else:
            lx = min(max(cx, nx + 0.2 * tw), nx + 0.8 * tw)
            line_.geom = (lx, (cy + r * 1.02) if side == "below" else (cy - r * 1.02), lx, ny if side == "below" else ny + th)
        inf["side_now"] = side
        return True

    def draw(self, frame, t):
        if not (self.start <= t < self.end) or not self._place(t):
            return None
        if super().draw(frame, t) is None:
            return None
        # the ring and leader are drawn on the product and follow it wherever it goes; the safe zone is checked on
        # the label (tablet and text), which is kept inside it
        g = self.info["parts"][2].geom
        return (int(g[0]), int(g[1]), int(g[2]), int(g[3]))


def callout(ctx: Ctx, spec: dict) -> Element:
    """A ring drawn round a point in the frame (or round a tracked object: `follow`), a leader line, and a white
    label tablet with up to three tiers."""
    k = ctx.k
    W, H = ctx.w, ctx.h
    scene = getattr(ctx, "scene", None)
    follow = spec.get("follow")
    if follow:
        if scene is None or follow not in scene.objects:
            raise CapabilityError(f"type: callout follows {follow!r}, which is not a tracked object (name it in `objects`)")
        t0 = float(spec["start"])
        b = scene.box_at(follow, t0)
        if b is None:
            raise CapabilityError(f"type: {follow!r} is not visible when its callout starts ({t0:.2f} s)")
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        r = ring_radius(b, spec.get("ring_scale", 1.25))
    else:
        px_, py_ = spec["point"]
        cx, cy = float(px_) * W, float(py_) * H
        r = float(spec.get("radius", 0.09)) * W
    side = spec.get("side", "right" if cx < W / 2 else "left")
    el = (Follower if follow else Element)(start=float(spec["start"]), end=float(spec["end"]), items=[], ts=ctx.ts, mi=_motions(ctx, spec)[0],
                                           mo=_motions(ctx, spec)[1], shadow=float(spec.get("shadow", 0.0)), kind="callout", role="label",
                                           name=el_name(spec, "callout"))
    ring_col = hexrgba(spec.get("ring_colour", "#FFFFFF"))
    ring = Shape("ring", (cx, cy, r), colour=ring_col, at=0.0, dur=0.35, draw_on=True, behind=False, width=4.5 * k,
                 extra={"wobble": 0.02, "sweep": 370.0, "ease": "out_expo"})
    el.shapes.append(ring)
    tiers = [t for t in (spec.get("kicker"), spec.get("label"), spec.get("latin")) if t]
    if not tiers:
        raise CapabilityError("type: a callout needs a label")
    ink = spec.get("text_colour", "#1B1714")
    sizes = [size_for_cap(0.012), size_for_cap(0.02), size_for_cap(0.013)]
    items = []
    y = 0.0
    names = [n for n, t in zip(("kicker", "label", "latin"), (spec.get("kicker"), spec.get("label"), spec.get("latin")), strict=True) if t]
    for n, txt in zip(names, tiers, strict=True):
        i = ("kicker", "label", "latin").index(n)
        base = ctx.role("kicker", size=sizes[i], colour=ink, text_role="callout_sub_line") if n == "kicker" else ctx.role("statement", size=sizes[i], colour=ink, weight=700, role="callout") if n == "label" else ctx.role("voice", size=sizes[i], colour=ink, text_role="callout_sub_line")
        ts = Typesetter(ctx.ts.lib, k, base=_lang_family(ctx, spec, base), canvas_k=ctx.ts.canvas_k)
        b_ = ts.layout(str(txt), 0.42 * W, "left", 1.05, 2)
        items.append(TextItem(b_, 0.0, y, delay=0.45 + 0.08 * len(items), name=n))
        y += b_.h + 0.22 * b_.words[0].px
    tw = max(it.block.w for it in items)
    padx, pady = 0.022 * W, 0.012 * H
    th = y - 0.22 * items[-1].block.words[0].px
    gap = 0.07 * W
    if side == "right":
        tx = cx + r + gap
    else:
        tx = cx - r - gap - tw - 2 * padx
    ty = cy - th / 2 - pady
    x0s, y0s, x1s, y1s = ctx.rect
    tx = min(max(tx, x0s), x1s - tw - 2 * padx)
    ty = min(max(ty, y0s), y1s - th - 2 * pady)
    for it in items:
        it.ox = tx + padx - it.block.lines[0]["x0"]
        it.oy += ty + pady
    el.items = items
    lx0 = cx + (r if side == "right" else -r) * 1.02
    lx1 = tx if side == "right" else tx + tw + 2 * padx
    line_ = Shape("line", (lx0, cy, lx1, cy), colour=ring_col, at=0.3, dur=0.2, draw_on=True, behind=False, width=3 * k)
    tab = Shape("round_rect", (tx, ty, tx + tw + 2 * padx, ty + th + 2 * pady), colour=hexrgba(spec.get("tablet", "#FFFFFFF2")),
                at=0.42, dur=0.17, extra={"radius": 0.012 * W})
    el.shapes += [line_, tab]
    el.shadow = float(spec.get("shadow", 0.0))
    if follow:
        el.info.update({"scene": scene, "follow": follow, "ring_scale": float(spec.get("ring_scale", 1.25)), "frame_h": H, "parts": (ring, line_, tab),
                        "tab0": tab.geom, "items0": [(it.ox, it.oy) for it in items], "rect": ctx.rect, "side": side, "gap": gap,
                        "follows": follow})
    el.prepare_marks()
    return el


# ---------------------------------------------------------------- counters
class Counter(Element):
    """Numbers that change every frame: rebuilt per frame in fixed digit columns (no wobble)."""

    def _rebuild(self, t):
        self.items = self.info["build"](t)
        dx, dy = self.info.get("moved", (0.0, 0.0))
        for it in self.items:
            it.ox += dx
            it.oy += dy

    def draw(self, frame, t):
        if self.start <= t < self.end:
            self._rebuild(t)
        return super().draw(frame, t)

    def bounds(self):
        if not self.items:
            self._rebuild(self.end - 1e-3)
        return super().bounds()


def _digits_block(ts: Typesetter, text: str, st: dict) -> list[Word]:
    """Words per character with a fixed slot for digits (tabular), so a counting number does not wobble."""
    f = ts.font(st)
    dw = max(f.getlength(d) for d in "0123456789")
    out = []
    x = 0.0
    for ch in text:
        w = ts.word(ch, st) if not ch.isspace() else None
        if w is None:
            x += f.getlength(" ") * 0.6
            continue
        slot = dw if ch.isdigit() else w.w
        w.x = x + (slot - w.w) / 2
        x += slot
        out.append(w)
    return out


def counter(ctx: Ctx, spec: dict) -> Element:
    from .runs import Block

    k = ctx.k
    variant = spec.get("variant", "number")
    lang = spec.get("lang", "en")
    acc = spec.get("accent", ctx.accent)
    col = spec.get("colour", ctx.colour)
    el = Counter(start=float(spec["start"]), end=float(spec["end"]), items=[], ts=ctx.ts, mi=_motions(ctx, spec)[0], mo=_motions(ctx, spec)[1],
                 shadow=float(spec.get("shadow", 0.0)), kind="counter", role="number")
    _, _, maxw = _box(ctx, spec)
    x = _place_x(ctx, spec, maxw, lang == "he")
    _, y0r, _, y1r = ctx.rect
    count_dur = float(spec.get("count_dur", 1.2))
    v0, v1 = float(spec.get("from", 0)), float(spec.get("to", 28))
    ease = M.ease_fn("out_cubic")
    nst = _lang_family(ctx, spec, ctx.role("number", size=size_for_cap(float(spec.get("number_cap", 0.07))), colour=acc, text_role="data_number"))
    lst = _lang_family(ctx, spec, ctx.role("label", size=size_for_cap(0.018), colour=col, text_role="data_label"))
    ts = Typesetter(ctx.ts.lib, k, base=nst, canvas_k=ctx.ts.canvas_k)
    lts = Typesetter(ctx.ts.lib, k, base=lst, canvas_k=ctx.ts.canvas_k)
    t_count = float(spec.get("count_at", 0.3))

    def value(t: float) -> float:
        p = (t - el.start - t_count) / max(1e-3, count_dur)
        if variant == "calendar":
            p = max(0.0, min(1.0, p))  # a day per step at even pace (a calendar flips, it does not ease)
            return v0 + (v1 - v0) * p
        return v0 + (v1 - v0) * ease(max(0.0, min(1.0, p)))

    label = spec.get("label", "")
    prefix, suffix = str(spec.get("prefix", "")), str(spec.get("suffix", ""))
    lab_b = lts.layout(str(label), maxw, "start") if label else None
    cells = []
    if variant == "calendar":
        n = int(spec.get("days", 28))
        cols = 7
        rows_n = math.ceil(n / cols)
        gw = min(maxw, 0.62 * ctx.w)
        cs = gw / cols
        gx = x + (maxw - gw) / 2 if spec.get("align", "center") == "center" else x
        for i in range(n):
            r_, c_ = divmod(i, cols)
            cells.append((gx + c_ * cs + 0.08 * cs, r_ * cs + 0.08 * cs, gx + (c_ + 1) * cs - 0.08 * cs, (r_ + 1) * cs - 0.08 * cs))
        grid_h = rows_n * cs
    else:
        grid_h = 0.0

    num_h = ts.font(nst).getmetrics()[0] + ts.font(nst).getmetrics()[1]
    top_num = grid_h + (0.04 * ctx.h if cells else 0.0)
    total_h = top_num + num_h + (lab_b.h + 0.02 * ctx.h if lab_b else 0.0)
    cy = y0r + (y1r - y0r) * float(spec.get("y", 0.5))
    top = min(max(cy - total_h / 2, y0r), y1r - total_h)

    for i, (a, b_, c, d) in enumerate(cells):
        day = i + 1
        on_t = t_count + (day - v0) / max(1e-3, (v1 - v0)) * count_dur if day > v0 else 0.0
        el.shapes.append(Shape("cell", (a, b_ + top, c, d + top), colour=hexrgba(acc), at=max(0.0, on_t), dur=0.12, fill=1.0 if day <= v1 else 0.0,
                               extra={"outline": spec.get("cell_outline", "#FFFFFF66"), "radius": 0.18 * (c - a)}, width=2 * k))
    el.shapes.append(Shape("rect", (x, top, x + 1, top + 1), colour=(0, 0, 0, 0), at=0.0, dur=0.0))  # anchors the bounds

    def build(t: float) -> list[TextItem]:
        v = value(t)
        txt = prefix + (fmt_number(round(v), lang) if variant != "calendar" else str(int(math.floor(v + 1e-6)))) + suffix
        if variant == "calendar":
            txt = str(spec.get("day_word", "Day")) + " " + txt
        ws = _digits_block(ts, txt, nst)
        fixed_w = sum(ts.font(nst).getlength("8") for _ in fmt_number(v1, lang)) + ts.font(nst).getlength(prefix + suffix + str(spec.get("day_word", "Day")) + " ")
        asc = ts.font(nst).getmetrics()[0]
        for w in ws:
            w.base = asc
            w.line = 0
            w.index = 0
        for i, w in enumerate(ws):
            w.index = i
        width_now = (ws[-1].x + ws[-1].w) if ws else 0.0
        anchor = spec.get("anchor", "left")
        dx = 0.0 if anchor == "left" else (fixed_w - width_now)
        if spec.get("align", "center") == "center":
            dx = (maxw - fixed_w) / 2 + (0.0 if anchor == "left" else fixed_w - width_now)
        blk = Block(words=ws, lines=[{"base": asc, "x0": 0, "x1": width_now, "asc": asc, "desc": ts.font(nst).getmetrics()[1], "words": list(range(len(ws)))}],
                    w=width_now, h=num_h, rtl=False)
        items = [TextItem(blk, x + dx, top + top_num, name="number")]
        if lab_b:
            lx = x + (maxw - lab_b.w) / 2 - lab_b.lines[0]["x0"] if spec.get("align", "center") == "center" else x
            items.append(TextItem(lab_b, lx, top + top_num + num_h + 0.02 * ctx.h, delay=0.2, name="label"))
        return items

    el.info = {"build": build}
    el.items = build(el.start)
    return el


BUILDERS = {"line": line, "hook": hook, "rating": rating, "offer": offer, "claim": claim, "callout": callout, "counter": counter}


def build(ctx: Ctx, spec: dict) -> Element:
    kind = spec.get("kind", "line")
    if kind not in BUILDERS:
        raise CapabilityError(f"type: element kind is one of {', '.join(BUILDERS)}")
    if not {"start", "end"} <= set(spec) or float(spec["end"]) <= float(spec["start"]):
        raise CapabilityError(f"type: a {kind} element needs start and end (end after start)")
    return BUILDERS[kind](ctx, spec)
