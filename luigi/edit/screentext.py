"""What each capability puts on screen as words, declared once per capability from reading its renderer.

The editor's plan, its claims check and its written-copy trigger read these declarations to see every string a cut will
show, exactly as it is drawn: where a renderer joins a number with words (a counter's `to` with its `prefix` and
`suffix`, a ring's `value` as a percentage, a bar's value with the bars' `suffix`), the declaration returns the joined
string, through the same function the renderer uses (luigi/edit/typemotion/data.py counter_text, ring_text, bar_text).
A string the renderer falls back to when a key is left out (a phone screen's store name, compare's Before and After) is
drawn too, so it is declared with that default.

`screen_text(cap, params)` returns a list of Drawn for a declared capability, or None for one that has not declared
(the editor then walks every string in its parameters, luigi/editor/plan.py). Each Drawn says:
  path     where the string is, as a tuple of keys and indices under params (a joined string: the element's path)
  text     the string as drawn
  leaf     the one key a rewrite sets (None when the string is joined from several values: it can be struck, not retyped)
  strike   how to take it off the screen: ("drop", path) removes the element, item or layer at path from its list;
           ("pop", path) removes an optional key the renderer skips when absent; ("blank", path) sets "" where the
           renderer draws nothing for an empty string
  covers   every parameter path the string is made of (so the editor's safety net does not count them twice)
  default  True when the string is the renderer's own fallback, not a value in params
  fill     for a default kept in a list (compare's labels): the list to write before it is struck or retyped

SETTINGS names, per capability, the string keys that select or configure and are never drawn (a phone screen's
`screen` and `device`, a sting's `brand`, a matte's `source`). DIAGNOSTIC_ONLY names the capabilities whose only text is
in their own check strips, never in the picture. tests/test_b65_review4.py fails when a capability module draws text
and is in neither DECLARED nor DIAGNOSTIC_ONLY, and when a ui screen's text key in typemotion/ui.py is not declared.
"""
from __future__ import annotations

from typing import NamedTuple


class Drawn(NamedTuple):
    path: tuple
    text: str
    leaf: tuple | None
    strike: tuple
    covers: tuple = ()
    default: bool = False
    fill: tuple = ()          # (path, value): what to write first when the string is a default and the key is absent


def _s(v) -> str:
    return v if isinstance(v, str) else ""


def _leaf(out: list, node: dict, base: tuple, key: str, strike: str, default: str | None = None, drop: tuple | None = None, fmt=None):
    """A string drawn from node[key] (or the renderer's default when the key is absent)."""
    have = key in node and node[key] is not None
    if have and not isinstance(node[key], str):
        return
    v = node[key] if have else default
    if v is None or not str(v).strip():
        return
    p = base + (key,)
    how = ("drop", drop) if strike == "drop" else (strike, p)
    out.append(Drawn(p, fmt(str(v)) if fmt else str(v), p, how, (p,), not have))


# ------------------------------------------------------------------------------------------------ typemotion
UI_TEXT = {
    # screen: [(key, default)], read from luigi/edit/typemotion/ui.py (_build_review, _build_checkout, _build_notification)
    "review": [("url", "yourstore.com"), ("title", "Review Highlights"), ("subtitle", "Our Happy Customers!")],
    "checkout": [("store", "Your Store"), ("summary_label", "Order summary"), ("product", "Product name"),
                 ("variant", "100 ml"), ("free_label", "FREE"), ("code_placeholder", "Discount code or gift card"), ("apply", "Apply"),
                 ("code", "BFCM25"), ("subtotal_label", "Subtotal"), ("shipping_label", "Shipping"), ("shipping", "FREE"), ("total_label", "Total"),
                 ("currency_code", "USD"), ("button", "Pay now"), ("confirm", "Confirmation #A4821"), ("thanks", "Thank you, Maya!"),
                 ("done", "Your order is confirmed")],
    "notification": [("date", "Friday 28 November"), ("clock", "10:08")],
}
UI_JOINED = {"review": {"count", "count_label", "rating", "locale"},
             "checkout": {"gift_label", "gift", "discount_label", "price", "off", "currency", "locale"}}
UI_SETTINGS = {"screen", "device", "theme", "data", "accent", "star", "family", "entrance", "exit", "at", "width", "tap", "scroll", "stars", "verified",
               "currency", "locale", "image", "icon", "wallpaper", "wallpaper_depth", "wallpaper_scale", "wallpaper_focus", "wall", "platter", "each",
               "list_top", "bg", "card", "ink", "muted", "line"}     # read by ui.py and never drawn as words
UI_REVIEW_ITEM = [("name", "Customer"), ("where", "US"), ("title", "Great product"), ("text", ""), ("verified_label", "Verified Buyer")]
UI_NOTE_ITEM = [("title", ""), ("subtitle", None), ("body", ""), ("when", "now")]
UI_NOTE_DEFAULT = [{"icon": "chat", "title": "Your Store", "body": "Your order is on its way, with a free gift"}]


def _ui(out: list, s: dict, base: tuple):
    from .typemotion.data import fmt

    screen = s.get("screen", "review")
    d = s.get("data") if isinstance(s.get("data"), dict) else {}
    db = base + ("data",)
    whole = ("drop", base)                       # a phone screen draws its fields whatever they say: striking one strikes the screen
    for k, dflt in UI_TEXT.get(screen, []):
        _leaf(out, d, db, k, "drop", dflt, drop=base)
    loc = d.get("locale", "en") if isinstance(d.get("locale"), str) else "en"

    def num(v, dec, **kw):
        try:
            return fmt(float(v), dec, loc, **kw)
        except Exception:
            return None

    def money(v):
        cur = _s(d.get("currency")) or "$"
        return num(v, 2, prefix=cur if loc == "en" else "", suffix="" if loc == "en" else f" {cur}")

    if screen == "review":
        r = num(d.get("rating", 4.8), 1)
        if r:
            out.append(Drawn(db + ("rating",), r, None, whole, (db + ("rating",), db + ("locale",)), "rating" not in d))
        c = num(d.get("count", 12400), 0)
        if c:
            lab = _s(d.get("count_label")) or ("reviews" if "count_label" not in d else "")
            out.append(Drawn(db + ("count",), f"{c} {lab}", None, whole, (db + ("count",), db + ("count_label",)), "count" not in d and "count_label" not in d))
        for i, rv in enumerate(d.get("reviews") or []):
            if not isinstance(rv, dict):
                continue
            rb = db + ("reviews", i)
            for k, dflt in UI_REVIEW_ITEM:
                if k == "verified_label" and not rv.get("verified", True):
                    continue
                _leaf(out, rv, rb, k, "drop", dflt, drop=rb, fmt=(lambda t: f"“{t}”") if k == "title" else None)
    elif screen == "checkout":
        price, off = d.get("price", 45), d.get("off", 0.25)
        code = str(d.get("code", "BFCM25"))
        gl = d.get("gift_label", "Free gift")
        g = d.get("gift", "Mini size")
        if isinstance(gl, str) and isinstance(g, str):
            out.append(Drawn(db + ("gift",), f"{gl}: {g}", None, whole, (db + ("gift_label",), db + ("gift",)), "gift" not in d and "gift_label" not in d))
        dl = d.get("discount_label", "Discount")
        if isinstance(dl, str):
            out.append(Drawn(db + ("discount_label",), f"{dl} · {code}", None, whole, (db + ("discount_label",), db + ("code",)), "discount_label" not in d))
        t = money(price)
        if t:
            out.append(Drawn(db + ("price",), t, None, whole, (db + ("price",), db + ("currency",), db + ("locale",)), "price" not in d))
        try:
            disc = money(float(price) * float(off))
            tot = money(round(float(price) * (1 - float(off)), 2))
        except (TypeError, ValueError):
            disc = tot = None
        if disc:
            out.append(Drawn(db + ("off",), "−" + disc, None, whole, (db + ("off",),), "off" not in d))
        if tot:
            out.append(Drawn(db + ("price",), tot, None, whole, (db + ("price",), db + ("off",)), "price" not in d and "off" not in d))
    elif screen == "notification":
        items = d.get("items") if isinstance(d.get("items"), list) and d.get("items") else None
        for i, it in enumerate(items or UI_NOTE_DEFAULT):
            if not isinstance(it, dict):
                continue
            ib = db + ("items", i)
            for k, dflt in UI_NOTE_ITEM:
                if items is None:                # the screen's own message: struck with the screen
                    v = it.get(k, dflt)
                    if isinstance(v, str) and v.strip():
                        out.append(Drawn(db + ("items",), v, None, whole, (db + ("items",),), True))
                else:
                    _leaf(out, it, ib, k, "drop", dflt, drop=ib)


def _number(out: list, s: dict, base: tuple, fn, joined: tuple):
    try:
        t = fn(s)
    except Exception:          # a value the renderer would refuse: the check of the effect reports it
        return
    out.append(Drawn(base, t, None, ("drop", base), tuple(base + (k,) for k in joined)))


def _element(out: list, s: dict, base: tuple):
    from .typemotion import data as D

    kind = s.get("kind")
    if kind in ("text", "matte"):
        _leaf(out, s, base, "text", "drop", drop=base)
    elif kind == "path":
        _leaf(out, s, base, "text", "drop", drop=base)
        _leaf(out, s, base, "sep", "pop")                  # drawn between the copies (onpath.py unit_text)
        b = s.get("badge")
        if isinstance(b, dict) and isinstance(b.get("label"), dict):
            _leaf(out, b["label"], base + ("badge", "label"), "text", "pop")
    elif kind == "badge":
        _leaf(out, s, base, "text", "drop", drop=base)
        _leaf(out, s, base, "sep", "pop")                  # drawn between a crawl's repeats (badge.py)
        _leaf(out, s, base, "bottom", "pop")               # a seal's bottom line
        _leaf(out, s, base, "label", "pop")
        _leaf(out, s, base, "sub", "pop")
    elif kind == "callout":
        _leaf(out, s, base, "label", "drop", drop=base)
        _leaf(out, s, base, "sub", "pop")
    elif kind == "draw":
        _leaf(out, s, base, "label", "pop")
    elif kind == "counter":
        _number(out, s, base, D.counter_text, ("to", "prefix", "suffix", "decimals", "locale", "grouping"))
        _leaf(out, s, base, "label", "pop")
        _leaf(out, s, base, "source", "pop")
    elif kind == "ring":
        _number(out, s, base, D.ring_text, ("value", "prefix", "suffix", "decimals", "locale", "grouping"))
        _leaf(out, s, base, "label", "pop")
        _leaf(out, s, base, "source", "pop")
    elif kind == "bars":
        for j, it in enumerate(s.get("items") or []):
            if not isinstance(it, dict):
                continue
            ib = base + ("items", j)
            _leaf(out, it, ib, "label", "drop", drop=ib)
            _number(out, it, ib, lambda x: D.bar_text(s, x), ("value",))
            if out and out[-1].path == ib:
                out[-1] = out[-1]._replace(covers=out[-1].covers + (base + ("suffix",),))
        _leaf(out, s, base, "source", "pop")
    elif kind == "ui":
        _ui(out, s, base)


TM_KINDS = {"text", "matte", "path", "badge", "callout", "draw", "counter", "ring", "bars", "ui"}   # the element kinds _element declares


def typemotion(p: dict) -> list:
    out: list = []
    for i, s in enumerate(p.get("elements") or []):
        if isinstance(s, dict):
            _element(out, s, ("elements", i))
    return out


# ------------------------------------------------------------------------------------------------ motion spec layers
def _layers(out: list, layers, base: tuple):
    """luigi/edit/motion/spec.py: a layer of kind text draws its `text`; a group holds more layers."""
    for i, L in enumerate(layers or []):
        if not isinstance(L, dict):
            continue
        lb = base + (i,)
        if L.get("kind") == "text":
            _leaf(out, L, lb, "text", "drop", drop=lb)
        elif L.get("kind") == "group":
            _layers(out, L.get("layers"), lb + ("layers",))


def motion(p: dict) -> list:
    out: list = []
    sp = p.get("spec") if isinstance(p.get("spec"), dict) else {}
    _layers(out, sp.get("layers"), ("spec", "layers"))
    return out


# ------------------------------------------------------------------------------------------------ the other capabilities
def compare(p: dict) -> list:
    """caps/compare.py: two label pills, Before and After unless `labels` says otherwise."""
    labs = p.get("labels") if isinstance(p.get("labels"), list) else None
    out = []
    for i, t in enumerate(labs if labs is not None else ["Before", "After"]):
        if isinstance(t, str) and t.strip():
            path = ("labels", i)
            out.append(Drawn(path, t, path, ("blank", path), (path,), labs is None, (("labels",), ["Before", "After"]) if labs is None else ()))
    return out


def sting(p: dict) -> list:
    out: list = []
    _leaf(out, p, (), "tagline", "pop")
    return out


def product(p: dict) -> list:
    """caps/product.py: the end card's headline, sub line and offer (packshot mode), and any motion layers in `graphics`."""
    out: list = []
    ec = p.get("endcard") if isinstance(p.get("endcard"), dict) else {}
    for k in ("headline", "sub", "offer"):
        _leaf(out, ec, ("endcard",), k, "blank")
    _layers(out, p.get("graphics"), ("graphics",))
    return out


def composite(p: dict) -> list:
    """caps/composite.py: a layer with `text` draws it."""
    out: list = []
    for i, L in enumerate(p.get("layers") or []):
        if isinstance(L, dict):
            _leaf(out, L, ("layers", i), "text", "drop", drop=("layers", i))
    return out


def track(p: dict) -> list:
    """caps/track.py: a label pill per tracked point (an empty label draws no pill)."""
    out = []
    for i, t in enumerate(p.get("labels") or []):
        if isinstance(t, str) and t.strip():
            out.append(Drawn(("labels", i), t, ("labels", i), ("blank", ("labels", i)), (("labels", i),)))
    return out


def type_(p: dict, base: tuple = ()) -> list:
    """caps/typeset.py: each title's `text` (captions come from the transcript, not from params)."""
    out: list = []
    for i, ti in enumerate(p.get("titles") or []):
        if isinstance(ti, dict):
            _leaf(out, ti, base + ("titles", i), "text", "drop", drop=base + ("titles", i))
    return out


def deliver(p: dict) -> list:
    """caps/deliver.py: draws the titles of its `type` parameters through type."""
    return type_(p.get("type") or {}, ("type",)) if isinstance(p.get("type"), dict) else []


def split(p: dict) -> list:
    """caps/split.py draws no words: panels are clips or a colour field (a claim comes in as a motion overlay)."""
    return []


DECLARED = {"typemotion": typemotion, "motion": motion, "compare": compare, "sting": sting, "product": product, "composite": composite,
            "track": track, "type": type_, "deliver": deliver, "split": split}
SETTINGS = {
    "typemotion": {"screen", "device", "theme", "source", "icon", "image", "wallpaper", "wallpaper_depth", "wall", "currency", "locale"},
    "sting": {"brand"},
    "product": {"brand", "sku", "logo"},
    "matte": {"source"},
    "detect": {"phrases"},                      # what to look for in a clip; nothing is drawn
    "sound": {"source"},
    "deliver": {"name"},
}
DIAGNOSTIC_ONLY = {"analyse": "labels on its timeline strip", "colour": "labels on its vectorscope and swatches", "cutplan": "labels on its plan strip",
                   "time": "labels on its speed graph (caps/retime.py)", "saliency": "labels on its heat strip", "sound": "labels on its level graph"}


def screen_text(cap: str, params) -> list | None:
    fn = DECLARED.get(cap)
    if fn is None or not isinstance(params, dict):
        return None
    return fn(params)


def settings_of(cap: str) -> set:
    return SETTINGS.get(cap, set())


# ------------------------------------------------------------------------------------------------ what an agent may use
# B6.5 fifth review: an agent's blueprint may only use capabilities whose words Luigi can read before the cut, exactly as
# drawn. A person can still add anything in the editor. tests/test_b65_review5.py runs every allowed type motion kind
# with sentinel strings and numbers in its parameters and fails on a word drawn but not reported.
AGENT_CAPTURED = {"typemotion"}            # run with no pixels (typemotion/dryrun.py): the screen text is what it lays out
# Written out, never derived from TM_KINDS: declaring a new kind does not let an agent use it. A kind joins this list in
# the same change as its entry in the guard test (tests/test_b65_review5.py BASE), which fails for a listed kind it
# does not run.
AGENT_KINDS = frozenset({"text", "matte", "path", "badge", "callout", "draw", "counter", "ring", "bars", "ui"})
AGENT_TEXT_FREE = {"beats", "camera", "cleanplate", "depth", "faces", "flow", "ingest", "lift", "matte", "probe", "shots", "tags",
                   "transcript", "transition"}   # no text-drawing call anywhere in the module (the guard test scans it)
AGENT_STRIP_ONLY = {"colour": {"font", "vectorscope", "label", "sheet"}, "time": {"plot_curve", "plot_path"},
                    "split": {"layout_png"}}       # text only in these functions, which draw the capability's own check images
AGENT_REFUSED_WHY = "its words cannot yet be read before the cut, exactly as drawn"


def agent_allowed(cap: str) -> bool:
    return cap in AGENT_CAPTURED or cap in AGENT_TEXT_FREE or cap in AGENT_STRIP_ONLY


def render_params(params):
    """An effect's parameters as the engine reads them: the editor's `origin` claims (whose words a string is, on the
    effect or beside the text) are the plan's, not the renderer's, which refuses keys it does not know."""
    if isinstance(params, dict):
        return {k: render_params(v) for k, v in params.items() if k != "origin"}
    if isinstance(params, list):
        return [render_params(v) for v in params]
    return params
