"""What the type motion engine puts on screen as words, recorded while it lays them out (B6.5, fifth review).

Two records, both off unless a `recording()` is open (rendering is unchanged):
  said  the strings the engine's text objects are made with, as drawn: a TextBlock's text after the text rules, a
        Number's final value and every value it paints, a badge's ring words, bottom line, separator, centre label and
        sub line, a path's words, separator and badge label. These are the screen text the plan judges.
  laid  every string handed to glyphs.layout, the one place the engine turns text into glyphs. Nothing reaches the
        screen without passing it, so `uncaptured()` (laid strings no said string accounts for) is how the guard test
        proves the said record is complete (tests/test_b65_review5.py).
Each entry carries the index of the element being built or painted (Scene sets it).
"""
from __future__ import annotations

import contextlib
import threading

_local = threading.local()


class Recording:
    def __init__(self):
        self.said: list[tuple[int | None, str]] = []
        self.laid: list[tuple[int | None, str]] = []
        self.element: int | None = None
        self.errors: list[tuple[int | None, str]] = []


def _rec() -> Recording | None:
    return getattr(_local, "rec", None)


def said(text) -> None:
    r = _rec()
    if r is not None and text is not None:
        r.said.append((r.element, str(text)))


def laid(text) -> None:
    r = _rec()
    if r is not None:
        r.laid.append((r.element, str(text)))


def at(i: int | None) -> None:
    r = _rec()
    if r is not None:
        r.element = i


@contextlib.contextmanager
def recording():
    prev = _rec()
    _local.rec = Recording()
    try:
        yield _local.rec
    finally:
        _local.rec = prev


def _tokens(s: str) -> set[str]:
    return {t for t in s.split() if t}


def uncaptured(rec: Recording) -> list[tuple[int | None, str]]:
    """Laid strings that no said string of the same element accounts for: a single glyph (a counter's cell) must be a
    character of one; a longer string's words must all be words of the element's said strings (a crawl repeats its
    words and separator)."""
    by: dict = {}
    for i, s in rec.said:
        by.setdefault(i, []).append(s)
    out = []
    for i, s in rec.laid:
        mine = by.get(i, [])
        t = s.strip()
        if not t:
            continue
        if len(t) == 1:
            ok = any(t in m for m in mine)
        else:
            words = set().union(*(_tokens(m) for m in mine)) if mine else set()
            ok = _tokens(t) <= words
        if not ok:
            out.append((i, s))
    return out


# ---------------------------------------------------------------- the primitives under the record (B6.5, sixth and seventh reviews)
# Every library call that turns text or glyph ids into pixels or outlines. The engine reaches them only through
# glyphs.py, which draws the glyphs glyphs.layout made (and recorded); a call from anywhere else would put words on
# screen that the record never saw. `primitives()` hooks them while it is open and lists each call made outside glyphs.py.
TEXT_CLASS = r"^(?:Font\w*|Typeface|TextBlob\w*|Unicodes?|textlayout_\w+)$"   # skia classes that are about text, all of their methods
CANVAS_TEXT = r"Text|Glyph|String"                                                 # skia.Canvas methods that draw text
PRIMITIVES = (("PIL.ImageDraw", "ImageDraw", r"text"),
              ("PIL.ImageFont", "FreeTypeFont", r"."), ("PIL.ImageFont", "ImageFont", r"."), ("PIL.ImageFont", "TransposedFont", r"."),
              ("uharfbuzz", "Font", r"draw|glyph_color|paint"),
              ("subprocess", None, r"^(?:run|Popen|check_output|check_call)$"))
# Calls that measure text or make a font object and put nothing on screen: allowed anywhere. Every other text-related
# call outside glyphs.py fails the guard, including one this list has never heard of.
HARMLESS = r"^(?:measure\w*|get(?:Metrics|Size|Spacing|Bounds|Widths?|Typeface\w*|Edging|Hinting|Scale\w*|Skew\w*|Family\w*|Style\w*|Units\w*)|" \
           r"count\w*|is\w+|set\w+|Make\w*|RefDefault|legacyMakeTypeface|matchFamily\w*|unicharsToGlyphs|unicharToGlyph|getlength|getbbox|getmetrics|" \
           r"textlength|textbbox|font_variant|get_variation_axes|set_variation_axes|getname)$"
_ALLOWED = ("/typemotion/glyphs.py",)


def _outside_glyphs() -> str | None:
    """The first caller outside the hooks when no frame is in glyphs.py, else None."""
    import sys

    f, first = sys._getframe(2), None
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        if fn.endswith(_ALLOWED):
            return None
        if first is None and not fn.endswith("/typemotion/capture.py"):
            first = f"{fn.rsplit('/', 2)[-2]}/{fn.rsplit('/', 1)[-1]}:{f.f_lineno} {f.f_code.co_name}"
        f = f.f_back
    return first or "?"


@contextlib.contextmanager
def primitives():
    """Hook every text-related call (TEXT_CLASS and CANVAS_TEXT in skia, PRIMITIVES in PIL, HarfBuzz and ffmpeg) except
    the ones that only measure or make a font (HARMLESS), on this thread; yields the list of calls made outside glyphs.py
    as (call, caller). ffmpeg counts only when its arguments hold a drawtext filter."""
    import importlib
    import inspect
    import re as _re

    calls: list[tuple[str, str]] = []
    me = threading.get_ident()
    undo, seen = [], set()

    def hook(owner, name, label, only=None, static=False):
        if (owner, name) in seen:
            return
        seen.add((owner, name))
        orig = getattr(owner, name, None)
        if orig is None:
            return
        raw = inspect.getattr_static(owner, name)

        def wrapped(*a, **k):
            if threading.get_ident() == me and (only is None or only(a, k)):
                where = _outside_glyphs()
                if where is not None:
                    calls.append((label, where))
            return orig(*a, **k)

        try:
            setattr(owner, name, staticmethod(wrapped) if static else wrapped)
            undo.append((owner, name, raw))
        except (AttributeError, TypeError):
            calls.append((label, "cannot be hooked"))

    def drawtext(a, k):
        args = a[0] if a else k.get("args")
        return "drawtext" in (" ".join(map(str, args)) if isinstance(args, (list, tuple)) else str(args))

    harmless = _re.compile(HARMLESS)

    def every(owner, label, pattern):
        for n in dir(owner):
            if n.startswith("_") or not _re.search(pattern, n):
                continue
            raw = inspect.getattr_static(owner, n, None)
            if isinstance(raw, (property, type)) or not callable(getattr(owner, n, None)) or type(getattr(owner, n)).__name__ in ("int", "str"):
                continue
            if label.startswith("subprocess"):
                hook(owner, n, f"{label}{n}", drawtext)
            elif not harmless.match(n):
                hook(owner, n, f"{label}{n}", static=isinstance(raw, staticmethod))

    try:
        import skia

        for n in dir(skia):
            if _re.match(TEXT_CLASS, n) and isinstance(getattr(skia, n), type):
                every(getattr(skia, n), f"skia.{n}.", r".")
        every(skia.Canvas, "skia.Canvas.", CANVAS_TEXT)
    except ImportError:
        pass
    for mod, cls, pattern in PRIMITIVES:
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        owner = getattr(m, cls, None) if cls else m
        if owner is not None:
            every(owner, f"{mod}.{cls + '.' if cls else ''}", pattern)
    try:
        yield calls
    finally:
        for owner, name, orig in reversed(undo):
            setattr(owner, name, orig)
