"""Spec-layer taste checks: run on a film JSON before anything is generated. Free and deterministic.

    from luigi.judge.spec_lint import lint_film
    findings = lint_film(film, market="IL")
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ..media.typekit import SAFE_BOT, SAFE_TOP
from ..spec import Film

CAPTION_KINDS = {"caption", "sticker"}
LINE_KINDS = {"hook", "line", "title", "label", "step", "cta", "counter", "endcard"}
MAX_CAPTION_WORDS = 3
MAX_LINE_WORDS = 9
MIN_SIZE = 40
FIRST_HOLD_S = 2.5
IL_MARKETS = {"il", "isr", "israel"}
HEBREW = re.compile(r"[֐-׿]")
LATIN = re.compile(r"[A-Za-z]{2,}")
DASHES = ("—", "―")


@dataclass
class Finding:
    rule: str
    where: str
    detail: str
    layer: str = "spec"

    def as_dict(self) -> dict:
        return asdict(self)


def is_title_case(text: str) -> bool:
    words = [w for w in re.findall(r"[^\s/]+", text) if re.match(r"[^\W\d_]", w)]
    return all(w[0].isupper() for w in words) if words else True


def caption_case_ok(text: str) -> bool:
    """TY8 follows the text rules: a caption passes when its case is one the caption role allows (Ravindra's text page);
    with the rules off, the older house rule holds (Title Case)."""
    from ..edit.text import rules as TR

    r = TR.rules()
    if r is None or "caption" not in r.get("roles", {}):
        return is_title_case(text)
    allowed = set(r["roles"]["caption"].get("cases") or [])
    if not allowed or "as_written" in allowed:
        return True
    words = [w for w in re.findall(r"[^\s/]+", text) if re.match(r"[^\W\d_]", w)]
    checks = {"upper": text == text.upper(), "lower": text == text.lower(), "title": is_title_case(text),
              "sentence": bool(words) and words[0][0].isupper()}
    return any(checks.get(c, False) for c in allowed)


def lint_film(film: Film, market: str | None = None) -> list[Finding]:
    out: list[Finding] = []
    items = film.data.get("type") or []
    for i, item in enumerate(items):
        kind = item.get("kind")
        txt = str(item.get("text") or "")
        where = f"type[{i}] {kind} {txt[:32]!r}"
        size = item.get("size")
        if isinstance(size, (int, float)) and size < MIN_SIZE:
            out.append(Finding("TY5", where, f"size {size} px is under {MIN_SIZE} px"))
        words = len(txt.split())
        if kind in CAPTION_KINDS and words > MAX_CAPTION_WORDS:
            out.append(Finding("TY7", where, f"caption has {words} words (max {MAX_CAPTION_WORDS})"))
        elif kind in LINE_KINDS and words > MAX_LINE_WORDS:
            out.append(Finding("TY7", where, f"on-screen line has {words} words (max {MAX_LINE_WORDS})"))
        if kind in CAPTION_KINDS and txt and not HEBREW.search(txt) and not caption_case_ok(txt):
            out.append(Finding("TY8", where, "caption case is not one the text rules allow"))
        y = item.get("y")
        if isinstance(y, (int, float)) and not SAFE_TOP <= y <= SAFE_BOT:
            out.append(Finding("TY9", where, f"y {y} is outside the safe zone {SAFE_TOP}..{SAFE_BOT}"))
        if item.get("rotate") or item.get("tilt"):
            out.append(Finding("TY4", where, "type is rotated"))
    for line, _ in film.copy_lines():
        if any(d in line for d in DASHES):
            out.append(Finding("TY10", f"copy {line[:32]!r}", "em dash in copy"))
    leads = [it for it in items if it.get("kind") in ("hook", "title", "line", "caption") and float(it.get("at", 0)) <= 1.0]
    if leads:
        first = min(leads, key=lambda it: float(it.get("at", 0)))
        until = first.get("until", film.duration())
        hold = float(until) - float(first.get("at", 0))
        if hold < FIRST_HOLD_S:
            out.append(Finding("ED1", f"first line {str(first.get('text', ''))[:32]!r}",
                               f"holds {hold:.2f} s (min {FIRST_HOLD_S} s)"))
    m = (market or film.data.get("market") or "").lower()
    if m in IL_MARKETS:
        for i, item in enumerate(items):
            txt = str(item.get("text") or "")
            if txt and LATIN.search(txt) and not HEBREW.search(txt):
                out.append(Finding("TY13", f"type[{i}] {txt[:32]!r}", "English on screen in an Israel film"))
    return out
