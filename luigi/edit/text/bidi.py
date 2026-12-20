"""A small Unicode bidi resolver for ad lines (Hebrew with numbers, prices and Latin brand words).

Pillow here has no libraqm, so its text is drawn left to right in the order given (the HarfBuzz path in shaping.py
shapes each run in its own direction and uses these levels to order the runs). This module turns a logical line into
visual order: the paragraph direction from the first strong letter, weak types resolved the way UAX #9 does for plain
text without embeddings (a number keeps its sign, separators and %/currency; numbers and Latin runs stay left to
right inside a right-to-left line), neutrals take the direction of their neighbours or the paragraph, levels, then
runs reversed from the highest level down, and mirrored brackets on right-to-left levels. Hebrew needs no shaping
(final forms are their own code points), so the visual string can be drawn as is.

It covers what ad lines contain (no explicit embeddings or isolates, no Arabic shaping). `visual_words` keeps each
word's characters together, which is what the word-level layout and motion need.
"""
from __future__ import annotations

import unicodedata

MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "<": ">", ">": "<", "«": "»", "»": "«", "‹": "›", "›": "‹"}


def is_rtl_char(ch: str) -> bool:
    o = ord(ch)
    return 0x0590 <= o <= 0x08FF or 0xFB1D <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF


def has_rtl(text: str) -> bool:
    return any(is_rtl_char(c) for c in text)


def bidi_class(ch: str) -> str:
    if is_rtl_char(ch):
        return "R"
    if ch.isdigit():
        return "EN"
    if ch in "+-−":
        return "ES"
    cat = unicodedata.category(ch)
    if ch in "%‰#°" or cat == "Sc":
        return "ET"
    if ch in ",.:/ " and not ch.isspace() or ch in ",.:/":
        return "CS"
    if ch.isspace():
        return "WS"
    if cat[0] in "LM":
        return "L"
    return "ON"


def base_direction(text: str) -> str:
    """rtl when the line has any Hebrew (an ad line led by a Latin brand name is still a Hebrew line), else the first
    strong letter's direction."""
    if has_rtl(text):
        return "rtl"
    for ch in text:
        c = bidi_class(ch)
        if c == "R":
            return "rtl"
        if c == "L":
            return "ltr"
    return "ltr"


def levels(text: str, base: str | None = None) -> list[int]:
    base = base or base_direction(text)
    para = 1 if base == "rtl" else 0
    t = [bidi_class(c) for c in text]
    n = len(t)
    # W4: a single separator between two numbers joins them (1,000  2.5  1/2)
    for i in range(1, n - 1):
        if t[i] in ("ES", "CS") and t[i - 1] == "EN" and t[i + 1] == "EN":
            t[i] = "EN"
    # W5: terminators (%, currency) next to a number become part of it
    for i in range(n):
        if t[i] == "ET":
            j = i
            while j < n and t[j] == "ET":
                j += 1
            k = i - 1
            if (j < n and t[j] == "EN") or (k >= 0 and t[k] == "EN"):
                for m in range(i, j):
                    t[m] = "EN"
    # a sign right before a number (-30%, +5) belongs to it
    for i in range(n - 1):
        if t[i] == "ES" and t[i + 1] == "EN" and (i == 0 or t[i - 1] in ("WS", "ON")):
            t[i] = "EN"
    # W7: a number after a Latin run (or in a left-to-right paragraph with no Hebrew before it) is L
    last = "L" if para == 0 else "R"
    for i in range(n):
        if t[i] in ("L", "R"):
            last = t[i]
        elif t[i] == "EN" and last == "L":
            t[i] = "L"
    # N1/N2: neutrals between two strong types of one direction take it (numbers count as R); else the paragraph's
    strong = ["R" if x in ("R", "EN") else x if x == "L" else None for x in t]
    i = 0
    while i < n:
        if strong[i] is not None:
            i += 1
            continue
        j = i
        while j < n and strong[j] is None:
            j += 1
        before = strong[i - 1] if i > 0 else ("R" if para else "L")
        after = strong[j] if j < n else ("R" if para else "L")
        d = before if before == after else ("R" if para else "L")
        for m in range(i, j):
            t[m] = d
        i = j
    out = []
    for x in t:
        if para == 0:
            out.append(1 if x == "R" else 2 if x == "EN" else 0)
        else:
            out.append(2 if x in ("L", "EN") else 1)
    return out


def order(text: str, base: str | None = None) -> list[int]:
    """Logical indices in visual (left to right) order."""
    lv = levels(text, base)
    idx = list(range(len(text)))
    if not lv:
        return idx
    hi = max(lv)
    lo = min(x for x in lv if x % 2 == 1) if any(x % 2 for x in lv) else hi + 1
    for level in range(hi, lo - 1, -1):
        i = 0
        while i < len(idx):
            if lv[idx[i]] >= level:
                j = i
                while j < len(idx) and lv[idx[j]] >= level:
                    j += 1
                idx[i:j] = idx[i:j][::-1]
                i = j
            else:
                i += 1
    return idx


def visual(text: str, base: str | None = None) -> str:
    lv = levels(text, base)
    return "".join(MIRROR.get(text[i], text[i]) if lv[i] % 2 else text[i] for i in order(text, base))


def visual_words(words: list[str], base: str | None = None) -> list[tuple[int, str]]:
    """Words of one line, logical order in; (logical index, visual string) out, left to right."""
    text = " ".join(words)
    base = base or base_direction(text)
    if base == "ltr" and not has_rtl(text):
        return list(enumerate(words))
    owner = []
    for wi, w in enumerate(words):
        owner += [wi] * len(w) + [-1]
    owner = owner[:-1] if owner else owner
    lv = levels(text, base)
    pos = {li: vi for vi, li in enumerate(order(text, base))}
    out = []
    for wi, w in enumerate(words):
        ids = [i for i in range(len(text)) if owner[i] == wi]
        if not ids:
            out.append((min(pos.values(), default=0), wi, w))
            continue
        ids.sort(key=lambda i: pos[i])
        out.append((pos[ids[0]], wi, "".join(MIRROR.get(text[i], text[i]) if lv[i] % 2 else text[i] for i in ids)))
    out.sort()
    return [(wi, s) for _, wi, s in out]
