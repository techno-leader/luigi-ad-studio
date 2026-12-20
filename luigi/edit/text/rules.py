"""Ravindra's text guidelines (set on the text page, 27 Nov 2026) as the rules every word is set under.

The page holds, per text role, a size range in px on the 1440-wide export, the typefaces, weights and cases allowed,
and global floors. The Typesetter asks `govern` for each word's style and `px_range` for its size, so a block's own
size (a cap height share, an auto-shrink step, a preset) can only land inside the role's range:

    size      clamped to the role's [min, max] (scaled to the canvas width) and to the global floor: 48 px, legal 44 px
    face      a family the role does not allow becomes the role's first installed face; Hebrew keeps its Hebrew face
    weight    snapped to the nearest weight the role allows; Larken stays within 400 to 600 (500 in the hook)
    case      a case the role does not allow becomes its first allowed case
    legibility  weight never changes with size (the page's "Weight changes with size: no")
    alignment not a rule: each block aligns for its use (left or right in a stacked block, centred alone, mirrored for
              Hebrew); the page's alignment only sets its own preview

Engine roles map to the page's roles (`ROLE_MAP`); a style's `text_role` names the page role directly where the engine
role is shared (a `number` is an offer number, a price or a data number). Roles with no rule (the italic voice word,
which scales with its line) are left as set. `LUIGI_TEXT_RULES` points at another rules file; `off` turns them off.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

EXPORT_W = 1440.0  # the page's sizes are px on the 1440-wide export
REF_W = 1080.0  # engine styles are px on a 1080-wide canvas

ROLE_MAP = {
    "statement": "statement_line",
    "hook": "hook_headline",
    "quote": "review_quote",
    "label": "kicker_eyebrow",
    "kicker": "kicker_eyebrow",
    "number": "offer_number",
    "qualifier": "qualifier",
    "footnote": "footnote_legal_source",
    "cta": "cta",
    "caption": "caption",
    "callout": "callout_label",
}
LEGAL = ("footnote_legal_source",)
LEGAL_MARGIN = 0.035  # legal's last baseline area ends 3.5% above the frame's foot, inside the bottom 20%
CASE_ALIAS = {"as_written": "as_is"}


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rules() -> dict | None:
    src = os.environ.get("LUIGI_TEXT_RULES", "")
    if src.lower() == "off":
        return None
    return _load(src or str(Path(__file__).with_name("text_rules.json")))


def role_of(st: dict) -> str | None:
    """The page role a style is set under, or None when no rule applies."""
    r = rules()
    if r is None:
        return None
    name = st.get("text_role") or ROLE_MAP.get(str(st.get("role", "")))
    return name if name in r["roles"] else None


def floor_px(role: str | None) -> float:
    """The global floor at 1440 wide: legal and #ad 44 px, everything else 48 px."""
    g = (rules() or {}).get("global", {})
    res = g.get("resolved", {})
    if role in LEGAL:
        return float(res.get("legalFloorPx", g.get("minLegal", 0)) or 0)
    return float(res.get("minAnyExceptLegalPx", g.get("minAny", 0)) or 0)


def px_range(st: dict, canvas_w: float) -> tuple[float, float] | None:
    """(min, max) px for this style on a canvas canvas_w wide, or None when the role has no size rule."""
    name = role_of(st)
    if name is None:
        return None
    rr = rules()["roles"][name]
    lo, hi = rr.get("sizeMin"), rr.get("sizeMax")
    f = canvas_w / EXPORT_W
    floor = floor_px(name)
    if lo is None and hi is None:
        return floor * f, float("inf")
    lo = float(lo if lo is not None else float(hi) * 0.75)
    hi = float(hi if hi is not None else lo * 1.3)
    lo = max(lo, floor)
    return lo * f, max(lo, hi) * f


def clamp_px(st: dict, px: float, canvas_w: float) -> float:
    """A word set smaller than its line on purpose (`scale` under 1: the two-tier caption's small words) keeps only the
    global floor; the role's range holds the line itself."""
    rg = px_range(st, canvas_w)
    if rg is None:
        return px
    lo, hi = rg
    if float(st.get("scale", 1.0)) < 1.0:
        lo = floor_px(role_of(st)) * canvas_w / EXPORT_W
    return min(max(px, lo), hi * max(1.0, float(st.get("scale", 1.0))))


def _nearest(v: int, allowed: list[int]) -> int:
    return min(allowed, key=lambda a: (abs(a - v), a))


def govern(st: dict, has_family, rtl: bool = False) -> dict:
    """The style with the role's faces, weights and case applied (sizes are clamped in px by the Typesetter).
    `has_family(name)` says whether a family is installed; a face that is not stays as set."""
    name = role_of(st)
    r = rules()
    if r is None:
        return st
    out = dict(st)
    g = r.get("global", {})
    if g.get("weight") == "no":
        out["legible"] = False
    if name is None:
        return out
    rr = r["roles"][name]
    fam = str(out.get("family", ""))
    faces = [f for f in rr.get("faces") or [] if has_family(f)]
    if faces and fam not in faces and not (rtl and fam in ("Assistant", "Frank Ruhl Libre")):
        out["family"] = faces[0]
    ws = [int(w) for w in rr.get("weights") or []]
    if out.get("family") == "Larken":
        lw = [int(w) for w in rr.get("larkenWeights") or g.get("resolved", {}).get("larkenWeights") or [400, 500, 600]]
        ws = [w for w in ws if w in lw] or lw
    if ws and int(out.get("weight", 600)) not in ws:
        out["weight"] = _nearest(int(out.get("weight", 600)), ws)
    cases = [CASE_ALIAS.get(c, c) for c in rr.get("cases") or []]
    if out.get("case") == "sentence_rest":
        pass  # a later word of a sentence-cased line, as written
    elif cases and out.get("case", "as_is") not in cases and out.get("case") != "auto":
        out["case"] = cases[0]
    return out


def legal_bottom() -> bool:
    """Legal and #ad go in the bottom 20% of the frame (the page's rule, with the 9:16 app-UI exemption)."""
    r = rules()
    return bool(r and "bottom 20%" in str(r.get("global", {}).get("resolved", {}).get("legalPlacement", "")))


def faces() -> set[str]:
    """Every family a role may be set in."""
    r = rules()
    return {f for rr in (r or {}).get("roles", {}).values() for f in rr.get("faces") or []}


def version() -> list[str]:
    """["luigi/text-rules@<hash>"] for the call's model list, or [] when the rules are off."""
    if rules() is None:
        return []
    import hashlib

    return [f"luigi/text-rules@{hashlib.sha256(json.dumps(rules(), sort_keys=True).encode()).hexdigest()[:10]}"]


def report() -> dict:
    """What the engine is following, for run reports."""
    r = rules()
    if r is None:
        return {"text_rules": "off"}
    return {"text_rules": "on", "roles": len(r["roles"]), "floor_px": floor_px(None), "legal_floor_px": floor_px(LEGAL[0])}
