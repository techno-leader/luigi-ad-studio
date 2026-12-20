"""Brand rules the engine enforces, read from the brand's pack (brands/<id>/brand.json `logo`): where its logo may sit.

    logo_box("<brand id>", None, 1440, 2560)  ->  ([x, y, w, h], "50% 0%")   # top centre, 72 px in from the top edge

The logo sits at the top of the screen, `margin` in from the edges (not inside a platform's safe area: the brand's
rule, Ravindra 27 Nov 2026). A position the brand does not allow raises CapabilityError. The box is the logo's slot as
frame fractions; the image is fitted inside it (contain) and pinned to the box's top edge, to its right edge for
top_right, through `object-position`.
"""
from __future__ import annotations

import re
from pathlib import Path

from .. import brandpack
from .contract import CapabilityError

POSITIONS = ("top_center", "top_right")


def brands(root=None) -> dict:
    """The brands whose pack gives a logo rule: {id: {name, logo}}. `root`: the workspace whose brand_packs/ are read
    (none: LUIGI_WORKSPACE), so a workspace that set up without the shipped packs does not read them here either."""
    out = {}
    for bid in brandpack.ids(root):
        b = (brandpack.pack(bid, root) or {}).get("brand") or {}
        if isinstance(b.get("logo"), dict):
            out[bid] = {"name": b.get("name") or bid, "logo": b["logo"]}
    return out


def rule(brand: str, root=None) -> dict:
    """The logo rule of the brand, or of the nearest brand above it with one (a house brand with no rule of its own
    places its logo by its parent's rule)."""
    have = brands(root)
    b = next((have[p["id"]] for p in brandpack.family(str(brand).lower(), root) if p["id"] in have), None)
    if b is None:
        raise CapabilityError(f"brand {brand!r} has no logo rule in its brand pack (brands/<id>/brand.json; known: {', '.join(have) or 'none'})")
    return b


def logo_owner(brand: str, root=None) -> str:
    """The brand whose logo an ad for `brand` shows: its own, unless its pack says `logo_in_ads.own: false`, then its
    parent's (a house brand whose ads carry the parent company's logo; its pack records who decided it)."""
    fam = brandpack.family(str(brand).lower(), root)
    for i, pk in enumerate(fam):
        rule_ = (pk.get("brand") or {}).get("logo_in_ads") or {}
        if rule_.get("own", True) is not False:
            return pk["id"]
        if rule_.get("use", "parent") != "parent" or i + 1 >= len(fam):
            raise CapabilityError(f"{(pk.get('brand') or {}).get('name') or pk['id']} ads show no logo of their own, and its pack names no parent whose logo they carry")
    return str(brand).lower()


def check_logo(brand: str, logo_brand: str | None = None, root=None, file=None) -> str:
    """Refuse a logo the brand's ads may not carry, and return whose logo they carry. `logo_brand` (optional) says whose
    logo the image is: another brand's than the owner is refused. For a brand whose ads carry the parent's logo, a logo
    file whose name names the brand itself (its id or its name) is refused as well, so its own logo is never placed
    by mistake; with nothing said, the logo is taken to be the owner's."""
    brand = brandpack.find(brand, root) or str(brand).lower()
    owner = logo_owner(brand, root)
    asked = brandpack.find(logo_brand, root) or (str(logo_brand).lower() if logo_brand else None)
    if asked is not None and asked != owner:
        raise CapabilityError(f"{brand} ads carry the {owner} logo, not the {asked} logo")
    if file and owner != brand:
        flat = lambda x: re.sub(r"[^a-z0-9]", "", str(x).lower())    # noqa: E731
        stem = flat(Path(str(file)).stem)
        own = (brandpack.pack(brand, root) or {}).get("brand") or {}
        names = {flat(brand), *(flat(w) for w in re.findall(r"[A-Za-z0-9]{4,}", str(own.get("name") or "")))} - {"", *(flat(w) for w in re.findall(r"[A-Za-z0-9]{4,}", str(((brandpack.pack(owner, root) or {}).get("brand") or {}).get("name") or "")))}
        if any(n and len(n) >= 4 and n in stem for n in names):
            raise CapabilityError(f"{Path(str(file)).name} looks like the {brand} logo; {brand} ads carry the {owner} logo, never their own")
    return owner


def aspect_of(W: float, H: float) -> str:
    r = H / W
    return "9:16" if abs(r - 16 / 9) < 0.05 else "4:5" if abs(r - 1.25) < 0.03 else "other"


def edge_margin(brand: str, W: float, root=None) -> float:
    """The logo's distance from the top and side edges of the screen, in px."""
    return float(rule(brand, root)["logo"].get("margin", 0.05)) * W


def logo_position(brand: str, position: str | None, root=None) -> str:
    r = rule(brand, root)["logo"]
    pos = position or r["positions"][0]
    if pos not in r["positions"]:
        raise CapabilityError(f"{rule(brand, root)['name']} logo goes {' or '.join(p.replace('_', ' ') for p in r['positions'])} only "
                              f"(brand rule, brand pack), not {pos.replace('_', ' ')}")
    return pos


def logo_box(brand: str, position: str | None, W: float, H: float, root=None) -> tuple[list[float], str]:
    """The logo's box (frame fractions) and its CSS object-position, measured from the screen's top and side edges."""
    r = rule(brand, root)["logo"]
    pos = logo_position(brand, position, root)
    mx = edge_margin(brand, W, root) / W  # from the screen edge, not a platform safe area
    my = edge_margin(brand, W, root) / H
    h = float(r["height"].get(aspect_of(W, H), r["height"]["other"]))
    w = min(float(r["width"]), 1.0 - 2 * mx)
    y = my
    if pos == "top_right":
        return [round(1.0 - mx - w, 6), round(y, 6), round(w, 6), round(h, 6)], "100% 0%"
    return [round(0.5 - w / 2, 6), round(y, 6), round(w, 6), round(h, 6)], "50% 0%"


def with_workspace(cap: str, params: dict, root) -> dict:
    """A capability's parameters with the workspace whose brand packs it reads (`brands_root`), for every capability that
    reads packs (sting, product, transition), unless the caller already named one. A workspace whose setup said no then
    reads no shipped pack for the logo, the end card or the stripe colours."""
    from .registry import get

    if root and "brands_root" in (get(cap).defaults or {}) and not (params or {}).get("brands_root"):
        return {**(params or {}), "brands_root": str(root)}
    return params or {}
