"""Style registry. Styles are looked up by name from this fixed table only (no dynamic imports of user strings)."""
from __future__ import annotations

from .base import Ctx, Style
from .classic import Luxe, Manifesto, Native
from .claymation import Claymation
from .oner import Oner
from .recipe import Recipe

STYLES: dict[str, type[Style]] = {s.name: s for s in (Claymation, Oner, Recipe, Native, Luxe, Manifesto)}


def get(name: str) -> Style:
    if name not in STYLES:
        raise KeyError(f"unknown style {name!r} (known: {', '.join(sorted(STYLES))})")
    return STYLES[name]()


__all__ = ["STYLES", "Ctx", "Style", "get"]
