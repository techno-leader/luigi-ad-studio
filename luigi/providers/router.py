"""Pick a provider per capability.

A workspace sets a preference order (default fal, higgsfield, local) and may pin a capability to one provider
("video": "higgsfield"). `--provider mock` swaps everything for placeholders. A capability nobody can serve is
an error before any money is spent, never a surprise halfway through a film.
"""
from __future__ import annotations

from pathlib import Path

from .base import CAPS, Provider, ProviderError, load_catalog
from .fal import FalProvider
from .higgsfield import HiggsfieldProvider
from .local import LocalProvider, MockProvider

REGISTRY = {"fal": FalProvider, "higgsfield": HiggsfieldProvider, "local": LocalProvider, "mock": MockProvider}
DEFAULT_ORDER = ["fal", "higgsfield", "local"]


class Router:
    def __init__(self, order: list[str] | None = None, pins: dict[str, str] | None = None, catalog_overrides: dict | None = None,
                 env_file: Path | None = None, only: str | None = None, instances: dict[str, Provider] | None = None):
        cat = load_catalog(catalog_overrides)
        self.instances: dict[str, Provider] = dict(instances or {})
        names = [only] if only else (order or DEFAULT_ORDER)
        for n in names:
            if n not in REGISTRY:
                raise ProviderError(f"unknown provider {n!r} (known: {', '.join(REGISTRY)})")
        self.order = names
        self.pins = dict(pins or {}) if not only else {}
        for p, n in self.pins.items():
            if p not in CAPS:
                raise ProviderError(f"unknown capability {p!r} in provider pins")
            if n not in REGISTRY:
                raise ProviderError(f"unknown provider {n!r} pinned for {p}")
        for n in set(self.order) | set(self.pins.values()):
            if n not in self.instances:
                cls = REGISTRY[n]
                self.instances[n] = cls(cat, env_file=env_file) if n in ("fal", "higgsfield") else cls(cat)

    def get(self, cap: str) -> Provider:
        if cap not in CAPS:
            raise ProviderError(f"unknown capability {cap!r}")
        if cap in self.pins:
            p = self.instances[self.pins[cap]]
            if not p.supports(cap):
                raise ProviderError(f"{p.name} is pinned for {cap} but does not support it")
            if not p.available():
                raise ProviderError(f"{p.name} is pinned for {cap} but has no credentials")
            return p
        for n in self.order:
            p = self.instances[n]
            if p.supports(cap) and p.available():
                return p
        raise ProviderError(f"no available provider can do {cap!r} (order: {', '.join(self.order)}); add a key or pick another provider")

    def can(self, cap: str) -> bool:
        try:
            self.get(cap)
            return True
        except ProviderError:
            return False

    def table(self) -> dict[str, str]:
        out = {}
        for c in CAPS:
            try:
                out[c] = self.get(c).name
            except ProviderError:
                out[c] = "-"
        return out
