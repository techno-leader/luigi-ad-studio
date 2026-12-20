"""Capability registry: name -> instance. Capabilities register themselves when luigi.edit.caps is imported."""
from __future__ import annotations

from .contract import Capability, CapabilityError

_CAPS: dict[str, Capability] = {}


def register(cls):
    inst = cls()
    if not inst.name:
        raise ValueError(f"{cls.__name__} has no name")
    _CAPS[inst.name] = inst
    return cls


def unregister(name: str) -> None:
    _CAPS.pop(name, None)


def _load() -> None:
    from . import caps  # noqa: F401  (registers the built-in capabilities)


def get(name: str) -> Capability:
    _load()
    if name not in _CAPS:
        raise CapabilityError(f"unknown capability {name!r} (known: {', '.join(sorted(_CAPS))})")
    return _CAPS[name]


def all_caps() -> dict[str, Capability]:
    _load()
    return dict(sorted(_CAPS.items()))
