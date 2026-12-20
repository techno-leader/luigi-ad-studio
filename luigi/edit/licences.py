"""Licence gate: every model a capability uses must be in licences.json, and client work only uses models whose
status is ok (commercial use allowed) or api (vendor-hosted). A model that is not in the registry is blocked: adding
it means reading its licence first.

    mode "client"  ok, api                      (anything else raises LicenceBlocked)
    mode "rd"      ok, api, agreement, nc, gpl  (allowed, and the result's licence string says R&D ONLY)
"""
from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

CLIENT_OK = {"ok", "api"}
STATUSES = {"ok", "api", "agreement", "nc", "gpl"}


class LicenceBlocked(RuntimeError):
    pass


@lru_cache(maxsize=1)
def registry() -> dict:
    data = json.loads(resources.files("luigi.edit").joinpath("licences.json").read_text(encoding="utf-8"))
    models = data["models"]
    for k, v in models.items():
        if v.get("status") not in STATUSES:
            raise ValueError(f"licences.json: {k} has unknown status {v.get('status')!r}")
    return models


def lookup(model: str) -> dict | None:
    """The registry entry; a versioned name ("luigi/text-rules@<hash>") is looked up without its version."""
    return registry().get(model) or (registry().get(model.split("@", 1)[0]) if "@" in model else None)


def check(models: list[str], mode: str = "client") -> str:
    """Raise LicenceBlocked if any model may not be used in this mode; return a one-line licence summary."""
    if mode not in ("client", "rd"):
        raise ValueError("mode must be 'client' or 'rd'")
    parts, blocked, rd_only = [], [], False
    for m in models:
        e = lookup(m)
        if e is None:
            blocked.append(f"{m} (not in the licence registry; read its licence and add it to luigi/edit/licences.json)")
            continue
        parts.append(f"{m}: {e['licence']}")
        if e["status"] not in CLIENT_OK:
            if mode == "client":
                blocked.append(f"{m} ({e['status']}: {e['licence']})")
            else:
                rd_only = True
    if blocked:
        raise LicenceBlocked("not allowed in client work: " + "; ".join(blocked))
    summary = "; ".join(parts) or "no models"
    return ("R&D ONLY, not for client films. " + summary) if rd_only else summary
