"""Backends: where a capability call runs. Each capability lists its backends in order of preference; "auto" takes
the first one that is available on this machine. A named backend that is not available is an error before anything
runs, never a silent fallback.

    needs = "none"        plain Python and ffmpeg (always available)
            "cuda"|"mps"  the ML environment sees that GPU
            "cpu"         the ML environment exists (torch on CPU)
            "key:FAL_KEY" that key is in the keychain, the environment or the workspace .env

LUIGI_EDIT_BACKEND=<name> pins every capability that has a backend of that name (for example `local-cpu` to test).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .. import keys
from . import devices


@dataclass(frozen=True)
class Backend:
    name: str
    needs: str = "none"

    @property
    def device(self) -> str:
        """cuda, mps or cpu for an ML backend, '' otherwise."""
        return self.needs if self.needs in ("cuda", "mps", "cpu") else ""

    @property
    def hosted(self) -> bool:
        return self.needs.startswith("key:")


LOCAL = Backend("local", "none")
LOCAL_CUDA = Backend("local-cuda", "cuda")
LOCAL_MPS = Backend("local-mps", "mps")
LOCAL_CPU = Backend("local-cpu", "cpu")
FAL = Backend("fal", "key:FAL_KEY")
ML_LOCAL = (LOCAL_CUDA, LOCAL_MPS, LOCAL_CPU)


class BackendError(RuntimeError):
    pass


def available(b: Backend) -> tuple[bool, str]:
    if b.needs == "none":
        return True, "always"
    if b.needs in ("cuda", "mps", "cpu"):
        ok = devices.has(b.needs)
        return ok, ("ok" if ok else f"no {b.needs} in the ML environment")
    if b.hosted:
        k = b.needs.split(":", 1)[1]
        ok = keys.has(k)
        return ok, ("key present" if ok else f"{k} missing")
    return False, f"unknown requirement {b.needs!r}"


def choose(cap, want: str = "auto") -> Backend:
    names = [b.name for b in cap.backends]
    pin = os.environ.get("LUIGI_EDIT_BACKEND", "")
    if want == "auto" and pin in names:
        want = pin
    if want != "auto":
        b = next((x for x in cap.backends if x.name == want), None)
        if b is None:
            raise BackendError(f"{cap.name} has no backend {want!r} (has: {', '.join(names)})")
        ok, why = available(b)
        if not ok:
            raise BackendError(f"{cap.name}: backend {want} is not available here ({why})")
        return b
    reasons = []
    for b in cap.backends:
        ok, why = available(b)
        if ok:
            return b
        reasons.append(f"{b.name}: {why}")
    raise BackendError(f"{cap.name}: no backend available on this machine ({'; '.join(reasons)})")
