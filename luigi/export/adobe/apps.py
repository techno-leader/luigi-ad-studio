"""Which Adobe apps are installed on this machine, read from disk. Nothing is launched.

    installed("premiere")      -> [{"app": "premiere", "version": "27.0.1", "build": "7", "os": "mac", "path": ...}]
    installed("aftereffects")  -> [...]

macOS reads each app's Info.plist (CFBundleVersion is version.build). On Windows nothing is read yet (the laptop run,
PR 9): the caller passes the version by hand, and an empty list means "not known here", never "not installed".
"""
from __future__ import annotations

import plistlib
import sys
from pathlib import Path

NAMES = {"premiere": "Adobe Premiere Pro", "aftereffects": "Adobe After Effects"}


def installed(app: str, roots: list[Path] | None = None) -> list[dict]:
    if app not in NAMES:
        raise ValueError(f"unknown app {app}")
    if sys.platform != "darwin" and roots is None:
        return []
    out = []
    for root in roots or [Path("/Applications"), Path.home() / "Applications"]:
        for plist in sorted(root.glob(f"{NAMES[app]}*/{NAMES[app]}*.app/Contents/Info.plist")) if root.is_dir() else []:
            if "Render Engine" in plist.parts[-3]:
                continue
            try:
                with open(plist, "rb") as f:
                    info = plistlib.load(f)
            except (OSError, plistlib.InvalidFileException, ValueError):
                continue
            version = str(info.get("CFBundleShortVersionString") or "")
            full = str(info.get("CFBundleVersion") or "")
            build = full[len(version) + 1:] if version and full.startswith(version + ".") else None
            if version:
                out.append({"app": app, "version": version, "build": build or None, "os": "mac", "path": str(plist.parents[1])})
    return out
