"""API keys: found, never shown (module named keys to stay clear of the stdlib secrets module).

Lookup order for a key name (FAL_KEY, HF_KEY, HF_API_KEY, HF_API_SECRET, ...):
  1. the process environment
  2. the macOS login Keychain (generic password whose service is the key name), via /usr/bin/security
  3. the OS keyring through the optional `keyring` package (Windows Credential Manager, Secret Service)
  4. a `.env` file in the workspace, only if it is not readable by group or others (POSIX)

Every value found is registered with safety.register_secret so it is scrubbed from logs and error text.
Nothing here prints, logs or writes a key.
"""
from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess  # nosec B404: fixed argv to the OS keychain tool, no shell
from pathlib import Path

from . import safety

_CACHE: dict[str, str | None] = {}
NAME_OK = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _valid_name(name: str) -> bool:
    return bool(name) and len(name) <= 64 and set(name) <= NAME_OK


def _keychain(name: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    tool = "/usr/bin/security"
    if not os.path.exists(tool):
        return None
    try:
        r = subprocess.run([tool, "find-generic-password", "-s", name, "-w"], capture_output=True, text=True, timeout=10)  # noqa: S603  # nosec B603
    except (OSError, subprocess.TimeoutExpired):
        return None
    v = r.stdout.strip()
    return v or None


def _keyring(name: str) -> str | None:
    try:
        import keyring  # type: ignore
    except Exception:
        return None
    try:
        return keyring.get_password("luigi", name) or keyring.get_password(name, name)
    except Exception:
        return None


def _dotenv(name: str, env_file: Path | None) -> str | None:
    if env_file is None or not env_file.is_file():
        return None
    if os.name == "posix":
        mode = env_file.stat().st_mode
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PermissionError(f"{env_file} is readable by other users; run: chmod 600 {env_file}")
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip().removeprefix("export ").strip() == name:
            return v.strip().strip('"').strip("'") or None
    return None


def get(name: str, env_file: Path | None = None) -> str | None:
    """The key's value or None. Cached per process."""
    if not _valid_name(name):
        raise ValueError(f"bad key name {name!r}")
    if name in _CACHE:
        return _CACHE[name]
    v = os.environ.get(name) or _keychain(name) or _keyring(name) or _dotenv(name, env_file)
    safety.register_secret(v)
    _CACHE[name] = v
    return v


def has(name: str, env_file: Path | None = None) -> bool:
    try:
        return bool(get(name, env_file))
    except PermissionError:
        return False


def clear_cache() -> None:
    _CACHE.clear()


def keychain_available() -> bool:
    return platform.system() == "Darwin" and shutil.which("security") is not None
