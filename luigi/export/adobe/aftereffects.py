"""The After Effects runner (B7.2): run one Luigi script in After Effects with no click and read its result file.

Rules (B7 plan, section 5 and decision 3):
    - Luigi never changes After Effects' preferences. Its scripts can save or export only when a person has turned on
      "Allow Scripts to Write Files and Access Network" (Settings, Scripting and Expressions); `scripting_allowed()`
      reads that setting from the preferences file, read-only, and the runner refuses while it is off or unknown.
    - Luigi does not launch After Effects (decision 3 is open): the runner refuses unless it is already running.
      It never quits After Effects and never answers a dialog. A script that does not write its result in time is
      reported, nothing more is sent.
    - The runner works only with `LUIGI_AE=1` in the environment, so no test or command reaches After Effects by
      accident.

On macOS the script goes in by AppleScript (`DoScriptFile`). Windows (`AfterFX.exe -r`) is not wired: PR 9.
"""
from __future__ import annotations

import json
import os
import re
import subprocess  # noqa: S404  (osascript and pgrep only, with fixed arguments)
import sys
import time
from pathlib import Path

from . import apps as APPS

PREF = "Pref_SCRIPTING_FILE_NETWORK_SECURITY"


class Refused(RuntimeError):
    """The runner will not send anything to After Effects. Nothing was run."""


def prefs_files(version: str | None = None) -> list[Path]:
    """After Effects' own preference text files on this Mac, newest version first (read only)."""
    base = Path.home() / "Library/Preferences/Adobe/After Effects"
    dirs = [base / version] if version else sorted((d for d in base.glob("*") if d.is_dir()), key=lambda d: d.name, reverse=True) if base.is_dir() else []
    return [f for d in dirs for f in sorted(d.glob("Adobe After Effects * Prefs*.txt"))]


def scripting_allowed(version: str | None = None, files: list[Path] | None = None) -> bool | None:
    """True when the scripting preference reads on, False when it reads off, None when it cannot be read. Only the
    newest version's files are read unless one is named."""
    for f in files if files is not None else prefs_files(version):
        try:
            m = re.search(r'"' + PREF + r'"\s*=\s*"?([0-9A-Fa-f]+)"?', f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        if m:
            return int(m.group(1), 16) != 0
    return None


def running(app_path: str) -> bool:
    """Is this After Effects running? Asked of the process list (pgrep); nothing is launched."""
    exe = Path(app_path) / "Contents/MacOS"
    names = [p.name for p in exe.glob("*")] if exe.is_dir() else []
    for n in names or ["After Effects"]:
        r = subprocess.run(["/usr/bin/pgrep", "-f", str(exe / n) if names else n], capture_output=True, check=False)  # noqa: S603
        if r.returncode == 0:
            return True
    return False


def ready(env: dict | None = None) -> tuple[dict | None, str]:
    """(the After Effects install to use, "") when the runner may send a script, else (None, why)."""
    env = os.environ if env is None else env
    if env.get("LUIGI_AE") != "1":
        return None, "LUIGI_AE=1 is not set: Luigi sends nothing to After Effects"
    if sys.platform != "darwin":
        return None, "the After Effects runner is wired on macOS only (Windows comes with the laptop run, PR 9)"
    found = APPS.installed("aftereffects")
    if len(found) != 1:
        return None, f"{len(found)} After Effects installs found here: the runner needs exactly one"
    ae = found[0]
    allowed = scripting_allowed(".".join(ae["version"].split(".")[:2]))
    if allowed is not True:
        return None, ("After Effects' setting \"Allow Scripts to Write Files and Access Network\" is "
                      + ("off" if allowed is False else "not readable") + ": a person turns it on (Settings, Scripting and Expressions); Luigi does not")
    if not running(ae["path"]):
        return None, "After Effects is not running: open it yourself (Luigi does not launch it while decision 3 is open)"
    return ae, ""


def applescript(app_path: str, script: Path) -> list[str]:
    """The osascript call that hands After Effects one script file."""
    q = str(script).replace("\\", "\\\\").replace('"', '\\"')
    a = str(app_path).replace("\\", "\\\\").replace('"', '\\"')
    return ["/usr/bin/osascript", "-e", f'tell application "{a}" to DoScriptFile "{q}"']


def run(jsx: str, work: str | os.PathLike, name: str, result: str | os.PathLike, timeout: float = 300, env: dict | None = None) -> dict:
    """Write the script under `work`, hand it to the running After Effects, and wait for its result file (which the
    script itself writes). Returns the result. Raises Refused when the runner may not send it, TimeoutError when no
    result came back in time (After Effects may be showing a dialog: Luigi does not answer it)."""
    ae, why = ready(env)
    if ae is None:
        raise Refused(why)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    res = Path(result)
    if res.exists():
        res.unlink()
    script = work / f"{name}.jsx"
    script.write_text(jsx, encoding="utf-8")
    subprocess.run(applescript(ae["path"], script), capture_output=True, check=False, timeout=timeout)  # noqa: S603  (osascript only)
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if res.is_file():
            try:
                return json.loads(res.read_text(encoding="utf-8"))
            except ValueError:
                pass  # still being written
        time.sleep(0.5)
    raise TimeoutError(f"After Effects wrote no result in {timeout:.0f} s (it may be showing a dialog; Luigi does not answer it)")
