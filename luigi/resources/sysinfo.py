"""What this machine has right now: memory available, free disk, CPU, and which Adobe apps are installed or running.

Each reading has a test and qualification override, so low memory, low disk and a busy Adobe can be simulated in a real
worker process without starving the machine:

    LUIGI_RES_FAKE_MEM_GB=1.2          available memory in GB
    LUIGI_RES_FAKE_DISK_GB=4           free disk in GB on every volume
    LUIGI_RES_FAKE_ADOBE=premiere,mediaencoder:exporting
    LUIGI_RES_FAKE_FILE=<path.json>    the same three keys (mem_gb, disk_gb, adobe), re-read on every call, so a
                                       running worker can be squeezed and released from outside

Nothing here needs admin rights or writes anything.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess  # nosec B404: argv lists only, fixed system tools
from pathlib import Path

GB = 1024 ** 3

ADOBE_APPS = {"premiere": "Adobe Premiere Pro", "aftereffects": "Adobe After Effects", "mediaencoder": "Adobe Media Encoder",
              "photoshop": "Adobe Photoshop"}
# Process names per app (macOS executable names and Windows image names, lower case, matched as substrings).
ADOBE_PROCS = {"premiere": ("adobe premiere pro", "premiere pro"), "aftereffects": ("after effects", "afterfx"),
               "mediaencoder": ("adobe media encoder", "media encoder"), "photoshop": ("adobe photoshop", "photoshop.exe")}
# Media Encoder counts as exporting while it uses more than this much CPU (percent of one core).
AME_EXPORT_CPU = 60.0


def _fake() -> dict:
    out = {}
    f = os.environ.get("LUIGI_RES_FAKE_FILE")
    if f:
        try:
            out.update(json.loads(Path(f).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    if os.environ.get("LUIGI_RES_FAKE_MEM_GB"):
        out["mem_gb"] = float(os.environ["LUIGI_RES_FAKE_MEM_GB"])
    if os.environ.get("LUIGI_RES_FAKE_DISK_GB"):
        out["disk_gb"] = float(os.environ["LUIGI_RES_FAKE_DISK_GB"])
    if "LUIGI_RES_FAKE_ADOBE" in os.environ:
        out["adobe"] = os.environ["LUIGI_RES_FAKE_ADOBE"]
    return out


def _run(argv: list[str], timeout: float = 10.0) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, timeout=timeout)  # noqa: S603  # nosec B603
        return r.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


# ---------------- memory
def mem_total_gb() -> float:
    sysname = platform.system()
    if sysname == "Darwin":
        out = _run(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip()
        return int(out) / GB if out.isdigit() else 0.0
    if sysname == "Windows":
        return _win_mem()[0]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return 0.0


def mem_available_gb() -> float:
    """Memory a new process could use without pushing the machine into swap (free + reclaimable)."""
    f = _fake()
    if "mem_gb" in f:
        return float(f["mem_gb"])
    sysname = platform.system()
    if sysname == "Darwin":
        # The kernel's own measure (what memory_pressure reports as "free percentage"): it counts reclaimable file
        # cache and compressible pages the way macOS does before it starts to swap.
        lvl = _run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"]).strip()
        if lvl.isdigit():
            return int(lvl) / 100.0 * mem_total_gb()
        out = _run(["/usr/bin/vm_stat"])
        m = re.search(r"page size of (\d+) bytes", out)
        page = int(m.group(1)) if m else 16384
        pages = {k.strip().lower(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", out, re.M)}
        n = sum(pages.get(k, 0) for k in ("pages free", "pages inactive", "pages speculative", "pages purgeable"))
        return n * page / GB
    if sysname == "Windows":
        return _win_mem()[1]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return 0.0


def _win_mem() -> tuple[float, float]:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    s = MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):  # type: ignore[attr-defined]
        return 0.0, 0.0
    return s.ullTotalPhys / GB, s.ullAvailPhys / GB


# ---------------- disk
def disk_free_gb(path: str | os.PathLike) -> float:
    f = _fake()
    if "disk_gb" in f:
        return float(f["disk_gb"])
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / GB
    except OSError:
        return 0.0


# ---------------- CPU
def cpu() -> dict:
    sysname = platform.system()
    name = platform.processor() or platform.machine()
    if sysname == "Darwin":
        name = _run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]).strip() or name
    elif sysname == "Windows":
        name = os.environ.get("PROCESSOR_IDENTIFIER", name)
    return {"name": name, "cores": os.cpu_count() or 1, "arch": platform.machine()}


# ---------------- Adobe
def adobe_installed() -> dict[str, str]:
    """{app key: version} for the Adobe video apps on this machine (read only)."""
    out: dict[str, str] = {}
    sysname = platform.system()
    if sysname == "Darwin":
        for app in sorted(Path("/Applications").glob("Adobe */Adobe *.app")):
            key = next((k for k, v in ADOBE_APPS.items() if app.name.startswith(v)), None)
            if not key:
                continue
            plist = app / "Contents" / "Info.plist"
            ver = ""
            try:
                import plistlib

                ver = str(plistlib.loads(plist.read_bytes()).get("CFBundleShortVersionString", ""))
            except (OSError, ValueError, Exception):  # noqa: BLE001 (a damaged plist only loses the version)
                ver = ""
            if key not in out or ver > out[key]:
                out[key] = ver or app.name
    elif sysname == "Windows":
        roots = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Adobe"]
        for root in roots:
            for d in sorted(root.glob("Adobe *")) if root.is_dir() else []:
                key = next((k for k, v in ADOBE_APPS.items() if d.name.startswith(v)), None)
                if key:
                    out[key] = d.name.replace(ADOBE_APPS[key], "").strip() or d.name
    return out


def adobe_running() -> dict[str, dict]:
    """{app key: {"cpu": percent, "exporting": bool}} for running Adobe video apps. Media Encoder counts as exporting
    while it is busy (above AME_EXPORT_CPU percent CPU)."""
    f = _fake()
    if "adobe" in f:
        out = {}
        for part in filter(None, (x.strip() for x in str(f["adobe"]).split(","))):
            name, _, flag = part.partition(":")
            out[name] = {"cpu": 100.0 if flag == "exporting" else 1.0, "exporting": flag == "exporting"}
        return out
    procs: list[tuple[str, float]] = []
    if platform.system() == "Windows":
        for line in _run(["tasklist", "/fo", "csv", "/nh"]).splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if parts and parts[0]:
                procs.append((parts[0].lower(), 0.0))
    else:
        for line in _run(["/bin/ps", "-A", "-o", "%cpu=,comm="]).splitlines():
            m = re.match(r"\s*([\d.]+)\s+(.*)$", line)
            if m:
                procs.append((m.group(2).lower(), float(m.group(1))))
    out: dict[str, dict] = {}
    for key, names in ADOBE_PROCS.items():
        hits = [c for n, c in procs if any(x in n for x in names)]
        if hits:
            c = max(hits)
            out[key] = {"cpu": c, "exporting": key == "mediaencoder" and c > AME_EXPORT_CPU}
    return out
