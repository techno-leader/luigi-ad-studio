"""The machine profile (B2.1): what this machine has, and what it can really use.

    luigi resources profile             detect (seconds): CPU, RAM, GPU/backend, disks, codecs, runtimes, Adobe
    luigi resources profile --measure   also measure (about a minute): usable accelerator memory, throughput,
                                        encode speed per master encoder, disk write speed

A detected GPU is not proof a model fits: `--measure` allocates accelerator memory in 512 MB steps until it fails or
reaches a cap, so the scheduler and the packs compare a model's measured need with this machine's measured memory.

The profile is written to <ml_home>/profile.json and, when a workspace is open, to its machine_profiles table.
LUIGI_FORCE_CPU=1 hides every GPU (the CPU-only tier is qualified on a GPU machine this way).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess  # nosec B404: argv lists only, fixed interpreter and tool paths
import time
import uuid
from pathlib import Path

from ..edit import devices
from . import sysinfo

TIERS = ("apple-gpu", "cuda-gpu", "cpu-only")

MEASURE = (
    "import json, sys, time\n"
    "out = {}\n"
    "try:\n"
    "    import torch\n"
    "except Exception as e:\n"
    "    print(json.dumps({'error': str(e)[:200]})); sys.exit(0)\n"
    "cap_gb = float(sys.argv[1])\n"
    "def sync(dev):\n"
    "    if dev == 'cuda': torch.cuda.synchronize()\n"
    "    elif dev == 'mps': torch.mps.synchronize()\n"
    "devs = ['cpu'] + (['cuda'] if torch.cuda.is_available() else []) + (['mps'] if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else [])\n"
    "for dev in devs:\n"
    "    d = {}\n"
    "    n = 2048; dt = torch.float32 if dev == 'cpu' else torch.float16\n"
    "    a = torch.randn(n, n, device=dev, dtype=dt); b = torch.randn(n, n, device=dev, dtype=dt)\n"
    "    (a @ b); sync(dev); t = time.perf_counter(); k = 5 if dev == 'cpu' else 20\n"
    "    for _ in range(k): c = a @ b\n"
    "    sync(dev); d['tflops'] = round(2 * n**3 * k / (time.perf_counter() - t) / 1e12, 3)\n"
    "    del a, b, c\n"
    "    if dev != 'cpu':\n"
    "        blocks, ok = [], 0.0\n"
    "        try:\n"
    "            while ok + 0.5 <= cap_gb:\n"
    "                x = torch.empty(int(0.5 * 2**30), dtype=torch.uint8, device=dev); x.fill_(1); sync(dev)\n"
    "                blocks.append(x); ok += 0.5\n"
    "        except Exception:\n"
    "            pass\n"
    "        d['usable_gb'] = ok; d['capped'] = ok + 0.5 > cap_gb\n"
    "        del blocks\n"
    "        if dev == 'cuda':\n"
    "            torch.cuda.empty_cache(); d['total_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)\n"
    "        else:\n"
    "            torch.mps.empty_cache()\n"
    "            r = getattr(torch.mps, 'recommended_max_memory', None)\n"
    "            if r: d['recommended_gb'] = round(r() / 2**30, 2)\n"
    "    out[dev] = d\n"
    "print(json.dumps(out))\n"
)


def profile_path() -> Path:
    return devices.ml_home() / "profile.json"


def machine_id() -> str:
    """A stable id for this machine: a hash of its hardware id (never shown raw)."""
    raw = ""
    sysname = platform.system()
    if sysname == "Darwin":
        m = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', sysinfo._run(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"]))
        raw = m.group(1) if m else ""
    elif sysname == "Windows":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as k:
                raw = str(winreg.QueryValueEx(k, "MachineGuid")[0])
        except OSError:
            raw = ""
    raw = raw or f"{platform.node()}:{uuid.getnode()}"
    return "m_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def force_cpu() -> bool:
    return os.environ.get("LUIGI_FORCE_CPU", "") == "1"


def _ffmpeg() -> str:
    from ..media import ffmpeg

    return ffmpeg.exe()


def codecs() -> dict:
    exe = _ffmpeg()
    ver = sysinfo._run([exe, "-hide_banner", "-version"]).splitlines()[:1]
    enc = sysinfo._run([exe, "-hide_banner", "-encoders"])
    dec = sysinfo._run([exe, "-hide_banner", "-decoders"])
    want_enc = ("libx264", "libx265", "prores_ks", "prores_videotoolbox", "h264_videotoolbox", "hevc_videotoolbox", "h264_nvenc", "hevc_nvenc",
                "h264_qsv", "aac", "pcm_s24le")
    want_dec = ("h264", "hevc", "prores", "vp9", "av1", "dnxhd")

    def has(text, name):
        return any(line.split()[1:2] == [name] for line in text.splitlines() if line.strip())

    return {"ffmpeg": ver[0] if ver else "", "encoders": [e for e in want_enc if has(enc, e)], "decoders": [d for d in want_dec if has(dec, d)]}


def runtimes() -> dict:
    out = {"python": platform.python_version()}
    p = devices.probe()
    out["ml_env"] = {"python": p.get("python", ""), "torch": p.get("torch", ""), "error": p.get("error", "")}
    try:
        from ..edit.motion import hyperframes

        out["motion"] = hyperframes.installed_version() or ""
    except Exception:  # noqa: BLE001 (a missing motion runtime is reported, not raised)
        out["motion"] = ""
    out["node"] = shutil.which("node") or ""
    out["blender"] = shutil.which("blender") or ""
    return out


def detect() -> dict:
    from ..pipeline import default_cache_root, in_cloud_folder

    p = devices.probe()
    cuda = bool(p.get("cuda")) and not force_cpu()
    mps = bool(p.get("mps")) and not force_cpu()
    cache = default_cache_root()
    vols = {"ml_home": devices.ml_home(), "cache": cache}
    disks = {k: {"path": str(v), "free_gb": round(sysinfo.disk_free_gb(v), 1), "cloud_synced": bool(in_cloud_folder(Path(v)))} for k, v in vols.items()}
    total = sysinfo.mem_total_gb()
    d = {
        "format": "luigi.machine/1", "machine": machine_id(), "detected": time.time(),
        "os": f"{platform.system()} {platform.release()}", "platform": f"{platform.system()} {platform.machine()}",
        "cpu": sysinfo.cpu(), "ram_gb": round(total, 1), "available_gb": round(sysinfo.mem_available_gb(), 1),
        "gpu": {"cuda": cuda, "cuda_name": p.get("cuda_name", "") if cuda else "", "cuda_mem_gb": round(p.get("cuda_mem_mb", 0) / 1024, 2) if cuda else 0,
                "mps": mps, "forced_cpu": force_cpu()},
        "disks": disks, "codecs": codecs(), "runtimes": runtimes(),
        "adobe": {"installed": sysinfo.adobe_installed(), "running": sorted(sysinfo.adobe_running())},
    }
    d["tier"] = tier(d)
    d["accel_gb"] = round(accel_gb(d), 2)
    return d


def tier(d: dict) -> str:
    g = d.get("gpu", {})
    if g.get("forced_cpu"):
        return "cpu-only"
    if g.get("cuda"):
        return "cuda-gpu"
    if g.get("mps"):
        return "apple-gpu"
    return "cpu-only"


def accel_gb(d: dict) -> float:
    """Accelerator memory a model may plan on: the measured usable amount when there is one, else a cautious estimate
    (CUDA: 85 percent of total; Apple: two thirds of RAM, the Metal default working set)."""
    m = d.get("measured", {})
    t = d.get("tier")
    if t == "cuda-gpu":
        return float(m.get("cuda", {}).get("usable_gb") or d["gpu"].get("cuda_mem_gb", 0) * 0.85)
    if t == "apple-gpu":
        mm = m.get("mps", {})
        return float(mm.get("recommended_gb") or mm.get("usable_gb") or d.get("ram_gb", 0) * 0.66)
    return 0.0


def measure(d: dict, cap_gb: float | None = None, log=print) -> dict:
    """Add measured numbers to a detected profile."""
    out: dict = {}
    py = devices.ml_python()
    if py and not force_cpu():
        cap = cap_gb or max(1.0, (d.get("gpu", {}).get("cuda_mem_gb") or d.get("ram_gb", 8) * 0.6))
        log(f"  accelerator: allocating up to {cap:.1f} GB in 512 MB steps")
        try:
            r = subprocess.run([str(py), "-I", "-c", MEASURE, str(cap)], capture_output=True, timeout=600, env=devices.ml_env())  # noqa: S603  # nosec B603
            out.update(json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1]))
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as e:
            out["error"] = str(e)[:200]
    log("  encoders: 5 s of 1080x1920 through each master encoder")
    out["encode_fps"] = encode_speed(d.get("codecs", {}).get("encoders", []))
    out["disk_write_mb_s"] = disk_speed(Path(d["disks"]["cache"]["path"]))
    out["measured"] = time.time()
    d["measured"] = out
    d["accel_gb"] = round(accel_gb(d), 2)
    return d


def encode_speed(encoders: list[str], seconds: float = 5.0) -> dict:
    exe = _ffmpeg()
    res = {}
    for enc, extra in (("libx264", ["-preset", "medium", "-crf", "18"]), ("prores_ks", ["-profile:v", "3"]), ("h264_videotoolbox", ["-b:v", "20M"]),
                       ("h264_nvenc", ["-b:v", "20M"])):
        if enc not in encoders:
            continue
        frames = int(seconds * 30)
        t = time.perf_counter()
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=1080x1920:rate=30:duration={seconds}",  # noqa: S603  # nosec B603
                            "-c:v", enc, *extra, "-f", "null", "-"], capture_output=True, timeout=300)
        if r.returncode == 0:
            res[enc] = round(frames / (time.perf_counter() - t), 1)
    return res


def disk_speed(folder: Path, mb: int = 256) -> float:
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f".luigi-disk-test-{os.getpid()}"
    block = os.urandom(1 << 20)
    t = time.perf_counter()
    try:
        with open(f, "wb") as fh:
            for _ in range(mb):
                fh.write(block)
            fh.flush()
            os.fsync(fh.fileno())
        return round(mb / (time.perf_counter() - t), 1)
    except OSError:
        return 0.0
    finally:
        f.unlink(missing_ok=True)


def save(d: dict, store=None) -> Path:
    p = profile_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    if store is not None:
        with store.tx() as db:
            db.execute("INSERT OR REPLACE INTO machine_profiles (machine, tier, profile, updated) VALUES (?, ?, ?, ?)",
                       (d["machine"], d["tier"], json.dumps(d), time.time()))
    return p


def load() -> dict | None:
    try:
        return json.loads(profile_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_MEMO: dict = {"t": 0.0, "key": None, "d": None}
MEMO_S = 60.0


def current(refresh: bool = False) -> dict:
    """The saved profile when it matches this machine and its forced-CPU setting; else a fresh detect (not measured).
    Remembered for a minute in this process (the scheduler asks on every capability call)."""
    key = (force_cpu(), str(profile_path()))
    if not refresh and _MEMO["key"] == key and time.time() - _MEMO["t"] < MEMO_S:
        return _MEMO["d"]
    d = _current(refresh)
    _MEMO.update({"t": time.time(), "key": key, "d": d})
    return d


def _current(refresh: bool) -> dict:
    d = None if refresh else load()
    if d is None or d.get("machine") != machine_id() or bool(d.get("gpu", {}).get("forced_cpu")) != force_cpu():
        d = detect()
        if d is not None and load() and load().get("machine") == d["machine"]:
            old = load()
            if "measured" in old and bool(old.get("gpu", {}).get("forced_cpu")) == force_cpu():
                d["measured"] = old["measured"]
    d["accel_gb"] = round(accel_gb(d), 2)
    return d


def summary(d: dict) -> list[str]:
    g = d["gpu"]
    lines = [f"machine   : {d['machine']}  tier {d['tier']}" + ("  (GPU hidden: LUIGI_FORCE_CPU=1)" if g.get("forced_cpu") else ""),
             f"os        : {d['os']} ({d['platform']})",
             f"cpu       : {d['cpu']['name']}, {d['cpu']['cores']} cores",
             f"memory    : {d['ram_gb']} GB total, {d['available_gb']} GB available now",
             "gpu       : " + (f"CUDA {g['cuda_name']} {g['cuda_mem_gb']} GB" if g.get("cuda") else "Apple GPU (unified memory)" if g.get("mps") else "none usable"),
             f"accel     : {d.get('accel_gb', 0)} GB usable for models" + ("" if d.get("measured") else " (estimate; run with --measure)")]
    for k, v in d["disks"].items():
        lines.append(f"disk      : {k} {v['free_gb']} GB free at {v['path']}" + ("  CLOUD SYNCED: move it" if v["cloud_synced"] else ""))
    c = d["codecs"]
    lines.append(f"encoders  : {', '.join(c['encoders']) or 'none found'}")
    r = d["runtimes"]
    lines.append(f"runtimes  : ML env {'torch ' + r['ml_env']['torch'] if r['ml_env']['torch'] else 'missing'}; motion {r.get('motion') or 'missing'}; "
                 f"blender {'yes' if r.get('blender') else 'no'}")
    a = d["adobe"]
    lines.append("adobe     : " + (", ".join(f"{k} {v}" for k, v in a["installed"].items()) or "none installed") +
                 (f"; running: {', '.join(a['running'])}" if a["running"] else ""))
    m = d.get("measured")
    if m:
        lines.append(f"measured  : {json.dumps({k: v for k, v in m.items() if k != 'measured'})}")
    return lines
