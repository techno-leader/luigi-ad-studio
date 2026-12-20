"""B2 qualification: provision this machine, time three workloads cold and warm, and run the acceptance gates.

    python scripts/b2_qualify.py pick  --out <inputs dir> [--seed 3011]
        (the Mac, once) choose and cut three workloads from the footage registry with a recorded seed, no Solaaya
        clips and no clip twice: a 30 s talking head, a 45 s montage of four clips, a 15 s product shot. Writes the
        cuts and items.json, so every machine times the same inputs.
    python scripts/b2_qualify.py run   --inputs <dir> --out <dir> [--runs 5] [--force-cpu] [--no-provision]
        profile --measure, install the packs this tier qualifies (starter + analysis-plus + compositing on a GPU;
        the starter on CPU-only, Decision D10), then each workload cold (fresh capability cache, fresh process for
        the ML workers) and warm, --runs times each: analysis, first preview, full render (9:16 only). Records p50
        and p95, peak memory of the ML processes per capability, GPU memory on CUDA, fallbacks and egress.
    python scripts/b2_qualify.py gates --inputs <dir> --out <dir> [--force-cpu]
        interrupted download resumes (and a flipped byte fails); offline restart (worker killed mid-job, restarted
        with every network path dead); low memory and low disk pause and resume with the same master; a Local only
        job makes no network connection.

Everything is written under --out (report.json, report.md, logs); nothing is sent anywhere except the pack downloads
of `run` (from the pinned upstream URLs and Hugging Face commits). Working files stay under --out, outside OneDrive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from luigi.media import ffmpeg  # noqa: E402
from luigi.safety import media_arg  # noqa: E402

SEED = 3011
WORKLOADS = {"talking_head": 30.0, "montage": 45.0, "product": 15.0}


# ------------------------------------------------------------------ pick (Mac)
def cmd_pick(args) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import p8_3_footage as F

    rng = random.Random(args.seed)
    lib = [c for c in F.library() if "solaaya" not in (c["id"] + str(c["path"])).lower()]
    rng.shuffle(lib)
    used: set[str] = set()

    def take(pred, need: float):
        for c in lib:
            if c["id"] not in used and c["dur"] >= need and pred(c):
                used.add(c["id"])
                return c
        raise SystemExit("no clip in the library fits")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = {"seed": args.seed, "picked": time.strftime("%Y-%m-%d %H:%M"), "registry": str(F.REGISTRY), "workloads": {}}
    th = take(lambda c: c["speech"], 31)
    items["workloads"]["talking_head"] = [_cut(th, 0.5, 30.0, out / "talking_head_1.mp4")]
    mont = []
    for i in range(4):
        c = take(lambda c: not c["speech"], 12)
        start = rng.uniform(0, max(0.0, c["dur"] - 12))
        mont.append(_cut(c, start, 11.25, out / f"montage_{i + 1}.mp4"))
    items["workloads"]["montage"] = mont
    pr = take(lambda c: bool(c["product"]) and not c["product"].lower().startswith("unknown") and not c["speech"], 16)
    items["workloads"]["product"] = [_cut(pr, 0.0, 15.0, out / "product_1.mp4", prompt=pr["product"])]
    (out / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(json.dumps(items, indent=1))
    return 0


def _cut(c: dict, start: float, length: float, dst: Path, prompt: str = "") -> dict:
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", media_arg(c["path"]), "-t", f"{length:.3f}", "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", media_arg(dst)])
    return {"file": dst.name, "clip": c["id"], "source": str(c["path"]), "start": round(start, 3), "length": length, "product": prompt,
            "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "bytes": dst.stat().st_size}


# ------------------------------------------------------------------ helpers
class Peak:
    """Samples the resident memory of this process's children (the ML workers) and, on CUDA, GPU memory in use."""

    def __init__(self, every: float = 0.5):
        self.every, self.ram_gb, self.vram_gb, self._stop = every, 0.0, 0.0, threading.Event()
        self.sys_gb = 0.0  # drop in system-wide available memory: catches Apple GPU (unified) memory that RSS misses
        self.nvsmi = shutil.which("nvidia-smi")

    def __enter__(self):
        from luigi.resources import sysinfo

        self.base = sysinfo.mem_available_gb()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join(timeout=5)

    def _loop(self):
        from luigi.resources import scheduler

        while not self._stop.wait(self.every if platform.system() != "Windows" else 2.0):
            try:
                from luigi.resources import sysinfo

                self.sys_gb = max(self.sys_gb, self.base - sysinfo.mem_available_gb())
                kids = set(scheduler.descendants(os.getpid()))
                if platform.system() == "Windows":
                    out = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process | ForEach-Object { \"$($_.Id) $($_.WorkingSet64)\" }"],  # noqa: S603, S607
                                         capture_output=True, timeout=20).stdout.decode()
                    rss = sum(int(b) for a, b in (ln.split() for ln in out.splitlines() if len(ln.split()) == 2) if a.isdigit() and int(a) in kids)
                else:
                    out = subprocess.run(["/bin/ps", "-A", "-o", "pid=,rss="], capture_output=True, timeout=10).stdout.decode()  # noqa: S603
                    rss = sum(int(b) * 1024 for a, b in (ln.split() for ln in out.splitlines() if len(ln.split()) == 2) if int(a) in kids)
                self.ram_gb = max(self.ram_gb, rss / 1024 ** 3)
                if self.nvsmi:
                    v = subprocess.run([self.nvsmi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, timeout=10).stdout.decode()  # noqa: S603
                    self.vram_gb = max(self.vram_gb, float(v.split()[0]) / 1024 if v.strip() else 0.0)
            except Exception:  # noqa: BLE001, S110 (a missed sample only lowers the peak)
                pass


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, round(q * (len(s) - 1))))
    return round(s[k], 2)


def stats(xs: list[float]) -> dict:
    return {"n": len(xs), "p50": round(statistics.median(xs), 2) if xs else None, "p95": pct(xs, 0.95), "min": round(min(xs), 2) if xs else None,
            "max": round(max(xs), 2) if xs else None}


def analysis_plan(name: str, tier: str) -> list[tuple[str, dict]]:
    base = [("transcript", {}), ("shots", {}), ("faces", {}), ("beats", {})]
    if tier == "cpu-only":
        return base  # D10: tags, depth, flow, retime and matte are refused locally on CPU-only
    plus = [("tags", {})]
    if name == "product":
        plus.append(("matte", {"objects": [{"prompt": "bottle"}], "start": 0.0, "end": 6.0, "fps": 15, "width": 540, "height": 960}))
    return base + plus


def build_project(store, slug: str, files: list[Path], words: list[str]) -> None:
    from luigi.project.assets import describe_file
    from luigi.project.ids import new_id
    from luigi.project.service import Service

    svc = Service(store)
    o = svc.create(slug, slug)
    ops, at = [], 0
    for i, f in enumerate(files):
        info = ffmpeg.probe(f)
        aid = new_id("ast")
        ops.append({"op": "asset.add", "id": aid, "asset": describe_file(f)})
        frames = int(round(min(float(info.get("duration") or 5.0), 45.0) * 30)) - 2
        ops.append({"op": "item.insert", "id": new_id("itm"), "track": "V1", "asset": aid, "src": {"in": 0, "out": frames}, "at": at, "label": f"shot {i + 1}"})
        if i == 0:
            ops.append({"op": "effect.add", "item": ops[-1]["id"], "cap": "colour", "params": {}})
        at += frames
    page = 0
    for k in range(0, min(len(words), 40), 6):
        ops.append({"op": "caption.add", "id": new_id("cap"), "tl": {"in": page * 45, "out": page * 45 + 40}, "text": " ".join(words[k:k + 6])})
        page += 1
    ops.append({"op": "title.add", "tl": {"in": max(0, at - 60), "out": at}, "text": "Shop now", "role": "cta"})
    svc.apply(slug, o.revision, ops, actor={"kind": "system", "name": "b2_qualify"}, reason="qualification workload")


def one_run(name: str, files: list[Path], out: Path, tag: str, cache: Path, tier: str, log) -> dict:
    """One analysis pass and one render job. Cold = an empty cache folder; warm = the same folder again."""
    from luigi.edit.contract import run
    from luigi.jobs import Jobs, Worker
    from luigi.project import Store

    os.environ["LUIGI_CACHE"] = str(cache)
    res: dict = {"tag": tag, "caps": {}, "fallbacks": []}
    t0 = time.time()
    words: list[str] = []
    for cap, params in analysis_plan(name, tier):
        for f in files[:2] if cap != "matte" else files[:1]:
            with Peak() as pk:
                t = time.time()
                try:
                    r = run(cap, {"src": f}, params)
                    ok, err = True, ""
                except Exception as e:  # noqa: BLE001 (a capability that fails is reported, the run continues)
                    ok, err, r = False, str(e)[:300], None
                dt = time.time() - t
            c = res["caps"].setdefault(cap, {"seconds": 0.0, "peak_ram_gb": 0.0, "peak_vram_gb": 0.0, "peak_sys_gb": 0.0, "ok": True, "backend": "", "cached": True})
            c["peak_sys_gb"] = round(max(c["peak_sys_gb"], pk.sys_gb), 2)
            c["seconds"] = round(c["seconds"] + dt, 2)
            c["peak_ram_gb"] = round(max(c["peak_ram_gb"], pk.ram_gb), 2)
            c["peak_vram_gb"] = round(max(c["peak_vram_gb"], pk.vram_gb), 2)
            c["ok"] = c["ok"] and ok
            if r is not None:
                c["backend"], c["cached"] = r.backend, c["cached"] and r.cached
                if cap == "transcript" and not words:
                    doc = json.loads(Path(r.files["transcript"]).read_text(encoding="utf-8"))
                    words = [w.get("word", w.get("w", "")).strip() for s in doc.get("segments", []) for w in s.get("words", [])] or doc.get("text", "").split()
            if err:
                c["error"] = err
    res["analysis_s"] = round(time.time() - t0, 2)
    store = Store(out / f"ws_{name}_{tag}")
    slug = f"{name}-{tag}".replace("_", "-")
    build_project(store, slug, files, words or ["Luigi", "qualification", "run"])
    jobs = Jobs(store)
    t1 = time.time()
    jid = jobs.submit(slug, "render")
    with Peak() as pk:
        Worker(store, log=log).run_once()
    st = jobs.status(jid)
    ev = jobs.events(jid)
    t_job0 = min(e["t"] for e in ev)
    prev = [e["t"] for e in ev if e["kind"] == "preview" and e["message"].startswith("contact sheet")] or [e["t"] for e in ev if e["kind"] == "preview" and e["file"] and e["file"].endswith((".jpg", ".png", ".mp4"))]
    res.update({"render_s": round(time.time() - t1, 2), "first_preview_s": round(prev[0] - t_job0, 2) if prev else None, "state": st["state"],
                "ready": st["ready"], "blocker": st["blocker"], "fallbacks": st["fallbacks"], "left_device": st["left_device"]["summary"],
                "render_peak_ram_gb": round(pk.ram_gb, 2), "error": (jobs.job(jid)["error"] or "")[:400]})
    log(f"    {name} {tag}: analysis {res['analysis_s']} s, first preview {res['first_preview_s']} s, render {res['render_s']} s, {st['state']}")
    return res


def cmd_run(args) -> int:
    from luigi.resources import packs, profile

    if args.force_cpu:
        os.environ["LUIGI_FORCE_CPU"] = "1"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a", encoding="utf-8")  # noqa: SIM115

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()
    inputs = Path(args.inputs)
    items = json.loads((inputs / "items.json").read_text(encoding="utf-8"))
    for w in items["workloads"].values():
        for f in w:
            p = inputs / f["file"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
                raise SystemExit(f"{p} does not match items.json (copy incomplete?)")
    log(f"B2 qualification on {platform.node()} ({platform.system()} {platform.machine()}), seed {items['seed']}")
    d = profile.measure(profile.detect(), log=log)
    profile.save(d)
    (out / "profile.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    tier = d["tier"]
    log(f"  tier {tier}, accelerator {d.get('accel_gb')} GB usable")
    report: dict = {"machine": d["machine"], "tier": tier, "host": platform.node(), "os": d["os"], "profile": d, "seed": items["seed"], "items": items,
                    "provision": [], "workloads": {}, "date": time.strftime("%Y-%m-%d %H:%M")}
    want = list(packs.STARTER) + ([] if tier == "cpu-only" else ["analysis-plus", "compositing"])
    for n in want:
        t = time.time()
        try:
            if not args.no_provision:
                packs.install(n, log=log)
            ok, why = packs.ready(n)
        except Exception as e:  # noqa: BLE001
            ok, why = False, str(e)[:300]
        report["provision"].append({"pack": n, "ok": ok, "seconds": round(time.time() - t, 1), "detail": why, "size_gb": packs.size_gb(packs.manifest(n))})
        log(f"  pack {n}: {'ready' if ok else 'NOT ready: ' + why} ({time.time() - t:.0f} s)")
    for name, w in items["workloads"].items():
        files = [inputs / f["file"] for f in w]
        runs = []
        for i in range(args.runs):
            cache = out / "cache" / f"{name}_{i}"
            shutil.rmtree(cache, ignore_errors=True)
            runs.append(one_run(name, files, out, f"cold{i}", cache, tier, log))
            runs.append(one_run(name, files, out, f"warm{i}", cache, tier, log))
        cold, warm = [r for r in runs if r["tag"].startswith("cold")], [r for r in runs if r["tag"].startswith("warm")]
        summ = {}
        for label, rs in (("cold", cold), ("warm", warm)):
            summ[label] = {k: stats([r[k] for r in rs if r.get(k) is not None]) for k in ("analysis_s", "first_preview_s", "render_s")}
        peaks = {}
        for r in cold:
            for cap, c in r["caps"].items():
                p = peaks.setdefault(cap, {"peak_ram_gb": 0.0, "peak_vram_gb": 0.0, "peak_sys_gb": 0.0, "backend": c["backend"], "ok": True})
                p["peak_sys_gb"] = max(p["peak_sys_gb"], c.get("peak_sys_gb", 0.0))
                p["peak_ram_gb"] = max(p["peak_ram_gb"], c["peak_ram_gb"])
                p["peak_vram_gb"] = max(p["peak_vram_gb"], c["peak_vram_gb"])
                p["ok"] = p["ok"] and c["ok"]
        report["workloads"][name] = {"summary": summ, "peaks": peaks, "runs": runs,
                                     "completed": all(r["state"] == "completed" for r in runs), "left_device": sorted({r["left_device"] for r in runs})}
        (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    log(f"report: {out / 'report.md'}")
    return 0


def markdown(r: dict) -> str:
    lines = [f"# B2 qualification: {r['host']} ({r['tier']})", "", f"{r['date']}. {r['os']}. Seed {r['seed']}. Accelerator usable: {r['profile'].get('accel_gb')} GB.", "",
             "## Provisioning", "", "| Pack | Size | Ready | Seconds | Detail |", "|---|---|---|---|---|"]
    lines += [f"| {p['pack']} | {p['size_gb']} GB | {'yes' if p['ok'] else 'no'} | {p['seconds']} | {p['detail'][:80]} |" for p in r["provision"]]
    lines += ["", "## Timings (seconds; n runs each; p95 of a few runs is close to the maximum)", "",
              "| Workload | Run | Analysis p50 / p95 | First preview p50 / p95 | Full render p50 / p95 | All completed |", "|---|---|---|---|---|---|"]
    for name, w in r["workloads"].items():
        for label in ("cold", "warm"):
            s = w["summary"][label]
            cell = lambda k: f"{s[k]['p50']} / {s[k]['p95']} (n={s[k]['n']})"  # noqa: E731
            lines.append(f"| {name} | {label} | {cell('analysis_s')} | {cell('first_preview_s')} | {cell('render_s')} | {'yes' if w['completed'] else 'NO'} |")
    lines += ["", "## Peak memory of the ML processes per capability (cold runs)", "",
              "RSS misses Apple GPU memory (unified); the system memory drop includes it, and anything else that ran at the time.", "", "| Workload | Capability | Backend | Peak RSS GB | System memory drop GB | Peak VRAM GB (CUDA) | OK |",
              "|---|---|---|---|---|---|---|"]
    for name, w in r["workloads"].items():
        for cap, p in w["peaks"].items():
            lines.append(f"| {name} | {cap} | {p['backend']} | {p['peak_ram_gb']} | {round(p['peak_sys_gb'], 2)} | {p['peak_vram_gb'] or '-'} | {'yes' if p['ok'] else 'NO'} |")
    lines += ["", "## What left the device", ""] + [f"- {name}: {'; '.join(w['left_device'])}" for name, w in r["workloads"].items()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ gates
BLOCK_NET = textwrap.dedent('''
    import os, socket
    _real = socket.socket.connect
    def _guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1", "localhost") and not str(host).startswith("/"):
            with open(os.environ["LUIGI_NET_LOG"], "a") as f:
                f.write(f"{host}\\n")
            raise OSError("network blocked by the B2 offline gate")
        return _real(self, addr)
    socket.socket.connect = _guard
''')


def _worker_proc(ws: Path, env: dict, idle: float = 3.0) -> subprocess.Popen:
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); from luigi.project import Store; from luigi.jobs import Worker; "
            f"Worker(Store({str(ws)!r})).run(idle_exit_s={idle})")
    return subprocess.Popen([sys.executable, "-c", code], env=env)  # noqa: S603


def _master_md5(store, jid) -> str:
    from luigi.jobs import Jobs

    outs = Jobs(store).outputs(jid)
    m = next((o["path"] for o in outs if o["path"].endswith(".mp4") and "9x16" in o["path"]), None) or next((o["path"] for o in outs if o["path"].endswith(".mp4")), "")
    r = ffmpeg.run(["-loglevel", "error", "-i", media_arg(m), "-map", "0:v:0", "-f", "md5", "-"], check=False)
    return r.stdout.decode().strip()


def cmd_gates(args) -> int:
    from luigi.jobs import Jobs
    from luigi.project import Store
    from luigi.resources import packs

    if args.force_cpu:
        os.environ["LUIGI_FORCE_CPU"] = "1"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = Path(args.inputs)
    items = json.loads((inputs / "items.json").read_text(encoding="utf-8"))
    files = [inputs / f["file"] for f in items["workloads"]["talking_head"]]
    gates: dict = {}

    # 1. interrupted download resumes; a flipped byte fails verification
    ml = out / "gate_ml"
    shutil.rmtree(ml, ignore_errors=True)
    f = next(x for x in packs.manifest("compositing")["files"] if x.get("name") == "big-lama.pt")
    env = {**os.environ, "LUIGI_ML_HOME": str(ml)}
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r}); from luigi.resources import packs; packs._url_fetch([{f!r}], print)"
    p = subprocess.Popen([sys.executable, "-c", code], env=env)  # noqa: S603
    part = ml / "torch_home/hub/checkpoints/big-lama.pt.download.part"
    t0 = time.time()
    while p.poll() is None and time.time() - t0 < 600:
        if part.exists() and part.stat().st_size >= 0.4 * f["bytes"]:
            p.kill()
            break
        time.sleep(0.2)
    p.wait()
    cut = part.stat().st_size if part.exists() else 0
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, timeout=1800)  # noqa: S603
    final = ml / "torch_home/hub/checkpoints/big-lama.pt"
    ok_resume = final.exists() and hashlib.sha256(final.read_bytes()).hexdigest() == f["sha256"]
    flipped = False
    if ok_resume:
        b = bytearray(final.read_bytes())
        b[1000] ^= 0xFF
        final.write_bytes(bytes(b))
        os.environ["LUIGI_ML_HOME"] = str(ml)
        flipped = packs.check_file(f, deep=True) == "sha256 mismatch"
        os.environ.pop("LUIGI_ML_HOME")
    gates["download_resume"] = {"ok": ok_resume and 0 < cut < f["bytes"] and flipped, "cut_at_bytes": cut, "total": f["bytes"], "flipped_byte_detected": flipped,
                                "stderr": r.stderr.decode()[-300:]}
    print("gate download_resume:", gates["download_resume"]["ok"], flush=True)

    # shared: a sitecustomize that blocks the network for the worker processes
    netdir = out / "netblock"
    netdir.mkdir(exist_ok=True)
    (netdir / "sitecustomize.py").write_text(BLOCK_NET, encoding="utf-8")
    netlog = out / "net_attempts.log"
    netlog.write_text("")
    dead = {"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": "", "HF_HUB_OFFLINE": "1"}

    def run_case(name: str, policy: str, squeeze: dict | None, kill_after_stage: str | None) -> dict:
        ws = out / f"gate_{name}"
        shutil.rmtree(ws, ignore_errors=True)
        store = Store(ws)
        build_project(store, "gate", files, ["Luigi", "gate", "run"])  # the same captions in every case, so masters compare
        jobs = Jobs(store)
        fake = out / f"fake_{name}.json"
        fake.write_text(json.dumps({}))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(netdir), str(ROOT)]), "LUIGI_NET_LOG": str(netlog), "LUIGI_RES_FAKE_FILE": str(fake),
               "LUIGI_CACHE": str(out / f"cache_{name}"), **dead}
        jid = jobs.submit("gate", "render", options={"execution_policy": policy})
        w = _worker_proc(ws, env)
        seen_pause = False
        t0 = time.time()
        while time.time() - t0 < 1800:
            st = jobs.status(jid)
            done = {s["name"] for s in st["stage_list"] if s["status"] == "done"}
            if kill_after_stage and kill_after_stage in done and w.poll() is None:
                w.kill()
                w.wait()
                with store.tx() as db:  # the dead worker's lease runs out
                    db.execute("UPDATE jobs SET lease_until=0 WHERE id=?", (jid,))
                kill_after_stage = None
                w = _worker_proc(ws, env)
            if squeeze and st["stage"] == squeeze["at"] and not seen_pause:
                fake.write_text(json.dumps(squeeze["set"]))
            if st["state"] == "waiting_for_resources" and not seen_pause:
                seen_pause = True
                gates.setdefault("_blockers", []).append({name: st["blocker"]})
                fake.write_text(json.dumps({}))
            if st["state"] in ("completed", "failed", "cancelled", "outcome_unknown"):
                break
            if w.poll() is not None:  # a worker exits when idle; keep one running, as the desktop app does
                w = _worker_proc(ws, env)
            time.sleep(0.5)
        w.wait(timeout=60)
        st = jobs.status(jid)
        return {"state": st["state"], "ready": st["ready"], "paused": seen_pause, "left_device": st["left_device"]["summary"],
                "md5": _master_md5(store, jid) if st["state"] == "completed" else "", "seconds": round(time.time() - t0, 1), "error": (jobs.job(jid)["error"] or "")[:300]}

    base = run_case("baseline", "local_only", None, None)
    gates["local_only_no_network"] = {"ok": base["state"] == "completed" and not netlog.read_text().strip() and base["left_device"] == "Nothing left this device.",
                                      **base, "attempts": netlog.read_text().split()}
    print("gate local_only_no_network:", gates["local_only_no_network"]["ok"], flush=True)
    off = run_case("offline_restart", "local_preferred", None, "materialise")
    gates["offline_restart"] = {"ok": off["state"] == "completed" and off["md5"] == base["md5"] and not netlog.read_text().strip(), **off}
    print("gate offline_restart:", gates["offline_restart"]["ok"], flush=True)
    mem = run_case("low_memory", "local_preferred", {"at": "effects", "set": {"mem_gb": 1.0}}, None)
    gates["low_memory"] = {"ok": mem["state"] == "completed" and mem["paused"] and mem["md5"] == base["md5"], **mem}
    print("gate low_memory:", gates["low_memory"]["ok"], flush=True)
    disk = run_case("low_disk", "local_preferred", {"at": "deliver", "set": {"disk_gb": 4.0}}, None)
    gates["low_disk"] = {"ok": disk["state"] == "completed" and disk["paused"] and disk["md5"] == base["md5"], **disk}
    print("gate low_disk:", gates["low_disk"]["ok"], flush=True)
    gates["all_ok"] = all(v["ok"] for k, v in gates.items() if not k.startswith("_") and isinstance(v, dict))
    (out / "gates.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    print(json.dumps({k: v["ok"] for k, v in gates.items() if isinstance(v, dict) and "ok" in v}, indent=1))
    return 0 if gates["all_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(fn=cmd_pick)
    p = sub.add_parser("run")
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--force-cpu", action="store_true")
    p.add_argument("--no-provision", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("gates")
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--force-cpu", action="store_true")
    p.set_defaults(fn=cmd_gates)
    a = ap.parse_args()
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
