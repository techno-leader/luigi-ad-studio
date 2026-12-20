"""The scheduler (B2.3): GPU and CPU leases, memory and disk floors, Adobe coordination, the fallback ladder, the
egress guard, and blockers that are always shown.

A job's worker installs a `Resources` object for each stage. Every capability call goes through it (the hook in
luigi.edit.contract.run): `plan()` checks packs, fit, tier and policy and walks the fallback ladder; `lease()` takes
the GPU lease, checks the floors and guards the network while the call runs.

Limits (Ravindra's picks, 30 Nov 2026):
    D4  one GPU stage per machine; CPU slots half the cores; RAM reserve 6 GB (Mac) or 8 GB (others)
    D5  while Premiere, After Effects or Media Encoder runs: 6 GB more reserve (Mac) or 2 GB of VRAM (CUDA); matte and
        tags wait while Media Encoder is exporting
    D6  memory soft 3 GB, hard 1.5 GB; disk soft max(20 GB, 2x the job's estimate), hard 5 GB
    D7  lower resolution, smaller model and CPU are automatic and recorded; hosted always asks

No silent waits (D5 comment): whenever a call is held or a job paused, the job's `blocker` says what is blocking,
the numbers, and what will clear it; it is written as an event when the hold starts and when it clears.
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import signal
import subprocess  # nosec B404: argv lists only, fixed system tools
import time
from pathlib import Path

from .. import net
from ..project.ids import new_id
from . import fallback, packs, sysinfo
from . import policy as P
from . import profile as prof

MEM_SOFT, MEM_HARD = 3.0, 1.5
DISK_SOFT_MIN, DISK_HARD = 20.0, 5.0
ADOBE_RAM_GB, ADOBE_VRAM_GB = 6.0, 2.0
HEAVY_GPU = {"matte", "tags"}
GPU_WAIT_S = 30.0
LEASE_S = 60.0
DEFAULT_JOB_DISK_GB = 2.0


def reserve_gb() -> float:
    return 6.0 if platform.system() == "Darwin" else 8.0


def cpu_slots() -> int:
    return max(1, (os.cpu_count() or 2) // 2)


class Blocked(BaseException):  # noqa: N818 (BaseException so a capability's own `except Exception` cannot swallow a pause)
    """The call cannot run now. The job pauses in waiting_for_resources with this blocker and resumes on its own when
    the check clears (check kind "never" needs a person)."""

    def __init__(self, blocker: dict):
        self.blocker = blocker
        super().__init__(blocker["message"])


class AskUser(BaseException):  # noqa: N818 (as Blocked)
    """The call needs a yes first (hosted, or installing a pack): the job waits for the decision."""

    def __init__(self, did: str, question: str, options: list[str], blocker: dict):
        self.did, self.question, self.options, self.blocker = did, question, options, blocker
        super().__init__(question)


def blocker(kind: str, message: str, clears: str, check: dict | None = None, **numbers) -> dict:
    return {"kind": kind, "message": message, "clears": clears, "check": check or {"kind": "never"}, "numbers": numbers, "since": time.time()}


# ---------------- floors
def disk_paths(store) -> dict[str, Path]:
    from ..edit import devices
    from ..pipeline import default_cache_root

    return {"workspace": Path(store.root), "cache": default_cache_root(), "models": devices.ml_home()}


def adobe_reserve() -> tuple[float, float, dict]:
    run = sysinfo.adobe_running()
    if not any(k in run for k in ("premiere", "aftereffects", "mediaencoder")):
        return 0.0, 0.0, run
    return ADOBE_RAM_GB, ADOBE_VRAM_GB, run


def floors(store, job_disk_gb: float = DEFAULT_JOB_DISK_GB, hard: bool = False) -> dict | None:
    """A blocker when memory or disk is under its floor (soft by default), else None."""
    mem = sysinfo.mem_available_gb()
    mfloor = MEM_HARD if hard else MEM_SOFT
    if mem < mfloor:
        return blocker("memory", f"Waiting for memory: {mem:.1f} GB available, below the {'hard' if hard else 'soft'} floor of {mfloor:.1f} GB.",
                       "Clears on its own when other apps free memory; closing a large app (After Effects, a browser with many tabs) frees it sooner.",
                       {"kind": "mem", "need_gb": MEM_SOFT}, available_gb=round(mem, 2), floor_gb=mfloor)
    dfloor = DISK_HARD if hard else max(DISK_SOFT_MIN, 2 * job_disk_gb)
    for name, p in disk_paths(store).items():
        free = sysinfo.disk_free_gb(p)
        if free < dfloor:
            return blocker("disk", f"Waiting for disk space: {free:.1f} GB free on the {name} volume ({p}), below the "
                           f"{'hard' if hard else 'soft'} floor of {dfloor:.0f} GB.",
                           "Clears when space is freed. `luigi resources clean` shows what can be removed safely (originals and approved outputs are never touched).",
                           {"kind": "disk", "need_gb": max(DISK_SOFT_MIN, 2 * job_disk_gb), "path": str(p)}, free_gb=round(free, 2), floor_gb=dfloor)
    return None


# ---------------- leases (SQLite, shared by every worker on this machine)
def acquire(store, resource: str, amount: float, limit: float, job: str, stage: str | None, holder: str) -> str | None:
    t = time.time()
    mid = prof.machine_id()
    with store.tx() as db:
        db.execute("DELETE FROM resource_leases WHERE expires < ?", (t,))
        used = db.execute("SELECT COALESCE(SUM(amount), 0) FROM resource_leases WHERE machine=? AND resource=?", (mid, resource)).fetchone()[0]
        if used + amount > limit + 1e-9:
            return None
        lid = new_id("lse")
        db.execute("INSERT INTO resource_leases VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (lid, mid, resource, amount, job, stage, holder, t + LEASE_S))
    return lid


def renew(store, holder: str) -> None:
    with store.tx() as db:
        db.execute("UPDATE resource_leases SET expires=? WHERE holder=?", (time.time() + LEASE_S, holder))


def release(store, lease_id: str | None = None, holder: str | None = None, job: str | None = None) -> None:
    """Drop one lease, a holder's leases, or every lease of a job (a worker that claims a job drops what a dead
    attempt of the same job left behind, so the job never waits on itself)."""
    with store.tx() as db:
        if lease_id:
            db.execute("DELETE FROM resource_leases WHERE id=?", (lease_id,))
        elif holder:
            db.execute("DELETE FROM resource_leases WHERE holder=?", (holder,))
        elif job:
            db.execute("DELETE FROM resource_leases WHERE job=?", (job,))


def leases(store) -> list[dict]:
    return [dict(r) for r in store.q("SELECT * FROM resource_leases WHERE expires >= ? ORDER BY expires", (time.time(),))]


# ---------------- estimates
def estimate(cap: str, key: str | None = None) -> dict:
    """{"ram_gb", "accel_gb"} from the packs' measured needs (else their estimates); zero for model-free capabilities."""
    for m in packs.manifests().values():
        meas = m.get("needs_measured", {}).get(prof.current().get("tier", ""), {})
        for k in (key, cap):
            if k and k in meas:
                return {"ram_gb": 0.0, "accel_gb": 0.0, **meas[k]}
            if k and k in m.get("needs", {}):
                return {"ram_gb": 0.0, "accel_gb": 0.0, **m["needs"][k]}
    return {"ram_gb": 0.5, "accel_gb": 0.0}


def _small_key(cap: str, params: dict) -> str | None:
    if cap == "matte" and (params.get("tracker") == "edgetam" or (params.get("tracker") == "sam2.1" and params.get("model") == "tiny")):
        return "matte:small"
    return None


# ---------------- the per-stage hook
class Resources:
    def __init__(self, store, jobs, job: dict, stage: str, holder: str, policy: str, preview: bool = False, log=None):
        self.store, self.jobs, self.job, self.stage, self.holder = store, jobs, job, stage, holder
        self.policy = P.check(policy)
        self.preview = bool(preview)
        self.cap: str | None = None
        self._held: dict[str, int] = {}
        self.log = log or (lambda m: None)

    # ---- helpers
    def _note(self, kind: str, message: str) -> None:
        with self.store.tx() as db:
            self.jobs._event(db, self.job["id"], kind, message, self.stage)

    def _answer(self, did: str) -> str | None:
        d = next((x for x in self.jobs.decisions(self.job["id"]) if x["id"] == did), None)
        return d["answer"] if d else None

    def hosted_allowed(self) -> bool:
        return self.policy == "fastest" or (self.policy == "local_preferred" and self._answer("hosted") == "Allow hosted")

    def _hosted(self, cap, why: str) -> str:
        names = [b.name for b in cap.backends if b.hosted]
        if not names:
            raise Blocked(blocker("fit", f"{cap.name} cannot run on this machine: {why}. It has no hosted path.",
                                  "Clears when the reason above goes away (free memory, close apps); otherwise run this step on a bigger machine.",
                                  {"kind": "never"}))
        if self.policy == "local_only":
            raise Blocked(blocker("policy", f"{cap.name} cannot run locally here ({why}), and this job is Local only, so nothing is sent anywhere.",
                                  "Clears only if you resubmit the job under Local preferred (it will then ask before sending anything).", {"kind": "never"}))
        if not self.hosted_allowed():
            if self._answer("hosted") == "Keep local":
                raise Blocked(blocker("policy", f"{cap.name} cannot run locally here ({why}); you chose to keep this job local.",
                                      "Clears when the local reason goes away.", {"kind": "never"}))
            q = (f"{cap.name} cannot run locally here: {why}. Run it hosted on {names[0]}? Source media or derived frames for this step would "
                 f"leave this device and the provider charges for it (shown on the job before it is spent).")
            raise AskUser("hosted", q, ["Allow hosted", "Keep local"],
                          blocker("approval", f"Waiting for your answer: {cap.name} needs a hosted step ({why}).", "Answer the decision 'hosted' on this job.",
                                  {"kind": "decision", "id": "hosted"}))
        self._note("fallback", f"{cap.name}: hosted on {names[0]} ({why}); data leaves this device (listed on the job)")
        return names[0]

    # ---- plan: called by contract.run before a capability computes (cache hits never get here)
    def plan(self, cap, params: dict, backend: str) -> tuple[dict, str]:
        from ..edit import backends as B

        be = B.choose(cap, backend)
        d = prof.current()
        tier = d["tier"]
        if be.hosted:
            if self.policy == "fastest" or self.hosted_allowed():
                return params, backend
            return params, self._hosted(cap, "it has no local backend")
        models = cap.models(be, params)
        ok, why = packs.models_ready(models)
        if not ok:
            names = [m for m in dict.fromkeys(packs.model_pack(x) for x in models) if m and not packs.ready(m)[0]]
            self._pack(names[0], why[0])
        if be.device == "cpu" and tier == "cpu-only" and not fallback.cpu_allowed(cap.name, tier):
            return params, self._hosted(cap, "this machine has no usable GPU and it is not in the CPU-only subset (D10)")
        if be.device not in ("mps", "cuda"):
            return params, backend
        need = estimate(cap.name, _small_key(cap.name, params))
        have = self.accel_have(d)
        if need["accel_gb"] <= have:
            return params, backend
        why = f"needs about {need['accel_gb']:.1f} GB of accelerator memory, {have:.1f} GB is usable now"
        if self.preview:
            lr = fallback.lower_res(params)
            if lr and need["accel_gb"] * 0.5 <= have:
                self._note("fallback", f"{cap.name}: {lr[1]} ({why})")
                return lr[0], backend
        for p, key, what in fallback.smaller(cap.name, params):
            if estimate(cap.name, key)["accel_gb"] <= have:
                self._note("fallback", f"{cap.name}: {what} ({why})")
                return p, backend
        cpu = next((b for b in cap.backends if b.device == "cpu"), None)
        if cpu and fallback.cpu_allowed(cap.name, tier) and B.available(cpu)[0] and need["ram_gb"] <= self.ram_have(d):
            self._note("fallback", f"{cap.name}: running on the CPU, slower ({why})")
            return params, cpu.name
        return params, self._hosted(cap, why)

    def accel_have(self, d: dict) -> float:
        """Accelerator memory a call may plan on now. The reserves (D4, D5) cap Luigi's share of the machine; the soft
        floor keeps what is free now from being used up. On Apple silicon the GPU shares RAM, so all three apply."""
        _, vram, run = adobe_reserve()
        if d["tier"] == "cuda-gpu":
            return max(0.0, prof.accel_gb(d) - vram)
        return max(0.0, min(prof.accel_gb(d), self.ram_have(d, run)))

    def ram_have(self, d: dict, run: dict | None = None) -> float:
        run = adobe_reserve()[2] if run is None else run
        share = float(d.get("ram_gb") or sysinfo.mem_total_gb()) - reserve_gb() - (ADOBE_RAM_GB if run else 0.0)
        return max(0.0, min(share, sysinfo.mem_available_gb() - MEM_SOFT))

    def _pack(self, name: str, why: str) -> None:
        m = packs.manifest(name)
        ans = self._answer(f"install:{name}")
        if ans == "Install":
            self._note("story", f"installing pack {name} {m['version']} ({packs.size_gb(m)} GB)")
            try:
                packs.install(name, log=lambda s: self._note("story", s.strip()))
            except packs.PackError as e:
                raise Blocked(blocker("pack", f"Installing pack {name} failed: {e}", f"Run `luigi resources install {name}` (it resumes), then the job continues.",
                                      {"kind": "pack", "pack": name})) from e
            return
        if ans == "Not now":
            raise Blocked(blocker("pack", why, f"Run `luigi resources install {name}`; the job continues on its own when the pack is ready.",
                                  {"kind": "pack", "pack": name}))
        raise AskUser(f"install:{name}", f"This step needs the {name} pack ({m.get('summary', '')}): {packs.size_gb(m)} GB to download, licences checked "
                      f"against the registry. Install it now?", ["Install", "Not now"],
                      blocker("pack", why, f"Answer the decision 'install:{name}' on this job, or run `luigi resources install {name}`.",
                              {"kind": "pack", "pack": name}))

    # ---- lease: around the capability's computation
    @contextlib.contextmanager
    def lease(self, cap, be, params: dict):
        prev, self.cap = self.cap, cap.name
        tok = net.EGRESS.set(self.guard)
        lid, nested = None, None
        try:
            b = floors(self.store, float(self.job["options"].get("disk_estimate_gb", DEFAULT_JOB_DISK_GB)))
            if b:
                raise Blocked(b)
            if be.device in ("mps", "cuda") and self._held.get("gpu"):
                self._held["gpu"] += 1  # a capability called inside one that holds the GPU (colour -> faces) shares its lease
                nested = "gpu"
            elif be.device == "cpu" and self._held.get("cpu"):
                self._held["cpu"] += 1
                nested = "cpu"
            elif be.device in ("mps", "cuda"):
                _, _, run = adobe_reserve()
                if cap.name in HEAVY_GPU and run.get("mediaencoder", {}).get("exporting"):
                    raise Blocked(blocker("adobe", f"Holding {cap.name}: Media Encoder is exporting and both need the GPU.",
                                          "Clears on its own when the export finishes (or quit Media Encoder).", {"kind": "adobe_export"}))
                lid = self._gpu(cap.name)
                self._held["gpu"] = 1
                nested = "gpu"
            elif be.device == "cpu":
                lid = acquire(self.store, "cpu", 1, cpu_slots(), self.job["id"], self.stage, self.holder)
                self._held["cpu"] = 1
                nested = "cpu"
            yield
            packs.mark_used(cap.models(be, params))
        finally:
            net.EGRESS.reset(tok)
            self.cap = prev
            if nested:
                self._held[nested] -= 1
            if lid:
                release(self.store, lid)

    def _gpu(self, capname: str) -> str:
        t0 = time.time()
        shown = False
        while True:
            lid = acquire(self.store, "gpu", 1, 1, self.job["id"], self.stage, self.holder)
            if lid:
                if shown:
                    self.jobs.set_blocker(self.job["id"], None, "GPU free; continuing")
                return lid
            other = next((x for x in leases(self.store) if x["resource"] == "gpu"), None)
            b = blocker("gpu", f"Waiting for the GPU: {capname} needs it and job {other['job'] if other else '?'} ({other['stage'] if other else ''}) holds it "
                        "(one GPU stage at a time, D4).", "Clears on its own when that stage finishes.", {"kind": "gpu"})
            if not shown:
                self.jobs.set_blocker(self.job["id"], b)
                shown = True
            if time.time() - t0 > GPU_WAIT_S:
                raise Blocked(b)
            time.sleep(1.0)

    # ---- egress guard (net.EGRESS): every send while this stage runs
    def guard(self, direction: str, host: str, method: str, nbytes: int, url: str) -> None:
        if self.policy == "local_only":
            raise Blocked(blocker("policy", f"{self.cap or 'this stage'} tried to reach {host}; the job is Local only, so it was refused before anything was sent.",
                                  "Clears only if the job is resubmitted under Local preferred.", {"kind": "never"}))
        if self.policy == "local_preferred" and not self.hosted_allowed():
            raise AskUser("hosted", f"{self.cap or 'this stage'} wants to reach {host}. Allow hosted steps for this job? What is sent is listed on the job.",
                          ["Allow hosted", "Keep local"], blocker("approval", f"Waiting for your answer: {self.cap or 'a step'} wants to reach {host}.",
                                                                  "Answer the decision 'hosted' on this job.", {"kind": "decision", "id": "hosted"}))
        path = re.sub(r"\?.*$", "", url.split(host, 1)[-1])[:120]
        what = {"upload": "upload (media or derived file)", "send": "request with data", "request": "request", "fetch": "download of a result"}.get(direction, direction)
        P.record(self.store, host, f"{what}: {method} {path}", direction, nbytes, self.policy,
                 f"{self.cap or self.stage} under {P.LABELS[self.policy]}", job=self.job["id"], stage=self.stage, capability=self.cap)


# ---------------- waking paused jobs
def cleared(store, b: dict | None) -> bool:
    c = (b or {}).get("check", {"kind": "never"})
    k = c.get("kind")
    if k == "mem":
        return sysinfo.mem_available_gb() >= float(c.get("need_gb", MEM_SOFT))
    if k == "disk":
        return sysinfo.disk_free_gb(c.get("path") or store.root) >= float(c.get("need_gb", DISK_SOFT_MIN))
    if k == "adobe_export":
        return not sysinfo.adobe_running().get("mediaencoder", {}).get("exporting")
    if k == "gpu":
        return not any(x["resource"] == "gpu" for x in leases(store))
    if k == "pack":
        return packs.ready(c["pack"])[0]
    if k == "policy":  # B4: clears when the policy is no stricter than the one the job was started under
        from . import policy as rpolicy

        now_pol = rpolicy.resolve(store.root, store.revision(c["project"])["doc"], None)
        return rpolicy.stricter(c["pinned"], now_pol) == c["pinned"]
    return False


def wake(store) -> list[str]:
    """Requeue paused jobs whose blocker has cleared (called by every worker before it claims work)."""
    from ..jobs.store import Jobs

    jobs, back = Jobs(store), []
    for r in store.q("SELECT id, blocker FROM jobs WHERE state='waiting_for_resources'"):
        b = json.loads(r["blocker"]) if r["blocker"] else None
        if cleared(store, b):
            jobs.set_blocker(r["id"], None, f"cleared: {b['kind'] if b else 'resources'}")
            jobs.set_state(r["id"], "queued", f"blocker cleared ({b['kind'] if b else 'resources'}); resuming from the last checkpoint")
            back.append(r["id"])
    return back


# ---------------- hard floors while a stage runs
def descendants(pid: int) -> list[int]:
    if platform.system() == "Windows":
        out = sysinfo._run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"], timeout=20)
    else:
        out = sysinfo._run(["/bin/ps", "-A", "-o", "pid=,ppid="])
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            kids.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = [], [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            found.append(c)
            todo.append(c)
    return found


def stop_children(pid: int | None = None) -> list[int]:
    """Stop this process's child processes (the ML worker of the running stage). Finished stages are already durable."""
    pids = descendants(pid or os.getpid())
    for c in pids:
        try:
            if platform.system() == "Windows":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(c)], capture_output=True, timeout=20)  # noqa: S603, S607  # nosec B603 B607
            else:
                os.kill(c, signal.SIGTERM)
        except (OSError, subprocess.TimeoutExpired):
            pass
    return pids
