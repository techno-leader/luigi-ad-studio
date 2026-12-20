"""Cache and storage (B2.7): what uses the disk, what is protected, and a cleanup that only removes what can be rebuilt.

    luigi resources storage [--project slug]     bytes per class, per project, per capability cache and per pack
    luigi resources clean                        a dry run: what would go, why, and how much it frees
    luigi resources clean --apply                the same, after a typed confirmation (or --yes in scripts)

Classes:
    protected    project media/ (imported copies of originals), renders/, the state database, ledgers, snapshots, the
                 active pack versions. Never deleted.
    rebuildable  edit cache entries (analysis, proxies, effect outputs), project derived/ and finished jobs' temp
                 folders. Offered after 30 days unused (Decision D9).
    reclaimable  failed or cancelled jobs' temp folders, interrupted work folders, partial downloads, superseded pack
                 versions past rollback. Always offered.

Hard rules, whatever the age: nothing protected; never an entry whose recorded source original is missing or has
changed (then the derived copy may be the only one left); never an entry a live job holds; every removal is written
to <workspace>/.luigi/cleanup.log. Cleanup never runs on its own: low disk prompts it through the job's blocker.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from . import packs

DAYS = 30  # Decision D9
GB = 1024 ** 3


def du(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    n = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def _age_days(p: Path) -> float:
    try:
        return (time.time() - p.stat().st_mtime) / 86400
    except OSError:
        return 0.0


def _sources_ok(entry: Path) -> tuple[bool, str]:
    """Does every recorded source of this cache entry still exist unchanged (by size)? Unknown sources count as not ok."""
    f = entry / "sources.json"
    try:
        src = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "made before B2 recorded its sources, so its originals cannot be confirmed"
    for slot, s in src.items():
        p = Path(s["path"])
        try:
            if p.stat().st_size != int(s["bytes"]):
                return False, f"its source {slot} ({p.name}) has changed"
        except OSError:
            return False, f"its source {slot} ({p.name}) is missing, so this may be the only copy"
    return True, ""


def _live_cache_keys(store) -> set[str]:
    """Cache keys a live job might be using: everything is kept while any job runs in this workspace (simple and safe)."""
    if store is None:
        return set()
    live = store.q("SELECT COUNT(*) FROM jobs WHERE state IN ('running', 'cancel_requested')")[0][0]
    return {"*"} if live else set()


def scan(store=None, cache_root: Path | None = None, project: str | None = None) -> list[dict]:
    """Every storage item with its class, size, age and whether cleanup may offer it (and why not)."""
    from ..edit import devices
    from ..pipeline import default_cache_root

    items: list[dict] = []
    live = _live_cache_keys(store)

    def add(path: Path, cls: str, group: str, why: str, offer: bool, reason: str = ""):
        items.append({"path": str(path), "class": cls, "group": group, "bytes": du(path), "age_days": round(_age_days(path), 1),
                      "why": why, "offer": offer, "keep_reason": reason})

    # the workspace
    if store is not None:
        add(store.dir, "protected", "workspace", "state database, workers, logs", False, "protected")
        for r in store.q("SELECT id, slug FROM projects ORDER BY slug"):
            if project and r["slug"] != project:
                continue
            root = store.project_dir(r["slug"])
            for sub, cls, why in (("media", "protected", "imported copies of originals"), ("renders", "protected", "finals and Premiere packages"),
                                  ("ledger.jsonl", "protected", "spend ledger"), ("snapshots", "protected", "portable snapshots")):
                if (root / sub).exists():
                    add(root / sub, cls, f"project {r['slug']}", why, False, "protected")
            if (root / "derived").exists():
                old = _age_days(root / "derived") >= DAYS
                add(root / "derived", "rebuildable", f"project {r['slug']}", "proxies and effect outputs (content addressed)", old and not live,
                    "" if old and not live else ("a job is running" if live else f"used in the last {DAYS} days"))
            jobs_dir = root / "jobs"
            if jobs_dir.is_dir():
                states = {j["id"]: j["state"] for j in store.q("SELECT id, state FROM jobs WHERE project=?", (r["id"],))}
                for d in sorted(jobs_dir.iterdir()):
                    st = states.get(d.name, "unknown")
                    if st in ("failed", "cancelled"):
                        add(d, "reclaimable", f"project {r['slug']}", f"temp folder of a {st} job", True)
                    elif st == "completed":
                        old = _age_days(d) >= DAYS
                        add(d, "rebuildable", f"project {r['slug']}", "previews and logs of a finished job", old, "" if old else f"used in the last {DAYS} days")
                    else:
                        add(d, "protected", f"project {r['slug']}", f"job is {st}", False, f"job is {st}")

    # the capability cache
    root = Path(cache_root) if cache_root else default_cache_root()
    edit = root / "edit"
    if edit.is_dir():
        for capdir in sorted(p for p in edit.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if capdir.name == "_failed":
                add(capdir, "reclaimable", "cache", "outputs kept from failed paid calls (for a look)", True)
                continue
            for e in sorted(capdir.iterdir()):
                if not e.is_dir():
                    continue
                if ".partial-" in e.name:
                    add(e, "reclaimable", f"cache {capdir.name}", "interrupted work folder", not live, "a job is running" if live else "")
                    continue
                old = _age_days(e) >= DAYS
                ok, why = _sources_ok(e)
                offer = old and ok and not live
                reason = "" if offer else ("a job is running" if live else f"used in the last {DAYS} days" if not old else f"kept: {why}")
                add(e, "rebuildable", f"cache {capdir.name}", "analysis, proxy or effect output", offer, reason)

    # packs and downloads
    home = devices.ml_home()
    for name, v, files in packs.superseded():
        for f in files:
            add(f, "reclaimable", f"pack {name} {v}", "superseded pack version, past rollback", True)
    for p in list(home.glob("torch_home/hub/checkpoints/*.download.part")) + list(home.glob("packs/files/*/*.part")):
        add(p, "reclaimable", "downloads", "partial download", True)
    for r in packs.status():
        if r["active"] or r["installed"]:
            add(Path(home) / "packs" / r["pack"], "protected", f"pack {r['pack']}", f"active version {r['active']}", False, "active pack")
    return items


def summary(items: list[dict]) -> dict:
    out: dict = {"by_class": {}, "by_group": {}, "offered_bytes": 0}
    for i in items:
        out["by_class"][i["class"]] = out["by_class"].get(i["class"], 0) + i["bytes"]
        out["by_group"][i["group"]] = out["by_group"].get(i["group"], 0) + i["bytes"]
        if i["offer"]:
            out["offered_bytes"] += i["bytes"]
    return out


def clean(store=None, cache_root: Path | None = None, apply: bool = False, log=print) -> dict:
    """Remove the offered items (dry run unless apply). Returns what was (or would be) removed."""
    items = [i for i in scan(store, cache_root) if i["offer"]]
    removed, freed = [], 0
    logf = (store.dir / "cleanup.log") if store is not None else None
    for i in items:
        if i["class"] == "protected":  # belt and braces: never
            continue
        p = Path(i["path"])
        if apply:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
            if logf:
                with open(logf, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"t": time.time(), "removed": str(p), "bytes": i["bytes"], "class": i["class"], "why": i["why"]}) + "\n")
        removed.append(i)
        freed += i["bytes"]
    return {"applied": apply, "items": removed, "freed_bytes": freed}
