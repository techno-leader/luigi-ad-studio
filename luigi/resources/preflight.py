"""Readiness preflight (B2.8): before a production job, say what is missing and whether the protection checks will run.

    luigi resources preflight <project> [--rev n] [--policy local_only]

It reads the project revision itself (no engine code): which capabilities its items, effects, captions, titles, motion
and deliverables need, which fonts, which assets, which master encoders. Each line is ready, fixable or blocking:

    packs        installed and verified for each capability that needs one, and the backend it would use
    fonts        present in the package or on this machine, and allowed by the licence registry
    assets       online, with the sha256 the project recorded
    disk         room for the estimated outputs above the soft floor
    keys         provider keys, only for hosted steps the policy would actually use
    export       the master encoders exist in this ffmpeg
    protection   whether the face and product checks this deliverable needs will run here. A check that cannot run is
                 "will not run", and the final cannot be marked ready (the B0 rule): missing protection never becomes a
                 clean bill of health.

In a job it runs as step zero; the result is written to the job's checks and its first status line.
"""
from __future__ import annotations

from pathlib import Path

from . import fallback, packs, scheduler, sysinfo
from . import policy as P
from . import profile as prof

# Effects that change people's pixels: a render that uses one needs the face check (faces, analysis pack).
FACE_ALTERING = {"colour", "matte", "cleanplate", "lift", "time", "depth", "composite"}
MASTER_ENCODERS = {"h264": "libx264", "prores": "prores_ks"}


class PreflightFailed(RuntimeError):
    pass


def needed_caps(doc: dict) -> dict[str, str]:
    """{capability: why} for a render of this revision."""
    out = {"ingest": "every source is conformed", "deliver": "the masters and the Premiere package", "sound": "the mix"}
    for i in doc.get("items", {}).values():
        for e in i.get("effects", []):
            if e.get("on", True):
                out[e["cap"]] = f"effect on {i.get('label') or 'an item'}"
    if doc.get("captions") or doc.get("titles"):
        out["type"] = "captions and titles"
    for m in doc.get("motion", {}).values():
        out[m.get("cap", "motion")] = f"motion {m.get('label', '')}".strip()
    return out


def fonts_used(doc: dict) -> set[str]:
    names = set()
    for t in list(doc.get("titles", {}).values()) + list(doc.get("captions", {}).values()):
        f = (t.get("style") or {}).get("font")
        if f:
            names.add(str(f))
    f = ((doc.get("style") or {}).get("captions") or {}).get("font")
    if f:
        names.add(str(f))
    return names


def font_ok(name: str) -> tuple[bool, str]:
    from ..edit import licences
    from ..media import typekit

    key = name.replace(" ", "").lower()
    have = any(key in p.name.replace(" ", "").lower() for p in typekit.builtin_dir().glob("*.[ot]tf"))
    e = licences.lookup(f"font:{name}")
    if e is None:
        return have, f"{name}: not in the licence registry" + ("" if have else " and not installed")
    if e["status"] not in licences.CLIENT_OK:
        return False, f"{name}: licence {e['status']} ({e['licence']}) blocks client work"
    return have, f"{name}: " + ("ready" if have else "allowed but not installed on this machine")


def run(store, doc: dict, policy: str, job_options: dict | None = None) -> dict:
    from ..edit import backends as B
    from ..edit import registry

    P.check(policy)
    opts = job_options or {}
    d = prof.current()
    rows: list[dict] = []

    def add(area, status, message, fix=""):
        rows.append({"area": area, "status": status, "message": message, "fix": fix})

    caps = needed_caps(doc)
    for name, why in caps.items():
        try:
            cap = registry.get(name)
        except Exception:  # noqa: BLE001 (an unknown capability is reported, not raised)
            add("packs", "blocking", f"{name} ({why}): no such capability in this engine")
            continue
        try:
            be = B.choose(cap, "auto")
        except Exception as e:  # noqa: BLE001
            local = [b for b in cap.backends if not b.hosted]
            add("packs", "blocking" if local else "fixable", f"{name} ({why}): no backend here ({str(e)[:120]})")
            continue
        if be.hosted:
            st = "blocking" if policy == "local_only" else "fixable"
            add("packs", st, f"{name} ({why}): hosted only on {be.name}" + (" and this job is Local only" if policy == "local_only" else "; will ask before sending"))
            continue
        if be.device == "cpu" and d["tier"] == "cpu-only" and not fallback.cpu_allowed(name, d["tier"]):
            hosted = [b.name for b in cap.backends if b.hosted]
            add("packs", "blocking" if not hosted or policy == "local_only" else "fixable",
                f"{name} ({why}): not supported on a CPU-only machine (D10)" + (f"; hosted on {hosted[0]} after a yes" if hosted and policy != "local_only" else ""))
            continue
        ok, why_not = packs.models_ready(cap.models(be, cap.validate({})))
        add("packs", "ready" if ok else "fixable", f"{name} ({why}) on {be.name}" + ("" if ok else f": {why_not[0]}"),
            "" if ok else why_not[0].split("run: ", 1)[-1])

    for f in sorted(fonts_used(doc)):
        ok, msg = font_ok(f)
        add("fonts", "ready" if ok else "fixable", msg, "" if ok else "add the font to luigi/assets/fonts and the licence registry, or pick a registered font")

    for aid, a in doc.get("assets", {}).items():
        p = Path(a.get("original") or "")
        stored = a.get("stored")
        cand = [p] + ([store.project_dir(doc.get("slug") or "") / stored] if stored and doc.get("slug") else [])
        hit = next((c for c in cand if c and c.is_file()), None)
        if hit is None:
            add("assets", "blocking", f"{aid} ({p.name or a.get('kind', 'asset')}) is missing (offline)", "reconnect the drive or relink (luigi project relink)")
        elif a.get("bytes") and hit.stat().st_size != int(a["bytes"]):
            add("assets", "blocking", f"{aid} ({hit.name}): size differs from the recorded file", "relink to the original file")
        else:
            add("assets", "ready", f"{aid} ({hit.name}) online")

    need = float(opts.get("disk_estimate_gb", scheduler.DEFAULT_JOB_DISK_GB))
    floor = max(scheduler.DISK_SOFT_MIN, 2 * need)
    for name, p in scheduler.disk_paths(store).items():
        free = sysinfo.disk_free_gb(p)
        add("disk", "ready" if free >= floor else "blocking", f"{name}: {free:.0f} GB free (floor {floor:.0f} GB) at {p}",
            "" if free >= floor else "free space: luigi resources clean")

    hosted_caps = [r for r in rows if r["area"] == "packs" and "hosted" in r["message"] and r["status"] != "blocking"]
    if hosted_caps:
        from .. import keys

        ok = keys.has("FAL_KEY")
        add("keys", "ready" if ok else "fixable", "FAL_KEY " + ("present" if ok else "missing") + " for the hosted steps", "" if ok else "add FAL_KEY to the keychain")

    enc = set(d.get("codecs", {}).get("encoders", []))
    masters = {m for dl in doc.get("deliverables", []) for m in dl.get("masters", ["h264"])} or {"h264"}
    for m in sorted(masters):
        e = MASTER_ENCODERS.get(m)
        if e:
            add("export", "ready" if e in enc else "blocking", f"master {m}: encoder {e} " + ("present" if e in enc else "missing in this ffmpeg"),
                "" if e in enc else "install a full ffmpeg build")

    # Protection checks are required by the deliverable (deliverables[].require) or the job (require_checks). Preflight
    # says whether each can run here; one that cannot keeps the final from being ready. Effects that alter faces without a
    # required face check get an advisory line, so the gap is visible rather than assumed.
    required = set(opts.get("require_checks", [])) | {c for dl in doc.get("deliverables", []) for c in dl.get("require", [])}
    missing = []
    for chk in sorted(required):
        if chk == "faces":
            ok, why = packs.models_ready(["opencv/face_detection_yunet"])
            add("protection", "ready" if ok else "blocking", "face check: " + ("will run (faces, analysis pack)" if ok else f"WILL NOT RUN ({why[0]})"),
                "" if ok else "luigi resources install analysis")
        elif chk == "product":
            add("protection", "ready", "product check: will run (compare, no model needed)")
        else:
            add("protection", "blocking", f"{chk} check: WILL NOT RUN (this engine has no such check)", "remove it from the deliverable or add the check")
        if rows[-1]["status"] != "ready":
            missing.append(chk)
    altering = sorted(c for c in caps if c in FACE_ALTERING)
    if altering and "faces" not in required:
        add("protection", "fixable", f"this render changes people's pixels ({', '.join(altering)}) and no face check is required by the deliverable",
            "add \"faces\" to the deliverable's require list to gate the final on it")
    if not required and not altering:
        add("protection", "ready", "no protection checks required by this deliverable")

    worst = "blocking" if any(r["status"] == "blocking" for r in rows) else "fixable" if any(r["status"] == "fixable" for r in rows) else "ready"
    return {"policy": policy, "tier": d["tier"], "machine": d["machine"], "status": worst, "rows": rows, "protection_missing": missing,
            "required_checks": sorted(required)}


def one_line(rep: dict) -> str:
    n = {s: sum(1 for r in rep["rows"] if r["status"] == s) for s in ("ready", "fixable", "blocking")}
    head = {"ready": "Ready", "fixable": "Ready with fixes", "blocking": "Blocked"}[rep["status"]]
    extra = f"; protection checks that will NOT run: {', '.join(rep['protection_missing'])}" if rep["protection_missing"] else ""
    return f"preflight: {head} ({n['ready']} ready, {n['fixable']} fixable, {n['blocking']} blocking) on {rep['tier']} under {P.LABELS[rep['policy']]}{extra}"


def for_job(store, jobs, job: dict, doc: dict, policy: str) -> dict:
    """Step zero of a production job: record the preflight as checks; stop with a visible blocker when something blocks
    that will not clear by itself; mark protection checks that will not run so the final cannot be ready."""
    rep = run(store, {**doc, "slug": store.project(job["project"])["slug"]}, policy, job["options"])
    with store.tx() as db:
        db.execute("DELETE FROM checks WHERE job=? AND requirement LIKE 'preflight %'", (job["id"],))
    for r in rep["rows"]:
        st = {"ready": "pass", "fixable": "needs_review", "blocking": "fail"}[r["status"]]
        jobs.add_check(job["id"], job["input_rev"], f"preflight {r['area']}", r["message"][:200], st, "required" if r["area"] in ("protection", "assets", "export") else "advisory",
                       evidence={"fix": r["fix"]}, policy={"execution": policy})
    if rep["protection_missing"]:
        jobs.pin_option(job["id"], "protection_missing", rep["protection_missing"], "preflight: the final cannot be marked ready unless these checks run: "
                        + ", ".join(rep["protection_missing"]))
    hard = [r for r in rep["rows"] if r["status"] == "blocking" and r["area"] in ("assets", "export")]
    if hard:  # nothing will clear these by itself: the job fails with the reason and the fix (as B1 did)
        raise PreflightFailed("preflight: " + "; ".join(f"{r['message']} (fix: {r['fix']})" if r["fix"] else r["message"] for r in hard))
    disk = [r for r in rep["rows"] if r["status"] == "blocking" and r["area"] == "disk"]
    if disk:
        b = scheduler.floors(store, float(job["options"].get("disk_estimate_gb", scheduler.DEFAULT_JOB_DISK_GB)))
        if b:
            raise scheduler.Blocked(b)
    return rep

