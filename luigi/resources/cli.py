"""luigi resources: the machine profile, packs, policy, storage, cleanup, proxies and preflight (B2).

    python -m luigi.resources profile [--measure] [--json]
    python -m luigi.resources packs
    python -m luigi.resources install <pack>... | --starter
    python -m luigi.resources verify [<pack>] [--deep]
    python -m luigi.resources rollback <pack>
    python -m luigi.resources policy [local_only|local_preferred|fastest]      (workspace default; D2 local_preferred)
    python -m luigi.resources storage [--project slug] [--json]
    python -m luigi.resources clean [--apply] [--yes]
    python -m luigi.resources proxies <project> [--apply]
    python -m luigi.resources preflight <project> [--rev n] [--policy p] [--json]
    python -m luigi.resources leases

Every command takes --workspace (default: LUIGI_WORKSPACE, else the current folder). `luigi resources ...` is the same
once it is registered in luigi/cli.py (after the B3 merge).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import packs, policy, profile, scheduler, storage


def _store(args):
    from ..project.store import Store

    return Store(Path(getattr(args, "workspace", None) or os.environ.get("LUIGI_WORKSPACE") or ".").expanduser())


def _gb(n: int | float) -> str:
    return f"{n / 1024 ** 3:.2f} GB"


def cmd_profile(args) -> int:
    d = profile.detect()
    if args.measure:
        d = profile.measure(d, log=lambda m: print(m, file=sys.stderr))
    store = None
    try:
        store = _store(args)
    except Exception:  # noqa: BLE001 (a profile works without a workspace)
        store = None
    profile.save(d, store)
    print(json.dumps(d, indent=1) if args.json else "\n".join(profile.summary(d)))
    return 0


def cmd_packs(args) -> int:
    rows = packs.status()
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    for r in rows:
        st = "ready" if not r["problems"] else f"{len(r['problems'])} file(s) missing or wrong"
        print(f"{r['pack']:14s} {r['size_gb']:5.2f} GB  shipped {r['shipped']}  active {r['active'] or '-':6s} {'starter ' if r['starter'] else 'optional'}  {st}")
        print(f"{'':14s} {r['summary']}")
    return 0


def cmd_install(args) -> int:
    names = list(packs.STARTER) if args.starter else args.packs
    if not names:
        print("name a pack, or --starter (runtime, analysis, motion)", file=sys.stderr)
        return 2
    for n in names:
        print(f"{n}:")
        try:
            packs.install(n)
        except packs.PackError as e:
            print(f"  {e}", file=sys.stderr)
            return 1
    return 0


def cmd_verify(args) -> int:
    bad = 0
    for n in ([args.pack] if args.pack else list(packs.ORDER)):
        problems = packs.verify(n, deep=args.deep)
        print(f"{n:14s} " + ("ok" if not problems else "; ".join(f"{k}: {v}" for k, v in list(problems.items())[:3])))
        bad += bool(problems)
    return 1 if bad else 0


def cmd_rollback(args) -> int:
    try:
        v = packs.rollback(args.pack)
    except packs.PackError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"{args.pack}: active version is now {v}")
    return 0


def cmd_policy(args) -> int:
    root = Path(getattr(args, "workspace", None) or os.environ.get("LUIGI_WORKSPACE") or ".").expanduser()
    if args.set:
        before = policy.workspace_default(root)
        policy.set_workspace_default(root, args.set)
        if policy.stricter(before, args.set) == before and before != args.set and (root / ".luigi" / "state.db").is_file():
            from ..agent import activity  # loosening the data boundary is a visible entry in the agents panel (review 3, 1)
            from ..project.store import Store

            activity.record_local(Store(root), "local shell", "set_policy_terminal", f"execution policy loosened: {before} -> {args.set}")
    p = policy.workspace_default(root)
    r = policy.reasoning_rule(p)
    print(f"execution policy: {policy.LABELS[p]} ({p})\neditorial reasoning: {r['note']} (thumbnails up to {r['thumbnail_max_px']} px)")
    return 0


def cmd_storage(args) -> int:
    store = _store(args)
    items = storage.scan(store, project=args.project)
    if args.json:
        print(json.dumps(items, indent=1))
        return 0
    s = storage.summary(items)
    for k in ("protected", "rebuildable", "reclaimable"):
        print(f"{k:12s} {_gb(s['by_class'].get(k, 0))}")
    print("by group:")
    for g, n in sorted(s["by_group"].items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {g:32s} {_gb(n)}")
    print(f"cleanup would free {_gb(s['offered_bytes'])} (luigi resources clean)")
    return 0


def cmd_clean(args) -> int:
    store = _store(args)
    dry = storage.clean(store, apply=False)
    for i in dry["items"]:
        print(f"  {i['class']:11s} {_gb(i['bytes'])}  {i['why']}: {i['path']}")
    print(f"{len(dry['items'])} item(s), {_gb(dry['freed_bytes'])}. Protected items (originals, renders, the database, ledgers) are never offered.")
    if not args.apply or not dry["items"]:
        print("dry run; nothing removed (add --apply)")
        return 0
    if not args.yes:
        if input("type 'clean' to remove them: ").strip() != "clean":
            print("nothing removed")
            return 1
    done = storage.clean(store, apply=True)
    print(f"removed {len(done['items'])} item(s), freed {_gb(done['freed_bytes'])}; log: {store.dir / 'cleanup.log'}")
    return 0


def cmd_proxies(args) -> int:
    from . import proxies

    rows = proxies.make(_store(args), args.project, apply=args.apply)
    if args.json:
        print(json.dumps(rows, indent=1))
    print("recorded on the project" if args.apply else "dry run (add --apply to record the mappings on the project)")
    return 0 if all(r.get("verified", True) for r in rows) else 1


def cmd_preflight(args) -> int:
    from . import preflight

    store = _store(args)
    p = store.project(args.project)
    rev = store.revision(p["id"], args.rev)
    pol = args.policy or policy.resolve(store.root, rev["doc"], {})
    rep = preflight.run(store, {**rev["doc"], "slug": p["slug"]}, pol)
    if args.json:
        print(json.dumps(rep, indent=1))
    else:
        print(preflight.one_line(rep))
        for r in rep["rows"]:
            print(f"  {r['status']:8s} {r['area']:10s} {r['message']}" + (f"  -> {r['fix']}" if r["fix"] else ""))
    return 2 if rep["status"] == "blocking" else 0


def cmd_leases(args) -> int:
    for r in scheduler.leases(_store(args)):
        print(f"{r['resource']:4s} {r['amount']:4.1f} job {r['job']} stage {r['stage']} holder {r['holder']}")
    return 0


def add_parsers(sub) -> None:
    r = sub.add_parser("resources", help="machine profile, model packs, policy, storage, cleanup, preflight (B2)")
    rs = r.add_subparsers(dest="rcmd", required=True)
    build(rs)


def build(rs) -> None:
    def ws(p):
        p.add_argument("--workspace", default=argparse.SUPPRESS)  # keeps `luigi -w X resources ...` working
        return p
    p = ws(rs.add_parser("profile", help="detect (and --measure) this machine"))
    p.add_argument("--measure", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_profile)
    p = ws(rs.add_parser("packs", help="installed and available packs"))
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_packs)
    p = ws(rs.add_parser("install", help="install packs (resumable)"))
    p.add_argument("packs", nargs="*")
    p.add_argument("--starter", action="store_true")
    p.set_defaults(fn=cmd_install)
    p = ws(rs.add_parser("verify", help="check pack files"))
    p.add_argument("pack", nargs="?")
    p.add_argument("--deep", action="store_true")
    p.set_defaults(fn=cmd_verify)
    p = ws(rs.add_parser("rollback", help="back to a pack's previous version"))
    p.add_argument("pack")
    p.set_defaults(fn=cmd_rollback)
    p = ws(rs.add_parser("policy", help="the workspace's default execution policy"))
    p.add_argument("set", nargs="?", choices=policy.POLICIES)
    p.set_defaults(fn=cmd_policy)
    p = ws(rs.add_parser("storage", help="disk use by class, project, cache and pack"))
    p.add_argument("--project")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_storage)
    p = ws(rs.add_parser("clean", help="safe cleanup (dry run unless --apply)"))
    p.add_argument("--apply", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_clean)
    p = ws(rs.add_parser("proxies", help="measure and record proxy mappings"))
    p.add_argument("project")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_proxies)
    p = ws(rs.add_parser("preflight", help="readiness of a project revision on this machine"))
    p.add_argument("project")
    p.add_argument("--rev", type=int)
    p.add_argument("--policy", choices=policy.POLICIES)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_preflight)
    p = ws(rs.add_parser("leases", help="GPU and CPU leases held now"))
    p.set_defaults(fn=cmd_leases)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="luigi resources", description=__doc__.splitlines()[0])
    rs = ap.add_subparsers(dest="rcmd", required=True)
    build(rs)
    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)
