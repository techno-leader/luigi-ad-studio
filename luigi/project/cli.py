"""`luigi project ...` commands on the shared project (B1). Every edit names the revision it was made against
(`--expect N`); a stale one exits 3 with what changed since, an invalid one exits 2 with every problem."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .ops import OpError
from .schema import ProjectInvalid, rate_of
from .service import Conflict, Service
from .store import Store, StoreError

EXIT_INVALID, EXIT_STALE = 2, 3


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def service(args) -> Service:
    from ..cli import _ws

    return Service(Store(_ws(args).root))


def actor(args) -> dict:
    raw = getattr(args, "actor", None) or os.environ.get("LUIGI_ACTOR") or "cli"
    kind, _, name = raw.partition(":")
    return {"kind": kind, "name": name or os.environ.get("USER", "")}


def guarded(fn):
    def run(args) -> int:
        try:
            return int(fn(args) or 0)
        except Conflict as e:
            _print({"error": "stale", **e.info})
            print(f"error: {e}", file=sys.stderr)
            return EXIT_STALE
        except (OpError, ProjectInvalid) as e:
            _print({"error": "invalid", "problems": e.problems})
            print("error: " + "; ".join(e.problems[:3]), file=sys.stderr)
            return EXIT_INVALID
        except StoreError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    return run


def timeline_lines(doc: dict) -> list[str]:
    r = rate_of(doc)
    out = []
    for coll, tag in (("items", "shot"), ("captions", "caption"), ("titles", "title"), ("motion", "motion")):
        rows = sorted(doc[coll].items(), key=lambda kv: (kv[1].get("track", ""), kv[1]["tl"]["in"]))
        for oid, x in rows:
            what = x.get("label") or x.get("text") or x.get("cap") or ""
            src = ""
            if coll == "items":
                a = doc["assets"][x["asset"]]
                src = f"  <- {a.get('name', x['asset'])} [{x['src']['in']}, {x['src']['out']})"
            out.append(f"{x.get('track', tag):3} {r.timecode(x['tl']['in'])} to {r.timecode(x['tl']['out'])}  {oid}  {tag}: {what}{src}")
    return out


@guarded
def cmd_create(args) -> int:
    o = service(args).create(args.slug, args.name or args.slug, rate=args.rate, brand=args.brand or "", aspects=tuple(args.aspect or ["9:16"]))
    _print(o.summary())
    return 0


@guarded
def cmd_open(args) -> int:
    o = service(args).open(args.project, args.rev)
    if args.json:
        _print({"summary": o.summary(), "doc": o.doc})
        return 0
    _print(o.summary())
    for line in timeline_lines(o.doc):
        print(line)
    return 0


@guarded
def cmd_history(args) -> int:
    for b in service(args).history(args.project, args.since):
        who = b["actor"]["kind"] + (f":{b['actor']['name']}" if b["actor"].get("name") else "")
        print(f"r{b['new_rev']}  {b['id']}  {who}  {b['reason']}" + (f"  (undo of {b['undo_of']})" if b["undo_of"] else ""))
        for line in b["diff"]:
            print(f"    {line}")
    return 0


def _ops_from(args) -> list[dict]:
    ops = []
    if args.ops:
        ops += json.loads(Path(args.ops).read_text(encoding="utf-8"))
    for o in args.op or []:
        ops.append(json.loads(o))
    return ops


def _result(r: dict) -> int:
    _print({k: r[k] for k in ("revision", "sha256", "batch", "diff")})
    return 0


@guarded
def cmd_edit(args) -> int:
    svc, ops = service(args), _ops_from(args)
    if args.dry_run:
        _print(svc.preview(args.project, ops, actor(args)))
        return 0
    return _result(svc.apply(args.project, args.expect, ops, actor(args), args.reason or ""))


@guarded
def cmd_replace_shot(args) -> int:
    """Swap a shot's source: a file (added as an asset, or matched by checksum) or an asset id, from --in seconds."""
    from ..providers.base import file_sha256
    from .assets import describe_file
    from .ops import asset_rate

    svc = service(args)
    o = svc.open(args.project)
    ops = []
    if args.asset.startswith("ast_"):
        aid = args.asset
    else:
        sha = file_sha256(Path(args.asset).expanduser())
        aid = next((k for k, a in o.doc["assets"].items() if a["sha256"] == sha), None)
        if aid is None:
            rec = describe_file(args.asset, licence=args.licence, declared_by=actor(args)["name"])
            ops.append({"op": "asset.add", "asset": rec})
            from .ids import new_id

            aid = new_id("ast")
            ops[0]["id"] = aid
            o.doc["assets"][aid] = rec
    ar = asset_rate(o.doc, aid)
    op = {"op": "item.replace_source", "id": args.item, "asset": aid, "src_in": ar.frames(args.src_in)}
    if args.src_out is not None:
        op.update(src_out=ar.frames(args.src_out), ripple=args.ripple)
    ops.append(op)
    return _result(svc.apply(args.project, args.expect, ops, actor(args), args.reason or "replace shot"))


@guarded
def cmd_caption(args) -> int:
    svc = service(args)
    r = svc.apply(args.project, args.expect, [{"op": "caption.set_text", "id": args.caption, "text": args.text}], actor(args), args.reason or "edit caption")
    return _result(r)


@guarded
def cmd_undo(args) -> int:
    return _result(service(args).undo(args.project, args.batch, args.expect, actor(args), args.reason or ""))


@guarded
def cmd_render(args) -> int:
    """Queue a render of one exact revision and print the job id at once (a worker is started when none runs)."""
    from ..jobs import Jobs
    from ..jobs.cli import ensure_worker

    svc = service(args)
    o = svc.open(args.project, args.rev)
    kind = "legacy_film" if o.doc.get("recipe", {}).get("kind") == "film" else "render"
    opts = {"provider": args.provider} if args.provider else {}
    if args.confirm_usd is not None:
        opts["confirm_usd"] = args.confirm_usd
    jid = Jobs(svc.store).submit(o.id, kind, rev=o.revision, options=opts)
    pid = None if args.no_worker else ensure_worker(svc.store)
    _print({"job": jid, "kind": kind, "revision": o.revision, "sha256": o.sha256, "worker_started": pid})
    if args.wait:
        from ..jobs.cli import cmd_wait

        args.job, args.timeout, args.quiet = jid, None, False
        return cmd_wait(args)
    return 0


@guarded
def cmd_import_edl(args) -> int:
    from .legacy import import_edl

    clips = dict(c.split("=", 1) for c in args.clip or [])
    params = json.loads(Path(args.params).read_text(encoding="utf-8")) if args.params else None
    _print(import_edl(service(args), args.slug, args.edl, clips, transcript=args.transcript, params=params, licence=args.licence,
                      name=args.name, actor=actor(args)))
    return 0


@guarded
def cmd_import_film(args) -> int:
    from ..cli import _ws
    from .legacy import import_film

    _print(import_film(service(args), _ws(args), args.ws_project, args.film, slug=args.slug, actor=actor(args)))
    return 0


def cmd_export(args) -> int:
    from .snapshot import SnapshotError, export_snapshot

    try:
        _print(export_snapshot(service(args), args.project, args.to, rev=args.rev, by_reference=args.by_reference, render_job=args.render,
                               history=not args.no_history))
    except SnapshotError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_import(args) -> int:
    from .snapshot import SnapshotError, import_snapshot

    try:
        _print(import_snapshot(service(args), args.bundle, slug=args.slug, search=args.search, accept_missing=args.accept_missing,
                               new_id=args.new_id))
    except SnapshotError as e:
        if e.report:
            _print(e.report)
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INVALID
    return 0


def add_project_commands(ps) -> None:
    """Subcommands under `luigi project` (next to the older `project new`)."""
    def common(p, expect=True):
        p.add_argument("project", help="project slug or prj_ id")
        if expect:
            p.add_argument("--expect", type=int, required=True, help="the revision you read (the head); a stale one is refused")
            p.add_argument("--reason", help="why, for the history")
        p.add_argument("--actor", help="kind[:name], kind one of human, cli, agent, assistant, ui (default $LUIGI_ACTOR or cli)")

    c = ps.add_parser("create", help="a new shared project in this workspace's database")
    c.add_argument("slug")
    c.add_argument("--name")
    c.add_argument("--rate", default="30/1", help="sequence rate, e.g. 30/1 or 30000/1001")
    c.add_argument("--brand")
    c.add_argument("--aspect", action="append", help="aspect ratio to deliver (repeat; default 9:16 only)")
    c.set_defaults(fn=cmd_create)
    for name in ("open", "show"):
        o = ps.add_parser(name, help="the project at its head (or --rev): summary and timeline")
        o.add_argument("project")
        o.add_argument("--rev", type=int)
        o.add_argument("--json", action="store_true", help="print the whole document")
        o.set_defaults(fn=cmd_open)
    h = ps.add_parser("history", help="change batches with their diffs")
    h.add_argument("project")
    h.add_argument("--since", type=int, default=0)
    h.set_defaults(fn=cmd_history)
    e = ps.add_parser("edit", help="apply a batch of typed operations atomically")
    common(e)
    e.add_argument("--ops", help="a JSON file holding a list of operations")
    e.add_argument("--op", action="append", help="one operation as JSON (repeat)")
    e.add_argument("--dry-run", action="store_true", help="show the diff and problems without writing")
    e.set_defaults(fn=cmd_edit)
    r = ps.add_parser("replace-shot", help="replace a shot's source with another file or asset")
    common(r)
    r.add_argument("item", help="the itm_ id of the shot")
    r.add_argument("--asset", required=True, help="a media file or an ast_ id")
    r.add_argument("--in", dest="src_in", type=float, default=0.0, help="source in point, seconds")
    r.add_argument("--out", dest="src_out", type=float, help="source out point, seconds (default: keep the shot's length)")
    r.add_argument("--ripple", action="store_true", help="with --out: move everything after the shot")
    r.add_argument("--licence", default="asset:client-footage", help="rights of a new file (a licence registry id)")
    r.set_defaults(fn=cmd_replace_shot)
    cp = ps.add_parser("caption", help="change one caption page's text")
    common(cp)
    cp.add_argument("caption", help="the cap_ id")
    cp.add_argument("--text", required=True)
    cp.set_defaults(fn=cmd_caption)
    u = ps.add_parser("undo", help="undo a change batch as a new revision")
    common(u)
    u.add_argument("batch", help="the bat_ id")
    u.set_defaults(fn=cmd_undo)
    rn = ps.add_parser("render", help="queue a render of the head (or --rev) and print the job id at once")
    rn.add_argument("project")
    rn.add_argument("--rev", type=int)
    rn.add_argument("--wait", action="store_true", help="follow the job until it stops")
    rn.add_argument("--no-worker", action="store_true", help="only queue it (a `luigi worker` will pick it up)")
    rn.add_argument("--provider", choices=["fal", "higgsfield", "local", "mock"], help="film projects: the generation provider")
    rn.add_argument("--confirm-usd", type=float, help="film projects: the spend you approve")
    rn.set_defaults(fn=cmd_render)
    ie = ps.add_parser("import-edl", help="a deliver EDL JSON and its clips as a new shared project")
    ie.add_argument("slug")
    ie.add_argument("edl")
    ie.add_argument("--clip", action="append", help="slot=path, e.g. v1=take.mov (repeat)")
    ie.add_argument("--transcript", help="words in timeline time (deliver's transcript input): becomes caption pages")
    ie.add_argument("--params", help="deliver parameters JSON (aspects, type.titles, sound.sfx.events)")
    ie.add_argument("--licence", default="asset:client-footage", help="rights of the clips (a licence registry id)")
    ie.add_argument("--name")
    ie.add_argument("--actor")
    ie.set_defaults(fn=cmd_import_edl)
    im = ps.add_parser("import-film", help="a film spec from this workspace as a shared project (rendered by the Builder)")
    im.add_argument("ws_project", help="the workspace project holding the film")
    im.add_argument("film")
    im.add_argument("--slug", help="default <project>-<film>")
    im.add_argument("--actor")
    im.set_defaults(fn=cmd_import_film)
    ex = ps.add_parser("export", help="a portable snapshot of one revision (a folder; safe to copy to OneDrive with ditto --noclone)")
    ex.add_argument("project")
    ex.add_argument("--to", required=True, help="a new, empty folder")
    ex.add_argument("--rev", type=int)
    ex.add_argument("--by-reference", action="store_true", help="carry checksums and original paths, not the media")
    ex.add_argument("--render", help="also carry this job's render folder")
    ex.add_argument("--no-history", action="store_true")
    ex.set_defaults(fn=cmd_export)
    ip = ps.add_parser("import", help="open a snapshot in this workspace, relinking media by checksum")
    ip.add_argument("bundle")
    ip.add_argument("--slug")
    ip.add_argument("--search", action="append", help="a folder to look for media in (repeat)")
    ip.add_argument("--accept-missing", action="store_true", help="import even when some media cannot be found")
    ip.add_argument("--new-id", action="store_true", help="give the project a new id (when this workspace already has it)")
    ip.set_defaults(fn=cmd_import)
