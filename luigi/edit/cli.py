"""`luigi edit ...`: the engine from the command line.

    luigi edit list                                   capabilities, their backends and what each would use here
    luigi edit doctor                                 ML environment, devices, keys, golden clips, licence registry
    luigi edit run probe --in src=take.mov
    luigi edit run matte --in src=take.mov --params '{"objects": [{"prompt": "woman"}], "start": 6, "end": 11}'
    luigi edit run cleanplate --in src=take.mp4 --in mask=mask.mp4 --params '{"prompt": "an empty wall"}' --backend fal --ledger spend.jsonl
    luigi edit golden fetch                           cut the golden clips from OneDrive into ~/Claude code/luigi_golden
    luigi edit run track --in src=take.mov --in graphic=label.png --params '{"quad": [[x, y], [x, y], [x, y], [x, y]]}'
    luigi edit run depth --in src=take.mov --params '{"end": 1, "parallax": {"move": "orbit"}}'
    luigi edit run composite --in plate=take.mov --in l1=pinned.mov --params '{"layers": [{"src": "l1", "grain": true}]}'
    luigi edit run colour --in src=b.mov --in hero=a.mov                      match b to a; match.cube for Premiere; skin-line check
    luigi edit run time --in src=t.mov --in music=m.wav --params '{"keys": [{"at": "beat:5", "speed": 1}, {"at": "beat:6", "speed": 0.25}]}'
    luigi edit run time --in src=wide.mp4 --params '{"aspect": "9:16"}'      reframe with a virtual camera
    luigi edit reference [--check]                    write docs/ENGINE_REFERENCE.md from the registry (--check: is it current?)
    luigi edit fetch-weights [--check]                pinned P1, P3 and P4 model weights into the ML weights folder
"""
from __future__ import annotations

import json
import sys

from ..ledger import BudgetExceeded, Ledger
from . import backends as B
from . import devices, golden, licences
from .contract import CapabilityError, run
from .registry import all_caps


def cmd_list(args) -> int:
    for name, cap in all_caps().items():
        try:
            chosen = B.choose(cap).name
        except B.BackendError:
            chosen = "none available"
        print(f"{name:10} v{cap.version:5} {cap.summary}")
        print(f"{'':16}backends: {', '.join(b.name for b in cap.backends)}  (auto here: {chosen})")
        opt = "".join(f", {o}?" for o in cap.optional)
        print(f"{'':16}inputs: {', '.join(cap.inputs)}{opt}  params: {', '.join(sorted(cap.defaults)) or '-'}")
    return 0


def cmd_doctor(args) -> int:
    p = devices.probe()
    print(f"ML environment : {p.get('python') or 'missing'}  (torch {p.get('torch') or '-'})")
    print(f"devices        : cuda {'yes ' + p.get('cuda_name', '') if p.get('cuda') else 'no'}, mps {'yes' if p.get('mps') else 'no'}, cpu {'yes' if p.get('torch') else 'no'}")
    if p.get("error"):
        print(f"  note: {p['error']}")
    print(f"weights folder : {devices.ml_home() / 'hf_home'}")
    for b in (B.LOCAL_CUDA, B.LOCAL_MPS, B.LOCAL_CPU, B.FAL):
        ok, why = B.available(b)
        print(f"backend {b.name:11}: {'available' if ok else 'not available'} ({why})")
    reg = licences.registry()
    by = {}
    for v in reg.values():
        by[v["status"]] = by.get(v["status"], 0) + 1
    print("licence registry: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    caps = all_caps()
    print(f"capabilities   : {len(caps)} ({', '.join(caps)})")
    try:
        from . import weights

        left = weights.missing()
        print("pinned weights : " + ("all present" if not left else "missing " + ", ".join(left) + "  (run: luigi edit fetch-weights)"))
    except Exception as e:  # noqa: BLE001  (doctor reports, never crashes)
        print(f"pinned weights : not checked ({str(e)[:120]})")
    have = [i for i in golden.ids() if golden.path(i)]
    print(f"golden clips   : {len(have)} of {len(golden.ids())} in {golden.folder()}" + ("" if len(have) == len(golden.ids()) else "  (run: luigi edit golden fetch)"))
    return 0


def workspace_of(args):
    """The workspace, found as `luigi` finds it (luigi.pipeline.workspace_root): -w, $LUIGI_WORKSPACE, ./workspace, else
    the current folder, so a setup "no" to the shipped packs holds for `luigi edit` too."""
    from ..pipeline import workspace_root

    return workspace_root(getattr(args, "workspace", None)).resolve()


def with_workspace(cap, params, root):
    from .brand import with_workspace as w

    return w(cap, params, root)


def cmd_run(args) -> int:
    inputs = {}
    for kv in args.inputs or []:
        if "=" not in kv:
            print("error: --in takes slot=path, e.g. src=take.mov", file=sys.stderr)
            return 2
        k, v = kv.split("=", 1)
        inputs[k] = v
    try:
        params = json.loads(args.params) if args.params else {}
    except json.JSONDecodeError as e:
        print(f"error: --params is not JSON ({e})", file=sys.stderr)
        return 2
    try:
        ledger = None
        if args.ledger:
            ledger = Ledger(args.ledger, float(args.budget))
        params = with_workspace(args.capability, params, workspace_of(args))   # the workspace's brand packs (a setup "no" holds)
        r = run(args.capability, inputs, params, backend=args.backend, mode=args.mode, force=args.force, ledger=ledger)
    except (CapabilityError, B.BackendError, licences.LicenceBlocked, BudgetExceeded) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r.to_json(), indent=1))
    return 0 if r.qc.get("ok", True) else 3


def cmd_golden(args) -> int:
    if args.action == "list":
        for c in golden.manifest():
            p = golden.path(c["id"])
            print(f"{c['id']:22} {'here' if p else 'not fetched':12} {c['tests'][0]}")
        return 0
    idx = golden.fetch(force=args.force)
    bad = [k for k, v in idx.items() if not v["ok"]]
    print(f"{len(idx) - len(bad)} of {len(idx)} golden clips in {golden.folder()}")
    return 1 if bad else 0


def cmd_weights(args) -> int:
    from . import weights

    try:
        left = weights.missing() if args.check else weights.fetch()
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("all pinned weights present" if not left else "missing: " + ", ".join(left))
    return 1 if left else 0


def cmd_reference(args) -> int:
    from . import reference

    if args.check:
        ok = reference.is_current()
        print(f"{reference.DOC}: {'current' if ok else 'out of date (run: luigi edit reference)'}")
        return 0 if ok else 1
    print(f"wrote {reference.write()}")
    return 0


def add_parser(sub) -> None:
    e = sub.add_parser("edit", help="the editing engine: capabilities, devices, golden clips")
    es = e.add_subparsers(dest="sub", required=True)
    es.add_parser("list", help="capabilities and where each would run here").set_defaults(fn=cmd_list)
    es.add_parser("doctor", help="ML environment, devices, backends, licences, golden clips").set_defaults(fn=cmd_doctor)
    r = es.add_parser("run", help="run one capability")
    r.add_argument("capability")
    r.add_argument("--in", dest="inputs", action="append", help="slot=path (repeat for several inputs)")
    r.add_argument("--params", help="JSON object of parameters")
    r.add_argument("--backend", default="auto")
    r.add_argument("--mode", choices=["client", "rd"], default="client", help="client: commercially clean models only")
    r.add_argument("--force", action="store_true", help="ignore the cache")
    r.add_argument("--ledger", help="spend ledger (JSON lines) a paid backend reserves and records on")
    r.add_argument("--budget", default="10", help="USD budget the ledger guards (default 10)")
    r.set_defaults(fn=cmd_run)
    g = es.add_parser("golden", help="the fixed test clips")
    g.add_argument("action", choices=["list", "fetch"])
    g.add_argument("--force", action="store_true")
    g.set_defaults(fn=cmd_golden)
    w = es.add_parser("fetch-weights", help="download the pinned P1, P3 and P4 model weights into the ML weights folder")
    w.add_argument("--check", action="store_true", help="only list what is missing")
    w.set_defaults(fn=cmd_weights)
    rf = es.add_parser("reference", help="write docs/ENGINE_REFERENCE.md (the engine reference) from the registry")
    rf.add_argument("--check", action="store_true", help="exit 1 if the file is out of date")
    rf.set_defaults(fn=cmd_reference)
