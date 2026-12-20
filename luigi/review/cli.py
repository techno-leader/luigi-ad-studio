"""`luigi review [project]`: open the review page for one project of this workspace."""
from __future__ import annotations

import sys


def cmd_review(args) -> int:
    from ..cli import _ws
    from ..project.store import Store, StoreError
    from .backend import ReviewError
    from .local import LocalBackend
    from .server import serve

    try:
        store = Store(_ws(args).root)
    except StoreError as e:
        print(f"luigi review: {e}", file=sys.stderr)
        return 2
    ref = args.project
    if not ref:
        ps = store.projects()
        if len(ps) != 1:
            names = ", ".join(p["slug"] for p in ps) or "none yet (make one with `luigi project create`)"
            print(f"luigi review: say which project. In this workspace: {names}", file=sys.stderr)
            return 2
        ref = ps[0]["slug"]
    try:
        backend = LocalBackend(store, ref)
    except ReviewError as e:
        print(f"luigi review: {e.message}", file=sys.stderr)
        return 2
    return serve(backend, port=args.port, open_browser=not args.no_browser, name=backend.project()["name"])


def add_parser(sub) -> None:
    p = sub.add_parser("review", help="open the review page for a project: watch, point, compare, accept, hand over")
    p.add_argument("project", nargs="?", help="project slug or id (optional when the workspace has one project)")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_review)
