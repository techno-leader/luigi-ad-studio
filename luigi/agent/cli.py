"""`luigi agent ...`, `luigi approve ...` and `luigi mcp`."""
from __future__ import annotations

import json
import os
import sys

from . import approvals


def _store(args):
    from ..cli import _ws
    from ..project.store import Store

    return Store(_ws(args).root)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _person() -> str:
    return f"human:{os.environ.get('USER', 'person')}"


# ---------------------------------------------------------------- luigi mcp
def cmd_mcp(args) -> int:
    try:
        import mcp  # noqa: F401
    except ImportError:
        print("error: the MCP server needs the official SDK: pip install 'luigi-video-studio[mcp]'", file=sys.stderr)
        return 1
    from .mcp_server import scope_from_args, serve_stdio

    if not args.project and not args.all_projects:
        print("error: name the projects this server may open (--project slug, repeatable) or pass --all-projects", file=sys.stderr)
        return 2
    serve_stdio(_store(args), scope_from_args(args))
    return 0


# ---------------------------------------------------------------- luigi agent
def cmd_call(args) -> int:
    from .api import Api
    from .mcp_server import scope_from_args

    try:
        payload = json.loads(args.json or "{}")
    except ValueError as e:
        print(f"error: --json is not JSON ({e})", file=sys.stderr)
        return 2
    out = Api(_store(args), scope_from_args(args), client=args.client).call(args.tool, payload)
    _print(out)
    return 0 if out["ok"] else 3


def cmd_tools(args) -> int:
    from .api import TOOLS

    for n, s in sorted(TOOLS.items()):
        print(f"{n:22} {s.kind:6} {s.summary}")
    return 0


def cmd_guide(args) -> int:
    from . import guide

    if args.check:
        ok = guide.is_current()
        print("docs/AGENT_GUIDE.md is current" if ok else "docs/AGENT_GUIDE.md is out of date: run luigi agent guide --write")
        return 0 if ok else 1
    if args.write:
        print(guide.write())
        return 0
    print(guide.generate())
    return 0


def cmd_log(args) -> int:
    from . import activity

    store = _store(args)
    rows = [c for c in activity.calls(store, args.project, args.limit, collapse_polls=False) if not args.job or c["job"] == args.job]
    for c in reversed(rows):
        print(activity.line(c))
    return 0


# ---------------------------------------------------------------- luigi approve
ROUTINE_OPS, ROUTINE_JOBS = approvals.ROUTINE_OPS, approvals.ROUTINE_JOBS


def cmd_approve(args) -> int:
    """List requests, decline or revoke (both only reduce access). Granting happens only on the token-gated Agents page
    (Luigi opens it itself when an agent asks; `luigi serve` also serves it): a terminal is not a boundary against an agent that can drive one (a pseudo-terminal passes any TTY
    check), so no command grants an approval (review 2, follow-up A)."""
    store = _store(args)
    if args.id in (None, "list"):
        rows = approvals.listing(store, status=None if args.all else "pending")
        if not rows:
            print("no pending approval requests" if not args.all else "no approvals")
        for a in rows:
            print(approvals.describe(a))
        if any(a["status"] == "pending" for a in rows):
            print("To approve: use Luigi's approval page. It opens in your browser by itself when an agent asks.")
        return 0
    a = approvals.get(store, args.id)
    if a is None:
        print(f"error: no approval request {args.id}", file=sys.stderr)
        return 2
    from . import activity

    if args.decline:
        try:
            out = approvals.decline(store, args.id, _person(), "cli")
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        activity.record_answer(store, out, "decline", {"auth": "terminal"}, a["created"])
        _print(out)
        return 0
    if args.revoke:
        out = approvals.revoke(store, args.id, _person())
        activity.record_answer(store, out, "revoke", {"auth": "terminal"}, a["created"])
        _print(out)
        return 0
    print(approvals.describe(a))
    print("Approvals are granted on Luigi's approval page, which opens in your browser by itself when an agent asks, or in the chat where the client asks you directly.")
    return 1


def add_parsers(sub) -> None:
    m = sub.add_parser("mcp", help="the local MCP server for agents (stdio): Claude Code, Claude Desktop, Codex")
    m.add_argument("--project", action="append", help="a project this server may open (repeatable)")
    m.add_argument("--all-projects", action="store_true", help="open every project in the workspace")
    m.add_argument("--media-root", action="append", help="a folder ingest_assets may read footage from (repeatable)")
    m.add_argument("--read-only", action="store_true", help="offer the read tools only")
    m.set_defaults(fn=cmd_mcp)

    a = sub.add_parser("agent", help="the agent tool contract: call a tool, list tools, the guide, the action log")
    asub = a.add_subparsers(dest="sub", required=True)
    c = asub.add_parser("call", help="call one tool exactly as an MCP client would")
    c.add_argument("tool")
    c.add_argument("--json", help="the arguments as a JSON object")
    c.add_argument("--project", action="append")
    c.add_argument("--all-projects", action="store_true")
    c.add_argument("--media-root", action="append")
    c.add_argument("--read-only", action="store_true")
    c.add_argument("--client", default="cli", help="name recorded in the action log")
    c.set_defaults(fn=cmd_call)
    asub.add_parser("tools", help="the tools and what they do").set_defaults(fn=cmd_tools)
    g = asub.add_parser("guide", help="print, write or check docs/AGENT_GUIDE.md")
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    g.set_defaults(fn=cmd_guide)
    lg = asub.add_parser("log", help="what agents did, in plain words")
    lg.add_argument("--project")
    lg.add_argument("--job")
    lg.add_argument("--limit", type=int, default=200)
    lg.set_defaults(fn=cmd_log)

    ap = sub.add_parser("approve", help="list approval requests from agents, or decline or revoke one (granting happens on Luigi's approval page or in the chat)")
    ap.add_argument("id", nargs="?", help="an apr_ id (omit or 'list' to list pending requests)")
    ap.add_argument("--decline", action="store_true")
    ap.add_argument("--revoke", action="store_true")
    ap.add_argument("--all", action="store_true", help="with list: every approval, not only pending")
    ap.set_defaults(fn=cmd_approve)
