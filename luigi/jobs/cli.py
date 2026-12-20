"""`luigi job ...` and `luigi worker`."""
from __future__ import annotations

import json
import os
import subprocess  # nosec B404: a fixed argv (this interpreter running luigi.jobs), never a shell
import sys
import time

from ..project.store import Store
from .store import FINAL, JobError, Jobs
from .worker import Worker, reconcile


def _store(args) -> Store:
    from ..cli import _ws

    return Store(_ws(args).root)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def ensure_worker(store: Store, idle_exit_s: float = 60.0) -> int | None:
    """Start a background worker for this workspace when none is alive. Returns its pid (None if one was running)."""
    if Worker.running(store):
        return None
    log = open(store.dir / "worker.log", "ab")  # noqa: SIM115 (handed to the child process)
    cmd = [sys.executable, "-m", "luigi", "-w", str(store.root), "worker", "--idle-exit", str(idle_exit_s)]
    p = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ))  # noqa: S603  # nosec B603
    return p.pid


def cmd_worker(args) -> int:
    w = Worker(_store(args), lease_s=args.lease)
    if args.once:
        jid = w.run_once()
        print(jid or "queue empty")
        return 0
    w.run(idle_exit_s=args.idle_exit)
    return 0


def cmd_list(args) -> int:
    for j in Jobs(_store(args)).list(args.project):
        print(f"{j['id']}  {j['state']:17}  {j['kind']:12} r{j['input_rev']}  {j['stage'] or '':12} {j['created']}")
    return 0


def cmd_status(args) -> int:
    _print(Jobs(_store(args)).status(args.job))
    return 0


def cmd_wait(args) -> int:
    jobs = Jobs(_store(args))
    t0, last = time.time(), None
    while True:
        st = jobs.status(args.job)
        line = f"{st['state']}: {st['story'] or ''}"
        if line != last and not args.quiet:
            print(line, flush=True)
            last = line
        if st["state"] in FINAL or st["state"] == "waiting_for_input":
            _print(st)
            return 0 if st["state"] == "completed" else 1
        if args.timeout and time.time() - t0 > args.timeout:
            print("timed out waiting (the job carries on)", file=sys.stderr)
            return 4
        time.sleep(0.5)


def cmd_cancel(args) -> int:
    print(Jobs(_store(args)).cancel(args.job, os.environ.get("USER", "cli")))
    return 0


def cmd_answer(args) -> int:
    if args.decision == "hosted" or args.decision.startswith("install:"):
        # sends data off this Mac or installs models: a person at a terminal, who reads what leaves and types it back. A
        # shell-capable agent running as this user can still drive a pseudo-terminal, so it is also logged (review 3, 8)
        store = _store(args)
        jobs = Jobs(store)
        d = next((x for x in jobs.decisions(args.job) if x["id"] == args.decision), None)
        if d is None:
            print(f"error: job {args.job} has no decision {args.decision!r}", file=sys.stderr)
            return 2
        if not sys.stdin.isatty():
            print("error: this decision sends data off this Mac or installs models; answer it at a terminal (stdin is not a TTY)", file=sys.stderr)
            return 2
        j = jobs.job(args.job)
        print(f"Job {args.job} asks: {d['question']}")
        if j.get("blocker"):
            print(f"What it needs: {j['blocker'].get('message')}")
        print(f"Your answer: {args.choice}")
        if input(f"Type the decision id ({args.decision}) to confirm: ").strip() != args.decision:
            print("not answered")
            return 1
        from ..agent import activity

        activity.record_local(store, "local shell", "answer_decision_terminal", f"{args.decision}: {args.choice} for job {args.job} ({d['question']})",
                              project=j["project"], job=args.job)
    try:
        _print(Jobs(_store(args)).answer(args.job, args.decision, args.choice, os.environ.get("USER", "cli")))
    except JobError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def cmd_reconcile(args) -> int:
    if (args.charged is None) == (not args.not_charged):
        print("error: say what the provider shows: --charged USD or --not-charged", file=sys.stderr)
        return 2
    _print(reconcile(_store(args), args.job, args.charged, os.environ.get("USER", "human")))
    return 0


def add_parsers(sub) -> None:
    w = sub.add_parser("worker", help="run queued jobs for this workspace (one at a time per project)")
    w.add_argument("--once", action="store_true", help="run one job and exit")
    w.add_argument("--idle-exit", type=float, help="exit after this many seconds with nothing to do")
    w.add_argument("--lease", type=float, default=20.0, help="seconds a job stays claimed without a heartbeat")
    w.set_defaults(fn=cmd_worker)
    j = sub.add_parser("job", help="durable jobs: list, status, wait, cancel, answer, reconcile")
    js = j.add_subparsers(dest="sub", required=True)
    li = js.add_parser("list")
    li.add_argument("project", nargs="?")
    li.set_defaults(fn=cmd_list)
    for name, fn in (("status", cmd_status), ("cancel", cmd_cancel)):
        p = js.add_parser(name)
        p.add_argument("job")
        p.set_defaults(fn=fn)
    wt = js.add_parser("wait", help="follow a job's story until it stops")
    wt.add_argument("job")
    wt.add_argument("--timeout", type=float)
    wt.add_argument("--quiet", action="store_true")
    wt.set_defaults(fn=cmd_wait)
    a = js.add_parser("answer", help="answer a decision the job is waiting on")
    a.add_argument("job")
    a.add_argument("decision")
    a.add_argument("choice")
    a.set_defaults(fn=cmd_answer)
    r = js.add_parser("reconcile", help="after checking the provider, settle or release a paid call whose outcome is unknown")
    r.add_argument("job")
    r.add_argument("--charged", type=float, help="what the provider charged, USD")
    r.add_argument("--not-charged", action="store_true")
    r.set_defaults(fn=cmd_reconcile)
