"""`luigi editor`: the built-in edit run and the person's side of it (answers, preferences, policies)."""
from __future__ import annotations

import getpass
import json
import time
from pathlib import Path

from ..project import Store
from . import auto, loop, policy, prefs


def _store(args) -> Store:
    from ..cli import _ws

    return Store(_ws(args).root)


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str, ensure_ascii=False))


def _person() -> str:
    return f"human:{getpass.getuser()}"


def cmd_run(args) -> int:
    store = _store(args)
    api = auto.api_for(store, args.project, [Path(m).expanduser() for m in args.media_root or []])
    limits = {k: v for k, v in (("max_repair_passes", args.max_repairs), ("max_elapsed_s", args.minutes * 60 if args.minutes else None)) if v is not None}
    if limits or args.new:                             # you, at this terminal: a fresh run and its limits are a person's to give
        from . import tools

        got = api.call("get_edit_run", {"project": args.project})
        fresh = args.new or not got["ok"]
        tools.start_run(api, {"egress": []}, args.project, limits=limits or None, new=fresh, person=True)
    out = auto.Auto(api, args.project, log=lambda s: print("  " + s)).run()
    words = {"question": "A person must answer first: `luigi editor questions` shows what is asked, `luigi editor answer` records the answer (or answer in `luigi review`).",
             "approval": "This needs a person's approval, which this command cannot give or open. Approve it in `luigi review` (Agents tab), then run this command again.",
             "review": "Open `luigi review` to compare, accept or reject the change.", "limit": "The run reached a limit.", None: ""}
    if args.json:
        _print(out)
    else:
        print(f"{out['project']}: {out.get('state')}. {out.get('message') or ''}".strip())
        for q in out.get("questions") or []:
            print(f"  question {q['id']} ({q['topic']}): {q['question']}\n    options: " + " | ".join(q["options"]))
        if out.get("request"):
            print(f"  approval request {out['request']}: {out.get('summary') or ''}")
        print(words.get(out.get("blocked_on"), out.get("fix") or ""))
    return 0 if out.get("blocked_on") in ("review", None) else 3


def cmd_status(args) -> int:
    store = _store(args)
    api = auto.api_for(store, args.project)
    _print(api.call("get_edit_run", {"project": args.project}))
    return 0


def cmd_questions(args) -> int:
    store = _store(args)
    p = store.project(args.project)
    for q in loop.questions(store, p["id"], None if args.all else "open"):
        print(f"{q['id']}  [{q['state']}] {q['topic']}: {q['question']}")
        for o in q["options"]:
            print(f"    - {o}")
        if q["state"] == "answered":
            print(f"    answered: {q['answer']} (by {q['answered_by']}, {q['via']})")
    return 0


def cmd_answer(args) -> int:
    store = _store(args)
    p = store.project(args.project)
    try:
        q = loop.answer(store, args.question, args.choice, _person(), "cli", p["id"])   # the project is checked before anything is written
    except KeyError:
        print(f"not recorded: {args.project} has no question {args.question}")
        return 2
    except ValueError as e:
        print(f"not recorded: {e}")
        return 2
    print(f"recorded: {q['topic']} = {q['answer']}")
    return 0


def cmd_prefs(args) -> int:
    store = _store(args)
    if args.action in ("confirm", "discard"):
        if not args.id:
            print("say which suggestion: --id")
            return 2
        try:
            r = prefs.decide(store, args.id, args.action == "confirm", _person())
        except ValueError as e:
            print(f"not done: {e}")
            return 2
        print(f"{r['key']}: {'in force' if r['state'] == 'active' else 'discarded'}")
        return 0
    if args.action == "reset":
        if args.id:
            n = prefs.reset(store, args.id, _person())
        elif args.project:
            n = prefs.reset(store, None, _person(), "project", store.project(args.project)["id"])
        elif args.brand:
            n = prefs.reset(store, None, _person(), "brand", args.brand)
        elif args.user:
            n = prefs.reset(store, None, _person(), "user", "")
        else:
            print("say what to reset: --id, --project, --brand or --user")
            return 2
        print(f"reset {n} preference(s); they stay on record")
        return 0
    proj = store.project(args.project) if args.project else None
    doc = store.revision(proj["id"])["doc"] if proj else None
    waiting = [prefs._row(x) for x in store.q("SELECT * FROM editor_preferences WHERE state='proposed' ORDER BY created")]
    for r in waiting:
        print(f"{r['id']}  [suggested by {r['recorded_by']}, not in force] {r['kind']}: {r['key']} = {json.dumps(r['value'])}  ({r['scope']} scope; from "
              f"{json.dumps(r['source'])}). Confirm: luigi editor prefs confirm --id {r['id']}")
    for r in prefs.listing(store, proj, doc, include_reset=args.all):
        if r["state"] == "proposed":
            continue
        where = {"project": f"project {r['scope_ref']}", "brand": f"brand {r['scope_ref']}", "user": "every project"}[r["scope"]]
        print(f"{r['id']}  [{r['state']}] {r['kind']}: {r['key']} = {json.dumps(r['value'])}  ({where}; from {json.dumps(r['source'])}; recorded by {r['recorded_by']})")
    return 0


def cmd_spend(args) -> int:
    from . import spend

    store = _store(args)
    p = store.project(args.project)
    try:
        if args.limit is not None:
            print(f"spend limit for {p['slug']}: USD {spend.set_limit(store, p['id'], args.limit, _person()):.2f}")
        if args.provider_on:
            from . import looks, watch

            known = sorted(set(watch.ADAPTERS) | set(looks.providers()) | set(looks.PROVIDERS))   # the picture check's, and the look work's (asset sheets, voice tests)
            if args.provider_on not in known:
                raise ValueError(f"no paid provider {args.provider_on!r} (known: {', '.join(known)})")
            spend.turn_on(store, p["id"], args.provider_on, _person())
            print(f"{args.provider_on} is on for {p['slug']}: its paid steps may now be asked for (each call still needs your approval and the spend limit)")
        if args.provider_off:
            spend.turn_off(store, p["id"], args.provider_off)
            print(f"{args.provider_off} is off for {p['slug']}")
        if args.grant or args.refuse:
            pending = {r["id"]: r for r in spend.requests(store, p["id"])}
            r = spend.decide(store, args.grant or args.refuse, bool(args.grant), _person(), (pending.get(args.grant) or {}).get("amount_usd") if args.grant else None)
            print(f"{r['id']}: {r['state']} (USD {r['amount_usd']:.2f})")
    except ValueError as e:
        print(f"not done: {e}")
        return 2
    v = spend.view(store, p["id"])
    print(f"{p['slug']}: USD {v['spent_usd']:.4f} used of USD {v['limit_usd']:.2f}; paid providers on: {', '.join(v['paid_providers_on']) or 'none'}")
    for e in spend.entries(store, p["id"]):
        print(f"  {e['provider']} {e['model'] or ''} {e['what']}: {e['state']}, estimate USD {e['estimate_usd']:.4f}" + (f", cost USD {e['usd']:.4f}" if e["state"] == "settled" else ""))
    for r in spend.requests(store, p["id"]):
        print(f"  request {r['id']} by {r['requested_by']}: USD {r['amount_usd']:.2f} more. {r['reason']}  (grant: luigi editor spend {p['slug']} --grant {r['id']})")
    return 0


def cmd_plan(args) -> int:
    """The plan step at the terminal: read the plan, say when it is shown first, approve it or turn it down (you, here)."""
    from ..project.service import Service
    from . import plan as plans
    from . import plantools

    store = _store(args)
    p = store.project(args.project)
    try:
        if args.mode or args.off is not None:
            st = plans.set_settings(store, p["id"], args.mode, None if args.off is None else [x for x in args.off.split(",") if x], _person())
            print(f"{p['slug']}: the plan is shown first: {st['mode']}" + (f" (not for: {', '.join(st['off'])})" if st["off"] else ""))
        if args.approve or args.reject:
            row = plantools.decide(store, Service(store), p["id"], args.approve or args.reject, bool(args.approve), {}, _person())
            print(f"{row['id']}: {row['state']}" + (". Build it with `luigi editor run`, or let the connected agent do it." if row["state"] == "approved" else ""))
    except (KeyError, ValueError) as e:
        print(f"not done: {e}")
        return 2
    st = plans.settings(store, p["id"])
    row = plans.latest(store, p["id"], states=("beside", "waiting", "approved", "rejected"))
    print(f"{p['slug']}: plan shown first: {st['mode']}; triggers off: {', '.join(st['off']) or 'none'}")
    if row is None:
        print("  no plan yet")
        return 0
    pl = row["plan"]
    print(f"  {row['id']} [{row['state']}] {len(pl['beats'])} beats, {pl['seconds']:.1f} s, sound: {pl['sound']['summary']}" + (f", estimated USD {pl['estimate_usd']:.2f}" if pl["estimate_usd"] else ""))
    for b in (row["signoff"] or {}).get("because", []):
        print(f"    waits because: {b['why']}")
    for b in pl["beats"]:
        print(f"    {b['role']:8} {b['seconds']:5.1f} s  {'written' if b['line']['written'] else 'source '}  \"{b['line']['text'][:70]}\"" + ("  + b-roll" if b["cutaway"] else ""))
    for w in plans.describe_changes(row.get("changes") or {}, pl):
        print(f"    you changed: {w}")
    if row["state"] == "waiting":
        print(f"  approve: luigi editor plan {p['slug']} --approve {row['id']}   (or change it first in `luigi review`, Plan view)")
    return 0


def cmd_techniques(args) -> int:
    """The brand's usage log: which look each accepted cut used. Kept in the background; read here."""
    from . import techniques

    store = _store(args)
    rows = techniques.history(store, args.brand)
    if not rows:
        print("no accepted cut is on record yet" + (f" for {args.brand}" if args.brand else ""))
    for r in rows:
        print(f"{time.strftime('%Y-%m-%d', time.localtime(r['t']))}  {r['brand']:14} {r['project'] or '-':22} " + ", ".join(techniques.name_of(t) for t in techniques.look(r["stack"])))
    return 0


def cmd_policies(args) -> int:
    store = _store(args)
    for pid in policy.available(store.root):
        pol = policy.load(pid, store.root)
        print(f"{pid}: {pol['name']} ({pol.get('file', 'built in')})")
    return 0


def add_parsers(sub) -> None:
    ed = sub.add_parser("editor", help="the bounded edit run: a first cut by fixed rules, its questions, preferences and brand policies")
    s = ed.add_subparsers(dest="editor_cmd", required=True)
    r = s.add_parser("run", help="run (or carry on) the built-in edit run for a project; stops whenever a person is needed")
    r.add_argument("project")
    r.add_argument("--media-root", action="append")
    r.add_argument("--max-repairs", type=int, help="automatic repair passes (default 2)")
    r.add_argument("--minutes", type=float, help="time limit for the run (default 20)")
    r.add_argument("--new", action="store_true", help="start a fresh run (after a rejected or accepted change)")
    r.add_argument("--json", action="store_true")
    r.set_defaults(fn=cmd_run)
    st = s.add_parser("status", help="the edit run's state, limits and open questions")
    st.add_argument("project")
    st.set_defaults(fn=cmd_status)
    q = s.add_parser("questions", help="the questions waiting for a person")
    q.add_argument("project")
    q.add_argument("--all", action="store_true")
    q.set_defaults(fn=cmd_questions)
    a = s.add_parser("answer", help="answer a question (you, at this terminal)")
    a.add_argument("project")
    a.add_argument("question")
    a.add_argument("choice")
    a.set_defaults(fn=cmd_answer)
    pf = s.add_parser("prefs", help="list or reset saved preferences; confirm or discard one an agent suggested")
    pf.add_argument("action", choices=["list", "reset", "confirm", "discard"])
    pf.add_argument("--project")
    pf.add_argument("--brand")
    pf.add_argument("--user", action="store_true")
    pf.add_argument("--id")
    pf.add_argument("--all", action="store_true")
    pf.set_defaults(fn=cmd_prefs)
    sp = s.add_parser("spend", help="this project's spend limit for paid steps: show it, set it, or answer an agent's request for more")
    sp.add_argument("project")
    sp.add_argument("--limit", type=float, help="set the limit in US dollars (0 turns paid steps off)")
    sp.add_argument("--grant", help="grant a pending request (erq_ id)")
    sp.add_argument("--refuse", help="refuse a pending request (erq_ id)")
    sp.add_argument("--provider-on", help="turn a paid provider on for this project (off by default; nothing paid can run until you do)")
    sp.add_argument("--provider-off", help="turn a paid provider off for this project")
    sp.set_defaults(fn=cmd_spend)
    pn = s.add_parser("plan", help="the plan for the cut: read it, say when it is shown first, approve it or turn it down")
    pn.add_argument("project")
    pn.add_argument("--mode", choices=["auto", "always", "never"], help="auto: the triggers decide (default); always; never (generated media and money still wait)")
    pn.add_argument("--off", help="triggers to switch off, comma separated (asked, ambiguous, written_copy, claims, low_confidence); empty to switch all on")
    pn.add_argument("--approve", help="approve a waiting plan as it stands (pln_ id)")
    pn.add_argument("--reject", help="turn a waiting plan down (pln_ id)")
    pn.set_defaults(fn=cmd_plan)
    tq = s.add_parser("techniques", help="the usage log: which caption style and effects each accepted cut used, per brand")
    tq.add_argument("--brand")
    tq.set_defaults(fn=cmd_techniques)
    po = s.add_parser("policies", help="the brand policies this workspace can use")
    po.set_defaults(fn=cmd_policies)
