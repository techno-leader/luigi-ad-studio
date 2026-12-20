"""Command line: `luigi <command>` (or `python -m luigi <command>`). Run `luigi --help` for the list."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from importlib import resources
from pathlib import Path

from . import __version__, keys, safety, spec, styles
from .ledger import BudgetExceeded
from .pipeline import Builder, Workspace, copy_tree_safe, in_cloud_folder, workspace_root
from .providers import Router
from .providers.base import ProviderError

STAGES = ["stills", "clips", "sound", "sheet", "master"]


def _ws(args) -> Workspace:
    return Workspace(workspace_root(args.workspace))


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


# ------------------------------------------------------------------ commands
def cmd_init(args) -> int:
    ws = _ws(args)
    ws.root.mkdir(parents=True, exist_ok=True)
    ws.init()
    print(f"workspace ready: {ws.root}")
    _setup_brand_packs(ws.root, args.brand_packs)
    print("next: luigi doctor, then luigi brand new <slug> --name 'Brand'")
    return 0


def _setup_brand_packs(root: Path, answer: str | None) -> None:
    """Setup's one question about brand data (Ravindra, 8 Dec 2026): include the brand packs that ship with Luigi or
    not. Either way `luigi brand fetch` brings them in later."""
    from . import brandpack

    have = brandpack.shipped()
    if not have:
        print("brand packs: none ship with this copy of Luigi; `luigi brand fetch --from <folder>` copies them in")
        return
    here = root / brandpack.WORKSPACE_DIR
    if answer is None and here.is_dir() and any(here.iterdir()):
        print(f"brand packs: already set up in {here}; `luigi brand fetch --update` refreshes them")
        return
    if answer is None:
        if not sys.stdin.isatty():                     # no one to ask: the safe answer is no, written down like a typed no
            brandpack.decline(root)
            print(f"brand packs: not included (no terminal to ask); `luigi brand fetch` copies {', '.join(have)} in")
            return
        answer = "yes" if input(f"include the brand packs that ship with Luigi ({', '.join(have)})? [y/N] ").strip().lower() in ("y", "yes") else "no"
    if answer == "yes":
        r = brandpack.fetch(root)
        print(f"brand packs copied to {r['dest']}: {', '.join(r['added'] + r['updated']) or 'none new'}")
    else:
        brandpack.decline(root)
        print("brand packs: not included; `luigi brand fetch` copies them in later")


def cmd_brand_fetch(args) -> int:
    from . import brandpack

    ws = _ws(args)
    try:
        r = brandpack.fetch(ws.root, args.source, [x.strip() for x in (args.only or "").split(",") if x.strip()] or None, args.update)
    except (FileNotFoundError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 2
    _print(r)
    for w in r.get("warnings") or []:
        print(f"warning: {w}", file=sys.stderr)
    for i, where in r["backups"].items():
        print(f"{i}: the copy that was in the workspace is kept at {where}", file=sys.stderr)
    if r["kept"] and not args.update:
        print(f"kept as they are: {', '.join(r['kept'])} (--update writes the newer copies over them)", file=sys.stderr)
    return 0


def cmd_doctor(args) -> int:
    ws = _ws(args)
    ok = True
    rows = []

    def row(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        rows.append(("ok " if good else "FIX", name, detail))
    row("python >= 3.11", sys.version_info >= (3, 11), platform.python_version())
    for mod in ("numpy", "PIL"):
        try:
            __import__(mod)
            row(mod, True)
        except ImportError:
            row(mod, False, "pip install -r requirements.txt")
    try:
        from .media import ffmpeg
        row("ffmpeg", True, ffmpeg.exe())
    except Exception as e:
        row("ffmpeg", False, str(e))
    fonts_dir = Path(str(resources.files("luigi").joinpath("assets", "fonts")))
    n_fonts = len(list(fonts_dir.glob("*.tt[fc]"))) + len(list(fonts_dir.glob("*.otf")))
    row("bundled fonts", n_fonts >= 4, f"{n_fonts} in {fonts_dir}")
    row("workspace", (ws.root / "luigi.json").is_file(), str(ws.root) + ("" if (ws.root / "luigi.json").is_file() else "  (run luigi init)"))
    row("cache outside cloud sync", not in_cloud_folder(ws.cache_root), str(ws.cache_root))
    if ws.env_file.is_file() and os.name == "posix":
        mode = ws.env_file.stat().st_mode & 0o077
        row(".env private (chmod 600)", mode == 0, oct(ws.env_file.stat().st_mode & 0o777))
    for name in ("FAL_KEY", "HF_KEY", "HF_API_KEY", "HF_API_SECRET"):
        try:
            v = keys.get(name, ws.env_file)
        except PermissionError as e:
            v = None
            rows.append(("FIX", name, str(e)))
        rows.append(("   ", name, safety.mask(v)))
    r = ws.router(args.provider)
    rows.append(("   ", "providers", ", ".join(f"{k}={v}" for k, v in r.table().items())))
    if not (r.can("image") and r.can("video")):
        rows.append(("!! ", "generation", "no image/video provider has a key: set FAL_KEY or HF_KEY (or use --provider mock to try the pipeline)"))
    if args.online:
        for name, p in r.instances.items():
            if name in ("fal", "higgsfield") and p.available():
                rows.append(("   ", f"{name} online", "key present (no paid call made)"))
    for st, name, detail in rows:
        print(f"[{st}] {name:28s} {detail}")
    return 0 if ok else 1


def cmd_providers(args) -> int:
    ws = _ws(args)
    r = ws.router(args.provider)
    _print({"order": r.order, "pins": r.pins, "capabilities": r.table(),
            "available": {n: p.available() for n, p in r.instances.items()}})
    return 0


def cmd_styles(args) -> int:
    for name, cls in sorted(styles.STYLES.items()):
        print(f"{name:10s} {cls.title}: {cls.description}")
        if getattr(args, "guidance", False):     # for the agent writing the prompts; Luigi never adds it to one
            for k, v in cls().guidance().items():
                if k in ("stills", "with_product", "moves") and v:
                    print(f"{'':10s}   {k}: {v}")
    return 0


def cmd_brand_new(args) -> int:
    ws = _ws(args)
    slug = safety.check_slug(args.slug, "brand")
    root = safety.safe_join(ws.brands_dir, slug)
    if (root / "brand.json").exists():
        print(f"brand {slug} already exists: {root}", file=sys.stderr)
        return 1
    (root / "assets").mkdir(parents=True, exist_ok=True)
    data = {
        "schema": "luigi.brand/1", "slug": slug, "name": args.name or slug.title(),
        "products": {"hero_product": {"name": "Product name", "short": "Product", "category": "body oil",
                                      "describe": "a 100 ml glass bottle with a pump and a printed label", "images": {"hero": "assets/hero.jpg"}}},
        "palette": dict(spec.DEFAULT_PALETTE),
        "fonts": {},
        "claims": {"allowed": ["Write the claims your brand may make"], "forbidden": ["clinically proven", "cures", "heals"]},
        "quotes": {"example": {"text": "Paste a real customer review here, word for word.", "who": "First name L., age", "source": "Verified review, country, date"}},
        "disclosure": "Contains AI-generated imagery.",
    }
    (root / "brand.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"brand pack created: {root / 'brand.json'}\nput the real product photo at {root / 'assets' / 'hero.jpg'} and edit the claims and quotes")
    return 0


def cmd_brand_check(args) -> int:
    ws = _ws(args)
    try:
        b = ws.brand(args.slug)
    except spec.SpecError as e:
        print("brand pack problems:\n- " + "\n- ".join(e.problems), file=sys.stderr)
        return 1
    missing = [f"{pid}:{k}" for pid in b.products() for k, rel in (b.products()[pid].get("images") or {}).items() if not b.asset(rel).is_file()]
    _print({"brand": b.slug, "products": list(b.products()), "quotes": len(b.quotes()), "fonts": b.fonts(), "missing_images": missing})
    return 1 if missing else 0


def cmd_project_new(args) -> int:
    ws = _ws(args)
    ws.brand(args.brand)
    p = ws.project(args.slug)
    if (p.root / "project.json").exists():
        print(f"project exists: {p.root}", file=sys.stderr)
        return 1
    p.create(args.brand, args.title or "", args.budget)
    print(f"project created: {p.root} (budget USD {p.ledger.budget:.2f})")
    return 0


def cmd_film_new(args) -> int:
    ws = _ws(args)
    p = ws.project(args.project)
    b = p.brand()
    st = styles.get(args.style)
    fid = safety.check_slug(args.film, "film")
    out = safety.safe_join(p.films_dir, fid + ".json")
    if out.exists():
        print(f"film exists: {out}", file=sys.stderr)
        return 1
    prod = args.product or next(iter(b.products()), None)
    if not prod:
        print("the brand pack has no products", file=sys.stderr)
        return 1
    d = st.starter(b, prod)
    d["id"] = fid
    p.films_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"film spec written: {out}\nwrite every still and clip prompt yourself (luigi styles --guidance), set written_by, edit the type and the sound, "
          f"then: luigi plan {args.project} {fid}")
    return 0


def _builder(args, ws: Workspace) -> Builder:
    p = ws.project(args.project)
    router = ws.router(args.provider)
    return Builder(p, args.film, router=router, concurrency=args.concurrency)


def cmd_plan(args) -> int:
    ws = _ws(args)
    try:
        b = _builder(args, ws)
        plan = b.plan()
    except (spec.SpecError, ProviderError, safety.UnsafeInput, KeyError) as e:
        print(f"cannot plan: {e}", file=sys.stderr)
        return 1
    _print(plan)
    return 1 if plan["problems"] else 0


def cmd_make(args) -> int:
    ws = _ws(args)
    stages = STAGES if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        print(f"unknown stage(s): {', '.join(bad)} (stages: {', '.join(STAGES)})", file=sys.stderr)
        return 2
    try:
        b = _builder(args, ws)
        plan = b.plan()
    except (spec.SpecError, ProviderError, safety.UnsafeInput, KeyError) as e:
        print(f"cannot start: {e}", file=sys.stderr)
        return 1
    hard = [p for p in plan["problems"] if "oner fallback" not in p]
    if hard:
        print("fix the film spec first:\n- " + "\n- ".join(hard), file=sys.stderr)
        return 1
    cost = plan["estimate_total"]
    print(f"{plan['film']} ({plan['style']}, {plan['duration']}s): estimate USD {cost:.2f}; spent so far USD {plan['spent_usd']:.2f} of {plan['budget_usd']:.2f}")
    print("providers: " + ", ".join(f"{k}={v}" for k, v in plan["providers"].items()))
    if cost > 0 and not args.yes:
        if not sys.stdin.isatty():
            print("this run spends money; re-run with --yes to confirm", file=sys.stderr)
            return 3
        if input(f"spend up to USD {cost:.2f}? [y/N] ").strip().lower() not in ("y", "yes"):
            print("stopped, nothing spent")
            return 3
    try:
        out = b.make(stages, limit=args.limit)
    except BudgetExceeded as e:
        print(f"stopped by the budget guard: {e}", file=sys.stderr)
        return 4
    except (ProviderError, spec.SpecError) as e:
        print(f"failed: {safety.redact(e)}", file=sys.stderr)
        return 1
    _print({k: v for k, v in out.items() if k != "master"} | ({"verify": out["master"]["verify"]} if "master" in out else {}))
    print(f"spent USD {b.p.ledger.spent():.2f} of {b.p.ledger.budget:.2f}")
    return 0


def cmd_report(args) -> int:
    from .report import build_report
    ws = _ws(args)
    p = ws.project(args.project)
    out = build_report(p)
    print(f"report: {out}")
    return 0


def cmd_serve(args) -> int:
    from .web.server import serve
    return serve(_ws(args), port=args.port, open_browser=not args.no_browser)


def _evals_dir(args) -> Path:
    return Path(args.evals) if args.evals else Path(__file__).resolve().parent.parent / "evals"


def cmd_eval(args) -> int:
    from .judge import market, report, taste
    ev = _evals_dir(args)
    if not (ev / "taste" / "cases.jsonl").is_file():
        print(f"no eval fixtures in {ev} (run evals/build/*.py first)", file=sys.stderr)
        return 1
    from .judge.vision import PROVIDERS
    env_file = _ws(args).env_file
    key_name = PROVIDERS[args.judge][1]
    if args.vision and key_name and not keys.has(key_name, env_file):
        print(f"--vision with --judge {args.judge} needs {key_name} (environment, keychain or workspace .env)", file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else ev / "results" / time.strftime("%Y-%m-%d")
    out.mkdir(parents=True, exist_ok=True)
    t = m = None
    if args.what in ("taste", "all"):
        judge = None
        if args.vision:
            from .judge.vision import VisionJudge
            from .pipeline import default_cache_root
            judge = VisionJudge(default_cache_root() / "judge", provider=args.judge, model=args.model, env_file=env_file,
                                think=args.think)
        workers = args.workers or (1 if args.judge == "local" else 6)
        t = taste.run(ev, vision=args.vision, judge=judge, only=args.only, workers=workers)
        (out / "taste.json").write_text(json.dumps(t, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.what in ("market", "all"):
        m = market.run(ev / "market")
        (out / "market.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"report: {report.write(out, taste=t, market=m)}")
    return 0


def cmd_lint(args) -> int:
    from .judge import frame_lint, spec_lint
    ws = _ws(args)
    p = ws.project(args.project)
    film = p.film(args.film)
    findings = spec_lint.lint_film(film, market=args.market)
    master = p.exports_dir / film.id / f"{film.id}_9x16.mp4"
    if (args.frames or args.vision) and not master.is_file():
        print(f"no master at {master}; spec checks only", file=sys.stderr)
    elif args.frames or args.vision:
        findings += frame_lint.lint_video(master)
    if args.vision and master.is_file():
        import tempfile

        from .judge.vision import PROVIDERS, VisionJudge
        from .media import ffmpeg
        from .pipeline import default_cache_root
        if PROVIDERS[args.judge][1] and not keys.has(PROVIDERS[args.judge][1], ws.env_file):
            print(f"--vision with --judge {args.judge} needs {PROVIDERS[args.judge][1]}", file=sys.stderr)
            return 1
        brand = p.brand()
        prod = brand.product(film.get("product")) if film.get("product") else {}
        imgs = prod.get("images") or {}
        refs = [brand.asset(imgs[k]) for k in ("hero", "bottle", "pump", "pack") if k in imgs][:2]
        judge = VisionJudge(default_cache_root() / "judge", provider=args.judge, model=args.model, env_file=ws.env_file)
        dur = ffmpeg.duration(master)
        with tempfile.TemporaryDirectory() as td:
            for i in range(args.samples):
                fr = Path(td) / f"{film.id}_{i}.jpg"
                ffmpeg.frame_at(master, round(dur * (i + 0.5) / args.samples, 2), fr)
                findings += judge.check(fr, refs=refs, product=prod.get("describe", ""))
        print(f"vision: {judge.calls} new calls, USD {judge.spent:.3f}", file=sys.stderr)
    _print([f.as_dict() for f in findings])
    return 1 if findings else 0


def cmd_demo(args) -> int:
    """Copy the example brand and films into a workspace and render one with the free mock provider."""
    ws = _ws(args)
    ws.root.mkdir(parents=True, exist_ok=True)
    ws.init()
    ex = Path(__file__).resolve().parent.parent / "examples"
    if not ex.is_dir():
        print("examples folder not found next to the package", file=sys.stderr)
        return 1
    copy_tree_safe(ex / "brands", ws.brands_dir)
    p = ws.project("demo")
    if not (p.root / "project.json").exists():
        p.create("northwind", "Demo films", 0.0)
    for f in (ex / "films").glob("*.json"):
        shutil.copy2(f, p.films_dir / f.name)
    films = [args.film] if args.film else p.films()[:1]
    for fid in films:
        b = Builder(p, fid, router=Router(only="mock"))
        print(f"demo: rendering {fid} with the mock provider (free, placeholder pictures)")
        out = b.make(STAGES)
        print(json.dumps(out["master"]["verify"], indent=1))
    print(f"files in {p.exports_dir}")
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="luigi", description="Luigi Video Studio 2: brief in, finished vertical ad films out.")
    ap.add_argument("--version", action="version", version=f"luigi {__version__}")
    ap.add_argument("--workspace", "-w", help="workspace folder (default: $LUIGI_WORKSPACE, ./workspace or .)")
    ap.add_argument("--provider", choices=["fal", "higgsfield", "local", "mock"], help="use only this provider for every capability")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ini = sub.add_parser("init", help="create a workspace")
    ini.add_argument("--brand-packs", choices=("yes", "no"), help="include the brand packs that ship with Luigi (asked when not given)")
    ini.set_defaults(fn=cmd_init)
    d = sub.add_parser("doctor", help="check the setup (keys shown as present or missing, never printed)")
    d.add_argument("--online", action="store_true")
    d.set_defaults(fn=cmd_doctor)
    sub.add_parser("providers", help="which provider serves each capability").set_defaults(fn=cmd_providers)
    sy = sub.add_parser("styles", help="list the film styles")
    sy.add_argument("--guidance", action="store_true", help="also print each style's prompt guidance (for the agent writing the prompts)")
    sy.set_defaults(fn=cmd_styles)
    b = sub.add_parser("brand", help="brand packs")
    bs = b.add_subparsers(dest="sub", required=True)
    bn = bs.add_parser("new")
    bn.add_argument("slug")
    bn.add_argument("--name")
    bn.set_defaults(fn=cmd_brand_new)
    bc = bs.add_parser("check")
    bc.add_argument("slug")
    bc.set_defaults(fn=cmd_brand_check)
    bf = bs.add_parser("fetch", help="copy brand packs into the workspace's brand_packs/ (the ones that ship with Luigi, or --from a folder)")
    bf.add_argument("--from", dest="source", help="a folder of brand packs (default: the ones that ship with Luigi)")
    bf.add_argument("--only", help="comma list of pack ids")
    bf.add_argument("--update", action="store_true", help="write the newer copies over packs already in the workspace")
    bf.set_defaults(fn=cmd_brand_fetch)
    pr = sub.add_parser("project", help="projects")
    ps = pr.add_subparsers(dest="sub", required=True)
    pn = ps.add_parser("new")
    pn.add_argument("slug")
    pn.add_argument("--brand", required=True)
    pn.add_argument("--title")
    pn.add_argument("--budget", type=float)
    pn.set_defaults(fn=cmd_project_new)
    from .project.cli import add_project_commands

    add_project_commands(ps)
    fi = sub.add_parser("film", help="film specs")
    fs = fi.add_subparsers(dest="sub", required=True)
    fn = fs.add_parser("new")
    fn.add_argument("project")
    fn.add_argument("film")
    fn.add_argument("--style", required=True, choices=sorted(styles.STYLES))
    fn.add_argument("--product")
    fn.set_defaults(fn=cmd_film_new)
    for name, func, hlp in (("plan", cmd_plan, "validate a film and estimate its cost (spends nothing)"), ("make", cmd_make, "generate and render a film")):
        c = sub.add_parser(name, help=hlp)
        c.add_argument("project")
        c.add_argument("film")
        c.add_argument("--concurrency", type=int)
        if name == "make":
            c.add_argument("--stages", default="all", help="comma list of " + ",".join(STAGES) + " or all")
            c.add_argument("--limit", type=int, help="generate at most N new stills and N new clips (test one before a batch)")
            c.add_argument("--yes", action="store_true", help="confirm spending without a prompt")
        c.set_defaults(fn=func)
    r = sub.add_parser("report", help="HTML review page for a project")
    r.add_argument("project")
    r.set_defaults(fn=cmd_report)
    s = sub.add_parser("serve", help="local web studio on 127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_serve)
    dm = sub.add_parser("demo", help="render an example film with the free mock provider")
    dm.add_argument("--film")
    dm.set_defaults(fn=cmd_demo)
    ev = sub.add_parser("eval", help="score the judge against past review notes and market outcomes")
    ev.add_argument("what", choices=["taste", "market", "all"])
    ev.add_argument("--vision", action="store_true", help="run the vision judge (paid calls, cached)")
    ev.add_argument("--judge", choices=["grok", "claude", "local"], default="grok",
                    help="vision model: grok (xAI), claude, or local (Ollama, free, on this machine)")
    ev.add_argument("--model", help="override the judge's model, e.g. qwen3-vl:4b for --judge local")
    ev.add_argument("--workers", type=int, help="parallel vision calls (default 6; 1 for local)")
    ev.add_argument("--think", action="store_true", help="let a local model reason before answering (much slower)")
    ev.add_argument("--only", nargs="+", help="case ids to run")
    ev.add_argument("--evals", help="evals folder (default: the one next to the package)")
    ev.add_argument("--out", help="results folder (default: evals/results/<date>)")
    ev.set_defaults(fn=cmd_eval)
    from .edit.cli import add_parser as add_edit_parser

    add_edit_parser(sub)
    from .jobs.cli import add_parsers as add_job_parsers

    add_job_parsers(sub)
    from .export.cli import add_parser as add_export_parser

    add_export_parser(sub)
    from .resources.cli import add_parsers as add_resource_parsers

    add_resource_parsers(sub)
    from .agent.cli import add_parsers as add_agent_parsers

    add_agent_parsers(sub)
    from .review.cli import add_parser as add_review_parser

    add_review_parser(sub)
    from .editor.cli import add_parsers as add_editor_parsers

    add_editor_parsers(sub)
    li = sub.add_parser("lint", help="taste checks on a film: spec always, master and frames on request")
    li.add_argument("project")
    li.add_argument("film")
    li.add_argument("--market", help="market code, e.g. IL (Hebrew on screen)")
    li.add_argument("--frames", action="store_true", help="also check the rendered master (freezes, dead air)")
    li.add_argument("--vision", action="store_true", help="also show sampled frames to the vision judge (paid, cached)")
    li.add_argument("--judge", choices=["grok", "claude", "local"], default="grok",
                    help="vision model: grok (xAI), claude, or local (Ollama, free, on this machine)")
    li.add_argument("--model", help="override the judge's model")
    li.add_argument("--samples", type=int, default=6)
    li.set_defaults(fn=cmd_lint)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except (spec.SpecError, safety.UnsafeInput, KeyError, PermissionError) as e:
        print(f"error: {safety.redact(e)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
