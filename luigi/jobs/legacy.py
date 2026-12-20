"""The `legacy_film` job: a film project (imported from the old Workspace) rendered by the existing Builder as a durable
job. Its paid stills and clips still go through the Builder's own ledger reservations, now linked to the job's spend
rows; its outputs and checks are labelled with the older rules, never as covered by the current text rules."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .. import __version__, safety
from ..project.legacy import LEGACY_RULES
from .render import sha256
from .worker import Ctx, Engine, JobLedger

STAGES = ("stills", "clips", "sound", "sheet", "master")


class FilmEngine(Engine):
    kind = "legacy_film"

    def stages(self, options):
        return ["plan", "make", "publish"]

    def run_stage(self, name, ctx):
        return getattr(self, "_" + name)(ctx)

    def _builder(self, ctx: Ctx):
        from ..pipeline import Builder, Workspace
        from ..providers import Router

        rec = ctx.doc["recipe"]
        if rec.get("kind") != "film":
            raise ValueError("a legacy_film job needs a project imported from a film spec")
        ws = Workspace(ctx.store.root)
        p = ws.project(rec["workspace_project"])
        on_disk = p.film(rec["film"]).data
        if on_disk != rec.get("spec"):
            raise ValueError(f"the film spec on disk differs from revision {ctx.revision}; sync the project (a new revision) and render that")
        prov = ctx.options.get("provider")
        router = Router(only="mock") if prov == "mock" else ws.router(prov or None)
        b = Builder(p, rec["film"], router=router, log=lambda m: ctx.story(f"Builder: {safety.redact(m)[:200]}"))
        b.p.ledger = JobLedger(b.p.ledger, ctx.jobs, ctx.id, ctx.stage)
        return b

    def _plan(self, ctx: Ctx) -> dict:
        ctx.story("1 of 3: checking the film spec and estimating its cost")
        plan = self._builder(ctx).plan()
        hard = [x for x in plan["problems"] if "oner fallback" not in x]
        if hard:
            raise ValueError("; ".join(hard[:5]))
        est = float(plan["estimate_total"])
        ok = float(ctx.options.get("confirm_usd") or 0)
        if est > 0 and ok + 1e-9 < est:
            raise ValueError(f"this render would spend about USD {est:.2f}; submit it with confirm_usd >= {est:.2f}")
        return {"estimate_usd": est}

    def _make(self, ctx: Ctx) -> dict:
        stages = [s for s in ctx.options.get("stages", ["stills", "clips", "sound", "master"]) if s in STAGES]
        ctx.story(f"2 of 3: Builder {', '.join(stages)} ({LEGACY_RULES})")
        b = self._builder(ctx)
        out = b.make(stages, limit=ctx.options.get("limit"))
        master = out.get("master") or {}
        return {"stages": stages, "verify": master.get("verify"), "files": master.get("files", []), "spent": b.p.ledger.spent(),
                "exports": str(b.out_dir)}

    def _publish(self, ctx: Ctx) -> dict:
        ctx.story("3 of 3: copying the finals")
        mk = ctx.checkpoints["make"]
        dest = ctx.store.project_dir(ctx.project["slug"]) / "renders" / f"r{ctx.revision}-{ctx.id}"
        dest.mkdir(parents=True, exist_ok=True)
        for f in mk["files"]:
            p = Path(f)
            if p.is_file():
                shutil.copy2(p, dest / p.name)
                ctx.jobs.add_output(ctx.id, "master" if p.suffix in (".mp4", ".mov") else "file", str(dest / p.name), sha256(p), p.stat().st_size)
        ver = mk.get("verify") or {}
        policy = {"engine": __version__, "rules": LEGACY_RULES}
        checks = ver.get("checks") or {}
        for name, ok in checks.items():
            ctx.jobs.add_check(ctx.id, ctx.revision, f"legacy master: {name}", "deliverable", "pass" if ok else "fail", "required",
                               {"file": ver.get("file")}, policy)
        ctx.jobs.add_check(ctx.id, ctx.revision, "covered by the current text rules", "project", "skipped", "advisory", {"why": LEGACY_RULES}, policy)
        manifest = {"format": "luigi.handoff/1", "project": ctx.doc["id"], "slug": ctx.project["slug"], "revision": ctx.revision, "sha256": ctx.sha256,
                    "job": ctx.id, "engine": __version__, "rules": LEGACY_RULES, "renderer": "luigi.pipeline.Builder",
                    "film": ctx.doc["recipe"]["film"], "files": sorted(p.name for p in dest.iterdir() if p.is_file()),
                    "limitations": ["Made by the older Builder path: film styles, not the current text rules or the Premiere package."]}
        (dest / "handoff.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        failed = [k for k, ok in checks.items() if not ok]
        return {"dir": str(dest), "ready": bool(mk["files"]) and bool(checks) and not failed, "failed": failed, "spent": mk["spent"]}

    def finish(self, ctx: Ctx) -> dict:
        pub = ctx.checkpoints["publish"]
        return {"outputs": {"render_dir": pub["dir"], "revision": ctx.revision, "sha256": ctx.sha256, "rules": LEGACY_RULES,
                            "failed_checks": pub["failed"], "spent": pub["spent"],
                            "verify": ctx.checkpoints["make"].get("verify")}, "ready": pub["ready"]}
