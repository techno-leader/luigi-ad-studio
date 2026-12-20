"""Ingest and preview jobs (B4): what an agent starts with `ingest_assets` and `preview`.

ingest   add   hash and describe each file, add it as an asset (one change batch; files already in the project are
               reused by checksum)
         analyse   transcript and shots per asset through the capabilities (content addressed, so a repeat is free);
               each result becomes an evidence row the agent can search and cite. A capability this machine cannot
               run is reported on the job, never silently skipped.

preview  the render engine with a preview profile: no ProRes, then a 540 px wide H.264 in the job folder. Not a
         deliverable; it never goes to renders/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..edit.contract import run
from ..project.assets import describe_file
from ..project.ids import new_id
from ..project.service import Conflict, Service
from .render import RenderEngine
from .worker import Ctx, Engine

ANALYSES = ("transcript", "shots", "observe")
MODALITY = {"transcript": "speech", "shots": "visual", "observe": "picture and sound"}
PREVIEW_WIDTH = 540


class IngestEngine(Engine):
    kind = "ingest"
    caps = {"transcript": "transcript", "shots": "shots"}  # tests swap in stand-ins

    def stages(self, options):
        return ["add", "analyse"]

    def run_stage(self, name, ctx):
        return getattr(self, "_" + name)(ctx)

    def _add(self, ctx: Ctx) -> dict:
        files = ctx.options.get("files") or []
        actor = ctx.options.get("actor") or {"kind": "agent", "name": ""}
        svc = Service(ctx.store)
        out, ops = [], []
        ctx.story(f"1 of 2: checking {len(files)} file(s)")
        for n, f in enumerate(files, 1):
            ctx.check_cancel()
            ctx.story(f"1 of 2: hashing file {n} of {len(files)} ({Path(f['path']).name})")
            rec = describe_file(f["path"], f.get("licence") or "asset:client-footage", f.get("owner", ""), actor.get("name", ""), f.get("note", ""))
            out.append({"path": f["path"], "sha256": rec["sha256"], "rec": rec})
        for _attempt in range(5):
            o = svc.open(ctx.project["id"])
            by_sha = {a["sha256"]: aid for aid, a in o.doc["assets"].items()}
            ops = []
            for x in out:
                if x["sha256"] in by_sha:
                    x["asset"], x["new"] = by_sha[x["sha256"]], False
                else:
                    x["asset"], x["new"] = new_id("ast"), True
                    by_sha[x["sha256"]] = x["asset"]
                    ops.append({"op": "asset.add", "id": x["asset"], "asset": x["rec"]})
            if not ops:
                rev = o.revision
                break
            try:
                r = svc.apply(o.id, o.revision, ops, actor, reason=f"ingest {len(ops)} file(s) (job {ctx.id})")
                rev = r["revision"]
                if ctx.options.get("approval"):
                    # the approval covers the revision this job made only when the job wrote on top of a revision the
                    # approval already covers; after anyone else's edit, the agent's next write asks again
                    from ..agent import approvals

                    ap = approvals.get(ctx.store, ctx.options["approval"])
                    if ap and o.revision in ap["revs"]:
                        approvals.extend(ctx.store, ap["id"], rev)
                break
            except Conflict:
                continue  # someone edited meanwhile: re-read and add again
        else:
            raise RuntimeError("the project kept changing while adding the files; run ingest again")
        return {"revision": rev, "assets": [{k: x[k] for k in ("path", "sha256", "asset", "new")} | {"kind": x["rec"]["kind"], "name": x["rec"]["name"],
                                             "rate": x["rec"].get("rate"), "frames": x["rec"].get("frames"), "audio": bool(x["rec"].get("audio"))}
                                            for x in out]}

    def _analyse(self, ctx: Ctx) -> dict:
        added = ctx.checkpoints["add"]["assets"]
        want = [a for a in (ctx.options.get("analyse") or list(ANALYSES)) if a in ANALYSES]
        evdir = ctx.store.project_dir(ctx.project["slug"]) / "derived" / "evidence"
        evdir.mkdir(parents=True, exist_ok=True)
        done, skipped = [], []
        todo = [(a, cap) for a in added for cap in want if a["kind"] == "video" or (a["kind"] == "audio" and cap in ("transcript", "observe"))]
        for n, (a, cap) in enumerate(todo, 1):
            ctx.check_cancel()
            if cap == "transcript" and not a["audio"]:
                skipped.append({"asset": a["asset"], "capability": cap, "why": "no audio track"})
                continue
            have = ctx.store.q1("SELECT id, summary FROM evidence WHERE project=? AND asset_sha=? AND capability=? ORDER BY created DESC", (ctx.project["id"], a["sha256"], cap))
            if have and cap == "observe":              # measures made by an older version of observe are taken again
                from ..editor import observe as _obs

                if (json.loads(have["summary"] or "{}")).get("v") != _obs.VERSION:
                    have = None
            if have:
                done.append({"asset": a["asset"], "capability": cap, "evidence": have["id"], "reused": True})
                continue
            ctx.story(f"2 of 2: {cap} for {a['name']} ({n} of {len(todo)})")
            if cap == "observe":  # B6.2: local picture and sound measures (ffmpeg and numpy; nothing leaves this Mac)
                from ..editor import observe

                try:
                    body = observe.measure(a["path"], has_video=a["kind"] == "video", has_audio=a["audio"])
                except Exception as e:  # noqa: BLE001
                    skipped.append({"asset": a["asset"], "capability": cap, "why": f"{type(e).__name__}: {str(e)[:200]}"})
                    continue
                eid = new_id("evd")
                keep = evdir / f"{eid}_{cap}.json"
                keep.write_text(json.dumps(body), encoding="utf-8")
                summary = {"v": body["v"], "samples": len(body["luma"]), "step_s": body["step_s"], "sound": body["audio"] is not None, "time": "source seconds"}
                ctx.store.add_evidence({"id": eid, "project": ctx.project["id"], "asset_id": a["asset"], "asset_sha": a["sha256"], "capability": cap,
                                        "cache_key": a["sha256"], "modality": MODALITY[cap], "range_in": 0, "range_out": a.get("frames") or 0,
                                        "models": {}, "summary": summary, "files": [str(keep)]})
                done.append({"asset": a["asset"], "capability": cap, "evidence": eid, "reused": False, **summary})
                continue
            try:
                res = run(self.caps[cap], {"src": a["path"]}, {}, ledger=ctx.ledger())
            except Exception as e:  # noqa: BLE001 (one analysis that cannot run here is reported, the rest go on)
                skipped.append({"asset": a["asset"], "capability": cap, "why": f"{type(e).__name__}: {str(e)[:200]}"})
                continue
            key = "transcript" if cap == "transcript" else "shots"
            src = Path(res.files[key])
            eid = new_id("evd")
            keep = evdir / f"{eid}_{cap}.json"
            shutil.copy2(src, keep)  # the edit cache is rebuildable; the evidence the project cites is kept with it
            body = json.loads(keep.read_text(encoding="utf-8"))
            summary = ({"words": len(body.get("words", [])), "language": body.get("language", ""), "time": "source seconds"} if cap == "transcript"
                       else {"shots": len(body.get("shots", [])), "time": "source seconds"})
            ctx.store.add_evidence({"id": eid, "project": ctx.project["id"], "asset_id": a["asset"], "asset_sha": a["sha256"], "capability": cap,
                                    "cache_key": res.key, "modality": MODALITY[cap], "range_in": 0, "range_out": a.get("frames") or 0,
                                    "models": res.models, "summary": summary, "files": [str(keep)]})
            done.append({"asset": a["asset"], "capability": cap, "evidence": eid, "reused": False, **summary})
        return {"evidence": done, "skipped": skipped}

    def finish(self, ctx: Ctx) -> dict:
        ad, an = ctx.checkpoints["add"], ctx.checkpoints["analyse"]
        return {"outputs": {"revision": ad["revision"], "assets": ad["assets"], "evidence": an["evidence"], "skipped": an["skipped"]},
                "ready": not an["skipped"]}


class PreviewEngine(RenderEngine):
    kind = "preview"

    def stages(self, options):
        return ["materialise", "effects", "deliver", "publish"]

    def _materialise(self, ctx: Ctx) -> dict:
        m = super()._materialise(ctx)
        m["params"]["prores"] = False
        return m

    def _publish(self, ctx: Ctx) -> dict:
        from ..media import ffmpeg
        from ..safety import media_arg
        from .render import sha256

        ctx.story(f"4 of 4: making the {PREVIEW_WIDTH} px preview")
        d = ctx.checkpoints["deliver"]
        h264 = next((Path(v) for k, v in d["files"].items() if k.startswith("master_") and k.endswith("_h264")), None)
        if h264 is None:
            raise ValueError("deliver returned no H.264 master to preview")
        out = ctx.dir / f"preview_r{ctx.revision}.mp4"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(h264), "-vf", f"scale={PREVIEW_WIDTH}:-2", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "26", "-c:a", "aac", "-b:a", "128k", media_arg(out)])
        ctx.jobs.add_output(ctx.id, "preview", str(out), sha256(out), out.stat().st_size)
        ctx.preview(out, f"preview of revision {ctx.revision} ({PREVIEW_WIDTH} px)")
        return {"preview": str(out)}

    def finish(self, ctx: Ctx) -> dict:
        return {"outputs": {"preview": ctx.checkpoints["publish"]["preview"], "revision": ctx.revision, "sha256": ctx.sha256}, "ready": True}
