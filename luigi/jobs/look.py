"""The look test as a job (B6.5): one beat of the project's own footage, rendered in two or three treatments, in motion.

Earlier Luigi's first post-mortem lesson: four look rounds went on type and effects "that a look test would have
settled in one". This is that test for a footage-led cut. It uses the engine's own caption presets on a few seconds of
real footage through `deliver` (so what is shown is what the cut would get), runs on this machine and costs nothing.

Options: {"look": lok_ id, "source": {"asset", "in", "out"} in the asset's frames, "treatments": [{"id", "name", "preset"}]}.
Each treatment becomes look_<id>.mp4 in the job's folder; the record (`editor_looks`) is marked ready with the files.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ..edit.contract import run
from ..project.ops import asset_rate
from ..project.timebase import seconds_float
from .render import asset_path, deliver_name, sha256
from .worker import Ctx, Engine

MAX_SECONDS, HANDLE_S = 8.0, 0.5


class LookEngine(Engine):
    kind = "look"

    def stages(self, options):
        return ["materialise", "treatments", "publish"]

    def run_stage(self, name, ctx):
        return getattr(self, "_" + name)(ctx)

    def _materialise(self, ctx: Ctx) -> dict:
        o = ctx.options
        src = o["source"]
        doc = ctx.doc
        if src["asset"] not in doc["assets"]:
            raise ValueError("the look test's source is not an asset of this project")
        ar = asset_rate(doc, src["asset"])
        t0, t1 = seconds_float(int(src["in"]), ar), seconds_float(int(src["out"]), ar)
        t1 = min(t1, t0 + MAX_SECONDS)
        ctx.story(f"1 of 3: one beat of {doc['assets'][src['asset']].get('name')}, {t1 - t0:.1f} s, in {len(o['treatments'])} treatment(s)")
        from ..editor import material  # the words said in that stretch, from the project's own transcript evidence

        mat = material.load(ctx.store, ctx.project["id"], doc)
        words = [{"word": str(w["word"]).strip(), "start": round(max(0.0, float(w["start"]) - t0), 3), "end": round(min(t1, float(w["end"])) - t0, 3)}
                 for w in (mat["transcript"].get(src["asset"]) or {}).get("words", []) if float(w["end"]) > t0 and float(w["start"]) < t1 and float(w["end"]) - float(w["start"]) > 0]
        (ctx.dir / "words.json").write_text(json.dumps({"words": words, "source": "the project's transcript, moved to the beat's own time"}), encoding="utf-8")
        # the beat alone, with a short handle each side, as its own small file: deliver then conforms seconds, not the whole take
        from ..media import ffmpeg
        from ..safety import media_arg

        head = min(HANDLE_S, t0)
        beat = ctx.dir / "beat.mov"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t0 - head:.4f}", "-i", media_arg(asset_path(ctx, src["asset"])), "-t", f"{(t1 - t0) + head + HANDLE_S:.4f}",
                    "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "48000", media_arg(beat)])
        edl = {"fps": float(ar.fps), "events": [{"clip": "v1", "in": head, "out": head + (t1 - t0), "audio": "v1", "label": "look test", "hold": False, "role": "dialogue", "id": "look"}],
               "cutaways": []}
        (ctx.dir / "edl.json").write_text(json.dumps(edl, indent=1), encoding="utf-8")
        return {"path": str(beat), "seconds": round(t1 - t0, 3), "words": len(words), "fps": float(ar.fps)}

    def _treatments(self, ctx: Ctx) -> dict:
        from ..edit.text.captions import PRESETS

        m = ctx.checkpoints["materialise"]
        made = []
        todo = ctx.options["treatments"]
        for n, t in enumerate(todo, 1):
            ctx.check_cancel()
            ctx.story(f"2 of 3: treatment {t['id']} ({t.get('name') or t.get('preset') or 'Standard'}), {n} of {len(todo)}")
            ty: dict = {"case": "as_is", "punctuation": "keep", "titles": [], "max_words": 12}
            if t.get("preset") in PRESETS:
                ty["preset"] = t["preset"]
            if not m["words"]:
                ty["captions"] = "off"
            params = {"name": deliver_name(f"look_{t['id']}"), "aspects": ["9:16"], "fps": m["fps"], "type": ty, "prores": False,
                      "sound": {"bed": None, "sfx": {"cuts": ""}}, "upstream": []}
            res = run("deliver", {"v1": m["path"], "edl": str(ctx.dir / "edl.json"), "transcript": str(ctx.dir / "words.json")}, params, ledger=ctx.ledger())
            h264 = next((Path(v) for k, v in res.files.items() if "h264" in k and str(v).endswith(".mp4")), None)
            if h264 is None:
                raise ValueError("deliver returned no H.264 file for the look test")
            out = ctx.dir / f"look_{t['id']}.mp4"
            if h264.resolve() != out.resolve():
                shutil.copy2(h264, out)
            made.append({"id": t["id"], "name": t.get("name") or "Standard", "preset": t.get("preset") or "", "file": out.name, "seconds": m["seconds"]})
        return {"made": made}

    def _publish(self, ctx: Ctx) -> dict:
        made = ctx.checkpoints["treatments"]["made"]
        ctx.story("3 of 3: the treatments are ready to compare")
        for t in made:
            f = ctx.dir / t["file"]
            ctx.jobs.add_output(ctx.id, "file", str(f), sha256(f), f.stat().st_size)
        lid = ctx.options.get("look")
        if lid:
            with ctx.store.tx() as db:
                db.execute("UPDATE editor_looks SET state='ready', results=? WHERE id=? AND state IN ('requested','running')",
                           (json.dumps({"job": ctx.id, "items": made, "cost_usd": 0.0, "made": time.time()}), lid))
        if made:
            ctx.preview(ctx.dir / made[0]["file"], f"look test: {made[0]['name']}")
        return {"look": lid, "items": made}

    def finish(self, ctx: Ctx) -> dict:
        return {"outputs": {"look": ctx.checkpoints["publish"]["look"], "items": ctx.checkpoints["publish"]["items"], "revision": ctx.revision}, "ready": True}
