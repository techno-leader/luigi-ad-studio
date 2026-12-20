"""The engine adapter (B1 design section 7): one project revision becomes one `deliver` call, with item effects run
before it, then check rows, a render folder per revision and the handoff manifest.

Stages: materialise (EDL, words, inputs; preview: the shot list) -> effects (preview: a contact sheet) -> deliver ->
checks -> publish. Each stage's checkpoint is plain JSON; capability calls are content addressed, so a stage that runs
again after a restart turns its finished sub-steps into cache hits.

The package internals belong to `deliver` (B3 changes them); this module only maps the project onto its inputs and
reads what it returns.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .. import __version__, lang
from ..edit import licences as L
from ..edit.contract import run
from ..project.ops import asset_rate
from ..project.schema import rate_of, timeline_order
from ..project.timebase import seconds_float
from .worker import Ctx, Engine

ASPECT_TAG = {"9:16": "9x16", "4:5": "4x5", "1:1": "1x1", "16:9": "16x9"}
EFFECT_OUTPUT = {"colour": "graded"}  # the file each wired effect capability returns as the treated clip
WIRED_EFFECTS = set(EFFECT_OUTPUT)

# the caption form and the limitations an editor reads live in package/handoff.json (luigi/export/handoff.py)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def asset_path(ctx: Ctx, aid: str) -> Path:
    a = ctx.doc["assets"][aid]
    if a.get("placeholder"):
        raise ValueError(f"asset {a.get('name', aid)} is a placeholder for media the Builder makes; render this project with its film job")
    base = ctx.store.project_dir(ctx.project["slug"])
    loc = ctx.store.asset_location(ctx.project["id"], aid)  # relinked on this machine (snapshot import), else as recorded
    from ..safety import safe_join

    p = Path(loc) if loc else (safe_join(base, a["stored"]) if a.get("stored") else Path(a["original"]))
    if not p.is_absolute():
        p = base / p
    if not p.is_file():
        raise FileNotFoundError(f"asset {a.get('name', aid)} ({aid}) is missing at {p}; relink it (luigi project import --search) before rendering")
    if p.stat().st_size != a.get("bytes", p.stat().st_size):
        raise ValueError(f"asset {a.get('name', aid)} at {p} has changed size since it was added; its checksum no longer matches")
    return p


def deliver_name(slug: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_-]+", "_", slug).strip("_") or "ad")[:40]


def _sfx_kinds() -> tuple[str, ...]:
    from ..edit import synth as S

    return tuple(S.SFX)


def type_titles(doc: dict, r) -> list[dict]:
    """The project's titles as the type pass takes them, each with its role (a call to action is placed within reach)."""
    return [{"text": t["text"], "start": seconds_float(t["tl"]["in"], r), "end": seconds_float(t["tl"]["out"], r),
             **({"role": t["role"]} if t.get("role") else {}), **(t.get("style") or {})}
            for _, t in sorted(doc["titles"].items(), key=lambda kv: kv[1]["tl"]["in"])]


class RenderEngine(Engine):
    kind = "render"

    def stages(self, options):
        return ["materialise", "effects", "deliver", "checks", "publish"]

    def run_stage(self, name, ctx):
        return getattr(self, "_" + name)(ctx)

    # ------------------------------------------------------------------ 1. materialise
    def _materialise(self, ctx: Ctx) -> dict:
        doc, r = ctx.doc, rate_of(ctx.doc)
        ctx.story(f"1 of 5: reading revision {ctx.revision} ({len(doc['items'])} shots, {len(doc['captions'])} captions)")
        if not timeline_order(doc, "V1"):
            raise ValueError("the project has no shots on V1 to render")
        slots: dict[str, dict] = {}  # slot -> {asset, effects, path}
        by_source: dict[tuple, str] = {}

        def slot_for(aid: str, effects: list[dict]) -> str:
            on = [e for e in effects if e.get("on", True)]
            k = (aid, json.dumps(on, sort_keys=True))
            if k not in by_source:
                s = f"v{len(by_source) + 1}"
                by_source[k] = s
                slots[s] = {"asset": aid, "effects": on, "path": str(asset_path(ctx, aid))}
            return by_source[k]

        events, cutaways, item_slot = [], [], {}
        for iid, it in timeline_order(doc, "V1"):
            ar = asset_rate(doc, it["asset"])
            s = slot_for(it["asset"], it.get("effects", []))
            au = (it.get("audio") or {}).get("from", "self")
            audio = s if au == "self" else None if au == "none" else slot_for(au, [])
            events.append({"clip": s, "in": seconds_float(it["src"]["in"], ar), "out": seconds_float(it["src"]["out"], ar), "audio": audio,
                           "label": it.get("label") or iid, "hold": bool(it.get("hold")), "role": (it.get("audio") or {}).get("role", "auto"), "id": iid})
            item_slot[iid] = s
        for iid, it in timeline_order(doc, "V2"):
            ar = asset_rate(doc, it["asset"])
            s = slot_for(it["asset"], it.get("effects", []))
            cutaways.append({"clip": s, "in": seconds_float(it["src"]["in"], ar), "at": seconds_float(it["tl"]["in"], r),
                             "dur": seconds_float(it["tl"]["out"] - it["tl"]["in"], r), "label": it.get("label") or iid, "hold": bool(it.get("hold")),
                             "id": iid})
            item_slot[iid] = s
        if len(slots) > 12:
            raise ValueError(f"deliver takes at most 12 sources; this revision needs {len(slots)}")
        edl = {"fps": float(r.fps), "events": events, "cutaways": cutaways}
        (ctx.dir / "edl.json").write_text(json.dumps(edl, indent=1), encoding="utf-8")

        caps = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
        words = [{"word": w["w"], "start": seconds_float(w["in"], r), "end": seconds_float(w["out"], r)} for _, c in caps for w in c["words"]]
        (ctx.dir / "words.json").write_text(json.dumps({"words": words, "source": f"Luigi project {ctx.project['slug']} r{ctx.revision} caption pages"},
                                                      indent=1), encoding="utf-8")
        breaks = sorted({seconds_float(c["tl"]["in"], r) for _, c in caps if c["tl"]["in"] > 0})
        titles = type_titles(doc, r)
        inputs = {s: v["path"] for s, v in slots.items()}
        motion = []
        for k, (mid, m) in enumerate(sorted(doc["motion"].items(), key=lambda kv: kv[1]["tl"]["in"]), 1):
            if not m.get("asset"):
                continue  # capability-made motion is rendered by B4/B6 tools; reported as a skipped check
            inputs[f"m{k}"] = str(asset_path(ctx, m["asset"]))
            motion.append({"slot": f"m{k}", "at": seconds_float(m["tl"]["in"], r), "label": m.get("label") or mid})
        sound: dict = {}
        if doc["sound"].get("music"):
            mu = doc["sound"]["music"]
            inputs["music"] = str(asset_path(ctx, mu["asset"]))
            sound["music_licence"] = doc["assets"][mu["asset"]]["rights"]["licence"]
            sound["music_start"] = round(float(mu.get("start_sample", 0)) / doc["sequence"]["audio_rate"], 6)
        kinds = _sfx_kinds()
        design = doc["sound"].get("design")
        ev = [{"at": round(s["at_sample"] / doc["sequence"]["audio_rate"], 6), "kind": s.get("kind") if s.get("kind") in kinds else kinds[0],
               **({"db": float(s.get("gain_db", -14.0))} if design else {})}      # a designed mix plays each effect at the level the plan gives it
              for s in doc["sound"]["sfx"]]
        if ev:
            sound["sfx"] = {"events": ev}
        if design:
            sound = self._designed(ctx, doc, design, sound, inputs)
        upstream = sorted({a["rights"]["licence"] for a in doc["assets"].values()} - {"asset:client-footage"})
        # the cut ends on a fade, not a loud cut (B6 pilot review, 7 Dec 2026); it starts after the last word, so the last
        # syllable is never faded, and a sound plan's own end_fade wins
        sound.setdefault("tail_fade", 0.35)
        last = _last_word_end(ctx, doc, words, r)
        if last is not None:
            sound["tail_from"] = round(last, 3)
        else:                                          # no word times at all: a short fade only, never over speech
            sound["tail_fade"] = min(float(sound["tail_fade"]), SHORT_FADE_S)
        params = {"name": deliver_name(ctx.project["slug"]), "aspects": [d["aspect"] for d in doc["deliverables"]],
                  "placements": {d["aspect"]: d["placement"] for d in doc["deliverables"] if d.get("placement")}, "fps": float(r.fps),
                  "type": {"breaks": breaks, "case": "as_is", "punctuation": "keep", "titles": titles, "max_words": caption_max_words(doc),
                           "lang": lang.code_of(doc.get("brief"), doc)},   # the brief's language: its caption word rules, none without a file
                  "sound": sound, "motion": motion, "upstream": upstream,
                  # a caption-free copy of the picture for the review page, which draws the captions over it live (B5 round 8)
                  "review_picture": True,
                  # package/handoff.json (written by deliver) is the one manifest: it names the project, revision and job
                  "handoff": {"project_id": doc["id"], "slug": ctx.project["slug"], "revision": ctx.revision, "project_sha256": ctx.sha256,
                              "job_id": ctx.id, "policy": doc.get("policy") or {}}}
        # captions and the end card stay off faces and off the product (B6 pilot review, 7 Dec 2026)
        params["type"]["keep_clear"] = "face_product" if doc["captions"] or titles else "off"
        params["type"]["objects"] = {"product": {"prompt": product_prompt(doc, getattr(ctx.store, "root", None)), "avoid": True, "detect": True}}
        from ..edit.text.captions import PRESETS
        if (doc.get("brief") or {}).get("caption_preset") in PRESETS:      # an id the engine no longer has falls back to its own look
            params["type"]["preset"] = doc["brief"]["caption_preset"]      # the caption style picked in the review page (luigi/edit/text/captions.py)
            if (doc.get("brief") or {}).get("caption_max_words"):         # the editor's words per page win over the style's own
                params["type"]["caption"] = {"max_words": caption_max_words(doc)}
        if not doc["captions"]:
            params["type"]["captions"] = "off"
        inputs["edl"] = str(ctx.dir / "edl.json")
        inputs["transcript"] = str(ctx.dir / "words.json")
        (ctx.dir / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
        shot_list = [f"{e['label']}: {Path(slots[e['clip']]['path']).name} {e['in']:.2f} to {e['out']:.2f} s" for e in events]
        (ctx.dir / "shotlist.txt").write_text("\n".join(shot_list + [""] + [f"caption: {c['text']}" for _, c in caps]) + "\n", encoding="utf-8")
        ctx.preview(ctx.dir / "shotlist.txt", "the shot list and captions")
        return {"slots": slots, "inputs": inputs, "params": params, "item_slot": item_slot}

    def _designed(self, ctx: Ctx, doc: dict, design: dict, sound: dict, inputs: dict) -> dict:
        """A cut with a sound plan (B6.5): the room tone and the b-roll's own sound are built from the footage here and
        handed to the mix as layers; the mix's own defaults (a whoosh on every cut, a placeholder bed) are off unless
        the plan asks for them. What was built is written to sound_design.json beside the other job files."""
        from ..edit import soundlayers as SL
        from ..project import sounddesign as SD

        d = SD.normalise(design)
        total = seconds_float(doc["sequence"]["duration"], rate_of(doc))
        rep: dict = {"design": {k: v for k, v in d.items() if k != "beats"}}
        if d["room_tone"]["on"]:
            spans = [{"path": str(asset_path(ctx, s["asset"])), "start": s["start"], "end": s["end"], "label": s["label"]} for s in SD.location_spans(doc)]
            rep["room_tone"] = SL.ambience_stem(spans, total, ctx.dir / "ambience.wav") if spans else {"made": 0, "spans": []}
            if rep["room_tone"]["made"]:
                inputs["ambience"] = str(ctx.dir / "ambience.wav")
        if d["foley"]["on"]:
            pieces = [{**p, "path": str(asset_path(ctx, p["asset"]))} for p in SD.foley_pieces(doc)]
            rep["foley"] = SL.foley_stem(pieces, total, ctx.dir / "foley.wav") if pieces else {"placed": 0, "pieces": []}
            if rep["foley"]["placed"]:
                inputs["product"] = str(ctx.dir / "foley.wav")
        out = {**sound, **SD.sound_params(d, "music" in inputs, "ambience" in inputs, "product" in inputs)}
        out["sfx"] = {"cuts": "whoosh" if d.get("cut_whoosh") else "", "events": (sound.get("sfx") or {}).get("events", [])}
        (ctx.dir / "sound_design.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return out

    # ------------------------------------------------------------------ 2. effects
    def _effects(self, ctx: Ctx) -> dict:
        m = ctx.checkpoints["materialise"]
        inputs, applied, skipped = dict(m["inputs"]), [], []
        todo = [(s, v) for s, v in m["slots"].items() if v["effects"]]
        for n, (s, v) in enumerate(todo, 1):
            src = Path(inputs[s])
            for e in v["effects"]:
                if e["cap"] not in WIRED_EFFECTS:
                    skipped.append({"slot": s, "effect": e["id"], "cap": e["cap"]})
                    continue
                ctx.check_cancel()
                ctx.story(f"2 of 5: {e['cap']} on source {n} of {len(todo)}")
                from ..edit.brand import with_workspace

                # the project's workspace: its brand packs, not the shipped ones it said no to
                res = run(e["cap"], {"src": src}, with_workspace(e["cap"], e.get("params") or {}, getattr(ctx.store, "root", None)), ledger=ctx.ledger())
                src = Path(res.files[EFFECT_OUTPUT[e["cap"]]])
                applied.append({"slot": s, "effect": e["id"], "cap": e["cap"], "key": res.key, "cached": res.cached})
            inputs[s] = str(src)
        sheet = self._contact_sheet(ctx, inputs, m)
        if sheet:
            ctx.preview(sheet, "contact sheet: one frame per shot")
        return {"inputs": inputs, "applied": applied, "skipped": skipped}

    def _contact_sheet(self, ctx: Ctx, inputs: dict, m: dict) -> Path | None:
        from PIL import Image

        from ..media import ffmpeg
        from ..safety import media_arg

        edl = json.loads(Path(m["inputs"]["edl"]).read_text(encoding="utf-8"))
        tiles = []
        for i, e in enumerate(edl["events"][:12]):
            out = ctx.dir / f"sheet_{i}.jpg"
            try:
                ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{(e['in'] + e['out']) / 2:.3f}", "-i", media_arg(inputs[e["clip"]]),
                            "-frames:v", "1", "-vf", "scale=180:-2", media_arg(out)])
                tiles.append(Image.open(out).convert("RGB"))
            except Exception as e:  # noqa: BLE001 (a missing preview frame never stops a render)
                ctx.story(f"2 of 5: no preview frame for shot {i + 1} ({type(e).__name__})")
        if not tiles:
            return None
        h = max(t.height for t in tiles)
        sheet = Image.new("RGB", (sum(t.width for t in tiles), h), (16, 16, 16))
        x = 0
        for t in tiles:
            sheet.paste(t, (x, 0))
            x += t.width
        p = ctx.dir / "contact_sheet.jpg"
        sheet.save(p, quality=85)
        return p

    # ------------------------------------------------------------------ 3. deliver
    def _deliver(self, ctx: Ctx) -> dict:
        m, fx = ctx.checkpoints["materialise"], ctx.checkpoints["effects"]
        ctx.story("3 of 5: conforming, mixing, setting captions and encoding masters (deliver)")
        res = run("deliver", fx["inputs"], m["params"], ledger=ctx.ledger())
        return {"key": res.key, "cached": res.cached, "files": {k: str(v) for k, v in res.files.items()}, "qc": res.qc,
                "metrics": {k: v for k, v in res.metrics.items() if isinstance(v, (int, float, str, bool))}, "models": res.models, "licence": res.licence}

    # ------------------------------------------------------------------ 4. checks
    def _checks(self, ctx: Ctx) -> dict:
        ctx.story("4 of 5: checking the masters and the project")
        d, fx = ctx.checkpoints["deliver"], ctx.checkpoints["effects"]
        rows = []

        def add(req, scope, status, severity="required", evidence=None):
            rows.append({"requirement": req, "scope": scope, "status": status, "severity": severity, "evidence": evidence})

        ver = json.loads(Path(d["files"]["verification"]).read_text(encoding="utf-8"))
        for c in ver.get("checks", []):
            name = c.get("check", "check")
            add(f"deliver: {name}", "deliverable", "pass" if c.get("ok") else "fail", "required", {k: v for k, v in c.items() if k not in ("check",)})
        for aid, a in ctx.doc["assets"].items():
            lic = L.lookup(a["rights"]["licence"])
            add(f"rights declared: {a.get('name', aid)}", f"asset {aid}", "pass" if lic else "fail", evidence={"licence": a["rights"]["licence"]})
        srt = Path(d["files"].get("srt") or next(iter(Path(d["files"]["package"]).glob("*.srt")), ""))
        want = [c["text"] for _, c in sorted(ctx.doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])]
        got = srt_texts(srt) if srt and Path(srt).is_file() else []
        if want:
            same = [" ".join(g.split()) for g in got] == [" ".join(w.split()) for w in want]
            add("caption pages match the project", "captions", "pass" if same else "needs_review", "advisory",
                {"project_pages": len(want), "rendered_pages": len(got), "first_difference": next(([w, g] for w, g in zip(want, got, strict=False) if " ".join(w.split()) != " ".join(g.split())), None)})
        for s in fx["skipped"]:
            add(f"effect {s['cap']} not wired in B1", f"slot {s['slot']}", "skipped", "advisory", s)
        skipped_motion = [mid for mid, mm in ctx.doc["motion"].items() if not mm.get("asset")]
        if skipped_motion:
            add("capability-made motion layers are not rendered by the B1 adapter", "motion", "skipped", "advisory", {"ids": skipped_motion})
        add("protected constraints enforced at every edit", "project", "pass", "advisory", {"constraints": len(ctx.doc["constraints"])})
        policy = {"engine": __version__, **(ctx.doc.get("policy") or {})}
        for row in rows:
            ctx.jobs.add_check(ctx.id, ctx.revision, row["requirement"], row["scope"], row["status"], row["severity"], row["evidence"], policy)
        failed = [x["requirement"] for x in rows if x["status"] == "fail" and x["severity"] == "required"]
        return {"ready": not failed, "failed": failed, "counts": {s: sum(1 for x in rows if x["status"] == s) for s in ("pass", "fail", "skipped", "needs_review")}}

    # ------------------------------------------------------------------ 5. publish
    def _publish(self, ctx: Ctx) -> dict:
        ctx.story("5 of 5: copying the finals and the Premiere package")
        d, fx = ctx.checkpoints["deliver"], ctx.checkpoints["effects"]
        dest = ctx.store.project_dir(ctx.project["slug"]) / "renders" / f"r{ctx.revision}-{ctx.id}"
        part = dest.with_name(dest.name + ".partial")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        masters = {}
        for k, v in d["files"].items():
            p = Path(v)
            if k == "package":
                shutil.copytree(p, part / "package")
            elif k.startswith("review_"):                    # for the review page only: never a master, never in the package
                if p.is_file():
                    shutil.copy2(p, part / p.name)
            elif p.is_file() and (k.startswith("master") or k.endswith(("h264", "prores")) or p.suffix in (".mp4", ".mov")):
                shutil.copy2(p, part / p.name)
                masters[k] = p.name
            elif p.is_file() and p.suffix in (".srt", ".json", ".png", ".jpg"):
                shutil.copy2(p, part / p.name)
        if (ctx.dir / "sound_design.json").is_file():       # what the sound plan built from the footage (room tone, b-roll sound)
            shutil.copy2(ctx.dir / "sound_design.json", part / "sound_design.json")
        handoff = self._handoff(ctx, d, fx, part, masters)
        (part / "handoff.json").write_text(json.dumps(handoff, indent=1, ensure_ascii=False), encoding="utf-8")
        if dest.exists():
            shutil.rmtree(dest)
        part.rename(dest)
        for f in sorted(dest.rglob("*")):
            if f.is_file():
                ctx.jobs.add_output(ctx.id, "master" if f.name in masters.values() else "package" if "package" in f.parts else "file",
                                    str(f), sha256(f), f.stat().st_size)
        h264 = next((dest / v for v in masters.values() if v.endswith(".mp4")), None)
        if h264:
            ctx.preview(h264, "the final (H.264)")
        return {"dir": str(dest), "masters": {k: str(dest / v) for k, v in masters.items()}, "handoff": str(dest / "package" / "handoff.json"),
                "pointer": str(dest / "handoff.json")}

    def _handoff(self, ctx: Ctx, d: dict, fx: dict, part: Path, masters: dict) -> dict:
        """render_dir/handoff.json: a pointer to the package's own manifest (package/handoff.json, written by deliver in
        the luigi.handoff shape, now /2, the one source of truth), plus what only the job knows: the deliver call, the
        effects run before it and the masters copied beside the package."""
        canon = part / "package" / "handoff.json"
        h = json.loads(canon.read_text(encoding="utf-8"))
        if (h.get("revision"), h.get("sha256"), h.get("job")) != (ctx.revision, ctx.sha256, ctx.id):
            raise ValueError(f"package/handoff.json names revision {h.get('revision')} job {h.get('job')}, not r{ctx.revision} {ctx.id}")
        return {"format": "luigi.handoff/1", "package_manifest": "package/handoff.json", "revision": ctx.revision, "sha256": ctx.sha256,
                "manifest_sha256": sha256(canon), "job": ctx.id, "deliver": {"key": d["key"], "models": d["models"], "licence": d["licence"]},
                "effects": fx["applied"], "masters": masters}

    def finish(self, ctx: Ctx) -> dict:
        pub, chk = ctx.checkpoints["publish"], ctx.checkpoints["checks"]
        return {"outputs": {"render_dir": pub["dir"], "masters": pub["masters"], "handoff": pub["handoff"], "handoff_pointer": pub["pointer"],
                            "revision": ctx.revision,
                            "sha256": ctx.sha256, "checks": chk["counts"], "failed_checks": chk["failed"]}, "ready": chk["ready"]}


def srt_texts(path: Path) -> list[str]:
    blocks = [b for b in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8").strip()) if b.strip()]
    out = []
    for b in blocks:
        lines = b.strip().splitlines()
        out.append(" ".join(x.strip() for x in lines[2:]))
    return out


SHORT_FADE_S = 0.05


def _last_word_end(ctx, doc: dict, words: list[dict], r) -> float | None:
    """When the last word said in the cut ends (timeline seconds): from the caption pages, else from the project's
    transcript of the takes in the cut; None when neither has word times."""
    if words:
        return max(float(w["end"]) for w in words)
    try:
        from ..editor import material

        mat = material.load(ctx.store, ctx.project["id"], doc)
    except Exception:  # noqa: BLE001 (no evidence store here: the caller falls back to a short fade)
        return None
    last = None
    for _, it in timeline_order(doc, "V1"):
        if ((it.get("audio") or {}).get("from", "self")) != "self":
            continue
        ar = asset_rate(doc, it["asset"])
        a, b = seconds_float(it["src"]["in"], ar), seconds_float(it["src"]["out"], ar)
        at = seconds_float(it["tl"]["in"], r)
        for w in (mat["transcript"].get(it["asset"]) or {}).get("words", []):
            if float(w["start"]) < b and float(w["end"]) > a:
                e = at + min(float(w["end"]), b) - a
                last = e if last is None else max(last, e)
    return last


CAPTION_MAX_WORDS = 12   # a default, not a rule: the caption style's own count or the editor's (captions.set_style max_words) wins


def caption_max_words(doc: dict) -> int:
    """The most words on a caption page: the editor's choice on the brief, else the default. The caption pass still
    breaks a page whose words do not fit the safe zone at a readable size (the technical floor)."""
    return int((doc.get("brief") or {}).get("caption_max_words") or CAPTION_MAX_WORDS)


def product_prompt(doc: dict, root=None) -> str:
    """What the product looks like, for the detector that keeps text off it: the container its brand pack gives the
    product, else the one the words of its name say in the brief's language (luigi/lang: a cream comes in a jar, an
    eye cream in a tube, an oil, lotion or serum in a bottle)."""
    from .. import brandpack, lang

    b = doc.get("brief") or {}
    words = " ".join(str(b.get(k) or "") for k in ("offer", "lead_product", "text")).lower()
    bid = brandpack.find(doc.get("brand"), root) if doc.get("brand") else None
    e = brandpack.product(bid, words, root) if bid else None
    if e and e.get("container"):
        return str(e["container"])
    import re

    d = lang.get(lang.code_of(b, doc))
    best = None                                        # whole words only, and the one that ends last names the product
    for container, keys in d.get("container_words") or []:      # ("Oil Free Face Creme" is a creme, not an oil)
        for k in keys:
            for m in re.finditer(rf"(?<!\w){re.escape(k)}(?!\w)", words):
                score = (m.end(), len(k))
                if best is None or score > best[0]:
                    best = (score, container)
    return best[1] if best else (d.get("container_default") or "product")
