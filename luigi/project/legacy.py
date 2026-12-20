"""Bring older Luigi work into the shared project (B1 design D10: wrap, do not rewrite).

- `import_edl`: a deliver EDL JSON and its clip files become a full project (assets, V1 events, V2 cutaways, captions
  from a timeline transcript, titles and SFX from deliver parameters). It then renders through the shared job path.
- `import_film`: a generative film spec from the old Workspace becomes a project that holds the spec verbatim
  (`recipe.kind = "film"`), with its shots as V1 items so the timeline is visible and diffable. It renders with the
  existing Builder as a durable job (`legacy_film`), and its outputs are labelled with the older rules.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .assets import describe_file
from .captions import pages_from_words
from .ids import new_id
from .schema import ASPECTS, new_document, rate_of
from .service import Service
from .timebase import Rate

LEGACY_RULES = "legacy rules: film styles from the older Builder path, not the current text rules"


def import_edl(svc: Service, slug: str, edl_path, clips: dict[str, str], transcript=None, params: dict | None = None,
               licence: str = "asset:client-footage", name: str | None = None, actor="cli") -> dict:
    """A deliver EDL (JSON) and its slot files as a new project. `params` are deliver parameters (aspects, type.titles,
    sound.sfx.events with times in seconds); `transcript` a words file in timeline time (deliver's transcript input)."""
    edl = json.loads(Path(edl_path).read_text(encoding="utf-8"))
    params = params or {}
    rate = Rate.parse(edl.get("fps", params.get("fps", 30)))
    aspects = tuple(a for a in params.get("aspects", ["9:16"]) if a in ASPECTS) or ("9:16",)
    doc = new_document(name or slug, rate=rate, aspects=aspects)
    doc["recipe"] = {"kind": "edl", "source": str(Path(edl_path).name)}
    notes = []
    o = svc.create(slug, doc=doc)
    ops: list[dict] = []
    aid_of: dict[str, str] = {}
    recs: dict[str, dict] = {}

    def asset_for(slot: str) -> str:
        if slot not in aid_of:
            if slot not in clips:
                raise ValueError(f"the EDL uses {slot}, but no file was given for it (--clip {slot}=path)")
            rec = describe_file(clips[slot], licence=licence)
            aid_of[slot] = new_id("ast")
            recs[aid_of[slot]] = rec
            ops.append({"op": "asset.add", "id": aid_of[slot], "asset": rec})
        return aid_of[slot]

    def clip_of(c, what):
        if isinstance(c, dict):
            notes.append(f"{what} names a clip per aspect; the project keeps the 9:16 one")
            return c.get("9:16") or next(iter(c.values()))
        return c

    at = 0
    for i, e in enumerate(edl.get("events") or []):
        aid = asset_for(clip_of(e["clip"], f"event {i + 1}"))
        ar = Rate.parse(recs[aid].get("rate") or rate)
        s_in, s_out = ar.frames(e["in"]), ar.frames(e["out"])
        n = ar.to(s_out - s_in, rate)
        au = e.get("audio", clip_of(e["clip"], f"event {i + 1}"))
        audio = {"from": "self" if au == clip_of(e["clip"], "") else "none" if not au else asset_for(au), "role": e.get("role", "auto")}
        ops.append({"op": "item.insert", "track": "V1", "asset": aid, "src": {"in": s_in, "out": s_out}, "tl": {"in": at, "out": at + n},
                    "label": e.get("label") or f"event {i + 1}", "hold": bool(e.get("hold")), "audio": audio})
        at += n
    for j, c in enumerate(edl.get("cutaways") or []):
        aid = asset_for(clip_of(c["clip"], f"cutaway {j + 1}"))
        ar = Rate.parse(recs[aid].get("rate") or rate)
        t_in, n = rate.frames(c["at"]), rate.frames(c["dur"])
        s_in = ar.frames(c["in"])
        ops.append({"op": "item.insert", "track": "V2", "asset": aid, "src": {"in": s_in, "out": s_in + rate.to(n, ar)},
                    "tl": {"in": t_in, "out": t_in + n}, "label": c.get("label") or f"cutaway {j + 1}", "hold": bool(c.get("hold")),
                    "audio": {"from": "none", "role": "auto"}})
    for t in (params.get("type") or {}).get("titles", []):
        ops.append({"op": "title.add", "tl": {"in": rate.frames(t["start"]), "out": rate.frames(t["end"])}, "text": t["text"], "role": "other",
                    "style": {k: v for k, v in t.items() if k in ("font", "style")}})
    for ev in ((params.get("sound") or {}).get("sfx") or {}).get("events", []):
        if isinstance(ev.get("at"), (int, float)):
            ops.append({"op": "sfx.add", "at_sample": round(float(ev["at"]) * doc["sequence"]["audio_rate"]), "kind": ev.get("kind", "hit")})
        else:
            notes.append(f"sfx at {ev.get('at')!r} (relative to a cut or beat) was not imported; add it on the timeline")
    r = svc.apply(o.id, o.revision, ops, actor, reason=f"import EDL {Path(edl_path).name}")
    if transcript:
        words = json.loads(Path(transcript).read_text(encoding="utf-8")).get("words", [])
        cur = svc.open(o.id)
        eid = new_id("evd")
        svc.store.add_evidence({"id": eid, "project": o.id, "capability": "transcript", "modality": "speech", "range_in": 0,
                                "range_out": cur.doc["sequence"]["duration"], "summary": {"words": len(words), "file": str(transcript),
                                                                                         "time": "timeline"}, "files": [str(transcript)]})
        caps = pages_from_words(cur.doc, words, evidence=eid)
        r = svc.apply(o.id, cur.revision, [{"op": "captions.replace", "captions": caps}], actor, reason="captions from the transcript")
    return {"project": o.id, "slug": slug, "revision": r["revision"], "sha256": r["sha256"], "notes": notes}


def _placeholder(ref: str) -> dict:
    return {"kind": "image", "name": ref, "sha256": hashlib.sha256(ref.encode()).hexdigest(), "bytes": 0, "original": f"legacy:{ref}",
            "stored": None, "placeholder": True, "rights": {"licence": "asset:client-footage", "note": "made by the Builder at render time"}}


def import_film(svc: Service, ws, project: str, film: str, slug: str | None = None, actor="cli") -> dict:
    """A generative film spec (old Workspace project/film) as a shared project rendered by the Builder."""
    from ..pipeline import Builder
    from ..providers.base import ProviderError

    p = ws.project(project)
    b = Builder(p, film, log=lambda m: None)
    f = b.film
    rate = Rate.parse(int(f.get("fps", 30)))
    slug = slug or f"{project}-{film}"
    doc = new_document(f.get("title") or film, rate=rate, brand=p.data.get("brand", ""))
    doc["recipe"] = {"kind": "film", "workspace_project": project, "film": film, "spec": f.data}
    doc["legacy"] = {"rules": LEGACY_RULES, "renderer": "luigi.pipeline.Builder"}
    o = svc.create(slug, doc=doc)
    ops: list[dict] = []
    seen: dict[str, str] = {}
    at = 0
    for s in f.timed_shots():
        ref = s["src"]
        if ref not in seen:
            try:  # where the Builder would have put it (depends on the provider; none configured means not generated here)
                path = b.ref_path(ref, must_exist=False) if ref.split(":", 1)[0] in ("clip", "still", "file", "product") else None
            except ProviderError:
                path = None
            rec = describe_file(path) if path is not None and Path(path).is_file() else _placeholder(ref)
            seen[ref] = new_id("ast")
            ops.append({"op": "asset.add", "id": seen[ref], "asset": rec})
        n = rate.frames(s["tl_out"]) - rate.frames(s["tl_in"])
        src_in = rate.frames(float(s.get("in", 0.0)))
        ops.append({"op": "item.insert", "track": "V1", "asset": seen[ref], "src": {"in": src_in, "out": src_in + n}, "tl": {"in": at, "out": at + n},
                    "label": s.get("label") or ref, "hold": True, "audio": {"from": "none", "role": "auto"}})
        at += n
    for item in f.get("type") or []:
        text = item.get("text") or item.get("claim") or item.get("kind")
        end = item.get("until", f.duration())
        ops.append({"op": "title.add", "tl": {"in": rate.frames(item.get("at", 0)), "out": max(rate.frames(end), rate.frames(item.get("at", 0)) + 1)},
                    "text": str(text), "role": "quote" if item.get("kind") == "quote" else "other", "style": {"legacy": item}})
    r = svc.apply(o.id, o.revision, ops, actor, reason=f"import film {project}/{film} ({LEGACY_RULES})")
    return {"project": o.id, "slug": slug, "revision": r["revision"], "sha256": r["sha256"], "rate": str(rate_of(svc.open(o.id).doc))}


def sync_film(svc: Service, ws, slug: str, actor="cli") -> dict:
    """Bring a film project's recipe up to date with its spec on disk (a new revision only when the spec changed)."""
    o = svc.open(slug)
    rec = o.doc["recipe"]
    spec = ws.project(rec["workspace_project"]).film(rec["film"]).data
    if spec == rec.get("spec"):
        return {"revision": o.revision, "sha256": o.sha256, "changed": False}
    r = svc.apply(slug, o.revision, [{"op": "recipe.set", "value": dict(rec, spec=spec)}], actor, reason="film spec changed on disk")
    return {"revision": r["revision"], "sha256": r["sha256"], "changed": True}
