"""The canonical project document (schema luigi.project/2), its validation, hash and migrations.

The document is plain JSON. Timeline ranges are {"in": int, "out": int} in sequence frames with `out` exclusive; source
ranges are in the asset's own frames. Shape and field meanings: docs/B1_DESIGN.md section 3.3.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

from .ids import is_id, new_id
from .timebase import AUDIO_RATE, Rate

SCHEMA = "luigi.project/2"
ASPECTS = ("9:16", "4:5", "1:1", "16:9")
DEFAULT_PLACEMENT = {"9:16": "all_916", "4:5": "meta_feed_45"}
TRACK_KINDS = ("video", "graphics", "caption", "audio")
AUDIO_ROLES = ("auto", "dialogue", "product", "ambience", "none")
TITLE_ROLES = ("headline", "cta", "claim", "label", "offer", "quote", "other")
CONSTRAINT_PROPS = ("*", "source", "timing", "text", "effects", "audio")
MAX_SOURCES = 12  # deliver's v1..v12 input slots
MAX_MOTION = 4  # deliver's m1..m4
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COLLECTIONS = {"item": "items", "caption": "captions", "title": "titles", "motion": "motion", "constraint": "constraints"}


class ProjectInvalid(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(problems[:8]) + (f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""))


def default_tracks() -> list[dict]:
    return [{"id": "V1", "kind": "video", "role": "primary"}, {"id": "V2", "kind": "video", "role": "cutaway"},
            {"id": "G1", "kind": "graphics", "role": "motion"}, {"id": "T1", "kind": "caption", "role": "captions"},
            {"id": "A1", "kind": "audio", "role": "dialogue"}, {"id": "A2", "kind": "audio", "role": "music"},
            {"id": "A3", "kind": "audio", "role": "sfx"}]


def new_document(name: str, rate="30/1", brand: str = "", aspects=("9:16",), pid: str | None = None, policy: dict | None = None) -> dict:
    """An empty project. Aspect ratios default to 9:16 only (render only what was asked for)."""
    return {
        "schema": SCHEMA, "id": pid or new_id("prj"), "name": name, "brand": brand, "brief": {},
        "recipe": {"kind": "blank"}, "policy": dict(policy or {}),
        "sequence": {"rate": str(Rate.parse(rate)), "audio_rate": AUDIO_RATE, "duration": 0},
        "deliverables": [{"id": new_id("dlv"), "aspect": a, "placement": DEFAULT_PLACEMENT.get(a, ""), "masters": ["h264", "prores"]} for a in aspects],
        "assets": {}, "tracks": default_tracks(), "items": {}, "captions": {}, "titles": {}, "motion": {},
        "sound": {"music": None, "sfx": []}, "constraints": {}, "legacy": None,
    }


# ------------------------------------------------------------------ hashing
def canonical(doc: dict) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def doc_sha(doc: dict) -> str:
    return hashlib.sha256(canonical(doc)).hexdigest()


# ------------------------------------------------------------------ derived values
def rate_of(doc: dict) -> Rate:
    return Rate.parse(doc["sequence"]["rate"])


def recompute(doc: dict) -> dict:
    """Fill derived fields (the sequence duration) after a change."""
    doc["sequence"]["duration"] = max([0] + [int(x["tl"]["out"]) for x in doc.get("items", {}).values()])
    return doc


def timeline_order(doc: dict, track: str) -> list[tuple[str, dict]]:
    return sorted(((k, v) for k, v in doc["items"].items() if v["track"] == track), key=lambda kv: (kv[1]["tl"]["in"], kv[0]))


def track(doc: dict, tid: str) -> dict | None:
    return next((t for t in doc["tracks"] if t["id"] == tid), None)


def label_of(doc: dict, oid: str) -> str:
    for coll in COLLECTIONS.values():
        x = doc.get(coll, {}).get(oid)
        if x is not None:
            return str(x.get("label") or x.get("text") or x.get("instruction") or oid)[:40]
    a = doc.get("assets", {}).get(oid)
    if a:
        return a.get("name") or str(a.get("original", oid)).rsplit("/", 1)[-1]
    return oid


# ------------------------------------------------------------------ validation
def _range(v, what: str, problems: list[str]) -> bool:
    if not isinstance(v, dict) or set(v) != {"in", "out"} or not all(isinstance(v[k], int) and not isinstance(v[k], bool) for k in ("in", "out")):
        problems.append(f"{what} must be {{in, out}} in whole frames")
        return False
    if v["in"] < 0 or v["out"] <= v["in"]:
        problems.append(f"{what} must have 0 <= in < out (got {v['in']} to {v['out']})")
        return False
    return True


def validate(doc: dict) -> list[str]:
    """Every problem with a document, as plain sentences (empty when it is valid)."""
    p: list[str] = []
    if not isinstance(doc, dict):
        return ["the project is not a JSON object"]
    if doc.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA} (got {doc.get('schema')!r}); migrate it first"]
    if not is_id(doc.get("id"), "prj"):
        p.append("id must be a prj_ id")
    if not isinstance(doc.get("name"), str) or not doc["name"]:
        p.append("name is required")
    seq = doc.get("sequence") or {}
    try:
        rate = Rate.parse(seq.get("rate"))
    except ValueError as e:
        return p + [f"sequence.rate: {e}"]
    if seq.get("audio_rate") != AUDIO_RATE:
        p.append(f"sequence.audio_rate must be {AUDIO_RATE}")
    dels = doc.get("deliverables") or []
    if not dels:
        p.append("at least one deliverable (aspect ratio) is required")
    for d in dels:
        if d.get("aspect") not in ASPECTS:
            p.append(f"deliverable aspect must be one of {', '.join(ASPECTS)} (got {d.get('aspect')!r})")
    if len({d.get('aspect') for d in dels}) != len(dels):
        p.append("each aspect ratio may be listed once")
    tracks = {t.get("id"): t for t in doc.get("tracks", [])}
    if len(tracks) != len(doc.get("tracks", [])):
        p.append("track ids must be unique")
    for t in tracks.values():
        if t.get("kind") not in TRACK_KINDS:
            p.append(f"track {t.get('id')}: kind must be one of {', '.join(TRACK_KINDS)}")

    assets = doc.get("assets", {})
    for aid, a in assets.items():
        if not is_id(aid, "ast"):
            p.append(f"asset key {aid!r} is not an ast_ id")
        if not SHA_RE.match(str(a.get("sha256", ""))):
            p.append(f"asset {aid}: sha256 is required")
        if a.get("kind") not in ("video", "image", "audio"):
            p.append(f"asset {aid}: kind is video, image or audio")
        if a.get("kind") == "video":
            try:
                Rate.parse(a.get("rate"))
            except ValueError as e:
                p.append(f"asset {aid}: rate: {e}")
            if not isinstance(a.get("frames"), int) or a["frames"] <= 0:
                p.append(f"asset {aid}: frames must be a whole number above 0")
        if not (a.get("rights") or {}).get("licence"):
            p.append(f"asset {aid}: rights.licence is required (an id from the licence registry, such as asset:client-footage)")

    items = doc.get("items", {})
    sources = set()
    for iid, it in items.items():
        w = f"item {iid} ({it.get('label', '')})"
        if not is_id(iid, "itm"):
            p.append(f"item key {iid!r} is not an itm_ id")
        t = tracks.get(it.get("track"))
        if not t or t["kind"] not in ("video", "audio"):
            p.append(f"{w}: track must be a video or audio track")
        a = assets.get(it.get("asset"))
        if a is None:
            p.append(f"{w}: asset {it.get('asset')!r} is not in the project")
            continue
        ok = _range(it.get("src"), f"{w} src", p) & _range(it.get("tl"), f"{w} tl", p)
        if not ok:
            continue
        if a["kind"] == "video":
            ar = Rate.parse(a["rate"])
            if it["src"]["out"] > a["frames"]:
                p.append(f"{w}: source out {it['src']['out']} is past the end of the asset ({a['frames']} frames)")
            if not it.get("hold"):
                want = ar.to(it["src"]["out"] - it["src"]["in"], rate)
                got = it["tl"]["out"] - it["tl"]["in"]
                if abs(want - got) > 1:
                    p.append(f"{w}: timeline length {got} frames does not match the source length ({want} frames at the sequence rate)")
        au = it.get("audio") or {}
        if au.get("from", "self") not in ("self", "none") and au.get("from") not in assets:
            p.append(f"{w}: audio.from is self, none or an asset id")
        if au.get("role", "auto") not in AUDIO_ROLES:
            p.append(f"{w}: audio.role must be one of {', '.join(AUDIO_ROLES)}")
        for e in it.get("effects", []):
            if not is_id(e.get("id"), "eff") or not isinstance(e.get("cap"), str) or not isinstance(e.get("params", {}), dict):
                p.append(f"{w}: an effect is {{id: eff_..., cap, params, on}}")
        if t and t["kind"] == "video":
            sources.add((it["asset"], json.dumps([e for e in it.get("effects", []) if e.get("on", True)], sort_keys=True)))
    if len(sources) > MAX_SOURCES:
        p.append(f"a render takes at most {MAX_SOURCES} distinct sources (clip and effects); this project uses {len(sources)}")
    for tid, t in tracks.items():
        if t["kind"] != "video":
            continue
        prev = None
        for iid, it in timeline_order(doc, tid):
            if prev and it["tl"]["in"] < prev[1]["tl"]["out"]:
                p.append(f"track {tid}: {iid} overlaps {prev[0]} ({rate.timecode(it['tl']['in'])} < {rate.timecode(prev[1]['tl']['out'])})")
            prev = (iid, it)
    v1 = timeline_order(doc, "V1")
    if v1 and v1[0][1]["tl"]["in"] != 0:
        p.append("the first V1 item must start at frame 0")
    for a, b in zip(v1, v1[1:], strict=False):
        if b[1]["tl"]["in"] != a[1]["tl"]["out"]:
            p.append(f"V1 has a gap or overlap between {a[0]} and {b[0]} (the primary track plays shot after shot)")

    for cid, c in doc.get("captions", {}).items():
        w = f"caption {cid}"
        if not is_id(cid, "cap"):
            p.append(f"caption key {cid!r} is not a cap_ id")
        if not isinstance(c.get("text"), str) or not c["text"].strip():
            p.append(f"{w}: text is required")
        if _range(c.get("tl"), f"{w} tl", p):
            for wd in c.get("words", []):
                if not (c["tl"]["in"] <= wd.get("in", -1) < wd.get("out", -1) <= c["tl"]["out"]):
                    p.append(f"{w}: word {wd.get('w')!r} must sit inside the caption's range")
                    break
    for tid_, t in doc.get("titles", {}).items():
        if not is_id(tid_, "ttl") or not isinstance(t.get("text"), str) or not t["text"].strip():
            p.append(f"title {tid_}: a ttl_ id and text are required")
        _range(t.get("tl"), f"title {tid_} tl", p)
        if t.get("role", "other") not in TITLE_ROLES:
            p.append(f"title {tid_}: role must be one of {', '.join(TITLE_ROLES)}")
    if len(doc.get("motion", {})) > MAX_MOTION:
        p.append(f"a render takes at most {MAX_MOTION} motion layers")
    for mid, m in doc.get("motion", {}).items():
        if not is_id(mid, "mot") or not (m.get("asset") in assets or isinstance(m.get("cap"), str)):
            p.append(f"motion {mid}: a mot_ id and a rendered layer (asset) or a capability (cap) are required")
        _range(m.get("tl"), f"motion {mid} tl", p)
    snd = doc.get("sound") or {}
    mu = snd.get("music")
    if mu is not None and mu.get("asset") not in assets:
        p.append("sound.music.asset must be an asset in the project")
    des = snd.get("design")
    if des is not None:
        if not isinstance(des, dict) or des.get("version") != 1:
            p.append("sound.design is {version: 1, bed, room_tone, foley, type_accent, cut_whoosh, beats}")
        else:
            for k in ("bed", "room_tone", "foley", "type_accent"):
                if k in des and not isinstance(des[k], dict):
                    p.append(f"sound.design.{k} is an object")
            if not isinstance(des.get("beats", []), list):
                p.append("sound.design.beats is a list")
    for s in snd.get("sfx", []):
        if not is_id(s.get("id"), "sfx") or not isinstance(s.get("at_sample"), int) or s["at_sample"] < 0:
            p.append("an sfx is {id: sfx_..., at_sample: whole samples at 48 kHz, kind}")
    for kid, k in doc.get("constraints", {}).items():
        tg = k.get("target") or {}
        if not is_id(kid, "con") or len(tg) != 1 or next(iter(tg)) not in ("id", "track", "asset"):
            p.append(f"constraint {kid}: target is one of {{id}}, {{track}} or {{asset}}")
        if k.get("property", "*") not in CONSTRAINT_PROPS:
            p.append(f"constraint {kid}: property must be one of {', '.join(CONSTRAINT_PROPS)}")
        if not isinstance(k.get("allow", []), list):
            p.append(f"constraint {kid}: allow is a list of operation names")
    return p


def ensure(doc: dict) -> dict:
    problems = validate(doc)
    if problems:
        raise ProjectInvalid(problems)
    return doc


# ------------------------------------------------------------------ document migrations
def _from_v1(old: dict) -> dict:
    """luigi.project/1 is the old Workspace project.json: {schema, slug, brand, title, budget_usd, created}."""
    doc = new_document(old.get("title") or old.get("slug") or "project", brand=old.get("brand", ""))
    doc["recipe"] = {"kind": "workspace", "slug": old.get("slug"), "budget_usd": old.get("budget_usd"), "created": old.get("created")}
    return doc


DOC_MIGRATIONS = {"luigi.project/1": _from_v1}


def migrate(doc: dict) -> dict:
    """Bring a document to the current schema (each step a pure function; fixtures in tests/fixtures/project/)."""
    doc = copy.deepcopy(doc)
    seen = set()
    while doc.get("schema") != SCHEMA:
        s = doc.get("schema")
        if s in seen or s not in DOC_MIGRATIONS:
            raise ProjectInvalid([f"no migration from schema {s!r} to {SCHEMA}"])
        seen.add(s)
        doc = DOC_MIGRATIONS[s](doc)
    return doc
