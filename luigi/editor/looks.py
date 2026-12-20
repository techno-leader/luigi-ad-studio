"""B6.5 The look work: a look test (free), asset sheets and voice tests (paid), and the person's pick of each.

Which one a film needs depends on what it is made of:

    footage-led cut (a creator's own footage)   a look test: one beat, two or three caption treatments, in motion. It
                                                uses the engine and the project's footage, so it costs nothing.
    generated or presenter film                 asset sheets before any video is generated (who and what is on screen),
                                                and voice tests before a narrator is chosen. Both call a paid provider.

The paid two never run without all of: a person having turned the provider on for the project, the person's approval
of that exact call (what is sent, how many results, the estimated cost), and room in the project's spend limit (USD 0
until a person raises it). The estimate is Luigi's, from the provider catalogue's prices, shown before any call.
A product is never generated: a sheet that shows one needs the real photo as its reference.

Every look is a row in `editor_looks`: requested, ready, picked or failed. Only a person picks.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .. import genprompt
from ..project.ids import new_id

KINDS = ("look_test", "asset_sheet", "voice_test")
SHEET_KINDS = ("character", "lineup", "asset")
MAX_ITEMS = 6
MAX_PROMPT = 1200
VOICE_MAX_CHARS = 400


def providers() -> dict:
    """Name -> a function that makes the provider. `fal` is the live one; `mock` makes labelled placeholders and costs
    nothing. Tests add their own."""
    from ..providers.base import load_catalog
    from ..providers.fal import FalProvider
    from ..providers.local import MockProvider

    return {"fal": lambda: FalProvider(load_catalog()), "mock": lambda: MockProvider(load_catalog())}


PROVIDERS: dict = {}


def provider(name: str):
    reg = {**providers(), **PROVIDERS}
    if name not in reg:
        raise ValueError(f"no provider {name!r} for looks (have {', '.join(sorted(reg))})")
    return reg[name]()


# ---------------------------------------------------------------- the record
def _row(r) -> dict:
    d = dict(r)
    for k in ("spec", "results", "actor"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def create(store, pid: str, run: str | None, kind: str, spec: dict, actor: dict, state: str = "requested") -> dict:
    lid = new_id("lok")
    with store.tx() as db:
        db.execute("INSERT INTO editor_looks (id, project, run, kind, state, spec, actor, created) VALUES (?,?,?,?,?,?,?,?)",
                   (lid, pid, run, kind, state, json.dumps(spec), json.dumps(actor), time.time()))
    return get(store, lid)


def get(store, lid: str) -> dict | None:
    r = store.q1("SELECT * FROM editor_looks WHERE id=?", (lid,))
    return _row(r) if r else None


def set_job(store, lid: str, jid: str) -> None:
    """Note which job renders a look, so a job that fails or is cancelled marks its look failed."""
    with store.tx() as db:
        db.execute("UPDATE editor_looks SET results=? WHERE id=? AND results IS NULL", (json.dumps({"job": jid}), lid))


def _reconcile(store, rows: list[dict]) -> list[dict]:
    """A look still `requested` whose job has ended without making it is failed, with the job's own reason."""
    out = []
    for r in rows:
        jid = (r.get("results") or {}).get("job")
        if r["state"] == "requested" and jid:
            j = store.q1("SELECT state, error FROM jobs WHERE id=?", (jid,))
            if j is not None and j["state"] in ("failed", "cancelled", "outcome_unknown"):
                from ..safety import redact

                r = finish(store, r["id"], {"job": jid, "items": [], "cost_usd": 0.0, "error": f"the job {j['state']}: " + redact(str(j["error"] or ""))[:240]}, "failed")
        out.append(r)
    return out


def listing(store, pid: str, limit: int = 12) -> list[dict]:
    return _reconcile(store, [_row(r) for r in store.q("SELECT * FROM editor_looks WHERE project=? ORDER BY created DESC, rowid DESC LIMIT ?", (pid, limit))])


def finish(store, lid: str, results: dict | None, state: str = "ready") -> dict:
    with store.tx() as db:
        db.execute("UPDATE editor_looks SET state=?, results=? WHERE id=?", (state, json.dumps(results) if results is not None else None, lid))
    return get(store, lid)


def pick(store, lid: str, choice: str, by: str) -> dict:
    """A person's pick of one result of a ready look."""
    row = get(store, lid)
    if row is None:
        raise KeyError(lid)
    if row["state"] not in ("ready", "picked"):
        raise ValueError(f"this look is {row['state']}: nothing to pick yet")
    ids = [str(x["id"]) for x in (row["results"] or {}).get("items", [])]
    if choice not in ids:
        raise ValueError(f"pick one of {', '.join(ids)}")
    with store.tx() as db:
        db.execute("UPDATE editor_looks SET state='picked', pick=?, decided=?, decided_by=? WHERE id=?", (choice, time.time(), by, lid))
    return get(store, lid)


# ---------------------------------------------------------------- the look test (free)
def default_treatments(current: str = "") -> list[dict]:
    """Three caption treatments that differ on purpose: the project's current style (or the standard one), a quiet one
    and a bold one."""
    from ..edit.text.captions import PRESETS

    def first(family, skip):
        return next((k for k, v in PRESETS.items() if v.get("family") == family and k not in skip), None)
    chosen = [current if current in PRESETS else ""]
    for fam in ("Quiet premium", "Bold creator", "Native"):
        k = first(fam, chosen)
        if k and len(chosen) < 3:
            chosen.append(k)
    return [{"id": "ABC"[i], "preset": k, "name": PRESETS[k]["name"] if k in PRESETS else "Standard"} for i, k in enumerate(chosen)]


def clean_treatments(ts: list | None, current: str = "") -> list[dict]:
    from ..edit.text.captions import PRESETS

    if not ts:
        return default_treatments(current)
    out = []
    for i, t in enumerate(ts[:3]):
        k = str((t or {}).get("preset") or "")
        if k and k not in PRESETS:
            raise ValueError(f"no caption style {k!r} (have {', '.join(sorted(PRESETS))})")
        out.append({"id": "ABC"[i], "preset": k, "name": PRESETS[k]["name"] if k else "Standard"})
    if len(out) < 2:
        raise ValueError("a look test compares two or three treatments")
    return out


def hook_source(store, pid: str, doc: dict) -> dict | None:
    """The beat a look test shows when none is named: the hook of the latest plan, else the first shot of the cut."""
    from ..project.schema import timeline_order
    from . import plan as plans

    row = plans.latest(store, pid, states=("beside", "waiting", "approved"))
    if row and (row.get("final") or row["blueprint"]).get("beats"):
        b = (row.get("final") or row["blueprint"])["beats"][0]
        return {"asset": b["asset"], "in": int(b["src"]["in"]), "out": int(b["src"]["out"]), "what": f"the {b.get('role', 'first')} beat of the plan"}
    v1 = timeline_order(doc, "V1")
    if v1:
        it = v1[0][1]
        return {"asset": it["asset"], "in": int(it["src"]["in"]), "out": int(it["src"]["out"]), "what": "the first shot of the cut"}
    return None


# ---------------------------------------------------------------- asset sheets (paid)
def ref_words(doc: dict, aid: str) -> str:
    """A reference photo in plain words, as a person knows it (its name in the project)."""
    a = doc["assets"].get(aid) or {}
    return str(a.get("name") or Path(str(a.get("path") or aid)).name or aid)


REF_ROLES = ("product", "cast", "look", "other")


def _photos_hint(doc: dict, role: str = "product", first: list[str] | None = None) -> str:
    """The project's photos to attach, by asset id, the likely ones first. Luigi names them; it never attaches one."""
    ids = [aid for aid, a in doc["assets"].items() if a.get("kind") == "image"]
    ids = [x for x in (first or []) if x in ids] + [x for x in ids if x not in (first or [])]
    if not ids:
        return f"This project has no photos yet: ingest the real {role} photo first (ingest_assets), then give its asset id in refs.{role}."
    if role == "product" and not first:
        return ("Luigi knows none of this project's photos as the product's: give the photo that shows it in refs.product (the person confirms it "
                "on the approval); this project's photos: " + ", ".join(f"{aid} ({ref_words(doc, aid)})" for aid in ids[:6]) + ".")
    return f"Attach it yourself in refs.{role}; this project's photos: " + ", ".join(f"{aid} ({ref_words(doc, aid)})" for aid in ids[:6]) + "."


def _roles(raw, doc: dict, product_ids: list[str]) -> dict[str, list[str]]:
    """refs by role. A plain list is read as product photos where Luigi knows the asset is one, other photos otherwise."""
    out: dict[str, list[str]] = {r: [] for r in REF_ROLES}
    if isinstance(raw, dict):
        for role, ids in raw.items():
            if role not in REF_ROLES:
                raise ValueError(f"refs are grouped by role: {', '.join(REF_ROLES)} (got {role!r})")
            out[role] += [str(x) for x in (ids if isinstance(ids, list) else [ids])]
    else:
        for x in raw or []:
            out["product" if str(x) in product_ids else "other"].append(str(x))
    n = sum(len(v) for v in out.values())
    if n > 4:
        raise ValueError("give at most 4 reference photos per sheet")
    for ids in out.values():
        for a in ids:
            if a not in doc["assets"] or doc["assets"][a].get("kind") != "image":
                raise ValueError(f"reference {a} is not an image asset of this project")
    return out


def _person(name: str) -> str:
    return name.split(",")[0].strip()


def sheet_plan(sheets: list, doc: dict, prov, written_by: str = "agent", products: list[str] | None = None, product_ids: list[str] | None = None,
               cast: list[str] | None = None) -> tuple[list[dict], float]:
    """What would be generated, checked, with Luigi's estimate. A sheet is {kind, name, prompt, refs, suggestion?}; refs
    are asset ids grouped by role ({product, cast, look, other}; a plain list is read by what Luigi knows of each photo).
    The prompt is the agent's own writing and goes to the model as written: Luigi checks it (the prompt rule, luigi.genprompt)
    and never shortens, adds to or rewrites it. A person's words ride along as `suggestion`, for the record only.
    The references are checked by role: a product in the picture needs a product photo (the brief's product names count,
    negated words do not), a known person (`cast`: earlier character sheets) needs a photo of them, and "the look" needs
    a look reference. Luigi names the photos to attach and never attaches one itself."""
    out, total = [], 0.0
    products, product_ids = list(products or []), list(product_ids or [])
    if not sheets or len(sheets) > MAX_ITEMS:
        raise ValueError(f"give 1 to {MAX_ITEMS} sheets")
    new_cast = [_person(str((s or {}).get("name") or "")) for s in sheets if isinstance(s, dict) and s.get("kind") == "character"]
    known = sorted({_person(c) for c in cast or []} - set(new_cast))      # made in this call: no photo of them can exist yet
    for i, s in enumerate(sheets, 1):
        s = s if isinstance(s, dict) else {}
        kind, name = str(s.get("kind") or ""), str(s.get("name") or "").strip()[:60]
        prompt, suggestion = str(s.get("prompt") or "").strip(), str(s.get("suggestion") or "").strip()
        if kind not in SHEET_KINDS or not name:
            raise ValueError(f"a sheet is {{kind: {' | '.join(SHEET_KINDS)}, name, prompt (written by you, in full), refs, suggestion?}}")
        tag = f"sheet {i} ({name})"
        bad = genprompt.problem(prompt, suggestion, f"{tag}: the prompt")
        if bad:
            raise ValueError(bad)
        if len(prompt) > MAX_PROMPT:
            raise ValueError(f"{tag}: the prompt is over {MAX_PROMPT} characters; write a shorter one (Luigi never cuts it)")
        roles = _roles(s.get("refs"), doc, product_ids)
        unknown = [a for a in roles["product"] if a not in product_ids]     # a photo Luigi does not know as the product: the person confirms it
        refs = [a for r in REF_ROLES for a in roles[r]]
        if kind == "asset" and not refs:
            raise ValueError("a product or object is never generated from words alone: give the real photo as its reference (refs). "
                             + _photos_hint(doc, "product", product_ids))
        if not roles["product"] and genprompt.names_product(prompt, products):
            raise ValueError(f"{tag}: the prompt puts a product in the picture but gives no product photo (refs.product); labels are never generated. "
                             + _photos_hint(doc, "product", product_ids))
        for who in genprompt.names_any(prompt, [c for c in known if c != _person(name) or kind != "character"]):
            if not roles["cast"]:
                likely = [aid for aid, a in doc["assets"].items() if genprompt.norm(who) in genprompt.norm(a.get("name") or "")]
                raise ValueError(f"{tag}: the prompt shows {who} but gives no photo of them (refs.cast). " + _photos_hint(doc, "cast", likely)
                                 + f" If there is none, ingest the picked character sheet of {who} first.")
        if genprompt.asks_look(prompt) and not roles["look"]:
            raise ValueError(f"{tag}: the prompt asks for the look but gives no look reference (refs.look). " + _photos_hint(doc, "look"))
        cap = "image_edit" if refs else "image"
        est = float(prov.estimate(cap))
        out.append({"kind": kind, "name": name, "prompt": prompt, "suggestion": suggestion[:2000], "written_by": written_by, "refs": refs,
                    "roles": {r: v for r, v in roles.items() if v}, "confirm_product": unknown, "aspect": "9:16", "model": prov.model_for(cap), "estimate_usd": round(est, 4)})
        total += est
    return out, round(total, 4)


def confirmed_products(store, pid: str) -> list[str]:
    """Photos a person confirmed as the product: given in refs.product of an asset sheet that ran on an approval a person
    confirmed. An answer logged as not confirmed by a person (a window opened without the one-time link, a press within 2 s)
    teaches Luigi nothing (4 Dec 2026)."""
    from ..agent.activity import answer_origin

    out = []
    for r in listing(store, pid, limit=50):
        if r["kind"] == "asset_sheet" and r["state"] in ("ready", "picked"):
            o = answer_origin(store, (r.get("results") or {}).get("approval") or "")
            if o is None or o["flags"]:
                continue
            out += [a for x in (r.get("spec") or {}).get("sheets", []) for a in (x.get("roles") or {}).get("product", [])]
    return sorted(set(out))


def cast_names(store, pid: str) -> list[str]:
    """People this project already has character sheets for: a later sheet that shows them needs their photo."""
    out = []
    for r in listing(store, pid, limit=50):
        if r["kind"] == "asset_sheet" and r["state"] in ("ready", "picked"):
            out += [_person(x["name"]) for x in (r.get("spec") or {}).get("sheets", []) if x.get("kind") == "character"]
    return sorted(set(out))


def compose_sheet(title: str, tiles: list[tuple[str, Path]], out: Path, note: str = "") -> Path:
    """One page that lays the generated images side by side with their names (the earlier studio's sheet, kept simple)."""
    from PIL import Image, ImageDraw, ImageFont

    cell, pad, head = 720, 36, 120
    ims = []
    for _, p in tiles:
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell, cell * 16 // 9))
        ims.append(im)
    w = pad + sum(im.width + pad for im in ims)
    h = head + max(im.height for im in ims) + 90 + pad
    page = Image.new("RGB", (max(w, 900), h), (250, 250, 250))
    d = ImageDraw.Draw(page)
    try:
        big, small = ImageFont.load_default(size=40), ImageFont.load_default(size=22)
    except TypeError:                                  # an older Pillow has one size only
        big = small = ImageFont.load_default()
    d.text((pad, 34), title, fill=(22, 22, 22), font=big)
    if note:
        d.text((pad, 84), note, fill=(107, 107, 107), font=small)
    x = pad
    for (label, _), im in zip(tiles, ims, strict=True):
        page.paste(im, (x, head))
        d.text((x, head + im.height + 14), label, fill=(22, 22, 22), font=small)
        x += im.width + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out, quality=92)
    return out


# ---------------------------------------------------------------- voice tests (paid)
def voice_plan(voices: list, lines: list, prov) -> tuple[dict, float]:
    vs = [str(v).strip()[:40] for v in (voices or []) if str(v).strip()][:MAX_ITEMS]
    ls = [str(x).strip() for x in (lines or []) if str(x).strip()][:2]
    if len(vs) < 2 or not ls:
        raise ValueError("a voice test compares 2 to 6 voices reading one or two lines (the hook and one more)")
    text = " ".join(ls)
    if len(text) > VOICE_MAX_CHARS:
        raise ValueError(f"the lines are {len(text)} characters; a voice test reads at most {VOICE_MAX_CHARS}")
    each = float(prov.estimate("tts", chars=len(text)))
    return {"voices": vs, "lines": ls, "chars": len(text), "model": prov.model_for("tts"), "each_usd": round(each, 4)}, round(each * len(vs), 4)


def voice_measure(wav: Path, words: int) -> dict:
    """Median pitch (autocorrelation on voiced 40 ms frames) and pace of a read: the numbers the earlier voice tests
    showed beside each player."""
    from ..edit import synth as S

    x = S.decode(wav).mean(axis=1)
    sr = S.SR
    secs = len(x) / sr if len(x) else 0.0
    n, hop, f0s = int(0.04 * sr), int(0.02 * sr), []
    for i in range(0, max(0, len(x) - n), hop):
        fr = x[i:i + n] - x[i:i + n].mean()
        if float(np.sqrt((fr ** 2).mean())) < 0.01:
            continue
        ac = np.correlate(fr, fr, "full")[n - 1:]
        lo, hi = sr // 400, sr // 70
        if hi >= len(ac) or ac[0] <= 0:
            continue
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] / ac[0] > 0.45:
            f0s.append(sr / k)
    active = float((np.abs(x) > 0.01).mean()) * secs if secs else 0.0
    return {"seconds": round(secs, 2), "median_pitch_hz": round(float(np.median(f0s)), 1) if f0s else None,
            "words_per_s": round(words / secs, 2) if secs > 0.2 else None, "voiced_s": round(active, 2), "db": round(20 * math.log10(float(np.sqrt((x ** 2).mean())) + 1e-9), 1) if len(x) else None}
