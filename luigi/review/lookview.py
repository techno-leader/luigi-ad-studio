"""The look work on the review page (B6.5): what the Plan view shows of look tests, asset sheets and voice tests, the
person starting a look test from the page, and their pick. A pick of a look test's caption style is applied the way the
page applies any caption-style change (a change the person made, with undo) when there is a cut, and is kept as this
project's preference for the next draft either way."""
from __future__ import annotations

import os
from pathlib import Path

from .. import safety
from ..editor import looks
from .backend import ReviewError

KIND_WORDS = {"look_test": "Look test", "asset_sheet": "Asset sheets", "voice_test": "Voice test"}
LOOK_EXT = {".mp4", ".m4a", ".jpg", ".png"}


def _who() -> str:
    return f"human:{os.environ.get('USER', 'person')}"


def listing(b) -> list[dict]:
    out = []
    for r in looks.listing(b.store, b.pid):
        res, spec = r.get("results") or {}, r.get("spec") or {}
        job = res.get("job")
        items = []
        for it in res.get("items", []):
            url = f"/media/{job}/{it['file']}" if job else f"/look/{r['id']}/{it['file']}"
            items.append({k: v for k, v in it.items() if k != "path"} | {"url": url})
        out.append({"id": r["id"], "kind": r["kind"], "words": KIND_WORDS.get(r["kind"], r["kind"]), "state": r["state"], "pick": r.get("pick"), "items": items,
                    "what": spec.get("what") or "", "cost_usd": res.get("cost_usd"), "estimate_usd": spec.get("estimate_usd"), "error": res.get("error"),
                    "sheet": f"/look/{r['id']}/{res['sheet']}" if res.get("sheet") else None, "lines": spec.get("lines"), "created": r["created"],
                    "by": ((r.get("actor") or {}).get("name") or "")})
    return out


def file(b, look_id: str, name: str) -> Path:
    """A generated sheet image or voice read, from the project's own looks folder."""
    r = looks.get(b.store, look_id)
    if r is None or r["project"] != b.pid or "/" in name or "\\" in name or Path(name).suffix.lower() not in LOOK_EXT:
        raise ReviewError("not_found", "No such file.", 404)
    p = safety.safe_join(b.store.project_dir(b.slug) / "looks" / look_id, name)
    if not p.is_file():
        raise ReviewError("not_found", "No such file.", 404)
    return p


def start(b, body: dict) -> dict:
    """The person asks for a look test from the page: the same local job an agent's make_look_test starts."""
    with b._lock:
        if b._live_job():
            raise ReviewError("busy", "A render is already running. Wait for it or stop it first.", 409)
        o = b._open()
        src = looks.hook_source(b.store, b.pid, o.doc)
        if src is None:
            raise ReviewError("bad_change", "There is no plan or cut yet to take a beat from.")
        try:
            ts = looks.clean_treatments((body or {}).get("treatments"), (o.doc.get("brief") or {}).get("caption_preset") or "")
        except ValueError as e:
            raise ReviewError("bad_change", safety.redact(e)[:200]) from e
        spec = {"source": {k: src[k] for k in ("asset", "in", "out")}, "what": src.get("what"), "treatments": ts, "estimate_usd": 0.0}
        row = looks.create(b.store, b.pid, None, "look_test", spec, {"kind": "ui", "name": "review app"})
        jid = b.jobs.submit(b.pid, "look", rev=o.revision, options={"look": row["id"], "source": spec["source"], "treatments": ts})
        looks.set_job(b.store, row["id"], jid)
        b._ensure_worker()
    b._said("make_look_test", f"asked for a look test: {spec['what']} in {len(ts)} caption treatments", job=jid)
    return {"look": row["id"], "job": jid}


def pick(b, body: dict) -> dict:
    body = body or {}
    lid, choice = str(body.get("id") or ""), str(body.get("pick") or "")
    row = looks.get(b.store, lid)
    if row is None or row["project"] != b.pid:
        raise ReviewError("not_found", "That look is not one of this project's.", 404)
    try:
        row = looks.pick(b.store, lid, choice, _who())
    except (KeyError, ValueError) as e:
        raise ReviewError("bad_answer", safety.redact(e)[:200]) from e
    item = next(i for i in row["results"]["items"] if str(i["id"]) == choice)
    applied = None
    if row["kind"] == "look_test":
        from ..editor import plan as plans
        from ..editor import prefs

        prefs.record(b.store, "project", b.pid, "caption_preset", item.get("preset") or "", "preference", {"look": lid, "project": b.pid}, _who())
        doc = b._open().doc
        waiting = plans.latest(b.store, b.pid, states=("waiting",)) is not None      # then the pick rides on the plan: approval adds it, and the panel shows it
        if not waiting and doc["items"] and ((doc.get("brief") or {}).get("caption_preset") or "") != (item.get("preset") or "") and not b._open_proposal():
            try:
                applied = b.fix({"kind": "style", "preset": item.get("preset") or ""})
            except ReviewError:
                applied = None                         # the pick is kept as the preference; the style can be set from the caption menu
    b._said("pick_look", f"picked {item.get('name')} in the {lookview_words(row['kind'])}")
    return {"look": lid, "pick": choice, "name": item.get("name"), "applied_to_cut": bool(applied), "preset": item.get("preset")}


def lookview_words(kind: str) -> str:
    return KIND_WORDS.get(kind, kind).lower()
