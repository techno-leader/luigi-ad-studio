"""The change list between two package revisions, by element id (B7.6).

A re-export adds the new revision's sequences beside the old ones in an editor's project; this says what differs
between the two packages, so the editor knows what to look at. It reads two handoff.json files and nothing else.

    changes(old_doc, new_doc) -> {"format": "luigi.changes/1", "from": {...}, "to": {...},
                                  "aspects": {aspect: {"added": [...], "removed": [...], "changed": [...], "unchanged": n}},
                                  "counts": {"added", "removed", "changed", "unchanged"}}

An element is the same element when its id is the same. What is compared on each: where it sits (track, timeline
in and out), what it plays (source file, source in and out, the file's content by sha256), its level and level keys,
on or off, its mode, its scale, a title's definition and a rendered layer's recipe.
"""
from __future__ import annotations

import json
from pathlib import Path

FORMAT = "luigi.changes/1"
FIELDS = ("kind", "track", "tl", "src_file", "src_in", "src_out", "content", "audio_level", "level_keys", "enabled", "mode", "scale", "definition", "recipe")


def _view(e: dict, shas: dict, recipes: dict) -> dict:
    src = e.get("src") or {}
    r = recipes.get(e.get("regen")) if isinstance(e.get("regen"), str) else None
    return {"kind": e.get("kind"), "track": e.get("track"), "tl": [(e.get("tl") or {}).get("in"), (e.get("tl") or {}).get("out")] if e.get("tl") else None,
            "src_file": src.get("file"), "src_in": src.get("in"), "src_out": src.get("out"), "content": shas.get(src.get("file")),
            "audio_level": e.get("audio_level"), "level_keys": e.get("level_keys"), "enabled": e.get("enabled", True), "mode": e.get("mode"),
            "scale": e.get("scale"), "definition": e.get("definition"), "recipe": (r or {}).get("sha256") if isinstance(r, dict) else None}


def _side(doc: dict) -> dict:
    return {"package_id": doc.get("package_id"), "name": doc.get("name"), "revision": doc.get("revision"), "format": doc.get("format")}


def changes(old: dict, new: dict) -> dict:
    """What differs, element by element, between two packages' manifests."""
    def index(doc):
        shas = {f.get("path"): f.get("sha256") for f in doc.get("files") or [] if isinstance(f, dict)}
        rec = doc.get("recipes") if isinstance(doc.get("recipes"), dict) else {}
        out: dict = {}
        for e in doc.get("elements") or []:
            if isinstance(e, dict) and isinstance(e.get("id"), str):
                out.setdefault(e.get("aspect"), {})[e["id"]] = _view(e, shas, rec)
        return out
    a, b = index(old), index(new)
    aspects = {}
    counts = {"added": 0, "removed": 0, "changed": 0, "unchanged": 0}
    for asp in sorted(set(a) | set(b), key=str):
        x, y = a.get(asp, {}), b.get(asp, {})
        added = sorted(set(y) - set(x))
        removed = sorted(set(x) - set(y))
        changed, same = [], 0
        for eid in sorted(set(x) & set(y)):
            diff = {f: [x[eid][f], y[eid][f]] for f in FIELDS if x[eid][f] != y[eid][f]}
            if diff:
                changed.append({"id": eid, "kind": y[eid]["kind"], "fields": diff})
            else:
                same += 1
        aspects[str(asp)] = {"added": [{"id": i, "kind": y[i]["kind"], "track": y[i]["track"], "tl": y[i]["tl"]} for i in added],
                             "removed": [{"id": i, "kind": x[i]["kind"], "track": x[i]["track"], "tl": x[i]["tl"]} for i in removed],
                             "changed": changed, "unchanged": same}
        counts["added"] += len(added)
        counts["removed"] += len(removed)
        counts["changed"] += len(changed)
        counts["unchanged"] += same
    return {"format": FORMAT, "from": _side(old), "to": _side(new), "aspects": aspects, "counts": counts}


def of_packages(old_pkg: str | Path, new_pkg: str | Path) -> dict:
    load = lambda p: json.loads((Path(p) / "handoff.json").read_text(encoding="utf-8"))  # noqa: E731
    return changes(load(old_pkg), load(new_pkg))


def text(rep: dict) -> str:
    """The change list as lines an editor reads."""
    f, t = rep["from"], rep["to"]
    lines = [f"Changes from {f.get('package_id') or f.get('name')} (r{f.get('revision')}) to {t.get('package_id') or t.get('name')} (r{t.get('revision')})",
             "{added} added, {removed} removed, {changed} changed, {unchanged} unchanged".format(**rep["counts"])]
    for asp, d in rep["aspects"].items():
        lines.append(f"\n{asp}")
        lines += [f"  + {e['id']} ({e['kind']}, {e['track']}, frames {e['tl']})" for e in d["added"]]
        lines += [f"  - {e['id']} ({e['kind']}, {e['track']}, frames {e['tl']})" for e in d["removed"]]
        for c in d["changed"]:
            what = "; ".join(f"{k} {v[0]} to {v[1]}" if k not in ("content", "recipe", "definition") else f"{k} changed" for k, v in c["fields"].items())
            lines.append(f"  ~ {c['id']} ({c['kind']}): {what}")
    return "\n".join(lines) + "\n"
