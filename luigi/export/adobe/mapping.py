"""The mapping table (B7.3, `mapping.json`): every effect Luigi can make, with its mode and the table rows it relies on.

Data, not code: which effects are native, what each relies on, the XML forms whose encoding the probe checks, and
how closely baked keys must hold an ease. `load` checks the file's shape and that every row it names is an operation
of the capability table (`capability.OPERATIONS`), so a typo can never pass as "proven".
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from . import capability as CAP

PATH = Path(__file__).with_name("mapping.json")
SCHEMA = "luigi.adobe.mapping/1"
MODES = ("native", "template", "ae_comp", "rendered")
TOLERANCES = ("scale", "position_px", "rotation", "opacity")


def check(doc) -> list[str]:
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"not a {SCHEMA} file"]
    eff = doc.get("effects")
    if not isinstance(eff, dict) or not eff:
        return ["effects is missing"]
    for name, e in eff.items():
        if not isinstance(e, dict) or e.get("mode") not in MODES:
            out.append(f"{name}: mode must be one of {', '.join(MODES)}")
            continue
        rows = e.get("relies_on", [])
        if e["mode"] == "native":
            if e.get("route") != "xml":
                out.append(f"{name}: a native effect is written in the XML (route xml); the bridge route is not built")
            if not isinstance(rows, list) or not all(isinstance(r, str) for r in rows):
                out.append(f"{name}: relies_on is a list of capability rows")
            else:
                out += [f"{name}: {r} is not an operation of the capability table" for r in rows if r not in CAP.OPERATIONS]
        if not isinstance(e.get("what"), str) or not e["what"]:
            out.append(f"{name}: what is missing")
    tol = doc.get("bake_tolerance") or {}
    for k in TOLERANCES:
        v = tol.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            out.append(f"bake_tolerance.{k} must be a number above 0")
    x = doc.get("xml") or {}
    if (x.get("position") or {}).get("unit") not in ("half_frame", "frame"):
        out.append("xml.position.unit must be half_frame or frame")
    if not isinstance((x.get("position") or {}).get("y_down"), bool) or not isinstance((x.get("rotation") or {}).get("clockwise"), bool):
        out.append("xml.position.y_down and xml.rotation.clockwise are true or false")
    sp = (eff.get("speed.constant") or {}).get("speeds")
    if not isinstance(sp, dict) or not sp:
        out.append("speed.constant: speeds maps each proven speed to its capability row")
    else:
        for k, r in sp.items():
            try:
                ok = 0.1 <= float(k) <= 10 and f"{float(k):g}" == k
            except ValueError:
                ok = False
            if not ok:
                out.append(f"speed.constant: speed {k} is not a speed from 0.1 to 10 written as Python's :g writes it")
            if r not in CAP.OPERATIONS:
                out.append(f"speed.constant: {r} is not an operation of the capability table")
    pv = (eff.get("move.ease.bezier") or {}).get("proven")
    if not isinstance(pv, dict) or not isinstance(pv.get("properties"), list) or not isinstance(pv.get("eases"), list) \
            or not isinstance(pv.get("stretches"), int) or pv["stretches"] < 1 or not isinstance(pv.get("fit"), (int, float)):
        out.append("move.ease.bezier: proven needs properties, stretches (1 or more), eases and fit")
    else:
        out += [f"move.ease.bezier: proven property {p} is not one bezier keys can be written on" for p in pv["properties"] if p not in ("scale", "rotation", "opacity")]
    for t in ("transition.dissolve", "transition.dip_black", "transition.dip_white"):
        if not all(isinstance((eff.get(t) or {}).get("xml", {}).get(k), str) for k in ("name", "effectid", "effectcategory")):
            out.append(f"{t}: xml needs name, effectid and effectcategory")
        col = (eff.get(t) or {}).get("xml", {}).get("color")
        if col is not None and not (isinstance(col, list) and len(col) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in col)):
            out.append(f"{t}: xml color must be three whole numbers 0 to 255 (red, green, blue)")
    return out


@lru_cache(maxsize=4)
def _load(path: str, mtime: int) -> dict:
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"mapping: {p.name} cannot be read ({type(e).__name__})") from e
    bad = check(doc)
    if bad:
        raise ValueError(f"mapping: {p.name}: " + "; ".join(bad[:4]))
    return doc


def load(path: str | Path | None = None) -> dict:
    p = Path(path) if path else PATH
    return _load(str(p), p.stat().st_mtime_ns)


def effect(name: str, doc: dict | None = None) -> dict:
    d = doc or load()
    if name not in d["effects"]:
        raise KeyError(f"mapping: no effect {name}")
    return d["effects"][name]


def premiere_name(xml_name: str, color=None, doc: dict | None = None) -> str:
    """The name Premiere gives a transition written as `xml_name` (with its colour, for FCP7's Dip to Color Dissolve):
    the mapping's premiere_name for that form, else the XML name itself."""
    for k, e in (doc or load())["effects"].items():
        x = e.get("xml") or {}
        if k.startswith("transition.") and x.get("name") == xml_name and (x.get("color") or None) == (list(color) if color else None):
            return x.get("premiere_name") or xml_name
    return xml_name


def rows(names, doc: dict | None = None) -> list[str]:
    """The rows a set of native effects relies on, in a stable order, each once."""
    out: list[str] = []
    for n in names:
        for r in effect(n, doc).get("relies_on", []):
            if r not in out:
                out.append(r)
    return out


def speed_row(speed: float, doc: dict | None = None) -> str | None:
    """The capability row that proves this constant speed, or None when no probe row covers it."""
    return ((doc or load())["effects"]["speed.constant"]["speeds"]).get(f"{float(speed):g}")


def bezier_proven(doc: dict | None = None) -> dict:
    return (doc or load())["effects"]["move.ease.bezier"]["proven"]


def rendered_only(doc: dict | None = None) -> dict[str, str]:
    d = doc or load()
    return {k: e["what"] for k, e in d["effects"].items() if e["mode"] == "rendered"}
