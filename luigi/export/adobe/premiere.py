"""The edits an editor would make, done by Luigi in Premiere Pro through the bridge (B3 S4).

    from luigi.export.adobe import premiere as P
    s = P.open_package(pkg, project="~/Claude code/luigi_b3_run/edit.prproj")   # new project, XMLs, caption tracks, proxies
    P.ripple(s, "ad_9x16", "hook", +15, pkg)          # extend a shot into its handle, everything after moves (D5)
    P.replace(s, "ad_9x16", "bottle", new_take, pkg, work)   # relink with the audio-layout check first (no modal)
    P.set_level(s, "ad_9x16", "music (mixed, ducked)", -6.0)
    P.save(); P.reopen(project); P.export("ad_9x16", "out.mp4", preset)

Safety: Luigi never quits Premiere, never answers its dialogs, and never replaces an open project it did not make
(a project under a `luigi_*` folder in ~/Claude code, or a path given in LUIGI_PREMIERE_OWNED). A call that blocks on a
dialog times out with BridgeError and is reported.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .. import fcp7 as X
from .. import mediainfo as MI
from . import bridge as B
from . import edits as E
from . import jsx as J


class NotOurs(RuntimeError):
    """The open Premiere project was not made by Luigi: Luigi will not replace or close it."""


def ours(path: str | None) -> bool:
    if not path:
        return True
    p = Path(path).expanduser().resolve()
    owned = [Path(x).expanduser().resolve() for x in os.environ.get("LUIGI_PREMIERE_OWNED", "").split(os.pathsep) if x]
    if any(p == o or o in p.parents for o in owned):
        return True
    base = (Path.home() / "Claude code").resolve()
    return base in p.parents and any(part.startswith("luigi_") for part in p.relative_to(base).parts[:-1])


def state() -> dict:
    return B.jsx(J.VERSION)


def inspect() -> dict:
    return B.jsx(J.INSPECT)


def seq_of(name: str, ins: dict | None = None) -> dict:
    ins = ins or inspect()
    for s in ins["sequences"]:
        if s["name"] == name:
            return s
    raise E.EditRefused(f"no sequence named {name}")


def preflight(project: str | os.PathLike, new: bool = True) -> dict:
    """What Luigi checks before it creates or opens a project, so Premiere raises no modal:
    the active project is Luigi's own (else NotOurs); every open project of Luigi's is saved (no "save changes?");
    a new project goes to a path no file and no open project has (writing over a .prproj Premiere has open raises
    "Project Modified: the project file has been modified since last save"). Returns the open projects and what was saved."""
    st = B.jsx(J.PROJECTS)
    target = str(Path(project).expanduser().resolve()).replace("\\", "/")
    if not ours(st.get("active")):
        raise NotOurs(f"Premiere has {st.get('active')} open, which Luigi did not make: save and close it in Premiere first")
    if new and (Path(target).exists() or target in st.get("open", [])):
        raise E.EditRefused(f"{target} exists or is open in Premiere: a new project needs a fresh path (Luigi never writes over a .prproj)")
    mine = [p for p in st.get("open", []) if p and ours(p)]
    saved = B.jsx(J.save_projects(mine)) if mine else {"saved": []}
    return {"open": st.get("open", []), "active": st.get("active"), "saved": saved.get("saved", []), "error": saved.get("error")}


def fresh_project(folder: str | os.PathLike, stem: str) -> Path:
    """A timestamped .prproj path in `folder` that no file has yet, one per run."""
    import datetime as _dt
    t = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    p = Path(folder) / f"{stem}_{t}.prproj"
    n = 1
    while p.exists():
        n += 1
        p = Path(folder) / f"{stem}_{t}_{n}.prproj"
    return p


def new_project(project: str | os.PathLike) -> dict:
    pf = preflight(project, new=True)
    Path(project).parent.mkdir(parents=True, exist_ok=True)
    return {**B.jsx(J.new_project(str(Path(project)))), "preflight": pf}


def rebased_xml(pkg: Path, xml_rel: str, root_path: str, out: Path) -> Path:
    """The package XML with its media root swapped for where the package sits now (written next to the project,
    never into the package)."""
    text = (pkg / xml_rel).read_text(encoding="utf-8")
    old = X.fcp7_url(root_path.replace("\\", "/").rstrip("/") + "/")
    new = X.fcp7_url(str(pkg.resolve()).replace("\\", "/").rstrip("/") + "/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text.replace(old, new), encoding="utf-8")
    return out


def open_package(pkg: str | os.PathLike, project: str | os.PathLike, aspects: list[str] | None = None, root: str | None = None,
                 variant: str = "originals", captions: bool = True, proxies: bool = True) -> dict:
    """A new Premiere project with the package's sequences, their native caption tracks and the proxies attached.
    Returns {"sequences": [...], "steps": [...], "inspect": {...}}."""
    pkg = Path(pkg).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    project = Path(project).expanduser()
    steps = [{"step": "new project", **new_project(project)}]
    seqs = []
    for s in doc["sequences"]:
        if aspects and s["aspect"] not in aspects:
            continue
        rn = root or next((k for k, v in s["roots"].items() if Path(v).expanduser().resolve() == pkg), next(iter(s["roots"])))
        xml = rebased_xml(pkg, s["xml"][rn][variant], s["roots"][rn], project.parent / "xml" / Path(s["xml"][rn][variant]).name)
        r = B.jsx(J.import_files([str(xml)]))
        steps.append({"step": f"import {xml.name}", **r})
        name = s["name"] + ("" if variant == "originals" else "_conformed")
        seqs.append(name)
        if captions:
            steps.append({"step": f"caption track {name}", **B.jsx(J.caption_track(name, str(pkg / s["captions_srt"])))})
    for a in doc["assets"]:
        if a.get("hdr"):  # Luigi's master reads HDR originals as Rec. 709; so does the Premiere cut
            steps.append({"step": f"colour space {Path(a['file']).name}", **B.jsx(J.colour_space(Path(a["file"]).name, "Rec. 709"))})
    if proxies:
        for a in doc["assets"]:
            if a.get("proxy"):
                steps.append({"step": f"attach proxy {a['proxy']}", **B.jsx(J.attach_proxy(Path(a["file"]).name, str(pkg / a["proxy"])))})
    steps.append({"step": "save", **B.jsx(J.SAVE)})  # newProject already set the path: a plain save, never a save-as over a file
    return {"sequences": seqs, "steps": steps, "inspect": inspect()}


def place_titles(pkg: str | os.PathLike, seq_name: str, aspect: str, send=None, tables: str | os.PathLike | None = None,
                 font_search: list[Path] | None = None) -> dict:
    """B7.2: carry out the fill plan of every template title of one aspect in the named sequence of the active
    project (titles.place_jsx): place each title's template on the title templates track, set its length and its
    controls, read each back, and switch the rendered reference off only when every step read back.

    Refuses unless the active project is one Luigi made. Before anything is placed it runs the package's preflight
    for the Premiere that is running (its version and build, read from the app): a template element whose rows are
    not a recorded pass for that version and build and that template file, or whose font is not installed, is on
    preflight's fallback list and is not placed (its rendered title stays on). Each template file must be the one the
    package names (its sha256). Saves the project after. Returns {"titles": [per title], "saved", "app",
    "fallback"}."""
    from .. import handoff as HO
    from . import capability as C
    from . import probe as PR
    from . import titles as TT

    send = send or B.jsx
    pkg = Path(pkg).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    _open, active, why = PR.read_open(send(PR.OPEN))
    if why or not active:
        raise NotOurs(why or "no project is active in Premiere")
    if not ours(active):
        raise NotOurs(f"the active project {active} was not made by Luigi: Luigi places nothing in it")
    app = send(PR.APP) or {}
    if not app.get("version"):
        raise NotOurs("Premiere did not say its version: nothing is placed (the proven rows are per version and build)")
    pf = HO.preflight(pkg, app_version=str(app["version"]), build=None if app.get("build") in (None, "") else str(app["build"]), tables=tables,
                      font_search=font_search)
    blocking = [c for c in pf["checks"] if not c["ok"] and c["check"] in ("the manifest checks out (luigi package verify)", "no media missing or changed (sizes)",
                                                                            "Premiere Pro version known")]
    if blocking:
        raise NotOurs("preflight: " + "; ".join(f"{c['check']}: {c.get('detail')}" for c in blocking)[:400] + ". Nothing placed")
    fallback = set(pf["fallback"])
    out = []
    for e in doc["elements"]:
        if e.get("aspect") != aspect or e.get("mode") != "template":
            continue
        if e["id"] in fallback:
            why_e = [c.get("detail") for c in pf["checks"] if not c["ok"]]
            out.append({"id": e["id"], "placed": False, "skipped": True,
                        "error": f"not proven on Premiere {app['version']} build {app.get('build')} here, or its font is not installed: the rendered title stays on ("
                                 + "; ".join(str(x) for x in why_e)[:300] + ")"})
            continue
        f = pkg / e["template"]["mogrt"]
        if not f.is_file() or C.sha256_file(f) != e["template"]["sha256"]:
            out.append({"id": e["id"], "placed": False, "error": "the template file is missing or not the one the package names: nothing placed, the rendered title stays on"})
            continue
        out.append(send(TT.place_jsx(e["fill"], seq_name, str(f), doc["rate"])))
    saved = send(J.SAVE) if any(r.get("placed") for r in out) else None
    return {"titles": out, "saved": saved, "app": {"version": app["version"], "build": app.get("build")}, "fallback": sorted(fallback)}


def clips(seq: dict) -> list[dict]:
    return seq["video"] + seq["audio"]


def tick_of(seq: dict) -> int:
    return int(seq["timebase"])


def ripple(seq_name: str, shot: str, delta: int, pkg: str | os.PathLike | None = None) -> dict:
    """Extend (+) or trim (-) a shot at its tail by `delta` frames with its linked dialogue, moving everything after
    the edit point on every track (D5). Refuses an extend past the handle (from handoff.json). Returns the plan,
    Premiere's result and the check against the expected positions."""
    s = seq_of(seq_name)
    cl = clips(s)
    partners = [shot] + [c["name"] for c in cl if c["name"] == f"{shot} dialogue"]
    handles = {}
    if pkg is not None:
        doc = json.loads((Path(pkg) / "handoff.json").read_text(encoding="utf-8"))
        tick = tick_of(s)
        for e in doc["elements"]:
            if e.get("name") in partners and seq_name.endswith(e["aspect"].replace(":", "x")) and "handles" in e:
                # the handle left now: the file's frames after the clip's current out point
                cur = next(c for c in cl if c["name"] == e["name"])
                used = cur["outPoint"] // tick
                handles[e["name"]] = e["handles"]["tail"] + e["src"]["out"] - used
    plan = E.ripple_plan(cl, partners, int(delta), tick_of(s), handles)
    res = B.jsx(J.apply_ops(seq_name, plan["ops"]))
    exp = E.expected_after(cl, plan)
    got = clips(seq_of(seq_name))
    wrong = [g["name"] for x, g in zip(exp, got, strict=False) if (x["start"], x["end"], x["inPoint"], x["outPoint"]) != (g["start"], g["end"], g["inPoint"], g["outPoint"])]
    return {"plan": plan, "result": res, "ok": not res.get("error") and not wrong, "wrong": wrong}


def replace(seq_name: str, clip_name: str, new_file: str | os.PathLike, work: str | os.PathLike) -> dict:
    """Replace a clip's media with another file. A mismatched audio layout is rewrapped first; then, if the files
    still differ in anything Premiere checks on relink (frame rate, sample rate, channels), Luigi does not relink
    (that raises a modal) but swaps every use of the old file on the timeline for the new file over the same range.
    Otherwise it relinks the project item, as Premiere's Replace Footage does. Either way every use follows and the
    native Scale is set again so the new file covers the frame."""
    s = seq_of(seq_name)
    c = next((c for c in clips(s) if c["name"] == clip_name), None)
    if c is None:
        raise E.EditRefused(f"no clip named {clip_name} in {seq_name}")
    old = c["media"]
    need = c["outPoint"] / 254016000000
    ni = MI.info(new_file)
    if float(ni.get("duration") or 0) + 1e-3 < need:
        raise E.EditRefused(f"{Path(new_file).name} is {ni.get('duration', 0):.2f} s long; the clip needs {need:.2f} s")
    target, rewrapped = E.safe_relink_target(old, new_file, work)
    mism = E.relink_mismatches(old, target)
    tpath = str(target).replace("\\", "/")
    out = {"old": old, "new": str(new_file), "relinked_to": str(target), "rewrapped": rewrapped, "mismatches": mism,
           "mode": "swap" if mism else "relink"}
    if not mism:
        r = B.jsx(J.relink(Path(old).name, str(target)))
        out["relink"] = r
        ok = bool(r.get("ok")) and r.get("offline") is False
    else:
        B.jsx(J.import_files([str(target)]))
        swaps = []
        for sq in inspect()["sequences"]:
            for kind in ("video", "audio"):
                for k in [k for k in sq[kind] if k["media"] == old]:
                    rm = B.jsx(J.remove_clip(sq["name"], kind, k["track"], k["start"]))
                    pl = B.jsx(J.overwrite(sq["name"], kind, k["track"], Path(target).name, k["start"], k["inPoint"], k["inPoint"] + k["end"] - k["start"], k["name"]))
                    swaps.append({"sequence": sq["name"], "kind": kind, "track": k["track"], "name": k["name"], "removed": rm.get("removed"), "placed": pl.get("ok"),
                                  "error": rm.get("error") or pl.get("error")})
        out["swaps"] = swaps
        left = [k["name"] for sq in inspect()["sequences"] for kind in ("video", "audio") for k in sq[kind] if k["media"] == old]
        out["relink"] = {"offline": False, "skipped": "files differ: " + "; ".join(mism)}
        ok = bool(swaps) and all(w["removed"] == 1 and w["placed"] for w in swaps) and not left
    dw, dh = MI.info(target).get("display") or [s["w"], s["h"]]
    out["scale"] = round(max(s["w"] / dw, s["h"] / dh) * 100.0, 4)
    fixed = []
    for sq in inspect()["sequences"]:
        for k in sq["video"]:
            if k["media"] == tpath:
                sc = round(max(sq["w"] / dw, sq["h"] / dh) * 100.0, 4)
                idx = [x for x in sq["video"] if x["track"] == k["track"]].index(k)
                fixed.append(B.jsx(J.set_scale(sq["name"], k["track"], idx, sc)))
    out["scales_set"] = fixed
    out["ok"] = ok and bool(fixed)
    return out


def set_level(seq_name: str, clip_name: str, db: float) -> dict:
    s = seq_of(seq_name)
    au = [c for c in s["audio"]]
    c = next((c for c in au if c["name"] == clip_name), None)
    if c is None:
        raise E.EditRefused(f"no audio clip named {clip_name} in {seq_name}")
    idx = [x for x in au if x["track"] == c["track"]].index(c)
    return B.jsx(J.set_level(seq_name, c["track"], idx, J.gain_from_db(db)))


def replace_track(seq_name: str, kind: str, track: int, media: str | os.PathLike, ranges: list[tuple[int, int]]) -> dict:
    """Swap every clip on one track for clips of `media` at the given (in, out) frame ranges (source in = timeline
    in): how Luigi puts regenerated caption pages back."""
    s = seq_of(seq_name)
    tick = tick_of(s)
    out = {"removed": B.jsx(J.remove_track_clips(seq_name, kind, track))}
    B.jsx(J.import_files([str(media)]))
    placed = []
    for a, b in ranges:
        placed.append(B.jsx(J.overwrite(seq_name, kind, track, Path(media).name, a * tick, a * tick, b * tick)))
    out["placed"] = placed
    out["ok"] = all(p.get("ok") for p in placed)
    return out


def save() -> dict:
    return B.jsx(J.SAVE)


def reopen(project: str | os.PathLike) -> dict:
    """Save and close the project, then open it again from disk. Closing first means Premiere never opens a file it
    already has open (which raises "Project Modified")."""
    pf = preflight(project, new=False)
    target = str(Path(project).expanduser().resolve()).replace("\\", "/")
    closed = None
    if pf["active"] == target:
        closed = B.jsx(J.CLOSE)
    elif target in pf["open"]:
        raise E.EditRefused(f"{target} is open in Premiere but not the active project: switch to it or close it first")
    return {**B.jsx(J.open_project(str(project))), "closed": closed, "preflight": pf}


def export(seq_name: str, out: str | os.PathLike, preset: str | os.PathLike, timeout: float = 1800) -> dict:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    r = B.jsx(J.export(seq_name, str(out), str(preset)), timeout=timeout)
    return {**r, "exists": Path(out).is_file(), "info": MI.info(out) if Path(out).is_file() else None}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
