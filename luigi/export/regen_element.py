"""Bounded regeneration (B7.7): one rendered element made again from its recipe in the package manifest.

    r = regenerate(pkg, "title-1")                          # the same recipe: the same bytes
    r = regenerate(pkg, "title-1", set_params={"titles.0.text": "Shop now"})   # a changed recipe: a new clip
    r = regenerate(pkg, "motion-badge", inputs={"m1": "badge_v2.mov"})       # a motion layer from a new motion file

The package is never changed. Each regeneration is a new revision beside it, `<package>.revisions/r<N>/`, holding the
new clip and `revision.json` (`luigi.handoff.revision/1`): the package it starts from, the revision before it, and per
change the element, the recipe as replayed (with its own sha256), the package file it replaces, the new file and its
sha256, and whether the bytes equal the package file's.

What can be replayed, by the recipe's capability and step (the recipe says `replay: "luigi package regen"`):
- `type`: a caption-page or title layer, drawn by the type capability from the recipe's parameters over the master
  the package carries beside it.
- `deliver` "motion layer conform": a motion layer conformed again from its motion file (not carried by the package:
  given with `inputs`, and checked against the recipe's sha256; another file is a changed recipe).
- `deliver` "move render": a PR 4 fallback clip (a move, speed change or transition no recorded Premiere proves),
  drawn again from the recipe's EDL over the conformed media the package carries.

Refused, with the reason: an element with no recipe (it says why), a native element, a template element, a recipe
whose own sha256 no longer matches (tampered), a recipe that says it cannot be replayed, and an input whose file
differs from the recipe when no change was asked.

`swap` puts one regenerated clip in place of the old in the open Premiere project (premiere side: see `swap_plan` and
`luigi/export/adobe/swap.py`).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import handoff as HO

SCHEMA = "luigi.handoff.revision/1"
REPLAY = HO.REGEN_REPLAY
RULES = Path(__file__).with_name("regen_rules.json")  # what --set may not change (bounded: same size, length, rate, place)
STEPS = {"type": None, "deliver": ("motion layer conform", "move render")}


class Refused(ValueError):
    """Nothing was made: the reason says why."""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- what to replay
def find(doc: dict, element: str, aspect: str | None = None) -> dict:
    els = [e for e in doc.get("elements") or [] if e.get("id") == element and (aspect is None or e.get("aspect") == aspect)]
    if not els:
        raise Refused(f"no element {element}" + (f" in {aspect}" if aspect else "") + " in the package")
    if len({e.get("aspect") for e in els}) > 1:
        raise Refused(f"{element} is in {', '.join(sorted(str(e.get('aspect')) for e in els))}: say which with the aspect")
    return els[0]


def recipe_for(doc: dict, el: dict) -> tuple[str, dict]:
    """The element's recipe key and recipe, or Refused with the reason it cannot be replayed."""
    if doc.get("format") != HO.SCHEMA2:
        raise Refused("the package is not luigi.handoff/2: it records no recipes (deliver it again)")
    mode = el.get("mode")
    if mode == "native":
        raise Refused(f"{el['id']} is native: it is Premiere's own clip, keys or transition; change it in Premiere")
    if mode == "template":
        raise Refused(f"{el['id']} is a template: change its fields in Premiere's Essential Graphics panel; it has no rendered clip to regenerate")
    if mode != "rendered":
        raise Refused(f"{el['id']} has mode {mode!r}: only rendered elements are regenerated")
    if el.get("template_element"):  # B7.2: the title plays as its Motion Graphics template; this clip is only its reference
        raise Refused(f"{el['id']} is a title template ({el['template_element']}): change it in Essential Graphics; its rendered reference is not regenerated")
    key = el.get("regen")
    if not key:
        raise Refused(f"{el['id']} has no recipe: {el.get('regen_why') or 'none was recorded'}")
    r = (doc.get("recipes") or {}).get(key)
    if not isinstance(r, dict):
        raise Refused(f"{el['id']}'s recipe {key} is not in the manifest")
    if not HO.recipe_ok(r):
        raise Refused(f"{el['id']}'s recipe {key} does not match its own sha256: it was changed after the package was made, and is not replayed")
    if r.get("replay") != REPLAY:
        raise Refused(f"{el['id']}'s recipe says it is not replayed by Luigi here: {r.get('why') or r.get('replay') or 'no reason given'}")
    steps = STEPS.get(r.get("capability"), ())
    if steps is not None and (r.get("params") or {}).get("step") not in steps:
        raise Refused(f"{el['id']}'s recipe ({r.get('capability')}, {(r.get('params') or {}).get('step')}) is not one Luigi replays")
    return key, r


def templated_titles(doc: dict, key: str, r: dict, aspect) -> set[int]:
    """Indexes into the recipe's `titles` of the titles that play as templates (B7.2), matched by their text and times."""
    defs = [e.get("definition") or {} for e in doc.get("elements") or [] if e.get("regen") == key and e.get("aspect") == aspect and e.get("template_element")]
    titles = (r.get("params") or {}).get("titles") or []
    return {i for i, t in enumerate(titles) if isinstance(t, dict) and
            any((t.get("text"), t.get("start"), t.get("end")) == (d.get("text"), d.get("start"), d.get("end")) for d in defs)}


def sharing(doc: dict, key: str, aspect) -> list[str]:
    """Every element in this aspect whose clip plays the same rendered file: they change together."""
    return [e["id"] for e in doc.get("elements") or [] if e.get("regen") == key and e.get("aspect") == aspect]


def _set(params: dict, path: str, value):
    """A changed parameter: `a.b.0.c` into nested dicts and lists."""
    cur, parts = params, path.split(".")
    for i, k in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(cur, list):
            try:
                k = int(k)
            except ValueError as e:
                raise Refused(f"{path}: {k} is not a list index") from e
            if not 0 <= k < len(cur):
                raise Refused(f"{path}: index {k} is outside the list ({len(cur)} items)")
        elif not isinstance(cur, dict):
            raise Refused(f"{path}: {parts[i - 1]} holds no fields")
        elif not last and k not in cur:
            raise Refused(f"{path}: the recipe has no {k}")
        if last:
            cur[k] = value
        else:
            cur = cur[k]


def step_of(r: dict) -> str:
    return "type" if r.get("capability") == "type" else str((r.get("params") or {}).get("step"))


def locked(r: dict) -> list[str]:
    """The locked parameter paths for this recipe's step (regen_rules.json)."""
    return list(json.loads(RULES.read_text(encoding="utf-8"))["locked"].get(step_of(r), []))


def _meets(path: list[str], pattern: list[str]) -> bool:
    """Is one a segment prefix of the other (a * in the pattern matches any one segment)."""
    return all(p == "*" or p == k for k, p in zip(path, pattern, strict=False))


def bounded(set_params: dict | None, r: dict) -> None:
    """Refuse a change at, inside or above a locked path: what sets the clip's size, length, rate or place."""
    pats = [p.split(".") for p in locked(r)]
    for k in set_params or {}:
        hit = next((".".join(p) for p in pats if _meets(str(k).split("."), p)), None)
        if hit:
            raise Refused(f"--set {k}: {hit} sets the clip's size, length, rate or place, which a regeneration keeps "
                          "(deliver again to change it)")


def locked_values(params, patterns: list[str]) -> dict:
    """{concrete path: value} at every locked path that exists in `params`."""
    out: dict = {}

    def walk(cur, rest, at):
        if not rest:
            out[".".join(at)] = cur
            return
        head, tail = rest[0], rest[1:]
        if isinstance(cur, dict):
            keys = list(cur) if head == "*" else [head] if head in cur else []
            for k in keys:
                walk(cur[k], tail, at + [str(k)])
        elif isinstance(cur, list):
            idx = range(len(cur)) if head == "*" else [int(head)] if head.isdigit() and int(head) < len(cur) else []
            for i in idx:
                walk(cur[i], tail, at + [str(i)])
    for p in patterns:
        walk(params, p.split("."), [])
    return out


def same_shape(base: dict, r: dict) -> str | None:
    """Why a revision's recipe may not be built on (None when it may): it must be the package recipe's capability,
    version, output and input slots, with the same value at every locked path. A recipe edited by hand and rehashed
    cannot carry a changed size or length into the next regeneration this way."""
    for k in ("capability", "version", "output"):
        if base.get(k) != r.get(k):
            return f"its {k} is not the package recipe's"
    if set(base.get("inputs") or {}) != set(r.get("inputs") or {}):
        return "its inputs are not the package recipe's"
    if base.get("size") != r.get("size") or base.get("frames") != r.get("frames"):
        return "its size or length is not the package recipe's"
    pats = locked(r)
    if locked_values(base.get("params") or {}, pats) != locked_values(r.get("params") or {}, pats):
        return "it changes a locked parameter (size, length, rate or place)"
    return None


def changed_recipe(r: dict, set_params: dict | None, inputs: dict | None) -> tuple[dict, bool, dict]:
    """(the recipe as it will be replayed, whether it differs, {slot: path} where to read inputs given again).
    Changed parameters, or an input given as another file (another sha256), make a new recipe with its own sha256;
    the same file given again leaves the recipe as it is."""
    bounded(set_params, r)
    params = json.loads(json.dumps(r["params"]))
    ins = json.loads(json.dumps(r["inputs"]))
    where: dict = {}
    for k, v in (set_params or {}).items():
        _set(params, k, v)
    for slot, path in (inputs or {}).items():
        if slot not in ins:
            raise Refused(f"the recipe has no input {slot} (it has {', '.join(sorted(ins))})")
        p = Path(path).expanduser()
        if not p.is_file():
            raise Refused(f"input {slot}: {p} is not a file")
        where[slot] = p.resolve()
        h = sha256(p)
        if h != ins[slot].get("sha256"):
            ins[slot] = dict(ins[slot], file=p.name, sha256=h)
    new = HO.recipe(capability=r["capability"], version=r["version"], params=params, inputs=ins, output=r["output"], replay=r["replay"], why=r.get("why"),
                    frames=r.get("frames"), size=r.get("size"))
    new_r = new if new["sha256"] != r["sha256"] else r
    return new_r, new_r is not r, where


# ---------------------------------------------------------------- the replays
def conform_motion(src: Path, out: Path, w: int, h: int, fps: float, seconds: float) -> Path:
    """A motion file conformed to the sequence: its rate, cover-cropped to w x h, ProRes 4444 with alpha, `seconds`
    long. deliver and the replay use this one function, so the same file and parameters give the same bytes."""
    from ..edit.videoio import cover
    from ..media import ffmpeg
    from ..safety import media_arg

    ffmpeg.run(["-y", "-loglevel", "error", "-protocol_whitelist", "file", "-i", media_arg(src), "-vf", f"fps={fps:g},{cover(w, h)},format=yuva444p10le",
                "-t", f"{seconds:.4f}", "-c:v", "prores_ks", "-profile:v", "4444", "-vendor", "apl0", "-an", media_arg(out)])
    return out


def edl_json(edl: dict) -> dict:
    """The parts of deliver's parsed EDL a move render reads, as plain JSON (a recipe parameter)."""
    keep = ("i", "j", "id", "clip", "label", "in_f", "out_f", "tl_f", "dur_f", "speed", "move", "transition")

    def one(e):
        d = {k: e[k] for k in keep if k in e}
        if "move" in d:
            d["move"] = {p: [[f, list(v) if isinstance(v, tuple) else v, ease] for f, v, ease in ks] for p, ks in d["move"].items()}
        return d
    return json.loads(json.dumps({"events": [one(e) for e in edl["events"]], "cutaways": [one(c) for c in edl["cutaways"]], "frames": edl["frames"]}))


def edl_from_json(d: dict) -> dict:
    def one(e):
        e = dict(e)
        if "move" in e:
            e["move"] = {p: [(f, tuple(v) if isinstance(v, list) else v, ease) for f, v, ease in ks] for p, ks in e["move"].items()}
        return e
    return {"events": [one(e) for e in d["events"]], "cutaways": [one(c) for c in d["cutaways"]], "frames": d["frames"]}


def element_of(edl: dict, eid: str):
    for e in edl["events"]:
        if (e.get("id") or f"shot-{e['i'] + 1}") == eid:
            return e
    for c in edl["cutaways"]:
        if (c.get("id") or f"cutaway-{c['j'] + 1}") == eid:
            return c
    return None


def _input_file(pkg: Path, slot: str, spec: dict, where: dict | None = None) -> Path:
    if where and slot in where:  # given with --input: already checked, and its sha256 is the recipe's
        p = Path(where[slot])
        if spec.get("sha256") and sha256(p) != spec["sha256"]:
            raise Refused(f"input {slot}: {p.name} changed while it was being read")
        return p
    f = spec.get("file")
    if not f:
        raise Refused(f"input {slot} names no file")
    root = Path(pkg).resolve()
    masters = (root.parent / "masters").resolve()
    if spec.get("in_package"):  # a file the package carries: inside it, and nowhere else
        p, inside = (root / f).resolve(), root
    elif str(f).replace("\\", "/").startswith("../masters/"):  # the masters beside the package, and only them
        p, inside = (root / f).resolve(), masters
    else:  # anything else outside the package is read only when given with --input
        raise Refused(f"input {slot}: {f} is not carried by the package: pass it with --input {slot}=<path>")
    if not p.is_relative_to(inside):
        raise Refused(f"input {slot}: {f} points outside {'the package' if inside == root else 'the masters folder beside it'}")
    if not p.is_file():
        need = "" if spec.get("in_package") else " (it sits beside the package: keep the package and its masters/ folder together)"
        raise Refused(f"input {slot}: {p} is not there{need}")
    if spec.get("sha256") and sha256(p) != spec["sha256"]:
        raise Refused(f"input {slot}: {p.name} is not the file the recipe names (sha256 differs): pass the file with --input to change it")
    return p


def replay(pkg: Path, r: dict, out: Path, cache_root: Path, where: dict | None = None) -> Path:
    """Make the recipe's output at `out`. A pure function of the recipe and the files it names (checked by sha256)."""
    pkg = Path(pkg)
    cap, prm = r["capability"], r["params"]
    if cap == "type":
        from ..edit.contract import run

        src = _input_file(pkg, "src", r["inputs"]["src"], where)
        tr = r["inputs"].get("transcript") or {}
        work = Path(cache_root) / "work"
        work.mkdir(parents=True, exist_ok=True)
        if tr.get("file"):
            words = _input_file(pkg, "transcript", dict(tr, in_package=True), where)
        else:
            words = work / "no_words.json"
            words.write_text(json.dumps({"words": []}), encoding="utf-8")
        ty = run("type", {"src": src, "transcript": words}, prm, cache_root=cache_root)
        shutil.copyfile(ty.files["overlay"], out)
        shutil.rmtree(work, ignore_errors=True)
        return out
    if prm.get("step") == "motion layer conform":
        (slot, spec), = r["inputs"].items()
        w, h = r["size"]
        return conform_motion(_input_file(pkg, slot, spec, where), out, int(w), int(h), float(prm["fps"]), float(prm["seconds"]))
    if prm.get("step") == "move render":
        from ..edit.caps.deliver import clip_for
        from . import moverender as MR

        edl = edl_from_json(prm["edl"])
        a = prm["aspect"]
        media = {(a, slot): _input_file(pkg, slot, dict(spec, in_package=True), where) for slot, spec in r["inputs"].items()}
        w, h = prm["size"]
        ref = MR.Reference(edl, a, media, float(prm["fps"]), int(w), int(h), clip_for)
        s, e = prm["range"]
        if prm["kind"] == "transition":
            return MR.render(ref, out, s, e, v2=False)
        ev = element_of(edl, prm["element"])
        if ev is None:
            raise Refused(f"the recipe's EDL has no {prm['element']}")
        return MR.render(ref, out, s, e, only={id(ev)}, v1=prm["kind"] == "shot", v2=prm["kind"] == "cutaway", alpha=prm["kind"] == "cutaway")
    raise Refused(f"no replay for {cap} {prm.get('step')}")


# ---------------------------------------------------------------- the revision
def revisions_dir(pkg: Path) -> Path:
    return pkg.parent / f"{pkg.name}.revisions"


def last_revision(pkg: Path) -> int:
    """The highest revision number taken: every r<N> folder counts, finished or not, so a folder left by an
    interrupted run is never reused or overwritten."""
    d = revisions_dir(pkg)
    ns = [int(m.group(1)) for p in d.iterdir() if (m := re.fullmatch(r"r(\d+)", p.name))] if d.is_dir() else []
    return max(ns, default=0)


def safe_rel(rel: str) -> PurePosixPath:
    """A recipe's output as a path inside the package: relative, no `..`, no drive. Anything else is refused."""
    s = str(rel or "")
    if not s or PurePosixPath(s).is_absolute() or PureWindowsPath(s).is_absolute() or PureWindowsPath(s).drive or s.startswith(("/", "\\")):
        raise Refused(f"the recipe's output {s!r} is not a path inside the package")
    parts = PurePosixPath(s.replace("\\", "/")).parts
    if ".." in parts or not parts:
        raise Refused(f"the recipe's output {s!r} leaves the package")
    return PurePosixPath(*parts)


def read_revision(rdir: Path, doc: dict) -> dict:
    """A finished revision of this package, checked: its own record, made from this package's manifest, each recipe
    intact and each new file inside the revision folder with the recorded sha256 and size. Refused otherwise."""
    rdir = Path(rdir).resolve()
    try:
        rec = json.loads((rdir / "revision.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused(f"{rdir.name} has no readable revision.json ({type(e).__name__})") from e
    if rec.get("format") != SCHEMA or rec.get("package_id") != doc.get("package_id"):
        raise Refused(f"{rdir.name} was not made from this package ({rec.get('package_id')}, not {doc.get('package_id')})")
    for ch in rec.get("changes") or []:
        if not HO.recipe_ok(ch.get("recipe")):
            raise Refused(f"{rdir.name}: the recipe of {ch.get('element')} does not match its own sha256")
        f = (rdir / safe_rel(ch.get("file"))).resolve()
        if not f.is_relative_to(rdir) or not f.is_file():
            raise Refused(f"{rdir.name}: {ch.get('file')} is not a file inside the revision")
        if f.stat().st_size != ch.get("bytes") or sha256(f) != ch.get("sha256"):
            raise Refused(f"{rdir.name}: {ch.get('file')} is not the file the revision recorded (size or sha256 differs)")
    return rec


def latest_for(pkg: Path, doc: dict, key: str, aspect) -> tuple[int, dict, str] | None:
    """(revision number, its change, sha256 of its revision.json) of the latest finished revision that changed this
    recipe in this aspect, or None. A later regeneration builds on it."""
    d = revisions_dir(pkg)
    if not d.is_dir():
        return None
    for n in sorted((int(m.group(1)) for p in d.iterdir() if (m := re.fullmatch(r"r(\d+)", p.name)) and (p / "revision.json").is_file()), reverse=True):
        try:  # a first look, to skip revisions of other elements (and records too broken to say whose they are)
            raw = json.loads((d / f"r{n}" / "revision.json").read_text(encoding="utf-8"))
            mine = any(c.get("recipe_key") == key and c.get("aspect") == aspect for c in raw.get("changes") or [])
        except (OSError, ValueError, AttributeError):
            continue
        if not mine:
            continue
        rec = read_revision(d / f"r{n}", doc)  # this element's own latest revision: checked in full, and refused if broken
        ch = next(c for c in rec["changes"] if c.get("recipe_key") == key and c.get("aspect") == aspect)
        return n, ch, sha256(d / f"r{n}" / "revision.json")
    return None


def regenerate(pkg, element: str, *, aspect: str | None = None, set_params: dict | None = None, inputs: dict | None = None,
               cache_root=None, from_package: bool = False) -> dict:
    """Replay one element's recipe into a new revision beside the package. It builds on the latest revision that
    changed the same recipe (its recipe, not the package's), unless `from_package`. Returns the revision record (also
    written as revision.json). Raises Refused, having made nothing, when the element cannot be regenerated.

    The revision is made in a hidden folder and renamed into place only when finished: an interrupted run leaves no
    r<N> to trip over. The type capability's cache goes in a local temp folder unless `cache_root` is given (a
    package in OneDrive must not get a cache inside it)."""
    pkg = Path(pkg).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    el = find(doc, element, aspect)
    key, r = recipe_for(doc, el)
    rel = safe_rel(r["output"])
    base = None if from_package else latest_for(pkg, doc, key, el.get("aspect"))
    if base:
        why = same_shape(base[1]["recipe"], r)
        if why:
            raise Refused(f"revision r{base[0]} cannot be built on: {why}. Use --from-package to start from the package")
    start = base[1]["recipe"] if base else r
    tpl = templated_titles(doc, key, r, el.get("aspect"))
    for k in set_params or {}:
        parts = str(k).split(".")
        if len(parts) > 1 and parts[0] == "titles" and parts[1].isdigit() and int(parts[1]) in tpl:
            raise Refused(f"--set {k}: that title is a Motion Graphics template: change it in Essential Graphics")
    new, changed, where = changed_recipe(start, set_params, inputs)
    changed_from_package = new["sha256"] != r["sha256"]
    rdirs = revisions_dir(pkg)
    rdirs.mkdir(exist_ok=True)
    n = last_revision(pkg) + 1
    rdir = rdirs / f"r{n}"
    prev = rdirs / f"r{n - 1}" / "revision.json"
    tmp = Path(tempfile.mkdtemp(prefix=f".r{n}.", dir=rdirs)).resolve()
    out = (tmp / rel.parent / f"{rel.stem}_r{n}{rel.suffix}").resolve()
    if not out.is_relative_to(tmp) or pkg in out.parents:
        shutil.rmtree(tmp, ignore_errors=True)
        raise Refused(f"the recipe's output {r['output']!r} does not stay inside the revision")
    cache = Path(cache_root).resolve() if cache_root else Path(tempfile.mkdtemp(prefix="luigi_regen_")).resolve()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        replay(pkg, new, out, cache, where)
        old_sha = next((f["sha256"] for f in doc.get("files") or [] if f.get("path") == r["output"]), None)
        new_sha = sha256(out)
        rec = {"format": SCHEMA, "package_id": doc.get("package_id"), "package": pkg.name,
               "manifest_sha256": sha256(pkg / "handoff.json"), "revision": n,
               "previous": {"revision": n - 1, "sha256": sha256(prev)} if n > 1 and prev.is_file() else None,
               "builds_on": {"revision": base[0], "sha256": base[2], "file": base[1]["file"], "recipe_sha256": base[1]["recipe"]["sha256"]} if base else None,
               "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "changes": [{"element": el["id"], "aspect": el.get("aspect"), "elements": sharing(doc, key, el.get("aspect")), "clip": el.get("name"),
                            "recipe_key": key, "recipe": new, "recipe_changed": changed, "recipe_changed_from_package": changed_from_package,
                            "base_recipe_sha256": start["sha256"], "package_recipe_sha256": r["sha256"],
                            "replaces": r["output"], "file": out.relative_to(tmp).as_posix(), "sha256": new_sha, "bytes": out.stat().st_size,
                            "same_as_package": new_sha == old_sha, "package_sha256": old_sha}]}
        (tmp / "revision.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if rdir.exists():
            raise Refused(f"{rdir} appeared while this revision was made: nothing is overwritten")
        os.rename(tmp, rdir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        if not cache_root:
            shutil.rmtree(cache, ignore_errors=True)
    rec["dir"] = str(rdir)
    return rec
