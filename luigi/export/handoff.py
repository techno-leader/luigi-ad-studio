"""handoff.json, the Premiere package's manifest, and `luigi package verify`.

The record is B1's `luigi.handoff/1` (luigi/jobs/render.py, docs/B1_DESIGN.md section 6): project id, revision and sha256, job id,
engine and policy versions, every asset (id, sha256, original path, the conformed media per aspect), each package
file, a map from element ids to XML clip names, tracks and frames, which elements are native and which rendered,
and the known limitations. B3 extends it with handles, proxies, levels per element and the package checks. Project,
revision and job are null until B1's adapter passes them in (deliver's `handoff` param).

    level: native    an editor edits it in Premiere with Premiere's own tools (cuts, media, sound, the caption track)
           rendered  a picture layer Luigi made (styled captions, titles, motion); its definition is kept here
           missing   a file the manifest names is not in the package
           relink    the file is there but changed (its sha256 differs), or a path does not resolve

B7 (PR 2) writes `luigi.handoff/2`: everything above, plus

    package_id   <name>_r<revision>_<hash8>: the name of this exact export. The hash is over every file's path and
                 sha256, so two exports with one id are the same bytes, and a changed package no longer matches its id
    mode         per element, how it is editable: native (Premiere's own tools), template (a Motion Graphics
                 template with exposed controls), ae_comp (an After Effects comp by Dynamic Link) or rendered (a
                 picture layer; changed through Luigi). PR 2 writes only native and rendered: nothing is claimed as
                 template or ae_comp before the PRs that prove them
    relies_on    per element, the operations of the tested-capabilities table (luigi/export/adobe/capability.py) its
                 mode depends on. `luigi package preflight` checks them against the app version on the machine
    regen        per rendered element, the id of its recipe in `recipes`
    recipes      how each rendered layer was made: capability and version, parameters, inputs, output, and whether
                 Luigi can replay it. Each recipe carries the sha256 of its own content, so a changed recipe is caught

`verify` reads both formats. A /1 package has no modes or recipes and is checked as before.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path

from . import fcp7 as X
from . import mediainfo as MI

SCHEMA = "luigi.handoff/1"
SCHEMA2 = "luigi.handoff/2"
REGEN_REPLAY = "luigi package regen"  # a recipe's `replay` when `luigi package regen` remakes it (B7.7)
SCHEMAS = (SCHEMA, SCHEMA2)
MODES = ("native", "template", "ae_comp", "rendered")
RENDERED_KINDS = ("caption_page", "title", "motion")

LIMITATIONS = [
    "Caption text cannot be changed by script in Premiere 27 (ExtendScript or UXP): Luigi regenerates the SRT and the styled "
    "caption pages and reimports them; an editor can still edit the native caption track by hand",
    "Premiere 27 does not expose caption tracks to scripts, so the native caption track cannot be switched off on import: it "
    "opens visible alongside the styled caption pages; hide one of them in Premiere",
    "Caption text changed in Premiere does not flow back into the Luigi project until the E3 return path (B7)",
    "A scripted extend does not ripple in Premiere: Luigi's adapter moves every later clip itself (by hand, Premiere's "
    "Ripple Edit tool does it)",
    "Relinking to a file whose sound or frame rate differs (fewer channels; 30 vs 29.97 fps) raises a blocking dialog in "
    "Premiere: every file in this package has stereo 48 kHz sound, Luigi rewraps a replacement's sound to match, and when "
    "the frame rate still differs it swaps the clip on the timeline instead of relinking",
    "The package's export preset leaves caption tracks out (Adobe's own Match Source preset burns them in): keep it, or set "
    "Captions to None, unless the native track is the one you keep",
    "HDR originals (HLG or PQ, BT.2020; iPhone Dolby Vision) are shown by Premiere through its own colour management and look "
    "brighter than Luigi's master, which reads them as Rec. 709: `luigi premiere open` sets their colour space override to "
    "Rec. 709 to match; elsewhere use Modify > Interpret Footage > Colour Space Override",
    "Titles, styled caption pages and motion are rendered ProRes 4444 layers (E1): move, trim, fade or remove them in Premiere; "
    "change their words or style through Luigi (native graphics are E2, B7)",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _canon(v) -> bytes:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def recipe(*, capability: str, version: str, params: dict, inputs: dict, output: str, replay: str | None, why: str | None = None,
           frames: int | None = None, size: list | None = None) -> dict:
    """How one rendered layer was made. `inputs` maps a slot to {"file", "sha256"} (a package-relative path, or the
    original's path for a file the package does not carry). `replay` names the Luigi command that can make it again
    ("captions": `luigi premiere captions`; None: not yet, with `why`). The recipe's own sha256 covers all of it."""
    if replay is None and not why:
        raise ValueError("a recipe that cannot be replayed must say why")
    r = {"capability": capability, "version": str(version), "params": params, "inputs": inputs, "output": output, "frames": frames, "size": size,
         "replay": replay, "why": why}
    r["sha256"] = hashlib.sha256(_canon(r)).hexdigest()
    return r


def recipe_ok(r) -> bool:
    return isinstance(r, dict) and isinstance(r.get("sha256"), str) and hashlib.sha256(_canon({k: v for k, v in r.items() if k != "sha256"})).hexdigest() == r["sha256"]


def package_id(name: str, revision, files: list[dict]) -> str:
    """<name>_r<revision>_<hash8>. The hash is over every file's path and sha256, in path order."""
    import re

    h = hashlib.sha256(_canon(sorted((f["path"], f["sha256"]) for f in files))).hexdigest()[:8]
    rev = revision if isinstance(revision, int) and not isinstance(revision, bool) and revision >= 0 else 0
    return f"{re.sub(r'[^0-9A-Za-z._-]+', '_', str(name)).strip('_') or 'package'}_r{rev}_{h}"


def with_modes(elements: list[dict], recipes: dict) -> list[dict]:
    """Each element with its `mode`, what it `relies_on`, and for a rendered one its recipe (`regen`), found by the
    layer file it plays. An element that already carries a mode keeps it."""
    out = []
    for e in elements:
        e = dict(e)
        rendered = e.get("level") == "rendered" or e.get("kind") in RENDERED_KINDS
        e.setdefault("mode", "rendered" if rendered else "native")
        if e["mode"] == "rendered":
            f = (e.get("src") or {}).get("file")
            e.setdefault("relies_on", ["xml.import"])  # the layer is a clip like any other: it arrives by the XML import
            e.setdefault("regen", f"layer:{f}" if f and f"layer:{f}" in recipes else None)
            if e["regen"] is None:
                e.setdefault("regen_why", "no recipe was recorded for this layer: it stays flat")
        elif e.get("kind") == "captions":
            # the caption track (table operation caption.track.create is "unverified" for this reason): made on import by createCaptionTrack; no script can read a caption track back, so there is nothing in the
            # table to rely on: it was checked by eye in the B3 acceptance and stays a hand check
            e.setdefault("relies_on", [])
            e.setdefault("proof", "by eye (B3 acceptance): scripts cannot read a caption track")
        else:
            e.setdefault("relies_on", ["xml.import"])
        out.append(e)
    return out


CAPTION_FORM = "native caption track, editable by hand in Premiere (E1)"  # B1's words, kept identical


def build(pkg: Path, *, name: str, engine: str, fps: float, frames: int, sequences: list[dict], assets: list[dict], elements: list[dict],
          fonts: list[str], preset: str | None, handoff: dict | None = None, notes: list[str] | None = None, regenerate: dict | None = None,
          masters: dict | None = None, captions: dict | None = None, rendered: dict | None = None, recipes: dict | None = None,
          colour: dict | None = None, sound: dict | None = None) -> dict:
    """Write handoff.json in `pkg` (after every other file is in place) and return it.

    The shape is B1's `luigi.handoff/1` (luigi/jobs/render.py: format, project, revision, sha256, job, engine,
    policy, rate, aspects, masters, package_files, assets, items, captions, rendered_layers, limitations), with B3's
    additions as extra keys: per-aspect `elements` with their level (native, rendered, missing, relink) and handles,
    `files` with sha256, `sequences` and their XML per machine root, `levels`, `fonts`, `export_preset`, `regenerate`.
    Paths are relative to the package folder.

    With `recipes` (a dict, possibly empty) the manifest is `luigi.handoff/2`: see the module's note."""
    h = handoff or {}
    if recipes is not None:
        elements = with_modes(elements, recipes)
    files = []
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.name not in ("handoff.json", "verification.json") and not p.name.startswith("."):
            files.append({"path": p.relative_to(pkg).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size})
    levels = {k: 0 for k in ("native", "rendered", "missing", "relink")}
    for e in elements:
        levels[e["level"]] = levels.get(e["level"], 0) + 1
    first = sequences[0]["aspect"] if sequences else None
    items = [{"id": e["id"], "track": e["track"], "label": e.get("name"), "timeline_frames": [e["tl"]["in"], e["tl"]["out"]],
              "source_frames": [e["src"]["in"], e["src"]["out"]], "slot": e.get("slot"), "form": "native clip",
              "media": [x for a in assets if a["id"] == e.get("slot") for x in a["conformed"]],
              "original": e["src"]["file"], "handles": e.get("handles"), "level": e["level"]}
             for e in elements if e["aspect"] == first and e["kind"] in ("shot", "cutaway")]
    cap = captions or {}
    doc = {"format": SCHEMA, "project": h.get("project_id"), "slug": h.get("slug"), "revision": h.get("revision"), "sha256": h.get("project_sha256"),
           "job": h.get("job_id"), "engine": engine, "policy": h.get("policy") or ({"version": h["policy_version"]} if h.get("policy_version") else {}),
           "rate": MI.rate_of(fps), "aspects": [s["aspect"] for s in sequences],
           "masters": masters or {}, "package_files": [f["path"] for f in files],
           "assets": assets, "items": items,
           "captions": {"form": CAPTION_FORM, "srt": cap.get("srt"), "srt_by_aspect": cap.get("srt_by_aspect", {}), "pages": cap.get("pages", []),
                        "burned_layer": "rendered layer (ProRes 4444), one clip per caption page, alongside the native track; keep either",
                        "visible_on_open": "the styled caption pages (decision D4); the native track also opens visible (Premiere 27 cannot hide it by script)",
                        "return_path": "hand edits in Premiere do not flow back into Luigi until E3"},
           "rendered_layers": rendered or {"titles": [], "motion": []},
           "limitations": LIMITATIONS,
           # B3 additions
           "name": name, "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"), "frames": frames,
           "sequences": sequences, "elements": elements, "files": files,
           "fonts": [{"family": f, "used_by": "rendered layers (captions, titles)", "embedded": "in the rendered pixels"} for f in fonts],
           "export_preset": preset, "levels": levels, "notes": notes or [], "regenerate": regenerate or {}}
    if recipes is not None:
        modes = {m: sum(1 for e in elements if e["mode"] == m) for m in MODES}
        doc.update({"format": SCHEMA2, "package_id": package_id(name, h.get("revision"), files), "modes": modes, "recipes": recipes})
        if colour is not None:
            doc["colour"] = colour
        if sound is not None:
            doc["sound"] = sound
        doc["rendered_only"] = rendered_only(doc)  # after the recipes are in: each entry says whether its recipe can be replayed
    (pkg / "handoff.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


def rendered_only(doc: dict) -> list[dict]:
    """Every rendered element, for the import guide and the gate's published list: what it is, where it sits, and
    whether Luigi can make it again."""
    recipes = doc.get("recipes") if isinstance(doc.get("recipes"), dict) else {}
    out = []
    for e in doc.get("elements", []):
        if not isinstance(e, dict):
            continue
        if e.get("mode", "rendered" if e.get("level") == "rendered" else None) != "rendered":
            continue
        r = recipes.get(e.get("regen")) if isinstance(e.get("regen"), str) else None
        r = r if isinstance(r, dict) else None
        out.append({"id": e["id"], "kind": e.get("kind"), "aspect": e.get("aspect"), "track": e.get("track"), "name": e.get("name"),
                    "timeline_frames": [e["tl"].get("in"), e["tl"].get("out")] if isinstance(e.get("tl"), dict) else None, "file": (e.get("src") or {}).get("file"),
                    "recipe": e.get("regen"), "replay": (r or {}).get("replay"),
                    "change": ("through Luigi: " + r["replay"] + (f" <package> --element {e['id']}" if r["replay"] == REGEN_REPLAY else ""))
                              if r and r.get("replay") else ("not yet: " + ((r or {}).get("why") or e.get("regen_why") or "no recipe"))})
    return out


def font_dirs() -> list[Path]:
    if sys.platform == "win32":
        return [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
    return [Path.home() / "Library/Fonts", Path("/Library/Fonts"), Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"),
            Path.home() / ".local/share/fonts", Path("/usr/share/fonts")]


def font_installed(family: str, dirs: list[Path] | None = None) -> bool:
    key = family.lower().replace(" ", "")
    for d in dirs or font_dirs():
        if d.is_dir():
            for f in d.rglob("*"):
                if f.suffix.lower() in (".ttf", ".otf", ".ttc") and key in f.stem.lower().replace(" ", "").replace("-", ""):
                    return True
    return False


def audio_channels(path: Path) -> int | None:
    """How many channels an audio file has: read from a WAV's own header (PCM or float, no process), else from
    ffmpeg's reading of the file. None when it is missing or cannot be read."""
    if not path.is_file():
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(12)
        if head[:4] == b"RIFF" and head[8:12] == b"WAVE":  # walk the chunks to "fmt " (a "fmt " inside another chunk's data is not it)
            with open(path, "rb") as f:
                f.seek(12)
                while True:
                    ck = f.read(8)
                    if len(ck) < 8:
                        break
                    size = int.from_bytes(ck[4:8], "little")
                    if ck[:4] == b"fmt ":
                        body = f.read(4)
                        return int.from_bytes(body[2:4], "little") if len(body) == 4 else None
                    f.seek(size + (size & 1), 1)
            return None
        from . import mediainfo as MI

        return MI.info(path).get("channels")
    except Exception:  # noqa: BLE001  unreadable here is reported by the media checks
        return None


def audio_media(x: dict, base: str, pkg: Path) -> list[str]:
    """The package-relative files of an XML's audio clips that lie under the package root `base`."""
    out = []
    for c in x["clips"]:
        if c["kind"] != "audio":
            continue
        path = X.url_path(c["pathurl"])
        if path.startswith(base + "/"):
            out.append(path[len(base) + 1:])
    return sorted(set(out))


def verify(pkg: str | os.PathLike, root: str | None = None, deep: bool = True, font_search: list[Path] | None = None) -> dict:
    """Check a package where it sits now: every file's sha256, every XML's media under `root` (default: the machine
    root whose path is this folder, else any root, re-based onto this folder), every element's source range inside
    its file (its handles are real), the audio layout of every relink pair, the sequence sizes, and the fonts named
    by rendered layers (a warning, never a failure).

    Returns {"ok", "checks": [{check, ok, detail}], "warnings": [...], "levels": {...}, "problems": {path: level}}."""
    pkg = Path(pkg)
    checks, warnings, problems = [], [], {}
    hp = pkg / "handoff.json"
    if not hp.is_file():
        return {"ok": False, "checks": [{"check": "handoff.json present", "ok": False, "detail": "no handoff.json"}], "warnings": [], "levels": {}, "problems": {}}
    try:
        doc = json.loads(hp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        doc = None
        shape = [f"not readable as JSON ({type(e).__name__})"]
    else:
        shape = malformed(doc)
    if shape:
        return {"ok": False, "checks": [{"check": "handoff.json well formed", "ok": False, "detail": "; ".join(shape[:6])}], "warnings": [], "levels": {}, "problems": {}}
    checks.append({"check": "handoff.json format", "ok": doc.get("format") in SCHEMAS, "detail": str(doc.get("format"))})
    if doc.get("format") == SCHEMA2:
        checks += _checks2(doc, pkg)
    elif doc.get("format") == SCHEMA:
        later = sorted(k for k in KEYS2 if k in doc) + (["elements[].mode"] if any(set(e) & ELEMENT_KEYS2 for e in doc["elements"]) else [])
        if later:  # a /2 manifest relabelled /1 would skip every /2 check
            checks.append({"check": "a luigi.handoff/1 manifest carries no luigi.handoff/2 keys", "ok": False, "detail": ", ".join(later)})
    named = {f["path"] for f in doc["files"]}
    extra = sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob("*")
                   if p.is_file() and p.name not in ("handoff.json", "verification.json") and not p.name.startswith(".") and p.relative_to(pkg).as_posix() not in named)
    if extra:
        warnings.append(f"{len(extra)} files in the folder are not named by the manifest: {', '.join(extra[:5])}" + (" ..." if len(extra) > 5 else ""))
    # files
    bad_missing, bad_changed = [], []
    for f in doc["files"]:
        p = pkg / f["path"]
        if not p.is_file():
            bad_missing.append(f["path"])
            problems[f["path"]] = "missing"
        elif deep and (p.stat().st_size != f["bytes"] or sha256(p) != f["sha256"]):
            bad_changed.append(f["path"])
            problems[f["path"]] = "relink"
        elif not deep and p.stat().st_size != f["bytes"]:
            bad_changed.append(f["path"])
            problems[f["path"]] = "relink"
    checks.append({"check": "every file present", "ok": not bad_missing, "detail": f"{len(doc['files'])} files" + (f"; missing {bad_missing[:5]}" if bad_missing else "")})
    checks.append({"check": "every file unchanged (sha256)" if deep else "every file unchanged (size)", "ok": not bad_changed,
                   "detail": "all match" if not bad_changed else f"changed: {bad_changed[:5]}"})
    # xml media
    for s in doc["sequences"]:
        for rn, variants in s["xml"].items():
            for _variant, rel in variants.items():
                if root is not None and rn != root:
                    continue
                xp = pkg / rel
                if not xp.is_file():
                    checks.append({"check": f"xml {rel}", "ok": False, "detail": "missing"})
                    continue
                x = X.read(xp.read_text(encoding="utf-8"))
                base = s["roots"][rn].replace("\\", "/").rstrip("/")
                here = str(pkg.resolve()).replace("\\", "/").rstrip("/")
                unresolved = []
                for c in x["clips"]:
                    path = X.url_path(c["pathurl"])
                    if not path.startswith(base + "/"):
                        unresolved.append(path)
                        continue
                    rel_media = path[len(base) + 1:]
                    if not (pkg / rel_media).is_file():
                        unresolved.append(rel_media)
                note = "" if base == here else f" (re-based from {base} onto this folder)"
                checks.append({"check": f"xml {rel}: media under the {rn} root{note}", "ok": not unresolved,
                               "detail": f"{len(x['clips'])} clips" + (f"; not found: {sorted(set(unresolved))[:4]}" if unresolved else "")})
                okz = x["width"] == s["size"][0] and x["height"] == s["size"][1] and x["frames"] == s["frames"]
                one_or_many = sorted({rel_m for rel_m, n in ((m, audio_channels(pkg / m)) for m in audio_media(x, base, pkg)) if n is not None and n != 2})
                checks.append({"check": f"xml {rel}: every audio file it places is two-channel", "ok": not one_or_many,
                               "detail": "all two-channel" if not one_or_many else f"not two-channel: {one_or_many[:4]}. Premiere plays a one-channel file placed "
                                         "this way on the left only (B7); the package makes a two-channel copy. Regenerate the package."})
                paired = x["audio_layout"] in ("pair", "none") or not any(c["kind"] == "audio" for c in x["clips"])  # empty tracks hold nothing to play
                checks.append({"check": f"xml {rel}: stereo audio as a track pair", "ok": paired,
                               "detail": "each audio clip as Premiere's own stereo pair" if paired else
                               f"audio written as '{x['audio_layout']}' (before B7): Premiere plays each file's left channel only, on both sides. Regenerate the XML."})
                checks.append({"check": f"xml {rel}: sequence settings", "ok": okz,
                               "detail": f"{x['width']}x{x['height']}, {x['frames']} frames (want {s['size'][0]}x{s['size'][1]}, {s['frames']})"})
                for p0 in unresolved:
                    problems.setdefault(p0, "relink")
    # handles: every element's range inside its file
    frames_of = {}
    outside = []
    for e in doc["elements"]:
        src = e.get("src") or {}
        if "in" not in src:
            continue
        p = pkg / src["file"]
        if not p.is_file():
            continue
        if src["file"] not in frames_of:
            frames_of[src["file"]] = int(float(MI.info(p).get("duration") or 0) * _fps(doc) + 1e-6)
        if src["out"] > frames_of[src["file"]] + 1:
            outside.append(e["id"])
    checks.append({"check": "every element's source range inside its file (handles real)", "ok": not outside,
                   "detail": "all inside" if not outside else f"outside: {outside[:6]}"})
    # relink pairs: originals, conformed copies and proxies share an audio layout
    mism = []
    for a in doc["assets"]:
        group = [a["file"]] + list(a.get("conformed") or []) + ([a["proxy"]] if a.get("proxy") else [])
        lays = {g: (MI.info(pkg / g).get("channels") or 0) for g in group if (pkg / g).is_file()}
        if len(set(lays.values())) > 1:
            mism.append(f"{a['id']}: {lays}")
    checks.append({"check": "relink pairs share one audio layout (no channel-count dialog)", "ok": not mism, "detail": "all match" if not mism else "; ".join(mism)[:300]})
    # fonts
    for f in doc.get("fonts", []):
        if not font_installed(f["family"], font_search):
            warnings.append(f"font {f['family']} is not installed on this machine: the rendered layers are unaffected (their type is in the "
                            "pixels); Luigi regenerates captions and titles with its own copy; a native Premiere title set in it would fall back to another font")
    levels = dict(doc.get("levels", {}))
    for e in doc["elements"]:
        f = (e.get("src") or {}).get("file")
        if f in problems:
            levels[e["level"]] -= 1
            levels[problems[f]] = levels.get(problems[f], 0) + 1
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "warnings": warnings, "levels": levels, "problems": problems}


KEYS2 = ("package_id", "modes", "recipes", "rendered_only", "colour", "sound")
ELEMENT_KEYS2 = {"mode", "relies_on", "regen", "regen_why", "proof", "template", "fill", "fonts", "template_element", "switch_off_when_placed", "reference"}


def malformed(doc) -> list[str]:
    """Why a manifest cannot be checked at all (the shapes `verify` and `preflight` read without looking)."""
    if not isinstance(doc, dict):
        return ["handoff.json is not a JSON object"]
    bad = [f"{k} is not a list" for k in ("files", "elements", "sequences", "assets") if not isinstance(doc.get(k), list)]
    if bad:
        return bad
    bad += [f"files[{i}] lacks path, sha256 or bytes" for i, f in enumerate(doc["files"])
            if not (isinstance(f, dict) and isinstance(f.get("path"), str) and isinstance(f.get("sha256"), str) and isinstance(f.get("bytes"), int))]
    def frames_ok(v):  # absent, or {"in": int, "out": int} (a caption track has a file and no range)
        return v is None or (isinstance(v, dict) and all(isinstance(v.get(k), int) and not isinstance(v.get(k), bool) for k in ("in", "out") if k in v))

    def element_ok(e):
        if not (isinstance(e, dict) and isinstance(e.get("id"), str) and isinstance(e.get("level"), str)):
            return False
        src = e.get("src")
        tl = e.get("tl")
        return frames_ok(src) and frames_ok(tl) and (src is None or "file" not in src or isinstance(src["file"], str)) and \
            (src is None or "in" not in src or "out" in src) and (tl is None or ("in" in tl and "out" in tl))

    def sequence_ok(s):
        if not (isinstance(s, dict) and isinstance(s.get("xml"), dict) and isinstance(s.get("roots"), dict) and isinstance(s.get("size"), list)
                and len(s["size"]) == 2 and isinstance(s.get("frames"), int)):
            return False
        return all(isinstance(s["roots"].get(rn), str) and isinstance(v, dict) and all(isinstance(rel, str) for rel in v.values()) for rn, v in s["xml"].items())

    def asset_ok(a):
        return isinstance(a, dict) and "id" in a and isinstance(a.get("file"), str) and (a.get("proxy") is None or isinstance(a["proxy"], str)) and \
            (a.get("conformed") is None or (isinstance(a["conformed"], list) and all(isinstance(x, str) for x in a["conformed"])))

    bad += [f"elements[{i}] is not an object with an id, a level and a readable source and timeline range" for i, e in enumerate(doc["elements"]) if not element_ok(e)]
    bad += [f"sequences[{i}] lacks xml, a root for each xml, size or frames" for i, s in enumerate(doc["sequences"]) if not sequence_ok(s)]
    bad += [f"assets[{i}] is not an object with an id, a file and a list of conformed copies" for i, a in enumerate(doc["assets"]) if not asset_ok(a)]
    try:
        if _fps(doc) <= 0:
            raise ValueError
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        bad.append("rate is missing or not a frame rate")
    fonts = doc.get("fonts", [])
    if not (isinstance(fonts, list) and all(isinstance(f, dict) and isinstance(f.get("family"), str) for f in fonts)):
        bad.append("fonts is not a list of objects with a family")
    if "levels" in doc and not (isinstance(doc["levels"], dict) and all(isinstance(v, int) for v in doc["levels"].values())):
        bad.append("levels is not an object of counts")
    col = doc.get("colour")
    if col is not None and not (isinstance(col, dict) and isinstance(col.get("interpretation"), list) and isinstance(col.get("grades"), list)
                                and col.get("applied_by_script") is False and isinstance(col.get("reference"), dict)
                                and all(isinstance(i, dict) and isinstance(i.get("asset"), str) and isinstance(i.get("file"), str) for i in col["interpretation"])
                                and all(isinstance(g, dict) and isinstance(g.get("asset"), str) and isinstance(g.get("cube"), str) and isinstance(g.get("sha256"), str)
                                        and g.get("state") in ("baked", "to_apply") for g in col["grades"])):
        bad.append("colour is not {interpretation: [asset, file], grades: [asset, cube, sha256, state], applied_by_script: false, reference}")
    snd = doc.get("sound")
    mus = snd.get("music") if isinstance(snd, dict) else None
    if snd is not None and not (isinstance(mus, dict) and mus.get("mode") in ("stem", "keys") and isinstance(mus.get("keys"), int) and not isinstance(mus.get("keys"), bool)
                                and isinstance(mus.get("on"), str)):
        bad.append("sound is not {music: {mode: stem or keys, on, keys: a count}}")
    return bad


def _checks_sound_colour(doc: dict, pkg: Path) -> list[dict]:
    """The sound and colour records against the package: which music clip the XML has on and how many level keys it
    carries, and each grade file against its sha256."""
    out = []
    mus = (doc.get("sound") or {}).get("music") if isinstance(doc.get("sound"), dict) else None
    if isinstance(mus, dict):
        wrong = []
        for s in doc["sequences"]:
            for v in s["xml"].values():
                for rel in v.values():
                    if not (pkg / rel).is_file():
                        continue
                    try:
                        clips = [c for c in X.read((pkg / rel).read_text(encoding="utf-8"))["clips"] if c["kind"] == "audio"]
                    except Exception:  # noqa: BLE001, S112  an unreadable XML is reported by the XML checks
                        continue
                    stem = next((c for c in clips if c["name"].startswith("music (mixed")), None)
                    src = next((c for c in clips if c["name"].startswith("music source")), None)
                    keys = len((src or {}).get("level_keys") or [])
                    if mus["mode"] == "keys":
                        ok = bool(src and stem and src["enabled"] and not stem["enabled"] and keys == mus["keys"] and keys >= 2 and mus["on"] == "music-source")
                    else:
                        ok = keys == 0 and mus["keys"] == 0 and (stem is None or stem["enabled"]) and (src is None or not src["enabled"])
                    if not ok:
                        wrong.append(f"{rel}: stem {'on' if stem and stem['enabled'] else 'off or absent'}, music file {'on' if src and src['enabled'] else 'off or absent'}, {keys} level keys")
        out.append({"check": "the sound record matches the music clips in the XML", "ok": not wrong,
                    "detail": f"music as {mus['mode']}, {mus['keys']} keys" if not wrong else "; ".join(wrong[:4])})
    col = doc.get("colour")
    if isinstance(col, dict) and col.get("grades"):
        bad = [g["cube"] for g in col["grades"] if not (pkg / g["cube"]).is_file() or sha256(pkg / g["cube"]) != g["sha256"]]
        out.append({"check": "every grade file is the one recorded", "ok": not bad, "detail": "all there" if not bad else ", ".join(bad)})
    return out


def _checks2(doc: dict, pkg: Path) -> list[dict]:
    """What only a luigi.handoff/2 manifest carries: the package id, each element's mode, and the recipes; and that
    the manifest agrees with itself (modes with levels and kinds, the counts and the rendered-only list with the
    elements, the elements with the clips in the XML). This catches an edit that leaves the rest as it was. It does
    not make the manifest tamper-evident: someone who rewrites it consistently is caught only by the sha256 of
    handoff.json that the render job keeps beside the package (`manifest_sha256` in its own handoff.json)."""
    out = []
    want = package_id(doc.get("name"), doc.get("revision"), doc.get("files") or [])
    out.append({"check": "package id matches the files it names", "ok": doc.get("package_id") == want, "detail": f"{doc.get('package_id')} (from the files: {want})"})
    els, recipes = doc.get("elements") or [], doc.get("recipes")
    def by_eye(e):  # the one element no table operation can prove: the native caption track (see with_modes)
        return e.get("kind") == "captions" and e.get("mode") == "native" and bool(e.get("proof"))
    bad = [e.get("id") for e in els if e.get("mode") not in MODES or not isinstance(e.get("relies_on"), list) or not all(isinstance(x, str) for x in e["relies_on"])
           or (not e["relies_on"] and not by_eye(e))]
    out.append({"check": "every element has a mode and says what it relies on", "ok": not bad, "detail": f"{len(els)} elements" + (f"; not so: {bad[:6]}" if bad else "")})
    clash = [e.get("id") for e in els if e.get("mode") in MODES and
             ((e.get("level") in ("rendered", "template") or e.get("kind") in RENDERED_KINDS) != (e["mode"] != "native")
              or (e.get("level") == "template") != (e["mode"] == "template"))]
    out.append({"check": "each mode agrees with the element's level and kind", "ok": not clash,
                "detail": "all agree" if not clash else f"a rendered kind or level with a native mode, or the reverse: {clash[:6]}"})
    recount = {m: sum(1 for e in els if e.get("mode") == m) for m in MODES}
    out.append({"check": "the mode counts match the elements", "ok": doc.get("modes") == recount, "detail": f"{doc.get('modes')} (counted: {recount})"})
    out.append({"check": "the rendered-only list matches the elements", "ok": doc.get("rendered_only") == rendered_only(doc),
                "detail": f"{len(doc.get('rendered_only') or []) if isinstance(doc.get('rendered_only'), list) else 'no'} listed, {len(rendered_only(doc))} rendered elements"})
    # the elements against the XML each sequence opens with: an element taken out of the manifest is still a clip there
    short = []
    for s in doc["sequences"]:
        rel = next((v.get("originals") for v in s["xml"].values() if isinstance(v.get("originals"), str)), None)
        if rel is None or not (pkg / rel).is_file():
            continue
        try:
            back = X.read((pkg / rel).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001, S112  an unreadable XML is reported by the XML checks
            continue
        clips, trans = len(back["clips"]), len(back.get("transitions") or [])
        native_t = sum(1 for e in els if e.get("aspect") == s.get("aspect") and e.get("kind") == "transition" and e.get("mode") == "native")
        # a native transition (B7.3) is a transitionitem, not a clip; a title template (B7.2) is placed by the bridge, not the XML
        have = sum(1 for e in els if e.get("aspect") == s.get("aspect") and e.get("tl") and e.get("mode") != "template") - native_t
        tracks = sum(1 for e in els if e.get("aspect") == s.get("aspect") and e.get("kind") == "captions")
        if have != clips or tracks != 1 or native_t != trans:
            short.append(f"{s.get('aspect')}: {have} elements for {clips} clips, {native_t} native transitions for {trans} in the XML, {tracks} caption track")
    out.append({"check": "every clip in the XML has its element", "ok": not short, "detail": "all there" if not short else "; ".join(short)})
    out += _checks_sound_colour(doc, pkg)
    tpl = [e for e in els if e.get("mode") == "template"]
    if tpl:  # B7.2: each template element names its template file, which is in the package and is the file its rows were proven on
        bad = []
        for e in tpl:
            t, fill = e.get("template"), e.get("fill")
            rel = t.get("mogrt") if isinstance(t, dict) else None
            if not (isinstance(rel, str) and isinstance(t.get("sha256"), str) and (pkg / rel).is_file() and sha256(pkg / rel) == t["sha256"]):
                bad.append(f"{e.get('id')}: template file missing or changed")
            elif not (isinstance(fill, dict) and isinstance(fill.get("set"), list) and fill.get("template", {}).get("sha256") == t["sha256"]
                      and isinstance(e.get("fonts"), list) and e["fonts"]):
                bad.append(f"{e.get('id')}: no fill plan for this template, or no font named")
            elif not (isinstance(t.get("text_control"), str) and isinstance((e.get("definition") or {}).get("text"), str)):
                bad.append(f"{e.get('id')}: the template names no text control, or the element has no definition.text")
            elif not any(r.get("id") == e.get("reference") and r.get("mode") == "rendered" and r.get("template_element") == e.get("id") for r in els):
                bad.append(f"{e.get('id')}: its rendered reference {e.get('reference')!r} is not an element that names it back")
        out.append({"check": "every template element has its template file and fill plan", "ok": not bad, "detail": f"{len(tpl)} template elements" + (f"; {bad[:4]}" if bad else "")})
    if not isinstance(recipes, dict):
        out.append({"check": "recipes present", "ok": False, "detail": "no recipes object"})
        return out
    changed = sorted(k for k, r in recipes.items() if not recipe_ok(r))
    out.append({"check": "every recipe unchanged (its own sha256)", "ok": not changed, "detail": f"{len(recipes)} recipes" + (f"; changed: {changed[:5]}" if changed else "")})
    loose = [e.get("id") for e in els if e.get("mode") == "rendered" and ((e.get("regen") is None and not e.get("regen_why")) or (e.get("regen") is not None and e["regen"] not in recipes))]
    out.append({"check": "every rendered element has a recipe, or says why it has none", "ok": not loose,
                "detail": f"{sum(1 for e in els if e.get('mode') == 'rendered')} rendered elements" + (f"; not so: {loose[:6]}" if loose else "")})
    wrong = sorted(k for k, r in recipes.items() if isinstance(r, dict) and r.get("output") not in {f["path"] for f in doc.get("files") or []})
    out.append({"check": "every recipe's output is a file of the package", "ok": not wrong, "detail": "all there" if not wrong else f"not in the package: {wrong[:5]}"})
    return out


def preflight(pkg: str | os.PathLike, *, app_version: str | None = None, build: str | None = None, os_name: str | None = None,
              tables: str | os.PathLike | None = None, font_search: list[Path] | None = None, apps: dict | None = None, need_modes: bool = False) -> dict:
    """Before the package is opened on this machine: is the Premiere here a version its elements were proven on, are
    the fonts a native template needs installed, is After Effects needed and there, is any media missing.

    The app version is the one given, else the one installed here (read from disk; nothing is launched). `apps`
    replaces what is installed (for tests): {"premiere": [...], "aftereffects": [...]}.

    A luigi.handoff/1 manifest says nothing about modes, so there is nothing to hold against the tested list: it
    passes with a warning. With `need_modes` (the caller is about to rely on a native-graphics claim) it fails.

    Returns {"ok", "checks", "warnings", "app", "modes", "fallback": [element ids not proven here], "rendered_only"}."""
    from .adobe import apps as APPS
    from .adobe import capability as C

    pkg = Path(pkg)
    rep = verify(pkg, deep=False, font_search=font_search)
    def about_media(c):
        return c["check"].startswith(("every file", "xml ", "every element's source range", "relink pairs"))
    media = [c["check"] + (f" ({c['detail']})" if c.get("detail") else "") for c in rep["checks"] if not c["ok"] and about_media(c)]
    other = [c["check"] for c in rep["checks"] if not c["ok"] and not about_media(c)]
    checks = [{"check": "no media missing or changed (sizes)", "ok": not media, "detail": "; ".join(media)[:300] or "all files present"},
              {"check": "the manifest checks out (luigi package verify)", "ok": not other, "detail": "; ".join(other)[:300] or "format, id, modes and recipes"}]
    warnings = list(rep["warnings"])
    if not (pkg / "handoff.json").is_file() or any(c["check"] == "handoff.json well formed" for c in rep["checks"]):
        return {"ok": False, "checks": rep["checks"] if (pkg / "handoff.json").is_file() else checks, "warnings": warnings, "app": None, "modes": {}, "fallback": [],
                "rendered_only": []}
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    found = (apps or {}).get("premiere") if apps is not None else APPS.installed("premiere")
    osn = os_name or C.os_name()
    if app_version:
        app = {"app": "premiere", "version": str(app_version), "build": None if build in (None, "") else str(build), "os": osn, "source": "given"}
    elif len(found or []) == 1:
        app = {**{k: found[0][k] for k in ("app", "version", "build")}, "os": osn, "source": "installed here"}
    else:
        app = None
    checks.append({"check": "Premiere Pro version known", "ok": app is not None,
                   "detail": f"{app['version']} build {app['build']} on {app['os']} ({app['source']})" if app else
                   (f"{len(found)} versions installed here: say which with --app-version and --build" if found else "none found here: say which with --app-version and --build")})
    els = doc.get("elements") or []
    if doc.get("format") != SCHEMA2:
        warnings.append("a luigi.handoff/1 package: it says nothing about modes or tested versions, so only files and fonts were checked")
        if need_modes:
            checks.append({"check": "the manifest states modes (luigi.handoff/2)", "ok": False, "detail": f"{doc.get('format')}: nothing in it can be held against the tested list"})
        return {"ok": all(c["ok"] for c in checks), "checks": checks, "warnings": warnings, "app": app, "modes": {}, "fallback": [], "rendered_only": []}
    def ops_of(e):  # verify has already failed a relies_on that is not a list of names; here it must not raise
        r = e.get("relies_on")
        return [x if isinstance(x, str) else f"not an operation name: {str(x)[:40]}" for x in r] if isinstance(r, list) else ["relies_on is not a list"]
    def tpl_of(e):  # a template operation is proven per template file
        t = e.get("template")
        return t.get("sha256") if isinstance(t, dict) and isinstance(t.get("sha256"), str) else None
    fallback, needed = [], sorted({op for e in els for op in ops_of(e)})
    if app:
        def unproven(e):
            return {op for op in ops_of(e) if op not in C.OPERATIONS or not C.tested(op, app="premiere", version=app["version"], build=app["build"], os=app["os"],
                                                                                    template=tpl_of(e), folder=tables)}
        per = {e["id"]: unproven(e) for e in els}
        missing = set().union(*per.values()) if per else set()
        fallback = [i for i, m in per.items() if m]
        checks.append({"check": "every operation the package relies on is tested on this Premiere version", "ok": not missing,
                       "detail": f"{len(needed)} operations: {', '.join(needed) or 'none'}" + (f"; not on the tested list for {app['version']} build {app['build']} on {app['os']}: {', '.join(sorted(missing))} "
                                                                                              f"({len(fallback)} elements rely on them)" if missing else "")})
    # fonts: a native template sets live type, so its font must be here (a failure, not a warning: the element falls back
    # to its rendered reference); a rendered layer has its type in the pixels
    need_fonts = sorted({f for e in els if e.get("mode") in ("template", "ae_comp") and isinstance(e.get("fonts"), list) for f in e["fonts"] if isinstance(f, str)})
    absent = [f for f in need_fonts if not font_installed(f, font_search)]
    fallback += [e["id"] for e in els if e.get("mode") in ("template", "ae_comp") and isinstance(e.get("fonts"), list) and set(e["fonts"]) & set(absent) and e["id"] not in fallback]
    checks.append({"check": "fonts needed by template elements are installed", "ok": not absent,
                   "detail": (f"{len(need_fonts)} needed" if need_fonts else "no template elements: none needed") + (f"; not installed: {absent}" if absent else "")
                   + ("; the package carries " + ", ".join(sorted(p.name for p in (pkg / "fonts").glob("*.[ot]tf"))) + " in fonts/" if absent and (pkg / "fonts").is_dir() else "")})
    ae_for = [e["id"] for e in els if e.get("mode") == "ae_comp"]
    ae = (apps or {}).get("aftereffects") if apps is not None else APPS.installed("aftereffects")
    checks.append({"check": "After Effects", "ok": not ae_for or bool(ae),
                   "detail": "not needed by this package" if not ae_for else f"needed by {len(ae_for)} elements; " + (f"installed: {ae[0]['version']}" if ae else "not found here")})
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "warnings": warnings, "app": app, "modes": doc.get("modes") or {}, "fallback": fallback,
            "rendered_only": rendered_only(doc)}


def _fps(doc: dict) -> float:
    from fractions import Fraction

    return float(Fraction(doc["rate"]))
