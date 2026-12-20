"""One regenerated clip put in place of the old one in the open Premiere project (B7.7), and nothing else changed.

    r = swap(pkg, revision_dir, project="/path/ad.prproj", send=lambda code: bridge.jsx(code))

The rules, each checked before anything is sent that changes the project:
- the revision is read with regen_element.read_revision (made from this package, recipes intact, the new file inside
  the revision folder with its recorded sha256 and size), and the package's handoff.json is the one it was made from;
- the capability row `bridge.clip.replace_media` is a pass on a recorded table for this Premiere's own version, build
  and OS; until then the swap is refused and `manual_steps` says how to do it by hand (Replace Footage);
- `project` is the active project (a fail-closed read of the open list), and every script after that carries the
  guard that throws unless it still is (probe.guard_js): nothing can change the active project in between;
- the clips to change are found in Luigi's own sequences (refused if one of their names repeats) by the element's
  clip name and its exact media path: the package file, or the file an earlier revision swapped in. Every clip in the
  project that plays that file must be one of them, because Premiere changes the media of the project item, which
  every use of it shares. Anything else playing it, and the swap is refused;
- every clip in every sequence is read before and after (`SNAPSHOT`), each known by its sequence's place; after the
  swap, exactly the target clips may differ, and only in their media path, from the old file to the new one;
- only then is the project saved (its own save, guarded). Nothing is closed or quit; no other project is saved. A
  check that fails puts the media back (guarded) and reads every clip again; the project is left unsaved, and the
  result says whether everything reads as before.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import bridge as B
from . import jsx as J
from . import probe as PR

ROW = "bridge.clip.replace_media"

# every clip of every sequence in the project, with what the swap must leave alone (reads only). Sequences are kept
# in Premiere's order, so a clip is known by its sequence's place as well as its name.
SNAPSHOT = J.SHIM + r"""
var out={sequences:[],error:null};
try{for(var q=0;q<app.project.sequences.numSequences;q++){var s=app.project.sequences[q];var seq={index:q,name:s.name,clips:[]};
 var kinds=[['video',s.videoTracks],['audio',s.audioTracks]];
 for(var g=0;g<2;g++){var trs=kinds[g][1];for(var t=0;t<trs.numTracks;t++){var tr=trs[t];for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];var mp=null;
  try{mp=k.projectItem?_p(k.projectItem.getMediaPath()):null;}catch(e){mp=null;}
  seq.clips.push({kind:kinds[g][0],track:t,index:c,name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),
   inPoint:Number(k.inPoint.ticks),outPoint:Number(k.outPoint.ticks),path:mp});}}}
 out.sequences.push(seq);}}catch(e){out.error=String(e);}
_j(out);"""

# the one project item that plays `old`, its media changed to `new` (Premiere's Replace Footage). No SHIM here: it
# is sent through probe._fill, which puts the SHIM in front once its @old@ and @new@ are filled.
REPLACE = r"""
var old=@old@,nw=@new@,hits=[],out={found:0,changed:null,path:null,error:null};
function walk(b){for(var i=0;i<b.children.numItems;i++){var it=b.children[i];
 if(it.type===2){walk(it);}else{var mp=null;try{mp=_p(it.getMediaPath());}catch(e){}if(mp===old)hits.push(it);}}}
try{walk(app.project.rootItem);out.found=hits.length;
 if(hits.length===1){out.changed=hits[0].changeMediaPath(nw,true);out.path=_p(hits[0].getMediaPath());}}catch(e){out.error=String(e);}
_j(out);"""
REPLACE_FLAG = "changeMediaPath(nw,true)"  # the same call the probe row proves (it runs this very script)


class Refused(RuntimeError):
    """Nothing in the project was changed."""


def manual_steps(old_rel: str, new_file: Path, clips: list[str]) -> list[str]:
    return [f"In Premiere's Project panel, find the clip of {Path(old_rel).name} (from the package's {Path(old_rel).parent}/ folder, or the file a "
            "revision put in its place).",
            f"Right-click it, choose Replace Footage..., and pick {new_file}.",
            "Every use of that clip changes with it; in Luigi's sequences that is: " + (", ".join(clips) or "no clip found by name") + ".",
            "Save the project. Luigi has not touched it."]


def same(a, b) -> bool:
    return isinstance(a, str) and isinstance(b, str) and bool(a) and bool(b) and PR.norm(a) == PR.norm(b)


def clips_of(snap: dict) -> list[dict]:
    return [dict(c, seq=s["name"], seq_index=s.get("index", i)) for i, s in enumerate(snap.get("sequences") or []) for c in s.get("clips") or []]


def targets(snap: dict, seq_names: list[str], clip_names: list[str], olds: list[str]) -> tuple[list[dict], list[dict], str | None]:
    """(target clips, other clips that play the same file, the file's path as Premiere has it). Targets: in Luigi's
    sequences, named as the element's clips, playing exactly one of `olds` (the package file where it sits now, or
    the file an earlier revision swapped in); they must all play the same one."""
    hit = [c for c in clips_of(snap) if c["seq"] in seq_names and c["name"] in clip_names and any(same(c.get("path"), o) for o in olds)]
    paths = sorted({PR.norm(c["path"]) for c in hit})
    if len(paths) != 1:
        return hit, [], None
    old = hit[0]["path"]
    other = [c for c in clips_of(snap) if same(c.get("path"), old) and c not in hit]
    return hit, other, old


def _key(c: dict) -> tuple:
    return (c["seq_index"], c["kind"], c["track"], c["index"])


def compare(before: dict, after: dict, hit: list[dict], old: str | None, new: str | None) -> list[str]:
    """What changed beyond the swap: [] when only the target clips changed, and only from `old` to `new` (with no
    targets: [] when nothing changed at all)."""
    b, a = {_key(c): c for c in clips_of(before)}, {_key(c): c for c in clips_of(after)}
    want = {_key(c) for c in hit}
    out = []
    if set(b) != set(a):
        out.append(f"clips came or went: {sorted(set(b) ^ set(a))[:6]}")
    for k in sorted(set(b) & set(a)):
        x, y = b[k], a[k]
        if k in want:
            if not same(y.get("path"), new):
                out.append(f"{k}: plays {y.get('path')}, meant {new}")
            if {f: x[f] for f in x if f != "path"} != {f: y[f] for f in y if f != "path"}:
                out.append(f"{k}: times or name changed: {({f: (x[f], y.get(f)) for f in x if x[f] != y.get(f) and f != 'path'})}")
        elif {f: v for f, v in x.items() if f != "path"} != {f: v for f, v in y.items() if f != "path"} or not (x.get("path") == y.get("path") or same(x.get("path"), y.get("path"))):
            out.append(f"{k} ({x.get('name')}) changed: {({f: (x[f], y.get(f)) for f in x if x[f] != y.get(f)})}")
    names_b, names_a = [s["name"] for s in before.get("sequences") or []], [s["name"] for s in after.get("sequences") or []]
    if names_b != names_a:
        out.append(f"sequences changed: {names_b} -> {names_a}")
    return out


def _fold(path, old: str | None, new: str | None):
    return "<the swapped file>" if any(same(path, x) for x in (old, new) if x) else path


def rich_check(ins_b, ins_a, items_b, items_a, old: str | None, new: str | None) -> list[str]:
    """reexport's before and after check (B7.6): every sequence's size, tracks, markers and clips (times, media,
    levels, scale, position, on/off, offline, proxy) and every project item's media, colour space and proxy, the
    same before and after, once the swapped file's path, old or new, is folded to one placeholder. [] when it holds."""
    from . import reexport as RX

    if not all(isinstance(x, dict) for x in (ins_b, ins_a)) or not all(isinstance(x, list) for x in (items_b, items_a)):
        return ["Premiere's sequences or project items could not be read for the before and after check"]

    def fold_seqs(ins):
        return {"sequences": [dict(s, video=[dict(c, media=_fold(c.get("media"), old, new)) for c in s.get("video") or []],
                                   audio=[dict(c, media=_fold(c.get("media"), old, new)) for c in s.get("audio") or []]) for s in ins.get("sequences") or []]}

    def fold_items(items):
        return [dict(x, media=_fold(x.get("media"), old, new)) for x in items]
    u = RX.untouched(fold_seqs(ins_b), fold_seqs(ins_a), [], fold_items(items_b), fold_items(items_a))
    return [] if u["ok"] else [f"reexport's check: sequences changed {u['changed']}, gone {u['gone']}, items changed {u['items_changed']}"[:300]]


def _reads(send, guard: str) -> tuple:
    from . import reexport as RX

    snap = send(guard + SNAPSHOT)
    ins = send(guard + J.INSPECT)
    items = send(guard + RX.ITEMS)
    return snap, ins, items.get("items") if isinstance(items, dict) else None


def os_name() -> str:
    return "win" if sys.platform.startswith("win") else "mac"


def _passing(folder) -> list[dict]:
    from . import capability as CAPS

    return [d for d in CAPS.all_tables(folder) if d.get("app") == "premiere" and ((d.get("operations") or {}).get(ROW) or {}).get("status") == "pass"]


def proven(folder=None) -> bool:
    """The first gate, before anything is sent: is the row a pass on any recorded Premiere table."""
    return bool(_passing(folder))


def proven_for(version, build, os_: str, folder=None) -> bool:
    """Is the row a pass on the table of exactly this Premiere version, build and OS. A version or build that is
    missing or not text proves nothing."""
    if not isinstance(version, str) or not version.strip() or not isinstance(build, (str, int)) or isinstance(build, bool) or not str(build).strip():
        return False
    return any(str(d.get("version")) == version and str(d.get("build")) == str(build) and d.get("os") == os_ for d in _passing(folder))


def other_files(pkg: Path, doc: dict, ch: dict, this: int) -> list[str]:
    """The files the other revisions made for the same recipe in the same aspect, earlier or later: the project may
    play one of them (a second swap of the same element, or a swap back to an earlier revision)."""
    from .. import regen_element as RE

    out = []
    d0 = RE.revisions_dir(pkg)
    nums = sorted(int(p.name[1:]) for p in d0.iterdir() if p.name[:1] == "r" and p.name[1:].isdigit()) if d0.is_dir() else []
    for n in nums:
        d = d0 / f"r{n}"
        if n == this or not (d / "revision.json").is_file():
            continue
        try:
            rec = RE.read_revision(d, doc)
        except RE.Refused:
            continue
        out += [str(d / c["file"]) for c in rec["changes"] if c.get("recipe_key") == ch.get("recipe_key") and c.get("aspect") == ch.get("aspect")]
    return out


def swap(pkg, revision, *, project: str, send, folder=None, change: int = 0) -> dict:
    """Swap revision `revision`'s clip (its `change`th change) into `project`. Returns {ok, steps, saved, reverted,
    detail}; raises Refused before anything is changed."""
    from .. import regen_element as RE

    pkg, rdir = Path(pkg).resolve(), Path(revision).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    if not rdir.parent == RE.revisions_dir(pkg).resolve():
        raise Refused(f"{rdir} is not a revision folder of this package ({RE.revisions_dir(pkg)})")
    try:
        rec = RE.read_revision(rdir, doc)  # its own record, this package's, recipes intact, files inside it as recorded
    except RE.Refused as e:
        raise Refused(f"{e}: nothing was sent") from e
    if rec.get("manifest_sha256") != RE.sha256(pkg / "handoff.json"):
        raise Refused(f"the package's handoff.json changed since revision r{rec.get('revision')} was made: nothing was sent")
    ch = rec["changes"][change]
    new = str(rdir / ch["file"])
    clips = sorted({e.get("name") for e in doc.get("elements") or [] if e.get("id") in ch["elements"] and e.get("aspect") == ch["aspect"] and e.get("name")})
    if not proven(folder):
        raise Refused(f"no recorded Premiere proves {ROW} (luigi premiere capabilities): the swap is not sent. By hand:\n  " + "\n  ".join(manual_steps(ch["replaces"], Path(new), clips)))
    try:
        app = send(PR.APP)  # reads only: which Premiere this is, to match its own table
    except B.BridgeTimeout:
        raise
    except (B.BridgeError, B.BridgeUnavailable) as e:
        raise Refused(f"Premiere would not say its version ({str(e)[:120]}): the swap is not sent") from e
    ver, build = (app.get("version"), app.get("build")) if isinstance(app, dict) else (None, None)
    if not isinstance(ver, str) or not ver.strip():
        raise Refused(f"Premiere's version could not be read ({str(app)[:120]}): the swap is not sent")
    if not proven_for(ver, build, os_name(), folder):
        raise Refused(f"{ROW} is not recorded for this Premiere ({ver} build {build}, {os_name()}): the swap is not sent. Probe this version first, or by hand:\n  "
                      + "\n  ".join(manual_steps(ch["replaces"], Path(new), clips)))
    seqs = [s["name"] + suffix for s in doc["sequences"] if s.get("aspect") == ch["aspect"] for suffix in ("", "_conformed")]
    listed, active, why = PR.read_open(send(PR.OPEN))
    if why:
        raise Refused(f"{why}: nothing was sent")
    if not active or PR.norm(active) != PR.norm(project):
        raise Refused(f"the active project is {active or 'none'}, not {project}: nothing was sent")
    guard = PR.guard_js(active)
    olds = [str(pkg / ch["replaces"])] + other_files(pkg, doc, ch, int(rec["revision"]))
    r = apply(send, guard, seqs, clips, olds, new)
    if not r["ok"]:
        back = "the media was put back and every clip reads as before" if r.get("reverted") else \
            "putting the media back did not hold: look at the project in Premiere before saving it"
        return dict(r, saved=False, detail=f"the project was left unsaved; {back}")
    sv = send(guard + J.SAVE)
    saved = bool(isinstance(sv, dict) and sv.get("ok") is not False and PR.norm(sv.get("path") or "") == PR.norm(project))
    r["steps"].append({"step": "save", "ok": saved})
    return dict(r, ok=saved, saved=saved, detail=f"{', '.join(clips)} now play {Path(new).name}")


def apply(send, guard: str, seqs: list[str], clips: list[str], olds, new: str) -> dict:
    """The swap itself, after the caller has confirmed the project (`guard` in front of every script): read every
    clip, refuse unless exactly the targets play the file, replace the media, read again and compare. On a failed
    check the media is put back (guarded) and every clip read again. Saves nothing. {ok, steps, hit, reverted};
    Refused before anything is changed. The probe row bridge.clip.replace_media runs this."""
    olds = [olds] if isinstance(olds, str) else list(olds)
    steps = []
    before, ins_b, items_b = _reads(send, guard)
    if not isinstance(ins_b, dict) or not isinstance(items_b, list) or (ins_b.get("sequences") and not items_b):
        raise Refused("Premiere's sequences or project items could not be read before the swap: nothing was changed")
    if not isinstance(before, dict) or before.get("error"):
        raise Refused(f"the clips could not be read ({(before or {}).get('error') if isinstance(before, dict) else before}): nothing was changed")
    names = [s.get("name") for s in before.get("sequences") or []]
    twice = sorted({n for n in names if n in seqs and names.count(n) > 1})
    if twice:
        raise Refused(f"the project has more than one sequence named {twice}: Luigi cannot tell which is its own. Nothing was changed")
    hit, other, old = targets(before, seqs, clips, olds)
    if not hit:
        raise Refused(f"no clip named {clips} in {seqs} plays {Path(olds[0]).name} or a revision of it: nothing was changed "
                      "(is the project opened from the package where it sits now?)")
    if old is None:
        raise Refused(f"the clips named {clips} play different files ({sorted({c['path'] for c in hit})[:3]}): nothing was changed")
    if other:
        raise Refused(f"{len(other)} other clip(s) play {Path(old).name} too ({[(c['seq'], c['name']) for c in other][:4]}); Premiere would change them with it: nothing was changed")
    if same(old, new):
        raise Refused(f"the clips already play {Path(new).name}: nothing was changed")
    steps.append({"step": "read before", "ok": True, "detail": f"{len(hit)} clip(s) to change in {sorted({c['seq'] for c in hit})}"})
    r = send(guard + PR._fill(REPLACE, old=old, new=new))
    ok = isinstance(r, dict) and r.get("found") == 1 and r.get("changed") is not False and not r.get("error") and same(r.get("path"), new)
    steps.append({"step": "replace media", "ok": ok, "detail": str(r)[:200]})
    after, ins_a, items_a = _reads(send, guard)
    diff = compare(before, after, hit, old, new) if isinstance(after, dict) and not after.get("error") else [f"the clips could not be read after ({str(after)[:120]})"]
    diff += rich_check(ins_b, ins_a, items_b, items_a, old, r.get("path") if isinstance(r, dict) and isinstance(r.get("path"), str) else new)
    steps.append({"step": "everything else untouched", "ok": not diff, "detail": "; ".join(diff)[:400] or f"only {len(hit)} clip(s) changed, to {Path(new).name}"})
    if ok and not diff:
        return {"ok": True, "steps": steps, "hit": hit, "reverted": None}
    reverted = None
    now = r.get("path") if isinstance(r, dict) and isinstance(r.get("path"), str) and not same(r.get("path"), old) else None
    if now is None and isinstance(after, dict):  # the script said nothing useful: what the clips play now decides
        keys = {_key(c) for c in hit}
        moved = sorted({c["path"] for c in clips_of(after) if _key(c) in keys and isinstance(c.get("path"), str) and c["path"] and not same(c["path"], old)})
        now = moved[0] if len(moved) == 1 else None
    if now:  # the item moved to another file: send it back to the one it played
        b2 = send(guard + PR._fill(REPLACE, old=now, new=old))
        again, ins_c, items_c = _reads(send, guard)
        left = compare(before, again, [], None, None) if isinstance(again, dict) and not again.get("error") else [f"the clips could not be read ({str(again)[:120]})"]
        left += rich_check(ins_b, ins_c, items_b, items_c, None, None)
        reverted = not left and isinstance(b2, dict) and not b2.get("error")
        steps.append({"step": "media put back", "ok": reverted, "detail": "; ".join(left)[:300] or "every clip reads as before"})
    else:
        left = compare(before, after, [], None, None) if isinstance(after, dict) and not after.get("error") else ["unknown"]
        left += rich_check(ins_b, ins_a, items_b, items_a, None, None)
        reverted = not left
    return {"ok": False, "steps": steps, "hit": hit, "reverted": reverted}


def run_live(pkg, revision, project: str, timeout: float = 60, change: int = 0) -> dict:
    """The swap through the Luigi bridge (the CLI's path); a timeout stops it with nothing more sent."""
    if not B.available():
        raise Refused("Premiere with the Luigi bridge is not running here: nothing was sent")
    return swap(pkg, revision, project=project, send=lambda code: B.jsx(code, timeout=timeout), change=change)
