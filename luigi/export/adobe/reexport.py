"""Re-export into an editor's project (B7.6): a newer package's sequences are added beside the ones already there,
for example `t_9x16_r8` beside `t_9x16_r7`, and a change list by element id says what differs between the two.

Rules (B7 plan, sections 3 and 5):
    - The editor's project is changed only by adding: new sequences from the new package's XML, their caption tracks,
      and the colour-space override and proxy on the new package's own media. Nothing existing is renamed, moved,
      trimmed, relinked, removed, re-levelled or closed, and nothing is saved: saving is the editor's act.
    - The project must already be open in Premiere and be the active project, at the path the caller names. Luigi
      does not open, close or create it. Every script sent carries a check, run inside Premiere in the same
      evaluation, that the active project is still that one.
    - A sequence name already in the project is refused, never replaced: re-exporting the same revision twice adds nothing.
    - The XML Premiere imports is a copy written under Luigi's own work folder (renamed and re-based); the package
      itself is never changed.
    - Before and after, every sequence already in the project is read; the report says whether each is exactly as it
      was (`untouched`).

    p = plan(new_pkg, existing_names, project, work)       # pure: what would be added
    problems = check(p, existing_names)                      # pure: empty, or why it may not run
    prepare(p, previous_pkg)                                 # the renamed XMLs and the change list, in `work`
    rep = apply(p)                                           # in Premiere, through the bridge
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .. import changes as CH
from .. import fcp7 as X
from . import bridge as B
from . import jsx as J

STEP_OPS = ("import_xml", "caption_track", "colour_space", "attach_proxy")   # everything a re-export may send: each only adds


class Refused(RuntimeError):
    """The re-export will not run: nothing was sent to Premiere that changes anything."""


def norm(p) -> str:
    return str(p or "").replace("\\", "/")


def suffix(doc: dict) -> str:
    """`_r<revision>`, or the package id's hash when the package names no revision."""
    rev = doc.get("revision")
    if isinstance(rev, int) and not isinstance(rev, bool) and rev >= 0:
        return f"_r{rev}"
    pid = str(doc.get("package_id") or "")
    return "_" + (pid.rsplit("_", 1)[-1] if pid else "new")


def plan(new_pkg: str | os.PathLike, existing: list[str], project: str, work: str | os.PathLike, aspects: list[str] | None = None,
         root: str | None = None, variant: str = "originals", captions: bool = True, proxies: bool = True) -> dict:
    """What a re-export of `new_pkg` into `project` adds (pure: reads the package's manifest only). `existing` is the
    names of the sequences already in the project."""
    pkg = Path(new_pkg).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    work = Path(work).expanduser()
    tag = suffix(doc)
    seqs, steps = [], []
    for s in doc["sequences"]:
        if aspects and s["aspect"] not in aspects:
            continue
        rn = root or next((k for k, v in s["roots"].items() if Path(v).expanduser().resolve() == pkg), next(iter(s["roots"])))
        old_name = s["name"] + ("" if variant == "originals" else "_conformed")
        name = old_name + tag
        xml = work / "xml" / f"{name}.xml"
        seqs.append({"aspect": s["aspect"], "name": name, "from": old_name, "package_xml": s["xml"][rn][variant], "root": s["roots"][rn], "xml": str(xml)})
        steps.append({"op": "import_xml", "xml": str(xml), "sequence": name})
        if captions and s.get("captions_srt"):
            steps.append({"op": "caption_track", "sequence": name, "srt": str(pkg / s["captions_srt"])})
    for a in doc["assets"]:
        if a.get("hdr"):
            steps.append({"op": "colour_space", "media": str(pkg / a["file"]), "space": "Rec. 709"})
    if proxies:
        for a in doc["assets"]:
            if a.get("proxy"):
                steps.append({"op": "attach_proxy", "media": str(pkg / a["file"]), "proxy": str(pkg / a["proxy"])})
    return {"project": norm(project), "package": str(pkg), "package_id": doc.get("package_id"), "revision": doc.get("revision"), "work": str(work),
            "sequences": seqs, "adds": [x["name"] for x in seqs], "steps": steps, "existing": list(existing)}


def check(p: dict, existing: list[str]) -> list[str]:
    """Why the plan may not run (empty when it may): a name it adds is already in the project; a step that is not one
    of the adding steps; a step aimed at a sequence the plan did not add; media outside the new package; an XML to
    import that is not Luigi's own copy in the work folder."""
    bad = []
    adds = list(p.get("adds") or [])
    clash = sorted(set(adds) & set(existing))
    if clash:
        bad.append(f"already in the project: {', '.join(clash)}. A re-export adds sequences and never replaces one; this revision is there already")
    if len(set(adds)) != len(adds):
        bad.append("the plan adds two sequences with one name")
    pkg = norm(Path(p["package"]).resolve()).rstrip("/") + "/"
    work = norm(Path(p["work"]).expanduser().resolve()).rstrip("/") + "/"
    for i, s in enumerate(p.get("steps") or []):
        op = s.get("op")
        if op not in STEP_OPS:
            bad.append(f"step {i + 1}: {op} is not one of the steps a re-export may send ({', '.join(STEP_OPS)})")
            continue
        if "sequence" in s and s["sequence"] not in adds:
            bad.append(f"step {i + 1}: {op} is aimed at {s['sequence']}, which this re-export does not add")
        if op == "import_xml" and not norm(Path(s["xml"]).expanduser().resolve()).startswith(work):
            bad.append(f"step {i + 1}: the XML to import is not Luigi's copy in the work folder")
        for k in ("media", "proxy", "srt"):
            if k in s and not norm(Path(s[k]).resolve()).startswith(pkg):
                bad.append(f"step {i + 1}: {op} names {k} outside the new package: it could reach media the project already uses")
    return bad


def renamed(text: str, old: str, new: str, root: str, pkg: Path) -> str:
    """The package XML with its sequence renamed and its media root re-based to where the package sits now."""
    head = text.find("<sequence")
    if head < 0:
        raise ValueError("the XML has no sequence")
    at = text.find("<name>", head)
    end = text.find("</name>", at)
    from xml.sax.saxutils import escape, unescape

    if at < 0 or end < 0 or unescape(text[at + 6:end]) != old:
        raise ValueError(f"the XML's sequence is not named {old}")
    text = text[:at + 6] + escape(new) + text[end:]
    a = X.fcp7_url(root.replace("\\", "/").rstrip("/") + "/")
    b = X.fcp7_url(str(pkg.resolve()).replace("\\", "/").rstrip("/") + "/")
    return text.replace(a, b)


def prepare(p: dict, previous: str | os.PathLike | None) -> dict:
    """Write the renamed XMLs and, with the previous package, the change list into the work folder. Returns the files."""
    pkg = Path(p["package"])
    out = {"xml": []}
    for s in p["sequences"]:
        x = Path(s["xml"])
        x.parent.mkdir(parents=True, exist_ok=True)
        x.write_text(renamed((pkg / s["package_xml"]).read_text(encoding="utf-8"), s["from"], s["name"], s["root"], pkg), encoding="utf-8")
        out["xml"].append(str(x))
    if previous is not None:
        rep = CH.of_packages(previous, pkg)
        stem = f"changes_{rep['from'].get('package_id') or 'previous'}_to_{rep['to'].get('package_id') or 'new'}"
        jp = Path(p["work"]) / f"{stem}.json"
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        (Path(p["work"]) / f"{stem}.txt").write_text(CH.text(rep), encoding="utf-8")
        out.update(changes=str(jp), counts=rep["counts"])
    return out


def guard(project: str) -> str:
    """ExtendScript that throws unless the active project is `project`: it runs in the same evaluation as the step."""
    return (f"if(!app.project||String(app.project.path).replace(/\\\\/g,'/')!=={J.lit(norm(project))})"
            "{throw new Error('LUIGI_NOT_THE_NAMED_PROJECT');}\n")


def caption_track(seq: str, srt: str) -> str:
    """J.caption_track, but the SRT's project item is found by its full path: an earlier package's SRT of the same
    file name is never the one used."""
    return J.SHIM + f"""
var s=_seq({J.lit(seq)});var err=null,made=false,item=null;var want={J.lit(norm(srt))};
app.project.importFiles([{J.lit(srt)}],true,app.project.rootItem,false);
var all=_items(app.project.rootItem,[]);for(var i=all.length-1;i>=0;i--){{var c=all[i];var mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}if(mp===want){{item=c;break;}}}}
try{{made=(s&&item)?s.createCaptionTrack(item,0):false;}}catch(e){{err=String(e);}}
_j({{sequence:s?s.name:null,item:item?item.name:null,made:!!made,error:err}});"""


# Every project item with its colour space and proxy, read only. Read before the import, its ids are the items the
# editor's project already held: the colour-space and proxy steps leave those alone, even when they are the same file
# (the package the project was first made from), and the read after proves it.
ITEMS = J.SHIM + """
var all=_items(app.project.rootItem,[]),out=[];
for(var i=0;i<all.length;i++){var c=all[i],mp='',cs=null,px=null;try{mp=_p(c.getMediaPath());}catch(e){}
 try{var x=c.getColorSpace();cs=x?x.name:null;}catch(e){cs=null;}try{px=c.hasProxy();}catch(e){px=null;}
 out.push({id:String(c.nodeId),media:mp,cs:cs,proxy:px});}
_j({items:out});"""


def _new_items_js(known: list[str]) -> str:
    """`_new(media)`: the project items of that file that were not in the project before the re-export."""
    return ("var _known={};(function(k){for(var i=0;i<k.length;i++)_known[k[i]]=1;})(" + J.lit(sorted(known)) + ");\n"
            "function _m(c){var mp='';try{mp=_p(c.getMediaPath());}catch(e){}return mp;}\n"
            "function _new(m){var a=_items(app.project.rootItem,[]),o=[];for(var i=0;i<a.length;i++){if(_known[String(a[i].nodeId)])continue;"
            "if(_m(a[i]).indexOf(m)>=0)o.push(a[i]);}return o;}\n")


def colour_space(media: str, space: str, known: list[str]) -> str:
    """J.colour_space on the new project items of that file only. The space is borrowed from an item of another file
    already in it (Premiere 27 takes a ColorSpace object, not a name): that item is read, never set."""
    return J.SHIM + _new_items_js(known) + f"""
function cs(x){{try{{var c=x.getColorSpace();return c?c.name:null;}}catch(e){{return String(e);}}}}
var hits=_new({J.lit(media)}),all=_items(app.project.rootItem,[]),ref=null,err=null,ok=null,before=[],after=[];
for(var i=0;i<hits.length;i++)before.push(cs(hits[i]));
if(hits.length){{try{{
 for(var i=0;i<all.length&&!ref;i++){{var c=all[i];if(!_m(c)||_m(c).indexOf({J.lit(media)})>=0)continue;if(cs(c)==={J.lit(space)})ref=c;}}
 if(!ref)err='no project item in '+{J.lit(space)}+' to borrow the colour space from';
 else{{var rc=ref.getColorSpace();ok=true;for(var i=0;i<hits.length;i++){{if(hits[i].isValidOverrideColorSpace(rc))ok=hits[i].setOverrideColorSpace(rc)&&ok;else{{ok=false;err='not a valid override';}}}}}}
}}catch(e){{err=String(e);ok=false;}}}}
for(var i=0;i<hits.length;i++)after.push(cs(hits[i]));
_j({{found:hits.length>0,items:hits.length,before:before,after:after,ok:ok,from:ref?ref.name:null,error:err}});"""


def attach_proxy(media: str, proxy: str, known: list[str]) -> str:
    """J.attach_proxy on the new project items of that file only."""
    return J.SHIM + _new_items_js(known) + f"""
var hits=_new({J.lit(media)}),n=0,ok=true,err=null;
for(var i=0;i<hits.length;i++){{var c=hits[i];try{{if(!c.hasProxy()){{ok=c.attachProxy({J.lit(proxy)},0)&&ok;}}n++;}}catch(e){{err=String(e);ok=false;}}}}
_j({{found:n>0,items:n,ok:n>0&&ok,has:n>0,error:err}});"""


def script(step: dict, known: list[str] | None = None) -> str:
    """The step's ExtendScript. `known`: the ids of the project items there before the re-export (ITEMS); the
    colour-space and proxy steps refuse to be made without it."""
    op = step["op"]
    if op == "import_xml":
        return J.import_files([step["xml"]])
    if op == "caption_track":
        return caption_track(step["sequence"], step["srt"])
    if op in ("colour_space", "attach_proxy") and known is None:
        raise Refused(f"{op} needs the project items that were there before, so it never reaches them")
    if op == "colour_space":
        return colour_space(norm(step["media"]), step["space"], known)
    if op == "attach_proxy":
        return attach_proxy(norm(step["media"]), step["proxy"], known)
    raise Refused(f"{op} is not a re-export step")


def _clips_of(s: dict) -> list:
    return [{k: c.get(k) for k in sorted(c)} for c in (s.get("video") or []) + (s.get("audio") or [])]


def untouched(before: dict, after: dict, adds: list[str], items_before: list | None = None, items_after: list | None = None) -> dict:
    """Every sequence that was in the project before, compared with itself after: clips (times, media, levels, scale,
    on/off), markers, size and track counts; and every project item that was there, its colour space and proxy. A
    sequence gone or changed, or an item changed or gone, is named."""
    a = {s["name"]: s for s in before.get("sequences") or []}
    b: dict = {}
    for s in after.get("sequences") or []:
        if s["name"] not in adds:
            b.setdefault(s["name"], []).append(s)
    changed, gone = [], []
    for name, s in a.items():
        cands = b.get(name) or []
        if not cands:
            gone.append(name)
            continue
        t = next((c for c in cands if c.get("id") == s.get("id")), cands[0])
        keys = ("w", "h", "timebase", "vtracks", "atracks", "markers", "end")
        if any(s.get(k) != t.get(k) for k in keys) or _clips_of(s) != _clips_of(t):
            changed.append(name)
    ib = {x["id"]: x for x in items_before or []}
    ia = {x["id"]: x for x in items_after or []}
    items = [f"{Path(x['media'] or x['id']).name} ({'gone' if k not in ia else 'colour space' if ia[k].get('cs') != x.get('cs') else 'proxy'})"
             for k, x in ib.items() if k not in ia or any(ia[k].get(f) != x.get(f) for f in ("cs", "proxy", "media"))]
    return {"ok": not changed and not gone and not items, "checked": len(a), "changed": changed, "gone": gone,
            "items_checked": len(ib), "items_changed": items}


def apply(p: dict, send=None) -> dict:
    """Run the plan in Premiere. Refused unless the active project is the one named and the plan checks out against
    what the project holds now. Returns the steps, the untouched check and the sequences now there."""
    send = send or (lambda code: B.jsx(code, timeout=120))
    st = send(J.PROJECTS)
    if not isinstance(st, dict) or norm(st.get("active")) != norm(p["project"]):
        raise Refused(f"the active Premiere project is {st.get('active') if isinstance(st, dict) else None}, not {p['project']}: open the editor's project "
                      "and make it the active one. Luigi opens, closes and saves nothing of an editor's")
    before = send(J.INSPECT)
    names = [s["name"] for s in before.get("sequences") or []]
    bad = check(p, names)
    if bad:
        raise Refused("; ".join(bad))
    got = send(guard(p["project"]) + ITEMS)
    items_before = got.get("items") if isinstance(got, dict) else None
    if not isinstance(items_before, list) or (names and not items_before) or any(not isinstance(x, dict) or not x.get("id") for x in items_before):
        # fail closed: with no list of the items already there, the colour-space and proxy steps could reach them
        raise Refused(f"Premiere's list of the project's items is {'empty' if items_before == [] else 'unreadable'} while the project holds "
                      f"{len(names)} sequences: nothing was sent")
    known = [x["id"] for x in items_before]
    done = []
    for s in p["steps"]:
        try:
            r = send(guard(p["project"]) + script(s, known))
        except B.BridgeError as e:  # the guard threw, or the step did: nothing after it is sent
            done.append({**s, "ok": False, "error": str(e)[:300]})
            break
        ok = bool(r.get("ok")) if s["op"] in ("import_xml", "attach_proxy", "colour_space") else bool(r.get("made"))
        if s["op"] == "import_xml":
            ok = ok and s["sequence"] in (r.get("sequences") or [])
        done.append({**s, "ok": ok, "result": r})
        if not ok:                  # a step that did not do its part stops the run: nothing after it is sent
            break
    after = send(J.INSPECT)
    items_after = (send(guard(p["project"]) + ITEMS) or {}).get("items") or []
    kept = untouched(before, after, p["adds"], items_before, items_after)
    there = [x["name"] for x in after.get("sequences") or []]
    return {"ok": all(d["ok"] for d in done) and len(done) == len(p["steps"]) and kept["ok"] and all(n in there for n in p["adds"]),
            "project": p["project"], "added": [n for n in p["adds"] if n in there], "steps": done, "untouched": kept, "saved": False,
            "note": "Luigi did not save the project: save it in Premiere to keep the new sequences"}


def existing_names(send=None) -> tuple[str | None, list[str]]:
    """(active project, its sequence names), read only."""
    send = send or (lambda code: B.jsx(code, timeout=60))
    st = send(J.PROJECTS)
    ins = send(J.INSPECT)
    return (st.get("active") if isinstance(st, dict) else None), [s["name"] for s in ins.get("sequences") or []]

