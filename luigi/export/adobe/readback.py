"""Reading a sequence back from Premiere by script (B7.6): the one read `luigi premiere return` and the re-export's
"nothing existing changed" check use, and the probe rows that prove it.

`SEQUENCE` reads one sequence and changes nothing: every clip's name, track, times (ticks), source range, media path,
on or off, clip speed, the names of its components (Motion, Opacity, Volume and any effect an editor added), Motion
Scale and Position, Opacity, Volume Level (one value or its keys), and, for a Motion Graphics template clip, its
text controls. It also reads each track's transitions and the sequence's ticks per frame.

A property is keyed only when it has keys. Premiere answers isTimeVarying() true for a Volume Level an FCP7 XML set to
one value, with no keys (the second probe of 14 Dec 2026: the project it saved held one value and no keyframes), so a
property with no keys is read as its one value whatever isTimeVarying() says. A read that threw part way (its keys or
its value) carries `error`, and the probe judge and `returns.py` treat that property as unread.

What the table must prove before a read is believed (data: return_rules.json):
    read.clip.times       times, source range, name, media and on/off, read back after a scripted trim and move
    read.clip.components  the component list and Motion, Opacity read by this script
    read.volume.level     a Volume Level read back by this script after it was changed (one value, and keys)

Those rows are probed by `run` below, in the probe's own scratch project. Until a probe run records them as a pass,
`luigi premiere return` carries nothing that depends on them and says so.
"""
from __future__ import annotations

from . import jsx as J

ROWS = ("read.clip.times", "read.clip.components", "read.volume.level")

# One sequence, by name; reads only. Volume Level is read both as a value and as keys; a template's text controls are
# read through getMGTComponent (the route an After Effects-made template answers on, PR 5) and the clip's components.
SEQUENCE = J.SHIM + r"""
function _k(pr){var o={varying:null,keys:[],values:[],value:null};if(!pr)return null;
 try{o.varying=pr.isTimeVarying();}catch(e){o.error=String(e);}
 try{if(o.varying){var ks=pr.getKeys();if(ks){for(var i=0;i<ks.length;i++){o.keys.push(Number(ks[i].ticks));o.values.push(pr.getValueAtKey(ks[i]));}}}}catch(e){o.error=String(e);}
 try{if(!o.keys.length)o.value=pr.getValue();}catch(e){if(!o.error)o.error=String(e);}return o;}
function _comp(k){var names=[],props={};try{for(var i=0;i<k.components.numItems;i++){var cm=k.components[i];names.push(cm.displayName);
  for(var p=0;p<cm.properties.numItems;p++){var pr=cm.properties[p];var key=cm.displayName+'/'+pr.displayName;
   if(key==='Motion/Scale'||key==='Motion/Position'||key==='Opacity/Opacity'||key==='Volume/Level')props[key]=_k(pr);}}}
 catch(e){return {names:names,props:props,error:String(e)};}return {names:names,props:props,error:null};}
function _texts(k){var out=[];var mg=null;try{mg=k.getMGTComponent();}catch(e){}if(!mg)return null;
 try{for(var p=0;p<mg.properties.numItems;p++){var pr=mg.properties[p];var v=null;try{v=pr.getValue();}catch(e){}
  if(typeof v==='string')out.push({name:pr.displayName,index:p,value:v.length>4000?v.substring(0,4000):v});}}catch(e){}return out;}
function _clips(tracks,kind){var out=[];for(var t=0;t<tracks.numTracks;t++){var tr=tracks[t],tn=null;try{tn=tr.name;}catch(e){}
 for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];var pi=null,mp=null,sp=null,dis=null,node=null;
  try{pi=k.projectItem;mp=pi?_p(pi.getMediaPath()):null;}catch(e){}try{sp=k.getSpeed();}catch(e){}try{dis=k.disabled;}catch(e){}try{node=k.nodeId;}catch(e){}
  var cm=_comp(k);
  out.push({kind:kind,track:t,track_name:tn,index:c,name:k.name,node:node,start:Number(k.start.ticks),end:Number(k.end.ticks),inPoint:Number(k.inPoint.ticks),
   outPoint:Number(k.outPoint.ticks),media:mp,disabled:dis,speed:sp,components:cm.names,props:cm.props,components_error:cm.error,
   texts:kind==='video'?_texts(k):null});}}return out;}
function _trans(tracks,kind){var out=[];for(var t=0;t<tracks.numTracks;t++){try{var tr=tracks[t];for(var x=0;x<tr.transitions.numItems;x++){var ti=tr.transitions[x];
 out.push({kind:kind,track:t,name:ti.name,start:Number(ti.start.ticks),end:Number(ti.end.ticks)});}}catch(e){}}return out;}
var s=_seq(@seq@);var out={found:!!s,name:@seq@,project:app.project?_p(app.project.path):null};
if(s){out.id=s.sequenceID;out.timebase=String(s.timebase);out.w=s.frameSizeHorizontal;out.h=s.frameSizeVertical;
 out.vtracks=s.videoTracks.numTracks;out.atracks=s.audioTracks.numTracks;
 out.video=_clips(s.videoTracks,'video');out.audio=_clips(s.audioTracks,'audio');
 out.transitions=_trans(s.videoTracks,'video').concat(_trans(s.audioTracks,'audio'));}
_j(out);"""


def sequence_js(name: str) -> str:
    return SEQUENCE.replace("@seq@", J.lit(name))


def read_sequence(name: str, send) -> dict:
    """Read one sequence through `send` (bridge.jsx, or a stand-in in tests). Raises LookupError when it is not there."""
    r = send(sequence_js(name))
    if not isinstance(r, dict) or not r.get("found"):
        raise LookupError(f"Premiere has no sequence named {name} in the active project")
    return r


def frames_of(ticks: int, tpf: int) -> int | None:
    """Ticks to whole frames; None when the time is not on a frame (it cannot be carried as a frame)."""
    q, r = divmod(int(ticks), int(tpf))
    if r <= TICK_SLACK:
        return q
    return q + 1 if int(tpf) - r <= TICK_SLACK else None


TICK_SLACK = 2  # ticks: Premiere's rounding of a frame boundary (a frame is billions of ticks)


# ---------------------------------------------------------------- the probe rows (run in the probe's scratch project)
READ_SEQ = "luigi_probe_read"
TRIM = 10          # frames taken off the first shot's tail
MOVE = 6           # frames the second shot moves later (leaving a gap: a move, not a ripple)
LEVEL_DB = -3.0    # the change made to the first audio clip's level


def judge(before: dict, after: dict, tpf: int, level_db_before: float | None) -> dict[str, dict]:
    """Each row's verdict from the reads before and after the scripted trim, move and level change (pure)."""
    from . import jsx as JJ

    out: dict[str, dict] = {}
    v0 = {c["name"]: c for c in before.get("video") or []}
    v1 = {c["name"]: c for c in after.get("video") or []}
    a, b = v1.get("probe a"), v1.get("probe b")
    want_a = (v0["probe a"]["start"], v0["probe a"]["end"] - TRIM * tpf, v0["probe a"]["inPoint"], v0["probe a"]["outPoint"] - TRIM * tpf) if "probe a" in v0 else None
    want_b = (v0["probe b"]["start"] + MOVE * tpf, v0["probe b"]["end"] + MOVE * tpf, v0["probe b"]["inPoint"], v0["probe b"]["outPoint"]) if "probe b" in v0 else None
    got_a = (a["start"], a["end"], a["inPoint"], a["outPoint"]) if a else None
    got_b = (b["start"], b["end"], b["inPoint"], b["outPoint"]) if b else None
    named = bool(a and b and a.get("media") and b.get("media") and a.get("disabled") is False and b.get("disabled") is False)
    ok = want_a is not None and got_a == want_a and got_b == want_b and named
    out["read.clip.times"] = {"status": "pass" if ok else "fail",
                              "detail": f"after a {TRIM}-frame trim and a {MOVE}-frame move: probe a {got_a} (want {want_a}), probe b {got_b} (want {want_b}); "
                                        f"media and on/off read: {named}"}
    names = (a or {}).get("components") or []
    props = (a or {}).get("props") or {}
    au = (after.get("audio") or [{}])[0]
    comp_ok = "Motion" in names and "Opacity" in names and "Volume" in (au.get("components") or []) and props.get("Motion/Scale") is not None \
        and not (a or {}).get("components_error")
    out["read.clip.components"] = {"status": "pass" if comp_ok else "fail",
                                   "detail": f"video components {names}, audio components {au.get('components')}, Motion Scale read {props.get('Motion/Scale')}. "
                                             "Proves only that the built-in components are listed; an added effect is not exercised"
                                             + (f"; {a.get('components_error')}" if a and a.get("components_error") else "")}
    lv = (au.get("props") or {}).get("Volume/Level") or {}
    got_db = JJ.db_from_level(lv["value"]) if isinstance(lv.get("value"), (int, float)) else None
    want_db = None if level_db_before is None else level_db_before + LEVEL_DB
    lv_ok = got_db is not None and want_db is not None and abs(got_db - want_db) <= 0.1 and not lv.get("keys") and not lv.get("error")
    out["read.volume.level"] = {"status": "pass" if lv_ok else "fail",
                                "detail": f"first audio clip's level read {None if got_db is None else round(got_db, 2)} dB after a {LEVEL_DB:+.1f} dB change "
                                          f"(want {None if want_db is None else round(want_db, 2)} dB; {len(lv.get('keys') or [])} keys, time-varying {lv.get('varying')})"
                                          + (f"; the read threw: {str(lv['error'])[:100]}" if lv.get("error") else "")}
    return out


def run(pr, xml_for) -> None:
    """The three read rows, on the probe `pr` (its guarded `call`, `step` and `put`), in its reopened scratch project.
    `xml_for(name)` writes the probe's base XML with that sequence name and returns its path."""
    def go():
        p = xml_for(READ_SEQ)
        r = pr.call(J.import_files([str(p)]))
        if READ_SEQ not in (r.get("sequences") or []):
            for row in ROWS:
                pr.put(row, "fail", "the probe's XML did not import as a sequence")
            return
        before = pr.call(sequence_js(READ_SEQ))
        tpf = int(before["timebase"])
        lv0 = ((before.get("audio") or [{}])[0].get("props") or {}).get("Volume/Level") or {}
        db0 = J.db_from_level(lv0["value"]) if isinstance(lv0.get("value"), (int, float)) else None
        # the first shot's tail comes in, the second shot moves later (it does not fill the gap): two scripted edits
        ops = [{"kind": "video", "track": 0, "index": 0, "op": "extend", "by": -TRIM * tpf},
               {"kind": "video", "track": 0, "index": 1, "op": "move", "by": MOVE * tpf}]
        e = pr.call(J.apply_ops(READ_SEQ, ops))
        lv = pr.call(J.set_level(READ_SEQ, 0, 0, J.gain_from_db(LEVEL_DB)))
        after = pr.call(sequence_js(READ_SEQ))
        for row, v in judge(before, after, tpf, db0).items():
            extra = f" (edit errors: {e.get('error')}, level: {lv.get('error')})" if e.get("error") or lv.get("error") else ""
            pr.put(row, v["status"], v["detail"] + extra)
    pr.step(list(ROWS), go, label="the read-back rows")
