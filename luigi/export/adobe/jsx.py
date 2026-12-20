"""ExtendScript for Premiere Pro, as strings for bridge.jsx. Every snippet ends with `_j(...)`, a JSON string.

Values from Python go in through `lit()` (JSON, ASCII-escaped, so non-Latin paths survive the trip). Times cross the
bridge as ticks (Premiere's 254016000000 per second), never as float seconds, so frame positions stay exact.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction

TICKS = 254016000000  # Premiere ticks per second

SHIM = r"""
function _q(s){return '"'+String(s).replace(/\\/g,'\\\\').replace(/"/g,'\\"').replace(/[\x00-\x1f\u2028\u2029]/g,function(c){
 return '\\u'+('0000'+c.charCodeAt(0).toString(16)).slice(-4);})+'"';}
function _j(v){if(v===null||v===undefined)return 'null';var t=typeof v;if(t==='number')return isFinite(v)?String(v):'null';
 if(t==='boolean')return v?'true':'false';if(t==='string')return _q(v);
 if(v instanceof Array){var a=[];for(var i=0;i<v.length;i++)a.push(_j(v[i]));return '['+a.join(',')+']';}
 var o=[];for(var k in v){if(v.hasOwnProperty(k))o.push(_q(k)+':'+_j(v[k]));}return '{'+o.join(',')+'}';}
function _p(s){return String(s).replace(/\\/g,'/');}
function _t(ticks){var t=new Time();t.ticks=String(ticks);return t;}
function _seq(name){for(var i=0;i<app.project.sequences.numSequences;i++){var s=app.project.sequences[i];if(s.name===name)return s;}return null;}
function _find(bin,pred){for(var i=0;i<bin.children.numItems;i++){var c=bin.children[i];
 if(c.type===2){var r=_find(c,pred);if(r)return r;}else if(pred(c))return c;}return null;}
function _items(bin,out){for(var i=0;i<bin.children.numItems;i++){var c=bin.children[i];if(c.type===2)_items(c,out);else out.push(c);}return out;}
"""


def lit(v) -> str:
    return json.dumps(v, ensure_ascii=True)


# Premiere's Volume > Level is not a gain and not dB. Its scripted value is the linear gain scaled so that 0 dB sits at
# 10^(-15/20) = 0.1778 (the fader tops out at +15 dB, which is 1.0). Seen on Premiere 27.0.1 (B7 probe, 11 Dec 2026):
# an FCP7 XML level of 0.5 (gain, -6.02 dB) arrived as 0.088914 = 0.5 x 0.17783. Every level Luigi writes or reads
# by script goes through the functions below; nothing else converts. (A change in dB is a plain ratio on that
# value too, which is what set_level multiplies by: gain_from_db.)
LEVEL_MAX_DB = 15.0


def level_from_db(db: float) -> float:
    """dB (0 = unity) to the value Premiere's Level property takes."""
    return 10 ** ((float(db) - LEVEL_MAX_DB) / 20)


def db_from_level(level: float) -> float:
    """Premiere's Level value to dB. Silence (0 or less) is -inf."""
    v = float(level)
    return 20 * math.log10(v) + LEVEL_MAX_DB if v > 0 else float("-inf")


def gain_from_db(db: float) -> float:
    """dB to a linear gain: also the ratio to multiply a Level value by to move it `db` dB."""
    return 10 ** (float(db) / 20)


def db_from_gain(gain: float) -> float:
    """A linear gain (1.0 = unity, as FCP7 XML and Luigi's timeline carry it) to dB."""
    g = float(gain)
    return 20 * math.log10(g) if g > 0 else float("-inf")


def ticks(frames: int, rate: str | Fraction) -> int:
    """Sequence frames at a rational rate to Premiere ticks, exactly."""
    r = Fraction(rate) if not isinstance(rate, Fraction) else rate
    t = Fraction(frames) / r * TICKS
    if t.denominator != 1:
        raise ValueError(f"{frames} frames at {rate} is not a whole number of ticks")
    return int(t)


VERSION = SHIM + "_j({version:app.version,build:app.build||null,project:app.project?_p(app.project.path):null,projects:app.projects.numProjects});"

INSPECT = SHIM + r"""
function clips(tracks,kind){var out=[];for(var t=0;t<tracks.numTracks;t++){var tr=tracks[t];
 for(var c=0;c<tr.clips.numItems;c++){var k=tr.clips[c];var pi=k.projectItem;var lv=null,sc=null,pos=null,dis=null;
  try{dis=k.disabled;}catch(e){}
  try{for(var i=0;i<k.components.numItems;i++){var cm=k.components[i];for(var p=0;p<cm.properties.numItems;p++){var pr=cm.properties[p];
    if(cm.displayName==='Volume'&&pr.displayName==='Level')lv=pr.getValue();
    if(cm.displayName==='Motion'&&pr.displayName==='Scale')sc=pr.getValue();
    if(cm.displayName==='Motion'&&pr.displayName==='Position')pos=pr.getValue();}}}catch(e){}
  out.push({kind:kind,track:t,track_name:tr.name,name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),inPoint:Number(k.inPoint.ticks),
   outPoint:Number(k.outPoint.ticks),media:pi?_p(pi.getMediaPath()):null,offline:pi?pi.isOffline():null,proxy:pi&&pi.hasProxy?pi.hasProxy():null,
   level:lv,scale:sc,position:pos,disabled:dis});}}return out;}
function markers(s){var o=[];try{var m=s.markers.getFirstMarker();var n=0;while(m&&n<500){o.push({name:m.name,start:Number(m.start.ticks),comments:m.comments});
 m=s.markers.getNextMarker(m);n++;}}catch(e){}return o;}
var seqs=[];for(var i=0;i<app.project.sequences.numSequences;i++){var s=app.project.sequences[i];var st=null;try{st=s.getSettings();}catch(e){}
 seqs.push({name:s.name,id:s.sequenceID,w:s.frameSizeHorizontal,h:s.frameSizeVertical,timebase:s.timebase,end:Number(s.end),
  video:clips(s.videoTracks,'video'),audio:clips(s.audioTracks,'audio'),vtracks:s.videoTracks.numTracks,atracks:s.audioTracks.numTracks,
  markers:markers(s),audio_rate:st?st.audioSampleRate.seconds:null,par:st?st.pixelAspectRatio:null});}
_j({project:_p(app.project.path),sequences:seqs});
"""


def new_project(path: str) -> str:
    """A new project. Refuses (in Python, premiere.py) to replace an open project Luigi did not make."""
    return SHIM + f"var ok=app.newProject({lit(path)});_j({{ok:ok,path:_p(app.project.path)}});"


def open_project(path: str) -> str:
    return SHIM + f"var ok=app.openDocument({lit(path)},true,true,true);_j({{ok:ok,path:_p(app.project.path),sequences:app.project.sequences.numSequences}});"


SAVE = SHIM + "var ok=app.project.save();_j({ok:ok,path:_p(app.project.path)});"
# every open project's path (Premiere keeps several open: app.newProject does not close the last one)
PROJECTS = SHIM + ("var a=[];for(var i=0;i<app.projects.numProjects;i++)a.push(_p(app.projects[i].path));"
                   "_j({active:_p(app.project.path),open:a});")


def save_projects(paths: list[str]) -> str:
    """Save each open project whose path is in `paths` (Luigi's own), so creating or opening a project never meets a
    "save changes?" or "Project Modified" dialog."""
    return SHIM + (f"var want={lit(paths)};var saved=[],err=null;try{{for(var i=0;i<app.projects.numProjects;i++){{var pr=app.projects[i];"
                   "var p=_p(pr.path);for(var j=0;j<want.length;j++){if(want[j]===p){pr.save();saved.push(p);}}}}catch(e){err=String(e);}"
                   "_j({saved:saved,error:err});")
CLOSE = SHIM + "var ok=app.project.closeDocument(1,0);_j({ok:ok});"  # save first, no prompt


def save_as(path: str) -> str:
    return SHIM + f"var ok=app.project.saveAs({lit(path)});_j({{ok:ok,path:_p(app.project.path)}});"


def import_files(paths: list[str]) -> str:
    return SHIM + (f"var n0=app.project.sequences.numSequences;var ok=app.project.importFiles({lit(paths)},true,app.project.rootItem,false);"
                   "var names=[];for(var i=0;i<app.project.sequences.numSequences;i++)names.push(app.project.sequences[i].name);"
                   "_j({ok:ok,new_sequences:app.project.sequences.numSequences-n0,sequences:names});")


def caption_track(seq: str, srt: str) -> str:
    """Import the SRT and make a caption track on the sequence from it (Premiere 27: createCaptionTrack)."""
    return SHIM + f"""
var s=_seq({lit(seq)});var err=null,made=false,item=null;
var base={lit(srt)}.replace(/^.*[\\/\\\\]/,'');
app.project.importFiles([{lit(srt)}],true,app.project.rootItem,false);
var all=_items(app.project.rootItem,[]);for(var i=all.length-1;i>=0;i--){{var c=all[i];var mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}
 if(mp.length&&mp.replace(/^.*\\//,'')===base){{item=c;break;}}}}
try{{made=(s&&item)?s.createCaptionTrack(item,0):false;}}catch(e){{err=String(e);}}
_j({{sequence:s?s.name:null,item:item?item.name:null,made:!!made,error:err}});"""


def relink(media_name_has: str, new_path: str) -> str:
    """changeMediaPath on the project item whose media path contains `media_name_has`. Call only when
    edits.relink_mismatches(old, new) is empty, or Premiere raises a blocking modal."""
    return SHIM + f"""
var pi=_find(app.project.rootItem,function(c){{var mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}return mp.indexOf({lit(media_name_has)})>=0;}});
var can=pi?pi.canChangeMediaPath():false;var before=pi?_p(pi.getMediaPath()):null;var ok=can?pi.changeMediaPath({lit(new_path)},true):false;
_j({{found:!!pi,can:can,ok:ok,before:before,after:pi?_p(pi.getMediaPath()):null,offline:pi?pi.isOffline():null}});"""


def attach_proxy(media_name_has: str, proxy: str) -> str:
    """Attach the proxy to every project item of that file (each imported XML makes its own master clip)."""
    return SHIM + f"""
var all=_items(app.project.rootItem,[]),n=0,ok=true,err=null;
for(var i=0;i<all.length;i++){{var c=all[i],mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}if(mp.indexOf({lit(media_name_has)})<0)continue;
 try{{if(!c.hasProxy()){{ok=c.attachProxy({lit(proxy)},0)&&ok;}}n++;}}catch(e){{err=String(e);ok=false;}}}}
_j({{found:n>0,items:n,ok:n>0&&ok,has:n>0,error:err}});"""


def set_level(seq: str, track: int, index: int, factor: float) -> str:
    """Multiply an audio clip's Volume > Level by `factor`, a gain ratio (gain_from_db): 0.5 lowers it by 6 dB. The
    Level value itself is not a gain: 0 dB is 0.1778 (see level_from_db), so only a ratio is applied to it here."""
    return SHIM + f"""
var s=_seq({lit(seq)});var k=s.audioTracks[{int(track)}].clips[{int(index)}];var before=null,after=null,err=null;
try{{for(var i=0;i<k.components.numItems;i++){{var cm=k.components[i];if(cm.displayName!=='Volume')continue;
 for(var p=0;p<cm.properties.numItems;p++){{var pr=cm.properties[p];if(pr.displayName==='Level'){{before=pr.getValue();pr.setValue(before*{float(factor)!r},true);after=pr.getValue();}}}}}}}}
catch(e){{err=String(e);}}_j({{clip:k.name,before:before,after:after,error:err}});"""


def scale_level_keys(seq: str, track: int, start_ticks: int, factor: float) -> str:
    """Multiply every Volume > Level key of the audio clip starting at `start_ticks` by `factor`, a gain ratio
    (gain_from_db); a level with no keys is multiplied as one value. Returns the values before and after, as read."""
    return SHIM + f"""
var s=_seq({lit(seq)});var tr=s.audioTracks[{int(track)}];var k=null;var out={{clip:null,keyed:null,before:[],after:[],error:null}};
for(var c=0;c<tr.clips.numItems;c++){{if(String(tr.clips[c].start.ticks)===String({lit(int(start_ticks))}))k=tr.clips[c];}}
try{{if(!k)throw new Error('no clip at that start');out.clip=k.name;var pr=null;
 for(var i=0;i<k.components.numItems;i++){{var cm=k.components[i];if(cm.displayName!=='Volume')continue;
  for(var p=0;p<cm.properties.numItems;p++){{if(cm.properties[p].displayName==='Level')pr=cm.properties[p];}}}}
 if(!pr)throw new Error('no Volume Level on the clip');var ks=pr.isTimeVarying()?pr.getKeys():null;out.keyed=!!(ks&&ks.length);
 if(out.keyed){{for(var j=0;j<ks.length;j++){{var v=pr.getValueAtKey(ks[j]);out.before.push(v);pr.setValueAtKey(ks[j],v*{float(factor)!r},true);}}
  var k2=pr.getKeys();for(var j2=0;j2<k2.length;j2++)out.after.push(pr.getValueAtKey(k2[j2]));}}
 else{{var b=pr.getValue();out.before.push(b);pr.setValue(b*{float(factor)!r},true);out.after.push(pr.getValue());}}}}
catch(e){{out.error=String(e);}}_j(out);"""


def set_disabled(seq: str, kind: str, track: int, disabled: bool) -> str:
    """Switch every clip on one track off (or on): the editor's choice between two caption forms."""
    tr = "videoTracks" if kind == "video" else "audioTracks"
    return SHIM + f"""
var s=_seq({lit(seq)});var tr=s.{tr}[{int(track)}];var n=0,err=null;
try{{for(var c=0;c<tr.clips.numItems;c++){{tr.clips[c].disabled={lit(bool(disabled))};n++;}}}}catch(e){{err=String(e);}}
_j({{track:tr.name,clips:n,error:err}});"""


def apply_ops(seq: str, ops: list[dict]) -> str:
    """Apply a ripple plan (edits.ripple_plan) in its order: "move" shifts a clip by `by` ticks (TrackItem.move,
    which moves that item only), "extend" moves its tail (end and out point) by `by` ticks."""
    return SHIM + f"""
var s=_seq({lit(seq)});var ops={lit([{k: o[k] for k in ("kind", "track", "index", "op", "by")} for o in ops])};var done=[],err=null;
try{{for(var i=0;i<ops.length;i++){{var o=ops[i];var tr=(o.kind==='video'?s.videoTracks:s.audioTracks)[o.track];var k=tr.clips[o.index];
 if(o.op==='move'){{k.move(_t(o.by));}}
 else{{var e0=Number(k.end.ticks),p0=Number(k.outPoint.ticks);if(o.by>0){{k.outPoint=_t(p0+o.by);k.end=_t(e0+o.by);}}else{{k.end=_t(e0+o.by);k.outPoint=_t(p0+o.by);}}}}
 done.push({{name:k.name,start:Number(k.start.ticks),end:Number(k.end.ticks),inPoint:Number(k.inPoint.ticks),outPoint:Number(k.outPoint.ticks)}});}}}}
catch(e){{err=String(e)+' at op '+done.length;}}
_j({{done:done,error:err}});"""


def remove_track_clips(seq: str, kind: str, track: int) -> str:
    tr = "videoTracks" if kind == "video" else "audioTracks"
    return SHIM + f"""
var s=_seq({lit(seq)});var tr=s.{tr}[{int(track)}];var n=0,err=null;
try{{for(var c=tr.clips.numItems-1;c>=0;c--){{tr.clips[c].remove(false,false);n++;}}}}catch(e){{err=String(e);}}
_j({{removed:n,error:err}});"""


def remove_clip(seq: str, kind: str, track: int, start_ticks: int) -> str:
    """Remove the one clip on a track that starts at `start_ticks` (no ripple, the gap stays)."""
    tr = "videoTracks" if kind == "video" else "audioTracks"
    return SHIM + f"""
var s=_seq({lit(seq)});var tr=s.{tr}[{int(track)}];var n=0,err=null,name=null;
try{{for(var c=tr.clips.numItems-1;c>=0;c--){{var k=tr.clips[c];if(String(k.start.ticks)==={lit(str(int(start_ticks)))}){{name=k.name;k.remove(false,false);n++;}}}}}}catch(e){{err=String(e);}}
_j({{removed:n,name:name,error:err}});"""


def overwrite(seq: str, kind: str, track: int, media_has: str, at_ticks: int, in_ticks: int, out_ticks: int, name: str | None = None) -> str:
    """Place a project item (found by media path) on a track at a time, trimmed to [in, out); `name` renames the
    placed clip (a swapped clip keeps the name the edit plan knows it by)."""
    tr = "videoTracks" if kind == "video" else "audioTracks"
    return SHIM + f"""
var s=_seq({lit(seq)});var pi=_find(app.project.rootItem,function(c){{var mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}return mp.indexOf({lit(media_has)})>=0;}});
var err=null,ok=false;
try{{pi.setInPoint(_t({int(in_ticks)}),4);pi.setOutPoint(_t({int(out_ticks)}),4);s.{tr}[{int(track)}].overwriteClip(pi,_t({int(at_ticks)}));ok=true;
 pi.clearInPoint(4);pi.clearOutPoint(4);
 if({lit(name)}!==null){{var tr=s.{tr}[{int(track)}];for(var c=0;c<tr.clips.numItems;c++){{if(String(tr.clips[c].start.ticks)==={lit(str(int(at_ticks)))})tr.clips[c].name={lit(name)};}}}}}}catch(e){{err=String(e);}}
_j({{ok:ok,found:!!pi,error:err}});"""


def export(seq: str, out: str, preset: str) -> str:
    return SHIM + f"""
var s=_seq({lit(seq)});var ok=null,err=null;
try{{ok=s.exportAsMediaDirect({lit(out)},{lit(preset)},app.encoder.ENCODE_ENTIRE);}}catch(e){{err=String(e);}}
_j({{ok:ok,error:err}});"""


def set_scale(seq: str, track: int, index: int, scale: float) -> str:
    """Motion > Scale (percent) on one video clip."""
    return SHIM + f"""
var s=_seq({lit(seq)});var k=s.videoTracks[{int(track)}].clips[{int(index)}];var before=null,after=null,err=null;
try{{for(var i=0;i<k.components.numItems;i++){{var cm=k.components[i];if(cm.displayName!=='Motion')continue;
 for(var p=0;p<cm.properties.numItems;p++){{var pr=cm.properties[p];if(pr.displayName==='Scale'){{before=pr.getValue();pr.setValue({float(scale)!r},true);after=pr.getValue();}}}}}}}}
catch(e){{err=String(e);}}_j({{clip:k.name,before:before,after:after,error:err}});"""


def colour_space(media_name_has: str, override: str | None = None) -> str:
    """Read the colour space of every project item of a file, and with `override` set Premiere's colour space override
    (Interpret Footage) on each, e.g. "Rec. 709" for HDR originals that Luigi's master reads as Rec. 709. Each imported
    XML makes its own master clip, so every match is set. Premiere 27's setOverrideColorSpace takes a ColorSpace object,
    not a name: it is borrowed from a project item of another file already in that space."""
    return SHIM + f"""
function _m(c){{var mp='';try{{mp=_p(c.getMediaPath());}}catch(e){{}}return mp;}}
function cs(x){{try{{var c=x.getColorSpace();return c?c.name:null;}}catch(e){{return String(e);}}}}
var all=_items(app.project.rootItem,[]),hits=[],ref=null,err=null,ok=null,before=[],after=[];
for(var i=0;i<all.length;i++){{if(_m(all[i]).indexOf({lit(media_name_has)})>=0)hits.push(all[i]);}}
for(var i=0;i<hits.length;i++)before.push(cs(hits[i]));
if(hits.length&&{lit(override)}!==null){{try{{
 for(var i=0;i<all.length&&!ref;i++){{var c=all[i];if(!_m(c)||_m(c).indexOf({lit(media_name_has)})>=0)continue;if(cs(c)==={lit(override)})ref=c;}}
 if(!ref)err='no project item in '+{lit(override)}+' to borrow the colour space from';
 else{{var rc=ref.getColorSpace();ok=true;for(var i=0;i<hits.length;i++){{if(hits[i].isValidOverrideColorSpace(rc))ok=hits[i].setOverrideColorSpace(rc)&&ok;else{{ok=false;err='not a valid override';}}}}}}
}}catch(e){{err=String(e);ok=false;}}}}
for(var i=0;i<hits.length;i++)after.push(cs(hits[i]));
_j({{found:hits.length>0,items:hits.length,before:before,after:after,ok:ok,from:ref?ref.name:null,error:err}});"""
