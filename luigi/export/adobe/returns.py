"""`luigi premiere return` (B7.6): what an editor changed in a Premiere sequence, brought back to Luigi as a proposed
change, a new revision a person accepts in the review app. Never a sync: nothing is applied until a person accepts.

What it carries (return_rules.json, each part only when its rows are a recorded pass for the Premiere it read from):
    cuts        a shot's or cutaway's timeline in and out and source in and out; a shot taken out
    levels      a change to the music's level or to a sound effect's level (the same dB on every key)
    title text  the words of a title placed as a Motion Graphics template (rendered titles' words are pixels)
    captions    words and times from an SRT the editor exports from Premiere (no script can read a caption track)

Everything else it sees is listed in `not_carried`, each with where it is and why, never dropped silently: effects,
new media, speed changes, a clip moved to another track, dialogue moved apart from its picture or re-levelled, moved
ducking keys, title and layer timing, transitions, Motion and Opacity changes, renamed or added clips, and any change
it saw but could not carry because the read it rests on is not proven on that Premiere.

    seq = readback.read_sequence("t_9x16_r7", bridge.jsx)              # Premiere, read only
    found = interpret(pkg_doc, seq, srt_text=..., app=key)              # pure: changes and what is not carried
    plan = to_ops(project_doc_at_rev, head_doc, found)                  # pure: project operations, and more not carried
    propose(store, project_id, head, plan, found, actor)                # the review app's proposal flow
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from .. import fcp7 as X
from . import capability as C
from . import jsx as J
from . import readback as RB

RULES_FILE = Path(__file__).with_name("return_rules.json")
FORMAT = "luigi.return/1"


TITLE_KINDS = ("title", "title_template")   # PR 5 (PR 53) writes the placed template as its own element of kind title_template
TEMPLATE_CLIP = "title template: "   # PR 5 (titles.place_jsx) names each placed template clip this, then the title's id


def rules(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or RULES_FILE).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- what the table proves
def gates(r: dict, app: dict | None, tables=None, templates: list[str] | None = None) -> dict:
    """Per part: {"ok", "missing": [rows not a recorded pass]}. With no app version known nothing is proven."""
    def one(ops, template=None):
        if not app:
            return {"ok": False, "missing": list(ops), "why": "the Premiere version, build and OS are not known"}
        miss = [op for op in ops if not C.tested(op, app="premiere", version=app["version"], build=app.get("build"), os=app.get("os"), template=template, folder=tables)]
        return {"ok": not miss, "missing": miss}
    out = {k: one(v["relies_on"]) for k, v in r["carried"].items() if "relies_on" in v}
    out.update({f"check:{k}": one(v["relies_on"]) for k, v in r["checks"].items()})
    out["captions"] = {"ok": True, "missing": [], "why": "read from the editor's SRT, a file: no script read"}
    for sha in templates or []:
        out[f"template:{sha}"] = one(r["carried"]["title_text"]["relies_on_template"], template=sha)
    return out


# ---------------------------------------------------------------- small readers (pure)
def parse_srt(text: str) -> list[dict]:
    """[{start, end (seconds), text}] from SRT text; a cue that cannot be read raises ValueError."""
    out = []
    t = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})")

    def sec(m):
        h, mi, s, ms = m.groups()
        return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0
    for block in re.split(r"\r?\n\s*\r?\n", text.replace("﻿", "").strip()):
        lines = [x for x in block.splitlines() if x.strip()]
        if not lines:
            continue
        at = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if at is None:
            raise ValueError(f"an SRT cue with no times: {block[:60]!r}")
        a, b = lines[at].split("-->", 1)
        ma, mb = t.search(a), t.search(b)
        if not (ma and mb):
            raise ValueError(f"SRT times not read: {lines[at]!r}")
        out.append({"start": sec(ma), "end": sec(mb), "text": " ".join(" ".join(lines[at + 1:]).split())})
    return out


def text_of(value) -> str | None:
    """A template's text value as words: Premiere gives either the words or JSON with `textEditValue`."""
    if not isinstance(value, str):
        return None
    try:
        d = json.loads(value)
    except ValueError:
        return value
    return str(d["textEditValue"]) if isinstance(d, dict) and "textEditValue" in d else value


def _track(label) -> tuple[str, int] | None:
    m = re.fullmatch(r"([VA])(\d+)", str(label or ""))
    return ("video" if m.group(1) == "V" else "audio", int(m.group(2)) - 1) if m else None


def _db_gain(g) -> float:
    return 0.0 if g is None else J.db_from_gain(float(g))


# ---------------------------------------------------------------- reading the sequence against the package
def interpret(doc: dict, seq: dict, *, pkg: str | Path | None = None, srt_text: str | None = None, app: dict | None = None,
              tables=None, rule: dict | None = None) -> dict:
    """What changed in `seq` (readback.SEQUENCE's answer) against the package manifest `doc` (pure, but for reading
    the package's own XML and SRT from `pkg`). Returns {"changes": [...], "not_carried": [...], "gates": {...}, ...}."""
    r = rule or rules()
    tol = r["tolerance"]
    tpf = int(seq["timebase"])
    fps = float(Fraction(doc["rate"]))
    aspect = _aspect(doc, seq["name"])
    els = [e for e in doc.get("elements") or [] if e.get("aspect") == aspect and e.get("tl")]
    templates = sorted({(e.get("template") or {}).get("sha256") for e in els if e.get("mode") == "template" and isinstance(e.get("template"), dict)} - {None})
    g = gates(r, app, tables, templates)
    out: dict = {"format": FORMAT, "sequence": seq["name"], "aspect": aspect, "package_id": doc.get("package_id"), "revision": doc.get("revision"),
                 "project": doc.get("project"), "rate": doc.get("rate"), "gates": g, "changes": [], "not_carried": [], "renamed": []}
    nc = out["not_carried"]

    def miss(what, where, why):
        nc.append({"what": what, "where": where, "why": why})

    def unproven(part):
        gg = g.get(part) or {}
        return f"not proven on this Premiere: {', '.join(gg.get('missing') or []) or gg.get('why')} not a recorded pass" + (f" ({gg['why']})" if gg.get("why") and gg.get("missing") else "")

    # 1. which clip is which element
    clips = [dict(c) for c in (seq.get("video") or []) + (seq.get("audio") or [])]
    for c in clips:
        c["tl"] = [RB.frames_of(c["start"], tpf), RB.frames_of(c["end"], tpf)]
        c["src"] = [RB.frames_of(c["inPoint"], tpf), RB.frames_of(c["outPoint"], tpf)]
    files_of = _files_of(doc)
    match, unmatched, root = _match(els, clips, files_of)
    out["root"] = root
    by_el = {eid: c for eid, c in match.items()}
    clip_el = {id(c): eid for eid, c in match.items()}
    eid_map = {e["id"]: e for e in els}
    templates_of: dict = {}
    for e in els:
        if e.get("mode") == "template" and e.get("reference"):
            templates_of.setdefault(e["reference"], []).append(e["id"])
    for eid, c in match.items():
        if c["name"] != eid_map[eid].get("name"):
            out["renamed"].append({"element": eid, "was": eid_map[eid].get("name"), "now": c["name"]})
            miss("a clip renamed", f"{c['name']} ({eid})", "names are Premiere's own: Luigi keeps its labels")
    conformed = any(c.get("media") and not c["media"].endswith("/" + ((eid_map[clip_el[id(c)]].get("src") or {}).get("file") or "\0"))
                    for c in match.values())

    # 2. cuts, timing, speed, on/off, levels, titles per matched element
    xml_clips = _xml_clips(doc, aspect, pkg)
    for e in els:
        c = by_el.get(e["id"])
        if c is None:
            continue
        kind, where = e.get("kind"), f"{c['name']} ({e['id']}, {e.get('track')})"
        want_tl = [e["tl"]["in"], e["tl"]["out"]]
        want_src = [(e.get("src") or {}).get("in"), (e.get("src") or {}).get("out")]
        if None in c["tl"] or None in c["src"]:
            miss("a cut point between frames", where, "Premiere reports a time that is not on a frame of the sequence")
            continue
        speed = c.get("speed")
        el_sp = float(e.get("speed") or 1.0)  # the speed the package wrote (B7.3): only a change from it is a change
        # Premiere's scripting in and out of a sped clip count its scaled frames (the second probe of 14 Dec 2026):
        # times the package's speed, they are source frames, as the element's src is
        got_src = c["src"] if el_sp == 1.0 else [c["src"][0] * el_sp, c["src"][1] * el_sp]
        sped = (c["tl"][1] - c["tl"][0]) != (c["src"][1] - c["src"][0]) or (
            isinstance(speed, (int, float)) and abs(float(speed) - el_sp) > 1e-6 and abs(float(speed) - el_sp * 100) > 1e-3)
        if sped:
            miss("a speed change", where, f"speed {speed}" + (f" where the package has {el_sp:g}" if el_sp != 1.0 else "") + ": B7.6 does not carry speed changes")
        if c.get("disabled") is not None and bool(c["disabled"]) != _off_expected(e, set(by_el), templates_of):
            miss("a clip switched " + ("off" if c["disabled"] else "on"), where, "on and off are not carried")
        moved = c["tl"] != want_tl or (want_src[0] is not None and any(abs(x - y) > 0.5 for x, y in zip(got_src, want_src, strict=True) if y is not None))
        if kind in r["carried"]["cuts"]["kinds"]:
            if moved and not sped and el_sp != 1.0:
                miss("a cut", where, f"a trim or move of a clip at speed {el_sp:g} is not carried: deliver it again with its new in and out")
            elif moved and not sped:
                if conformed:
                    miss("a cut", where, "this sequence plays the conformed copies: return reads cuts from the originals sequence only")
                elif not g["cuts"]["ok"]:
                    miss("a cut", where, unproven("cuts"))
                else:
                    out["changes"].append({"part": "cuts", "kind": "trim", "element": e["id"], "track": e.get("track"), "tl": c["tl"], "src": c["src"],
                                           "was": {"tl": want_tl, "src": want_src}})
        elif kind == "dialogue":
            shot = by_el.get(e["id"].removesuffix("-dialogue"))
            apart = (shot["tl"] != c["tl"] or shot["src"] != c["src"]) if shot is not None else moved
            if apart:
                miss("dialogue moved apart from its picture", where, "a split edit (L or J cut) is not carried: Luigi keeps each shot's sound with its picture")
        elif moved:
            miss(f"{kind} timing", where, f"only cut points of shots and cutaways are carried; this {kind} moved or was trimmed")
        # levels
        if c["kind"] == "audio":
            _levels(e, c, xml_clips, r, g, out, miss, unproven, tpf)
        # titles
        if kind in TITLE_KINDS:
            _title(e, c, r, g, out, miss)
    # 3. effects, Motion and Opacity, on every clip read
    if g["check:effects"]["ok"]:
        intr = r["intrinsic_components"]
        for c in clips:
            eid = clip_el.get(id(c))
            where = f"{c['name']}" + (f" ({eid})" if eid else "") + f", {'V' if c['kind'] == 'video' else 'A'}{c['track'] + 1}"
            extra = [n for n in c.get("components") or [] if n not in intr[c["kind"]]]
            if c.get("kind") == "video" and c.get("texts") is not None:
                extra = [n for n in extra if n not in ("Graphic Parameters", "Text")]  # a template's own components
            for n in extra:
                miss(f"effect: {n}", where, "effects are not carried (B7.6)")
            _motion(c, eid_map.get(eid) if eid else None, tol, miss, where)
    else:
        miss("effects, Motion and Opacity", seq["name"], "not checked: " + unproven("check:effects"))
    # 4. transitions
    known = {(e.get("track"), e["tl"]["in"], e["tl"]["out"]) for e in els if e.get("kind") == "transition"}
    for t in seq.get("transitions") or []:
        a, b = RB.frames_of(t["start"], tpf), RB.frames_of(t["end"], tpf)
        if (f"{'V' if t['kind'] == 'video' else 'A'}{t['track'] + 1}", a, b) not in known:
            miss(f"transition: {t.get('name')}", f"{'V' if t['kind'] == 'video' else 'A'}{t['track'] + 1}, frames {a} to {b}", "transitions are not carried (B7.6)")
    # 5. clips with no element, elements with no clip
    for c in unmatched:
        where = f"{c['name']}, {'V' if c['kind'] == 'video' else 'A'}{c['track'] + 1}, frames {c['tl'][0]} to {c['tl'][1]}"
        if not c.get("media") or not root or not c["media"].startswith(root):
            miss("new media", where, "a file that is not in the package: new media is not carried (B7.6)")
        else:
            miss("a clip added in Premiere", where, "a clip with no Luigi element (a copy, or a clip moved to another track): not carried")
    for e in els:
        if e["id"] in by_el:
            continue
        where = f"{e.get('name')} ({e['id']}, {e.get('track')})"
        if e.get("kind") in r["carried"]["cuts"]["kinds"]:
            tr = _track(e.get("track"))
            files = files_of.get(e["id"], set())
            clash = [c for c in unmatched if (c["kind"], c["track"]) == tr or any((c.get("media") or "").endswith("/" + f) for f in files)]
            if clash:
                miss("a shot replaced or moved", where, f"it is gone and {clash[0]['name']} is in its place or plays its file: not carried as a removal")
            elif not g["cuts"]["ok"]:
                miss("a shot taken out", where, unproven("cuts"))
            else:
                out["changes"].append({"part": "cuts", "kind": "remove", "element": e["id"], "track": e.get("track"), "was": {"tl": [e["tl"]["in"], e["tl"]["out"]]}})
        elif e.get("kind") == "dialogue" and e["id"].removesuffix("-dialogue") not in by_el:
            continue  # goes with its shot
        elif e.get("mode") == "template":
            miss("title template not placed", where, f"no clip named '{template_clip_name(e)}' on the {e.get('track')} track: its words were not read "
                 "(place the templates with `luigi premiere titles`)")
        else:
            miss(f"{e.get('kind')} removed", where, f"only shots and cutaways are carried as removals; this {e.get('kind')} is gone from the sequence")
    # 6. captions
    _captions(doc, aspect, pkg, srt_text, fps, out, miss)
    if not any(e.get("mode") == "template" for e in els) and any(e.get("kind") in TITLE_KINDS for e in els):
        out["standing"] = ["titles are rendered layers here: their words are pixels, so Luigi cannot read a change to them (change them through Luigi)"]
    out["counts"] = {"changes": len(out["changes"]), "not_carried": len(nc)}
    return out


def _aspect(doc: dict, name: str) -> str | None:
    for s in doc.get("sequences") or []:
        base = s.get("name") or ""
        if name == base or re.fullmatch(re.escape(base) + r"(_conformed)?(_r\d+|_[0-9a-f]{8}|_new)?", name):
            return s.get("aspect")
    raise LookupError(f"{name} is not one of this package's sequences ({', '.join(s.get('name', '') for s in doc.get('sequences') or [])})")


def _files_of(doc: dict) -> dict:
    """Per element, the package files its clip may play: its own file, and its slot's conformed copies."""
    assets = {a.get("id"): a for a in doc.get("assets") or []}
    out = {}
    for e in doc.get("elements") or []:
        f = (e.get("src") or {}).get("file")
        fs = {f} if f else set()
        a = assets.get(e.get("slot"))
        if a:
            fs |= {x for x in a.get("conformed") or [] if isinstance(x, str)}
        out[e.get("id")] = fs
    return out


def template_clip_name(e: dict) -> str:
    """The clip name PR 5 gives a placed title template: `title template: <id>` (the element's name when it says so)."""
    n = str(e.get("name") or "")
    return n if n.startswith(TEMPLATE_CLIP) else TEMPLATE_CLIP + str(e.get("reference") or e.get("title") or e["id"])


def _off_expected(e: dict, placed: set, templates_of: dict) -> bool:
    """Should this clip be off: the package says so, or it is a rendered title's reference whose template is placed
    (linked by the reference's `template_element`, or the template element's `reference`, and matched to a clip),
    which the placing switches off."""
    tpl = [x for x in [e.get("template_element"), *templates_of.get(e.get("id"), [])] if x]
    return any(t in placed for t in tpl) or not e.get("enabled", True)


def _match(els: list[dict], clips: list[dict], files_of: dict) -> tuple[dict, list, str | None]:
    """element id -> clip, the clips matched to no element, and the package folder as Premiere sees it. A clip is an
    element's when it is on the element's track and plays one of its files; among several, the same name first, then
    the most overlap with where the element was. Each element takes one clip."""
    match: dict = {}
    used: set = set()
    root = None
    for c in clips:
        for e in els:
            for f in files_of.get(e["id"], ()):
                if c.get("media") and c["media"].endswith("/" + f):
                    root = root or c["media"][: -len(f)]
    def plays(c, e):
        return any(c.get("media") == (root or "") + f for f in files_of.get(e["id"], ())) if root else False
    def overlap(c, e):
        a, b = c["tl"]
        if a is None or b is None:
            return -1
        return max(0, min(b, e["tl"]["out"]) - max(a, e["tl"]["in"]))
    for e in els:                       # a placed title template (PR 5): by its unique clip name, never by file. Premiere
        if e.get("mode") != "template":  # names an imported track "Video N" (the XML names none), so the track name only breaks a tie
            continue
        want = template_clip_name(e)
        cands = [c for c in clips if id(c) not in used and c["kind"] == "video" and c["name"] == want]
        if len(cands) > 1:
            cands = [c for c in cands if c.get("track_name") == e.get("track")]
        c = cands[0] if len(cands) == 1 else None   # two clips of that name and no track to tell them apart: not guessed
        if c is not None:
            match[e["id"]] = c
            used.add(id(c))
    for by_name in (True, False):
        for c in clips:
            if id(c) in used:
                continue
            cand = [e for e in els if e["id"] not in match and e.get("mode") != "template" and _track(e.get("track")) == (c["kind"], c["track"]) and plays(c, e)
                    and (not by_name or e.get("name") == c["name"])]
            if not cand:
                continue
            if not by_name and len(cand) > 1:
                continue  # a renamed clip with more than one element it could be: not guessed
            best = max(cand, key=lambda e: (overlap(c, e), -abs((c["tl"][0] or 0) - e["tl"]["in"])))
            match[best["id"]] = c
            used.add(id(c))
    return match, [c for c in clips if id(c) not in used], root


def _xml_clips(doc: dict, aspect: str | None, pkg) -> dict:
    """name -> the package XML's clip (level, level_keys), from the aspect's originals XML."""
    if pkg is None:
        return {}
    for s in doc.get("sequences") or []:
        if s.get("aspect") != aspect:
            continue
        for v in (s.get("xml") or {}).values():
            rel = v.get("originals") if isinstance(v, dict) else None
            if rel and (Path(pkg) / rel).is_file():
                x = X.read((Path(pkg) / rel).read_text(encoding="utf-8"))
                return {(c["kind"], c["name"]): c for c in x["clips"]}
    return {}


def _levels(e, c, xml_clips, r, g, out, miss, unproven, tpf) -> None:
    kind, where = e.get("kind"), f"{c['name']} ({e['id']})"
    lv = (c.get("props") or {}).get("Volume/Level")
    if not isinstance(lv, dict):
        return
    if lv.get("error"):  # a read that threw part way (its keys, its value) is not a reading
        miss(f"{kind} level", where, f"the level could not be read ({str(lv['error'])[:120]})")
        return
    tol = r["tolerance"]
    x = xml_clips.get(("audio", e.get("name"))) or {}
    keys = x.get("level_keys") or []
    if e.get("level_keys") and not keys:
        miss(f"{kind} level", where, "the package's level keys for this clip were not read from its XML, so a change cannot be measured")
        return
    if keys:
        if not lv.get("keys"):  # keyed only with keys: Premiere calls an imported one-value Level time-varying (readback)
            d = None
            why = "the level keys were taken off"
        elif len(lv.get("keys") or []) != len(keys):
            d, why = None, f"{len(lv.get('keys') or [])} level keys where the package has {len(keys)}: ducking keys added or removed"
        else:
            moved = [abs((RB.frames_of(t, tpf) or -999) - k[0]) > tol["key_frames"] for t, k in zip(lv["keys"], keys, strict=True)]
            ds = [J.db_from_level(v) - _db_gain(k[1]) for v, k in zip(lv["values"], keys, strict=True)]
            spread = max(ds) - min(ds)
            if any(moved):
                d, why = None, "ducking keys moved in time"
            elif spread > tol["db"]:
                d, why = None, f"keys changed by different amounts ({min(ds):+.1f} to {max(ds):+.1f} dB): the ducking shape is Luigi's sound plan"
            else:
                d, why = sum(ds) / len(ds), None
    else:
        if lv.get("keys"):
            d, why = None, "level keys added in Premiere"
        elif isinstance(lv.get("value"), (int, float)):
            d, why = J.db_from_level(lv["value"]) - _db_gain(e.get("audio_level") if e.get("audio_level") is not None else x.get("level")), None
        else:
            return
    if why:
        miss(f"{kind} level", where, why)
        return
    if abs(d) <= tol["db"]:
        return
    if kind not in r["carried"]["levels"]["kinds"]:
        reason = ("the project holds no per-shot dialogue level: Luigi levels each shot's dialogue to the mix" if kind == "dialogue"
                  else f"the level of a {kind} clip is not carried")
        miss(f"{kind} level {d:+.1f} dB", where, reason)
    elif kind in ("music", "music_source") and not e.get("enabled", True):
        miss(f"{kind} level {d:+.1f} dB", where, "this is the switched-off reference copy of the music; change the level of the music that plays")
    elif not g["levels"]["ok"]:
        miss(f"{kind} level {d:+.1f} dB", where, unproven("levels"))
    else:
        out["changes"].append({"part": "levels", "kind": "sfx" if kind == "sfx" else "music", "element": e["id"], "db": round(d, 2),
                               "frame": e["tl"]["in"]})


def _title(e, c, r, g, out, miss) -> None:
    where = f"{c['name']} ({e['id']})"
    if e.get("mode") != "template":
        return
    sha = (e.get("template") or {}).get("sha256")
    texts = c.get("texts") or []
    want = (e.get("template") or {}).get("text_control")
    t = next((x for x in texts if x.get("name") == want), texts[0] if texts else None) if texts else None
    now = text_of(t.get("value")) if t else None
    was = (e.get("definition") or {}).get("text")
    if now is None:
        miss("title text", where, "no text control was read from the template clip")
        return
    if now == was:
        return
    gg = g.get(f"template:{sha}") or {"ok": False, "missing": r["carried"]["title_text"]["relies_on_template"]}
    if not gg["ok"]:
        miss("title text", where, f"not proven for this template on this Premiere: {', '.join(gg['missing'])} not a recorded pass")
        return
    out["changes"].append({"part": "title_text", "element": e["id"], "text": now, "was": was, "tl": [e["tl"]["in"], e["tl"]["out"]]})


def _motion(c, e, tol, miss, where) -> None:
    p = c.get("props") or {}
    for key, want, t in (("Motion/Scale", (e or {}).get("scale"), tol["scale_percent"]), ("Motion/Position", [0.5, 0.5], tol["position"]),
                         ("Opacity/Opacity", 100.0, tol["opacity_percent"])):
        v = p.get(key)
        if not isinstance(v, dict) or c["kind"] != "video" or c.get("texts") is not None:
            continue
        if v.get("error"):  # a read that threw part way is not a reading
            miss(f"{key.split('/')[1]} unread", where, f"could not be read ({str(v['error'])[:120]})")
            continue
        if v.get("keys"):
            if not (e or {}).get("motion_keys"):
                miss(f"{key.split('/')[1]} keyframes", where, "Motion and Opacity changes are not carried (B7.6)")
            continue
        val = v.get("value")
        if want is None or val is None:
            continue
        a = val if isinstance(val, list) else [val]
        b = want if isinstance(want, list) else [want]
        if len(a) != len(b) or any(abs(float(x) - float(y)) > t for x, y in zip(a, b, strict=False)):
            miss(f"{key.split('/')[1]} changed", where, f"{val} where the package has {want}: Motion and Opacity changes are not carried (B7.6)")


def _captions(doc, aspect, pkg, srt_text, fps, out, miss) -> None:
    s = next((x for x in doc.get("sequences") or [] if x.get("aspect") == aspect), {})
    if srt_text is None:
        miss("caption words and times", f"the caption track of {out['sequence']}",
             "not read: Premiere gives scripts no read of a caption track (caption.track.read). Export the captions as SRT in Premiere "
             "(File > Export > Captions) and pass it with --srt")
        return
    rel = s.get("captions_srt")
    if pkg is None or not rel or not (Path(pkg) / rel).is_file():
        miss("caption words and times", f"the caption track of {out['sequence']}", "the package's own SRT for this aspect was not found to compare with")
        return
    try:
        old, new = parse_srt((Path(pkg) / rel).read_text(encoding="utf-8")), parse_srt(srt_text)
    except ValueError as e:
        miss("caption words and times", "the SRT given", f"not read: {e}")
        return
    if len(old) != len(new):
        miss("captions added or removed", f"{len(new)} cues where the package has {len(old)}",
             "only words and times of the same cues are carried; added, removed, split or joined captions are not")
        return
    f = lambda x: int(round(x * fps))  # noqa: E731
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        ta, tb = [f(a["start"]), f(a["end"])], [f(b["start"]), f(b["end"])]
        if a["text"] != b["text"] or ta != tb:
            out["changes"].append({"part": "captions", "cue": i + 1, "tl": tb, "text": b["text"], "was": {"tl": ta, "text": a["text"]},
                                   "words": a["text"] != b["text"], "times": ta != tb})


# ---------------------------------------------------------------- into project operations
NO_RENDER = {"music": "the render does not use it yet: the music level is not passed to the mix (known issue, docs/B7_RETURN.md)",
             "sfx": "the render does not use it yet: without a sound design every effect plays at one level (known issue, docs/B7_RETURN.md)"}


def to_ops(rev_doc: dict, head_doc: dict, found: dict) -> dict:
    """Project operations for the changes found (pure). `rev_doc` is the project at the package's revision, `head_doc`
    at its head: a change whose target changed in Luigi since is not carried. Returns {"ops", "not_carried", "carried"}."""
    from ...project.ops import asset_rate
    from ...project.schema import rate_of

    ops, owner, nc, carried = [], [], [], []
    rev = found.get("revision")

    def add(ch, op):                    # owner: the index in `carried` of the change each operation comes from
        ops.append(op)
        owner.append(len(carried))

    def miss(ch, why):
        nc.append({"what": f"{ch['part']}" + (f" ({ch.get('kind')})" if ch.get("kind") else ""), "where": ch.get("element") or f"cue {ch.get('cue')}", "why": why})

    sr = rate_of(rev_doc)
    pkg_rate = found.get("rate")
    if pkg_rate and Fraction(pkg_rate) != sr.fps:
        for ch in found["changes"]:
            if ch["part"] == "cuts":
                miss(ch, f"the package runs at {pkg_rate} and the project at {sr.fps}: frames do not carry over")
    for ch in found["changes"]:
        p = ch["part"]
        if p == "cuts":
            if pkg_rate and Fraction(pkg_rate) != sr.fps:
                continue
            iid = ch["element"]
            it = (rev_doc.get("items") or {}).get(iid)
            if it is None:
                miss(ch, f"no project item {iid} at r{rev}: the package was not made from a Luigi project revision")
                continue
            if (head_doc.get("items") or {}).get(iid) != it:
                miss(ch, f"{iid} changed in Luigi since r{rev}: a person decides between the two")
                continue
            if ch["kind"] == "remove":
                add(ch, {"op": "item.remove", "id": iid})
            else:
                ar = asset_rate(rev_doc, it["asset"])
                d_in, d_out = ch["src"][0] - ch["was"]["src"][0], ch["src"][1] - ch["was"]["src"][1]
                src = {"in": it["src"]["in"] + sr.to(d_in, ar), "out": it["src"]["out"] + sr.to(d_out, ar)}
                if src["in"] < 0 or src["out"] <= src["in"]:
                    miss(ch, f"the new source range {src} is not inside the file")
                    continue
                add(ch, {"op": "item.trim", "id": iid, "tl": {"in": ch["tl"][0], "out": ch["tl"][1]}, "src": src})
            carried.append(ch)
        elif p == "levels" and ch["kind"] == "music":
            miss(ch, NO_RENDER["music"])        # jobs/render.py never passes music gain_db to the mix: an accepted level would be lost
        elif p == "levels" and ch["kind"] == "sfx":
            if not (rev_doc.get("sound") or {}).get("design"):
                miss(ch, NO_RENDER["sfx"])      # without a sound design the render plays every effect at one level
                continue
            ar = int(rev_doc["sequence"].get("audio_rate") or 48000)
            near = [s for s in (rev_doc.get("sound") or {}).get("sfx") or [] if abs(sr.from_samples(int(s["at_sample"]), ar) - ch["frame"]) <= 1]
            if len(near) != 1:
                miss(ch, f"{len(near)} project sound effects at frame {ch['frame']}: which one is not certain")
                continue
            s = near[0]
            if next((x for x in (head_doc.get("sound") or {}).get("sfx") or [] if x["id"] == s["id"]), None) != s:
                miss(ch, f"{s['id']} changed in Luigi since r{rev}")
                continue
            add(ch, {"op": "sfx.set", "id": s["id"], "gain_db": round(float(s.get("gain_db", -14.0)) + ch["db"], 2)})
            carried.append(ch)
        elif p == "title_text":
            near = [(tid, t) for tid, t in (rev_doc.get("titles") or {}).items() if t.get("text") == ch["was"] and abs(t["tl"]["in"] - ch["tl"][0]) <= 1]
            if len(near) != 1:
                miss(ch, f"{len(near)} project titles read '{ch['was']}' there: which one is not certain")
                continue
            tid, t = near[0]
            if (head_doc.get("titles") or {}).get(tid) != t:
                miss(ch, f"{tid} changed in Luigi since r{rev}")
                continue
            add(ch, {"op": "title.set", "id": tid, "text": ch["text"]})
            carried.append(ch)
        elif p == "captions":
            caps = rev_doc.get("captions") or {}
            hit = [(cid, c) for cid, c in caps.items() if c["tl"]["in"] <= (ch["was"]["tl"][0] + ch["was"]["tl"][1]) / 2 < c["tl"]["out"]]
            if len(hit) != 1:
                miss(ch, f"cue {ch['cue']} falls in {len(hit)} project captions")
                continue
            cid, c = hit[0]
            if [c["tl"]["in"], c["tl"]["out"]] != ch["was"]["tl"] or " ".join(c["text"].split()) != ch["was"]["text"]:
                miss(ch, f"cue {ch['cue']} is part of caption {cid} ({c['text'][:40]}): only a cue that is a whole caption is carried")
                continue
            if (head_doc.get("captions") or {}).get(cid) != c:
                miss(ch, f"{cid} changed in Luigi since r{rev}")
                continue
            if ch["words"]:
                add(ch, {"op": "caption.set_text", "id": cid, "text": ch["text"]})
            if ch["times"]:
                add(ch, {"op": "caption.retime", "id": cid, "tl": {"in": ch["tl"][0], "out": ch["tl"][1]}})
            carried.append(ch)
    return {"ops": ops, "owner": owner, "not_carried": nc, "carried": carried}


def _blame(ops: list[dict], owner: list[int], keep: list[int], probs: list[str], first_v1: set[str]) -> dict[int, list[str]]:
    """Which changes the project's problems name: an operation whose id a problem names; for a V1 that no longer starts at
    frame 0 (a lift of the first shot), the removals and the trims of the shot that started there; failing both, all."""
    out: dict[int, list[str]] = {}
    for i in keep:
        oid = ops[i].get("id")
        hit = [q for q in probs if oid and re.search(rf"(?<![0-9A-Za-z_]){re.escape(oid)}(?![0-9A-Za-z_])", q)]
        if hit:
            out.setdefault(owner[i], []).extend(h for h in hit if h not in out.get(owner[i], []))
    if not out:
        start = [q for q in probs if "first V1 item" in q]
        for i in keep:
            if start and (ops[i]["op"] == "item.remove" or (ops[i]["op"].startswith("item.") and ops[i].get("id") in first_v1)):
                out.setdefault(owner[i], start)
    if not out:
        out = {owner[i]: list(probs) for i in keep}
    return out


def vet(svc, pid: str, plan: dict, actor: dict) -> dict:
    """Keep only what Luigi's project takes. Each try previews the whole set against the head (nothing written); the
    changes the problems name are listed as not carried with those problems, and the rest is tried again. A Premiere
    edit that does not ripple (a plain trim, a slide, a lift) leaves V1 with a gap or overlap, which the project refuses."""
    ops, owner, carried = plan["ops"], plan["owner"], plan["carried"]
    head = svc.open(pid).doc
    first_v1 = {iid for iid, it in (head.get("items") or {}).items() if it.get("track") == "V1" and it["tl"]["in"] == 0}
    dropped: dict[int, list[str]] = {}
    for _ in range(len(carried) + 1):
        keep = [i for i in range(len(ops)) if owner[i] not in dropped]
        if not keep:
            break
        r = svc.preview(pid, [ops[i] for i in keep], actor)
        if r["ok"]:
            break
        for k, why in _blame(ops, owner, keep, [str(q) for q in r["problems"]], first_v1).items():
            dropped.setdefault(k, why)
    if not dropped:
        return plan
    left = [k for k in range(len(carried)) if k not in dropped]
    remap = {k: n for n, k in enumerate(left)}
    nc = list(plan["not_carried"])
    for k, why in sorted(dropped.items()):
        ch = carried[k]
        nc.append({"what": ch["part"] + (f" ({ch['kind']})" if ch.get("kind") else ""), "where": ch.get("element") or f"cue {ch.get('cue')}",
                   "why": "Luigi's project would not take it: " + "; ".join(why)})
    keep = [i for i in range(len(ops)) if owner[i] not in dropped]
    return {"ops": [ops[i] for i in keep], "owner": [remap[owner[i]] for i in keep], "not_carried": nc, "carried": [carried[k] for k in left]}


def summary(found: dict, plan: dict) -> str:
    parts = {}
    for ch in plan["carried"]:
        parts[ch["part"]] = parts.get(ch["part"], 0) + 1
    said = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(parts.items())) or "nothing"
    left = len(found["not_carried"]) + len(plan["not_carried"])
    return f"From Premiere ({found['sequence']}, package r{found.get('revision')}): {said}" + (f"; {left} things seen there are not carried (listed in the return report)" if left else "")


def propose(store, pid: str, found: dict, plan: dict, actor: dict) -> dict:
    """Open the operations as the review app's one open change (editor.proposals). Refused when a change is already
    waiting for a person's answer: a return never writes over it."""
    from ...editor import proposals as PR
    from ...project.service import Service

    if not plan["ops"]:
        return {"proposed": False, "why": "nothing to carry"}
    from ...project.ops import OpError

    head = Service(store).open(pid).head
    try:
        r = PR.propose(store, pid, head, plan["ops"], summary(found, plan), [], actor)
    except PR.ProposalOpen as e:
        return {"proposed": False, "why": f"a change is already waiting for a person's answer in the review app ({e.proposal['id']}): nothing was proposed"}
    except OpError as e:                        # vet() previewed this set; a head that moved in between can still refuse it
        return {"proposed": False, "why": "Luigi's project would not take the change, nothing was proposed: " + "; ".join(e.problems)}
    return {"proposed": True, **{k: r[k] for k in ("proposal", "revision", "base_revision")}}


APP = J.SHIM + "var v=null,b=null;try{v=app.version;}catch(e){}try{b=app.build||null;}catch(e2){}_j({version:v,build:b});"


def run(pkg: str | Path, sequence: str, *, work: str | Path, srt: str | Path | None = None, store=None, send=None, app: dict | None = None,
        actor: dict | None = None, tables=None, propose_it: bool = True) -> dict:
    """Read `sequence` from the open Premiere (reads only), find what changed against the package, and, with a project
    store, open the carried changes as a proposal in the review app. The report goes to `work`/return_<seq>_<time>.json."""
    import datetime as _dt

    from . import bridge as B

    send = send or (lambda code: B.jsx(code, timeout=120))
    pkg = Path(pkg).resolve()
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    if app is None:
        a = send(APP)
        app = {"version": str(a.get("version")), "build": None if a.get("build") in (None, "") else str(a.get("build")), "os": C.os_name()} \
            if isinstance(a, dict) and a.get("version") else None
    seq = RB.read_sequence(sequence, send)
    found = interpret(doc, seq, pkg=pkg, srt_text=Path(srt).read_text(encoding="utf-8") if srt else None, app=app, tables=tables)
    found["app"] = app
    rep: dict = {**found, "plan": None, "proposal": None}
    out = Path(work).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"return_{re.sub(r'[^0-9A-Za-z._-]+', '_', sequence)}_{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    try:                                        # the report is written whatever the project says: what was found is never lost
        if store is not None:
            from ...project.service import Service

            pid = doc.get("project")
            actor = actor or {"kind": "cli", "name": "luigi premiere return"}
            if not pid or not isinstance(doc.get("revision"), int):
                rep["proposal"] = {"proposed": False, "why": "the package names no Luigi project and revision: there is nothing to propose a change to"}
            else:
                svc = Service(store)
                plan = to_ops(svc.open(pid, doc["revision"]).doc, svc.open(pid).doc, found)
                rep["plan"] = plan
                if plan["ops"]:
                    rep["plan"] = plan = vet(svc, pid, plan, actor)
                rep["proposal"] = propose(store, pid, found, plan, actor) if propose_it else {"proposed": False, "why": "not asked to propose (--dry-run)"}
    except Exception as e:
        rep["proposal"] = {"proposed": False, "why": f"stopped before proposing: {type(e).__name__}: {e}"}
        raise
    finally:
        p.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        rep["report"] = str(p)
    return rep


def lines(rep: dict) -> list[str]:
    """The report as lines a person reads: what is proposed, and every thing that is not carried, with why."""
    out = [f"{rep['sequence']} against package {rep.get('package_id')} (r{rep.get('revision')}), Premiere "
           + (f"{rep['app']['version']} build {rep['app']['build']} on {rep['app']['os']}" if rep.get("app") else "version unknown")]
    plan = rep.get("plan") or {}
    carried = plan.get("carried") if plan else rep["changes"]
    out.append(f"carried: {len(carried)}" + ("" if plan else " (found; no project store given, nothing proposed)"))
    for ch in carried:
        out.append(f"  {ch['part']}: " + (f"{ch['element']} " if ch.get("element") else f"cue {ch.get('cue')} ") +
                   ", ".join(f"{k} {ch['was'].get(k) if isinstance(ch.get('was'), dict) else ch.get('was')} to {ch[k]}" for k in ("tl", "src", "text") if k in ch)
                   + (f"{ch['db']:+.2f} dB" if "db" in ch else ""))
    left = rep["not_carried"] + (plan.get("not_carried") or [] if plan else [])
    out.append(f"not carried: {len(left)}")
    out += [f"  {x['what']} at {x['where']}: {x['why']}" for x in left]
    for s in rep.get("standing") or []:
        out.append(f"note: {s}")
    pr = rep.get("proposal")
    if pr:
        out.append(f"proposal {pr['proposal']} opened as revision {pr['revision']}: accept or reject it in the review app" if pr.get("proposed") else f"no proposal: {pr['why']}")
    out.append(f"report: {rep.get('report')}")
    return out
