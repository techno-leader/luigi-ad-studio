"""What an operation changed: the affected ids, the properties touched (for protected constraints) and plain diff lines."""
from __future__ import annotations

from .schema import rate_of
from .timebase import Rate

KINDS = (("assets", "asset"), ("items", "item"), ("captions", "caption"), ("titles", "title"), ("motion", "motion"), ("constraints", "constraint"))


def changes(before: dict, after: dict) -> list[tuple[str, str, dict | None, dict | None]]:
    """(kind, id, old, new) for every object that differs; old or new is None when it was added or removed."""
    out = []
    for coll, kind in KINDS:
        a, b = before.get(coll, {}), after.get(coll, {})
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append((kind, k, a.get(k), b.get(k)))
    sa = {s["id"]: s for s in before["sound"]["sfx"]}
    sb = {s["id"]: s for s in after["sound"]["sfx"]}
    for k in sorted(set(sa) | set(sb)):
        if sa.get(k) != sb.get(k):
            out.append(("sfx", k, sa.get(k), sb.get(k)))
    if before["sound"].get("music") != after["sound"].get("music"):
        out.append(("music", "music", before["sound"].get("music"), after["sound"].get("music")))
    if before["sound"].get("design") != after["sound"].get("design"):
        out.append(("sound_design", "design", before["sound"].get("design"), after["sound"].get("design")))
    if before["deliverables"] != after["deliverables"]:
        out.append(("deliverables", "deliverables", {"v": before["deliverables"]}, {"v": after["deliverables"]}))
    for k in ("name", "brief", "brand", "recipe"):
        if before.get(k) != after.get(k):
            out.append(("project", k, {"v": before.get(k)}, {"v": after.get(k)}))
    return out


def props(kind: str, old: dict | None, new: dict | None) -> set[str]:
    """Which protectable properties changed: source, timing, text, effects, audio, or * for added/removed."""
    if old is None or new is None:
        return {"*"}
    p = set()
    if old.get("asset") != new.get("asset") or old.get("src") != new.get("src"):
        p.add("source")
    if old.get("tl") != new.get("tl"):
        p.add("timing")
    if old.get("text") != new.get("text"):
        p.add("text")
    if old.get("effects") != new.get("effects"):
        p.add("effects")
    if old.get("audio") != new.get("audio"):
        p.add("audio")
    rest = {k for k in set(old) | set(new) if old.get(k) != new.get(k)} - {"asset", "src", "tl", "text", "words", "effects", "audio"}
    if rest:
        p.add("other")
    return p


def violations(before: dict, op_name: str, chg: list) -> list[str]:
    """Protected constraints (as they stood before the operation) that the operation breaks."""
    out = []
    for cid, k in before.get("constraints", {}).items():
        if op_name in k.get("allow", []):
            continue
        (tkey, tval), = k["target"].items()
        want = k.get("property", "*")
        for kind, oid, old, new in chg:
            if kind == "constraint":
                continue
            obj = old or new or {}
            hit = (tkey == "id" and oid == tval) or (kind == "item" and tkey == "track" and obj.get("track") == tval) or \
                  (kind == "item" and tkey == "asset" and obj.get("asset") == tval) or (kind == "asset" and tkey == "asset" and oid == tval)
            if not hit:
                continue
            changed = props(kind, old, new)
            if want == "*" or "*" in changed or want in changed:
                what = k.get("instruction") or f"{want} of {tval} is protected"
                out.append(f"{op_name} would change {kind} {oid} ({', '.join(sorted(changed))}), which constraint {cid} protects: {what}")
    return out


def _name(doc: dict, aid: str | None) -> str:
    a = doc["assets"].get(aid or "", {})
    return a.get("name") or str(a.get("original") or aid or "?").replace("\\", "/").rsplit("/", 1)[-1]


def _span(r: Rate, v: dict | None) -> str:
    return f"{r.timecode(v['in'])} to {r.timecode(v['out'])}" if v else "?"


def _claim(text, doc: dict, root=None) -> str:
    try:
        from ..editor.plan import claim_mark

        return claim_mark([str(text or "")], doc, root)
    except Exception:          # noqa: BLE001 - the diff never fails a change
        return ""


def _quoted(words: list[str]) -> str:
    return ", ".join(f'"{w}"' for w in words) if words else "no words"


def _effect_words(tag: str, old: list, new: list, ids: bool = True, doc: dict | None = None, root=None) -> list[str]:
    """The words an added, changed or switched-on effect puts on screen, before and after, with the claim check's marker,
    so the person reads them when deciding (luigi/editor/plan.py drawn_words: captured for type motion, declared for
    the rest; claim_mark: WATCH or STOP)."""
    try:
        from ..editor.plan import claim_mark, drawn_words
    except Exception:          # noqa: BLE001 - the diff never fails a change
        return []
    was = {e.get("id"): e for e in old if isinstance(e, dict)}
    on = lambda e: bool(e.get("on", True))                 # noqa: E731
    out = []
    for e in new:
        if not isinstance(e, dict):
            continue
        o = was.get(e.get("id")) if ids else (old[0] if old else None)
        if o is not None and o.get("cap") == e.get("cap") and o.get("params") == e.get("params") and on(o) == on(e):
            continue
        name = f"{tag} effect {e.get('cap')}" + (f" ({e.get('id')})" if ids else "")
        now = drawn_words(e.get("cap"), e.get("params"))
        mark = claim_mark(now, doc or {}, root) if on(e) else ""
        if not on(e):
            if o is None or on(o):
                out.append(f"{name} {'added switched off' if o is None else 'turned off'}; it would draw: {_quoted(now)}")
            continue
        if o is None or o.get("cap") != e.get("cap"):
            out.append(f"{name} draws: {_quoted(now)}{mark}")
        elif not on(o):
            out.append(f"{name} turned on, draws: {_quoted(now)}{mark}")
        else:
            before = drawn_words(o.get("cap"), o.get("params"))
            if before != now:
                out.append(f"{name} words: {_quoted(before)} -> {_quoted(now)}{mark}")
    return out


def describe(before: dict, after: dict, chg: list, root=None) -> list[str]:
    r = rate_of(after)
    lines = []
    caps = [c for c in chg if c[0] == "caption"]
    if len(caps) > 12:
        lines.append(f"Captions replaced: {sum(1 for c in caps if c[3] is not None)} pages (were {sum(1 for c in caps if c[2] is not None)})")
        chg = [c for c in chg if c[0] != "caption"]
    for kind, oid, old, new in chg:
        if kind == "item":
            label = (new or old).get("label") or oid
            tag = f"Shot '{label}' ({oid})"
            if old is None:
                lines.append(f"Added {tag} on {new['track']} at {r.timecode(new['tl']['in'])}: {_name(after, new['asset'])} "
                             f"{_span(Rate.parse(after['assets'][new['asset']].get('rate') or after['sequence']['rate']), new['src'])}")
                lines += _effect_words(tag, [], new.get("effects") or [], doc=after, root=root)
                continue
            if new is None:
                lines.append(f"Removed {tag} from {old['track']} ({_span(r, old['tl'])})")
                continue
            p = props(kind, old, new)
            if "source" in p:
                ar_o = Rate.parse(before["assets"].get(old["asset"], {}).get("rate") or before["sequence"]["rate"])
                ar_n = Rate.parse(after["assets"].get(new["asset"], {}).get("rate") or after["sequence"]["rate"])
                lines.append(f"{tag}: {_name(before, old['asset'])} {_span(ar_o, old['src'])} -> {_name(after, new['asset'])} {_span(ar_n, new['src'])}")
            if "timing" in p:
                lines.append(f"{tag} on the timeline: {_span(r, old['tl'])} -> {_span(r, new['tl'])}")
            if "effects" in p:
                lines.append(f"{tag} effects: {[e['cap'] for e in old.get('effects', [])]} -> {[e['cap'] for e in new.get('effects', [])]}")
                lines += _effect_words(tag, old.get("effects") or [], new.get("effects") or [], doc=after, root=root)
            if "audio" in p or "other" in p:
                lines.append(f"{tag} settings changed")
        elif kind == "caption":
            if old is None:
                lines.append(f"Added caption {oid} at {r.timecode(new['tl']['in'])}: \"{new['text']}\"")
            elif new is None:
                lines.append(f"Removed caption {oid} at {r.timecode(old['tl']['in'])}: \"{old['text']}\"")
            else:
                if old["text"] != new["text"]:
                    lines.append(f"Caption {oid} at {r.timecode(new['tl']['in'])}: \"{old['text']}\" -> \"{new['text']}\"")
                if old["tl"] != new["tl"]:
                    lines.append(f"Caption {oid} timing: {_span(r, old['tl'])} -> {_span(r, new['tl'])}")
        elif kind in ("title", "motion"):
            x = new or old
            tag = f"{kind.title()} '{x.get('text') or x.get('label') or x.get('cap') or oid}' ({oid})"
            if old is None:
                lines.append(f"Added {tag} at {_span(r, new['tl'])}")
            elif new is None:
                lines.append(f"Removed {tag}")
            else:
                ch = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
                lines.append(f"{tag}: changed {', '.join(ch)}")
            if kind == "motion" and (new or {}).get("cap"):
                lines += _effect_words(tag, [old] if old and old.get("cap") else [], [{**new, "id": oid}] if new else [], ids=False, doc=after, root=root)
            if kind == "title" and new is not None and (old is None or old.get("text") != new.get("text")):
                if old is not None:
                    lines.append(f"{tag} words: \"{old.get('text') or ''}\" -> \"{new.get('text') or ''}\"")
                mark = _claim(new.get("text"), after, root)
                if mark:
                    lines.append(f"{tag} claim check:{mark}")
        elif kind == "asset":
            lines.append(f"{'Added' if old is None else 'Removed' if new is None else 'Changed'} asset {_name(after if new else before, oid)} ({oid})")
        elif kind == "constraint":
            x = new or old
            lines.append(f"{'Protected' if old is None else 'Unprotected' if new is None else 'Changed protection'} "
                         f"{x['target']} ({x.get('property', '*')}): {x.get('instruction', '')}".rstrip(": "))
        elif kind == "sfx":
            x = new or old
            lines.append(f"{'Added' if old is None else 'Removed' if new is None else 'Moved'} sound effect {x.get('kind', '')} "
                         f"at {r.timecode(r.from_samples(x['at_sample']))}")
        elif kind == "music":
            lines.append(f"Music: {_name(before, (old or {}).get('asset')) if old else 'none'} -> {_name(after, (new or {}).get('asset')) if new else 'none'}")
        elif kind == "sound_design":
            def _d(x):
                if not x:
                    return "none (the mix's own defaults)"
                on = [n for n, k in (("room tone", "room_tone"), ("b-roll sound", "foley"), ("type accents", "type_accent")) if (x.get(k) or {}).get("on")]
                return (", ".join(on) or "voice only") + (", bed ducked " + f"{abs(float((x.get('bed') or {}).get('duck_db', 8))):g} dB" if x.get("bed") else "")
            lines.append(f"Sound plan: {_d(old)} -> {_d(new)}")
        elif kind == "deliverables":
            lines.append(f"Aspect ratios: {', '.join(d['aspect'] for d in old['v'])} -> {', '.join(d['aspect'] for d in new['v'])}")
        elif kind == "project":
            if oid == "recipe":
                lines.append(f"Recipe updated ({(new['v'] or {}).get('kind', '?')})")
            else:
                lines.append(f"Project {oid}: {old['v']!r} -> {new['v']!r}")
    return lines
