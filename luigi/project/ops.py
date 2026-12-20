"""Typed operations on the project document, each with an exact inverse (B1 design section 4.1).

An operation is a JSON object {"op": name, ...fields}. `apply_one(doc, op, actor)` changes `doc` in place and returns
the operations that undo it. Batches are applied by the service: every operation in order on a working copy, then the
whole result validated, then written as one revision, or nothing at all.

Inverses are mostly `<kind>.restore` operations carrying the object's whole previous value (or null to delete it), so
undo is exact by construction; ripple edits carry the explicit list of ids they shifted.
"""
from __future__ import annotations

import copy

from .ids import is_id, new_id
from .schema import ASPECTS, COLLECTIONS, DEFAULT_PLACEMENT, rate_of
from .timebase import Rate

HUMAN = "human"
ACTOR_KINDS = ("human", "cli", "agent", "assistant", "ui", "system")
SHIFTABLE = ("items", "captions", "titles", "motion")


class OpError(ValueError):
    def __init__(self, problems: list[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems))


def _need(op: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in op]
    if missing:
        raise OpError(f"{op.get('op')}: missing {', '.join(missing)}")


def _get(doc: dict, kind: str, oid: str) -> dict:
    coll = COLLECTIONS[kind]
    if oid not in doc[coll]:
        raise OpError(f"no {kind} {oid!r} in the project")
    return doc[coll][oid]


def _range(v, what: str) -> dict:
    if not isinstance(v, dict) or not all(isinstance(v.get(k), int) and not isinstance(v.get(k), bool) for k in ("in", "out")):
        raise OpError(f"{what} is {{in, out}} in whole frames")
    return {"in": v["in"], "out": v["out"]}


def _restore(kind: str, oid: str, value) -> dict:
    return {"op": f"{kind}.restore", "id": oid, "value": copy.deepcopy(value)}


def asset_rate(doc: dict, aid: str) -> Rate:
    a = doc["assets"].get(aid)
    if a is None:
        raise OpError(f"no asset {aid!r} in the project")
    return Rate.parse(a.get("rate") or doc["sequence"]["rate"])


# ------------------------------------------------------------------ words inside a caption
def spread_words(text: str, tl: dict) -> list[dict]:
    """Word times for an edited caption: the page's range shared by word length (whole frames, in order)."""
    toks = text.split()
    n, span = len(toks), tl["out"] - tl["in"]
    if n == 0:
        raise OpError("caption text is empty")
    if span < n:
        raise OpError(f"a caption {span} frames long cannot hold {n} words; shorten the text or lengthen the caption")
    weights = [len(t) + 1 for t in toks]
    total, acc, out, start = sum(weights), 0, [], tl["in"]
    for i, (t, wgt) in enumerate(zip(toks, weights, strict=True)):
        acc += wgt
        end = tl["out"] if i == n - 1 else tl["in"] + round(span * acc / total)
        end = max(end, start + 1)
        end = min(end, tl["out"] - (n - 1 - i))  # leave at least a frame for every word still to come
        out.append({"w": t, "in": start, "out": end})
        start = end
    return out


# ------------------------------------------------------------------ ripple
def _starts_at_or_after(doc: dict, frame: int, exclude: set[str]) -> list[str]:
    ids = [oid for coll in SHIFTABLE for oid, x in doc[coll].items() if oid not in exclude and x["tl"]["in"] >= frame]
    r = rate_of(doc)
    ids += [s["id"] for s in doc["sound"]["sfx"] if s["id"] not in exclude and r.from_samples(s["at_sample"]) >= frame]
    return sorted(ids)


def _shift(doc: dict, ids: list[str], by: int) -> list[dict]:
    if not ids or by == 0:
        return []
    r = rate_of(doc)
    wanted = set(ids)
    for coll in SHIFTABLE:
        for oid, x in doc[coll].items():
            if oid in wanted:
                x["tl"] = {"in": x["tl"]["in"] + by, "out": x["tl"]["out"] + by}
                for w in x.get("words", []):
                    w["in"] += by
                    w["out"] += by
                wanted.discard(oid)
    for s in doc["sound"]["sfx"]:
        if s["id"] in wanted:
            s["at_sample"] += r.samples(by)
            wanted.discard(s["id"])
    if wanted:
        raise OpError(f"timeline.shift: unknown ids {sorted(wanted)}")
    return [{"op": "timeline.shift", "ids": sorted(ids), "by": -by}]


# ------------------------------------------------------------------ the operations
def op_restore(doc, op, actor):
    kind = op["op"].split(".")[0]
    coll = COLLECTIONS[kind]
    old = doc[coll].get(op["id"])
    if op["value"] is None:
        doc[coll].pop(op["id"], None)
    else:
        doc[coll][op["id"]] = copy.deepcopy(op["value"])
    return [_restore(kind, op["id"], old)]


def op_shift(doc, op, actor):
    _need(op, "ids", "by")
    return _shift(doc, list(op["ids"]), int(op["by"]))


def op_asset_add(doc, op, actor):
    _need(op, "asset")
    aid = op.get("id") or new_id("ast")
    if not is_id(aid, "ast") or aid in doc["assets"]:
        raise OpError(f"asset.add: id {aid!r} is not a new ast_ id")
    doc["assets"][aid] = copy.deepcopy(op["asset"])
    op["id"] = aid
    return [{"op": "asset.restore", "id": aid, "value": None}]


def op_asset_remove(doc, op, actor):
    _need(op, "id")
    if op["id"] not in doc["assets"]:
        raise OpError(f"no asset {op['id']!r}")
    users = [k for k, v in doc["items"].items() if v["asset"] == op["id"] or (v.get("audio") or {}).get("from") == op["id"]]
    if users or (doc["sound"].get("music") or {}).get("asset") == op["id"]:
        raise OpError(f"asset {op['id']} is still used by {', '.join(users) or 'the music'}")
    old = doc["assets"].pop(op["id"])
    return [{"op": "asset.restore", "id": op["id"], "value": old}]


def op_asset_restore(doc, op, actor):
    old = doc["assets"].get(op["id"])
    if op["value"] is None:
        doc["assets"].pop(op["id"], None)
    else:
        doc["assets"][op["id"]] = copy.deepcopy(op["value"])
    return [{"op": "asset.restore", "id": op["id"], "value": old}]


def op_item_insert(doc, op, actor):
    _need(op, "track", "asset", "src")
    iid = op.get("id") or new_id("itm")
    if not is_id(iid, "itm") or iid in doc["items"]:
        raise OpError(f"item.insert: id {iid!r} is not a new itm_ id")
    src = _range(op["src"], "item.insert src")
    if "tl" in op:
        tl = _range(op["tl"], "item.insert tl")
    else:
        _need(op, "at")
        n = asset_rate(doc, op["asset"]).to(src["out"] - src["in"], rate_of(doc))
        tl = {"in": int(op["at"]), "out": int(op["at"]) + n}
    inv = []
    if op.get("ripple"):
        moved = _starts_at_or_after(doc, tl["in"], {iid})
        inv = _shift(doc, moved, tl["out"] - tl["in"])
    doc["items"][iid] = {"track": op["track"], "label": str(op.get("label", "")), "asset": op["asset"], "src": src, "tl": tl,
                         "audio": op.get("audio") or {"from": "self", "role": "auto"}, "hold": bool(op.get("hold", False)),
                         "effects": copy.deepcopy(op.get("effects", []))}
    op["id"] = iid
    return [_restore("item", iid, None)] + inv


def op_item_remove(doc, op, actor):
    _need(op, "id")
    it = _get(doc, "item", op["id"])
    old = copy.deepcopy(it)
    del doc["items"][op["id"]]
    inv = []
    if op.get("ripple"):
        moved = _starts_at_or_after(doc, it["tl"]["out"], {op["id"]})
        inv = _shift(doc, moved, -(it["tl"]["out"] - it["tl"]["in"]))
    return inv + [_restore("item", op["id"], old)]


def _ripple_after(doc, iid: str, old_out: int, new_out: int, ripple: bool) -> list[dict]:
    if not ripple or old_out == new_out:
        return []
    return _shift(doc, _starts_at_or_after(doc, old_out, {iid}), new_out - old_out)


def op_item_replace_source(doc, op, actor):
    """Replace a shot: new asset and source in point; the timeline range stays unless src_out is given."""
    _need(op, "id", "asset", "src_in")
    it = _get(doc, "item", op["id"])
    old = copy.deepcopy(it)
    ar, sr = asset_rate(doc, op["asset"]), rate_of(doc)
    s_in = int(op["src_in"])
    if "src_out" in op:
        s_out = int(op["src_out"])
        tl_out = it["tl"]["in"] + ar.to(s_out - s_in, sr)
    else:
        s_out = s_in + sr.to(it["tl"]["out"] - it["tl"]["in"], ar)
        tl_out = it["tl"]["out"]
    it.update(asset=op["asset"], src={"in": s_in, "out": s_out}, tl={"in": it["tl"]["in"], "out": tl_out})
    if (old.get("audio") or {}).get("from") == old["asset"]:
        it["audio"] = dict(it["audio"], **{"from": op["asset"]})
    inv = _ripple_after(doc, op["id"], old["tl"]["out"], tl_out, bool(op.get("ripple")))
    return inv + [_restore("item", op["id"], old)]


def op_item_trim(doc, op, actor):
    _need(op, "id")
    it = _get(doc, "item", op["id"])
    old = copy.deepcopy(it)
    ar, sr = asset_rate(doc, it["asset"]), rate_of(doc)
    src = _range(op["src"], "item.trim src") if "src" in op else None
    tl = _range(op["tl"], "item.trim tl") if "tl" in op else None
    if src is None and tl is None:
        raise OpError("item.trim: give src, tl or both")
    if src is not None and tl is None:
        tl = {"in": it["tl"]["in"], "out": it["tl"]["in"] + ar.to(src["out"] - src["in"], sr)}
    if tl is not None and src is None:
        src = {"in": it["src"]["in"], "out": it["src"]["in"] + sr.to(tl["out"] - tl["in"], ar)}
    it.update(src=src, tl=tl)
    inv = _ripple_after(doc, op["id"], old["tl"]["out"], tl["out"], bool(op.get("ripple")))
    return inv + [_restore("item", op["id"], old)]


def op_item_move(doc, op, actor):
    _need(op, "id", "at")
    it = _get(doc, "item", op["id"])
    old = copy.deepcopy(it)
    n = it["tl"]["out"] - it["tl"]["in"]
    it["tl"] = {"in": int(op["at"]), "out": int(op["at"]) + n}
    if "track" in op:
        it["track"] = op["track"]
    return [_restore("item", op["id"], old)]


def op_item_set(doc, op, actor):
    _need(op, "id")
    it = _get(doc, "item", op["id"])
    old = copy.deepcopy(it)
    for k in ("label", "hold", "audio"):
        if k in op:
            it[k] = copy.deepcopy(op[k])
    return [_restore("item", op["id"], old)]


def op_effect_add(doc, op, actor):
    _need(op, "item", "cap")
    it = _get(doc, "item", op["item"])
    old = copy.deepcopy(it)
    eid = op.get("id") or new_id("eff")
    it.setdefault("effects", []).append({"id": eid, "cap": op["cap"], "params": copy.deepcopy(op.get("params", {})), "on": bool(op.get("on", True))})
    op["id"] = eid
    return [_restore("item", op["item"], old)]


def op_effect_set(doc, op, actor):
    _need(op, "item", "id")
    it = _get(doc, "item", op["item"])
    old = copy.deepcopy(it)
    e = next((e for e in it.get("effects", []) if e["id"] == op["id"]), None)
    if e is None:
        raise OpError(f"item {op['item']} has no effect {op['id']!r}")
    if "params" in op:
        e["params"] = copy.deepcopy(op["params"])
    if "on" in op:
        e["on"] = bool(op["on"])
    return [_restore("item", op["item"], old)]


def op_effect_remove(doc, op, actor):
    _need(op, "item", "id")
    it = _get(doc, "item", op["item"])
    old = copy.deepcopy(it)
    before = len(it.get("effects", []))
    it["effects"] = [e for e in it.get("effects", []) if e["id"] != op["id"]]
    if len(it["effects"]) == before:
        raise OpError(f"item {op['item']} has no effect {op['id']!r}")
    return [_restore("item", op["item"], old)]


def _editor(carried, actor) -> str:
    """Who a caption's edited marker belongs to. Only a person's own action marks a caption as a person's; anyone else
    may carry an existing "agent" or "assistant" marker over to a rebuilt page, never claim or drop a person's."""
    kind = (actor or {}).get("kind") or "human"
    if kind in ("human", "ui"):
        return "human"
    return carried if carried in ("agent", "assistant") else kind


def person_edited(c: dict | None) -> bool:
    """A caption whose words a person set by hand (a marker with no name is from before names were kept: a person's)."""
    return bool(c and c.get("edited") and c.get("edited_by", "human") not in ("agent", "assistant"))


def op_caption_add(doc, op, actor):
    _need(op, "tl", "text")
    cid = op.get("id") or new_id("cap")
    if not is_id(cid, "cap") or cid in doc["captions"]:
        raise OpError(f"caption.add: id {cid!r} is not a new cap_ id")
    tl = _range(op["tl"], "caption.add tl")
    words = copy.deepcopy(op["words"]) if op.get("words") else spread_words(op["text"], tl)
    doc["captions"][cid] = {"tl": tl, "text": str(op["text"]).strip(), "words": words, "from": op.get("from"), "edited": bool(op.get("edited", False))}
    if doc["captions"][cid]["edited"]:                 # who made the words what they are: a person's hand edit is theirs to change
        doc["captions"][cid]["edited_by"] = _editor(op.get("edited_by"), actor)
    op["id"] = cid
    return [_restore("caption", cid, None)]


def op_caption_set_text(doc, op, actor):
    _need(op, "id", "text")
    c = _get(doc, "caption", op["id"])
    old = copy.deepcopy(c)
    text = " ".join(str(op["text"]).split())
    c.update(text=text, words=spread_words(text, c["tl"]), edited=True, edited_by=_editor(None, actor))
    return [_restore("caption", op["id"], old)]


def op_caption_retime(doc, op, actor):
    _need(op, "id", "tl")
    c = _get(doc, "caption", op["id"])
    old = copy.deepcopy(c)
    c["tl"] = _range(op["tl"], "caption.retime tl")
    c["words"] = spread_words(c["text"], c["tl"])
    return [_restore("caption", op["id"], old)]


def op_captions_replace(doc, op, actor):
    """Replace every caption page at once (pages made from transcript evidence by the service)."""
    _need(op, "captions")
    old = copy.deepcopy(doc["captions"])
    doc["captions"] = copy.deepcopy(op["captions"])
    return [{"op": "captions.replace", "captions": old}]


def _generic(kind: str, prefix: str, fields: tuple[str, ...]):
    coll = COLLECTIONS[kind]

    def add(doc, op, actor):
        oid = op.get("id") or new_id(prefix)
        if not is_id(oid, prefix) or oid in doc[coll]:
            raise OpError(f"{kind}.add: id {oid!r} is not a new {prefix}_ id")
        doc[coll][oid] = {k: copy.deepcopy(op[k]) for k in fields if k in op}
        op["id"] = oid
        return [_restore(kind, oid, None)]

    def set_(doc, op, actor):
        _need(op, "id")
        x = _get(doc, kind, op["id"])
        old = copy.deepcopy(x)
        for k in fields:
            if k in op:
                x[k] = copy.deepcopy(op[k])
        return [_restore(kind, op["id"], old)]

    def remove(doc, op, actor):
        _need(op, "id")
        old = copy.deepcopy(_get(doc, kind, op["id"]))
        del doc[coll][op["id"]]
        return [_restore(kind, op["id"], old)]

    return add, set_, remove


title_add, title_set, title_remove = _generic("title", "ttl", ("tl", "text", "role", "style", "label"))
motion_add, motion_set, motion_remove = _generic("motion", "mot", ("tl", "cap", "params", "label", "asset"))


def op_constraint_add(doc, op, actor):
    _need(op, "target")
    cid = op.get("id") or new_id("con")
    if not is_id(cid, "con") or cid in doc["constraints"]:   # never over an existing protection: its undo would delete that one
        raise OpError(f"constraint.add: id {cid!r} is not a new con_ id")
    doc["constraints"][cid] = {"target": copy.deepcopy(op["target"]), "property": op.get("property", "*"), "allow": list(op.get("allow", [])),
                               "instruction": str(op.get("instruction", "")), "by": actor.get("name") or actor.get("kind"),
                               "by_kind": actor.get("kind")}   # who set it decides who may take it back (apply_one)
    op["id"] = cid
    return [_restore("constraint", cid, None)]


def op_constraint_remove(doc, op, actor):
    _need(op, "id")
    if actor.get("kind") != HUMAN:
        raise OpError("only a person can remove a protected constraint (actor kind 'human')")
    old = copy.deepcopy(_get(doc, "constraint", op["id"]))
    del doc["constraints"][op["id"]]
    return [_restore("constraint", op["id"], old)]


def op_music_set(doc, op, actor):
    old = copy.deepcopy(doc["sound"].get("music"))
    doc["sound"]["music"] = None if op.get("asset") is None else {"asset": op["asset"], "start_sample": int(op.get("start_sample", 0)),
                                                                  "gain_db": float(op.get("gain_db", -16.0))}
    return [{"op": "sound.set_music", **(old or {"asset": None})}]


def op_captions_style(doc, op, actor):
    """The caption style of the cut (an id from luigi/edit/text/captions.py; "" is the engine's own look). It is kept on
    the brief, where the review page's own style change keeps it, so both paths read and undo the same field.
    `max_words` (optional): the most words on a caption page, the editor's choice over the style's own (0 clears it,
    back to the style's or the render's default). The measured fit of the words in the safe zone still applies."""
    brief = dict(doc.get("brief") or {})
    inv: dict = {"op": "captions.set_style"}
    if "max_words" in op:
        mw = op.get("max_words")
        if mw is not None and (isinstance(mw, bool) or not isinstance(mw, int) or not 0 <= mw <= 30):
            raise OpError("captions.set_style: max_words is a whole number of words, 1 to 30 (0 clears it)")
        inv["max_words"] = int(brief.get("caption_max_words") or 0)
        if mw:
            brief["caption_max_words"] = int(mw)
        else:
            brief.pop("caption_max_words", None)
        if "preset" not in op and not op.get("unset"):
            doc["brief"] = brief
            return [inv]
    old = brief.get("caption_preset") or ""
    new = str(op.get("preset") or "")
    if len(new) > 60:
        raise OpError("captions.set_style: preset is a caption style id")
    if op.get("unset"):                                # the undo of a first choice: nobody had chosen a style before
        brief.pop("caption_preset", None)
        doc["brief"] = brief
        return [{**inv, "preset": old}]
    had = "caption_preset" in brief
    brief["caption_preset"] = new                      # "" is a choice too: the engine's own look ("Standard"), picked by someone
    doc["brief"] = brief
    return [{**inv, "preset": old}] if had else [{**inv, "preset": old, "unset": True}]


def op_sound_design(doc, op, actor):
    """The sound plan of the cut (B6.5): what the mix is built from besides the voice. `design` None removes it, and the
    render then mixes as it did before plans existed."""
    old = copy.deepcopy(doc["sound"].get("design"))
    d = op.get("design")
    if d is not None and not isinstance(d, dict):
        raise OpError("sound.set_design: design is an object or null")
    if d is None:
        doc["sound"].pop("design", None)
    else:
        doc["sound"]["design"] = copy.deepcopy(d)
    return [{"op": "sound.set_design", "design": old}]


def _sfx_restore(doc, sid, value):
    lst = [s for s in doc["sound"]["sfx"] if s["id"] != sid]
    if value is not None:
        lst.append(copy.deepcopy(value))
    doc["sound"]["sfx"] = sorted(lst, key=lambda s: (s["at_sample"], s["id"]))


def op_sfx_add(doc, op, actor):
    _need(op, "at_sample")
    sid = op.get("id") or new_id("sfx")
    if any(s["id"] == sid for s in doc["sound"]["sfx"]):
        raise OpError(f"sfx {sid} exists")
    _sfx_restore(doc, sid, {"id": sid, "at_sample": int(op["at_sample"]), "kind": op.get("kind", "hit"), "gain_db": float(op.get("gain_db", -14.0)),
                            "label": str(op.get("label", ""))})
    op["id"] = sid
    return [{"op": "sfx.restore", "id": sid, "value": None}]


def op_sfx_set(doc, op, actor):
    _need(op, "id")
    old = next((s for s in doc["sound"]["sfx"] if s["id"] == op["id"]), None)
    if old is None:
        raise OpError(f"no sfx {op['id']!r}")
    new = dict(old, **{k: op[k] for k in ("at_sample", "kind", "gain_db", "label") if k in op})
    _sfx_restore(doc, op["id"], new)
    return [{"op": "sfx.restore", "id": op["id"], "value": copy.deepcopy(old)}]


def op_sfx_remove(doc, op, actor):
    _need(op, "id")
    old = next((s for s in doc["sound"]["sfx"] if s["id"] == op["id"]), None)
    if old is None:
        raise OpError(f"no sfx {op['id']!r}")
    _sfx_restore(doc, op["id"], None)
    return [{"op": "sfx.restore", "id": op["id"], "value": copy.deepcopy(old)}]


def op_sfx_restore(doc, op, actor):
    old = next((copy.deepcopy(s) for s in doc["sound"]["sfx"] if s["id"] == op["id"]), None)
    _sfx_restore(doc, op["id"], op["value"])
    return [{"op": "sfx.restore", "id": op["id"], "value": old}]


def op_deliverable_set(doc, op, actor):
    """Set the aspect ratios to render. Render only what was asked for: there is no default beyond 9:16."""
    old = copy.deepcopy(doc["deliverables"])
    if "value" in op:  # the inverse form
        doc["deliverables"] = copy.deepcopy(op["value"])
        return [{"op": "deliverable.set", "value": old}]
    _need(op, "aspects")
    bad = [a for a in op["aspects"] if a not in ASPECTS]
    if bad or not op["aspects"]:
        raise OpError(f"deliverable.set: aspects from {', '.join(ASPECTS)}")
    keep = {d["aspect"]: d for d in old}
    pl = op.get("placements", {})
    doc["deliverables"] = [dict(keep.get(a) or {"id": new_id("dlv"), "aspect": a, "masters": ["h264", "prores"]},
                                placement=pl.get(a) or (keep.get(a) or {}).get("placement") or DEFAULT_PLACEMENT.get(a, ""))
                           for a in op["aspects"]]
    return [{"op": "deliverable.set", "value": old}]


def op_project_set(doc, op, actor):
    old = {k: copy.deepcopy(doc.get(k)) for k in ("name", "brief", "brand") if k in op}
    for k in old:
        doc[k] = copy.deepcopy(op[k])
    return [{"op": "project.set", **old}]


def op_recipe_set(doc, op, actor):
    """Replace the recipe (for a film project: the spec it renders from)."""
    _need(op, "value")
    old = copy.deepcopy(doc.get("recipe"))
    doc["recipe"] = copy.deepcopy(op["value"])
    return [{"op": "recipe.set", "value": old}]


def op_asset_proxy(doc, op, actor):
    """Set (or clear, with null) an asset's proxy and its mapping to the original (B2.6)."""
    _need(op, "id", "proxy")
    if op["id"] not in doc["assets"]:
        raise OpError(f"no asset {op['id']!r}")
    old = copy.deepcopy(doc["assets"][op["id"]].get("proxy"))
    doc["assets"][op["id"]]["proxy"] = copy.deepcopy(op["proxy"])
    return [{"op": "asset.proxy", "id": op["id"], "proxy": old}]


OPS = {
    "timeline.shift": op_shift,
    "asset.proxy": op_asset_proxy,
    "asset.add": op_asset_add, "asset.remove": op_asset_remove, "asset.restore": op_asset_restore,
    "item.insert": op_item_insert, "item.remove": op_item_remove, "item.replace_source": op_item_replace_source,
    "item.trim": op_item_trim, "item.move": op_item_move, "item.set": op_item_set, "item.restore": op_restore,
    "effect.add": op_effect_add, "effect.set": op_effect_set, "effect.remove": op_effect_remove,
    "caption.add": op_caption_add, "caption.set_text": op_caption_set_text, "caption.retime": op_caption_retime,
    "caption.remove": _generic("caption", "cap", ())[2], "caption.restore": op_restore, "captions.replace": op_captions_replace, "captions.set_style": op_captions_style,
    "title.add": title_add, "title.set": title_set, "title.remove": title_remove, "title.restore": op_restore,
    "motion.add": motion_add, "motion.set": motion_set, "motion.remove": motion_remove, "motion.restore": op_restore,
    "sound.set_music": op_music_set, "sound.set_design": op_sound_design, "sfx.add": op_sfx_add, "sfx.set": op_sfx_set, "sfx.remove": op_sfx_remove, "sfx.restore": op_sfx_restore,
    "deliverable.set": op_deliverable_set,
    "constraint.add": op_constraint_add, "constraint.remove": op_constraint_remove, "constraint.restore": op_restore,
    "project.set": op_project_set, "recipe.set": op_recipe_set,
}


def apply_one(doc: dict, op: dict, actor: dict) -> list[dict]:
    """Apply one operation to `doc` in place; return the operations that undo it (to be applied in order)."""
    if not isinstance(op, dict) or op.get("op") not in OPS:
        raise OpError(f"unknown operation {op.get('op') if isinstance(op, dict) else op!r} (known: {', '.join(sorted(OPS))})")
    # Undoing a batch that added a protection removes it again. A person at a terminal (kind human) may always. Luigi
    # itself (kind system, folding an agent's own still-open change) and a person on the review page (kind ui, rejecting
    # or undoing a change) may remove only a protection an agent's batch set: `by_kind` is written when the protection is
    # made and an id can never be reused, so it cannot be forged. A protection a person set, or one from before
    # `by_kind` existed, is removed by kind human only. Agents (agent, assistant) never remove one; no client picks its kind.
    if op["op"] == "constraint.restore" and op.get("value") is None and actor.get("kind") != HUMAN:
        made_by = (doc["constraints"].get(op.get("id")) or {}).get("by_kind")
        if actor.get("kind") not in ("ui", "system") or made_by not in ("agent", "assistant"):
            raise OpError("only a person can remove a protected constraint (actor kind 'human')")
    if op["op"] == "constraint.restore" and op.get("value") is not None and op.get("id") in doc["constraints"] and actor.get("kind") != HUMAN \
            and doc["constraints"][op["id"]] != op["value"]:
        raise OpError("only a person can change a protected constraint (actor kind 'human')")
    return OPS[op["op"]](doc, op, actor)
