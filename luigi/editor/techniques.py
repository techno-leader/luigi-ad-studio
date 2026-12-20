"""B6.5 The technique library, small and in the background: a catalogue, a usage log per brand, and a novelty check.

Earlier Luigi kept a library of techniques and a rule that a brand's new video must not look like its last ones. Here:

- **The catalogue** is what the engine already has, not a second list to maintain: every caption style
  (`luigi/edit/text/captions.py`), every capability an edit can name as an effect or a motion layer (the registry),
  and the sound layers of the sound plan.
- **The usage log** records, per brand, which techniques and which caption style each cut used when a person accepted
  it. Nothing is asked of the person to keep it.
- **The novelty check** runs when a plan is made. A cut's "look" is its caption style and its effects (sound layers and
  b-roll are craft every cut has, so they do not count). If the look would be the same as the brand's last cut and
  nobody chose the caption style, Luigi picks another style that fits and says why on the plan; the person can put
  the old one back there. A style the person, the brief or the brand policy chose is never changed: it is noted as the
  house style. A technique used in every one of the last three cuts is noted too ("house style or rut?").

It never makes a plan wait, never adds a question, and never blocks a build.
"""
from __future__ import annotations

import json
import time

from ..project.ids import new_id

RECENT = 3
SOUND = {"sound:room_tone": "Room tone from the footage", "sound:broll_sound": "The b-roll's own sound", "sound:type_accent": "An accent on type",
         "sound:music_bed": "A music bed, ducked", "sound:cut_whoosh": "A whoosh on every cut"}
PINNED = ("stated", "preference", "policy")            # where a caption style came from when somebody chose it


def catalogue() -> dict:
    """id -> {name, family, summary}: the engine's own list."""
    from ..edit.registry import all_caps
    from ..edit.text.captions import PRESETS

    out = {"caption:standard": {"name": "Standard captions", "family": "caption", "summary": "the engine's own caption look"}}
    for k, v in PRESETS.items():
        out[f"caption:{k}"] = {"name": v["name"], "family": "caption", "summary": v.get("family", ""), "fit": v.get("fit", {})}
    for name, cap in all_caps().items():
        out[f"effect:{name}"] = {"name": name, "family": "effect", "summary": cap.summary}
    for k, v in SOUND.items():
        out[k] = {"name": v, "family": "sound", "summary": ""}
    out["structure:broll"] = {"name": "B-roll over the lines", "family": "structure", "summary": ""}
    return out


def name_of(tid: str) -> str:
    c = catalogue().get(tid)
    return c["name"] if c else tid.split(":", 1)[-1]


def brand_of(doc: dict) -> str:
    return str(doc.get("brand") or (doc.get("brief") or {}).get("policy") or "default").strip().lower() or "default"


def stack_of_doc(doc: dict) -> list[str]:
    """The techniques a cut uses, read from the project itself."""
    out = {"caption:" + (((doc.get("brief") or {}).get("caption_preset")) or "standard")} if doc.get("captions") else set()
    for it in doc.get("items", {}).values():
        out |= {f"effect:{e['cap']}" for e in it.get("effects", []) if e.get("on", True) and e.get("cap")}
    out |= {f"effect:{m['cap']}" for m in doc.get("motion", {}).values() if m.get("cap")}
    snd = doc.get("sound") or {}
    des = snd.get("design") or {}
    v2 = [it for it in doc.get("items", {}).values() if it.get("track") == "V2"]
    if (des.get("room_tone") or {}).get("on"):
        out.add("sound:room_tone")
    if any((it.get("audio") or {}).get("from") == "self" for it in v2):
        out.add("sound:broll_sound")
    if snd.get("sfx"):
        out.add("sound:type_accent")
    if snd.get("music"):
        out.add("sound:music_bed")
    if des.get("cut_whoosh") or (not des and doc.get("items")):
        out.add("sound:cut_whoosh")
    if v2:
        out.add("structure:broll")
    return sorted(out)


def stack_of_blueprint(bp: dict, snd: dict | None = None) -> list[str]:
    out = {"caption:" + ((bp.get("captions") or {}).get("preset") or "standard")}
    out |= {f"effect:{e['cap']}" for e in bp.get("effects") or [] if e.get("cap")}
    out |= {f"effect:{m['cap']}" for m in bp.get("motion") or [] if isinstance(m, dict) and m.get("cap")}
    d = (snd or {}).get("design") or {}
    if (d.get("room_tone") or {}).get("on"):
        out.add("sound:room_tone")
    if any((snd or {}).get("cutaway_audio", {}).values()):
        out.add("sound:broll_sound")
    if (snd or {}).get("sfx"):
        out.add("sound:type_accent")
    if (bp.get("sound") or {}).get("music"):
        out.add("sound:music_bed")
    if d.get("cut_whoosh"):
        out.add("sound:cut_whoosh")
    if any(b.get("cutaway") for b in bp.get("beats") or []):
        out.add("structure:broll")
    return sorted(out)


def look(stack: list[str]) -> list[str]:
    """The part of a stack that makes two cuts look alike: the caption style and the effects."""
    return sorted(t for t in stack if t.startswith(("caption:", "effect:")))


# ---------------------------------------------------------------- the usage log
def log_use(store, doc: dict, pid: str, rev: int, by: str, source: str = "accepted") -> dict:
    """One row per project: the cut as it was last accepted. A later accepted change to the same project replaces it."""
    stack, brand = stack_of_doc(doc), brand_of(doc)
    with store.tx() as db:
        db.execute("DELETE FROM editor_technique_use WHERE project=?", (pid,))
        db.execute("INSERT INTO editor_technique_use (id, brand, project, rev, stack, source, recorded_by, t) VALUES (?,?,?,?,?,?,?,?)",
                   (new_id("tqu"), brand, pid, int(rev), json.dumps(stack), source, by, time.time()))
    return {"brand": brand, "stack": stack}


def recent(store, brand: str, exclude_project: str | None = None, n: int = RECENT) -> list[dict]:
    rows = store.q("SELECT project, rev, stack, t FROM editor_technique_use WHERE brand=? AND project IS NOT ? ORDER BY t DESC, rowid DESC LIMIT ?", (brand, exclude_project, n))
    return [{"project": r["project"], "rev": r["rev"], "stack": json.loads(r["stack"]), "t": r["t"]} for r in rows]


def history(store, brand: str | None = None, limit: int = 40) -> list[dict]:
    q, args = "SELECT * FROM editor_technique_use", []
    if brand:
        q, args = q + " WHERE brand=?", [brand]
    return [dict(r) | {"stack": json.loads(r["stack"])} for r in store.q(q + " ORDER BY t DESC LIMIT ?", (*args, limit))]


# ---------------------------------------------------------------- the novelty check
def check(stack: list[str], rec: list[dict]) -> dict:
    """How this stack sits against the brand's recent cuts. Nothing here refuses anything: it is what the plan says."""
    lk = look(stack)
    last = look(rec[0]["stack"]) if rec else None
    streaks = sorted(t for t in lk if len(rec) >= RECENT and all(t in r["stack"] for r in rec[:RECENT]))
    seen = {t for r in rec for t in r["stack"]}
    return {"cuts_compared": len(rec), "same_look_as_last": bool(rec) and lk == last, "streaks": streaks, "fresh": sorted(t for t in lk if rec and t not in seen)}


def alternatives(current: str, rec: list[dict], fit: str = "ugc", n: int = 3) -> list[dict]:
    """Caption styles that would make this cut differ: not the current one, not used in the brand's recent cuts, never
    one the catalogue marks as one to avoid for this kind of ad; the strongest fit first."""
    from ..edit.text.captions import PRESETS

    used = {t for r in rec for t in r["stack"] if t.startswith("caption:")}
    rank = {"strong": 0, "ok": 1}
    opts = [(rank[(v.get("fit") or {}).get(fit, "ok")], k) for k, v in PRESETS.items()
            if (v.get("fit") or {}).get(fit, "ok") in rank and f"caption:{k}" not in used and k != current]
    return [{"preset": k, "name": PRESETS[k]["name"], "family": PRESETS[k].get("family", "")} for _, k in sorted(opts)[:n]]


def choose(store, doc: dict, pid: str, bp: dict, brief: dict, policy: dict, snd: dict | None = None) -> dict:
    """Called when Luigi drafts a blueprint: if the look would repeat the brand's last cut and nobody chose the caption
    style, pick another and say why. Returns the note kept on the blueprint (`techniques`), and sets the caption style
    on the blueprint when it changed it."""
    brand = brand_of(doc)
    rec = recent(store, brand, exclude_project=pid)
    cur = (bp.get("captions") or {}).get("preset") or ""
    src = (brief.get("source") or {}).get("caption_preset")
    pinned = src in PINNED                             # a chosen style is a choice, Standard ("") included
    chk = check(stack_of_blueprint(bp, snd), rec)
    note = {"brand": brand, "was": cur, "picked": cur, "changed": False, "pinned_by": src if pinned else None, "reason": ""}
    if chk["same_look_as_last"] and not pinned:
        alts = alternatives(cur, rec, str(policy.get("caption_fit") or "ugc"))
        if alts:
            bp["captions"] = {**(bp.get("captions") or {}), "preset": alts[0]["preset"]}
            note.update(picked=alts[0]["preset"], changed=True,
                        reason=f"The last cut for {brand} used {name_of('caption:' + (cur or 'standard'))} with the same effects. This one uses {alts[0]['name']} so the two do not look alike.")
    bp["techniques"] = note
    return note


def review(store, doc: dict, pid: str, bp: dict, brief: dict, policy: dict, snd: dict | None = None) -> dict:
    """What the plan shows: the stack, how it sits against the brand's recent cuts, why Luigi picked what it picked,
    and the caption styles the person can switch to."""
    brand = brand_of(doc)
    rec = recent(store, brand, exclude_project=pid)
    stack = stack_of_blueprint(bp, snd)
    chk = check(stack, rec)
    note = bp.get("techniques") or {}
    cur = (bp.get("captions") or {}).get("preset") or ""
    src = (brief.get("source") or {}).get("caption_preset")
    words = []
    if not rec:
        words.append(f"No earlier cut is on record for {brand}, so there is nothing to compare with yet.")
    if note.get("changed"):
        words.append(note["reason"])
    elif chk["same_look_as_last"] and note.get("overridden"):
        words.append(f"Same look as the last cut for {brand}: you chose it on the plan.")
    elif chk["same_look_as_last"]:
        who = {"stated": "the brief names it", "preference": "it is your saved preference", "policy": "the brand policy sets it"}.get(src)
        words.append(f"Same look as the last cut for {brand}" + (f": kept, because {who} (house style)." if who else ": no other caption style fits that has not been used lately."))
    elif rec:
        words.append(f"The look differs from the last cut for {brand}.")
    for t in chk["streaks"]:
        words.append(f"{name_of(t)} has been in each of the last {RECENT} cuts: house style, or a rut?")
    opts = alternatives(cur, rec, str(policy.get("caption_fit") or "ugc"))
    if note.get("changed") and note.get("was") != cur:
        opts = [{"preset": note.get("was") or "", "name": name_of("caption:" + (note.get("was") or "standard")), "family": "as the last cut"}] + opts[:2]
    return {"brand": brand, "stack": [{"id": t, "name": name_of(t), "family": t.split(":", 1)[0]} for t in stack], "check": chk, "words": words,
            "caption": {"preset": cur, "name": name_of("caption:" + (cur or "standard")), "picked_by": "Luigi, for variety" if note.get("changed") else "you" if note.get("overridden") else {"stated": "the brief", "preference": "your saved preference", "policy": "the brand policy"}.get(src, "default")},
            "alternatives": opts, "recent": [{"project": r["project"], "look": [name_of(t) for t in look(r["stack"])]} for r in rec]}
