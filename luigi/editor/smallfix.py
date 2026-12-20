"""Small fixes an agent may apply directly (Ravindra, 2 Dec 2026: "let an agent apply small fixes directly").

Everything else an agent changes is a proposal a person accepts. A small fix is applied at once, shown in the review
app's Changes list as applied by that agent with one-click undo, and counted on the run. This file is the whole list
and the line around it, so it can be read and moved in one place.

What counts (and nothing else):
1. A caption put back to what was said: after the fix the captions' words are exactly the transcript's words for the
   cut, written as Luigi's own caption builder writes them (a wrong, missing or extra word; a page rebuilt from the
   words; two pages joined or split without changing a word). Case and punctuation are not the agent's to restyle,
   and everything on screen is a word here: an emoji or a row of stars is not "nothing" because it has no letter.
2. A caption's timing nudged by at most NUDGE_FRAMES frames at either end, measured against where its words were
   when the run started (or, for words put back, where they are said), page by page in order: a new id or a new page
   does not escape it, and two nudges in one run do not add up.
A caption keeps the fields a caption has and no others, and its edited mark is never cleared or passed to someone else.
3. The critic's repair of a measured technical defect, of the kinds in CRITIC_CODES: a cut inside a word, a caption
   that flashes by, a last caption on the film's final frame, a film length the subtitle file cannot represent. Such a
   repair may move a cut by at most CUT_FRAMES frames at either end.

Never a small fix: choosing, swapping, adding, removing or reordering a shot; any title or other written copy; sound;
effects; anything on a protected object; a caption a person edited by hand; a protection; anything a review note asks
for (that is feedback, and a proposal). The checks below are on the result, not on the caller's description of it.
"""
from __future__ import annotations

from ..project.diff import changes, props
from ..project.ops import person_edited
from ..project.schema import rate_of
from . import material

OPS = {"caption.set_text", "caption.retime", "caption.add", "caption.remove", "captions.replace", "item.trim"}
CRITIC_CODES = {"cut_in_word", "caption_flash", "caption_end", "length_rounding"}
NUDGE_FRAMES, CUT_FRAMES = 3, 8
CAP_KEYS, WORD_KEYS = {"tl", "text", "words", "from", "edited", "edited_by"}, {"w", "in", "out"}
WORDS = ("A caption put back to what was said (its words become the transcript's words)", f"A caption's timing moved by at most {NUDGE_FRAMES} frames",
         f"The critic's repair of a cut inside a word, a caption that flashes by, a last caption on the final frame, or a film length the subtitle file cannot hold "
         f"(a cut moves by at most {CUT_FRAMES} frames)")
NEVER = "Never: a shot chosen, swapped, added, removed or reordered; titles or other written copy; sound; effects; a protected object; a caption you edited by hand."


def moved_only(kind: str, old: dict, new: dict) -> bool:
    """The object is the same and only sits earlier or later (a ripple): same length, same words, same everything else."""
    if kind not in ("item", "caption", "title", "motion") or props(kind, old, new) - {"timing"}:
        return False
    if (old["tl"]["out"] - old["tl"]["in"]) != (new["tl"]["out"] - new["tl"]["in"]):
        return False
    by = new["tl"]["in"] - old["tl"]["in"]
    return [(w.get("w"), w["in"] + by, w["out"] + by) for w in old.get("words", [])] == [(w.get("w"), w["in"], w["out"]) for w in new.get("words", [])]


def _flat(caps: dict) -> list[dict]:
    """Every token of the caption pages in time order (a symbol with no letter in it is a token too: it is drawn on
    screen), with its own time, its page's time and whether it opens the page."""
    out = []
    for cid, c in sorted(caps.items(), key=lambda kv: (kv[1]["tl"]["in"], kv[0])):
        first = True
        for w in c.get("words") or []:
            out.append({"w": str(w.get("w", "")), "cap": cid, "in": w["in"], "out": w["out"], "cap_in": c["tl"]["in"], "cap_out": c["tl"]["out"], "first": first})
            first = False
        if not first:
            out[-1]["last"] = True
    return out


def _first_letter(tok: str) -> set[str]:
    return {tok, tok[:1].lower() + tok[1:], tok[:1].upper() + tok[1:]}


def _key(tok: str) -> str:
    """What makes two tokens the same word: its letters and digits, or, for a token that has none, the token itself."""
    return material.norm(tok) or tok


def _caption_problems(before: dict, after: dict, mat: dict, slack: int, origin: dict | None = None, origin_slack: int = 0) -> list[str]:
    """Why the caption pages after the change are not the pages before with a small fix. Checked page by page in order
    and word by word, so an id, a case or an extra field changes nothing about what is allowed."""
    out = []
    cb, ca = before["captions"], after["captions"]
    changed = {cid: c for cid, c in ca.items() if cb.get(cid) != c}
    # 1. a caption has a caption's fields and no others, and its words are its text
    froms = {c.get("from") for c in cb.values()} | {None}
    for cid, c in changed.items():
        extra = sorted(set(c) - CAP_KEYS) + sorted({k for w in c.get("words") or [] for k in set(w) - WORD_KEYS})
        if extra:
            out.append(f"caption {cid} has a field that is not part of a caption ({', '.join(extra)})")
        if " ".join(str(w.get("w", "")) for w in c.get("words") or []) != c.get("text"):
            out.append(f"the words of caption {cid} are not its text")
        if (cid in cb and c.get("from") != cb[cid].get("from")) or c.get("from") not in froms:
            out.append(f"caption {cid} names evidence it did not come from")
    # 2. a person's hand edit stays exactly as it is (it may only ride along when the cut ripples), and the mark is not moved
    for cid, c in cb.items():
        n = ca.get(cid)
        if person_edited(c) and n != c and not (n is not None and moved_only("caption", c, n)):
            out.append(f"caption {cid} was edited by a person")
    for cid, c in changed.items():
        old = cb.get(cid)
        mark, was = (bool(c.get("edited")), c.get("edited_by")), (bool(old.get("edited")), old.get("edited_by")) if old else (False, None)
        if old is None and person_edited(c):
            out.append(f"caption {cid} is marked as edited by a person, which only a person's own edit does")
        elif old is not None and mark != was and not (not was[0] and mark[0] and mark[1] in ("agent", "assistant") and c.get("text") != old.get("text")):
            if not person_edited(old):
                out.append(f"the edited mark of caption {cid} was changed")
    # 3. the words stay as they were, or become exactly what is said, as the caption builder writes it
    fb, fa = _flat(cb), _flat(ca)
    nb, na = [_key(w["w"]) for w in fb], [_key(w["w"]) for w in fa]
    built: list[dict] = []
    if na != nb or [w["w"] for w in fa] != [w["w"] for w in fb]:
        from . import assemble
        try:
            built = _flat(assemble.caption_pages(after, mat))
        except Exception:  # noqa: BLE001 (no transcript to build from: then nothing can be "put back")
            built = []
    ref = fb if na == nb else built if [_key(w["w"]) for w in built] == na else None
    if ref is None:                                    # neither what was there nor what the caption builder writes from the transcript
        out.append("the captions' words would differ from what is said in the cut")
    else:
        for i, w in enumerate(fa):
            ok = {ref[i]["w"]} | ({built[i]["w"]} if len(built) == len(fa) and _key(built[i]["w"]) == na[i] else set())
            if na == nb and fb[i]["first"] != w["first"]:    # a word that now opens a page, or no longer does, may change its first letter
                ok |= _first_letter(fb[i]["w"])
            if w["w"] not in ok:
                out.append(f"the caption text \"{w['w']}\" is a restyle (case or punctuation), not a caption put back to what was said")
                break
    # 4. a page stays where its words are: at most NUDGE_FRAMES from where they were (plus what a repaired cut moved)
    fo = _flat(origin["captions"]) if origin is not None else []
    if ref is fb and [_key(w["w"]) for w in fo] == na:   # the same words as when the run started: measured from there, so nudges do not add up
        ref, slack = fo, origin_slack
    if ref is not None and len(ref) == len(fa):
        n, at = NUDGE_FRAMES + slack, {}
        for i, w in enumerate(fa):
            at.setdefault(w["cap"], [i, i])[1] = i
        for cid, (i, j) in at.items():
            if cid not in changed:
                continue
            tl = ca[cid]["tl"]
            # a page that starts (ends) where a page did starts (ends) there; one that starts (ends) inside an old page does so at that word
            lo_in = ref[i]["cap_in"] if ref[i]["first"] else ref[i]["in"]
            lo_out = ref[j]["cap_out"] if ref[j].get("last") else ref[j]["out"]
            hi_out = lo_out if ref[j].get("last") else max(lo_out, ref[j + 1]["in"])
            if not (lo_in - n <= tl["in"] <= lo_in + n and lo_out - n <= tl["out"] <= hi_out + n):
                out.append(f"caption {cid} moves by more than {NUDGE_FRAMES} frames")
    return out


def _cut_moves(a: dict, b: dict) -> int:
    return sum(abs(b["items"][k]["src"]["in"] - it["src"]["in"]) + abs(b["items"][k]["src"]["out"] - it["src"]["out"]) for k, it in a["items"].items() if k in b["items"])


def problems(before: dict, after: dict, ops: list[dict], mat: dict, reported: dict[str, list[str]], origin: dict | None = None) -> list[str]:
    """Why this batch is not a small fix (empty: it is). `reported` maps the critic's small-code defect ids of the last
    inspection of this revision to the objects each names. `origin` is the project as it stood when the run started:
    caption timing is measured from there."""
    out = []
    names = {o.get("op") for o in ops}
    if names - OPS:
        out.append(f"{', '.join(sorted(str(n) for n in names - OPS))} is not a small fix")
    protected = {next(iter(k["target"].values())) for k in before["constraints"].values()}
    named = {o for objs in reported.values() for o in objs}
    r = rate_of(after)
    slack = 0
    for kind, oid, old, new in changes(before, after):
        if oid in protected and not (old is not None and new is not None and moved_only(kind, old, new)):   # a ripple may move it; nothing else
            out.append(f"{kind} {oid} is protected")
        if kind == "item":
            if old is None or new is None:
                out.append("a shot was added or removed")
                continue
            same = all(old.get(k) == new.get(k) for k in ("asset", "track", "effects", "audio", "hold", "label"))
            d_in, d_out = abs(new["src"]["in"] - old["src"]["in"]), abs(new["src"]["out"] - old["src"]["out"])
            if not same:
                out.append(f"shot {oid} was changed in more than its cut points")
            elif d_in or d_out:
                slack += d_in + d_out
                if oid not in named:
                    out.append(f"the cut of shot {oid} is not one the critic reported on this revision")
                if max(d_in, d_out) > CUT_FRAMES:
                    out.append(f"the cut of shot {oid} moves by {max(d_in, d_out)} frames (at most {CUT_FRAMES})")
        elif kind in ("title", "motion"):
            if old is None or new is None or {k: v for k, v in old.items() if k != "tl"} != {k: v for k, v in new.items() if k != "tl"} or \
                    (old["tl"]["out"] - old["tl"]["in"]) != (new["tl"]["out"] - new["tl"]["in"]):
                out.append(f"{kind} {oid} was changed")
        elif kind == "sfx":                            # a rippled cut carries the accents after it along, as it does titles; nothing else about one may change
            if old is None or new is None or {k: v for k, v in old.items() if k != "at_sample"} != {k: v for k, v in new.items() if k != "at_sample"}:
                out.append(f"{kind} {oid} was changed")
        elif kind != "caption":
            out.append(f"{kind} {oid} was changed")
    out += _caption_problems(before, after, mat, slack, origin, _cut_moves(origin, after) if origin is not None else 0)
    if abs(after["sequence"]["duration"] - before["sequence"]["duration"]) > 2 * CUT_FRAMES * max(1, sum(1 for o in ops if o.get("op") == "item.trim")):
        out.append(f"the film's length changes by {float(r.seconds(abs(after['sequence']['duration'] - before['sequence']['duration']))):.2f} s")
    return list(dict.fromkeys(out))
