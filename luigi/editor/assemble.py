"""B6.4 Assembly and craft: a checked blueprint becomes one batch of typed operations on the canonical timeline.

The choices are restrained by default: straight cuts, the speaker's own sound, captions made from the words that were
said, a cutaway only where the blueprint names one, music under the voice only when the project has it, and no effect
unless a beat names one with its reason. Declared product imagery is protected so later edits cannot restyle or swap it.
"""
from __future__ import annotations

import copy

from ..edit import screentext
from ..project import captions as C
from ..project.ids import new_id
from ..project.ops import apply_one
from ..project.schema import rate_of, recompute
from ..project.timebase import AUDIO_RATE, Rate
from . import material
from . import sound as sound_plan

ACTOR = {"kind": "system", "name": "editor"}


def clear_ops(doc: dict) -> list[dict]:
    """Operations that empty the timeline (a new draft replaces the old cut; assets and constraints by people stay)."""
    ops = [{"op": "item.remove", "id": i} for i, it in sorted(doc["items"].items(), key=lambda kv: -kv[1]["tl"]["in"])]
    ops += [{"op": "title.remove", "id": t} for t in doc["titles"]]
    ops += [{"op": "motion.remove", "id": m} for m in doc["motion"]]
    ops += [{"op": "sfx.remove", "id": s["id"]} for s in doc["sound"]["sfx"]]
    if doc["sound"].get("music"):
        ops.append({"op": "sound.set_music", "asset": None})
    if doc["sound"].get("design"):
        ops.append({"op": "sound.set_design", "design": None})
    return ops


def caption_pages(doc: dict, mat: dict) -> dict:
    """Caption pages for the timeline as it stands, from the words said in each V1 shot."""
    words = C.source_words_on_timeline(doc, material.transcripts(mat))
    if not words:
        return {}
    ev = next((t["evidence"] for t in mat["transcript"].values()), None)
    try:
        return _inside(C.pages_from_words(doc, words, ev), doc["sequence"]["duration"])
    except Exception:  # noqa: BLE001 (no type pack or font on this machine: plain pages of up to five words)
        r, out, prev = rate_of(doc), {}, 0
        for i in range(0, len(words), 5):
            ws = []
            for x in words[i:i + 5]:
                a = max(r.frames(x["start"]), prev)
                b = max(r.frames(x["end"]), a + 1)
                ws.append({"w": str(x["word"]).strip(), "in": a, "out": b})
                prev = b
            out[new_id("cap")] = {"tl": {"in": ws[0]["in"], "out": ws[-1]["out"]}, "text": " ".join(w["w"] for w in ws), "words": ws, "from": ev, "edited": False}
        return out


def _inside(pages: dict, end: int) -> dict:
    """The last page ends a frame before the film does (the subtitle file rounds its times and must not run past the end)."""
    for c in pages.values():
        if end > 2 and c["tl"]["out"] >= end and c["tl"]["out"] - c["tl"]["in"] > 2:
            c["tl"]["out"] = end - 1
            for w in c.get("words", []):
                w["out"] = min(w["out"], end - 1)
                w["in"] = min(w["in"], w["out"] - 1)
    return pages


def round_tail(doc: dict, frames: int | None = None) -> int:
    """How many frames to drop from the end so the film's length in seconds has at most two decimals (the render's subtitle
    file rounds its times to hundredths, and a last line that ends after the film fails the render's check). 0 when it does
    already, or when no small trim gets there (a 29.97 fps film)."""
    r = rate_of(doc)
    n = doc["sequence"]["duration"] if frames is None else frames
    for k in range(0, 6):
        t = float(r.seconds(n - k))
        if n - k > 0 and abs(t - round(t, 2)) < 1e-6:
            return k
    return 0


def caption_ops(doc: dict, mat: dict) -> list[dict]:
    pages = caption_pages(doc, mat)
    return [{"op": "captions.replace", "captions": pages}] if pages != doc["captions"] else []


def build(bp: dict, doc: dict, mat: dict, replace: bool = True) -> dict:
    """{ops, beats: {beat id: item id}, cutaways, summary, evidence}. Nothing is written here."""
    sr = rate_of(doc)
    ops = clear_ops(doc) if replace and doc["items"] else []
    work = copy.deepcopy(doc)
    for op in ops:
        apply_one(work, copy.deepcopy(op), ACTOR)
    new: list[dict] = []
    beat_items, cut_items, evidence = {}, {}, []
    snd_plan = sound_plan.plan(bp, doc, mat)           # B6.5: what is heard per beat; a cutaway keeps its own sound when the plan says so
    at = 0
    total = sum(Rate.parse(doc["assets"][b["asset"]].get("rate") or doc["sequence"]["rate"]).to(b["src"]["out"] - b["src"]["in"], sr) for b in bp["beats"])
    drop = round_tail(doc, total)                      # taken from the last line's tail (the pad after its last word)
    for bi, b in enumerate(bp["beats"]):
        iid = new_id("itm")
        ar = Rate.parse(doc["assets"][b["asset"]].get("rate") or doc["sequence"]["rate"])
        s_out = b["src"]["out"] - (sr.to(drop, ar) if bi == len(bp["beats"]) - 1 and b["src"]["out"] - b["src"]["in"] > 12 else 0)
        n = ar.to(s_out - b["src"]["in"], sr)
        new.append({"op": "item.insert", "id": iid, "track": "V1", "asset": b["asset"], "src": {"in": b["src"]["in"], "out": s_out},
                    "tl": {"in": at, "out": at + n}, "label": b["role"], "audio": {"from": "self", "role": "dialogue"}})
        beat_items[b["id"]] = iid
        evidence += b.get("evidence", [])
        c = b.get("cutaway")
        if c:
            cid = new_id("itm")
            car = Rate.parse(doc["assets"][c["asset"]].get("rate") or doc["sequence"]["rate"])
            cn = min(sr.frames(float(c["seconds"])), n - 2)
            c_in = car.frames(float(c["src_in_s"]))
            c_at = at + max(1, sr.frames(float(c.get("offset_s", 0.5))))
            if cn >= 6:
                new.append({"op": "item.insert", "id": cid, "track": "V2", "asset": c["asset"], "src": {"in": c_in, "out": c_in + sr.to(cn, car)},
                            "tl": {"in": c_at, "out": c_at + cn}, "label": "product" if c.get("product") else "b-roll",
                            "audio": {"from": "self", "role": "product"} if snd_plan["cutaway_audio"].get(b["id"]) else {"from": "none", "role": "none"}})
                cut_items[b["id"]] = cid
                evidence += c.get("evidence", [])
        at += n
    for e in bp.get("effects") or []:
        if e.get("beat") in beat_items and e.get("cap"):
            new.append({"op": "effect.add", "item": beat_items[e["beat"]], "cap": e["cap"], "params": screentext.render_params(e.get("params") or {})})
    for op in new:
        apply_one(work, copy.deepcopy(op), ACTOR)
    recompute(work)
    caps = caption_pages(work, mat)
    if caps or work["captions"]:
        new.append({"op": "captions.replace", "captions": caps})
    cap_ = bp.get("captions") or {}
    want = str(cap_.get("preset") or "")
    chosen = bool(want) or bool(cap_.get("chosen"))    # Standard ("") counts when somebody chose it
    if chosen and (want != ((doc.get("brief") or {}).get("caption_preset") or "") or "caption_preset" not in (doc.get("brief") or {})):
        new.append({"op": "captions.set_style", "preset": want})
    by_id = {b["id"]: b for b in bp["beats"]}
    title_at: dict = {}
    for t in bp.get("titles") or []:
        it = work["items"].get(beat_items.get(t.get("beat")) or "")
        if it is None:
            continue
        n = min(sr.frames(float(t.get("seconds", 2.5))), it["tl"]["out"] - it["tl"]["in"])
        title_at[t.get("beat")] = float(sr.seconds(it["tl"]["out"] - n))
        new.append({"op": "title.add", "tl": {"in": it["tl"]["out"] - n, "out": it["tl"]["out"]}, "text": t["text"], "role": t.get("role", "cta"),
                    "label": f"{t.get('role', 'cta')} ({t.get('origin', 'generated')} copy)"})
    snd = bp.get("sound") or {}
    if snd.get("music") in doc["assets"]:
        new.append({"op": "sound.set_music", "asset": snd["music"], "start_sample": 0, "gain_db": float(snd.get("gain_db", -18.0))})
    for s in snd.get("sfx") or []:
        new.append({"op": "sfx.add", "at_sample": int(float(s["at_s"]) * AUDIO_RATE), "kind": s.get("kind", "hit"), "gain_db": float(s.get("gain_db", -14.0)),
                    "label": str(s.get("label", ""))})
    new += sound_plan.ops(snd_plan, title_at)
    for pr in bp.get("protect") or []:
        target = cut_items.get(pr.get("beat")) if pr.get("what") == "cutaway" else beat_items.get(pr.get("beat"))
        if target:
            for prop in ("source", "effects") if pr.get("property") == "source" else (pr.get("property", "*"),):
                new.append({"op": "constraint.add", "target": {"id": target}, "property": prop,
                            "instruction": f"{pr.get('why') or 'protected by the brief'}: keep this shot's {prop}"})
    total = float(sr.seconds(at))
    roles = ", ".join(f"{by_id[k]['role']}" for k in beat_items)
    summary = (f"First cut ({bp['recipe']}): {len(beat_items)} lines ({roles}), {len(cut_items)} cutaway(s), {len(caps)} caption pages, {total:.1f} s; "
               f"sound: {snd_plan['summary']}")
    return {"ops": ops + new, "beats": beat_items, "cutaways": cut_items, "summary": summary, "evidence": sorted(set(evidence)), "seconds": round(total, 2),
            "sound": snd_plan}
