"""B6.3 The editorial blueprint: what the cut says and shows, beat by beat, before any timeline exists.

A recipe is the format's own rules (a testimonial ad needs a hook first and proof before the end line; a how-to keeps
its steps in the order they happen). A blueprint is a list of beats, each a spoken line with its exact source range
and evidence, an optional cutaway, and the reason it is there. Words are either `source` (what the person said, as
the transcript has it) or written copy (`brief`, `policy`, `generated`); the two are never mixed, and only source
words become captions.
"""
from __future__ import annotations

from .. import lang, safety
from ..project.timebase import Rate
from . import material, observe
from .policy import DEFAULT as POLICY_DEFAULT
from .policy import review as review_settings

RECIPES = {
    "testimonial_ad": {
        "name": "Creator testimonial or product ad",
        "roles": {"hook": (1, 1), "problem": (0, 2), "proof": (1, 4), "product": (0, 3), "cta": (0, 1)},
        "order": ["hook", "problem", "proof", "product", "cta"], "first": "hook", "source_order": False,
        # proof and product talk may come in either order or interleaved (many creators name the product, then show what it
        # did): what the format fixes is hook first, the problem before both, and the call to action last
        "rank": {"hook": 0, "problem": 1, "proof": 2, "product": 2, "cta": 3}, "order_words": "hook > problem > proof and product (either order) > cta",
        "duration_s": {"min": 15, "max": 60}, "hook_max_s": 8.0,
    },
    "howto": {
        "name": "How-to or recipe",
        "roles": {"intro": (0, 1), "step": (2, 12), "result": (0, 1), "cta": (0, 1)},
        "order": ["intro", "step", "result", "cta"], "first": None, "source_order": True,
        "duration_s": {"min": 15, "max": 90}, "hook_max_s": None,
    },
}
TEXT_ORIGINS = ("source", "brief", "policy", "preference", "person", "generated")   # person: reworded by the person on an approved plan   # everything but `source` is written copy, and says whose
MIN_BEAT_S, CUT_MIN_S, CUT_MAX_S = 1.0, 1.2, 3.5
# How the rule-based draft (and only the draft) shapes a creator ad's one-take cut. These are its defaults, not rules:
# the connected agent writes its own beats and the check never enforces any of them (Ravindra, 8 Dec 2026). A brief may
# change them for the draft with `draft_defaults`.
DRAFT_DEFAULTS = {
    "opener_only_first": True,     # a line that opens a video ("so today I'm sharing") is left out unless it is the first
    "closer_ends_cut": True,       # the first closing line ("before it sells out") ends the cut, when the cut is long enough by then
    "repeat_keeps": "later",       # of two lines said twice, the later saying is kept ("earlier" keeps the first)
    "opener_in_first_lines": 3,    # where the take's opening sentence is looked for
    "named_within": 0.25,          # the share of the cut the product should be named in for a start to score as early
    "length_fit": (0.9, 1.05),     # a candidate cut outside this share of the brief's length range is not proposed
    "skip_fragments": True,        # lines of under three words (flagged `fragment`) are left out
}
ADVICE_NAMED_WITHIN = 1 / 3        # the check's advice: the product named or shown in the first third (a warning only)


def _len(b: dict) -> float:
    return float(b["src"]["out_s"]) - float(b["src"]["in_s"])


def draft(cands: dict, brief: dict, policy: dict) -> dict:
    """The rule-based first blueprint: {blueprint, questions}. It is restrained on purpose: the strongest line per role
    by fixed rules, in the format's order, with a cutaway only over product talk and the middle."""
    recipe = brief.get("recipe") or "testimonial_ad"
    rc = RECIPES[recipe]
    lo, hi = float(brief["duration_s"]["min"]), float(brief["duration_s"]["max"])
    skip = {"unheard"} | ({"fragment"} if {**DRAFT_DEFAULTS, **(brief.get("draft_defaults") or {})}["skip_fragments"] else set())
    usable = [ln for ln in cands["lines"] if "retake_of" not in ln and ln["confidence"] >= 0.35 and MIN_BEAT_S <= ln["seconds"] <= 12.0
              and not skip & set(ln["flags"])]   # words a speech model wrote over silence are not lines
    clean_ = [ln for ln in usable if not {"burned text", "blank band"} & set(ln["flags"])]   # the creator's captions burned in; a flat strip in the picture
    if sum(ln["seconds"] for ln in clean_) >= lo:
        usable = clean_
    qs, beats, alts = [], [], {}
    cta = None
    target = lo + 0.35 * (hi - lo)

    def beat(ln, role, why):
        return {"id": f"b{len(beats) + 1}", "role": role, "line": ln["id"], "asset": ln["asset"], "src": dict(ln["src"]), "evidence": list(ln["evidence"]),
                "text": ln["text"], "text_origin": "source", "cutaway": None, "reason": why, "confidence": ln["confidence"],
                **({"needs_cover": True} if "dark" in ln["flags"] else {})}   # a voice with no picture (a voice-over file, a covered lens)

    if recipe == "howto":
        main = max({ln["asset"] for ln in usable} or {None}, key=lambda a: sum(x["words"] for x in usable if x["asset"] == a), default=None)
        pool = sorted((ln for ln in usable if ln["asset"] == main), key=lambda x: -x["roles"]["step"])
        chosen, total = [], 0.0
        for ln in pool:
            if total + ln["seconds"] <= target or len(chosen) < 2:
                chosen.append(ln)
                total += ln["seconds"]
        for ln in sorted(chosen, key=lambda x: x["src"]["in"]):
            beats.append(beat(ln, "step", f"step cue score {ln['roles']['step']}, kept in source order"))
    else:
        takes = [ln for ln in cands["lines"] if ln["confidence"] >= 0.35 and MIN_BEAT_S <= ln["seconds"] <= 12.0
                 and not skip & set(ln["flags"]) and not ({"burned text", "blank band"} & set(ln["flags"]) and usable is clean_)]
        one = _one_take(takes, lo, hi, target, brief, rc, cands["lines"], float(review_settings(policy)["cta_line_min"]))
    if recipe != "howto" and one:
        for role, lns, why in one:
            first, last = lns[0], lns[-1]
            b = beat(first, role, why)
            if len(lns) > 1:                           # a run of lines said one after another: one beat from the first to the last
                b["src"] = {"in": first["src"]["in"], "out": last["src"]["out"], "in_s": first["src"]["in_s"], "out_s": last["src"]["out_s"]}
                b["text"] = " ".join(x["text"] for x in lns)
                b["evidence"] = sorted({e for x in lns for e in x["evidence"]})
                b["confidence"] = round(min(x["confidence"] for x in lns), 2)
                if any("dark" in x["flags"] for x in lns):
                    b["needs_cover"] = True
            beats.append(b)
    elif recipe != "howto":
        hooks = sorted((ln for ln in usable if ln["seconds"] <= rc["hook_max_s"]), key=lambda x: (-x["roles"]["hook"], -x["confidence"]))
        if hooks:
            beats.append(beat(hooks[0], "hook", f"highest hook score ({hooks[0]['roles']['hook']}) among lines under {rc['hook_max_s']:.0f} s"))
            alts["hook"] = [{"line": h["id"], "text": h["text"], "score": h["roles"]["hook"]} for h in hooks[1:3]]
        used = {b["line"] for b in beats}
        ctas = sorted((ln for ln in usable if ln["id"] not in used and ln["roles"]["cta"] >= float(review_settings(policy)["cta_line_min"])), key=lambda x: (-x["roles"]["cta"], -x["src"]["in"]))
        cta = ctas[0] if ctas else None
        total = sum(_len(b) for b in beats) + (cta["seconds"] if cta else 0.0)
        body = sorted((ln for ln in usable if ln["id"] not in used and ln is not cta),
                      key=lambda x: -(max(x["roles"]["problem"], x["roles"]["proof"], x["roles"]["product"]) + 0.2 * x["confidence"]))
        counts = {"problem": 0, "proof": 0, "product": 0}
        picked = []
        for ln in body:
            role = max(("proof", "problem", "product"), key=lambda r: ln["roles"][r])
            if ln["roles"][role] <= 0 and total >= lo:
                continue
            if counts[role] >= rc["roles"][role][1] or total + ln["seconds"] > min(hi, max(target, lo)):
                continue
            counts[role] += 1
            total += ln["seconds"]
            picked.append((role, ln))
        # proof and product talk in the speaker's own order (the format lets them come in either order, and grouping
        # them by kind broke the story, B6 round two: "the products are not revealed in proper order"); the policy's
        # draft.problem_first opens the body on the problem (the format's order), or keeps the speaker's order throughout
        first = bool(((policy or {}).get("draft") or {}).get("problem_first", POLICY_DEFAULT["draft"]["problem_first"]))
        for role, ln in sorted(picked, key=lambda x: (first and x[0] != "problem", x[1]["asset"], x[1]["src"]["in"])):
            beats.append(beat(ln, role, f"{role} score {ln['roles'][role]}, in the speaker's order"))
        if cta:
            beats.append(beat(cta, "cta", f"spoken call to action (score {cta['roles']['cta']})"))
    # cutaways: first over any line that has a voice but no picture (it is covered for its whole length, or left out),
    # then a product shot over product talk and other silent shots over the middle
    free = sorted((s for s in cands["shots"] if (s["spoken_words"] == 0 or s["product"]) and s["broll"] >= 0.4 and s["seconds"] >= CUT_MIN_S and "dark" not in s["flags"]
                   and not {"burned text", "blank band"} & set(s["flags"])),
                  key=lambda s: (-s["product"], -s["broll"]))
    for b in [x for x in beats if x.get("needs_cover")]:
        s = next((x for x in sorted(free, key=lambda x: (x["product"], x["seconds"])) if x["seconds"] >= _len(b)), None)
        if s is None:
            beats.remove(b)                            # nothing to show while it is said
            continue
        free.remove(s)
        b["cutaway"] = {"shot": s["id"], "asset": s["asset"], "src_in_s": s["src"]["in_s"], "seconds": round(_len(b) - 0.07, 3), "evidence": list(s["evidence"]),
                        "product": s["product"], "offset_s": 0.0, "reason": "the line has a voice but no picture, so footage covers all of it"}
    total = sum(_len(b) for b in beats)
    if not beats or total < lo * 0.9:
        found = round(sum(ln["seconds"] for ln in usable), 1)
        qs.append({"topic": "material", "question": f"The footage has about {found:.0f} s of usable speech for this format; the brief asks for {lo:.0f} to {hi:.0f} s. "
                                                    f"The best cut Luigi can make is {total:.0f} s. What should it do?",
                   "options": [f"Make the {total:.0f} s cut", "Stop: more footage is coming"], "context": {"usable_s": found, "cut_s": round(total, 1), "lines": len(usable)}})
    middle = [b for b in beats if b["role"] in ("product", "proof", "step") and not b["cutaway"]] or [b for b in beats[1:-1] if not b["cutaway"]]
    order = sorted(middle, key=lambda b: b["role"] != "product")
    for b, s in zip(order[: max(1, (len(beats) + 1) // 2)], free, strict=False):
        n = round(min(CUT_MAX_S, s["seconds"], _len(b) - 0.6), 3)
        if n < CUT_MIN_S:
            continue
        b["cutaway"] = {"shot": s["id"], "asset": s["asset"], "src_in_s": s["src"]["in_s"], "seconds": n, "evidence": list(s["evidence"]), "product": s["product"],
                        "offset_s": round(min(0.5, _len(b) - n - 0.1), 3), "reason": "product imagery over product talk" if s["product"] else "silent footage over the middle of the cut"}
    titles = []
    choices = []
    if brief.get("cta") and beats and recipe == "testimonial_ad":
        card = {"role": "cta", "text": brief["cta"], "origin": {"answer": "brief", "stated": "brief", "agent": "generated", "preference": "preference"}.get(
            (brief.get("source") or {}).get("cta"), "policy"), "beat": beats[-1]["id"],
            "seconds": float(((policy or {}).get("cta") or {}).get("card_s", POLICY_DEFAULT["cta"]["card_s"]))}
        # the same measure the critic takes of the last shot's words, in the rule draft and the one-take draft alike
        said_last = material.role_scores(beats[-1].get("text") or "", 1.0, 1.0, [], None, lang.code_of(brief)).get("cta", 0)
        spoken = beats[-1]["role"] == "cta" and said_last >= float(review_settings(policy)["spoken_cta_min"])
        if spoken and card["origin"] not in ("brief", "preference"):
            # the speaker says the call to action and the end line is only the policy's default: the end card as well is
            # the editor's call (B6 round two: "the last CTA button was not needed"), so the draft states it and adds
            # none. An end line the brief or the person gave is always built.
            choices.append({"id": "end_card", "question": "The last line is the speaker's own call to action. Put the end line on screen as well?",
                            "facts": {"said": beats[-1]["text"][:120]}, "title": card})
        else:
            titles.append(card)
    # the product named early: whether its name goes on screen is the editor's choice (the connected agent, or the
    # person), not a rule (Ravindra, 8 Dec 2026). The draft adds no title; it states what it found and what the title
    # would be, and `choices` carries that to the agent.
    names = material.product_names(brief)
    if recipe == "testimonial_ad" and beats and names:
        tot, at, first_s = sum(_len(x) for x in beats), 0.0, None
        for x in beats:
            if first_s is None and (material.names_product(x["text"], brief) or (x.get("cutaway") or {}).get("product")):
                first_s = round(at, 2)
            at += _len(x)
        name = str(brief.get("lead_product") or next((p for p in brief.get("products") or [] if names[0].lower() in str(p).lower()), names[0]))
        choices.append({"id": "name_title", "question": "Put the product's name on screen?",
                        "facts": {"cut_s": round(tot, 2), "first_named_s": first_s},
                        "title": {"role": "label", "text": name, "origin": "brief", "beat": beats[1 if len(beats) > 2 else 0]["id"], "seconds": 2.0}})
    music = next((aid for aid, a in cands["assets"].items() if a["kind"] == "audio" and a["spoken_words"] == 0), None)
    if "no music" in (brief.get("forbidden") or []):
        music = None
    protect = [{"beat": b["id"], "what": "cutaway", "property": "source", "why": "declared product imagery"} for b in beats if (b["cutaway"] or {}).get("product")]
    bp = {"recipe": recipe, "beats": beats, "titles": titles, "captions": {"origin": "source", "preset": brief.get("caption_preset") or ""},
          "sound": {"music": music, "gain_db": brief.get("music_gain_db", -18.0), "sfx": [], **({"changes": brief["sound_changes"]} if brief.get("sound_changes") else {})},
          "motion": [], "effects": [], "protect": protect,
          "alternatives": alts, "choices": choices, "seconds": round(total, 2)}
    return {"blueprint": bp, "questions": qs}


def _one_take(usable: list[dict], lo: float, hi: float, target: float, brief: dict, rc: dict, every: list[dict], cta_min: float | None = None) -> list | None:
    """The rule-based cut of a creator ad (B6 pilot review, 7 Dec 2026: the agent's cuts, which kept one take in the
    speaker's own order, were preferred in 6 of 7 jobs). One take, its lines in the order they were said: it opens on a
    line that starts a sentence and ends on one that ends a sentence, by default a line that opens a video only opens it and
    one that closes a video only closes it, nothing is said twice, and the middle is thinned (weakest lines first, never one that
    names the product) to the brief's length. Returns [(role, [lines], why)] or None when no take is long enough (the
    caller then picks lines across takes, as before)."""
    dd = {**DRAFT_DEFAULTS, **(brief.get("draft_defaults") or {})}
    by: dict[str, list[dict]] = {}
    for ln in usable:
        by.setdefault(ln["asset"], []).append(ln)
    best = None
    pos: dict[str, int] = {}                            # a line's place among all the take's lines, so only lines said one after another share a beat
    for aid in by:
        pos.update({x["id"]: k for k, x in enumerate(sorted((x for x in every if x["asset"] == aid), key=lambda x: x["src"]["in"]))})
    for lns in by.values():
        lns = sorted(lns, key=lambda x: x["src"]["in"])
        base: list[dict] = []
        for ln in lns:
            rep = next((k for k, x in enumerate(base) if material.near_repeat(x["text"], ln["text"])), None)
            if rep is not None and dd["repeat_keeps"] != "earlier":   # said again: by default the later saying is kept (said again to say it better)
                base.pop(rep)
            elif rep is not None:
                continue
            base.append(ln)
        # where the cut may start: any line that starts a sentence; the best start names the product early and still fits
        starts = [(k, base[k:]) for k, x in enumerate(base) if x.get("starts_sentence", True)]
        # or the take's opening sentence, then straight to where the product is first named (a creator who talks about
        # another product first: the pilot's Tess, whose take names the product only after a minute on another)
        opener = next((k for k, x in enumerate(base[: int(dd["opener_in_first_lines"])]) if x.get("opens_or_closes") == "intro" or (k == 0 and x.get("starts_sentence", True))), None)
        first_end = next((k for k, x in enumerate(base) if opener is not None and k >= opener and x.get("ends_sentence", True)), None)
        named = next((k for k, x in enumerate(base) if material.names_product(x["text"], brief)), None)
        if opener is not None and first_end is not None and named is not None and named > first_end + 1 and base[named].get("starts_sentence", True):
            starts.append((0.5, base[opener: first_end + 1] + base[named:]))
        for s, run in starts:
            seq = [x for k, x in enumerate(run) if not (dd["opener_only_first"] and x.get("opens_or_closes") == "intro" and k > 0)]
            closers = [k for k, x in enumerate(seq) if x.get("opens_or_closes") == "closing"] if dd["closer_ends_cut"] else []
            if closers and sum(x["seconds"] for x in seq[: closers[0] + 1]) >= lo:
                seq = seq[: closers[0] + 1]            # by default a closer ends the cut
            elif dd["closer_ends_cut"]:
                seq = [x for k, x in enumerate(seq) if x.get("opens_or_closes") != "closing" or k == len(seq) - 1]
            while seq and not seq[-1].get("ends_sentence", True):
                seq = seq[:-1]                         # end where a sentence ends
            if not seq:
                continue
            names = [k for k, x in enumerate(seq) if material.names_product(x["text"], brief)]
            # thin the middle to the length the brief asks for: the weakest line first, never the first, the last or a
            # line that names the product, and only where what is left still runs sentence to sentence
            cap = max(lo, min(hi, target))
            while sum(x["seconds"] for x in seq) > cap:     # no line count: the first, the last and lines naming the product stay
                weakest = sorted((k for k in range(1, len(seq) - 1) if k not in names and seq[k - 1].get("ends_sentence", True) and seq[k].get("ends_sentence", True)),
                                 key=lambda k: max(seq[k]["roles"][r] for r in ("problem", "proof", "product")) + 0.2 * seq[k]["confidence"])
                if not weakest:
                    break
                seq.pop(weakest[0])
                names = [k for k, x in enumerate(seq) if material.names_product(x["text"], brief)]
            total = sum(x["seconds"] for x in seq)
            if total < lo * dd["length_fit"][0] or total > hi * dd["length_fit"][1]:
                continue
            early, at = False, 0.0
            for k, x in enumerate(seq):
                if k in names and at <= total * float(dd["named_within"]):   # under the advice's first third: beats keep the pauses between lines
                    early = True
                at += x["seconds"]
            opens = seq[0].get("opens_or_closes") == "intro"
            score = (min(total, hi) / hi) + 1.0 * early + 0.3 * opens + 0.3 * seq[0]["roles"]["hook"] + 0.2 * (sum(x["confidence"] for x in seq) / len(seq)) - 0.02 * s \
                - 0.1 * sum(1 for x in seq if not x.get("ends_sentence", True)) / len(seq)
            if best is None or score > best[0]:
                best = (score, seq)
    if best is None:
        return None
    seq = best[1]

    def follows(beat_lines, ln):                       # said straight after the beat's last line: they can share a beat
        return pos.get(ln["id"], -9) == pos.get(beat_lines[-1]["id"], -99) + 1
    # roles in the format's order: hook first, then problem lines while the speaker is still on the problem, then proof and
    # product, and the last line is the call to action when it is one; lines said one after another share a beat when the
    # format has no more beats of that kind
    out: list[tuple[str, list[dict], str]] = [("hook", [seq[0]], "the take's first whole sentence")]
    cta_min = float(POLICY_DEFAULT["review"]["cta_line_min"]) if cta_min is None else cta_min
    last_cta = seq[-1].get("opens_or_closes") == "closing" or seq[-1]["roles"]["cta"] >= cta_min
    middle = seq[1:-1] if last_cta and len(seq) > 2 else seq[1:]
    stage = "problem"
    counts = {"problem": 0, "proof": 0, "product": 0}
    for ln in middle:
        r = max(("problem", "proof", "product"), key=lambda x: ln["roles"][x])
        if stage == "problem" and (r != "problem" or counts["problem"] >= rc["roles"]["problem"][1]):
            stage = "body"
        role = "problem" if stage == "problem" else ("product" if r == "product" or material.names_product(ln["text"], brief) else "proof")
        if counts[role] < rc["roles"][role][1] and (not out or out[-1][0] != role or len(out) == 1):
            out.append((role, [ln], f"{role}, in the speaker's order"))
            counts[role] += 1
        elif out[-1][0] in ("problem", "proof", "product") and follows(out[-1][1], ln):
            out[-1][1].append(ln)                      # joins the beat before: the same kind of talk, said straight after
        else:
            other = "proof" if role == "product" else "product"
            if stage != "problem" and counts[other] < rc["roles"][other][1]:
                out.append((other, [ln], f"{other}, in the speaker's order"))
                counts[other] += 1
            elif len(out) > 1 and follows(out[-1][1], ln):
                out[-1][1].append(ln)
            # otherwise the line is left out: the format has no room for another beat here
    if counts["proof"] == 0:                           # the format needs a proof: the strongest body beat is one
        k = max(range(1, len(out)), key=lambda k: max(x["roles"]["proof"] for x in out[k][1]), default=None)
        if k is not None:
            counts[out[k][0]] -= 1
            out[k] = ("proof", out[k][1], "proof, in the speaker's order")
            counts["proof"] += 1
    if last_cta and len(seq) > 1:
        out.append(("cta", [seq[-1]], "the speaker's own close"))
    elif len(seq) > 1 and out[-1][1][-1] is not seq[-1]:
        if counts["proof"] < rc["roles"]["proof"][1]:
            out.append(("proof", [seq[-1]], "the take's last whole sentence"))
        elif follows(out[-1][1], seq[-1]):
            out[-1][1].append(seq[-1])
    return out if len(out) >= 2 else None


def check(bp: dict, doc: dict, brief: dict, policy: dict, mat: dict, evidence_ids: set[str] | None = None) -> dict:
    """Every problem with a blueprint against the recipe, the brief, the policy and the evidence."""
    probs, warns, dismissed = [], [], []
    rc = RECIPES.get(bp.get("recipe"))
    if rc is None:
        return {"valid": False, "problems": [f"recipe must be one of {', '.join(RECIPES)}"], "warnings": [], "dismissed": [], "seconds": 0.0, "claims": {}, "said": {}}
    beats = bp.get("beats") or []
    if not beats:
        probs.append("a blueprint needs at least one beat")
    roles = [b.get("role") for b in beats]
    for r in roles:
        if r not in rc["roles"]:
            probs.append(f"role {r!r} is not part of the {bp['recipe']} recipe ({', '.join(rc['roles'])})")
    for r, (mn, mx) in rc["roles"].items():
        n = roles.count(r)
        if n < mn or n > mx:
            probs.append(f"{bp['recipe']} needs {mn} to {mx} {r} beat(s); this has {n}")
    rank = lambda r: rc.get("rank", {}).get(r, rc["order"].index(r))  # noqa: E731
    known = [r for r in roles if r in rc["order"]]
    if known != sorted(known, key=rank):
        probs.append(f"beats must follow the format's order: {rc.get('order_words') or ' > '.join(rc['order'])}")
    if rc["first"] and roles and roles[0] != rc["first"]:
        probs.append(f"the first beat must be the {rc['first']}")
    total, src_claims = 0.0, 0
    said_by: dict[str, str] = {}
    last_in: dict[str, int] = {}
    for b in beats:
        w = f"beat {b.get('id')} ({b.get('role')})"
        a = doc["assets"].get(b.get("asset"))
        s = b.get("src") or {}
        if a is None or not all(isinstance(s.get(k), int) for k in ("in", "out")) or s["out"] <= s["in"]:
            probs.append(f"{w}: needs an asset of this project and a source range in whole frames")
            continue
        ar = Rate.parse(a.get("rate") or doc["sequence"]["rate"])
        if a.get("frames") and s["out"] > int(a["frames"]) - 1:
            probs.append(f"{w}: the source range must end at least one frame before the end of {a.get('name')} ({a['frames']} frames)")
        t0, t1 = float(ar.seconds(s["in"])), float(ar.seconds(s["out"]))
        total += t1 - t0
        if t1 - t0 < MIN_BEAT_S:
            probs.append(f"{w}: {t1 - t0:.2f} s is shorter than the {MIN_BEAT_S:.0f} s minimum")
        if not b.get("evidence"):
            probs.append(f"{w}: cite the evidence it comes from")
        elif evidence_ids is not None and not set(b["evidence"]) <= evidence_ids:
            probs.append(f"{w}: evidence {sorted(set(b['evidence']) - evidence_ids)} is not in this project")
        if b.get("text_origin", "source") != "source":
            probs.append(f"{w}: a beat's words are what the person said (text_origin source); written copy goes in titles")
        said = material.spoken_text(mat, b["asset"], t0, t1)
        said_by[str(b.get("id"))] = said
        if b.get("text") and [material.norm(x) for x in said.split()] != [material.norm(x) for x in str(b["text"]).split()]:
            probs.append(f"{w}: the text is not what is said in that range (the transcript has: \"{said[:90]}\")")
        if b.get("text"):
            src_claims += 1
        if rc["source_order"]:
            if b["asset"] in last_in and s["in"] < last_in[b["asset"]]:
                probs.append(f"{w}: a how-to keeps its steps in the order they happen in the source")
            last_in[b["asset"]] = s["in"]
        obs_b = (mat["observe"].get(b["asset"]) or {}).get("obs")
        share = observe.text_share(obs_b, t0, t1)
        if share and share >= 0.34:
            warns.append(f"{w}: this take has the creator's own captions burned into the picture; Luigi's would sit on top of them (choose another take)")
        if observe.window(obs_b, t0, t1).get("blank_band_share", 0) >= 0.2:
            warns.append(f"{w}: part of the picture in this range is a flat blank strip (the creator's own letterboxed edit); choose another take or range")
        if rc.get("hook_max_s") and b.get("role") == "hook" and t1 - t0 > rc["hook_max_s"]:
            warns.append(f"{w}: {t1 - t0:.1f} s is long for an opening line")
        c = b.get("cutaway")
        if c:
            ca = doc["assets"].get(c.get("asset"))
            if ca is None or ca.get("kind") != "video":
                probs.append(f"{w}: the cutaway's asset is not a video in this project")
            elif float(c.get("seconds", 0)) + float(c.get("offset_s", 0)) > t1 - t0 + 1e-6:
                probs.append(f"{w}: the cutaway ({c.get('seconds')} s from {c.get('offset_s')} s) runs past the beat")
    if beats and recipe_is_ad(bp):
        shape = shape_problems(beats, said_by, mat, brief, doc, bp.get("titles"))
        probs += [x["message"] for x in shape if x.get("severity", "problem") == "problem"]
        # advice the editor may dismiss, with a reason: {"code", "beat" (optional), "why"} in the blueprint's `dismissed`
        for x in shape:
            if x.get("severity") != "warning":
                continue
            dm = next((d for d in bp.get("dismissed") or [] if isinstance(d, dict) and d.get("code") == x["code"]
                       and d.get("beat") in (None, x.get("beat"))), None)
            if dm is None:
                warns.append(x["message"])
            elif not str(dm.get("why") or "").strip():
                probs.append(f"dismissing {x['code']} needs a reason (`why`)")
            else:
                dismissed.append({"code": x["code"], "beat": x.get("beat"), "message": x["message"], "why": str(dm["why"]).strip()})
    lo, hi = float(brief["duration_s"]["min"]), float(brief["duration_s"]["max"])
    if beats and not lo * 0.9 <= total <= hi * 1.05:
        probs.append(f"the cut is {total:.1f} s; the brief asks for {lo:.0f} to {hi:.0f} s")
    forbidden = brief.get("forbidden_words") or []
    gen = 0
    for t in bp.get("titles") or []:
        if t.get("origin") not in TEXT_ORIGINS:
            probs.append(f"title {t.get('text')!r}: origin is one of {', '.join(TEXT_ORIGINS)}")
        if t.get("role") == "quote" and t.get("origin") != "source":
            probs.append(f"title {t.get('text')!r}: a quote must be the person's own words (origin source)")
        if t.get("origin") == "source" and not any(_contains(b.get("text", ""), t.get("text", "")) for b in beats):
            probs.append(f"title {t.get('text')!r}: marked as source, but no chosen line says it")
        gen += t.get("origin") in ("generated", "policy", "brief", "preference", "person")
        # the house no-dash rule is about the agent's own words (Plan repairs those before the check); a person's brief, a
        # brand policy, a saved preference or a title the person typed keeps its dashes. Forbidden phrases apply to all.
        probs += [f"title: {p}" for p in safety.lint_copy(str(t.get("text") or ""), forbidden)
                  if t.get("origin", "generated") == "generated" or not p.startswith(tuple(f"{n} in copy" for n in safety.DASHES.values()))]
    if (bp.get("captions") or {}).get("origin", "source") != "source":
        probs.append("captions are made from what was said (origin source); written copy goes in titles")
    beat_ids = {b.get("id") for b in beats}
    for kind in ("effects", "motion"):                # text an effect draws is shown on its beat: an effect on no beat would be shown nowhere
        for e in bp.get(kind) or []:
            if isinstance(e, dict) and e.get("beat") is not None and e.get("beat") not in beat_ids:
                probs.append(f"{kind[:-1] if kind == 'effects' else kind} {e.get('cap')!r} is on beat {e.get('beat')!r}, which is not in this blueprint")
    from .plan import agent_effect_problems
    probs += agent_effect_problems(bp)               # an agent's draft uses only effects whose words Luigi reads as drawn
    for e in bp.get("effects") or []:
        if not str(e.get("reason") or "").strip():
            probs.append(f"effect {e.get('cap')!r}: say what it does for the footage or the message (effects are off by default)")
    fb = brief.get("forbidden") or []
    if "no music" in fb and (bp.get("sound") or {}).get("music"):
        probs.append("the brief says no music")
    if "no effects" in fb and bp.get("effects"):
        probs.append("the brief says no effects")
    if any(x in fb for x in ("no b-roll", "no broll")) and any(b.get("cutaway") for b in beats):
        probs.append("the brief says no b-roll")
    used_assets = {b.get("asset") for b in beats} | {(b.get("cutaway") or {}).get("asset") for b in beats}
    for aid in (brief.get("required") or {}).get("assets") or []:
        if aid in doc["assets"] and aid not in used_assets:
            warns.append(f"declared product asset {doc['assets'][aid].get('name')} is not used")
    return {"valid": not probs, "problems": probs, "warnings": warns, "dismissed": dismissed, "seconds": round(total, 2),
            "claims": {"source_lines": src_claims, "written_titles": gen}, "said": said_by}


def recipe_is_ad(bp: dict) -> bool:
    return bp.get("recipe") == "testimonial_ad"


def shape_problems(beats: list[dict], said_by: dict, mat: dict, brief: dict, doc: dict, titles: list[dict] | None = None) -> list[dict]:
    """How a creator ad is shaped (B6 pilot review, 7 Dec 2026). A cut that opens or ends in the middle of a sentence is
    a problem. The rest are warnings for the editor to weigh, not rules (Ravindra, 8 Dec 2026): an opening line ("so
    today I'm sharing") away from the start, a closing line ("before it sells out") away from the end, a line said
    twice, and the product not named in the first third."""
    out = []
    spans = []
    for b in beats:
        a = doc["assets"].get(b.get("asset")) or {}
        ar = Rate.parse(a.get("rate") or doc["sequence"]["rate"])
        spans.append((float(ar.seconds(b["src"]["in"])), float(ar.seconds(b["src"]["out"]))))
    words = lambda b: (mat["transcript"].get(b["asset"]) or {}).get("words", [])  # noqa: E731
    code = lang.code_of(brief, doc)
    st, _ = material.boundary(words(beats[0]), *spans[0], code)
    st = st or material.line_kind(said_by.get(str(beats[0].get("id")), ""), code) == "intro"   # an opener opens, whatever came before it in the take
    _, en = material.boundary(words(beats[-1]), *spans[-1], code)
    def add(code, b, msg):                              # only a cut sentence is a problem; where lines go and what is named
        out.append({"code": code, "beat": b.get("id") if b else None, "message": msg,   # early are the editor's call (warnings)
                    **({} if code.startswith("mid_sentence") else {"severity": "warning"})})
    if not st:
        add("mid_sentence_start", beats[0], f"beat {beats[0].get('id')}: the cut opens in the middle of a sentence; start it where the sentence starts")
    if not en:
        add("mid_sentence_end", beats[-1], f"beat {beats[-1].get('id')}: the cut ends in the middle of a sentence; end it where the sentence ends")
    texts = [said_by.get(str(b.get("id")), "") for b in beats]
    for k, (b, t) in enumerate(zip(beats, texts, strict=True)):
        kind = material.line_kind(t, code)
        if kind == "intro" and k > 0:
            add("intro_mid_cut", b, f"beat {b.get('id')}: \"{t[:50]}\" sounds like an opener; it may work better as the first line (your call: keep it and dismiss this with a reason)")
        if kind == "closing" and k < len(beats) - 1:
            add("closing_early", b, f"beat {b.get('id')}: \"{t[:50]}\" sounds like a closer; it may work better as the last line (your call: keep it and dismiss this with a reason)")
        for j in range(k):
            if material.near_repeat(texts[j], t):
                add("repeated_line", b, f"beat {b.get('id')}: says again what beat {beats[j].get('id')} says; one of the two may be enough (your call)")
                break
    names = material.product_names(brief)
    if names:
        total = sum(b - a for a, b in spans)
        at, early = 0.0, False
        for b, t, (a, e) in zip(beats, texts, spans, strict=True):
            if at <= total * ADVICE_NAMED_WITHIN and (material.names_product(t, brief) or (b.get("cutaway") or {}).get("product")):
                early = True
            at += e - a
        first_beats = set()
        at = 0.0
        for b, (a, e) in zip(beats, spans, strict=True):
            if at <= total * ADVICE_NAMED_WITHIN:
                first_beats.add(b.get("id"))
            at += e - a
        titled = any(material.names_product(t_.get("text") or "", brief) and t_.get("beat") in first_beats for t_ in titles or [])
        if not early and not titled and any(material.names_product(" ".join(str(w["word"]) for w in t["words"]), brief) for t in mat["transcript"].values()):
            add("product_late", None, f"the product ({names[0]}) is not named or shown in the first third of the cut; naming or showing it earlier may help (your call)")
    return out


def _contains(hay: str, needle: str) -> bool:
    h, n = [material.norm(x) for x in hay.split()], [material.norm(x) for x in needle.split()]
    return bool(n) and any(h[i:i + len(n)] == n for i in range(len(h) - len(n) + 1))

