"""B6.5 The critic: inspects a revision and its rendered preview, and proposes scoped repairs.

It is kept apart from the editor on purpose. It never sees the blueprint or the editor's reasons: only the project at
a revision, the evidence, the brief and the rendered file. A defect is `hard` (a declared requirement is not met),
`soft` (a craft fault) or `taste` (a person's call). Each names the objects and the range it concerns and carries
either a repair (a small batch that touches only those objects) or the alternatives to put to a person.
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from .. import brandpack, lang
from ..media import ffmpeg
from ..project import captions as C
from ..project.ops import asset_rate
from ..project.schema import rate_of, timeline_order
from ..safety import media_arg
from . import assemble, guide, lexicon, material, observe
from .policy import DEFAULT as POLICY_DEFAULT
from .policy import review as review_settings

CLIP_S, DEAD_HEAD_S, DEAD_TAIL_S, PAD_HEAD_S, PAD_TAIL_S, SHORT_S = 0.008, 0.7, 0.9, 0.06, 0.14, 0.6
RENDER_NOTE_CPS = 22.0  # luigi/edit/caps/typeset.py notes a page over 22 characters a second as hard to follow


def _sig(code: str, *parts) -> str:
    return code + ":" + hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:10]


def _defect(code, severity, message, objects=(), range_s=None, evidence=None, repair=None, alternatives=None, key=None, editor=False) -> dict:
    """`editor`: an editorial finding (B6 round three): its repair is offered for the editor to send, never applied by
    the repair pass on its own."""
    d = {"id": _sig(code, key if key is not None else sorted(objects)), "code": code, "severity": severity, "message": message,
         "objects": list(objects), "range_s": range_s, "evidence": evidence or {}, "repair": repair, "alternatives": alternatives}
    if editor:
        d["editor_choice"] = True
    return d


def measure_media(path: Path, freeze_s: float = 1.5) -> dict:
    """One ffmpeg pass over the rendered file: black and frozen stretches (held at least `freeze_s`), silences,
    loudness and peak."""
    r = ffmpeg.run(["-loglevel", "info", "-i", media_arg(path), "-vf", f"blackdetect=d=0.4:pix_th=0.10,freezedetect=n=0.003:d={max(0.2, float(freeze_s)):g}",
                    "-af", "silencedetect=n=-45dB:d=1.5,ebur128=peak=true", "-f", "null", "-"], timeout=900, check=False)
    err = r.stderr.decode("utf-8", "replace")
    f = lambda pat: [tuple(float(x) for x in ((m,) if isinstance(m, str) else m)) for m in re.findall(pat, err)]  # noqa: E731
    out = {"black": f(r"black_start:(\d+(?:\.\d+)?) black_end:(\d+(?:\.\d+)?)"),
           "frozen": list(zip([x[0] for x in f(r"freeze_start: (\d+(?:\.\d+)?)")], [x[0] for x in f(r"freeze_end: (\d+(?:\.\d+)?)")], strict=False)),
           "silence": list(zip([x[0] for x in f(r"silence_start: (\d+(?:\.\d+)?)")], [x[0] for x in f(r"silence_end: (\d+(?:\.\d+)?)")], strict=False))}
    m = re.findall(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", err)
    p = re.findall(r"Peak:\s+(-?\d+(?:\.\d+)?) dBFS", err)
    out["lufs"] = float(m[-1]) if m else None
    out["peak_db"] = float(p[-1]) if p else None
    try:
        out["seconds"] = float(ffmpeg.duration(path))
    except Exception:  # noqa: BLE001
        out["seconds"] = None
    return out


def inspect(doc: dict, mat: dict, brief: dict, policy: dict, media: Path | None = None, job_checks: list[dict] | None = None,
            dismissed: list[dict] | None = None) -> dict:
    """`dismissed`: the editor's dismissals of the blueprint's advice ({"code", "item" (the timeline item, optional),
    "why"}); a line-order warning the editor dismissed with a reason is reported under `dismissed`, not as a defect.
    A problem (a cut mid-sentence, anything hard) cannot be dismissed."""
    r = rate_of(doc)
    sec = lambda fr: float(r.seconds(fr))  # noqa: E731
    v1 = timeline_order(doc, "V1")
    protected = {next(iter(k["target"].values())) for k in doc["constraints"].values()}
    D: list[dict] = []
    gone: list[dict] = []
    total = sec(doc["sequence"]["duration"])
    lo, hi = float(brief["duration_s"]["min"]), float(brief["duration_s"]["max"])
    tr = material.transcripts(mat)
    rv = review_settings(policy)

    # cuts and dead air, from the words actually said around each shot's edges
    for iid, it in v1:
        words = tr.get(it["asset"])
        if not words:
            continue
        ar = asset_rate(doc, it["asset"])
        a, b = float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))
        inside = [w for w in words if float(w["end"]) > a and float(w["start"]) < b]
        new_a, new_b, why = a, b, []
        fps = float(ar.fps)
        head_out = tail_out = True                     # which way a moved cut is rounded to a frame: outward keeps a whole word in
        lo_f, hi_f = 0, 10**9                          # and never across the neighbouring word
        for w in inside:                               # a word the cut clips by more than a few milliseconds
            s, e = float(w["start"]), float(w["end"])
            k = words.index(w)
            belongs = (min(e, b) - max(s, a)) >= 0.5 * max(e - s, 1e-6)      # the same rule the render uses to give a word to a shot
            if belongs and s < a - CLIP_S:
                prev_end = float(words[k - 1]["end"]) if k else 0.0
                new_a = max(prev_end, s - PAD_HEAD_S)
                lo_f = min(int(math.ceil(prev_end * fps - 1e-6)), int(math.floor(s * fps + 1e-6)))   # after the word before, but never inside this one
                why.append(f"the cut in clips \"{w['word'].strip()}\"")
            elif belongs and e > b + CLIP_S:
                next_start = float(words[k + 1]["start"]) if k + 1 < len(words) else e + PAD_TAIL_S
                new_b = min(next_start, e + PAD_TAIL_S)
                hi_f = max(int(math.floor(next_start * fps + 1e-6)), int(math.ceil(e * fps - 1e-6)))
                why.append(f"the cut out clips \"{w['word'].strip()}\"")
            elif not belongs and s < a and e - a > CLIP_S:
                new_a, head_out = max(new_a, e), False
                why.append(f"the cut in catches the end of \"{w['word'].strip()}\"")
            elif not belongs and e > b and b - s > CLIP_S:
                new_b, tail_out = min(new_b, s), False
                why.append(f"the cut out catches the start of \"{w['word'].strip()}\"")
        whole = [w for w in inside if float(w["start"]) >= a - CLIP_S and float(w["end"]) <= b + CLIP_S]
        code = "cut_in_word" if why else None
        if whole and not why:
            first, last = float(whole[0]["start"]), float(whole[-1]["end"])
            if first - a > DEAD_HEAD_S:
                new_a, code = first - PAD_HEAD_S, "dead_air"
                why.append(f"{first - a:.1f} s of nothing said before the first word")
            if b - last > DEAD_TAIL_S:
                new_b, code = last + PAD_TAIL_S, "dead_air"
                why.append(f"{b - last:.1f} s of nothing said after the last word")
        if code:
            f0 = it["src"]["in"] if new_a == a else int(math.floor(new_a * fps + 1e-6)) if head_out else int(math.ceil(new_a * fps - 1e-6))
            f1 = it["src"]["out"] if new_b == b else int(math.ceil(new_b * fps - 1e-6)) if tail_out else int(math.floor(new_b * fps + 1e-6))
            f0, f1 = max(f0, lo_f) if new_a != a and head_out else f0, min(f1, hi_f) if new_b != b and tail_out else f1
            f1 = min(max(f1, f0 + 2), int(doc["assets"][it["asset"]].get("frames") or 10**9) - 1)
            fix = None
            if iid not in protected and (f0, f1) != (it["src"]["in"], it["src"]["out"]) and f1 > f0:
                fix = {"ops": [{"op": "item.trim", "id": iid, "src": {"in": f0, "out": f1}, "ripple": True}], "why": "; ".join(why), "recaption": True}
            D.append(_defect(code, "soft", f"Shot '{it.get('label') or iid}': " + "; ".join(why), [iid], [sec(it["tl"]["in"]), sec(it["tl"]["out"])],
                             {"source_s": [round(a, 3), round(b, 3)], "words": [w["word"] for w in inside[:3]] + (["..."] if len(inside) > 3 else [])}, fix))

    for tid in ("V1", "V2"):
        for iid, it in timeline_order(doc, tid):
            n = sec(it["tl"]["out"] - it["tl"]["in"])
            if n < SHORT_S:
                fix = {"ops": [{"op": "item.remove", "id": iid}], "why": "a cutaway this short reads as a glitch"} if tid == "V2" and iid not in protected else None
                D.append(_defect("short_shot", "soft" if fix else "taste", f"Shot '{it.get('label') or iid}' is {n:.2f} s long", [iid],
                                 [sec(it["tl"]["in"]), sec(it["tl"]["out"])], {"seconds": round(n, 3)}, fix,
                                 None if fix else ["Remove the shot", "Extend it", "Keep it"]))

    # captions: only what was said, at a readable speed
    want = C.source_words_on_timeline(doc, tr) if tr else []
    said = [material.norm(w["word"]) for w in want]
    have = [material.norm(x) for _, c in sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"]) if not c.get("edited") for x in c["text"].split()]
    if doc["captions"] and not any(c.get("edited") for c in doc["captions"].values()) and [x for x in have if x] != [x for x in said if x]:
        fix = assemble.caption_ops(doc, mat)
        D.append(_defect("caption_mismatch", "hard", "The captions do not match what is said in the cut", list(doc["captions"])[:6], None,
                         {"said_words": len(said), "caption_words": len(have)}, {"ops": fix, "why": "captions rebuilt from the words said in each shot"} if fix else None,
                         key="captions"))
    if not doc["captions"] and said and (policy.get("captions") or {}).get("required"):
        fix = assemble.caption_ops(doc, mat)
        D.append(_defect("no_captions", "hard", "The cut has speech but no captions", [], None, {"said_words": len(said)},
                         {"ops": fix, "why": "captions made from the words said"} if fix else None, key="captions"))
    # how fast a page reads is the render's own check (type QC, reported below as a render check); here only a page that flashes by
    min_page = float((policy.get("captions") or {}).get("min_page_s") or 0.3)
    pages = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
    shot_of = lambda fr: next((i for i, x in v1 if x["tl"]["in"] <= fr < x["tl"]["out"]), None)  # noqa: E731
    joined: set[str] = set()
    for n, (cid, c) in enumerate(pages):
        secs = sec(c["tl"]["out"] - c["tl"]["in"])
        if secs >= min_page or cid in joined:
            continue
        # a page that only flashes by is joined to its neighbour in the same shot (the next one first), when the two stay short
        fix = None
        for m in (n + 1, n - 1):
            if not 0 <= m < len(pages) or pages[m][0] in joined or c.get("edited") or pages[m][1].get("edited"):
                continue
            (aid, a_), (bid, b_) = sorted(((cid, c), pages[m]), key=lambda kv: kv[1]["tl"]["in"])
            if shot_of(a_["tl"]["in"]) != shot_of(b_["tl"]["in"]) or b_["tl"]["in"] - a_["tl"]["out"] > r.frames(0.4) or len(a_["text"].split()) + len(b_["text"].split()) > 5:
                continue
            second = b_["text"] if b_["text"].split()[0] in ("I", "I'm", "I've", "I'll", "I'd") else b_["text"][:1].lower() + b_["text"][1:]
            words = [dict(w) for w in a_.get("words", [])] + [dict(w, w=(w["w"] if k or w["w"] in ("I", "I'm", "I've", "I'll", "I'd") else w["w"][:1].lower() + w["w"][1:]))
                                                              for k, w in enumerate(b_.get("words", []))]
            fix = {"ops": [{"op": "caption.remove", "id": aid}, {"op": "caption.remove", "id": bid},
                           {"op": "caption.add", "tl": {"in": a_["tl"]["in"], "out": b_["tl"]["out"]}, "text": f"{a_['text']} {second}", "words": words, "from": a_.get("from")}],
                   "why": f"joined to \"{pages[m][1]['text'][:30]}\" so it stays on screen long enough to read"}
            joined |= {aid, bid}
            break
        D.append(_defect("caption_flash", "soft", f"Caption \"{c['text'][:40]}\" is on screen for only {secs:.2f} s", [cid] + ([pages[m][0]] if fix else []),
                         [sec(c["tl"]["in"]), sec(c["tl"]["out"])], {"seconds": round(secs, 2)}, fix, None if fix else ["Join it to the page before or after", "Keep it"], key=cid))
    # the render notes a page that reads faster than 22 characters a second as hard to follow (a note, not a failed check).
    # Time cannot be added to continuous speech, so it is reported once, for the person, and never repaired.
    fast = sorted(((sum(len(w) for w in c["text"].split()) / max(sec(c["tl"]["out"] - c["tl"]["in"]), 0.05), cid, c) for cid, c in pages if cid not in joined),
                  key=lambda x: -x[0])
    fast = [x for x in fast if x[0] > RENDER_NOTE_CPS and sec(x[2]["tl"]["out"] - x[2]["tl"]["in"]) >= min_page]
    if fast:
        D.append(_defect("caption_speed", "soft", f"{len(fast)} caption page(s) read faster than {RENDER_NOTE_CPS:.0f} characters a second (the fastest, "
                                                  f"\"{fast[0][2]['text'][:30]}\", at {fast[0][0]:.0f}): the speaker is quick here", [x[1] for x in fast[:6]], None,
                         {"pages": len(fast), "fastest_cps": round(fast[0][0], 1)}, key="speed"))
    end = doc["sequence"]["duration"]
    for cid, c in pages[-1:]:
        if c["tl"]["out"] >= end and c["tl"]["out"] - c["tl"]["in"] > 2 and cid not in joined:   # the subtitle file rounds its times: a page that ends on the last frame runs past the film
            last_w = [dict(w, out=min(w["out"], end - 1)) for w in c.get("words", [])]
            D.append(_defect("caption_end", "soft", "The last caption ends on the film's last frame", [cid], [sec(c["tl"]["in"]), sec(end)], {},
                             {"ops": [{"op": "caption.remove", "id": cid}, {"op": "caption.add", "tl": {"in": c["tl"]["in"], "out": end - 1}, "text": c["text"],
                                                                         "words": last_w, "from": c.get("from"), "edited": bool(c.get("edited")),
                                                                         **({"edited_by": c["edited_by"]} if c.get("edited_by") else {})}],
                              "why": "ends one frame before the film does"}, key="end"))

    # declared requirements
    if v1 and not lo * 0.9 <= total <= hi * 1.05:
        def over_of(it):
            return [i for i, x in timeline_order(doc, "V2") if x["tl"]["in"] < it["tl"]["out"] and x["tl"]["out"] > it["tl"]["in"]]
        mids = [(iid, it) for iid, it in v1[1:-1] if iid not in protected and not set(over_of(it)) & protected]   # never a line with protected imagery over it
        fix = None
        if total > hi and mids:
            best = min(mids, key=lambda kv: (abs((total - sec(kv[1]["tl"]["out"] - kv[1]["tl"]["in"])) - (lo + hi) / 2), kv[0]))
            over = over_of(best[1])
            fix = {"ops": [{"op": "item.remove", "id": i} for i in over] + [{"op": "item.remove", "id": best[0], "ripple": True}],
                   "why": f"removing '{best[1].get('label') or best[0]}' brings the cut to {total - sec(best[1]['tl']['out'] - best[1]['tl']['in']):.1f} s", "recaption": True}
        D.append(_defect("duration", "hard", f"The cut is {total:.1f} s; the brief asks for {lo:.0f} to {hi:.0f} s", [i for i, _ in v1], [0.0, total],
                         {"seconds": round(total, 2), "asked": [lo, hi]}, fix, None if fix else ["Accept this length", "Add footage or lines", "Change the brief's length"], key="duration"))
    extra = assemble.round_tail(doc)
    if v1 and extra and v1[-1][0] not in protected:
        iid, it = v1[-1]
        ar = asset_rate(doc, it["asset"])
        cut = r.to(extra, ar)
        words = tr.get(it["asset"]) or []
        new_out = it["src"]["out"] - cut
        if new_out - it["src"]["in"] > 6 and not any(float(w["start"]) < float(ar.seconds(new_out)) < float(w["end"]) for w in words):
            D.append(_defect("length_rounding", "soft", f"The film is {total:.3f} s long; the subtitle file rounds to hundredths of a second, so its last line would end after the film",
                             [iid], [sec(it["tl"]["out"] - extra), total], {"frames": doc["sequence"]["duration"], "trim_frames": extra},
                             {"ops": [{"op": "item.trim", "id": iid, "src": {"in": it["src"]["in"], "out": new_out}, "ripple": True}],
                              "why": f"the last shot ends {extra} frame(s) earlier, after its last word", "recaption": True}, key="length"))
    if brief.get("cta") and v1 and not any(t.get("role") == "cta" for t in doc["titles"].values()):
        last = v1[-1][1]
        n = min(r.frames(float((policy.get("cta") or {}).get("card_s", POLICY_DEFAULT["cta"]["card_s"]))), last["tl"]["out"] - last["tl"]["in"])
        # an end line the brief or the person gave is always built (hard, repaired). Only the policy's default end card
        # is optional when the cut ends on the speaker's own call to action (B6 round two: "the last CTA button was not
        # needed"): then it is the editor's choice, soft, with the card as the repair if wanted
        stated = (brief.get("source") or {}).get("cta") in ("answer", "stated", "preference")
        ar_ = asset_rate(doc, last["asset"])
        last_said = material.spoken_text(mat, last["asset"], float(ar_.seconds(last["src"]["in"])), float(ar_.seconds(last["src"]["out"])))
        spoken = not stated and material.role_scores(last_said, 1.0, 1.0, [], None, lang.code_of(brief, doc)).get("cta", 0) >= float(rv["spoken_cta_min"])
        D.append(_defect("no_cta", "soft" if spoken else "hard", "The brief's end line is not on screen"
                         + (" (the speaker says a call to action in the last shot: the end card is optional)" if spoken else ""), [], [sec(last["tl"]["out"] - n), sec(last["tl"]["out"])], {"cta": brief["cta"]},
                         {"ops": [{"op": "title.add", "tl": {"in": last["tl"]["out"] - n, "out": last["tl"]["out"]}, "text": brief["cta"], "role": "cta"}],
                          "why": "the end line from the brief or the brand policy"}, key="cta", editor=spoken))
    # two caption layers: a creator's own captions burned into a take, with Luigi's on top (B6 pilot review)
    for iid, it in v1:
        obs = (mat["observe"].get(it["asset"]) or {}).get("obs")
        ar = asset_rate(doc, it["asset"])
        s0, s1 = float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))
        a_, b_ = sec(it["tl"]["in"]), sec(it["tl"]["out"])
        band = observe.window(obs, s0, s1).get("blank_band_share", 0)
        span = _band_span(doc, it, obs, ar) if band >= float(rv["clean"]["max_band_share"]) else None
        if span and not _covered(doc, *span):          # the source letterboxes its picture over a flat strip (the dana pilot cuts, 2 to 7 s)
            fix = _band_cutaway(doc, mat, iid, it, span, brief, rv)
            D.append(_defect("blank_band", "hard", f"Shot '{it.get('label') or iid}' shows a flat blank strip across part of the picture ({sec(span[0]):.1f} to {sec(span[1]):.1f} s)",
                             [iid], [sec(span[0]), sec(span[1])], {"blank_band_share": band}, fix,
                             ["Use another take or range", "Trim the shot past the strip", "Keep it"], key=f"band:{iid}"))
        share = observe.text_share(obs, s0, s1)
        if not share or share < 0.34:
            continue
        over = [k for k, c in doc["captions"].items() if sec(c["tl"]["in"]) < b_ and sec(c["tl"]["out"]) > a_]
        if over:
            D.append(_defect("double_captions", "hard", f"Shot '{it.get('label') or iid}' has the creator's own captions burned in, and Luigi's captions sit on top "
                             f"({a_:.1f} to {b_:.1f} s)", [iid, *over[:3]], [a_, b_], {"burned_text_share": share}, None,
                             ["Use another take of the same line", "Turn Luigi's captions off over this shot", "Keep both"], key=iid))
    # the shape of a creator ad: whole sentences at both ends, openers first, closers last, nothing said twice, the
    # product named early (the same rules the blueprint check applies to a draft)
    if brief.get("recipe", "testimonial_ad") == "testimonial_ad" and v1:
        from .blueprint import shape_problems

        pseudo = [{"id": iid, "asset": it["asset"], "src": it["src"], "cutaway": None} for iid, it in v1]
        said_v1 = {}
        for iid, it in v1:
            ar = asset_rate(doc, it["asset"])
            said_v1[iid] = material.spoken_text(mat, it["asset"], float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"])))
        under = lambda fr: next((iid for iid, it in v1 if it["tl"]["in"] <= fr < it["tl"]["out"]), None)  # noqa: E731
        titles_v1 = [{"text": x.get("text"), "beat": under(x["tl"]["in"])} for x in doc["titles"].values()]
        prod_cut = {iid for iid, it in v1 if any(c["track"] == "V2" and cid in protected and c["tl"]["in"] < it["tl"]["out"]   # protected cutaways: declared product imagery
                                                and c["tl"]["out"] > it["tl"]["in"] for cid, c in doc["items"].items())}
        for x in pseudo:
            x["cutaway"] = {"product": True} if x["id"] in prod_cut else None
        for sp in shape_problems(pseudo, said_v1, mat, brief, doc, titles_v1):
            it = doc["items"].get(sp["beat"]) if sp["beat"] else None
            dm = next((x for x in dismissed or [] if isinstance(x, dict) and x.get("code") == sp["code"] and str(x.get("why") or "").strip()
                       and (x.get("item") == sp["beat"] if (x.get("item") or x.get("beat")) else True)), None) if sp.get("severity") == "warning" else None
            if dm is not None:                         # the editor weighed this advice and kept the cut: not the person's to decide again
                gone.append({"code": sp["code"], "objects": [sp["beat"]] if sp["beat"] else [], "message": sp["message"], "why": str(dm["why"]).strip()})
                continue
            D.append(_defect(sp["code"], "soft" if sp.get("severity") == "warning" else "hard", sp["message"].replace(f"beat {sp['beat']}", f"shot '{(it or {}).get('label') or sp['beat']}'") if it else sp["message"],
                             [sp["beat"]] if sp["beat"] else [], [sec(it["tl"]["in"]), sec(it["tl"]["out"])] if it else None, {}, None,
                             {"mid_sentence_start": ["Start on the line before", "Trim to the start of the next sentence"],
                              "mid_sentence_end": ["Run on to the end of the sentence", "End on the line before"],
                              "intro_mid_cut": ["Move it to the start", "Take it out"], "closing_early": ["Move it to the end", "Take it out"],
                              "repeated_line": ["Take out one of the two", "Keep both"],
                              "product_late": ["Start on a line that names the product", "Put the product's name on screen early"]}.get(sp["code"]),
                             key=f"{sp['code']}:{sp['beat']}"))
    # a cut from one take to another in the middle of a sentence: the look (clothes, light, room) changes while the
    # sentence runs on (B6 pilot review: "clothes change every cut")
    for (iid, it), (jid, nx) in zip(v1, v1[1:], strict=False):
        if it["asset"] == nx["asset"]:
            continue
        ar = asset_rate(doc, it["asset"])
        _, ends = material.boundary((mat["transcript"].get(it["asset"]) or {}).get("words", []), float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"])),
                                    lang.code_of(brief, doc))
        if not ends:
            D.append(_defect("take_change", "soft", f"The cut moves to another take in the middle of a sentence at {sec(nx['tl']['in']):.1f} s (the look may change)",
                             [iid, jid], [sec(it["tl"]["out"]) - 0.5, sec(nx["tl"]["in"]) + 0.5], {}, None,
                             ["Finish the sentence in the first take", "Start the next take on a new sentence", "Keep it"], key=f"take:{jid}"))
    # the brand guide: what each product is for, the claims the brand makes, the market's store address and what is sold
    # there (B6 pilot review). A watch is the person's to decide; a stop fails the cut.
    gb = {**brief, "brand": doc.get("brand") or brief.get("brand"), "brands_root": (policy or {}).get("brands_root")}
    want = str(gb.get("brand") or "").strip()
    if want and not brandpack.find(want, gb["brands_root"]):
        D.append(_defect("brand_pack_missing", "soft", f"No brand pack for {want} was found (brand folders: "
                         f"{', '.join(str(d) for d in brandpack.dirs(gb['brands_root'])) or 'none'}), so its names, claims and markets were not checked",
                         [], None, {}, None, ["Add the brand pack", "Keep it (a person checks names and claims)"], key="brand_pack"))
    note = guide.market_note(policy, gb)
    if note:
        D.append(_defect("market_missing", "soft", note, [], None, {}, None, ["Add the market to the brief", "Keep it (a person checks the address)"], key="market"))
    if guide.of(policy, gb):
        lines = []
        for iid, it in v1:
            ar = asset_rate(doc, it["asset"])
            lines.append(("spoken", iid, material.spoken_text(mat, it["asset"], float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))), it["tl"]))
        lines += [("on screen", k, x.get("text") or "", x["tl"]) for k, x in doc["titles"].items()]
        for where, oid, text, tl in lines:
            for f in guide.findings(text, policy, gb):
                D.append(_defect("claim_stop" if f["severity"] == "stop" else "claim_watch", "hard" if f["severity"] == "stop" else "soft",
                                 f"{where.capitalize()} \"{text[:50]}\": {f['why']} (brand guide)", [oid], [sec(tl["in"]), sec(tl["out"])], {"rule": f["rule"]}, None,
                                 ["Take the line out", "Use another line", "Keep it (the person decides)"], key=f"{f['rule']}:{oid}"))
    # brand and product names on screen: one spelling only (B6 pilot review: the most common reason a cut was not accepted)
    for kind, coll in (("caption", "captions"), ("title", "titles")):
        for oid, x in sorted(doc[coll].items(), key=lambda kv: kv[1]["tl"]["in"]):
            bad = lexicon.misspelt(x.get("text") or "", gb)
            if not bad:
                continue
            fixed = lexicon.fix_text(x["text"], gb)
            op = {"op": "caption.set_text" if kind == "caption" else "title.set", "id": oid, "text": fixed}
            D.append(_defect("name_spelling", "hard", f"{kind.capitalize()} \"{x['text'][:40]}\" spells " + "; ".join(f"{b['name']} as {b['written']}" for b in bad),
                             [oid], [sec(x["tl"]["in"]), sec(x["tl"]["out"])], {"names": bad},
                             {"ops": [op], "why": "the name written as the brand writes it"} if fixed != x["text"] else None,
                             None if fixed != x["text"] else ["Correct the name by hand"], key=f"name:{oid}"))
    used = {it["asset"] for it in doc["items"].values()}
    for aid in (brief.get("required") or {}).get("assets") or []:
        if aid in doc["assets"] and aid not in used:
            D.append(_defect("required_asset", "hard", f"Declared product asset {doc['assets'][aid].get('name')} is not in the cut", [aid], None, {},
                             None, ["Add it as a cutaway", "Leave it out"]))
    for word in brief.get("forbidden_words") or []:
        for tid_, t in doc["titles"].items():
            if word and word.lower() in t["text"].lower():
                D.append(_defect("forbidden_copy", "hard", f"Title \"{t['text']}\" uses a forbidden word ({word})", [tid_], None, {"word": word}, None, ["Reword the title", "Remove the title"]))
    D += story_defects(doc, mat, brief, v1, sec)
    D += jump_defects(doc, mat, brief, v1, sec, rv)
    D += unused_demo_defects(doc, mat, brief, v1, sec, rv)
    if brief.get("recipe") == "howto":
        last_in: dict[str, int] = {}
        for iid, it in v1:
            if it["src"]["in"] < last_in.get(it["asset"], -1):
                D.append(_defect("step_order", "hard", f"Shot '{it.get('label') or iid}' comes before an earlier step in the source", [iid], None, {}, None,
                                 ["Put the steps in source order", "Keep this order"]))
            last_in[it["asset"]] = it["src"]["in"]

    # the rendered file
    measures = None
    if media is not None and Path(media).is_file():
        measures = measure_media(Path(media), float((policy.get("picture") or {}).get("freeze_s", POLICY_DEFAULT["picture"]["freeze_s"])))
        if measures["seconds"] is not None and abs(measures["seconds"] - total) > 0.25:
            D.append(_defect("render_length", "hard", f"The rendered file is {measures['seconds']:.2f} s; the project is {total:.2f} s", [], None, {"file": measures["seconds"]}, key="length"))

        def under(a, b, tracks=("V2", "V1")):
            for tid in tracks:
                hit = [i for i, x in timeline_order(doc, tid) if sec(x["tl"]["in"]) < b and sec(x["tl"]["out"]) > a]
                if hit:
                    return hit[:2]
            return []
        for a, b in measures["black"]:
            D.append(_defect("black_frames", "soft", f"The picture is black from {a:.1f} to {b:.1f} s", under(a, b), [a, b], {"seconds": round(b - a, 2)}, None,
                             ["Replace the shot", "Trim the black part", "Keep it"], key=round(a, 1)))
        for a, b in _merge_spans(measures["frozen"], float(rv["freeze_gap_s"])):
            objs = under(a, b)
            if any(doc["items"][o].get("hold") or o in protected for o in objs):
                continue                               # a hold the edit declared, or declared product imagery: still on purpose
            fix = _unfreeze(doc, mat, brief, objs, r.frames(a), r.frames(b), rv)
            D.append(_defect("frozen_picture", "soft", f"The picture holds still from {a:.1f} to {b:.1f} s ({b - a:.1f} s)", objs, [a, b], {"seconds": round(b - a, 2)}, fix,
                             ["Replace the shot", "Shorten the held part", "Keep it (a still product shot can be right)"], key=round(a, 1), editor=True))
        if not doc["sound"].get("music"):
            for a, b in measures["silence"]:
                if b - a >= 1.5 and a > 0.05:
                    D.append(_defect("silence", "soft", f"Nothing is heard from {a:.1f} to {b:.1f} s", under(a, b, ("V1",)), [a, b], {"seconds": round(b - a, 2)}, None,
                                     ["Trim the pause", "Add music under it", "Keep it"], key=round(a, 1)))
        if measures["lufs"] is not None and not -24.0 <= measures["lufs"] <= -11.0 and said:
            D.append(_defect("loudness", "soft", f"The mix measures {measures['lufs']:.1f} LUFS (expected about -14 to -16)", [], None, {"lufs": measures["lufs"]}, key="lufs"))
        D += placement_defects(doc, Path(media), sec, min_page, float((policy.get("cta") or {}).get("min_s", 1.0)))
        D += colour_defects(Path(media))
        if measures["peak_db"] is not None and measures["peak_db"] > -0.1:
            D.append(_defect("clipping", "soft", f"The sound peaks at {measures['peak_db']:.1f} dBFS", [], None, {"peak_db": measures["peak_db"]}, key="peak"))
    D += sound_defects(doc, r, media, measures, bool(said), policy)
    from . import rules  # B6.5: the standing rules a machine can check

    D += rules.defects(doc, r, policy, media, measures, _defect)
    for c in job_checks or []:
        if c.get("status") == "fail" and c.get("severity") == "required":
            D.append(_defect("render_check", "hard", f"Render check failed: {c['requirement']}", [], None, {"check": c.get("evidence")}, key=c["requirement"]))
    # an editorial finding the editor weighed and dismissed with a reason: kept under `dismissed`, not a defect
    # (by the finding's id: one finding, never every finding of its kind)
    for d in [x for x in D if x.get("editor_choice")]:
        dm = next((x for x in dismissed or [] if isinstance(x, dict) and x.get("id") == d["id"] and str(x.get("why") or "").strip()), None)
        if dm is not None:
            D.remove(d)
            gone.append({"id": d["id"], "code": d["code"], "objects": d["objects"], "message": d["message"], "why": str(dm["why"]).strip()})
    order = {"hard": 0, "soft": 1, "taste": 2}
    D.sort(key=lambda d: (order[d["severity"]], d["range_s"][0] if d["range_s"] else 0.0))
    fixable = [d for d in D if d["repair"] and not d.get("editor_choice")]
    rest = [d for d in D if not d.get("editor_choice")]
    verdict = "clean" if not rest else "repairable" if fixable else "needs_decision"
    return {"verdict": verdict, "defects": D, "dismissed": gone, "counts": {s: sum(1 for d in D if d["severity"] == s) for s in order}
            | {"repairable": len(fixable), "editor_choice": len(D) - len(rest)},
            "measures": measures, "inspected": {"revision_seconds": round(total, 2), "media": str(media) if media else None,
                                               "looked_at": ["project", "evidence"] + (["rendered picture", "rendered sound"] if measures else [])}}


BED_MIN_UNDER_LU, FX_MAX_DB, FOLEY_MIN_UNDER_LU, LOUD_TARGET, LOUD_TOL = 8.0, -9.0, 6.0, -14.0, 1.0


def colour_defects(media: Path) -> list[dict]:
    """A delivery that is not SDR Rec.709 (B6 pilot review: one cut was tagged BT.2020/HLG and played wrong)."""
    from ..edit.caps.probe import read

    try:
        info = read(media)
    except Exception:  # noqa: BLE001
        return []
    tags = {k: info.get(k, "") for k in ("matrix", "primaries", "transfer")}
    if all(v in ("bt709", "") for v in tags.values()):    # untagged reads as Rec.709; a tag that is anything else is not
        return []
    return [_defect("not_sdr", "hard", f"The delivered file is tagged {tags['matrix']}/{tags['primaries']}/{tags['transfer']}, not SDR Rec.709", [], None, tags,
                    None, ["Render again (Luigi converts HDR sources to SDR when it conforms them)"], key="colour")]


def story_defects(doc: dict, mat: dict, brief: dict, v1: list, sec) -> list[dict]:
    """The story's order (B6 round two: "the cuts seemed not according to the story", "the products are not revealed
    in proper order"). Editorial findings, for the editor to act on or dismiss: a shot that opens by following on from
    something ("also", "the second one": luigi/lang sequel_start) placed before the shot it follows in the source; and,
    with two or more products in the brief, the products first named in another order than the creator names them
    (or, when the creator names fewer than two, than the brief lists them). The opening shot is the hook: it may open
    with anything and name any product, so it is left out of both."""
    D: list[dict] = []
    code = lang.code_of(brief, doc)
    seq = sorted(lang.words(code, "sequel_start"), key=lambda w: -len(w.split()))
    said = []
    for iid, it in v1:
        ar = asset_rate(doc, it["asset"])
        said.append((iid, it, lexicon.fix_text(material.spoken_text(mat, it["asset"], float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))), brief)))
    for k, (iid, it, text) in enumerate(said):
        if k == 0:
            continue
        low = " ".join(re.sub(r"[^\w' ]+", " ", text.lower()).split())
        w = next((m for m in seq if low == m or low.startswith(m + " ")), None)
        if not w:
            continue
        later = [o for jid, o, _ in said[k + 1:] if o["asset"] == it["asset"] and o["src"]["out"] <= it["src"]["in"]]
        if later:
            D.append(_defect("story_order", "soft", f"Shot '{it.get('label') or iid}' opens with \"{w}\", but what it follows on from comes later in the cut",
                             [iid], [sec(it["tl"]["in"]), sec(it["tl"]["out"])], {"opens": w}, None,
                             ["Put the shots in the speaker's order", "Trim the opening words", "Keep this order"], key=("seq", iid), editor=True))
    names = lexicon.names_from_brief({k: brief.get(k) for k in ("offer", "products", "lead_product", "text") if brief.get(k)})
    if len(names) >= 2 and v1:
        def order(text: str) -> list[str]:
            low = text.lower()
            hits = sorted((low.find(n.lower()), n) for n in names if n.lower() in low)
            return list(dict.fromkeys(n for _, n in hits))
        cut = order(" ".join(t for _, _, t in said[1:]))
        main = max({it["asset"] for _, it in v1}, key=lambda a: sum(it["tl"]["out"] - it["tl"]["in"] for _, it in v1 if it["asset"] == a))
        words = (mat.get("transcript", {}).get(main) or {}).get("words", [])
        creator = order(lexicon.fix_text(" ".join(str(x["word"]).strip() for x in words), brief))
        ref, whose = (creator, "the creator names them") if len(creator) >= 2 else ([n for n in names if n in cut], "the brief lists them")
        ref = [n for n in ref if n in cut]
        if len(cut) >= 2 and [n for n in cut if n in ref] != ref:
            D.append(_defect("product_order", "soft", f"After the hook, the products are first named in the order {', '.join(cut)}; {whose} {', '.join(ref)}",
                             [iid for iid, _, _ in said[1:]], None, {"cut": cut, "reference": ref}, None,
                             ["Put the products in that order", "Keep this order"], key="products", editor=True))
    return D


def _v2_at(doc: dict, fr: int) -> bool:
    """Whether a cutaway on V2 is on screen at timeline frame fr."""
    return any(x["track"] == "V2" and x["tl"]["in"] <= fr < x["tl"]["out"] for x in doc["items"].values())


def jump_defects(doc: dict, mat: dict, brief: dict, v1: list, sec, rv: dict | None = None) -> list[dict]:
    """A cut that joins two parts of one take inside a sentence, with material skipped between them: the speaker jumps
    in the frame while the sentence runs on (B6 round two: "very abrupt cut around 10 s", the bea agent cut). A join
    at a sentence boundary is an ordinary cut between lines, and a join a cutaway covers is hidden: neither is a
    finding, so a clean cut of whole lines in the speaker's order has none. Editorial: the repair (a clean cutaway over
    the join, picture only) is the editor's to send."""
    rv = rv or review_settings(None)
    D: list[dict] = []
    r = rate_of(doc)
    code = lang.code_of(brief, doc)
    punct = lang.sentence_end(code)
    avoid: set = set()
    for (iid, it), (jid, nx) in zip(v1, v1[1:], strict=False):
        if it["asset"] != nx["asset"]:
            continue
        ar = asset_rate(doc, it["asset"])
        t_out, t_in = float(ar.seconds(it["src"]["out"])), float(ar.seconds(nx["src"]["in"]))
        skip = t_in - t_out
        if abs(skip) < float(rv["jump_min_skip_s"]):
            continue                                   # the take runs on, or a breath was trimmed
        join = nx["tl"]["in"]
        if _v2_at(doc, join) or _v2_at(doc, join - 1):
            continue                                   # a cutaway hides the join
        words = (mat.get("transcript", {}).get(it["asset"]) or {}).get("words", [])
        edge = float(rv["word_edge_s"])
        if any(punct.search(str(w["word"]).strip()) for w in words):
            _, ends = material.boundary(words, float(ar.seconds(it["src"]["in"])), t_out, code)
            starts, _ = material.boundary(words, t_in, float(ar.seconds(nx["src"]["out"])), code)
        else:                                          # no punctuation to read sentences by: the lines the material split at
            spans = material.split_lines(words)
            k_out = max((k for k, w in enumerate(words) if float(w["end"]) <= t_out + edge), default=-1)
            k_in = min((k for k, w in enumerate(words) if float(w["start"]) >= t_in - edge), default=len(words))
            ends, starts = k_out + 1 in {j for _, j in spans} or k_out < 0, k_in in {i for i, _ in spans} or k_in >= len(words)
        if ends and starts:
            continue                                   # one line ends and the next begins: an ordinary cut
        last = max((float(w["end"]) for w in words if float(w["end"]) <= t_out + edge), default=t_out)
        first = min((float(w["start"]) for w in words if float(w["start"]) >= t_in - edge), default=t_in)
        pause = round(max(0.0, t_out - last) + max(0.0, first - t_in), 2)
        a = max(it["tl"]["in"], join - r.frames(float(rv["cover_before_s"])))
        b = min(nx["tl"]["out"], join + r.frames(float(rv["cover_after_s"])))
        fix = _band_cutaway(doc, mat, jid, nx, (a, b), brief, rv, avoid)
        if fix:
            op = fix["ops"][0]
            avoid.add(_bucket(doc, op["asset"], op["src"]["in"]))
        D.append(_defect("jump_cut", "soft", f"The cut at {sec(join):.1f} s skips {abs(skip):.1f} s of one take inside a sentence (pause {pause:.2f} s): "
                         "the speaker jumps in the frame", [iid, jid], [sec(a), sec(b)], {"skip_s": round(skip, 2), "pause_s": pause},
                         {**fix, "why": "a clean cutaway over the join hides the jump; the voice runs on"} if fix else None,
                         ["Lay a cutaway over the join", "Cut at the end of the sentence", "Keep the jump"], key=("jump", iid, jid), editor=True))
    return D


def _clean(w: dict, cl: dict) -> bool:
    """A window of picture with nothing in the way: bright enough, no blank band, burned-in text or black."""
    return (w.get("brightness", 0.5) >= float(cl["min_brightness"]) and w.get("blank_band_share", 0) < float(cl["max_band_share"])
            and (w.get("burned_text_share") or 0) < float(cl["max_text_share"]) and w.get("black_share", 0) <= float(cl["max_black_share"]))


def unused_demo_defects(doc: dict, mat: dict, brief: dict, v1: list, sec, rv: dict | None = None) -> list[dict]:
    """A moment where the creator says they show the product in use (luigi/lang demo_cue: "let me show you", "a few
    drops"), left out of the cut (B6 round two: "the application shots were missing, otherwise the hook was good"). A
    cue is matched word for word, never inside a word. The silent footage just after such a line, which is where the
    showing happens, is offered as a cutaway over a middle line of the cut, picture only. A creator who never says
    they show it gives no finding: a cut that leaves out silent footage is the editor's ordinary choice. Editorial."""
    from .blueprint import CUT_MAX_S, CUT_MIN_S

    rv = rv or review_settings(None)
    r = rate_of(doc)
    used = [(x["asset"], x["src"]["in"], x["src"]["out"]) for x in doc["items"].values()]

    def in_cut(aid, f0, f1):
        return any(a == aid and f0 < o and f1 > i for a, i, o in used)
    code = lang.code_of(brief, doc)
    cues = [c.lower().split() for c in lang.words(code, "demo_cue")]
    said = []
    for aid, tr in (mat.get("transcript") or {}).items():
        if aid not in doc["assets"]:
            continue
        ar = asset_rate(doc, aid)
        ws = tr.get("words") or []
        toks = [material.norm(y["word"]) for y in ws]
        for k, x in enumerate(ws):
            if (any(toks[k:k + len(c)] == c for c in cues) and not in_cut(aid, ar.frames(float(x["start"])), ar.frames(float(x["end"])))
                    and not any(a == aid and abs(float(x["start"]) - t) < float(rv["demo_repeat_s"]) for a, t, _ in said)):
                said.append((aid, float(x["start"]), " ".join(str(y["word"]) for y in ws[k:k + 6])))
    if not said:
        return []
    silent = []
    for aid, t, _ in said:
        ar = asset_rate(doc, aid)
        obs = (mat.get("observe", {}).get(aid) or {}).get("obs")
        words = (mat.get("transcript", {}).get(aid) or {}).get("words", [])
        for s in ((mat.get("shots") or {}).get(aid) or {}).get("shots") or []:
            t0, t1 = float(s["start_s"]), float(s["end_s"])
            if not t - float(rv["demo_lead_s"]) <= t0 <= t + float(rv["demo_near_s"]) or t1 - t0 < CUT_MIN_S or any(t0 <= float(x["start"]) < t1 for x in words):
                continue
            w = observe.window(obs, t0, t1)
            if _clean(w, rv["clean"]) and not in_cut(aid, ar.frames(t0), ar.frames(t1)) and (aid, t0, t1) not in [z[:3] for z in silent]:
                silent.append((aid, t0, t1, (w.get("still_share", 0), -w.get("sharpness", 0))))
    silent.sort(key=lambda z: z[3])                    # the most moving, then the sharpest
    mids = v1[1:-1] or v1
    host = max(mids, key=lambda kv: kv[1]["tl"]["out"] - kv[1]["tl"]["in"], default=None)
    fix = None
    if silent and host:
        aid, t0, t1, _ = silent[0]
        room = host[1]["tl"]["out"] - host[1]["tl"]["in"] - r.frames(float(rv["demo_margin_s"]))
        n = min(r.frames(min(CUT_MAX_S, t1 - t0)), room)
        at = host[1]["tl"]["in"] + r.frames(float(rv["demo_offset_s"]))
        if n >= r.frames(CUT_MIN_S) and not any(x["track"] == "V2" and x["tl"]["in"] < at + n and x["tl"]["out"] > at for x in doc["items"].values()):
            ar = asset_rate(doc, aid)
            fix = {"ops": [{"op": "item.insert", "track": "V2", "asset": aid, "src": {"in": ar.frames(t0), "out": ar.frames(t0) + r.to(n, ar)},
                            "tl": {"in": at, "out": at + n}, "label": "b-roll", "audio": {"from": "none", "role": "none"}}],
                   "why": "the product in use, over a middle line of the cut; the voice runs on"}
    parts = [f"\"{x}\" at {t0:.1f} s" for _, t0, x in said[:2]]
    parts += [f"{doc['assets'][a].get('name', a)} {t0:.1f} to {t1:.1f} s (no words, just after it)" for a, t0, t1, _ in silent[:2]]
    return [_defect("unused_demo", "soft", "The creator says they show the product, and that moment is not in the cut: " + "; ".join(parts)
                    + (" (no clean silent footage follows the line: use the line itself, its picture would not match other words)" if not fix else ""),
                    [host[0]] if host else [], None, {"silent": [[a, round(t0, 2), round(t1, 2)] for a, t0, t1, _ in silent[:5]],
                                                       "said": [[a, round(t0, 2), x] for a, t0, x in said[:5]]}, fix,
                    ["Lay it over a middle line", "Use the line that says it", "Keep the cut as it is"], key="demo", editor=True)]


def _merge_spans(spans, gap: float = 0.1) -> list[tuple[float, float]]:
    """Frozen stretches the detector reports in pieces (a still with grain) joined into one."""
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _unfreeze(doc: dict, mat: dict, brief: dict, objs: list[str], a: int, b: int, rv: dict | None = None) -> dict | None:
    """The repair for a held picture (B6 round two: "the freeze was not required", "a little too long"): a cutaway
    ends where its picture stops moving (or goes, when too little of it is left); a held stretch inside a talking shot
    gets a clean cutaway over it, picture only. Whether the hold is wanted is the editor's call: the finding is soft."""
    r = rate_of(doc)
    for o in objs:
        it = doc["items"][o]
        if it["track"] != "V2":
            continue
        keep = a - it["tl"]["in"]
        if keep >= r.frames(SHORT_S) * 2:
            ar = asset_rate(doc, it["asset"])
            return {"ops": [{"op": "item.trim", "id": o, "src": {"in": it["src"]["in"], "out": it["src"]["in"] + r.to(keep, ar)}}],
                    "why": "the cutaway ends where its picture stops moving"}
        return {"ops": [{"op": "item.remove", "id": o}], "why": "the cutaway is mostly a held frame"}
    v1 = [o for o in objs if doc["items"][o]["track"] == "V1"]
    if not v1:
        return None
    fix = _band_cutaway(doc, mat, v1[0], doc["items"][v1[0]], (a, b), brief, rv)
    return {**fix, "why": "a clean cutaway over the held part; the line keeps its sound"} if fix else None


def _band_span(doc: dict, it: dict, obs: dict | None, ar) -> tuple[int, int] | None:
    """The timeline frames of a V1 shot where its source shows a blank band (from the observed frames)."""
    band = (obs or {}).get("band") or []
    step = float((obs or {}).get("step_s") or 0)
    if not band or step <= 0:
        return None
    s0, s1 = float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))
    hit = [k * step for k, v in enumerate(band) if v >= observe.BAND_ROW and s0 - step < k * step < s1]
    if not hit:
        return None
    r = rate_of(doc)
    a = it["tl"]["in"] + r.frames(max(0.0, min(hit) - s0))
    b = it["tl"]["in"] + r.frames(min(s1, max(hit) + step) - s0)
    a, b = max(it["tl"]["in"], a), min(it["tl"]["out"], b)
    return (a, b) if b - a >= 2 else None


def _covered(doc: dict, a: int, b: int) -> bool:
    """Whether cutaways on V2 cover timeline frames a to b."""
    t = a
    for _, x in sorted(((i, x) for i, x in doc["items"].items() if x["track"] == "V2"), key=lambda kv: kv[1]["tl"]["in"]):
        if x["tl"]["in"] <= t < x["tl"]["out"]:
            t = x["tl"]["out"]
    return t >= b


def _bucket(doc: dict, aid: str, f: int) -> tuple[str, int]:
    """A source moment to the second: cutaways from the same second of footage count as the same picture."""
    return aid, f // max(1, asset_rate(doc, aid).frames(1.0))


def _band_cutaway(doc: dict, mat: dict, iid: str, it: dict, span: tuple[int, int], brief: dict, rv: dict | None = None, avoid: set | None = None) -> dict | None:
    """A clean cutaway over part of a talking shot, picture only, so the line keeps its sound (the repair for a blank
    band, a held picture and a jump within one take). The shot is one the material found clean (no band, burned text,
    black or dark picture: the policy's review.clean), with no words said in it, long enough, not the moment the line
    itself shows and not a second of footage already in the cut or in `avoid`; declared product imagery first, then
    the most moving and sharpest. None when no shot qualifies (the agent picks another take or range)."""
    rv = rv or review_settings(None)
    r = rate_of(doc)
    need = span[1] - span[0]
    if any(x["track"] == "V2" and x["tl"]["in"] < span[1] and x["tl"]["out"] > span[0] for x in doc["items"].values()):
        return None                                    # a cutaway already sits over part of it: two cannot share V2
    used = {_bucket(doc, x["asset"], x["src"]["in"]) for x in doc["items"].values()} | set(avoid or ())
    prod = set((brief.get("required") or {}).get("assets") or [])
    best = None
    for aid, sh in (mat.get("shots") or {}).items():
        if aid not in doc["assets"]:
            continue
        ar = asset_rate(doc, aid)
        obs = (mat.get("observe", {}).get(aid) or {}).get("obs")
        words = (mat.get("transcript", {}).get(aid) or {}).get("words", [])
        for s in sh.get("shots") or []:
            t0, t1 = float(s["start_s"]), float(s["end_s"])
            if ar.to(ar.frames(t1) - ar.frames(t0), r) < need:
                continue
            if aid == it["asset"] and t0 < float(ar.seconds(it["src"]["out"])) and t1 > float(ar.seconds(it["src"]["in"])):
                continue                               # the moment the line shows: no cover
            w = observe.window(obs, t0, t1)
            if not _clean(w, rv["clean"]) or any(t0 <= float(x["start"]) < t1 for x in words) or _bucket(doc, aid, ar.frames(t0)) in used:
                continue
            score = (aid in prod, -w.get("still_share", 0), w.get("sharpness", 0))
            if best is None or score > best[0]:
                best = (score, aid, ar.frames(t0), ar)
    if best is None:
        return None
    _, aid, f0, ar = best
    return {"ops": [{"op": "item.insert", "track": "V2", "asset": aid, "src": {"in": f0, "out": f0 + r.to(need, ar)},
                     "tl": {"in": span[0], "out": span[1]}, "label": "product" if aid in prod else "b-roll",
                     "audio": {"from": "none", "role": "none"}}],
            "why": "a clean cutaway over the banded part; the line keeps its sound"}


def placement_defects(doc: dict, media: Path, sec, min_page: float = 0.3, cta_min_s: float = 1.0) -> list[dict]:
    """Text that sits on a face or on the product label in the rendered cut (B6 pilot review, 7 Dec 2026). The caption
    pass already gives every page and title a place clear of faces and the label, moving and shrinking it; what it could
    not clear is in the render's caption layout. That is a defect with a repair (Ravindra, 8 Dec 2026: "try to avoid as
    much as possible"): caption pages are split into shorter ones (a smaller block finds a clear place more easily) and
    titles are set smaller. A page is split only where both halves are pages the pager itself would make (see
    _unclutter): when none is, there is nothing to try. Only a defect that survives its repair becomes a soft finding for
    the person (the edit tools mark it so); one with no repair to try is soft at once."""
    import json

    D = []
    for f in sorted(media.parent.glob("*_caption_layout.json"))[:1]:
        try:
            lay = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        hits: dict[str, list] = {}
        for kind, items in (("caption", lay.get("pages") or []), ("title", lay.get("titles") or [])):
            for it in items:
                cov = [c for c in it.get("covers") or [] if c in ("face", "product")]
                if not cov:
                    continue
                text = " ".join(it.get("lines") or [it.get("text") or ""])[:40]
                a, b = float(it["start"]), float(it["end"])
                coll = "captions" if kind == "caption" else "titles"
                objs = [k for k, x in doc[coll].items() if sec(x["tl"]["in"]) < b and sec(x["tl"]["out"]) > a]
                hits.setdefault("text_over_face" if "face" in cov else "text_over_product", []).append((kind, text, a, b, objs))
        D += _cta_defects(doc, lay, sec, cta_min_s)
        for code, hs in hits.items():
            what = "a face" if code == "text_over_face" else "the product label"
            for kind, text, a, b, objs in hs:          # one defect per caption page or title: a repair elsewhere is not this one's
                ops = [op for o in objs for op in _unclutter(doc, o, min_page)]
                d = _defect(code, "hard" if ops else "soft", f"{kind.capitalize()} \"{text}\" covers {what} at {a:.1f} s"
                            + ("" if ops else ": no clear place in the safe zone, and nothing shorter or smaller to try"), objs, [a, b],
                            {"times": [round(a, 2)]},
                            {"ops": ops, "why": "a shorter caption page or a smaller title, so it finds a clear place"} if ops else None,
                            ["Use a wider shot there", "Fewer words on that page", "Keep it"], key=(code, kind, round(a, 2), round(b, 2), tuple(objs)))
                d["soft_after_repair"] = True
                for op in ops:                         # the attempt is recorded with the change itself: what, where and which block
                    op["repairs"] = {"defect": d["id"], "code": code, "range_s": [round(a, 3), round(b, 3)], "objects": list(objs)}
                D.append(d)
    return D


def _cta_defects(doc: dict, lay: dict, sec, min_s: float) -> list[dict]:
    """Where the call to action landed in the render (B6 round two: an end card over the last caption page, and one
    placed high on the screen). Over a caption page: the repair starts the end card when the words under it end, when
    at least `min_s` of it is left (else the editor chooses). Outside the placement's reach band (luigi/edit/safezones.json):
    soft, since the caption pass already tried every place within reach and none was clear."""
    D = []
    for t in lay.get("titles") or []:
        if t.get("role") != "cta":
            continue
        a, b = float(t["start"]), float(t["end"])
        objs = [k for k, x in doc["titles"].items() if x.get("role") == "cta" and sec(x["tl"]["in"]) < b and sec(x["tl"]["out"]) > a]
        if "caption" in (t.get("covers") or []) and objs:
            tt = doc["titles"][objs[0]]
            under = [c["tl"]["out"] for c in doc["captions"].values() if c["tl"]["in"] < tt["tl"]["out"] and c["tl"]["out"] > tt["tl"]["in"]]
            start = max(under) if under else tt["tl"]["in"]
            r = rate_of(doc)
            ok = tt["tl"]["out"] - start >= r.frames(min_s)
            fix = {"ops": [{"op": "title.set", "id": objs[0], "tl": {"in": start, "out": tt["tl"]["out"]}}],
                   "why": "the end card comes up when the words under it end"} if ok and start > tt["tl"]["in"] else None
            D.append(_defect("cta_over_captions", "hard" if fix else "soft", f"The end card \"{t.get('text', '')}\" covers a caption page at {a:.1f} s",
                             objs, [a, b], {}, fix, ["Hold the last shot longer so the end card has its own time", "Shorter end card text", "Keep it"],
                             key=("cta_cap", round(a, 2))))
        band = t.get("reach")
        if band and t.get("y") is not None and not band[0] <= float(t["y"]) <= band[1]:
            D.append(_defect("cta_out_of_reach", "soft", f"The end card \"{t.get('text', '')}\" sits at {float(t['y']):.0%} of the safe zone's height, "
                             f"outside the reach band ({band[0]:.0%} to {band[1]:.0%}): nothing within reach was clear of faces, the product and captions",
                             objs, [a, b], {"y": t["y"], "band": band}, None,
                             ["Use a last shot with room in the lower middle", "Shorter end card text", "Keep it"], key=("cta_reach", round(a, 2)), editor=True))
    return D


def tried_in_history(batches: list[dict], revision: int, defects: list[dict] | None = None, doc: dict | None = None) -> set[str]:
    """The defects in `defects` that a repair already applied up to `revision` was aimed at: a change whose ops carry
    `repairs` (the code, time range and blocks of the text it moved), in the project's history with or without an edit
    run. Per block: a repair counts for a defect of the same code on the caption page or title it changed, or on a page
    the repair's own ops made from it (a page split in two is still the page that was tried), wherever later edits have
    moved it; not for text elsewhere, nor a page another op of the same change made. Only when none of those blocks is left in `doc` (the captions were rebuilt) is the time range
    compared instead. A repair that was undone (by revision `revision`) does not count. With no `defects`, the ids the
    repairs were recorded against."""
    live = [b for b in batches if int(b.get("new_rev", 0)) <= revision]
    undone = {b.get("undo_of") for b in live if b.get("undo_of")}
    marks = []
    for b in live:
        if b.get("undo_of") or b.get("id") in undone:
            continue
        by_mark: dict[str, dict] = {}
        for o in b.get("ops") or []:
            if isinstance(o, dict) and o.get("repairs"):
                m = o["repairs"] if isinstance(o["repairs"], dict) else {"defect": str(o["repairs"])}
                k = str(m.get("defect") or id(o))
                mk = by_mark.setdefault(k, {**m, "blocks": set(m.get("objects") or [])})
                if o.get("id"):                        # the page the repair made (an applied add carries its new id)
                    mk["blocks"].add(str(o["id"]))
        marks += by_mark.values()                      # never a block another op of the same change made
    if defects is None:
        return {m["defect"] for m in marks if m.get("defect")}
    present = None if doc is None else set(doc.get("captions") or {}) | set(doc.get("titles") or {})
    out = set()
    for d in defects:
        rng = d.get("range_s")
        for m in marks:
            if m.get("defect") == d["id"]:
                out.add(d["id"])
            elif m.get("code") != d["code"]:
                continue
            elif set(d.get("objects") or []) & m["blocks"]:
                out.add(d["id"])
            elif (present is None or not (m["blocks"] & present)) and rng and m.get("range_s"):
                a, b = m["range_s"]
                if min(b, rng[1]) - max(a, rng[0]) > 0.05:
                    out.add(d["id"])
    return out


def after_repair(rep: dict, stuck: set[str]) -> dict:
    """A defect marked soft_after_repair that survived its repair (its id is in `stuck`) is soft from then on: Luigi
    tried, and what is left is the person's call. Counts follow. `stuck`: the ids of defects a repair was aimed at."""
    for d in rep["defects"]:
        if d.pop("soft_after_repair", False) and d["id"] in stuck and d["severity"] == "hard":
            d["severity"] = "soft"
            d["repair"] = None
            d["message"] += " (Luigi tried shorter pages and smaller titles; the shot leaves no clear place)"
    rep["counts"] = {s: sum(1 for d in rep["defects"] if d["severity"] == s) for s in ("hard", "soft", "taste")} | {
        "repairable": sum(1 for d in rep["defects"] if d["repair"] and not d.get("editor_choice")),
        "editor_choice": sum(1 for d in rep["defects"] if d.get("editor_choice"))}
    return rep


def _unclutter(doc: dict, oid: str, min_page: float = 0.3) -> list[dict]:
    """The repair for one block on a face or the label: a title is set at 80% of its size; a caption page becomes two
    pages, split where both halves are pages the pager would make itself (B6 round two: repeated halving left one-word
    pages on screen for 0.07 s). Each half keeps at least two words and stays on screen at least `min_page` seconds,
    the first half does not end on a weak word (luigi/lang caption_weak_end), and of the splits left the one nearest
    the middle, at the speaker's longest pause, wins. No such split: nothing to try (the finding goes to the person)."""
    if oid in doc["titles"]:
        st = dict(doc["titles"][oid].get("style") or {})
        return [{"op": "title.set", "id": oid, "style": {**st, "size": max(8, round(float(st.get("size", 60)) * 0.8))}}]
    c = doc["captions"].get(oid)
    ws = (c or {}).get("words") or []
    if len(ws) < 4:
        return []
    floor = rate_of(doc).frames(min_page) if doc.get("sequence") else round(min_page * 30)
    weak = {w.lower() for w in lang.words(lang.code_of(doc.get("brief") or {}, doc), "caption_weak_end")}
    best = None
    for k in range(2, len(ws) - 1):
        cut = int(ws[k]["in"])
        if not (c["tl"]["in"] + floor <= cut <= c["tl"]["out"] - floor):
            continue
        if re.sub(r"[^\w']+", "", str(ws[k - 1]["w"])).lower() in weak:
            continue
        pause = int(ws[k]["in"]) - int(ws[k - 1]["out"])
        score = (abs(k - len(ws) / 2), -pause)
        if best is None or score < best[0]:
            best = (score, k, cut)
    if best is None:
        return []
    _, k, cut = best
    keep = {"from": c.get("from"), "edited": bool(c.get("edited")), **({"edited_by": c["edited_by"]} if c.get("edited_by") else {})}
    return [{"op": "caption.remove", "id": oid},
            {"op": "caption.add", "tl": {"in": c["tl"]["in"], "out": cut}, "text": " ".join(str(w["w"]) for w in ws[:k]), "words": ws[:k], **keep},
            {"op": "caption.add", "tl": {"in": cut, "out": c["tl"]["out"]}, "text": " ".join(str(w["w"]) for w in ws[k:]), "words": ws[k:], **keep}]


def sound_report(media: Path | None) -> dict | None:
    """The mix's own report for a render: the `sound` block of verification.json beside the master."""
    import json

    if media is None:
        return None
    for f in sorted(Path(media).parent.glob("*verification*.json")):
        try:
            return json.loads(f.read_text(encoding="utf-8")).get("sound")
        except (OSError, ValueError):
            continue
    return None


def sound_defects(doc: dict, r, media: Path | None, measures: dict | None, speech: bool, policy: dict | None = None) -> list[dict]:
    """B6.5 The sound rules (earlier Luigi's standing rule, as checks): the mix is designed, not dropped in. From the
    project: a plan exists, each title has its accent, no effect is louder than the plan allows. From the render's own
    report: no placeholder bed, no whoosh on every cut unless the plan asks, a room tone layer when the plan has one,
    the bed far enough under the voice, the b-roll's sound under the voice, stems delivered, and loudness on the muxed
    master inside a LU of the target."""
    from ..project import sounddesign as SD
    from ..project.timebase import AUDIO_RATE
    from . import rules

    policy = policy or {}

    D: list[dict] = []
    snd = doc.get("sound") or {}
    des = snd.get("design")
    v1 = timeline_order(doc, "V1")
    if not v1:
        return D
    rep = sound_report(media) if media is not None and Path(media).is_file() else None
    if des is None or not rules.on(policy, "sound_designed"):
        return D                                       # a cut built before sound plans existed (B6, by hand) is left as it is
    d = SD.normalise(des)
    off = set((des.get("off") or {}).get("accent") or [])
    if d["type_accent"]["on"]:
        beat_of = {}
        for row in des.get("beats") or []:
            for h in row.get("heard") or []:
                if h.get("layer") == "accent" and h.get("at_s") is not None:
                    beat_of[round(float(h["at_s"]), 1)] = row.get("beat")
        for tid, t in sorted(doc["titles"].items(), key=lambda kv: kv[1]["tl"]["in"]):
            at = r.samples(t["tl"]["in"])
            if any(abs(s["at_sample"] - at) <= AUDIO_RATE // 10 for s in snd.get("sfx") or []):
                continue
            if beat_of.get(round(float(r.seconds(t["tl"]["in"])), 1)) in off:
                continue                                # the person switched this accent off in the plan
            D.append(_defect("sound_type_accent", "soft", f"Title \"{t['text'][:40]}\" comes on with no sound", [tid], [float(r.seconds(t["tl"]["in"])), float(r.seconds(t["tl"]["out"]))], {},
                             {"ops": [{"op": "sfx.add", "at_sample": at, "kind": d["type_accent"]["kind"], "gain_db": d["type_accent"]["gain_db"],
                                       "label": f"type entrance: {t['text'][:40]}"}], "why": "the plan gives each type entrance a soft accent"}, key=tid))
    for s in snd.get("sfx") or []:
        if float(s.get("gain_db", -14.0)) > FX_MAX_DB:
            D.append(_defect("sound_fx_level", "soft", f"Sound effect {s.get('kind')} at {s['at_sample'] / AUDIO_RATE:.1f} s plays at {float(s.get('gain_db')):g} dB: louder than an accent under a voice should be",
                             [s["id"]], None, {"gain_db": s.get("gain_db"), "max_db": FX_MAX_DB},
                             {"ops": [{"op": "sfx.set", "id": s["id"], "gain_db": -14.0}], "why": "brought down to -14 dB"}, key=s["id"]))
    if rep is None:
        return D
    if str(rep.get("music") or "").startswith("luigi synth") and not d["bed"].get("placeholder"):
        D.append(_defect("sound_placeholder_bed", "soft", "A synthesised placeholder bed is in the mix, and the plan has no music", [], None, {"music": rep.get("music")}, key="bed"))
    n_cut = sum(1 for e in rep.get("sfx") or [] if str(e.get("why", "")).startswith("cut "))
    if n_cut and not d["cut_whoosh"]:
        D.append(_defect("sound_cut_whoosh", "soft", f"A synthesised whoosh plays on {n_cut} cut(s), and the plan does not ask for it", [], None, {"cuts": n_cut}, key="whoosh"))
    stems = set(rep.get("stems") or []) | set(rep.get("parts_of_sfx") or [])
    if stems and not {"dialogue", "music", "sfx", "mix"} <= stems:
        D.append(_defect("sound_stems", "hard", f"Stems are missing from the package: {', '.join(sorted({'dialogue', 'music', 'sfx', 'mix'} - stems))}", [], None, {"stems": sorted(stems)}, key="stems"))
    if d["room_tone"]["on"] and stems and "ambience" not in stems:
        D.append(_defect("sound_room_tone", "soft", "The plan has a room tone, but none could be made from this footage: no quiet between the words, or a noise gate left nothing there",
                         [], None, {"stems": sorted(stems)}, None, ["Leave it without room tone", "Add a room tone recording to the project"], key="tone"))
    aud = rep.get("audibility") or {}
    below = aud.get("music_below_speech_lu")
    if doc["sound"].get("music") and below is not None and below < BED_MIN_UNDER_LU:
        lower = round(min(6.0, BED_MIN_UNDER_LU - below + 1.0), 1)
        D.append(_defect("sound_bed_level", "soft", f"The music sits only {below:g} LU under the voice while someone speaks (the rule is at least {BED_MIN_UNDER_LU:g})", ["music"], None,
                         {"music_below_speech_lu": below},
                         {"ops": [{"op": "sound.set_design", "design": {**des, "bed": {**d["bed"], "lufs": d["bed"]["lufs"] - lower, "max_below_lu": max(d["bed"]["max_below_lu"], BED_MIN_UNDER_LU + 4)}}}],
                          "why": f"the bed is set {lower:g} dB lower"}, key="bedlevel"))
    if aud.get("product_lufs") is not None and aud.get("speech_lufs") is not None and aud["speech_lufs"] - aud["product_lufs"] < FOLEY_MIN_UNDER_LU:
        D.append(_defect("sound_foley_level", "soft", f"The b-roll's own sound is {aud['speech_lufs'] - aud['product_lufs']:.1f} LU under the voice where it plays (at least {FOLEY_MIN_UNDER_LU:g})",
                         [], None, {"product_lufs": aud["product_lufs"], "speech_lufs": aud["speech_lufs"]},
                         {"ops": [{"op": "sound.set_design", "design": {**des, "foley": {**d["foley"], "under_voice_lu": min(22.0, d["foley"]["under_voice_lu"] + 6.0)}}}],
                          "why": "the b-roll's sound is set 6 dB lower"}, key="foley"))
    if speech and rules.on(policy, "loudness_on_master") and measures and measures.get("lufs") is not None and abs(measures["lufs"] - LOUD_TARGET) > LOUD_TOL:
        D.append(_defect("sound_master_loudness", "soft", f"The muxed master measures {measures['lufs']:.1f} LUFS (target {LOUD_TARGET:g}, within {LOUD_TOL:g})", [], None,
                         {"lufs": measures["lufs"]}, key="master"))
    return D


def repair_batch(doc: dict, mat: dict, defects: list[dict]) -> dict:
    """One batch from the repairs that do not collide (each object repaired once), with captions rebuilt if a cut moved."""
    from copy import deepcopy

    from ..project.ops import apply_one
    from ..project.schema import recompute

    ops, fixed, touched, recap = [], [], set(), False
    for d in defects:
        fx = d.get("repair")
        if not fx or not fx.get("ops") or set(d["objects"]) & touched or any(o["op"] == "captions.replace" for o in fx["ops"]) and recap:
            continue
        ops += deepcopy(fx["ops"])
        fixed.append(d["id"])
        touched |= set(d["objects"])
        recap = recap or bool(fx.get("recaption")) or any(o["op"] == "captions.replace" for o in fx["ops"])
    if recap and not any(o["op"] == "captions.replace" for o in ops):
        work = deepcopy(doc)
        for op in ops:
            apply_one(work, deepcopy(op), assemble.ACTOR)
        recompute(work)
        # moved cuts change the film's length: keep it on a hundredth of a second in the same pass (see length_rounding)
        extra = assemble.round_tail(work)
        v1 = timeline_order(work, "V1")
        protected = {next(iter(k["target"].values())) for k in work["constraints"].values()}
        if extra and v1 and v1[-1][0] not in protected:
            iid, it = v1[-1]
            ar = asset_rate(work, it["asset"])
            new_out = it["src"]["out"] - rate_of(work).to(extra, ar)
            words = material.transcripts(mat).get(it["asset"]) or []
            if new_out - it["src"]["in"] > 6 and not any(float(w["start"]) < float(ar.seconds(new_out)) < float(w["end"]) for w in words):
                trim = {"op": "item.trim", "id": iid, "src": {"in": it["src"]["in"], "out": new_out}, "ripple": True}
                ops.append(trim)
                apply_one(work, deepcopy(trim), assemble.ACTOR)
                recompute(work)
        ops += assemble.caption_ops(work, mat)
    return {"ops": ops, "fixes": fixed}
