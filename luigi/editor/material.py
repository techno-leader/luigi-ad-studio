"""B6.2 Evidence-based material selection: candidate lines and shots with exact source ranges, what was measured, a
score per role, a confidence, and the evidence ids behind each.

Lines come from the transcript words, cut where the speaker pauses or a sentence ends. Shots come from the shot
boundaries. Both carry the local picture and sound measures (`observe`). The role scores are fixed, readable rules;
a connected agent is free to judge the text itself, but must still cite these ranges and evidence ids.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import lang
from ..project.timebase import Rate
from . import lexicon, observe

PAUSE_S, MAX_LINE_S, MAX_LINE_WORDS, HEAD_PAD_S, TAIL_PAD_S = 0.45, 9.0, 26, 0.06, 0.14
ROLES = ("hook", "problem", "proof", "product", "cta", "step")
# The words that score a line for each role, the opening and closing lines and how a sentence ends are the language's
# (luigi/lang/<code>.json, picked by brief.language), never written here.


def lex(code: str | None, role: str) -> tuple[str, ...]:
    return lang.words(code, f"roles.{role}")


def norm(w: str) -> str:
    return re.sub(r"[^\w']+", "", str(w).lower())


def load(store, pid: str, doc: dict) -> dict:
    """The newest evidence of each kind per asset: {"transcript": {asset: {evidence, words}}, "shots": {...}, "observe": {...}}."""
    out: dict = {"transcript": {}, "shots": {}, "observe": {}}
    for ev in store.q("SELECT * FROM evidence WHERE project=? ORDER BY created", (pid,)):
        if ev["asset_id"] not in doc["assets"] or ev["capability"] not in out:
            continue
        files = json.loads(ev["files"] or "[]")
        if not files or not Path(files[0]).is_file():
            continue
        body = json.loads(Path(files[0]).read_text(encoding="utf-8"))
        key = {"transcript": "words", "shots": "shots"}.get(ev["capability"])
        val = body.get(key, []) if key else body
        if key == "words":
            val = lexicon.fix_words(join_marks(fix_words(val)), {**(doc.get("brief") or {}), "brand": doc.get("brand") or (doc.get("brief") or {}).get("brand"),
                                                                          "brands_root": str(getattr(store, "root", "") or "") or None})
        out[ev["capability"]][ev["asset_id"]] = {"evidence": ev["id"], **({key: val} if key else {"obs": val})}
    return out


GLUE = re.compile(r"^(?:[-\u2010\u2011]\w|\.[a-z]{2,4}\b|%|'s\b|n't\b)", re.I)


def join_marks(words: list[dict]) -> list[dict]:
    """Put back together what the recogniser split at a mark: "multi" "-tasking", "money" "-back", "90" "%",
    a store address and its ".ca". On screen these read as one word; with a space they read as a mistake."""
    out: list[dict] = []
    for w in words:
        t = str(w.get("word", "")).strip()
        if out and t and GLUE.match(t) and float(w["start"]) - float(out[-1]["end"]) < 0.6:
            prev = out[-1]
            out[-1] = dict(prev, word=str(prev.get("word", "")).strip() + t, end=max(float(prev["end"]), float(w["end"])))
        else:
            out.append(dict(w))
    return out


def fix_words(words: list[dict]) -> list[dict]:
    """Give words the aligner left without a length (numbers and symbols such as "90" and "%") the back half of the word
    before them and the gap after, so they are not dropped from shots and captions."""
    out = [dict(w, start=float(w["start"]), end=float(w["end"])) for w in words]

    def lost(w):                                       # not aligned to the sound, or no length at all; a short aligned word ("I") is left alone
        return w.get("aligned") is False or w["end"] - w["start"] <= 0.001
    i = 0
    while i < len(out):
        if not lost(out[i]) or i == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(out) and lost(out[j + 1]):
            j += 1
        prev = out[i - 1]
        hi = out[j + 1]["start"] - 0.02 if j + 1 < len(out) else out[j]["end"] + 0.25
        lo = prev["start"] + 0.5 * (prev["end"] - prev["start"])
        if hi - lo >= 0.06 * (j - i + 1):
            prev["end"] = round(lo, 3)
            step = (hi - lo) / (j - i + 1)
            for n, k in enumerate(range(i, j + 1)):
                out[k].update(start=round(lo + n * step, 3), end=round(lo + (n + 1) * step, 3), placed=True)
        i = j + 1
    return out


def transcripts(mat: dict) -> dict[str, list[dict]]:
    return {aid: t["words"] for aid, t in mat["transcript"].items()}


def split_lines(words: list[dict]) -> list[tuple[int, int]]:
    """Word index spans (start, end exclusive), cut at pauses, sentence ends and a length limit."""
    spans, s = [], 0
    gap_after = [(float(words[i + 1]["start"]) - float(w["end"])) if i < len(words) - 1 else 9.0 for i, w in enumerate(words)]
    for i, w in enumerate(words):
        last = i == len(words) - 1
        ends = str(w["word"]).rstrip().endswith((".", "!", "?"))
        long = float(w["end"]) - float(words[s]["start"]) >= MAX_LINE_S or i - s + 1 >= MAX_LINE_WORDS
        if last or gap_after[i] >= PAUSE_S or (ends and gap_after[i] >= 0.12):
            spans.append((s, i + 1))
            s = i + 1
        elif long:                                     # speech with no pause or full stop: cut at the longest breath in the last few words
            back = range(max(s + 4, i - 9), i + 1)
            k = max(back, key=lambda n: gap_after[n]) if len(back) else i
            k = k if gap_after[k] >= 0.15 else i
            spans.append((s, k + 1))
            s = k + 1
    return spans


def _hits(text: str, words: tuple[str, ...]) -> int:
    return sum(1 for w in words if re.search(rf"(?<![\w']){re.escape(w)}(?![\w'])", text))


def role_scores(text: str, dur: float, pos: float, products: list[str], lead: str | None, code: str | None = "en") -> dict:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    n = max(1, len(low.split()))
    s = {r: min(1.0, _hits(low, lex(code, r)) / 3.0) for r in ("problem", "proof", "product", "cta", "step")}
    opener = any(low.strip().startswith(o) for o in lex(code, "hook_open"))
    s["hook"] = min(1.0, 0.3 * opener + 0.2 * ("?" in text) + 0.25 * min(2, _hits(low, lex(code, "hook"))) + 0.15 * (2.0 <= dur <= 7.0) + 0.15 * (pos < 0.2))
    named = [p for p in products if p and any(norm(t) in low.split() for t in re.findall(r"[A-Za-z]{4,}", p))]
    if named:
        s["product"] = min(1.0, s["product"] + 0.5)
        if lead and lead not in named:
            s["product"] *= 0.5                       # it talks about the other product
    if n < 3:
        s = {k: v * 0.4 for k, v in s.items()}
    return {k: round(v, 3) for k, v in s.items()}


def candidates(store, pid: str, doc: dict, brief: dict | None = None, mat: dict | None = None) -> dict:
    """{lines, shots, assets}: every candidate with its range in the asset's own frames (and seconds)."""
    mat = mat or load(store, pid, doc)
    brief = brief or {}
    products, lead = brief.get("products") or [], brief.get("lead_product")
    code = lang.code_of(brief, doc)
    lines, shots = [], []
    for aid, t in mat["transcript"].items():
        a = doc["assets"][aid]
        ar = Rate.parse(a.get("rate") or doc["sequence"]["rate"])
        words = t["words"]
        if not words:
            continue
        end_all = float(words[-1]["end"])
        obs = (mat["observe"].get(aid) or {}).get("obs")
        ev = [t["evidence"]] + ([mat["observe"][aid]["evidence"]] if aid in mat["observe"] else [])
        spans = split_lines(words)
        for n, (i, j) in enumerate(spans):
            w0, w1 = float(words[i]["start"]), float(words[j - 1]["end"])
            lo = float(words[i - 1]["end"]) if i else 0.0
            hi = float(words[j]["start"]) if j < len(words) else w1 + TAIL_PAD_S
            t0, t1 = max(lo, w0 - HEAD_PAD_S), min(hi, w1 + TAIL_PAD_S)
            f0, f1 = ar.frames(t0), max(ar.frames(t1), ar.frames(t0) + 1)
            if a.get("frames"):
                f1 = min(f1, int(a["frames"]) - 1)     # one frame of margin: the package conform rejects the asset's last frame
            if f1 <= f0:
                continue
            text = " ".join(str(w["word"]).strip() for w in words[i:j])
            win = observe.window(obs, t0, t1)
            probs = [float(w.get("probability", w.get("score"))) for w in words[i:j] if isinstance(w.get("probability", w.get("score")), int | float)]
            conf = 0.55 + 0.25 * (sum(probs) / len(probs) - 0.5) * 2 if probs else 0.6
            conf += 0.15 * (win.get("sound_share", 0.8) > 0.6) + 0.1 * (j - i >= 4) - 0.25 * (win.get("level_db", -20) < -42) - 0.2 * ((win.get("peak_db") or -3) > -0.3)
            flags = [f for f, on in (("unheard", win.get("level_db", -20) < -42), ("clipping", (win.get("peak_db") or -3) > -0.3),
                                     ("dark", win.get("brightness", 0.5) < 0.08), ("fragment", j - i < 3),
                                     ("burned text", win.get("burned_text_share", 0) >= 0.34),     # the creator's own captions are on it
                                     ("blank band", win.get("blank_band_share", 0) >= 0.2)) if on]  # part of the picture is a flat strip
            lines.append({"id": f"ln_{aid[-6:]}_{n:03d}", "kind": "line", "asset": aid, "asset_name": a.get("name"), "evidence": ev,
                          "src": {"in": f0, "out": f1, "in_s": round(t0, 3), "out_s": round(t1, 3)}, "seconds": round(t1 - t0, 3),
                          "text": text, "words": j - i, "roles": role_scores(text, t1 - t0, w0 / max(end_all, 1e-6), products, lead, code),
                          "confidence": round(max(0.05, min(0.98, conf)), 2), "flags": flags, "measured": win,
                          "starts_sentence": i == 0 or bool(lang.sentence_end(code).search(str(words[i - 1]["word"]).strip())) or w0 - lo >= SENTENCE_GAP_S
                          or line_kind(text, code) == "intro",            # "so today I'm sharing" opens, whatever the transcript put before it
                          "ends_sentence": j == len(words) or bool(lang.sentence_end(code).search(str(words[j - 1]["word"]).strip())) or hi - w1 >= SENTENCE_GAP_S,
                          "opens_or_closes": line_kind(text, code)})
    # a line said again later is a retake: the later take is kept as the candidate, the earlier one points at it
    toks = [set(norm(w) for w in ln["text"].split()) - {""} for ln in lines]
    for i, ln in enumerate(lines):
        for k in range(i + 1, len(lines)):
            if len(toks[i]) >= 4 and len(toks[i] & toks[k]) / max(1, len(toks[i] | toks[k])) >= 0.75:
                ln["retake_of"] = lines[k]["id"]
                ln["flags"].append("earlier take")
                break
    prod_assets = set((brief.get("required") or {}).get("assets") or [])
    for aid, sh in mat["shots"].items():
        a = doc["assets"][aid]
        ar = Rate.parse(a.get("rate") or doc["sequence"]["rate"])
        obs = (mat["observe"].get(aid) or {}).get("obs")
        words = (mat["transcript"].get(aid) or {}).get("words", [])
        ev = [sh["evidence"]] + ([mat["observe"][aid]["evidence"]] if aid in mat["observe"] else [])
        for n, s in enumerate(sh["shots"], 1):
            t0, t1 = float(s["start_s"]), float(s["end_s"])
            f0, f1 = ar.frames(t0), ar.frames(t1)
            if a.get("frames"):
                f1 = min(f1, int(a["frames"]) - 1)
            if f1 - f0 < 2:
                continue
            win = observe.window(obs, t0, t1)
            # a word counts as spoken only where sound was measured: speech models write words over silent b-roll
            spoken = sum(1 for w in words if t0 <= float(w["start"]) < t1 and
                         observe.window(obs, max(0.0, float(w["start"]) - 0.5), float(w["end"]) + 0.5).get("level_db", -20) >= -42)
            mv = win.get("motion", 0.01)
            ok_move = 1.0 if 0.003 <= mv <= 0.08 else 0.4
            broll = 0.0 if win.get("black_share", 0) > 0.5 else round(min(1.0, 0.45 * ok_move + 0.35 * min(1.0, win.get("sharpness", 0.05) / 0.06) + 0.2 * (spoken == 0)), 3)
            conf = 0.75 if win.get("measured") else 0.45
            shots.append({"id": f"sh_{aid[-6:]}_{n:03d}", "kind": "shot", "asset": aid, "asset_name": a.get("name"), "evidence": ev,
                          "src": {"in": f0, "out": f1, "in_s": round(t0, 3), "out_s": round(t1, 3)}, "seconds": round(t1 - t0, 3),
                          "spoken_words": spoken, "product": aid in prod_assets, "broll": broll, "confidence": conf,
                          "flags": [f for f, on in (("dark", win.get("brightness", 0.5) < 0.08), ("still", win.get("still_share", 0) > 0.9),
                                                    ("shaky or fast", mv > 0.08), ("burned text", win.get("burned_text_share", 0) >= 0.34),
                                                    ("blank band", win.get("blank_band_share", 0) >= 0.2)) if on],
                          "measured": win})
    assets = {aid: {"name": a.get("name"), "kind": a["kind"], "seconds": round(float(Rate.parse(a["rate"]).seconds(a["frames"])), 2) if a.get("frames") and a.get("rate") else None,
                    "transcript": aid in mat["transcript"], "shots": aid in mat["shots"], "observed": aid in mat["observe"],
                    "spoken_words": len((mat["transcript"].get(aid) or {}).get("words", []))} for aid, a in doc["assets"].items()}
    return {"lines": lines, "shots": shots, "assets": assets}


def spoken_text(mat: dict, aid: str, t0: float, t1: float) -> str:
    """The words said in a source range, by the same rule the render uses to caption a shot."""
    from ..edit.caps.deliver import shot_words

    return " ".join(str(w["word"]).strip() for w in shot_words((mat["transcript"].get(aid) or {}).get("words", []), t0, t1, 0.0))


# ---------------------------------------------------------------- the shape of a cut (B6 pilot review, 7 Dec 2026)
SENTENCE_GAP_S = 0.7          # a pause this long ends a sentence in a transcript with no punctuation


def boundary(words: list[dict], t0: float, t1: float, code: str | None = "en") -> tuple[bool, bool]:
    """Whether a source range starts at the start of a sentence and ends at its end: the word before it ends a
    sentence (or there is none, or a long pause), and its own last word ends one (or a long pause follows, or the take
    ends). A transcript with no punctuation is read by its pauses."""
    from ..edit.caps.deliver import shot_words

    inside = shot_words(words, t0, t1, 0.0)
    if not inside:
        return True, True
    i = next((k for k, w in enumerate(words) if str(w["word"]) == str(inside[0]["word"]) and abs(float(w["start"]) - max(t0, float(w["start"]))) < 1e-6
              and float(w["end"]) > t0), None)
    first = next((k for k, w in enumerate(words) if float(w["end"]) > t0 and min(float(w["end"]), t1) - max(float(w["start"]), t0) >= 0.5 * (float(w["end"]) - float(w["start"]))), i)
    last = max(k for k, w in enumerate(words) if float(w["start"]) < t1 and min(float(w["end"]), t1) - max(float(w["start"]), t0) >= 0.5 * (float(w["end"]) - float(w["start"])))
    end = lang.sentence_end(code)
    starts = first == 0 or bool(end.search(str(words[first - 1]["word"]).strip())) or float(words[first]["start"]) - float(words[first - 1]["end"]) >= SENTENCE_GAP_S
    ends = last == len(words) - 1 or bool(end.search(str(words[last]["word"]).strip())) or float(words[last + 1]["start"]) - float(words[last]["end"]) >= SENTENCE_GAP_S
    return starts, ends


def line_kind(text: str, code: str | None = "en") -> str | None:
    """intro (a line that opens a video: "so today I'm sharing", "hi everyone"), closing (a line that ends one: "before
    it sells out", "link below", "thank you") or None."""
    if lang.pattern(code, "closing").search(text or ""):
        return "closing"
    if lang.pattern(code, "intro").search(text or ""):
        return "intro"
    return None


# Detection, not a decision: how alike two lines must be to count as the same line said twice. What to do about a
# repeat is the editor's call (the draft's default keeps the later one; the check only advises).
REPEAT_MIN_WORDS, REPEAT_RATIO, REPEAT_RUN, REPEAT_RUN_SHARE = 3, 0.75, 6, 0.8


def near_repeat(a: str, b: str) -> bool:
    """Two lines that say the same thing in nearly the same words (a retake, or a sentence said twice)."""
    import difflib

    x, y = [norm(w) for w in str(a).split() if norm(w)], [norm(w) for w in str(b).split() if norm(w)]
    if min(len(x), len(y)) < REPEAT_MIN_WORDS:
        return False
    m = difflib.SequenceMatcher(None, x, y)
    longest = max((blk.size for blk in m.get_matching_blocks()), default=0)
    return m.ratio() >= REPEAT_RATIO or (longest >= REPEAT_RUN and longest >= REPEAT_RUN_SHARE * min(len(x), len(y)))


def product_names(brief: dict | None) -> list[str]:
    """The product names a cut should say or show: the lead product's (or every product's) distinctive name."""
    b = brief or {}
    lead = b.get("lead_product")
    return list(dict.fromkeys(lexicon.names_from_brief({"offer": lead} if lead else {"offer": b.get("offer") or "", "products": b.get("products") or []})))


def names_product(text: str, brief: dict | None) -> bool:
    low = " " + " ".join(norm(w) for w in str(text).split()) + " "
    return any(" " + " ".join(norm(w) for w in n.split()) + " " in low for n in product_names(brief)) or any(
        " " + norm(w) + " " in low for n in product_names(brief) for w in n.split() if len(w) >= 5)
