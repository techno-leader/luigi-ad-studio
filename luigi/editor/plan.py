"""B6.5 The plan: what the cut will be, shown before it is built when that matters.

Earlier Luigi stopped four times before anyone saw a cut (brief, story, look, final). B6 never stopped and never
showed its reasons. The plan is the middle: the agent always writes one (beats with their frames and lines, whose
words each line is, b-roll, titles, the sound plan, the claims table, anything it proposes to generate with its cost),
a simple job goes straight to a cut with the plan beside it, and the plan is put to the person first only when a
trigger fires. TRIGGERS is the whole list, so the line can be moved.

A plan is a proposal: stored against the run and the revision it was made for, approved only by a person, and built
through `propose_change` like every other draft. What the person changed on it is kept with it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time

from ..project.ids import new_id
from ..project.timebase import Rate
from . import guide as guide_rules
from . import loop, rules, sound

MODES = ("auto", "always", "never")
# id, what it means to a person, whether a person may switch it off
TRIGGERS = (
    ("asked", "you asked to see the plan first", True),
    ("ambiguous", "the cut rests on a reading of the brief you have not given yourself", True),
    ("written_copy", "the agent wrote words that will be on screen", True),
    ("claims", "a line makes a claim that needs your eye", True),
    ("generates", "something would be generated", False),
    ("costs", "something would cost money", False),
    ("changed", "the agent changed a plan you had in front of you", False),
    ("low_confidence", "the agent is not sure of its choices", True),
)
TRIGGER_IDS = tuple(t[0] for t in TRIGGERS)
LOCKED = tuple(t[0] for t in TRIGGERS if not t[2])
ASK_RE = re.compile(r"\b(plan first|show (?:me )?(?:the |a )?plan|see (?:the |a )?plan|storyboard first|show (?:me )?(?:the |a )?storyboard|before you (?:cut|edit|build)|"
                    r"sign[- ]?off (?:first|before)|approve (?:the plan|before))\b", re.I)
# marks that make a claim without a word: rating stars, award marks, verification ticks, registered and trade marks
SYMBOL_CLAIMS = "[\u2605\u2606\u2729-\u272f\u2b50\U0001f31f]+|[\U0001f3c6\U0001f947-\U0001f949\U0001f3c5\U0001f396]|[\u2705\u2714\u2713\u2611\U0001f5f8]|[\u00ae\u2122]"
# ratings and social proof in words and numbers: "5/5", "4.8 stars", "12,400 reviews", "Verified Buyer", the hundred mark
RATING_CLAIMS = (r"\b[0-5](?:[.,]\d)?\s?/\s?(?:5|10)\b|\b[0-5][.,]\d\s?(?:[\u2605\u2b50]|stars?\b|out of (?:5|five)\b)|[\u2605\u2b50]\s?[0-5][.,]\d\b|"
                 r"\b\d[\d,.]*\s?[km]?\+?\s?(?:reviews?|ratings?|(?:happy |satisfied )?customers|users|buyers|sold)\b|\bverified\b|\U0001f4af")
# a phone screen's fields that are a claim whatever they say: the review screen's rating and count, a review's verified badge
CLAIM_KEYS = ((re.compile(r"\.data\.rating$"), "a rating"), (re.compile(r"\.data\.count(?:_label)?$"), "a review count"), (re.compile(r"\.verified_label$"), "a verified badge"))
CLAIM_RE = re.compile(r"(\d+\s?%|\b\d+\s?(?:x|times)\b|\bin \d+ (?:day|days|week|weeks|night|nights|minute|minutes)\b|\bclinical(?:ly)?\b|\bproven\b|\bdermatologist\b|"
                      r"\bdoctor\b|\bguarantee[ds]?\b|\bcures?\b|\bheals?\b|\bmiracle\b|\banti[- ]?ag(?:e|ing)\b|\breverses?\b|\bpermanent(?:ly)?\b|\binstant(?:ly)?\b|\b#1\b|\bbest\b|"
                      + SYMBOL_CLAIMS + "|" + RATING_CLAIMS + ")", re.I)
MIN_BEAT_CONF, MIN_MEAN_CONF = 0.5, 0.6
GAP_FIELDS = ("audience", "recipe", "duration_s")     # what an agent's own reading may fill in that decides something about the cut
WRITTEN = ("generated",)                               # the origins that count as "the agent wrote it"; brief, policy and preference words are the person's or the brand's
STATES = ("beside", "waiting", "approved", "rejected", "superseded")


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


KEY_SKIP = ("seconds", "alternatives")                 # recomputed or advisory: they change nothing that is seen, heard or protected


def blueprint_key(bp: dict) -> str:
    """What a person signs off: the whole blueprint (beats with their ranges, b-roll and offsets, titles, captions,
    sound with its music level, effects and accents, motion, protections, reasons), except the length the check
    recomputes and the alternatives shown beside it. Anything else that differs is a different cut."""
    return sha({k: v for k, v in (bp or {}).items() if k not in KEY_SKIP})


# ---------------------------------------------------------------- the setting
def settings(store, pid: str) -> dict:
    r = store.q1("SELECT mode, off, set_by, t FROM editor_plan_settings WHERE project=?", (pid,))
    off = [x for x in json.loads(r["off"]) if x in TRIGGER_IDS and x not in LOCKED] if r else []
    return {"mode": r["mode"] if r else "auto", "off": off, "set_by": r["set_by"] if r else None,
            "triggers": [{"id": t, "words": w, "can_switch_off": can, "on": t not in off} for t, w, can in TRIGGERS]}


def set_settings(store, pid: str, mode: str | None, off: list[str] | None, by: str) -> dict:
    cur = settings(store, pid)
    mode = cur["mode"] if mode is None else mode
    if mode not in MODES:
        raise ValueError(f"plan mode is one of {', '.join(MODES)}")
    off = cur["off"] if off is None else sorted({x for x in off if x in TRIGGER_IDS})
    locked = [x for x in off if x in LOCKED]
    if locked:
        raise ValueError(f"{', '.join(locked)} cannot be switched off: generated media and money always wait for a person")
    with store.tx() as db:
        db.execute("INSERT INTO editor_plan_settings (project, mode, off, set_by, t) VALUES (?,?,?,?,?) "
                   "ON CONFLICT(project) DO UPDATE SET mode=excluded.mode, off=excluded.off, set_by=excluded.set_by, t=excluded.t", (pid, mode, json.dumps(off), by, time.time()))
    return settings(store, pid)


# ---------------------------------------------------------------- composing the plan
def _frames(a: dict, src: dict, doc: dict) -> list[int]:
    n = max(1, int(src["out"]) - int(src["in"]))
    return [int(src["in"]) + 1, int(src["in"]) + n // 2, max(int(src["in"]) + 1, int(src["out"]) - 2)]


def claims_table(bp: dict, brief: dict, policy: dict, ai: bool = False) -> list[dict]:
    """Every line the ad says or shows, whose words they are, and whether a claim in it needs a person's eye. A written
    line that matches the brand's approved claims is OK; with no approved list on file, every written claim is WATCH.
    A creator's own line is NOTE when it sounds like a claim and WATCH only when it uses a word the policy forbids."""
    forbidden = [str(w).lower() for w in (policy.get("forbidden_claims") or []) + (brief.get("forbidden_words") or [])]
    approved = [str(c).lower() for c in policy.get("approved_claims") or []]
    rows = []

    def row(where, text, origin, beat, key=None):
        low = str(text).lower()
        hits = sorted({m.group(0).lower() for m in CLAIM_RE.finditer(str(text))} | {w for w in forbidden if w and re.search(rf"(?<![\w']){re.escape(w)}(?![\w'])", low)}
                      | {what for rx, what in CLAIM_KEYS if key and rx.search(str(key)) and str(text).strip()})
        banned = [h for h in hits if h in forbidden]
        if origin == "source":                         # what a creator says in their own words is a testimonial, not the brand's claim:
            status = "WATCH" if banned else "NOTE" if hits else "OK"   # it waits for a person only when it uses a word the policy forbids
            why = ("the creator's own words; they use " + ", ".join(f'"{h}"' for h in banned) + ", which the brand policy forbids as a claim") if banned else \
                ("the creator's own words; they contain " + ", ".join(f'"{h}"' for h in hits) + " (a testimonial, shown here so you can see it)") if hits else "the creator's own words"
        else:
            ok_by = next((c for c in approved if c and c in low), None)
            status = "STOP" if banned else "OK" if (not hits or ok_by) else "WATCH"
            why = (f"written ({origin}); uses a word the policy forbids: " + ", ".join(banned)) if banned else \
                (f"written ({origin}); matches the approved claim \"{ok_by}\"" if ok_by and hits else
                 f"written ({origin}); makes a claim (" + ", ".join(f'"{h}"' for h in hits) + ") with no approved claim on file to match" if hits else f"written ({origin}); no claim in it")
        broke = rules.copy_problems(str(text), origin == "generated", ai, policy)     # the standing rules that apply to a line of copy
        for f in guide_rules.findings(str(text), policy, brief):   # the brand guide: whoever's words they are, the person decides
            status = "STOP" if f["severity"] == "stop" else ("WATCH" if status in ("OK", "NOTE") else status)
            why = f"{why}; brand guide: {f['why']}"
            hits = sorted(set(hits) | {f["rule"]})
        if broke:
            status = "STOP"
            why = (why if hits else f"{'the creator' if origin == 'source' else 'written (' + origin + ')'}") + "; " + "; ".join(b["why"] for b in broke)
        short = (broke[0]["why"] if broke else "uses " + ", ".join(f'"{h}"' for h in banned) + ", which the brand forbids" if banned
                 else "no approved claim matches " + ", ".join(f'"{h}"' for h in hits[:2]) if hits and status == "WATCH" else "")
        rows.append({"where": where, "beat": beat, "text": str(text), "origin": origin, "status": status, "why": why, "claims": hits, "rules": [b["rule"] for b in broke],
                     "short": short[:1].upper() + short[1:]})
    for b in bp.get("beats") or []:
        if b.get("text"):
            row(f"spoken, {b.get('role')}", b["text"], b.get("text_origin", "source"), b["id"])
    for t in bp.get("titles") or []:
        row(f"on screen, {t.get('role', 'title')}", t.get("text", ""), t.get("origin", "generated"), t.get("beat"))
    for t in bp.get("screen_text") or []:
        row(f"on screen, {t['where']}", t["text"], t["origin"], t.get("beat"), t.get("key"))
    for f in (brief.get("required") or {}).get("facts") or []:
        row("required by the brief", f, "brief", None)
    return rows


def claim_mark(texts: list[str], doc: dict, root=None) -> str:
    """The claim check of a written line, as a marker for a change's diff: " [STOP: ...]", " [WATCH: ...]" or "" (the
    project's policy and brief; with no approved claims on file every claim is WATCH)."""
    from .policy import for_project

    try:
        pol = for_project(doc, root)                  # root: the workspace, so a workspace that said no reads no shipped pack
    except Exception:          # noqa: BLE001 - a diff never fails a change
        pol = {}
    rows = claims_table({"screen_text": [{"where": "", "beat": None, "text": t, "origin": "generated"} for t in texts if str(t).strip()]}, doc.get("brief") or {}, pol)
    worst = next((r for st in ("STOP", "WATCH") for r in rows if r["status"] == st), None)
    return f" [{worst['status']}: {worst['why']}]" if worst else ""


def compose(bp: dict, doc: dict, mat: dict, brief: dict, policy: dict, generate: list[dict] | None = None, alternatives: dict | None = None) -> dict:
    """The plan a person reads, from a checked blueprint. Nothing is written and nothing is rendered: frames are named by
    asset and frame number, and the review app draws them from the footage."""
    snd = sound.plan(bp, doc, mat)
    rows_by = {r["beat"]: r for r in snd["rows"]}
    titles_by: dict = {}
    for n, t in enumerate(bp.get("titles") or []):
        titles_by.setdefault(t.get("beat"), []).append({"key": f"title:{n}", "text": t.get("text"), "role": t.get("role", "title"), "origin": t.get("origin", "generated"),
                                                        "written": t.get("origin", "generated") != "source", "seconds": t.get("seconds", 2.5)})
    for t in bp.get("screen_text") or []:            # text an effect or a motion layer draws: shown and judged like a title
        titles_by.setdefault(t.get("beat"), []).append({"key": t.get("key"), "text": t["text"], "role": "effect text", "origin": t["origin"], "written": t["origin"] != "source",
                                                        "where": t["where"], **({"fixed": True} if t.get("fixed") else {}), **({"default": True} if t.get("default") else {})})
    beats, at = [], 0.0
    for b in bp.get("beats") or []:
        a = doc["assets"].get(b.get("asset")) or {}
        ar = Rate.parse(a.get("rate") or doc["sequence"]["rate"])
        n = float(ar.seconds(int(b["src"]["out"]) - int(b["src"]["in"])))
        c = b.get("cutaway")
        cut = None
        if c:
            ca = doc["assets"].get(c["asset"]) or {}
            car = Rate.parse(ca.get("rate") or doc["sequence"]["rate"])
            cut = {"asset": c["asset"], "name": ca.get("name"), "frame": car.frames(float(c["src_in_s"]) + float(c["seconds"]) / 2), "seconds": round(float(c["seconds"]), 2),
                   "product": bool(c.get("product")), "reason": c.get("reason"), "from_s": round(float(c["src_in_s"]), 2)}
        beats.append({"id": b["id"], "role": b.get("role"), "at_s": round(at, 2), "seconds": round(n, 2),
                      "line": {"text": b.get("text") or "", "origin": b.get("text_origin", "source"), "written": b.get("text_origin", "source") != "source",
                               "asset": b.get("asset"), "name": a.get("name"), "from_s": round(float(ar.seconds(int(b["src"]["in"]))), 2),
                               "to_s": round(float(ar.seconds(int(b["src"]["out"]))), 2)},
                      "frames": [{"asset": b.get("asset"), "frame": f} for f in _frames(a, b["src"], doc)],
                      "cutaway": cut, "titles": titles_by.get(b["id"], []), "sound": (rows_by.get(b["id"]) or {}).get("heard", []),
                      "reason": b.get("reason"), "confidence": b.get("confidence"), "evidence": b.get("evidence") or []})
        at += n
    gen = []
    for g in generate or []:
        est = max(0.0, float(g.get("estimate_usd") or 0.0))
        gen.append({"what": str(g.get("what") or "media")[:200], "kind": str(g.get("kind") or "other"), "provider": str(g.get("provider") or ""), "model": str(g.get("model") or ""),
                    "estimate_usd": round(est, 4), "why": str(g.get("why") or "")[:300], "beat": g.get("beat")})
    confs = [float(b["confidence"]) for b in beats if isinstance(b.get("confidence"), int | float)]
    return {"version": 1, "recipe": bp.get("recipe"), "seconds": round(at, 2), "beats": beats, "claims": claims_table(bp, brief, policy, rules.ai_presenter(doc)),
            "rules": [{"id": i, "rule": w, "checked": where, "on": rules.on(policy, i), "fixed": why} for i, w, where, _, why in rules.CARRIED],
            "sound": {"summary": snd["summary"], "notes": snd["notes"], "design": {k: v for k, v in snd["design"].items() if k not in ("beats",)}},
            "generate": gen, "estimate_usd": round(sum(g["estimate_usd"] for g in gen), 4),
            "confidence": {"min": round(min(confs), 2) if confs else None, "mean": round(sum(confs) / len(confs), 2) if confs else None},
            "alternatives": alternatives if alternatives is not None else (bp.get("alternatives") or {}),
            "brief": {"text": (doc.get("brief") or {}).get("text"), "duration_s": brief.get("duration_s"), "cta": brief.get("cta"), "lead_product": brief.get("lead_product")}}


# ---------------------------------------------------------------- whose words a title is
def _norm(t: str) -> str:
    return " ".join(re.sub(r"[^\w%$#']+", " ", str(t).lower()).split())


def person_words(store, pid: str) -> list[str]:
    """Words a person wrote on a plan they approved (a reworded title)."""
    out = []
    for r in store.q("SELECT changes FROM editor_plans WHERE project=? AND state='approved' AND changes IS NOT NULL", (pid,)):
        ch = json.loads(r["changes"] or "{}")
        out += [str(v) for k in ("titles", "texts") for v in (ch.get(k) or {}).values() if v]
    return out


def sources(store, pid: str, doc: dict, policy: dict, extra_person: list[str] | tuple = ()) -> dict:
    """The words each non-agent origin may claim: the brief as the person wrote it and their answers on the page, the
    brand policy's copy, a saved preference, and titles the person reworded on an approved plan."""
    from . import prefs

    b = doc.get("brief") or {}
    brief_txt = [str(v) for k, v in b.items() if isinstance(v, str) and k not in ("policy", "caption_preset", "presenter")]
    brief_txt += [str(v) for v in loop.answers(store, pid).values() if isinstance(v, str)]
    pol_txt = [str((policy.get("cta") or {}).get("text") or "")] + [str(x) for x in policy.get("copy") or []]
    pref = prefs.effective(store, {"id": pid}, doc)
    return {"brief": brief_txt, "policy": pol_txt, "preference": [str(pref.get("cta_text") or "")], "person": person_words(store, pid) + [str(x) for x in extra_person if x]}


def verify_origin(text: str, origin: str, src: dict) -> str:
    """The origin a title really has: the one claimed when its words are in that source, else "generated" (the agent's)."""
    if origin in ("source", "generated"):
        return origin
    n = _norm(text)
    # a whole value of that source (the brief's end line, the policy's), or a span of at least MIN_SPAN_WORDS of it:
    # a fragment such as "Shop" or "ad" proves nothing about who wrote the line
    ok = bool(n) and any(_norm(t) and (n == _norm(t) or (len(n.split()) >= MIN_SPAN_WORDS and f" {n} " in f" {_norm(t)} ")) for t in src.get(origin, []))
    return origin if ok else "generated"


MIN_SPAN_WORDS = 3
# The words an effect or a motion layer puts on screen come first from its capability's own declaration
# (luigi/edit/screentext.py: one function per capability, read from its renderer, returning each string as drawn,
# numbers joined with their words). What a declaration does not cover is still read by the safety net below: every
# other string under the parameters, at any depth and under any key, EXCEPT under the keys that follow, which the
# engine reads as settings and never draws (fonts, colours, modes, eases, placements, models, file and asset
# references), and the capability's own settings (screentext.SETTINGS). A capability that has not declared is read by
# the safety net alone. tests/test_b65_review3.py walks every capability's defaults and fails on a string key that is
# in neither list nor DRAWN_KEYS; tests/test_b65_review4.py fails on a capability that draws text and has not declared.
NOT_DRAWN = frozenset("""
font family sans serif weight size colour color background accent highlight stroke_colour stroke_color box_text field rule pill line_color
mode kind style ease easing in out entrance layout direction swap_dir swap_style stagger register placement preset case punctuation
sentences read_hold face_rule shade page_case keep_clear lint lang language captions aspects role method region lighting split skin_window product_colours
model matting tracker precision presence hair flow engine prompt renderer move planes focus between_moves camera audio follow panes
pixels interp cues parts transform product_follow beats downbeats cuts music_licence licence asset assets src path file
anchor anchors align blend shape curve lut backend id ref unit origin reason cap beat format codec preset_id template_id
""".split())
NOT_DRAWN_SUFFIXES = ("_font", "_color", "_colour", "_role", "_id", "_path", "_file", "_asset", "_ease", "_style", "_mode", "_kind", "_url")
NOT_DRAWN_BY_CAP = {"transition": {"name"},           # a transition's "name" is its shape (InkBleed), not words on screen
                    "compare": {"line"},              # compare's "line" is the divider's colour
                    "deliver": {"name"}}              # deliver's "name" names the files
DRAWN_KEYS = frozenset({"labels"})                       # string defaults that ARE drawn (compare's Before and After); reviewed
VALUE_NOT_TEXT = re.compile(r"^(#[0-9a-fA-F]{3,8}|-?\d+(\.\d+)?(px|s|ms|deg|fr)?|\d+:\d+|rgba?\([^)]*\))$")


def drawn_key(key, cap: str = "") -> bool:
    k = str(key).lower()
    if k in NOT_DRAWN or k in NOT_DRAWN_BY_CAP.get(cap, set()):
        return False
    return not k.endswith(NOT_DRAWN_SUFFIXES)


def _walk_text(node, key=None, path: tuple = (), cap: str = "", settings: frozenset | set = frozenset()):
    """The safety net: every string an effect's or a motion layer's parameters could draw, as (container, key or index,
    path). A string counts unless the key it sits under (for a list, the list's key) is a setting, or its value is
    plainly a colour, a number with a unit or an aspect ratio. Blank strings draw nothing."""
    if isinstance(node, dict):
        for k, v in node.items():
            sub = path + (k,)
            ok = drawn_key(k, cap) and str(k).lower() not in settings
            if isinstance(v, str):
                if ok and v.strip() and not VALUE_NOT_TEXT.match(v.strip()):
                    yield node, k, sub
            elif isinstance(v, (dict, list)) and ok:
                yield from _walk_text(v, k, sub, cap, settings)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            sub = path + (i,)
            if isinstance(v, str):
                if v.strip() and not VALUE_NOT_TEXT.match(v.strip()):
                    yield node, i, sub
            elif isinstance(v, (dict, list)):
                yield from _walk_text(v, key, sub, cap, settings)


def path_text(path: tuple) -> str:
    return "params" + "".join(f"[{t}]" if isinstance(t, int) else f".{t}" for t in path)


def _at(root, path: tuple):
    for t in path:
        root = root[t]
    return root


def _holder(params: dict, path: tuple) -> dict:
    """The nearest dict at or above path (where an `origin` beside the text would sit); a default's key is absent."""
    node, best = params, params
    for t in path:
        try:
            node = node[t]
        except (KeyError, IndexError, TypeError):
            break
        if isinstance(node, dict):
            best = node
    return best


def _declared(cap: str, params) -> list | None:
    from ..edit import screentext

    try:
        return screentext.screen_text(cap, params)
    except Exception:          # a malformed parameter: the safety net reads it as plain strings
        return None


def _loose(params, kind: str, n: int, e: dict, first, cap: str) -> list[dict]:
    """Parameters that are not a dict (a JSON string, a list): every string in them, judged; they cannot be edited here."""
    try:
        params = json.loads(params) if isinstance(params, str) else params
    except ValueError:
        params = [params]
    rows = []
    for node, k, path in _walk_text(params if isinstance(params, (dict, list)) else [str(params)], None, (), cap):
        rows.append({"key": f"{kind}[{n}]:{path_text(path)}", "where": f"{kind}[{n}] {cap or '?'} {path_text(path)}", "beat": e.get("beat") or first,
                     "text": str(node[k]), "claimed": str(e.get("origin") or "generated"), "fixed": True, "_root": {}, "_leaf": None,
                     "_strike": ("blank", ("_",)), "_covers": (), "_fill": ()})
    return rows


def screen_texts(bp: dict) -> list[dict]:
    """Text that reaches the screen other than titles and captions: every string an effect or a motion layer draws
    (type motion, composites, stings, end cards, phone screens, templates). Each is {key, where, beat, text, claimed}.
    Its claimed origin is what the effect claims (`origin` beside the text, else on the effect), else the agent's.
    A string joined from a number and words is one row, as drawn ("98% of users saw results"); it can be struck,
    not retyped (`fixed`)."""
    from ..edit import screentext

    out = []
    first = ((bp.get("beats") or [{}])[0]).get("id")
    for kind in ("effects", "motion"):
        for n, e in enumerate(bp.get(kind) or []):
            if not isinstance(e, dict):
                continue
            cap, params = str(e.get("cap") or ""), e.get("params")
            if not isinstance(params, dict):
                if params is not None:             # a list or a string of parameters: read by the safety net as it is
                    out.extend(_loose(params, kind, n, e, first, cap))
                continue

            def add(text, path, node, leaf, strike, default=False, covers=(), fill=()):
                claimed = (node.get("origin") if isinstance(node, dict) else None) or e.get("origin") or "generated"
                out.append({"key": f"{kind}[{n}]:{path_text(path)}", "where": f"{kind}[{n}] {cap or '?'} {path_text(path)}", "beat": e.get("beat") or first,
                            "text": str(text), "claimed": str(claimed), **({"fixed": True} if leaf is None else {}), **({"default": True} if default else {}),
                            "_root": params, "_leaf": leaf, "_strike": strike, "_covers": tuple(covers) or (path,), "_fill": fill})

            decl = _declared(cap, params)
            drawn = captured(cap, params)      # what the engine itself lays out, when it can be run with no pixels
            covered = set()
            if drawn is not None:
                # the screen text IS the capture; a declaration only names where a captured string lives (its key, how
                # to strike or retype it). A captured string no declaration names is judged as drawn and struck with its
                # element; a declared string the engine does not draw is not shown.
                by_el: dict = {}
                for d in decl or []:
                    if len(d.path) >= 2 and d.path[0] == "elements" and isinstance(d.path[1], int):
                        by_el.setdefault(d.path[1], []).append(d)
                for i, said in drawn.items():
                    left = list(by_el.get(i, []))
                    for j, text in enumerate(said):
                        d = next((x for x in left if _norm_drawn(x.text) == _norm_drawn(text)), None)
                        if d is not None:
                            left.remove(d)
                            add(text, d.path, _holder(params, d.leaf[:-1] if d.leaf else d.path), d.leaf, d.strike, d.default, d.covers, d.fill)
                        else:
                            el = ("elements", i)
                            add(text, el + (f"#{j}",), _holder(params, el), None, ("drop", el), False, (el,))
                covered = {("elements",)}
            else:
                for d in decl or []:
                    covered |= set(d.covers)
                    add(d.text, d.path, _holder(params, d.leaf[:-1] if d.leaf else d.path), d.leaf, d.strike, d.default, d.covers, d.fill)
            for node, k, path in _walk_text(params, None, (), cap, screentext.settings_of(cap)):
                if path in covered or (("elements",) in covered and path[:1] == ("elements",)):
                    continue
                add(node[k], path, node, path, ("blank", path))
    return out


def agent_effect_problems(bp: dict) -> list[str]:
    """The effects in an agent's blueprint that Luigi cannot read the words of before the cut (screentext.AGENT_*): a
    capability outside the allow list, a type motion element kind outside it, or a type motion effect that would not
    lay out, or that draws a word its capture did not report."""
    out = []
    for kind in ("effects", "motion"):
        for n, e in enumerate(bp.get(kind) or []):
            if isinstance(e, dict):
                out += effect_problems(f"{kind[:-1] if kind == 'effects' else kind} {n + 1} ({e.get('cap')!r})", e.get("cap"), e.get("params"))
    return out


def effect_problems(where: str, cap, params) -> list[str]:
    """Why an agent may not put this one effect on screen (empty when it may): see agent_effect_problems."""
    from ..edit import screentext as ST

    cap = cap if isinstance(cap, str) else ""
    if not ST.agent_allowed(cap):
        return [f"{where}: an agent's draft may not use this capability, {ST.AGENT_REFUSED_WHY}; a person can add it in the editor"]
    if cap not in ST.AGENT_CAPTURED:
        return []
    if not isinstance(params, dict):
        return [f"{where}: params is an object"]
    bad = sorted({str(x.get("kind")) for x in params.get("elements") or [] if isinstance(x, dict) and not (isinstance(x.get("kind"), str) and x["kind"] in ST.AGENT_KINDS)})
    if bad:
        return [f"{where}: an agent's draft may not use element kind {', '.join(bad)}, {ST.AGENT_REFUSED_WHY}"]
    try:
        run = capture_run(cap, params)
    except ValueError as x:
        return [f"{where}: would not render, so its words cannot be read: {x}"]
    out = []
    if run["errors"]:
        i, why = run["errors"][0]
        out.append(f"{where}: element {i} would not draw ({why}), so its words cannot be read")
    if run["uncaptured"]:
        out.append(f"{where}: draws words its capture did not report: {[t for _, t in run['uncaptured']][:3]}")
    return out


def effect_changes(before: dict, after: dict) -> list[dict]:
    """Every effect an edit adds, changes or switches on, on a shot (`effect.add`, `effect.set`, a shot inserted or
    restored with effects) or as a motion object: {where, item, id, cap, was (the effect before, or None), now}. An
    effect left switched off draws nothing and is not listed; switching one on is."""
    out = []

    def on(e):
        return bool(e.get("on", True))

    def moved(o, e):
        return o is None or o.get("cap") != e.get("cap") or o.get("params") != e.get("params") or on(o) != on(e)

    for iid, it in sorted((after.get("items") or {}).items()):
        olds = {e.get("id"): e for e in ((before.get("items") or {}).get(iid) or {}).get("effects") or [] if isinstance(e, dict)}
        for e in it.get("effects") or []:
            if isinstance(e, dict) and on(e) and moved(olds.get(e.get("id")), e):
                out.append({"where": f"effect {e.get('id')} ({e.get('cap')!r}) on {iid}", "item": iid, "id": e.get("id"), "cap": e.get("cap"), "was": olds.get(e.get("id")), "now": e})
    for mid, m in sorted((after.get("motion") or {}).items()):
        o = (before.get("motion") or {}).get(mid)
        if isinstance(m, dict) and on(m) and moved(o, m):
            out.append({"where": f"motion {mid} ({m.get('cap')!r})", "item": None, "id": mid, "cap": m.get("cap"), "was": o, "now": m})
    return out


def ops_effect_problems(before: dict, after: dict) -> list[str]:
    """The same allow list and capture as an agent's blueprint, for the effects its ops add, change or switch on (propose_change)."""
    return [p for c in effect_changes(before, after) for p in effect_problems(c["where"], c["cap"], c["now"].get("params"))]


def drawn_words(cap, params) -> list[str]:
    """The words an effect puts on screen, as the plan reads them (captured for type motion, declared otherwise)."""
    try:
        return [r["text"] for r in screen_texts({"beats": [{"id": "b"}], "effects": [{"beat": "b", "cap": cap, "params": params if isinstance(params, dict) else {}}]})]
    except Exception:          # noqa: BLE001 - a diff line never fails a change; the check above refuses what cannot be read
        return []


def _norm_drawn(s: str) -> str:
    return " ".join(str(s).split()).casefold()


_CAPTURED: dict = {}
CAPTURED_CAPS = ("typemotion",)        # capabilities whose words are captured by running their layout with no pixels


def capture_run(cap: str, params: dict) -> dict:
    """The dry run of an effect (luigi/edit/typemotion/dryrun.py), cached by its parameters. Raises CapabilityError when
    the effect would not render."""
    from ..edit.typemotion import dryrun

    k = (cap, json.dumps(params, sort_keys=True, default=str))
    if k not in _CAPTURED:
        if len(_CAPTURED) > 256:
            _CAPTURED.clear()
        try:
            _CAPTURED[k] = {"ok": dryrun.run(params)}
        except Exception as x:          # noqa: BLE001 - kept, so the check can say why it would not render
            _CAPTURED[k] = {"error": f"{type(x).__name__}: {x}"[:300]}
    if "error" in _CAPTURED[k]:
        raise ValueError(_CAPTURED[k]["error"])
    return _CAPTURED[k]["ok"]


def captured(cap: str, params: dict) -> dict | None:
    """Per element index, the distinct strings the engine draws (every one with something visible: a row of stars, an
    award mark or a tick is screen text too), or None when this capability is not captured or its dry run fails (the
    declaration is read then)."""
    if cap not in CAPTURED_CAPS:
        return None
    try:
        run = capture_run(cap, params)
    except ValueError:
        return None
    out: dict = {}
    for i, t in run["said"]:
        if i is None or not t.strip():
            continue
        lst = out.setdefault(i, [])
        if all(_norm_drawn(t) != _norm_drawn(x) for x in lst):
            lst.append(t)
    return out


def source_words(bp: dict) -> list[str]:
    """The creator's own words in this cut: the lines its beats say (checked against the transcript by the blueprint check)."""
    return [str(b.get("text") or "") for b in bp.get("beats") or [] if b.get("text_origin", "source") == "source"]


def verify_screen_text(bp: dict, src: dict) -> list[dict]:
    """Check every effect and motion text the same way as a title; record the result on the blueprint
    (`screen_text`: where, beat, text, origin) for the plan, the claims check and the trigger."""
    src = {**src, "source": source_words(bp)}
    before = {r["text"]: r for r in bp.get("screen_text") or []}   # a second pass over the same blueprint keeps what the first repaired
    rows = []
    for t in screen_texts(bp):
        real = verify_origin(t["text"], t["claimed"], src) if t["claimed"] != "generated" else "generated"
        if t["claimed"] == "source":
            n = _norm(t["text"])
            real = "source" if n and any(n == _norm(x) or (len(n.split()) >= MIN_SPAN_WORDS and f" {n} " in f" {_norm(x)} ") for x in src["source"]) else "generated"
        was = (before.get(t["text"]) or {}).get("dash_repaired_from")
        if t["text"] in src.get("person", []):             # words the person typed for this very string on an approved plan
            real = "person"
        rows.append({"key": t["key"], "where": t["where"], "beat": t["beat"], "text": t["text"], "origin": real, **{k: True for k in ("fixed", "default") if t.get(k)}, **({"claimed_origin": t["claimed"]} if real != t["claimed"] else {}),
                     **({"dash_repaired_from": was} if was else {})})
    bp["screen_text"] = rows
    return [{"text": r["text"], "claimed": r["claimed_origin"]} for r in rows if r.get("claimed_origin")]


def verify_titles(bp: dict, src: dict) -> list[dict]:
    """Set each title's origin to the one its words support. Returns the titles whose claim did not hold."""
    bad = []
    for t in bp.get("titles") or []:
        real = verify_origin(str(t.get("text") or ""), str(t.get("origin") or "generated"), src)
        if real != t.get("origin"):
            t["claimed_origin"], t["origin"] = t.get("origin"), real
        if t.get("claimed_origin"):                    # corrected now, or on an earlier pass over the same blueprint
            bad.append({"text": t.get("text"), "claimed": t["claimed_origin"]})
    return bad


DASH_RE = re.compile(r"\s*[\u2014\u2013]\s*")


def repair_copy(bp: dict, policy: dict) -> list[dict]:
    """Ravindra's no-dash rule, on the agent's own words only: a dash in an agent-written title becomes a comma. A
    person's brief, a brand policy and a saved preference are never touched."""
    from . import rules

    done = []
    if not rules.on(policy, "no_em_dash"):
        return done
    for t in bp.get("titles") or []:
        if t.get("origin") == "generated" and DASH_RE.search(str(t.get("text") or "")):
            new = DASH_RE.sub(", ", str(t["text"])).strip(" ,")
            t["dash_repaired_from"], t["text"] = t["text"], new
        if t.get("dash_repaired_from"):
            done.append({"was": t["dash_repaired_from"], "now": t["text"], **({"dropped": True} if not t["text"] else {})})
    if bp.get("titles"):                               # a title that was only a dash has no words left: it goes, it does not show empty
        bp["titles"] = [t for t in bp["titles"] if not (t.get("dash_repaired_from") and not t.get("text"))]
    by_text = {r["text"]: r for r in bp.get("screen_text") or []}
    gone = []
    for t in screen_texts(bp):
        row = by_text.get(t["text"])
        if row and row["origin"] == "generated" and DASH_RE.search(t["text"]):
            new = DASH_RE.sub(", ", t["text"]).strip(" ,")
            if not new:                                # only a dash: the string goes the way a person's strike takes it
                gone.append(t)
                row["dash_repaired_from"], row["text"], row["dropped"] = t["text"], "", True
                continue
            if t["_leaf"]:
                set_leaf(t, new)
            else:                                      # joined from a number and words: repair the words it is made of
                for c in t["_covers"]:
                    try:
                        v = _at(t["_root"], c)
                    except (KeyError, IndexError, TypeError):
                        continue
                    if isinstance(v, str) and DASH_RE.search(v):
                        _at(t["_root"], c[:-1])[c[-1]] = DASH_RE.sub(", ", v)
            row["dash_repaired_from"], row["text"] = t["text"], new
    if gone:
        strike(bp, gone)
    for row in bp.get("screen_text") or []:
        if row.get("dash_repaired_from"):
            done.append({"was": row["dash_repaired_from"], "now": row["text"], **({"dropped": True} if row.get("dropped") else {})})
    if bp.get("screen_text"):
        bp["screen_text"] = [r for r in bp["screen_text"] if not r.get("dropped")]
    return done


# ---------------------------------------------------------------- the triggers
def fired(pl: dict, doc: dict, brief: dict, store, pid: str, run: dict | None, asked: bool = False, material_question: bool = False,
          agent_read: list[dict] | None = None) -> list[dict]:
    """Which triggers this plan sets off, each with the reason a person reads. Settings are not applied here."""
    out = []
    text = str((doc.get("brief") or {}).get("text") or "")
    if ASK_RE.search(text):
        out.append({"id": "asked", "why": "The brief asks to see the plan before a cut."})
    elif asked:
        out.append({"id": "asked", "why": "You asked the agent to show the plan first."})
    # ambiguous: the cut rests on a reading of the brief the person has not given themselves. A question they answered on
    # the page is settled and does not also stop for the plan. What does: a gap the agent filled that decides something
    # (who it is for, which format, how long), or an answer about the product, the end line, a claim or an offer that an
    # agent passed on and the person has not confirmed. A format answer passed on in chat (length, aspect) does not.
    relayed = [q for q in loop.questions(store, pid, "answered") if loop.relayed(q) and loop.needs_person(q["topic"]) and (run is None or q.get("run") in (None, run["id"]))]
    read = [f for f in (agent_read or []) if f.get("field") in GAP_FIELDS]
    if relayed or read:
        bits = ([f"an answer about {', '.join(sorted({q['topic'] for q in relayed}))} was passed on by the agent and is not confirmed by you"] if relayed else []) + \
               ([f"the agent filled in what the brief does not say ({', '.join(str(f.get('field')) for f in read)})"] if read else [])
        out.append({"id": "ambiguous", "why": "The brief left a choice open: " + "; ".join(bits) + "."})
    written = [t for b in pl["beats"] for t in b["titles"] if t["origin"] in WRITTEN] + [b["line"] for b in pl["beats"] if b["line"]["origin"] in WRITTEN]
    if written:
        out.append({"id": "written_copy", "why": "The agent wrote: " + "; ".join(f"\"{str(w['text'])[:50]}\"" for w in written[:3])})
    watch = [c for c in pl["claims"] if c["status"] in ("WATCH", "STOP")]
    if watch:
        out.append({"id": "claims", "why": f"{len(watch)} line(s) to check, for example \"{watch[0]['text'][:60]}\" ({', '.join(watch[0]['claims'][:3]) or watch[0]['status']})."})
    if pl["generate"]:
        out.append({"id": "generates", "why": f"{len(pl['generate'])} item(s) would be generated: " + "; ".join(g["what"][:50] for g in pl["generate"][:3])})
    if pl["estimate_usd"] > 0:
        out.append({"id": "costs", "why": f"Estimated cost USD {pl['estimate_usd']:.2f}."})
    c = pl["confidence"]
    low = c["min"] is not None and (c["min"] < MIN_BEAT_CONF or c["mean"] < MIN_MEAN_CONF)
    if low or material_question:
        why = (f"The least certain beat scores {c['min']:.2f} (under {MIN_BEAT_CONF})." if c["min"] is not None and c["min"] < MIN_BEAT_CONF else
               f"The beats average {c['mean']:.2f} (under {MIN_MEAN_CONF})." if low else "The footage is short for this format.")
        out.append({"id": "low_confidence", "why": why})
    return out


def signoff(fired_: list[dict], st: dict) -> dict:
    """Whether the plan waits for the person, given the project's setting. Generated media and money always wait."""
    off = set(st.get("off") or [])
    live = [f for f in fired_ if f["id"] not in off or f["id"] in LOCKED]
    locked = [f for f in live if f["id"] in LOCKED]
    mode = st.get("mode", "auto")
    need = bool(locked) or mode == "always" or (mode == "auto" and bool(live))
    return {"required": need, "mode": mode, "because": (live if mode != "never" else locked) or ([{"id": "always", "why": "This project shows every plan first."}] if mode == "always" else []),
            "fired": fired_, "switched_off": [f for f in fired_ if f["id"] in off and f["id"] not in LOCKED]}


# ---------------------------------------------------------------- the person's changes
CHANGE_KEYS = ("drop_beats", "drop_cutaways", "hook", "texts", "titles", "sound", "notes", "note", "caption_preset")
# texts: {key: new words, or None to remove}, one entry per on-screen string: "title:<n>" for the n-th title, or
# "effects[<n>]:<path>" / "motion[<n>]:<path>" for a string an effect or motion layer draws. (titles, keyed by beat, is
# the older form: it reaches the first title of that beat only, never an effect's text.)


MAX_NOTES = 40                                        # notes on beats and b-roll in one decision (two per beat is plenty)


def clean_person_changes(ch: dict | None) -> dict:
    ch = ch or {}
    out: dict = {}
    for k in ("drop_beats", "drop_cutaways"):
        if isinstance(ch.get(k), list):
            out[k] = sorted({str(x) for x in ch[k]})
    if isinstance(ch.get("hook"), str) and ch["hook"]:
        out["hook"] = ch["hook"]
    if isinstance(ch.get("texts"), dict):
        out["texts"] = {str(k)[:200]: (None if v is None else str(v)[:120]) for k, v in ch["texts"].items()}
    if isinstance(ch.get("titles"), dict):
        out["titles"] = {str(k): (None if v is None else str(v)[:120]) for k, v in ch["titles"].items()}
    if isinstance(ch.get("sound"), dict):
        out["sound"] = sound.clean_changes(ch["sound"])
    if isinstance(ch.get("notes"), dict):
        out["notes"] = dict(list({str(k)[:80]: str(v)[:600] for k, v in ch["notes"].items() if str(v).strip()}.items())[:MAX_NOTES])
    if isinstance(ch.get("caption_preset"), str):
        out["caption_preset"] = ch["caption_preset"][:60]
    if isinstance(ch.get("note"), str) and ch["note"].strip():      # one note on the whole plan, sent with "Send back"
        out["note"] = ch["note"].strip()[:600]
    return {k: v for k, v in out.items() if v not in ({}, [], None)}


def apply_changes(bp: dict, ch: dict, lines: dict | None = None) -> dict:
    """The blueprint with the person's plan changes applied. `lines` maps a line id to its candidate (for a hook swap).
    A title the person rewrote is theirs (origin brief); a title set to None is removed."""
    bp = copy.deepcopy(bp)
    drop = set(ch.get("drop_beats") or [])
    texts = dict(ch.get("texts") or {})
    for n, t in enumerate(bp.get("titles") or []):    # the older form: the first title of a beat
        if str(t.get("beat")) in (ch.get("titles") or {}) and f"title:{n}" not in texts and not any(
                str(x.get("beat")) == str(t.get("beat")) for x in (bp.get("titles") or [])[:n]):
            texts[f"title:{n}"] = ch["titles"][str(t.get("beat"))]
    struck = []
    for row in screen_texts(bp):                       # a string an effect or motion layer draws, exactly that one
        if row["key"] not in texts:
            continue
        new = (texts[row["key"]] or "").strip()
        if not new:
            struck.append(row)                         # taken off the screen the way its renderer allows (below)
        elif new != row["text"]:
            if not row["_leaf"]:
                raise ValueError(f'"{row["text"]}" is a number joined with words: strike it, or ask the agent for other words')
            set_leaf(row, new.strip("\u201c\u201d\"") if row["text"].startswith("\u201c") else new)
    strike(bp, struck)
    for n, t in enumerate(bp.get("titles") or []):
        if f"title:{n}" in texts:
            new = (texts[f"title:{n}"] or "").strip()
            t["_remove"] = not new
            if new and new != t.get("text"):
                t["text"], t["origin"] = new, "person"
    if ch.get("hook") and lines and ch["hook"] in lines and bp.get("beats"):
        ln = lines[ch["hook"]]
        first = bp["beats"][0]
        first.update(line=ln["id"], asset=ln["asset"], src=dict(ln["src"]), evidence=list(ln.get("evidence") or []), text=ln["text"], text_origin="source",
                     cutaway=None, reason="the hook you picked on the plan", confidence=ln.get("confidence", first.get("confidence")))
    bp["beats"] = [b for b in bp.get("beats") or [] if b["id"] not in drop]
    for b in bp["beats"]:
        if b["id"] in (ch.get("drop_cutaways") or []):
            b["cutaway"] = None
    keep = {b["id"] for b in bp["beats"]}
    titles = []
    for t in bp.get("titles") or []:
        if t.get("beat") not in keep:
            if t.get("role") == "cta" and bp["beats"]:           # the end line follows the last beat that is left
                t = {**t, "beat": bp["beats"][-1]["id"]}
            else:
                continue
        if t.pop("_remove", False):
            continue
        titles.append(t)
    bp["titles"] = titles
    bp["protect"] = [p for p in bp.get("protect") or [] if p.get("beat") in keep and not (p.get("what") == "cutaway" and p.get("beat") in (ch.get("drop_cutaways") or []))]
    if ch.get("sound"):
        snd = dict(bp.get("sound") or {})
        merged = dict(sound.clean_changes(snd.get("changes")))
        for k, v in ch["sound"].items():
            merged[k] = {**merged.get(k, {}), **v} if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
        snd["changes"] = merged
        bp["sound"] = snd
    if ch.get("caption_preset"):
        bp["captions"] = {**(bp.get("captions") or {}), "preset": "" if ch["caption_preset"] == "standard" else ch["caption_preset"], "chosen": True}
        bp["techniques"] = {**(bp.get("techniques") or {}), "changed": False, "overridden": True}       # the person's choice stands, whatever the novelty check picked
    bp["seconds"] = None
    return bp


def _materialise(row: dict):
    """A default the renderer falls back to has no key yet: write it (compare's labels) or the dicts above it (a phone
    screen's `data`) so the person's change has somewhere to go."""
    root = row["_root"]
    if row.get("_fill"):
        path, value = row["_fill"]
        holder = _at(root, path[:-1])
        if path[-1] not in holder:
            holder[path[-1]] = copy.deepcopy(value)
    leaf = row["_leaf"] or row["_strike"][1]
    node = root
    for t in leaf[:-1]:
        if isinstance(node, dict) and t not in node:
            node[t] = {}
        node = node[t]


def set_leaf(row: dict, new: str):
    _materialise(row)
    leaf = row["_leaf"]
    _at(row["_root"], leaf[:-1])[leaf[-1]] = new


GONE = object()


def strike(bp: dict, rows: list[dict]):
    """Take struck strings off the screen as each renderer allows (screentext Drawn.strike): an element, item or layer
    whose words they are is removed from its list (a type motion text element with no text would fail to render); an
    optional key is removed; a label the renderer skips when empty is blanked. An effect left with no elements, layers
    or items at all is removed with them."""
    hit: dict = {}
    for row in rows:
        how, path = row["_strike"]
        root = row["_root"]
        if how == "blank":
            _materialise(row)
        try:
            holder = _at(root, path[:-1])
        except (KeyError, IndexError, TypeError):
            continue
        if how == "drop" and isinstance(holder, list):
            holder[path[-1]] = GONE
            hit.setdefault(id(root), (root, set()))[1].add(path[:-1])
        elif how == "pop" and isinstance(holder, dict):
            holder.pop(path[-1], None)
        else:
            holder[path[-1]] = ""
    for kind in ("effects", "motion"):
        keep = []
        for e in bp.get(kind) or []:
            params = e.get("params") if isinstance(e, dict) else None
            if params is not None and id(params) in hit:
                lists = sorted(hit[id(params)][1], key=len, reverse=True)
                for lp in lists:                       # deepest first: a bar chart with no bars left goes with them
                    lst = _at(params, lp)
                    lst[:] = [x for x in lst if x is not GONE]
                    if not lst and len(lp) >= 2 and isinstance(lp[-2], int) and lp[-1] == "items":
                        parent = _at(params, lp[:-2])
                        parent[lp[-2]] = GONE
                        parent[:] = [x for x in parent if x is not GONE]
                if NEEDS_ONE.get(str(e.get("cap"))) and _empty(params, NEEDS_ONE[str(e.get("cap"))]):
                    continue                           # nothing left for the effect to draw: it goes too
            keep.append(e)
        if bp.get(kind) is not None:
            bp[kind] = keep


NEEDS_ONE = {"typemotion": ("elements",), "motion": ("spec", "layers"), "composite": ("layers",)}     # each draws nothing without one


def _empty(params: dict, path: tuple) -> bool:
    try:
        v = _at(params, path)
    except (KeyError, IndexError, TypeError):
        return False
    return isinstance(v, list) and not v


def hook_take(ch: dict, pl: dict) -> dict | None:
    """The take the person picked for the hook, as the plan offered it: {line, text}. None when they picked none."""
    if not ch.get("hook"):
        return None
    alt = next((a for a in ((pl or {}).get("alternatives") or {}).get("hook") or [] if a.get("line") == ch["hook"]), None)
    return {"line": ch["hook"], "text": str(alt.get("text") or "")} if alt else None


def note_target(key: str, ids) -> tuple[str, bool] | None:
    """What a note key is on: (beat id, on its b-roll). The whole key is a beat id, or a beat id and ".broll" (beat ids
    may hold dots). None when it is on nothing this plan has."""
    if key in ids:
        return key, False
    if key.endswith(".broll") and key[:-6] in ids:
        return key[:-6], True
    return None


def own_notes(notes: dict, pl: dict) -> dict:
    """Only notes on this plan's beats ("<beat>" or "<beat>.broll"): a key the plan does not have is dropped."""
    ids = {b.get("id") for b in (pl or {}).get("beats") or []}
    return {k: v for k, v in (notes or {}).items() if note_target(k, ids)}


def describe_changes(ch: dict, pl: dict) -> list[str]:
    """The person's changes in words, for the record and for the agent."""
    beats = pl.get("beats") or []
    seen = [b["role"] for b in beats]                  # a role used twice is named with its place, as the page shows it ("proof 3")
    role = {b["id"]: b["role"] if seen.count(b["role"]) == 1 else f"{b['role']} {n}" for n, b in enumerate(beats, 1)}
    out = [f"dropped the {role.get(b, b)} beat" for b in ch.get("drop_beats") or []]
    out += [f"removed the b-roll from the {role.get(b, b)} beat" for b in ch.get("drop_cutaways") or []]
    if ch.get("hook"):                                 # the take they picked, by its words and its line, so the agent can use it
        take = ch.get("hook_take") or {}
        out.append(f"picked another take for the hook: \"{take['text']}\" (line {take['line']})" if take.get("text") else f"picked another take for the hook (line {ch['hook']})")
    for k, v in (ch.get("titles") or {}).items():
        out.append(f"removed the title on the {role.get(k, k)} beat" if not v else f"reworded the title on the {role.get(k, k)} beat to \"{v}\"")
    shown = {t.get("key"): t for b in pl.get("beats") or [] for t in b.get("titles") or []}
    for k, v in (ch.get("texts") or {}).items():       # the words as they were on the plan the person changed, recorded when they decided
        was = (ch.get("was") or {}).get(k) or (shown.get(k) or {}).get("text")
        what = f"\"{was}\"" if was else "a string on screen"
        out.append(f"removed {what}" if not v else f"reworded {what} to \"{v}\"")
    s = ch.get("sound") or {}
    for layer, words in (("room_tone", "room tone"), ("foley", "b-roll sound"), ("type_accent", "type accents")):
        if "on" in (s.get(layer) or {}):
            out.append(f"switched {words} {'on' if s[layer]['on'] else 'off'}")
        for key in ("under_voice_lu", "gain_db"):
            if key in (s.get(layer) or {}):
                out.append(f"set {words} to {s[layer][key]:g} dB")
    if "duck_db" in (s.get("bed") or {}):
        out.append(f"set the music dip to {abs(float(s['bed']['duck_db'])):g} dB")
    if "cut_whoosh" in s:
        out.append(f"switched the whoosh on cuts {'on' if s['cut_whoosh'] else 'off'}")
    for layer, ids in (s.get("off") or {}).items():
        out += [f"switched the {'b-roll sound' if layer == 'foley' else 'accent'} off on the {role.get(b, b)} beat" for b in ids]
    if ch.get("caption_preset"):
        out.append(f"picked the caption style {ch['caption_preset']}")
    for k, v in (ch.get("notes") or {}).items():         # "<beat>.broll" is a note on that beat's b-roll (the plan page, v3)
        beat, broll = note_target(k, role) or (k, False)
        out.append(f"note on the b-roll of the {role.get(beat, beat)} beat: {v}" if broll else f"note on the {role.get(k, k)} beat: {v}")
    if ch.get("note"):
        out.append(f"note: {ch['note']}")
    return out


# ---------------------------------------------------------------- the record
def _row(r) -> dict:
    d = dict(r)
    for k in ("plan", "blueprint", "final", "signoff", "changes", "actor", "build"):
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def get(store, plan_id: str) -> dict | None:
    r = store.q1("SELECT * FROM editor_plans WHERE id=?", (plan_id,))
    return _row(r) if r else None


def latest(store, pid: str, run: str | None = None, states: tuple[str, ...] | None = None) -> dict | None:
    q, args = "SELECT * FROM editor_plans WHERE project=?", [pid]
    if run:
        q, args = q + " AND run=?", args + [run]
    if states:
        q, args = q + f" AND state IN ({','.join('?' * len(states))})", args + list(states)
    r = store.q1(q + " ORDER BY created DESC, rowid DESC LIMIT 1", tuple(args))
    return _row(r) if r else None


def unbuilt(store, pid: str) -> dict | None:
    """The newest approved plan with no cut yet: the one a build is for."""
    r = store.q1("SELECT * FROM editor_plans WHERE project=? AND state='approved' AND proposal IS NULL ORDER BY decided DESC, rowid DESC LIMIT 1", (pid,))
    return _row(r) if r else None


def _line(msg) -> str:
    from .. import safety

    line = safety.redact(str(msg or "")).strip().splitlines()[0] if str(msg or "").strip() else "The build stopped"
    line = line[:1].upper() + line[1:]
    return (line[:157] + "...") if len(line) > 160 else line


def build_outcome(out: dict | None, error: BaseException | None = None) -> dict | None:
    """Where a build of an approved plan stopped, kept with the plan so the page reads it after a restart and whoever ran
    it (the page or `luigi editor run`): a question with its options, a spend stop, an approval or an answer it waits for,
    a stop by the person, or an error. None when nothing is in the way."""
    if error is not None:
        return {"kind": "error", "message": _line(error)}
    on = (out or {}).get("blocked_on")
    if on == "question":
        return {"kind": "question", "questions": [{"id": q["id"], "question": q["question"], "options": list(q.get("options") or [])} for q in out.get("questions") or [] if q.get("id")]}
    if on == "error" and out.get("code") == "budget_exceeded":
        return {"kind": "spend", "message": _line(out.get("message"))}
    if on == "stopped" or (on == "limit" and (out.get("limit") or "") == "stopped"):
        return {"kind": "stopped"}
    if on == "limit":                                    # a run limit (time, repair passes, a closed run): a stop, not a failure
        return {"kind": "stopped", "message": _line(out.get("message"))}
    if on == "error":
        return {"kind": "error", "message": _line(out.get("message"))}
    if on == "approval":
        return {"kind": "approval", "request": out.get("request")}
    if on == "job_decision":
        return {"kind": "answer", "job": out.get("job")}
    return None


def record_build(store, plan_id: str, outcome: dict | None) -> None:
    with store.tx() as db:
        db.execute("UPDATE editor_plans SET build=? WHERE id=?", (json.dumps(outcome) if outcome else None, plan_id))


def listing(store, pid: str, limit: int = 20) -> list[dict]:
    return [_row(r) for r in store.q("SELECT * FROM editor_plans WHERE project=? ORDER BY created DESC, rowid DESC LIMIT ?", (pid, limit))]


def _keep_generate(old: dict, new: dict) -> dict:
    """A waiting plan keeps every item it was shown with: a shorter list sent later does not shrink what the person sees."""
    seen = {(g["what"], g["kind"]) for g in new.get("generate") or []}
    keep = [g for g in old.get("generate") or [] if (g["what"], g["kind"]) not in seen]
    if keep:
        new = {**new, "generate": (new.get("generate") or []) + keep}
        new["estimate_usd"] = round(sum(g["estimate_usd"] for g in new["generate"]), 4)
    return new


def seen_by_person(store, pid: str, run: str | None) -> dict | None:
    """The latest plan of this run a person had in front of them (waiting, approved or turned down)."""
    return latest(store, pid, run, ("waiting", "approved", "rejected")) if run else None


def of_open_cut(store, pid: str) -> dict | None:
    """The plan the change waiting in the review app was built from, if that change has one."""
    r = store.q1("SELECT e.id FROM editor_plans e JOIN review_proposals r ON r.id = e.proposal WHERE e.project=? AND r.state='open' "
                 "ORDER BY e.created DESC LIMIT 1", (pid,))
    return get(store, r["id"]) if r else None


def current_base(store, pid: str) -> int:
    """The revision the next draft is built on: the base of an open change, else the head."""
    r = store.q1("SELECT base_rev FROM review_proposals WHERE project=? AND state='open' ORDER BY created DESC LIMIT 1", (pid,))
    return int(r["base_rev"]) if r else int(store.project(pid)["head"])


def save(store, pid: str, run: str | None, base_rev: int, bp: dict, pl: dict, so: dict, actor: dict) -> dict:
    """Store a plan for a run. An identical plan of the same run is returned as it stands (an approved one stays
    approved); a different one replaces any plan of the run that is still beside or waiting."""
    key = blueprint_key(bp)
    cur = latest(store, pid, run) if run else None
    if cur and cur["key"] == key and cur["base_rev"] == base_rev:
        if cur["state"] == "approved" and cur.get("final_key") == key and not cur.get("proposal"):
            return cur                                 # approved as it stood, and not built yet
        if cur["state"] == "waiting" and not cur.get("proposal"):
            if so["required"]:                         # only more reasons to wait can be added; nothing an agent sends takes one away
                old = cur["signoff"] or {}
                ids = {b["id"] for b in old.get("because", [])}
                so = {**so, "because": old.get("because", []) + [b for b in so["because"] if b["id"] not in ids]}
                with store.tx() as db:
                    db.execute("UPDATE editor_plans SET plan=?, signoff=? WHERE id=?", (json.dumps(_keep_generate(cur["plan"], pl)), json.dumps(so), cur["id"]))
            return get(store, cur["id"])
        if cur["state"] == "beside" and not cur.get("proposal"):
            with store.tx() as db:                     # the same cut, looked at again: what it would generate, or the setting, may have changed
                db.execute("UPDATE editor_plans SET state=?, plan=?, signoff=? WHERE id=?", ("waiting" if so["required"] else "beside", json.dumps(pl), json.dumps(so), cur["id"]))
            return get(store, cur["id"])
    pln = new_id("pln")
    state = "waiting" if so["required"] else "beside"
    with store.tx() as db:
        if run:                                       # the plan of a cut still waiting in the review app stays: it is that cut's own
            db.execute("UPDATE editor_plans SET state='superseded' WHERE project=? AND run=? AND state IN ('beside','waiting') AND (proposal IS NULL OR "
                       "proposal NOT IN (SELECT id FROM review_proposals WHERE state='open'))", (pid, run))
        db.execute("INSERT INTO editor_plans (id, project, run, base_rev, state, key, plan, blueprint, signoff, actor, created) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (pln, pid, run, base_rev, state, key, json.dumps(pl), json.dumps(bp), json.dumps(so), json.dumps(actor), time.time()))
    return get(store, pln)


def decide(store, plan_id: str, approve: bool, changes: dict, final_bp: dict | None, final_plan: dict | None, by: str) -> dict:
    """A person's decision on a waiting (or beside) plan. On approval the blueprint with their changes is kept as `final`,
    and `final_key` is what a draft must match to be built without asking again."""
    with store.tx() as db:
        if approve:
            db.execute("UPDATE editor_plans SET state='approved', changes=?, final=?, final_key=?, plan=COALESCE(?, plan), decided=?, decided_by=? WHERE id=? AND state IN ('beside','waiting')",
                       (json.dumps(changes), json.dumps(final_bp), blueprint_key(final_bp), json.dumps(final_plan) if final_plan else None, time.time(), by, plan_id))
        else:
            db.execute("UPDATE editor_plans SET state='rejected', changes=?, decided=?, decided_by=? WHERE id=? AND state IN ('beside','waiting')",
                       (json.dumps(changes), time.time(), by, plan_id))
    return get(store, plan_id)


def attach(store, plan_id: str, proposal: str) -> None:
    with store.tx() as db:
        db.execute("UPDATE editor_plans SET proposal=? WHERE id=?", (proposal, plan_id))


def approved_key(store, pid: str, run: str) -> str | None:
    r = latest(store, pid, run, ("approved",))
    return r["final_key"] if r else None


def repeated_changes(store, pid: str, least: int = 2) -> list[dict]:
    """What the person changed the same way on `least` or more approved plans of this project: offered as a preference,
    never applied silently. Only changes that have a preference to become are counted."""
    seen: dict[tuple, list[str]] = {}
    for r in store.q("SELECT id, changes FROM editor_plans WHERE project=? AND state='approved' AND changes IS NOT NULL ORDER BY created", (pid,)):
        ch = json.loads(r["changes"] or "{}")
        s = ch.get("sound") or {}
        marks = []
        for layer in ("room_tone", "foley", "type_accent"):
            if "on" in (s.get(layer) or {}):
                marks.append((f"sound_{layer}", bool(s[layer]["on"])))
        if "duck_db" in (s.get("bed") or {}):
            marks.append(("sound_duck_db", float(s["bed"]["duck_db"])))
        if "cut_whoosh" in s:
            marks.append(("sound_cut_whoosh", bool(s["cut_whoosh"])))
        if ch.get("drop_cutaways") and not ch.get("drop_beats"):
            marks.append(("broll", "less"))
        if ch.get("caption_preset"):
            marks.append(("caption_preset", ch["caption_preset"]))
        for m in marks:
            seen.setdefault(m, []).append(r["id"])
    return [{"key": k, "value": v, "plans": ids, "times": len(ids)} for (k, v), ids in seen.items() if len(ids) >= least]
