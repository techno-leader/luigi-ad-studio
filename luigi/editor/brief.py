"""B6.1 Brief interpretation: the free-text brief as a structured one, and the consequential ambiguities as questions.

Nothing is guessed silently. Every field says where it came from (`stated` in the brief, an `answer` a person gave,
a saved `preference`, the brand `policy`, the `project`, or a `default`), and a choice Luigi has no grounds to make
becomes a question with two to four options instead of a value.
"""
from __future__ import annotations

import re

from .. import brandpack, lang

ASPECT_RE = re.compile(r"(?<!\d)(9:16|4:5|1:1|16:9)(?!\d)")
RANGE_RE = re.compile(r"(\d{1,3})\s*(?:to|-|–)\s*(\d{1,3})\s*(?:s\b|sec|second)", re.I)
ONE_RE = re.compile(r"(?<![\d:])(\d{1,3})\s*(?:s\b|sec\b|secs\b|second)", re.I)
MUST_RE = re.compile(r"\b(?:must|has to|needs to|make sure (?:to|it)|be sure to)\s+(?:say|says|mention|mentions|include|includes|show|shows)\s+([^.;\n]+)", re.I)
DONT_RE = re.compile(r"\b(?:do not|don't|never|avoid|without)\s+([^.;\n]+)", re.I)
NO_RE = re.compile(r"\bno\s+(music|captions|subtitles|effects|b-roll|broll|voice ?over|logo|text)\b", re.I)
QUOTE_RE = re.compile(r"[\"“]([^\"”]{4,160})[\"”]")
TONES = {"warm": ("warm", "gentle", "soft", "calm", "intimate"), "energetic": ("energetic", "punchy", "fast", "upbeat", "bold"),
         "premium": ("premium", "luxury", "elegant", "refined"), "honest": ("honest", "real", "authentic", "raw", "candid", "ugc"),
         "playful": ("playful", "fun", "funny", "humour", "humor")}
# What a connected agent may add to the brief with `fields` (its own reading), and nothing else. Each either only
# describes (goal, audience, tone), only restricts (forbidden), or fills a gap the brief leaves (recipe, duration_s):
# where the brief states a value, the brief's value stands. Which product leads, the products themselves, the end line
# and the message (what the ad claims or offers) are the person's: they are asked as questions and never taken from an agent.
AGENT_FIELDS = ("goal", "audience", "tone", "forbidden", "recipe", "duration_s")


def field_problem(key: str, v) -> str | None:
    """Why a value an agent sent for one of AGENT_FIELDS has the wrong shape, or None."""
    import math

    if key in ("goal", "audience"):
        return None if isinstance(v, str) else f"{key} is a sentence"
    if key in ("tone", "forbidden"):
        return None if isinstance(v, list) and all(isinstance(x, str) for x in v) else f"{key} is a list of short phrases"
    if key == "recipe":
        return None if v in RECIPE_IDS else f"recipe is one of {', '.join(RECIPE_IDS)}"
    if key == "duration_s":
        ok = isinstance(v, dict) and all(isinstance(v.get(k), int | float) and not isinstance(v.get(k), bool) and math.isfinite(v[k]) for k in ("min", "max")) \
            and 0 < v["min"] <= v["max"]
        return None if ok else "duration_s is {min, max} in seconds, with 0 < min <= max"
    return f"{key} is not read"


RECIPE_IDS = ("testimonial_ad", "howto")
def split_products(offer: str, code: str | None = "en") -> list[str]:
    """The products an offer lists: split at + & , / and the language's own "and" (luigi/lang list_and)."""
    joins = [r"\+", "&", ",", "/", *(rf"\b{re.escape(w)}\b" for w in lang.words(code, "list_and"))]
    parts = [p.strip(" .") for p in re.split(r"\s*(?:" + "|".join(joins) + r")\s*", offer or "") if p.strip(" .")]
    return [p for p in parts if len(p) > 1][:4]


def product_assets(doc: dict, products: list[str], policy: dict) -> list[str]:
    """Assets that are product imagery by their name: a product word from the policy or a word of a product's name."""
    words = {w.lower() for w in policy.get("product_words", [])}
    for p in products:
        words |= {w.lower() for w in re.findall(r"[A-Za-z]{4,}", p)}
    out = []
    for aid, a in doc.get("assets", {}).items():
        name = re.sub(r"[^a-z0-9]+", " ", str(a.get("name") or "").lower())
        if a.get("kind") in ("video", "image") and any(w in name.split() or (len(w) > 4 and w in name) for w in words):
            out.append(aid)
    return out


def interpret(doc: dict, policy: dict, prefs: dict | None = None, answers: dict | None = None, fields: dict | None = None) -> dict:
    """{brief, questions}. `fields` are a connected agent's own reading (marked `agent`); `answers` are a person's
    answers by topic; `prefs` are saved preferences by key."""
    b = dict(doc.get("brief") or {})
    prefs, answers, fields = prefs or {}, answers or {}, fields or {}
    text = " ".join(str(b.get(k) or "") for k in ("text", "notes")).strip()
    src: dict[str, str] = {}
    qs: list[dict] = []

    def pick(key, *cands):
        for origin, v in cands:
            if v not in (None, "", [], {}):
                src[key] = origin
                return v
        src[key] = "missing"
        return None

    fields = fields if isinstance(fields, dict) else {}
    fields = {k: v for k, v in fields.items() if k in AGENT_FIELDS and field_problem(k, v) is None}   # nothing else, and nothing malformed, is read
    products = pick("products", ("stated", b.get("products")), ("stated", split_products(str(b.get("offer") or ""), lang.code_of(b, doc)))) or []
    lead = pick("lead_product", ("answer", answers.get("lead_product")), ("stated", b.get("lead_product")),
                ("stated", products[0] if len(products) == 1 else None))
    if lead is None and len(products) > 1:
        qs.append({"topic": "lead_product", "question": "The brief names more than one product. Which one should the cut lead with?",
                   "options": [*products[:3], "Give them equal weight"], "context": {"products": products}})
    if lead == "Give them equal weight":
        lead = None

    m = RANGE_RE.search(text)
    one = ONE_RE.search(text) if not m else None
    stated = {"min": int(m.group(1)), "max": int(m.group(2))} if m else ({"min": max(5, int(int(one.group(1)) * 0.85)), "max": int(one.group(1))} if one else None)
    dur = pick("duration_s", ("answer", _dur(answers.get("duration"))), ("stated", stated), ("agent", fields.get("duration_s")),
               ("preference", prefs.get("duration_s")), ("policy", policy.get("duration_s")))
    if isinstance(dur, dict) and (dur.get("min", 0) > dur.get("max", 0) or dur.get("max", 0) > 180 or dur.get("max", 0) < 6):
        qs.append({"topic": "duration", "question": f"The brief's length ({dur.get('min')} to {dur.get('max')} s) is outside what this format supports. How long should the cut be?",
                   "options": ["15 to 30 s", "30 to 45 s", "45 to 60 s"], "context": {"stated": dur}})
        dur, src["duration_s"] = dict(policy["duration_s"]), "policy"

    have = [d["aspect"] for d in doc.get("deliverables", [])]
    asked = sorted(set(ASPECT_RE.findall(text)))
    extra = [a for a in asked if a not in have]
    if extra and "aspects" not in answers:
        qs.append({"topic": "aspects", "question": f"The brief mentions {', '.join(extra)}, but this project renders {', '.join(have)} only. Which is right?",
                   "options": [f"{', '.join(have)} only", f"Add {', '.join(extra)}"], "context": {"project": have, "brief": asked}})
    src["aspects"] = "project"

    low = text.lower()
    tone = pick("tone", ("agent", fields.get("tone")), ("stated", [t for t, ws in TONES.items() if any(re.search(rf"\b{w}\b", low) for w in ws)]))
    forbidden = [f"no {x.lower()}" for x in NO_RE.findall(text)] + [x.strip() for x in DONT_RE.findall(text)]
    forbidden += [str(x) for x in (fields.get("forbidden") or [])]
    facts = [x.strip() for x in MUST_RE.findall(text)] + [x.strip() for x in QUOTE_RE.findall(text)] + [str(x) for x in (b.get("required_facts") or [])]
    recipe = pick("recipe", ("stated", b.get("recipe") if b.get("recipe") in RECIPE_IDS else None), ("stated", "howto" if lang.pattern(lang.code_of(b, doc), "howto").search(text) else None),
                  ("agent", fields.get("recipe") if fields.get("recipe") in RECIPE_IDS else None), ("default", "testimonial_ad"))
    cta = pick("cta", ("answer", answers.get("cta")), ("stated", b.get("cta")), ("preference", prefs.get("cta_text")),
               ("policy", (policy.get("cta") or {}).get("text")))
    if cta == "No end line":
        cta, src["cta"] = None, "answer"
    elif cta is None and (policy.get("cta") or {}).get("required") and recipe == "testimonial_ad":
        name = lead or (products[0] if products else "")
        opts = ["Shop now"] + ([f"Try {name}"] if name else []) + ["No end line"]
        qs.append({"topic": "cta", "question": "The brief gives no end line (call to action) and the brand policy has none. What should the last title say?",
                   "options": opts, "context": {"note": "An end line is written copy, not something the creator said; it is marked as generated."}})
    by_name = {str(a.get("name") or "").lower(): aid for aid, a in doc.get("assets", {}).items()}
    stated_assets = [x if x in doc.get("assets", {}) else by_name.get(str(x).lower()) for x in (b.get("required_assets") or [])]   # asset ids or file names
    unknown_assets = [str(x) for x, got in zip(b.get("required_assets") or [], stated_assets, strict=False) if got is None]
    req_assets = [x for x in stated_assets if x] or product_assets(doc, products, policy)
    src["required_assets"] = "stated" if b.get("required_assets") else ("project" if req_assets else "missing")
    notes = []
    if unknown_assets:
        notes.append(f"The brief names product assets that are not in the project yet: {', '.join(unknown_assets)}.")
    if not req_assets and any(a.get("kind") == "video" for a in doc.get("assets", {}).values()):
        notes.append("No product imagery is declared and no file name says which clip shows the product, so no shot is protected. "
                     "Name the product shots in the brief (required_assets: file names) to protect them.")
    # where the ad runs, as the brief says it ("CA", "Canada"): one market code, or none (a list or anything else is no market)
    market = brandpack.market_code(b.get("market")) or None
    src["market"] = "stated" if market else "missing"
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(b.get("text") or "")) if s.strip()]
    brief = {
        "goal": pick("goal", ("agent", fields.get("goal")), ("stated", sentences[0] if sentences else None)),
        "audience": pick("audience", ("stated", b.get("audience")), ("agent", fields.get("audience"))),
        "message": pick("message", ("stated", b.get("message")), ("stated", b.get("offer"))),
        "products": products, "lead_product": lead, "recipe": recipe,
        "required": {"facts": list(dict.fromkeys(facts)), "assets": req_assets},
        "duration_s": {"min": float(dur["min"]), "max": float(dur["max"])} if isinstance(dur, dict) else dict(policy["duration_s"]),
        "aspects": have, "tone": tone or [], "forbidden": list(dict.fromkeys(forbidden)),
        "forbidden_words": sorted({*policy.get("forbidden_words", []), *policy.get("forbidden_claims", []), *(prefs.get("forbidden_words") or [])}),
        "cta": cta, "caption_preset": _preset(b, prefs, policy, src),
        "music_gain_db": float(pick("music_gain_db", ("preference", prefs.get("music_gain_db")), ("policy", (policy.get("music") or {}).get("gain_db"))) or -18.0),
        "sound_changes": pick("sound_changes", ("preference", prefs.get("sound_changes"))) or {},     # B6.5: what the person changed on earlier sound plans and saved
        "delivery": {"masters": sorted({m for d in doc.get("deliverables", []) for m in d.get("masters", [])}), "editable_package": True},
        "policy": policy.get("id", "default"), "source": src, "notes": notes,
        # where the ad runs, as the brief says it: the store address and the per-market claims are checked against it
        "market": market,
    }
    if policy.get("missing"):
        brief["policy_note"] = f"policy {policy['missing']!r} was not found; the defaults were used"
    return {"brief": brief, "questions": qs}


def _preset(b: dict, prefs: dict, policy: dict, src: dict) -> str:
    """The caption style and who chose it. "" is the engine's own look ("Standard"), and a person who picks it has chosen
    it: a brief that names it, or a saved preference for it (a look test's pick of Standard), counts as a choice."""
    pol = (policy.get("captions") or {}).get("preset")
    for origin, has, v in (("stated", "caption_preset" in b, b.get("caption_preset")), ("preference", "caption_preset" in prefs, prefs.get("caption_preset")),
                           ("policy", bool(pol), pol)):
        if has and isinstance(v, str):
            src["caption_preset"] = origin
            return v
    src["caption_preset"] = "missing"
    return ""


def _dur(choice) -> dict | None:
    m = re.match(r"\s*(\d+)\s*to\s*(\d+)", str(choice or ""))
    return {"min": int(m.group(1)), "max": int(m.group(2))} if m else None
