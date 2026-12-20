"""B6.5 The standing rules a machine can check, as checks.

Earlier Luigi's manual carried eighteen standing rules: what Ravindra had told earlier sessions. Only a person reading
the manual saw them. The ones that can be checked on a plan or a cut are carried here so they bind every cut and add no
step for the person. `CARRIED` is the whole list, with where each is enforced; a brand policy switches one off with
`"rules": {"<id>": false}`. The ones left out, and why, are in docs/B6_5_PLAN.md section 11.

A rule that was already code before B6.5 is listed with `enforced_by` and has no check here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

MIN_TEXT_PX, COLD_OPEN_S, END_S = 40, 2.5, 0.25
USE_RE = re.compile(r"\b(i use\b|i'?ve been using|i have been using|i tried|i started using|my (?:skin|face|neck|arms|hair|body)|on my (?:skin|face|neck|arms)|i love (?:it|this)|"
                    r"it worked for me|i noticed|my results)", re.I)
AI_RE = re.compile(r"\b(?:ai|a\.i\.|generated|synthetic|virtual)\s+(?:presenter|host|avatar|narrator|spokesperson)\b|\bavatar film\b", re.I)
DASH_RE = re.compile(r"\s*[—–]\s*")

CARRIED = (
    # id, the rule in his words (shortened), where it is checked, enforced_by (when it was already code), why it cannot be
    # switched off (None: a brand policy can switch it off)
    ("own_words", "Hooks and quotes are cut from the creator's or customer's own words; written lines are marked written", "plan",
     "blueprint.check: a beat's words must be what is said; a quote title must be source", "it is what keeps a creator's words from being put in their mouth"),
    ("asked_aspects", "Render only the aspect ratios asked for", "brief", "brief.interpret: aspects come from the brief; a mismatch is a question",
     "the brief is the switch: it names the aspect ratios"),
    ("no_generated_labels", "Product labels are never generated", "look work", "looks.sheet_plan: a product sheet needs the real photo",
     "a generated label is a false picture of the product"),
    ("safe_zones", "Type stays inside the platform's safe zone", "render", "deliver: safe zone check per aspect (a failed check is a hard defect)",
     "the engine's own render check; it cannot be turned off from a policy"),
    ("loudness_on_master", "Measure loudness on the muxed master", "render and critic", "deliver measures and corrects each master; the critic's note can be switched off", None),
    ("two_fixes", "Two fix attempts, then flag", "loop", "loop.DEFAULT_LIMITS: two repair passes, then the defect is put to the person",
     "a person sets it per run (`luigi editor run --max-repairs`), not a brand policy"),
    ("ask_before_spending", "Ask before spending", "spend", "spend limit USD 0 by default, a named approval per paid call", "money always waits for a person"),
    ("sound_designed", "Sound is designed, not dropped in", "critic", "critic.sound_defects, on cuts built with a sound plan", None),
    ("cold_open", "A cold open of 2.5 s or longer", "critic", None, None),
    ("live_end", "Live ends: no frozen frame at the end, no silent tail", "critic", None, None),
    ("min_text", "No type under 40 px", "critic", None, None),
    ("no_em_dash", "No em dashes in the agent's own copy", "plan", None, None),
    ("ai_presenter", "An AI presenter is a brand host, never a customer: no \"I use it\"", "plan and critic", None, None),
)
FIXED = {i: why for i, _, _, _, why in CARRIED if why}


def on(policy: dict, rule: str) -> bool:
    """Whether a carried rule applies. A fixed one always does, whatever a policy says (FIXED says why)."""
    return rule in FIXED or (policy.get("rules") or {}).get(rule, True) is not False


def ai_presenter(doc: dict) -> bool:
    b = doc.get("brief") or {}
    return str(b.get("presenter") or "").lower() in ("ai", "generated", "avatar") or bool(AI_RE.search(str(b.get("text") or "")))


def copy_problems(text: str, written: bool, ai: bool, policy: dict) -> list[dict]:
    """What a line of copy breaks: [{rule, why}]. `written` means the agent wrote it: the no-dash rule is about the
    agent's words only, never a person's brief, a brand policy or a saved preference."""
    out = []
    if written and on(policy, "no_em_dash") and DASH_RE.search(text):
        out.append({"rule": "no_em_dash", "why": "it has an em dash or an en dash"})
    if ai and on(policy, "ai_presenter") and USE_RE.search(text):
        out.append({"rule": "ai_presenter", "why": "an AI presenter is a brand host, never a customer: it cannot say it used the product"})
    return out


def _verification(media) -> dict | None:
    if media is None:
        return None
    for f in sorted(Path(media).parent.glob("*verification*.json")):
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def defects(doc: dict, r, policy: dict, media, measures: dict | None, make) -> list[dict]:
    """The carried rules that are checked on a cut. `make` is the critic's own defect builder. A rule that is a matter of
    craft (the opening's length, a still end, small type) is a note for the person to read: it carries no question, so
    it never holds a cut up. A written line that breaks a rule about what the ad may say is a defect."""
    from ..project.schema import timeline_order

    D: list[dict] = []
    v1 = timeline_order(doc, "V1")
    if not v1:
        return D
    sec = lambda fr: float(r.seconds(fr))  # noqa: E731
    craft = bool((doc.get("sound") or {}).get("design"))   # the craft notes are for cuts B6.5 built (they carry a sound plan): an older cut is not nagged
    total = sec(doc["sequence"]["duration"])
    if craft and on(policy, "cold_open") and len(v1) > 1:
        iid, it = v1[0]
        n = sec(it["tl"]["out"] - it["tl"]["in"])
        if n < COLD_OPEN_S:
            D.append(make("rule_cold_open", "soft", f"The opening shot is {n:.1f} s; the standing rule is a cold open of {COLD_OPEN_S:g} s or longer", [iid], [0.0, n], {"seconds": round(n, 2)},
                          None, None, key="cold"))
    ai = ai_presenter(doc)
    if ai and on(policy, "ai_presenter"):
        for tid, t in sorted(doc["titles"].items(), key=lambda kv: kv[1]["tl"]["in"]):
            if USE_RE.search(t["text"]):
                D.append(make("rule_ai_presenter", "hard", f"Title \"{t['text'][:50]}\": an AI presenter is a brand host, never a customer: it cannot say it used the product",
                              [tid], [sec(t["tl"]["in"]), sec(t["tl"]["out"])], {}, None, ["Reword the title", "Remove the title"], key=f"ai:{tid}"))
    if craft and measures and on(policy, "live_end"):
        for a, b in measures.get("frozen") or []:
            if b >= total - END_S and b - a >= 1.0:
                D.append(make("rule_frozen_end", "soft", f"The film ends on a frozen picture ({b - a:.1f} s): the standing rule is a live end", [v1[-1][0]], [a, b], {"seconds": round(b - a, 2)},
                              None, None, key="frozen_end"))
        for a, b in measures.get("silence") or []:
            if b >= total - END_S and b - a >= 1.0:
                D.append(make("rule_silent_tail", "soft", f"Nothing is heard for the last {b - a:.1f} s: the standing rule is no silent tail", [v1[-1][0]], [a, b], {"seconds": round(b - a, 2)},
                              None, None, key="silent_tail"))
    ver = _verification(media) if media is not None and Path(media).is_file() else None
    if craft and ver and on(policy, "min_text"):
        for aspect, c in (ver.get("captions") or {}).items():
            px = c.get("min_font_px")
            if isinstance(px, int | float) and 0 < px < MIN_TEXT_PX:
                D.append(make("rule_min_text", "soft", f"The smallest type in the {aspect} master is {px:g} px; the standing rule is nothing under {MIN_TEXT_PX} px", [], None,
                              {"min_font_px": px, "aspect": aspect}, None, None, key=f"text:{aspect}"))
    return D
