"""Brand policy (B6): the rules a brand adds to a recipe. Nothing brand-specific lives in code.

A policy is looked up by id: `<workspace>/policies/<id>.json` first (a user's own), then the `policy` in the brand
pack of that id (`brands/<id>/brand.json`, see luigi/brandpack.py). A project names its policy in `brief.policy`;
otherwise its `brand` is tried, then `default`. The policy carries `brand` (the pack whose names, claims and markets
the critic reads) and, when the workspace file has one, its own `guide`.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from .. import brandpack

DEFAULT = {
    "id": "default", "name": "No brand policy",
    "duration_s": {"min": 30, "max": 60},
    "cta": {"required": True, "text": "", "min_s": 1.0, "card_s": 2.5},   # text "" means the brief must give the end line, or Luigi asks; min_s: shortest end card on screen; card_s: the end card's length
    "forbidden_words": [], "forbidden_claims": [],
    # Captions are paged in time with the voice. How fast a page reads is the render's own check; min_page_s catches a
    # page that only flashes by.
    "captions": {"required": True, "min_page_s": 0.3, "preset": ""},
    "music": {"gain_db": -18.0},
    # A picture held still at least freeze_s in the render is reported (with a repair the editor may take or dismiss).
    "picture": {"freeze_s": 0.5},
    # What the critic reports for the editor's judgement (findings marked editor_choice: never applied by the repair
    # pass, dismissed with a reason, never put to the person). These say what is measured and where a repair is laid,
    # not what the cut must be.
    "review": {
        "jump_min_skip_s": 1.0,                       # a join within one take that skips at least this much, inside a sentence
        "cover_before_s": 0.4, "cover_after_s": 0.6,  # where a cutaway over a join or a held picture starts and ends around it
        "demo_near_s": 12.0, "demo_lead_s": 0.5,      # silent footage this close after (or just before) a line that says it shows the product
        "word_edge_s": 0.05,                          # a word that ends or starts this close to a cut belongs to the shot
        "demo_repeat_s": 3.0,                         # one finding per moment: cue lines closer than this are one
        "demo_offset_s": 0.3, "demo_margin_s": 0.6,   # where a demo cutaway sits inside the line it plays over
        "cta_line_min": 0.3,                          # a line that reads as a call to action at all (the draft may close on it)
        "spoken_cta_min": 0.5,                        # how strongly the last line must read as a call to action for the card to be optional
        "freeze_gap_s": 0.1,                          # held stretches the detector reports in pieces, joined when this close
        "clean": {"min_brightness": 0.08, "max_band_share": 0.2, "max_text_share": 0.34, "max_black_share": 0.5},
    },
    "draft": {"problem_first": True},                 # the rule draft opens its body on the problem; False keeps the speaker's order throughout
    "effects": "none",                                # effects are added only when a beat names one with a reason
    "product_words": ["product", "bottle", "jar", "tube", "pack", "packshot", "texture", "endcard"],
}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def available(root: Path | None = None) -> list[str]:
    own = {p.stem for d in ([Path(root) / "policies"] if root else []) if d.is_dir() for p in d.glob("*.json")}
    return sorted(own | {b for b in brandpack.ids(root) if brandpack.policy(b, root)} | {"default"})


def load(pid: str | None, root: Path | None = None) -> dict:
    """The policy with that id over the defaults; an unknown or malformed id gives the defaults (and says so). It
    carries the workspace as `brands_root`, so the brand pack checks read that workspace's brand_packs/."""
    pol = _load(pid, root)
    pol["brands_root"] = str(root) if root else None
    return pol


def _load(pid: str | None, root: Path | None = None) -> dict:
    pid = (pid or "default").strip().lower()
    if pid == "default" or not ID_RE.match(pid):
        return copy.deepcopy(DEFAULT)
    for d in ([Path(root) / "policies"] if root else []):
        f = d / f"{pid}.json"
        if f.is_file():
            try:
                body = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                break
            if isinstance(body, dict):
                return _merge(DEFAULT, {"brand": pid if brandpack.known(pid, root) else None, **body, "id": pid, "file": str(f)})
    if brandpack.known(pid, root):                    # a brand pack: its policy (or the defaults), and its names, claims and markets
        body = brandpack.policy(pid, root) or {}
        return _merge(DEFAULT, {**body, "id": pid, "brand": pid, "file": (brandpack.pack(pid, root) or {}).get("files", {}).get("brand")})
    return {**copy.deepcopy(DEFAULT), "missing": pid}


def for_project(doc: dict, root: Path | None = None) -> dict:
    want = (doc.get("brief") or {}).get("policy") or doc.get("brand") or "default"
    pol = load(str(want), root)
    if pol.get("missing") and not (doc.get("brief") or {}).get("policy"):
        pol = load("default", root)                   # a brand with no policy simply has no extra rules
    bid = brandpack.find(doc.get("brand"), root) if doc.get("brand") else None
    if bid:
        pol["brand"] = bid                            # its names, claims and markets still apply
    return pol


def review(pol: dict | None) -> dict:
    """The policy's `review` settings over the defaults (a policy given as a plain dict, as tests do, has none)."""
    over = (pol or {}).get("review") or {}
    return _merge(DEFAULT["review"], over if isinstance(over, dict) else {})
