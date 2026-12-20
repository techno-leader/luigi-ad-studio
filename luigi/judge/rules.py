"""The taste rules: every defect the user has flagged on a review page, turned into a check.

Each rule names the layer that can catch it:
- spec: deterministic, on the film JSON before anything is spent
- frame: deterministic, on rendered stills, video and audio (numpy, ffmpeg)
- vision: Claude looks at a frame (with the real product photos when the rule is about the product)

Judgment calls (hook, script, voice, music, which scene) are not rules; they are decisions for the user.
`evals/taste/notes_labeled.jsonl` maps each review note to the rules below or to a decision topic.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    layer: str
    title: str
    test: str
    needs_product: bool = False
    scope: str = "frame"


RULES: tuple[Rule, ...] = (
    Rule("PF1", "vision", "Pump or closure differs from the real product",
         "The product's pump, cap or closure must match the reference photos: same type (a short treatment pump is not a "
         "tall lotion pump or a spray), colour, collar and proportions.", needs_product=True),
    Rule("PF2", "vision", "Pack design differs from the real product",
         "Bottle shape, glass colour, label artwork, label position and the secondary pack (tube or carton) must match the "
         "reference photos. Invented labels, invented text, invented variants or a redrawn label fail.", needs_product=True),
    Rule("PF3", "vision", "Product at the wrong scale",
         "The product's size must be plausible against hands, faces and furniture, given the true size in the brief.",
         needs_product=True),
    Rule("PF4", "vision", "Product looks or behaves wrongly",
         "The product's material and behaviour must be physically true to the brief: its form (liquid, resin, oil, cream), "
         "how it dispenses (pump drips, not sprays, unless it is a spray), how it sits on skin or hair, how it dissolves.",
         needs_product=True),
    Rule("PF5", "vision", "Brand packaging on another object",
         "No other object in the scene (tubes, jars, props) may carry this brand's label artwork or colours."),
    Rule("PF6", "vision", "Fabricated document",
         "No generated certificate, lab report, badge or document that pretends to be real."),
    Rule("TY1", "vision", "Type over a face",
         "No on-screen text, card or sticker may cover a person's face."),
    Rule("TY2", "vision", "Type collides",
         "Text elements must not overlap each other or overlap key objects."),
    Rule("TY3", "vision", "Type hard to read",
         "Every text element must read clearly on a phone: enough contrast with what is behind it (a soft shadow is fine), "
         "no light text on a light area, no thin yellow on a busy plate."),
    Rule("TY4", "vision", "Type tilted or misaligned",
         "Text must sit straight (no tilt) and be aligned to a clear axis: centred captions are centred."),
    Rule("TY5", "spec+vision", "Type too small",
         "Nothing on screen may be smaller than about 40 px at 1080 px wide (roughly 2% of frame height for a capital "
         "letter): no tiny lockups, footnotes or persistent brand bars."),
    Rule("TY6", "vision", "Amateur caption treatment",
         "No cream or white plates behind captions, no thick-stroke auto-caption look, no banded slideshow layout. "
         "Professional ads put type in negative space on full-bleed footage."),
    Rule("TY7", "spec+vision", "Caption too long",
         "On-screen captions are 1 to 3 words; a written line on screen is short. A 10 to 15 word sentence on screen fails."),
    Rule("TY8", "spec", "Caption case not allowed", "Captions use a case the text rules allow for the caption role (Title Case when the rules are off).", scope="spec"),
    Rule("TY9", "spec", "Type outside the safe zone", "Type sits inside the platform safe zone.", scope="spec"),
    Rule("TY10", "spec", "Em dash in copy", "No em dashes in on-screen copy or voice lines.", scope="spec"),
    Rule("TY11", "vision", "Redundant label or annotation",
         "No label that states the obvious or repeats itself: no arrows or tags naming body parts, no product name "
         "or ingredient list stamped on a shot where it is not the point, no label shown twice."),
    Rule("TY12", "vision", "Caption style inconsistent", "Every caption in a film uses the same type system.", scope="sheet"),
    Rule("TY13", "spec", "Wrong language for the market", "Israel market films carry Hebrew on screen.", scope="spec"),
    Rule("ED1", "spec", "First screen too short", "The first line holds for at least 2.5 s.", scope="spec"),
    Rule("ED2", "frame", "Frozen picture", "No frozen run over 1.2 s, and the film does not end on a held frozen frame.",
         scope="video"),
    Rule("ED3", "frame", "Dead air", "No silent gap over 0.6 s once the voice has started, and no silent tail.",
         scope="video"),
    Rule("ED4", "frame+vision", "Letterbox or banded layout",
         "The picture fills the frame: no flat colour bands above or below the footage."),
    Rule("RE1", "vision", "Staged or unreal setting",
         "Settings look like a real lived-in home or place: not monochrome beige, not showroom-sterile, not AI-glossy."),
    Rule("RE2", "vision", "Person continuity broken",
         "The same character keeps the same face across shots, and a testimonial matches the person shown (age, look).",
         scope="sheet"),
    Rule("RE3", "vision", "Anatomy wrong", "Hands, arms and bodies are anatomically right: one person's hand on their own arm."),
)

BY_ID = {r.id: r for r in RULES}
VISION_FRAME_RULES = tuple(r for r in RULES if "vision" in r.layer and r.scope == "frame")

DECISIONS = ("hook", "script", "voice", "music", "sound", "scene", "casting", "composition", "effects", "pacing",
             "concept", "format")
