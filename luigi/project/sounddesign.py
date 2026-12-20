"""The sound plan of a cut (B6.5), as the project stores it in `sound.design`, and how the render reads it.

Earlier Luigi's standing rule, kept: sound is designed, not dropped in. A room tone for each location, the sound of
each on-screen action, an accent for each type entrance, the bed ducked under the voice, every effect normalised before
it is mixed, loudness measured on the muxed master, stems delivered. A footage-led cut makes those layers from its own
footage (`luigi/edit/soundlayers.py`); nothing here generates a sound.

    design = {"version": 1,
              "bed": {"lufs": -22, "duck_db": -8, "max_below_lu": 12, "placeholder": false},
              "room_tone": {"on": true, "under_voice_lu": 22},
              "foley": {"on": true, "under_voice_lu": 12},       # the b-roll's own sound, for V2 shots whose audio is "self"
              "type_accent": {"on": true, "kind": "tick", "gain_db": -20},
              "cut_whoosh": false,                                # a synthesised whoosh on every cut (the mix's old default)
              "beats": [...]}                                     # the plan as a person reads it: per beat, what is heard and why

Levels are relative to the voice, which the mix sets to DIALOGUE_LUFS before the master gain.
"""
from __future__ import annotations

import copy

from .ops import asset_rate
from .schema import rate_of, timeline_order
from .timebase import seconds_float

DIALOGUE_LUFS = -18.0
FOOTAGE_LICENCE = "asset:client-footage"
DEFAULT = {"version": 1,
           "bed": {"lufs": -22.0, "duck_db": -8.0, "max_below_lu": 12.0, "placeholder": False},
           "room_tone": {"on": True, "under_voice_lu": 22.0},
           "foley": {"on": True, "under_voice_lu": 12.0},
           "type_accent": {"on": True, "kind": "tick", "gain_db": -20.0},
           "cut_whoosh": False, "beats": []}
LIMITS = {("bed", "lufs"): (-40.0, -12.0), ("bed", "duck_db"): (-24.0, 0.0), ("bed", "max_below_lu"): (6.0, 30.0),
          ("room_tone", "under_voice_lu"): (12.0, 40.0), ("foley", "under_voice_lu"): (6.0, 22.0), ("type_accent", "gain_db"): (-40.0, -9.0)}


def normalise(design: dict | None) -> dict:
    """The design with every missing value filled from DEFAULT and every level inside its limits."""
    out = copy.deepcopy(DEFAULT)
    for k, v in (design or {}).items():
        if isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k].update(v)
        else:
            out[k] = copy.deepcopy(v)
    for (grp, key), (lo, hi) in LIMITS.items():
        try:
            out[grp][key] = max(lo, min(hi, float(out[grp][key])))
        except (TypeError, ValueError):
            out[grp][key] = DEFAULT[grp][key]
    out["version"] = 1
    return out


def location_spans(doc: dict) -> list[dict]:
    """One span per run of V1 shots from the same source file (a location, as far as the footage can say): seconds."""
    r = rate_of(doc)
    out: list[dict] = []
    for iid, it in timeline_order(doc, "V1"):
        a, b = seconds_float(it["tl"]["in"], r), seconds_float(it["tl"]["out"], r)
        src = (it.get("audio") or {}).get("from", "self")
        aid = it["asset"] if src in ("self", "none") else src
        if out and out[-1]["asset"] == aid and abs(out[-1]["end"] - a) < 1e-6:
            out[-1]["end"] = b
            out[-1]["items"].append(iid)
        else:
            out.append({"asset": aid, "start": a, "end": b, "items": [iid], "label": (doc["assets"].get(aid) or {}).get("name") or aid})
    return out


def foley_pieces(doc: dict) -> list[dict]:
    """The cutaways whose own sound is in the plan: V2 shots with audio from "self"."""
    r = rate_of(doc)
    out = []
    for iid, it in timeline_order(doc, "V2"):
        if (it.get("audio") or {}).get("from") != "self":
            continue
        ar = asset_rate(doc, it["asset"])
        out.append({"item": iid, "asset": it["asset"], "src_in": seconds_float(it["src"]["in"], ar), "at": seconds_float(it["tl"]["in"], r),
                    "dur": seconds_float(it["tl"]["out"] - it["tl"]["in"], r), "label": it.get("label") or iid})
    return out


def sound_params(design: dict, has_music: bool, has_ambience: bool, has_product: bool) -> dict:
    """The `sound` capability's parameters for a designed mix (the sfx events are added by the caller)."""
    d = normalise(design)
    bed = d["bed"]
    p: dict = {"dialogue_lufs": DIALOGUE_LUFS, "music_lufs": bed["lufs"],
               "duck": {"db": bed["duck_db"], "max_below_lu": bed["max_below_lu"], "floor_lufs": -40.0, "product_db": -3.0}}
    if not has_music and not bed.get("placeholder"):
        p["bed"] = None                                # no music in the project means no music: never the synthesised placeholder
    lic = {}
    if has_ambience:
        p["ambience_lufs"] = DIALOGUE_LUFS - d["room_tone"]["under_voice_lu"]
        lic["ambience"] = FOOTAGE_LICENCE
    if has_product:
        p["product_lufs"] = DIALOGUE_LUFS - d["foley"]["under_voice_lu"]
        p["product_follow"] = "none"
        lic["product"] = FOOTAGE_LICENCE
    if lic:
        p["licences"] = lic
    if (design or {}).get("end_fade") is not None:       # the plan's own end fade (seconds after the last word; 0: none)
        p["tail_fade"] = max(0.0, min(2.0, float(design["end_fade"])))
    return p
