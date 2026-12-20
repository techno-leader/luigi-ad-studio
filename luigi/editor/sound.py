"""B6.5 The sound plan: per beat, what is heard and why, before any mix exists.

Earlier Luigi's rule, kept: sound is designed, not dropped in. For a footage-led cut every layer comes from the
project's own footage or the engine's own small set of accents; nothing is generated here (generating effects or music
is paid and goes through the plan's "media to generate" list and the spend limit).

    voice       the speaker's line, cleaned and levelled: the reference everything else is set against
    room tone   one bed per location, made from the quiet between that recording's words, crossfaded at each change
    b-roll      a cutaway's own production sound (a pump, a rub, a pour) under the voice, when it has one and nobody
                is talking in it
    accent      a soft tick where a title enters
    bed         the project's music, ducked under the voice; with no music in the project there is no bed

`plan` returns the readable plan (rows per beat) and the design the project stores; `ops` turns it into operations.
A person changes it with `changes`: {"room_tone": {"on", "under_voice_lu"}, "foley": {...}, "type_accent": {...},
"bed": {"duck_db", "lufs"}, "cut_whoosh": bool, "off": {"foley": [beat ids], "accent": [beat ids]}}.
"""
from __future__ import annotations

import copy

from ..project import sounddesign as SD
from ..project.timebase import AUDIO_RATE, Rate
from . import observe

FOLEY_MIN_SHARE, FOLEY_MIN_DB = 0.15, -50.0     # a cutaway has "a sound of its own" when this share of it is above -45 dB and its median is over this
CHANGE_KEYS = ("room_tone", "foley", "type_accent", "bed", "cut_whoosh", "off")


def clean_changes(changes: dict | None) -> dict:
    """Only the keys a sound change may carry, in the shapes the plan reads."""
    out: dict = {}
    for k, v in (changes or {}).items():
        if k in ("room_tone", "foley", "type_accent", "bed") and isinstance(v, dict):
            out[k] = {a: b for a, b in v.items() if a in SD.DEFAULT[k] and isinstance(b, bool | int | float | str)}
        elif k == "cut_whoosh":
            out[k] = bool(v)
        elif k == "off" and isinstance(v, dict):
            out[k] = {a: sorted({str(x) for x in b}) for a, b in v.items() if a in ("foley", "accent") and isinstance(b, list)}
    return out


def cutaway_sound(mat: dict, asset: str, t0: float, t1: float) -> dict:
    """Whether a stretch of b-roll has a sound of its own worth hearing: measured, and with nobody talking in it."""
    obs = (mat.get("observe", {}).get(asset) or {}).get("obs")
    win = observe.window(obs, t0, t1)
    words = (mat.get("transcript", {}).get(asset) or {}).get("words", [])
    spoken = sum(1 for w in words if t0 <= float(w["start"]) < t1 and
                 observe.window(obs, max(0.0, float(w["start"]) - 0.5), float(w["end"]) + 0.5).get("level_db", -20) >= -42)
    if not win.get("measured") or "level_db" not in win:
        return {"use": False, "why": "its sound was not measured (no sound track, or not analysed)"}
    if spoken:
        return {"use": False, "why": f"someone is talking in it ({spoken} word(s)): it would fight the line", "level_db": win["level_db"]}
    if win.get("sound_share", 0.0) < FOLEY_MIN_SHARE or win["level_db"] < FOLEY_MIN_DB:
        return {"use": False, "why": "it is silent", "level_db": win["level_db"], "sound_share": win.get("sound_share")}
    return {"use": True, "why": "what the camera recorded while it was shot", "level_db": win["level_db"], "sound_share": win.get("sound_share")}


def beat_seconds(b: dict, doc: dict) -> float:
    ar = Rate.parse((doc["assets"].get(b.get("asset")) or {}).get("rate") or doc["sequence"]["rate"])
    return float(ar.seconds(int(b["src"]["out"]) - int(b["src"]["in"])))


def plan(bp: dict, doc: dict, mat: dict, changes: dict | None = None) -> dict:
    """{design, rows, sfx, cutaway_audio, summary}: the sound plan for a blueprint. `rows` is what a person reads."""
    ch = clean_changes(changes if changes is not None else (bp.get("sound") or {}).get("changes"))
    d = SD.normalise({k: v for k, v in ch.items() if k != "off"})
    off = {k: set(v) for k, v in (ch.get("off") or {}).items()}
    music = (bp.get("sound") or {}).get("music")
    has_music = music in doc["assets"]
    beats = bp.get("beats") or []
    rows, sfx, cut_audio = [], [], {}
    at = 0.0
    def short(name) -> str:                            # a phone's file name can be forty characters; the plan is read by a person
        name = str(name or "the footage")
        stem, dot, ext = name.rpartition(".")
        return name if len(name) <= 26 else f"{(stem or name)[:18]}…{dot}{ext}" if dot else name[:24] + "…"
    names = {b["id"]: short((doc["assets"].get(b.get("asset")) or {}).get("name") or b.get("asset")) for b in beats}
    for i, b in enumerate(beats):
        n = beat_seconds(b, doc)
        heard = [{"layer": "voice", "what": f"The speaker's own line from {names[b['id']]}, cleaned (rumble cut, gentle compression)",
                  "level": "the reference: everything else is set against it", "why": "the words are the ad", "on": True}]
        change_here = i > 0 and beats[i - 1].get("asset") != b.get("asset")
        if d["room_tone"]["on"]:
            heard.append({"layer": "room_tone", "what": f"Room tone matched to the room in {names[b['id']]} (its own noise, taken from the quiet between the words)",
                          "level": f"{d['room_tone']['under_voice_lu']:g} dB under the voice",
                          "why": ("crossfades from the last location's tone, so the background does not jump at this cut" if change_here
                                  else "keeps the background steady across the cuts inside this recording"), "on": True})
        c = b.get("cutaway")
        if c:
            t0 = float(c["src_in_s"])
            cs = cutaway_sound(mat, c["asset"], t0, t0 + float(c["seconds"]))
            on = bool(cs["use"] and d["foley"]["on"] and b["id"] not in off.get("foley", set()))
            cut_audio[b["id"]] = on
            cname = short((doc["assets"].get(c["asset"]) or {}).get("name") or c["asset"])
            heard.append({"layer": "foley", "what": f"The b-roll's own sound ({cname})", "level": f"{d['foley']['under_voice_lu']:g} dB under the voice, peak-normalised first",
                          "why": cs["why"] if cs["use"] else f"left out: {cs['why']}", "on": on, "can_change": bool(cs["use"]),
                          "at_s": round(at + float(c.get("offset_s", 0.0)), 2)})
        for t in bp.get("titles") or []:
            if t.get("beat") != b["id"]:
                continue
            t_at = round(max(at, at + n - float(t.get("seconds", 2.5))), 3)
            on = bool(d["type_accent"]["on"] and b["id"] not in off.get("accent", set()))
            if on:
                sfx.append({"at_s": t_at, "kind": d["type_accent"]["kind"], "gain_db": d["type_accent"]["gain_db"], "label": f"type entrance: {str(t.get('text'))[:40]}",
                            "beat": b["id"]})
            heard.append({"layer": "accent", "what": f"A soft {d['type_accent']['kind']} as \"{str(t.get('text'))[:40]}\" comes on", "level": f"{d['type_accent']['gain_db']:g} dB",
                          "why": "type that arrives with a sound reads as placed, not pasted", "on": on, "can_change": True, "at_s": t_at})
        if has_music:
            heard.append({"layer": "bed", "what": f"Music ({short(doc['assets'][music].get('name') or music)})",
                          "level": f"dips {abs(d['bed']['duck_db']):g} dB under the voice, back up in the gaps", "why": "the bed carries the gaps and never competes with a word", "on": True})
        rows.append({"beat": b["id"], "role": b.get("role"), "at_s": round(at, 2), "to_s": round(at + n, 2), "heard": heard})
        at += n
    notes = []
    if not has_music:
        notes.append("No music in the project, so no bed: add a track to the project for one. Generating music is paid and is not done here.")
    if d["cut_whoosh"]:
        notes.append("A synthesised whoosh plays on every cut (switched on in this plan).")
    design = {**d, "beats": rows, "off": {k: sorted(v) for k, v in off.items()}, "notes": notes}
    layers = [n for n, k in (("room tone", d["room_tone"]["on"]), ("b-roll sound", any(cut_audio.values())), ("type accents", bool(sfx)), ("music bed", has_music)) if k]
    return {"design": design, "rows": rows, "sfx": sfx, "cutaway_audio": cut_audio, "notes": notes,
            "summary": "voice" + ("".join(f", {x}" for x in layers) if layers else " only")}


def ops(pl: dict, title_at: dict | None = None) -> list[dict]:
    """The operations that write the plan: the design, then each accent (at the frame its title really starts on, when
    the assembly knows it)."""
    out = [{"op": "sound.set_design", "design": copy.deepcopy(pl["design"])}]
    for s in pl["sfx"]:
        at = (title_at or {}).get(s.get("beat"), s["at_s"])
        out.append({"op": "sfx.add", "at_sample": int(round(float(at) * AUDIO_RATE)), "kind": s["kind"], "gain_db": float(s["gain_db"]), "label": s["label"]})
    return out
