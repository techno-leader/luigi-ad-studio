"""The project document as the review page reads it: tracks of clips in seconds, transcript lines tied to the shot
under them, and which objects are protected. Pure functions over a `luigi.project/2` document; nothing is written."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import PurePath

TRACKS = (("text", "Text", "text-t"), ("captions", "Captions", "closed-captioning"), ("graphics", "Graphics", "sparkle"),
          ("broll", "B-roll", "image"), ("video", "Video", "film-strip"), ("voice", "Voice", "microphone"),
          ("music", "Music", "music-notes"), ("sfx", "Sound effects", "speaker-simple-high"))
DOC_TRACK = {"text": None, "captions": "T1", "graphics": "G1", "broll": "V2", "video": "V1", "voice": "A1", "music": "A2", "sfx": "A3"}
COLLECTIONS = ("items", "captions", "titles", "motion")


def fps_of(doc: dict) -> Fraction:
    return Fraction(doc["sequence"]["rate"])


def room_frames(doc: dict, it: dict) -> int | None:
    """How many timeline frames later this item could end before its source runs out (None when that is not known)."""
    a = (doc.get("assets") or {}).get(it.get("asset") or "")
    if not a or not isinstance(a.get("frames"), int) or "src" not in it:
        return None
    left = a["frames"] - int(it["src"]["out"])
    return max(0, int(Fraction(left) / Fraction(a.get("rate") or doc["sequence"]["rate"]) * fps_of(doc)))


def _rows(doc: dict, clips: dict, prot_tracks: set, prot_ids: set, pic, sec) -> list[dict]:
    """The rows of the timeline, top to bottom as an editor stacks them: text and captions, then every picture track
    from the highest down to V1, then every sound track from A1 down. The five roles Luigi fills by itself (V1, V2,
    A1 dialogue, A2 music, A3 effects) keep their names; any further V or A track the project holds gets a row too."""
    base = {k: {"id": k, "tid": DOC_TRACK[k] or "", "name": name, "icon": icon, "protected": DOC_TRACK[k] in prot_tracks, "clips": clips[k]} for k, name, icon in TRACKS}
    kinds = {t["id"]: t.get("kind") for t in doc.get("tracks", [])}
    extra: dict[str, list] = {}
    for iid, it in _order(doc.get("items", {})):
        if it["track"] not in ("V1", "V2"):
            extra.setdefault(it["track"], []).append((iid, it))

    def num(tid: str) -> int:
        d = "".join(ch for ch in tid if ch.isdigit())
        return int(d) if d else 0

    more_v = [{"id": f"v:{tid}", "tid": tid, "name": "Video", "icon": "film-strip", "protected": tid in prot_tracks,
               "clips": [pic(i, it, f"{tid}.{n}") for n, (i, it) in enumerate(items, 1)]}
              for tid, items in sorted(extra.items(), key=lambda kv: -num(kv[0])) if kinds.get(tid) == "video"]
    more_a = [{"id": f"a:{tid}", "tid": tid, "name": "Audio", "icon": "waveform", "protected": tid in prot_tracks,
               "clips": [{"id": i, "kind": "audio", "a": sec(it["tl"]["in"]), "b": sec(it["tl"]["out"]), "label": (it.get("label") or "").strip() or "Audio",
                          "protected": i in prot_ids} for i, it in items]}
              for tid, items in sorted(extra.items(), key=lambda kv: num(kv[0])) if kinds.get(tid) == "audio"]
    return [base["text"], base["captions"], base["graphics"], *more_v, base["broll"], base["video"], base["voice"], base["music"], base["sfx"], *more_a]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def find(doc: dict, oid: str) -> dict | None:
    for coll in COLLECTIONS:
        if oid in doc.get(coll, {}):
            return doc[coll][oid]
    return None


def _stem(name: str, n: int = 28) -> str:
    s = PurePath(name or "").stem
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _order(d: dict) -> list[tuple[str, dict]]:
    return sorted(d.items(), key=lambda kv: (kv[1]["tl"]["in"], kv[0]))


def build(doc: dict) -> dict:
    fps = fps_of(doc)

    def sec(frames: int) -> float:
        return round(float(Fraction(frames) / fps), 4)

    prot_ids, prot_tracks = set(), set()
    for c in doc.get("constraints", {}).values():
        t = c.get("target") or {}
        if t.get("id"):
            prot_ids.add(t["id"])
        if t.get("track"):
            prot_tracks.add(t["track"])
    assets = doc.get("assets", {})
    v1 = [(i, it) for i, it in _order(doc.get("items", {})) if it["track"] == "V1"]
    v2 = [(i, it) for i, it in _order(doc.get("items", {})) if it["track"] == "V2"]
    shot_no = {iid: n for n, (iid, _) in enumerate(v1, 1)}

    def pic(iid: str, it: dict, n: str) -> dict:
        a = assets.get(it["asset"], {})
        return {"id": iid, "kind": "video", "a": sec(it["tl"]["in"]), "b": sec(it["tl"]["out"]), "n": n, "label": (it.get("label") or "").strip(),
                "source": _stem(a.get("name", "")), "asset": it["asset"], "frame": int(it["src"]["in"]), "protected": iid in prot_ids,
                "src": {"in": it["src"]["in"], "out": it["src"]["out"]}, "tl": dict(it["tl"]),
                "room": None if (left := room_frames(doc, it)) is None else round(float(Fraction(left) / fps_of(doc)), 3)}

    clips: dict[str, list[dict]] = {k: [] for k, _, _ in TRACKS}
    clips["video"] = [pic(i, it, str(shot_no[i])) for i, it in v1]
    clips["broll"] = [pic(i, it, f"B{n}") for n, (i, it) in enumerate(v2, 1)]
    clips["voice"] = [{"id": i, "kind": "audio", "a": sec(it["tl"]["in"]), "b": sec(it["tl"]["out"]), "label": f"Voice, shot {shot_no[i]}",
                       "protected": i in prot_ids} for i, it in v1 if (it.get("audio") or {}).get("from") not in ("none", None)]
    for cid, c in _order(doc.get("captions", {})):
        clips["captions"].append({"id": cid, "kind": "caption", "a": sec(c["tl"]["in"]), "b": sec(c["tl"]["out"]), "text": c["text"],
                                  "protected": cid in prot_ids})
    for tid, t in _order(doc.get("titles", {})):
        clips["text"].append({"id": tid, "kind": "title", "a": sec(t["tl"]["in"]), "b": sec(t["tl"]["out"]), "text": t["text"],
                              "role": t.get("role", "other"), "protected": tid in prot_ids})
    for mid, m in _order(doc.get("motion", {})):
        clips["graphics"].append({"id": mid, "kind": "graphic", "a": sec(m["tl"]["in"]), "b": sec(m["tl"]["out"]),
                                  "text": m.get("label") or m.get("cap") or "Graphic", "protected": mid in prot_ids})
    sound = doc.get("sound") or {}
    dur = sec(doc["sequence"]["duration"])
    music = sound.get("music")
    if music:
        ar = int(doc["sequence"].get("audio_rate", 48000))
        clips["music"].append({"id": "music", "kind": "audio", "a": round(max(0.0, -(music.get("start_sample") or 0) / ar), 4), "b": dur,
                               "label": _stem(assets.get(music.get("asset"), {}).get("name", "Music")), "gain_db": float(music.get("gain_db") or 0.0),
                               "protected": False})
    for s in sound.get("sfx") or []:
        ar = int(doc["sequence"].get("audio_rate", 48000))
        a = round(s["at_sample"] / ar, 4)
        clips["sfx"].append({"id": s["id"], "kind": "sfx", "a": a, "b": round(min(dur, a + 0.5), 4), "text": s.get("label") or s.get("kind") or "Sound",
                             "protected": False})

    lines = []
    for cid, c in _order(doc.get("captions", {})):
        under = next(((i, it) for i, it in v1 if it["tl"]["in"] <= c["tl"]["in"] < it["tl"]["out"]), None)
        lines.append({"id": cid, "a": sec(c["tl"]["in"]), "b": sec(c["tl"]["out"]), "text": c["text"], "edited": bool(c.get("edited")),
                      "words": [{"w": w["w"], "a": sec(w["in"]), "b": sec(w["out"])} for w in c.get("words", [])],
                      "item": under[0] if under else None, "shot": shot_no.get(under[0]) if under else None,
                      "source": _stem(assets.get(under[1]["asset"], {}).get("name", "")) if under else ""})
    return {"fps": float(fps), "rate": doc["sequence"]["rate"], "frames": int(doc["sequence"]["duration"]), "duration": dur,
            "aspects": [d["aspect"] for d in doc.get("deliverables", [])],
            "tracks": _rows(doc, clips, prot_tracks, prot_ids, pic, sec),
            "caption_preset": (doc.get("brief") or {}).get("caption_preset") or "",
            "lines": lines, "has_music": bool(music), "music_gain_db": float(music.get("gain_db") or 0.0) if music else None}
