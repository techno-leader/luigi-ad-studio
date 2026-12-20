"""Which moves, speed changes and transitions go to Premiere as its own keys, speed and transitions (B7.3).

`plan` decides per element and aspect, from the mapping table (`adobe/mapping.json`) and the recorded capability
tables: an element is native when every row its effects rely on is a pass on one recorded Premiere table, else it
falls back to a rendered clip and says which rows are missing. Some combinations are never native (the mapping's
rendered entries): keys on a clip with a speed change, and a move that shows past the edge of the conformed frame. A
transition next to a clip that fell back is rendered too (a rendered clip has no handles to dissolve into).

Eases: a move is written as bezier keys only in the shape xml.keyframes.bezier proves (mapping.json's
move.ease.bezier `proven`: today Scale, one stretch, out_cubic, on a clip whose fit is 100) and only when that row is a
pass; everything else is baked into linear keys on the frame grid within the mapping's tolerance (`moves.bake`).
Position is never bezier: its handles in the XML are spatial. Linear stretches need no handles either way.

Speed: a constant speed is native only at a speed with its own probe row (mapping.json's speed.constant `speeds`), and
only when that row passes; any other speed is a rendered clip. So is a sped clip whose first source frame the XML
cannot write exactly: its in point is a whole frame of its speed-scaled time, so the source frame divided by the speed
must be whole (at 2 and at 0.4, an even frame; at 0.5, any). A part-frame start would put
Premiere's picture a fraction of a frame from the master's on some frames. Also rendered: a sped clip with no known
first frame, a sped shot with dialogue, and a transition beside a sped clip (deliver refuses the last two already).

`params` turns a native move into the FCP7 writer's parameters for one sequence: scale as the clip's fit times the
move's percent, position in the XML's center encoding, rotation in its direction, keys at frames of the file.
"""
from __future__ import annotations

from . import fcp7 as X
from . import moves as MV
from .adobe import mapping as MAP

PROP_EFFECT = {"scale": "move.scale", "position": "move.position", "rotation": "move.rotation", "opacity": "move.opacity"}


def _unproven(rows: list[str], folder) -> list[str]:
    from .e1 import unproven_rows

    return unproven_rows(rows, folder)


def in_proven_shape(p: str, ks: list, proven: dict) -> bool:
    """Whether a property's keys are the shape xml.keyframes.bezier tests (its property, stretches and eases)."""
    from ..edit.motion import eases as EA

    es = [e for (_f, _v, e) in ks[1:]]
    allowed = [EA.canonical(x) for x in proven["eases"]]
    return p in proven["properties"] and 0 < len(es) <= proven["stretches"] and all(MV.is_bezier(e) and e in allowed for e in es)


def ease_route(tracks: dict, proven: dict | None) -> dict[str, str]:
    """Per property: "linear" (every stretch linear), "bezier" (in the proven shape, written with handles; `proven`
    is mapping.json's move.ease.bezier `proven`, None when its row is not a pass) or "baked"."""
    out = {}
    for p, ks in tracks.items():
        es = [e for (_f, _v, e) in ks[1:]]
        lin = all(MV.is_bezier(e) and list(e["p"]) == [0.0, 0.0, 1.0, 1.0] for e in es)
        if lin:
            out[p] = "linear"
        elif p != "position" and proven is not None and in_proven_shape(p, ks, proven):
            out[p] = "bezier"
        else:
            out[p] = "baked"
    return out


def plan(edl: dict, aspect: str, w: int, h: int, fps: float, folder=None, doc: dict | None = None) -> dict[str, dict]:
    """{element id: plan} for every event, cutaway and transition with a B7.3 feature in this aspect."""
    m = doc or MAP.load()
    bez = MAP.bezier_proven(m) if not _unproven(MAP.rows(["move.ease.bezier"], m), folder) else None
    out: dict[str, dict] = {}
    for kind, items in (("shot", edl["events"]), ("cutaway", edl["cutaways"])):
        for e in items:
            if not (e.get("move") or e.get("speed")):
                continue
            eid = e.get("id") or (f"shot-{e['i'] + 1}" if kind == "shot" else f"cutaway-{e['j'] + 1}")
            effects = [PROP_EFFECT[p] for p in MV.PROPS if p in (e.get("move") or {})] + (["speed.constant"] if e.get("speed") else [])
            pl = {"id": eid, "kind": kind, "effects": effects, "native": True, "why": None, "relies_on": MAP.rows(effects, m)}
            if e.get("move"):
                pl["ease"] = ease_route(e["move"], bez)
                if "move.ease.bezier" not in effects and "bezier" in pl["ease"].values():
                    pl["relies_on"] = pl["relies_on"] + [r for r in MAP.rows(["move.ease.bezier"], m) if r not in pl["relies_on"]]
            if e.get("speed"):
                row = MAP.speed_row(e["speed"], m)
                if row:
                    pl["relies_on"] = pl["relies_on"] + [row]
            if e.get("move") and e.get("speed"):
                pl.update(native=False, why=MAP.effect("move.with_speed", m)["what"])
            elif e.get("speed") and not MAP.speed_row(e["speed"], m):
                proven = ", ".join(sorted(m["effects"]["speed.constant"]["speeds"], key=float))
                pl.update(native=False, why=f"speed {e['speed']:g} has no probe row: a constant speed is written natively only at a speed one proves "
                                            f"(rows exist for {proven}; luigi premiere capabilities)")
            elif e.get("speed") and e.get("audio"):
                pl.update(native=False, why="a speed change on a shot with dialogue: speech at another speed is not offered")
            elif e.get("speed") and not isinstance(e.get("in_f"), int):
                pl.update(native=False, why="the clip's first source frame is not known, so its in point at this speed cannot be written exactly")
            elif e.get("speed") and X.speed_error(e["in_f"], e["speed"]) > 1e-6:
                err = X.speed_error(e["in_f"], e["speed"])
                pl.update(native=False, why=f"at speed {e['speed']:g} source frame {e['in_f']} is not a whole frame of the clip's scaled time, so the XML "
                                            f"would start it {err:g} source frames off (a sped clip's in point is a whole frame of its scaled time)")
            elif e.get("move"):
                f = MV.covered(e["move"], e["dur_f"], w, h, fps)
                if f is not None:
                    pl.update(native=False, why=f"{MAP.effect('move.outside_frame', m)['what']} (first at frame {f} of the clip)")
            if pl["native"]:
                miss = _unproven(pl["relies_on"], folder)
                if miss:
                    pl.update(native=False, why=f"no recorded Premiere proves {', '.join(miss)} (luigi premiere capabilities)")
            out[eid] = pl
    evs = edl["events"]
    for k, e in enumerate(evs):
        t = e.get("transition")
        if not t:
            continue
        a, b = evs[k - 1], e
        ids = [x.get("id") or f"shot-{x['i'] + 1}" for x in (a, b)]
        tid = f"transition-{ids[1]}"
        half = t["frames"] // 2
        pl = {"id": tid, "kind": "transition", "effects": [t["effect"]], "native": True, "why": None, "relies_on": MAP.rows([t["effect"]], m),
              "cut": e["tl_f"], "frames": t["frames"], "between": ids, "tl": {"in": e["tl_f"] - half, "out": e["tl_f"] + half}}
        beside = [i for i in ids if i in out and not out[i]["native"]]
        sped = [x.get("id") or f"shot-{x['i'] + 1}" for x in (a, b) if x.get("speed")]
        if beside:
            pl.update(native=False, why=f"the clip beside it is rendered ({', '.join(beside)}): a rendered clip has no handles to make a transition with")
        elif sped:
            pl.update(native=False, why=f"a speed change beside it ({', '.join(sped)}): its handles would count the clip's scaled frames, which the master "
                                        "does not draw")
        else:
            miss = _unproven(pl["relies_on"], folder)
            if miss:
                pl.update(native=False, why=f"no recorded Premiere proves {', '.join(miss)} (luigi premiere capabilities)")
        out[tid] = pl
    # a rendered transition trims the clips either side by half its length in their source frames; a sped clip would
    # need that half times its speed, which may not land on a whole scaled frame: such a clip is rendered too
    for tid, pl in list(out.items()):
        if pl["kind"] != "transition" or pl["native"]:
            continue
        for i in pl["between"]:
            c = out.get(i)
            if c is not None and c["native"] and "speed.constant" in c["effects"]:
                c.update(native=False, why=f"a rendered transition beside it ({tid}) trims it by source frames, which a clip at a speed cannot be "
                                           "trimmed by exactly")
    return out


def _center(pos, enc: dict) -> tuple[float, float]:
    k = 2.0 if enc["unit"] == "half_frame" else 1.0
    return ((pos[0] - 0.5) * k, (pos[1] - 0.5) * k * (1.0 if enc["y_down"] else -1.0))


def _encode(prop: str, v, fit: float, m: dict):
    if prop == "scale":
        return v * fit / 100.0
    if prop == "position":
        return _center(v, m["xml"]["position"])
    if prop == "rotation":
        return v if m["xml"]["rotation"]["clockwise"] else -v
    return v


def _delta(prop: str, d, fit: float, m: dict):
    """A handle's value change in the written units (a change, so position's offset does not apply)."""
    if prop == "scale":
        return d * fit / 100.0
    if prop == "rotation":
        return d if m["xml"]["rotation"]["clockwise"] else -d
    return d


def params(tracks: dict, route: dict, src_in: int, fit: float, fps: float, size: tuple[int, int], doc: dict | None = None) -> tuple[dict, X.Param | None, dict]:
    """(motion params for fcp7.Clip.motion, opacity Param or None, what was written per property) for a native move
    on one sequence. `fit`: the clip's Scale with no move (the cover fit on an original, 100 on a conformed copy)."""
    m = doc or MAP.load()
    motion: dict = {}
    opacity = None
    written: dict = {}
    for p, ks in tracks.items():
        r = route[p]
        if len(ks) == 1:  # a static value: no keys
            par = X.Param(_encode(p, ks[0][1], fit, m))
            written[p] = {"keys": 0, "form": "static"}
        elif r == "bezier" and fit != MAP.bezier_proven(m)["fit"]:  # the handles are proven at that fit only: bake on this sequence
            baked = MV.bake(p, ks, fps, m["bake_tolerance"], size)
            keys = [(src_in + f, _encode(p, v, fit, m), None, None) for f, v in baked]
            par = X.Param(keys[0][1], keys)
            written[p] = {"keys": len(keys), "form": "baked", "furthest": round(MV.bake_error(p, ks, baked, fps, size), 4),
                          "why": f"bezier keys are proven on a clip whose fit is {MAP.bezier_proven(m)['fit']:g}; this clip's fit is {fit:g}"}
        elif r == "bezier":
            keys = []
            for n, (f, v, _e) in enumerate(ks):
                hin = hout = None
                if n > 0:
                    f0, v0, _e0 = ks[n - 1]
                    _o, (dt, dv) = MV.handles(ks[n][2], f0, f, v0, v)
                    hin = (dt, _delta(p, dv, fit, m))
                if n + 1 < len(ks):
                    f1, v1, e1 = ks[n + 1]
                    (dt, dv), _i = MV.handles(e1, f, f1, v, v1)
                    hout = (dt, _delta(p, dv, fit, m))
                keys.append((src_in + f, _encode(p, v, fit, m), hin, hout))
            par = X.Param(keys[0][1], keys)
            written[p] = {"keys": len(keys), "form": "bezier"}
        else:
            baked = [(f, v) for f, v, _e in ks] if r == "linear" else MV.bake(p, ks, fps, m["bake_tolerance"], size)
            keys = [(src_in + f, _encode(p, v, fit, m), None, None) for f, v in baked]
            par = X.Param(keys[0][1], keys)
            written[p] = {"keys": len(keys), "form": r}
            if r == "baked":
                written[p]["furthest"] = round(MV.bake_error(p, ks, baked, fps, size), 4)
        if p == "opacity":
            opacity = par
        else:
            motion["center" if p == "position" else p] = par
    return motion, opacity, written
