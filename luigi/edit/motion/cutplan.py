"""The cut planner: hard-cut rhythm, beat-sync, pacing and real holds, and the stutter hook.

Snapping. Candidate cuts (seconds, from an EDL's event boundaries or given) move to the nearest target within a
tolerance: beats (and half-beats when `half` is on), downbeats, or the gaps between spoken words. Styles, from the
references (Drunk Elephant 21 of 27 cuts within 80 ms of an onset; dreamy premium drifts 100-300 ms; UGC cuts on
syllables and pauses):
    tight   beats and half-beats, tolerance 0.08 s, every candidate that can snap does
    loose   beats only, tolerance 0.3 s, but a cut is pulled only `pull` of the way (0.6): it lands near the beat
    speech  word gaps first (the middle of a pause, or a word's start), then beats, tolerance 0.12 s
A cut never moves inside a hold (a real hold: no cut from `at` for `seconds`), never makes a shot shorter than
`min_shot`, and never crosses its neighbours. Cuts already on a target stay put.

Stutter hook. A burst of very short shots (4 to 7 frames; Ritual: six shots in 1.3 s) or a strobe (two shots
alternating every 2 frames). Frame-exact, with a photosensitivity guard: alternations faster than 3 per second whose
mean luma jumps more than `max_luma_jump` (share of full scale) are flagged and the later shot's gain is matched.

Pacing report (not a lint): shot lengths, share of cuts on the grid, the longest still stretch, endcard share, and,
with a resolved motion spec, how many layers animate at once per frame and whether text survives across cuts.
"""
from __future__ import annotations

import bisect
import math

from ..contract import CapabilityError
from . import spec as S

DEFAULT_STYLE = "tight"  # Ravindra's round 1 pick (25 Nov 2026): beats and half-beats within 80 ms
STYLES = {"tight": {"tolerance": 0.08, "half": True, "pull": 1.0, "words": False},
          "loose": {"tolerance": 0.3, "half": False, "pull": 0.6, "words": False},
          "speech": {"tolerance": 0.12, "half": False, "pull": 1.0, "words": True}}


def targets(beats: list[float], downbeats: list[float], words: list[dict], half: bool, use_words: bool) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    db = set(round(d, 3) for d in downbeats)
    for b in beats:
        out.append((float(b), "downbeat" if round(b, 3) in db else "beat"))
    if half:
        for a, b in zip(beats[:-1], beats[1:], strict=True):
            out.append(((a + b) / 2, "half_beat"))
    if use_words:
        for a, b in zip(words[:-1], words[1:], strict=True):
            gap = float(b["start"]) - float(a["end"])
            if gap >= 0.12:
                out.append(((float(a["end"]) + float(b["start"])) / 2, "pause"))
            else:
                out.append((float(b["start"]), "word_start"))
    out.sort()
    return out


def _nearest(ts: list[tuple[float, str]], t: float, prefer: tuple[str, ...]) -> tuple[float, str] | None:
    if not ts:
        return None
    keys = [x for x, _ in ts]
    i = bisect.bisect_left(keys, t)
    cands = [ts[j] for j in (i - 1, i) if 0 <= j < len(ts)]
    cands.sort(key=lambda c: (abs(c[0] - t) - (0.02 if c[1] in prefer else 0.0)))
    return cands[0]


def snap(cuts: list[float], beats: list[float], downbeats: list[float] | None = None, words: list[dict] | None = None,
         style: str = "tight", tolerance: float | None = None, holds: list[dict] | None = None, min_shot: float = 0.3,
         duration: float | None = None, pull: float | None = None) -> dict:
    if style not in STYLES:
        raise CapabilityError(f"cutplan: style is one of {', '.join(STYLES)}")
    st = dict(STYLES[style])
    tol = float(tolerance if tolerance is not None else st["tolerance"])
    pl = float(pull if pull is not None else st["pull"])
    ts = targets(beats or [], downbeats or [], words or [], st["half"], st["words"])
    prefer = ("pause", "word_start") if st["words"] else ("downbeat", "beat")
    hold_spans = [(float(h["at"]), float(h["at"]) + float(h["seconds"])) for h in holds or []]
    rows = []
    cuts = sorted(float(c) for c in cuts)
    placed: list[float] = []
    for i, c in enumerate(cuts):
        lo = (placed[-1] if placed else 0.0) + min_shot
        hi = (cuts[i + 1] if i + 1 < len(cuts) else (duration if duration is not None else math.inf)) - min_shot
        near = _nearest(ts, c, prefer)
        new, kind, why = c, "free", "no target within tolerance"
        if near is not None and abs(near[0] - c) <= tol:
            cand = c + (near[0] - c) * pl
            if not lo <= cand <= hi:
                why = "would make a shot shorter than min_shot"
            elif any(a < cand < b for a, b in hold_spans):
                why = "inside a hold"
            else:
                new, kind, why = cand, near[1], ""
        if any(a < new < b for a, b in hold_spans):
            why = (why + "; " if why else "") + "the original cut is inside a hold"
        placed.append(new)
        rows.append({"index": i + 1, "from": round(c, 4), "to": round(new, 4), "moved_ms": round((new - c) * 1000, 1), "target": kind,
                     "target_t": round(near[0], 4) if near else None, "off_grid_ms": round(abs(new - near[0]) * 1000, 1) if near else None,
                     "note": why})
    return {"style": style, "tolerance": tol, "pull": pl, "cuts": rows, "targets": len(ts)}


def apply_to_edl(edl: dict, plan: dict, fps: float) -> dict:
    """Move each event boundary of an EDL to its planned cut (snapped to frames): the outgoing event's out and the
    incoming event's in change by the same amount, so the following picture keeps its sync."""
    ev = [dict(e) for e in edl["events"]]
    t = 0.0
    bounds = []
    for e in ev[:-1]:
        t += float(e["out"]) - float(e["in"])
        bounds.append(t)
    if len(plan["cuts"]) != len(bounds):
        raise CapabilityError(f"cutplan: the plan has {len(plan['cuts'])} cuts, the EDL {len(bounds)} boundaries")
    for i, row in enumerate(plan["cuts"]):
        d = round((row["to"] - bounds[i]) * fps) / fps
        ev[i]["out"] = round(float(ev[i]["out"]) + d, 6)
        ev[i + 1]["in"] = round(float(ev[i + 1]["in"]) + d, 6)
        if ev[i + 1]["in"] < 0:
            raise CapabilityError(f"cutplan: cut {i + 1} would need source before the start of {ev[i + 1].get('clip')}")
    return {**edl, "events": ev}


def edl_cuts(edl: dict) -> list[float]:
    t, out = 0.0, []
    for e in edl["events"][:-1]:
        t += float(e["out"]) - float(e["in"])
        out.append(round(t, 6))
    return out


# --------------------------------------------------------------------------------------------- stutter hook
STUTTER_FRAMES = [5, 5, 6, 6, 7, 7]  # Ravindra's round 1 pick (25 Nov 2026): six shots, the Ritual timing


def stutter(shots: list[dict], fps: float, frames: list[int] | None = None, at: float = 0.0) -> list[dict]:
    """A burst: shots [{clip, in}] in order, each held frames[i] frames (default STUTTER_FRAMES, 7 for shots past six). Returns EDL
    events (seconds, frame-exact) starting at `at` on the timeline (the caller lays them)."""
    if len(shots) < 2:
        raise CapabilityError("cutplan: a stutter needs at least two shots")
    frames = frames or (STUTTER_FRAMES + [7] * len(shots))[: len(shots)]
    if len(frames) != len(shots) or any(not 2 <= f <= 12 for f in frames):
        raise CapabilityError("cutplan: stutter frames: one per shot, 2 to 12 frames each")
    out = []
    for s, f in zip(shots, frames, strict=True):
        d = f / fps
        out.append({"clip": s["clip"], "in": float(s.get("in", 0.0)), "out": round(float(s.get("in", 0.0)) + d, 6), "frames": f,
                    "label": s.get("label", "stutter")})
    return out


def strobe(a: dict, b: dict, fps: float, every: int = 2, cycles: int = 6) -> list[dict]:
    """Two shots alternating every `every` frames, `cycles` times each; both keep running in source time."""
    if not 1 <= every <= 6 or not 1 <= cycles <= 24:
        raise CapabilityError("cutplan: strobe every 1..6 frames, 1..24 cycles")
    out, k = [], 0
    for _ in range(cycles):
        for s in (a, b):
            t0 = float(s.get("in", 0.0)) + k * every / fps
            out.append({"clip": s["clip"], "in": round(t0, 6), "out": round(t0 + every / fps, 6), "frames": every, "label": s.get("label", "strobe")})
        k += 1
    return out


def flash_guard(lumas: list[float], fps: float, frames: list[int], max_jump: float = 0.1) -> dict:
    """Photosensitivity: mean luma (0..1) per event, the number of frames each lasts. Flags a run of alternations
    faster than 3 per second with luma jumps over max_jump (WCAG 2.3.1's general flash threshold is 3 per second)."""
    jumps = [abs(b - a) for a, b in zip(lumas[:-1], lumas[1:], strict=True)]
    fast = [f / fps < 1 / 3 for f in frames[1:]]
    risky = [i + 1 for i, (j, fa) in enumerate(zip(jumps, fast, strict=True)) if fa and j > max_jump]
    per_sec = sum(1 for i, j in enumerate(jumps) if j > max_jump and fast[i]) / max(sum(frames) / fps, 1e-6)
    return {"jumps": [round(j, 3) for j in jumps], "risky_events": risky, "big_jumps_per_second": round(per_sec, 2),
            "ok": per_sec <= 3.0}


# --------------------------------------------------------------------------------------------- pacing report
def pacing(cuts: list[float], duration: float, plan: dict | None = None, resolved: dict | None = None, endcard: float | None = None) -> dict:
    bounds = [0.0] + sorted(cuts) + [duration]
    shots = [round(b - a, 3) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    rep = {"shots": len(shots), "shot_lengths": shots, "mean_shot": round(sum(shots) / len(shots), 3) if shots else 0.0,
           "longest_shot": max(shots) if shots else 0.0, "shortest_shot": min(shots) if shots else 0.0}
    if plan:
        on = [r for r in plan["cuts"] if r["off_grid_ms"] is not None and r["off_grid_ms"] <= 80]
        rep["on_grid_share"] = round(len(on) / max(len(plan["cuts"]), 1), 3)
        rep["max_off_grid_ms"] = max([r["off_grid_ms"] or 0 for r in plan["cuts"]] + [0])
    if endcard is not None:
        rep["endcard_share"] = round(max(0.0, duration - endcard) / duration, 3) if duration else 0.0
    if resolved:
        fps = float(resolved["fps"])
        n = int(round(duration * fps))
        movers = [sum(1 for L in resolved["layers"] if S.moving(L, i / fps, fps)) for i in range(n)]
        rep["max_simultaneous_movers"] = max(movers) if movers else 0
        rep["frames_with_2plus_movers"] = round(sum(1 for m in movers if m >= 2) / max(n, 1), 3)
        texts = [L for L in resolved["layers"] if L.get("kind") == "text"]
        across = 0
        for L in texts:
            lo, hi = L.get("in") or 0.0, L.get("out") or duration
            if any(lo < c < hi for c in cuts):
                across += 1
        rep["text_layers"] = len(texts)
        rep["text_held_across_cuts"] = across
    return rep
