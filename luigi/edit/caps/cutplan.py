"""cutplan: where the cuts go. Hard-cut rhythm snapped to beats and word gaps, pacing and real holds, and the stutter
hook (a burst of 4 to 7 frame shots, or a 2-frame strobe), as an EDL that deliver plays and a preview render.

    run("cutplan", {"edl": "edl.json", "beats": "beats.json", "transcript": "words.json", "v1": a, "v2": b, "music": m},
        {"mode": "rhythm", "style": "tight", "holds": [{"at": 6.0, "seconds": 1.5}]})
    run("cutplan", {"v1": p1, "v2": p2, "v3": p3, "v4": p4, "v5": p5, "v6": p6, "overlay": "caption.mov"},
        {"mode": "stutter", "shots": [{"clip": "v1", "in": 0.4}, ...], "frames": [5, 5, 6, 6, 7, 7],
         "tail": {"clip": "v1", "in": 2.0, "dur": 1.6}})
    run("cutplan", {"v1": hero, "v2": crowd}, {"mode": "strobe", "strobe": {"a": {"clip": "v1"}, "b": {"clip": "v2"}, "every": 2, "cycles": 6}})
    run("cutplan", {"v1": a, "v2": b, "v3": c}, {"mode": "match", "shots": [{"clip": "v1", "in": 0.0, "out": 2.4}, ...]})

rhythm: candidate cuts are the EDL's event boundaries (or `candidates`, seconds); luigi.edit.motion.cutplan.snap moves
them to beats, half-beats or word gaps within the style's tolerance, keeping holds and min_shot; the snapped EDL is
written (in and out points moved together, frame-exact). The pacing report sits in plan.json. With clips given it
renders the before and after cuts side by side over the music, and draws timeline.png (beats, words, cuts).

stutter / strobe: frame-exact events; the flash guard measures the mean luma of each event and, when alternations
faster than 3 per second jump more than max_luma_jump, matches the later shot's gain to the earlier one (luma_match)
and notes it. `at` (an anchor) places the burst after a lead-in (`lead`: {clip, in}); `tail` holds a shot after it.
An `overlay` (a motion render with alpha, for example one caption that never moves) is laid over the whole render.

match (P8.2): the match-cut finder. For each shot it describes the last `window` seconds before `out` and the first
after `in` (luigi.edit.motion.match: spectral-residual subject blob, its velocity and growth, phase-correlation camera
motion) and scores every tail-to-head pair as a graphic, action or scale match; matches.json lists the best
candidates with the a_point/a_size/b_point/b_size the transition's match kind aligns, and match_sheet.jpg shows each
candidate's last and first frame with the subjects marked. Real whips in the shots (camera motion peaks) are listed
too, as frames to cut on.

Every cut is a hit point (hits.json) for sound later. Outputs: plan.json, edl.json, hits.json, preview.mp4 (when
clips are given), timeline.png (rhythm), strip.jpg. Metrics: cuts, moved, on-grid share, max off-grid ms, shot
lengths, flash guard.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ...media import ffmpeg
from ...safety import media_arg
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import cutplan as CP
from ..motion import match as MT
from ..motion import spec as S
from ..registry import register
from ..videoio import Layer, Writer, pick, strip
from .motion import context

CLIPS = tuple(f"v{i}" for i in range(1, 9))
MODES = ("rhythm", "stutter", "strobe", "match")


@register
class CutPlan(Capability):
    name = "cutplan"
    version = "1.1"
    summary = ("Cut planner: hard cuts snapped to beats and word gaps with pacing and real holds; stutter hook and strobe as frame-exact EDLs with a "
               "flash guard; match-cut finder (graphic, action and scale candidates, real whips)")
    inputs = ()
    optional = ("edl", "beats", "transcript", "music", "overlay", "spec", *CLIPS)
    defaults = {"mode": "rhythm", "style": CP.DEFAULT_STYLE, "tolerance": None, "pull": None, "min_shot": 0.3, "holds": [], "candidates": None,
                "duration": None, "endcard": None, "fps": 30, "width": 1440, "height": 2560, "shots": [], "frames": None, "at": 0.0,
                "lead": None, "tail": None, "strobe": {}, "max_luma_jump": 0.1, "luma_match": True, "render": True,
                "window": 0.5, "top": 8, "min_score": 0.25}
    backends = (B.LOCAL,)

    def check(self, p):
        if p["mode"] not in MODES:
            raise CapabilityError(f"cutplan: mode is one of {', '.join(MODES)}")
        if p["style"] not in CP.STYLES:
            raise CapabilityError(f"cutplan: style is one of {', '.join(CP.STYLES)}")
        if p["mode"] in ("stutter", "match") and len(p["shots"]) < 2:
            raise CapabilityError("cutplan: stutter needs shots, at least two [{clip, in}]")
        if p["mode"] == "strobe" and not ({"a", "b"} <= set(p["strobe"])):
            raise CapabilityError("cutplan: strobe needs {a: {clip, in}, b: {clip, in}}")
        if int(p["width"]) % 2 or int(p["height"]) % 2:
            raise CapabilityError("cutplan: width and height even")
        for h in p["holds"]:
            if set(h) != {"at", "seconds"}:
                raise CapabilityError("cutplan: a hold is {at, seconds}")

    def models(self, backend, params):
        return ["luigi/motion", "ffmpeg", "asset:client-footage"]

    def execute(self, inputs, params, backend, work):
        if params["mode"] == "match":
            return self._match(inputs, params, work)
        return (self._rhythm if params["mode"] == "rhythm" else self._burst)(inputs, params, work)

    # ------------------------------------------------------------------ match
    def _match(self, inputs, p, work):
        """Describe each shot's head and tail, score every tail-to-head pair, list real whips."""
        fps = float(p["fps"])
        W, H = int(p["width"]), int(p["height"])
        sw = 180
        sh = int(round(sw * H / W / 2)) * 2
        win = max(2, int(round(float(p["window"]) * fps)))
        tails, heads, whips, stills = {}, {}, {}, {}
        for s in p["shots"]:
            if s.get("clip") not in inputs:
                raise CapabilityError(f"cutplan: shot clip {s.get('clip')} is not an input")
            name = s.get("label") or f"{s['clip']}@{float(s.get('in', 0.0)):g}"
            t_in = float(s.get("in", 0.0))
            t_out = float(s["out"]) if s.get("out") is not None else t_in + 2 * float(p["window"])
            L = Layer(inputs[s["clip"]], sw, sh, fps, t_in)
            n = max(win, int(round((t_out - t_in) * fps)))
            fr = np.stack([np.asarray(L.frame(i)[..., :3]) for i in range(n)])
            L.close()
            heads[name] = MT.describe(fr[:win], fps)
            tails[name] = MT.describe(fr[-win:], fps)
            whips[name] = MT.whip_peaks(fr, fps)
            stills[name] = (fr[0], fr[-1], s, t_in, t_out)
        cands = MT.pairs(tails, heads, int(p["top"]), float(p["min_score"]))
        for c in cands:
            c["cut_a"] = round(stills[c["a"]][4], 4)
            c["cut_b"] = round(stills[c["b"]][3], 4)
            c["clip_a"], c["clip_b"] = stills[c["a"]][2]["clip"], stills[c["b"]][2]["clip"]
        doc = {"candidates": cands, "tails": tails, "heads": heads, "whips": whips}
        (work / "matches.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        files = {"matches": work / "matches.json"}
        if cands:
            files["sheet"] = match_sheet(cands, stills, work / "match_sheet.jpg")
        m = {"shots": len(p["shots"]), "candidates": len(cands), "best": cands[0]["style"] if cands else None,
             "best_score": cands[0]["score"] if cands else 0.0, "whips": sum(len(v) for v in whips.values())}
        notes = [] if cands else ["no pair scored over min_score: these shots were not shot for a match cut"]
        return Output(files=files, metrics=m, qc={"ok": True, "notes": notes})

    # ------------------------------------------------------------------ rhythm
    def _rhythm(self, inputs, p, work):
        fps = float(p["fps"])
        edl = json.loads(Path(inputs["edl"]).read_text(encoding="utf-8")) if "edl" in inputs else None
        cands = p["candidates"] if p["candidates"] is not None else (CP.edl_cuts(edl) if edl else None)
        if not cands:
            raise CapabilityError("cutplan: rhythm needs an edl input or candidates")
        dur = float(p["duration"] or (sum(float(e["out"]) - float(e["in"]) for e in edl["events"]) if edl else max(cands) + 1.0))
        ctx = context(inputs, fps, dur)
        holds = [{"at": S.anchor(h["at"], ctx), "seconds": float(h["seconds"])} for h in p["holds"]]
        plan = CP.snap(cands, ctx.get("beats", []), ctx.get("downbeats", []), ctx.get("words", []), p["style"], p["tolerance"], holds,
                       float(p["min_shot"]), dur, p["pull"])
        resolved = json.loads(Path(inputs["spec"]).read_text(encoding="utf-8")) if "spec" in inputs else None
        new_cuts = [r["to"] for r in plan["cuts"]]
        plan["pacing_before"] = CP.pacing(sorted(cands), dur, None, resolved, p["endcard"])
        plan["pacing"] = CP.pacing(new_cuts, dur, plan, resolved, p["endcard"])
        plan["holds"] = holds
        files = {}
        (work / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        files["plan"] = work / "plan.json"
        hits = [{"t": c, "kind": "cut"} for c in new_cuts]
        (work / "hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        files["hits"] = work / "hits.json"
        if edl:
            snapped = CP.apply_to_edl(edl, plan, fps)
            (work / "edl.json").write_text(json.dumps(snapped, indent=1), encoding="utf-8")
            files["edl"] = work / "edl.json"
        files["timeline"] = timeline_png(work / "timeline.png", dur, ctx, sorted(cands), new_cuts, holds)
        if edl and p["render"] and all(e["clip"] in inputs for e in edl["events"]):
            W, H = int(p["width"]), int(p["height"])
            before = render_events(edl["events"], inputs, W // 2, H // 2, fps, work / "_before.mp4")
            after = render_events(snapped["events"], inputs, W // 2, H // 2, fps, work / "_after.mp4")
            prev = work / "preview.mp4"
            args = ["-y", "-loglevel", "error", "-i", media_arg(before), "-i", media_arg(after)]
            fc = "[0:v][1:v]hstack=inputs=2[v]"
            maps = ["-map", "[v]"]
            if "music" in inputs:
                args += ["-i", media_arg(inputs["music"])]
                maps += ["-map", "2:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest"]
            ffmpeg.run(args + ["-filter_complex", fc, *maps, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", media_arg(prev)])
            files["preview"] = prev
        pc = plan["pacing"]
        moved = [r for r in plan["cuts"] if abs(r["moved_ms"]) > 0.5]
        m = {"cuts": len(plan["cuts"]), "moved": len(moved), "on_grid_share": pc.get("on_grid_share", 0.0),
             "on_grid_share_before": round(sum(1 for c in cands if _off(c, ctx) <= 0.08) / len(cands), 3),
             "max_off_grid_ms": pc.get("max_off_grid_ms", 0), "mean_shot": pc["mean_shot"], "style": p["style"]}
        notes = [f"cut {r['index']} not moved: {r['note']}" for r in plan["cuts"] if r["note"] and r["target"] == "free" and r["target_t"] is not None
                 and abs(r["target_t"] - r["from"]) <= plan["tolerance"]]
        return Output(files=files, metrics=m, qc={"ok": True, "notes": notes})

    # ------------------------------------------------------------------ stutter and strobe
    def _burst(self, inputs, p, work):
        fps, W, H = float(p["fps"]), int(p["width"]), int(p["height"])
        ctx = context(inputs, fps, 0.0)
        if p["mode"] == "stutter":
            ev = CP.stutter(p["shots"], fps, p["frames"])
        else:
            s = p["strobe"]
            ev = CP.strobe(s["a"], s["b"], fps, int(s.get("every", 2)), int(s.get("cycles", 6)))
        at = S.anchor(p["at"], ctx)
        events = []
        if at > 0:
            lead = p["lead"] or {"clip": ev[0]["clip"], "in": max(0.0, float(ev[0]["in"]) - at)}
            events.append({"clip": lead["clip"], "in": float(lead["in"]), "out": round(float(lead["in"]) + round(at * fps) / fps, 6), "label": "lead"})
        events += [{k: e[k] for k in ("clip", "in", "out", "label")} for e in ev]
        if p["tail"]:
            tl = p["tail"]
            events.append({"clip": tl["clip"], "in": float(tl["in"]), "out": round(float(tl["in"]) + float(tl["dur"]), 6), "label": "tail"})
        for e in events:
            if e["clip"] not in inputs:
                raise CapabilityError(f"cutplan: shot clip {e['clip']} is not an input")
        burst_idx = list(range(1 if at > 0 else 0, (1 if at > 0 else 0) + len(ev)))
        # flash guard on the burst
        lumas, frames_n = [], []
        for i in burst_idx:
            e = events[i]
            L = Layer(inputs[e["clip"]], 160, 284, fps, float(e["in"]))
            lumas.append(float(L.frame(0)[..., :3].mean() / 255.0))
            L.close()
            frames_n.append(int(round((e["out"] - e["in"]) * fps)))
        guard = CP.flash_guard(lumas, fps, frames_n, float(p["max_luma_jump"]))
        gains = {}
        if not guard["ok"] and p["luma_match"]:
            ref = lumas[0]
            for j, i in enumerate(burst_idx):
                if abs(lumas[j] - ref) > float(p["max_luma_jump"]):
                    gains[i] = ref / max(lumas[j], 1e-3)
        edl = {"fps": fps, "events": events}
        (work / "edl.json").write_text(json.dumps(edl, indent=1), encoding="utf-8")
        cuts = CP.edl_cuts(edl)
        hits = [{"t": c, "kind": "stutter" if i < len(ev) else "cut"} for i, c in enumerate(cuts)]
        (work / "hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        plan = {"mode": p["mode"], "events": events, "flash_guard": guard, "gains": {str(k): round(v, 3) for k, v in gains.items()},
                "pacing": CP.pacing(cuts, sum(e["out"] - e["in"] for e in events))}
        (work / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        files = {"edl": work / "edl.json", "hits": work / "hits.json", "plan": work / "plan.json"}
        if p["render"]:
            prev = render_events(events, inputs, W, H, fps, work / "_pic.mp4", gains, inputs.get("overlay"), work / "strip.jpg")
            files["strip"] = work / "strip.jpg"
            if "music" in inputs:
                out = work / "preview.mp4"
                ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(prev), "-i", media_arg(inputs["music"]), "-map", "0:v", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", media_arg(out)])
                prev.unlink()
            else:
                out = prev.rename(work / "preview.mp4")
            files["preview"] = out
        notes = []
        if not guard["ok"]:
            notes.append(f"flash guard: {guard['big_jumps_per_second']} big luma jumps per second over 3 per second"
                         + ("; later shots gain-matched" if gains else "; not corrected (luma_match off)"))
        m = {"events": len(events), "burst_shots": len(ev), "burst_seconds": round(sum(frames_n) / fps, 3), "frames": frames_n,
             "big_jumps_per_second": guard["big_jumps_per_second"], "gain_matched": len(gains)}
        return Output(files=files, metrics=m, qc={"ok": True, "notes": notes})


def _off(t: float, ctx: dict) -> float:
    b = ctx.get("beats") or []
    return min((abs(t - x) for x in b), default=1e9)


def render_events(events, inputs, W, H, fps, out: Path, gains: dict | None = None, overlay=None, sheet: Path | None = None) -> Path:
    """Play the events one after another (frame-exact), optional per-event gain and an alpha overlay on top."""
    ov = Layer(overlay, W, H, fps) if overlay else None
    rows, k = [], 0
    total = sum(int(round((e["out"] - e["in"]) * fps)) for e in events)
    want = set(pick(total, 8))
    with Writer(out, W, H, fps, "h264") as wr:
        for i, e in enumerate(events):
            n = int(round((float(e["out"]) - float(e["in"])) * fps))
            L = Layer(inputs[e["clip"]], W, H, fps, float(e["in"]))
            for j in range(n):
                f = L.frame(j)[..., :3].astype(np.float32)
                if gains and i in gains:
                    f = np.clip(f * gains[i], 0, 255)
                if ov is not None:
                    o = ov.frame(k)
                    a = o[..., 3:4].astype(np.float32) / 255.0
                    f = f * (1 - a) + o[..., :3].astype(np.float32) * a
                wr.write(f)
                if k in want:
                    rows.append(f.astype(np.uint8))
                k += 1
            L.close()
    if ov is not None:
        ov.close()
    if sheet is not None and rows:
        strip([rows], sheet, tw=180)
    return out


def timeline_png(out: Path, dur: float, ctx: dict, before: list[float], after: list[float], holds: list[dict]) -> Path:
    """Beats (and downbeats), word spans, holds, the cuts before (grey) and after (orange) on one time axis."""
    W, H, pad = 1600, 260, 40
    im = Image.new("RGB", (W, H), (22, 22, 24))
    d = ImageDraw.Draw(im)
    x = lambda t: pad + (W - 2 * pad) * t / max(dur, 1e-6)
    for h in holds:
        d.rectangle([x(h["at"]), 20, x(h["at"] + h["seconds"]), H - 20], fill=(40, 60, 40))
    db = set(round(v, 3) for v in ctx.get("downbeats", []))
    for b in ctx.get("beats", []):
        if b <= dur:
            d.line([x(b), 40, x(b), 110], fill=(200, 200, 200) if round(b, 3) in db else (110, 110, 110), width=2 if round(b, 3) in db else 1)
    for w in ctx.get("words", []):
        if w["start"] <= dur:
            d.rectangle([x(w["start"]), 120, x(min(w["end"], dur)), 140], fill=(70, 110, 160))
    for c in before:
        d.line([x(c), 150, x(c), 195], fill=(150, 150, 150), width=3)
    for c in after:
        d.line([x(c), 200, x(c), 245], fill=(240, 120, 50), width=3)
    d.text((pad, 4), "beats (bright = downbeat) | words | cuts before (grey) | cuts after (orange) | holds (green)", fill=(220, 220, 220))
    for s in range(int(dur) + 1):
        d.text((x(s) - 4, H - 16), f"{s}", fill=(160, 160, 160))
    im.save(out)
    return out


def match_sheet(cands: list[dict], stills: dict, out: Path, tw: int = 150) -> Path:
    """Each candidate as a row: a's last frame and b's first, subjects ringed, the style and score."""
    rows = []
    for c in cands:
        a_last, b_first = stills[c["a"]][1], stills[c["b"]][0]
        ims = []
        for img, key in ((a_last, "a"), (b_first, "b")):
            im = Image.fromarray(img).resize((tw, int(tw * img.shape[0] / img.shape[1])))
            d = ImageDraw.Draw(im)
            if c.get(f"{key}_point"):
                x, y = c[f"{key}_point"][0] * im.width, c[f"{key}_point"][1] * im.height
                r = c[f"{key}_size"] * im.height
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 210, 60), width=2)
            ims.append(im)
        rows.append((c, ims))
    th = rows[0][1][0].height
    sheet = Image.new("RGB", (2 * tw + 260, len(rows) * (th + 6) + 6), (18, 18, 20))
    d = ImageDraw.Draw(sheet)
    for r, (c, ims) in enumerate(rows):
        y = 6 + r * (th + 6)
        sheet.paste(ims[0], (6, y))
        sheet.paste(ims[1], (12 + tw, y))
        d.text((18 + 2 * tw, y + 8), f"{c['a']} -> {c['b']}", fill=(235, 235, 235))
        d.text((18 + 2 * tw, y + 26), f"{c['style']}  {c['score']:.2f}", fill=(240, 150, 80))
        d.text((18 + 2 * tw, y + 44), c["why"][:40], fill=(170, 170, 170))
    sheet.save(out, quality=90)
    return out
