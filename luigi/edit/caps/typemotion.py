"""typemotion: P8.3 type motion, drawn in-engine with skia on HarfBuzz-shaped glyphs and timed by the P8.1 motion spec,
as ProRes 4444 with straight alpha.

    run("typemotion", {"plate": "shot.mov", "beats": "beats.json"},
        {"width": 1440, "register": "calm", "elements": [
            {"kind": "text", "text": "Made for slow mornings", "family": "Newsreader", "size": 0.034, "at": [0.5, 0.3],
             "entrance": "focus_settle", "in": "beat:2"},
            {"kind": "path", "text": "FREE GIFT", "mode": "rotate", "shape": {"shape": "circle", "c": [0.5, 0.62], "r": 0.2}}]})

Element kinds (luigi/edit/typemotion):
  text      premium entrances (focus_settle, mask_rise, tracking_settle, letter_fade) and the per-letter system (glyph,
            word, line or element units; stagger orders; offsets, rotation, blur, spread on the spec's eases and the
            film's register); variable axes (`axes` keyframes, `wave` across the letters) on licensed variable fonts
  path      text on a path: tickers on tape ribbons, circular text, waves and arcs (offer and gift ads)
  badge     offer and gift stickers (seal, crawl, ribbon, banner): upright words, die-cut edge, pop and a slow turn
  matte     type as image: footage inside the letters (window), letters cut from a card (knockout), zoom-through
  callout   a point, a leader line drawn on, a label rising as it arrives (line, pill, hand)
  draw      hand-drawn annotation with a stroke draw-on (circle, underline, arrow, check, cross, scribble, ...)
  counter, bars, ring   data motion for claims (tabular figures, cs / pl / he number formats, odometer roll)
  ui        UI mockups: review stack, checkout with a gift line and a tap, notifications (a generic phone or none)

Shaping comes from P9.1 (HarfBuzz): Hebrew lines run and stagger right to left, Czech and Polish diacritics stay with
their letters, colour emoji are letters of their own. Every glyph is checked against its font first.

Inputs (all optional): plate (the render takes its size, rate and length; a 50 or 60 fps plate renders at 25 or 30,
an even divisor, so every frame is a plate frame; scaled to `width` x `height` when given),
fill (the footage or still inside type-as-image letters; default the plate), beats, transcript, edl (anchors), i1 to i4
(images for UI mockups or a type fill via `source`).

Text rules: every text is set under a role of the text rules (luigi.edit.text.rules): size clamped to the role's px
range at 1440 wide and the 48 px floor, faces and weights the role allows (see luigi.edit.typemotion.scene).

Keep clear (round 3 review: the badge sat on the bottle's label and the face): an element with `keep_clear` (badges by
default) is moved to the first of its `at`, its `candidates` and a grid over the safe zone (nearest first) whose box
stays off every face (YuNet, local) and every object in `keep_clear.objects` ({name: {prompt | box}}, matted locally)
over the element's whole life, and off the other kept-clear elements. When no spot is clear the run fails with a note.
`keep_clear: {"faces": "auto" | "off", "objects": {...}, "pad": 0.02}`; faces and objects come from the plate.

Outputs: overlay.mov (ProRes 4444, straight alpha), preview.mp4 (over the plate or a checkerboard), strip.jpg,
scene.json (elements, resolved timings and rest boxes), hits.json (hit points for sound, laid later).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import spec as S
from ..registry import register
from ..text import shaping
from ..text.fonts import Library
from ..typemotion import annotate as A
from ..typemotion import scene as SC
from ..videoio import Layer, Writer, pick, strip
from .motion import checker, context
from .typeset import scaled_rect, zones

IMAGES = ("i1", "i2", "i3", "i4")


def _skimage(path: Path):
    from PIL import Image

    sk = SC.sk()
    im = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGBA")))
    return sk.Image.fromarray(im, colorType=sk.kRGBA_8888_ColorType)


def _frame_image(rgba: np.ndarray):
    sk = SC.sk()
    a = np.ascontiguousarray(rgba if rgba.shape[-1] == 4 else np.concatenate([rgba, np.full(rgba.shape[:2] + (1,), 255, np.uint8)], 2))
    return sk.Image.fromarray(a, colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kOpaque_AlphaType if rgba.shape[-1] == 3 or (a[..., 3] == 255).all() else sk.kUnpremul_AlphaType)


def _strings(d):
    if isinstance(d, dict):
        for v in d.values():
            yield from _strings(v)
    elif isinstance(d, list):
        for v in d:
            yield from _strings(v)
    elif isinstance(d, str) and not d.isascii():
        yield d


def _lum(rgb) -> float:
    """WCAG relative luminance of an sRGB colour (0..255)."""
    c = [v / 255.0 for v in rgb[:3]]
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def legibility(els, small: list, fps: float, sc: float, floor: float = 3.0) -> list[str]:
    """Round 2 review ("make sure the legibility of the text is maintained"): note text, counters, bars and rings whose
    colour sits under `floor`:1 contrast (WCAG, large text) against the plate behind them at mid-life. A note, not a
    failure: a shadow or a busy-but-dark plate can still read; a backing `box` or a ribbon exempts the element."""
    from ..text.runs import hexrgba

    out = []
    for e in els:
        if e.kind not in ("text", "counter", "bars", "ring") or e.s.get("box") or not e.s.get("color"):
            continue
        b = e.rest_bounds()
        if b is None:
            continue
        i = min(len(small) - 1, max(0, int((e.t_in + e.t_out) / 2 * fps)))
        fr = small[i]
        x0, y0 = max(0, int(b[0] / sc)), max(0, int(b[1] / sc))
        x1, y1 = min(fr.shape[1], int(b[2] / sc) + 1), min(fr.shape[0], int(b[3] / sc) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        patch = fr[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
        lp = _lum(np.median(patch, axis=0))
        lc = _lum(hexrgba(e.s["color"]))
        ratio = (max(lp, lc) + 0.05) / (min(lp, lc) + 0.05)
        if ratio < floor:
            out.append(f"{e.id}: legibility: {e.s['color']} over the plate reaches {ratio:.1f}:1 (under {floor:g}:1): "
                       "add a shadow or a backing box, change the colour, or move it to a calmer spot")
    return out


def keep_clear(scene, plate, params, work, W, H, fps, T, notes) -> tuple[bool, list]:
    """Move each keep-clear element to the nearest spot clear of faces and named objects over its life; (ok, report)."""
    from ..text import scene as TS
    from .probe import read

    kc = params.get("keep_clear") or {}
    objects = dict(kc.get("objects") or {})
    if kc.get("person"):
        objects["person"] = {"prompt": "person"}  # the whole person, hands included (round 3: a hand covered the arch)
    want_faces = kc.get("faces", "auto") != "off"
    if want_faces:
        try:
            TS.local_ml()
            from .faces import model_path

            model_path()
        except CapabilityError as e:
            notes.append(f"keep_clear: faces skipped ({e})")
            want_faces = False
    info = read(Path(plate))
    sc = TS.build(Path(plate), work, W, H, fps, T, want_faces, objects, False, info, luma=False)
    pad = float(kc.get("pad", 0.02)) * W
    place = placement_of(params["placement"], W, H)
    rect = scaled_rect(place, W, H) if place else (0, 0, W, H)
    ok, rep, taken = True, [], []
    for e in scene.els:
        if not getattr(e, "keep_clear", False):
            continue
        forb = sc.face_boxes(e.t_in, e.t_out) if sc.faces else []
        for name in objects:
            forb += sc.object_boxes(name, e.t_in, e.t_out)
        forb = [TS.grow(b, pad) for b in forb] + taken
        b0 = e.rest_bounds()
        c0 = e.c
        hw, hh = (b0[2] - b0[0]) / 2, (b0[3] - b0[1]) / 2
        oy = (b0[1] + b0[3]) / 2 - c0[1]

        def box_at(c):
            return (c[0] - hw, c[1] + oy - hh, c[0] + hw, c[1] + oy + hh)

        def fits(c):
            b = box_at(c)
            return b[0] >= rect[0] and b[1] >= rect[1] and b[2] <= rect[2] and b[3] <= rect[3] and not TS.blocked(b, forb)

        cands = [c0] + [(float(x) * W, float(y) * H) for x, y in (e.s.get("candidates") or [])]
        step = 0.025 * W
        grid = [(x, y) for x in np.arange(rect[0] + hw, rect[2] - hw + 1, step) for y in np.arange(rect[1] + hh - oy, rect[3] - hh - oy + 1, step)]
        grid.sort(key=lambda c: (c[0] - c0[0]) ** 2 + (c[1] - c0[1]) ** 2)
        pick_c = next((c for c in cands + grid if fits(c)), None)
        what = ("faces" if sc.faces else "") + (" and " if sc.faces and objects else "") + (", ".join(objects) if objects else "")
        if pick_c is None:
            ok = False
            notes.append(f"{e.id}: keep_clear: no spot in the frame keeps it off the {what or 'subject'} for its whole life "
                         "(make it smaller, shorten it, or pick another segment)")
            rep.append({"id": e.id, "moved": False, "clear": False, "at": [round(c0[0] / W, 3), round(c0[1] / H, 3)], "avoid": what})
            continue
        if pick_c != c0:
            e.moved(pick_c)
            notes.append(f"{e.id}: keep_clear: moved to [{pick_c[0] / W:.2f}, {pick_c[1] / H:.2f}] to stay off the {what}")
        taken.append(TS.grow(box_at(pick_c), pad))
        rep.append({"id": e.id, "moved": pick_c != c0, "clear": True, "at": [round(pick_c[0] / W, 3), round(pick_c[1] / H, 3)],
                    "avoid": what, "boxes": len(forb)})
    return ok, rep


def cadence_fps(f: float) -> float:
    """The render rate for a plate: its own rate up to 30, else the even divisor of it that lands at or under 30 (50 to
    25, 60 to 30), so every rendered frame is a frame of the plate and the footage never judders under moving type."""
    if f <= 30.5:
        return f
    k = int(np.ceil(f / 30.5))
    return f / k


def placement_of(p: str, W: int, H: int) -> str | None:
    if p == "off":
        return None
    if p != "auto":
        if p not in zones():
            raise CapabilityError(f"typemotion: placement is auto, off or one of {', '.join(zones())}")
        return p
    r = W / H
    return "all_916" if abs(r - 9 / 16) < 0.02 else "meta_feed_45" if abs(r - 4 / 5) < 0.02 else None


@register
class TypeMotion(Capability):
    name = "typemotion"
    version = "1.2"
    summary = ("Type motion drawn in-engine (skia on HarfBuzz glyphs, timed by the motion spec): premium entrances, the per-letter system, "
               "text on paths, type as image, variable fonts, callouts, hand-drawn annotation, data motion and UI mockups, as ProRes 4444 with alpha")
    inputs = ()
    optional = ("plate", "fill", "beats", "transcript", "edl", *IMAGES)
    defaults = {"elements": [], "width": 0, "height": 0, "fps": 0, "duration": 0, "register": "standard", "motion_blur": dict(S.MOTION_BLUR),
                "placement": "auto", "fonts": {}, "background": None, "keep_clear": {}}
    backends = (B.LOCAL,)

    def check(self, p):
        if not isinstance(p["elements"], list) or not p["elements"]:
            raise CapabilityError("typemotion: elements is a list with at least one element")
        S.register_of({"register": p["register"]})
        mb = p["motion_blur"]
        if not isinstance(mb, dict) or not 0 <= float(mb.get("shutter", 180)) <= 360 or not 1 <= int(mb.get("samples", 8)) <= 32:
            raise CapabilityError("typemotion: motion_blur is {shutter: 0..360, samples: 1..32}")
        for k in ("width", "height"):
            if int(p[k]) % 2 or int(p[k]) < 0:
                raise CapabilityError(f"typemotion: {k} is even (0 = from the plate)")

    def models(self, backend, params):
        fams = set()
        for e in params["elements"]:
            if not isinstance(e, dict):
                continue
            k = e.get("kind")
            fam = e.get("family") or {"text": "Open Sans", "path": "Montserrat", "matte": "Bebas Neue", "counter": "Montserrat", "badge": "Montserrat",
                                      "ring": "Montserrat", "bars": "Open Sans", "ui": "Open Sans", "callout": "Caveat" if e.get("style") == "hand" else "Open Sans"}.get(k)
            if fam:
                fams.add(fam)
            if k in ("counter", "ring", "bars", "callout"):
                fams.add("Open Sans")
            if k in ("counter", "ring", "bars"):
                fams.add("Montserrat")
            if k == "draw" and e.get("label"):
                fams.add("Caveat")
            if k == "ui":
                fams.update({"Newsreader", "Montserrat"})
        brand = params.get("fonts") or {}
        from ..text import rules as R

        out = ["skia-python", "luigi/typemotion", "luigi/motion", "ffmpeg", *R.version()]
        if any(shaping.has_emoji(t) for t in _strings(params["elements"])):
            out.append("font:Noto Color Emoji")
        for f in sorted(fams):
            lic = (brand.get(f) or {}).get("licence") if isinstance(brand.get(f), dict) else None
            out.append(lic or f"font:{f}")
        return out

    def execute(self, inputs, params, backend, work):
        from .motion import probe_plate
        from .probe import read

        W, H = int(params["width"]), int(params["height"])
        fps = float(params["fps"] or 0)
        T = float(params["duration"] or 0)
        if "plate" in inputs:
            pw, ph, pfps = probe_plate(inputs["plate"])
            if not W:
                W, H = pw, ph
            elif not H:
                H = int(round(W * ph / pw / 2)) * 2
            fps = fps or cadence_fps(pfps)
            T = T or float(read(Path(inputs["plate"])).get("duration") or 0)
        W, H, fps = W or 1080, H or (int(round((W or 1080) * 16 / 9 / 2)) * 2), fps or 30.0
        if T <= 0:
            raise CapabilityError("typemotion: duration is needed when there is no plate")
        anchors = context(inputs, fps, T)
        lib = Library(params.get("fonts") or None)
        ctx = SC.Ctx(W, H, fps, T, S.register_of({"register": params["register"]}), anchors, lib)
        for k in IMAGES:
            if k in inputs:
                ctx.images[k] = _skimage(Path(inputs[k]))
        scene = SC.Scene(params["elements"], ctx, params["register"])
        clear_notes, clear_ok, clear_rep = [], True, []
        if "plate" in inputs and any(getattr(e, "keep_clear", False) for e in scene.els):
            clear_ok, clear_rep = keep_clear(scene, inputs["plate"], params, work, W, H, fps, T, clear_notes)
        mb = params["motion_blur"]
        frames = SC.Frames(scene, float(mb.get("shutter", 180)), int(mb.get("samples", 8)), params.get("background"))
        need_fill = any(e.kind == "matte" and getattr(e, "source", "fill") == "fill" for e in scene.els)
        fill_src = inputs.get("fill") or inputs.get("plate")
        if need_fill and fill_src is None:
            raise CapabilityError("typemotion: type as image needs a fill or plate input")
        fill = Layer(Path(fill_src), W, H, fps) if need_fill else None
        bg = Layer(Path(inputs["plate"]), W, H, fps) if "plate" in inputs else None
        n = int(round(T * fps))
        out, prev = work / "overlay.mov", work / "preview.mp4"
        chk = checker(W, H)
        idx = set(pick(n, 4))
        rows = []
        alpha_seen = False
        small, prev_small, diffs = [], None, []
        sc = max(1, W // 360)
        try:
            with Writer(out, W, H, fps, "prores4444") as wo, Writer(prev, W, H, fps, "h264") as wp:
                for i in range(n):
                    if fill is not None:
                        ctx.fill = _frame_image(fill.frame(i))
                    f = frames.frame(i)
                    wo.write(f)
                    a = f[..., 3:4].astype(np.float32) / 255.0
                    alpha_seen = alpha_seen or bool((f[..., 3] < 255).any())
                    base = bg.frame(i)[..., :3].astype(np.float32) if bg else chk
                    if bg:
                        sm = np.ascontiguousarray(base[::sc, ::sc].astype(np.uint8))
                        small.append(sm)
                        if prev_small is not None:
                            diffs.append(float(np.abs(sm.astype(np.int16) - prev_small).mean()))
                        prev_small = sm.astype(np.int16)
                    comp = base * (1 - a) + f[..., :3].astype(np.float32) * a
                    wp.write(comp)
                    if i in idx:
                        rows.append(comp.astype(np.uint8))
        finally:
            for L in (fill, bg):
                if L is not None:
                    L.close()
        strip([rows], work / "strip.jpg", tw=270)
        notes, ok = list(clear_notes), clear_ok
        place = placement_of(params["placement"], W, H)
        safe_rep = []
        if place:
            x0, y0, x1, y1 = scaled_rect(place, W, H)
            for e in scene.els:
                b = e.rest_bounds()
                if not e.safe or b is None:
                    continue
                inside = b[0] >= x0 - 1 and b[1] >= y0 - 1 and b[2] <= x1 + 1 and b[3] <= y1 + 1
                safe_rep.append({"id": e.id, "box": [round(v, 1) for v in b], "inside": inside})
                if not inside:
                    ok = False
                    notes.append(f"{e.id} ({e.kind}) leaves the {place} safe zone: box {[round(v) for v in b]} vs {[x0, y0, x1, y1]}")
        # a plate whose picture repeats frames steps under type that moves every frame: that reads as jitter (round 1:
        # a pack shot in the P8 tests is a 24 fps file with 12 fps motion, forced to 30 fps)
        # a repeat counts only between moving frames (a held or still shot is not a stutter)
        reps = [i for i in range(1, len(diffs) - 1) if diffs[i] < 0.15 and max(diffs[i - 1], diffs[i + 1]) > 0.8]
        moving_pairs = sum(1 for d in diffs if d > 0.8) + len(reps)
        # a nearly still plate (under a quarter of its frames move) cannot judder visibly, however its few changes fall
        rep_share = len(reps) / max(1, moving_pairs) if bg and moving_pairs >= 0.25 * max(1, len(diffs)) else 0.0
        if bg and 0.15 < rep_share < 0.95 and frames.blurred > n * 0.25:
            notes.append(f"the plate repeats {rep_share:.0%} of its moving frames at {fps:g} fps (its motion steps at about {fps * (1 - rep_share):.0f} fps): "
                         "type that moves every frame over it looks jittery; use footage with real motion at the render rate, its native rate, or a still")
        if bg and small:
            fr = np.stack(small)
            for e in scene.els:
                if e.kind != "callout" or getattr(e, "anchor_motion", "off") == "off" or e.track:
                    continue
                drift = A.anchor_drift(fr, fps, e.t_in, e.t_out, e.ax, e.ay, float(sc))
                if drift > 0.015 * W:
                    msg = (f"{e.id}: the picture under the callout's anchor moves {drift:.0f} px during it: callouts belong on still parts "
                           "(pick a still segment, key the anchor with anchor_tracks, or set anchor_motion warn)")
                    notes.append(msg)
                    if e.anchor_motion == "fail":
                        ok = False
        if bg and small:
            notes += legibility(scene.els, small, fps, float(sc))
        claims = [c for e in scene.els if hasattr(e, "claim") for c in [e.claim()] if c]
        for c in claims:
            if not c.get("source"):
                notes.append(f"{c['id']}: a claim without a source line (add `source`, or `claim: false` if it is not a claim)")
        if claims:
            notes.append(f"claim_review: {len(claims)} number(s) on screen; a person approves each number and its source before export")
        if not alpha_seen and not params.get("background"):
            notes.append("the overlay has no transparent pixels")
        doc = {"width": W, "height": H, "fps": fps, "duration": T, "register": params["register"], "placement": place,
               "elements": [{"id": e.id, "kind": e.kind, "in": round(e.t_in, 4), "out": round(e.t_out, 4),
                             "box": [round(v, 1) for v in (e.rest_bounds() or (0, 0, 0, 0))], "safe": e.safe} for e in scene.els],
               "safe": safe_rep, "claims": claims, "hits": scene.hits, "keep_clear": clear_rep}
        (work / "scene.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        (work / "hits.json").write_text(json.dumps(scene.hits, indent=1), encoding="utf-8")
        m = {"frames": n, "fps": fps, "width": W, "height": H, "duration": T, "elements": len(scene.els),
             "kinds": sorted({e.kind for e in scene.els}), "hits": len(scene.hits), "blurred_frames": frames.blurred,
             "fonts": sorted(lib.used), "claim_review": bool(claims), "claims": len(claims), "safe_ok": all(r["inside"] for r in safe_rep),
             "placement": place, "register": params["register"], "plate_repeat_share": round(rep_share, 3),
             "keep_clear_ok": clear_ok if clear_rep else None}
        return Output(files={"overlay": out, "preview": prev, "strip": work / "strip.jpg", "scene": work / "scene.json", "hits": work / "hits.json"},
                      metrics=m, qc={"ok": ok, "notes": notes})
