"""split: split screens and grids whose panels change on the beat, each panel reframed on its own.

    run("split", {"v1": a, "v2": b, "v3": c, "beats": "beats.json", "overlay": "claim.mov"},
        {"layout": "2v", "duration": 4.0,
         "panels": [{"kind": "color", "fill": "#f3e6d3"},
                    {"items": [{"clip": "v1", "in": 0.4}, {"clip": "v2", "in": 1.0, "focus": [0.5, 0.35]}], "swap": "beat"}]})

Layout (luigi.edit.motion.layout): 2v, 2h, 3v, 2x2, 1+2, 2+1 or [x, y, w, h] cells; `gutter` and `margin` (shares
of the width) over `background`; `radius` rounds every panel's corners (squircle, `smoothness`). The panel
rectangles never move once the entrance is over (a wobbling border is the research's first failure), and the metrics
check it.

Panels: {"kind": "clips", "items": [...], "swap": "beat" | "bar" | "every" | [anchors] | null, "swap_from": anchor} or
{"kind": "color", "fill": "#rrggbb"} (a calm field for a claim: the claim itself comes in as `overlay`, a motion
render with alpha laid over the whole frame, so text never sits on a face). An item is {"clip": slot, "in": seconds,
"focus": [x, y] or "auto", "zoom": 1.0}: its own reframe (a crop at the panel's aspect around the focus; auto finds the
salient subject on its first frame). On each swap time a panel moves to its next item (cycling); `stagger` (seconds or
"Nf") delays each later panel's swaps, and `swap_style` cut (default) or slide (the new item pushes in along
`swap_dir` on the register's ease over `swap_dur`).

Entrance (`entrance`): cut (hard cut to the split, Laneige), or slide (each panel slides in from its nearest edge on
the register's ease, panels staggered). `at` (an anchor) is when the split starts; before it the first live panel's
first item plays full frame when `lead` is true.

Hit points: the entrance and every swap (hits.json), for sound later. Outputs: split.mp4, layout.png (the panels),
strip.jpg, hits.json, plan.json (panels, items and swap times). Metrics: panels, swaps, the smallest panel, the
border wobble after the entrance (px, must be 0), seconds per frame.
"""
from __future__ import annotations

import json
import time

import numpy as np
from PIL import Image, ImageDraw

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import layout as LY
from ..motion import match as MT
from ..motion import spec as S
from ..motion import vector as V
from ..registry import register
from ..videoio import Layer, Writer, pick, strip
from .motion import context

CLIPS = tuple(f"v{i}" for i in range(1, 9))


@register
class Split(Capability):
    name = "split"
    version = "1.0"
    summary = ("Split screens and grids (2v, 2h, 3v, 2x2, 1+2, 2+1, custom) with gutters and rounded panels; each panel reframed on its own subject; "
               "panel content swapping on beats, bars or anchors (cut or slide, staggered); a calm claim panel; fixed borders; hit points")
    inputs = ()
    optional = ("beats", "transcript", "edl", "overlay", *CLIPS)
    defaults = {"layout": "2v", "panels": [], "gutter": 0.008, "margin": 0.0, "radius": 0.0, "smoothness": 0.6, "background": "#1c1a17",
                "at": 0.0, "duration": 4.0, "lead": True, "entrance": "cut", "entrance_dur": 0.45, "stagger": "2f", "swap_style": "cut",
                "swap_dir": "up", "swap_dur": 0.3, "swap_every": None, "register": None, "fps": 30, "width": 1440, "height": 2560}
    backends = (B.LOCAL,)

    def check(self, p):
        cells = LY.cells(p["layout"])
        if len(p["panels"]) != len(cells):
            raise CapabilityError(f"split: layout {p['layout'] if isinstance(p['layout'], str) else 'custom'} has {len(cells)} panels; give {len(cells)} panels")
        rows = len({round(c[1], 4) for c in cells})
        if p["height"] > p["width"] and rows > 3:
            raise CapabilityError("split: more than three rows is too many on a phone")
        for k, pn in enumerate(p["panels"]):
            kind = pn.get("kind", "clips")
            if kind not in ("clips", "color"):
                raise CapabilityError("split: panel kind is clips or color")
            if kind == "clips" and not pn.get("items"):
                raise CapabilityError(f"split: panel {k + 1} needs items [{{clip, in}}]")
            for it in pn.get("items", []):
                if it.get("clip") not in CLIPS:
                    raise CapabilityError(f"split: an item's clip is one of v1..v8 (got {it.get('clip')!r})")
        if p["entrance"] not in ("cut", "slide") or p["swap_style"] not in ("cut", "slide"):
            raise CapabilityError("split: entrance cut|slide, swap_style cut|slide")
        if p["swap_dir"] not in ("left", "right", "up", "down"):
            raise CapabilityError("split: swap_dir is left, right, up or down")
        if not 0 <= float(p["gutter"]) <= 0.1 or not 0 <= float(p["margin"]) <= 0.2 or not 0 <= float(p["radius"]) <= 1:
            raise CapabilityError("split: gutter 0..0.1, margin 0..0.2, radius 0..1")
        if int(p["width"]) % 2 or int(p["height"]) % 2:
            raise CapabilityError("split: width and height even")
        S.register_of({"register": p["register"] or S.DEFAULT_REGISTER})

    def models(self, backend, params):
        return ["luigi/motion", "ffmpeg", "skia-python", "asset:client-footage"]

    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps = int(p["width"]), int(p["height"]), float(p["fps"])
        dur = float(p["duration"])
        ctx = context(inputs, fps, dur)
        at = S.anchor(p["at"], ctx)
        reg = p["register"] or S.DEFAULT_REGISTER
        rects = LY.panels(p["layout"], W, H, float(p["gutter"]), float(p["margin"]))
        stagger = S.seconds(p["stagger"], fps)
        bg = np.array(_rgb(p["background"]), np.uint8)
        for pn in p["panels"]:
            for it in pn.get("items", []):
                if it["clip"] not in inputs:
                    raise CapabilityError(f"split: clip {it['clip']} is not an input")
        # the motion spec: entrance per panel, swaps per panel; resolved once (register, anchors, hits)
        layers, hits, plan = [], [{"t": at, "kind": "split"}], []
        for k, (pn, r) in enumerate(zip(p["panels"], rects, strict=True)):
            t0 = at + k * stagger if p["entrance"] == "slide" else at
            tracks = {"enter": [{"t": t0, "v": 0.0 if p["entrance"] == "slide" else 1.0},
                                {"t": t0 + float(p["entrance_dur"]), "v": 1.0, "ease": "default"}]}
            swaps = []
            if pn.get("kind", "clips") == "clips" and len(pn["items"]) > 1:
                start = S.anchor(pn.get("swap_from", at), ctx)
                swaps = [t + k * stagger for t in LY.swap_times(pn.get("swap", "beat"), ctx, start, at + dur, p["swap_every"])]
                swaps = [t for t in swaps if t < dur - 1e-6]
            for t in swaps:
                hits.append({"t": t, "kind": "swap", "panel": k + 1})
            layers.append({"id": f"panel{k + 1}", "kind": "none", "tracks": tracks})
            plan.append({"panel": k + 1, "rect": list(r), "kind": pn.get("kind", "clips"), "swaps": [round(t, 4) for t in swaps],
                         "items": pn.get("items", [])})
        resolved = S.resolve({"fps": fps, "width": W, "height": H, "register": reg, "layers": layers,
                              "hits": [{"t": h["t"], "kind": h["kind"]} for h in hits]}, ctx)
        moves = resolved["layers"]
        swap_ease = S.resolve({"fps": fps, "register": reg, "layers": [{"id": "e", "kind": "none", "tracks": {"v": [{"t": 0, "v": 0.0},
                               {"t": 1, "v": 1.0, "ease": "default"}]}}]})["layers"][0]
        # sources: per panel item, opened when it first shows; reframe boxes on a first frame
        n = int(round(dur * fps))
        state: list[dict] = [{} for _ in p["panels"]]
        focus_cache: dict = {}
        lead_layer = None
        live = [pn for pn in p["panels"] if pn.get("items")]
        if p["lead"] and at > 0 and live:
            it = live[0]["items"][0]  # the first live panel's first clip leads in full frame
            lead_layer = Layer(inputs[it["clip"]], W, H, fps, float(it.get("in", 0.0)))
        overlay = Layer(inputs["overlay"], W, H, fps, 0.0) if "overlay" in inputs else None
        masks = [_panel_mask(r, W, H, float(p["radius"]), float(p["smoothness"])) for r in rects]
        rows, rows_idx, wobble, t_all = [], [], 0.0, 0.0
        sel = set(pick(n, 6))
        out = work / "split.mp4"
        with Writer(out, W, H, fps, "h264") as wr:
            for i in range(n):
                t = i / fps
                t0 = time.time()
                if t < at - 1e-9:
                    frame = lead_layer.frame(i)[..., :3] if lead_layer else np.broadcast_to(bg, (H, W, 3)).copy()
                else:
                    frame = np.broadcast_to(bg, (H, W, 3)).astype(np.float32).copy()
                    for k, (pn, r) in enumerate(zip(p["panels"], rects, strict=True)):
                        enter = float(S.state(moves[k], t)["enter"])
                        dx, dy = self._enter_offset(r, W, H, enter) if p["entrance"] == "slide" else (0, 0)
                        if t > at + float(p["entrance_dur"]) + (len(rects) - 1) * stagger + 1e-6 and (dx or dy):
                            wobble = max(wobble, abs(dx) + abs(dy))
                        tile = self._panel(k, pn, r, t, fps, inputs, state, plan[k]["swaps"], focus_cache, swap_ease, p, W, H, bg, at)
                        self._paste(frame, tile, masks[k], r, dx, dy, W, H)
                    if overlay is not None:
                        ov = overlay.frame(i - int(round(at * fps))).astype(np.float32)
                        a = ov[..., 3:4] / 255.0
                        frame = frame * (1 - a) + ov[..., :3] * a
                    frame = np.clip(frame, 0, 255).astype(np.uint8)
                t_all += time.time() - t0
                wr.write(frame)
                if i in sel:
                    rows.append(np.asarray(frame))
                    rows_idx.append(i)
        for st in state:
            for lay, _ in st.get("occ", {}).values():
                lay.close()
        if lead_layer:
            lead_layer.close()
        if overlay:
            overlay.close()
        strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        (work / "hits.json").write_text(json.dumps(resolved["hits"], indent=1), encoding="utf-8")
        (work / "plan.json").write_text(json.dumps({"panels": plan, "at": at, "register": reg}, indent=1), encoding="utf-8")
        layout_png(rects, W, H, work / "layout.png", [pl["kind"] for pl in plan])
        files = {"video": out, "strip": work / "strip.jpg", "hits": work / "hits.json", "plan": work / "plan.json", "layout": work / "layout.png"}
        small = min(min(r[2] / W, r[3] / H) for r in rects)
        m = {"frames": n, "panels": len(rects), "swaps": sum(len(pl["swaps"]) for pl in plan), "smallest_panel": round(small, 3),
             "border_wobble_px": round(wobble, 2), "seconds_per_frame": round(t_all / max(n, 1), 3), "at": round(at, 4)}
        notes = []
        if wobble > 0:
            notes.append(f"panel borders moved {wobble:.1f} px after the entrance")
        claims = [k for k, pn in enumerate(p["panels"]) if pn.get("kind") == "color"]
        if len(claims) > 1:
            notes.append("more than one calm claim panel: keep the claim in one panel")
        return Output(files=files, metrics=m, qc={"ok": wobble == 0, "notes": notes})

    @staticmethod
    def _enter_offset(r, W, H, enter: float) -> tuple[int, int]:
        """Slide in from the nearest frame edge: offset in px at entrance progress `enter`."""
        x, y, w, h = r
        dists = {"left": x + w, "right": W - x, "up": y + h, "down": H - y}
        side = min(dists, key=dists.get)
        d = dists[side] * (1.0 - enter)
        return {"left": (-int(round(d)), 0), "right": (int(round(d)), 0), "up": (0, -int(round(d))), "down": (0, int(round(d)))}[side]

    def _panel(self, k, pn, r, t, fps, inputs, state, swaps, focus_cache, swap_ease, p, W, H, bg, at):
        """Panel k's picture at t: occurrence idx (swaps passed) shows items[idx % len], each occurrence its own stream
        from the item's `in`, started when it first shows; a slide swap pushes the new one over the last."""
        x, y, w, h = r
        if pn.get("kind", "clips") == "color":
            return np.broadcast_to(np.array(_rgb(pn.get("fill", "#f3e6d3")), np.uint8), (h, w, 3)).astype(np.float32)
        occ = state[k].setdefault("occ", {})
        items = pn["items"]
        idx = sum(1 for s in swaps if s <= t + 1e-9)

        def tile(o):
            if o not in occ:
                it = items[o % len(items)]
                start = swaps[o - 1] if o else at
                occ[o] = (Layer(inputs[it["clip"]], W, H, fps, float(it.get("in", 0.0))), int(round(start * fps)))
            lay, f0 = occ[o]
            return self._tile(lay, int(round(t * fps)) - f0, items[o % len(items)], (k, o % len(items)), focus_cache, w, h)

        out = tile(idx)
        if p["swap_style"] == "slide" and idx:
            u = (t - swaps[idx - 1]) / max(float(p["swap_dur"]), 1e-6)
            if u < 1.0:
                out = _push(tile(idx - 1), out, float(S.value(swap_ease["tracks"]["v"], u)), p["swap_dir"])
        for o in [o for o in occ if o < idx - 1]:
            occ.pop(o)[0].close()
        return out

    @staticmethod
    def _tile(layer, j, item, key, focus_cache, w, h) -> np.ndarray:
        f = np.asarray(layer.frame(max(j, 0))[..., :3])
        H0, W0 = f.shape[:2]
        focus = item.get("focus", "auto")
        if focus == "auto":
            if key not in focus_cache:
                small = np.asarray(Image.fromarray(f).resize((180, int(180 * H0 / W0))))
                b = MT.blob(MT.saliency(small))
                focus_cache[key] = b["point"] if b else [0.5, 0.45]
            focus = focus_cache[key]
        x0, y0, cw, ch = LY.crop_box(W0, H0, w, h, focus, float(item.get("zoom", 1.0)))
        im = Image.fromarray(f).resize((w, h), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))
        return np.asarray(im).astype(np.float32)

    @staticmethod
    def _paste(frame, tile, mask, r, dx, dy, W, H):
        x, y, w, h = r
        x += dx
        y += dy
        X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if X1 <= X0 or Y1 <= Y0:
            return
        sub = tile[Y0 - y:Y1 - y, X0 - x:X1 - x]
        m = mask[Y0 - y:Y1 - y, X0 - x:X1 - x, None]
        frame[Y0:Y1, X0:X1] = frame[Y0:Y1, X0:X1] * (1 - m) + sub * m


def _rgb(c) -> tuple[int, int, int]:
    s = str(c).lstrip("#")
    if len(s) != 6:
        raise CapabilityError(f"split: colour {c!r} is #rrggbb")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _panel_mask(r, W, H, radius: float, smoothness: float) -> np.ndarray:
    x, y, w, h = r
    if radius <= 0:
        return np.ones((h, w), np.float32)
    return V.matte(V.squircle(0, 0, w, h, radius, smoothness), w, h)


def _push(old: np.ndarray, new: np.ndarray, e: float, d: str) -> np.ndarray:
    """The new tile pushing the old one out along d at eased progress e."""
    h, w = new.shape[:2]
    out = np.empty_like(new)
    if d in ("left", "right"):
        s = int(round(e * w))
        if d == "left":
            out[:, : w - s], out[:, w - s:] = old[:, s:], new[:, : s]
        else:
            out[:, s:], out[:, :s] = old[:, : w - s], new[:, w - s:]
    else:
        s = int(round(e * h))
        if d == "up":
            out[: h - s], out[h - s:] = old[s:], new[: s]
        else:
            out[s:], out[:s] = old[: h - s], new[h - s:]
    return out


def layout_png(rects, W, H, out, kinds) -> object:
    s = 300 / W
    im = Image.new("RGB", (300, int(H * s)), (28, 26, 23))
    d = ImageDraw.Draw(im)
    for k, (x, y, w, h) in enumerate(rects):
        d.rectangle([x * s, y * s, (x + w) * s, (y + h) * s], outline=(240, 150, 80), width=2,
                    fill=(243, 230, 211) if kinds[k] == "color" else (60, 58, 54))
        d.text((x * s + 8, y * s + 8), f"{k + 1} {kinds[k]}", fill=(20, 20, 20) if kinds[k] == "color" else (235, 235, 235))
    im.save(out)
    return out
