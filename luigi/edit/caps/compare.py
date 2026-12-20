"""compare: a before and after slider. Two plates share one frame; a divider sweeps across on the spec's eases and
shows the after side behind it, with a handle and large Before and After labels.

    run("compare", {"before": "dry.mp4", "after": "oiled.mp4"},
        {"keys": [{"t": 0.3, "v": 0.92}, {"t": 1.6, "v": 0.08, "ease": "default_in_out"}, {"t": 2.6, "v": 0.5, "ease": "default"}]})

A before and after is a claim. Every use sets the `claim_review` gate flag (in the metrics, the qc notes and
claim.json): a person checks the claim, the footage behind it and the disclaimer before the film ships, and deliver
reports it. Nothing in the engine clears the flag.

Plates: stills or footage, each reframed on its own focus (`before_focus`, `after_focus`, shares) so the two match;
footage plays from `before_in` and `after_in`. `direction` horizontal (a vertical divider moving left and right, the
default) or vertical (a horizontal divider moving up and down). `keys` (anchors and eases as the spec) drives the
divider: 0 shows only after, 1 only before. The divider's travel gets the shutter's blur (a few sub-frame positions
averaged when it moves fast). Labels: sentence case, large (Ravindra's P8.3 review: type large, never all caps),
`labels` ["Before", "After"] (or Hebrew, set right to left by the text engine elsewhere), on soft pills, set under the
text role `label_role` (before_after_labels: 80 to 144 px at 1440 wide, weight 500).

Outputs: compare.mp4, strip.jpg, claim.json, hits.json. Metrics: frames, claim_review (always true), divider travel,
seconds per frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..motion import blur as MB
from ..motion import hyperframes as HF
from ..motion import layout as LY
from ..motion import spec as S
from ..motion import vector as V
from ..motion import wipes as WP
from ..registry import register
from ..videoio import Layer, Writer, pick, strip
from .motion import context

CLAIM = ("before and after is a claim: a person must approve the claim, the footage behind it and its disclaimer "
         "before this film ships (claim_review)")


@register
class Compare(Capability):
    name = "compare"
    version = "1.0"
    summary = ("Before and after slider: two matched plates, a divider on the spec's eases with motion blur, a handle and large sentence-case "
               "labels; sets the claim_review gate flag on every use")
    inputs = ("before", "after")
    optional = ("beats", "transcript", "edl")
    defaults = {"keys": [{"t": 0.3, "v": 0.94}, {"t": 1.7, "v": 0.06, "ease": "default_in_out"}, {"t": 2.7, "v": 0.5, "ease": "default"}],
                "direction": "horizontal", "labels": ["Before", "After"], "label_font": "Inter", "label_size": 0.036, "label_weight": 500, "label_role": "before_after_labels", "label_color": "#2a2420",
                "pill": "#fff8ee", "line": "#fff8ee", "line_width": 0.006, "handle": 0.045, "before_focus": [0.5, 0.5], "after_focus": [0.5, 0.5],
                "before_in": 0.0, "after_in": 0.0, "register": "standard", "shutter": 180, "duration": 3.4, "fps": 30, "width": 1440, "height": 2560}
    backends = (B.LOCAL,)

    def check(self, p):
        # the labels are set under their text role (Ravindra's text rules): size into the role's px range, weight the role's
        if p.get("label_role"):
            st = S.govern_text({"text_role": p["label_role"], "font": p["label_font"], "weight": p["label_weight"], "size": p["label_size"]},
                               p["width"], p["height"])
            p["label_font"], p["label_weight"], p["label_size"] = st["font"], st["weight"], st["size"]
        if p["direction"] not in ("horizontal", "vertical"):
            raise CapabilityError("compare: direction is horizontal or vertical")
        if not isinstance(p["keys"], list) or len(p["keys"]) < 2:
            raise CapabilityError("compare: keys is a list of at least two keyframes {t, v (0 after .. 1 before)}")
        for k in p["keys"]:
            if not 0.0 <= float(k["v"]) <= 1.0:
                raise CapabilityError("compare: divider keys run 0 (all after) to 1 (all before)")
        if len(p["labels"]) != 2:
            raise CapabilityError("compare: labels are two strings (before, after)")
        if p["label_font"] not in HF.FONT_FILES:
            raise CapabilityError(f"compare: label_font is one of {', '.join(HF.FONT_FILES)}")
        if int(p["width"]) % 2 or int(p["height"]) % 2:
            raise CapabilityError("compare: width and height even")

    def models(self, backend, params):
        return ["luigi/motion", "ffmpeg", "skia-python", "asset:client-footage", f"font:{params['label_font']}"]

    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps, dur = int(p["width"]), int(p["height"]), float(p["fps"]), float(p["duration"])
        ctx = context(inputs, fps, dur)
        lay = S.resolve({"fps": fps, "register": p["register"], "layers": [{"id": "div", "kind": "none", "tracks": {"progress": p["keys"]}}]}, ctx)
        div = lay["layers"][0]
        n = int(round(dur * fps))
        srcs = {k: Layer(Path(inputs[k]), *self._src_size(W, H), fps, float(p[f"{k}_in"])) for k in ("before", "after")}
        horiz = p["direction"] == "horizontal"
        out = work / "compare.mp4"
        rows, rows_idx, travel, t_all = [], [], 0.0, 0.0
        sel = set(pick(n, 6))
        prev = None
        overlay_cache: dict = {}
        with Writer(out, W, H, fps, "h264") as wr:
            for i in range(n):
                tic = time.time()
                t = i / fps
                fb = self._frame(srcs["before"], i, W, H, p["before_focus"])
                fa = self._frame(srcs["after"], i, W, H, p["after_focus"])
                offs = MB.offsets(fps, float(p["shutter"]), 6)
                pos = [float(S.value(div["tracks"]["progress"], t + o)) for o in offs]
                speed = abs(pos[-1] - pos[0]) * (W if horiz else H)
                if speed < 1.0:
                    pos = [float(S.value(div["tracks"]["progress"], t))]
                cur = float(S.value(div["tracks"]["progress"], t))
                if prev is not None:
                    travel += abs(cur - prev)
                prev = cur
                # the before side is left of (or above) the divider: a coverage ramp averaged over the shutter
                axis = np.arange(W if horiz else H, dtype=np.float32) + 0.5
                cover = np.mean([np.clip((v * (W if horiz else H)) - axis + 0.5, 0, 1) for v in pos], axis=0)
                m = cover[None, :, None] if horiz else cover[:, None, None]
                frame = fa * (1 - m) + fb * m
                frame = self._overlay(frame, pos, p, W, H, horiz, overlay_cache)
                fr = np.clip(frame, 0, 255).astype(np.uint8)
                t_all += time.time() - tic
                wr.write(fr)
                if i in sel:
                    rows.append(fr)
                    rows_idx.append(i)
        for s in srcs.values():
            s.close()
        strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        claim = {"claim_review": True, "reason": CLAIM, "labels": p["labels"], "before": Path(inputs["before"]).name, "after": Path(inputs["after"]).name}
        (work / "claim.json").write_text(json.dumps(claim, indent=1), encoding="utf-8")
        hits = [{"t": round(float(k["t"]) if not isinstance(k["t"], str) else S.anchor(k["t"], ctx), 4), "kind": "slide"} for k in p["keys"]]
        (work / "hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        m = {"frames": n, "claim_review": True, "gates": ["claim_review"], "divider_travel": round(travel, 3), "seconds_per_frame": round(t_all / max(n, 1), 3)}
        return Output(files={"video": out, "strip": work / "strip.jpg", "claim": work / "claim.json", "hits": work / "hits.json"},
                      metrics=m, qc={"ok": True, "notes": [CLAIM], "gates": ["claim_review"]})

    @staticmethod
    def _src_size(W, H):
        return W, H

    @staticmethod
    def _frame(layer, i, W, H, focus):
        f = np.asarray(layer.frame(i))[..., :3]
        if focus == [0.5, 0.5] or focus == (0.5, 0.5):
            return f.astype(np.float32)
        from PIL import Image

        x0, y0, cw, ch = LY.crop_box(W, H, W, H, focus, 1.08)
        return np.asarray(Image.fromarray(f).resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch))).astype(np.float32)

    def _overlay(self, frame, pos, p, W, H, horiz, cache):
        """The divider line (motion blurred like the plates), the round handle with arrows, the two labels."""
        sk = V._skia()
        surf = sk.Surface(W, H)
        c = surf.getCanvas()
        c.clear(sk.ColorTRANSPARENT)
        lw = float(p["line_width"]) * W
        col = WP.hex_rgb(p["line"])
        n = len(pos)
        for v in pos:
            x = v * (W if horiz else H)
            paint = sk.Paint(AntiAlias=True, Color=sk.Color(*col, int(round(255 / n))))
            if horiz:
                c.drawRect(sk.Rect.MakeXYWH(x - lw / 2, 0, lw, H), paint)
            else:
                c.drawRect(sk.Rect.MakeXYWH(0, x - lw / 2, W, lw), paint)
        v = float(np.mean(pos))
        r = float(p["handle"]) * W
        cx, cy = (v * W, H * 0.5) if horiz else (W * 0.5, v * H)
        c.drawCircle(cx, cy, r, sk.Paint(AntiAlias=True, Color=sk.Color(*col)))
        ink = WP.hex_rgb(p["label_color"])
        ap = sk.Paint(AntiAlias=True, Color=sk.Color(*ink))
        a = r * 0.42
        for sgn in (-1, 1):
            path = sk.Path()
            if horiz:
                path.moveTo(cx + sgn * r * 0.25, cy - a * 0.8)
                path.lineTo(cx + sgn * (r * 0.25 + a), cy)
                path.lineTo(cx + sgn * r * 0.25, cy + a * 0.8)
            else:
                path.moveTo(cx - a * 0.8, cy + sgn * r * 0.25)
                path.lineTo(cx, cy + sgn * (r * 0.25 + a))
                path.lineTo(cx + a * 0.8, cy + sgn * r * 0.25)
            path.close()
            c.drawPath(path, ap)
        # labels: before on the before side, after on the other, each fading as its side closes
        if "font" not in cache:
            cache["font"] = HF.skia_font(p["label_font"], int(p["label_weight"]), float(p["label_size"]) * H)
            cache["font"].setEmbolden(False)
        font = cache["font"]
        for k, (txt, side) in enumerate(zip(p["labels"], (v, 1 - v), strict=True)):
            vis = float(np.clip((side - 0.12) / 0.1, 0, 1))
            if vis <= 0 or not str(txt).strip():          # a label struck on the plan draws no pill
                continue
            tw = font.measureText(txt)
            fh = float(p["label_size"]) * H
            padx, pady = fh * 0.7, fh * 0.42
            if horiz:
                x = W * 0.06 if k == 0 else W * 0.94 - tw - 2 * padx
                y = H * 0.07
            else:
                x = W / 2 - tw / 2 - padx
                y = H * 0.06 if k == 0 else H * 0.94 - fh - 2 * pady
            rect = sk.RRect.MakeRectXY(sk.Rect.MakeXYWH(x, y, tw + 2 * padx, fh + 2 * pady), (fh + 2 * pady) / 2, (fh + 2 * pady) / 2)
            c.drawRRect(rect, sk.Paint(AntiAlias=True, Color=sk.Color(*WP.hex_rgb(p["pill"]), int(235 * vis))))
            c.drawString(txt, x + padx, y + pady + fh * 0.8, font, sk.Paint(AntiAlias=True, Color=sk.Color(*ink, int(255 * vis))))
        ov = surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32)
        a_ = ov[..., 3:4] / 255.0
        return frame * (1 - a_) + ov[..., :3]  # premultiplied over
