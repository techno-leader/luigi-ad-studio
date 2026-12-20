"""sting: a short logo sting (one to three seconds) for the end of a film, on the motion spec's eases.

    run("sting", {"logo": "logo_dark.png"}, {"style": "sweep", "background": "#f3e6d3", "tagline": "Made for today"})

Styles:
  mask    a rounded field (squircle, the brand colour) opens from the centre and the logo settles into it from a
          little larger and soft (scale 1.06 to 1, blur to sharp)
  sweep   the logo rises a touch and fades up, then a light sweep crosses it (screen band inside the logo's alpha)
  wipe    the logo is revealed left to right behind a soft edge while a thin rule draws under it
Each can carry a `tagline` (sentence case, large enough to read on a phone: Ravindra's P8.3 review), set in
`tagline_font` under the text role `tagline_role` (logo_sting_tagline: 64 to 80 px at 1440 wide, weight 400), that
fades up after the logo. `logo_width` sizes the logo (share of the frame width) and `center` places it: a sting is a
logo moment of its own, so it sits in the centre of the frame (Ravindra, P8.4 round 3). Give a `brand` only to put it
under the brand's placement rule for logos on other content (top centre or top right, `logo_position`). `logo_brand` (optional) says whose logo the image is: for a brand whose pack says its ads carry the parent's logo (`logo_in_ads`), another brand's logo or a file named for the brand itself is refused. Motion blur: sub-frames over a 180 degree shutter on frames that move more than half a pixel. The logo is never
stretched (uniform scale only).

Background: a colour, {"gradient": [top, bottom]}, "plate" (input `plate`, a still or footage; the last frame of the
film under the sting) or none (straight alpha in sting.mov only).

Outputs: sting.mp4, sting.mov (ProRes 4444 with alpha), strip.jpg, hits.json (logo lands, sweep). Metrics: frames,
style, logo size (px), seconds per frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import backends as B
from .. import brand as BR
from .. import imgops as IO
from ..contract import Capability, CapabilityError, Output
from ..motion import blur as MB
from ..motion import camera as CM
from ..motion import hyperframes as HF
from ..motion import spec as S
from ..motion import vector as V
from ..motion import wipes as WP
from ..registry import register
from ..videoio import Layer, Writer, pick, strip
from .motion import context

STYLES = ("mask", "sweep", "wipe")


@register
class Sting(Capability):
    name = "sting"
    version = "1.3"
    summary = "Logo sting (mask field, light sweep or wipe with a drawn rule) with an optional tagline, on the spec's eases, with motion blur and alpha"
    inputs = ("logo",)
    optional = ("plate", "beats")
    defaults = {"brands_root": None, "style": "sweep", "duration": 2.2, "at": 0.15, "logo_width": 0.5, "center": [0.5, 0.47], "brand": None, "logo_position": None, "logo_brand": None, "background": "#f3e6d3", "field": "#c2185b",
                "tagline": None, "tagline_font": "Newsreader", "tagline_size": 0.032, "tagline_weight": 400, "tagline_role": "logo_sting_tagline", "tagline_color": "#2a2420", "rule": "#2a2420",
                "register": "calm", "shutter": 180, "samples": 8, "fps": 30, "width": 1440, "height": 2560}
    backends = (B.LOCAL,)

    def check(self, p):
        # the tagline is set under its text role (Ravindra's text rules): size into the role's px range, weight the role's
        if p.get("tagline_role"):
            st = S.govern_text({"text_role": p["tagline_role"], "font": p["tagline_font"], "weight": p["tagline_weight"], "size": p["tagline_size"]},
                               p["width"], p["height"])
            p["tagline_font"], p["tagline_weight"], p["tagline_size"] = st["font"], st["weight"], st["size"]
        if p.get("brand"):
            BR.logo_position(p["brand"], p.get("logo_position"), p.get("brands_root"))  # the brand rule refuses any other spot
            BR.check_logo(p["brand"], p.get("logo_brand"), p.get("brands_root"))       # and a logo its ads may not carry
        if p["style"] not in STYLES:
            raise CapabilityError(f"sting: style is one of {', '.join(STYLES)}")
        if not 0.1 <= float(p["logo_width"]) <= 0.9:
            raise CapabilityError("sting: logo_width 0.1 to 0.9 of the frame width")
        if p["tagline"] and p["tagline_font"] not in HF.FONT_FILES:
            raise CapabilityError(f"sting: tagline_font is one of {', '.join(HF.FONT_FILES)}")
        if int(p["width"]) % 2 or int(p["height"]) % 2:
            raise CapabilityError("sting: width and height even")
        S.register_of({"register": p["register"]})

    def models(self, backend, params):
        out = ["luigi/motion", "ffmpeg", "skia-python", "asset:brand-logo"]
        return out + ([f"font:{params['tagline_font']}"] if params.get("tagline") else [])

    def tracks(self, p, ctx):
        at = S.anchor(p["at"], ctx)
        st = p["style"]
        tr: dict = {}
        if st == "mask":
            tr["field"] = [{"t": at, "v": 0.0}, {"t": at + 0.7, "v": 1.0, "ease": "default"}]
            tr["scale"] = [{"t": at + 0.25, "v": 1.06}, {"t": at + 1.1, "v": 1.0, "ease": "default"}]
            tr["blur"] = [{"t": at + 0.25, "v": 10.0}, {"t": at + 0.8, "v": 0.0, "ease": "default"}]
            tr["opacity"] = [{"t": at + 0.25, "v": 0.0}, {"t": at + 0.6, "v": 1.0, "ease": "linear"}]
            land = at + 1.1
        elif st == "sweep":
            tr["y"] = [{"t": at, "v": 0.012}, {"t": at + 0.8, "v": 0.0, "ease": "default"}]
            tr["opacity"] = [{"t": at, "v": 0.0}, {"t": at + 0.45, "v": 1.0, "ease": "linear"}]
            tr["sweep"] = [{"t": at + 0.75, "v": 0.0}, {"t": at + 1.55, "v": 1.0, "ease": "power1.inOut"}]
            land = at + 0.8
        else:
            tr["wipe"] = [{"t": at, "v": 0.0}, {"t": at + 0.9, "v": 1.0, "ease": "default_in_out"}]
            tr["rule"] = [{"t": at + 0.2, "v": 0.0}, {"t": at + 1.0, "v": 1.0, "ease": "default_in_out"}]
            land = at + 0.9
        if p["tagline"]:
            tr["tag"] = [{"t": land - 0.05, "v": 0.0}, {"t": land + 0.45, "v": 1.0, "ease": "default"}]
        return tr, land

    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps, dur = int(p["width"]), int(p["height"]), float(p["fps"]), float(p["duration"])
        ctx = context(inputs, fps, dur)
        tr, land = self.tracks(p, ctx)
        lay = S.resolve({"fps": fps, "register": p["register"], "layers": [{"id": "s", "kind": "none", "tracks": tr}]}, ctx)["layers"][0]
        if p.get("brand"):
            BR.check_logo(p["brand"], p.get("logo_brand"), p.get("brands_root"), inputs["logo"])   # by its file too
        logo = np.asarray(Image.open(inputs["logo"]).convert("RGBA"))
        logo = WP.trim(logo)
        lw = float(p["logo_width"]) * W
        sc = lw / logo.shape[1]
        img = CM.Image(logo)
        cx, cy = float(p["center"][0]) * W, float(p["center"][1]) * H
        lh = logo.shape[0] * sc
        if p.get("brand"):  # brand rule: the logo at the top of the screen, centre or right, from the edges (its brand pack)
            pos = BR.logo_position(p["brand"], p.get("logo_position"), p.get("brands_root"))
            mg = BR.edge_margin(p["brand"], W, p.get("brands_root"))
            fx, fy = (0.08 * W, 0.05 * H) if p["style"] == "mask" else (0.0, 0.0)  # the brand field's room round the logo
            cy = mg + fy + lh / 2
            cx = W / 2 if pos == "top_center" else W - mg - fx - lw / 2
        n = int(round(dur * fps))
        bg = self._background(p, inputs, W, H, fps)
        right = (cx + lw / 2) if p.get("brand") and BR.logo_position(p["brand"], p.get("logo_position"), p.get("brands_root")) == "top_right" else None
        tag = self._tagline(p, W, H, cy + lh / 2 + 0.03 * H, cx, right) if p["tagline"] else None
        out, mov = work / "sting.mp4", work / "sting.mov"
        rows, rows_idx, t_all = [], [], 0.0
        sel = set(pick(n, 6))
        with Writer(out, W, H, fps, "h264") as wr, Writer(mov, W, H, fps, "prores4444") as wa:
            for i in range(n):
                tic = time.time()
                t = i / fps
                offs = MB.offsets(fps, float(p["shutter"]), int(p["samples"]))
                a, b = S.state(lay, t + offs[0]), S.state(lay, t + offs[-1])
                moving = abs(a["scale"] - b["scale"]) * lw > 0.5 or abs(a["y"] - b["y"]) * H > 0.5 or abs(float(a.get("field", 0)) - float(b.get("field", 0))) > 0.002
                if not moving:
                    offs = [0.0]
                acc = None
                for o in offs:
                    f = self._draw(lay, t + o, img, sc, cx, cy, logo.shape, W, H, p, tag)
                    acc = f if acc is None else acc + f
                pm = acc / len(offs)
                al = pm[..., 3:4] / 255.0
                rgb = np.where(al > 1e-4, pm[..., :3] / np.maximum(al, 1e-4), 0)
                st = S.state(lay, t)
                if "sweep" in lay["tracks"] and 0 <= float(st["sweep"]) <= 1:
                    la = self._logo_alpha(st, img, sc, cx, cy, logo.shape, W, H)
                    rgb = CM.sheen(rgb, la, float(st["sweep"]), 0.18, 22.0, 0.6, (255, 250, 240))
                base = bg(i)
                comp = base * (1 - al) + rgb * al
                fr = np.clip(comp, 0, 255).astype(np.uint8)
                wr.write(fr)
                wa.write(np.concatenate([np.clip(rgb, 0, 255), np.clip(al * 255, 0, 255)], axis=2).astype(np.uint8))
                t_all += time.time() - tic
                if i in sel:
                    rows.append(fr)
                    rows_idx.append(i)
        strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        hits = [{"t": round(land, 4), "kind": "logo"}]
        if "sweep" in lay["tracks"]:
            hits.append({"t": round(lay["tracks"]["sweep"][0]["t"], 4), "kind": "sweep"})
        (work / "hits.json").write_text(json.dumps(hits, indent=1), encoding="utf-8")
        m = {"frames": n, "style": p["style"], "logo_px": [round(lw), round(lh)], "tagline": bool(p["tagline"]), "seconds_per_frame": round(t_all / max(n, 1), 3)}
        return Output(files={"video": out, "alpha": mov, "strip": work / "strip.jpg", "hits": work / "hits.json"}, metrics=m, qc={"ok": True, "notes": []})

    # ------------------------------------------------------------------------------------------------ drawing
    @staticmethod
    def _matrix(st, sc, cx, cy, shape, H):
        h, w = shape[:2]
        s = sc * float(st["scale"])
        return np.array([[s, 0, cx - w * s / 2], [0, s, cy + float(st["y"]) * H - h * s / 2], [0, 0, 1]], np.float64)

    def _logo_alpha(self, st, img, sc, cx, cy, shape, W, H):
        return CM.draw(img, self._matrix(st, sc, cx, cy, shape, H), W, H)[..., 3] / 255.0

    def _draw(self, lay, t, img, sc, cx, cy, shape, W, H, p, tag):
        """Premultiplied RGBA of everything but the background at t."""
        st = S.state(lay, t)
        sk = V._skia()
        frame = np.zeros((H, W, 4), np.float32)
        if "field" in lay["tracks"]:
            f = float(st["field"])
            if f > 0:
                lw_, lh_ = shape[1] * sc, shape[0] * sc
                extra = (0.03 + float(p["tagline_size"]) * 1.6) * H if p["tagline"] else 0.0
                w, h = (lw_ + 0.16 * W) * f, (lh_ + 0.1 * H + extra) * f
                ccy = cy + extra / 2
                path = V.squircle(cx - w / 2, ccy - h / 2, w, h, 0.5, 0.6)
                m = V.matte(path, W, H)[..., None]
                col = np.array(WP.hex_rgb(p["field"]), np.float32)
                frame = np.concatenate([col * m, 255 * m], axis=2)
        lg = CM.draw(img, self._matrix(st, sc, cx, cy, shape, H), W, H) * float(np.clip(st["opacity"], 0, 1))
        if float(st.get("blur", 0)) > 0.3:
            lg = IO.gauss(lg, float(st["blur"]) * W / 1080)
        if "wipe" in lay["tracks"]:
            u = float(st["wipe"])
            x0 = cx - shape[1] * sc / 2
            edge = x0 + u * (shape[1] * sc + 0.06 * W) - 0.03 * W
            ramp = np.clip((edge - np.arange(W, dtype=np.float32)) / (0.03 * W) + 0.5, 0, 1)
            lg = lg * ramp[None, :, None]
        frame = CM.over_pm(frame, lg)
        if "rule" in lay["tracks"] and float(st["rule"]) > 0:
            rw = shape[1] * sc * float(st["rule"])
            y = cy + shape[0] * sc / 2 + 0.018 * H
            surf = sk.Surface(W, H)
            c = surf.getCanvas()
            c.clear(sk.ColorTRANSPARENT)
            c.drawRect(sk.Rect.MakeXYWH(cx - shape[1] * sc / 2, y, rw, max(2.0, 0.0025 * H)), sk.Paint(AntiAlias=True, Color=sk.Color(*WP.hex_rgb(p["rule"]))))
            frame = CM.over_pm(frame, surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32))
        if tag is not None and "tag" in lay["tracks"]:
            v = float(np.clip(st["tag"], 0, 1))
            if v > 0:
                dy = int(round((1 - v) * 0.012 * H))
                tl = np.zeros_like(tag)
                tl[dy:] = tag[: H - dy] if dy else tag
                frame = CM.over_pm(frame, tl * v)
        return frame

    @staticmethod
    def _tagline(p, W, H, top, cx=None, right=None):
        sk = V._skia()
        font = HF.skia_font(p["tagline_font"], int(p["tagline_weight"]), float(p["tagline_size"]) * H)
        txt = str(p["tagline"])
        tw = font.measureText(txt)
        surf = sk.Surface(W, H)
        c = surf.getCanvas()
        c.clear(sk.ColorTRANSPARENT)
        x0 = right - tw if right is not None else (W / 2 if cx is None else cx) - tw / 2  # top right: the tagline ends where the logo ends
        c.drawString(txt, x0, top + float(p["tagline_size"]) * H, font, sk.Paint(AntiAlias=True, Color=sk.Color(*WP.hex_rgb(p["tagline_color"]))))
        return surf.makeImageSnapshot().toarray(colorType=sk.kRGBA_8888_ColorType, alphaType=sk.kPremul_AlphaType).astype(np.float32)

    @staticmethod
    def _background(p, inputs, W, H, fps):
        bgp = p["background"]
        if bgp == "plate":
            if "plate" not in inputs:
                raise CapabilityError("sting: background plate needs the plate input")
            lay = Layer(Path(inputs["plate"]), W, H, fps, 0.0)
            return lambda i: np.asarray(lay.frame(i))[..., :3].astype(np.float32)
        if isinstance(bgp, dict) and bgp.get("gradient"):
            c0, c1 = (np.array(WP.hex_rgb(c), np.float32) for c in bgp["gradient"][:2])
            yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
            g = np.broadcast_to(c0 * (1 - yy) + c1 * yy, (H, W, 3)).copy()
            return lambda i: g
        if bgp in (None, "none", "transparent"):
            z = np.zeros((H, W, 3), np.float32)
            return lambda i: z
        col = np.broadcast_to(np.array(WP.hex_rgb(bgp), np.float32), (H, W, 3)).copy()
        return lambda i: col
