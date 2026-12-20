"""product: a product's 3D model (GLB from the model registry) moved on the motion spec and rendered by
HyperFrames' three.js: spin, rise and settle, reveal, ingredient motion, a light sweep and the packshot endcard.

    run("product", {}, {"sku": "<bottle sku>", "mode": "spin", "spin": {"turns": 1}})
    run("product", {"plate": "counter.mp4"}, {"sku": "<sku>", "mode": "rise", "background": "plate"})
    run("product", {}, {"sku": "<bottle sku>", "mode": "ingredients", "ingredients": {"style": "orbit", "sku": "<ingredient sku>"}})
    run("product", {"i1": "logo.png"}, {"sku": "<sku>", "mode": "packshot",
        "endcard": {"headline": "Your headline", "sub": "Your sub line", "offer": "20% off today", "logo": "i1"}})

The model comes from the brand packs' models.json by `sku` (fetched from OneDrive to the local model cache, a
.blend exported once with headless Blender); the registry check (scale, label direction, stretch, mirroring) must
pass, or the call is refused (`allow_unchecked` for R&D only). The product is normalised to its height and stands
in `box` [x, y, w, h] (shares of the frame; its height is box h), shot with a long lens (fov 20 degrees by default,
30 at most: a wide lens bends the label) that shifts rather than tilts, so verticals stay vertical.

Modes (each a set of tracks on the product layer, on the film's register):
  spin         `turns` full turns ending on the label front, an optional `tilt` lean that settles
  rise         rises from `from` (share of the frame below its rest) with a small turn, passes its rest by the
               register's overshoot and settles (the spec's overshoot helper); the shadow stays on the floor
  reveal       `style` clip (the pack rises out of a line, clipped below it), light (from dark to lit, with the sweep)
               or turn (turns in from side-on while it fades up)
  ingredients  pieces orbit, fall or settle round the product (product/ingredients.py): a registry SKU (a 3D piece,
               a seed) or a cut-out image slot (a sprite)
  packshot     the endcard: the product rises and settles, the sweep crosses it, then the headline, sub line, offer
               and logo come in (staggered, large type, sentence case; the type sits clear of the pack); with
               `ingredients` the pieces drop in as the pack lands
               (endcard `logo_brand`, optional: whose logo the image is; for a brand whose ads carry the parent's logo,
               `logo_in_ads` in its pack, another brand's logo or a file named for the brand itself is refused)
  hold         the product still (for a light sweep or a camera move over it)

Light sweep (`sweep`: {at, dur, sheen, strength}): a narrow spot light travels across the pack in 3D (a real
specular pass on glass and print) and, with `sheen`, a soft screen band crosses the product's alpha.

Background: a colour, {"gradient": [top, bottom]}, "plate" (the `plate` input, still or footage) or none
(transparent: use product.mov). Motion blur: HyperFrames' 180 degree shutter (the spec default).

Product-safe: scale is uniform (the pack is never stretched), every hold ends on the label front (spin a whole number
of turns from the front), the lens is long, the product stays inside the frame at rest (2% margin), and the registry
check passed. Each is reported; a failure is a qc note.

Outputs: product.mp4 (over the background), product.mov (ProRes 4444, straight alpha: product, ingredients and its
shadow only), graphics.mov when there is type, strip.jpg, resolved.json, hits.json, check.json (the registry check).
Metrics: frames, mode, sku, label front at end, end spin, product height at rest (px), lens, ingredient pieces,
render seconds.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .. import backends as B
from .. import brand as BR
from ..contract import Capability, CapabilityError, Output
from ..motion import camera as CM
from ..motion import spec as S
from ..motion import wipes as WP
from ..product import blender_jobs as BJ
from ..product import ingredients as ING
from ..product import models as MR
from ..registry import register
from ..videoio import Layer, Writer, pick, strip
from .motion import IMAGES, Motion, context

MODES = ("spin", "rise", "reveal", "ingredients", "packshot", "hold")
SPIN = {"turns": 1.0, "dur": "auto", "tilt": 0.0, "ease": "default_in_out", "hold": 0.6}
RISE = {"from": 0.5, "dur": 1.1, "turn": -35.0, "overshoot": "default", "ease": "default"}
REVEAL = {"style": "clip", "dur": 1.4}
INGREDIENTS = {"style": "orbit", "sku": None, "sprite": None, "count": 24, "size": "true", "seed": 7, "surface": "linen",
               "time_scale": 0.3}
ENDCARD = {"headline": None, "sub": None, "offer": None, "logo": None, "font": "Newsreader", "sub_font": "Inter", "color": "#2a2420",
           "accent": "#c2185b", "offer_text": "#ffffff", "at": None, "layout": "below", "brand": None, "logo_position": None, "logo_brand": None}


def brand_of(sku: str | None, ec: dict, root=None) -> str:
    """The brand whose logo rule applies: the endcard's `brand`, else the brand the model registry gives the SKU.
    `root`: the workspace whose brand packs are read (the `brands_root` parameter; none: LUIGI_WORKSPACE)."""
    from ... import brandpack

    b = ec.get("brand") or brandpack.find((MR.entry(sku, root) if sku else {}).get("brand"), root)
    if not b:
        raise CapabilityError("product: endcard.brand names the brand pack whose logo rule applies (the SKU's registry entry names none)")
    return b


def ingredients_of(p: dict) -> dict:
    """The ingredient settings, the piece defaulting to the ingredient the model registry gives the product."""
    ing = merged(p, "ingredients", INGREDIENTS)
    if not ing.get("sku") and not ing.get("sprite") and p.get("sku"):
        ing["sku"] = MR.entry(p["sku"], p.get("brands_root")).get("ingredient")
    return ing


def merged(p: dict, key: str, base: dict) -> dict:
    return {**base, **(p.get(key) or {})}


@register
class Product(Capability):
    name = "product"
    version = "1.5"
    summary = ("Product GLBs from the model registry (scale and label checks) moved on the motion spec and rendered by HyperFrames' three.js: "
               "spin, rise and settle, reveal (clip, light, turn), ingredient motion (3D pieces or cut-outs orbit, fall, settle), light sweep "
               "(3D spot and sheen), packshot endcard; long lens, uniform scale, holds on the label front")
    inputs = ()
    optional = ("plate", "beats", "transcript", "edl", "render", *IMAGES, "m1", "m2")
    defaults = {"brands_root": None, "sku": None, "mode": "spin", "duration": 3.0, "at": 0.25, "box": None, "fov": 20.0, "shadow": 0.28, "exposure": 1.0, "env": 1.0,
                "background": "#f3e6d3", "register": None, "spin": {}, "rise": {}, "reveal": {}, "ingredients": {}, "endcard": {}, "sweep": None,
                "graphics": [], "set": None, "renderer": "blender", "job": None, "workers": 4, "allow_unchecked": False, "fps": 30, "width": 1440, "height": 2560}
    backends = (B.LOCAL,)

    def check(self, p):
        if not p["sku"]:
            raise CapabilityError("product: sku names a model in the registry (the brand packs' models.json)")
        MR.entry(p["sku"], p.get("brands_root"))
        if p["renderer"] not in ("preview", "blender"):
            raise CapabilityError("product: renderer is preview (three.js in HyperFrames, for looks and timing) or blender (the final 3D)")
        if p["mode"] not in MODES:
            raise CapabilityError(f"product: mode is one of {', '.join(MODES)}")
        if not 8 <= float(p["fov"]) <= 30:
            raise CapabilityError("product: fov 8 to 30 degrees (a wider lens bends the label)")
        if int(p["width"]) % 2 or int(p["height"]) % 2 or float(p["duration"]) <= 0:
            raise CapabilityError("product: width and height even, duration > 0")
        if p["mode"] == "ingredients":
            ing = ingredients_of(p)
            if ing["style"] not in ING.STYLES:
                raise CapabilityError(f"product: ingredient style is one of {', '.join(ING.STYLES)}")
            if not ing.get("sprite") and not ing.get("sku"):
                raise CapabilityError("product: ingredients need a registry sku (3D piece) or a sprite image slot")
        S.register_of({"register": p["register"] or "standard"})
        ec = p.get("endcard") or {}
        if ec.get("logo"):
            BR.logo_position(brand_of(p["sku"], ec, p.get("brands_root")), ec.get("logo_position"), p.get("brands_root"))  # the brand rule refuses any other spot
            BR.check_logo(brand_of(p["sku"], ec, p.get("brands_root")), ec.get("logo_brand"), p.get("brands_root"))       # and a logo its ads may not carry

    def models(self, backend, params):
        out = ["mrdoob/three.js", "heygen-com/hyperframes", "luigi/motion", "ffmpeg", "skia-python", "asset:product-models"]
        if params.get("endcard"):
            out += [f"font:{params['endcard'].get('font', 'Newsreader')}", f"font:{params['endcard'].get('sub_font', 'Inter')}"]
        return out

    # ------------------------------------------------------------------------------------------------ the spec
    @staticmethod
    def piece_size(ing, e, root=None):
        """An ingredient piece's length as a share of the pack's height. "true": its real length (dims_mm) over the
        pack's real height (height_mm), so a 4.7 mm seed is 3.4% of a 140 mm bottle."""
        if ing["size"] != "true":
            return float(ing["size"])
        if ing.get("sprite"):
            raise CapabilityError("product: a sprite ingredient needs a numeric size (its length as a share of the pack's height)")
        pe = MR.entry(ing["sku"], root)
        if not e.get("height_mm") or not pe.get("dims_mm"):
            raise CapabilityError(f"product: true scale needs height_mm on {e.get('name')} and dims_mm on {pe.get('name')} in the registry")
        return max(pe["dims_mm"]) / float(e["height_mm"])

    @staticmethod
    def set_of(p):
        """The lit set for the 3D pass: the given `set`, or for reveal behind a ledge in front of the pack."""
        st_ = dict(p.get("set") or {})
        if p["mode"] == "reveal" and merged(p, "reveal", REVEAL)["style"] == "behind":
            st_.setdefault("ledge", {"top": 0.05, "front": 1.2, "back": 0.24, "height": 1.6})
        return st_ or None

    def box(self, p, W, H):
        if p["box"]:
            return [float(v) for v in p["box"]]
        if p["mode"] == "packshot":
            # the pack sits under the logo's slot (brand rule: logo top centre or top right, from the screen edge)
            return [0.3, 0.115, 0.4, 0.42] if H > W * 1.5 else [0.33, 0.13, 0.34, 0.43]
        return [0.28, 0.22, 0.44, 0.52] if H > W * 1.5 else [0.3, 0.16, 0.4, 0.62]

    def product_tracks(self, p, ctx, fps):
        """The product layer's tracks for the mode, plus the moments that matter (rest, end of the move)."""
        mode, at = p["mode"], S.anchor(p["at"], ctx)
        tr: dict = {}
        helpers: dict = {}
        rest = at
        if mode == "spin":
            sp = merged(p, "spin", SPIN)
            # auto: the spin ends `hold` seconds before the film ends, on the label front, at most 2.6 s long
            d = min(2.6, float(p["duration"]) - at - float(sp["hold"])) if sp["dur"] == "auto" else S.seconds(sp["dur"], fps)
            if d <= 0.2:
                raise CapabilityError("product: the film is too short for the spin (raise duration or lower at)")
            tr["spin"] = [{"t": at, "v": -360.0 * float(sp["turns"])}, {"t": at + d, "v": 0.0, "ease": sp["ease"]}]
            if float(sp["tilt"]):
                tr["tilt"] = [{"t": at, "v": 0.0}, {"t": at + d * 0.45, "v": float(sp["tilt"]), "ease": "default_in_out"},
                              {"t": at + d, "v": 0.0, "ease": "default_in_out"}]
            rest = at + d
        elif mode in ("rise", "packshot"):
            rs = merged(p, "rise", RISE)
            d = S.seconds(rs["dur"], fps)
            tr["y"] = [{"t": at, "v": float(rs["from"])}, {"t": at + d, "v": 0.0, "ease": rs["ease"]}]
            tr["spin"] = [{"t": at, "v": float(rs["turn"])}, {"t": at + d * 1.15, "v": 0.0, "ease": "default"}]
            tr["opacity"] = [{"t": at, "v": 0.0}, {"t": at + 0.18, "v": 1.0, "ease": "linear"}]
            if rs["overshoot"] not in (None, 0, 0.0, False):
                helpers["overshoot"] = {"track": "y", "amount": rs["overshoot"]}
            rest = at + d * 1.15 + 0.3
        elif mode == "reveal":
            rv = merged(p, "reveal", REVEAL)
            d = S.seconds(rv["dur"], fps)
            if rv["style"] == "clip":
                tr["reveal"] = [{"t": at, "v": 0.0}, {"t": at + d, "v": 1.0, "ease": "default"}]
                tr["y"] = [{"t": at, "v": 0.035}, {"t": at + d, "v": 0.0, "ease": "default"}]
            elif rv["style"] == "light":
                tr["light"] = [{"t": at, "v": 0.0}, {"t": at + d, "v": 1.0, "ease": "power2.inOut"}]
                tr["opacity"] = [{"t": at, "v": 0.0}, {"t": at + d * 0.5, "v": 1.0, "ease": "linear"}]
                tr["spin"] = [{"t": at, "v": -18.0}, {"t": at + d, "v": 0.0, "ease": "default"}]
            elif rv["style"] == "turn":
                tr["spin"] = [{"t": at, "v": 100.0}, {"t": at + d, "v": 0.0, "ease": "default"}]
                tr["opacity"] = [{"t": at, "v": 0.0}, {"t": at + d * 0.35, "v": 1.0, "ease": "linear"}]
                tr["scale"] = [{"t": at, "v": 0.94}, {"t": at + d, "v": 1.0, "ease": "default"}]
            elif rv["style"] == "behind":  # up from behind the set's ledge (its edge hides the pack's base), settling
                tr["y"] = [{"t": at, "v": 1.08 * self.box(p, int(p["width"]), int(p["height"]))[3]}, {"t": at + d, "v": 0.0, "ease": "power3.out"}]
            else:
                raise CapabilityError("product: reveal style is clip, light, turn or behind")
            rest = at + d
        elif mode == "ingredients":
            tr["spin"] = [{"t": at, "v": -24.0}, {"t": at + 1.6, "v": 0.0, "ease": "default"}]
            rest = at + 1.6
        sw = p.get("sweep")
        if mode == "reveal" and merged(p, "reveal", REVEAL)["style"] == "light" and not sw:
            sw = {"at": at + S.seconds(merged(p, "reveal", REVEAL)["dur"], fps) * 0.5, "dur": 1.0}
        if mode == "packshot" and not sw:
            sw = {"at": rest, "dur": 1.0, "sheen": True}
        if sw:
            a = S.anchor(sw.get("at", rest), ctx)
            tr["sweep"] = [{"t": a, "v": 0.0}, {"t": a + S.seconds(sw.get("dur", 1.0), fps), "v": 1.0, "ease": sw.get("ease", "power1.inOut")}]
        return tr, helpers, rest, sw

    def endcard_layers(self, p, rest, box, W, H, fps):
        """Headline, sub line, offer and logo for the packshot: large, sentence case, staggered after the product
        lands, laid out clear of the pack (below it on 9:16 and 4:5)."""
        ec = merged(p, "endcard", ENDCARD)
        t = float(ec["at"]) if ec["at"] is not None else rest - 0.1
        y = box[1] + box[3] + 0.035  # under the pack's base (and its shadow)
        tall = H > W * 1.5
        L = []

        def rise(i, start):
            return {"opacity": [{"t": start, "v": 0.0}, {"t": start + 0.35, "v": 1.0, "ease": "linear"}],
                    "y": [{"t": start, "v": 0.025}, {"t": start + 0.6, "v": 0.0, "ease": "default"}]}

        def lines(text, size, width, em):  # an estimate of the lines a balanced block takes (em: average glyph width in ems)
            return max(1, -(-len(str(text)) * size * em * H / W // width))

        k = 0
        if ec["headline"]:
            hs = S.role_size("endcard_headline", 0.04 if tall else 0.05, W, H)
            hb = hs * (0.15 + 1.08 * lines(ec["headline"], hs, 0.88, 0.47))
            L.append({"id": "headline", "kind": "text", "text": ec["headline"], "box": [0.06, y, 0.88, hb],
                      "style": {"font": ec["font"], "size": hs, "color": ec["color"], "weight": 500, "leading": 1.08, "wrap": "balance",
                                "text_role": "endcard_headline"},
                      "tracks": rise(k, t + 0.08 * k)})
            y += hb + 0.012
            k += 1
        if ec["sub"]:
            ss = S.role_size("endcard_sub_line", 0.024 if tall else 0.029, W, H)
            sb = ss * (0.35 + 1.25 * lines(ec["sub"], ss, 0.84, 0.45))
            L.append({"id": "sub", "kind": "text", "text": ec["sub"], "box": [0.08, y, 0.84, sb],
                      "style": {"font": ec["sub_font"], "size": ss, "color": ec["color"], "weight": 400, "leading": 1.25, "wrap": "balance",
                                "text_role": "endcard_sub_line"},
                      "tracks": rise(k, t + 0.12 * k)})
            y += sb + 0.02
            k += 1
        if ec["offer"]:
            os_ = S.role_size("endcard_offer_pill", 0.03 if tall else 0.034, W, H)
            bw = min(0.8, 0.16 + len(ec["offer"]) * os_ * 0.5 * H / W)
            pill = [0.5 - bw / 2, y, bw, os_ * 2.1]
            L.append({"id": "offer_pill", "kind": "rect", "box": pill, "style": {"fill": ec["accent"], "radius": 0.5},
                      "tracks": {**rise(k, t + 0.12 * k), "scale": [{"t": t + 0.12 * k, "v": 0.92}, {"t": t + 0.12 * k + 0.5, "v": 1.0, "ease": "back.out(1.6)"}]}})
            L.append({"id": "offer", "kind": "text", "text": ec["offer"], "box": pill,
                      "style": {"font": ec["sub_font"], "size": os_, "color": ec["offer_text"], "weight": 500, "text_role": "endcard_offer_pill"}, "tracks": rise(k, t + 0.12 * k)})
            y += os_ * 2.1 + 0.025
            k += 1
        if ec["logo"]:  # brand rule: top centre or top right of the screen (its brand pack), never under the type
            lb, lpos = BR.logo_box(brand_of(p["sku"], ec, p.get("brands_root")), ec["logo_position"], W, H, p.get("brands_root"))
            L.append({"id": "logo", "kind": "image", "src": ec["logo"], "box": lb, "style": {"fit": "contain", "position": lpos},
                      "tracks": rise(k, t + 0.12 * k)})
        return L

    # ------------------------------------------------------------------------------------------------ run
    def execute(self, inputs, params, backend, work):
        p = params
        W, H, fps, dur = int(p["width"]), int(p["height"]), float(p["fps"]), float(p["duration"])
        ctx = context(inputs, fps, dur)
        ec0 = p.get("endcard") or {}
        if ec0.get("logo") and ec0["logo"] in inputs:  # a logo the brand's ads may not carry (its pack's logo_in_ads), by its file too
            BR.check_logo(brand_of(p["sku"], ec0, p.get("brands_root")), ec0.get("logo_brand"), p.get("brands_root"), inputs[ec0["logo"]])
        reg = p["register"] or "standard"
        # ---- the model and its registry check
        glb = Path(inputs["m1"]) if "m1" in inputs else MR.local_path(p["sku"], root=p.get("brands_root"))
        chk = MR.check(p["sku"], glb, p.get("brands_root"))
        (work / "check.json").write_text(json.dumps(chk, indent=1, default=str), encoding="utf-8")
        if not chk["ok"] and not p["allow_unchecked"]:
            raise CapabilityError(f"product: {p['sku'] or glb.name} failed the model registry check: {'; '.join(chk['notes'])}")
        box = self.box(p, W, H)
        tracks, helpers, rest, sw = self.product_tracks(p, ctx, fps)
        e = MR.entry(p["sku"], p.get("brands_root"))
        prod = {"id": "p", "kind": "model", "src": "m1", "box": box, "front_yaw": float(chk.get("front_yaw") or 0.0), "shadow": float(p["shadow"]),
                "camera": {"fov": float(p["fov"])}, "env": float(p["env"]), "exposure": float(p["exposure"]), "tracks": tracks, **helpers}
        if e.get("materials"):
            prod["materials"] = e["materials"]
        st_ = self.set_of(p)
        if st_:
            prod["set"] = st_
        if sw and sw.get("spot") is False:
            prod["sweep_spot"] = False  # the soft band alone, no round highlight from the 3D spot
        layers3d = [prod]
        models_in = {"m1": glb}
        pieces = 0
        if p["mode"] == "ingredients" or (p["mode"] == "packshot" and p.get("ingredients")):
            ing = ingredients_of(p)
            at = S.anchor(p["at"], ctx) if p["mode"] == "ingredients" else max(0.0, rest - 0.7)
            if ing.get("sprite"):
                src, kind = ing["sprite"], "sprite"
            else:
                models_in["m2"] = Path(inputs["m2"]) if "m2" in inputs else MR.local_path(ing["sku"], root=p.get("brands_root"))
                src, kind = "m2", "model"
            kw = {"kind": kind, "size": self.piece_size(ing, e, p.get("brands_root")), "seed": int(ing["seed"])}
            if ing["style"] == "orbit":
                kw.update(t0=at, t1=dur, fps=fps)
            elif ing["style"] == "fall":
                kw.update(t0=max(0.0, at - 0.2), t1=dur)
            else:  # settle: the rigid-body pour at true scale (product/ingredients.py simulate)
                pe = MR.entry(ing["sku"], p.get("brands_root")) if not ing.get("sprite") else {}
                kw.update(t0=at + 0.2, t1=dur, fps=fps, product_mm=float(e.get("height_mm") or 140.0),
                          dims_mm=tuple(pe.get("dims_mm") or (3.45, 4.74, 3.19)), radius=0.5 / float(e.get("aspect") or 3.0),
                          surface=ing["surface"], time_scale=float(ing["time_scale"]))
            for k in ("radius", "height", "tilt", "turns_per_s", "stagger", "drop", "spread", "ring", "top"):
                if k in ing:
                    kw[k] = ing[k]
            layers3d += ING.build(ing["style"], int(ing["count"]), src, parent="p", **kw)
            pieces = int(ing["count"])
        spec3d = {"fps": fps, "width": W, "height": H, "duration": dur, "register": reg, "layers": layers3d}
        images = {k: v for k, v in inputs.items() if k in IMAGES}
        t_start = time.time()
        if p["renderer"] == "blender":
            # Ravindra (round 2): 3D renders are Blender's. Luigi plans the move and writes the job; the Blender host
            # renders it (RGBA) and the render comes back as the `render` input for the composite.
            resolved = S.resolve(spec3d, ctx)
            jid = (p.get("job") or {}).get("id") or f"product_{p['sku']}_{p['mode']}"
            jout = (p.get("job") or {}).get("out") or f"Luigi_Editing_Engine_P8_25Nov26/blender/{jid}"
            job = BJ.build(jid, resolved, {**{k: v for k, v in e.items() if k != "_file"}, "sku": p["sku"]}, MR.od_path(p["sku"], p.get("brands_root")), W, H, fps, dur, jout, prod.get("set"),
                           notes=list((p.get("job") or {}).get("notes") or []))
            jpath = BJ.write(job, work / "blender_job.json")
            if "render" not in inputs:
                return Output(files={"blender_job": jpath}, metrics={"renderer": "blender", "frames": job["frames"], "job": jid, "waiting": True},
                              qc={"ok": False, "notes": ["3D is rendered by Blender: send blender_job.json to the Blender host, then run again "
                                                         "with its RGBA render as the `render` input"]})
            motion3d = work / ("blender_render" + Path(inputs["render"]).suffix.lower())
            shutil.copyfile(inputs["render"], motion3d)
            project3d = jpath
            got = BJ.render_frames(motion3d)
            if got != job["frames"]:  # exact: a short render would silently hold its last frame
                raise CapabilityError(f"product: the Blender render has {got} frames, the job {job['frames']}")
            rfps = BJ.render_fps(motion3d)
            if got > 1 and (rfps is None or abs(rfps - float(job["fps"])) > 0.01):  # 30 frames at 24 fps plays at 0.8x
                raise CapabilityError(f"product: the Blender render runs at {f'{rfps:g}' if rfps is not None else 'an unknown'} fps, the job at {job['fps']:g}")
        else:
            pr = Motion().execute({**images, **models_in, **({k: inputs[k] for k in ("beats", "transcript", "edl") if k in inputs})},
                                  {"spec": spec3d, "workers": int(p["workers"]), "blur_check": False}, backend, _sub(work, "pass3d"))
            resolved = json.loads(Path(pr.files["resolved"]).read_text(encoding="utf-8"))
            motion3d, project3d = Path(pr.files["motion"]), Path(pr.files["project"])
        gl = list(p["graphics"])
        if p["mode"] == "packshot":
            gl = self.endcard_layers(p, rest, box, W, H, fps) + gl
        gr = None
        if gl:
            spec2d = {"fps": fps, "width": W, "height": H, "duration": dur, "register": reg, "layers": gl}
            gr = Motion().execute({**images, **({k: inputs[k] for k in ("beats", "transcript", "edl") if k in inputs})},
                                  {"spec": spec2d, "workers": int(p["workers"]), "blur_check": False}, backend, _sub(work, "pass2d"))
        render_s = time.time() - t_start
        # ---- composite over the background, with the sheen on the product's alpha
        n = int(round(dur * fps))
        prod_l = Layer(motion3d, W, H, fps, 0.0)
        gr_l = Layer(Path(gr.files["motion"]), W, H, fps, 0.0) if gr else None
        bg = self._background(p, inputs, W, H, fps)
        player = S.resolve({"fps": fps, "register": reg, "layers": [{"id": "p", "kind": "none", "tracks": tracks, **helpers}]}, ctx)["layers"][0]
        # in a set the pass is opaque; a Blender render carries its own light sweep only when the job asks Blender for
        # the spot (sweep.spot not false), and then the 2D sheen would light the pack twice. With the spot off the sheen
        # band is the only sweep there is, so it stays on.
        blender_spot = p["renderer"] == "blender" and prod.get("sweep_spot", True) is not False
        sheen_on = bool(sw and sw.get("sheen")) and not st_ and not blender_spot
        rows, rows_idx = [], []
        sel = set(pick(n, 6))
        out = work / "product.mp4"
        rest_alpha = None
        rest_i = min(n - 1, int(round(min(rest + 0.05, dur - 1 / fps) * fps)))
        with Writer(out, W, H, fps, "h264") as wr:
            for i in range(n):
                t = i / fps
                base = bg(i)
                f = np.asarray(prod_l.frame(i)).astype(np.float32)
                a = f[..., 3:4] / 255.0 if not st_ else np.ones_like(f[..., 3:4])
                rgb = f[..., :3]
                if sheen_on:
                    st = S.state(player, t)
                    u = float(st.get("sweep", -1.0)) if "sweep" in player["tracks"] else -1.0
                    if 0.0 <= u <= 1.0:
                        solid = (a[..., 0] > 0.6).astype(np.float32)  # the pack, not its soft shadow
                        rgb = CM.sheen(rgb, solid, u, 0.2, 18.0, float(sw.get("strength", 0.42)))
                comp = base * (1 - a) + rgb * a
                if gr_l is not None:
                    g = np.asarray(gr_l.frame(i)).astype(np.float32)
                    ga = g[..., 3:4] / 255.0
                    comp = comp * (1 - ga) + g[..., :3] * ga
                frame = np.clip(comp, 0, 255).astype(np.uint8)
                wr.write(frame)
                if i == rest_i:
                    rest_alpha = a[..., 0].copy()
                if i in sel:
                    rows.append(frame)
                    rows_idx.append(i)
        prod_l.close()
        if gr_l:
            gr_l.close()
        strip([rows], work / "strip.jpg", tw=240, labels=[f"{i / fps:.2f}s" for i in rows_idx])
        hits = resolved["hits"] + [{"t": round(rest, 4), "kind": "settle", "layer": "p", "track": None}]
        (work / "hits.json").write_text(json.dumps(sorted(hits, key=lambda h: h["t"]), indent=1), encoding="utf-8")
        (work / "resolved.json").write_text(json.dumps(resolved, indent=1), encoding="utf-8")
        # ---- product-safe report
        end_spin = float(S.state(player, dur).get("spin", 0.0)) if "spin" in player["tracks"] else 0.0
        front = abs(((end_spin + 180) % 360) - 180) <= 3.0
        notes = list(chk["notes"]) if not chk["ok"] else []
        box_px = None
        in_frame = True
        if rest_alpha is not None and not st_:
            solid = rest_alpha > 0.6
            b = WP.bbox(solid.astype(np.float32), 0.5)
            if b is not None:
                box_px = [round(b[0] * W), round(b[1] * H), round(b[2] * W), round(b[3] * H)]
                in_frame = b[0] > 0.02 and b[1] > 0.02 and b[2] < 0.98 and b[3] < 0.98
        if not front:
            notes.append(f"the move ends {end_spin:.0f} degrees off the label front")
        if not in_frame:
            notes.append("the product touches the frame edge at rest")
        files = {"video": out, "product": motion3d, "strip": work / "strip.jpg", "resolved": work / "resolved.json",
                 "hits": work / "hits.json", "check": work / "check.json", "project": project3d}
        if gr:
            files["graphics"] = Path(gr.files["motion"])
        m = {"frames": n, "mode": p["mode"], "sku": p["sku"], "label_front_at_end": front, "end_spin": round(end_spin, 3), "fov": float(p["fov"]),
             "box": box, "product_px_at_rest": box_px, "product_height_px": (box_px[3] - box_px[1]) if box_px else None, "in_frame_at_rest": in_frame,
             "registry_ok": bool(chk["ok"]), "ingredient_pieces": pieces, "sweep": bool(sw), "render_seconds": round(render_s, 1),
             "hyperframes": pr.metrics.get("hyperframes") if p["renderer"] == "preview" else None, "renderer": p["renderer"], "rest_t": round(rest, 3)}
        return Output(files=files, metrics=m, qc={"ok": not notes, "notes": notes})

    @staticmethod
    def _background(p, inputs, W, H, fps):
        bgp = p["background"]
        if bgp == "plate":
            if "plate" not in inputs:
                raise CapabilityError("product: background plate needs the plate input")
            lay = Layer(Path(inputs["plate"]), W, H, fps, 0.0)
            return lambda i: np.asarray(lay.frame(i))[..., :3].astype(np.float32)
        if isinstance(bgp, dict) and bgp.get("gradient"):
            c0, c1 = (np.array(WP.hex_rgb(c), np.float32) for c in bgp["gradient"][:2])
            yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
            g = np.broadcast_to(c0 * (1 - yy) + c1 * yy, (H, W, 3)).copy()
            return lambda i: g
        if bgp in (None, "none", "transparent"):
            from .motion import checker

            c = checker(W, H)
            return lambda i: c
        col = np.broadcast_to(np.array(WP.hex_rgb(bgp), np.float32), (H, W, 3)).copy()
        return lambda i: col


def _sub(work: Path, name: str) -> Path:
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    return d

