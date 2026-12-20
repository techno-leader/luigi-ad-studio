"""P8.4 product and camera: the GLB reader and label checks, the model registry, the virtual camera (moves, planes,
cover guard, sheen, flow), ingredient layouts, the product, compare and sting capabilities, the 3D runtime and the
text roles."""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import licences as L
from luigi.edit import run
from luigi.edit.contract import CapabilityError
from luigi.edit.motion import camera as CM
from luigi.edit.motion import hyperframes as HF
from luigi.edit.motion import spec as S
from luigi.edit.product import glb as G
from luigi.edit.product import ingredients as ING
from luigi.edit.product import models as MR
from luigi.edit.registry import all_caps

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------------------------ a synthetic GLB
def _png(w: int, h: int) -> bytes:
    import io

    b = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 90)).save(b, "PNG")
    return b.getvalue()


def _cylinder_glb(path: Path, radius=0.1, height=0.4, seg=48, front_u=0.25, mirror=False, flip_v=False, tex=(1257, 400), label="test label"):
    """A labelled cylinder: the wall's u runs round the axis (front_u at azimuth 0, toward +Z), v down the wall."""
    pos, uv, nrm, idx = [], [], [], []
    for i in range(seg + 1):
        u = i / seg
        az = 2 * math.pi * (u - front_u) * (-1 if mirror else 1)
        x, z = radius * math.sin(az), radius * math.cos(az)
        for j, y in enumerate((height, 0.0)):
            pos.append((x, y, z))
            nrm.append((math.sin(az), 0.0, math.cos(az)))
            v = float(j)
            uv.append((u, 1 - v if flip_v else v))
    for i in range(seg):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        idx += [a, b, c, b, d, c]
    P, U, N = (np.array(x, np.float32) for x in (pos, uv, nrm))
    I_ = np.array(idx, np.uint16)
    img = _png(*tex)
    chunks = [P.tobytes(), N.tobytes(), U.tobytes(), I_.tobytes(), img]
    views, off, blob = [], 0, b""
    for c in chunks:
        pad = (-len(c)) % 4
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(c)})
        blob += c + b"\0" * pad
        off += len(c) + pad
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "body"}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
           "materials": [{"name": "label", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"source": 0}], "images": [{"name": label, "mimeType": "image/png", "bufferView": 4}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3", "min": P.min(0).tolist(), "max": P.max(0).tolist()},
                         {"bufferView": 1, "componentType": 5126, "count": len(N), "type": "VEC3"},
                         {"bufferView": 2, "componentType": 5126, "count": len(U), "type": "VEC2"},
                         {"bufferView": 3, "componentType": 5123, "count": len(I_), "type": "SCALAR"}],
           "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    js = json.dumps(doc).encode()
    js += b" " * ((-len(js)) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return path


def test_glb_reader_measures_size_and_the_label_front(tmp_path):
    m = G.load(_cylinder_glb(tmp_path / "c.glb", front_u=0.25))
    lo, hi = G.bounds(m)
    assert (hi - lo)[1] == pytest.approx(0.4, abs=1e-4) and (hi - lo)[0] == pytest.approx(0.2, abs=1e-3)
    r = G.label_report(m, "test label", front_u=0.25)
    assert r["found"] and abs(r["front_azimuth"]) < 4.0 and r["mirrored"] is False and r["upside_down"] is False
    # artwork 1257 x 400 over a wall of circumference 2 pi 0.1 = 0.628 and height 0.4: aspect 3.14 vs 1.57 -> stretched 0.5
    assert r["stretch"] == pytest.approx(0.5, abs=0.03) and not r["ok"]
    ok = G.label_report(G.load(_cylinder_glb(tmp_path / "ok.glb", tex=(1257, 800))), "test label", 0.25)
    assert ok["stretch"] == pytest.approx(1.0, abs=0.03) and ok["ok"]
    # the front sits a quarter turn round when front_u is read a quarter further on
    q = G.label_report(m, "test label", front_u=0.5)
    assert abs(abs(q["front_azimuth"]) - 90) < 5


def test_label_checks_catch_mirrored_and_upside_down_labels(tmp_path):
    mir = G.label_report(G.load(_cylinder_glb(tmp_path / "m.glb", mirror=True, tex=(1257, 800))), "test", 0.25)
    assert mir["mirrored"] is True and not mir["ok"]
    up = G.label_report(G.load(_cylinder_glb(tmp_path / "u.glb", flip_v=True, tex=(1257, 800))), "test", 0.25)
    assert up["upside_down"] is True and not up["ok"]
    missing = G.label_report(G.load(_cylinder_glb(tmp_path / "x.glb")), "mirasadi", 0.5)
    assert missing == {"found": False, "images": ["test label"]}


def test_external_buffers_must_stay_in_their_folder(tmp_path):
    (tmp_path / "a.gltf").write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "../secret.bin", "byteLength": 4}]}))
    with pytest.raises(CapabilityError):
        G.load(tmp_path / "a.gltf")
    (tmp_path / "b.gltf").write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "missing.bin", "byteLength": 4}]}))
    with pytest.raises(CapabilityError, match="missing"):
        G.load(tmp_path / "b.gltf")


# ------------------------------------------------------------------------------------------------ the registry
def test_registry_entries_are_complete_and_solaaya_and_mirasadi_are_set():
    es = MR.entries()
    for sku in ("solaaya_100ml", "mirasadi_50ml", "serolia_pro_15g", "dermabuild_jar", "black_lentil_seed", "solaaya_15ml", "velvari_5ml", "clarava_mini"):
        assert sku in es
    for sku, e in es.items():
        assert e["glb"]["root"] in ("download", "models") and e.get("aspect"), sku
        if e.get("label"):
            assert e["label"]["hint"], sku
    for sku in ("solaaya_100ml", "mirasadi_50ml"):
        e = es[sku]
        assert e["label"]["front_u"] is not None and e["front_yaw"] is not None
    assert es["solaaya_100ml"]["source"]["path"].endswith(".blend") and es["solaaya_100ml"]["materials"]
    L_ = MR.layer("solaaya_100ml", box=[0.3, 0.3, 0.4, 0.4])
    assert L_["kind"] == "model" and L_["front_yaw"] == es["solaaya_100ml"]["front_yaw"] and L_["materials"]


def test_registry_check_passes_a_good_model_and_fails_a_swapped_one(tmp_path, monkeypatch):
    good = _cylinder_glb(tmp_path / "g.glb", tex=(1257, 800), label="mirasadi curved-03 art")
    reg = {"models": {"kes": {"name": "test", "shape": "cylinder", "glb": {"root": "download", "path": "x"}, "label": {"hint": "curved-03", "front_u": 0.25},
                              "aspect": 2.0, "front_yaw": 0.0}}}
    monkeypatch.setattr(MR, "registry", lambda root=None: reg)
    r = MR.check("kes", good)
    assert r["ok"], r["notes"]
    wide = _cylinder_glb(tmp_path / "w.glb", radius=0.2, tex=(1257, 400), label="mirasadi curved-03 art")
    r2 = MR.check("kes", wide)
    assert not r2["ok"] and any("aspect" in n for n in r2["notes"])
    reg["models"]["kes"]["front_yaw"] = 40.0
    assert any("front yaw" in n for n in MR.check("kes", good)["notes"])
    with pytest.raises(CapabilityError):
        MR.entry("no_such_sku")


def test_blend_export_script_is_conversion_only():
    src = (ROOT / "luigi/edit/product/blender_export.py").read_text()
    assert "export_scene.gltf" in src and "bpy.ops.render" not in src and "render.render" not in src


# ------------------------------------------------------------------------------------------------ camera
def test_moves_are_uniform_and_end_where_they_say():
    for mv in ("push_in", "push_out", "pan_left", "pan_right", "tilt_up", "orbit", "drift", "macro"):
        tr = CM.move_tracks(mv, None, 0.2, 2.2)
        assert "scale_x" not in tr and "scale_y" not in tr
        lay = S.resolve({"fps": 30, "register": "calm", "layers": [{"id": "c", "kind": "none", "tracks": tr}]})["layers"][0]
        st = CM.cam_state(lay, 2.2)
        if mv == "push_in":
            assert st["scale"] == pytest.approx(1.12)
        if mv == "pan_right":
            assert st["x"] == pytest.approx(-0.04)
        if mv == "orbit":
            assert abs(st["rotate"]) <= 1.0 + 1e-6 and CM.cam_state(lay, 1.2)["scale"] > 1.0
    with pytest.raises(CapabilityError):
        CM.move_tracks("dolly_zoom", None, 0, 1)


def test_matrix_is_a_similarity_and_the_cover_margin_hides_borders():
    W, H = 360, 640
    fit = CM.fit_matrix(1000, 1000, W, H)
    st = {"scale": 1.1, "x": 0.03, "y": -0.02, "rotate": 2.0}
    M = CM.matrix(st, [0.5, 0.45], 1.0, W, H, fit)
    a = M[:2, :2]
    assert np.allclose(a.T @ a / (a.T @ a)[0, 0], np.eye(2), atol=1e-9)  # no shear, no one-way stretch
    sts = [{"scale": 1.0, "x": x, "y": 0.0, "rotate": r} for x, r in ((-0.05, -1.5), (0.05, 1.5))]
    c = CM.cover_margin(sts, [0.5, 0.5], 1.0, W, H, W, H)
    assert c > 1.0
    for s_ in sts:
        assert CM.covers(CM.matrix(s_, [0.5, 0.5], 1.0, W, H, np.eye(3), c), W, H, W, H)
        assert not CM.covers(CM.matrix(s_, [0.5, 0.5], 1.0, W, H, np.eye(3), 1.0), W, H, W, H)


def test_sheen_only_adds_light_inside_the_subject_and_flow_is_smooth():
    f = np.full((64, 48, 3), 100, np.float32)
    a = np.zeros((64, 48), np.float32)
    a[16:48, 12:36] = 1
    out = CM.sheen(f, a, 0.5, 0.3, 15, 0.6)
    assert (out >= f - 1e-4).all() and out[a == 0].max() == pytest.approx(100) and out[a == 1].max() > 120
    fl = CM.Flow(48, 64, amount=0.05, scale=0.4, speed=0.05, duration=2)
    img = np.random.default_rng(1).random((64, 48, 3)).astype(np.float32) * 255
    d = np.abs(fl.warp(img, 1.0) - fl.warp(img, 1.0 + 1 / 30)).mean()
    assert 0 < d < np.abs(fl.warp(img, 0.0) - img).mean() + 30


def test_fill_behind_removes_the_subject_from_the_background():
    rgb = np.zeros((80, 60, 3), np.float32)
    rgb[...] = (40, 120, 200)
    rgb[30:50, 20:40] = (250, 250, 250)
    a = np.zeros((80, 60), np.float32)
    a[30:50, 20:40] = 1
    bg = CM.fill_behind(rgb, a)
    assert np.abs(bg[40, 30] - np.array([40, 120, 200])).max() < 6


def _still(path, w=240, h=240):
    yy, xx = np.mgrid[0:h, 0:w]
    im = np.stack([(xx * 255 // w), (yy * 255 // h), np.full_like(xx, 120)], -1).astype(np.uint8)
    im[90:170, 100:140] = (240, 230, 220)
    Image.fromarray(im).save(path)
    a = np.zeros((h, w), np.uint8)
    a[90:170, 100:140] = 255
    Image.fromarray(a).save(path.with_name("alpha.png"))
    return path, path.with_name("alpha.png")


def test_camera_runs_flat_and_layered_with_a_sweep(tmp_path):
    plate, alpha = _still(tmp_path / "p.png")
    r = run("camera", {"plate": plate}, {"move": "push_in", "duration": 0.5, "width": 90, "height": 160, "samples": 4})
    assert r.metrics["frames"] == 15 and r.metrics["max_scale"] == pytest.approx(1.12) and r.qc["ok"]
    r2 = run("camera", {"plate": plate, "subject": alpha}, {"move": "orbit", "planes": "orbit", "duration": 0.5, "width": 90, "height": 160,
                                                           "samples": 4, "sweep": {"at": 0.0, "dur": 0.4}, "defocus": 2})
    assert r2.metrics["layered"] and r2.metrics["subject_in_frame_min"] > 0.98 and r2.metrics["max_roll"] <= CM.MAX_ROTATE
    curve = json.loads(Path(r2.files["curve"]).read_text())
    assert len(curve) == 15 and curve[5]["sweep"] >= 0
    with pytest.raises(CapabilityError):
        run("camera", {"plate": plate}, {"move": "keys", "keys": {"scale_x": [{"t": 0, "v": 1}]}, "width": 90, "height": 160})


# ------------------------------------------------------------------------------------------------ ingredients
def test_ingredient_layouts_are_seeded_and_keep_the_label_clear():
    a = ING.build("settle", 12, "m2", parent="p", t1=4.0)
    assert a == ING.build("settle", 12, "m2", parent="p", t1=4.0) and len(a) == 12
    sim = ING.simulate(12, 140.0, t1=4.0, rolling=ING.SURFACES["linen"][2], restitution=ING.SURFACES["linen"][0],
                       friction=ING.SURFACES["linen"][1])
    u = 1 / 140.0
    for sd in sim:
        R = sd["poses"][-1]["R"]
        c = sd["poses"][-1]["c"]
        assert sd["asleep"]  # every seed comes to rest within the film
        assert abs((R @ np.array([0.0, 1.0, 0.0]))[1]) < 0.75  # lying on its side (or propped on a neighbour), never on end
        assert 1.3 * u < c[1] < 2.6 * u  # resting on the counter: its centre half a seed's thickness up
        assert math.hypot(c[0], c[2]) > 0.17  # outside the pack
    with pytest.raises(CapabilityError):
        ING.build("settle", 3, "m2", surface="ice")
    for L_ in ING.build("fall", 10, "m2"):
        x, z = L_["tracks"]["px"][0]["v"], L_["tracks"]["pz"][0]["v"]
        assert not (abs(x) < 0.25 and z > -0.3)
    o = ING.build("orbit", 6, "i1", kind="sprite", t0=0, t1=1, fps=30)
    assert o[0]["kind"] == "sprite" and len(o[0]["tracks"]["px"]) == 31 and o[0]["tracks"]["px"][1]["ease"] == "linear"
    with pytest.raises(CapabilityError):
        ING.build("swirl", 3, "m2")


# ------------------------------------------------------------------------------------------------ product
def test_product_tracks_end_on_the_label_front_and_respect_the_film(monkeypatch):
    P = all_caps()["product"]
    for mode, extra in (("spin", {}), ("spin", {"spin": {"turns": 2, "tilt": 6}}), ("rise", {}), ("reveal", {"reveal": {"style": "turn"}}),
                        ("reveal", {"reveal": {"style": "light"}}), ("ingredients", {}), ("packshot", {})):
        p = {**P.defaults, "sku": "solaaya_100ml", "mode": mode, "duration": 4.0, **extra}
        tr, helpers, rest, sw = P.product_tracks(p, {"fps": 30, "duration": 4.0}, 30)
        lay = S.resolve({"fps": 30, "layers": [{"id": "p", "kind": "none", "tracks": tr, **helpers}]})["layers"][0]
        if "spin" in tr:
            assert abs(((S.state(lay, 4.0)["spin"] + 180) % 360) - 180) < 1e-6, mode
        assert rest <= 4.0, mode
        assert "scale_x" not in tr and "scale_y" not in tr
    p = {**P.defaults, "sku": "solaaya_100ml", "mode": "spin", "duration": 0.6}
    with pytest.raises(CapabilityError):
        P.product_tracks(p, {"fps": 30, "duration": 0.6}, 30)
    with pytest.raises(CapabilityError):
        P.validate({"sku": "solaaya_100ml", "fov": 45})
    with pytest.raises(CapabilityError):
        P.validate({"sku": "no_such"})


def test_endcard_type_is_large_sentence_case_and_clear_of_the_pack():
    P = all_caps()["product"]
    p = {**P.defaults, "sku": "mirasadi_50ml", "mode": "packshot",
         "endcard": {"headline": "Glow, the Botanical way", "sub": "Saffron, rose and turmeric", "offer": "20% off today", "logo": "i1"}}
    box = P.box(p, 1440, 2560)
    L_ = P.endcard_layers(p, 2.0, box, 1440, 2560, 30)
    ids = [x["id"] for x in L_]
    assert ids == ["headline", "sub", "offer_pill", "offer", "logo"]
    head = L_[0]
    assert head["text"] == "Glow, the Botanical way" and head["style"]["size"] >= 0.04 and head["style"]["wrap"] == "balance"
    assert L_[1]["text"] == "Saffron, rose and turmeric" and L_[1]["style"]["size"] >= 0.024  # never set in all caps
    assert all(x["box"][1] >= box[1] + box[3] for x in L_ if x["id"] != "logo")  # the type under the pack
    logo = L_[-1]
    assert logo["style"]["position"] == "50% 0%" and logo["box"][1] + logo["box"][3] <= box[1]  # brand rule: top centre, above the pack
    assert logo["box"][1] == pytest.approx(0.05 * 1440 / 2560, abs=1e-6)  # at the top of the screen, 72 px in from the edge


def test_brand_rule_puts_the_logo_top_centre_or_top_right_of_the_screen():
    from luigi.edit import brand as BR

    for W, H in ((1440, 2560), (1440, 1800)):
        top, right = 72 / H, 72 / W  # from the screen edge (5% of the width), not a platform safe area
        bc, pc = BR.logo_box("vyora", None, W, H)
        br, pr = BR.logo_box("vyora", "top_right", W, H)
        assert pc == "50% 0%" and abs(bc[0] + bc[2] / 2 - 0.5) < 1e-6 and bc[1] == pytest.approx(top, abs=1e-6)
        assert pr == "100% 0%" and br[0] + br[2] == pytest.approx(1 - right, abs=1e-6) and br[1] == pytest.approx(top, abs=1e-6)
    with pytest.raises(CapabilityError):
        BR.logo_box("vyora", "bottom_center", 1440, 2560)
    P = all_caps()["product"]
    with pytest.raises(CapabilityError):  # the product cap refuses a spot the brand does not allow
        P.validate({"sku": "mirasadi_50ml", "mode": "packshot", "endcard": {"logo": "i1", "logo_position": "bottom_center"}})
    with pytest.raises(CapabilityError):
        BR.rule("no_such_brand")
    with pytest.raises(CapabilityError):  # a sting put under the brand rule follows it
        all_caps()["sting"].validate({"brand": "vyora", "logo_position": "bottom_center"})
    assert all_caps()["sting"].defaults["brand"] is None and all_caps()["sting"].defaults["center"] == [0.5, 0.47]  # a sting sits centred
    assert all_caps()["product"].defaults["renderer"] == "blender"  # Blender is the 3D route; three.js only as an opt-in preview


def test_true_scale_seed_and_set():
    P = all_caps()["product"]
    from luigi.edit.caps.product import INGREDIENTS

    size = P.piece_size({**INGREDIENTS, "sku": MR.entry("solaaya_100ml")["ingredient"]}, MR.entry("solaaya_100ml"))
    assert size == pytest.approx(4.74 / 140, rel=1e-6)  # a 4.7 mm seed against a 140 mm bottle
    p = P.validate({"sku": "mirasadi_50ml", "mode": "reveal", "reveal": {"style": "behind"}})
    st = P.set_of(p)
    assert st["ledge"]["back"] > 0 and st["ledge"]["top"] > 0  # a ledge in front of the pack, its top over the base
    tr, _, rest, _ = P.product_tracks(p, {"fps": 30, "duration": 3.0}, 30)
    assert tr["y"][0]["v"] > P.box(p, 1440, 2560)[3] and tr["y"][-1]["v"] == 0.0  # starts fully below the edge


@pytest.mark.skipif(not (HF.available() and HF.three_available()), reason="HyperFrames and the three.js bundle are not installed")
def test_product_renders_a_glb_spin_through_hyperframes(tmp_path, monkeypatch):
    glb = _cylinder_glb(tmp_path / "c.glb", tex=(1257, 800), label="mirasadi curved-03 art")
    reg = {"models": {"kes": {"name": "test", "shape": "cylinder", "glb": {"root": "download", "path": "x"}, "label": {"hint": "curved-03", "front_u": 0.25},
                              "aspect": 2.0, "front_yaw": 0.0}}}
    monkeypatch.setattr(MR, "registry", lambda root=None: reg)
    r = run("product", {"m1": glb}, {"sku": "kes", "mode": "spin", "duration": 1.0, "at": 0.0, "width": 120, "height": 214, "spin": {"hold": 0.3},
                                     "renderer": "preview"})
    assert r.metrics["frames"] == 30 and r.metrics["label_front_at_end"] and r.metrics["registry_ok"]
    assert r.metrics["product_height_px"] and r.metrics["in_frame_at_rest"]
    assert json.loads(Path(r.files["check"]).read_text())["ok"]


# ------------------------------------------------------------------------------------------------ compare and sting
def _color_still(path, rgb, w=90, h=160):
    Image.new("RGB", (w, h), rgb).save(path)
    return path


def test_compare_sets_the_claim_review_flag_and_moves_the_divider(tmp_path):
    b, a = _color_still(tmp_path / "b.png", (200, 40, 40)), _color_still(tmp_path / "a.png", (40, 40, 200))
    r = run("compare", {"before": b, "after": a}, {"duration": 1.0, "width": 90, "height": 160,
                                                   "keys": [{"t": 0.0, "v": 0.8}, {"t": 0.9, "v": 0.2, "ease": "linear"}]})
    assert r.metrics["claim_review"] is True and "claim_review" in r.qc["gates"] and r.qc["notes"]
    assert json.loads(Path(r.files["claim"]).read_text())["claim_review"] is True
    from luigi.edit.videoio import decode

    fr = decode(Path(r.files["video"]), 90, 160, 30, "rgb24")
    row = fr[0][120].astype(int)  # below the handle and the labels
    assert row[5][0] > 150 and row[85][2] > 150  # before on the left, after on the right
    with pytest.raises(CapabilityError):
        run("compare", {"before": b, "after": a}, {"keys": [{"t": 0, "v": 1.5}, {"t": 1, "v": 0}]})


def test_sting_styles_render_with_alpha(tmp_path):
    logo = np.zeros((40, 120, 4), np.uint8)
    logo[10:30, 10:110] = (30, 30, 30, 255)
    Image.fromarray(logo).save(tmp_path / "logo.png")
    for style in ("mask", "sweep", "wipe"):
        r = run("sting", {"logo": tmp_path / "logo.png"}, {"style": style, "duration": 1.0, "width": 90, "height": 160, "tagline": "Made today" if style == "mask" else None})
        assert r.metrics["frames"] == 30 and Path(r.files["alpha"]).is_file()
    with pytest.raises(CapabilityError):
        run("sting", {"logo": tmp_path / "logo.png"}, {"style": "explode"})


# ------------------------------------------------------------------------------------------------ runtime and carry-over
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_three_runtime_parses_and_the_dom_runtime_skips_3d_layers():
    js = ROOT / "luigi/edit/motion/runtime/luigi_three.js"
    subprocess.run(["node", "-e", f"require({json.dumps(str(js))})"], check=True, capture_output=True)
    src = (ROOT / "luigi/edit/motion/runtime/luigi_motion.js").read_text()
    assert "LuigiMotionHooks" in src and '"model"' in src and '"sprite"' in src
    assert "model" in S.KINDS and "sprite" in S.KINDS


def test_project_copies_models_and_the_three_bundle(tmp_path, monkeypatch):
    bundle = tmp_path / "rt" / "luigi_three_bundle.js"
    bundle.parent.mkdir()
    bundle.write_text("window.THREE = {};")
    (tmp_path / "rt" / "node_modules" / "gsap" / "dist").mkdir(parents=True)
    (tmp_path / "rt" / "node_modules" / "gsap" / "dist" / "gsap.min.js").write_text("")
    monkeypatch.setenv("LUIGI_MOTION_RUNTIME", str(tmp_path / "rt"))
    glb = _cylinder_glb(tmp_path / "c.glb")
    res = S.resolve({"fps": 30, "width": 90, "height": 160, "duration": 1, "layers": [{"id": "p", "kind": "model", "src": "m1", "box": [0.3, 0.3, 0.4, 0.4],
                                                                                      "tracks": {"spin": [{"t": 0, "v": -360}, {"t": 1, "v": 0}]}}]})
    html = HF.project(res, tmp_path / "proj", models={"m1": glb}).read_text()
    assert "luigi_three_bundle.js" in html and "luigi_three.js" in html and (tmp_path / "proj" / "model_m1.glb").is_file()
    with pytest.raises(CapabilityError):
        HF.project(res, tmp_path / "proj2", models={})


def test_p8_4_text_goes_through_text_roles():
    """Ravindra's text rules: every P8.4 text sits in its role's px range at 1440 wide, at the role's weight."""
    from luigi.edit.text import rules as TXR

    if TXR.rules() is None:
        pytest.skip("text rules are off")
    # a motion text layer with a text_role is clamped at resolve
    sp = {"width": 1440, "height": 1800, "duration": 1.0, "layers": [
        {"id": "h", "kind": "text", "text": "Day and night", "box": [0, 0, 1, 0.2],
         "style": {"font": "Newsreader", "size": 0.07, "weight": 600, "text_role": "text_behind_subject"}},
        {"id": "s", "kind": "text", "text": "free", "box": [0, 0.5, 1, 0.1], "style": {"font": "Inter", "size": 0.02, "weight": 700}}]}
    res = S.resolve(sp)
    st = res["layers"][0]["style"]
    assert 230 <= st["size"] * 1800 <= 352 and st["weight"] == 600
    assert res["layers"][1]["style"]["size"] == 0.02  # no role: as set
    assert S.role_size("endcard_sub_line", 0.024, 1440, 2560) * 2560 == pytest.approx(64, abs=0.1)
    assert S.role_size("nope", 0.024, 1440, 2560) == 0.024
    # the endcard
    P = all_caps()["product"]
    p = P.validate({"sku": "solaaya_100ml", "mode": "packshot", "endcard": {"headline": "Deeply moisturized", "sub": "Body booster", "offer": "20% off"}})
    for W, H in ((1440, 2560), (1440, 1800)):
        L = {x["id"]: x for x in P.endcard_layers(p, 2.0, [0.3, 0.2, 0.4, 0.5], W, H, 30)}
        for lid, role in (("headline", "endcard_headline"), ("sub", "endcard_sub_line"), ("offer", "endcard_offer_pill")):
            st = L[lid]["style"]
            lo, hi = TXR.px_range({"text_role": role}, W)
            assert st["text_role"] == role and lo - 0.01 <= st["size"] * H <= hi + 0.01, (lid, W, H)
    # the sting tagline and the before / after labels
    sp_ = all_caps()["sting"].validate({"tagline": "Rooted in Botanica", "tagline_size": 0.05, "width": 1440, "height": 2560})
    assert sp_["tagline_size"] * 2560 == pytest.approx(80, abs=0.1) and sp_["tagline_weight"] == 400
    cp = all_caps()["compare"].validate({"label_size": 0.02, "label_weight": 700, "width": 1440, "height": 1800})
    assert cp["label_size"] * 1800 == pytest.approx(80, abs=0.1) and cp["label_weight"] == 500


def test_skia_font_sets_the_weight_axis():
    import skia as sk

    def ink(f):
        s = sk.Surface(400, 140)
        c = s.getCanvas()
        c.clear(sk.ColorWHITE)
        c.drawString("Before", 6, 110, f, sk.Paint(AntiAlias=True))
        return int((255 - s.makeImageSnapshot().toarray()[..., 0]).sum())

    assert ink(HF.skia_font("Inter", 700, 80)) > ink(HF.skia_font("Inter", 400, 80)) * 1.2
    assert HF.skia_font("Bebas Neue", 400, 40).measureText("A") > 0  # a static face loads as it is


def test_caps_versions_and_licences():
    caps = all_caps()
    assert caps["camera"].version == "1.1" and caps["product"].version == "1.5" and caps["compare"].version == "1.0" and caps["sting"].version == "1.3"
    assert caps["motion"].version == "1.1" and caps["transition"].version == "1.3"
    for m in ("mrdoob/three.js", "blender", "asset:product-models", "asset:brand-logo", "luigi/motion"):
        assert L.lookup(m)["status"] == "ok"
    assert "MIT" in L.lookup("mrdoob/three.js")["licence"]
    for banned in ("python-lottie", "lottie", "shadertoy", "easings.net"):
        assert not any(banned in k.lower() for k in L.registry())


def test_camera_blurs_by_depth_sharp_at_the_subjects_footing():
    from luigi.edit.caps.camera import Camera

    h, w = 120, 80
    rng = np.random.default_rng(3)
    bg = (rng.random((h, w, 3)) * 255).astype(np.float32)  # texture everywhere, so blur shows
    dm = np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))  # far at the top, near at the bottom
    sa = np.zeros((h, w), np.float32)
    sa[70:100, 30:50] = 1.0  # the subject stands at rows 70 to 100: its footing is at the bottom of that
    assert Camera.focus_depth(dm, sa) == pytest.approx(dm[95, 40], abs=0.03)
    out = Camera._depth_blur(bg, dm, sa, 6.0, 0.4)
    near = np.abs(out[90:100] - bg[90:100]).mean()  # at the footing's depth: untouched
    far = np.abs(out[0:15] - bg[0:15]).mean()  # far behind: softened
    assert near < 1.0 and far > 20.0


def test_blender_renderer_writes_a_job_then_composites_the_render(tmp_path, monkeypatch):
    """Round 3: 3D is Blender's. Without a render the capability writes the job (per-frame states on the spec's eases,
    the camera with its lens shift in Blender units) and says it is waiting; with the RGBA render it composites it."""
    from luigi.edit.videoio import Writer

    glb = _cylinder_glb(tmp_path / "c.glb", tex=(1257, 800), label="mirasadi curved-03 art")
    reg = {"models": {"kes": {"name": "test", "shape": "cylinder", "glb": {"root": "download", "path": "x"}, "label": {"hint": "curved-03", "front_u": 0.25},
                              "aspect": 2.0, "front_yaw": 0.0, "height_mm": 120}}}
    monkeypatch.setattr(MR, "registry", lambda root=None: reg)
    par = {"sku": "kes", "mode": "spin", "duration": 1.0, "at": 0.0, "width": 120, "height": 214, "spin": {"hold": 0.3}, "renderer": "blender",
           "job": {"id": "t_spin", "out": "x/y"}}
    r = run("product", {"m1": glb}, par)
    assert not r.qc["ok"] and r.metrics["waiting"]
    job = json.loads(Path(r.files["blender_job"]).read_text())
    assert job["kind"] == "luigi.product.blender/1" and job["frames"] == 30 and len(job["per_frame"]) == 30
    assert job["per_frame"][0]["spin_deg"] == pytest.approx(-360.0) and abs(job["per_frame"][-1]["spin_deg"]) < 1e-6  # ends on the label front
    P_box = all_caps()["product"].box({**all_caps()["product"].defaults, **par}, 120, 214)
    assert job["camera"]["shift_x"] == pytest.approx((0.5 - (P_box[0] + P_box[2] / 2)) * 120 / 214, abs=1e-6)
    assert job["output"]["dir"] == "x/y" and job["product"]["height_mm"] == 120
    # the render comes back: a red square in the middle, alpha elsewhere zero
    mov = tmp_path / "render.mov"
    with Writer(mov, 120, 214, 30, "prores4444") as wr:
        for _ in range(30):
            f = np.zeros((214, 120, 4), np.uint8)
            f[80:140, 40:80] = (220, 30, 30, 255)
            wr.write(f)
    r2 = run("product", {"m1": glb, "render": mov}, {**par, "background": "#ffffff"})
    assert r2.metrics["frames"] == 30
    from luigi.edit.videoio import decode

    fr = decode(Path(r2.files["video"]), 120, 214, 30, "rgb24")
    assert fr[15][110, 60][0] > 180 and fr[15][110, 60][1] < 90 and fr[15][10, 10].min() > 230  # the render over the white ground


def test_orbit_planes_are_for_stills_only(tmp_path):
    from luigi.edit.videoio import Writer

    mov = tmp_path / "f.mp4"
    with Writer(mov, 90, 160, 30, "h264") as wr:
        for _ in range(10):
            wr.write(np.full((160, 90, 3), 120, np.uint8))
    alpha = tmp_path / "a.png"
    Image.fromarray(np.pad(np.full((40, 30), 255, np.uint8), ((60, 60), (30, 30)))).save(alpha)
    with pytest.raises(CapabilityError):
        run("camera", {"plate": mov, "subject": alpha}, {"move": "orbit", "planes": "orbit", "duration": 0.3, "width": 90, "height": 160})


def test_blender_png_sequence_goes_in_losslessly_and_must_be_whole(tmp_path, monkeypatch):
    """The laptop delivers PNG sequences (16-bit RGBA, straight alpha): they are wrapped without changing a pixel, a
    gap in the numbering is refused, and the composite refuses a render whose length is not the job's."""
    from luigi.edit.product import blender_jobs as BJ
    from luigi.edit.videoio import decode
    from luigi.media import ffmpeg

    seq = tmp_path / "seq"
    seq.mkdir()
    rng = np.random.default_rng(1)
    frames = []
    for i in range(6):
        a = (rng.random((32, 18, 4)) * 65535).astype(np.uint16)
        a[..., 3] = np.where(np.arange(18)[None, :] < 9, 65535, 20000)
        frames.append(a)
        raw = tmp_path / "f.raw"
        raw.write_bytes(a.astype("<u2").tobytes())
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba64le", "-s", "18x32", "-i", str(raw), "-frames:v", "1",
                    "-pix_fmt", "rgba64be", str(seq / f"p84_spin_T_{i:04d}.png")])
    mov, n = BJ.sequence_to_mov(seq, tmp_path / "t.mov", 30)
    assert n == 6
    got = decode(mov, 18, 32, 30, "rgba")
    assert len(got) == 6
    want = (frames[3].astype(np.float64) / 257.0).round().astype(np.uint8)  # the 8-bit composite reads the 16-bit frames
    assert np.abs(got[3].astype(int) - want.astype(int)).max() <= 1  # no regrade: the pixels go in unchanged
    assert BJ.render_frames(mov) == 6 and BJ.render_frames(seq / "p84_spin_T_0000.png") == 1  # a single PNG is one frame
    # the composite takes a render of exactly the job's length and refuses one a frame short (it would hold its last frame)
    glb, par = _blender_kes(tmp_path, monkeypatch)  # 30 frames at 30 fps
    short = tmp_path / "short.mov"
    _flat_render(short, 29)
    with pytest.raises(CapabilityError, match="render has 29 frames, the job 30"):
        run("product", {"m1": glb, "render": short}, par)
    whole = tmp_path / "whole.mov"
    _flat_render(whole, 30)
    assert run("product", {"m1": glb, "render": whole}, par).metrics["frames"] == 30
    # the right frame count at the wrong rate is refused too: 30 frames wrapped at 24 fps would play at 0.8x
    slow, _ = BJ.sequence_to_mov(seq, tmp_path / "slow.mov", 24)
    assert BJ.render_fps(slow) == pytest.approx(24.0)
    slow30 = tmp_path / "slow30.mov"
    _flat_render(slow30, 30, fps=24)
    with pytest.raises(CapabilityError, match="runs at 24 fps, the job at 30"):
        run("product", {"m1": glb, "render": slow30}, par)
    # an unnumbered PNG (or a second sequence) beside the frames is refused, not read past
    Image.new("RGBA", (18, 32)).save(seq / "cover.png")
    with pytest.raises(CapabilityError):
        BJ.sequence_to_mov(seq, tmp_path / "t3.mov", 30)
    (seq / "cover.png").unlink()
    (seq / "p84_spin_T_0002.png").unlink()
    with pytest.raises(CapabilityError):
        BJ.sequence_to_mov(seq, tmp_path / "t2.mov", 30)
    only = tmp_path / "only"
    only.mkdir()
    Image.new("RGBA", (18, 32)).save(only / "cover.png")
    with pytest.raises(CapabilityError):
        BJ.sequence_to_mov(only, tmp_path / "t4.mov", 30)


def _blender_kes(tmp_path, monkeypatch, **over):
    glb = _cylinder_glb(tmp_path / "c.glb", tex=(1257, 800), label="mirasadi curved-03 art")
    reg = {"models": {"kes": {"name": "test", "shape": "cylinder", "glb": {"root": "download", "path": "x"}, "label": {"hint": "curved-03", "front_u": 0.25},
                              "aspect": 2.0, "front_yaw": 0.0, "height_mm": 120}}}
    monkeypatch.setattr(MR, "registry", lambda root=None: reg)
    par = {"sku": "kes", "mode": "spin", "duration": 1.0, "at": 0.0, "width": 120, "height": 214, "spin": {"hold": 0.3}, "renderer": "blender",
           "job": {"id": "t_spin", "out": "x/y"}, "background": "#ffffff", **over}
    return glb, par


def _flat_render(path, n, w=120, h=214, fps=30):
    """A stand-in Blender render: a flat grey pack in the middle, alpha zero elsewhere, the same in every frame."""
    from luigi.edit.videoio import Writer

    with Writer(path, w, h, fps, "prores4444") as wr:
        for _ in range(n):
            f = np.zeros((h, w, 4), np.uint8)
            f[60:160, 35:85] = (128, 128, 128, 255)
            wr.write(f)


@pytest.mark.parametrize("spot", [True, False])
def test_blender_sweep_is_lit_once_by_the_spot_or_by_the_sheen(tmp_path, monkeypatch, spot):
    """Under the Blender renderer the sweep is lit exactly once: with the spot on, Blender renders it (the job says so)
    and Luigi adds no 2D sheen; with sweep.spot false, Blender renders none and Luigi's sheen band lights the pack."""
    from luigi.edit.videoio import decode

    sweep = {"at": 0.1, "dur": 0.8, "sheen": True, **({} if spot else {"spot": False})}
    glb, par = _blender_kes(tmp_path, monkeypatch, sweep=sweep)
    r = run("product", {"m1": glb}, par)
    job = json.loads(Path(r.files["blender_job"]).read_text())
    assert job["lights"]["sweep"]["spot"] is spot
    assert any(0.0 <= f["sweep"] <= 1.0 for f in job["per_frame"])  # the job carries the sweep either way
    mov = tmp_path / "render.mov"
    _flat_render(mov, 30)
    fr = decode(Path(run("product", {"m1": glb, "render": mov}, par).files["video"]), 120, 214, 30, "rgb24")
    pack = np.stack([f[70:150, 40:80].astype(int) for f in fr])
    spread = int((pack.max(axis=0) - pack.min(axis=0)).max())  # how much any pack pixel changes over the film
    if spot:
        assert spread <= 3  # Blender lit it; the composite leaves the render alone (codec noise only)
    else:
        assert spread > 20  # the sheen band crossed the pack
