"""Read GLB and glTF product models and measure what the product-safe rules need: size, aspect, the label's
direction, stretch and orientation. Our own code (numpy; the glTF 2.0 layout is the Khronos specification).

    m = load(path)                      # json, binary chunks, images
    box = bounds(m)                     # world-space bounding box (y up), from every mesh's vertices
    rep = label_report(m, "<label hint>")   # the label primitive: front yaw, stretch, mirrored, upside down

Label analysis: the label is the primitive whose base-colour texture's image name contains the registry's hint. Its
vertices and UVs are read in world space. For a label wrapped round the vertical axis:
- front yaw: the azimuth (about +Y, degrees) of the label's front panel centre (`front_u`, the share across the
  artwork where the front panel's centre sits). Turning the model by -azimuth brings the front to the camera (+Z).
- stretch: the artwork's aspect (pixels across the used UV span) against the surface's aspect (arc length round the
  axis against height); 1.0 is an undistorted label.
- mirrored: u runs right to left when the front is seen from +Z; upside down: v runs bottom to top (glTF's v runs
  down the image).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

from ..contract import CapabilityError

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


class Model:
    def __init__(self, path: Path, doc: dict, buffers: list[bytes]):
        self.path, self.doc, self.buffers = Path(path), doc, buffers


def load(path) -> Model:
    path = Path(path)
    if not path.is_file():
        raise CapabilityError(f"product: model {path} not found")
    raw = path.read_bytes()
    if path.suffix.lower() == ".glb":
        if raw[:4] != b"glTF":
            raise CapabilityError(f"product: {path.name} is not a GLB")
        off, doc, bins = 12, None, []
        while off + 8 <= len(raw):
            ln, kind = struct.unpack("<I4s", raw[off:off + 8])
            chunk = raw[off + 8:off + 8 + ln]
            if kind == b"JSON":
                doc = json.loads(chunk)
            elif kind == b"BIN\x00":
                bins.append(chunk)
            off += 8 + ln
        if doc is None:
            raise CapabilityError(f"product: {path.name} has no JSON chunk")
        bufs = []
        for b in doc.get("buffers", []):
            if "uri" in b:
                bufs.append(_external(path, b["uri"]))
            else:
                bufs.append(bins[0] if bins else b"")
        return Model(path, doc, bufs)
    doc = json.loads(raw)
    return Model(path, doc, [_external(path, b.get("uri", "")) for b in doc.get("buffers", [])])


def _external(path: Path, uri: str) -> bytes:
    if uri.startswith("data:"):
        import base64

        return base64.b64decode(uri.split(",", 1)[1])
    f = (path.parent / uri).resolve()
    if path.parent.resolve() not in f.parents:
        raise CapabilityError(f"product: {path.name} points outside its folder ({uri})")
    if not f.is_file():
        raise CapabilityError(f"product: {path.name} needs {uri}, which is missing (export a GLB from the .blend instead)")
    return f.read_bytes()


def accessor(m: Model, i: int) -> np.ndarray:
    a = m.doc["accessors"][i]
    n, comps = a["count"], NCOMP[a["type"]]
    dt = np.dtype(COMP[a["componentType"]])
    if "bufferView" not in a:
        return np.zeros((n, comps), np.float32)
    bv = m.doc["bufferViews"][a["bufferView"]]
    buf = m.buffers[bv["buffer"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * comps
    if stride == dt.itemsize * comps:
        out = np.frombuffer(buf, dt, n * comps, start).reshape(n, comps)
    else:
        rows = [np.frombuffer(buf, dt, comps, start + k * stride) for k in range(n)]
        out = np.stack(rows)
    out = out.astype(np.float32)
    if a.get("normalized") and a["componentType"] in NORM:
        out = out / NORM[a["componentType"]]
    return out


def _quat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def local(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    M = np.eye(4)
    R = _quat(node.get("rotation", [0, 0, 0, 1]))
    S = np.diag(node.get("scale", [1, 1, 1]))
    M[:3, :3] = R @ S
    M[:3, 3] = node.get("translation", [0, 0, 0])
    return M


def world_nodes(m: Model) -> dict[int, np.ndarray]:
    """Every node of the default scene with its world matrix."""
    nodes = m.doc.get("nodes", [])
    scenes = m.doc.get("scenes") or [{"nodes": list(range(len(nodes)))}]
    roots = scenes[m.doc.get("scene", 0)].get("nodes", [])
    out: dict[int, np.ndarray] = {}

    def walk(i, parent):
        M = parent @ local(nodes[i])
        out[i] = M
        for c in nodes[i].get("children", []):
            walk(c, M)

    for r in roots:
        walk(r, np.eye(4))
    return out


def primitives(m: Model):
    """(node index, world matrix, primitive dict) for every drawn primitive."""
    for i, M in world_nodes(m).items():
        node = m.doc["nodes"][i]
        if "mesh" in node:
            for p in m.doc["meshes"][node["mesh"]]["primitives"]:
                yield i, M, p


def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:3, :3].T + M[:3, 3]


def bounds(m: Model) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for _i, M, p in primitives(m):
        v = _apply(M, accessor(m, p["attributes"]["POSITION"]).astype(np.float64))
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    if not np.isfinite(lo).all():
        raise CapabilityError(f"product: {m.path.name} has no meshes")
    return lo, hi


def image_name(m: Model, tex_index: int) -> str:
    t = m.doc.get("textures", [])[tex_index]
    src = t.get("source")
    if src is None:
        return ""
    im = m.doc["images"][src]
    return im.get("name") or Path(im.get("uri", "")).stem


def image_size(m: Model, tex_index: int) -> tuple[int, int] | None:
    """Pixel size of an embedded (or external) PNG or JPEG texture, read from its header."""
    t = m.doc.get("textures", [])[tex_index]
    im = m.doc["images"][t["source"]]
    if "bufferView" in im:
        bv = m.doc["bufferViews"][im["bufferView"]]
        data = m.buffers[bv["buffer"]][bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
    elif im.get("uri"):
        data = _external(m.path, im["uri"])
    else:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    if data[:2] == b"\xff\xd8":
        import io

        from PIL import Image

        return Image.open(io.BytesIO(data)).size
    return None


def label_primitive(m: Model, hint: str):
    """(world matrix, primitive, image name, texture index) of the label: the primitive whose base-colour texture
    image name contains `hint` (case-insensitive). The largest by vertex count when several match."""
    best = None
    mats = m.doc.get("materials", [])
    for _i, M, p in primitives(m):
        if p.get("material") is None:
            continue
        bct = (mats[p["material"]].get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not bct:
            continue
        name = image_name(m, bct["index"])
        if hint.lower() in name.lower():
            n = m.doc["accessors"][p["attributes"]["POSITION"]]["count"]
            if best is None or n > best[4]:
                best = (M, p, name, bct, n)
    return best[:4] if best else None


def label_report(m: Model, hint: str, front_u: float = 0.5) -> dict:
    """The label's front yaw, stretch, mirroring and orientation (see the module notes)."""
    hit = label_primitive(m, hint)
    if hit is None:
        names = sorted({image_name(m, i) for i in range(len(m.doc.get("textures", [])))})
        return {"found": False, "images": names}
    M, p, name, bct = hit
    uv_key = f"TEXCOORD_{bct.get('texCoord', 0)}"
    if uv_key not in p["attributes"]:
        return {"found": True, "image": name, "ok": False, "notes": [f"the label has no {uv_key}"]}
    pos = _apply(M, accessor(m, p["attributes"]["POSITION"]).astype(np.float64))
    uv = accessor(m, p["attributes"][uv_key]).astype(np.float64)
    tr = (bct.get("extensions") or {}).get("KHR_texture_transform")
    if tr:
        uv = uv * np.array(tr.get("scale", [1, 1])) + np.array(tr.get("offset", [0, 0]))
    # the wrapped wall only: normals roughly horizontal and UVs on the artwork (caps often carry stray UVs)
    keep = (uv[:, 0] > -0.02) & (uv[:, 0] < 1.02) & (uv[:, 1] > -0.02) & (uv[:, 1] < 1.02)
    if "NORMAL" in p["attributes"]:
        nrm = accessor(m, p["attributes"]["NORMAL"]).astype(np.float64) @ np.linalg.inv(M[:3, :3]).T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        keep &= np.abs(nrm[:, 1]) < 0.5
    if keep.sum() >= 6:
        pos, uv = pos[keep], uv[keep]
    lo, hi = bounds(m)
    axis = (lo + hi) / 2
    rel = pos - axis
    az = np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))  # 0 at +Z (toward the camera), +90 at +X
    radius = float(np.median(np.hypot(rel[:, 0], rel[:, 2])))
    u, v = uv[:, 0], uv[:, 1]
    u0, u1 = float(u.min()), float(u.max())
    v0, v1 = float(v.min()), float(v.max())
    # the front: vertices whose u sits near front_u (in the used span)
    fu = u0 + front_u * (u1 - u0)
    near = np.abs(u - fu) < max((u1 - u0) * 0.02, 1e-4)
    if near.sum() < 3:
        near = np.argsort(np.abs(u - fu))[:16]
    a = np.radians(az[near])
    front = float(np.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())))
    # direction checks on the vertices round the front: unwrap azimuth relative to the front
    d = (az - front + 540) % 360 - 180
    win = np.abs(d) < 60
    notes = []
    mirrored = upside = None
    if win.sum() >= 6:
        du = np.polyfit(u[win], d[win], 1)[0] if np.ptp(u[win]) > 1e-6 else 0.0
        mirrored = bool(du < 0)  # seen from +Z, +X is +azimuth: u must grow with azimuth to read left to right
        dv = np.polyfit(v[win], rel[win, 1], 1)[0] if np.ptp(v[win]) > 1e-6 else 0.0
        upside = bool(dv > 0)  # glTF v runs down the image, so height must fall as v grows
    # stretch: artwork aspect over the used span against the surface's aspect
    size = image_size(m, bct["index"])
    span_deg = float(np.ptp(np.unwrap(np.radians(np.sort(az)))) * 180 / math.pi)
    span_deg = min(span_deg, 360.0)
    height = float(np.ptp(rel[:, 1]))
    stretch = None
    if size and height > 0 and (u1 - u0) > 0 and (v1 - v0) > 0:
        art = (size[0] * (u1 - u0)) / (size[1] * (v1 - v0))
        surf = (math.radians(span_deg) * radius) / height
        stretch = round(float(surf / art), 3)
        if abs(stretch - 1) > 0.06:
            notes.append(f"label stretched {100 * (stretch - 1):+.0f}% across (artwork {art:.2f}, surface {surf:.2f})")
    if mirrored:
        notes.append("label is mirrored (reads right to left)")
    if upside:
        notes.append("label is upside down")
    return {"found": True, "image": name, "front_azimuth": round(front, 1), "front_yaw": round(-front, 1), "radius": round(radius, 5),
            "span_deg": round(span_deg, 1), "stretch": stretch, "mirrored": mirrored, "upside_down": upside, "texture_px": list(size) if size else None,
            "ok": not notes, "notes": notes}


def uniform_scale(m: Model) -> dict:
    """Mirroring (a negative determinant) anywhere in the node tree turns a label round: flag it. Non-uniform node
    scales are normal in modelled packs (a cylinder stretched to the bottle's height), so they are listed, not failed."""
    mirrored, nonuni = [], []
    for i, M in world_nodes(m).items():
        if "mesh" not in m.doc["nodes"][i]:
            continue
        if np.linalg.det(M[:3, :3]) < 0:
            mirrored.append(m.doc["nodes"][i].get("name", str(i)))
        s = np.linalg.norm(M[:3, :3], axis=0)
        if s.max() / max(s.min(), 1e-12) > 1.02:
            nonuni.append(m.doc["nodes"][i].get("name", str(i)))
    return {"mirrored_nodes": mirrored, "non_uniform_nodes": nonuni}
