"""Ingredient motion around a product (P8.4): orbit, fall and settle, as plain motion-spec layers.

Each ingredient is a layer living in the product's frame (luigi_three.js): a 3D piece (kind model with a parent, e.g.
a seed's GLB from the model registry, cloned per piece) or a cut-out sprite (kind sprite, always facing the camera). Positions
are in product heights from the product's base centre (y up, z toward the camera), so the same layout works for any
pack size. All randomness is seeded: the same call gives the same film.

    orbit(n, ...)    a tilted ring round the product's middle, pieces tumbling slowly; the ring's back half passes
                     behind the pack (depth tested), so the orbit reads as 3D
    fall(n, ...)     pieces falling past the product at staggered times, nearer ones larger and faster
    settle(n, ...)   seeds poured round the base: a rigid-body simulation at true scale and real gravity (impact,
                     bounce, tumble, roll, rest on their side), played as slow motion

Orbit motion is sampled per frame with linear keys (a circle is not an ease); fall uses the spec's eases;
settle is baked from the simulation per frame, so Python and the HyperFrames runtime agree on every frame.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..contract import CapabilityError

STYLES = ("orbit", "fall", "settle")
# surfaces a pour lands on: restitution, friction, rolling resistance. Seeds on hard plates bounce back 0.59 to 0.69 of
# their speed (soybean drop tests, LoCurto et al., ASAE 1997); urdbean static friction 0.30 to 0.42 (J. Food Legumes
# 2019); rolling resistance as DEM work on grains (0.1 hard, higher on cloth). A hard counter scatters a pour from above
# the frame 10 to 30 cm, out of a 9:16 frame: linen keeps it round the pack, as styled product shoots do.
SURFACES = {"stone": (0.55, 0.36, 0.10), "wood": (0.45, 0.42, 0.15), "linen": (0.20, 0.60, 0.35)}


def _piece(i: int, kind: str, src: str, parent: str, size: float) -> dict:
    return {"id": f"ing{i + 1}", "kind": kind, "src": src, "parent": parent, "size": size, "tracks": {}}


def orbit(n: int, src: str, parent: str = "p", kind: str = "model", size: float = 0.07, radius: float = 0.62, height: float = 0.5,
          tilt: float = 14.0, turns_per_s: float = 0.16, t0: float = 0.0, t1: float = 3.0, fps: float = 30.0, enter: float = 0.5,
          seed: int = 7) -> list[dict]:
    rng = random.Random(seed)  # nosec B311: a seeded layout, not security
    out = []
    steps = max(2, int(round((t1 - t0) * fps)))
    tl = math.radians(tilt)
    for i in range(n):
        L = _piece(i, kind, src, parent, size * rng.uniform(0.8, 1.2))
        ph = 2 * math.pi * i / n + rng.uniform(-0.2, 0.2)
        r = radius * rng.uniform(0.88, 1.12)
        bob = rng.uniform(0.02, 0.05)
        spin = [rng.uniform(-90, 90) for _ in range(3)]
        keys = {k: [] for k in ("px", "py", "pz", "rx", "ry", "rz")}
        for s in range(steps + 1):
            t = t0 + (t1 - t0) * s / steps
            a = ph + 2 * math.pi * turns_per_s * (t - t0)
            x, z = r * math.sin(a), r * math.cos(a)
            y = height + bob * math.sin(2 * a + ph) - z * math.sin(tl)  # the ring leans toward the camera
            for k, v in (("px", x), ("py", y), ("pz", z * math.cos(tl)), ("rx", spin[0] * (t - t0)), ("ry", spin[1] * (t - t0)), ("rz", spin[2] * (t - t0))):
                keys[k].append({"t": round(t, 5), "v": round(v, 5), "ease": "linear"})
        L["tracks"] = keys
        d = t0 + enter * i / max(n, 1)
        L["tracks"]["scale"] = [{"t": d, "v": 0.0}, {"t": d + 0.45, "v": 1.0, "ease": "back.out(1.4)"}]
        out.append(L)
    return out


def fall(n: int, src: str, parent: str = "p", kind: str = "model", size: float = 0.07, t0: float = 0.0, t1: float = 3.0, top: float = 1.9,
         bottom: float = -1.2, spread: float = 1.0, seed: int = 11) -> list[dict]:
    """Pieces falling past the product: start times spread over t0..t1 minus a fall, depth spread front to back."""
    rng = random.Random(seed)  # nosec B311
    out = []
    for i in range(n):
        z = rng.uniform(-0.8, 0.9)
        near = (z + 0.8) / 1.7  # 0 far .. 1 near
        L = _piece(i, kind, src, parent, size * (0.8 + 0.6 * near))
        x = rng.uniform(-spread, spread)
        if abs(x) < 0.25 and z > -0.3:
            x = math.copysign(0.25 + abs(x), x if x else 1.0)  # keep the label clear: nothing falls across its face
        dur = 1.6 - 0.5 * near
        s0 = t0 + (t1 - t0 - dur) * i / max(n - 1, 1) + rng.uniform(-0.08, 0.08)
        s0 = max(t0, s0)
        L["tracks"] = {"px": [{"t": s0, "v": x}, {"t": s0 + dur, "v": x + rng.uniform(-0.1, 0.1), "ease": "linear"}],
                       "py": [{"t": s0, "v": top}, {"t": s0 + dur, "v": bottom, "ease": "power1.in"}],
                       "pz": [{"t": s0, "v": z}],
                       "rx": [{"t": s0, "v": rng.uniform(0, 360)}, {"t": s0 + dur, "v": rng.uniform(360, 720), "ease": "linear"}],
                       "rz": [{"t": s0, "v": rng.uniform(0, 360)}, {"t": s0 + dur, "v": rng.uniform(-360, 0), "ease": "linear"}],
                       "opacity": [{"t": s0 - 0.01, "v": 0.0, "hold": True}, {"t": s0, "v": 1.0, "hold": True}]}
        out.append(L)
    return out


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _euler_xyz(R):
    """three.js Euler 'XYZ' (R = Rx Ry Rz) in degrees."""
    m13 = max(-1.0, min(1.0, R[0, 2]))
    y = math.asin(m13)
    if abs(m13) < 0.9999999:
        x, z = math.atan2(-R[1, 2], R[2, 2]), math.atan2(-R[0, 1], R[0, 0])
    else:
        x, z = math.atan2(R[2, 1], R[1, 1]), 0.0
    return [math.degrees(x), math.degrees(y), math.degrees(z)]


def simulate(n: int, product_mm: float, dims_mm=(3.45, 4.74, 3.19), radius: float = 0.17, restitution: float = 0.55, friction: float = 0.36,
             time_scale: float = 0.3, t0: float = 0.0, t1: float = 4.0, fps: float = 30.0, stagger: float = 0.09, top: float = 1.6,
             ring: tuple[float, float] = (0.2, 0.42), seed: int = 5, rolling: float = 0.1) -> list[dict]:
    """A rigid-body drop of n seeds onto the counter round the pack's base, at true scale and real gravity.

    Each seed is an ellipsoid (dims_mm: width, length, thickness; the length along the model's y) with its own
    inertia. Contacts are impulses at the lowest point of the ellipsoid (restitution and Coulomb friction), so a seed
    bounces, tumbles, rocks and comes to rest on its side by itself; seeds collide with each other (as spheres) and
    with the pack (a cylinder of `radius` product heights). Units are product heights (product_mm each); the film
    plays the drop at `time_scale` (0.3: 3.3x slow motion, as 100 fps footage played at 30). Returns per seed the
    film times and poses {t, c (centre), R (rotation)} sampled at fps."""
    rng = random.Random(seed)  # nosec B311: a seeded layout, not security
    u = 1.0 / float(product_mm)  # product heights per mm
    ax = np.array([dims_mm[0] / 2, dims_mm[1] / 2, dims_mm[2] / 2]) * u  # semi-axes (body x, y, z)
    g = 9810.0 * u  # mm/s^2 in product heights
    m = 1.0
    I_body = m / 5 * np.array([ax[1] ** 2 + ax[2] ** 2, ax[0] ** 2 + ax[2] ** 2, ax[0] ** 2 + ax[1] ** 2])
    rs = float(np.mean(ax[[0, 2]]))  # the seed's sphere for seed-seed and seed-pack contacts
    rest_v = 40.0 * u  # below 4 cm/s an impact does not bounce
    seeds = []
    for i in range(n):
        a = math.radians(rng.uniform(40, 320))  # round the back and sides: nothing settles in front of the label
        r = rng.uniform(*ring)
        land = np.array([r * math.sin(a), 0.0, r * math.cos(a)])
        start = land * rng.uniform(0.75, 0.95)
        start[1] = top + rng.uniform(-0.08, 0.08)
        axis = np.array([rng.gauss(0, 1) for _ in range(3)])
        axis /= np.linalg.norm(axis)
        ang = rng.uniform(0, math.pi)
        q = np.array([math.cos(ang / 2), *(axis * math.sin(ang / 2))])
        fall_t = math.sqrt(2 * start[1] / g)
        v = (land - start) / fall_t * np.array([1, 0, 1]) + np.array([rng.gauss(0, 30 * u), 0.0, rng.gauss(0, 30 * u)])
        w = np.array([rng.gauss(0, 1) for _ in range(3)])
        w = w / np.linalg.norm(w) * rng.uniform(12, 40)  # a tumble of 2 to 6 turns a second, as seeds leave a pour
        seeds.append({"c": start.copy(), "v": v, "q": q, "w": w, "start": t0 + i * stagger + rng.uniform(0, stagger * 0.5),
                      "e": max(0.3, min(0.75, rng.gauss(restitution, 0.06))), "still": 0.0, "asleep": False, "poses": []})
    dt = 1.0 / 2400.0  # real seconds per step
    frames = int(round((t1 - t0) * fps)) + 1
    n_steps_frame = max(1, int(round(time_scale / fps / dt)))
    dt = time_scale / fps / n_steps_frame
    up = np.array([0.0, 1.0, 0.0])
    for f in range(frames):
        tf = t0 + f / fps
        for _ in range(n_steps_frame):
            for sd in seeds:
                if tf < sd["start"] or sd["asleep"]:
                    continue
                R = _rot(sd["q"])
                Iinv = R @ np.diag(1.0 / I_body) @ R.T
                sd["v"][1] -= g * dt
                sd["c"] = sd["c"] + sd["v"] * dt
                wq = np.array([0.0, *sd["w"]])
                sd["q"] = sd["q"] + 0.5 * _quat_mul(wq, sd["q"]) * dt
                sd["q"] /= np.linalg.norm(sd["q"])
                R = _rot(sd["q"])
                Iinv = R @ np.diag(1.0 / I_body) @ R.T
                # floor: the ellipsoid's lowest point
                Ainv = R @ np.diag(ax ** 2) @ R.T
                d = -up
                rp = Ainv @ d / math.sqrt(float(d @ Ainv @ d))
                depth = -(sd["c"][1] + rp[1])
                contact = depth > -1e-6
                if depth > 0:
                    sd["c"][1] += depth
                    vc = sd["v"] + np.cross(sd["w"], rp)
                    vn = float(vc @ up)
                    if vn < 0:
                        e = sd["e"] if -vn > rest_v else 0.0
                        kn = 1 / m + float(up @ np.cross(Iinv @ np.cross(rp, up), rp))
                        jn = -(1 + e) * vn / kn
                        sd["v"] = sd["v"] + jn * up / m
                        sd["w"] = sd["w"] + Iinv @ np.cross(rp, jn * up)
                        vc = sd["v"] + np.cross(sd["w"], rp)
                        vt = vc - float(vc @ up) * up
                        sp = float(np.linalg.norm(vt))
                        if sp > 1e-9:
                            t_ = vt / sp
                            kt = 1 / m + float(t_ @ np.cross(Iinv @ np.cross(rp, t_), rp))
                            jt = min(sp / kt, friction * jn)
                            sd["v"] = sd["v"] - jt * t_ / m
                            sd["w"] = sd["w"] - Iinv @ np.cross(rp, jt * t_)
                if contact:
                    # rolling resistance (DEM's constant torque model, coefficient mu_r ~ 0.1 for grains): a torque of
                    # mu_r x load x radius against the spin, as a change of angular speed this step
                    wn = float(np.linalg.norm(sd["w"]))
                    lying = sd["c"][1] < 1.25 * float(np.max(ax[[0, 2]]))  # on its side; standing on end it must tip over
                    if wn > 1e-9 and lying:
                        dw = rolling * g * m * rs / float(np.mean(I_body)) * dt
                        sd["w"] *= max(0.0, 1.0 - dw / wn)
                # the pack: a cylinder round the y axis
                h = math.hypot(sd["c"][0], sd["c"][2])
                if h < radius + rs and sd["c"][1] < 1.0:
                    nrm = np.array([sd["c"][0], 0.0, sd["c"][2]]) / max(h, 1e-9)
                    sd["c"] = sd["c"] + nrm * (radius + rs - h)
                    vn = float(sd["v"] @ nrm)
                    if vn < 0:
                        sd["v"] = sd["v"] - (1 + 0.4) * vn * nrm
                # asleep once it has barely moved for a fifth of a second (real time)
                if contact and sd["c"][1] < 1.25 * float(np.max(ax[[0, 2]])) and np.linalg.norm(sd["v"]) < 8 * u and np.linalg.norm(sd["w"]) < 1.5:
                    sd["still"] += dt
                    if sd["still"] > 0.2:
                        sd["asleep"] = True
                else:
                    sd["still"] = 0.0
            # seed against seed (spheres, no friction)
            live = [sd for sd in seeds if tf >= sd["start"]]
            for i in range(len(live)):
                for j in range(i + 1, len(live)):
                    A, B = live[i], live[j]
                    dvec = B["c"] - A["c"]
                    dist = float(np.linalg.norm(dvec))
                    if 1e-9 < dist < 2 * rs:
                        nrm = dvec / dist
                        A["c"] = A["c"] - nrm * (2 * rs - dist) / 2
                        B["c"] = B["c"] + nrm * (2 * rs - dist) / 2
                        vr = float((B["v"] - A["v"]) @ nrm)
                        if vr < 0:
                            j_ = -(1 + 0.45) * vr / 2
                            A["v"] = A["v"] - j_ * nrm
                            B["v"] = B["v"] + j_ * nrm
                            A["asleep"] = B["asleep"] = False
                            A["still"] = B["still"] = 0.0
        for sd in seeds:
            if tf >= sd["start"] - 1e-9:
                sd["poses"].append({"t": round(tf, 5), "c": sd["c"].copy(), "R": _rot(sd["q"])})
    return seeds


def settle(n: int, src: str, parent: str = "p", kind: str = "model", size: float = 0.034, t0: float = 0.0, stagger: float = 0.09,
           top: float = 1.6, ring: tuple[float, float] = (0.2, 0.42), seed: int = 5, product_mm: float = 140.0,
           dims_mm=(3.45, 4.74, 3.19), radius: float = 0.17, surface: str = "linen", time_scale: float = 0.3,
           t1: float = 4.0, fps: float = 30.0, **_) -> list[dict]:
    """Seeds poured onto the counter round the pack: the rigid-body drop (simulate) baked into per-frame keys.
    The piece's model has its base at its origin, so each key places that point (centre minus the rotated half
    length). Angles are unwrapped so a key never jumps a turn between frames (the shutter samples in between)."""
    if kind != "model":
        raise CapabilityError("product: settle simulates 3D pieces (a registry sku), not sprites")
    if surface not in SURFACES:
        raise CapabilityError(f"product: ingredient surface is one of {', '.join(SURFACES)}")
    e, mu, rr = SURFACES[surface]
    sim = simulate(n, product_mm, dims_mm, radius, e, mu, time_scale, t0, t1, fps, stagger, top, ring, seed, rr)
    out = []
    for i, sd in enumerate(sim):
        L = _piece(i, kind, src, parent, size)
        half = np.array([0.0, size / 2, 0.0])
        keys = {k: [] for k in ("px", "py", "pz", "rx", "ry", "rz")}
        eul = []
        last = None
        for po in sd["poses"]:
            org = po["c"] - po["R"] @ half
            e = _euler_xyz(po["R"])
            if last is not None:
                e = [v + 360.0 * round((p_ - v) / 360.0) for v, p_ in zip(e, last, strict=True)]
            last = e
            eul.append(e)
            for k, v in zip(("px", "py", "pz"), org, strict=True):
                keys[k].append({"t": po["t"], "v": round(float(v), 6), "ease": "linear"})
            for k, v in zip(("rx", "ry", "rz"), e, strict=True):
                keys[k].append({"t": po["t"], "v": round(float(v), 3), "ease": "linear"})
        # drop the keys of a seed at rest (its last pose holds)
        for k in keys:
            ks = keys[k]
            while len(ks) > 2 and abs(ks[-1]["v"] - ks[-2]["v"]) < 1e-6 and abs(ks[-2]["v"] - ks[-3]["v"]) < 1e-6:
                ks.pop(-2)
        L["tracks"] = {**keys, "opacity": [{"t": sd["start"] - 0.01, "v": 0.0, "hold": True}, {"t": sd["start"], "v": 1.0, "hold": True}]}
        out.append(L)
    return out


def build(style: str, n: int, src: str, **kw) -> list[dict]:
    if style not in STYLES:
        raise CapabilityError(f"product: ingredient style is one of {', '.join(STYLES)}")
    if not 1 <= n <= 40:
        raise CapabilityError("product: 1 to 40 ingredient pieces")
    return {"orbit": orbit, "fall": fall, "settle": settle}[style](n, src, **kw)
