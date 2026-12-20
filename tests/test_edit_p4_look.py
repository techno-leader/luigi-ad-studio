"""P4 colour: method "look", a reference's stylised grade (tone curve, per-band tint and saturation, hue-sector
saturation, skin protection), tested on synthetic scenes and end to end on the local backend."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import backends as B
from luigi.edit import licences, run
from luigi.edit.caps import colour as C
from luigi.edit.registry import get
from luigi.edit.videoio import Writer


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def scene(seed=0, w=96, h=160):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 0.5) + rng.normal(0, 0.02, (h, w, 3))
    img[:, :48] *= np.linspace(0.3, 1.2, h)[:, None, None]
    img[(xx - 48) ** 2 + (yy - 60) ** 2 < 20 ** 2] = (0.80, 0.60, 0.50)  # skin
    img[110:150, 10:40] = (0.20, 0.55, 0.25)  # green
    img[110:150, 55:85] = (0.25, 0.30, 0.65)  # blue
    return np.clip(img, 0, 1)


def stylise(rgb):
    """A known look: crushed contrast curve, teal shadows, warm highlights, muted greens."""
    lab = C.rgb_to_lab(rgb)
    L = lab[..., 0]
    lab[..., 0] = np.clip(50 + (L - 50) * 1.35, 0, 100)
    w = C.band_weights(lab[..., 0])
    lab[..., 1] += -8 * w[..., 0] + 6 * w[..., 2]
    lab[..., 2] += -12 * w[..., 0] + 14 * w[..., 2]
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    green = np.abs(C.wrap(h - 135)) < 40
    lab[..., 1:][green] *= 0.5
    return np.clip(C.lab_to_rgb(lab), 0, 1)


def test_tone_curve_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    ls, lh = rng.uniform(20, 80, 5000), rng.uniform(5, 98, 5000)
    x, y = C.fit_tone(ls, lh)
    f = C.monotone(x, y)
    v = f(np.linspace(0, 100, 501))
    assert np.all(np.diff(v) >= -1e-9) and 0 <= v[0] and v[-1] <= 100
    s = np.diff(y) / np.diff(x)
    assert s.min() >= 0.45 - 1e-6 and s.max() <= 2.2 + 1e-6
    assert abs(f(50.0) - 51.5) < 6  # the middle maps to the middle


def test_look_recovers_a_known_stylisation():
    src = scene(1).reshape(-1, 3)
    ref = stylise(scene(2)).reshape(-1, 3)
    t = C.fit_transfer("look", src, ref, look={"skin_protect": 0.0, "hues": True})
    before, after = C.look_report(src, ref), C.look_report(C.apply_transfer(src, t), ref)
    assert after["lum_percentile_error"] < before["lum_percentile_error"] / 2
    assert after["tint_difference_mean"] < before["tint_difference_mean"] / 2
    assert t["bands"][0]["offset"][1] < 0 < t["bands"][2]["offset"][1]  # teal shadows, warm highlights
    assert t["sectors"] is not None and min(t["sectors"]) < 0.9  # some hue sector desaturated (the greens)


def test_skin_protection_keeps_skin_near_the_neutral_match():
    src = scene(1).reshape(-1, 3)
    ref = stylise(scene(2)).reshape(-1, 3)
    skin = np.tile([[0.80, 0.60, 0.50]], (400, 1))
    px = np.array([[0.80, 0.60, 0.50]])
    out = {}
    for p in (0.0, 1.0):
        t = C.fit_transfer("look", src, ref, src_skin=skin, hero_skin=skin, look={"skin_protect": p})
        out[p] = np.linalg.norm(C.rgb_to_lab(C.apply_transfer(px, t)) - C.rgb_to_lab(C.apply_transfer(px, t["neutral"])))
    assert out[1.0] < 0.5 < out[0.0]


def test_look_is_registered_and_clean():
    cap = get("colour")
    assert "luigi/look-transfer" in cap.models(B.LOCAL, cap.validate({"method": "look"}))
    licences.check(cap.models(B.LOCAL, cap.validate({"method": "look"})), "client")
    for bad in ({"skin_protect": 2}, {"look_hues": "yes"}):
        with pytest.raises(Exception):
            cap.validate(bad)


def test_look_end_to_end_on_the_local_backend(tmp_path, cache):
    src = tmp_path / "src.mp4"
    with Writer(src, 96, 160, 10) as wr:
        for k in range(6):
            wr.write((scene(k) * 255).astype(np.uint8))
    ref = tmp_path / "ref.png"
    Image.fromarray((stylise(scene(9)) * 255).astype(np.uint8)).save(ref)
    r = run("colour", {"src": src, "hero": ref}, {"method": "look", "samples": 4}, backend="local", cache_root=cache)
    m = r.metrics
    assert m["method"] == "look" and m["region"] == "all"
    assert m["look_lum_error_after"] < m["look_lum_error_before"] and m["look_tint_difference_after"] < m["look_tint_difference_before"]
    assert Path(r.files["match"]).exists() and Path(r.files["graded"]).exists()
