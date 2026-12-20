import numpy as np
import pytest
from PIL import Image

from luigi.media import audio as A
from luigi.media import ffmpeg, looks
from luigi.media import verify as V
from luigi.media.timeline import TRANSITIONS, Shot, Timeline, blend, fill
from luigi.media.typekit import H, W
from luigi.providers.local import procedural_music, write_wav


@pytest.fixture
def clip(tmp_path):
    out = tmp_path / "src.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=540x960:rate=30:duration=3", "-pix_fmt", "yuv420p", str(out)])
    return out


def test_fill_covers_canvas():
    im = fill(Image.new("RGB", (300, 300), (10, 20, 30)), 1.1, 0.2, 0.8)
    assert im.size == (W, H)


@pytest.mark.parametrize("kind", [k for k in TRANSITIONS if k != "cut"])
def test_every_transition_blends(kind):
    a = Image.new("RGB", (W, H), (255, 0, 0))
    b = Image.new("RGB", (W, H), (0, 0, 255))
    for p in (0.0, 0.5, 1.0):
        assert blend(a, b, p, kind).size == (W, H)


def test_speed_ramp_offsets():
    s = Shot(0, 2, src="x", speed=(2.0, 1.0))
    assert s.src_offset(0) == 0
    assert s.src_len() == pytest.approx(3.0)  # average speed 1.5 over 2 s


def test_timeline_validates_inputs(tmp_path):
    tl = Timeline(dur=1, cache=tmp_path)
    with pytest.raises(ValueError):
        tl.shot(1.0, 0.5, image=Image.new("RGB", (10, 10)))
    with pytest.raises(ValueError):
        tl.shot(0, 1)
    with pytest.raises(ValueError):
        tl.cut(0.5, "teleport")


@pytest.mark.slow
def test_render_short_film_with_audio(tmp_path, clip):
    tl = Timeline(fps=30, dur=2.0, cache=tmp_path / "c", step=1 / 12)
    tl.shot(0, 1.0, src=clip, src_in=0.5, speed=(1.5, 1.0), scale=(1.0, 1.1))
    tl.shot(1.0, 2.0, image=Image.new("RGB", (800, 800), (200, 180, 150)))
    tl.cut(1.0, "paper", 0.4)
    tl.fx(lambda im, t: looks.grade_clay(im))
    tl.post(looks.boil())
    tl.gfx(lambda im, t: im.paste((255, 255, 255, 255), (400, 800, 600, 900)))
    m = write_wav(tmp_path / "m.wav", procedural_music("playful", 3.0))
    tl.music(m, gain_db=-10)
    out = tl.render(tmp_path / "out.mp4")
    pr = ffmpeg.probe(out)
    assert (pr["width"], pr["height"]) == (W, H) and abs(pr["duration"] - 2.0) < 0.15 and pr["has_audio"]
    lay = tl.gfx_frame(0.5)
    assert lay.getbbox() == (400, 800, 600, 900)
    sz = V.safe_zone(tl, step=0.5)
    assert sz["ok"]


@pytest.mark.slow
def test_loudness_normalise_hits_target(tmp_path):
    t = np.arange(48000 * 4) / 48000
    write_wav(tmp_path / "a.wav", 0.05 * np.sin(2 * np.pi * 220 * t))
    out = A.normalise(tmp_path / "a.wav", tmp_path / "b.wav", lufs=-14, true_peak=-1.5)
    assert abs(out["I"] + 14) < 1.0 and out["TP"] <= -1.0


def test_safe_zone_flags_type_outside_band(tmp_path):
    tl = Timeline(dur=1.0, cache=tmp_path)
    tl.shot(0, 1, image=Image.new("RGB", (10, 10)))
    tl.gfx(lambda im, t: im.paste((255, 255, 255, 255), (300, 100, 700, 200)))
    assert not V.safe_zone(tl, step=0.5)["ok"]
    assert V.safe_zone(tl, step=0.5, exempt=[(0, 1)])["ok"]
