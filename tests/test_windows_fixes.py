"""Regression tests for the fixes made while finishing the first three films on Windows (17 Oct 2026)."""
import threading

import numpy as np
import pytest
from PIL import Image
from test_providers import fal_with, no_io  # noqa: F401  (fixture; tests/ is on sys.path under pytest's default import mode)

from luigi import styles
from luigi.media import typekit as T
from luigi.pipeline import Builder
from luigi.providers import Router


def test_fal_sfx_never_asks_for_less_than_half_a_second(monkeypatch, tmp_path, no_io):  # noqa: F811
    p = fal_with({("POST", "sound-effects"): {"status_url": "https://queue.fal.run/s/9", "response_url": "https://queue.fal.run/r/9"},
                  ("GET", "/s/9"): {"status": "COMPLETED"}, ("GET", "/r/9"): {"audio": {"url": "https://v3.fal.media/a.mp3"}}}, monkeypatch)
    p.sfx("a single soft UI pop click", tmp_path / "pop.wav", seconds=0.4)
    assert p._q.calls[0][2]["duration_seconds"] == 0.5   # ElevenLabs answers 422 below 0.5 s


def test_oner_label_stays_inside_the_safe_width():
    st = styles.get("oner")
    im = Image.new("RGBA", (T.W, T.H), (20, 20, 20, 255))   # the timeline draws type onto RGBA frames
    ctx = styles.Ctx(palette={}, film={}, brand_name="B", product_name="P")
    st.draw(im, {"kind": "label", "text": "Dramatisation of a verified review", "at": 0, "until": 5, "y": 1190, "size": 40}, 2.0, ctx)
    cols = np.where(np.asarray(im.convert("RGB")).max(axis=(0, 2)) > 60)[0]
    assert cols.size and cols.min() >= 60 and cols.max() <= T.W - 60


def test_oner_shade_darkens_only_bright_pictures():
    st = styles.get("oner")
    bright = Image.new("RGB", (T.W, T.H), (235, 225, 210))
    dark = Image.new("RGB", (T.W, T.H), (40, 30, 25))
    st._shade(bright, 600, 800, 0.42)
    st._shade(dark, 600, 800, 0.42)
    assert bright.getpixel((540, 700))[0] < 200 and bright.getpixel((540, 100))[0] == 235
    assert dark.getpixel((540, 700)) == (40, 30, 25)


def test_manifest_keeps_every_entry_under_parallel_writes(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"), log=lambda m: None)
    threads = [threading.Thread(target=b._remember, args=(f"still:k{i}.png", {"film": "paper_skin", "id": f"k{i}"})) for i in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len([k for k in b._manifest() if k.startswith("still:k")]) == 24


@pytest.mark.slow
def test_make_files_use_forward_slashes(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"), log=lambda m: None)
    out = b.make(["stills", "clips", "sound", "master"])
    assert all("\\" not in f for f in out["master"]["files"])
