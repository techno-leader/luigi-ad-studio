"""A small real project for the B1 render tests: two synthetic clips with a voice stand-in, two caption pages, a title."""
import math
from pathlib import Path

import numpy as np

from luigi.edit import synth as S
from luigi.edit.videoio import Writer
from luigi.media import ffmpeg
from luigi.project.assets import describe_file
from luigi.project.ids import new_id
from luigi.safety import media_arg

SR = 48000


def speechy(seconds, bursts):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * math.pi * 180 * k * t) / k for k in range(1, 6)) * 0.2
    gate = np.zeros_like(t)
    for a, b in bursts:
        gate[(t >= a) & (t < b)] = 1.0
    x = x * gate + np.random.default_rng(0).normal(0, 0.0005, len(t))
    return np.stack([x, x], axis=1).astype(np.float32)


def clip(path: Path, seconds: float, colour, fps=30, w=180, h=320, bursts=((0.2, 1.4),)) -> Path:
    silent = path.with_name(path.stem + "_v.mp4")
    yy, xx = np.mgrid[0:h, 0:w]
    with Writer(silent, w, h, fps) as wr:
        for i in range(int(seconds * fps)):
            f = np.zeros((h, w, 3), np.uint8)
            f[...] = colour
            f[(xx - (20 + 3 * i) % w) ** 2 + (yy - h // 2) ** 2 < 400] = (240, 220, 200)
            wr.write(f)
    wav = S.write_wav(path.with_suffix(".wav"), speechy(seconds, bursts))
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(silent), "-i", media_arg(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-c:a", "aac", "-shortest", media_arg(path)])
    return path


def make_project(svc, tmp: Path, slug="demo"):
    """Returns (revision after setup, ids). Shots: hook (a, 0 to 1.5 s), claim (b, 1.5 to 2.7 s); cutaway of c over the claim."""
    a = clip(tmp / "take1.mp4", 3.0, (150, 110, 90))
    b = clip(tmp / "take2.mp4", 3.0, (70, 120, 90), bursts=((0.3, 1.2),))
    c = clip(tmp / "bottle.mp4", 3.0, (60, 60, 140), bursts=())
    o = svc.create(slug, "Demo")
    ids = {k: new_id("ast") for k in ("a", "b", "c")} | {k: new_id("itm") for k in ("hook", "claim", "cut")} | {k: new_id("cap") for k in ("c1", "c2")}
    ops = [{"op": "asset.add", "id": ids["a"], "asset": describe_file(a)}, {"op": "asset.add", "id": ids["b"], "asset": describe_file(b)},
           {"op": "asset.add", "id": ids["c"], "asset": describe_file(c)},
           {"op": "item.insert", "id": ids["hook"], "track": "V1", "asset": ids["a"], "src": {"in": 3, "out": 48}, "at": 0, "label": "hook"},
           {"op": "item.insert", "id": ids["claim"], "track": "V1", "asset": ids["b"], "src": {"in": 6, "out": 42}, "at": 45, "label": "claim"},
           {"op": "item.insert", "id": ids["cut"], "track": "V2", "asset": ids["c"], "src": {"in": 30, "out": 42}, "at": 60, "label": "bottle"},
           {"op": "caption.add", "id": ids["c1"], "tl": {"in": 3, "out": 40}, "text": "My skin felt like paper"},
           {"op": "caption.add", "id": ids["c2"], "tl": {"in": 48, "out": 78}, "text": "Now it feels soft"},
           {"op": "title.add", "tl": {"in": 60, "out": 80}, "text": "Shop now", "role": "cta"}]
    r = svc.apply(slug, o.revision, ops, actor={"kind": "cli", "name": "fixture"}, reason="first cut")
    return r, ids, {"a": a, "b": b, "c": c}
