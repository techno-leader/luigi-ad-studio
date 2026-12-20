"""The render engine: a timeline of shots (video clips or still images), transitions, a type layer, looks and a
four-layer audio mix, rendered frame by frame (PIL + numpy) and piped to ffmpeg.

    tl = Timeline(fps=30, dur=24.0, cache=cache_dir)
    tl.shot(src=clip, src_in=0.2, tl_in=0, tl_out=3.2, speed=(1.6, 1.0), scale=(1.0, 1.06))
    tl.shot(image=pil_or_callable, tl_in=3.2, tl_out=5.0)
    tl.cut(3.2, "whip_left", 0.4)
    tl.fx(grade_fn)             # on the picture, before type
    tl.gfx(lambda im, t: ...)   # the type layer
    tl.post(fx_fn)              # on the finished frame (grain, boil, vignette)
    tl.music(path, gain_db=-16); tl.duck(-8); tl.sfx(path, at); tl.ambience(path, a, b); tl.voice(path, at)
    tl.render(out_mp4, audio_wav=normalised)

Shot sources are extracted once to JPEG sequences in the cache (keyed by sha256 of the source identity and span),
so re-renders are cheap. `step` quantises time (stop-motion on twos: step=1/12).
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess  # nosec B404: argv lists to the resolved ffmpeg binary
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ..safety import media_arg, open_image
from . import ffmpeg
from .typekit import H, W, clamp, ease_io, lerp

SR = 48000


def fill(im: Image.Image, scale: float = 1.0, cx: float = 0.5, cy: float = 0.5, size=(W, H)) -> Image.Image:
    """Cover the canvas with im at `scale`, crop centred on (cx, cy) in 0..1."""
    w, h = size
    s = max(w / im.width, h / im.height) * scale
    im2 = im.resize((max(w, round(im.width * s)), max(h, round(im.height * s))), Image.BILINEAR)
    x = int((im2.width - w) * clamp(cx))
    y = int((im2.height - h) * clamp(cy))
    return im2.crop((x, y, x + w, y + h))


@dataclass
class Shot:
    tl_in: float
    tl_out: float
    src: str | None = None
    image: object = None
    src_in: float = 0.0
    speed: object = 1.0
    scale: object = 1.0
    cx: object = 0.5
    cy: object = 0.5
    grade: Callable | None = None
    label: str = ""
    frames: list = field(default_factory=list)
    rate: float = 30.0

    @property
    def dur(self) -> float:
        return self.tl_out - self.tl_in

    def speeds(self) -> tuple[float, float]:
        if isinstance(self.speed, (tuple, list)):
            return float(self.speed[0]), float(self.speed[1])
        return float(self.speed), float(self.speed)

    def src_offset(self, p: float) -> float:
        """Seconds into the source at shot progress p (linear speed ramp s0 -> s1)."""
        s0, s1 = self.speeds()
        return self.dur * (s0 * p + (s1 - s0) * p * p / 2)

    def src_len(self) -> float:
        return self.src_offset(1.0)

    def val(self, v, p):
        if callable(v):
            return v(p)
        if isinstance(v, (tuple, list)):
            return lerp(v[0], v[1], ease_io(p))
        return v


# ------------------------------------------------------------------ transitions
def _smear(im: Image.Image, k: float) -> Image.Image:
    if k <= 1:
        return im
    return im.resize((max(8, int(W / k)), H), Image.BILINEAR).resize((W, H), Image.BILINEAR)


def blend(fa: Image.Image, fb: Image.Image, p: float, kind: str) -> Image.Image:
    p = clamp(p)
    e = ease_io(p)
    if kind in ("xfade", "morph"):
        return Image.blend(fa, fb, e)
    if kind in ("dip_black", "dip_white", "flash", "dip_cream"):
        col = {"dip_black": (0, 0, 0), "dip_white": (255, 255, 255), "flash": (255, 250, 240), "dip_cream": (246, 236, 220)}[kind]
        mid = Image.new("RGB", (W, H), col)
        return Image.blend(fa, mid, ease_io(p * 2)) if p < 0.5 else Image.blend(mid, fb, ease_io((p - 0.5) * 2))
    if kind in ("whip_left", "whip_right"):
        off = int(e * W) * (1 if kind == "whip_left" else -1)
        c = Image.new("RGB", (W, H))
        c.paste(fa, (-off, 0))
        c.paste(fb, (W - off if off > 0 else -W - off, 0))
        return _smear(c, 1 + 22 * math.sin(math.pi * p))
    if kind in ("push_up", "push_left"):
        c = Image.new("RGB", (W, H))
        if kind == "push_up":
            off = int(e * H)
            c.paste(fa, (0, -off))
            c.paste(fb, (0, H - off))
        else:
            off = int(e * W)
            c.paste(fa, (-off, 0))
            c.paste(fb, (W - off, 0))
        return c
    if kind == "zoom":
        s = 1 + 0.35 * e
        za = fa.resize((int(W * s), int(H * s)), Image.BILINEAR)
        za = za.crop(((za.width - W) // 2, (za.height - H) // 2, (za.width - W) // 2 + W, (za.height - H) // 2 + H))
        zs = 1.35 - 0.35 * e
        zb = fb.resize((int(W * zs), int(H * zs)), Image.BILINEAR)
        zb = zb.crop(((zb.width - W) // 2, (zb.height - H) // 2, (zb.width - W) // 2 + W, (zb.height - H) // 2 + H))
        out = Image.blend(za, zb, clamp((p - 0.35) / 0.3))
        return out.filter(ImageFilter.GaussianBlur(4 * math.sin(math.pi * p)))
    if kind == "iris":
        r = int(e * math.hypot(W, H) / 2)
        m = Image.new("L", (W, H), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(m).ellipse((W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r), fill=255)
        return Image.composite(fb, fa, m.filter(ImageFilter.GaussianBlur(18)))
    if kind == "paper":
        # a torn-paper wipe from bottom to top with a ragged, slightly shadowed edge
        y_edge = int(H * (1 - e))
        rng = np.random.default_rng(11)
        jag = np.cumsum(rng.normal(0, 6, W // 8 + 2)).astype(int)
        jag = jag - jag.mean().astype(int)
        mask = np.zeros((H, W), np.uint8)
        xs = np.arange(W)
        edge = y_edge + np.interp(xs, np.arange(len(jag)) * 8, jag)
        yy = np.arange(H)[:, None]
        mask[yy >= edge[None, :]] = 255
        m = Image.fromarray(mask)
        out = Image.composite(fb, fa, m)
        sh = Image.fromarray(((yy >= edge[None, :] - 14) & (yy < edge[None, :])).astype(np.uint8) * 90)
        dark = Image.new("RGB", (W, H), (30, 22, 14))
        return Image.composite(dark, out, sh.filter(ImageFilter.GaussianBlur(6)))
    if kind == "leak":
        out = np.asarray(Image.blend(fa, fb, e)).astype(np.float32)
        k = math.sin(math.pi * p)
        yy, xx = np.mgrid[0:H:8, 0:W:8]
        g = np.exp(-(((xx - W * (0.2 + 0.6 * p)) / 520) ** 2 + ((yy - H * 0.3) / 900) ** 2))
        g = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)).astype(np.float32) / 255
        out += (k * 120 * g)[..., None] * np.array([1.0, 0.62, 0.3])
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return fb if p >= 0.5 else fa


TRANSITIONS = ("cut", "xfade", "morph", "dip_black", "dip_white", "dip_cream", "flash", "whip_left", "whip_right", "push_up",
               "push_left", "zoom", "iris", "paper", "leak")


class Timeline:
    def __init__(self, fps: int = 30, dur: float = 10.0, cache: str | os.PathLike = ".luigi_cache", bg=(16, 16, 16), step: float | None = None):
        self.fps, self.dur, self.bg, self.step = int(fps), float(dur), bg, step
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.shots: list[Shot] = []
        self.trans: list[tuple[float, float, str]] = []
        self.fx_fns: list[Callable] = []
        self.gfx_fns: list[Callable] = []
        self.post_fns: list[Callable] = []
        self.audio: dict = {"music": None, "voice": [], "sfx": [], "amb": [], "duck": None}
        self._prepared = False

    # ---------------- building
    def shot(self, tl_in: float, tl_out: float, src=None, image=None, **kw) -> Shot:
        if tl_out <= tl_in:
            raise ValueError(f"shot ends before it starts ({tl_in} -> {tl_out})")
        if src is None and image is None:
            raise ValueError("a shot needs a src clip or an image")
        s = Shot(float(tl_in), float(tl_out), src=os.fspath(src) if src is not None else None, image=image, **kw)
        self.shots.append(s)
        self._prepared = False
        return s

    def cut(self, t: float, kind: str = "xfade", d: float = 0.5) -> None:
        if kind not in TRANSITIONS:
            raise ValueError(f"unknown transition {kind!r}")
        if kind != "cut":
            self.trans.append((float(t), float(d), kind))

    def fx(self, fn: Callable) -> None:
        self.fx_fns.append(fn)

    def gfx(self, fn: Callable) -> None:
        self.gfx_fns.append(fn)

    def post(self, fn: Callable) -> None:
        self.post_fns.append(fn)

    def music(self, path, gain_db: float = -16.0, env=None, start: float = 0.0, fade_out: float = 0.8) -> None:
        self.audio["music"] = {"path": os.fspath(path), "gain_db": gain_db, "env": env or [], "start": start, "fade_out": fade_out}

    def voice(self, path, tl_in: float, src_in: float = 0.0, src_out: float | None = None, gain_db: float = 0.0, kind: str = "voice") -> None:
        self.audio["voice"].append({"src": os.fspath(path), "in": float(src_in), "out": src_out, "tl": float(tl_in), "gain_db": gain_db, "kind": kind})

    def sfx(self, path, tl_in: float, gain_db: float = -14.0, dur: float | None = None, pan: float = 0.0, peak: float = -12.0, label: str = "") -> None:
        self.audio["sfx"].append({"src": os.fspath(path), "tl": float(tl_in), "gain_db": gain_db, "dur": dur, "pan": pan, "peak": peak, "label": label})

    def ambience(self, path, tl_in: float, tl_out: float, gain_db: float = -26.0, xfade: float = 0.6, rms: float = -30.0, label: str = "") -> None:
        self.audio["amb"].append({"src": os.fspath(path), "tl_in": float(tl_in), "tl_out": float(tl_out), "gain_db": gain_db, "xfade": xfade, "rms": rms, "label": label})

    def duck(self, db: float = -8.0, attack: float = 0.12, release: float = 0.45, pre: float = 0.08) -> None:
        self.audio["duck"] = {"db": db, "attack": attack, "release": release, "pre": pre}

    # ---------------- frames
    def _key(self, s: Shot) -> str:
        st = os.stat(s.src)
        ident = f"{os.path.abspath(s.src)}|{st.st_size}|{int(st.st_mtime)}|{s.src_in:.3f}|{s.src_len():.3f}|{s.rate:.3f}"
        return hashlib.sha256(ident.encode()).hexdigest()[:20]

    def _extract(self, s: Shot) -> None:
        if s.src is None:
            s.frames = []
            return
        s0, s1 = s.speeds()
        s.rate = self.fps * max(s0, s1, 0.05)
        d = self.cache / self._key(s)
        need = int(math.ceil(s.src_len() * s.rate)) + 1
        if d.is_dir():
            files = sorted(d.glob("f*.jpg"))
            if len(files) >= max(1, need - 2):
                s.frames = [str(f) for f in files]
                return
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        vf = f"fps={s.rate:.4f},scale={W}:{H}:force_original_aspect_ratio=increase"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{s.src_in:.3f}", "-t", f"{s.src_len() + 0.25:.3f}", "-i", media_arg(s.src),
                    "-vf", vf, "-q:v", "2", media_arg(d / "f%05d.jpg")])
        s.frames = [str(f) for f in sorted(d.glob("f*.jpg"))]
        if not s.frames:
            raise RuntimeError(f"no frames extracted from {s.src} at {s.src_in}s")

    def prepare(self) -> None:
        if self._prepared:
            return
        for s in self.shots:
            self._extract(s)
        self.shots.sort(key=lambda s: s.tl_in)
        self._prepared = True

    def _shot_at(self, t: float) -> Shot | None:
        for s in self.shots:
            if s.tl_in <= t < s.tl_out:
                return s
        if self.shots and t >= self.shots[-1].tl_out:
            return self.shots[-1]
        return None

    def shot_frame(self, s: Shot, t: float) -> Image.Image:
        p = clamp((t - s.tl_in) / max(s.dur, 1e-6))
        if s.src is None:
            im = s.image(p) if callable(s.image) else s.image
            im = fill(im.convert("RGB"), s.val(s.scale, p), s.val(s.cx, p), s.val(s.cy, p))
        else:
            i = int(s.src_offset(p) * s.rate)
            i = max(0, min(len(s.frames) - 1, i))
            with open_image(s.frames[i]) as raw:
                im = fill(raw.convert("RGB"), s.val(s.scale, p), s.val(s.cx, p), s.val(s.cy, p))
        return s.grade(im) if s.grade else im

    def picture(self, t: float) -> Image.Image:
        for tc, d, kind in self.trans:
            if tc - d / 2 <= t < tc + d / 2:
                a = self._shot_at(tc - 1e-3)
                b = self._shot_at(tc + 1e-3)
                if a is not None and b is not None and a is not b:
                    return blend(self.shot_frame(a, min(t, a.tl_out - 1e-3)), self.shot_frame(b, max(t, b.tl_in)), (t - (tc - d / 2)) / d, kind)
        s = self._shot_at(t)
        if s is None:
            return Image.new("RGB", (W, H), self.bg)
        return self.shot_frame(s, t)

    def qt(self, t: float) -> float:
        return math.floor(t / self.step + 1e-6) * self.step if self.step else t

    def frame(self, t: float, with_gfx: bool = True) -> Image.Image:
        t = self.qt(t)
        im = self.picture(t)
        for fn in self.fx_fns:
            im = fn(im, t) or im
        base = im.convert("RGBA")
        if with_gfx:
            for fn in self.gfx_fns:
                fn(base, t)
        out = base.convert("RGB")
        for fn in self.post_fns:
            out = fn(out, t) or out
        return out

    def gfx_frame(self, t: float) -> Image.Image:
        t = self.qt(t)
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for fn in self.gfx_fns:
            fn(lay, t)
        return lay

    # ---------------- audio
    def _decode(self, path: str, a: float | None = None, b: float | None = None) -> np.ndarray:
        args = ["-loglevel", "error"]
        if a is not None:
            args += ["-ss", f"{a:.3f}"]
        args += ["-i", media_arg(path)]
        if a is not None and b is not None:
            args += ["-t", f"{max(0.01, b - a):.3f}"]
        args += ["-vn", "-ac", "2", "-ar", str(SR), "-f", "s16le", "-"]
        r = ffmpeg.run(args, timeout=600)
        x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return x.reshape(-1, 2) if x.size else np.zeros((1, 2), np.float32)

    def _n(self) -> int:
        return int(self.dur * SR) + SR // max(1, self.fps)

    def _music_track(self, n: int) -> np.ndarray:
        m = self.audio["music"]
        if not m:
            return np.zeros((n, 2), np.float32)
        x = self._decode(m["path"], m["start"], m["start"] + self.dur + 1)[:n]
        if len(x) < n:
            x = np.vstack([x, np.zeros((n - len(x), 2), np.float32)])
        t = np.arange(n) / SR
        if m["env"]:
            pts = sorted(m["env"])
            g_db = np.interp(t, [p[0] for p in pts], [p[1] for p in pts]) + m["gain_db"]
        else:
            g_db = np.full(n, m["gain_db"], np.float32)
        g = (10 ** (g_db / 20)).astype(np.float32)
        fo = int(m.get("fade_out", 0.8) * SR)
        if fo:
            g[-fo:] *= np.linspace(1, 0, fo)
        if self.audio.get("duck") and self.audio["voice"]:
            g = g * self._duck_gain(n, self.audio["duck"])
        return x * g[:, None]

    def _duck_gain(self, n: int, d: dict) -> np.ndarray:
        """Gain 1.0 in silence and 10^(db/20) under speech, smoothed per 10 ms block (attack down, release up)."""
        blk = SR // 100
        nb = n // blk + 1
        tb = np.arange(nb) * blk / SR
        under = np.zeros(nb, bool)
        for v in self.audio["voice"]:
            length = (v["out"] - v["in"]) if v["out"] else self._vlen(v)
            under |= (tb >= v["tl"] - d["pre"]) & (tb <= v["tl"] + length)
        target = np.where(under, 10 ** (d["db"] / 20), 1.0)
        ka = 1 - math.exp(-0.01 / max(d["attack"], 0.005))
        kr = 1 - math.exp(-0.01 / max(d["release"], 0.005))
        g, out = 1.0, np.empty(nb, np.float32)
        for i in range(nb):
            tg = target[i]
            g += (tg - g) * (ka if tg < g else kr)
            out[i] = g
        return np.interp(np.arange(n), np.arange(nb) * blk, out).astype(np.float32)

    def _vlen(self, v: dict) -> float:
        if "_len" not in v:
            v["_len"] = ffmpeg.duration(v["src"]) - v["in"]
        return v["_len"]

    def _sfx_track(self, n: int) -> np.ndarray:
        mix = np.zeros((n, 2), np.float32)
        for e in self.audio["sfx"]:
            x = self._decode(e["src"], 0.0, e["dur"] if e["dur"] else 30.0)
            if e["peak"] is not None:
                x = x * (10 ** (e["peak"] / 20) / (float(np.abs(x).max()) + 1e-9))
            x = x * (10 ** (e["gain_db"] / 20))
            fo = min(len(x), int(0.06 * SR))
            if fo > 1:
                x[-fo:] *= np.linspace(1, 0, fo)[:, None]
            if e["pan"]:
                pl, pr = math.sqrt((1 - e["pan"]) / 2), math.sqrt((1 + e["pan"]) / 2)
                x = x * np.array([pl, pr], np.float32) * 1.414
            i0 = int(e["tl"] * SR)
            i1 = min(n, i0 + len(x))
            if i1 > i0 >= 0:
                mix[i0:i1] += x[: i1 - i0]
        return mix

    def _amb_track(self, n: int) -> np.ndarray:
        mix = np.zeros((n, 2), np.float32)
        for a in self.audio["amb"]:
            need = int((a["tl_out"] - a["tl_in"]) * SR)
            x = self._decode(a["src"])
            if len(x) < 2:
                continue
            reps = int(math.ceil(need / max(1, len(x)))) + 1
            x = np.tile(x, (reps, 1))[:need]
            if a["rms"] is not None:
                x = x * (10 ** (a["rms"] / 20) / (float(np.sqrt(np.mean(x ** 2))) + 1e-9))
            x = x * (10 ** (a["gain_db"] / 20))
            f = min(int(a["xfade"] * SR), len(x) // 2)
            if f > 1:
                x[:f] *= np.sin(np.linspace(0, np.pi / 2, f))[:, None]
                x[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None]
            i0 = int(a["tl_in"] * SR)
            i1 = min(n, i0 + len(x))
            if i1 > i0 >= 0:
                mix[i0:i1] += x[: i1 - i0]
        return mix

    def _voice_track(self, n: int, kind: str | None = None) -> np.ndarray:
        mix = np.zeros((n, 2), np.float32)
        for v in self.audio["voice"]:
            if kind is not None and v["kind"] != kind:
                continue
            x = self._decode(v["src"], v["in"], v["out"]) * (10 ** (v["gain_db"] / 20))
            f = min(int(0.012 * SR), len(x) // 2)
            if f > 1:
                x[:f] *= np.linspace(0, 1, f)[:, None]
                x[-f:] *= np.linspace(1, 0, f)[:, None]
            i0 = int(v["tl"] * SR)
            i1 = min(n, i0 + len(x))
            if i1 > i0 >= 0:
                mix[i0:i1] += x[: i1 - i0]
        return mix

    @staticmethod
    def write_wav(path, sig: np.ndarray) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(sig, -1, 1) * 32767).astype(np.int16).tobytes())
        return path

    def stems(self) -> dict[str, np.ndarray]:
        n = self._n()
        out = {"music": self._music_track(n), "sfx": self._sfx_track(n), "ambience": self._amb_track(n)}
        for k in sorted({v["kind"] for v in self.audio["voice"]}):
            out[k] = self._voice_track(n, k)
        return out

    def mix(self, wav_out, stems_dir=None, tag: str = "film") -> Path:
        st = self.stems()
        mix = sum(st.values())
        peak = float(np.abs(mix).max()) + 1e-9
        g = min(0.89 / peak, 8.0)
        if stems_dir:
            for k, v in st.items():
                if np.abs(v).max() > 1e-5:
                    self.write_wav(Path(stems_dir) / f"{tag}_{k}.wav", v * g)
        return self.write_wav(wav_out, mix * g)

    # ---------------- render
    def _pipe(self, cmd: list[str], frame_fn: Callable, n: int, progress: Callable | None = None) -> None:
        proc = subprocess.Popen([ffmpeg.exe(), "-hide_banner", "-nostdin"] + cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603  # nosec B603
        err = b""
        try:
            for i in range(n):
                proc.stdin.write(frame_fn(i / self.fps).tobytes())
                if progress and i % (self.fps * 2) == 0:
                    progress(i, n)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
            err = proc.stderr.read()
            proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("encode failed: " + err.decode("utf-8", "replace")[-1200:])

    def render(self, out, audio_wav=None, crf: int = 18, progress: Callable | None = None, preset: str = "medium") -> Path:
        self.prepare()
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        wav = Path(audio_wav) if audio_wav else self.mix(out.with_suffix(".mix.wav"))
        n = int(round(self.dur * self.fps))
        cmd = ["-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(self.fps), "-i", "-",
               "-i", media_arg(wav), "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", media_arg(out)]
        self._pipe(cmd, lambda t: self.frame(t), n, progress)
        return out

    def render_overlay(self, out_mov, progress: Callable | None = None) -> Path:
        """The type layer alone, ProRes 4444 with alpha, for an editor's V2 track."""
        self.prepare()
        n = int(round(self.dur * self.fps))
        cmd = ["-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(self.fps), "-i", "-",
               "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0", media_arg(out_mov)]
        self._pipe(cmd, lambda t: self.gfx_frame(t), n, progress)
        return Path(out_mov)

    def describe(self) -> list[dict]:
        return [{"label": s.label, "src": os.path.basename(s.src) if s.src else "image", "src_in": round(s.src_in, 3),
                 "src_out": round(s.src_in + s.src_len(), 3) if s.src else None, "tl_in": round(s.tl_in, 3), "tl_out": round(s.tl_out, 3),
                 "speed": s.speed} for s in sorted(self.shots, key=lambda s: s.tl_in)]
