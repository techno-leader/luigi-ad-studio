"""Offline providers, free, no keys.

LocalProvider: procedural music beds and sound effects (numpy synthesis) and, on macOS, speech through the
system `say` voice. It keeps a Higgsfield-only or keyless setup able to finish a film with designed sound.

MockProvider: placeholder stills (gradient + prompt text) and moving clips (slow push on the still) so the whole
pipeline, the renderer and the tests run without spending anything. Mock output is clearly labelled MOCK.
"""
from __future__ import annotations

import hashlib
import math
import platform
import shutil
import subprocess  # nosec B404: fixed argv to the macOS say binary and ffmpeg, no shell
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..media import ffmpeg
from ..safety import media_arg, open_image
from .base import Provider, Result

SR = 48000


def _rng(seed_text: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:12], 16))


def write_wav(path: Path, sig: np.ndarray, sr: int = SR) -> Path:
    sig = np.asarray(sig, np.float32)
    if sig.ndim == 1:
        sig = np.stack([sig, sig], 1)
    with ffmpeg.atomic_output(path) as tmp:
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((np.clip(sig, -1, 1) * 32767).astype(np.int16).tobytes())
    return Path(path)


_MOODS = {
    "warm": (57, [0, 4, 7, 11], 84), "bright": (60, [0, 4, 7, 9], 112), "dark": (50, [0, 3, 7, 10], 70),
    "playful": (62, [0, 4, 7, 12], 118), "calm": (55, [0, 5, 9, 12], 76),
}


def _mood(prompt: str) -> tuple[int, list[int], int]:
    p = prompt.lower()
    for k, words in (("playful", ("playful", "quirky", "bouncy", "pizzicato", "marimba")), ("bright", ("bright", "upbeat", "pop", "kitchen", "bossa")),
                     ("dark", ("dark", "moody", "drone")), ("calm", ("calm", "ambient", "spa", "gentle"))):
        if any(w in p for w in words):
            return _MOODS[k]
    return _MOODS["warm"]


def procedural_music(prompt: str, seconds: float) -> np.ndarray:
    """A soft chord-pad bed with a light pulse, tempo and colour picked from words in the prompt."""
    root, chord, bpm = _mood(prompt)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    rng = _rng(prompt)
    prog = [0, 5, -3, 7] if "minor" not in prompt.lower() else [0, -4, 3, -2]
    bar = 4 * 60.0 / bpm
    out = np.zeros(n, np.float32)
    for i, off in enumerate(prog * int(math.ceil(seconds / (bar * len(prog))) + 1)):
        a, b = int(i * bar * SR), int((i + 1) * bar * SR)
        if a >= n:
            break
        b = min(b, n)
        seg = t[a:b] - t[a]
        env = np.minimum(1, seg / 0.4) * np.minimum(1, (bar - seg) / 0.5)
        for k, iv in enumerate(chord):
            f = 440 * 2 ** ((root + off + iv - 69) / 12)
            out[a:b] += 0.06 * env * (np.sin(2 * np.pi * f * seg) + 0.3 * np.sin(4 * np.pi * f * seg + k)).astype(np.float32)
    beat = 60.0 / bpm
    for j in range(int(seconds / beat)):
        a = int(j * beat * SR)
        L = min(int(0.12 * SR), n - a)
        if L <= 0:
            break
        tick = rng.normal(0, 1, L).astype(np.float32) * np.exp(-np.arange(L) / (0.015 * SR)).astype(np.float32)
        out[a:a + L] += (0.05 if j % 2 else 0.08) * tick
    fade = int(min(1.0, seconds / 4) * SR)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out / (np.abs(out).max() + 1e-9) * 0.5


def procedural_sfx(prompt: str, seconds: float) -> np.ndarray:
    """Noise and tone shaped by keywords: tick / pop / whoosh / thud / pour / room tone."""
    n = max(1, int(seconds * SR))
    t = np.arange(n) / SR
    rng = _rng(prompt)
    p = prompt.lower()
    noise = rng.normal(0, 1, n).astype(np.float32)
    if any(w in p for w in ("room tone", "ambience", "ambient", "steady")):
        sig = np.convolve(noise, np.ones(64) / 64, mode="same") * 0.2
    elif any(w in p for w in ("whoosh", "swish", "swipe")):
        env = np.sin(np.pi * np.clip(t / seconds, 0, 1)) ** 2
        sig = np.convolve(noise, np.ones(12) / 12, mode="same") * env
    elif any(w in p for w in ("thud", "set down", "knock", "clay")):
        sig = np.sin(2 * np.pi * 90 * t) * np.exp(-t / 0.06) + 0.3 * noise * np.exp(-t / 0.02)
    elif any(w in p for w in ("pour", "drip", "liquid", "oil", "pump")):
        sig = np.convolve(noise, np.ones(6) / 6, mode="same") * (0.5 + 0.5 * np.sin(2 * np.pi * 9 * t)) * np.exp(-t / max(0.2, seconds / 2))
    else:  # tick / pop / click
        sig = np.sin(2 * np.pi * 1800 * t) * np.exp(-t / 0.01) + 0.2 * noise * np.exp(-t / 0.004)
    return (sig / (np.abs(sig).max() + 1e-9) * 0.7).astype(np.float32)


class LocalProvider(Provider):
    name = "local"

    def __init__(self, catalog: dict | None = None):
        super().__init__(catalog)
        caps = {"music", "sfx"}
        if platform.system() == "Darwin" and shutil.which("say"):
            caps.add("tts")
        self.caps = frozenset(caps)

    def music(self, prompt, out, seconds=30.0):
        write_wav(Path(out), procedural_music(prompt, seconds))
        return Result(Path(out), self.name, "procedural", 0.0)

    def sfx(self, prompt, out, seconds=2.0, influence=0.7):
        write_wav(Path(out), procedural_sfx(prompt, seconds))
        return Result(Path(out), self.name, "procedural", 0.0)

    def tts(self, text, out, voice="Samantha", speed=1.0, stability=0.5, language=None):
        say = shutil.which("say")
        if not say:
            return super().tts(text, out)
        aiff = Path(out).with_suffix(".aiff")
        voice_arg = voice if voice and voice.isalpha() and len(voice) < 32 else "Samantha"
        r = subprocess.run([say, "-v", voice_arg, "-o", media_arg(aiff), "--", text], capture_output=True, timeout=120)  # noqa: S603  # nosec B603
        if r.returncode != 0:
            subprocess.run([say, "-o", media_arg(aiff), "--", text], capture_output=True, timeout=120, check=True)  # noqa: S603  # nosec B603
        ffmpeg.to_wav(aiff, out)
        aiff.unlink(missing_ok=True)
        return Result(Path(out), self.name, "macos-say", 0.0, {"words": []})


class MockProvider(Provider):
    """Deterministic placeholders for tests and dry runs. Never used unless asked for."""

    name = "mock"
    caps = frozenset({"image", "image_edit", "video", "video_end", "tts", "sfx", "music"})

    def image(self, prompt, out, refs=None, aspect="9:16", resolution="2K", seed=None):
        rng = _rng(prompt + str(seed))
        w, h = (540, 960) if aspect == "9:16" else (720, 720)
        c1, c2 = rng.integers(40, 215, 3), rng.integers(40, 215, 3)
        g = np.linspace(0, 1, h)[:, None, None]
        arr = (c1 * (1 - g) + c2 * g).repeat(w, 1).astype(np.uint8)
        im = Image.fromarray(arr)
        if refs:
            ref = open_image(refs[0]).convert("RGB")
            ref.thumbnail((w // 2, h // 2))
            im.paste(ref, ((w - ref.width) // 2, int(h * 0.45)))
        d = ImageDraw.Draw(im)
        f = ImageFont.load_default()
        d.text((16, 16), "MOCK", fill=(255, 255, 255), font=f)
        y = 40
        words, line = prompt.split(), ""
        for wd in words[:60]:
            if len(line) + len(wd) > 48:
                d.text((16, y), line, fill=(255, 255, 255), font=f)
                y += 14
                line = ""
            line += wd + " "
        d.text((16, y), line, fill=(255, 255, 255), font=f)
        with ffmpeg.atomic_output(out) as tmp:
            im.save(tmp)
        return Result(Path(out), self.name, "mock-image", 0.0)

    def video(self, prompt, start, out, end=None, seconds=5, negative="", pro=False):
        a = media_arg(start)
        if end is None:
            vf = "scale=1188:2112,zoompan=z='min(zoom+0.0008,1.08)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,format=yuv420p"
            with ffmpeg.atomic_output(out) as tmp:
                ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-t", str(seconds), "-i", a, "-vf", vf, "-t", str(seconds),
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", media_arg(tmp)])
        else:
            b = media_arg(end)
            fc = ("[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30,format=yuv420p[a];"
                  "[1:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=30,format=yuv420p[b];"
                  f"[a][b]xfade=transition=fade:duration={seconds - 0.2:.2f}:offset=0.1[v]")
            with ffmpeg.atomic_output(out) as tmp:
                ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-t", str(seconds), "-i", a, "-loop", "1", "-t", str(seconds), "-i", b,
                            "-filter_complex", fc, "-map", "[v]", "-t", str(seconds), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an", media_arg(tmp)])
        return Result(Path(out), self.name, "mock-video", 0.0, {"seconds": seconds})

    def tts(self, text, out, voice="mock", speed=1.0, stability=0.5, language=None):
        words = text.split()
        per = 0.32
        sig = np.zeros(int((len(words) * per + 0.3) * SR), np.float32)
        out_words = []
        for i, w in enumerate(words):
            a = int(i * per * SR)
            L = int(0.26 * SR)
            tt = np.arange(L) / SR
            sig[a:a + L] += 0.25 * np.sin(2 * np.pi * (180 + 20 * (i % 3)) * tt) * np.sin(np.pi * tt / 0.26)
            out_words.append({"w": w, "s": round(i * per, 3), "e": round(i * per + 0.26, 3)})
        write_wav(Path(out), sig)
        return Result(Path(out), self.name, "mock-tts", 0.0, {"words": out_words})

    def sfx(self, prompt, out, seconds=2.0, influence=0.7):
        write_wav(Path(out), procedural_sfx(prompt, seconds))
        return Result(Path(out), self.name, "mock-sfx", 0.0)

    def music(self, prompt, out, seconds=30.0):
        write_wav(Path(out), procedural_music(prompt, seconds))
        return Result(Path(out), self.name, "mock-music", 0.0)
