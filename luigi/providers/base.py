"""Provider interface. A provider turns a request (prompt, reference files, parameters) into a local file.

Capabilities:
  image       text to image (9:16 still)
  image_edit  image with reference images (the real product photo goes in here; labels are never drawn from text)
  video       image to video from a start frame
  video_end   image to video with both a start and an end frame (seamless chains)
  tts         speech, optionally with word timings
  sfx         a sound effect or a room tone
  music       an instrumental bed

The pipeline owns caching, budgets and file layout; providers only generate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

CAPS = ("image", "image_edit", "video", "video_end", "tts", "sfx", "music")


class ProviderError(RuntimeError):
    pass


class NotSupported(ProviderError):
    pass


@dataclass
class Result:
    path: Path
    provider: str
    model: str
    usd: float
    meta: dict = field(default_factory=dict)


def load_catalog(overrides: dict | None = None) -> dict:
    cat = json.loads(resources.files("luigi.providers").joinpath("catalog.json").read_text(encoding="utf-8"))
    for name, ov in (overrides or {}).items():
        base = cat.setdefault(name, {})
        for k in ("models", "prices"):
            if isinstance(ov.get(k), dict):
                base.setdefault(k, {}).update(ov[k])
        for k, v in ov.items():
            if k not in ("models", "prices"):
                base[k] = v
    return cat


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Provider:
    name = "base"
    caps: frozenset[str] = frozenset()

    def __init__(self, catalog: dict | None = None):
        self.catalog = (catalog or load_catalog()).get(self.name, {})
        self.models = dict(self.catalog.get("models", {}))
        self.prices = dict(self.catalog.get("prices", {}))

    # ---------------- availability and cost
    def available(self) -> bool:
        return True

    def supports(self, cap: str) -> bool:
        return cap in self.caps

    def estimate(self, cap: str, seconds: float = 0.0, chars: int = 0, pro: bool = False) -> float:
        p = self.prices
        if cap in ("image", "image_edit"):
            return float(p.get(cap, 0.0))
        if cap in ("video", "video_end"):
            return float(p.get("video_pro_per_s" if pro else "video_per_s", 0.0)) * max(seconds, 0.0)
        if cap == "tts":
            return max(float(p.get("tts_min", 0.0)), float(p.get("tts_per_char", 0.0)) * chars)
        if cap == "sfx":
            return float(p.get("sfx", 0.0))
        if cap == "music":
            return float(p.get("music_per_s", 0.0)) * max(seconds, 0.0)
        return 0.0

    def model_for(self, cap: str, pro: bool = False) -> str:
        key = {"video_end": "video"}.get(cap, cap)
        if pro and key == "video" and "video_pro" in self.models:
            key = "video_pro"
        return self.models.get(key, "")

    # ---------------- generation (subclasses implement what they support)
    def image(self, prompt: str, out: Path, refs: list[Path] | None = None, aspect: str = "9:16", resolution: str = "2K", seed: int | None = None) -> Result:
        raise NotSupported(f"{self.name} cannot make images")

    def video(self, prompt: str, start: Path, out: Path, end: Path | None = None, seconds: int = 5, negative: str = "", pro: bool = False) -> Result:
        raise NotSupported(f"{self.name} cannot make video")

    def tts(self, text: str, out: Path, voice: str = "Matilda", speed: float = 1.0, stability: float = 0.5, language: str | None = None) -> Result:
        raise NotSupported(f"{self.name} cannot speak")

    def sfx(self, prompt: str, out: Path, seconds: float = 2.0, influence: float = 0.7) -> Result:
        raise NotSupported(f"{self.name} cannot make sound effects")

    def music(self, prompt: str, out: Path, seconds: float = 30.0) -> Result:
        raise NotSupported(f"{self.name} cannot make music")
