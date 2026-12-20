"""Timing as integer frames on a rational rate, never floats (B1 design D3).

A rate is a fraction of frames per second, written "30/1" or "30000/1001". Timeline ranges are integer frames at the
sequence rate, source ranges integer frames at the asset's own rate, audio placements integer samples at 48 kHz.
Every conversion goes through fractions.Fraction and rounds once, half to even; seconds are only computed at the
edges (the deliver EDL, SRT, display), never stored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

AUDIO_RATE = 48000
_RATE_RE = re.compile(r"^\s*(\d+)\s*(?:/\s*(\d+)\s*)?$")
# rates ffprobe reports as decimals, mapped to their exact NTSC fractions
_NTSC = {"23.976": Fraction(24000, 1001), "29.97": Fraction(30000, 1001), "59.94": Fraction(60000, 1001), "47.952": Fraction(48000, 1001)}


def _round(x: Fraction) -> int:
    return round(x)  # Fraction.__round__ is exact, half to even


@dataclass(frozen=True)
class Rate:
    fps: Fraction

    @classmethod
    def parse(cls, value) -> Rate:
        if isinstance(value, Rate):
            return value
        if isinstance(value, Fraction):
            fps = value
        elif isinstance(value, int):
            fps = Fraction(value)
        elif isinstance(value, float):
            s = f"{value:.3f}".rstrip("0").rstrip(".")
            fps = _NTSC.get(s) or Fraction(value).limit_denominator(1001)
        elif isinstance(value, str):
            s = value.strip()
            if s in _NTSC:
                fps = _NTSC[s]
            else:
                m = _RATE_RE.match(s)
                if not m:
                    raise ValueError(f"a rate is 'num/den' such as 30/1 or 30000/1001 (got {value!r})")
                fps = Fraction(int(m.group(1)), int(m.group(2) or 1))
        else:
            raise ValueError(f"not a rate: {value!r}")
        if not (1 <= fps <= 240):
            raise ValueError(f"rate {fps} is outside 1 to 240 fps")
        return cls(fps)

    def __str__(self) -> str:
        return f"{self.fps.numerator}/{self.fps.denominator}"

    @property
    def float(self) -> float:
        return float(self.fps)

    # ---------------- conversions
    def seconds(self, frames: int) -> Fraction:
        return Fraction(int(frames)) / self.fps

    def frames(self, seconds) -> int:
        """Nearest frame to a time in seconds (a float from outside, or an exact Fraction)."""
        s = seconds if isinstance(seconds, Fraction) else Fraction(str(seconds))
        return _round(s * self.fps)

    def to(self, frames: int, other: Rate) -> int:
        """The same moment at another rate, nearest frame."""
        return _round(Fraction(int(frames)) * other.fps / self.fps)

    def samples(self, frames: int, audio_rate: int = AUDIO_RATE) -> int:
        return _round(Fraction(int(frames)) * audio_rate / self.fps)

    def from_samples(self, samples: int, audio_rate: int = AUDIO_RATE) -> int:
        return _round(Fraction(int(samples)) * self.fps / audio_rate)

    def timecode(self, frames: int) -> str:
        """m:ss.ff for diffs and display (ff = frames into the second, at the nominal rate)."""
        nominal = round(self.fps)
        s = self.seconds(frames)
        whole = int(s)
        ff = int(frames) - self.frames(Fraction(whole))
        ff = max(0, min(ff, nominal - 1))
        return f"{whole // 60}:{whole % 60:02d}.{ff:02d}"


def seconds_float(frames: int, rate: Rate, places: int = 6) -> float:
    """Seconds as a float for a capability that takes seconds; rounded so it maps back to the same frame."""
    return round(float(rate.seconds(frames)), places)
