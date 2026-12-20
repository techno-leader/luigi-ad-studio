"""Font families by name, variable axes, and glyph coverage.

Bundled families are OFL files in luigi/assets/fonts (each with its OFL text and a `font:<Family>` licence entry).
A brand font (Larken, a label face) is never bundled: a call names its files on this machine and the licence entry
that covers it, `{"Larken": {"files": {"400": "/path/Larken-Regular.otf", "400i": ".../Larken-Italic.otf",
"800": ".../Larken-ExtraBold.otf"}, "licence": "font:Larken"}}`. Static brand files are picked by the nearest weight
of the right style; variable ones get their weight axis set.

`missing(text, family, ...)` reads the font's own cmap table (formats 4, 6 and 12; TTF and OTF) and returns the
characters it has no glyph for. A render calls `require()` for every run of text it draws, so a Romanian line set in
a font without comma-below s and t, or a Czech caption in Fredoka, fails with the characters named instead of drawing
empty boxes. Spaces, bidi marks and the rating star (always drawn as a shape) are not looked up.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from ...media.typekit import builtin_dir
from ..contract import CapabilityError

# family -> upright file, italic file (or None), licence entry, weight range of the files
BUNDLED: dict[str, dict] = {
    "Open Sans": {"upright": "OpenSans[wdth,wght].ttf", "italic": "OpenSans-Italic[wdth,wght].ttf", "licence": "font:Open Sans"},
    "Assistant": {"upright": "Assistant[wght].ttf", "italic": None, "licence": "font:Assistant"},
    "Newsreader": {"upright": "Newsreader[opsz,wght].ttf", "italic": "Newsreader-Italic[opsz,wght].ttf", "licence": "font:Newsreader"},
    "Montserrat": {"upright": "Montserrat[wght].ttf", "italic": "Montserrat-Italic[wght].ttf", "licence": "font:Montserrat"},
    "Inter": {"upright": "Inter[opsz,wght].ttf", "italic": None, "licence": "font:Inter"},
    "Playfair Display": {"upright": "PlayfairDisplay[wght].ttf", "italic": "PlayfairDisplay-Italic[wght].ttf", "licence": "font:Playfair Display"},
    "Bebas Neue": {"upright": "BebasNeue-Regular.ttf", "italic": None, "licence": "font:Bebas Neue"},
    "Fredoka": {"upright": "Fredoka[wdth,wght].ttf", "italic": None, "licence": "font:Fredoka"},
    "Caveat": {"upright": "Caveat[wght].ttf", "italic": None, "licence": "font:Caveat"},
}
# the serif that stands in for Larken in tests and gates (Larken is commercial and never bundled)
SERIF_STAND_IN = "Newsreader"
SKIP = {0x2605, 0x2606, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069}


@dataclass(frozen=True)
class Spec:
    family: str
    weight: int = 400
    italic: bool = False
    width: int = 100


class Library:
    """The families a call may use: the bundled ones plus brand fonts given by path."""

    def __init__(self, brand: dict | None = None):
        self.brand: dict[str, dict] = {}
        self.used: set[str] = set()
        for name, b in (brand or {}).items():
            if not isinstance(b, dict) or not isinstance(b.get("files"), dict) or not b["files"] or not str(b.get("licence", "")).startswith("font:"):
                raise CapabilityError(f"type: brand font {name!r} needs files {{weight[i]: path}} and a licence entry 'font:<Name>'")
            files = {}
            for k, p in b["files"].items():
                ks = str(k)
                wt = ks.rstrip("i")
                if not wt.isdigit():
                    raise CapabilityError(f"type: brand font {name!r} file keys are weights such as 400 or 400i, not {k!r}")
                fp = Path(str(p)).expanduser()
                if not fp.is_file():
                    raise CapabilityError(f"type: brand font {name!r} file not found: {fp}")
                if fp.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                    raise CapabilityError(f"type: brand font {name!r}: {fp.name} is not TTF/OTF (convert WOFF2 first)")
                files[(int(wt), ks.endswith("i"))] = str(fp)
            self.brand[name] = {"files": files, "licence": b["licence"]}

    def families(self) -> list[str]:
        return sorted(set(BUNDLED) | set(self.brand))

    def has(self, family: str) -> bool:
        return family in BUNDLED or family in self.brand

    def licence(self, family: str) -> str:
        if family == "Noto Color Emoji":  # drawn by the shaping module for emoji, never picked as a text family
            return "font:Noto Color Emoji"
        if family in self.brand:
            return self.brand[family]["licence"]
        if family in BUNDLED:
            return BUNDLED[family]["licence"]
        raise CapabilityError(f"type: unknown font family {family!r} (bundled: {', '.join(BUNDLED)})")

    def path(self, spec: Spec) -> tuple[str, bool]:
        """(file, synthetic italic needed)."""
        if spec.family in self.brand:
            files = self.brand[spec.family]["files"]
            same = [(w, it) for (w, it) in files if it == spec.italic]
            pool = same or list(files)
            w, it = min(pool, key=lambda k: (abs(k[0] - spec.weight), k[0]))
            return files[(w, it)], spec.italic and not it
        b = BUNDLED.get(spec.family)
        if b is None:
            raise CapabilityError(f"type: unknown font family {spec.family!r} (bundled: {', '.join(BUNDLED)}; brand fonts go in `fonts`)")
        if spec.italic and b["italic"]:
            return str(builtin_dir() / b["italic"]), False
        return str(builtin_dir() / b["upright"]), spec.italic

    def face(self, spec: Spec, px: int) -> ImageFont.FreeTypeFont:
        self.used.add(spec.family)
        path, _ = self.path(spec)
        return _face(path, max(6, int(px)), int(round(spec.weight / 10.0) * 10), int(spec.width))

    def cap(self, family: str, probe: str = "H") -> float:
        """Cap height / em of the family's upright regular (measured, so sizes can be set by cap height); probe "ה"
        gives the Hebrew letter height."""
        return _cap(self.path(Spec(family, 400))[0], probe)

    def missing(self, text: str, spec: Spec) -> list[str]:
        path, _ = self.path(spec)
        cm = cmap(path)
        out = []
        for ch in dict.fromkeys(text):
            o = ord(ch)
            if ch.isspace() or o in SKIP or o < 0x20:
                continue
            if o not in cm:
                out.append(ch)
        return out

    def require(self, text: str, spec: Spec, where: str = "") -> None:
        miss = self.missing(text, spec)
        if miss:
            names = ", ".join(f"{c!r} U+{ord(c):04X}" for c in miss[:12])
            raise CapabilityError(f"type: font {spec.family} ({Path(self.path(spec)[0]).name}) has no glyph for {names}"
                                  f"{' in ' + where if where else ''}; pick a family that covers the language (Open Sans covers Latin, CEE and Romanian ș ț; Assistant covers Hebrew)")


@lru_cache(maxsize=512)
def _face(path: str, px: int, wght: int, wdth: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, px)
    try:
        axes = f.get_variation_axes()
    except OSError:
        return f  # static font
    vals = []
    for a in axes:
        nm = a.get("name")
        nm = (nm.decode() if isinstance(nm, bytes) else str(nm)).lower()
        if nm in ("weight", "wght"):
            vals.append(max(a["minimum"], min(a["maximum"], wght)))
        elif nm in ("width", "wdth"):
            vals.append(max(a["minimum"], min(a["maximum"], wdth)))
        elif nm in ("optical size", "opsz"):
            vals.append(max(a["minimum"], min(a["maximum"], px * 0.75)))
        else:
            vals.append(a["default"])
    try:
        f.set_variation_by_axes(vals)
    except OSError:
        pass
    return f


@lru_cache(maxsize=64)
def _cap(path: str, probe: str = "H") -> float:
    f = _face(path, 1000, 400, 100)
    return max(0.3, -float(f.getbbox(probe, anchor="ls")[1]) / 1000.0)


# ---------------------------------------------------------------- cmap
@lru_cache(maxsize=64)
def cmap(path: str) -> frozenset[int]:
    """Every code point the font maps to a real glyph (cmap formats 4, 6 and 12; first face of a collection)."""
    data = Path(path).read_bytes()
    base = 0
    if data[:4] == b"ttcf":
        base = struct.unpack(">I", data[12:16])[0]
    elif data[:4] in (b"wOFF", b"wOF2"):
        raise CapabilityError(f"type: {Path(path).name} is WOFF/WOFF2; convert it to TTF or OTF")
    n = struct.unpack(">H", data[base + 4:base + 6])[0]
    off = None
    for i in range(n):
        rec = base + 12 + 16 * i
        if data[rec:rec + 4] == b"cmap":
            off = struct.unpack(">I", data[rec + 8:rec + 12])[0]
            break
    if off is None:
        raise CapabilityError(f"type: {Path(path).name} has no cmap table")
    nsub = struct.unpack(">H", data[off + 2:off + 4])[0]
    subs = []
    for i in range(nsub):
        pid, eid, so = struct.unpack(">HHI", data[off + 4 + 8 * i:off + 12 + 8 * i])
        fmt = struct.unpack(">H", data[off + so:off + so + 2])[0]
        subs.append((pid, eid, fmt, off + so))
    rank = {(3, 10, 12): 0, (0, 4, 12): 1, (0, 6, 12): 1, (3, 1, 4): 2, (0, 3, 4): 3, (0, 4, 4): 3}
    subs.sort(key=lambda s: rank.get((s[0], s[1], s[2]), 9))
    out: set[int] = set()
    for _pid, _eid, fmt, so in subs:
        if fmt == 12:
            ng = struct.unpack(">I", data[so + 12:so + 16])[0]
            for g in range(ng):
                s, e, gid = struct.unpack(">III", data[so + 16 + 12 * g:so + 28 + 12 * g])
                if gid:
                    out.update(range(s, e + 1))
                else:
                    out.update(range(s + 1, e + 1))
        elif fmt == 4:
            segx2 = struct.unpack(">H", data[so + 6:so + 8])[0]
            seg = segx2 // 2
            ends = struct.unpack(f">{seg}H", data[so + 14:so + 14 + segx2])
            starts = struct.unpack(f">{seg}H", data[so + 16 + segx2:so + 16 + 2 * segx2])
            deltas = struct.unpack(f">{seg}h", data[so + 16 + 2 * segx2:so + 16 + 3 * segx2])
            ro_at = so + 16 + 3 * segx2
            ros = struct.unpack(f">{seg}H", data[ro_at:ro_at + segx2])
            for i in range(seg):
                s, e, d, ro = starts[i], ends[i], deltas[i], ros[i]
                if s == 0xFFFF:
                    continue
                for c in range(s, e + 1):
                    if ro == 0:
                        gid = (c + d) & 0xFFFF
                    else:
                        a = ro_at + 2 * i + ro + 2 * (c - s)
                        gid = struct.unpack(">H", data[a:a + 2])[0]
                        if gid:
                            gid = (gid + d) & 0xFFFF
                    if gid:
                        out.add(c)
        elif fmt == 6:
            first, cnt = struct.unpack(">HH", data[so + 6:so + 10])
            gids = struct.unpack(f">{cnt}H", data[so + 10:so + 10 + 2 * cnt])
            out.update(first + i for i, g in enumerate(gids) if g)
        else:
            continue
        if out:
            break
    return frozenset(out)


def coverage(path: str, langs: dict[str, str] | None = None) -> dict[str, list[str]]:
    """Missing characters per language sample for a font file (the CEE, Hebrew and symbol sets the research named)."""
    langs = langs or LANG_SAMPLES
    cm = cmap(path)
    return {k: [c for c in dict.fromkeys(v) if not c.isspace() and ord(c) not in cm] for k, v in langs.items()}


LANG_SAMPLES = {
    "cs": "ÁČĎÉĚÍŇÓŘŠŤÚŮÝŽáčďéěíňóřšťúůýž Kč",
    "pl": "ĄĆĘŁŃÓŚŹŻąćęłńóśźż zł",
    "ro": "ĂÂÎȘȚăâîșț",
    "hu": "ÁÉÍÓÖŐÚÜŰáéíóöőúüű Ft",
    "he": "אבגדהוזחטיכךלמםנןסעפףצץקרשת ₪",
    "symbols": "%€$£–—’“”•·×",
}
