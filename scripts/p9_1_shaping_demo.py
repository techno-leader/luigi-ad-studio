"""P9.1 before/after: the same lines set by the type engine without shaping (main before P9.1: Pillow's basic layout, no
emoji) and with it (HarfBuzz shaping, Noto Color Emoji), at 1440 wide.

    python scripts/p9_1_shaping_demo.py OUT_DIR

Writes before.png, after.png, before_after.png (side by side) and zoom.png (ligatures, kerning, diacritics and emoji at
2x). "Before" turns HarfBuzz off and hides the emoji font, which is how main drew: the caption's emoji were refused
with a missing-glyph error, so that line is set without them and says so.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

from luigi.edit.text import shaping
from luigi.edit.text.fonts import Library
from luigi.edit.text.render import Element, TextItem
from luigi.edit.text.runs import Typesetter

W, H = 1440, 1500
BG = (34, 28, 26, 255)
LINES = [  # label, text, style (sizes on the 1080 grid)
    ("Hebrew offer (Assistant)", "50% הנחה על הסט המלא", {"family": "Assistant", "weight": 700, "size": 78}),
    ("Czech (Open Sans)", "Zářivá pleť za 28 dní", {"family": "Open Sans", "weight": 700, "size": 70}),
    ("Polish (Open Sans)", "Promienna skóra, zażółć jaźń", {"family": "Open Sans", "weight": 700, "size": 66}),
    ("Serif voice (Newsreader for Larken)", "Effortless, fluffy, flawless office glow", {"family": "Newsreader", "weight": 700, "size": 58}),
    ("English caption with emoji", "My skin just glows ✨ so soft 🌸 love it ❤️", {"family": "Open Sans", "weight": 800, "size": 64, "stroke": 0}),
]


def reset():
    for f in (shaping.shape, shaping.mask, shaping.stroked, shaping.emoji_image, shaping.emoji_path, shaping.emoji_cmap):
        getattr(f, "cache_clear", lambda: None)()


def panel(title: str, before: bool) -> tuple[Image.Image, dict]:
    hb, ep = shaping.HB, shaping.emoji_path
    if before:
        shaping.HB = None
        shaping.emoji_path = lambda: None
    reset()
    try:
        k = W / 1080
        ts = Typesetter(Library(), k)
        im = Image.new("RGBA", (W, H), BG)
        d = ImageDraw.Draw(im)
        small = ts.font({"family": "Open Sans", "weight": 600, "size": 26})
        d.text((60, 70), title, font=ts.font({"family": "Open Sans", "weight": 800, "size": 40}), fill=(255, 214, 120, 255), anchor="ls")
        y = 170
        spans = {}
        for label, text, st in LINES:
            note = ""
            if before and any(ord(c) >= 0x1F000 or ord(c) in (0x2728, 0x2764) for c in text):
                text = " ".join(t for t in text.split() if not any(ord(c) >= 0x1F000 or ord(c) in (0x2728, 0x2764, 0xFE0F) for c in t))
                note = "  (main refused the emoji: no glyph in Open Sans)"
            d.text((60, y), label + note, font=small, fill=(200, 190, 180, 255), anchor="ls")
            blk = ts.layout([{"text": text, "style": st}], W - 120, align="left", max_lines=2)
            el = Element(0.0, 1.0, [TextItem(blk, 60, y + 20)], ts)
            el.draw(im, 0.5)
            spans[label] = (y + 20, int(y + 20 + blk.h + 30))
            y += int(blk.h + 20 + 95)
        return im, spans
    finally:
        shaping.HB, shaping.emoji_path = hb, ep
        reset()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    b, bs = panel("Before: Pillow basic layout, no emoji (main)", True)
    a, as_ = panel("After: HarfBuzz shaping + Noto Color Emoji (P9.1)", False)
    b.convert("RGB").save(out / "before.png")
    a.convert("RGB").save(out / "after.png")
    both = Image.new("RGB", (W * 2 + 40, H), BG[:3])
    both.paste(b.convert("RGB"), (0, 0))
    both.paste(a.convert("RGB"), (W + 40, 0))
    both.save(out / "before_after.png")
    # 2x crops of the details: the serif line (ligatures, kerning) and the caption (emoji), before above after
    rows = []
    for src, sp in ((b, bs), (a, as_)):
        for label in ("Serif voice (Newsreader for Larken)", "English caption with emoji"):
            y0, y1 = sp[label]
            rows.append(src.crop((40, y0, 760, min(H, y1))).convert("RGB"))
    rows = [r.resize((r.width * 2, r.height * 2), Image.LANCZOS) for r in rows]
    z = Image.new("RGB", (1440, sum(r.height for r in rows) + 30 * len(rows)), BG[:3])
    yy = 0
    for r in rows:
        z.paste(r, (0, yy))
        yy += r.height + 30
    z.save(out / "zoom.png")
    print("\n".join(str(out / n) for n in ("before.png", "after.png", "before_after.png", "zoom.png")))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "p9_1_demo"))
