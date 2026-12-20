"""P9 gate, word-matched imagery: real background plates from fal (Ravindra approved, round 3: at most USD 2 for this
round). Each plate is an edit of Tess's own frame at the spoken word, so the light, camera and depth match; only the
background is used (the person matte keeps her in front). Every call is reserved on the P9 ledger before it runs
and recorded after; the run stops when the next call would pass the cap.

    python scripts/p9_plates.py            # makes plate_<word>_fal.png in <stage>/extra and prints the spend
    python scripts/p9_plates.py web        # plate_<word>_web.png from free-licence stock photos (Unsplash, Pexels)

Stock photos (no cost): licence, photographer and URL are in luigi/edit/licences.json (photo:*). The downloads sit
in <stage>/downloads, apart from code, and are only read as images.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from luigi.ledger import BudgetExceeded, Ledger
from luigi.media import ffmpeg
from luigi.providers.fal import FalProvider

STAGE = Path.home() / "Claude code/luigi_p9_gate"
CAP_USD = 2.0
LEDGER = STAGE / "spend_p9_round3.jsonl"

KEEP = ("Keep the woman exactly as she is: same face, hair, clothes, pose and the bottle in her hands. Replace only the room "
        "behind her. Same camera position, lens and framing, same soft daylight from the window on the left, background a "
        "little out of focus like the original. Photographic, natural colour, no text, no logos, no illustration.")
PLATES = {
    "saffron": (8.6, "Behind her, a dense bank of real purple saffron crocus flowers with bright red saffron threads, filling the whole background. " + KEEP),
    "rose": (10.25, "Behind her, a dense wall of real fresh pink and deep red garden roses with green leaves, filling the whole background. " + KEEP),
}


WEB = {  # word -> (downloaded file under <stage>/downloads, licence key, focus x 0..1 for the 9:16 crop)
    "rose": ("unsplash/unsplash_LfC-oMIh_f8.jpg", "photo:unsplash/LfC-oMIh_f8", 0.55),
    "saffron": ("pexels/pexels_34060258.jpg", "photo:pexels/34060258", 0.5),
}


ADOBE = {  # licensed Adobe Stock plates (round 4), best per word
    "rose": ("AdobeStock_373594730.jpeg", "photo:adobestock/373594730", 0.5),
    "saffron": ("AdobeStock_511646849.jpeg", "photo:adobestock/511646849", 0.42),  # stamens and red threads
}
ADOBE_DIR = Path.home() / "Claude code/luigi_stock_plates_25Nov26"


def web(src_map: dict | None = None, root: Path | None = None, tag: str = "web", blur: float = 7.0) -> int:
    """Crop a 9:16 plate from each stock photo, soften it like the room's depth of field and match its exposure to
    Tess's frame at the word (the person matte keeps her sharp in front)."""
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter

    src = json.loads((STAGE / "sources" / "sources.json").read_text())["tess_mirasadi"]["path"]
    out_dir = STAGE / "extra"
    for word, (rel, key, fx) in (src_map or WEB).items():
        im = Image.open((root or STAGE / "downloads") / rel).convert("RGB")
        cw = int(im.height * 9 / 16)
        x0 = int(min(max(fx * im.width - cw / 2, 0), im.width - cw))
        im = im.crop((x0, 0, x0 + cw, im.height)).resize((1440, 2560), Image.LANCZOS)
        if blur:
            im = im.filter(ImageFilter.GaussianBlur(blur))  # her room is a little out of focus; so is the plate
        ref = out_dir / f"ref_{word}.png"
        ffmpeg.frame_at(src, PLATES[word][0], ref, 360)
        want = float(np.asarray(Image.open(ref).convert("L")).mean()) * 0.78  # a touch darker than her bright room, so she stands out
        have = float(np.asarray(im.convert("L")).mean())
        im = ImageEnhance.Brightness(im).enhance(min(1.6, max(0.6, want / max(have, 1.0))))
        im = ImageEnhance.Color(im).enhance(0.88)
        im = ImageEnhance.Contrast(im).enhance(0.9)
        out = out_dir / f"plate_{word}_{tag}.png"
        im.save(out)
        print(word, key, out)
    return 0


def main() -> int:
    src = json.loads((STAGE / "sources" / "sources.json").read_text())["tess_mirasadi"]["path"]
    out_dir = STAGE / "extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    fal = FalProvider()
    if not fal.available():
        print("fal key not available on this machine")
        return 2
    led = Ledger(LEDGER, CAP_USD, margin_usd=0.0)
    for word, (t, prompt) in PLATES.items():
        out = out_dir / f"plate_{word}_fal.png"
        if out.is_file():
            print(word, "exists", out)
            continue
        ref = out_dir / f"ref_{word}.png"
        ffmpeg.frame_at(src, t, ref, 1080)
        est = fal.estimate("image_edit")
        try:
            led.reserve(est, f"p9 plate {word}")
        except BudgetExceeded as e:
            print("stop:", e)
            return 3
        try:
            res = fal.image(prompt, out, refs=[ref], aspect="9:16", resolution="2K")
            led.record(f"p9 plate {word}", res.usd, provider="fal", model=res.model, note=f"ref frame {t}s of tess_mirasadi")
            print(word, res.model, f"USD {res.usd:.3f}", out)
        finally:
            led.release(est)
    print(f"P9 round 3 spend: USD {led.spent():.3f} of {CAP_USD:.2f}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["web"]:
        sys.exit(web())
    if sys.argv[1:] == ["adobe"]:
        sys.exit(web(ADOBE, ADOBE_DIR, "adobe", blur=2.0))  # the stock shots are already shallow-focus
    sys.exit(main())
