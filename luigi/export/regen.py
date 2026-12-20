"""Caption words changed: Luigi regenerates the SRT and the styled caption pages (ADOBE-00: Premiere 27 cannot change
caption text by script), and the Premiere adapter puts them back.

    r = regenerate_captions(pkg, "9:16", {"glowing": "radiant"}, out_dir, cache_root)
    # r = {"srt": out_dir/ad_9x16_r1.srt, "layer": out_dir/ad_caption_pages_9x16_r1_4444.mov, "pages": [(in, out, text), ...]}

The package itself is never changed: new files go to `out_dir` (beside the Premiere project), so `luigi package
verify` still passes on the delivered package.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

TAGS = {"9:16": "9x16", "4:5": "4x5", "1:1": "1x1", "16:9": "16x9"}


def edit_words(words: list[dict], changes: dict[str, str]) -> tuple[list[dict], int]:
    """Replace words (case-insensitive, punctuation kept) one for one: same timing, new text. Returns (words, count)."""
    out, n = [], 0
    for w in words:
        raw = str(w.get("word", ""))
        core = re.sub(r"^\W+|\W+$", "", raw)
        new = next((v for k, v in changes.items() if core.lower() == k.lower()), None)
        if new is not None and core:
            out.append(dict(w, word=raw.replace(core, new)))
            n += 1
        else:
            out.append(dict(w))
    return out, n


def regenerate_captions(pkg: str | Path, aspect: str, changes: dict[str, str] | None, out_dir: str | Path, cache_root: str | Path,
                        words_path: str | Path | None = None, rev: int = 1) -> dict:
    from ..edit.contract import run

    pkg, out_dir = Path(pkg), Path(out_dir)
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rg = doc.get("regenerate") or {}
    if aspect not in rg.get("captions", {}):
        raise ValueError(f"the package has no caption settings for {aspect}")
    spec = rg["captions"][aspect]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = TAGS[aspect]
    if words_path is None:
        words = json.loads((pkg / rg["words"]).read_text(encoding="utf-8"))
        new, n = edit_words(words.get("words", []), changes or {})
        if changes and n == 0:
            raise ValueError(f"none of {sorted(changes)} is in the captions")
        words_path = out_dir / f"words_r{rev}.json"
        words_path.write_text(json.dumps(dict(words, words=new), indent=1, ensure_ascii=False), encoding="utf-8")
    picture = (pkg / spec["picture"]).resolve()
    ty = run("type", {"src": picture, "transcript": Path(words_path)}, spec["type"], cache_root=cache_root)
    name = doc["name"]
    srt = out_dir / f"{name}_{tag}_r{rev}.srt"
    layer = out_dir / f"{name}_caption_pages_{tag}_r{rev}_4444.mov"
    shutil.copy(ty.files["srt"], srt)
    shutil.copy(ty.files["overlay"], layer)
    cj = json.loads(Path(ty.files["captions"]).read_text(encoding="utf-8"))
    fps = float(spec["type"]["fps"])
    pages = []
    for pg in cj.get("pages", []):
        a, b = int(round(float(pg["start"]) * fps)), int(round(float(pg["end"]) * fps))
        if pages and a < pages[-1][1]:
            a = pages[-1][1]
        if b > a:
            pages.append((a, b, " ".join(w["text"] for w in pg.get("words", []))))
    return {"srt": srt, "layer": layer, "pages": pages, "words": Path(words_path), "qc": ty.qc}
