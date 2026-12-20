"""Round 8: how close are the live captions to the engine's?

For every caption style (and the standard look) this sets the demo's captions twice: once with the engine's own
type step (the transparent caption layer a render burns in), once in the review page's live view in a real browser.
At three moments it measures the box of ink each one drew, on the engine's 1080-wide frame, and writes the
differences to a JSON file and a contact sheet. Nothing is written to the demo workspace (a scratch copy of its
database is served) and nothing is uploaded or charged.

    uv run --project . --with playwright python scripts/b5_live_compare.py OUT_DIR [--ws WORKSPACE]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def ink_box(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if len(ys) < 20:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def main(out: Path, ws: Path) -> int:
    from playwright.sync_api import sync_playwright

    from luigi.edit import run
    from luigi.edit.text import captions as TC
    from luigi.media import ffmpeg
    from luigi.project.store import Store
    from luigi.review.local import LocalBackend
    from luigi.review.server import make_server

    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="b5cmp_", dir=str(Path.home() / "Claude code")))
    (tmp / ".luigi").mkdir()
    for f in (ws / ".luigi").glob("state.db*"):
        shutil.copy2(f, tmp / ".luigi" / f.name)
    shutil.copytree(ws / "projects", tmp / "projects", ignore=shutil.ignore_patterns("renders", "jobs", "media"), dirs_exist_ok=True)
    store = Store(tmp)
    backend = LocalBackend(store, store.projects()[0]["slug"], start_worker=False)
    tl = backend.timeline()
    video = backend._render_for(tl["revision"])
    clean = Path(video["path"]).with_name(video["name"].replace("_h264.mp4", "_nocaptions.mp4"))
    assert clean.is_file(), "render this version with the caption-free picture first"
    # the words and the type settings exactly as the render job gave them to the engine
    words = ws / "projects" / backend.slug / "jobs" / video["job"] / "words.json"
    hand = json.loads((Path(video["outputs"]["render_dir"]) / "package" / "handoff.json").read_text(encoding="utf-8"))
    cuts = [e["tl"]["in"] / tl["fps"] for e in hand["elements"] if e["kind"] == "shot"][1:]
    breaks = sorted({round(ln["a"], 4) for ln in tl["lines"]} | {round(c, 4) for c in cuts})
    base = {"breaks": breaks, "case": "as_is", "punctuation": "keep", "titles": [], "max_words": 12, "placement": "all_916", "fps": tl["fps"], "burn": False}
    picks = [tl["lines"][i] for i in (1, 9, 11) if i < len(tl["lines"])]
    times = [round(ln["a"] + 0.6 * (ln["b"] - ln["a"]), 3) for ln in picks]
    styles = [("", "Standard")] + [(pid, TC.PRESETS[pid]["name"]) for pid in TC.PRESETS]
    cache = Path.home() / "Claude code" / "luigi_b5_work" / "cmp_cache"

    def engine_boxes(pid: str) -> list:
        r = run("type", {"src": clean, "transcript": words}, dict(base, **({"preset": pid} if pid else {})), cache_root=cache)
        boxes = []
        for i, t in enumerate(times):
            png = out / f"_e_{pid or 'standard'}_{i}.png"
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t}", "-i", str(r.files["overlay"]), "-frames:v", "1", "-pix_fmt", "rgba", str(png)])
            a = np.asarray(Image.open(png).convert("RGBA"))
            boxes.append((ink_box(a[..., 3] > 60), png))
        return boxes

    srv, app = make_server(backend, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{app.port}/?t={app.token}&c={app.code}"
    rows, sheet = [], []
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=4)
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_selector(".capov")
        key = "luigi.pending:" + backend.pid
        for pid, name in styles:
            pend = [] if pid == (tl["caption_preset"] or "") else [{"kind": "style", "id": "style", "preset": pid, "name": name, "wasName": "", "label": "Caption style"}]
            page.evaluate("([k, v]) => { if (v.length) localStorage.setItem(k, JSON.stringify(v)); else localStorage.removeItem(k); }", [key, pend])
            page.goto(url.split("&c=")[0])
            page.wait_for_selector(".capov")
            page.wait_for_timeout(900)
            eng = engine_boxes(pid)
            for i, t in enumerate(times):
                page.evaluate("(t) => { const v = document.querySelector('video.vid'); v.pause(); v.currentTime = t; }", t)
                page.wait_for_timeout(700)
                fr = page.locator(".frwrap")
                on = out / f"_b_{pid or 'standard'}_{i}.png"
                # the ink only: the engine's layer is measured without its shadow, so the live one is too
                page.evaluate("() => { const b = document.querySelector('.capbk'); if (b) b.style.filter = 'none'; }")
                fr.screenshot(path=str(on))
                page.evaluate("() => { document.querySelector('.capov').style.opacity = '0'; }")
                off = out / "_off.png"
                fr.screenshot(path=str(off))
                page.evaluate("() => { document.querySelector('.capov').style.opacity = ''; }")
                a, b = np.asarray(Image.open(on).convert("RGB"), dtype=np.int16), np.asarray(Image.open(off).convert("RGB"), dtype=np.int16)
                k = 1080 / a.shape[1]
                bb = ink_box(np.abs(a - b).max(axis=2) > 40)
                live = [v * k for v in bb] if bb else None
                e, epng = eng[i]
                row = {"style": pid or "standard", "name": name, "t": t, "engine": e, "live": [round(v, 1) for v in live] if live else None}
                if e and live:
                    row.update(dx=round((live[0] + live[2]) / 2 - (e[0] + e[2]) / 2, 1), dy=round((live[1] + live[3]) / 2 - (e[1] + e[3]) / 2, 1),
                               w=round((live[2] - live[0]) / (e[2] - e[0]), 3), h=round((live[3] - live[1]) / (e[3] - e[1]), 3))
                rows.append(row)
                if i == 1:                                   # one pair per style for the sheet: the engine's layer over the same picture, beside the live view
                    L = Image.open(on).convert("RGB").resize((270, 480))
                    base_im = Image.open(off).convert("RGB").resize((1080, 1920))
                    base_im.paste(Image.open(epng), (0, 0), Image.open(epng))
                    sheet.append((name, base_im.resize((270, 480)), L))
            print(f"  {pid or 'standard'}: " + "; ".join(f"dx {r.get('dx')} dy {r.get('dy')} w {r.get('w')} h {r.get('h')}" for r in rows[-len(times):]), flush=True)
        br.close()
    srv.shutdown()
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    (out / "live_vs_engine.json").write_text(json.dumps({"times": times, "frame": [1080, 1920], "rows": rows}, indent=1), encoding="utf-8")
    cols = 7
    for n in range(0, len(sheet), cols):
        part = sheet[n:n + cols]
        im = Image.new("RGB", (len(part) * 548, 500), "white")
        for j, (_, e, live) in enumerate(part):
            im.paste(e, (j * 548, 10))
            im.paste(live, (j * 548 + 272, 10))
        im.save(out / f"live_vs_engine_{n // cols + 1}.jpg", quality=80)
    for f in out.glob("_*.png"):
        f.unlink()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ws", default=str(Path.home() / "Claude code/luigi_b5_demo/ws"))
    a = ap.parse_args()
    raise SystemExit(main(Path(a.out), Path(a.ws).expanduser()))
