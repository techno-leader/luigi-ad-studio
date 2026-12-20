"""A static HTML review page for a project's delivered films (EXPORTS/index.html). Every piece of text that came
from a spec, a brand pack or a review is HTML-escaped; the page loads nothing from the network."""
from __future__ import annotations

import html
import json
import time
from pathlib import Path

CSS = """
:root{--bg:#f7f5f0;--card:#fff;--ink:#1d1a16;--muted:#6b6459;--line:#e7e1d6;--ok:#15803d;--warn:#b45309;--accent:#c2410c}
@media (prefers-color-scheme:dark){:root{--bg:#141210;--card:#1e1b18;--ink:#f3eee6;--muted:#a59d90;--line:#332e28;--ok:#4ade80;--warn:#fbbf24;--accent:#fb923c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 16px 60px}h1{font-size:28px;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 24px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
video{width:100%;border-radius:10px;background:#000;aspect-ratio:9/16}
.badges{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}.b{font-size:12px;padding:2px 8px;border-radius:99px;border:1px solid var(--line)}
.ok{color:var(--ok)}.warn{color:var(--warn)}h2{font-size:18px;margin:10px 0 2px}.angle{color:var(--muted);margin:0 0 6px}
blockquote{margin:8px 0;padding-left:10px;border-left:3px solid var(--accent)}cite{display:block;color:var(--muted);font-style:normal;font-size:13px}
img.strip{width:100%;border-radius:8px;margin-top:8px}details{margin-top:8px}code{font-size:12px}
"""


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def build_report(project, out: Path | None = None) -> Path:
    ex = project.exports_dir
    cards = []
    for vf in sorted(ex.glob("*/*_verify.json")):
        fid = vf.parent.name
        v = json.loads(vf.read_text(encoding="utf-8"))
        mp = vf.with_name(f"{fid}_meta.json")
        m = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        web = f"{fid}/{fid}_web.mp4" if (ex / fid / f"{fid}_web.mp4").is_file() else f"{fid}/{fid}_9x16.mp4"
        lm = v.get("loudness_9x16", {})
        badges = [
            ("ok" if v.get("pass") else "warn", "PASS" if v.get("pass") else "CHECK"),
            ("", f"{v.get('duration_s')} s"),
            ("ok" if abs(lm.get("I", 0) + 14) <= 1 else "warn", f"{lm.get('I', 0):.1f} LUFS"),
            ("ok" if lm.get("TP", 0) <= -1.0 else "warn", f"TP {lm.get('TP', 0):.1f} dB"),
            ("ok" if v.get("safe_zone", {}).get("ok") else "warn", "type in safe band" if v.get("safe_zone", {}).get("ok") else "type outside band"),
            ("ok" if not v.get("freezes_over_1.2s") else "warn", "no frozen frames" if not v.get("freezes_over_1.2s") else "frozen frames"),
        ]
        quotes = "".join(f"<blockquote>{_e(q.get('on_screen'))}<cite>{_e(q.get('who'))}, {_e(q.get('source'))}</cite></blockquote>" for q in m.get("quotes", []))
        written = "".join(f"<li>{_e(w)}</li>" for w in m.get("written", []))
        notes = "".join(f"<li>{_e(n)}</li>" for n in m.get("notes", []))
        cards.append(f"""<article class="card"><video src="{_e(web)}" controls playsinline preload="metadata"></video>
<h2>{_e(m.get('title') or fid)}</h2><p class="angle">{_e(m.get('style'))} · {_e(m.get('angle'))}</p>
<div class="badges">{''.join(f'<span class="b {c}">{_e(t)}</span>' for c, t in badges)}</div>
{quotes}{f'<details><summary>Written lines</summary><ul>{written}</ul></details>' if written else ''}
{f'<details><summary>Notes</summary><ul>{notes}</ul></details>' if notes else ''}
<img class="strip" src="{_e(fid)}/{_e(fid)}_strip.jpg" alt="frames across the film">
<details><summary>Files</summary><code>{_e(fid)}/</code> 9x16 master, 4x5 crop, SRT, stems, meta, verify</details></article>""")
    spent = project.ledger.spent()
    title = project.data.get("title", project.slug)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; media-src 'self'; style-src 'unsafe-inline'">
<title>{_e(title)}</title><style>{CSS}</style></head><body><main><h1>{_e(title)}</h1>
<p class="sub">{len(cards)} films · generation spend USD {spent:.2f} · built {_e(time.strftime('%d %b %Y %H:%M'))} with Luigi Video Studio 2</p>
<section class="grid">{''.join(cards) or '<p>No delivered films yet.</p>'}</section></main></body></html>"""
    out = out or (ex / "index.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
