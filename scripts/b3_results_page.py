"""B3 results page: what the Premiere 2027 acceptance did and found, with the exported files and frames, and a pick
and comment per item saved in the artifact's db collection `review` (the P8 pattern).

    PYTHONPATH=. .venv/bin/python scripts/b3_results_page.py     # reads ~/Claude code/luigi_b3_run/results/results.json
                                                                 # writes ~/Claude code/luigi_b3_run/results/page/index.html and m/*
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from luigi.media import ffmpeg
from luigi.safety import media_arg

RUN = Path.home() / "Claude code/luigi_b3_run"
RES = RUN / "results"
OUT = RES / "page"
M = OUT / "m"


def web(src: Path, name: str) -> str:
    dst = M / name
    if not dst.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(src), "-vf", "scale=540:-2:flags=lanczos", "-c:v", "libx264", "-crf", "24", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", media_arg(dst)])
    return name


def e(s) -> str:
    return html.escape(str(s))


def yes(ok) -> str:
    return '<span class="pill ok">pass</span>' if ok else '<span class="pill bad">fail</span>'


def table(head: list[str], rows: list[list]) -> str:
    h = "".join(f"<th>{e(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def export_block(chk: dict, aspect: str, kind: str) -> tuple[str, list]:
    vid = web(Path(chk["file"]), f"{kind}_{aspect.replace(':', 'x')}.mp4")
    av = chk["av"]
    rows_av = [[e(r["clip"]), f"{r['at_s']:.2f} s", f"{r['lag_ms']:+.1f} ms", f"{r['corr']:.2f}"] for r in av["rows"]]
    rows_cut = [[str(c["expected"]), str(c["found"]), f"{c['offset']:+d}", yes(c["ok"])] for c in chk["cuts"]]
    rows_fr = [[e(f["clip"]), str(f.get("at_frame", "")), f"{f.get('best_offset_frames', '?'):+d}" if isinstance(f.get("best_offset_frames"), int) else "?",
                str(f.get("mse_at_expected", "")), yes(f["ok"])]
               for f in chk["frames"]]
    stills = []
    for nm, cap in chk.get("stills", []):
        shutil.copyfile(RES / "frames" / nm, M / nm)
        stills.append(f'<figure><img src="m/{e(nm)}" alt="{e(cap)}" loading="lazy"><figcaption>{e(cap)}</figcaption></figure>')
    body = (f'<div class="media"><figure><video src="m/{e(vid)}" controls preload="metadata" playsinline></video>'
            f'<figcaption>{e(kind)} export {e(aspect)}: {chk["size"][0]} x {chk["size"][1]}, {chk["fps"]} fps, {chk["duration"]:.3f} s, '
            f'{e(chk["audio"])} {chk["rate"]} Hz, {chk["loudness"]["I"]} LUFS</figcaption></figure>'
            f'<div class="strip">{"".join(stills)}</div></div>'
            f'<p class="sum">Size {yes(chk["ok_size"])} Rate {yes(chk["ok_fps"])} Length {yes(chk["ok_duration"])} Sound {yes(chk["ok_audio"])} '
            f'A/V {yes(av["ok"])} (worst {av["max_abs_lag_ms"]} ms, drift {av["drift_ms"]} ms; one frame is 33.3 ms)</p>'
            + '<details><summary>Dialogue against the expected per-shot dialogue</summary>' + table(["shot", "at", "lag", "correlation"], rows_av) + "</details>"
            + '<details><summary>Cuts on their frames</summary>' + table(["expected frame", "found", "offset", ""], rows_cut) + "</details>"
            + '<details><summary>Picture against the original at mid-shot</summary>' + table(["clip", "frame", "best offset (frames)", "difference at the expected frame (MSE)", ""], rows_fr)
            + '<p class="notice">Pass: the best match is within one frame, or the shot is static and the expected frame is visually the same '
              "(MSE under 15, about 4 grey levels). Sources at 60 fps or variable rate (iPhone) sampled at 30 fps have two equally right frames; "
              "in the baseline Luigi's own master picks the same frame as Premiere. The swapped product B (29.97 fps) passes on the static-shot rule.</p>"
            + "</details>")
    return body, [vid]


def main() -> None:
    r = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    M.mkdir(parents=True, exist_ok=True)
    steps = r["steps"]
    pk = next((s for s in steps if s["step"] == "picks"), {})
    staged = next((s for s in steps if s["step"] == "staged sources"), {}).get("files", {})
    picks_rows = [[e(x["creator"] or ""), e(x["id"]), e(staged.get(k, Path(x["file"]).name))]
                  for k, x in zip(("v1", "v2", "v3", "v4"), pk.get("speech", []) + pk.get("product", []), strict=False)]
    if pk.get("replacement"):
        picks_rows.append([e(pk["replacement"]["creator"] or ""), e(pk["replacement"]["id"]) + " (the replacement take)", e(Path(pk["replacement"]["file"]).name)])
    step_rows = []
    for s in steps:
        if s["step"] in ("picks", "staged sources"):
            continue
        ok = s.get("ok", s.get("edits_kept", None))
        detail = {k: v for k, v in s.items() if k not in ("step", "t", "trace")}
        txt = json.dumps(detail, ensure_ascii=False, default=str)
        step_rows.append([e(s["step"]), (yes(ok) if isinstance(ok, bool) else ""), f'<code>{e(txt[:420])}{"…" if len(txt) > 420 else ""}</code>'])
    cards = []
    for asp, chk in r.get("final", {}).items():
        body, _ = export_block(chk, asp, "edited")
        cards.append({"id": f"b3_res_edited_{asp.replace(':', 'x')}", "title": f"Edited in Premiere, saved, reopened and exported: {asp}",
                      "ask": "After the hook was extended 15 frames with ripple, product B replaced by another take, two caption words changed through Luigi "
                             "and the music lowered 6 dB. Does the export look and sound right?", "html": body, "picks": ["Looks right", "Something is wrong"]})
    for asp, chk in r.get("baseline", {}).items():
        body, _ = export_block(chk, asp, "baseline")
        cards.append({"id": f"b3_res_baseline_{asp.replace(':', 'x')}", "title": f"As delivered, exported from Premiere before any edit: {asp}",
                      "ask": "The package straight after import (originals, native Scale, per-shot dialogue, SFX clips, caption pages). Does it match Luigi's master?",
                      "html": body, "picks": ["Looks right", "Something is wrong"]})
    ed = r.get("edits", {})
    ext = ed.get("extend", {})
    rep = ed.get("replace", {})
    caps = ed.get("captions", {})
    mus = ed.get("music", {})
    edit_rows = [["Extend the hook 15 frames into its handle, with ripple (9:16)", yes(ext.get("ok")),
                  e(f"moved after the edit point: {', '.join(ext.get('plan', {}).get('moved', []))}; left in place (straddling): "
                    f"{', '.join(ext.get('plan', {}).get('straddling', []))}")],
                 ["Replace product B with another take", yes(rep.get("ok")),
                  e(f"{Path(rep.get('new', '')).name}: sound rewrapped to the old layout: {rep.get('rewrapped')}; "
                    + (f"files still differ ({'; '.join(rep.get('mismatches', []))}), so Luigi swapped the clip on the timeline instead of relinking "
                       f"(a relink across those differences raised the blocking dialog in the first run)" if rep.get("mode") == "swap"
                       else f"relinked, offline after: {(rep.get('relink') or {}).get('offline')}")
                    + f"; no dialog; scale set to {rep.get('scale')}%")]]
    for asp, c in caps.items():
        edit_rows.append([f"Change two caption words through Luigi ({asp})", yes(c.get("replaced")),
                          e(f"{c.get('changes')}: {c.get('pages')} pages regenerated and put back; new native caption track made: "
                            f"{(c.get('caption_track') or {}).get('made')}")])
    for sq, m in mus.items():
        edit_rows.append([f"Music level -6 dB ({sq})", yes(m.get("after") is not None and abs(m["after"] / m["before"] - 0.501) < 0.01 if m.get("before") else False),
                          e(f"Premiere Level {m.get('before')} to {m.get('after')}")])
    ro = r.get("reopen", {})
    edit_rows.append(["Save, close and reopen: every edit kept", yes(ro.get("ok")), e("; ".join(ro.get("diff", [])[:4]) or "identical clip by clip")])
    vr = r.get("verify", {})
    ver_rows = [[e(c["check"]), yes(c["ok"]), e(c.get("detail", ""))] for c in vr.get("checks", [])]
    imp_rows = [[e(i["sequence"]), yes(i["size_ok"]), f'{i["clips"]} of {i["clips_in_xml"]}', e(", ".join(i["offline"]) or "none"),
                 f'{i["markers"]} of {i["markers_in_xml"]}', e(", ".join(map(str, i["scales"]))), e(", ".join(i["proxies"]) or "none")]
                for i in r.get("import", {}).get("sequences", [])]
    cards.append({"id": "b3_results_decision", "title": "Decision", "final": True,
                  "ask": "Is E1 good enough to hand to an editor, as tested here?", "html": "", "picks": ["E1 accepted", "Changes first"]})
    tpl = (Path(__file__).with_name("b3_results_page.html")).read_text(encoding="utf-8")
    doc = (tpl.replace("__VERDICT__", "All checks passed" if r.get("ok") else "Some checks failed: see below")
           .replace("__VERDICT_CLASS__", "ok" if r.get("ok") else "bad")
           .replace("__PICKS__", table(["creator", "registry id", "file in the package"], picks_rows))
           .replace("__IMPORT__", table(["sequence", "size", "clips", "offline", "markers", "Scale on V1 (%)", "proxies attached"], imp_rows))
           .replace("__EDITS__", table(["edit", "", "what happened"], edit_rows))
           .replace("__VERIFY__", table(["check (package on the separate media volume)", "", "detail"], ver_rows)
                    + (f'<p class="notice">Warnings: {e("; ".join(vr.get("warnings", [])))}</p>' if vr.get("warnings") else ""))
           .replace("__STEPS__", table(["step", "", "result"], step_rows))
           .replace("__CARDS__", json.dumps(cards, ensure_ascii=False).replace("<", "\\u003c")))
    (OUT / "index.html").write_text(doc, encoding="utf-8")
    print(OUT / "index.html", sum(f.stat().st_size for f in M.iterdir()) // 1024, "KB of media")


if __name__ == "__main__":
    main()
