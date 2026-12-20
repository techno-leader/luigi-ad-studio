"""Build the B5 demo workspace: a real project with a render, review notes, an agent's change and an open proposal.

    .venv/bin/python scripts/b5_demo.py [--dir ~/Claude\\ code/luigi_b5_demo] [--sources DIR]
    .venv/bin/python -m luigi -w ~/Claude\\ code/luigi_b5_demo/ws review

With --sources (default: the B3 acceptance footage, when it is on this machine) the project is the B3 acceptance cut:
three shots, two product cutaways, sixteen captions and a "Shop now" title, rendered 9:16 on this machine. Without
that footage it falls back to synthetic clips, so the script runs anywhere. Nothing leaves the machine and nothing
is charged. The working folder must be on a local disk.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

B3 = Path.home() / "Claude code/luigi_b3_run"
B3_WORDS = Path.home() / "Claude code/luigi_b3_cache/edit/deliver/ea4e99df651698c04393/package/words.json"
NAMES = {"v1": ("שיחה ראשונה video-output.mov", "Ava, body booster take.mov"), "v2": ("Rae Quinn (raequinn).mp4", "Rae, testimonial.mp4"),
         "v3": ("उत्पाद शॉट & glow.mp4", "Product box, close-up.mp4"), "v4": ("Reel Draft 1.MOV", "Product in hand.mov")}


def say(msg: str) -> None:
    print(f"- {msg}", flush=True)


def real_inputs(src: Path, media: Path) -> tuple[dict, dict, list] | None:
    if not (src / "sources").is_dir() or not (src / "edl.json").is_file() or not B3_WORDS.is_file():
        return None
    clips = {}
    for slot, (old, new) in NAMES.items():
        f = src / "sources" / old
        if not f.is_file():
            return None
        dst = media / new
        if not dst.exists():
            shutil.copyfile(f, dst)
        clips[slot] = dst
    edl = json.loads((src / "edl.json").read_text(encoding="utf-8"))
    for e in edl["events"] + edl["cutaways"]:
        e.pop("id", None)
    words = json.loads(B3_WORDS.read_text(encoding="utf-8"))
    return clips, edl, words.get("words", words)


def synthetic_inputs(media: Path) -> tuple[dict, dict, list]:
    from luigi.media import ffmpeg

    clips = {}
    for slot, hue in (("v1", 0), ("v2", 90), ("v3", 200)):
        p = media / f"take_{slot}.mp4"
        ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=180x320:rate=30:duration=6", "-f", "lavfi", "-i",
                    f"sine=frequency={180 + hue}:sample_rate=48000:duration=6", "-vf", f"hue=h={hue}", "-af", "volume=0.3", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)])
        clips[slot] = p
    edl = {"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 3.1, "label": "hook"}, {"clip": "v2", "in": 0.2, "out": 3.2, "label": "claim"}],
           "cutaways": [{"clip": "v3", "in": 1.0, "at": 1.0, "dur": 1.2, "label": "product"}]}
    words = [{"word": w, "start": s, "end": e} for w, s, e in [("My", 0.3, 0.7), ("skin", 0.7, 1.2), ("felt", 1.2, 1.7), ("dry", 1.7, 2.4),
                                                               ("Now", 3.3, 3.8), ("it", 3.8, 4.0), ("is", 4.0, 4.4), ("soft", 4.4, 5.2)]]
    return clips, edl, words


def render_all(store, log=say) -> None:
    from luigi.jobs import Jobs, Worker
    from luigi.jobs.store import LIVE

    Worker(store, log=lambda *a, **k: None).run(idle_exit_s=2)
    for j in Jobs(store).list():
        if j["state"] in LIVE or j["state"] in ("failed", "outcome_unknown"):
            raise SystemExit(f"job {j['id']} ended {j['state']}: see `luigi job status {j['id']}`")


def main(root: Path, sources: Path, slug: str = "clarava-creator-cut") -> dict:
    from luigi.project import Service
    from luigi.project.legacy import import_edl
    from luigi.project.store import Store
    from luigi.review.local import LocalBackend

    root = root.expanduser().resolve()
    if "CloudStorage" in root.parts or "OneDrive" in str(root):
        raise SystemExit("the demo folder must be on a local disk, not in a synced folder")
    if (root / "ws").exists():
        if not (root / "demo.json").is_file():
            raise SystemExit(f"{root / 'ws'} exists and was not made by this script (no demo.json beside it); pick another --dir")
        shutil.rmtree(root / "ws")
    media = root / "media"
    media.mkdir(parents=True, exist_ok=True)
    got = real_inputs(sources.expanduser(), media)
    real = got is not None
    clips, edl, words = got or synthetic_inputs(media)
    (root / "edl.json").write_text(json.dumps(edl), encoding="utf-8")
    (root / "words.json").write_text(json.dumps({"words": words}), encoding="utf-8")
    total = sum(e["out"] - e["in"] for e in edl["events"])
    store = Store(root / "ws")
    svc = Service(store)
    name = "Clarava Body Booster, creator cut" if real else "Demo cut"
    import_edl(svc, slug, root / "edl.json", clips, transcript=root / "words.json", name=name,
               params={"aspects": ["9:16"], "type": {"titles": [{"text": "Shop now", "start": round(total - 2.2, 2), "end": round(total - 0.2, 2)}]}},
               actor={"kind": "system", "name": "luigi"})
    b = LocalBackend(store, slug, start_worker=False)
    say(f"project {slug}: {'B3 acceptance footage' if real else 'synthetic clips'}, version {b.project()['head']}")
    b.render()
    t0 = time.time()
    render_all(store)
    say(f"rendered version {b.project()['head']} in {time.time() - t0:.0f} s")

    m = b.timeline()
    lines, shots = m["lines"], m["tracks"][4]["clips"]
    broll = m["tracks"][3]["clips"]
    notes = {}
    wrong = next((ln for ln in lines if "Graham" in ln["text"]), lines[min(1, len(lines) - 1)])
    wi = next((i for i, w in enumerate(wrong["words"]) if "Graham" in w["w"]), 0)
    notes["caption"] = b.add_note({"kind": "caption", "caption": wrong["id"], "words": [wi, wi]},
                                  'It says "Graham". The product is the Black Lentil Body Booster.' if real else "This word looks wrong.")
    s2 = shots[min(1, len(shots) - 1)]
    notes["range"] = b.add_note({"kind": "range", "a": s2["a"] + 0.3, "b": min(s2["b"], s2["a"] + 2.4)}, "Too long on her before we see the product. Cut to the box sooner.")
    if broll:
        c = broll[-1]
        notes["region"] = b.add_note({"kind": "region", "t": round((c["a"] + c["b"]) / 2, 2), "box": [0.14, 0.44, 0.72, 0.16]}, "The caption sits on the product. Move it lower.")
    last = shots[-1]
    notes["shot"] = b.add_note({"kind": "shot", "item": last["id"]}, "Hold the last shot a little longer before the button.")

    # an outside agent tightens the last shot: a new version, and the note on that shot becomes outdated
    o = svc.open(slug)
    it = o.doc["items"][last["id"]]
    svc.apply(slug, o.revision, [{"op": "item.trim", "id": last["id"], "tl": {"in": it["tl"]["in"], "out": it["tl"]["out"] - 9}, "ripple": True}],
              {"kind": "agent", "name": "Claude Code"}, "Tightened the close by 0.3 s")
    b.render()
    render_all(store)
    say(f"an agent made version {b.project()['head']}; rendered")

    # the reviewer fixes the caption by hand: an open proposal with a preview, ready to compare
    fixed = wrong["text"].replace("Graham", "Gram") if "Graham" in wrong["text"] else wrong["text"] + " now"
    b.fix({"kind": "caption", "id": wrong["id"], "text": fixed}, [notes["caption"]["id"]])
    render_all(store)
    p = b.proposal()
    say(f"open proposal {p['id']}: {p['summary']}")
    out = {"workspace": str(root / "ws"), "project": slug, "real_footage": real, "head": b.project()["head"], "notes": len(b.notes()), "proposal": p["id"]}
    (root / "demo.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    say(f"open it: .venv/bin/python -m luigi -w \"{root / 'ws'}\" review")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "Claude code/luigi_b5_demo"))
    ap.add_argument("--sources", default=str(B3), help="a folder with sources/ and edl.json from the B3 acceptance run")
    a = ap.parse_args()
    main(Path(a.dir), Path(a.sources))
