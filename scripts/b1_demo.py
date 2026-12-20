"""The B1 demo, screen-free, through the CLI only:

    1. import a small EDL project and open it from the CLI
    2. replace one shot
    3. edit one caption
    4. undo that caption edit
    5. queue a render, start a worker, kill it mid-render (SIGKILL during deliver), start another worker
    6. the render resumes: finished stages are not run again
    7. the final's handoff names the exact revision (number and SHA-256) it was made from, the masters' checksums match
       what the job recorded, and that revision has the shot replaced and the caption restored

    .venv/bin/python scripts/b1_demo.py [--dir ~/Claude\\ code/luigi_b1_demo]

Everything runs locally on synthetic clips (no paid calls). The working folder must be on a local disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def sh(ws: Path, *args: str, ok=(0,)) -> dict | str:
    cmd = [sys.executable, "-m", "luigi", "-w", str(ws), *args]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 (our own interpreter and CLI)
    if p.returncode not in ok:
        raise RuntimeError(f"luigi {' '.join(args)} exited {p.returncode}: {p.stderr.strip()[-800:]}")
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.stdout


def make_clip(path: Path, hue: int, seconds: float = 6.0) -> Path:
    """A moving test pattern with a steady tone: never frozen or black, with sound to mix."""
    from luigi.media import ffmpeg

    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=180x320:rate=30:duration={seconds}", "-f", "lavfi",
                "-i", f"sine=frequency={180 + hue}:sample_rate=48000:duration={seconds}", "-vf", f"hue=h={hue}", "-af", "volume=0.3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)])
    return path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def worker(ws: Path, log: Path) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "luigi", "-w", str(ws), "worker", "--lease", "3", "--idle-exit", "15"]
    return subprocess.Popen(cmd, stdout=open(log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)  # noqa: SIM115, S603


def main(root: Path, say=print) -> dict:
    root = Path(root).expanduser()
    if root.exists():
        shutil.rmtree(root)
    media, ws = root / "media", root / "ws"
    media.mkdir(parents=True)
    a, b, c = make_clip(media / "take1.mp4", 0), make_clip(media / "take2.mp4", 90), make_clip(media / "take3.mp4", 200)
    (media / "edl.json").write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 3.1, "label": "hook"},
                                                                     {"clip": "v2", "in": 0.2, "out": 3.2, "label": "claim"}]}))
    (media / "words.json").write_text(json.dumps({"words": [{"word": w, "start": s, "end": e} for w, s, e in
                                                           [("my", 0.3, 0.7), ("skin", 0.7, 1.2), ("felt", 1.2, 1.7), ("dry", 1.7, 2.4),
                                                            ("now", 3.3, 3.8), ("it", 3.8, 4.0), ("is", 4.0, 4.4), ("soft", 4.4, 5.2)]]}))
    report: dict = {"steps": []}

    def step(msg, **kw):
        report["steps"].append(dict(step=msg, **kw))
        say(f"- {msg}" + (f": {kw}" if kw else ""))

    imp = sh(ws, "project", "import-edl", "demo", str(media / "edl.json"), "--clip", f"v1={a}", "--clip", f"v2={b}",
             "--transcript", str(media / "words.json"), "--actor", "human:demo")
    o = sh(ws, "project", "open", "demo", "--json")
    doc, rev = o["doc"], o["summary"]["revision"]
    shots = sorted(doc["items"].items(), key=lambda kv: kv[1]["tl"]["in"])
    caps = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
    step("1. opened the project from the CLI", revision=rev, shots=len(shots), captions=[c_["text"] for _, c_ in caps], notes=imp["notes"])

    claim = shots[1][0]
    r = sh(ws, "project", "replace-shot", "demo", claim, "--asset", str(c), "--in", "0.5", "--expect", str(rev), "--actor", "human:demo")
    rev_shot = r["revision"]
    step("2. replaced one shot", revision=rev_shot, diff=r["diff"][-1])

    cap_id, cap_before = caps[0]
    e = sh(ws, "project", "caption", "demo", cap_id, "--text", "My skin felt like paper", "--expect", str(rev_shot), "--actor", "human:demo")
    step("3. edited one caption", revision=e["revision"], diff=e["diff"])
    stale = sh(ws, "project", "caption", "demo", cap_id, "--text", "late writer", "--expect", str(rev_shot), "--actor", "agent:demo", ok=(3,))
    step("   a stale write against the old revision was refused", head=stale["head"], since=len(stale["since"]))

    u = sh(ws, "project", "undo", "demo", e["batch"], "--expect", str(e["revision"]), "--actor", "human:demo")
    step("4. undid the caption edit (a new revision)", revision=u["revision"], diff=u["diff"])

    j = sh(ws, "project", "render", "demo", "--no-worker")
    jid = j["job"]
    log = root / "worker.log"
    w1 = worker(ws, log)
    t0 = time.time()
    while True:
        st = sh(ws, "job", "status", jid)
        if st["stage"] == "deliver":
            break
        if st["state"] not in ("queued", "running") or time.time() - t0 > 120:
            raise RuntimeError(f"the render did not reach deliver: {st['state']} {st.get('error')}")
        time.sleep(0.1)
    os.killpg(w1.pid, signal.SIGKILL)
    w1.wait()
    st = sh(ws, "job", "status", jid)
    if st["state"] != "running":
        raise RuntimeError(f"the render finished ({st['state']}) before the worker was killed; run the demo again")
    step("5. killed the worker during deliver", job=jid, state=st["state"], done_stages=st["done_stages"])

    w2 = worker(ws, log)
    final = sh(ws, "job", "wait", jid, "--quiet", ok=(0, 1))
    w2.terminate()
    w2.wait()
    from luigi.jobs import Jobs
    from luigi.project import Store

    store = Store(ws)
    starts = [x["message"] for x in Jobs(store).events(jid, "stage") if x["message"].startswith("started ")]
    step("6. a new worker resumed the render", state=final["state"], ready=final["ready"], stage_starts=starts)

    head = sh(ws, "project", "open", "demo", "--json")
    h = json.loads(Path(final["outputs"]["handoff"]).read_text())
    outs = Jobs(store).outputs(jid)
    masters_ok = all(sha256(Path(x["path"])) == x["sha256"] for x in outs if x["kind"] == "master")
    hd = head["doc"]
    shot_now = hd["items"][claim]
    conds = {"completed": final["state"] == "completed", "ready": bool(final["ready"]),
             "revision": h["revision"] == u["revision"] == head["summary"]["revision"], "sha256": h["sha256"] == head["summary"]["sha256"],
             "masters": masters_ok, "shot replaced": hd["assets"][shot_now["asset"]]["name"] == "take3.mp4",
             "caption restored": hd["captions"][cap_id] == cap_before,  # text and word timings exactly as before the edit
             "resumed, not restarted": starts.count("started materialise") == 1 and starts.count("started deliver") == 2}
    report.update(ok=all(conds.values()), conditions=conds,
                  job=jid, revision=h["revision"], sha256=h["sha256"], render_dir=final["outputs"]["render_dir"],
                  masters={Path(x["path"]).name: x["sha256"][:16] for x in outs if x["kind"] == "master"})
    step("7. the final matches that exact revision", revision=h["revision"], sha256=h["sha256"][:16], masters_ok=masters_ok,
         caption=hd["captions"][cap_id]["text"], shot=hd["assets"][shot_now["asset"]]["name"])
    say("B1 demo " + ("PASSED" if report["ok"] else "FAILED"))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(Path.home() / "Claude code" / "luigi_b1_demo"))
    args = ap.parse_args()
    rep = main(Path(args.dir))
    (Path(args.dir) / "report.json").write_text(json.dumps(rep, indent=1))
    sys.exit(0 if rep["ok"] else 1)
