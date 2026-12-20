"""B6 demo helper: the person's side of the demo on a seed job, played by this script and labelled as such.

The demo (docs/B6_ACCEPTANCE.md) has three actors:
- the built-in editor or a connected agent, which proposes changes through the tools;
- the person, who answers questions, approves, accepts and writes review notes. In the demo this script plays the
  person, and every action it takes is recorded with the name `human:harness-playing-the-person`;
- the review app, where the change is compared and decided.

    python scripts/b6_demo.py setup   <slug>                 # create the demo project from its brief and ingest the Pia footage
    python scripts/b6_demo.py status  <slug>
    python scripts/b6_demo.py approve <slug>                 # grant the pending requests (routine scope)
    python scripts/b6_demo.py accept  <slug>                 # accept the open change, as the review page does
    python scripts/b6_demo.py reject  <slug>                 # reject it (the change is undone; history keeps it)
    python scripts/b6_demo.py note    <slug> shot <n> "<text>"            # n: the nth V1 shot (1-based), or b<n> for a cutaway
    python scripts/b6_demo.py note    <slug> caption <n> "<text>"
    python scripts/b6_demo.py note    <slug> range <a_s> <b_s> "<text>"
    python scripts/b6_demo.py frames  <slug> <out.jpg>       # a strip of frames from the newest finished render
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)  # the job worker this starts must run this checkout's code

from luigi.agent import approvals  # noqa: E402
from luigi.agent.cli import ROUTINE_JOBS, ROUTINE_OPS  # noqa: E402
from luigi.editor import loop, proposals  # noqa: E402
from luigi.project import Store  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

WORK = Path.home() / "Claude code" / "luigi_b6_work"
WS = Path(os.environ.get("B6_WS") or WORK / "ws_demo")
DEMO_BRIEF = {"text": "Pia Berg, 9:16 creator ad for NOVA Clarava body lotion and the Barrier Booster duo. Talking head with b-roll, 30 to 45 seconds, "
                      "honest and warm. Do not change the product shots.",
              "audience": "women 45+ with dry skin", "offer": "Clarava body lotion and Barrier Booster", "policy": "nova",
              "required_assets": ["20250829_075252.mp4", "20250829_075131.mp4"]}   # the label close-up and the bottle with its pump
PERSON = "human:harness-playing-the-person"


def main(argv: list[str]) -> int:
    cmd, slug, rest = argv[0], argv[1], argv[2:]
    store = Store(WS)
    if cmd == "setup":                                 # the person's first step: a project from the brief, and the footage
        import time

        from luigi.agent import Api, Scope
        from luigi.jobs.store import FINAL

        media = WORK / "media" / "pia"
        me = Api(store, Scope(projects={slug}, media_roots=[media]), client="b6-demo", actor_kind="human")
        print(me.call("create_project", {"slug": slug, "name": "Pia: Clarava (B6 demo)", "brief": DEMO_BRIEF})["ok"])
        r = me.call("ingest_assets", {"project": slug, "files": [{"path": str(media)}]})
        if not r["ok"]:
            for a in approvals.listing(store, status="pending"):
                approvals.grant(store, a["id"], PERSON, "b6-demo", extra_ops=[*ROUTINE_OPS, "constraint.add"], extra_jobs=ROUTINE_JOBS)
            r = me.call("ingest_assets", {"project": slug, "files": [{"path": str(media)}]})
        jid = r["data"]["job"]
        while me.jobs.status(jid)["state"] not in FINAL:
            time.sleep(2)
        print(jid, me.jobs.status(jid)["state"])
        store.close()
        return 0
    p = store.project(slug)
    b = LocalBackend(store, slug, start_worker=False)
    if cmd == "status":
        run = loop.latest(store, p["id"])
        prop = proposals.open_proposal(store, p["id"])
        print(json.dumps({"head": p["head"], "run": run and {k: run[k] for k in ("id", "state", "counters")}, "open_change": prop and {k: prop[k] for k in ("id", "summary", "base_rev", "new_rev", "job")},
                          "pending_approvals": [a["id"] for a in approvals.listing(store, status="pending") if a["project"] == p["id"]],
                          "open_questions": [{k: q[k] for k in ("id", "topic", "question", "options")} for q in loop.questions(store, p["id"], "open")],
                          "notes": [{k: n[k] for k in ("id", "state", "text")} for n in b.notes()]}, indent=1, default=str))
    elif cmd == "approve":
        for a in approvals.listing(store, status="pending"):
            if a["project"] == p["id"]:
                approvals.grant(store, a["id"], PERSON, "b6-demo", extra_ops=[*ROUTINE_OPS, "constraint.add"], extra_jobs=ROUTINE_JOBS)
                print("approved", a["id"], "-", a["summary"][:120])
    elif cmd == "accept":
        prop = b.proposal()
        if prop is None:
            print("no open change")
            return 2
        b.accept(prop["id"])
        print("accepted", prop["id"], "-", prop["summary"][:120])
    elif cmd == "reject":
        prop = b.proposal()
        if prop is None:
            print("no open change")
            return 2
        b.reject(prop["id"])
        print("rejected", prop["id"], "-", prop["summary"][:120])
    elif cmd == "note":
        kind = rest[0]
        doc = store.revision(p["id"])["doc"]
        if kind == "shot":
            track, n = ("V2", int(rest[1][1:])) if rest[1].startswith("b") else ("V1", int(rest[1]))
            items = sorted(((k, it) for k, it in doc["items"].items() if it["track"] == track), key=lambda kv: kv[1]["tl"]["in"])
            anchor, text = {"kind": "shot", "item": items[n - 1][0]}, rest[2]
        elif kind == "caption":
            caps = sorted(doc["captions"].items(), key=lambda kv: kv[1]["tl"]["in"])
            anchor, text = {"kind": "caption", "caption": caps[int(rest[1]) - 1][0]}, rest[2]
        else:
            anchor, text = {"kind": "range", "a": float(rest[1]), "b": float(rest[2])}, rest[3]
        n = b.add_note(anchor, text)
        print("note", n["id"], "-", n["anchor"].get("label"), "-", text)
    elif cmd == "frames":
        from luigi.media import ffmpeg
        from luigi.safety import media_arg

        rend = proposals.render_of(store, p["id"], p["head"])
        if rend is None:
            print("no finished render of the head revision")
            return 2
        dur = ffmpeg.duration(rend["path"])
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(rend["path"]), "-vf", f"fps={8 / max(dur, 1):.4f},scale=270:-2,tile=8x1", "-frames:v", "1", media_arg(rest[0])])
        print(rest[0], f"({dur:.1f} s, {rend['path']})")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
