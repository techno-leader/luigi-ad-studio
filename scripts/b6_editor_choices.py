"""B6 pilot harness: the agent driver's editor answers the critic's editor choices on its own cut (round three).

After the agent driver's cut is made (scripts/b6_agent_runs.py), the job's blind editor gets the editor choices, each
with its repair, plus contact sheets of the cut, and decides for each: send the repair, or dismiss it with a reason.
This script carries those decisions to Luigi over the real path (propose_change with the repair's ops,
inspect_revision with dismiss) and records every answer, errors included, in the job's state file.

    python scripts/b6_editor_choices.py list   <key> [--no-render]   # editor_choices, plus contact sheets of the cut
    python scripts/b6_editor_choices.py apply  <key> <decisions.json> # [{id, act: send|dismiss, why}]
    python scripts/b6_editor_choices.py newrun <key>                  # start_edit_run new: true (Luigi's advice after a run's time is used)

The work folder and its jobs are b6_agent_runs' (WORK, with jobs files in WORK/jobs1); the render cache is
WORK/cache, private to the pilot. See scripts/README_b6_editor_choices.md.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# the pilot's own render cache, set before Luigi is imported (b6_agent_runs.WORK is the same folder)
os.environ.setdefault("LUIGI_CACHE", str(Path.home() / "Claude code" / "luigi_b6_work" / "cache"))

import b6_agent_runs as H  # noqa: E402
import b6_seed_runs  # noqa: E402

WORK = H.WORK
b6_seed_runs.CACHE = WORK / "cache" / "edit" / "deliver"
H.CACHE = b6_seed_runs.CACHE

import anyio  # noqa: E402


def _choices(rep: dict) -> list:
    return [{"id": d["id"], "code": d["code"], "message": d["message"], "objects": d["objects"], "repair": d["repair"]}
            for d in rep.get("editor_choices") or []]


async def list_choices(key: str, render: bool = True) -> None:
    if render:
        await H.frames_once(key, 8)                       # the cut to look at; renders it again if `finish` removed the render, so
    st = H.state(key)                                  # the critic's checks of the rendered file count too
    async with H.Agent(key, st) as a:
        rep = await a.call("inspect_revision")
        if not rep["ok"]:
            print("inspect_revision:", rep["error"])
            H.save(key, st)
            return
        ch = _choices(rep["data"])
        st["choices_asked"] = {"revision": rep["data"].get("revision"), "state": rep["data"]["state"], "editor_choices": ch}
        H.save(key, st)
    st = H.state(key)
    out = {"job": key, "editor_choices": ch, "frames": [s["file"] for s in (st.get("frames") or {}).get("sheets", [])]}
    (H.OUT / f"{key}.choices.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"job": key, "n": len(ch), "codes": [c["code"] for c in ch], "frames": len(out["frames"])}))


async def apply(key: str, path: str) -> None:
    decisions = json.loads(Path(path).read_text())
    st = H.state(key)
    log = st.setdefault("choices_answered", [])
    async with H.Agent(key, st) as a:
        for d in decisions:
            rep = (await a.call("inspect_revision"))["data"]
            live = {c["id"]: c for c in _choices(rep)}
            rec = {"id": d["id"], "act": d["act"], "why": d["why"]}
            c = live.get(d["id"])
            rec["code"] = c["code"] if c else None
            if c is None:
                rec["result"] = "no longer listed on this revision (an earlier repair changed the cut)"
            elif d["act"] == "dismiss":
                out = await a.call("inspect_revision", dismiss=[{"id": d["id"], "why": d["why"]}])
                rec["result"] = "dismissed" if out["ok"] and any(x.get("id") == d["id"] for x in out["data"].get("dismissed") or []) else \
                    f"ERROR {out.get('error') if not out['ok'] else 'not in dismissed'}"
            elif d["act"] == "send":
                if not (c.get("repair") or {}).get("ops"):
                    rec["result"] = "ERROR no repair ops to send"
                else:
                    head = (await a.call("get_project"))["data"]["head"]
                    w = await a.approved("propose_change", expected_revision=head, ops=c["repair"]["ops"], reason=f"Editor choice: {d['why']}"[:300])
                    if not w["ok"]:
                        rec["result"] = f"ERROR {w['error']['code']}: {w['error']['message']}"
                    else:
                        job = (w["data"].get("render") or {}).get("job")
                        j = await a.wait(job) if job else None
                        st.setdefault("renders", []).append({"job": job, "state": j and j["state"], "why": "editor choice sent"})
                        after = (await a.call("inspect_revision"))["data"]
                        rec["result"] = f"sent; render {j and j['state']}; critic now {after['state']} {after['counts']}"
            else:
                rec["result"] = "ERROR unknown act"
            log.append(rec)
            print(json.dumps(rec))
            H.save(key, st)
        rep = (await a.call("inspect_revision"))["data"]
        st["choices_final"] = {"state": rep["state"], "counts": rep["counts"], "editor_choices": _choices(rep), "dismissed": rep.get("dismissed")}
    H.save(key, st)


async def newrun(key: str) -> None:
    """A new edit run on the project (Luigi's own advice once a run's time is used): the editor's choices are carried there."""
    st = H.state(key)
    async with H.Agent(key, st) as a:
        out = await a.c.call_tool("start_edit_run", {"project": H.slug(key), "new": True})
        d = out.structured_content
        rec = {"ok": d["ok"], "error": d.get("error"), "run": (d.get("data") or {}).get("run")}
        if d["ok"] and (d["data"] or {}).get("run_key"):
            st["run_key"], st["run"] = d["data"]["run_key"], d["data"]["run"]
        st.setdefault("new_runs", []).append(rec)
        H.save(key, st)
        print(json.dumps(rec)[:600])


if __name__ == "__main__":
    argv = sys.argv[1:]
    b6_seed_runs.load_jobs_file(str(WORK / "jobs1" / f"{argv[1]}.json"), True)
    if argv[0] == "list":
        anyio.run(list_choices, argv[1], "--no-render" not in argv)
    elif argv[0] == "newrun":
        anyio.run(newrun, argv[1])
    elif argv[0] == "apply":
        anyio.run(apply, argv[1], argv[2])
