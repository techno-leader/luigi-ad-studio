"""B6 seed runs with a connected agent over MCP (Ravindra's Q8, 2 Dec 2026).

The agent is a Claude Code session. Its judgement (which lines, in what order, which cutaways, why) is written by that
session into a small spec per job; this script carries each tool call to Luigi over a real MCP stdio connection, as
client `claude-code`, and does the mechanical parts of the loop: wait for the render, call the critic, send the
critic's repair. The person is played by this script and says so (`human:harness-playing-the-person`): it grants the
approvals, answers a question only when the answer is stated in advance in scripts/b6_seed_runs.py, and never accepts.

    python scripts/b6_agent_runs.py setup    <key>              # person: project from the brief, ingest the footage
    python scripts/b6_agent_runs.py material <key>              # agent: start the run, read the candidates (compact)
    python scripts/b6_agent_runs.py cut      <key> <spec.json>  # agent: blueprint from the spec, propose, render, inspect, repair
    python scripts/b6_agent_runs.py frames   <key>              # agent: contact sheets of the cut to look at (renders again if needed)
    python scripts/b6_agent_runs.py finish   <key>
    python scripts/b6_agent_runs.py --jobs-file docs/b6_pilot/jobs.json --held-out-run-called <command> <key>   # the pilot's jobs
    python scripts/b6_agent_runs.py jobs                        # list the jobs this would run              # copy the H.264 cut to finals, remove the bulky render, prune own cache

The held-out jobs are not in this file's job list and must not be added before the held-out run is called.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import anyio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["PYTHONPATH"] = str(ROOT)

import mcp  # noqa: E402
from b6_seed_runs import CACHE, HELD_OUT, JOBS, PERSON, _gb, grant_pending, load_jobs_file  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402

from luigi.agent import Api, Scope, approvals  # noqa: E402
from luigi.editor import loop, spend  # noqa: E402
from luigi.jobs.store import FINAL  # noqa: E402
from luigi.project import Store  # noqa: E402

WORK = Path.home() / "Claude code" / "luigi_b6_work"
WS, MEDIA, OUT, FINALS = WORK / "ws_agent", WORK / "media", WORK / "report_agent", WORK / "finals_agent"
MIN_FREE_GB = 30.0


def slug(key: str) -> str:
    assert JOBS[key]["eval"] not in HELD_OUT
    return f"b6a_{key}"


def state(key: str) -> dict:
    f = OUT / f"{key}.state.json"
    return json.loads(f.read_text()) if f.is_file() else {"calls": 0, "errors": [], "person": [], "t": {}}


def save(key: str, st: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{key}.state.json").write_text(json.dumps(st, indent=1, default=str))


class Agent:
    """One MCP connection (one server process) for one command of the agent."""

    def __init__(self, key: str, st: dict):
        self.key, self.st = key, st
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.params = StdioServerParameters(command=sys.executable, args=["-m", "luigi", "-w", str(WS), "mcp", "--project", slug(key), "--media-root",
                                                                           str(MEDIA / JOBS[key]["folder"])], env=env)

    async def __aenter__(self):
        self.cm = Client(self.params, client_info=mcp.types.Implementation(name="claude-code", version="b6-seed"))
        self.c = await self.cm.__aenter__()
        return self

    async def __aexit__(self, *a):
        return await self.cm.__aexit__(*a)

    async def call(self, tool: str, **args) -> dict:
        if tool in ("propose_change", "apply_small_fix", "get_frames", "watch_revision", "start_edit_run") and self.st.get("run_key"):
            args.setdefault("run_key", self.st["run_key"])
        res = await self.c.call_tool(tool, {"project": slug(self.key), **args} if tool != "get_job" else args)
        out = res.structured_content
        self.st["calls"] += 1
        if not out["ok"]:
            self.st["errors"].append({"tool": tool, "code": out["error"]["code"]})
        return out

    async def approved(self, tool: str, **args) -> dict:
        """Call; when the person's approval is needed, the harness (as the person) grants it and the call is made again."""
        out = await self.call(tool, **args)
        if not out["ok"] and out["error"]["code"] == "approval_required":
            store = Store(WS)
            n = 0
            for a in approvals.listing(store, status="pending"):
                if a["project"] == store.project(slug(self.key))["id"]:
                    exact = bool(set(a["actions"].get("jobs") or []) & {"frames"})
                    approvals.grant(store, a["id"], PERSON, "b6-agent-harness", exact=exact, **({} if exact else {"extra_ops": ["item.*", "timeline.*", "effect.*", "caption.*", "captions.*", "title.*", "motion.*", "sound.*", "sfx.*", "constraint.add"], "extra_jobs": ["ingest", "preview", "render"]}))
                    self.st["person"].append({"did": "approved", "what": a["summary"][:200]})
                    n += 1
            store.close()
            if n:
                out = await self.call(tool, **args)
        return out

    async def wait(self, job: str) -> dict:
        while True:
            st = (await self.call("get_job", job=job))["data"]
            if st["final"] or st["state"] == "waiting_for_input":
                return st
            await anyio.sleep(8)


def setup(key: str) -> None:
    cfg, st = JOBS[key], state(key)
    store = Store(WS)
    me = Api(store, Scope(projects={slug(key)}, media_roots=[MEDIA / cfg["folder"]]), client="b6-agent-harness", actor_kind="human")
    t0 = time.time()
    if not any(p["slug"] == slug(key) for p in store.projects()):
        assert me.call("create_project", {"slug": slug(key), "name": cfg["eval"], "brief": cfg["brief"]})["ok"]
    files = [{"path": str(MEDIA / cfg["folder"]), "licence": "asset:client-footage"}]
    r = me.call("ingest_assets", {"project": slug(key), "files": files})
    if not r["ok"]:
        grant_pending(store, slug(key), st["person"])
        r = me.call("ingest_assets", {"project": slug(key), "files": files})
    jid = r["data"]["job"]
    while me.jobs.status(jid)["state"] not in FINAL:
        time.sleep(3)
    # the approval given for the ingest is ended here, so the agent's own work asks for its own
    for a in approvals.listing(store, store.project(slug(key))["id"], "granted"):
        approvals.revoke(store, a["id"], PERSON)
    st["t"]["analysis_s"] = round(time.time() - t0, 1)
    st["ingest"] = {"state": me.jobs.status(jid)["state"], "skipped": (me.jobs.status(jid).get("outputs") or {}).get("skipped")}
    save(key, st)
    print(json.dumps(st["ingest"]), st["t"])
    store.close()


async def material(key: str) -> None:
    st = state(key)
    st["t"].setdefault("agent_start", time.time())
    async with Agent(key, st) as a:
        run = await a.call("start_edit_run")
        if not run["ok"] and run["error"]["code"] == "approval_required":
            run = await a.call("get_edit_run")
        d = run["data"]
        if d.get("run_key"):
            st["run_key"], st["run"] = d["run_key"], d["run"]
        for q in d["questions"]:
            st.setdefault("questions", [])
            if not any(x["topic"] == q["topic"] for x in st["questions"]):
                st["questions"].append({"topic": q["topic"], "question": q["question"], "options": q["options"]})
            choice = JOBS[key]["answers"].get(q["topic"])
            if choice in q["options"]:                 # the person's answer, stated in advance in b6_seed_runs.py
                store = Store(WS)
                loop.answer(store, q["id"], choice, PERSON, "b6-agent-harness")
                store.close()
                st["person"].append({"did": "answered", "topic": q["topic"], "choice": choice})
                st["questions"][-1]["answer"] = choice
        d = (await a.call("get_edit_run"))["data"]
        print("state:", d["state"], "| open questions:", [(q["topic"], q["options"]) for q in d["questions"]])
        b = d["brief"]
        print("brief:", {k: b[k] for k in ("lead_product", "duration_s", "cta", "forbidden", "recipe")}, "notes:", b.get("notes"))
        m = (await a.call("select_material", limit=200))["data"]
        print({v["name"]: (v["seconds"], v["spoken_words"]) for v in m["assets"].values()})
        for ln in m["lines"]:
            r = ln["roles"]
            top = max(r, key=r.get)
            print(f'{ln["id"]} {ln["src"]["in_s"]:6.1f}-{ln["src"]["out_s"]:6.1f} c{ln["confidence"]} {top[:4]}{r[top]:.1f} {",".join(ln["flags"])}| {ln["untrusted_text"]}')
        br = (await a.call("select_material", role="broll", limit=40))["data"]["shots"]
        for s in br:
            print(f'{s["id"]} {s["asset_name"]} {s["src"]["in_s"]:.1f}-{s["src"]["out_s"]:.1f} product={s["product"]} broll={s["broll"]} {s["flags"]}')
        (OUT / f"{key}.material.json").write_text(json.dumps({"lines": m["lines"], "shots": br}, default=str))
    save(key, st)


async def cut(key: str, spec_path: str) -> None:
    st = state(key)
    spec = json.loads(Path(spec_path).read_text())
    mat = json.loads((OUT / f"{key}.material.json").read_text())
    lines, shots = {x["id"]: x for x in mat["lines"]}, {x["id"]: x for x in mat["shots"]}
    beats = []
    for n, b in enumerate(spec["beats"], 1):
        ln = lines[b["line"]]
        src = dict(ln["src"])
        if "in" in b:
            src.update({"in": b["in"], "in_s": round(b["in"] / 30, 3)})
        if "through" in b:                             # one beat from this line to the end of a later line of the same take
            assert lines[b["through"]]["asset"] == ln["asset"]
            src.update({"out": lines[b["through"]]["src"]["out"], "out_s": lines[b["through"]]["src"]["out_s"]})
        if "out" in b:
            src.update({"out": b["out"], "out_s": round(b["out"] / 30, 3)})
        c = None
        if b.get("cutaway"):
            s = shots[b["cutaway"]["shot"]]
            c = {"shot": s["id"], "asset": s["asset"], "src_in_s": b["cutaway"].get("from_s", s["src"]["in_s"]), "seconds": b["cutaway"].get("seconds", 2.5),
                 "offset_s": b["cutaway"].get("offset_s", 0.5), "product": s["product"], "evidence": s["evidence"], "reason": b["cutaway"].get("reason", "")}
        beats.append({"id": f"b{n}", "role": b["role"], "line": ln["id"], "asset": ln["asset"], "src": src, "evidence": ln["evidence"], "text": "", "text_origin": "source",
                      "cutaway": c, "reason": b["reason"], "confidence": ln["confidence"]})
    card = [{"role": "cta", "text": spec.get("cta", "Shop now"), "origin": "policy", "beat": beats[-1]["id"], "seconds": 2.5}] if spec.get("end_card", True) else []
    bp = {"recipe": "testimonial_ad", "beats": beats, "titles": card,                 # the spec's end_card: the editor's choice
          "captions": {"origin": "source", "preset": ""}, "sound": {"music": None, "gain_db": -18.0, "sfx": []}, "motion": [], "effects": [],
          "protect": [{"beat": b["id"], "what": "cutaway", "property": "source", "why": "declared product imagery"} for b in beats if (b["cutaway"] or {}).get("product")]}
    t0 = time.time()
    async with Agent(key, st) as a:
        chk = (await a.call("check_blueprint", blueprint=bp))["data"]
        for b in beats:
            b["text"] = chk["said"][b["id"]]
        chk = (await a.call("check_blueprint", blueprint=bp))["data"]
        print("check:", chk["valid"], chk["seconds"], chk["problems"], chk["warnings"])
        for b in beats:
            print(f'  {b["role"]:8}| {b["text"]}')
        if not chk["valid"]:
            save(key, st)
            return
        head = (await a.call("get_project"))["data"]["head"]
        w = await a.approved("propose_change", expected_revision=head, blueprint=bp, reason=spec["reason"])
        if not w["ok"]:
            print("propose:", w["error"]["code"], w["error"]["message"])
            save(key, st)
            return
        st["inspections"], st["renders"] = [], []
        job = w["data"]["render"].get("job")
        while True:
            j = await a.wait(job)
            st["renders"].append({"job": job, "state": j["state"], "ready": j.get("ready"), "s": round(j["elapsed_s"], 1)})
            rep = (await a.call("inspect_revision"))["data"]
            st["inspections"].append({"counts": rep["counts"], "state": rep["state"], "defects": [{"severity": d["severity"], "code": d["code"], "message": d["message"]} for d in rep["defects"]]})
            print("critic:", rep["counts"], rep["state"], [d["message"][:90] for d in rep["defects"]])
            if rep["state"] != "repairing" or not rep["repair"]:
                break
            head = (await a.call("get_project"))["data"]["head"]
            w = await a.approved("propose_change", expected_revision=head, ops=rep["repair"]["ops"],
                                 reason="Repair from the critic: " + "; ".join(d["message"] for d in rep["defects"] if d["id"] in rep["repair"]["fixes"])[:300])
            if not w["ok"]:
                print("repair refused:", w["error"]["code"], w["error"]["message"])
                break
            job = w["data"]["render"].get("job")
        run = (await a.call("get_edit_run"))["data"]
        st["final"] = {"state": run["state"], "used": run["used"], "cut_seconds": chk["seconds"], "lines": len(beats), "cutaways": sum(1 for b in beats if b["cutaway"]),
                       "unresolved": rep["unresolved"], "hard": [d["message"] for d in rep["defects"] if d["severity"] == "hard"]}
    st["t"]["cut_run_s"] = round(time.time() - t0, 1)
    st["blueprint"] = bp
    save(key, st)
    print(json.dumps({k: st["final"][k] for k in ("state", "used", "hard")}, default=str), st["renders"], st["t"])


async def frames_once(key: str, n: int = 6) -> None:
    """The connected agent looks at the cut itself: render the head again if its render was removed, then get_frames."""
    st = state(key)
    async with Agent(key, st) as a:
        out = await a.approved("get_frames", frames=n)
        if not out["ok"] and out["error"]["code"] == "job_not_finished":
            r = await a.approved("start_render")
            if not r["ok"]:
                print("render:", r["error"]["code"], r["error"]["message"])
                save(key, st)
                return
            j = await a.wait(r["data"]["job"])
            st.setdefault("renders", []).append({"job": r["data"]["job"], "state": j["state"], "ready": j.get("ready"), "s": round(j["elapsed_s"], 1), "why": "for frames"})
            out = await a.approved("get_frames", frames=n)
        if not out["ok"]:
            print("frames:", out["error"]["code"], out["error"]["message"], out["error"].get("details"))
        else:
            d = out["data"]
            dst = OUT / f"{key}_frames"
            dst.mkdir(parents=True, exist_ok=True)
            got = []
            for s in d["sheets"]:
                f = dst / f"{key}_{s['range_s'][0]:05.1f}-{s['range_s'][1]:05.1f}.jpg"
                shutil.copy2(s["path"], f)
                got.append({"range_s": s["range_s"], "frames": s["frames"], "size": s["size"], "bytes": s["bytes"], "file": str(f)})
            st["frames"] = {"revision": d["revision"], "approval": d["approval"], "sheets": got}
            print(json.dumps(st["frames"], indent=1))
    save(key, st)


def finish(key: str) -> None:
    st = state(key)
    store = Store(WS)
    p = store.project(slug(key))
    rdir = store.project_dir(slug(key)) / "renders"
    FINALS.mkdir(parents=True, exist_ok=True)
    last = sorted(rdir.glob("*/*_9x16_h264.mp4"), key=lambda f: f.stat().st_mtime)
    if last:
        dst = FINALS / f"{key}_first_cut_connected_agent_9x16.mp4"
        shutil.copy2(last[-1], dst)
        st["master"] = str(dst)
    st["disk"] = {"renders_folder_gb": _gb(rdir)}
    shutil.rmtree(rdir, ignore_errors=True)            # bulky masters and packages: the H.264 cut is kept above
    for d in CACHE.iterdir() if CACHE.is_dir() else []:
        if d.is_dir() and not d.name.startswith(".") and d.stat().st_mtime > st["t"].get("agent_start", time.time()) - 60:
            shutil.rmtree(d, ignore_errors=True)       # this run's own deliver cache entries
    free = shutil.disk_usage(Path.home()).free / 1e9
    st["disk"]["free_gb_after"] = round(free, 1)
    st["spend"] = spend.view(store, p["id"])
    save(key, st)
    store.close()
    print(st["disk"], "STOP: free space is near the limit" if free < MIN_FREE_GB else "")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--jobs-file" in argv:                          # the pilot: the same jobs file as the rule-based harness, behind the same gate
        i = argv.index("--jobs-file")
        called = "--held-out-run-called" in argv
        path = argv[i + 1]
        argv = [a for n, a in enumerate(argv) if n not in (i, i + 1) and a != "--held-out-run-called"]
        load_jobs_file(path, called)
    if argv[0] == "jobs":                              # which jobs this harness would run
        print("\n".join(f"{k}: {v['eval']}" for k, v in JOBS.items()))
        raise SystemExit(0)
    cmd, key = argv[0], argv[1]
    sys.argv = [sys.argv[0], *argv]
    if cmd == "setup":
        setup(key)
    elif cmd == "material":
        anyio.run(material, key)
    elif cmd == "cut":
        anyio.run(cut, key, sys.argv[3])
    elif cmd == "frames":
        anyio.run(frames_once, key)
    elif cmd == "finish":
        finish(key)
