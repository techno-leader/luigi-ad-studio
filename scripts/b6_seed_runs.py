"""B6 seed runs (docs/B6_PLAN.md section 8): the built-in editor on the EVAL-00 seed jobs that fit the first format.

For each job, 9:16 only:
1. The harness, playing the person, creates the project from the brief and ingests the sources (real transcript, shot
   and picture/sound analysis on this Mac).
2. The built-in driver (`luigi.editor.auto`, client `luigi-editor`, no model) runs until a person is needed. Every stop
   is recorded: a question, an approval, or the finished change waiting in the review app.
3. The harness, playing the person and saying so, grants each approval (routine scope, default limits) and answers a
   question only when this file states the answer in advance (`answers`); a question with no stated answer ends the
   run as "waiting for a person", which is a correct outcome, not a failure.
4. What is recorded per job: wall-clock waiting by stage, render time, engine spend, the person's actions (approvals,
   answers), the critic's defects before and after repair, repair passes, hard-requirement failures at the end, and
   the state of the cut. Nothing here accepts a change: acceptance is a person's, in `luigi review`.

The held-out jobs are not in this file and must not be added before the held-out run is called.

    python scripts/b6_seed_runs.py --jobs pia,mara            # or --jobs all
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)  # the job worker this starts must run this checkout's code

from luigi.agent import Api, Scope, approvals  # noqa: E402
from luigi.agent.cli import ROUTINE_JOBS, ROUTINE_OPS  # noqa: E402
from luigi.editor import auto, loop  # noqa: E402
from luigi.jobs.store import FINAL  # noqa: E402
from luigi.project import Store  # noqa: E402

WORK = Path.home() / "Claude code" / "luigi_b6_work"
HELD_OUT = {"tess_hale_mirasadi", "cora_cc_cream", "verdius_desire_ai",          # held out on 30 Nov 2026
            "rae_quinn", "sadie_cole", "dana_kline", "mila_cruz", "remi_rios",   # the pilot's five (2 Dec 2026)
            "bea_reed", "sadie_marsh"}                                        # and its two backups
PERSON = "human:harness-playing-the-person"


def load_jobs_file(path: str, called: bool) -> None:
    """The pilot's jobs ({key: {eval, folder, brief, answers}}) in place of the seed list. They are held out, so this is
    refused until the coordinator has called the held-out run and says so with --held-out-run-called."""
    if not called:
        raise SystemExit("held-out jobs run only after the coordinator calls the held-out run: pass --held-out-run-called then, and not before")
    JOBS.clear()
    JOBS.update(json.loads(Path(path).read_text(encoding="utf-8")))
    HELD_OUT.clear()                                   # these ARE the held-out jobs, run once, on frozen rules

# Briefs are written from the EVAL-00 picker's job titles; nothing here was tuned on the footage's content.
JOBS = {
    "pia": {"eval": "pia_clarava_script", "folder": "pia",
            "brief": {"text": "Pia Berg, 9:16 creator ad for NOVA Clarava body lotion and the Barrier Booster duo. Talking head with b-roll, 30 to 45 seconds, honest and warm.",
                      "audience": "women 45+ with dry skin", "offer": "Clarava body lotion and Barrier Booster", "policy": "nova"},
            "answers": {"lead_product": "Clarava body lotion"}},          # the job's own name: pia_clarava_script
    "mara": {"eval": "mara_solaaya_over45", "folder": "mara",
               "brief": {"text": "Mara Tate, 9:16 talking-head creator ad for Vyora Solaaya, for women over 45. 30 to 45 seconds, honest.",
                         "audience": "women over 45", "offer": "Solaaya Black Lentil Body Booster", "policy": "nova"}, "answers": {}},
    "ava": {"eval": "ava_gy_serum", "folder": "ava",
                "brief": {"text": "Ava Stone, 9:16 UGC creator ad for Silver Days Serum. 30 to 45 seconds, warm.",
                          "audience": "women 50+", "offer": "Silver Days Serum", "policy": "nova"}, "answers": {}},
    "ivy_rose": {"eval": "ivy_rose_serolia", "folder": "ivy_rose",
                  "brief": {"text": "Ivy Rose Fox, 9:16 creator ad for Serolia eye cream and Solaaya body oil. 30 to 45 seconds.",
                            "audience": "women 40+", "offer": "Serolia eye cream and Solaaya body oil", "policy": "nova"}, "answers": {}},
    "kara": {"eval": "kara_clarava_4k", "folder": "kara",
               "brief": {"text": "Kara Pine, 9:16 creator ad for Clarava body lotion with 4K b-roll. 30 to 45 seconds, warm.",
                         "audience": "women 40+ with dry skin", "offer": "Clarava body lotion", "policy": "nova"}, "answers": {}},
}
NOT_IN_FORMAT = {"nova_sep26_neckmask": "studio texture plates, no speaker", "amber_recipe_howto": "product shots for a how-to, no spoken steps",
                 "own_words_chorus": "multi-creator montage", "amber_libido_montage": "music-led montage, no speech"}


def wait_job(api: Api, jid: str, timeout_s: float = 3600.0) -> dict:
    while True:
        st = api.jobs.status(jid)
        if st["state"] in FINAL or st["state"] == "waiting_for_input" or st["elapsed_s"] > timeout_s:
            return st
        time.sleep(3)


def grant_pending(store: Store, slug: str, log: list) -> int:
    n = 0
    pid = store.project(slug)["id"]
    for a in approvals.listing(store, status="pending"):
        if a["project"] != pid:
            continue
        approvals.grant(store, a["id"], PERSON, "b6-harness", extra_ops=[*ROUTINE_OPS, "constraint.add"], extra_jobs=ROUTINE_JOBS)
        log.append({"t": time.time(), "person": "approved", "request": a["id"], "summary": a["summary"][:160]})
        n += 1
    return n


CACHE = Path.home() / "Library" / "Caches" / "luigi" / "edit" / "deliver"


def _gb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 2) if p.exists() else 0.0


def prune_cache(before: set[str]) -> dict:
    """The deliver cache has no size cap (about 5 GB a render at 1080p, far more from 4K sources). The finals are copied
    to the project's renders folder, so the entries this job wrote are removed once it has finished."""
    import shutil

    wrote = [d for d in CACHE.iterdir() if d.is_dir() and d.name not in before and not d.name.startswith(".")] if CACHE.is_dir() else []
    gb = round(sum(_gb(d) for d in wrote), 2)
    for d in wrote:
        shutil.rmtree(d, ignore_errors=True)
    return {"deliver_cache_written_gb": gb, "entries_removed": len(wrote), "free_gb_after": round(shutil.disk_usage(Path.home()).free / 1e9, 1)}


def run_job(key: str, ws: Path, media: Path, fresh: bool) -> dict:
    cfg = JOBS[key]
    cache_before = {d.name for d in CACHE.iterdir()} if CACHE.is_dir() else set()
    assert cfg["eval"] not in HELD_OUT
    slug = f"b6_{key}"
    store = Store(ws)
    person = Api(store, Scope(projects={slug}, media_roots=[media / cfg["folder"]]), client="b6-harness", actor_kind="human")
    acts: list[dict] = []
    stages: dict[str, float] = {}
    t_start = time.time()
    out: dict = {"job": cfg["eval"], "project": slug, "driver": "luigi-editor (rule-based, no model)"}
    if not any(p["slug"] == slug for p in store.projects()):
        r = person.call("create_project", {"slug": slug, "name": cfg["eval"], "brief": cfg["brief"]})
        assert r["ok"], r
    elif fresh:
        raise SystemExit(f"{slug} exists in {ws}; use a new --ws for a fresh run")
    p = store.project(slug)
    if not store.q("SELECT 1 FROM evidence WHERE project=? LIMIT 1", (p["id"],)):
        t0 = time.time()
        files = [{"path": str(media / cfg["folder"]), "licence": "asset:client-footage"}]
        r = person.call("ingest_assets", {"project": slug, "files": files})
        if not r["ok"] and r["error"]["code"] == "approval_required":
            grant_pending(store, slug, acts)
            r = person.call("ingest_assets", {"project": slug, "files": files})
        assert r["ok"], r
        st = wait_job(person, r["data"]["job"])
        stages["ingest_and_analysis_s"] = round(time.time() - t0, 1)
        out["ingest"] = {"state": st["state"], "ready": st.get("ready"), "evidence": len((st.get("outputs") or {}).get("evidence") or []),
                         "skipped": (st.get("outputs") or {}).get("skipped")}
        if st["state"] != "completed":
            return {**out, "state": "ingest_failed", "error": st.get("error")}
    api = auto.api_for(store, slug, [media / cfg["folder"]])
    stops, questions, calls, last = [], [], [], None
    t_edit = time.time()
    for _ in range(12):
        res = auto.Auto(api, slug, wait=wait_job).run()
        calls += res["calls"]
        last = res
        stops.append({"t": round(time.time() - t_edit, 1), "blocked_on": res.get("blocked_on"), "state": res.get("state"), "message": res.get("message")})
        if res.get("blocked_on") == "approval":
            if not grant_pending(store, slug, acts):
                break
            continue
        if res.get("blocked_on") == "question":
            answered = False
            for q in res.get("questions") or []:
                questions.append({"topic": q["topic"], "question": q["question"], "options": q["options"]})
                choice = cfg["answers"].get(q["topic"])
                if choice in q["options"]:
                    loop.answer(store, q["id"], choice, PERSON, "b6-harness")
                    acts.append({"t": time.time(), "person": "answered", "topic": q["topic"], "choice": choice})
                    questions[-1]["answer"] = f"{choice} (stated in the harness before the run)"
                    answered = True
            if not answered:
                break
            continue
        break
    stages["edit_run_s"] = round(time.time() - t_edit, 1)
    run = loop.latest(store, p["id"])
    renders = [dict(r) for r in store.q("SELECT id, state, ready, created, updated FROM jobs WHERE project=? AND kind='render' ORDER BY created", (p["id"],))]
    rs = [api.jobs.status(r["id"]) for r in renders]
    inspections = [h for h in (run or {}).get("history", []) if h.get("kind") == "inspect"]
    final = api.call("inspect_revision", {"project": slug}) if run and run.get("proposal") else None
    fin = final["data"] if final and final["ok"] else None
    doc = store.revision(p["id"])["doc"]
    from luigi.project.schema import rate_of

    spend = sum(float(s["usd"] or 0) for r in renders for s in api.jobs.spend(r["id"]))
    hard = [d["message"] for d in (fin or {}).get("defects", []) if d["severity"] == "hard"]
    out.update({
        "state": (run or {}).get("state"), "blocked_on": (last or {}).get("blocked_on"), "message": (last or {}).get("message"),
        "cut_seconds": round(float(rate_of(doc).seconds(doc["sequence"]["duration"])), 2), "revision": store.project(slug)["head"],
        "lines": sum(1 for it in doc["items"].values() if it["track"] == "V1"), "cutaways": sum(1 for it in doc["items"].values() if it["track"] == "V2"),
        "captions": len(doc["captions"]), "titles": [t["text"] for t in doc["titles"].values()], "protected": len(doc["constraints"]),
        "waiting": {**stages, "total_s": round(time.time() - t_start, 1), "renders_s": [round(float(s["elapsed_s"]), 1) for s in rs],
                    "tool_calls": len(calls), "tool_call_s": round(sum(c["s"] for c in calls), 2)},
        "engine_spend_usd": round(spend, 4), "model_spend_usd": 0.0,
        "person_actions": {"approvals": sum(1 for a in acts if a["person"] == "approved"), "answers": sum(1 for a in acts if a["person"] == "answered"),
                           "by": "the harness, playing the person", "log": [{k: v for k, v in a.items() if k != "t"} for a in acts]},
        "questions": questions, "stops": stops,
        "repair_passes": (run or {}).get("counters", {}).get("repair_passes"),
        "critic": {"first": inspections[0]["counts"] if inspections else None, "last": (fin or {}).get("counts"), "inspections": len(inspections),
                   "unresolved": [{"severity": d["severity"], "message": d["message"]} for d in (fin or {}).get("unresolved", [])]},
        "renders": [{"job": r["id"], "state": r["state"], "ready": None if r["ready"] is None else bool(r["ready"])} for r in renders],
        "hard_requirement_failures": hard + [f"render {r['id']} finished not ready" for r in renders[-1:] if r["state"] == "completed" and r["ready"] == 0],
        "master": next((v for k, v in ((rs[-1].get("outputs") or {}).get("masters") or {}).items() if "h264" in k), None) if rs else None,
        "needs_a_person_for": ["accept or reject in luigi review", "remaining finishing effort", "review score"],
        "disk": {"renders_folder_gb": _gb(store.project_dir(slug) / "renders"), **prune_cache(cache_before)},
    })
    store.close()
    return out


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))], 1)


def summarise(rows: list[dict]) -> dict:
    done = [r for r in rows if r.get("state") in ("ready_for_review", "escalated")]
    waits = [r["waiting"]["total_s"] for r in done]
    edit = [r["waiting"]["edit_run_s"] for r in done]
    return {"jobs_run": len(rows), "reached_review": len(done), "waiting_for_a_person_before_a_cut": sum(1 for r in rows if r.get("blocked_on") == "question"),
            "waiting_total_s": {"p50": pct(waits, 0.5), "p95": pct(waits, 0.95)}, "waiting_edit_run_s": {"p50": pct(edit, 0.5), "p95": pct(edit, 0.95)},
            "engine_spend_usd": round(sum(r.get("engine_spend_usd") or 0 for r in rows), 4),
            "person_actions_median": statistics.median([r["person_actions"]["approvals"] + r["person_actions"]["answers"] for r in rows if "person_actions" in r]) if rows else None,
            "jobs_with_hard_failures": sum(1 for r in rows if r.get("hard_requirement_failures")), "denominator": len(rows),
            "accepted_as_is": "not measured: needs a person in luigi review", "remaining_finishing_effort": "not measured: needs a person and the manual baseline",
            "not_in_first_format": NOT_IN_FORMAT}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="pia")
    ap.add_argument("--ws", default=str(WORK / "ws"))
    ap.add_argument("--media", default=str(WORK / "media"))
    ap.add_argument("--out", default=str(WORK / "report"))
    ap.add_argument("--jobs-file", help="a JSON file of jobs to run instead of the seed list: {key: {eval, folder, brief, answers}} (the pilot's held-out jobs)")
    ap.add_argument("--held-out-run-called", action="store_true", help="required with --jobs-file: says the coordinator has called the held-out run and the rules are frozen")
    args = ap.parse_args()
    if args.jobs_file:
        load_jobs_file(args.jobs_file, args.held_out_run_called)
        args.jobs = "all"
    keys = list(JOBS) if args.jobs == "all" else [k.strip() for k in args.jobs.split(",") if k.strip()]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in keys:
        print(f"== {k}", flush=True)
        try:
            row = run_job(k, Path(args.ws), Path(args.media), fresh=False)
        except Exception as e:  # noqa: BLE001 (one job that breaks is reported and stays in the denominator)
            row = {"job": JOBS[k]["eval"], "state": "harness_error", "error": f"{type(e).__name__}: {e}", "hard_requirement_failures": [f"the run broke: {type(e).__name__}"]}
        rows.append(row)
        (outdir / f"{k}.json").write_text(json.dumps(row, indent=1, default=str), encoding="utf-8")
        print(json.dumps({x: row.get(x) for x in ("state", "blocked_on", "cut_seconds", "repair_passes", "hard_requirement_failures")}, default=str), flush=True)
    every = [json.loads(f.read_text()) for f in sorted(outdir.glob("*.json")) if f.stem in JOBS]
    (outdir / "seed_summary.json").write_text(json.dumps({"summary": summarise(every), "jobs": every}, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summarise(every), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
