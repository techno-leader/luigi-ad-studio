"""B6.5 demo: a seed job whose brief asks for the plan first, taken to the point where the plan waits for the person.

The harness plays the person for the ingest approval only, and says so. It does not approve the plan: that is done by
hand in `luigi review` (the Plan view), which is the point of the demo. Seed jobs only (the B6 seed list).

    LUIGI_CACHE=<local folder> python scripts/b65_demo.py --ws <workspace> --media <folder of seed footage> --job ava
    luigi -w <workspace> review b65_ava
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["PYTHONPATH"] = str(ROOT)

import b6_seed_runs as seed  # noqa: E402

from luigi.agent import Api, Scope  # noqa: E402
from luigi.editor import auto  # noqa: E402
from luigi.project import Store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--job", default="ava", choices=sorted(seed.JOBS))
    ap.add_argument("--ask", default=" Show me the plan first.", help="added to the brief so the plan waits; empty for a job that goes straight to a cut")
    args = ap.parse_args()
    cfg = seed.JOBS[args.job]
    assert cfg["eval"] not in seed.HELD_OUT
    slug = f"b65_{args.job}"
    store = Store(Path(args.ws))
    media = Path(args.media) / cfg["folder"]
    person = Api(store, Scope(projects={slug}, media_roots=[media]), client="b65-harness", actor_kind="human")
    acts: list = []
    if not any(p["slug"] == slug for p in store.projects()):
        brief = {**cfg["brief"], "text": cfg["brief"]["text"] + args.ask}
        assert person.call("create_project", {"slug": slug, "name": cfg["eval"], "brief": brief})["ok"]
        files = [{"path": str(media), "licence": "asset:client-footage"}]
        r = person.call("ingest_assets", {"project": slug, "files": files})
        if not r["ok"] and r["error"]["code"] == "approval_required":
            seed.grant_pending(store, slug, acts)
            r = person.call("ingest_assets", {"project": slug, "files": files})
        assert r["ok"], r
        st = seed.wait_job(person, r["data"]["job"])
        assert st["state"] == "completed", st
    api = auto.api_for(store, slug, [media])
    res = auto.Auto(api, slug, wait=seed.wait_job).run()
    for q in res.get("questions") or []:
        choice = cfg["answers"].get(q["topic"])
        if choice in q["options"]:
            from luigi.editor import loop
            loop.answer(store, q["id"], choice, seed.PERSON, "b65-harness")
            res = auto.Auto(api, slug, wait=seed.wait_job).run()
    print(json.dumps({k: res.get(k) for k in ("project", "state", "blocked_on", "plan", "because", "message")}, indent=1, default=str))
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
