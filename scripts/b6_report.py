"""Turn the B6 seed-run results (scripts/b6_seed_runs.py) into the tables of docs/B6_ACCEPTANCE.md.

    python scripts/b6_report.py [~/Claude\\ code/luigi_b6_work/report/seed_summary.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Claude code" / "luigi_b6_work" / "report" / "seed_summary.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    rows = d["jobs"]
    print("| Seed job | Outcome | Cut | Lines, cutaways | Questions | Person's actions | Waiting: analysis, edit run (of which render) | Repair passes | Critic first, last (hard/soft/taste) | Render ready | Hard requirement failures |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        w = r.get("waiting") or {}
        c = r.get("critic") or {}
        cc = lambda x: "none" if not x else f"{x['hard']}/{x['soft']}/{x['taste']}"  # noqa: E731
        pa = r.get("person_actions") or {}
        out = {"ready_for_review": "cut waiting in review", "escalated": "cut waiting in review, with things for the person", "waiting_decision": "stopped to ask a question",
               "stopped": "stopped"}.get(r.get("state"), r.get("state"))
        ready = "; ".join("yes" if x["ready"] else "no" for x in r.get("renders") or []) or "no render"
        print(f"| {r['job']} | {out} | {r.get('cut_seconds', 0):.1f} s | {r.get('lines', 0)}, {r.get('cutaways', 0)} | "
              f"{'; '.join(q['topic'] + (' (answered)' if q.get('answer') else ' (open)') for q in r.get('questions') or []) or 'none'} | "
              f"{pa.get('approvals', 0)} approval(s), {pa.get('answers', 0)} answer(s) | {w.get('ingest_and_analysis_s', 0):.0f} s, {w.get('edit_run_s', 0):.0f} s "
              f"({sum(w.get('renders_s') or []):.0f} s) | {r.get('repair_passes') or 0} | {cc(c.get('first'))}, {cc(c.get('last'))} | {ready} | "
              f"{'; '.join(r.get('hard_requirement_failures') or []) or 'none'} |")
    print()
    print(json.dumps(d["summary"], indent=1))
    print()
    for r in rows:
        if (r.get("critic") or {}).get("unresolved"):
            print(f"- {r['job']}: " + "; ".join(f"{u['severity']}: {u['message']}" for u in r["critic"]["unresolved"]))
        if r.get("disk"):
            print(f"- {r['job']} disk: {r['disk']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
