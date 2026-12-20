"""Markdown report for one eval run: `write(out_dir, taste=..., market=...)` -> out_dir/REPORT.md."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from .rules import BY_ID


def _pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.0f}%"


def taste_md(t: dict) -> list[str]:
    c, s = t["coverage"], t["scores"]
    cat = c["categories"]
    L = ["## Taste: does the judge catch what you caught?", "",
         f"{c['notes']} review notes from 11 Video Studio projects plus Sep 2026 chat feedback.", "",
         "| What the note is about | Notes |", "|---|---|",
         f"| A defect a check can catch | {cat.get('defect', 0)} |",
         f"| A judgment call (decision queue) | {cat.get('decision', 0)} |",
         f"| The review tool or process | {cat.get('process', 0)} |", "",
         f"Checkable share of notes about the work: **{_pct(c['checkable_share'])}**.", "",
         "Defects by rule:", "", "| Rule | Notes | Layer |", "|---|---|---|"]
    L += [f"| {r} {BY_ID[r].title} | {n} | {BY_ID[r].layer} |" for r, n in c["defects_by_rule"].items()]
    L += ["", "Decisions by topic: " + ", ".join(f"{k} {v}" for k, v in c["decisions_by_topic"].items()) + ".", ""]
    for layer, title in (("vision", "Vision layer (real rejected and approved boards and frames)"),
                         ("frame", "Frame layer (approved masters plus synthetic defects)")):
        v = s[layer]
        L += [f"### {title}", ""]
        if not v["reject_cases"] and not v["approve_cases"]:
            L += ["Not run in this pass.", ""]
            continue
        L += ["| Measure | Result |", "|---|---|",
              f"| Rejected files caught | {v['caught']} of {v['reject_cases']} ({_pct(v['case_recall'])}) |",
              f"| Flagged reasons matched | {_pct(v['rule_recall'])} |",
              f"| Approved files wrongly flagged | {v['false_alarms']} of {v['approve_cases']} ({_pct(v['false_alarm_rate'])}) |",
              ""]
        if v["missed"]:
            L += ["Missed: " + "; ".join(f"{m['id']} (expected {','.join(m['expect'])}, got "
                                          f"{','.join(m['flagged']) or 'nothing'})" for m in v["missed"]), ""]
        if v["false_alarm_rules"]:
            L += ["False alarms by rule: " + ", ".join(f"{k} {n}" for k, n in v["false_alarm_rules"].items()), ""]
    fr = s["frame"]
    if fr.get("approved_images_checked"):
        L += [f"Frame checks on {fr['approved_images_checked']} approved real images: "
              f"{len(fr['approved_images_flagged'])} flagged {fr['approved_images_flagged'] or ''}".rstrip(), ""]
    if fr.get("real_rejects_caught"):
        L += ["Frame checks also caught real rejected files: " + ", ".join(fr["real_rejects_caught"]) + ".", ""]
    if "vision" in t:
        v = t["vision"]
        L += [f"Vision judge: {v['model']}, {v['calls']} new calls, USD {v['usd_this_run']}.", ""]
        if v.get("not_judged"):
            L += [f"The vision judge did not judge {v['not_judged']} of {v['images']} images; those cases are left out of "
                  f"the vision scores. First error: {v['first_error']}", ""]
    return L


def market_md(m: dict) -> list[str]:
    b = m["base_rates"]
    L = ["## Market: can a judge pick the $3K/day assets?", "",
         "One row per media asset (Meta, first spend 1 Jan 2025 to 31 Aug 2026, at least $100 spent). A win is a peak day "
         "of $3,000 or more, summed over every ad running that asset.", "",
         "| Type | Assets | Peak day >= $3K | Rate | Launches for a 90% chance of one | Meta ROAS of winners vs rest |",
         "|---|---|---|---|---|---|"]
    for k in ("video", "image", "gif", "all"):
        r = b[k]
        L.append(f"| {k} | {r['assets']:,} | {r['peak_3k']} | {100 * r['rate']:.2f}% | {r['launches_for_90pct']} | "
                 f"{r['roas_3k']} vs {r['roas_rest_500']} |")
    e = m["early"]
    L += ["", f"### After launch: the first 3 days (fit on {e['train_n']:,} launches in 2025, tested on {e['test_n']:,} in 2026)",
          "", "| Target | Test winners | AUC | Winners in the top 10% | Winners in the top 30% | Spend-only AUC |",
          "|---|---|---|---|---|---|"]
    for name, title in (("peak_3k", "Peak day >= $3K"), ("peak_3k_roas_floor", "Peak >= $3K and ROAS >= 1.6"),
                        ("peak_1k", "Peak day >= $1K")):
        t = e[name]["test"]
        L.append(f"| {title} | {t['positives']} | {t['auc']} | {_pct(t['recall_top10'])} | {_pct(t['recall_top30'])} | "
                 f"{e[name]['baseline_d3_spend']['auc']} |")
    k = e["peak_3k"]["kill_bottom_70pct"]
    L += ["", f"Pausing the bottom 70% by day-3 score would have stopped {k['winners_killed']} of {k['winners']} "
              f"eventual $3K winners. Score weights (standardised): {e['peak_3k']['weights']}.", ""]
    if "prelaunch" in m:
        p = m["prelaunch"]
        L += ["### Before launch: the creative alone (hawk attributes, k-NN over earlier launches only)", "",
              "| Target | Assets scored | Winners | AUC | Winners in the top 10% | Winners in the top 30% |",
              "|---|---|---|---|---|---|"]
        for name, title in (("peak_3k", "Peak day >= $3K"), ("peak_1k", "Peak day >= $1K")):
            t = p[name]
            L.append(f"| {title} | {t['n']} | {t['positives']} | {t['auc']} | {_pct(t['recall_top10'])} | "
                     f"{_pct(t['recall_top30'])} |")
        L.append("")
    return L


def write(out_dir: str | Path, taste: dict | None = None, market: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = [f"# Luigi eval report, {date.today().isoformat()}", ""]
    if taste:
        L += taste_md(taste)
    if market:
        L += market_md(market)
    p = out / "REPORT.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
