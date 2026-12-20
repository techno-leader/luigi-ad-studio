"""Taste benchmark: does the judge flag what the creative director flagged, and stay quiet on what they approved?

    from luigi.judge import taste
    report = taste.run("evals", vision=True)

evals/taste/notes_labeled.jsonl gives coverage (which share of review notes a check can catch at all).
evals/taste/cases.jsonl gives recall and false alarms on real rejected and approved files, plus synthetic mutations.
"""
from __future__ import annotations

import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ..safety import redact
from . import frame_lint
from .rules import BY_ID
from .vision import VisionJudge

FATAL_STATUS = {401, 402, 403}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def coverage(notes: list[dict]) -> dict:
    cat = Counter()
    by_rule, by_topic, by_layer = Counter(), Counter(), Counter()
    for n in notes:
        lab = n["label"]
        if lab == "process":
            cat["process"] += 1
        elif lab.startswith("decision:"):
            cat["decision"] += 1
            by_topic[lab.split(":", 1)[1]] += 1
        else:
            cat["defect"] += 1
            for r in lab.split(","):
                by_rule[r] += 1
                by_layer[BY_ID[r].layer] += 1
    about_work = cat["defect"] + cat["decision"]
    return {"notes": len(notes), "categories": dict(cat),
            "checkable_share": round(cat["defect"] / about_work, 3) if about_work else None,
            "defects_by_rule": dict(by_rule.most_common()), "defect_rule_hits_by_layer": dict(by_layer),
            "decisions_by_topic": dict(by_topic.most_common())}


def layer_of(case: dict) -> str:
    if not case["expect"]:
        return "vision" if case["kind"] == "image" and case["real"] else "frame"
    layers = {BY_ID[r].layer for r in case["expect"]}
    return "frame" if all("frame" in lyr and "vision" not in lyr for lyr in layers) or not case["real"] else "vision"


def score(results: list[dict]) -> dict:
    out = {}
    for layer in ("vision", "frame"):
        rs = [r for r in results if r["layer"] == layer and r.get("ran")]
        rej = [r for r in rs if r["verdict"] == "reject"]
        app = [r for r in rs if r["verdict"] == "approve"]
        exp = [(r["id"], e) for r in rej for e in r["expect"]]
        hit = [(i, e) for i, e in exp if e in next(r for r in rej if r["id"] == i)["flagged"]]
        caught = [r for r in rej if set(r["expect"]) & set(r["flagged"])]
        alarms = [r for r in app if r["flagged"]]
        out[layer] = {
            "reject_cases": len(rej), "caught": len(caught),
            "case_recall": round(len(caught) / len(rej), 3) if rej else None,
            "rule_recall": round(len(hit) / len(exp), 3) if exp else None,
            "approve_cases": len(app), "false_alarms": len(alarms),
            "false_alarm_rate": round(len(alarms) / len(app), 3) if app else None,
            "false_alarm_rules": dict(Counter(f for r in alarms for f in r["flagged"]).most_common()),
            "missed": [{"id": r["id"], "expect": r["expect"], "flagged": r["flagged"]} for r in rej if r not in caught],
        }
    imgs = [r for r in results if r["verdict"] == "approve" and r["kind"] == "image" and r["real"]]
    noisy = [r["id"] for r in imgs if any(f["layer"] == "frame" for f in r["findings"])]
    out["frame"]["approved_images_checked"] = len(imgs)
    out["frame"]["approved_images_flagged"] = noisy
    out["frame"]["real_rejects_caught"] = [r["id"] for r in results if r["verdict"] == "reject" and r["real"] and any(
        f["layer"] == "frame" and f["rule"] in r["expect"] for f in r["findings"])]
    return out


def run(evals_dir: str | Path, root: str | Path | None = None, vision: bool = False, judge: VisionJudge | None = None,
        cache_dir: str | Path | None = None, only: list[str] | None = None, provider: str = "grok",
        env_file: Path | None = None, workers: int = 6, log=print) -> dict:
    ev = Path(evals_dir)
    root = Path(root) if root else ev.resolve().parents[1]
    notes = load_jsonl(ev / "taste" / "notes_labeled.jsonl")
    cases = [c for c in load_jsonl(ev / "taste" / "cases.jsonl") if not only or c["id"] in only]
    products = json.loads((ev / "taste" / "products.json").read_text(encoding="utf-8"))
    if vision and judge is None:
        from ..pipeline import default_cache_root
        judge = VisionJudge(cache_dir or default_cache_root() / "judge", provider=provider, env_file=env_file, log=log)
    seen: dict[str, list | None] = {}
    errors: dict[str, str] = {}
    if vision:
        imgs = [c for c in cases if c["kind"] == "image"]
        stop = threading.Event()

        def look(c: dict) -> list | None:
            if stop.is_set():
                return None
            prod = products.get(c.get("product") or "", {})
            try:
                return judge.check(root / c["path"], refs=[root / r for r in prod.get("refs", [])],
                                   product=prod.get("describe", ""))
            except Exception as e:
                if (getattr(e, "status", None) or getattr(e, "status_code", None)) in FATAL_STATUS:
                    stop.set()
                errors[c["id"]] = redact(str(e))[:300]
                return None
        _ = judge.client
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(look, c): c["id"] for c in imgs}
            for i, fut in enumerate(as_completed(futs), 1):
                seen[futs[fut]] = fut.result()
                log(f"vision {i}/{len(imgs)} {futs[fut]}{' (not judged)' if seen[futs[fut]] is None else ''}")
        if errors:
            log(f"vision stopped or failed on {len(errors)} image(s): {next(iter(errors.values()))}")
    results = []
    for c in cases:
        p = root / c["path"]
        layer = layer_of(c)
        findings, ran = [], True
        if c["kind"] == "video":
            findings += frame_lint.lint_video(p)
        else:
            findings += frame_lint.lint_image(p)
            if vision and seen.get(c["id"]) is not None:
                findings += seen[c["id"]]
            elif layer == "vision":
                ran = False
        flagged = sorted({f.rule for f in findings})
        results.append({**c, "layer": layer, "ran": ran, "flagged": flagged, "findings": [f.as_dict() for f in findings]})
        mark = "ok " if (c["verdict"] == "reject") == bool(set(c["expect"]) & set(flagged)) and \
            (c["verdict"] == "reject" or not flagged) else "X  "
        log(f"{mark if ran else '-- '}{c['id']:<22} {c['verdict']:<8} expect {','.join(c['expect']) or '-':<12} "
            f"flagged {','.join(flagged) or '-'}")
    report = {"coverage": coverage(notes), "scores": score(results), "cases": results}
    if judge is not None:
        report["vision"] = {"provider": judge.provider, "model": judge.model, "effort": judge.effort,
                            "calls": judge.calls, "usd_this_run": round(judge.spent, 4),
                            "images": sum(c["kind"] == "image" for c in cases),
                            "not_judged": sum(1 for v in seen.values() if v is None),
                            "first_error": next(iter(errors.values()), None)}
    return report
