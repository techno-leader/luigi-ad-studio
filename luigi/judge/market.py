"""Market benchmark: can a judge pick, before or just after launch, the media assets that went on to spend $3K a day?

    from luigi.judge import market
    report = market.run("evals/market")

evals/market/assets.csv holds one row per media asset (warehouse, Meta, first spend 2025-01-01..2026-08-31, >= $100).
Two arms, both scored only on information available at decision time:
- early: a logistic score on the first 3 days of delivery, fitted on 2025 launches, tested on 2026 launches
- prelaunch: k-NN over hawk attributes (Ad Similarity Lab corpus) of assets launched strictly earlier
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

WIN_PEAK = 3000.0
SECOND_PEAK = 1000.0
ROAS_FLOOR = 1.6
CENSOR_BEFORE = "2025-01-08"
SPLIT = "2026-01-01"
HAND_WEIGHTS = {"visual_format": 30, "hook_tactic": 20, "mechanic": 12, "awareness_stage": 10, "enhancer_ids": 10,
                "psychological_trigger": 8, "cta": 5, "voice_pattern": 5}
AWARENESS = ["Unaware", "Problem-Aware", "Solution-Aware", "Product-Aware", "Most-Aware"]
TAU, K, PRIOR_N = 65.0, 12, 2.0


def load_assets(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d = {k: r[k] for k in ("media_key", "kind", "first_day")}
            for k, v in r.items():
                if k not in d and k not in ("last_day", "peak_date"):
                    d[k] = float(v or 0)
            d["life_roas"] = d["life_revenue"] / d["life_spend"] if d["life_spend"] else 0.0
            rows.append(d)
    return rows


# ------------------------------------------------------------------ metrics
def auc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recall_at(scores, labels, frac: float) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if not y.any():
        return float("nan")
    k = max(1, int(round(frac * len(s))))
    top = np.argsort(-s, kind="mergesort")[:k]
    return float(y[top].sum() / y.sum())


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summary(scores, labels) -> dict:
    y = np.asarray(labels, bool)
    return {"n": int(len(y)), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 4) if len(y) else None,
            "auc": round(auc(scores, labels), 3), "recall_top5": round(recall_at(scores, labels, 0.05), 3),
            "recall_top10": round(recall_at(scores, labels, 0.10), 3),
            "recall_top30": round(recall_at(scores, labels, 0.30), 3)}


# ------------------------------------------------------------------ early arm
def early_features(r: dict) -> list[float]:
    sp, rv, im, oc = r["d3_spend"], r["d3_revenue"], r["d3_impressions"], r["d3_outbound_clicks"]
    roas = (rv + ROAS_FLOOR * 50) / (sp + 50)
    ctr = 100 * (oc + 1) / (im + 100)
    return [math.log1p(sp), roas, ctr, float(r["kind"] == "video"), float(r["kind"] == "gif")]


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 3000, lr: float = 0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    pos_w = (len(y) - y.sum()) / max(1, y.sum())
    sw = np.where(y, pos_w, 1.0)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = sw * (p - y)
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return lambda Xn: ((Xn - mu) / sd) @ w + b, dict(zip(["log_d3_spend", "d3_roas", "d3_ctr", "is_video", "is_gif"],
                                                         np.round(w, 3).tolist(), strict=True))


def early_arm(rows: list[dict]) -> dict:
    rows = [r for r in rows if r["first_day"] >= CENSOR_BEFORE]
    train = [r for r in rows if r["first_day"] < SPLIT]
    test = [r for r in rows if r["first_day"] >= SPLIT]
    out = {"train_n": len(train), "test_n": len(test), "split": SPLIT}
    for name, label in (("peak_3k", lambda r: r["peak_day_spend"] >= WIN_PEAK),
                        ("peak_3k_roas_floor", lambda r: r["peak_day_spend"] >= WIN_PEAK and r["life_roas"] >= ROAS_FLOOR),
                        ("peak_1k", lambda r: r["peak_day_spend"] >= SECOND_PEAK)):
        Xtr = np.array([early_features(r) for r in train])
        ytr = np.array([label(r) for r in train], bool)
        Xte = np.array([early_features(r) for r in test])
        yte = np.array([label(r) for r in test], bool)
        score, weights = fit_logistic(Xtr, ytr)
        s = score(Xte)
        res = {"weights": weights, "test": summary(s, yte),
               "baseline_d3_spend": summary(Xte[:, 0], yte)}
        for kind in ("video", "image", "gif"):
            m = np.array([r["kind"] == kind for r in test])
            if yte[m].any():
                res[f"test_{kind}"] = summary(s[m], yte[m])
        cut = np.quantile(s, 0.7)
        res["kill_bottom_70pct"] = {"winners_killed": int((yte & (s < cut)).sum()), "winners": int(yte.sum()),
                                    "assets_kept": int((s >= cut).sum())}
        out[name] = res
    return out


# ------------------------------------------------------------------ prelaunch arm
def field_sim(field: str, a, b, fam_of: dict) -> float | None:
    if field == "enhancer_ids":
        if not isinstance(a, list) or not isinstance(b, list):
            return None
        sa, sb = set(a), set(b)
        if not sa and not sb:
            return 1.0
        return len(sa & sb) / len(sa | sb) if sa and sb else 0.0
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return None
    if a == b:
        return 1.0
    if field == "visual_format" and a in fam_of and fam_of.get(a) == fam_of.get(b):
        return 0.5
    if field == "awareness_stage" and a in AWARENESS and b in AWARENESS and abs(AWARENESS.index(a) - AWARENESS.index(b)) == 1:
        return 0.5
    return 0.0


def similarity(a: dict, b: dict, fam_of: dict) -> float:
    num = den = 0.0
    for f, w in HAND_WEIGHTS.items():
        s = field_sim(f, a.get(f), b.get(f), fam_of)
        if s is not None:
            num += w * s
            den += w
    return 100 * num / den if den else 0.0


def prelaunch_arm(rows: list[dict], attrs: list[dict], families: dict) -> dict:
    fam_of = {fmt: fam for fam, fmts in families.items() if not fam.startswith("_") for fmt in fmts}
    by_key = {r["media_key"]: r for r in rows}
    pool = [dict(a, **by_key[a["media_key"]]) for a in attrs if a["media_key"] in by_key]
    out = {"pool": len(pool)}
    for name, thr in (("peak_3k", WIN_PEAK), ("peak_1k", SECOND_PEAK)):
        scores, labels, peaks = [], [], []
        for s in pool:
            if s["first_day"] < CENSOR_BEFORE:
                continue
            earlier = [o for o in pool if o["product"] == s["product"] and o["first_day"] < s["first_day"]]
            if len(earlier) < 30:
                continue
            p0 = float(np.mean([o["peak_day_spend"] >= thr for o in earlier]))
            sims = sorted(((similarity(s, o, fam_of), o) for o in earlier), key=lambda t: -t[0])
            nb = [(w, o) for w, o in sims[:K] if w >= TAU]
            wsum = sum(w for w, _ in nb) / 100
            hits = sum(w / 100 * (o["peak_day_spend"] >= thr) for w, o in nb)
            scores.append((hits + PRIOR_N * p0) / (wsum + PRIOR_N))
            labels.append(s["peak_day_spend"] >= thr)
            peaks.append(s["peak_day_spend"])
        res = summary(scores, labels)
        res["spearman_vs_peak"] = round(spearman(scores, peaks), 3)
        out[name] = res
    return out


def run(market_dir: str | Path) -> dict:
    d = Path(market_dir)
    rows = load_assets(d / "assets.csv")
    base = {}
    for kind in ("video", "image", "gif", "all"):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        wins = [r for r in sub if r["peak_day_spend"] >= WIN_PEAK]
        rest = [r for r in sub if r["peak_day_spend"] < WIN_PEAK and r["life_spend"] >= 500]
        roas = lambda rs: round(sum(r["life_revenue"] for r in rs) / max(1e-9, sum(r["life_spend"] for r in rs)), 2)
        base[kind] = {"assets": len(sub), "peak_3k": len(wins), "rate": round(len(wins) / max(1, len(sub)), 4),
                      "roas_3k": roas(wins), "roas_rest_500": roas(rest),
                      "launches_for_90pct": math.ceil(math.log(0.1) / math.log(1 - len(wins) / len(sub)))
                      if wins else None}
    report = {"base_rates": base, "early": early_arm(rows)}
    attrs_path = d / "attributes.jsonl"
    if attrs_path.is_file():
        attrs = [json.loads(line) for line in attrs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        families = json.loads((d / "format_families.json").read_text(encoding="utf-8"))
        report["prelaunch"] = prelaunch_arm(rows, attrs, families)
    return report
