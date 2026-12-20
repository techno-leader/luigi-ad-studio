"""Execution policy and the data boundary (B2.4).

    local_only        nothing leaves the device during a job; a step that cannot run locally pauses and says why
    local_preferred   local first; hosted only where this machine has no local path, after a yes (the default, D2)
    fastest           whichever qualified backend is fastest here, local or hosted, inside the budget

The policy is set per workspace (`execution_policy` in luigi.json), may be overridden per project
(`policy.execution` in the project document) and is pinned on each job when it starts, so a later change never alters
a running job.

Editorial reasoning is separate (D3): local editing does not imply local reasoning. What the agent's reasoning
(Claude) may see is `reasoning_rule(policy)`: under Local only, text (brief, transcript, analysis summaries) and small
labelled thumbnails up to 384 px; full frames and media never. Every share is written to the egress table.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..project.ids import new_id

POLICIES = ("local_only", "local_preferred", "fastest")
DEFAULT = "local_preferred"  # Decision D2
LABELS = {"local_only": "Local only", "local_preferred": "Local preferred", "fastest": "Fastest within budget"}
THUMB_PX = {"local_only": 384, "local_preferred": 384, "fastest": 768}


class PolicyError(ValueError):
    pass


def check(p: str) -> str:
    if p not in POLICIES:
        raise PolicyError(f"execution policy must be one of {', '.join(POLICIES)} (got {p!r})")
    return p


def workspace_default(root: Path) -> str:
    try:
        cfg = json.loads((Path(root) / "luigi.json").read_text(encoding="utf-8"))
        return check(cfg.get("execution_policy") or DEFAULT)
    except (OSError, ValueError):
        return DEFAULT


def set_workspace_default(root: Path, p: str) -> None:
    f = Path(root) / "luigi.json"
    try:
        cfg = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg["execution_policy"] = check(p)
    f.write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def resolve(root: Path, doc: dict | None, options: dict | None) -> str:
    """The policy a job runs under: its own pin, else the project's, else the workspace's."""
    o = (options or {}).get("execution_policy")
    if o:
        return check(o)
    d = ((doc or {}).get("policy") or {}).get("execution")
    if d:
        return check(d)
    return workspace_default(root)


def reasoning_rule(p: str) -> dict:
    """What editorial reasoning may be shown under this policy."""
    check(p)
    return {"text": True, "thumbnails": True, "thumbnail_max_px": THUMB_PX[p], "full_frames": p == "fastest", "media": False,
            "note": "text and small labelled thumbnails only; full frames and media stay on this device" if p != "fastest"
            else "text, thumbnails and analysis frames; source media stays on this device"}


def thumbnail(src: Path, dst: Path, label: str, policy: str) -> Path:
    """A labelled thumbnail within the policy's size limit (for the agent's reasoning)."""
    from PIL import Image, ImageDraw

    px = THUMB_PX[check(policy)]
    im = Image.open(src).convert("RGB")
    im.thumbnail((px, px))
    d = ImageDraw.Draw(im)
    h = max(12, im.height // 14)
    d.rectangle([0, im.height - h, im.width, im.height], fill=(0, 0, 0))
    d.text((4, im.height - h + 1), label[:60], fill=(255, 255, 255))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=80)
    return dst


def record(store, host: str, what: str, kind: str, nbytes: int, policy: str, reason: str, job: str | None = None, stage: str | None = None,
           capability: str | None = None) -> str:
    """Write one egress row: something left (or was shown off) the device."""
    eid = new_id("egr")
    with store.tx() as db:
        db.execute("INSERT INTO egress (id, job, stage, capability, host, what, kind, bytes, policy, reason, t) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (eid, job, stage, capability, host, what, kind, int(nbytes), policy, reason, time.time()))
    return eid


def share_for_reasoning(store, job: str | None, what: str, kind: str, nbytes: int, policy: str, px: int | None = None) -> str:
    """The B4 tool layer calls this before it hands material to Claude for editorial reasoning. Refuses what D3 forbids."""
    rule = reasoning_rule(policy)
    if kind == "media" or (kind == "frame" and not rule["full_frames"]):
        raise PolicyError(f"{LABELS[policy]}: {kind} may not be shown to editorial reasoning ({rule['note']})")
    if kind == "thumbnail" and px and px > rule["thumbnail_max_px"]:
        raise PolicyError(f"{LABELS[policy]}: thumbnails are limited to {rule['thumbnail_max_px']} px (got {px})")
    return record(store, "claude (editorial reasoning)", what, kind, nbytes, policy, "editorial reasoning", job=job)


def egress(store, job: str) -> list[dict]:
    return [dict(r) for r in store.q("SELECT host, what, kind, bytes, policy, reason, stage, capability, t FROM egress WHERE job=? ORDER BY t", (job,))]


def egress_summary(rows: list[dict]) -> str:
    if not rows:
        return "Nothing left this device."
    by: dict[str, int] = {}
    for r in rows:
        by[r["host"]] = by.get(r["host"], 0) + int(r["bytes"] or 0)
    return "Left this device: " + "; ".join(f"{h} ({n / 1e6:.1f} MB)" for h, n in by.items())


def stricter(a: str, b: str) -> str:
    """The tighter of two policies (local_only < local_preferred < fastest)."""
    order = {p: i for i, p in enumerate(POLICIES)}
    return a if order[check(a)] <= order[check(b)] else b
