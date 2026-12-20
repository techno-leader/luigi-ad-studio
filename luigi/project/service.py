"""The change service (B1 design section 4): atomic batches against an expected revision, readable diffs, undo as a new
revision, stale writes rejected with context, protected constraints enforced.

Every interface (CLI now; the MCP server in B4 and the review app in B5 later) calls these functions.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

from .diff import changes, describe, violations
from .ids import new_id
from .ops import ACTOR_KINDS, OpError, apply_one
from .schema import ProjectInvalid, doc_sha, new_document, recompute, validate
from .store import Store, now


class Conflict(RuntimeError):
    """A write against a revision that is no longer the head. Nothing was applied; `info` says what changed since."""

    def __init__(self, info: dict):
        self.info = info
        super().__init__(f"stale write: expected revision {info['expected']}, the project is at {info['head']} "
                         f"({len(info['since'])} change batch(es) since); re-read and resubmit")


@dataclass
class Opened:
    id: str
    slug: str
    revision: int
    head: int
    sha256: str
    doc: dict

    def summary(self) -> dict:
        d = self.doc
        return {"project": self.id, "slug": self.slug, "name": d["name"], "revision": self.revision, "head": self.head, "sha256": self.sha256,
                "rate": d["sequence"]["rate"], "duration_frames": d["sequence"]["duration"],
                "aspects": [x["aspect"] for x in d["deliverables"]], "assets": len(d["assets"]), "items": len(d["items"]),
                "captions": len(d["captions"]), "titles": len(d["titles"]), "constraints": len(d["constraints"])}


def check_actor(actor) -> dict:
    if isinstance(actor, str):
        actor = {"kind": actor}
    if not isinstance(actor, dict) or actor.get("kind") not in ACTOR_KINDS:
        raise OpError(f"actor is {{kind, name}} with kind one of {', '.join(ACTOR_KINDS)}")
    return {"kind": actor["kind"], "name": str(actor.get("name") or "")}


def _ids_in(ops: list[dict]) -> set[str]:
    out = set()
    for op in ops:
        for k in ("id", "item", "asset"):
            if isinstance(op.get(k), str):
                out.add(op[k])
        out.update(x for x in op.get("ids", []) if isinstance(x, str))
    return out


class Service:
    def __init__(self, store: Store):
        self.store = store

    # ---------------- reading
    def create(self, slug: str, name: str | None = None, rate="30/1", brand: str = "", aspects=("9:16",), doc: dict | None = None) -> Opened:
        p = self.store.create_project(slug, doc or new_document(name or slug, rate=rate, brand=brand, aspects=aspects))
        return self.open(p["id"])

    def open(self, ref: str, rev: int | None = None) -> Opened:
        p = self.store.project(ref)
        r = self.store.revision(p["id"], rev)
        return Opened(p["id"], p["slug"], r["rev"], p["head"], r["sha256"], r["doc"])

    def history(self, ref: str, since: int = 0) -> list[dict]:
        p = self.store.project(ref)
        return [{k: b[k] for k in ("id", "base_rev", "new_rev", "diff", "reason", "actor", "undo_of", "created", "affected")}
                for b in self.store.batches(p["id"], since)]

    # ---------------- writing
    def preview(self, ref: str, ops: list[dict], actor="cli", rev: int | None = None) -> dict:
        """Apply a batch to a copy and report the diff and problems without writing anything."""
        o = self.open(ref, rev)
        try:
            work, _, diff, affected = self._run(o.doc, copy.deepcopy(ops), check_actor(actor))
            return {"ok": True, "diff": diff, "affected": affected, "sha256": doc_sha(work)}
        except (OpError, ProjectInvalid) as e:
            return {"ok": False, "problems": e.problems}

    def _run(self, doc: dict, ops: list[dict], actor: dict) -> tuple[dict, list, list, list]:
        if not isinstance(ops, list) or not ops:
            raise OpError("a change batch is a non-empty list of operations")
        work = copy.deepcopy(doc)
        chunks, diff, affected, problems = [], [], [], []
        for op in ops:
            before = copy.deepcopy(work)
            inv = apply_one(work, op, actor)
            chg = changes(before, work)
            problems += violations(before, op["op"], chg)
            diff += describe(before, work, chg, getattr(self.store, "root", None))   # the workspace's brand packs
            affected += [oid for _, oid, _, _ in chg if oid not in affected]
            chunks.append(inv)
        recompute(work)
        problems += validate(work)
        if problems:
            raise OpError(problems)
        inverse = [o for chunk in reversed(chunks) for o in chunk]
        return work, inverse, diff, affected

    def apply(self, ref: str, expected: int, ops: list[dict], actor="cli", reason: str = "", undo_of: str | None = None) -> dict:
        """Apply a batch atomically against `expected` (the head revision the caller read). Returns the new revision, its
        hash, the batch id and the diff; raises Conflict for a stale write and OpError (with every problem) otherwise."""
        actor = check_actor(actor)
        ops = copy.deepcopy(ops)
        pid = self.store.project(ref)["id"]
        with self.store.tx() as db:
            head = self.store.project(pid)["head"]
            if int(expected) != head:
                raise Conflict(self._conflict_info(pid, int(expected), head, ops))
            doc = self.store.revision(pid, head)["doc"]
            work, inverse, diff, affected = self._run(doc, ops, actor)
            bid = new_id("bat")
            rev, sha = self.store.write_revision(db, pid, head, work, bid)
            self.store.insert_batch(db, {"id": bid, "project": pid, "base_rev": head, "new_rev": rev, "ops": ops, "inverse": inverse,
                                         "affected": affected, "diff": diff, "reason": reason, "actor": actor, "undo_of": undo_of, "created": now()})
        return {"project": pid, "revision": rev, "sha256": sha, "batch": bid, "diff": diff, "affected": affected}

    def undo(self, ref: str, batch_id: str, expected: int, actor="cli", reason: str = "") -> dict:
        """Undo a batch by applying its inverse as a new revision (history is never rewritten). Refused when a later batch
        touched the same ids, or the batch was already undone."""
        b = self.store.batch(batch_id)
        pid = self.store.project(ref)["id"]
        if b["project"] != pid:
            raise OpError(f"batch {batch_id} belongs to another project")
        later = self.store.batches(pid, b["new_rev"])
        if any(x.get("undo_of") == batch_id for x in later):
            raise OpError(f"batch {batch_id} is already undone")
        blocking = [x for x in later if set(x["affected"]) & set(b["affected"])]
        if blocking:
            raise Conflict({"expected": int(expected), "head": self.store.project(pid)["head"], "error": "later changes touch the same objects",
                            "since": [{k: x[k] for k in ("id", "new_rev", "diff", "actor", "reason")} for x in blocking], "current": {}})
        return self.apply(pid, expected, b["inverse"], actor, reason or f"undo {batch_id}", undo_of=batch_id)

    def _conflict_info(self, pid: str, expected: int, head: int, ops: list[dict]) -> dict:
        doc = self.store.revision(pid, head)["doc"]
        cur = {}
        for oid in _ids_in(ops):
            for coll in ("assets", "items", "captions", "titles", "motion", "constraints"):
                if oid in doc.get(coll, {}):
                    cur[oid] = doc[coll][oid]
        return {"error": "stale", "expected": expected, "head": head, "sha256": doc_sha(doc),
                "since": [{k: x[k] for k in ("id", "new_rev", "diff", "actor", "reason")} for x in self.store.batches(pid, expected)],
                "current": cur}
