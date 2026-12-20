"""Portable snapshots (B1.7): one project revision as a folder that moves between machines, never the live database.

    bundle/
      manifest.json   format, project, revision, sha256, engine, every file with path, bytes and sha256, every asset
      project.json    the document at that revision (byte for byte the revision that was hashed)
      history.json    the change batches up to that revision
      media/          the asset files (none with by_reference: then only checksums and original paths travel)
      renders/        optionally one render folder

Import relinks every asset by checksum: the bundled file first, then the original path, then the search folders. The
document is not changed by relinking (where a file sits on this machine lives in the workspace's asset index), so the
imported revision has the same SHA-256 as the exported one. A missing asset, or a file whose name matches but whose
checksum does not, stops the import until the user confirms (accept_missing) or points at the right folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from .. import __version__
from .schema import canonical, doc_sha, validate
from .service import Service

FORMAT = "luigi.bundle/1"


class SnapshotError(RuntimeError):
    def __init__(self, msg: str, report: dict | None = None):
        self.report = report or {}
        super().__init__(msg)


def _copy(src: Path, dst: Path) -> str:
    """Byte copy (never an APFS clone: OneDrive does not upload clones), returning the SHA-256 of what was written."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(src, "rb") as a, open(dst, "wb") as b:
        for chunk in iter(lambda: a.read(1 << 20), b""):
            h.update(chunk)
            b.write(chunk)
    shutil.copystat(src, dst)
    return h.hexdigest()


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._") or "asset"


def export_snapshot(svc: Service, ref: str, dest, rev: int | None = None, by_reference: bool = False, render_job: str | None = None,
                    history: bool = True) -> dict:
    o = svc.open(ref, rev)
    dest = Path(dest).expanduser()
    if dest.exists() and any(dest.iterdir()):
        raise SnapshotError(f"{dest} is not empty; export into a new folder")
    dest.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []

    def add(rel: str, sha: str | None = None) -> None:
        p = dest / rel
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha or _sha(p)})

    (dest / "project.json").write_bytes(canonical(o.doc))
    add("project.json")
    if history:
        (dest / "history.json").write_text(json.dumps([b for b in svc.history(o.id) if b["new_rev"] <= o.revision], indent=1), encoding="utf-8")
        add("history.json")
    assets = {}
    for aid, a in sorted(o.doc["assets"].items()):
        rec = {"name": a.get("name"), "sha256": a["sha256"], "bytes": a.get("bytes"), "original": a.get("original"), "bundled": None}
        if not a.get("placeholder") and not by_reference:
            loc = svc.store.asset_location(o.id, aid)
            base = svc.store.project_dir(o.slug)
            src = Path(loc) if loc else Path(a.get("original") or "")
            if loc and not src.is_absolute():
                src = base / src
            if not src.is_file():
                raise SnapshotError(f"asset {a.get('name', aid)} ({aid}) is missing at {src}; relink it or export --by-reference")
            rel = f"media/{aid}_{_safe_name(a.get('name') or src.name)}"
            sha = _copy(src, dest / rel)
            if sha != a["sha256"]:
                raise SnapshotError(f"asset {a.get('name', aid)} at {src} no longer matches its checksum")
            add(rel, sha)
            rec["bundled"] = rel
        assets[aid] = rec
    if render_job:
        j = svc.store.q1("SELECT outputs FROM jobs WHERE id=? AND project=?", (render_job, o.id))
        out = json.loads(j[0]) if j and j[0] else None
        if not out or not out.get("render_dir"):
            raise SnapshotError(f"job {render_job} has no render for this project")
        rd = Path(out["render_dir"])
        for f in sorted(rd.rglob("*")):
            if f.is_file():
                rel = f"renders/{rd.name}/{f.relative_to(rd).as_posix()}"
                add(rel, _copy(f, dest / rel))
    manifest = {"format": FORMAT, "project": o.id, "slug": o.slug, "name": o.doc["name"], "revision": o.revision, "sha256": o.sha256,
                "engine": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "by_reference": by_reference,
                "assets": assets, "files": files}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {"bundle": str(dest), "revision": o.revision, "sha256": o.sha256, "files": len(files),
            "bytes": sum(f["bytes"] for f in files)}


def _search_index(dirs: list[Path], sizes: set[int]) -> dict[int, list[Path]]:
    """Files under the search folders whose size matches an asset (only those are hashed)."""
    out: dict[int, list[Path]] = {}
    for d in dirs:
        for root, _, names in os.walk(Path(d).expanduser()):
            for n in names:
                p = Path(root) / n
                try:
                    s = p.stat().st_size
                except OSError:
                    continue
                if s in sizes:
                    out.setdefault(s, []).append(p)
    return out


def import_snapshot(svc: Service, bundle, slug: str | None = None, search: list | None = None, accept_missing: bool = False,
                    new_id: bool = False) -> dict:
    bundle = Path(bundle).expanduser()
    m = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format") != FORMAT:
        raise SnapshotError(f"{bundle} is not a Luigi bundle ({m.get('format')!r})")
    bad = [f["path"] for f in m["files"] if not (bundle / f["path"]).is_file() or _sha(bundle / f["path"]) != f["sha256"]]
    if bad:
        raise SnapshotError(f"{len(bad)} bundle file(s) are missing or damaged: {', '.join(bad[:5])}", {"damaged": bad})
    raw = (bundle / "project.json").read_bytes()
    doc = json.loads(raw)
    if doc_sha(doc) != m["sha256"]:
        raise SnapshotError("project.json does not match the revision hash in the manifest")
    problems = validate(doc)
    if problems:
        raise SnapshotError("the bundled project is not valid: " + "; ".join(problems[:3]))
    if new_id:
        from .ids import new_id as nid

        doc["id"] = nid("prj")
    elif svc.store.q1("SELECT 1 FROM projects WHERE id=?", (doc["id"],)):
        raise SnapshotError(f"this workspace already has project {doc['id']}; import into another workspace or pass new_id "
                            f"(the document then gets a new id, so its hash changes)")

    sizes = {int(a["bytes"]) for a in m["assets"].values() if a.get("bytes")}
    index = _search_index([Path(s) for s in search or []], sizes)
    linked, missing, mismatched = {}, [], []
    for aid, a in m["assets"].items():
        if doc["assets"][aid].get("placeholder"):
            continue
        cands = []
        if a.get("bundled"):
            cands.append(("bundle", bundle / a["bundled"]))
        if a.get("original") and Path(a["original"]).is_file():
            cands.append(("original", Path(a["original"])))
        cands += [("search", p) for p in index.get(int(a.get("bytes") or -1), [])]
        hit = next(((how, p) for how, p in cands if _sha(p) == a["sha256"]), None)
        if hit:
            linked[aid] = hit
            continue
        missing.append({"id": aid, "name": a.get("name"), "sha256": a["sha256"]})
        for d in search or []:
            for p in Path(d).expanduser().rglob(a.get("name") or "\0"):
                mismatched.append({"id": aid, "name": a.get("name"), "path": str(p), "why": "same name, different checksum"})
    report = {"linked": {k: {"from": how, "path": str(p)} for k, (how, p) in linked.items()}, "missing": missing, "mismatched": mismatched}
    if (missing or mismatched) and not accept_missing:
        raise SnapshotError(f"{len(missing)} asset(s) could not be found by checksum; point --search at them or pass --accept-missing", report)
    slug = slug or m["slug"]
    o = svc.create(slug, doc=doc)
    base = svc.store.project_dir(slug)
    for aid, (how, p) in linked.items():
        if how == "bundle":
            rel = Path("media") / p.name
            _copy(p, base / rel)
            svc.store.relink(o.id, aid, m["assets"][aid]["sha256"], str(rel))
        else:
            svc.store.relink(o.id, aid, m["assets"][aid]["sha256"], str(p.resolve()))
    for aid in (x["id"] for x in missing):
        svc.store.relink(o.id, aid, m["assets"][aid]["sha256"], "")
    if (bundle / "history.json").is_file():
        shutil.copyfile(bundle / "history.json", base / "imported_history.json")
    (base / "imported_from.json").write_text(json.dumps({k: m[k] for k in ("project", "slug", "revision", "sha256", "engine", "created")}, indent=1),
                                             encoding="utf-8")
    return {"project": o.id, "slug": slug, "revision": o.revision, "sha256": o.sha256, "source_revision": m["revision"],
            "same_hash": o.sha256 == m["sha256"], **report}
