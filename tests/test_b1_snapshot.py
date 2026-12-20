"""B1 slice 6: portable snapshots: export one revision, move it, import elsewhere with the same hash, relink by checksum."""
import json
import shutil
import sys
from pathlib import Path

import pytest

from luigi.project import Store
from luigi.project.service import Service
from luigi.project.snapshot import SnapshotError, export_snapshot, import_snapshot

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


@pytest.fixture
def project(tmp_path):
    svc = Service(Store(tmp_path / "ws1"))
    media = tmp_path / "footage"
    media.mkdir()
    r, ids, files = make_project(svc, media)
    svc.apply("demo", r["revision"], [{"op": "caption.set_text", "id": ids["c1"], "text": "Edited after the first cut"}])
    return svc, r, ids, files


def test_export_and_import_keep_the_revision_hash(project, tmp_path):
    svc, r, ids, _ = project
    out = export_snapshot(svc, "demo", tmp_path / "bundle", rev=r["revision"])
    m = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    assert m["revision"] == r["revision"] and m["sha256"] == r["sha256"] and out["files"] == 5  # project, history, 3 media
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in m["files"])
    assert len(json.loads((tmp_path / "bundle" / "history.json").read_text())) == 1  # only batches up to that revision
    moved = tmp_path / "elsewhere" / "bundle"
    shutil.copytree(tmp_path / "bundle", moved)
    svc2 = Service(Store(tmp_path / "ws2"))
    got = import_snapshot(svc2, moved)
    assert got["same_hash"] and got["sha256"] == r["sha256"] and got["source_revision"] == r["revision"]
    assert all(v["from"] == "bundle" for v in got["linked"].values())
    o = svc2.open("demo")
    assert o.doc == svc.open("demo", r["revision"]).doc
    loc = svc2.store.asset_location(o.id, ids["a"])
    assert (svc2.store.project_dir("demo") / loc).is_file()
    with pytest.raises(SnapshotError, match="already has project"):
        import_snapshot(svc2, moved, slug="again")
    assert import_snapshot(svc2, moved, slug="copy", new_id=True)["same_hash"] is False


def test_by_reference_relinks_from_search_folders_and_stops_when_missing(project, tmp_path):
    svc, _, ids, files = project
    export_snapshot(svc, "demo", tmp_path / "ref", by_reference=True)
    other = tmp_path / "laptop_drive"
    other.mkdir()
    for k in ("a", "b"):
        shutil.move(str(files[k]), other / files[k].name)
    svc2 = Service(Store(tmp_path / "ws2"))
    # c is still at its original path, a and b are found by checksum in the search folder
    got = import_snapshot(svc2, tmp_path / "ref", search=[other])
    assert got["linked"][ids["a"]]["from"] == "search" and got["linked"][ids["c"]]["from"] == "original"
    files["c"].unlink()
    (other / "bottle.mp4").write_bytes(b"not the same file")  # a file with the right name but the wrong checksum
    svc3 = Service(Store(tmp_path / "ws3"))
    with pytest.raises(SnapshotError, match="could not be found") as e:
        import_snapshot(svc3, tmp_path / "ref", search=[other])
    assert [x["name"] for x in e.value.report["missing"]] == ["bottle.mp4"] and e.value.report["mismatched"][0]["why"].startswith("same name")
    assert Store(tmp_path / "ws3").projects() == []  # nothing was created
    got = import_snapshot(svc3, tmp_path / "ref", search=[other], accept_missing=True)
    assert got["missing"] and ids["c"] not in got["linked"]


def test_damaged_bundle_is_refused(project, tmp_path):
    svc, *_ = project
    export_snapshot(svc, "demo", tmp_path / "b")
    f = next((tmp_path / "b" / "media").iterdir())
    f.write_bytes(f.read_bytes()[:-10])
    with pytest.raises(SnapshotError, match="damaged"):
        import_snapshot(Service(Store(tmp_path / "ws2")), tmp_path / "b")
    with pytest.raises(SnapshotError, match="not empty"):
        export_snapshot(svc, "demo", tmp_path / "b")
