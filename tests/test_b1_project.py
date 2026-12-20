"""B1 slice 1: ids, rational timing, the project document, its migrations and the workspace store."""
import json
import sqlite3
from fractions import Fraction
from pathlib import Path

import pytest

from luigi.project import ProjectInvalid, Rate, Store, StoreError, doc_sha, new_document, new_id, validate
from luigi.project.ids import is_id
from luigi.project.schema import SCHEMA, migrate
from luigi.project.store import DB_MIGRATIONS

FIX = Path(__file__).parent / "fixtures" / "project"
SHA = "ab" * 32


def asset(frames=300, rate="30/1"):
    return {"kind": "video", "sha256": SHA, "bytes": 10, "original": "/x/a.mov", "rate": rate, "frames": frames,
            "size": [1080, 1920], "rights": {"licence": "asset:client-footage"}}


def item(aid, src, tl, track="V1", label="shot"):
    return {"track": track, "label": label, "asset": aid, "src": {"in": src[0], "out": src[1]}, "tl": {"in": tl[0], "out": tl[1]},
            "audio": {"from": "self", "role": "dialogue"}, "effects": []}


def doc_with_shots():
    d = new_document("t")
    a = new_id("ast")
    d["assets"][a] = asset()
    d["items"][new_id("itm")] = item(a, (0, 60), (0, 60), label="hook")
    d["items"][new_id("itm")] = item(a, (100, 130), (60, 90), label="claim")
    return d, a


def test_ids_are_prefixed_and_sortable():
    a, b = new_id("itm"), new_id("itm")
    assert is_id(a, "itm") and is_id(b) and not is_id(a, "cap") and len(a) == 20
    with pytest.raises(ValueError):
        new_id("zzz")


def test_rates_are_exact():
    ntsc = Rate.parse("30000/1001")
    assert Rate.parse("29.97") == ntsc == Rate.parse(29.97) and str(ntsc) == "30000/1001"
    assert ntsc.seconds(30000) == Fraction(1001)  # no drift after 1001 seconds
    assert ntsc.frames(ntsc.seconds(123457)) == 123457
    assert Rate.parse("25").to(25, Rate.parse("30/1")) == 30 and Rate.parse("30").to(1, Rate.parse("25")) == 1
    assert Rate.parse("30").samples(1) == 1600 and ntsc.samples(1) == 1602  # 1601.6 rounded once
    assert Rate.parse("30").timecode(95) == "0:03.05"
    for bad in ("0", "abc", "1/0x", 500):
        with pytest.raises(ValueError):
            Rate.parse(bad)


def test_new_document_is_valid_and_hash_is_stable():
    d, _ = doc_with_shots()
    assert validate(d) == []
    again = json.loads(json.dumps(d))
    assert doc_sha(again) == doc_sha(d) and len(doc_sha(d)) == 64
    assert [x["aspect"] for x in d["deliverables"]] == ["9:16"]  # 9:16 only unless asked


def test_validation_names_each_problem():
    d, a = doc_with_shots()
    first = next(iter(d["items"]))
    d["items"][first]["src"]["out"] = 400  # past the asset end
    d["items"][new_id("itm")] = item(a, (0, 10), (95, 105))  # a gap on V1
    d["assets"][a]["rights"] = {}
    d["deliverables"].append({"id": new_id("dlv"), "aspect": "2:1"})
    probs = " | ".join(validate(d))
    for frag in ("past the end", "gap or overlap", "rights.licence", "aspect must be"):
        assert frag in probs, probs
    d2, a2 = doc_with_shots()
    d2["items"][new_id("itm")] = item(a2, (0, 30), (10, 40), track="V2")
    d2["items"][new_id("itm")] = item(a2, (0, 30), (20, 50), track="V2")
    assert any("overlaps" in p for p in validate(d2))


def test_migration_fixture_round_trips():
    old = json.loads((FIX / "v1_project.json").read_text())
    new = migrate(old)
    assert new["schema"] == SCHEMA and new["name"] == "Demo" and new["brand"] == "northwind" and validate(new) == []
    assert migrate(new) == new  # already current: unchanged
    with pytest.raises(ProjectInvalid):
        migrate({"schema": "luigi.project/0"})


def test_store_creates_project_and_revisions(tmp_path):
    s = Store(tmp_path / "ws")
    d, _ = doc_with_shots()
    p = s.create_project("demo", d)
    assert p["head"] == 1 and (s.project_dir("demo") / "jobs").is_dir()
    r = s.revision("demo")
    assert r["rev"] == 1 and r["sha256"] == doc_sha(d) and r["doc"] == d
    assert s.find_asset_paths(SHA) == ["/x/a.mov"]
    with pytest.raises(StoreError):
        s.create_project("demo", new_document("again"))
    with pytest.raises(StoreError):
        s.revision("demo", 9)
    latest = max(v for v, _ in DB_MIGRATIONS)                                          # B4 and B5 each add one
    assert s.schema_version() == latest
    s2 = Store(tmp_path / "ws")  # reopening runs no migration twice
    assert s2.schema_version() == latest and s2.project(p["id"])["slug"] == "demo"
    rows = sqlite3.connect(s.path).execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
    assert rows == len(DB_MIGRATIONS)


def test_store_refuses_cloud_folders(tmp_path):
    with pytest.raises(StoreError, match="cloud"):
        Store(tmp_path / "Library" / "CloudStorage" / "OneDrive-X" / "ws")


def test_store_refuses_invalid_document(tmp_path):
    d = new_document("t")
    d["deliverables"] = []
    with pytest.raises(ProjectInvalid):
        Store(tmp_path / "ws").create_project("bad", d)
