"""B1 slice 4: the engine adapter: a revision renders through deliver as a durable job, with checks and the handoff
manifest; identical concurrent capability calls compute once."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from luigi.edit import contract
from luigi.edit.registry import get
from luigi.jobs import Jobs, Worker
from luigi.jobs.render import srt_texts
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


@pytest.mark.slow
def test_revision_renders_with_checks_and_handoff(tmp_path):
    store = Store(tmp_path / "ws")
    svc, jobs = Service(store), Jobs(store)
    r, ids, _ = make_project(svc, tmp_path)
    jid = jobs.submit("demo", "render")
    Worker(store).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed", jobs.job(jid)["error"]
    assert st["ready"] is True, st["outputs"]["failed_checks"]
    out = st["outputs"]
    assert out["revision"] == r["revision"] and out["sha256"] == r["sha256"]
    d = Path(out["render_dir"])
    assert d.name == f"r{r['revision']}-{jid}" and set(out["masters"]) == {"master_9x16_h264", "master_9x16_prores"}  # 9:16 only
    h = json.loads(Path(out["handoff"]).read_text())
    assert h["revision"] == r["revision"] and h["sha256"] == r["sha256"] and h["format"] == "luigi.handoff/2"
    assert Path(out["handoff"]) == d / "package" / "handoff.json" and h["job"] == jid and h["project"]  # deliver wrote the one manifest
    ptr = json.loads((d / "handoff.json").read_text())
    assert ptr["package_manifest"] == "package/handoff.json" and ptr["revision"] == r["revision"] and ptr["sha256"] == r["sha256"]
    assert h["captions"]["form"] == "native caption track, editable by hand in Premiere (E1)" and "E3" in h["captions"]["return_path"]
    assert [p["text"] for p in h["captions"]["pages"]] == ["My skin felt like paper", "Now it feels soft"]
    assert {i["id"] for i in h["items"]} == {ids["hook"], ids["claim"], ids["cut"]} and all(i["media"] for i in h["items"])
    assert any("ripple" in x for x in h["limitations"])
    assert srt_texts(d / "package" / "demo.srt") == ["My skin felt like paper", "Now it feels soft"]
    names = {c["requirement"]: c for c in jobs.checks(jid)}
    assert names["caption pages match the project"]["status"] == "pass"
    assert all(c["status"] != "fail" for c in names.values())
    labels = [p["label"] for p in st["previews"]]
    assert labels[0] == "the shot list and captions" and labels[-1] == "the final (H.264)" and "contact sheet: one frame per shot" in labels
    outs = jobs.outputs(jid)
    assert any(o["kind"] == "master" and o["sha256"] for o in outs)

    # an edited caption renders into a new folder for the new revision; the first render stays as it was
    e = svc.apply("demo", r["revision"], [{"op": "caption.set_text", "id": ids["c2"], "text": "Now it feels like silk"}])
    j2 = jobs.submit("demo", "render")
    Worker(store).run_once()
    s2 = jobs.status(j2)
    assert s2["state"] == "completed" and s2["outputs"]["revision"] == e["revision"]
    assert srt_texts(Path(s2["outputs"]["render_dir"]) / "package" / "demo.srt")[-1] == "Now it feels like silk"
    assert srt_texts(d / "package" / "demo.srt")[-1] == "Now it feels soft"


def test_missing_asset_fails_with_a_clear_reason(tmp_path):
    store = Store(tmp_path / "ws")
    svc, jobs = Service(store), Jobs(store)
    _, _, files = make_project(svc, tmp_path)
    files["a"].unlink()
    jid = jobs.submit("demo", "render")
    Worker(store).run_once()
    st = jobs.status(jid)
    assert st["state"] == "failed" and "missing" in jobs.events(jid, "state")[-1]["message"]


def test_identical_concurrent_calls_compute_once(tmp_path, monkeypatch):
    src = tmp_path / "a.txt"
    src.write_text("x")
    cap = get("probe")
    calls = []
    real = cap.execute

    def slow(*a, **k):
        calls.append(1)
        time.sleep(0.5)
        return real(*a, **k)
    monkeypatch.setattr(cap, "execute", slow)
    from b1_fixtures import clip

    v = clip(tmp_path / "v.mp4", 1.0, (10, 20, 30))
    res = []
    ts = [threading.Thread(target=lambda: res.append(contract.run("probe", {"src": v}, {}, cache_root=tmp_path / "c"))) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(calls) == 1 and len({x.key for x in res}) == 1 and sum(x.cached for x in res) == 2


@pytest.mark.slow
def test_colour_effect_runs_before_deliver(tmp_path):
    store = Store(tmp_path / "ws")
    svc, jobs = Service(store), Jobs(store)
    r, ids, _ = make_project(svc, tmp_path)
    e = svc.apply("demo", r["revision"], [{"op": "effect.add", "item": ids["hook"], "cap": "colour", "params": {}},
                                          {"op": "effect.add", "item": ids["claim"], "cap": "lift", "params": {}}])
    jid = jobs.submit("demo", "render")
    Worker(store).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed", (jobs.job(jid)["error"], st["blocker"])
    fx = next(s for s in jobs.stages(jid) if s["name"] == "effects")["checkpoint"]
    assert [a["cap"] for a in fx["applied"]] == ["colour"] and fx["inputs"]["v1"].endswith("graded.mp4")
    assert [s["cap"] for s in fx["skipped"]] == ["lift"]
    assert any(c["requirement"] == "effect lift not wired in B1" and c["status"] == "skipped" for c in jobs.checks(jid))
    h = json.loads(Path(st["outputs"]["handoff_pointer"]).read_text())  # the job's own facts sit in the pointer beside the package
    assert h["revision"] == e["revision"] and h["effects"][0]["cap"] == "colour"
