"""B1 slice 5: legacy import: one EDL and one film JSON through the shared project and job path; the studio submits jobs."""
import json
import sys
import time
from pathlib import Path

import pytest

from luigi.jobs import Jobs, Worker
from luigi.project import Store
from luigi.project.legacy import LEGACY_RULES, import_edl, import_film, sync_film
from luigi.project.schema import validate
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import clip  # noqa: E402


def edl_fixture(tmp_path):
    a = clip(tmp_path / "a.mp4", 3.0, (150, 110, 90))
    b = clip(tmp_path / "b.mp4", 3.0, (70, 120, 90), bursts=((0.3, 1.2),))
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second", "role": "dialogue"}],
                               "cutaways": [{"clip": "v2", "in": 2.0, "at": 0.6, "dur": 0.4, "label": "insert"}]}))
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": [{"word": w, "start": s, "end": e} for w, s, e in
                                        [("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.0), ("part", 2.0, 2.4)]]}))
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"type": {"titles": [{"text": "Buy", "start": 2.0, "end": 2.6}]},
                                  "sound": {"sfx": {"events": [{"at": 1.5, "kind": "hit"}, {"at": "cut:1", "kind": "whoosh"}]}}}))
    return edl, {"v1": str(a), "v2": str(b)}, tr, params


@pytest.mark.slow
def test_edl_imports_and_renders_through_the_shared_path(tmp_path):
    store = Store(tmp_path / "ws")
    svc, jobs = Service(store), Jobs(store)
    edl, clips, tr, params = edl_fixture(tmp_path)
    r = import_edl(svc, "cut", edl, clips, transcript=tr, params=json.loads(params.read_text()))
    d = svc.open("cut").doc
    assert validate(d) == [] and d["recipe"]["kind"] == "edl" and len(d["assets"]) == 2
    v1 = sorted((x for x in d["items"].values() if x["track"] == "V1"), key=lambda x: x["tl"]["in"])
    assert [x["label"] for x in v1] == ["first", "second"] and v1[0]["tl"] == {"in": 0, "out": 45} and v1[1]["tl"] == {"in": 45, "out": 81}
    assert v1[1]["audio"]["role"] == "dialogue"
    v2 = [x for x in d["items"].values() if x["track"] == "V2"]
    assert v2[0]["tl"] == {"in": 18, "out": 30} and v2[0]["src"] == {"in": 60, "out": 72}
    assert d["captions"] and " ".join(c["text"] for c in sorted(d["captions"].values(), key=lambda c: c["tl"]["in"])).lower() == "first words second part"
    assert len(d["sound"]["sfx"]) == 1 and any("cut:1" in n for n in r["notes"])
    assert [t["text"] for t in d["titles"].values()] == ["Buy"]
    jid = jobs.submit("cut", "render")
    Worker(store).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["ready"], (jobs.job(jid)["error"], st["outputs"])
    h = json.loads(Path(st["outputs"]["handoff"]).read_text())
    assert h["revision"] == r["revision"] and len(h["items"]) == 3


@pytest.mark.slow
def test_film_imports_and_renders_as_a_legacy_job(ws):
    store = Store(ws.root)
    svc, jobs = Service(store), Jobs(store)
    r = import_film(svc, ws, "demo", "paper_skin")
    d = svc.open("demo-paper_skin").doc
    assert d["recipe"]["kind"] == "film" and d["legacy"]["rules"] == LEGACY_RULES and validate(d) == []
    assert [x["label"] for x in sorted(d["items"].values(), key=lambda x: x["tl"]["in"])] == ["clip:dry", "clip:bottle", "packshot:hero"]
    assert sync_film(svc, ws, "demo-paper_skin")["changed"] is False
    jid = jobs.submit("demo-paper_skin", "legacy_film", options={"provider": "mock"})
    Worker(store).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed", jobs.job(jid)["error"]
    assert st["outputs"]["rules"] == LEGACY_RULES and st["outputs"]["revision"] == r["revision"]
    assert any(c["requirement"] == "covered by the current text rules" and c["status"] == "skipped" for c in jobs.checks(jid))
    h = json.loads((Path(st["outputs"]["render_dir"]) / "handoff.json").read_text())
    assert h["rules"] == LEGACY_RULES and any(f.endswith(".mp4") for f in h["files"])
    # a changed spec on disk is a new revision; a job pinned to the old one refuses to render the new spec
    p = ws.project("demo").films_dir / "paper_skin.json"
    spec = json.loads(p.read_text())
    spec["title"] = "Skin like paper, again"
    p.write_text(json.dumps(spec))
    old = jobs.submit("demo-paper_skin", "legacy_film", options={"provider": "mock"})
    assert sync_film(svc, ws, "demo-paper_skin")["changed"] is True
    Worker(store).run_once()
    assert jobs.status(old)["state"] == "failed" and "differs from revision" in jobs.events(old, "state")[-1]["message"]


def test_studio_submits_a_durable_job(ws):
    import threading

    from luigi.web.server import make_server

    srv, st = make_server(ws, port=0, token="test-token-123456")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        import http.client

        def req(method, path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", st.port, timeout=10)
            h = {"Host": f"127.0.0.1:{st.port}", "X-Luigi-Token": "test-token-123456", "Content-Type": "application/json"}
            c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=h)
            r = c.getresponse()
            out = json.loads(r.read())
            c.close()
            return out
        out = req("POST", "/api/make", {"project": "demo", "film": "paper_skin", "stages": ["stills"], "provider": "mock"})
        assert out["started"] is True and out["job"].startswith("job_")
        t0 = time.time()
        while True:
            snap = req("GET", "/api/job?t=test-token-123456")
            if not snap["running"]:
                break
            assert time.time() - t0 < 60
            time.sleep(0.2)
        assert snap["state"] == "completed" and snap["job"] == out["job"] and snap["log"]
        assert Jobs(Store(ws.root)).job(out["job"])["kind"] == "legacy_film"
    finally:
        srv.shutdown()
        srv.server_close()
