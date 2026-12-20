"""B1 slice 3: durable jobs: states, checkpoints, resume after a killed worker, decisions, cancel, paid calls never resubmitted."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from luigi.jobs import Jobs, Worker
from luigi.jobs.worker import reconcile
from luigi.ledger import Ledger
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
import b1_engines as E  # noqa: E402

ENGINES = "test.sleep=b1_engines:SleepEngine,test.paid=b1_engines:PaidEngine,test.ask=b1_engines:AskEngine"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_JOB_ENGINES", ENGINES)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).parent), str(Path(__file__).parent.parent)]))
    s = Store(tmp_path / "ws")
    Service(s).create("demo", "Demo")
    return s


def test_job_runs_stages_in_order_and_pins_the_revision(ws):
    svc, jobs = Service(ws), Jobs(ws)
    jid = jobs.submit("demo", "test.sleep")
    assert jobs.status(jid)["state"] == "queued"
    svc.apply("demo", 1, [{"op": "project.set", "name": "Renamed while queued"}])  # later edits do not leak in
    assert Worker(ws).run_once() == jid
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["ready"] is True and st["revision"] == 1 and st["done_stages"] == 3
    assert [p["label"] for p in st["previews"]] == ["preview after a", "preview after b", "preview after c"]
    assert st["outputs"]["c"]["rev"] == 1 and st["outputs"]["c"]["sha"] == st["sha256"]
    assert Worker(ws).run_once() is None
    j2 = jobs.submit("demo", "test.sleep")
    assert jobs.status(j2)["estimate_s"] is not None  # learned from the first job


def test_killed_worker_resumes_from_the_last_checkpoint(ws):
    jobs = Jobs(ws)
    jid = jobs.submit("demo", "test.sleep", options={"sleep": {"b": 30}})
    p = subprocess.Popen([sys.executable, "-m", "luigi", "-w", str(ws.root), "worker", "--once", "--lease", "1.5"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while jobs.status(jid)["stage"] != "b" or "b" not in E.runs(Path(jobs.job_dir(jid))):
        assert time.time() - t0 < 30, jobs.status(jid)
        time.sleep(0.1)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    assert jobs.status(jid)["state"] == "running"  # nobody has noticed yet
    with ws.tx() as db:
        db.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps({"sleep": {"b": 0}}), jid))  # the re-run is quick
    time.sleep(1.6)
    assert Worker(ws).run_once() == jid
    st = jobs.status(jid)
    assert st["state"] == "completed"
    assert E.runs(Path(jobs.job_dir(jid))) == ["a", "b", "b", "c"]  # a not repeated, b re-run, c once
    assert any("lease expired" in e["message"] for e in jobs.events(jid, "state"))


def test_paid_call_is_never_resubmitted_after_a_restart(ws, tmp_path):
    jobs = Jobs(ws)
    jid = jobs.submit("demo", "test.paid", options={"sleep": 30})
    p = subprocess.Popen([sys.executable, "-m", "luigi", "-w", str(ws.root), "worker", "--once", "--lease", "1.5"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    jd = Path(jobs.job_dir(jid))
    t0 = time.time()
    while not (jd / "submissions.txt").exists():
        assert time.time() - t0 < 30
        time.sleep(0.1)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    time.sleep(1.6)
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "outcome_unknown" and "not resubmitted" in jobs.events(jid, "state")[-1]["message"]
    assert (jd / "submissions.txt").read_text().count("submitted") == 1
    led = Ledger(ws.project_dir("demo") / "ledger.jsonl", 20)
    assert led.reserved() == 0.5  # the hold stays counted
    assert jobs.spend(jid)[0]["state"] == "unknown"
    assert Worker(ws).run_once() is None  # parked: no worker picks it up
    reconcile(ws, jid, charged_usd=0.5)
    assert led.reserved() == 0 and led.spent() == 0.5
    with ws.tx() as db:
        db.execute("UPDATE jobs SET options='{}' WHERE id=?", (jid,))
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed", jobs.job(jid)["error"]
    assert led.spent() == 1.0  # a person said go again: paid again, once


def test_a_pollable_paid_call_is_collected_not_resubmitted(ws):
    jobs = Jobs(ws)
    jid = jobs.submit("demo", "test.paid", options={"sleep": 30, "request": True, "pollable": True})
    p = subprocess.Popen([sys.executable, "-m", "luigi", "-w", str(ws.root), "worker", "--once", "--lease", "1.5"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while not jobs.spend(jid) or jobs.spend(jid)[0]["state"] != "submitted":
        assert time.time() - t0 < 30
        time.sleep(0.1)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    time.sleep(1.6)
    with ws.tx() as db:
        db.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps({"request": True, "pollable": True}), jid))
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed"
    assert jobs.spend(jid)[0]["state"] == "settled" and jobs.spend(jid)[0]["request"]["status_url"].startswith("https://")
    # the poll collected it; the stage itself ran once more only because the stand-in engine has no cache to hit
    assert Ledger(ws.project_dir("demo") / "ledger.jsonl", 20).reserved() == 0


def test_decisions_block_only_when_asked(ws):
    jobs = Jobs(ws)
    jid = jobs.submit("demo", "test.ask")
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_input" and {d["id"] for d in st["decisions_waiting"]} == {"hook", "endcard"}
    assert Worker(ws).run_once() is None
    with pytest.raises(Exception, match="choose one of"):
        jobs.answer(jid, "endcard", "banner")
    jobs.answer(jid, "endcard", "offer")
    assert jobs.status(jid)["state"] == "queued"
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["outputs"]["ask"] == {"hook": "A", "end": "offer"}  # hook took its default


def test_cancel_queued_and_running(ws):
    jobs = Jobs(ws)
    a = jobs.submit("demo", "test.sleep")
    assert jobs.cancel(a) == "cancelled" and Worker(ws).run_once() is None
    b = jobs.submit("demo", "test.sleep", options={"sleep": {"a": 1.0}})
    import threading

    t = threading.Thread(target=Worker(Store(ws.root)).run_once)
    t.start()
    t0 = time.time()
    while jobs.status(b)["state"] != "running":
        assert time.time() - t0 < 10
        time.sleep(0.05)
    assert jobs.cancel(b) == "cancel_requested"
    t.join()
    st = jobs.status(b)
    assert st["state"] == "cancelled" and st["done_stages"] == 1  # stopped at the boundary after a


def test_one_running_job_per_project(ws):
    jobs = Jobs(ws)
    a, b = jobs.submit("demo", "test.sleep"), jobs.submit("demo", "test.sleep")
    assert jobs.claim("w1", 30)["id"] == a
    assert jobs.claim("w2", 30) is None  # same project: waits
    Service(ws).create("other", "Other")
    c = jobs.submit("other", "test.sleep")
    assert jobs.claim("w2", 30)["id"] == c
    assert jobs.status(b)["state"] == "queued"


def test_job_cli(ws, capsys):
    from luigi.cli import main

    jid = Jobs(ws).submit("demo", "test.sleep")
    assert main(["-w", str(ws.root), "worker", "--once"]) == 0
    capsys.readouterr()
    assert main(["-w", str(ws.root), "job", "wait", jid, "--quiet"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    assert main(["-w", str(ws.root), "job", "list"]) == 0
    assert jid in capsys.readouterr().out
