"""B4 review 3 (30 Nov): grant provenance and flags, one-time links, full ingest plans, claim takeover, key shapes, an
honest dry run, starter ownership, an atomic spend check, and terminal answers to data decisions."""
import http.client as hc
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from luigi.agent import Api, Scope, activity, approvals, redact
from luigi.jobs import Jobs
from luigi.pipeline import Workspace
from luigi.project import Store
from luigi.project.service import Service
from luigi.web.server import make_server

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import clip, make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    store = Store(tmp_path / "ws")
    r, ids, files = make_project(Service(store), tmp_path)
    api = Api(store, Scope(projects={"demo"}, media_roots=[tmp_path / "footage"]), client="agent-a", start_worker=lambda s: None)
    return {"store": store, "api": api, "r": r, "ids": ids, "tmp": tmp_path}


def grant(store, out, **kw):
    return approvals.grant(store, out["error"]["details"]["request"], "human:t", "test", extra_ops=approvals.ROUTINE_OPS,
                           extra_jobs=approvals.ROUTINE_JOBS, **kw)


def req(st, method, path, body=None, headers=None):
    c = hc.HTTPConnection("127.0.0.1", st.port, timeout=10)
    h = {"Host": f"127.0.0.1:{st.port}", **(headers or {})}
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    c.close()
    return out


# 1: one-time link, browser session, grant origin and the "not confirmed" flag
def test_1_one_time_link_and_flagged_grants(ws, monkeypatch):
    store = ws["store"]
    srv, st = make_server(Workspace(store.root), port=0, token="tok-123456789")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code = st.new_code()
        s, h, _ = req(st, "GET", f"/agents?c={code}")
        assert s == 303 and h["Location"] == "/agents" and "HttpOnly" in h["Set-Cookie"] and "tok-123456789" not in h["Set-Cookie"]
        cookie = h["Set-Cookie"].split(";")[0]
        assert req(st, "GET", f"/agents?c={code}")[0] == 401  # once only
        assert req(st, "GET", "/agents", headers={"Cookie": cookie})[0] == 200
        r1 = ws["api"].call("preview", {"project": "demo"})["error"]["details"]["request"]
        r2 = ws["api"].call("start_render", {"project": "demo"})["error"]["details"]["request"]
        monkeypatch.setattr(activity, "QUICK_S", 0.0)
        ok = json.loads(req(st, "POST", "/api/approval", {"id": r1, "action": "approve"}, {"Cookie": cookie})[2])
        assert ok["confirmed"] is True
        raw = json.loads(req(st, "POST", "/api/approval", {"id": r2, "action": "approve"}, {"X-Luigi-Token": "tok-123456789"})[2])
        assert raw["confirmed"] is False
        snap = activity.snapshot(store)
        flagged = {a["id"]: a["origin"] for a in snap["approvals"]}
        assert flagged[r1]["flags"] == [] and "raw token" in flagged[r2]["flags"][0]
        row = store.q1("SELECT client, summary, args FROM tool_calls WHERE approval=? AND tool='approve_approval'", (r2,))
        assert row["client"].startswith("local shell") and "NOT CONFIRMED" in row["summary"] and "serve_pid" in row["args"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_1_quick_grants_and_no_browser_are_flagged(ws):
    a = approvals.request(ws["store"], ws["store"].project("demo")["id"], 2, set(), "preview", "x", {"kind": "agent", "name": "agent-a"}, "local_preferred")
    g = approvals.grant(ws["store"], a["id"], "human:t", "test")
    rec = activity.record_answer(ws["store"], g, "approve", {"auth": "browser session", "serve_no_browser": True}, a["created"])
    assert rec["confirmed"] is False and len(rec["flags"]) == 2  # no browser, and within 5 s of the request


# 2: the person sees every file of an ingest
def test_2_ingest_request_lists_every_file(ws):
    foot = ws["tmp"] / "footage"
    (foot / "day2").mkdir(parents=True)
    for i in range(14):
        clip((foot if i % 2 else foot / "day2") / f"take{i:02d}.mp4", 0.5, (20 + i, 20, 20))
    out = ws["api"].call("ingest_assets", {"project": "demo", "files": [{"path": str(foot / "take??.mp4"), "owner": "Pia"},
                                                                        {"path": str(foot / "day2" / "take??.mp4")}]})
    plan = approvals.get(ws["store"], out["error"]["details"]["request"])["actions"]["detail"]
    assert plan["count"] == 14 == len(plan["files"]) and plan["folders"] == 2 and plan["total_bytes"] > 0
    assert any(f["owner"] == "Pia" for f in plan["files"])
    view = activity.snapshot(ws["store"])["pending"][0]
    assert view["plan"]["count"] == 14


# 3: a stale claim is taken over once
def test_3_stale_claim_taken_over_once(ws):
    api, store = ws["api"], ws["store"]
    args = {"project": "demo", "client_request_id": "k1"}
    k = api._idem_key("k1", "preview", args)
    api._claim("k1", k, "preview", args)
    with store.tx() as db:
        db.execute("UPDATE idempotency SET created=? WHERE key=?", (time.time() - 900, k))
    assert api._claim("k1", k, "preview", args) is None  # the first retry takes it over
    from luigi.agent.errors import AgentError
    with pytest.raises(AgentError):
        api._claim("k1", k, "preview", args)  # the second sees a fresh claim


# 4: more credential forms are refused
def test_4_more_credential_forms(ws):
    for v in ("ya29." + "a" * 40, "-----BEGIN RSA PRIVATE KEY-----", "Authorization: Bearer " + "x" * 24, "password=hunter2secret"):
        assert redact.has_secret(v), v
    for copy_line in ("Bearer of good news", "The password to great skin is consistency"):
        assert not redact.has_secret(copy_line), copy_line


# 5: the dry run writes nothing, so its read-only annotation is honest
def test_5_propose_writes_nothing(ws):
    api, store, r, ids = ws["api"], ws["store"], ws["r"], ws["ids"]
    p = api.call("propose_edit", {"project": "demo", "expected_revision": r["revision"], "ops": [{"op": "caption.set_text", "id": ids["c2"], "text": "x"}]})
    assert p["ok"] and not approvals.listing(store) and "apply_edit_batch" in p["data"]["approval"]["ask"]
    assert api.call("list_capabilities")["data"]["tools"]["propose_edit"]["kind"] == "read"


# 6: the client that started a job can cancel it, even under another client's approval
def test_6_starter_owns_its_job(ws):
    store = ws["store"]
    grant(store, ws["api"].call("preview", {"project": "demo"}))  # requested by agent-a
    b = Api(store, Scope(projects={"demo"}), client="agent-b", start_worker=lambda s: None)
    jid = b.call("preview", {"project": "demo"})["data"]["job"]
    assert ws["api"].call("cancel_job", {"job": jid})["error"]["code"] == "outside_scope"
    assert b.call("cancel_job", {"job": jid})["ok"]


# 7: concurrent paid calls under one approval cannot together pass its limit
def test_7_atomic_spend_check(ws):
    from luigi.jobs.worker import JobLedger
    from luigi.ledger import BudgetExceeded, Ledger
    store = ws["store"]
    grant(store, ws["api"].call("preview", {"project": "demo"}))
    jids = [ws["api"].call("preview", {"project": "demo"})["data"]["job"] for _ in range(4)]
    results = []

    def go(jid):
        s = Store(store.root)
        jl = JobLedger(Ledger(s.project_dir("demo") / "ledger.jsonl", 100.0), Jobs(s), jid, "deliver")
        try:
            jl.reserve(2.0, "fal call")
            results.append("ok")
        except BudgetExceeded:
            results.append("refused")
    ts = [threading.Thread(target=go, args=(j,)) for j in jids]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results.count("ok") == 2 and results.count("refused") == 2  # USD 5 allows two calls of USD 2


# 8: data and install decisions from a terminal need a TTY and the id typed back, and are logged
def test_8_terminal_answers_to_data_decisions(ws, monkeypatch):
    store = ws["store"]
    jid = Jobs(store).submit("demo", "render")
    Jobs(store).decide(jid, "hosted", "Send 3 frames to fal for the clean plate?", ["yes", "no"], None, True)
    from luigi.jobs import cli

    class A:
        workspace, job, decision, choice = str(store.root), jid, "hosted", "yes"
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.cmd_answer(A()) == 2
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "nope")
    assert cli.cmd_answer(A()) == 1
    monkeypatch.setattr("builtins.input", lambda prompt="": "hosted")
    assert cli.cmd_answer(A()) == 0
    row = store.q1("SELECT client, summary FROM tool_calls WHERE tool='answer_decision_terminal'")
    assert row["client"] == "local shell" and "hosted: yes" in row["summary"]


def test_1_policy_loosened_in_a_terminal_is_logged(ws):
    from luigi.resources import cli as rcli
    from luigi.resources import policy

    policy.set_workspace_default(ws["store"].root, "local_only")

    class A:
        workspace, set = str(ws["store"].root), "fastest"
    rcli.cmd_policy(A())
    assert ws["store"].q1("SELECT summary FROM tool_calls WHERE tool='set_policy_terminal'")["summary"].endswith("local_only -> fastest")
