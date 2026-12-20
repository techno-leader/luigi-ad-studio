"""B4 review 2 (30 Nov): one regression test per defect. See docs/B4_REVIEW_2.md."""
import json
import sys
import time
from pathlib import Path

import pytest

from luigi.agent import Api, Scope, approvals
from luigi.jobs import Jobs, Worker
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import clip, make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    store = Store(tmp_path / "ws")
    svc = Service(store)
    r, ids, files = make_project(svc, tmp_path)
    api = Api(store, Scope(projects={"demo"}, media_roots=[tmp_path / "footage"]), client="agent-a", start_worker=lambda s: None)
    return {"store": store, "svc": svc, "api": api, "r": r, "ids": ids, "files": files, "tmp": tmp_path}


def grant(store, out, **kw):
    assert out["error"]["code"] == "approval_required", out
    return approvals.grant(store, out["error"]["details"]["request"], "human:tester", "test", extra_ops=approvals.ROUTINE_OPS,
                           extra_jobs=approvals.ROUTINE_JOBS, **kw)


def cap(ids, text, which="c2"):
    return [{"op": "caption.set_text", "id": ids[which], "text": text}]


def head(ws):
    return ws["store"].project("demo")["head"]


# 1 HIGH: no media-root bypass through asset operations
def test_1_agents_cannot_add_assets_with_paths(ws, tmp_path):
    api, r, ids = ws["api"], ws["r"], ws["ids"]
    outside = clip(tmp_path / "outside.mp4", 1.0, (20, 20, 20))
    from luigi.project.assets import describe_file
    rec = describe_file(outside)
    for ops in ([{"op": "asset.add", "asset": rec}], [{"op": "asset.proxy", "id": ids["a"], "proxy": {"path": "/etc/passwd"}}],
                [{"op": "asset.remove", "id": ids["c"]}]):
        for tool in ("propose_edit", "apply_edit_batch"):
            out = api.call(tool, {"project": "demo", "expected_revision": r["revision"], "ops": ops})
            assert out["error"]["code"] == "invalid_ops" and "ingest_assets" in out["error"]["fix"], out
    assert "asset.add" not in api.call("list_capabilities")["data"]["operations"]
    assert "asset.*" not in approvals.ROUTINE_OPS
    # render reads a stored path only inside the project folder
    from luigi.jobs.render import asset_path
    from luigi.safety import UnsafeInput

    class C:
        store, project = ws["store"], ws["store"].project("demo")
        doc = {"assets": {"ast_x": {"stored": "../other/secret.mp4", "name": "x"}}}
    with pytest.raises(UnsafeInput):
        asset_path(C, "ast_x")


# 3 HIGH and follow-up A: no command grants an approval; only the token-gated Agents page does
def test_3_no_command_grants_an_approval(ws, monkeypatch, capsys):
    api, store, r, ids = ws["api"], ws["store"], ws["r"], ws["ids"]
    out = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": cap(ids, "x")})
    assert "luigi approve" not in json.dumps(out) and "cannot approve" in out["error"]["fix"]
    prop = api.call("propose_edit", {"project": "demo", "expected_revision": r["revision"], "ops": cap(ids, "y")})
    assert "luigi approve" not in json.dumps(prop) and "show it to the person" in prop["data"]["approval"]["ask"]
    aid = out["error"]["details"]["request"]
    from luigi.agent import cli

    class A:
        workspace, id, decline, revoke, all = str(store.root), aid, False, False, False
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)  # a pseudo-terminal passes any TTY check
    monkeypatch.setattr("builtins.input", lambda prompt="": aid)
    assert cli.cmd_approve(A()) == 1 and approvals.get(store, aid)["status"] == "pending"
    assert "approval page" in capsys.readouterr().out
    from luigi.agent import guide
    assert "luigi approve" not in guide.generate()


# 4 HIGH: approvals are bound to the proposed plan
def test_4_exact_grant_covers_only_its_plan_once_and_requests_are_per_plan(ws):
    api, store, r, ids = ws["api"], ws["store"], ws["r"], ws["ids"]
    plan_a, plan_b = cap(ids, "Plan A"), [{"op": "caption.remove", "id": ids["c1"]}]
    pa = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": plan_a})["error"]["details"]["request"]
    pb = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": plan_b})["error"]["details"]["request"]
    assert pa != pb  # the same op family, a different plan: a different request
    approvals.grant(store, pa, "human:tester", "test", exact=True)
    other = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": plan_b})
    assert other["error"]["code"] == "approval_required" and "specific change" in other["error"]["message"]
    ok = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": plan_a})
    assert ok["ok"] and approvals.get(store, pa)["status"] == "used"
    again = api.call("apply_edit_batch", {"project": "demo", "expected_revision": ok["data"]["revision"], "ops": cap(ids, "Plan A")})
    assert again["error"]["code"] == "approval_required"
    from luigi.agent import activity
    assert "routine local edits" in activity.snapshot(store)["routine"]


# 5 MED: a revoked or expired approval funds nothing
def test_5_revoke_and_expiry_stop_jobs(ws):
    from luigi.jobs.worker import JobLedger
    from luigi.ledger import BudgetExceeded, Ledger
    api, store = ws["api"], ws["store"]
    a = grant(store, api.call("preview", {"project": "demo"}))
    j1 = api.call("preview", {"project": "demo"})["data"]["job"]
    jl = JobLedger(Ledger(store.project_dir("demo") / "ledger.jsonl", 100.0), Jobs(store), j1, "deliver")
    approvals.revoke(store, a["id"], "human:tester")
    assert Jobs(store).job(j1)["state"] == "cancelled"
    with pytest.raises(BudgetExceeded):
        jl.reserve(0.5, "fal call")
    b = grant(store, api.call("preview", {"project": "demo"}))
    j2 = api.call("preview", {"project": "demo"})["data"]["job"]
    with store.tx() as db:
        db.execute("UPDATE approvals SET expires=? WHERE id=?", (time.time() - 1, b["id"]))
    Worker(store).run_once()
    assert Jobs(store).job(j2)["state"] == "cancelled" and any("expired" in e["message"] for e in Jobs(store).events(j2))


# 6 MED: a later, tighter policy wins over the approval's data flow
def test_6_stricter_policy_wins(ws):
    from luigi.resources import policy
    api, store = ws["api"], ws["store"]
    out = api.call("preview", {"project": "demo"})
    with store.tx() as db:
        db.execute("UPDATE approvals SET data_flow='fastest' WHERE id=?", (out["error"]["details"]["request"],))
    grant(store, out)
    policy.set_workspace_default(store.root, "local_only")
    jid = api.call("preview", {"project": "demo"})["data"]["job"]
    assert Jobs(store).job(jid)["options"]["execution_policy"] == "local_only"


# 7 MED: request ids follow the revision, expire, and are claimed before acting
def test_7_request_ids(ws):
    api, store, ids = ws["api"], ws["store"], ws["ids"]
    grant(store, api.call("start_render", {"project": "demo"}))
    j1 = api.call("start_render", {"project": "demo", "client_request_id": "render-1"})["data"]["job"]
    assert api.call("start_render", {"project": "demo", "client_request_id": "render-1"})["data"]["job"] == j1
    e = api.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": cap(ids, "New words")})
    assert e["ok"]
    j2 = api.call("start_render", {"project": "demo", "client_request_id": "render-1"})["data"]
    assert j2["job"] != j1 and j2["revision"] == e["data"]["revision"]
    # a claim in progress refuses a concurrent duplicate instead of acting twice
    k = api._idem_key("render-2", "start_render", {"project": "demo"})
    assert api._claim("render-2", k, "start_render", {"project": "demo", "client_request_id": "render-2"}) is None
    dup = api.call("start_render", {"project": "demo", "client_request_id": "render-2"})
    assert dup["error"]["code"] == "duplicate" and dup["error"]["details"]["in_progress"]
    # an expired key acts again
    with store.tx() as db:
        db.execute("UPDATE idempotency SET created=? WHERE key LIKE 'render-1%'", (time.time() - 2 * 86400,))
    j3 = api.call("start_render", {"project": "demo", "client_request_id": "render-1"})["data"]["job"]
    assert j3 not in (j1, j2["job"])
    # a request that failed leaves no claim, so its retry acts
    ws["files"]["a"].rename(ws["files"]["a"].with_name("gone.mp4"))
    assert api.call("preview", {"project": "demo", "client_request_id": "p-1"})["error"]["code"] == "missing_file"
    ws["files"]["a"].with_name("gone.mp4").rename(ws["files"]["a"])
    assert api.call("preview", {"project": "demo", "client_request_id": "p-1"})["ok"]


# 8 MED: undo of a ripple edit under a routine approval
def test_8_ripple_undo_under_routine_approval(ws):
    api, store, r, ids = ws["api"], ws["store"], ws["r"], ws["ids"]
    trim = [{"op": "item.trim", "id": ids["hook"], "src": {"in": 3, "out": 40}, "ripple": True}]
    grant(store, api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": trim}))
    done = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": trim})
    assert done["ok"], done
    batch = store.batch(done["data"]["batch"])
    assert any(o["op"] == "timeline.shift" for o in batch["inverse"])
    u = api.call("undo_edit_batch", {"project": "demo", "batch": done["data"]["batch"], "expected_revision": done["data"]["revision"]})
    assert u["ok"], u
    assert "timeline.shift" in api.call("list_capabilities")["data"]["operations"]


# 9 LOW: agents change only their own jobs
def test_9_agent_cannot_cancel_a_persons_job(ws):
    api, store = ws["api"], ws["store"]
    person_job = Jobs(store).submit("demo", "render")
    out = api.call("cancel_job", {"job": person_job})
    assert out["error"]["code"] == "outside_scope" and Jobs(store).job(person_job)["state"] == "queued"
    grant(store, api.call("preview", {"project": "demo"}))
    mine = api.call("preview", {"project": "demo"})["data"]["job"]
    other = Api(store, Scope(projects={"demo"}), client="agent-b", start_worker=lambda s: None)
    assert other.call("cancel_job", {"job": mine})["error"]["code"] == "outside_scope"
    assert api.call("cancel_job", {"job": mine})["ok"]


# 10 LOW: listing, typing and empty batches
def test_10_jobs_list_filters_before_limit_and_empty_ops(ws):
    api, store, r = ws["api"], ws["store"], ws["r"]
    j = Jobs(store)
    mine = j.submit("demo", "render")
    ws["svc"].create("busy", "Busy")
    for _ in range(60):
        j.submit("busy", "preview")
    assert [x["id"] for x in j.list("demo", limit=50)] == [mine]
    assert api.call("propose_edit", {"project": "demo", "expected_revision": r["revision"], "ops": []})["error"]["code"] == "invalid_args"
    assert not approvals.listing(store, status="pending")
    ro = Api(store, Scope(projects={"demo"}, read_only=True), client="ro", start_worker=lambda s: None)
    dry = ro.call("propose_edit", {"project": "demo", "expected_revision": r["revision"], "ops": [{"op": "title.add", "tl": {"in": 0, "out": 5}, "text": "t"}]})
    assert dry["ok"] and dry["data"]["valid"] and "request" not in dry["data"]["approval"]  # follow-up F: a read-only dry run
    assert not approvals.listing(store, status="pending")


# follow-up B: every exact grant is bound to its plan (undo, jobs, ingest files)
def test_b_exact_grants_for_undo_jobs_and_ingest(ws, tmp_path):
    api, store, ids = ws["api"], ws["store"], ws["ids"]
    human = ws["svc"].apply("demo", head(ws), cap(ids, "Person's words"), actor={"kind": "human", "name": "editor"})
    u = api.call("undo_edit_batch", {"project": "demo", "batch": human["batch"], "expected_revision": head(ws)})
    approvals.grant(store, u["error"]["details"]["request"], "human:tester", "test", exact=True)
    other = api.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": cap(ids, "Agent words", "c1")})
    assert other["error"]["code"] == "approval_required"
    assert api.call("undo_edit_batch", {"project": "demo", "batch": human["batch"], "expected_revision": head(ws)})["ok"]
    foot = ws["tmp"] / "footage"
    foot.mkdir(exist_ok=True)
    x, y = clip(foot / "x_take.mp4", 1.0, (30, 30, 30)), clip(foot / "y_take.mp4", 1.0, (60, 30, 30))
    ix = api.call("ingest_assets", {"project": "demo", "files": [{"path": str(x)}]})
    plan = approvals.get(store, ix["error"]["details"]["request"])["actions"]["detail"]
    assert [f["path"] for f in plan["files"]] == [str(x.resolve())] and plan["files"][0]["licence"] == "asset:client-footage"
    approvals.grant(store, ix["error"]["details"]["request"], "human:tester", "test", exact=True)
    assert api.call("ingest_assets", {"project": "demo", "files": [{"path": str(y)}]})["error"]["code"] == "approval_required"
    assert api.call("ingest_assets", {"project": "demo", "files": [{"path": str(x)}]})["ok"]


# follow-up C: two concurrent submits under one exact grant: one job
def test_c_exact_grant_is_used_once_under_concurrency(ws):
    import threading
    store = ws["store"]
    first = ws["api"].call("preview", {"project": "demo"})
    approvals.grant(store, first["error"]["details"]["request"], "human:tester", "test", exact=True)
    outs = []

    def go():
        a = Api(Store(store.root), Scope(projects={"demo"}), client="agent-a", start_worker=lambda s: None)
        outs.append(a.call("preview", {"project": "demo"}))
    ts = [threading.Thread(target=go) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(1 for o in outs if o["ok"]) == 1 and len(Jobs(store).list("demo")) == 1


# follow-up D: claims have a lease; a request that acted is never repeated
def test_d_claims_lease_and_acted_requests(ws):
    api, store = ws["api"], ws["store"]
    grant(store, api.call("preview", {"project": "demo"}))
    k = api._idem_key("p-9", "preview", {"project": "demo"})
    api._claim("p-9", k, "preview", {"project": "demo", "client_request_id": "p-9"})  # a process that died after claiming
    assert api.call("preview", {"project": "demo", "client_request_id": "p-9"})["error"]["code"] == "duplicate"
    with store.tx() as db:
        db.execute("UPDATE idempotency SET created=? WHERE key=?", (time.time() - 600, k))
    assert api.call("preview", {"project": "demo", "client_request_id": "p-9"})["ok"]  # the lease ran out: it acts
    boom = Api(store, Scope(projects={"demo"}), client="agent-a", start_worker=lambda s: (_ for _ in ()).throw(RuntimeError("worker failed")))
    first = boom.call("preview", {"project": "demo", "client_request_id": "p-10"})
    assert first["error"]["code"] == "internal"  # failed after the job was queued
    n = len(Jobs(store).list("demo"))
    again = api.call("preview", {"project": "demo", "client_request_id": "p-10"})
    assert again["ok"] and again["data"]["job"] and len(Jobs(store).list("demo")) == n  # recovered, not repeated


# follow-up E: more key shapes; the audit log keeps copy as written
def test_e_key_shapes_and_log_content(ws):
    from luigi.agent import redact
    for k in ("sk_live_" + "a" * 24, "AIza" + "B" * 35, "xoxb-1234567890-abcdef", "r8_" + "c" * 36,
              "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"):
        assert redact.has_secret(f"x {k} y"), k
    api, store, ids = ws["api"], ws["store"], ws["ids"]
    grant(store, api.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": cap(ids, "x")}))
    line = "The secret ingredient: token appreciation, key benefits"
    assert api.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": cap(ids, line)})["ok"]
    row = store.q1("SELECT args, summary FROM tool_calls WHERE outcome='ok' AND tool='apply_edit_batch' ORDER BY t DESC")
    assert line in row["args"] and line in row["summary"]


# follow-up G: ownership through the approval; a tightened policy pauses a queued job
def test_g_generic_clients_own_nothing_and_policy_pauses(ws):
    from luigi.resources import policy, scheduler
    store = ws["store"]
    cli_api = Api(store, Scope(projects={"demo"}), client="cli", start_worker=lambda s: None)
    grant(store, cli_api.call("preview", {"project": "demo"}))
    jid = cli_api.call("preview", {"project": "demo"})["data"]["job"]
    assert cli_api.call("cancel_job", {"job": jid})["error"]["code"] == "outside_scope"
    policy.set_workspace_default(store.root, "local_only")
    Worker(store).run_once()
    j = Jobs(store).job(jid)
    assert j["state"] == "waiting_for_resources" and j["blocker"]["kind"] == "policy"
    policy.set_workspace_default(store.root, "local_preferred")
    assert jid in scheduler.wake(store)
