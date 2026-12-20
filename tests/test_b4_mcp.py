"""B4.7 client conformance over the real MCP SDK (2.3.0, protocol 2026-07-28): every tool listed with its schema,
results as structured content, the Tasks extension for clients that declare it and plain job tools for every client,
and a real stdio server killed mid-job with a fresh client recovering the same job."""
import json
import os
import sys
import time
from pathlib import Path

import anyio
import pytest

mcp = pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.shared.exceptions import MCPError  # noqa: E402

from luigi.agent import TOOLS, Scope, approvals  # noqa: E402
from luigi.agent.cli import ROUTINE_JOBS, ROUTINE_OPS  # noqa: E402
from luigi.agent.mcp_server import TASKS, build  # noqa: E402
from luigi.jobs import Jobs, Worker  # noqa: E402
from luigi.project import Store  # noqa: E402
from luigi.project.service import Service  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import b4_client as tc  # noqa: E402
from b1_fixtures import make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_JOB_ENGINES", "ingest=b4_engines:FakeIngest")
    store = Store(tmp_path / "ws")
    r, ids, files = make_project(Service(store), tmp_path)
    return {"store": store, "r": r, "ids": ids, "files": files, "tmp": tmp_path}


def approve_all(store, name="conformance"):
    pid = store.project("demo")["id"]
    head = store.project("demo")["head"]
    a = approvals.request(store, pid, head, set(), "render", "test", {"kind": "agent", "name": name}, "local_preferred")
    return approvals.grant(store, a["id"], "human:tester", "test", extra_ops=ROUTINE_OPS, extra_jobs=ROUTINE_JOBS)


def body(res):
    return res.structured_content


def test_every_tool_is_listed_and_results_are_structured(ws):
    srv = build(ws["store"], Scope(projects={"demo"}), start_worker=lambda s: None)

    async def main():
        async with Client(srv, client_info=mcp.types.Implementation(name="conformance", version="1")) as c:
            assert c.protocol_version == "2026-07-28" and TASKS in (c.server_capabilities.extensions or {})
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert set(tools) == set(TOOLS) | {"open_approval_page"}  # the card's app-only action
            assert tools["get_job"].annotations.read_only_hint and not tools["apply_edit_batch"].annotations.read_only_hint
            assert tools["apply_edit_batch"].input_schema["required"] == ["project", "expected_revision", "ops"]
            res = await c.call_tool("read_timeline", {"project": "demo"})
            assert not res.is_error and body(res)["data"]["revision"] == ws["r"]["revision"]
            assert json.loads(res.content[0].text)["ok"] is True
            stale = await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": 1, "ops": [{"op": "caption.set_text", "id": ws["ids"]["c1"], "text": "x"}]})
            assert stale.is_error and body(stale)["error"]["code"] in ("stale_revision", "approval_required")
    anyio.run(main)
    row = ws["store"].q1("SELECT client FROM tool_calls WHERE tool='read_timeline'")
    assert row["client"].startswith("conformance")


def test_plain_client_gets_a_job_id_and_tasks_client_gets_a_task(ws):
    store = ws["store"]
    approve_all(store)
    srv = build(store, Scope(projects={"demo"}), start_worker=lambda s: None)

    async def main():
        who = mcp.types.Implementation(name="conformance", version="1")
        async with Client(srv, client_info=who) as plain:
            res = await plain.call_tool("preview", {"project": "demo"})
            assert not res.is_error and body(res)["data"]["job"].startswith("job_")
            with pytest.raises(MCPError) as e:
                await tc.get(plain.session, body(res)["data"]["job"])
            assert e.value.error.code == -32021
            plain_job = body(res)["data"]["job"]
        async with Client(srv, extensions=[tc.TasksClient()], client_info=who) as c:
            h = await c.session.call_tool("preview", {"project": "demo"}, allow_claimed=True)
            assert isinstance(h, tc.TaskHandle) and h.status == "working" and h.task_id.startswith("job_")
            t = await tc.get(c.session, h.task_id)
            assert t["status"] == "working" and t["pollIntervalMs"] and "preview of revision" in t["statusMessage"]
            # the same job through the plain tools
            j = await c.call_tool("get_job", {"job": h.task_id})
            assert body(j)["data"]["state"] == "queued"
            # a decision the job waits on becomes input_required; tasks/update answers it
            Jobs(store).decide(h.task_id, "ending", "Which end card?", ["A", "B"], None, True)
            Jobs(store).set_state(h.task_id, "waiting_for_input", "decision ending")
            t = await tc.get(c.session, h.task_id)
            assert t["status"] == "input_required" and t["inputRequests"]["ending"]["params"]["requestedSchema"]["properties"]["choice"]["enum"] == ["A", "B"]
            assert (await tc.update(c.session, h.task_id, {"ending": {"action": "accept", "content": {"choice": "B"}}}))["resultType"] == "complete"
            assert (await tc.get(c.session, h.task_id))["status"] == "working"
            await tc.cancel(c.session, h.task_id)
            assert (await tc.get(c.session, h.task_id))["status"] == "cancelled"
            with pytest.raises(MCPError) as e:
                await tc.get(c.session, "job_00000000000000ZZ")
            assert e.value.error.code == -32602
            # a plain client's job is visible to the tasks client too
            assert (await tc.get(c.session, plain_job))["status"] == "working"
    anyio.run(main)


def test_ingest_task_completes_with_its_result(ws):
    store = ws["store"]
    approve_all(store)
    foot = ws["tmp"] / "footage"
    foot.mkdir()
    import b1_fixtures
    f = b1_fixtures.clip(foot / "t.mp4", 2.0, (80, 80, 80))
    srv = build(store, Scope(projects={"demo"}, media_roots=[foot]), start_worker=lambda s: None)

    async def main():
        async with Client(srv, extensions=[tc.TasksClient()]) as c:
            h = await c.session.call_tool("ingest_assets", {"project": "demo", "files": [{"path": str(f)}]}, allow_claimed=True)
            await anyio.to_thread.run_sync(lambda: Worker(store).run_once())
            t = await tc.get(c.session, h.task_id)
            assert t["status"] == "completed", t
            data = t["result"]["structuredContent"]["data"]
            assert data["state"] == "completed" and {e["capability"] for e in data["outputs"]["evidence"]} == {"transcript", "shots", "observe"}
            hits = await c.call_tool("search_media", {"project": "demo", "kind": "shots"})
            assert len(body(hits)["data"]["hits"]) == 2
    anyio.run(main)


def _server(ws, extra_env=None):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE.parent), str(HERE)]), "LUIGI_JOB_ENGINES": "ingest=b4_engines:FakeIngest",
           **(extra_env or {})}
    return StdioServerParameters(command=sys.executable, args=["-m", "luigi", "-w", str(ws["store"].root), "mcp", "--project", "demo",
                                                               "--media-root", str(ws["tmp"] / "footage")], env=env)


def test_stdio_server_survives_a_dropped_connection(ws):
    """A real `luigi mcp` subprocess: start an ingest, drop the connection (the server process ends), connect a new
    client with no memory, and follow the same job id to completion. A retried submit with the same request id returns
    the same job."""
    store = ws["store"]
    approve_all(store)
    foot = ws["tmp"] / "footage"
    foot.mkdir()
    import b1_fixtures
    f = b1_fixtures.clip(foot / "t.mp4", 2.0, (80, 80, 80))
    args = {"project": "demo", "files": [{"path": str(f)}], "client_request_id": "ing-1"}

    async def first():
        async with Client(_server(ws), client_info=mcp.types.Implementation(name="claude-code", version="test")) as c:
            res = await c.call_tool("ingest_assets", args)
            assert not res.is_error, body(res)
            return body(res)["data"]["job"]

    async def second(jid):
        async with Client(_server(ws), client_info=mcp.types.Implementation(name="claude-code", version="test")) as c:
            again = await c.call_tool("ingest_assets", args)
            assert body(again)["data"]["job"] == jid and body(again)["replayed_from"]
            for _ in range(120):
                st = body(await c.call_tool("get_job", {"job": jid}))["data"]
                if st["final"]:
                    return st
                await anyio.sleep(0.5)
            return st

    jid = anyio.run(first)
    st = anyio.run(second, jid)
    assert st["state"] == "completed", st
    assert len([r for r in store.q("SELECT id FROM jobs WHERE kind='ingest'")]) == 1
    time.sleep(0.2)
