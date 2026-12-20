"""PR 29 review (2 Dec 2026): the routine choice is shown in full and stays routine; a possibly automatic answer never
gets the routine choice; the client must be exactly Claude Code; no session minted from the raw token goes unflagged;
the card's action is rate-limited and not offered to clients that prompt in the chat; the preview video follows the
data policy and is recorded."""
import asyncio
import json
import sys
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import Scope, activity, approvals
from luigi.agent.mcp_server import build
from luigi.jobs import Jobs
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402

ONCE = "Approve this change once"


class FakeHost:
    def __init__(self):
        self.links, self.opened = [], []

    def link(self, rid):
        self.links.append(rid)
        return f"http://127.0.0.1:1/agents#{rid}"

    def open_page(self, rid=None):
        self.opened.append(rid)
        return True


@pytest.fixture
def ws(tmp_path):
    store = Store(tmp_path / "ws")
    r, ids, _ = make_project(Service(store), tmp_path)
    host = FakeHost()
    srv = build(store, Scope(projects={"demo"}), start_worker=lambda s: None, host=host)
    return {"store": store, "srv": srv, "host": host, "ids": ids, "r": r}


def confirm_on_page(store):
    """A person confirmed an earlier request on the page in this session (needed before the chat offers routine)."""
    pid = store.project("demo")["id"]
    activity.record_local(store, "person (web panel)", "approve_approval", "confirmed on the page", project=pid, args={"origin": {}, "flags": []})


def who(name):
    return types.Implementation(name=name, version="t")


def routine_label(params):
    enum = params.requested_schema["properties"]["decision"]["enum"]
    return next((e for e in enum if e.startswith("Approve routine")), None)


def answer(pick, delay=2.2, seen=None):
    async def cb(context, params):
        if seen is not None:
            seen.append(params)
        await asyncio.sleep(delay)
        choice = routine_label(params) if pick == "routine" else pick
        if choice is None:
            return types.ElicitResult(action="decline")
        return types.ElicitResult(action="accept", content={"decision": choice})
    return cb


# 1: the routine choice says exactly what it covers, and covers only that
def test_1_routine_on_a_preview_does_not_cover_a_render(ws):
    seen = []
    confirm_on_page(ws["store"])

    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answer("routine", seen=seen)) as c:
            assert (await c.call_tool("preview", {"project": "demo"})).structured_content["ok"]
            nxt = await c.session.call_tool("start_render", {"project": "demo"}, allow_input_required=True)
            return nxt
    nxt = anyio.run(main)
    assert isinstance(nxt, types.InputRequiredResult)  # a render is not routine: asked again
    form = seen[0].message
    label = routine_label(seen[0])
    for must in ("12 hours", "previews", "adding footage", "USD 0.00", "renders are not included"):
        assert must in form or must in label, must
    g = approvals.listing(ws["store"], status="granted")[0]
    assert g["actions"]["jobs"] == ["ingest", "preview"] and g["max_spend_usd"] == 0.0


def test_1_routine_is_not_offered_for_non_routine_requests_and_never_unions_them(ws):
    confirm_on_page(ws["store"])
    seen = []

    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answer(ONCE, seen=seen)) as c:
            await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": ws["r"]["revision"],
                                                   "ops": [{"op": "project.set", "name": "Renamed"}]})
            await c.call_tool("preview", {"project": "demo"})
    anyio.run(main)
    assert routine_label(seen[0]) is None  # a project.set request: once or decline only
    assert routine_label(seen[1]) is not None  # control: a routine request in the same session does get the choice
    rename = next(a for a in approvals.listing(ws["store"]) if "project.*" in a["actions"]["ops"])
    assert rename["actions"].get("exact") and rename["status"] == "used"  # granted once, exactly; nothing routine added


# 3: exact client match; a possibly automatic answer never gets the routine choice
def test_3_only_the_exact_client_name_prompts(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code-impostor"), elicitation_callback=answer(ONCE)) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    out = anyio.run(main)
    assert out["error"]["code"] == "approval_required" and out["error"]["details"]["link"]


def test_3_fast_routine_answer_does_not_grant_and_fast_once_stays_flagged(ws):
    confirm_on_page(ws["store"])

    async def fast_routine():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answer("routine", delay=0)) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    out = anyio.run(fast_routine)
    assert out["ok"] is False and out["error"]["code"] == "approval_required" and out["error"]["details"]["link"]
    assert approvals.listing(ws["store"], status="granted") == []

    async def fast_once():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answer(ONCE, delay=0)) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    assert anyio.run(fast_once)["ok"]
    snap = activity.snapshot(ws["store"])
    assert snap["flagged"] and "hook" in snap["flagged"][0]["flags"][0]


# 2: nothing turns the raw token into an unflagged session
def test_2_no_token_on_disk_and_no_code_minting(tmp_path):
    from luigi.agent.panel_host import PanelHost
    store = Store(tmp_path / "ws")
    host = PanelHost(store.root, open_browser=lambda u: True, notify=lambda *a: None)
    host.ensure()
    try:
        assert not (store.root / ".luigi" / "panel.json").exists()
        assert not any(host._studio.token in f.read_text(errors="ignore") for f in (store.root / ".luigi").glob("*") if f.is_file() and f.suffix != ".db")
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", host.port, timeout=5)
        c.request("POST", "/api/code", body=b"{}", headers={"Host": f"127.0.0.1:{host.port}", "Content-Type": "application/json",
                                                           "X-Luigi-Token": host._studio.token})
        assert c.getresponse().status == 404
    finally:
        host.close()


# minors
def test_card_action_not_offered_to_chat_clients_and_rate_limited(ws):
    from luigi.agent import card
    card._OPENED.clear()
    card._RECENT.clear()
    async def tools(name):
        async with Client(ws["srv"], client_info=who(name), elicitation_callback=answer(ONCE)) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert "open_approval_page" not in anyio.run(lambda: tools("claude-code"))
    assert "open_approval_page" in anyio.run(lambda: tools("claude-ai"))

    async def spam():
        async with Client(ws["srv"], client_info=who("claude-ai")) as c:
            rid = (await c.call_tool("preview", {"project": "demo"})).structured_content["error"]["details"]["request"]
            for _ in range(5):
                await c.call_tool("open_approval_page", {"request": rid})
            return rid
    rid = anyio.run(spam)
    assert ws["host"].opened == [rid]


def test_notifications_and_opened_tabs_are_rate_limited(tmp_path):
    from luigi.agent.panel_host import PanelHost
    notes, opened = [], []
    host = PanelHost(tmp_path, open_browser=lambda u: opened.append(u) or True, notify=lambda *a: notes.append(a))
    try:
        for i in range(6):
            host.link(f"apr_{i}")
        assert len(opened) == 1 and len(notes) == 1
    finally:
        host.close()


def test_preview_video_follows_the_policy_and_is_recorded(ws, tmp_path):
    from luigi.resources import policy
    jobs = Jobs(ws["store"])
    jid = jobs.submit("demo", "preview", options={"approval": "apr_x", "actor": {"name": "claude-ai"}})
    mp4 = tmp_path / "p.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 100)
    jobs.set_state(jid, "completed", "done", outputs={"preview": str(mp4)})

    async def read():
        async with Client(ws["srv"], client_info=who("claude-ai")) as c:
            return await c.read_resource(f"luigi-preview://{jid}")
    anyio.run(read)
    row = ws["store"].q1("SELECT host, kind, bytes FROM egress WHERE kind='media'")
    assert row and row["host"].startswith("client:claude-ai") and row["bytes"] == mp4.stat().st_size
    policy.set_workspace_default(ws["store"].root, "local_only")
    with pytest.raises(Exception):
        anyio.run(read)


def test_flagged_grants_show_prominently_on_the_page(ws):
    """A flagged grant is returned by the page's API in its own list (drawn as a banner above everything), while an
    unflagged one is not."""
    import http.client

    from luigi.agent.panel_host import PanelHost
    pid = ws["store"].project("demo")["id"]
    bad = approvals.request(ws["store"], pid, 2, set(), "preview", "flag me", {"kind": "agent", "name": "a"}, "local_preferred")
    good = approvals.request(ws["store"], pid, 2, set(), "ingest", "fine", {"kind": "agent", "name": "a"}, "local_preferred")
    activity.record_answer(ws["store"], approvals.grant(ws["store"], bad["id"], "human:t", "test"), "approve", {"auth": "raw token"}, bad["created"])
    gg = approvals.grant(ws["store"], good["id"], "human:t", "test")
    activity.record_local(ws["store"], "person (web panel)", "approve_approval", "ok", project=pid, approval=gg["id"], args={"origin": {}, "flags": []})
    host = PanelHost(ws["store"].root, open_browser=lambda u: True, notify=lambda *x: None)
    host.ensure()
    try:
        c = http.client.HTTPConnection("127.0.0.1", host.port, timeout=5)
        c.request("GET", "/api/agents", headers={"Host": f"127.0.0.1:{host.port}", "X-Luigi-Token": host._studio.token})
        d = json.loads(c.getresponse().read())
        assert [f["id"] for f in d["flagged"]] == [bad["id"]]
        c.request("GET", f"/agents?t={host._studio.token}", headers={"Host": f"127.0.0.1:{host.port}"})
        page = c.getresponse().read().decode()
        assert page.index('id="flaggedBanner"') < page.index('id="hPending"')  # above the requests
    finally:
        host.close()
