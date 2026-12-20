"""B4 follow-up items 2 and 3 (2 Dec 2026): approval in the chat for a client that shows the question to the person
(Claude Code), and the Luigi card for Claude Desktop. The agent can never produce an approval: forged, tampered,
replayed, swapped or expired answers are ignored, nothing in tool arguments approves, and the card's only action opens
the approval page."""
import asyncio
import json
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import Scope, approvals, inchat
from luigi.agent.mcp_server import build
from luigi.jobs import Jobs
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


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


def who(name):
    return types.Implementation(name=name, version="test")


def answering(decision, delay=0.0, action="accept"):
    async def cb(context, params):
        if delay:
            await asyncio.sleep(delay)
        assert "Will run:" in params.message and "Cost: no charge (runs on this Mac)" in params.message and "Data: Stays on this Mac" in params.message
        return types.ElicitResult(action=action, content={"decision": decision} if action == "accept" else None)
    return cb


def run(coro):
    return anyio.run(coro)


# ---------------------------------------------------------------- in-chat approval (Claude Code)
def test_person_approves_in_chat_and_the_call_goes_through(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering("Approve this change once", delay=2.1)) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    out = run(main)
    assert out["ok"] and out["data"]["job"].startswith("job_")
    a = approvals.get(ws["store"], out["data"]["approval"])
    assert a["via"] == "chat prompt (claude-code)" and a["status"] == "used" and a["actions"].get("exact")
    row = ws["store"].q1("SELECT client, args FROM tool_calls WHERE tool='approve_approval'")
    assert row["client"] == "person (chat prompt, claude-code)" and json.loads(row["args"])["flags"] == []
    assert ws["host"].links == []  # a client that asks in the chat does not get the page opened


def test_instant_answer_is_flagged_as_possibly_a_hook(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering("Approve this change once")) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    assert run(main)["ok"]
    row = ws["store"].q1("SELECT client, args FROM tool_calls WHERE tool='approve_approval'")
    assert row["client"].startswith("automatic answer?") and "hook" in json.loads(row["args"])["flags"][0]


def test_decline_in_chat(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering(None, action="decline")) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    out = run(main)
    assert out["error"]["details"]["declined"] and not Jobs(ws["store"]).list("demo")
    assert approvals.listing(ws["store"])[0]["status"] == "declined"


def _first_prompt(c, name="preview", args=None):
    return c.session.call_tool(name, args or {"project": "demo"}, allow_input_required=True)


def test_forged_tampered_swapped_and_replayed_answers_never_grant(ws):
    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering("Approve this change once")) as c:
            s = c.session
            first = await _first_prompt(c)
            assert isinstance(first, types.InputRequiredResult)
            key = next(iter(first.input_requests))
            yes = {key: types.ElicitResult(action="accept", content={"decision": "Approve this change once"})}
            # 1. an answer with no state, or a forged one, or a tampered one: asked again, nothing granted
            for state in (None, "forged.abc", first.request_state[:-2] + ("00" if first.request_state[-2:] != "00" else "11")):
                again = await s.call_tool("preview", {"project": "demo"}, input_responses=yes, request_state=state, allow_input_required=True)
                assert isinstance(again, types.InputRequiredResult)
            assert approvals.listing(store, status="granted") == []
            # 2. the state for preview used on start_render, or with other arguments: asked again
            swap = await s.call_tool("start_render", {"project": "demo"}, input_responses=yes, request_state=first.request_state, allow_input_required=True)
            assert isinstance(swap, types.InputRequiredResult)
            other = await s.call_tool("preview", {"project": "demo", "revision": 1}, input_responses=yes, request_state=first.request_state,
                                      allow_input_required=True)
            assert isinstance(other, types.InputRequiredResult)
            # 3. an answer under another key: asked again
            wrong = {"approve_apr_00000000000000ZZ": yes[key]}
            assert isinstance(await s.call_tool("preview", {"project": "demo"}, input_responses=wrong, request_state=first.request_state,
                                                allow_input_required=True), types.InputRequiredResult)
            # 4. the genuine answer works once; replaying the same state grants nothing more
            ok = await s.call_tool("preview", {"project": "demo"}, input_responses=yes, request_state=first.request_state)
            assert ok.structured_content["ok"]
            replay = await s.call_tool("preview", {"project": "demo"}, input_responses=yes, request_state=first.request_state, allow_input_required=True)
            assert isinstance(replay, types.InputRequiredResult)  # the exact grant was used; a new request is asked for
    run(main)
    assert len(Jobs(store).list("demo")) == 1


def test_another_client_identity_cannot_use_the_state(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering("Decline")) as c:
            first = await _first_prompt(c)
        key = next(iter(first.input_requests))
        yes = {key: types.ElicitResult(action="accept", content={"decision": "Approve this change once"})}
        async with Client(ws["srv"], client_info=who("claude-code-impostor"), elicitation_callback=answering("Decline")) as c2:
            return await c2.session.call_tool("preview", {"project": "demo"}, input_responses=yes, request_state=first.request_state,
                                              allow_input_required=True)
    run(main)
    assert approvals.listing(ws["store"], status="granted") == []


def test_arguments_cannot_approve_and_exact_grants_do_not_carry_over(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-code"), elicitation_callback=answering("Approve this change once", delay=0)) as c:
            forged = await c.call_tool("preview", {"project": "demo", "approved": True})
            assert forged.structured_content["error"]["code"] == "invalid_args"
            assert (await c.call_tool("preview", {"project": "demo"})).structured_content["ok"]
            second = await c.session.call_tool("start_render", {"project": "demo"}, allow_input_required=True)
            assert isinstance(second, types.InputRequiredResult)  # a different request is asked for again
    run(main)


def test_sealed_state_expires():
    s = inchat.Sealer()
    st = s.seal({"apr": "apr_x", "exp": time.time() - 1})
    assert s.open(st) is None and s.open(s.seal({"apr": "apr_x", "exp": time.time() + 60}))["apr"] == "apr_x"


def test_codex_and_desktop_fall_back_to_the_page(ws):
    async def main(name):
        async with Client(ws["srv"], client_info=who(name), elicitation_callback=answering("Approve this change once")) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    for name in ("codex-mcp-client", "claude-ai"):
        out = run(lambda n=name: main(n))
        assert out["error"]["code"] == "approval_required" and out["error"]["details"]["link"].startswith("http://127.0.0.1")
    assert approvals.listing(ws["store"], status="granted") == []


# ---------------------------------------------------------------- the card (Claude Desktop)
def test_card_tools_and_resources(ws):
    async def main():
        async with Client(ws["srv"], client_info=who("claude-ai")) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            res = await c.read_resource("ui://luigi/card.html")
            return tools, res
    tools, res = run(main)
    assert tools["open_approval_page"].meta["ui"]["visibility"] == ["app"]  # hidden from the model by the host
    assert tools["preview"].meta["ui"]["resourceUri"] == "ui://luigi/card.html"
    c0 = res.contents[0]
    assert c0.mime_type == "text/html;profile=mcp-app" and "ui/initialize" in c0.text
    import re
    called = set(re.findall(r'"tools/call",\s*\{\s*name:\s*"([a-z_]+)"', c0.text))
    # page, job, the Approve button, the question buttons (both need the nonce) and the review page buttons (PR 33 review 6)
    assert called == {"open_approval_page", "get_job", "approve_from_card", "answer_from_card", "open_luigi_page"}


def test_card_action_only_opens_the_page_and_never_grants(ws):
    from luigi.agent import card
    card._OPENED.clear()
    card._RECENT.clear()
    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=who("claude-ai")) as c:
            need = (await c.call_tool("preview", {"project": "demo"})).structured_content
            rid = need["error"]["details"]["request"]
            assert need["error"]["details"]["facts"]["cost"] == "no charge (runs on this Mac)"
            # whoever calls it, the model included, it only opens the page
            for args in ({"request": rid}, {"request": rid, "approve": True}, {"request": "apr_00000000000000ZZ"}):
                await c.call_tool("open_approval_page", args)
                assert approvals.get(store, rid)["status"] == "pending"
            return rid
    rid = run(main)
    assert ws["host"].opened == [rid]
    assert approvals.listing(store, status="granted") == []


def test_preview_video_reaches_the_card_only_for_a_finished_preview(ws, tmp_path):
    jobs = Jobs(ws["store"])
    jid = jobs.submit("demo", "preview", options={"approval": "apr_x", "actor": {"name": "claude-ai"}})
    mp4 = tmp_path / "p.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 100)
    jobs.set_state(jid, "completed", "done", outputs={"preview": str(mp4)})
    other = jobs.submit("demo", "render")

    async def main():
        async with Client(ws["srv"], client_info=who("claude-ai")) as c:
            ok = await c.read_resource(f"luigi-preview://{jid}")
            with pytest.raises(Exception):
                await c.read_resource(f"luigi-preview://{other}")
            return ok
    ok = run(main)
    assert ok.contents[0].mime_type == "video/mp4" and ok.contents[0].blob
