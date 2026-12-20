"""The Approve button on the Claude Desktop card (Ravindra's choice, 2 Dec 2026). Closed: no nonce, a wrong, forged,
reused, expired or swapped nonce, another client, a choice not offered, repeated failures, and clients other than
Claude Desktop. Stated, not hidden: whoever calls `approve_from_card` with the card's nonce approves, so the protection
rests on Claude Desktop keeping the result's `_meta` and the app-only tool away from the model."""
import json
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import Api, Scope, activity, approvals, card, inchat
from luigi.agent.mcp_server import build
from luigi.jobs import Jobs
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    card._FAILS.clear()
    store = Store(tmp_path / "ws")
    make_project(Service(store), tmp_path)
    srv = build(store, Scope(projects={"demo"}), start_worker=lambda s: None, host=None)
    return {"store": store, "srv": srv}


def desktop():
    return types.Implementation(name="claude-ai", version="t")


async def ask(c, tool="preview"):
    res = await c.call_tool(tool, {"project": "demo"})
    return res, res.structured_content, (res.meta or {}).get("luigi/card", {}).get("nonce")


def test_desktop_gets_the_button_with_a_nonce_outside_the_text(ws):
    async def main():
        async with Client(ws["srv"], client_info=desktop()) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            res, out, nonce = await ask(c)
            return tools, res, out, nonce
    tools, res, out, nonce = anyio.run(main)
    assert tools["approve_from_card"].meta["ui"]["visibility"] == ["app"]
    assert nonce and nonce not in res.content[0].text and nonce not in json.dumps(out)  # not in what the model reads
    assert [ch["id"] for ch in out["error"]["details"]["card"]["choices"]] == ["once", "decline"]  # no routine without a page confirmation


@pytest.mark.parametrize("name", ["claude-code", "codex-mcp-client", "claude-ai-impostor"])
def test_other_clients_have_no_button(ws, name):
    async def main():
        kw = {"elicitation_callback": (lambda ctx, p: None)} if name == "claude-code" else {}
        async with Client(ws["srv"], client_info=types.Implementation(name=name, version="t"), **kw) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            r = await c.call_tool("approve_from_card", {"request": "apr_x", "nonce": "x", "choice": "once"})
            return names, r
    names, r = anyio.run(main)
    assert "approve_from_card" not in names and approvals.listing(ws["store"], status="granted") == []


def test_the_card_approves_once_and_the_call_then_goes_through(ws):
    async def main():
        async with Client(ws["srv"], client_info=desktop()) as c:
            _, out, nonce = await ask(c)
            rid = out["error"]["details"]["request"]
            yes = await c.call_tool("approve_from_card", {"request": rid, "nonce": nonce, "choice": "once"})
            again = await c.call_tool("preview", {"project": "demo"})
            return rid, yes.structured_content, again.structured_content
    rid, yes, again = anyio.run(main)
    assert yes["ok"] and yes["status"] == "approved" and again["ok"]
    assert approvals.get(ws["store"], rid)["via"] == "chat card (Claude Desktop)"
    row = ws["store"].q1("SELECT client FROM tool_calls WHERE tool='approve_approval'")
    assert row["client"] == "chat card, Claude Desktop"
    assert activity.answer_origin(ws["store"], rid)["by"] == "chat card, Claude Desktop"


def test_closed_paths_never_grant(ws):
    async def main():
        async with Client(ws["srv"], client_info=desktop()) as c:
            _, out, nonce = await ask(c)
            rid = out["error"]["details"]["request"]
            _, out2, nonce2 = await ask(c, "start_render")
            rid2 = out2["error"]["details"]["request"]
            results = []
            for args in ({"request": rid, "choice": "once"},                                   # no nonce
                         {"request": rid, "nonce": "forged.abc", "choice": "once"},            # forged
                         {"request": rid, "nonce": nonce[:-1] + ("0" if nonce[-1] != "0" else "1"), "choice": "once"},  # tampered: the last character always differs
                         {"request": rid2, "nonce": nonce, "choice": "once"},                  # another request's nonce
                         {"request": rid, "nonce": nonce, "choice": "routine"}):               # a choice not offered
                results.append((await c.call_tool("approve_from_card", args)).structured_content)
            return rid, rid2, nonce, results
    rid, rid2, nonce, results = anyio.run(main)
    assert all(not r.get("ok") for r in results)
    assert approvals.get(ws["store"], rid)["status"] == "pending" and approvals.get(ws["store"], rid2)["status"] == "pending"


def test_reused_expired_other_client_and_rate_limit(ws):
    store = ws["store"]
    srv_api = Api(store, Scope(projects={"demo"}), client="claude-ai", start_worker=lambda s: None)
    rid = srv_api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    req = approvals.get(store, rid)
    sealer = inchat.Sealer()
    n = card.nonce(sealer, req, "claude-ai", card.choices(store, sealer, req))
    other = Api(store, Scope(projects={"demo"}), client="someone-else", start_worker=lambda s: None)
    assert not card.approve(other, sealer, {"request": rid, "nonce": n, "choice": "once"})["ok"]  # another client
    old = sealer.seal({"kind": "card", "apr": rid, "plan": req.get("plan_sha"), "client": "claude-ai", "issued": time.time() - 900, "exp": time.time() - 1})
    assert not card.approve(srv_api, sealer, {"request": rid, "nonce": old, "choice": "once"})["ok"]  # expired
    assert card.approve(srv_api, sealer, {"request": rid, "nonce": n, "choice": "decline"})["ok"]
    assert not card.approve(srv_api, sealer, {"request": rid, "nonce": n, "choice": "once"})["ok"]  # reused, and already answered
    assert approvals.get(store, rid)["status"] == "declined"
    with store.tx() as db:  # past the cooldown after a decline
        db.execute("UPDATE approvals SET decided=decided-120 WHERE id=?", (rid,))
    rid2 = srv_api.call("start_render", {"project": "demo"})["error"]["details"]["request"]
    req2 = approvals.get(store, rid2)
    n2 = card.nonce(sealer, req2, "claude-ai", card.choices(store, sealer, req2))
    for _ in range(card.FAIL_MAX):
        card.approve(srv_api, sealer, {"request": rid2, "nonce": "bad.x", "choice": "once"})
    locked = card.approve(srv_api, sealer, {"request": rid2, "nonce": "bad.y", "choice": "once"})
    assert "too many failed attempts" in locked["error"]["message"]  # junk is locked out for a minute
    assert card.approve(srv_api, sealer, {"request": rid2, "nonce": n2, "choice": "once"})["ok"]  # the person's real press is not (review 4)


def test_render_button_names_the_amount_only_when_it_can_cost(ws, monkeypatch):
    async def main():
        async with Client(ws["srv"], client_info=desktop()) as c:
            _, local, _ = await ask(c, "start_render")
            monkeypatch.setattr(Api, "_hosted_steps", lambda self, p, rev: ["cleanplate"])
            _, hosted, _ = await ask(c, "start_render")
            return local, hosted
    local, hosted = anyio.run(main)
    assert local["error"]["details"]["card"]["choices"][0]["label"] == "Approve once"  # a local render costs nothing (review 4)
    assert "no charge" in local["error"]["details"]["facts"]["cost"]
    assert hosted["error"]["details"]["card"]["choices"][0]["label"] == "Approve once (up to USD 5.00)"
    f = hosted["error"]["details"]["facts"]
    assert "no charge" not in f["cost"] and "cleanplate" in f["data"] and "Stays on this Mac" not in f["data"]


def test_known_gap_whoever_has_the_nonce_approves(ws):
    """Written down, not hidden: Luigi cannot tell who pressed. A caller that has the card's nonce (which Claude Desktop is
    expected, not required, to keep from the model) approves exactly that one request, once."""
    store = ws["store"]
    api = Api(store, Scope(projects={"demo"}), client="claude-ai", start_worker=lambda s: None)
    rid = api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    sealer = inchat.Sealer()
    req = approvals.get(store, rid)
    n = card.nonce(sealer, req, "claude-ai", card.choices(store, sealer, req))
    assert card.approve(api, sealer, {"request": rid, "nonce": n, "choice": "once"})["ok"]
    assert approvals.get(store, rid)["actions"].get("exact")  # one request, once: never more than what the card showed
    assert not Jobs(store).list("demo")
