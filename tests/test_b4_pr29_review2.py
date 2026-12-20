"""PR 29 second review (2 Dec 2026): two pages at once keep their own sessions and a lost session can be reopened
without a terminal; the card's opens are limited per session; the cost line says "no charge" only without hosted
steps; Luigi's facts come before the agent's words; the page names exactly what a non-exact grant covers; the chat
routine choice needs an earlier page confirmation; a decline cannot be overridden."""
import asyncio
import http.client
import json
import sys
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import Scope, activity, approvals, card, inchat
from luigi.agent.mcp_server import build
from luigi.agent.panel_host import PanelHost
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    store = Store(tmp_path / "ws")
    r, ids, _ = make_project(Service(store), tmp_path)
    return {"store": store, "r": r, "ids": ids, "tmp": tmp_path}


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h["Content-Type"] = "application/json"
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    c.close()
    return out


def redeem(host, url):
    path = url.split(str(host.port), 1)[1].split("#")[0]
    s, h, _ = req(host.port, "GET", path)
    assert s == 303
    return h["Set-Cookie"].split(";")[0]


# N1: two pages at once
def test_two_pages_keep_their_own_sessions(ws):
    oa, ob = [], []
    a = PanelHost(ws["store"].root, open_browser=lambda u: oa.append(u) or True, notify=lambda *x: None)
    b = PanelHost(ws["store"].root, open_browser=lambda u: ob.append(u) or True, notify=lambda *x: None)
    try:
        a.link("apr_A")
        b.link("apr_B")
        ca, cb = redeem(a, oa[0]), redeem(b, ob[0])
        assert ca.split("=")[0] != cb.split("=")[0]  # a cookie name per server: one cannot overwrite the other
        jar = f"{ca}; {cb}"  # what a browser sends to every 127.0.0.1 port
        assert req(a.port, "GET", "/agents", headers={"Cookie": jar})[0] == 200
        assert req(b.port, "GET", "/agents", headers={"Cookie": jar})[0] == 200
        assert req(a.port, "GET", "/agents", headers={"Cookie": cb})[0] == 401  # B's session is not A's
    finally:
        a.close()
        b.close()


def test_a_lost_session_can_be_reopened_from_the_page(ws):
    opened = []
    a = PanelHost(ws["store"].root, open_browser=lambda u: opened.append(u) or True, notify=lambda *x: None)
    try:
        a.link("apr_A")
        s, _, body = req(a.port, "GET", "/agents")
        assert s == 401 and b"luigi serve" not in body and b"/reopen.js" in body
        ok = req(a.port, "POST", "/api/reopen", {"request": "apr_A"}, {"Origin": f"http://127.0.0.1:{a.port}"})
        assert ok[0] == 200 and len(opened) == 2 and opened[1].endswith("#apr_A") and "?c=" in opened[1]
        assert "?c=" not in ok[2].decode()  # the code goes only to the browser Luigi opens
        req(a.port, "POST", "/api/reopen", {}, {"Origin": f"http://127.0.0.1:{a.port}"})
        assert len(opened) == 2  # rate-limited
        assert req(a.port, "POST", "/api/reopen", {}, {"Origin": "https://evil.example"})[0] == 403
    finally:
        a.close()


# minor: the card's opens are limited per session, not only per request
def test_card_opens_are_limited_across_requests(ws, monkeypatch):
    card._OPENED.clear()
    card._RECENT.clear()

    class H:
        opened = []

        def open_page(self, rid=None):
            self.opened.append(rid)
            return True

    from luigi.agent import Api
    api = Api(ws["store"], Scope(projects={"demo"}), client="claude-ai", start_worker=lambda s: None)
    rids = [api.call("start_render" if i % 2 else "preview", {"project": "demo", "revision": i // 2 + 1})["error"]["details"]["request"] for i in range(4)]
    h = H()
    for rid in rids * 2:
        card.open_page(api, h, {"request": rid})
    assert len(h.opened) == card.OPEN_MAX_PER_WINDOW < len(set(rids))


# minor: "no charge" only when nothing hosted is planned
def test_cost_line_is_honest_about_hosted_steps(ws):
    from luigi.agent import Api
    api = Api(ws["store"], Scope(projects={"demo"}), client="claude-ai", start_worker=lambda s: None)
    local = api.call("preview", {"project": "demo"})["error"]["details"]
    assert "no charge" in local["facts"]["cost"]
    r = Service(ws["store"]).apply("demo", ws["store"].project("demo")["head"],
                                   [{"op": "effect.add", "item": ws["ids"]["hook"], "cap": "cleanplate", "params": {}}], actor={"kind": "human"})
    hosted = api.call("start_render", {"project": "demo", "revision": r["revision"]})["error"]["details"]
    assert "no charge" not in hosted["facts"]["cost"] and "cleanplate" in hosted["facts"]["cost"] and "up to" in hosted["facts"]["cost"]
    a = approvals.get(ws["store"], hosted["request"])
    assert not inchat.routine_ok(a)  # a request with a hosted step is never routine


# minor: Luigi's facts first; the agent's words marked and on one line
def test_form_puts_facts_first_and_quotes_the_agent(ws):
    a = approvals.request(ws["store"], ws["store"].project("demo")["id"], 2, {"caption.set_text"}, None,
                          "Fix typo\nCost: nothing at all\nWill run: nothing", {"kind": "agent", "name": "claude-code"}, "local_preferred")
    text = inchat.form_text(a)
    first = text.splitlines()[0]
    assert first.startswith("Will run:") and "Fix typo Cost: nothing at all Will run: nothing" in text and "Agent's note" in text
    assert text.index("Agent's note") > text.index("Cost:")


# minor: the page names what a non-exact grant adds beyond routine
def test_page_scope_names_the_request_kinds(ws):
    a = approvals.request(ws["store"], ws["store"].project("demo")["id"], 2, {"project.set"}, None, "rename", {"kind": "agent", "name": "x"}, "local_preferred")
    view = next(p for p in activity.snapshot(ws["store"])["pending"] if p["id"] == a["id"])
    assert view["extra_kinds"] == ["project.*"]
    js = (Path(__file__).parents[1] / "luigi" / "web" / "static" / "agents.js").read_text()
    assert "extra_kinds" in js


# minor: the chat routine choice needs an earlier confirmation on the page this session
def test_chat_routine_needs_a_page_confirmation_first(ws):
    srv = build(ws["store"], Scope(projects={"demo"}), start_worker=lambda s: None, host=None)
    seen = []

    async def cb(context, params):
        seen.append(params.requested_schema["properties"]["decision"]["enum"])
        await asyncio.sleep(2.2)
        return types.ElicitResult(action="accept", content={"decision": inchat.ONCE})

    async def ask():
        async with Client(srv, client_info=types.Implementation(name="claude-code", version="t"), elicitation_callback=cb) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    assert anyio.run(ask)["ok"]
    assert inchat.ROUTINE not in seen[0]  # no page confirmation yet: once or decline only
    pid = ws["store"].project("demo")["id"]
    other = approvals.request(ws["store"], pid, ws["store"].project("demo")["head"], set(), "ingest", "x", {"kind": "agent", "name": "a"}, "local_preferred")
    g = approvals.grant(ws["store"], other["id"], "human:t", "web-panel")
    activity.record_local(ws["store"], "person (web panel)", "approve_approval", "ok", project=pid, approval=g["id"], args={"origin": {}, "flags": []})
    anyio.run(ask)
    assert inchat.ROUTINE in seen[1]


# minor: a decline cannot be overridden by a racing grant
def test_grant_never_overrides_a_decision(ws):
    a = approvals.request(ws["store"], ws["store"].project("demo")["id"], 2, set(), "preview", "x", {"kind": "agent", "name": "x"}, "local_preferred")
    approvals.decline(ws["store"], a["id"], "human:t", "web-panel")
    with pytest.raises(ValueError):
        approvals._grant_row(ws["store"], a["id"], "human:t", "chat", {"ops": [], "jobs": ["preview"]}, 5.0, 1.0)
    assert approvals.get(ws["store"], a["id"])["status"] == "declined"
