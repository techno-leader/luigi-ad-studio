"""B4 follow-up (2 Dec 2026): no terminal step. The MCP server starts the approval page itself, reuses one that is
running for the workspace, returns a secret-free link to the exact request, opens the browser once with a one-time
code, and stops cleanly. Also: expected cost apart from the cap, readiness instead of raw packs, a link not a command."""
import http.client
import json
import sys
from pathlib import Path

import anyio
import pytest

from luigi.agent import Api, Scope, approvals
from luigi.agent.panel_host import PanelHost
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    store = Store(tmp_path / "ws")
    r, ids, _ = make_project(Service(store), tmp_path)
    return {"store": store, "r": r, "ids": ids}


class Fake:
    def __init__(self):
        self.opened, self.notes = [], []

    def open(self, url):
        self.opened.append(url)
        return True

    def notify(self, title, text):
        self.notes.append(title)


def get(port, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    c.close()
    return out


def test_page_starts_links_open_once_and_closes(ws):
    f = Fake()
    host = PanelHost(ws["store"].root, open_browser=f.open, notify=f.notify)
    url = host.link("apr_TESTONE")
    assert url == f"http://127.0.0.1:{host.port}/agents#apr_TESTONE" and "?c=" not in url  # nothing secret for the agent
    assert not (ws["store"].root / ".luigi" / "panel.json").exists()  # nothing about the page or its token on disk
    assert len(f.opened) == 1 and "/agents?c=" in f.opened[0] and f.opened[0].endswith("#apr_TESTONE")
    s, h, _ = get(host.port, f.opened[0].split(str(host.port), 1)[1].split("#")[0])
    assert s == 303 and f"luigi_s_{host.port}=" in h["Set-Cookie"]  # the code the browser got works once
    host.link("apr_TESTTWO")
    assert len(f.opened) == 1 and f.notes == ["Luigi needs your approval"]  # later requests: a notification
    port = host.port
    host.close()
    with pytest.raises(OSError):
        get(port, "/agents.css")


def test_one_page_per_server_reused_within_the_session(ws):
    """Two Luigi servers (say Claude Desktop and Claude Code) each get their own page on their own port, so they never
    clash; within one server the page is started once and reused."""
    f1, f2 = Fake(), Fake()
    h1 = PanelHost(ws["store"].root, open_browser=f1.open, notify=f1.notify)
    h2 = PanelHost(ws["store"].root, open_browser=f2.open, notify=f2.notify)
    try:
        p1, p2 = h1.ensure(), h2.ensure()
        assert p1 and p2 and p1 != p2 and h1.ensure() == p1
        assert get(p1, "/agents.css")[0] == 200 and get(p2, "/agents.css")[0] == 200
    finally:
        h1.close()
        h2.close()


def test_mcp_approval_message_carries_a_link_and_honest_cost(ws):
    from mcp import Client

    from luigi.agent.mcp_server import build
    f = Fake()
    host = PanelHost(ws["store"].root, open_browser=f.open, notify=f.notify)
    srv = build(ws["store"], Scope(projects={"demo"}), start_worker=lambda s: None, host=host)

    async def main():
        async with Client(srv) as c:
            return (await c.call_tool("preview", {"project": "demo"})).structured_content
    try:
        out = anyio.run(main)
    finally:
        host.close()
    e = out["error"]
    assert e["code"] == "approval_required" and e["details"]["link"].endswith("#" + e["details"]["request"])
    assert e["details"]["link"] in e["fix"] and "luigi serve" not in e["fix"] and "luigi approve" not in e["fix"]
    assert e["details"]["expected_usd"] == 0.0 and e["details"]["max_spend_usd"] == approvals.DEFAULT_MAX_SPEND_USD
    assert "no charge (runs on this Mac)" in e["details"]["summary"]
    assert "up to USD" not in json.dumps(out) and len(f.opened) == 1


def test_capabilities_report_readiness_not_packs(ws):
    api = Api(ws["store"], Scope(projects={"demo"}), client="agent-a", start_worker=lambda s: None)
    cap = api.call("list_capabilities")["data"]
    assert "packs" not in cap and cap["readiness"]["projects"]["demo"]["status"] in ("ready", "fixable", "blocking")
    from luigi.resources import preflight
    doc = ws["store"].revision(ws["store"].project("demo")["id"])["doc"]
    assert cap["readiness"]["projects"]["demo"]["status"] == preflight.run(ws["store"], doc, "local_preferred")["status"]
