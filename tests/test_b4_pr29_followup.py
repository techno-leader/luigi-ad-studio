"""PR 29 follow-up (review 5 minors, 3 Dec 2026).
M1: every pending request is seen, however many rows the table holds.
M2: the page refuses to approve a request whose project moved on; Decline always works, also from a stale card.
M3: a pending request is never reused for another client, so the card cannot approve a Claude Code request.
M4: the card says "opened" only when Luigi opened the browser; otherwise why, and the link.
M5: a non-ASCII nonce is refused (and counted), not an internal error."""
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client

from luigi.agent import Api, Scope, activity, approvals, card, inchat
from luigi.agent.mcp_server import build
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402
from test_b4_card_review3 import desk, nonce_of  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    card._FAILS.clear()
    card._OPENED.clear()
    card._RECENT.clear()
    store = Store(tmp_path / "ws")
    make_project(Service(store), tmp_path)
    srv = build(store, Scope(projects={"demo"}, media_roots=[tmp_path]), start_worker=lambda s: None, host=None)
    return {"store": store, "srv": srv, "tmp": tmp_path}


def api(store, client="claude-ai"):
    return Api(store, Scope(projects={"demo"}), client=client, start_worker=lambda s: None)


def edit(a, store, title):
    return a.call("apply_edit_batch", {"project": "demo", "expected_revision": store.project("demo")["head"], "ops": [{"op": "project.set", "title": title}]})


def test_m1_old_pending_requests_stay_visible_and_reachable(ws):
    store = ws["store"]
    first = edit(api(store, "agent0"), store, "first")["error"]["details"]["request"]
    for i in range(1, 11):
        for j in range(20):
            edit(api(store, f"agent{i}"), store, f"t{i}_{j}")
    assert store.q1("SELECT COUNT(*) n FROM approvals WHERE status='pending'")["n"] == 201
    assert first in {p["id"] for p in activity.pending(store)}
    pid = store.q1("SELECT id FROM projects")["id"]
    assert approvals.decline_waiting(store, pid, "agent0", "human:p", "web-panel") == [first]


def test_m2_page_refuses_a_stale_approval_and_decline_always_works(ws):
    from luigi.pipeline import Workspace
    from luigi.web.server import make_server

    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=desk()) as c:
            r = await c.call_tool("preview", {"project": "demo"})
            rid, n = r.structured_content["error"]["details"]["request"], nonce_of(r)
            r2 = await c.call_tool("start_render", {"project": "demo"})
            Service(store).apply("demo", store.project("demo")["head"], [{"op": "project.set", "title": "moved"}], actor={"kind": "human"})
            no = await c.call_tool("approve_from_card", {"request": rid, "nonce": n, "choice": "decline"})
            return rid, no.structured_content, r2.structured_content["error"]["details"]["request"]
    rid, no, rid2 = anyio.run(main)
    assert no["ok"] and approvals.get(store, rid)["status"] == "declined"  # Decline on a stale card works
    srv, st = make_server(Workspace(ws["tmp"] / "ws"), port=0)
    try:
        with pytest.raises(ValueError, match="changed since this request"):
            st.decide_approval({"id": rid2, "action": "approve"}, {"auth": "browser session"})
        assert approvals.get(store, rid2)["status"] == "pending"
        assert st.decide_approval({"id": rid2, "action": "decline"}, {"auth": "browser session"})["approval"]["status"] == "declined"
    finally:
        srv.server_close()


def test_m3_the_card_cannot_approve_another_clients_request(ws):
    store = ws["store"]
    head = store.project("demo")["head"]
    ops = [{"op": "project.set", "title": "t"}]
    theirs = api(store, "claude-code").call("apply_edit_batch", {"project": "demo", "expected_revision": head, "ops": ops})["error"]["details"]["request"]

    async def main():
        async with Client(ws["srv"], client_info=desk()) as c:
            r = await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": head, "ops": ops})
            rid = r.structured_content["error"]["details"]["request"]
            await c.call_tool("approve_from_card", {"request": rid, "nonce": nonce_of(r), "choice": "once"})
            return rid
    mine = anyio.run(main)
    assert mine != theirs and approvals.get(store, theirs)["status"] == "pending"


class Host:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, 0

    def open_page(self, rid):
        self.calls += 1
        return self.ok

    def link(self, rid):
        return f"http://127.0.0.1:1/agents#{rid}"


def test_m4_open_page_tells_the_truth(ws):
    store = ws["store"]
    a = api(store)
    rid = a.call("preview", {"project": "demo"})["error"]["details"]["request"]
    out = card.open_page(a, None, {"request": rid})
    assert out["opened"] is False and "cannot open a browser" in out["note"]
    out = card.open_page(a, Host(ok=False), {"request": rid})
    assert out["opened"] is False and out["link"].endswith(rid) and "could not open" in out["note"]
    card._OPENED.clear()
    card._RECENT.clear()
    h = Host()
    rids = [edit(a, store, f"x{i}")["error"]["details"]["request"] for i in range(4)]
    for r in rids:  # other requests' opens used up the shared budget: the card says so and gives the link
        card.open_page(a, h, {"request": r})
    out = card.open_page(a, h, {"request": rid})
    assert out["opened"] is False and out["link"].endswith(rid) and "did not open another" in out["note"]
    html = card.html()
    assert "o.opened" in html and "o.link" in html


def test_m5_non_ascii_nonce_is_refused_and_counted(ws):
    store = ws["store"]
    a = api(store)
    rid = a.call("preview", {"project": "demo"})["error"]["details"]["request"]
    sealer = inchat.Sealer()
    for n in ("abc.é", "é.é", "x" * 100000 + ".y"):
        assert sealer.open(n) is None
        out = card.approve(a, sealer, {"request": rid, "nonce": n, "choice": "once"})
        assert not out["ok"] and out["error"]["code"] == "approval_required"
    assert len(card._FAILS[("claude-ai", rid)]) == 3


def test_r1_live_grants_stay_revocable_behind_many_newer_pending_rows(ws):
    """PR 32 review: one live grant, then 300 newer pending rows; the page's recent list must still show the grant."""
    store = ws["store"]
    a = api(store, "agent0")
    rid = a.call("preview", {"project": "demo"})["error"]["details"]["request"]
    approvals.grant(store, rid, "human:p", "web-panel")
    for i in range(1, 16):
        for j in range(20):
            edit(api(store, f"agent{i}"), store, f"t{i}_{j}")
    assert store.q1("SELECT COUNT(*) n FROM approvals WHERE status='pending'")["n"] >= 300
    assert rid in {r["id"] for r in activity.recent_approvals(store)}


def test_r2_a_non_ascii_query_token_is_refused_not_a_dropped_connection(ws):
    import http.client
    import threading

    from luigi.pipeline import Workspace
    from luigi.web.server import make_server

    srv, _st = make_server(Workspace(ws["tmp"] / "ws"), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", "/api/agents?t=%C3%A9")
        r = c.getresponse()
        assert r.status in (401, 403)
    finally:
        srv.shutdown()
        srv.server_close()
