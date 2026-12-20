"""B4 Decision D6 (answer A): the agents panel in the web studio. Activity in plain words and a person's Approve, Decline
and Revoke, behind the studio's token, host and origin checks. No chat, no model."""
import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

from luigi.agent import Api, Scope, approvals
from luigi.pipeline import Workspace
from luigi.project import Store
from luigi.project.service import Service
from luigi.web.server import make_server

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402

TOKEN = "panel-token-123456"


@pytest.fixture
def panel(tmp_path):
    store = Store(tmp_path / "ws")
    r, ids, _ = make_project(Service(store), tmp_path)
    api = Api(store, Scope(projects={"demo"}), client="claude-code", start_worker=lambda s: None)
    out = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"],
                                        "ops": [{"op": "caption.set_text", "id": ids["c2"], "text": "Soft now"}], "reason": "shorter line"})
    api.call("read_timeline", {"project": "demo"})
    srv, st = make_server(Workspace(tmp_path / "ws"), port=0, token=TOKEN)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield {"st": st, "store": store, "req": out["error"]["details"]["request"], "api": api, "r": r, "ids": ids}
    srv.shutdown()
    srv.server_close()


def req(st, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", st.port, timeout=10)
    h = {"Host": f"127.0.0.1:{st.port}", **(headers or {})}
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, r.read())
    c.close()
    return out


def test_panel_page_and_static_files(panel):
    st = panel["st"]
    assert req(st, "GET", "/agents")[0] == 401
    s, b = req(st, "GET", f"/agents?t={TOKEN}")
    assert s == 200 and TOKEN.encode() in b and b"/agents.js" in b
    for f in ("/agents.js", "/agents.css"):
        assert req(st, "GET", f)[0] == 200
    js = req(st, "GET", "/agents.js")[1].decode()
    assert "innerHTML" not in js  # server values are only ever set as text


def test_activity_reads_in_plain_words(panel):
    st = panel["st"]
    assert req(st, "GET", "/api/agents")[0] == 401
    s, b = req(st, "GET", "/api/agents", headers={"X-Luigi-Token": TOKEN})
    d = json.loads(b)
    assert s == 200 and [p["id"] for p in d["pending"]] == [panel["req"]]
    p = d["pending"][0]
    assert p["requested_by"] == "claude-code" and p["project"] == "demo" and "caption.*" in p["ops"]
    words = [c["words"] for c in d["calls"]]
    assert words == ["read the timeline", "changed the edit"]
    refused = d["calls"][1]
    assert refused["ok"] is False and refused["error_words"] == "needs your approval" and "approval" in refused["detail"]
    assert d["sent"][0]["to"] == "claude-code" and d["sent"][0]["sends"] == 1
    s, b = req(st, "GET", "/api/agents?refused=1&project=demo", headers={"X-Luigi-Token": TOKEN})
    assert [c["tool"] for c in json.loads(b)["calls"]] == ["apply_edit_batch"]
    assert req(st, "GET", "/api/agents?project=../etc", headers={"X-Luigi-Token": TOKEN})[0] == 400


def test_person_approves_declines_and_revokes(panel, monkeypatch):
    st, store = panel["st"], panel["store"]
    monkeypatch.setenv("USER", "ravindra")
    h = {"X-Luigi-Token": TOKEN}
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "approve"})[0] == 401
    bad_origin = {**h, "Origin": "https://evil.example.com"}
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "approve"}, bad_origin)[0] == 403
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "approve", "max_spend_usd": -1}, h)[0] == 400
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "approve", "max_spend_usd": True}, h)[0] == 400
    assert req(st, "POST", "/api/approval", {"id": "x", "action": "approve"}, h)[0] == 400
    s, b = req(st, "POST", "/api/approval", {"id": panel["req"], "action": "approve", "max_spend_usd": 2.5, "exact": True}, h)
    assert s == 200 and json.loads(b)["approval"]["status"] == "granted"
    a = approvals.get(store, panel["req"])
    assert a["granted_by"] == "human:ravindra" and a["via"] == "web-panel" and a["max_spend_usd"] == 2.5 and a["actions"]["jobs"] == []
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "decline"}, h)[0] == 400  # already decided
    # the agent's retried write now goes through, then a revoke from the panel stops the next one
    r, ids, api = panel["r"], panel["ids"], panel["api"]
    ok = api.call("apply_edit_batch", {"project": "demo", "expected_revision": r["revision"], "ops": [{"op": "caption.set_text", "id": ids["c2"], "text": "Soft now"}]})
    assert ok["ok"]
    assert req(st, "POST", "/api/approval", {"id": panel["req"], "action": "revoke"}, h)[0] == 200
    again = api.call("apply_edit_batch", {"project": "demo", "expected_revision": ok["data"]["revision"],
                                          "ops": [{"op": "caption.set_text", "id": ids["c2"], "text": "x"}]})
    assert again["error"]["code"] == "approval_required"
    s, b = req(st, "GET", "/api/agents", headers=h)
    d = json.loads(b)
    assert any(x["status"] == "revoked" for x in d["approvals"]) and len(d["pending"]) == 1
