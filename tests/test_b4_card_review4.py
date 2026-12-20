"""PR 29 review 4 (3 Dec 2026): the card never grants the 12 hour routine choice (a third control opens Luigi's page on
the request); a card whose project moved on is refused; each approval surface says one true thing about where data goes
and what it costs; the cooldown and the cap are keyed on client and project, and the page can decline one client's
waiting requests at once; the failure table is bounded and a valid press is never locked out; a client's name inside
Luigi's facts is sanitised and marked as self-declared; `luigi editor run` says only what it can do."""
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import Api, Scope, approvals, card, inchat
from luigi.agent.mcp_server import build
from luigi.project import Store
from luigi.project.service import Service

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import make_project  # noqa: E402
from test_b4_card_review3 import nonce_of, page_confirm  # noqa: E402


@pytest.fixture
def ws(tmp_path):
    card._FAILS.clear()
    store = Store(tmp_path / "ws")
    _r, ids, _x = make_project(Service(store), tmp_path)
    srv = build(store, Scope(projects={"demo"}, media_roots=[tmp_path]), start_worker=lambda s: None, host=None)
    return {"store": store, "srv": srv, "tmp": tmp_path, "ids": ids}


def api_for(ws, client="claude-ai"):
    return Api(ws["store"], Scope(projects={"demo"}, media_roots=[ws["tmp"]]), client=client, start_worker=lambda s: None)


def rid_of(out):
    return out["error"]["details"]["request"]


def head(ws):
    return ws["store"].project("demo")["head"]


def test_a_model_cannot_give_itself_routine_through_the_card(ws):
    """The reviewer's reproduction: page confirmed once, the model reads the nonce, waits 2.2 s and asks for routine."""
    store = ws["store"]
    page_confirm(store)

    async def main():
        async with Client(ws["srv"], client_info=types.Implementation(name="claude-ai", version="t")) as c:
            r = await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": head(ws),
                                                       "ops": [{"op": "caption.add", "tl": {"in": 0, "out": 10}, "text": "first", "from": None}]})
            rid, n = rid_of(r.structured_content), nonce_of(r)
            shown = r.structured_content["error"]["details"]["card"]["choices"]
            await anyio.sleep(2.2)
            tries = [(await c.call_tool("approve_from_card", {"request": rid, "nonce": n, "choice": ch})).structured_content
                     for ch in ("routine", card.ROUTINE_ON_PAGE)]
            r2 = await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": head(ws),
                                                        "ops": [{"op": "caption.add", "tl": {"in": 0, "out": 10}, "text": "unseen", "from": None}]})
            tools = {t.name: t for t in (await c.list_tools()).tools}
            return rid, shown, tries, r2.structured_content, tools
    rid, shown, tries, later, tools = anyio.run(main)
    assert [c["id"] for c in shown] == ["once", "decline", card.ROUTINE_ON_PAGE]
    assert shown[2]["label"] == "Approve routine work for 12 hours on Luigi's page" and shown[2]["page"]
    assert all(not t.get("ok") for t in tries) and approvals.get(store, rid)["status"] == "pending"
    assert not later.get("ok")
    assert tools["approve_from_card"].input_schema["properties"]["choice"]["enum"] == ["once", "decline"]
    html = card.html()
    assert "c.page" in html and "open_approval_page" in html


def test_a_card_for_a_moved_revision_is_refused_not_approved(ws):
    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=types.Implementation(name="claude-ai", version="t")) as c:
            r = await c.call_tool("start_render", {"project": "demo"})
            Service(store).apply("demo", head(ws), [{"op": "project.set", "title": "moved"}], actor={"kind": "human"})
            return rid_of(r.structured_content), (await c.call_tool("approve_from_card", {"request": rid_of(r.structured_content), "nonce": nonce_of(r),
                                                                                          "choice": "once"})).structured_content
    rid, out = anyio.run(main)
    assert not out["ok"] and "changed since this card" in out["error"]["message"]
    assert approvals.get(store, rid)["status"] == "pending"


def test_each_surface_says_one_true_thing(ws, monkeypatch):
    store = ws["store"]
    api = api_for(ws)
    sealer = inchat.Sealer()
    label = lambda req: card.choices(store, sealer, req)[0]["label"]  # noqa: E731

    local_render = approvals.get(store, rid_of(api.call("start_render", {"project": "demo"})))
    f = approvals.facts(local_render)
    assert f["cost"] == "no charge (runs on this Mac)" and label(local_render) == "Approve once"  # no amount beside "no charge"

    r = Service(store).apply("demo", head(ws), [{"op": "effect.add", "item": ws["ids"]["hook"], "cap": "cleanplate", "params": {}}], actor={"kind": "human"})
    hosted_preview = approvals.get(store, rid_of(api.call("preview", {"project": "demo", "revision": r["revision"]})))
    f, text = approvals.facts(hosted_preview), inchat.form_text(hosted_preview)
    assert "on this Mac" not in f["will_run"] and "cleanplate" in f["will_run"] and "on this Mac" not in text.split("Cost:")[0].split("Data:")[0]
    assert f["data"].startswith("Leaves this Mac") and "no charge" not in f["cost"] and "(up to USD" in label(hosted_preview)

    import luigi.resources.policy as rp
    monkeypatch.setattr(rp, "resolve", lambda *a, **k: "fastest")
    clip = ws["tmp"] / "a.mp4"
    clip.write_bytes(b"x" * 1000)
    ingest = approvals.get(store, rid_of(api.call("ingest_assets", {"project": "demo", "files": [{"path": str(clip)}]})))
    f = approvals.facts(ingest)
    assert "on this Mac" not in f["will_run"] and "on this Mac" not in f["cost"] and "no charge" not in f["cost"]
    assert "Hosted steps may send footage" in f["data"] and "(up to USD" in label(ingest)


def test_cooldown_and_cap_are_per_client(ws, monkeypatch):
    store = ws["store"]
    desk, other = api_for(ws), api_for(ws, "claude-code")
    rid = rid_of(desk.call("preview", {"project": "demo"}))
    approvals.decline(store, rid, "chat card (Claude Desktop)", "chat card (Claude Desktop)")  # its own request, declined
    assert desk.call("start_render", {"project": "demo"})["error"]["code"] == "too_many_requests"
    assert other.call("start_render", {"project": "demo"})["error"]["code"] == "approval_required"  # another client is not blocked
    monkeypatch.setattr(approvals, "MAX_PENDING", 2)
    junk = api_for(ws, "junk")
    for i in range(2):
        assert junk.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": [{"op": "project.set", "title": f"t{i}"}]})["error"]["code"] == "approval_required"
    assert junk.call("preview", {"project": "demo"})["error"]["code"] == "too_many_requests"
    assert other.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": [{"op": "project.set", "title": "x"}]})["error"]["code"] == "approval_required"


def test_the_page_declines_one_clients_waiting_requests_at_once(ws):
    from luigi.pipeline import Workspace
    from luigi.web.server import make_server

    store = ws["store"]
    junk = api_for(ws, "junk")
    ids = [rid_of(junk.call("apply_edit_batch", {"project": "demo", "expected_revision": head(ws), "ops": [{"op": "project.set", "title": f"t{i}"}]}))
           for i in range(3)]
    keep = rid_of(api_for(ws, "claude-code").call("preview", {"project": "demo"}))
    srv, st = make_server(Workspace(ws["tmp"] / "ws"), port=0)
    try:
        out = st.decide_approval({"action": "decline_waiting", "project": "demo", "requester": "junk"}, {"auth": "browser session"})
    finally:
        srv.server_close()
    assert sorted(out["declined"]) == sorted(ids)
    assert all(approvals.get(store, i)["status"] == "declined" for i in ids) and approvals.get(store, keep)["status"] == "pending"
    js = (Path(__file__).parents[1] / "luigi" / "web" / "static" / "agents.js").read_text()
    assert "decline_waiting" in js and "Decline all" in js


def test_failure_table_is_bounded_and_fast(ws):
    api = api_for(ws)
    sealer = inchat.Sealer()
    t = time.time()
    for i in range(3000):
        card.approve(api, sealer, {"request": f"apr_{i}", "nonce": "x", "choice": "once"})
    assert len(card._FAILS) <= card.FAIL_KEYS_MAX and time.time() - t < 10


def test_client_name_in_luigis_facts_is_sanitised_and_marked():
    label = approvals.client_label('evil"); DROP <b>x</b>' + "y" * 80)
    assert label.startswith('a client that calls itself "') and "<" not in label and ";" not in label and len(label) < 80


def test_editor_run_says_only_what_it_can_do():
    src = (Path(__file__).parents[1] / "luigi" / "editor" / "cli.py").read_text()
    assert "opens in the browser by itself" not in src and "Agents page of `luigi serve`" not in src
    assert "this command cannot give or open" in src
