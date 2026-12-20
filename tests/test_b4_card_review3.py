"""PR 29 review 3 (2 Dec 2026): the card's nonce is bound to the choices it showed; paid and egressing named approvals say
what leaves the Mac and what it costs in Luigi's own words; a fast card grant is flagged and never reads as "you"; the
preview video goes only to the card; answers that lose a race fail cleanly; the failure lock is per request; a model
cannot re-ask in a loop after a decline."""
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

from luigi.agent import TOOLS, Api, Scope, activity, approvals, card, inchat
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
    return {"store": store, "srv": srv, "tmp": tmp_path}


def desk(name="claude-ai"):
    return types.Implementation(name=name, version="t")


def nonce_of(res):
    return (res.meta or {}).get("luigi/card", {}).get("nonce")


def api_for(store, client="claude-ai"):
    return Api(store, Scope(projects={"demo"}), client=client, start_worker=lambda s: None)


def page_confirm(store):
    """The person approves some other request on the page (unflagged), which makes the routine choice available."""
    pid = store.q1("SELECT id FROM projects")["id"]
    rid = api_for(store, "x").call("apply_edit_batch", {"project": "demo", "expected_revision": store.project(pid)["head"],
                                                        "ops": [{"op": "project.set", "title": "seed"}]})["error"]["details"]["request"]
    out = approvals.grant(store, rid, "human:p", "web-panel", 5.0, 12, approvals.ROUTINE_OPS, approvals.ROUTINE_JOBS)
    activity.record_answer(store, out, "approve", {"auth": "browser session"}, time.time() - 100)
    approvals.revoke(store, rid, "human:p")
    return pid


def test_nonce_covers_only_the_choices_the_card_showed(ws):
    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=desk()) as c:
            r = await c.call_tool("preview", {"project": "demo"})
            rid = r.structured_content["error"]["details"]["request"]
            shown = [x["id"] for x in r.structured_content["error"]["details"]["card"]["choices"]]
            pid = page_confirm(store)  # routine becomes available after the card was drawn
            res = await c.call_tool("approve_from_card", {"request": rid, "nonce": nonce_of(r), "choice": "routine"})
            r2 = await c.call_tool("apply_edit_batch", {"project": "demo", "expected_revision": store.project(pid)["head"],
                                                        "ops": [{"op": "caption.add", "tl": {"in": 0, "out": 10}, "text": "hello", "from": None}]})
            return rid, shown, res.structured_content, r2.structured_content
    rid, shown, res, later = anyio.run(main)
    assert shown == ["once", "decline"]
    assert not res["ok"] and approvals.get(store, rid)["status"] == "pending"
    assert not later["ok"] and later["error"]["code"] == "approval_required"  # nothing was granted for 12 hours


def test_nonce_refuses_an_amount_the_card_did_not_show(ws):
    store = ws["store"]
    api = api_for(store)
    rid = api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    req = approvals.get(store, rid)
    sealer = inchat.Sealer()
    stale = card.nonce(sealer, req, "claude-ai", [{"id": "once", "label": "Approve once (up to USD 0.01)"}, {"id": "decline", "label": "Decline"}])
    assert not card.approve(api, sealer, {"request": rid, "nonce": stale, "choice": "once"})["ok"]
    assert approvals.get(store, rid)["status"] == "pending"


@pytest.fixture
def job(tmp_path, monkeypatch):
    from test_b6_editor import make_job
    j = make_job(tmp_path, monkeypatch)
    yield j
    j["store"].close()


def test_paid_and_egressing_requests_say_so_in_luigis_words(job, monkeypatch):
    from b6_fixtures import finish_render
    from test_b6_decisions import call
    from test_b6_editor import draft

    from luigi.editor import spend, watch

    f = watch.Fake(usd=0.02, text="x")
    monkeypatch.setitem(watch.ADAPTERS, "fake", lambda model=None: f)
    monkeypatch.setitem(TOOLS["watch_revision"].schema["properties"]["provider"], "enum", ["anthropic", "fake"])
    store = job["store"]
    _, _, w = draft(job)
    pid = store.project("job")["id"]
    finish_render(store, w["render"]["job"], job["tmp"])
    spend.turn_on(store, pid, "fake", "human:tester")
    spend.set_limit(store, pid, 1.0, "human:tester")
    sealer = inchat.Sealer()

    watch_req = approvals.get(store, call(job, "watch_revision", provider="fake", ranges=[[i * 1.1, i * 1.1 + 1.0] for i in range(8)],
                                          frames=2)["error"]["details"]["request"])
    form, fx = inchat.form_text(watch_req), approvals.facts(watch_req)
    for text in (form, fx["cost"] + fx["data"]):
        assert "no charge" not in text and "nothing is sent" not in text and "Stays on this Mac" not in text
    assert "at most USD 0.04" in fx["cost"] and "Leaves this Mac" in fx["data"] and "fake" in fx["data"]
    assert "5.5 to 6.5 s" in fx["data"]  # Luigi's facts are not cut at 300 characters
    assert card.choices(store, sealer, watch_req)[0]["label"] == "Approve once (up to USD 0.04)"
    view = activity.snapshot(store)["pending"][0]
    assert "at most USD 0.04" in view["cost"] and "Leaves this Mac" in view["data"]

    frames_req = approvals.get(store, call(job, "get_frames", ranges=[[0, 6]], frames=3)["error"]["details"]["request"])
    fx = approvals.facts(frames_req)
    assert "Leaves this Mac" in fx["data"] and "the agent's model" in fx["data"]
    assert "runs on this Mac" not in fx["cost"] and "no charge" in fx["cost"]
    assert "Stays on this Mac" not in inchat.form_text(frames_req)


def test_fast_card_grant_is_flagged_and_names_the_origin_not_a_person(ws):
    store = ws["store"]

    async def main():
        async with Client(ws["srv"], client_info=desk()) as c:
            r = await c.call_tool("start_render", {"project": "demo"})
            rid = r.structured_content["error"]["details"]["request"]
            await c.call_tool("approve_from_card", {"request": rid, "nonce": nonce_of(r), "choice": "once"})
            return rid
    rid = anyio.run(main)
    snap = activity.snapshot(store)
    assert [x["id"] for x in snap["flagged"]] == [rid]
    a = approvals.get(store, rid)
    assert not a["granted_by"].startswith("human:") and "chat card" in a["granted_by"]
    js = (Path(__file__).parents[1] / "luigi" / "web" / "static" / "agents.js").read_text()
    assert '"you, "' not in js


def test_the_card_never_grants_routine_even_after_a_wait(ws, monkeypatch):
    """PR 29 review 4: where routine would apply the card shows a control that opens Luigi's page; no card call grants it."""
    store = ws["store"]
    page_confirm(store)
    api = api_for(store)
    rid = api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    req = approvals.get(store, rid)
    sealer = inchat.Sealer()
    sealer.started = 0.0
    shown = card.choices(store, sealer, req)
    assert [c["id"] for c in shown] == ["once", "decline", card.ROUTINE_ON_PAGE] and shown[2].get("page")
    n = card.nonce(sealer, req, "claude-ai", shown)
    real = time.time
    monkeypatch.setattr(card.time, "time", lambda: real() + 5)  # long after the 2 second rule
    for ch in ("routine", card.ROUTINE_ON_PAGE):
        assert not card.approve(api, sealer, {"request": rid, "nonce": n, "choice": ch})["ok"]
    assert approvals.get(store, rid)["status"] == "pending"


def test_preview_video_goes_only_to_the_card_client(ws):
    store = ws["store"]
    jobs = Jobs(store)
    jid = jobs.submit("demo", "preview", options={"approval": "apr_x", "actor": {"name": "x"}})
    mp4 = ws["tmp"] / "p.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 100)
    jobs.set_state(jid, "completed", "done", outputs={"preview": str(mp4)})

    async def read(name):
        kw = {"elicitation_callback": (lambda ctx, p: None)} if name == "claude-code" else {}
        async with Client(ws["srv"], client_info=desk(name), **kw) as c:
            try:
                await c.read_resource(f"luigi-preview://{jid}")
                return True
            except Exception:  # noqa: BLE001
                return False
    assert not anyio.run(read, "claude-code") and not anyio.run(read, "codex-mcp-client")
    assert anyio.run(read, "claude-ai")
    assert [r["host"] for r in store.q("SELECT host FROM egress")] == ["client:claude-ai"]


def test_an_answer_that_loses_a_race_fails_cleanly(ws, monkeypatch):
    store = ws["store"]
    api = api_for(store)
    sealer = inchat.Sealer()

    def card_for(tool):
        rid = api.call(tool, {"project": "demo"})["error"]["details"]["request"]
        req = approvals.get(store, rid)
        return rid, card.nonce(sealer, req, "claude-ai", card.choices(store, sealer, req))

    rid, n = card_for("preview")
    rid2, n2 = card_for("start_render")  # both asked before any decline (a decline starts the 60 s wait)
    real_grant = approvals.grant
    monkeypatch.setattr(approvals, "grant", lambda *a, **k: (approvals.decline(store, rid, "human:p", "web-panel"), real_grant(*a, **k))[1])
    out = card.approve(api, sealer, {"request": rid, "nonce": n, "choice": "once"})  # no exception
    assert not out["ok"] and approvals.get(store, rid)["status"] == "declined"
    monkeypatch.setattr(approvals, "grant", real_grant)

    real_decline = approvals.decline
    monkeypatch.setattr(approvals, "decline", lambda st, aid, by, via: (real_grant(st, aid, "human:p", "web-panel", 5.0, 12, [], [], exact=True),
                                                                        real_decline(st, aid, by, via))[1])
    out = card.approve(api, sealer, {"request": rid2, "nonce": n2, "choice": "decline"})
    assert not out["ok"] and approvals.get(store, rid2)["status"] == "granted"
    assert store.q1("SELECT 1 FROM tool_calls WHERE approval=? AND tool='decline_approval'", (rid2,)) is None


def test_failures_lock_only_that_request(ws):
    store = ws["store"]
    api = api_for(store)
    sealer = inchat.Sealer()
    rid = api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    rid2 = api.call("start_render", {"project": "demo"})["error"]["details"]["request"]
    for _ in range(card.FAIL_MAX):
        card.approve(api, sealer, {"request": rid2, "nonce": "bad.x", "choice": "once"})
    req = approvals.get(store, rid)
    n = card.nonce(sealer, req, "claude-ai", card.choices(store, sealer, req))
    assert card.approve(api, sealer, {"request": rid, "nonce": n, "choice": "once"})["ok"]


def test_no_reasking_in_a_loop_after_a_decline(ws):
    store = ws["store"]
    api = api_for(store)
    rid = api.call("preview", {"project": "demo"})["error"]["details"]["request"]
    approvals.decline(store, rid, "human:p", "web-panel")
    again = api.call("preview", {"project": "demo"})
    assert again["error"]["code"] == "too_many_requests" and again["error"]["details"]["retry_after_s"] > 0
    with store.tx() as db:
        db.execute("UPDATE approvals SET decided=decided-120 WHERE id=?", (rid,))
    assert api.call("preview", {"project": "demo"})["error"]["code"] == "approval_required"


def test_pending_requests_are_capped(ws, monkeypatch):
    store = ws["store"]
    monkeypatch.setattr(approvals, "MAX_PENDING", 2)
    api = api_for(store)
    assert api.call("preview", {"project": "demo"})["error"]["code"] == "approval_required"
    assert api.call("start_render", {"project": "demo"})["error"]["code"] == "approval_required"
    pid = store.q1("SELECT id FROM projects")["id"]
    out = api.call("apply_edit_batch", {"project": "demo", "expected_revision": store.project(pid)["head"], "ops": [{"op": "project.set", "title": "x"}]})
    assert out["error"]["code"] == "too_many_requests"


@pytest.mark.parametrize("name", ["Claude-AI", " claude-ai ", "claude-ai "])
def test_only_the_exact_client_name_gets_the_button(ws, name):
    async def main():
        async with Client(ws["srv"], client_info=desk(name)) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert "approve_from_card" not in anyio.run(main)
