"""B6.5 tools on PR 29's approval surfaces: every B6.5 tool that raises an approval shows Luigi's own cost and data lines
on the chat form, the Desktop card and the page, and the 12 hour routine choice is offered only where it may cover it."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import FakeGen  # noqa: E402

from luigi.agent import activity, approvals, inchat  # noqa: E402
from luigi.editor import looks, spend  # noqa: E402

SHEETS = [{"kind": "character", "name": "Meera", "prompt": "A woman of about sixty in a linen kurta, front and back, plain background"}]


def surfaces(store, out):
    """The three surfaces' lines for one approval request: (chat form text, card facts, page row)."""
    assert out["ok"] is False and out["error"]["code"] == "approval_required", out
    req = approvals.get(store, out["error"]["details"]["request"])
    page = next(a for a in activity.snapshot(store, None)["pending"] if a["id"] == req["id"])
    return req, inchat.form_text(req), out["error"]["details"]["facts"], page


@pytest.fixture
def paid(job, monkeypatch):  # noqa: F811
    f = FakeGen()
    monkeypatch.setitem(looks.PROVIDERS, "fakegen", lambda: f)
    draft(job)
    pid = job["store"].project("job")["id"]
    spend.turn_on(job["store"], pid, "fakegen", "human:t")
    spend.set_limit(job["store"], pid, 1.0, "human:t")
    return job


def test_asset_sheets_say_what_leaves_the_mac_and_what_it_costs_on_every_surface(paid):
    store = paid["store"]
    out = paid["api"].call("make_asset_sheets", {"project": "job", "run_key": paid["key"], "provider": "fakegen", "sheets": SHEETS})
    req, chat, card, page = surfaces(store, out)
    for cost in (card["cost"], page["cost"]):
        assert cost.startswith("paid: estimate USD 0.15, at most USD 0.15") and "no charge" not in cost
    for data in (card["data"], page["data"]):
        assert data == "Leaves this Mac: 1 image request(s), sent to fakegen (fake/image-1), a paid hosted model"
    assert "Cost: paid: estimate USD 0.15, at most USD 0.15" in chat and "Data: Leaves this Mac: 1 image request(s)" in chat
    assert card["will_run"] == "asset sheets made by a paid image model"
    assert approvals.max_cost(req) == 0.15                            # the card's button: "Approve once (up to USD 0.15)"
    assert not inchat.routine_ok(req), "paid: the 12 hour routine choice is never offered"


def test_a_voice_test_says_what_leaves_the_mac_and_what_it_costs_on_every_surface(paid):
    store = paid["store"]
    out = paid["api"].call("make_voice_test", {"project": "job", "run_key": paid["key"], "provider": "fakegen", "voices": ["Matilda", "Rae"],
                                               "lines": ["Okay my skin felt so dry before"]})
    req, chat, card, page = surfaces(store, out)
    assert card["cost"].startswith("paid: estimate USD 0.02, at most USD 0.02") and page["cost"] == card["cost"]
    assert card["data"] == page["data"] == "Leaves this Mac: the text of 1 line(s) (31 characters), to be read by 2 voice(s), sent to fakegen (fake/voice-1), a paid hosted model"
    assert "Cost: paid:" in chat and card["will_run"] == "a voice test read by a paid speech model"
    assert not inchat.routine_ok(req)


def test_a_look_test_is_said_to_run_on_this_mac_at_no_charge_and_is_not_routine(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    out = job["api"].call("make_look_test", {"project": "job", "run_key": job["key"]})
    req, chat, card, page = surfaces(store, out)
    assert card["cost"] == page["cost"] == "no charge (runs on this Mac)" and card["data"] == page["data"] == "Stays on this Mac"
    assert card["will_run"] == "a look test: one beat rendered in a few caption treatments on this Mac" and approvals.max_cost(req) is None
    assert not inchat.routine_ok(req), "a look test renders like a render: not inside the 12 hour routine grant"
    # nor does the page's routine grant (it covers ingest, preview and render) stretch to it
    approvals.grant(store, req["id"], "human:t", "test", extra_ops=approvals.ROUTINE_OPS, extra_jobs=approvals.ROUTINE_JOBS)
    a = approvals.get(store, req["id"])
    assert "look" in a["actions"]["jobs"], "the grant covers what was asked"
    assert approvals.covers({**a, "actions": {**a["actions"], "jobs": approvals.ROUTINE_JOBS}}, store.project("job")["head"], set(), "look")


def test_a_draft_and_a_repair_stay_routine_with_the_new_operations(job):  # noqa: F811
    """A draft now carries sound.set_design and captions.set_style: both are in the routine families, so a routine grant
    still covers the editor's draft, and the chat may offer the 12 hour choice for it (no spend, no render)."""
    for op in ("sound.set_design", "captions.set_style", "sfx.add"):
        assert approvals.family(op) in approvals.ROUTINE_OPS
    req = {"actions": {"ops": ["captions.*", "sound.*", "sfx.*", "item.*", "title.*", "constraint.add"], "jobs": [], "expected_usd": 0.0}}
    assert not inchat.routine_ok(req), "a draft that protects shots asks for constraint.add: outside the routine families, so once only"
    req["actions"]["ops"].remove("constraint.add")
    assert inchat.routine_ok(req)
