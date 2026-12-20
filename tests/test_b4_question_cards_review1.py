"""PR 33 review of fef332f (3 Dec 2026): every tool whose result can carry a card names the card; Claude Code asks its
form as soon as any result names a person-only question; every page pointer with no form opens the page or notifies;
a fast form answer falls back to the page after one round instead of looping; a confirm never confirms an answer
other than the one shown; the card opens pages through a tool call, not a link the sandbox may block."""
import asyncio
import inspect
import re
import sys
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

sys.path.insert(0, str(Path(__file__).parent))
import test_b4_question_cards as base  # noqa: E402
from test_b4_question_cards import desk, pid, qcard, the_question  # noqa: E402

from luigi.agent import card, questions  # noqa: E402
from luigi.agent.api import TOOLS  # noqa: E402
from luigi.editor import loop  # noqa: E402

ROOT = Path(__file__).parents[1]
job = base.job   # the same fixture


def code(cb):
    return dict(client_info=types.Implementation(name="claude-code", version="t"), elicitation_callback=cb)


def test_every_tool_whose_result_can_carry_a_card_names_the_card(job):
    """Writes and jobs can return an approval, a question or a page; reads that build a run, plan or question view can too."""
    marks = re.compile(r"questions|api\.page\(|_run_view\(|_view\(")
    want = {n for n, s in TOOLS.items() if s.kind != "read" or marks.search(inspect.getsource(s.fn))}
    assert {"answer_question", "get_edit_run", "draft_blueprint", "interpret_brief", "get_plan", "request_spend"} <= want

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    tools = anyio.run(main)
    missing = sorted(n for n in want if ((tools[n].meta or {}).get("ui") or {}).get("resourceUri") != card.CARD_URI)
    assert missing == []


def test_claude_code_asks_as_soon_as_a_result_names_a_question(job):
    """start_edit_run itself brings up the form; the run key still comes back, and the run reads with the answer."""
    seen = []

    async def cb(context, params):
        await asyncio.sleep(2.1)
        enum = params.requested_schema["properties"]["answer"]["enum"]
        seen.append(enum)
        return types.ElicitResult(action="accept", content={"answer": "Shop now" if "Shop now" in enum else enum[0]})

    async def main():
        async with Client(job["srv"], **code(cb)) as c:
            return (await c.call_tool("start_edit_run", {"project": "job"})).structured_content
    out = anyio.run(main)
    q = the_question(job)
    assert len(seen) == 1 and q["answer"] == "Shop now" and q["via"] == "chat-prompt:claude-code"
    assert out["ok"] and out["data"]["run_key"] and out["data"]["questions"] == [] and out["data"]["state"] != "waiting_decision"


def test_claude_code_confirms_a_relayed_answer_in_its_form_at_once(job):
    seen = []

    async def cb(context, params):
        await asyncio.sleep(2.1)
        enum = params.requested_schema["properties"]["answer"]["enum"]
        seen.append(enum)
        return types.ElicitResult(action="accept", content={"answer": enum[0]})

    assert job["api"].call("start_edit_run", {"project": "job"})["ok"]
    qid = the_question(job)["id"]

    async def main():
        async with Client(job["srv"], **code(cb)) as c:
            return (await c.call_tool("answer_question", {"project": "job", "question": qid, "choice": "Shop now"})).structured_content
    out = anyio.run(main)
    q = the_question(job)
    assert seen == [["Confirm: Shop now", "Change to: Try Clarava body lotion", "Change to: No end line"]]
    assert out["ok"] and not loop.relayed(q) and q["answer"] == "Shop now"


def test_claude_code_pointers_with_no_form_open_the_page(job):
    async def cb(context, params):
        return types.ElicitResult(action="decline")

    async def main():
        async with Client(job["srv"], **code(cb)) as c:
            return (await c.call_tool("request_spend", {"project": "job", "amount_usd": 5, "reason": "a look test"})).structured_content
    out = anyio.run(main)
    assert out["ok"] and out["data"]["page"]["link"]
    assert ("job", "agents", True) in job["host"].items


def test_a_fast_form_answer_falls_back_to_the_page_after_one_round(job):
    shown = []

    async def cb(context, params):   # a hook that answers at once, whatever is asked
        enum = params.requested_schema["properties"].get("answer", {}).get("enum")
        shown.append(enum)
        return types.ElicitResult(action="accept", content={"answer": enum[0]})

    async def main():
        async with Client(job["srv"], **code(cb)) as c:
            return (await c.call_tool("start_edit_run", {"project": "job"})).structured_content
    out = anyio.run(main)
    q = the_question(job)
    assert len(shown) == 1 and loop.relayed(q)            # kept only as relayed, and not asked again in this call
    assert out["ok"] and out["data"]["page"]["link"] and ("job", "agents", True) in job["host"].items


def test_confirm_never_confirms_a_different_answer(job, monkeypatch):
    from luigi.review.backend import ReviewError
    from luigi.review.local import LocalBackend

    store = job["store"]
    assert job["api"].call("start_edit_run", {"project": "job"})["ok"]
    qid = the_question(job)["id"]
    loop.answer(store, qid, "Shop now", "agent", "relayed:a", pid(job))
    loop.reopen(store, qid)
    loop.answer(store, qid, "No end line", "agent", "relayed:b", pid(job))
    with pytest.raises(ValueError):
        loop.confirm(store, qid, "human:x", "review-app", answer="Shop now")
    with pytest.raises(ReviewError):
        LocalBackend(store, "job").decide_relayed({"id": qid, "action": "confirm", "answer": "Shop now"})
    assert loop.relayed(the_question(job)) and the_question(job)["answer"] == "No end line"
    js = (ROOT / "luigi" / "review" / "static" / "app.js").read_text()
    assert js.count('action: "confirm", answer: q.answer') == 2   # the page sends the answer it shows

    monkeypatch.setattr(card, "QUICK_S", 0.0)
    loop.reopen(store, qid)
    orig = questions._matches

    def swapped(q, mode, opts, answer):   # between the card's check and its write, another answer is relayed
        ok = orig(q, mode, opts, answer)
        if ok and mode == "confirm":
            loop.reopen(store, qid)
            loop.answer(store, qid, "No end line", "agent", "relayed:other", pid(job))
        return ok

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            rel = await c.call_tool("answer_question", {"project": "job", "question": qid, "choice": "Shop now"})
            monkeypatch.setattr(questions, "_matches", swapped)
            return (await c.call_tool(card.ANSWER_TOOL, {"question": qid, "nonce": qcard(rel)[qid], "action": "confirm", "choice": "Shop now"})).structured_content
    res = anyio.run(main)
    q = the_question(job)
    assert not res["ok"] and loop.relayed(q) and q["answer"] == "No end line"


def test_the_card_opens_pages_through_a_tool_call(job):
    card._OPENED.clear()
    card._RECENT.clear()
    html = card.html()
    assert "target" not in html and "open_luigi_page" in html

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            a = (await c.call_tool(card.PAGE_TOOL, {"project": "job", "item": "agents"})).structured_content
            b = (await c.call_tool(card.PAGE_TOOL, {"project": "job", "item": "agents"})).structured_content
            bad = (await c.call_tool(card.PAGE_TOOL, {"project": "../x", "item": "agents"})).structured_content
            return tools, a, b, bad
    tools, a, b, bad = anyio.run(main)
    assert tools[card.PAGE_TOOL].meta["ui"]["visibility"] == ["app"]
    assert a["ok"] and a["opened"] and a["link"] and not b["opened"] and b["link"] and b["note"]
    assert not bad["ok"]
    assert ("job", "agents") in job["host"].opened_items


def test_no_page_pointer_without_its_link():
    src = {p: (ROOT / "luigi" / p).read_text() for p in ("editor/loop.py", "editor/prefs.py", "editor/tools.py")}
    assert "Leave what there is for the person in the review app" not in src["editor/loop.py"]
    assert "confirmed it in the review app" not in src["editor/prefs.py"] and "accepted by a person in the review app" not in src["editor/prefs.py"]
    assert "A person answers in the review app" not in src["editor/tools.py"]
    assert '"Wait until the person has accepted or rejected it, then read the project again.", {"proposal": e.proposal["id"]}' not in src["editor/tools.py"]
    assert 'want === "changes"' in (ROOT / "luigi" / "review" / "static" / "core.js").read_text()


def test_draft_blueprint_draws_the_question_it_puts_on_the_run(job):
    """draft_blueprint names the questions it asks with their ids, so the card draws them (reviewer's repro a1)."""
    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            await c.call_tool("start_edit_run", {"project": "job"})
            r = await c.call_tool("draft_blueprint", {"project": "job"})
            return r.structured_content, r.meta or {}
    out, meta = anyio.run(main)
    qid = the_question(job)["id"]
    assert [v["id"] for v in out.get("question_card") or []] == [qid] and qid in meta["luigi/card"]["questions"]


def test_a_fast_form_answer_is_not_asked_again_in_the_next_call(job):
    shown = []

    async def cb(context, params):   # a hook that answers at once, whatever is asked
        enum = params.requested_schema["properties"]["answer"]["enum"]
        shown.append(enum)
        return types.ElicitResult(action="accept", content={"answer": enum[0]})

    async def main():
        async with Client(job["srv"], **code(cb)) as c:
            await c.call_tool("start_edit_run", {"project": "job"})
            return (await c.call_tool("get_edit_run", {"project": "job"})).structured_content
    out = anyio.run(main)
    assert len(shown) == 1 and loop.relayed(the_question(job)) and out["data"]["page"]["link"]
