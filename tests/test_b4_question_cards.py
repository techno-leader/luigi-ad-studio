"""Questions in the app (3 Dec 2026, Ravindra's first Claude Desktop test): `start_edit_run` paused on "What should the last
title say?", Claude asked it as chat text, relayed his "Shop now", and pointed him at a review page nothing had started.

Now a person-only question is drawn in the Claude Desktop card as buttons (and in Claude Code's form); the press is the
person's answer under the Approve button's safeguards (a nonce sealed to that question and this client, single use,
10 minutes, the fast-press flag, origin "chat card, Claude Desktop", app-only tool). A relayed answer is confirmed or
changed the same way. Wherever Luigi sends the person to a page, it starts that page, opens the browser on the item the
first time, notifies after that, and gives a link; the review page it opens answers questions and relayed answers."""
import asyncio
import http.client
import json
import sys
import time
from pathlib import Path

import anyio
import mcp_types as types
import pytest
from mcp import Client

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF  # noqa: E402
from test_b6_editor import make_job  # noqa: E402

from luigi.agent import Scope, card, inchat  # noqa: E402
from luigi.agent.mcp_server import build  # noqa: E402
from luigi.editor import loop  # noqa: E402

END = "What should the last title say?"


class Host:
    """The page host as the MCP server sees it; records what it was asked to open."""

    def __init__(self):
        self.opened, self.items = [], []

    def link(self, rid=None):
        return f"http://127.0.0.1:1/agents#{rid}"

    def open_page(self, rid=None):
        self.opened.append(rid)
        return True

    def item_link(self, project, item, announce=True):
        self.items.append((project, item, announce))
        return f"http://127.0.0.1:1/review/{project}#{item}"

    opened_items = None

    def open_item(self, project, item="agents"):
        self.opened_items = (self.opened_items or []) + [(project, item)]
        return True


@pytest.fixture
def job(tmp_path, monkeypatch):
    card._FAILS.clear()
    j = make_job(tmp_path, monkeypatch, brief_={**{k: v for k, v in BRIEF.items() if k != "cta"}})
    j["host"] = Host()
    j["srv"] = build(j["store"], Scope(projects={"job"}, media_roots=[tmp_path / "footage"]), start_worker=lambda s: None, host=j["host"])
    yield j
    j["store"].close()


def desk():
    return types.Implementation(name="claude-ai", version="t")


def qcard(res):
    return (res.meta or {}).get("luigi/card", {}).get("questions") or {}


def pid(j):
    return j["store"].q1("SELECT id FROM projects")["id"]


def the_question(j):
    return next(q for q in loop.questions(j["store"], pid(j)) if q["topic"] == "cta")


def test_the_card_draws_the_question_with_buttons_and_a_press_lets_the_run_go_on(job, monkeypatch):
    """His exact flow: start_edit_run raises the end line question; the card shows it with its options as buttons; he
    presses "Shop now"; the answer is his, given in the card, and the run goes on."""
    monkeypatch.setattr(card, "QUICK_S", 0.0)

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            r = await c.call_tool("start_edit_run", {"project": "job"})
            tools = {t.name: t for t in (await c.list_tools()).tools}
            shown = r.structured_content["question_card"]
            q = shown[0]
            pressed = await c.call_tool(card.ANSWER_TOOL, {"question": q["id"], "nonce": qcard(r)[q["id"]], "action": "answer", "choice": "Shop now"})
            again = await c.call_tool("get_edit_run", {"project": "job"})
            return r.structured_content, shown, tools, pressed.structured_content, again.structured_content
    out, shown, tools, pressed, again = anyio.run(main)
    assert out["ok"] and END in shown[0]["question"] and shown[0]["kind"] == "ask"
    assert shown[0]["options"] == ["Shop now", "Try Clarava body lotion", "No end line"]
    assert tools[card.ANSWER_TOOL].meta["ui"]["visibility"] == ["app"]
    assert pressed["ok"] and pressed["answer"] == "Shop now", pressed
    q = the_question(job)
    assert q["state"] == "answered" and q["answer"] == "Shop now" and not loop.relayed(q) and q["via"] == "chat-card:claude-ai"
    row = job["store"].q1("SELECT client, args FROM tool_calls WHERE tool='answer_question_card'")
    assert row["client"] == "chat card, Claude Desktop" and json.loads(row["args"])["flags"] == []
    assert again["data"]["state"] != "waiting_decision" and again["data"]["questions"] == [] and again["data"]["brief"]["cta"] == "Shop now"


def test_a_fast_press_is_kept_but_waits_for_the_persons_confirmation(job):
    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            r = await c.call_tool("start_edit_run", {"project": "job"})
            q = r.structured_content["question_card"][0]
            return (await c.call_tool(card.ANSWER_TOOL, {"question": q["id"], "nonce": qcard(r)[q["id"]], "action": "answer", "choice": "Shop now"})).structured_content
    out = anyio.run(main)
    q = the_question(job)
    assert out["ok"] and out["flags"] and loop.relayed(q) and q["id"] in {x["id"] for x in loop.waiting_confirmation(job["store"], pid(job))}
    assert "possibly not by a person" in out["note"]


def test_a_relayed_answer_is_confirmed_or_changed_in_the_card(job, monkeypatch):
    monkeypatch.setattr(card, "QUICK_S", 0.0)

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            await c.call_tool("start_edit_run", {"project": "job"})
            qid = the_question(job)["id"]
            rel = await c.call_tool("answer_question", {"project": "job", "question": qid, "choice": "Shop now"})
            shown = rel.structured_content["question_card"]
            n = qcard(rel)[qid]
            ok = await c.call_tool(card.ANSWER_TOOL, {"question": qid, "nonce": n, "action": "confirm", "choice": "Shop now"})
            replay = await c.call_tool(card.ANSWER_TOOL, {"question": qid, "nonce": n, "action": "confirm", "choice": "Shop now"})
            return shown, ok.structured_content, replay.structured_content
    shown, ok, replay = anyio.run(main)
    assert shown[0]["kind"] == "confirm" and shown[0]["answer"] == "Shop now" and "No end line" in shown[0]["options"]
    q = the_question(job)
    assert ok["ok"] and not loop.relayed(q) and q["answer"] == "Shop now" and q["via"] == "chat-card:claude-ai"
    assert not replay["ok"]


def test_change_replaces_a_relayed_answer_with_the_persons_own(job, monkeypatch):
    monkeypatch.setattr(card, "QUICK_S", 0.0)

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            await c.call_tool("start_edit_run", {"project": "job"})
            qid = the_question(job)["id"]
            rel = await c.call_tool("answer_question", {"project": "job", "question": qid, "choice": "Shop now"})
            return (await c.call_tool(card.ANSWER_TOOL, {"question": qid, "nonce": qcard(rel)[qid], "action": "change", "choice": "No end line"})).structured_content
    out = anyio.run(main)
    q = the_question(job)
    assert out["ok"] and q["answer"] == "No end line" and not loop.relayed(q)


def test_question_button_safeguards(job, monkeypatch):
    """No nonce, someone else's nonce, a nonce for another question, an option the card did not show, a replay, another
    client: nothing is recorded. Clients other than Claude Desktop have no such tool."""
    monkeypatch.setattr(card, "QUICK_S", 0.0)

    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            r = await c.call_tool("start_edit_run", {"project": "job"})
            q = r.structured_content["question_card"][0]
            n = qcard(r)[q["id"]]
            tries = []
            for args in ({"question": q["id"], "nonce": "x.y", "action": "answer", "choice": "Shop now"},
                         {"question": "qst_other", "nonce": n, "action": "answer", "choice": "Shop now"},
                         {"question": q["id"], "nonce": n, "action": "answer", "choice": "Buy two get one"},
                         {"question": q["id"], "nonce": n, "action": "confirm", "choice": "Shop now"},
                         {"question": q["id"], "nonce": n, "action": "answer", "choice": "Shop now", "extra": 1}):
                tries.append((await c.call_tool(card.ANSWER_TOOL, args)).structured_content)
            return q, n, tries
    q, n, tries = anyio.run(main)
    assert all(not t["ok"] for t in tries) and the_question(job)["state"] == "open"

    async def other():
        async with Client(job["srv"], client_info=types.Implementation(name="codex", version="t")) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            res = (await c.call_tool(card.ANSWER_TOOL, {"question": q["id"], "nonce": n, "action": "answer", "choice": "Shop now"})).structured_content
            return names, res
    names, res = anyio.run(other)
    assert card.ANSWER_TOOL not in names and not res["ok"] and the_question(job)["state"] == "open"
    body = inchat.Sealer().open(n)
    assert body is None  # sealed by the server's own secret: another process cannot read or make one


def test_claude_code_asks_the_question_in_its_form_and_the_call_goes_on(job):
    seen = []

    async def cb(context, params):
        await asyncio.sleep(2.1)
        props = params.requested_schema["properties"]
        seen.append((params.message, props))
        if "answer" in props:
            return types.ElicitResult(action="accept", content={"answer": "Shop now"})
        return types.ElicitResult(action="accept", content={"decision": inchat.ONCE})

    async def main():
        async with Client(job["srv"], client_info=types.Implementation(name="claude-code", version="t"), elicitation_callback=cb) as c:
            r = (await c.call_tool("start_edit_run", {"project": "job"})).structured_content
            d = (await c.call_tool("draft_blueprint", {"project": "job"})).structured_content
            return r, (await c.call_tool("propose_change", {"project": "job", "run_key": r["data"]["run_key"], "expected_revision": d["data"]["revision"],
                                                            "blueprint": d["data"]["blueprint"]})).structured_content
    _r, out = anyio.run(main)
    q = the_question(job)
    assert any(END in m and p["answer"]["enum"] == ["Shop now", "Try Clarava body lotion", "No end line"] for m, p in seen), seen
    assert q["answer"] == "Shop now" and q["via"] == "chat-prompt:claude-code" and not loop.relayed(q)
    assert not (out.get("error") or {}).get("code") == "needs_decision", out


def test_every_question_points_at_an_opened_page_with_a_link(job):
    """The page that answers questions is started and opened by Luigi, and the link is in the result."""
    async def main():
        async with Client(job["srv"], client_info=desk()) as c:
            r = await c.call_tool("start_edit_run", {"project": "job"})
            qid = the_question(job)["id"]
            rel = await c.call_tool("answer_question", {"project": "job", "question": qid, "choice": "Shop now"})
            return r.structured_content, rel.structured_content
    r, rel = anyio.run(main)
    assert r["data"]["page"]["link"].startswith("http://127.0.0.1:1/review/job#")
    assert rel["data"]["page"]["link"] and rel["data"]["page"]["link"] in rel["data"]["next"]
    assert "review page (Agents tab)" not in rel["data"]["next"]
    assert ("job", "agents", True) in job["host"].items


# ---------------------------------------------------------------- the real page host
class Browser:
    def __init__(self):
        self.urls, self.notes = [], []

    def open(self, url):
        self.urls.append(url)
        return True

    def notify(self, title, text):
        self.notes.append((title, text))


def _get(port, path, cookie=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **({"Cookie": cookie} if cookie else {})})
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def test_the_auto_started_page_opens_the_review_page_on_the_item_and_answers_there(job):
    from urllib.parse import urlsplit

    from luigi.agent.panel_host import PanelHost

    assert job["api"].call("start_edit_run", {"project": "job"})["ok"]
    b = Browser()
    host = PanelHost(job["store"].root, open_browser=b.open, notify=b.notify)
    try:
        link = host.item_link("job", "agents")
        assert link.startswith(f"http://127.0.0.1:{host.port}/review/job") and "?c=" not in link and "t=" not in link
        assert len(b.urls) == 1 and "/review/job/agents?c=" in b.urls[0]          # opened on the item, with a one-time code the agent never sees
        again = host.item_link("job", "agents")
        assert again == link and len(b.urls) == 1 and len(b.notes) == 1     # after that: a notification, not another tab
        st, h, _ = _get(host.port, urlsplit(b.urls[0]).path + "?" + urlsplit(b.urls[0]).query)
        assert st == 302 and "t=" in h["Location"] and h["Location"].endswith("#agents")
        st2, _h2, _ = _get(host.port, "/review/job/agents")                 # without the browser's session: no way in
        assert st2 == 401
        c = http.client.HTTPConnection("127.0.0.1", host.port, timeout=10)   # the signed-out page asks Luigi for a fresh window on the same item
        c.request("POST", "/api/reopen", body=json.dumps({"review": "/review/job/agents"}),
                  headers={"Host": f"127.0.0.1:{host.port}", "Origin": f"http://127.0.0.1:{host.port}", "Content-Type": "application/json"})
        assert json.loads(c.getresponse().read())["opened"] and "/review/job/agents?c=" in b.urls[-1] and len(b.urls) == 2
        loc = urlsplit(h["Location"])
        st3, h3, page = _get(loc.port, loc.path + "?" + loc.query)
        assert st3 == 200 and f"luigi_rs_{loc.port}=" in h3.get("Set-Cookie", "")   # one cookie per page (N1)
        tok = dict(x.split("=", 1) for x in loc.query.split("&"))["t"]
        c = http.client.HTTPConnection("127.0.0.1", loc.port, timeout=10)
        c.request("GET", "/api/agents", headers={"Host": f"127.0.0.1:{loc.port}", "X-Luigi-Token": tok})
        ag = json.loads(c.getresponse().read())
        assert any(END in q["question"] for q in ag["questions"])
    finally:
        host.close()


def test_guide_and_messages_never_send_the_person_to_a_page_without_a_link():
    from luigi.agent import guide

    text = guide.HEAD
    assert "Never ask the person a Luigi question in chat text" in text
    src = (Path(__file__).parents[1] / "luigi" / "editor" / "tools.py").read_text()
    assert "review page (Agents tab)" not in src


def test_a_card_nonce_expires():
    s = inchat.Sealer()
    n = s.seal({"kind": "question", "exp": time.time() - 1})
    assert s.open(n) is None


def test_declining_claude_codes_form_records_nothing_and_gives_the_link(job):
    asked = []

    async def cb(context, params):
        asked.append(params.message)
        return types.ElicitResult(action="decline")

    async def main():
        async with Client(job["srv"], client_info=types.Implementation(name="claude-code", version="t"), elicitation_callback=cb) as c:
            r = (await c.call_tool("start_edit_run", {"project": "job"})).structured_content
            d = (await c.call_tool("draft_blueprint", {"project": "job"})).structured_content
            return (await c.call_tool("propose_change", {"project": "job", "run_key": r["data"]["run_key"], "expected_revision": d["data"]["revision"],
                                                         "blueprint": d["data"]["blueprint"]})).structured_content
    out = anyio.run(main)
    assert len(asked) == 1 and the_question(job)["state"] == "open"
    assert out["error"]["code"] == "needs_decision" and out["error"]["details"]["page"]["link"]
    assert ("job", "agents", True) in job["host"].items  # declined: no form asks, so the page is opened (PR 33 review 3)
