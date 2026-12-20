"""The Luigi card in Claude Desktop (MCP Apps, `io.modelcontextprotocol/ui`; B4 follow-up, 2 Dec 2026).

Claude Desktop renders a small page inside the chat for tools that point at `ui://luigi/card.html`. The card shows:
- an approval request: what will run, the revision, what leaves the Mac, the expected cost and the limit, the files;
  then the buttons (below), and one that asks Luigi to open its approval page in the browser;
- a job (preview, render, ingest): its stages and story, updated while it runs, and a player for a finished preview.

Approving: in Claude Desktop (client name "claude-ai") the card has Approve once and Decline buttons (Ravindra's choice,
2 Dec 2026; see the section below and docs/SECURITY.md). It never grants the 12 hour routine choice: where that would
apply, a third control opens Luigi's page on the request, where routine is granted.
Elsewhere, and whenever the button is refused, approval is in the chat prompt (Claude Code) or on Luigi's approval page,
which `open_approval_page` shows on the person's screen. Clients without MCP Apps (Claude Code, Codex) show the same
tool results as text.
"""
from __future__ import annotations

import base64
import os as _os
import threading
import time
from importlib import resources
from pathlib import Path

UI_EXT = "io.modelcontextprotocol/ui"
APP_MIME = "text/html;profile=mcp-app"
CARD_URI = "ui://luigi/card.html"
PREVIEW_SCHEME = "luigi-preview://"
OPEN_TOOL = "open_approval_page"
CARD_TOOLS = {"preview", "start_render", "get_job", "apply_edit_batch", "undo_edit_batch", "ingest_assets", "create_project",
              "propose_change", "apply_small_fix", "get_frames", "watch_revision", "request_spend", "start_edit_run",
              "propose_plan", "make_look_test", "make_asset_sheets", "make_voice_test",   # B6.5
              # PR 33 review: every tool whose result can carry a question, a confirm or a page (reads that build a run, plan or
              # question view, and every write); list_tools also gives the card to every non-read tool
              "answer_question", "answer_job_decision", "draft_blueprint", "get_edit_run", "get_looks", "get_plan", "interpret_brief",
              "record_preference", "cancel_job", "inspect_revision"}
PAGE_TOOL = "open_luigi_page"
PAGE_ITEMS = ("agents", "plan", "compare", "changes")
MAX_PREVIEW_BYTES = 40 * 1024 * 1024
OPEN_EVERY_S = 60.0
OPEN_WINDOW_S, OPEN_MAX_PER_WINDOW = 300.0, 3  # at most three tabs in five minutes, whatever the requests (PR 29 review 2)
_OPENED: dict[str, float] = {}
_RECENT: list[float] = []
_LOCK = threading.Lock()


def html() -> str:
    return resources.files("luigi.agent").joinpath("static", "card.html").read_text(encoding="utf-8")


def _may_open(key: str) -> str | None:
    """None when a tab may open now (and counts it); else why not. One a minute per key, three in five minutes overall."""
    with _LOCK:
        now = time.time()
        _RECENT[:] = [t for t in _RECENT if now - t < OPEN_WINDOW_S]
        if now - _OPENED.get(key, 0.0) < OPEN_EVERY_S:
            return "Luigi opened this page a moment ago; look for that browser window, or open the link."
        if len(_RECENT) >= OPEN_MAX_PER_WINDOW:
            return "Luigi has opened several pages in the last few minutes, so it did not open another; open the link yourself."
        _OPENED[key] = now
        if len(_OPENED) > 512:
            del _OPENED[next(iter(_OPENED))]
        _RECENT.append(now)
    return None


def open_item(api, host, args: dict) -> dict:
    """The card's page buttons (PR 33 review 6): Desktop's sandbox may block a plain link, so the card asks Luigi to open
    the project's review page on an item, as the Approve card does for its page. It only shows a page; it never answers."""
    from ..safety import check_slug

    if set(args) != {"project", "item"} or not all(isinstance(args.get(k), str) for k in ("project", "item")) or args["item"] not in PAGE_ITEMS:
        return {"ok": False, "error": {"code": "invalid_args", "message": "open_luigi_page takes only {project, item}"}}
    try:
        check_slug(args["project"])
        proj = api.store.project(args["project"])
    except Exception:  # noqa: BLE001
        proj = None
    if proj is None or not api._in_scope(proj):
        return {"ok": False, "error": {"code": "not_found", "message": "no such project here"}}
    slug, item = proj["slug"], args["item"]
    link = None
    try:
        link = host.item_link(slug, item, False) if host is not None and hasattr(host, "item_link") else None
    except Exception:  # noqa: BLE001
        link = None
    if link is None:
        return {"ok": True, "opened": False, "link": None,
                "note": f"Luigi cannot open a browser from here. Open the review page yourself with `luigi review {slug}`."}
    why = _may_open(f"page:{slug}:{item}")
    if why:
        return {"ok": True, "opened": False, "link": link, "note": why}
    opened = bool(host.open_item(slug, item))
    out = {"ok": True, "opened": opened, "link": link}
    if not opened:
        out["note"] = "Luigi could not open the browser. Open the link yourself."
    return out


def open_page(api, host, args: dict) -> dict:
    """The card's only action. It opens the page for a pending request this server may see; it never grants."""
    from . import approvals

    if set(args) != {"request"} or not isinstance(args.get("request"), str):
        return {"ok": False, "error": {"code": "invalid_args", "message": "open_approval_page takes only {request}"}}
    rid = args["request"]
    a = approvals.get(api.store, rid) if rid.startswith("apr_") else None
    if a is None or not api._in_scope(api.store.project(a["project"])) or a["status"] != "pending":
        return {"ok": False, "error": {"code": "not_found", "message": "no pending request with that id here"}}
    link = None
    try:
        link = host.link(rid) if host else None
    except Exception:  # noqa: BLE001
        link = None
    if not host:
        return {"ok": True, "opened": False, "request": rid, "link": link,
                "note": "Luigi cannot open a browser from here. Open Luigi's Agents page yourself and answer the request there."}
    with _LOCK:  # one tab a minute per request and three in five minutes overall (review 2); when refused, say so with the link
        now = time.time()
        _RECENT[:] = [t for t in _RECENT if now - t < OPEN_WINDOW_S]
        if now - _OPENED.get(rid, 0.0) < OPEN_EVERY_S:
            return {"ok": True, "opened": False, "request": rid, "link": link,
                    "note": "Luigi opened the page for this request a moment ago; look for that browser window, or open the link."}
        if len(_RECENT) >= OPEN_MAX_PER_WINDOW:
            return {"ok": True, "opened": False, "request": rid, "link": link,
                    "note": "Luigi has opened several pages in the last few minutes, so it did not open another; open the link, or Luigi's Agents page, yourself."}
        _OPENED[rid] = now
        if len(_OPENED) > 512:
            del _OPENED[next(iter(_OPENED))]
        _RECENT.append(now)
    opened = bool(host.open_page(rid))
    out = {"ok": True, "opened": opened, "request": rid, "link": link}
    if not opened:
        out["note"] = "Luigi could not open the browser. Open the link, or Luigi's Agents page, yourself."
    return out


def read(api, uri: str):
    """resources/read for the card and for a finished preview's video (as base64; MCP Apps block file:// URLs)."""
    import mcp_types as types

    if uri == CARD_URI:
        return types.ReadResourceResult(contents=[types.TextResourceContents(uri=uri, mime_type=APP_MIME, text=html())])
    if uri.startswith(PREVIEW_SCHEME):
        if not is_card_client(api.client):  # only the card plays it; other clients open it on Luigi's page (PR 29 review 3)
            raise ValueError("the preview video is shown only in the Claude Desktop card; open it on Luigi's page")
        jid = uri[len(PREVIEW_SCHEME):]
        try:
            j = api.jobs.job(jid)
        except Exception:  # noqa: BLE001
            j = None
        if j is None or j["kind"] != "preview" or j["state"] != "completed" or not api._in_scope(api.store.project(j["project"])):
            raise ValueError("no finished preview with that id here")
        p = Path((j["outputs"] or {}).get("preview") or "")
        if not p.is_file() or p.stat().st_size > MAX_PREVIEW_BYTES:
            raise ValueError("the preview file is missing or too large to show in the chat")
        # The video goes to the chat client to be shown to the person who owns the project. That is a deliberate, documented
        # exception to `policy.share_for_reasoning`, which refuses media as input to a model's reasoning: this is display,
        # not reasoning input. It still follows the project's policy (Local only refuses) and is recorded as a send
        # (docs/SECURITY.md, "Approvals in the chat"; PR 29 review 2).
        from ..resources import policy as rpolicy

        pol = api._policy(api.store.revision(j["project"])["doc"])
        if pol == "local_only":
            raise ValueError("this project is Local only, so its preview is not sent to the chat; open it on Luigi's page")
        rpolicy.record(api.store, f"client:{api.client}", f"preview video of job {jid}", "media", p.stat().st_size, pol,
                       "preview shown in the Luigi card", job=jid)
        return types.ReadResourceResult(contents=[types.BlobResourceContents(uri=uri, mime_type="video/mp4", blob=base64.b64encode(p.read_bytes()).decode())])
    raise ValueError(f"unknown resource {uri}")


def listing():
    import mcp_types as types

    return types.ListResourcesResult(resources=[types.Resource(uri=CARD_URI, name="Luigi card", mime_type=APP_MIME)])


# ---------------------------------------------------------------- the Approve button (Ravindra's choice, 2 Dec 2026)
# He was told the risk in plain words and chose it: Claude Desktop hides the card's action from the model's tool list
# but the MCP Apps spec does not make it refuse a model call to it, and Luigi cannot tell who pressed. Mitigations:
# - only for a client that names itself "claude-ai" (Claude Desktop; the name is self-declared, matched exactly), and
#   never for a client that asks in the chat;
# - the action needs a nonce Luigi gives the card in the result's `_meta` (not in the text the model reads); a model that
#   has only the tool name and the request id cannot approve. This holds only if Desktop keeps `_meta` out of the model's
#   context, which the spec describes as the intent but does not require;
# - the nonce is sealed to that request, its plan, this client, the choices and amounts the card showed; it expires in
#   10 minutes and works once;
# - failed attempts lock that request's button for a minute; every answer is recorded as "chat card, Claude Desktop";
#   an answer within 2 s of the card appearing is flagged;
# - the card never grants the 12 hour routine choice: where it would apply, its control opens Luigi's page (review 4);
# - a card whose request's revision has moved is refused, so the person is never told "approved" for nothing;
# - a render or any spend names the amount on the button.
# The gap that remains is written in docs/SECURITY.md ("The Approve button in the Claude Desktop card").
APPROVE_TOOL = "approve_from_card"
ANSWER_TOOL = "answer_from_card"  # the card's buttons on an editorial question or a relayed answer (questions.py, 3 Dec 2026)
ANSWER_ACTIONS = ("answer", "confirm", "change")
QUICK_S = 2.0  # a press faster than this after the card appeared was possibly not by a person
APPROVE_CHOICES = ("once", "decline")  # the card never grants the 12 hour routine choice (coordinator, PR 29 review 4)
ROUTINE_ON_PAGE = "routine_on_page"    # where routine would apply: a control that opens Luigi's page on this request
CARD_CLIENTS = {c.strip() for c in _os.environ.get("LUIGI_CARD_CLIENTS", "claude-ai").split(",") if c.strip()}
FAIL_WINDOW_S, FAIL_MAX, FAIL_KEYS_MAX = 60.0, 5, 512
NONCE_TTL_S = 600.0
_FAILS: dict[tuple[str, str], list[float]] = {}


def is_card_client(name: str) -> bool:
    return (name or "") in CARD_CLIENTS  # exact: "Claude-AI" or " claude-ai " is another client (PR 29 review 3)


def choices(store, sealer, req: dict) -> list[dict]:
    """Approve once and Decline. Where the chat would offer the 12 hour routine choice, a third control opens Luigi's page
    on this request instead: from Claude Desktop, routine is granted only on the page (PR 29 review 4)."""
    from . import approvals, inchat

    cost = approvals.max_cost(req)
    once = "Approve once" + (f" (up to USD {cost:.2f})" if cost is not None else "")
    out = [{"id": "once", "label": once}, {"id": "decline", "label": "Decline"}]
    if inchat.offer_routine(store, req, sealer.started):
        out.append({"id": ROUTINE_ON_PAGE, "label": "Approve routine work for 12 hours on Luigi's page", "page": True})  # the page states its scope
    return out


def nonce(sealer, req: dict, client: str, shown: list[dict]) -> str:
    """Sealed to the request, its plan, its revision, the client and exactly the choices (with their amounts) the card shows."""
    now = time.time()
    return sealer.seal({"kind": "card", "apr": req["id"], "plan": req.get("plan_sha"), "rev": req.get("base_rev"), "client": client,
                        "choices": {c["id"]: c["label"] for c in shown if c["id"] in APPROVE_CHOICES}, "issued": now, "exp": now + NONCE_TTL_S})


def _key(api, args: dict) -> tuple[str, str]:
    rid = args.get("request") if isinstance(args.get("request"), str) else ""
    return (str(api.client)[:64], rid[:40])


def _prune(now: float) -> None:
    """Keep the failure table small: expired entries go, and past FAIL_KEYS_MAX keys the oldest go (PR 29 review 4)."""
    if len(_FAILS) <= FAIL_KEYS_MAX:
        return
    for key in [x for x, ts in _FAILS.items() if now - ts[-1] >= FAIL_WINDOW_S]:
        del _FAILS[key]
    while len(_FAILS) > FAIL_KEYS_MAX:
        del _FAILS[next(iter(_FAILS))]


def _fail(api, args: dict, msg: str) -> dict:
    now = time.time()
    with _LOCK:
        k = _key(api, args)
        ts = [t for t in _FAILS.pop(k, []) if now - t < FAIL_WINDOW_S][-FAIL_MAX:] + [now]
        _FAILS[k] = ts  # re-inserted last, so the oldest keys are first
        _prune(now)
    return {"ok": False, "error": {"code": "approval_required", "message": msg}}


def _locked(api, args: dict) -> bool:
    now = time.time()
    with _LOCK:
        return sum(1 for t in _FAILS.get(_key(api, args), []) if now - t < FAIL_WINDOW_S) >= FAIL_MAX


def approve(api, sealer, args: dict) -> dict:
    """The card's Approve and Decline. Grants only with a valid nonce for this exact request, from this client, for a choice
    the card showed (at the amount it showed), once."""
    from . import activity, approvals

    if set(args) != {"request", "nonce", "choice"} or not all(isinstance(args[x], str) for x in args):
        return _fail(api, args, "approve_from_card takes {request, nonce, choice}")
    body = sealer.open(args["nonce"])
    valid = bool(body) and body.get("kind") == "card" and body.get("apr") == args["request"] and body.get("client") == api.client
    if not valid:
        # only calls without this card's valid nonce count toward, or are stopped by, the lock: junk calls can never lock
        # out the person's real press (PR 29 review 4)
        if _locked(api, args):
            return {"ok": False, "error": {"code": "approval_required", "message": "too many failed attempts; use Luigi's approval page"}}
        return _fail(api, args, "this card's approval has expired or does not belong to this request")
    req = approvals.get(api.store, body["apr"])
    if req is None or req["status"] != "pending" or req.get("plan_sha") != body.get("plan") or not api._in_scope(api.store.project(req["project"])):
        return _fail(api, args, "the request was already answered or changed")
    head = api.store.project(req["project"])["head"]
    if args["choice"] != "decline" and (head != req["base_rev"] or body.get("rev") != req["base_rev"]):  # decline always works (M2)
        return {"ok": False, "error": {"code": "approval_required", "message": f"the project changed since this card was drawn (revision "
                                       f"{req['base_rev']}, now {head}), so approving it would cover nothing; ask Claude to call again for a new card"}}
    shown = body.get("choices") or {}
    now_offered = {c["id"]: c["label"] for c in choices(api.store, sealer, req)}
    if (args["choice"] not in APPROVE_CHOICES or args["choice"] not in shown
            or now_offered.get(args["choice"]) != shown[args["choice"]]):  # only once or decline, as this card showed them
        return _fail(api, args, "that answer is not available on the card; use Luigi's approval page")
    latency = time.time() - float(body.get("issued") or 0)
    if not sealer.spend(args["nonce"]):
        return _fail(api, args, "this card was already answered")
    origin = {"auth": "chat card", "client": api.client, "latency_s": round(latency, 2)}
    by = "chat card (Claude Desktop)"  # the origin, not proof of a person (PR 29 review 3)
    try:
        if args["choice"] == "decline":
            out = approvals.decline(api.store, req["id"], by, by)
            activity.record_answer(api.store, out, "decline", origin, req["created"])
            return {"ok": True, "status": "declined", "request": req["id"]}
        out = approvals.grant(api.store, req["id"], by, by, None, approvals.DEFAULT_HOURS, [], [], exact=True)
    except ValueError:  # answered elsewhere (the page, the terminal) between the check and the write
        return {"ok": False, "error": {"code": "approval_required", "message": "the request was answered elsewhere meanwhile"}}
    activity.record_answer(api.store, out, "approve", origin, req["created"])
    return {"ok": True, "status": "approved", "request": req["id"], "scope": "this change, once",
            "next": "Tell Claude to go on; it calls the same tool again."}
