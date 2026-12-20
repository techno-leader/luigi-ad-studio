"""Local web studio: browse brands, projects and films, see the plan and cost, run a stage, watch the result.

Security model (it controls paid API calls and private brand media, so it is locked down):
- binds 127.0.0.1 only; a random token is minted per run and printed once; every API call and media request needs it
- the Host header must be 127.0.0.1:<port> or localhost:<port> (blocks DNS rebinding); a POST with an Origin
  header from anywhere else is refused (blocks cross-site requests)
- state-changing calls are POST with a JSON body under 64 KB; spending needs an explicit confirmed amount that covers
  the estimate; one job at a time
- the agents page (/agents) shows agent activity and lets the person approve or decline agents' requests (B4)
- files are served only from projects' EXPORTS folders, through safe_join and an extension allowlist
- strict Content-Security-Policy, nosniff, no framing, no referrer; static assets only from the package
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import re
import secrets
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlsplit

from .. import keys, safety, styles
from ..pipeline import Builder, Workspace
from ..providers import Router

MAX_BODY = 64 * 1024
MEDIA_EXT = {".mp4", ".jpg", ".jpeg", ".png", ".srt", ".json", ".html", ".wav"}
STATIC = {"/app.js": "application/javascript", "/app.css": "text/css", "/agents.js": "application/javascript", "/agents.css": "text/css",
          "/reopen.js": "application/javascript"}
REOPEN_PAGE = (b'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
               b'<title>Luigi</title><link rel="stylesheet" href="/agents.css"></head><body><div class="wrap"><p class="lbl">Luigi</p>'
               b'<h1>This window is signed out</h1><p class="lede" id="msg">Luigi is opening a fresh window for you.</p></div>'
               b'<script src="/reopen.js"></script></body></html>')
REOPEN_EVERY_S = 20.0
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.log: list[str] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.label = ""
        self.started = 0.0

    def snapshot(self) -> dict:
        return {"running": self.running, "label": self.label, "log": self.log[-80:], "error": self.error, "result": self.result,
                "elapsed_s": round(time.time() - self.started, 1) if self.started else 0}


def _static(name: str) -> bytes:
    return resources.files("luigi.web").joinpath("static", name).read_bytes()


class Studio:
    def __init__(self, ws: Workspace, port: int, token: str | None = None):
        self.ws = ws
        self.port = port
        self.token = token or secrets.token_urlsafe(24)
        self.sessions: set[str] = set()       # browser sessions made from a one-time code (cookie luigi_s)
        self.codes: dict[str, float] = {}     # one-time codes -> expiry; the link the terminal prints carries one, not the token
        self.no_browser = False
        self.started = time.time()
        self.reopen = None          # set by whoever runs the page: opens the browser on it with a fresh one-time code
        self.reopen_item = None     # the same for a project's review page on one item (PanelHost.open_item)
        self._last_reopen = 0.0
        self.job = Job()
        self.job_id: str | None = None
        self._worker: threading.Thread | None = None
        self._reviews: dict[str, tuple] = {}  # project slug -> (server, ReviewApp), started on demand
        self._review_lock = threading.Lock()

    def new_code(self, ttl_s: float = 600.0) -> str:
        c = secrets.token_urlsafe(18)
        self.codes[c] = time.time() + ttl_s
        return c

    def use_code(self, c: str) -> str | None:
        """Trade a one-time code for a browser session id (once)."""
        exp = self.codes.pop(c, None)
        if exp is None or time.time() > exp:
            return None
        sid = secrets.token_urlsafe(24)
        self.sessions.add(sid)
        return sid

    def cookie_name(self) -> str:
        """One cookie per server: cookies on 127.0.0.1 ignore the port, so two pages must not share a name (review 2, N1)."""
        return f"luigi_s_{self.port}"

    def try_reopen(self, request_id: str | None, review: str | None = None) -> bool:
        """Open the browser on this page (or, from a signed-out review link, on that project's review page and item) with
        a fresh code, at most once every REOPEN_EVERY_S seconds. The code goes only to the browser that opens, never to
        the caller."""
        if self.reopen is None or time.time() - self._last_reopen < REOPEN_EVERY_S:
            return False
        m = re.fullmatch(r"/review/([a-z0-9][a-z0-9_\-]{0,63})(?:/([a-z]{1,12}))?", review) if isinstance(review, str) else None
        if m and self.reopen_item is not None:
            self._last_reopen = time.time()
            try:
                return bool(self.reopen_item(m.group(1), m.group(2) or "agents"))
            except Exception:  # noqa: BLE001
                return False
        self._last_reopen = time.time()
        rid = request_id if isinstance(request_id, str) and re.fullmatch(r"apr_[0-9A-Za-z]{1,40}", request_id or "") else None
        try:
            return bool(self.reopen(rid))
        except Exception:  # noqa: BLE001
            return False

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    # ---------------- the review page, started on demand (3 Dec 2026: questions, relayed answers, plan sign-off and spend
    # requests are answered there, so Luigi starts it the way it starts this page; the person never goes to a terminal)
    REVIEW_ITEMS = ("agents", "plan", "compare", "changes")

    def review_url(self, slug: str, item: str | None = None) -> str:
        """The review page of one project, started in this process the first time, with a fresh one-time code. The URL
        carries that page's key, so it goes only to a browser holding this page's session, never to an agent."""
        from ..review.local import LocalBackend
        from ..review.server import make_server as make_review

        safety.check_slug(slug, "project")
        with self._review_lock:
            got = self._reviews.get(slug)
            if got is None:
                srv, app = make_review(LocalBackend(self._store(), slug), port=0)
                threading.Thread(target=srv.serve_forever, name=f"luigi-review-{slug}", daemon=True).start()
                self._reviews[slug] = got = (srv, app)
        app = got[1]
        frag = f"#{item}" if item in self.REVIEW_ITEMS else ""
        return f"http://127.0.0.1:{app.port}/?t={app.token}&c={app.new_code()}{frag}"

    def close_reviews(self) -> None:
        import contextlib

        with self._review_lock:
            for srv, _app in self._reviews.values():
                with contextlib.suppress(Exception):
                    srv.shutdown()
                    srv.server_close()
            self._reviews.clear()

    # ---------------- data
    def state(self) -> dict:
        ws = Workspace(self.ws.root)  # re-read config each time
        projects = []
        for slug in ws.projects():
            p = ws.project(slug)
            films = []
            for fid in p.films():
                ex = p.exports_dir / fid
                v = ex / f"{fid}_verify.json"
                ver = json.loads(v.read_text(encoding="utf-8")) if v.is_file() else None
                try:
                    f = p.film(fid)
                    title, style, angle, dur = f.get("title"), f.get("style"), f.get("angle"), f.duration()
                except Exception as e:  # show a broken spec instead of failing the page
                    title, style, angle, dur = fid, "?", f"spec error: {safety.redact(e)[:200]}", 0
                films.append({"id": fid, "title": title, "style": style, "angle": angle, "duration": dur,
                              "verify": ver, "has_master": (ex / f"{fid}_9x16.mp4").is_file(), "has_web": (ex / f"{fid}_web.mp4").is_file()})
            projects.append({"slug": slug, "title": p.data.get("title", slug), "brand": p.data.get("brand"), "budget": p.ledger.budget,
                             "spent": p.ledger.spent(), "films": films})
        r = ws.router()
        return {"workspace": str(ws.root), "projects": projects, "brands": ws.brands(), "providers": r.table(),
                "keys": {n: keys.has(n, ws.env_file) for n in ("FAL_KEY", "HF_KEY", "HF_API_KEY")},
                "styles": [{"name": n, "title": c.title, "description": c.description} for n, c in sorted(styles.STYLES.items())]}

    def plan(self, project: str, film: str, provider: str | None) -> dict:
        ws = Workspace(self.ws.root)
        b = Builder(ws.project(project), film, router=ws.router(provider) if provider != "mock" else Router(only="mock"))
        return b.plan()

    def start(self, body: dict) -> dict:
        project, film = body.get("project"), body.get("film")
        safety.check_slug(project, "project")
        safety.check_slug(film, "film")
        stages = body.get("stages") or ["stills", "clips", "sound", "master"]
        if not isinstance(stages, list) or any(s not in ("stills", "clips", "sound", "sheet", "master") for s in stages):
            raise ValueError("bad stages")
        provider = body.get("provider")
        if provider not in (None, "", "fal", "higgsfield", "local", "mock"):
            raise ValueError("bad provider")
        limit = body.get("limit")
        if limit is not None and (not isinstance(limit, int) or not 1 <= limit <= 100):
            raise ValueError("bad limit")
        plan = self.plan(project, film, provider or None)
        hard = [p for p in plan["problems"] if "oner fallback" not in p]
        if hard:
            return {"started": False, "problems": hard}
        est = float(plan["estimate_total"])
        confirm = body.get("confirm_usd")
        if est > 0 and (not isinstance(confirm, (int, float)) or confirm + 1e-9 < est):
            return {"started": False, "needs_confirm_usd": est}
        # B1: the render is a durable job on the shared project (imported from the film spec, synced when the spec changed),
        # so it survives a restart of this server and shows in `luigi job list`
        from ..jobs import Jobs
        from ..jobs.store import LIVE
        from ..project import Store, StoreError
        from ..project.legacy import import_film, sync_film
        from ..project.service import Service

        with self.job.lock:
            store = Store(self.ws.root)
            svc, jobs = Service(store), Jobs(store)
            slug = f"{project}-{film}"
            who = {"kind": "ui", "name": "studio"}
            try:
                store.project(slug)
                sync_film(svc, Workspace(self.ws.root), slug, actor=who)
            except StoreError:
                import_film(svc, Workspace(self.ws.root), project, film, slug, actor=who)
            live = [j for j in jobs.list(slug) if j["state"] in LIVE]
            if live:
                return {"started": False, "busy": self.job.label or live[0]["id"]}
            self.job_id = jobs.submit(slug, "legacy_film", options={"stages": stages, "limit": limit, "provider": provider or None,
                                                                    "confirm_usd": est})
            self.job.label, self.job.started = f"{project}/{film} {','.join(stages)}", time.time()
            self._ensure_worker()
        return {"started": True, "estimate_usd": est, "job": self.job_id}

    # ---------------- B4: agent activity and approvals (no chat, no model)
    def _store(self):
        from ..project.store import Store

        return Store(self.ws.root)

    def agents(self, project: str | None, refused_only: bool) -> dict:
        from ..agent import activity

        if project:
            safety.check_slug(project, "project")
        return activity.snapshot(self._store(), project or None, refused_only=refused_only)

    def decide_approval(self, body: dict, origin: dict | None = None) -> dict:
        """A person's answer from the panel. The panel is reached only with this run's token (printed in the terminal
        that started `luigi serve`), which MCP clients never see, so an agent cannot approve its own request here."""
        import os

        from ..agent import approvals
        from ..agent.approvals import ROUTINE_JOBS, ROUTINE_OPS

        aid, action = str(body.get("id") or ""), body.get("action")
        if action == "decline_waiting":  # one action for junk: every request still waiting from one agent on one project
            from ..agent import activity

            project, requester = str(body.get("project") or ""), str(body.get("requester") or "")
            safety.check_slug(project, "project")
            if not requester or len(requester) > 80:
                raise ValueError("send {action: decline_waiting, project, requester}")
            store = self._store()
            p = store.project(project)
            who = f"human:{os.environ.get('USER', 'person')}"
            ids = approvals.decline_waiting(store, p["id"], requester, who, "web-panel")
            for i in ids:
                activity.record_answer(store, approvals.get(store, i), "decline", origin or {}, approvals.get(store, i)["created"])
            return {"declined": ids}
        if not aid.startswith("apr_") or action not in ("approve", "decline", "revoke"):
            raise ValueError("send {id: apr_..., action: approve | decline | revoke}")
        store = self._store()
        a = approvals.get(store, aid)
        if a is None:
            raise KeyError(f"no approval request {aid}")
        who = f"human:{os.environ.get('USER', 'person')}"
        if action == "decline":
            if a["status"] != "pending":
                raise ValueError(f"approval {aid} is already {a['status']}")
            out = approvals.decline(store, aid, who, "web-panel")
        elif action == "revoke":
            if a["status"] not in ("granted", "used"):
                raise ValueError(f"approval {aid} is {a['status']}, not active")
            out = approvals.revoke(store, aid, who)
        else:
            head = store.project(a["project"])["head"]
            if a["status"] == "pending" and head != a["base_rev"]:  # approving would cover nothing (PR 29 follow-up, M2)
                raise ValueError(f"the project changed since this request (revision {a['base_rev']}, now {head}), so approving it "
                                 "would cover nothing; decline it, and the agent asks again for the new revision")
            spend = body.get("max_spend_usd", approvals.DEFAULT_MAX_SPEND_USD)
            hours = body.get("hours", approvals.DEFAULT_HOURS)
            if not isinstance(spend, int | float) or isinstance(spend, bool) or not 0 <= float(spend) <= 1000:
                raise ValueError("max_spend_usd is a number of dollars from 0 to 1000")
            if not isinstance(hours, int | float) or isinstance(hours, bool) or not 0.25 <= float(hours) <= 168:
                raise ValueError("hours is from 0.25 to 168")
            # a priced call, or a look test (renders of a beat): this call only, once (B6.5), whatever the tick box said
            exact = bool(body.get("exact")) or approvals.exact_only(a)
            out = approvals.grant(store, aid, who, "web-panel", float(spend), float(hours), ROUTINE_OPS, ROUTINE_JOBS, exact=exact)
        from ..agent import activity

        rec = activity.record_answer(store, out, action, origin or {}, a["created"])
        return {"approval": {"id": out["id"], "status": out["status"], "describe": approvals.describe(out)}, "confirmed": rec["confirmed"]}

    def _ensure_worker(self) -> None:
        from ..jobs import Worker
        from ..project import Store

        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=lambda: Worker(Store(self.ws.root)).run(idle_exit_s=30), daemon=True)
        self._worker.start()

    def job_snapshot(self) -> dict:
        """The studio page's job box, read from the durable job (same shape as before B1)."""
        if not self.job_id:
            return self.job.snapshot()
        from ..jobs import Jobs
        from ..jobs.store import LIVE
        from ..project import Store

        jobs = Jobs(Store(self.ws.root))
        st = jobs.status(self.job_id)
        log = [safety.redact(e["message"]) for e in jobs.events(self.job_id) if e["kind"] in ("story", "state")]
        err = None
        if st["state"] in ("failed", "outcome_unknown", "cancelled"):
            err = next((e["message"] for e in reversed(jobs.events(self.job_id, "state"))), st["state"])
        out = st["outputs"] or {}
        return {"running": st["state"] in LIVE, "label": self.job.label, "log": log[-80:], "error": err, "job": self.job_id, "state": st["state"],
                "result": {"verify": out.get("verify"), "spent": out.get("spent"), "ready": st["ready"]} if st["state"] == "completed" else None,
                "elapsed_s": st["elapsed_s"]}


def make_handler(studio: Studio):
    class H(BaseHTTPRequestHandler):
        server_version = "luigi-studio"
        sys_version = ""

        def log_message(self, fmt, *args):  # quiet, and never log query strings (they carry the token)
            pass

        # ---------------- helpers
        def _headers(self, status: int, ctype: str, length: int, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, status: int, body: bytes, ctype: str = "application/json"):
            self._headers(status, ctype, len(body))
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, default=str).encode())

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in studio.allowed_hosts()

        def _origin_ok(self) -> bool:
            o = self.headers.get("Origin")
            return o is None or o in {f"http://{h}" for h in studio.allowed_hosts()}

        def _session(self) -> str | None:
            name = studio.cookie_name()
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == name and v in studio.sessions:
                    return v
            return None

        def _auth(self, q: dict) -> str | None:
            """How this request proved itself: "session" (a browser that came through a one-time code), "token" (the raw
            run token, as scripts and the old links do), or None."""
            if self._session():
                return "session"
            t = self.headers.get("X-Luigi-Token") or (q.get("t") or [""])[0]
            return "token" if t and hmac.compare_digest(t.encode("utf-8", "replace"), studio.token.encode()) else None

        def _token_ok(self, q: dict) -> bool:
            return self._auth(q) is not None

        def _page(self, name: str, q: dict):
            code = (q.get("c") or [""])[0]
            if code:
                sid = studio.use_code(code)
                if not sid:
                    return self._send(401, REOPEN_PAGE, "text/html; charset=utf-8")
                self._headers(303, "text/plain", 0, {"Location": "/" if name == "index.html" else "/agents",
                                                     "Set-Cookie": f"{studio.cookie_name()}={sid}; HttpOnly; SameSite=Strict; Path=/"})
                return None
            if not self._token_ok(q):  # signed out: the page asks the running server to reopen itself (no terminal)
                return self._send(401, REOPEN_PAGE, "text/html; charset=utf-8")
            page = _static(name).replace(b"__TOKEN__", studio.token.encode())
            return self._send(200, page, "text/html; charset=utf-8")

        def _review(self, path: str, q: dict):
            """Only a browser with this page's session (or the one-time code Luigi opened it with) is sent on, with the
            review page's key; anyone else gets the signed-out page, which asks Luigi for a fresh window."""
            parts = [x for x in path[len("/review/"):].split("/") if x]
            if not parts or len(parts) > 2:
                return self._json(404, {"error": "not found"})
            slug, item = parts[0], (parts[1] if len(parts) == 2 else None)
            extra = {}
            code = (q.get("c") or [""])[0]
            sid = studio.use_code(code) if code else self._session()
            if not sid:
                return self._send(401, REOPEN_PAGE, "text/html; charset=utf-8")
            if code:
                extra["Set-Cookie"] = f"{studio.cookie_name()}={sid}; HttpOnly; SameSite=Strict; Path=/"
            try:
                studio._store().project(slug)
                url = studio.review_url(slug, item)
            except Exception:  # noqa: BLE001 (an unknown project, or one that cannot be read)
                return self._json(404, {"error": "no such project here"})
            self._headers(302, "text/plain", 0, {"Location": url, **extra})
            return None

        def _origin(self) -> dict:
            """Where an approval answer came from, kept with it (review 3, item 1)."""
            import os

            try:
                tty = os.ttyname(0)
            except OSError:
                tty = None
            sid = self._session()
            return {"auth": "browser session" if sid else "raw token", "session": sid[:8] if sid else None, "remote": self.client_address[0],
                    "user_agent": (self.headers.get("User-Agent") or "")[:200], "serve_pid": os.getpid(), "serve_ppid": os.getppid(),
                    "serve_tty": tty, "serve_no_browser": studio.no_browser, "serve_started": studio.started}

        # ---------------- routes
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            if not self._host_ok():
                return self._send(HTTPStatus.MISDIRECTED_REQUEST, b'{"error":"bad host"}')
            if u.path in STATIC:
                return self._send(200, _static(u.path[1:]), STATIC[u.path] + "; charset=utf-8")
            if u.path == "/":
                return self._page("index.html", q)
            if u.path == "/agents":
                return self._page("agents.html", q)
            if u.path.startswith("/review/"):  # /review/<project>[/<item>]: the review page, opened on that item
                return self._review(u.path, q)
            if not self._token_ok(q):
                return self._json(401, {"error": "token required"})
            try:
                if u.path == "/api/agents":
                    return self._json(200, studio.agents((q.get("project") or [None])[0], (q.get("refused") or [""])[0] == "1"))
                if u.path == "/api/state":
                    return self._json(200, studio.state())
                if u.path == "/api/plan":
                    return self._json(200, studio.plan((q.get("project") or [""])[0], (q.get("film") or [""])[0], (q.get("provider") or [None])[0]))
                if u.path == "/api/job":
                    return self._json(200, studio.job_snapshot())
                if u.path.startswith("/media/"):
                    return self._media(u.path[len("/media/"):])
            except (safety.UnsafeInput, KeyError, ValueError, FileNotFoundError) as e:
                return self._json(400, {"error": safety.redact(e)[:300]})
            except Exception as e:
                return self._json(500, {"error": safety.redact(e)[:300]})
            return self._json(404, {"error": "not found"})

        def _refuse(self, status: int, msg: str) -> None:
            # read the unread body first (within MAX_BODY): Windows resets a socket closed with bytes still unread,
            # so the client would see a connection error instead of the refusal
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = 0
            if 0 < n <= MAX_BODY:
                self.rfile.read(n)
            self.close_connection = True
            self._json(status, {"error": msg})

        def do_POST(self):
            u = urlsplit(self.path)
            if not self._host_ok() or not self._origin_ok():
                return self._refuse(403, "cross-origin request refused")
            if u.path == "/api/reopen":  # the signed-out page asks the server to open a fresh window; harmless, rate-limited
                if not self.headers.get("Origin"):
                    return self._refuse(403, "browser only")
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if 0 <= n <= MAX_BODY else {}
                except ValueError:
                    body = {}
                return self._json(200, {"opened": studio.try_reopen((body or {}).get("request"), (body or {}).get("review"))})
            if not self._token_ok({}):
                return self._refuse(401, "token required")
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._refuse(415, "JSON only")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                return self._json(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                if u.path == "/api/approval":
                    return self._json(200, studio.decide_approval(body, self._origin()))
                if u.path == "/api/make":
                    return self._json(200, studio.start(body))
                if u.path == "/api/report":
                    from ..report import build_report
                    p = Workspace(studio.ws.root).project(safety.check_slug(body.get("project"), "project"))
                    return self._json(200, {"report": str(build_report(p))})
            except (safety.UnsafeInput, KeyError, ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": safety.redact(e)[:300]})
            except Exception as e:
                return self._json(500, {"error": safety.redact(e)[:300]})
            return self._json(404, {"error": "not found"})

        def _media(self, rel: str):
            parts = [p for p in rel.split("/") if p]
            if len(parts) != 3:
                return self._json(404, {"error": "not found"})
            project, film, name = parts
            safety.check_slug(project, "project")
            safety.check_slug(film, "film")
            ws = Workspace(studio.ws.root)
            p = ws.project(project)
            path = safety.safe_join(p.exports_dir, film, name)
            if path.suffix.lower() not in MEDIA_EXT or not path.is_file():
                return self._json(404, {"error": "not found"})
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if rng and rng.startswith("bytes="):
                try:
                    a, _, b = rng[6:].split(",")[0].partition("-")
                    if a:
                        start = int(a)
                        end = int(b) if b else size - 1
                    else:
                        start = max(0, size - int(b))
                    end = min(end, size - 1)
                    if start > end:
                        raise ValueError
                    status = 206
                except ValueError:
                    self._headers(416, "text/plain", 0, {"Content-Range": f"bytes */{size}"})
                    return
            length = end - start + 1
            extra = {"Accept-Ranges": "bytes"}
            if status == 206:
                extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._headers(status, ctype, length, extra)
            if self.command == "HEAD":
                return
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)
    return H


def make_server(ws: Workspace, port: int = 8765, token: str | None = None) -> tuple[ThreadingHTTPServer, Studio]:
    studio = Studio(ws, port, token)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(studio))
    studio.port = srv.server_address[1]
    return srv, studio


def serve(ws: Workspace, port: int = 8765, open_browser: bool = True) -> int:
    srv, studio = make_server(ws, port)
    studio.no_browser = not open_browser
    studio.reopen = lambda rid: webbrowser.open(f"http://127.0.0.1:{studio.port}/agents?c={studio.new_code()}" + (f"#{rid}" if rid else ""))
    url = f"http://127.0.0.1:{studio.port}/?c={studio.new_code()}"  # a one-time code: the run token never enters a URL or history
    print(f"Luigi studio running for {ws.root}\nopen: {url}\n(the link works once, within 10 minutes; Agents is at /agents; stop with Ctrl+C)")
    if open_browser:
        try:
            webbrowser.open(url)
        except webbrowser.Error:
            print("could not open a browser here; open the link above yourself")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
