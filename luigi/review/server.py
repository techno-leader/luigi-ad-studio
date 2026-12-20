"""The review page's local server. Same rules as luigi/web/server.py:

- binds 127.0.0.1 only; a random token is minted per run; the page, every API call and every file needs it
- the Host header must be this server's (blocks DNS rebinding); a POST with an Origin from anywhere else is refused
- changes are POST with a JSON body under 64 KB
- files come only from the project's own render and job folders, through the backend's checks
- strict Content-Security-Policy (self only: no inline script or style, nothing from the network)
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import re
import secrets
import sys
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .. import safety
from .backend import ReviewBackend, ReviewError

MAX_BODY = 64 * 1024
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; font-src 'self'; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
STATIC_TYPES = {".js": "application/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
STATIC_NAME = re.compile(r"^[a-z0-9_\-]+\.(js|css|woff2|txt)$")


def _static(name: str) -> bytes:
    return resources.files("luigi.review").joinpath("static", name).read_bytes()


class ReviewApp:
    def __init__(self, backend: ReviewBackend, port: int, token: str | None = None):
        self.backend, self.port, self.token = backend, port, token or secrets.token_urlsafe(24)
        # Approving an agent's request needs more than the key in the page: a browser session made from a code that
        # works once (the same rule as the studio's Agents page, B4 review 3). The cookie is HttpOnly, so a script that
        # can read the page cannot answer for the person.
        self.code: str | None = secrets.token_urlsafe(18)
        self.sessions: set[str] = set()
        self.no_browser = False
        self._code_lock = threading.Lock()

    def redeem(self, code: str | None) -> str | None:
        with self._code_lock:
            if not code or not self.code or not hmac.compare_digest(code.encode("utf-8", "replace"), self.code.encode()):
                return None
            self.code = None
            sid = secrets.token_urlsafe(18)
            self.sessions.add(sid)
            return sid

    def new_code(self) -> str:
        """A fresh one-time code for a browser Luigi opens (the page host); it replaces any code not yet used."""
        with self._code_lock:
            self.code = secrets.token_urlsafe(18)
            return self.code

    def cookie_name(self) -> str:
        """One cookie per page: cookies on 127.0.0.1 ignore the port, so two review pages must not share a name (N1)."""
        return f"luigi_rs_{self.port}"

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def state(self) -> dict:
        b = self.backend
        pulse = b.pulse()
        return {"project": b.project(), "timeline": b.timeline(), "notes": b.notes(), "versions": b.versions(), "proposal": b.proposal(), "job": pulse["job"],
                "sig": pulse["sig"], "asks": pulse.get("asks", 0), "styles": b.styles(), "zones": b.zones(), "live": b.live(),
                "plan": b.plan_brief() if hasattr(b, "plan_brief") else None}


def _int(q: dict, key: str) -> int | None:
    v = (q.get(key) or [""])[0]
    return int(v) if v.strip().lstrip("-").isdigit() else None


def make_handler(app: ReviewApp):
    b = app.backend

    class H(BaseHTTPRequestHandler):
        server_version = "luigi-review"
        sys_version = ""

        def log_message(self, fmt, *args):  # quiet, and never log query strings (they carry the token)
            pass

        def _headers(self, status: int, ctype: str, length: int, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            h = {"Cache-Control": "no-store", **(extra or {})}
            for k, v in h.items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, status: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
            self._headers(status, ctype, len(body), extra)
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, default=str).encode())

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in app.allowed_hosts()

        def _origin_ok(self) -> bool:
            o = self.headers.get("Origin")
            return o is None or o in {f"http://{h}" for h in app.allowed_hosts()}

        def _token_ok(self, q: dict) -> bool:
            t = self.headers.get("X-Luigi-Token") or (q.get("t") or [""])[0]
            return bool(t) and hmac.compare_digest(t.encode("utf-8", "replace"), app.token.encode())

        def _session(self) -> str | None:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == app.cookie_name() and v in app.sessions:
                    return v
            return None

        def _origin(self) -> dict:
            sid = self._session()
            return {"auth": "browser session" if sid else "raw token", "session": sid[:8] if sid else None, "remote": self.client_address[0],
                    "via": "review app", "serve_no_browser": app.no_browser}

        def _fail(self, e: Exception):
            if isinstance(e, ReviewError):
                return self._json(e.status, e.body())
            if isinstance(e, safety.UnsafeInput | KeyError | ValueError | TypeError | FileNotFoundError | AttributeError | OverflowError):
                return self._json(400, {"error": "That request could not be read.", "code": "bad_request"})
            print(f"luigi review: {type(e).__name__}: {safety.redact(e)[:400]}", file=sys.stderr)   # the detail stays on this Mac's terminal, not on the page
            print(safety.redact("".join(traceback.format_exc()))[-4000:], file=sys.stderr)
            return self._json(500, {"error": "Luigi hit a problem. The details are in the terminal it was started from.", "code": "server"})

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            if not self._host_ok():
                return self._send(HTTPStatus.MISDIRECTED_REQUEST, b'{"error":"bad host"}')
            if u.path.startswith("/static/"):
                name = u.path[len("/static/"):]
                if not STATIC_NAME.match(name):
                    return self._json(404, {"error": "not found"})
                try:
                    cache = {"Cache-Control": "private, max-age=86400"} if name.endswith(".woff2") else None
                    return self._send(200, _static(name), STATIC_TYPES[Path(name).suffix], cache)
                except (FileNotFoundError, OSError):
                    return self._json(404, {"error": "not found"})
            if u.path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon", {"Cache-Control": "private, max-age=86400"})
            if u.path == "/":
                if not self._token_ok(q):
                    return self._send(401, b"Open the link printed by `luigi review` (it carries this session's key).", "text/plain; charset=utf-8")
                sid = app.redeem((q.get("c") or [None])[0])
                extra = {"Set-Cookie": f"{app.cookie_name()}={sid}; HttpOnly; SameSite=Strict; Path=/"} if sid else None
                return self._send(200, _static("index.html").replace(b"__TOKEN__", app.token.encode()), "text/html; charset=utf-8", extra)
            if not self._token_ok(q):
                return self._json(401, {"error": "This page's key is missing or old. Open the link from `luigi review` again.", "code": "token"})
            try:
                if u.path == "/api/state":
                    return self._json(200, app.state())
                if u.path == "/api/agents":
                    return self._json(200, {**b.agents(), "can_approve": self._session() is not None})
                if u.path == "/api/plan":
                    return self._json(200, b.plan())
                if u.path.startswith("/look/"):
                    parts = [x for x in u.path[len("/look/"):].split("/") if x]
                    if len(parts) != 2:
                        return self._json(404, {"error": "not found"})
                    return self._file(b.look_file(parts[0], unquote(parts[1])), {"Cache-Control": "private, max-age=3600"})
                if u.path == "/api/compare":
                    return self._json(200, b.compare(int(q["a"][0]), int(q["b"][0])))
                if u.path == "/api/timeline":
                    return self._json(200, b.timeline(_int(q, "rev")))
                if u.path == "/api/job":
                    return self._json(200, b.pulse())
                if u.path == "/api/handoff":
                    return self._json(200, b.handoff(_int(q, "rev")))
                if u.path == "/api/peaks":
                    return self._send(200, json.dumps(b.peaks((q.get("item") or [""])[0], _int(q, "rev"), _int(q, "n"))).encode(), extra={"Cache-Control": "private, max-age=3600"})
                if u.path.startswith("/thumb/"):
                    parts = u.path[len("/thumb/"):].split("/")
                    if len(parts) != 2 or not parts[1].endswith(".jpg"):
                        return self._json(404, {"error": "not found"})
                    return self._file(b.thumb(parts[0], int(parts[1][:-4])), {"Cache-Control": "private, max-age=3600"})
                if u.path.startswith("/font/"):
                    from .local import font_file
                    return self._file(font_file(unquote(u.path[len("/font/"):])), {"Cache-Control": "private, max-age=86400"})
                if u.path.startswith("/media/"):
                    parts = [p for p in u.path[len("/media/"):].split("/") if p]
                    if len(parts) != 2:
                        return self._json(404, {"error": "not found"})
                    # a job's outputs never change once written, so the browser may keep them while it seeks
                    return self._file(b.media(parts[0], unquote(parts[1])), {"Cache-Control": "private, max-age=3600"})
            except Exception as e:  # noqa: BLE001 (every failure becomes a plain message for the page)
                return self._fail(e)
            return self._json(404, {"error": "not found"})

        def _refuse(self, status: int, msg: str) -> None:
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
                routes = {
                    "/api/notes": lambda: b.add_note(body.get("anchor"), body.get("text"), body.get("rev")),
                    "/api/notes/state": lambda: b.set_note(str(body.get("id")), str(body.get("state"))),
                    "/api/captions/layout": lambda: b.caption_layout(body.get("preset"), body.get("texts"), body.get("rev")),
                    "/api/notes/edit": lambda: b.edit_note(str(body.get("id")), body.get("text")),
                    "/api/approval": lambda: b.decide_approval(body, self._origin()),
                    "/api/question": lambda: b.answer_question(body),
                    "/api/preference/reset": lambda: b.reset_preference(body),
                    "/api/question/relayed": lambda: b.decide_relayed(body),
                    "/api/preference/decide": lambda: b.decide_preference(body),
                    "/api/spend/decide": lambda: b.decide_spend(body),
                    "/api/plan/decide": lambda: b.decide_plan(body, self._origin()),
                    "/api/plan/build": lambda: b.build_plan(body),
                    "/api/plan/settings": lambda: b.set_plan_settings(body),
                    "/api/plan/remember": lambda: b.remember_plan_change(body),
                    "/api/look/start": lambda: b.start_look(body),
                    "/api/look/pick": lambda: b.pick_look(body),
                    "/api/fix": lambda: b.fix(body.get("changes") or body.get("change"), body.get("notes"), bool(body.get("dry"))),
                    "/api/accept": lambda: b.accept(str(body.get("id"))),
                    "/api/reject": lambda: b.reject(str(body.get("id"))),
                    "/api/undo": lambda: b.undo(str(body.get("batch"))),
                    "/api/render": lambda: b.render(body.get("rev")),
                    "/api/job/cancel": lambda: b.job_cancel(str(body.get("job"))),
                    "/api/job/answer": lambda: b.job_answer(str(body.get("job")), str(body.get("decision")), str(body.get("choice"))),
                    "/api/premiere": lambda: b.open_in_premiere(body.get("rev")),
                    "/api/reveal": lambda: b.reveal(str(body.get("what")), body.get("rev")),
                }
                fn = routes.get(u.path)
                if fn is None:
                    return self._json(404, {"error": "not found"})
                result = fn()
                if (u.path == "/api/fix" and body.get("dry")) or u.path == "/api/captions/layout":
                    return self._json(200, {"result": result})        # a check writes nothing, so there is no new state to send
                return self._json(200, {"result": result, "state": app.state()})
            except Exception as e:  # noqa: BLE001
                return self._fail(e)

        def _file(self, path: Path, extra: dict | None = None):
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end, status = 0, size - 1, 200
            if rng and rng.startswith("bytes="):
                try:
                    a, _, z = rng[6:].split(",")[0].partition("-")
                    if a:
                        start = int(a)
                        end = int(z) if z else size - 1
                    else:
                        start = max(0, size - int(z))
                    end = min(end, size - 1)
                    if start > end:
                        raise ValueError
                    status = 206
                except ValueError:
                    self._headers(416, "text/plain", 0, {"Content-Range": f"bytes */{size}"})
                    return
            length = end - start + 1
            h = {"Accept-Ranges": "bytes", **(extra or {})}
            if status == 206:
                h["Content-Range"] = f"bytes {start}-{end}/{size}"
            self._headers(status, ctype, length, h)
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


def make_server(backend: ReviewBackend, port: int = 8770, token: str | None = None) -> tuple[ThreadingHTTPServer, ReviewApp]:
    app = ReviewApp(backend, port, token)
    class _Server(ThreadingHTTPServer):
        request_queue_size = 128               # a timeline asks for many small pictures at once; the default backlog of 5 resets some of them
        daemon_threads = True

    srv = _Server(("127.0.0.1", port), make_handler(app))
    srv.daemon_threads = True
    app.port = srv.server_address[1]
    return srv, app


def serve(backend: ReviewBackend, port: int = 8770, open_browser: bool = True, name: str = "") -> int:
    srv, app = make_server(backend, port)
    url = f"http://127.0.0.1:{app.port}/?t={app.token}&c={app.code}"
    app.no_browser = not open_browser
    print(f"Luigi review is open for {name or 'this project'}\nopen: {url}\n(the link carries this session's key; opened a second time it still shows the project "
          "but cannot approve agents' requests; stop with Ctrl+C)", flush=True)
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
