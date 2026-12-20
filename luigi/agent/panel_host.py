"""The approval page, started by Luigi itself (B4 follow-up, 2 Dec 2026: "the user won't go to terminal").

When an agent's tool call needs a person, the MCP server calls `PanelHost.link(request_id)`. That:
- starts the page in a background thread of this MCP server process the first time it is needed, and reuses it for
  the rest of the session; each Luigi MCP server process has its own page (PR 29 review: sharing one page across
  processes needed the run token on disk, which let a local script mint an unflagged browser session);
- binds 127.0.0.1 on a port the OS picks, so it never clashes with another server ("Address already in use");
- keeps the studio's protections: a per-run token held only in this process's memory, Host and Origin checks, and a
  one-time code that becomes an HttpOnly session cookie;
- returns a plain link to the exact request (`/agents#apr_...`) that carries no secret, so it is safe to show the agent;
- opens the browser on that request (with a fresh one-time code the agent never sees) the first time this session
  needs a person, and posts at most one macOS notification a minute after that.
The page thread is a daemon of the MCP server: it stops when the server stops.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import subprocess  # nosec B404: fixed argv to /usr/bin/osascript for a notification, no shell
import sys
import threading
import time
import webbrowser
from pathlib import Path

NOTIFY_EVERY_S = 60.0


class PanelHost:
    def __init__(self, root: Path, open_browser=webbrowser.open, notify=None, enabled: bool = True):
        self.root = Path(root)
        self.open_browser, self.notify = open_browser, notify or _notify
        self.enabled = enabled
        self._lock = threading.Lock()
        self._srv = None
        self._studio = None
        self.port: int | None = None
        self.opened = False
        self._last_note = 0.0
        self._items_opened: set[tuple[str, str]] = set()

    def ensure(self) -> int | None:
        """The port of this process's approval page (started on first use)."""
        if not self.enabled:
            return None
        with self._lock:
            if self._srv is None:
                from ..pipeline import Workspace
                from ..web.server import make_server

                srv, studio = make_server(Workspace(self.root), port=0)
                studio.no_browser = False
                studio.reopen = self.open_page  # the signed-out page can ask for a fresh window
                studio.reopen_item = self.open_item  # and a signed-out review link, on its own item
                threading.Thread(target=srv.serve_forever, name="luigi-approval-page", daemon=True).start()
                self._srv, self._studio, self.port = srv, studio, studio.port
                atexit.register(self.close)
            return self.port

    def close(self) -> None:
        with self._lock:
            if self._srv is None:
                return
            with contextlib.suppress(Exception):
                self._studio.close_reviews()
                self._srv.shutdown()
                self._srv.server_close()
            self._srv = self._studio = None

    def link(self, request_id: str | None = None) -> str | None:
        """A secret-free link to the request; the first time this session, Luigi also opens it in the browser."""
        port = self.ensure()
        if port is None:
            return None
        url = f"http://127.0.0.1:{port}/agents" + (f"#{request_id}" if request_id else "")
        if not self.opened:
            self.opened = True
            self.open_page(request_id)
        elif time.time() - self._last_note >= NOTIFY_EVERY_S:
            self._last_note = time.time()
            self.notify("Luigi needs your approval", "Open the Luigi Agents page in your browser to approve or decline.")
        return url

    ITEMS = ("agents", "plan", "compare", "changes")

    def item_link(self, project: str, item: str = "agents", announce: bool = True) -> str | None:
        """A secret-free link to one project's review page, on one item (`agents`: questions, relayed answers, spend and
        preferences; `plan`: the plan sign-off; `compare`: a change waiting). The page is started if it is not running.
        With `announce`, Luigi opens the browser on that item the first time this session and posts at most one
        notification a minute after that (3 Dec 2026: never point at a page without opening it)."""
        from .. import safety

        port = self.ensure()
        if port is None:
            return None
        safety.check_slug(project, "project")
        item = item if item in self.ITEMS else "agents"
        url = f"http://127.0.0.1:{port}/review/{project}/{item}"
        if announce:
            key = (project, item)
            if key not in self._items_opened:
                self._items_opened.add(key)
                self.open_item(project, item)
            elif time.time() - self._last_note >= NOTIFY_EVERY_S:
                self._last_note = time.time()
                self.notify("Luigi is waiting for you", "Your answer is needed on Luigi's review page, open in your browser.")
        return url

    def open_item(self, project: str, item: str = "agents") -> bool:
        """Open the review page on an item, through this page's one-time code (never shown to the agent)."""
        port = self.ensure()
        if port is None or self._studio is None:
            return False
        url = f"http://127.0.0.1:{port}/review/{project}/{item}?c={self._studio.new_code()}"
        with contextlib.suppress(Exception):
            return bool(self.open_browser(url))
        return False

    def open_page(self, request_id: str | None = None) -> bool:
        """Open the page in the browser with a one-time code (never shown to the agent)."""
        port = self.ensure()
        if port is None or self._studio is None:
            return False
        url = f"http://127.0.0.1:{port}/agents?c={self._studio.new_code()}" + (f"#{request_id}" if request_id else "")
        with contextlib.suppress(Exception):
            return bool(self.open_browser(url))
        return False


def _notify(title: str, text: str) -> None:
    if sys.platform != "darwin":
        return
    script = f'display notification {json.dumps(text)} with title {json.dumps(title)}'
    with contextlib.suppress(Exception):
        subprocess.Popen(["/usr/bin/osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603  # nosec B603
