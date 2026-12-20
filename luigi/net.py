"""A small hardened HTTP client on the standard library (no third-party HTTP stack to audit).

- TLS always verified (certifi bundle when installed, else the system store); https only for anything with a key.
- Authenticated calls never follow redirects, and only go to the provider's own API host: a status URL in a
  response that points anywhere else is refused before the key is attached.
- Downloads carry no credentials, pass the SSRF guard on every hop, and stop at a size cap.
- Timeouts everywhere; retries with jittered backoff on 429 and 5xx; error text is redacted and truncated.
"""
from __future__ import annotations

import contextvars
import json
import os
import random
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from . import safety

USER_AGENT = "luigi-video-studio/2"
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 600 * 1024 * 1024

# The one door for anything leaving the device (B2.4). A running job sets a guard: it decides whether a send is
# allowed under the job's execution policy and records it (the egress table). Outside a job the guard is None and
# nothing changes. guard(direction, host, method, nbytes, url) raises to refuse.
EGRESS: contextvars.ContextVar = contextvars.ContextVar("luigi_egress", default=None)


def _egress(direction: str, url: str, method: str, nbytes: int) -> None:
    g = EGRESS.get()
    if g is not None:
        g(direction, (urlsplit(url).hostname or "").lower(), method, int(nbytes), url)


class HttpError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise HttpError(code, "redirect refused for an authenticated request")


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects for anonymous downloads, re-running the SSRF guard on each target."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        safety.check_public_https(newurl)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
        return new


def _opener(follow: bool):
    handlers = [urllib.request.HTTPSHandler(context=ssl_context()), (_CheckedRedirect() if follow else _NoRedirect())]
    return urllib.request.build_opener(*handlers)


def _read_capped(resp, cap: int) -> bytes:
    n = resp.headers.get("Content-Length")
    if n and n.isdigit() and int(n) > cap:
        raise HttpError(413, f"response larger than {cap} bytes")
    buf = resp.read(cap + 1)
    if len(buf) > cap:
        raise HttpError(413, f"response larger than {cap} bytes")
    return buf


class Client:
    """JSON API client bound to one provider host. `auth` is the full Authorization header value."""

    def __init__(self, host: str, auth: str | None, timeout: float = 60.0, retries: int = 4, sleep=time.sleep):
        if not host or "/" in host:
            raise ValueError("host must be a bare hostname")
        self.host = host.lower()
        self.auth = auth
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        safety.register_secret(auth.split(" ", 1)[-1] if auth else None)

    def url(self, path: str) -> str:
        return f"https://{self.host}/{path.lstrip('/')}"

    def request(self, method: str, url: str, body: dict | None = None, headers: dict | None = None) -> dict:
        if not safety.same_host(url, self.host):
            raise safety.UnsafeInput(f"refusing to send credentials to {urlsplit(url).hostname!r} (expected {self.host})")
        data = json.dumps(body).encode() if body is not None else None
        _egress("send" if data else "request", url, method, len(data or b""))
        h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if data is not None:
            h["Content-Type"] = "application/json"
        if self.auth:
            h["Authorization"] = self.auth
        h.update(headers or {})
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=data, headers=h, method=method)  # noqa: S310  # https + provider host checked above
            try:
                with _opener(follow=False).open(req, timeout=self.timeout) as resp:  # noqa: S310  # nosec B310: https and the provider host enforced above
                    raw = _read_capped(resp, MAX_JSON_BYTES)
                return json.loads(raw.decode("utf-8") or "{}")
            except urllib.error.HTTPError as e:
                text = safety.redact(e.read(2000).decode("utf-8", "replace"))
                if e.code in (408, 425, 429, 500, 502, 503, 504) and attempt < self.retries:
                    last = HttpError(e.code, text)
                    self.sleep(min(30.0, (2 ** attempt) + random.random()))  # nosec B311: jitter, not security
                    continue
                raise HttpError(e.code, text[:600]) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
                if attempt < self.retries:
                    self.sleep(min(30.0, (2 ** attempt) + random.random()))  # nosec B311
                    continue
                raise RuntimeError(safety.redact(f"network error talking to {self.host}: {e}")) from None
        raise RuntimeError(safety.redact(str(last)))

    def get(self, url: str) -> dict:
        return self.request("GET", url)

    def post(self, url: str, body: dict | None = None, headers: dict | None = None) -> dict:
        return self.request("POST", url, body if body is not None else {}, headers)


def put_bytes(url: str, data: bytes, headers: dict | None = None, timeout: float = 300.0) -> None:
    """Upload to a presigned storage URL: https only, no provider credentials, no redirects."""
    safety.check_public_https(url)
    _egress("upload", url, "PUT", len(data))
    h = {"User-Agent": USER_AGENT}
    h.update({k: v for k, v in (headers or {}).items() if k.lower() != "authorization"})
    req = urllib.request.Request(url, data=data, headers=h, method="PUT")  # noqa: S310  # check_public_https above
    try:
        with _opener(follow=False).open(req, timeout=timeout) as resp:  # noqa: S310  # nosec B310: check_public_https above
            resp.read(1024)
    except urllib.error.HTTPError as e:
        raise HttpError(e.code, safety.redact(e.read(800).decode("utf-8", "replace"))) from None


def download(url: str, out: str | os.PathLike, cap: int = MAX_DOWNLOAD_BYTES, timeout: float = 300.0, resume: bool = False) -> Path:
    """Fetch a generated file or a model checkpoint. No credentials are sent; the URL and every redirect must be public
    https. resume=True keeps the partial file after a break and continues it with an HTTP Range request (a server that
    ignores Range restarts it from zero)."""
    safety.check_public_https(url)
    _egress("fetch", url, "GET", 0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    have = tmp.stat().st_size if resume and tmp.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)  # noqa: S310  # check_public_https above
    try:
        resp_cm = _opener(follow=True).open(req, timeout=timeout)  # noqa: S310  # nosec B310: check_public_https above and on every redirect
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:  # the partial file is already complete
            os.replace(tmp, out)
            return out
        raise
    with resp_cm as resp:
        partial = have and getattr(resp, "status", 200) == 206
        n = have if partial else 0
        with open(tmp, "ab" if partial else "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                n += len(chunk)
                if n > cap:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    raise HttpError(413, f"download larger than {cap} bytes")
                f.write(chunk)
    os.replace(tmp, out)
    return out
