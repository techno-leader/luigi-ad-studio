"""Client for the Luigi bridge CEP extension inside Premiere Pro: run ExtendScript, get its result back as JSON.

Only 127.0.0.1 is ever contacted. The token is read from the bridge's token file and sent as a header; it is never
printed or logged.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("LUIGI_BRIDGE_PORT") or 7781)
URL = f"http://127.0.0.1:{PORT}"


class BridgeUnavailable(RuntimeError):
    """Premiere is not running, or the bridge extension is not installed or not answering."""


class BridgeError(RuntimeError):
    """ExtendScript ran and threw, or the bridge refused the call."""


class BridgeTimeout(BridgeError):
    """Premiere did not answer in time: it may be showing a dialog. Callers stop sending; nobody answers the dialog."""


def token_path() -> Path:
    env = os.environ.get("LUIGI_BRIDGE_TOKEN_FILE")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", str(Path.home()))) / "Luigi" / "premiere_bridge_token"
    return Path.home() / "Library/Application Support/Luigi/premiere_bridge_token"


def _token() -> str:
    p = token_path()
    if not p.is_file():
        raise BridgeUnavailable(f"no bridge token at {p}: the Luigi bridge extension is not installed here")
    return p.read_text(encoding="utf-8").strip()


def _req(path: str, data: dict | None = None, timeout: float = 600) -> dict:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(URL + path, data=body, headers={"x-luigi-token": _token(), "Content-Type": "application/json"},  # noqa: S310  (127.0.0.1 only)
                                 method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  # nosec B310: fixed http://127.0.0.1 URL
            return json.loads(r.read())
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
            raise BridgeError("the bridge refused the token") from e
        if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)) or isinstance(e, (socket.timeout, TimeoutError)):
            raise BridgeTimeout(f"Premiere did not answer within {timeout:.0f} s: it may be showing a dialog. Luigi does not answer "
                              "Premiere's dialogs; look at Premiere") from e
        raise BridgeUnavailable(f"the Luigi bridge is not answering on {URL}: open Premiere Pro (the bridge starts with it)") from e


def available(timeout: float = 3) -> bool:
    """True when Premiere is running with the bridge answering."""
    try:
        return bool(_req("/ping", timeout=timeout).get("ok"))
    except (BridgeUnavailable, BridgeError, ValueError):
        return False


def wait(seconds: float = 60) -> bool:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if available():
            return True
        time.sleep(2)
    return False


def jsx(code: str, timeout: float = 600):
    """Run ExtendScript in Premiere. The script's last expression should be a JSON string (see jsx.SHIM); its parsed
    value is returned, or the raw string when it is not JSON."""
    r = _req("/eval", {"jsx": code}, timeout)
    if not r.get("ok"):
        raise BridgeError(f"ExtendScript error: {str(r.get('result'))[:500]}")
    res = r.get("result", "")
    if isinstance(res, str) and res.startswith("EvalScript error"):
        raise BridgeError(res[:500])
    try:
        return json.loads(res)
    except (TypeError, json.JSONDecodeError):
        return res
