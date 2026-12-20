import io
import json
import socket
import urllib.error

import pytest

from luigi import net, safety


class FakeResp(io.BytesIO):
    def __init__(self, data: bytes, headers=None):
        super().__init__(data)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def http_error(code, body=b"{}"):
    return urllib.error.HTTPError("https://queue.fal.run/x", code, "err", {}, io.BytesIO(body))


def test_client_refuses_foreign_host_before_sending(monkeypatch):
    calls = []
    monkeypatch.setattr(net, "_opener", lambda follow: calls.append(1))
    c = net.Client("queue.fal.run", "Key secret-abcdef-123")
    with pytest.raises(safety.UnsafeInput):
        c.get("https://evil.example.com/steal")
    with pytest.raises(safety.UnsafeInput):
        c.get("http://queue.fal.run/plaintext")
    assert calls == []


def test_client_sends_auth_and_parses_json(monkeypatch):
    op = FakeOpener([FakeResp(json.dumps({"ok": 1}).encode())])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    c = net.Client("queue.fal.run", "Key secret-abcdef-123")
    assert c.post(c.url("fal-ai/x"), {"a": 1}) == {"ok": 1}
    req = op.requests[0]
    assert req.get_header("Authorization") == "Key secret-abcdef-123"
    assert req.get_method() == "POST"


def test_client_retries_then_succeeds(monkeypatch):
    op = FakeOpener([http_error(503), http_error(429), FakeResp(b'{"done": true}')])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    slept = []
    c = net.Client("queue.fal.run", "Key k-123456789", sleep=slept.append)
    assert c.get(c.url("x")) == {"done": True}
    assert len(slept) == 2


def test_client_error_is_redacted(monkeypatch):
    op = FakeOpener([http_error(400, b'{"detail": "bad key Key secret-abcdef-123"}')])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    c = net.Client("queue.fal.run", "Key secret-abcdef-123")
    with pytest.raises(net.HttpError) as e:
        c.get(c.url("x"))
    assert "secret-abcdef-123" not in str(e.value)


def test_json_size_cap(monkeypatch):
    big = FakeResp(b"x" * 10, headers={"Content-Length": str(net.MAX_JSON_BYTES + 1)})
    op = FakeOpener([big])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    c = net.Client("queue.fal.run", None, retries=0)
    with pytest.raises(net.HttpError):
        c.get(c.url("x"))


def test_no_redirect_handler_refuses():
    h = net._NoRedirect()
    with pytest.raises(net.HttpError):
        h.redirect_request(None, None, 302, "Found", {}, "https://elsewhere.example.com/")


def test_download_rejects_private_and_caps_size(monkeypatch, tmp_path):
    with pytest.raises(safety.UnsafeInput):
        net.download("https://127.0.0.1/x.png", tmp_path / "x.png")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))])
    op = FakeOpener([FakeResp(b"y" * 5000)])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    with pytest.raises(net.HttpError):
        net.download("https://cdn.example.com/x.png", tmp_path / "x.png", cap=1000)
    assert not (tmp_path / "x.png").exists() and not (tmp_path / "x.png.part").exists()
    assert op.requests[0].get_header("Authorization") is None


def test_put_bytes_never_forwards_authorization(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))])
    op = FakeOpener([FakeResp(b"")])
    monkeypatch.setattr(net, "_opener", lambda follow: op)
    net.put_bytes("https://storage.example.com/upload", b"data", {"Authorization": "Key leak-123456", "Content-Type": "image/png"})
    assert op.requests[0].get_header("Authorization") is None
