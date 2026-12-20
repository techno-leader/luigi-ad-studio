import http.client
import json
import threading

import pytest

from luigi.web.server import make_server


@pytest.fixture
def studio(ws):
    srv, st = make_server(ws, port=0, token="test-token-123456")
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield st
    srv.shutdown()
    srv.server_close()


def req(st, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", st.port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{st.port}"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    c.close()
    return out


def test_index_needs_token_and_sets_security_headers(studio):
    s, h, b = req(studio, "GET", "/")
    assert s == 401
    s, h, b = req(studio, "GET", "/?t=test-token-123456")
    assert s == 200 and b"test-token-123456" in b
    assert "frame-ancestors 'none'" in h["Content-Security-Policy"] and h["X-Content-Type-Options"] == "nosniff"


def test_dns_rebinding_host_refused(studio):
    s, h, b = req(studio, "GET", "/api/state?t=test-token-123456", host="evil.example.com")
    assert s == 421


def test_api_requires_token(studio):
    assert req(studio, "GET", "/api/state")[0] == 401
    assert req(studio, "GET", "/api/state", headers={"X-Luigi-Token": "wrong"})[0] == 401
    s, h, b = req(studio, "GET", "/api/state", headers={"X-Luigi-Token": "test-token-123456"})
    assert s == 200 and json.loads(b)["projects"][0]["slug"] == "demo"


def test_post_cross_origin_and_content_type(studio):
    tok = {"X-Luigi-Token": "test-token-123456"}
    assert req(studio, "POST", "/api/make", {"project": "demo", "film": "paper_skin"}, {**tok, "Origin": "https://evil.example.com"})[0] == 403
    assert req(studio, "POST", "/api/make", {"project": "demo"}, {**tok, "Content-Type": "text/plain"})[0] == 415
    s, h, b = req(studio, "POST", "/api/make", {"project": "../x", "film": "paper_skin"}, tok)
    assert s == 400


def test_paid_make_needs_confirmed_amount(studio, monkeypatch):
    from luigi.providers import Router
    from luigi.providers.local import MockProvider

    class Paid(MockProvider):
        def estimate(self, cap, **k):
            return 0.25
    monkeypatch.setattr("luigi.pipeline.Workspace.router", lambda self, provider=None: Router(only="mock", instances={"mock": Paid()}))
    tok = {"X-Luigi-Token": "test-token-123456"}
    s, h, b = req(studio, "POST", "/api/make", {"project": "demo", "film": "paper_skin", "stages": ["stills"]}, tok)
    out = json.loads(b)
    assert s == 200 and out["started"] is False and out["needs_confirm_usd"] > 0


def test_media_traversal_and_extension_blocked(studio, ws):
    d = ws.project("demo").exports_dir / "paper_skin"
    d.mkdir(parents=True)
    (d / "a.mp4").write_bytes(b"0123456789")
    (d / "notes.py").write_text("print(1)")
    t = "?t=test-token-123456"
    assert req(studio, "GET", "/media/demo/paper_skin/a.mp4" + t)[0] == 200
    s, h, b = req(studio, "GET", "/media/demo/paper_skin/a.mp4" + t, headers={"Range": "bytes=2-5"})
    assert s == 206 and b == b"2345" and h["Content-Range"] == "bytes 2-5/10"
    assert req(studio, "GET", "/media/demo/paper_skin/notes.py" + t)[0] == 404
    assert req(studio, "GET", "/media/demo/..%2F..%2Fluigi.json/x.mp4" + t)[0] in (400, 404)
    assert req(studio, "GET", "/media/../../etc/passwd" + t)[0] in (400, 404)
    assert req(studio, "GET", "/media/demo/paper_skin/a.mp4")[0] == 401
