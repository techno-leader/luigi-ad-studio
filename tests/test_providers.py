import io
import json
import uuid

import pytest
from PIL import Image

from luigi import net, safety
from luigi.providers import ProviderError, Router
from luigi.providers import fal as falmod
from luigi.providers import higgsfield as hfmod
from luigi.providers.fal import FalProvider, parse_words
from luigi.providers.higgsfield import HiggsfieldProvider
from luigi.providers.local import LocalProvider, MockProvider


class FakeClient:
    """Scripted stand-in for net.Client: responses chosen by (method, url substring)."""

    def __init__(self, host, script):
        self.host = host
        self.script = script
        self.calls = []

    def url(self, path):
        return f"https://{self.host}/{path.lstrip('/')}"

    def _pick(self, method, url):
        for (m, frag), resp in self.script.items():
            if m == method and frag in url:
                return resp() if callable(resp) else resp
        raise AssertionError(f"unexpected {method} {url}")

    def get(self, url):
        self.calls.append(("GET", url, None, None))
        return self._pick("GET", url)

    def post(self, url, body=None, headers=None):
        self.calls.append(("POST", url, body, headers))
        return self._pick("POST", url)


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "ref.jpg"
    Image.new("RGB", (3000, 1500), (200, 100, 50)).save(p)
    return p


@pytest.fixture
def no_io(monkeypatch):
    got = {"downloads": [], "puts": []}

    def fake_download(url, out, **k):
        got["downloads"].append(url)
        open(out, "wb").write(b"media")
        return out
    monkeypatch.setattr(net, "download", fake_download)
    monkeypatch.setattr(net, "put_bytes", lambda url, data, headers=None, **k: got["puts"].append((url, len(data), headers)))
    for mod in (falmod, hfmod):
        monkeypatch.setattr(mod.ffmpeg, "normalise_clip", lambda src, dst, **k: open(dst, "wb").write(b"clip"))
        monkeypatch.setattr(mod.ffmpeg, "to_wav", lambda src, dst, **k: open(dst, "wb").write(b"wav"))
    return got


# ------------------------------------------------------------------ fal
def fal_with(script, monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-key-abcdef123456")
    p = FalProvider(sleep=lambda s: None, poll_s=0)
    p._q = FakeClient("queue.fal.run", script)
    p._rest = FakeClient("rest.alpha.fal.ai", {("POST", "storage/upload/initiate"): {"upload_url": "https://storage.example/u", "file_url": "https://v3.fal.media/ref.jpg"}})
    return p


def test_fal_unavailable_without_key():
    assert not FalProvider().available()


def test_fal_image_edit_flow(monkeypatch, tmp_path, img, no_io):
    status = iter([{"status": "IN_QUEUE"}, {"status": "IN_PROGRESS"}, {"status": "COMPLETED"}])
    p = fal_with({("POST", "fal-ai/nano-banana-pro/edit"): {"status_url": "https://queue.fal.run/s/1", "response_url": "https://queue.fal.run/r/1"},
                  ("GET", "/s/1"): lambda: next(status), ("GET", "/r/1"): {"images": [{"url": "https://v3.fal.media/out.png"}], "seed": 5}}, monkeypatch)
    r = p.image("a bottle", tmp_path / "o.png", refs=[img])
    body = p._q.calls[0][2]
    assert body["image_urls"] == ["https://v3.fal.media/ref.jpg"] and body["aspect_ratio"] == "9:16"
    assert r.model == "fal-ai/nano-banana-pro/edit" and r.usd == pytest.approx(0.15)
    assert no_io["downloads"] == ["https://v3.fal.media/out.png"]
    url, n, headers = no_io["puts"][0]
    assert "Authorization" not in (headers or {}) and n > 0


def test_fal_upload_strips_metadata_and_downscales(monkeypatch, img, no_io):
    p = fal_with({}, monkeypatch)
    p.upload(img)
    p.upload(img)  # cached by content hash
    assert len(no_io["puts"]) == 1


def test_fal_video_with_end_frame(monkeypatch, tmp_path, img, no_io):
    p = fal_with({("POST", "kling-video"): {"status_url": "https://queue.fal.run/s/2", "response_url": "https://queue.fal.run/r/2"},
                  ("GET", "/s/2"): {"status": "COMPLETED"}, ("GET", "/r/2"): {"video": {"url": "https://v3.fal.media/v.mp4"}}}, monkeypatch)
    r = p.video("move", img, tmp_path / "c.mp4", end=img, seconds=5)
    body = p._q.calls[0][2]
    assert body["start_image_url"] and body["end_image_url"] and body["duration"] == "5" and body["generate_audio"] is False
    assert r.usd == pytest.approx(0.56)


def test_fal_failed_job_raises_redacted(monkeypatch, tmp_path):
    p = fal_with({("POST", "fal-ai/nano-banana-pro"): {"status_url": "https://queue.fal.run/s/3", "response_url": "https://queue.fal.run/r/3"},
                  ("GET", "/s/3"): {"status": "FAILED", "detail": "Key fal-key-abcdef123456 bad"}}, monkeypatch)
    with pytest.raises(ProviderError) as e:
        p.image("x", tmp_path / "o.png")
    assert "fal-key-abcdef123456" not in str(e.value)


def test_fal_refuses_status_url_on_other_host(monkeypatch, tmp_path):
    """A poisoned queue response must not make us send the key elsewhere."""
    monkeypatch.setenv("FAL_KEY", "fal-key-abcdef123456")
    sent = []

    class Op:
        def open(self, req, timeout=None):
            sent.append(req.full_url)
            data = json.dumps({"status_url": "https://evil.example.com/s", "response_url": "https://evil.example.com/r"}).encode()

            class R(io.BytesIO):
                headers = {}

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False
            return R(data)
    monkeypatch.setattr(net, "_opener", lambda follow: Op())
    p = FalProvider(sleep=lambda s: None)
    with pytest.raises(safety.UnsafeInput):
        p.image("x", tmp_path / "o.png")
    assert all("evil.example.com" not in u for u in sent)


def test_fal_bad_model_id(monkeypatch):
    p = fal_with({}, monkeypatch)
    with pytest.raises(ProviderError):
        p.run("../../admin", {})


def test_parse_words_shapes():
    assert parse_words({"timestamps": [{"text": "Hi", "start": 0.1, "end": 0.3}]}) == [{"w": "Hi", "s": 0.1, "e": 0.3}]
    al = {"alignment": {"characters": list("Hi you"), "character_start_times_seconds": [0, .1, .2, .3, .4, .5], "character_end_times_seconds": [.1, .2, .3, .4, .5, .6]}}
    assert [w["w"] for w in parse_words(al)] == ["Hi", "you"]
    assert parse_words({}) == []


# ------------------------------------------------------------------ higgsfield
def hf_with(script, monkeypatch, **cat):
    monkeypatch.setenv("HF_KEY", "kid-123456:ksecret-654321")
    p = HiggsfieldProvider(sleep=lambda s: None, poll_s=0)
    if cat:
        p.params.update(cat)
        p.caps = frozenset(p.caps | ({"video_end"} if cat.get("video_end_image") else set()))
    p._c = FakeClient("api.higgsfield.ai", script)
    return p


def test_hf_credentials_forms(monkeypatch):
    assert not HiggsfieldProvider().available()
    monkeypatch.setenv("HF_API_KEY", "kid-123456")
    monkeypatch.setenv("HF_API_SECRET", "sec-654321")
    from luigi import keys
    keys.clear_cache()
    assert HiggsfieldProvider().credentials() == "kid-123456:sec-654321"


def test_hf_image_lifecycle_and_idempotency(monkeypatch, tmp_path, no_io):
    status = iter([{"status": "in_progress", "request_id": "r1"}, {"status": "completed", "request_id": "r1", "images": [{"url": "https://cdn.higgsfield.ai/a.png"}]}])
    p = hf_with({("POST", "higgsfield-ai/soul/standard"): {"status": "queued", "request_id": "r1", "status_url": "https://api.higgsfield.ai/requests/r1/status"},
                 ("GET", "requests/r1/status"): lambda: next(status)}, monkeypatch)
    r = p.image("portrait", tmp_path / "a.png")
    method, url, body, headers = p._c.calls[0]
    assert body["aspect_ratio"] == "9:16" and body["resolution"] == "2K"
    uuid.UUID(headers["Idempotency-Key"])
    assert r.provider == "higgsfield" and no_io["downloads"] == ["https://cdn.higgsfield.ai/a.png"]
    # the same request gives the same idempotency key
    p2 = hf_with({("POST", "higgsfield-ai/soul/standard"): {"status": "completed", "request_id": "r1", "images": [{"url": "https://cdn.higgsfield.ai/a.png"}]}}, monkeypatch)
    p2.image("portrait", tmp_path / "b.png")
    assert p2._c.calls[0][3]["Idempotency-Key"] == headers["Idempotency-Key"]


def test_hf_upload_uses_presigned_headers_without_credentials(monkeypatch, tmp_path, img, no_io):
    p = hf_with({("POST", "files/generate-upload-url"): {"upload_url": "https://s3.example/put", "public_url": "https://cdn.higgsfield.ai/in.jpg",
                                                         "upload_headers": {"Content-Type": "image/jpeg", "x-amz-tagging": "a=b"}},
                 ("POST", "bytedance/seedream/v4/edit"): {"status": "completed", "request_id": "r2", "images": [{"url": "https://cdn.higgsfield.ai/e.png"}]}}, monkeypatch)
    p.image("edit", tmp_path / "e.png", refs=[img])
    url, n, headers = no_io["puts"][0]
    assert headers["x-amz-tagging"] == "a=b" and "Authorization" not in headers
    edit_body = [c for c in p._c.calls if "seedream" in c[1]][0][2]
    assert edit_body["image_urls"] == ["https://cdn.higgsfield.ai/in.jpg"]


def test_hf_video_snaps_duration_and_rejects_end_frame(monkeypatch, tmp_path, img, no_io):
    p = hf_with({("POST", "files/generate-upload-url"): {"upload_url": "https://s3.example/put", "public_url": "https://cdn.higgsfield.ai/in.jpg"},
                 ("POST", "kling-video"): {"status": "completed", "request_id": "r3", "video": {"url": "https://cdn.higgsfield.ai/v.mp4"}}}, monkeypatch)
    r = p.video("move", img, tmp_path / "v.mp4", seconds=7)
    body = [c for c in p._c.calls if "kling-video" in c[1]][0][2]
    assert body["duration"] == 5 and body["image_url"] and r.meta["seconds"] == 5
    assert "video_end" not in p.caps
    with pytest.raises(ProviderError):
        p.video("move", img, tmp_path / "v2.mp4", end=img)


def test_hf_end_frame_when_configured(monkeypatch, tmp_path, img, no_io):
    p = hf_with({("POST", "files/generate-upload-url"): {"upload_url": "https://s3.example/put", "public_url": "https://cdn.higgsfield.ai/in.jpg"},
                 ("POST", "kling-video"): {"status": "completed", "request_id": "r4", "video": {"url": "https://cdn.higgsfield.ai/v.mp4"}}}, monkeypatch,
                video_end_image="end_image_url")
    p.video("move", img, tmp_path / "v.mp4", end=img)
    body = [c for c in p._c.calls if "kling-video" in c[1]][0][2]
    assert body["end_image_url"]


@pytest.mark.parametrize("final", ["nsfw", "failed", "canceled"])
def test_hf_terminal_failures(monkeypatch, tmp_path, final):
    p = hf_with({("POST", "higgsfield-ai/soul/standard"): {"status": final, "request_id": "r5", "error": "nope"}}, monkeypatch)
    with pytest.raises(ProviderError):
        p.image("x", tmp_path / "x.png")


# ------------------------------------------------------------------ router and offline providers
def test_router_prefers_order_and_falls_back(monkeypatch):
    r = Router()
    assert r.table()["music"] == "local" and r.table()["image"] == "-"
    monkeypatch.setenv("HF_KEY", "kid-123456:ksecret-654321")
    from luigi import keys
    keys.clear_cache()
    r = Router()
    assert r.get("image").name == "higgsfield" and r.get("music").name == "local"
    assert not r.can("video_end")


def test_router_pins_and_only(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-key-abcdef123456")
    r = Router(pins={"video": "fal"})
    assert r.get("video").name == "fal"
    assert Router(only="mock").get("video_end").name == "mock"
    with pytest.raises(ProviderError):
        Router(pins={"video": "nope"})
    with pytest.raises(ProviderError):
        Router(pins={"teleport": "fal"})


def test_router_pinned_without_key_errors():
    r = Router(pins={"image": "higgsfield"})
    with pytest.raises(ProviderError):
        r.get("image")


def test_local_and_mock_generate_real_files(tmp_path, img):
    lp = LocalProvider()
    assert lp.music("calm ambient", tmp_path / "m.wav", 2.0).path.stat().st_size > 1000
    assert lp.sfx("a soft whoosh", tmp_path / "s.wav", 0.5).path.stat().st_size > 1000
    mp = MockProvider()
    r = mp.image("prompt text", tmp_path / "i.png", refs=[img])
    assert Image.open(r.path).size == (540, 960)
    t = mp.tts("hello there world", tmp_path / "t.wav")
    assert [w["w"] for w in t.meta["words"]] == ["hello", "there", "world"]
