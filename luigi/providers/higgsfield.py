"""Higgsfield provider (REST API at https://api.higgsfield.ai, docs.higgsfield.ai).

Auth: `Authorization: Key <key_id>:<key_secret>` from HF_KEY ("id:secret"), or HF_API_KEY + HF_API_SECRET,
or HF_API_KEY_ID + HF_API_KEY_SECRET. Lifecycle: POST /<model> -> {request_id, status_url}; poll
GET /requests/<id>/status until completed | failed | nsfw | canceled; outputs in images[].url / video.url.
Inputs are hosted with POST /files/generate-upload-url then a PUT of the bytes to the presigned URL.

Model ids and their parameter names live in catalog.json (higgsfield.models / higgsfield.params) so a new
Higgsfield model is a config change. Capabilities Higgsfield's public API does not cover (speech, sound effects,
music) are routed to another provider by the router.
"""
from __future__ import annotations

import io
import json
import mimetypes
import time
import uuid
from pathlib import Path

from PIL import Image

from .. import keys, net, safety
from ..media import ffmpeg
from .base import Provider, ProviderError, Result, file_sha256

DEFAULT_PARAMS = {
    "image_refs": "image_urls",      # reference images on the edit model
    "video_image": "image_url",      # start frame on the video model
    "video_end_image": "",           # end frame param, if the configured video model has one ("" = not supported)
    "video_negative": "negative_prompt",
}
TERMINAL = {"completed", "failed", "nsfw", "canceled", "cancelled"}


class HiggsfieldProvider(Provider):
    name = "higgsfield"

    def __init__(self, catalog: dict | None = None, env_file: Path | None = None, sleep=time.sleep, poll_s: float = 5.0, max_wait_s: float = 1800.0):
        super().__init__(catalog)
        self.env_file = env_file
        self.sleep = sleep
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        self.params = dict(DEFAULT_PARAMS, **self.catalog.get("params", {}))
        caps = {"image", "image_edit", "video"}
        if self.params.get("video_end_image"):
            caps.add("video_end")
        self.caps = frozenset(caps)
        self._c: net.Client | None = None
        self._uploads: dict[str, str] = {}

    # ---------------- auth
    def credentials(self) -> str | None:
        hk = keys.get("HF_KEY", self.env_file) if self._has("HF_KEY") else None
        if hk and ":" in hk:
            return hk
        for kid, ksec in (("HF_API_KEY", "HF_API_SECRET"), ("HF_API_KEY_ID", "HF_API_KEY_SECRET")):
            if self._has(kid) and self._has(ksec):
                return f"{keys.get(kid, self.env_file)}:{keys.get(ksec, self.env_file)}"
        return None

    def _has(self, name: str) -> bool:
        return keys.has(name, self.env_file)

    def available(self) -> bool:
        return self.credentials() is not None

    def _client(self) -> net.Client:
        if self._c is None:
            cred = self.credentials()
            if not cred:
                raise ProviderError("Higgsfield credentials not found: set HF_KEY='key_id:key_secret' or HF_API_KEY and HF_API_SECRET")
            self._c = net.Client(self.catalog.get("host", "api.higgsfield.ai"), "Key " + cred, sleep=self.sleep)
        return self._c

    # ---------------- lifecycle
    def run(self, model: str, body: dict) -> dict:
        if not model or ".." in model or model.startswith("/"):
            raise ProviderError(f"bad model id {model!r}")
        c = self._client()
        # Idempotency-Key from the request content: a retried submit after a timeout cannot charge twice.
        idem = str(uuid.uuid5(uuid.NAMESPACE_URL, model + json.dumps(body, sort_keys=True)))
        sub = c.post(c.url(model), body, headers={"Idempotency-Key": idem})
        rid = sub.get("request_id")
        status_url = sub.get("status_url") or (c.url(f"requests/{rid}/status") if rid else None)
        if not status_url:
            raise ProviderError("Higgsfield response had no request_id/status_url")
        st = sub
        t0 = time.monotonic()
        while st.get("status") not in TERMINAL:
            if time.monotonic() - t0 > self.max_wait_s:
                raise ProviderError(f"Higgsfield job {model} timed out after {self.max_wait_s:.0f}s")
            self.sleep(self.poll_s)
            st = c.get(status_url)
        if st["status"] != "completed":
            raise ProviderError(safety.redact(f"Higgsfield job {model} ended {st['status']}: {str(st.get('error') or '')[:300]}"))
        return st

    def upload(self, path: Path, max_side: int = 2048) -> str:
        path = Path(path)
        h = file_sha256(path)
        if h in self._uploads:
            return self._uploads[h]
        if path.suffix.lower() in safety.IMAGE_EXT:
            im = safety.open_image(path).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=92)
            data, ct = buf.getvalue(), "image/jpeg"
        else:
            data = path.read_bytes()
            ct = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        c = self._client()
        up = c.post(c.url("files/generate-upload-url"), {"content_type": ct})
        if not up.get("upload_url") or not up.get("public_url"):
            raise ProviderError("Higgsfield upload did not return upload_url/public_url")
        hdrs = {str(k): str(v) for k, v in (up.get("upload_headers") or {}).items()}
        hdrs.setdefault("Content-Type", ct)
        net.put_bytes(up["upload_url"], data, hdrs)
        self._uploads[h] = up["public_url"]
        return up["public_url"]

    @staticmethod
    def _first_url(st: dict, kind: str) -> str:
        if kind == "image":
            imgs = st.get("images") or []
            if imgs and isinstance(imgs[0], dict) and imgs[0].get("url"):
                return imgs[0]["url"]
        else:
            v = st.get("video")
            if isinstance(v, dict) and v.get("url"):
                return v["url"]
        raise ProviderError(f"Higgsfield result had no {kind} url")

    def _durations(self) -> list[int]:
        return [int(x) for x in self.catalog.get("video_durations", [5, 10])]

    # ---------------- capabilities
    def image(self, prompt, out, refs=None, aspect="9:16", resolution="2K", seed=None):
        refs = [Path(r) for r in (refs or [])]
        cap = "image_edit" if refs else "image"
        model = self.model_for(cap)
        body: dict = {"prompt": prompt, "aspect_ratio": aspect}
        if refs:
            body[self.params["image_refs"]] = [self.upload(r) for r in refs[:8]]
        else:
            body.update({"resolution": resolution.upper(), "num_images": 1})
        if seed is not None:
            body["seed"] = int(seed)
        st = self.run(model, body)
        net.download(self._first_url(st, "image"), out)
        return Result(Path(out), self.name, model, self.estimate(cap), {"request_id": st.get("request_id")})

    def video(self, prompt, start, out, end=None, seconds=5, negative="", pro=False):
        if end is not None and "video_end" not in self.caps:
            raise ProviderError("the configured Higgsfield video model takes no end frame")
        allowed = self._durations()
        dur = min(allowed, key=lambda d: (abs(d - seconds), d))
        model = self.model_for("video", pro)
        body: dict = {"prompt": prompt, self.params["video_image"]: self.upload(Path(start)), "duration": dur}
        if negative and self.params.get("video_negative"):
            body[self.params["video_negative"]] = negative
        if end is not None:
            body[self.params["video_end_image"]] = self.upload(Path(end))
        st = self.run(model, body)
        raw = Path(out).with_suffix(".raw.mp4")
        net.download(self._first_url(st, "video"), raw)
        ffmpeg.normalise_clip(raw, out)
        raw.unlink(missing_ok=True)
        return Result(Path(out), self.name, model, self.estimate("video_end" if end else "video", seconds=dur, pro=pro), {"seconds": dur, "request_id": st.get("request_id")})
