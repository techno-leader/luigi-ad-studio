"""fal.ai provider: Nano Banana Pro stills (with reference edit), Kling v3 image-to-video (start and end frames),
ElevenLabs speech, sound effects and music. Auth: FAL_KEY (env, Keychain, keyring or a 0600 .env)."""
from __future__ import annotations

import io
import mimetypes
import time
from pathlib import Path

from PIL import Image

from .. import keys, net, safety
from ..media import ffmpeg
from .base import Provider, ProviderError, Result, file_sha256

NEG_VIDEO = ("morphing, warping, changing label, distorted text, distorted hands, extra fingers, flicker, melting, "
             "duplicate objects, sudden cuts, text overlay, watermark, low quality")


class FalProvider(Provider):
    name = "fal"
    caps = frozenset({"image", "image_edit", "video", "video_end", "tts", "sfx", "music"})

    def __init__(self, catalog: dict | None = None, env_file: Path | None = None, sleep=time.sleep, poll_s: float = 4.0, max_wait_s: float = 1800.0):
        super().__init__(catalog)
        self.env_file = env_file
        self.sleep = sleep
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        self._q: net.Client | None = None
        self._rest: net.Client | None = None
        self._uploads: dict[str, str] = {}

    # ---------------- plumbing
    def available(self) -> bool:
        return keys.has("FAL_KEY", self.env_file)

    def _key(self) -> str:
        k = keys.get("FAL_KEY", self.env_file)
        if not k:
            raise ProviderError("FAL_KEY not found (environment, Keychain, keyring or workspace .env)")
        return k

    def _queue(self) -> net.Client:
        if self._q is None:
            self._q = net.Client(self.catalog.get("host_queue", "queue.fal.run"), "Key " + self._key(), sleep=self.sleep)
        return self._q

    def _restc(self) -> net.Client:
        if self._rest is None:
            self._rest = net.Client(self.catalog.get("host_rest", "rest.alpha.fal.ai"), "Key " + self._key(), sleep=self.sleep)
        return self._rest

    def run(self, model: str, body: dict) -> dict:
        """Submit to the queue and wait. Status and result URLs must stay on the queue host."""
        if not model or ".." in model or model.startswith("/"):
            raise ProviderError(f"bad model id {model!r}")
        q = self._queue()
        sub = q.post(q.url(model), body)
        status_url, resp_url = sub.get("status_url"), sub.get("response_url")
        if not status_url or not resp_url:
            raise ProviderError("fal queue response had no status_url/response_url")
        t0 = time.monotonic()
        while True:
            st = q.get(status_url)
            s = st.get("status")
            if s == "COMPLETED":
                break
            if s not in ("IN_QUEUE", "IN_PROGRESS"):
                raise ProviderError(safety.redact(f"fal job {model} ended with status {s}: {str(st)[:300]}"))
            if time.monotonic() - t0 > self.max_wait_s:
                raise ProviderError(f"fal job {model} timed out after {self.max_wait_s:.0f}s")
            self.sleep(self.poll_s)
        return q.get(resp_url)

    def upload(self, path: Path, max_side: int = 2048) -> str:
        """Host a local file on fal storage (public CDN URL). Images are re-encoded (EXIF and metadata dropped) and
        capped at max_side; uploads are cached per process by content hash."""
        path = Path(path)
        h = file_sha256(path)
        if h in self._uploads:
            return self._uploads[h]
        ext = path.suffix.lower()
        if ext in safety.IMAGE_EXT:
            im = safety.open_image(path)
            im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else im.convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.LANCZOS)
            buf = io.BytesIO()
            if im.mode == "RGBA":
                im.save(buf, "PNG")
                ct, name = "image/png", "ref.png"
            else:
                im.save(buf, "JPEG", quality=92)
                ct, name = "image/jpeg", "ref.jpg"
            data = buf.getvalue()
        else:
            data = path.read_bytes()
            ct = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            name = safety.slugify(path.stem) + ext
        r = self._restc()
        init = r.post(r.url("storage/upload/initiate?storage_type=fal-cdn-v3"), {"content_type": ct, "file_name": name})
        if not init.get("upload_url") or not init.get("file_url"):
            raise ProviderError("fal storage did not return upload_url/file_url")
        net.put_bytes(init["upload_url"], data, {"Content-Type": ct})
        self._uploads[h] = init["file_url"]
        return init["file_url"]

    @staticmethod
    def _url(res: dict, *keys_: str) -> str:
        for k in keys_:
            v = res.get(k)
            if isinstance(v, list) and v:
                v = v[0]
            if isinstance(v, dict) and v.get("url"):
                return v["url"]
            if isinstance(v, str) and v.startswith("https://"):
                return v
        raise ProviderError(f"fal response had no media url (keys: {sorted(res)[:8]})")

    # ---------------- capabilities
    def image(self, prompt, out, refs=None, aspect="9:16", resolution="2K", seed=None):
        refs = [Path(r) for r in (refs or [])]
        body = {"prompt": prompt, "aspect_ratio": aspect, "resolution": resolution, "num_images": 1, "output_format": "png"}
        if seed is not None:
            body["seed"] = int(seed)
        cap = "image_edit" if refs else "image"
        if refs:
            body["image_urls"] = [self.upload(r) for r in refs[:8]]
        model = self.model_for(cap)
        res = self.run(model, body)
        net.download(self._url(res, "images", "image"), out)
        return Result(Path(out), self.name, model, self.estimate(cap), {"seed": res.get("seed")})

    def video(self, prompt, start, out, end=None, seconds=5, negative="", pro=False):
        model = self.model_for("video", pro)
        body = {"prompt": prompt, "negative_prompt": negative or NEG_VIDEO, "start_image_url": self.upload(Path(start)),
                "duration": str(int(seconds)), "cfg_scale": 0.5, "generate_audio": False}
        if end is not None:
            body["end_image_url"] = self.upload(Path(end))
        res = self.run(model, body)
        raw = Path(out).with_suffix(".raw.mp4")
        net.download(self._url(res, "video"), raw)
        ffmpeg.normalise_clip(raw, out)
        raw.unlink(missing_ok=True)
        cap = "video_end" if end is not None else "video"
        return Result(Path(out), self.name, model, self.estimate(cap, seconds=seconds, pro=pro), {"seconds": seconds})

    def tts(self, text, out, voice="Matilda", speed=1.0, stability=0.5, language=None):
        model = self.model_for("tts")
        body = {"text": text, "voice": voice, "stability": stability, "timestamps": True}
        if language:
            body["language_code"] = language
        res = self.run(model, body)
        raw = Path(out).with_suffix(".src")
        net.download(self._url(res, "audio", "audio_file"), raw)
        ffmpeg.to_wav(raw, out)
        raw.unlink(missing_ok=True)
        return Result(Path(out), self.name, model, self.estimate("tts", chars=len(text)), {"words": parse_words(res)})

    def sfx(self, prompt, out, seconds=2.0, influence=0.7):
        model = self.model_for("sfx")
        # ElevenLabs refuses durations under 0.5 s (HTTP 422); a short click is placed by its start time, so 0.5 s is harmless
        res = self.run(model, {"text": prompt, "duration_seconds": max(0.5, float(seconds)), "prompt_influence": float(influence)})
        raw = Path(out).with_suffix(".src")
        net.download(self._url(res, "audio", "audio_file"), raw)
        ffmpeg.to_wav(raw, out)
        raw.unlink(missing_ok=True)
        return Result(Path(out), self.name, model, self.estimate("sfx"))

    def music(self, prompt, out, seconds=30.0):
        model = self.model_for("music")
        res = self.run(model, {"prompt": prompt, "music_length_ms": int(seconds * 1000), "force_instrumental": True})
        raw = Path(out).with_suffix(".src")
        net.download(self._url(res, "audio", "audio_file", "audio_url"), raw)
        ffmpeg.to_wav(raw, out)
        raw.unlink(missing_ok=True)
        return Result(Path(out), self.name, model, self.estimate("music", seconds=seconds))


def parse_words(res: dict) -> list[dict]:
    """Word timings from a TTS response, whichever shape it uses: a list of {text|word, start, end}, or an
    ElevenLabs character alignment (characters + start/end times)."""
    for key in ("timestamps", "words", "word_timestamps", "chunks"):
        v = res.get(key)
        if isinstance(v, list) and v and isinstance(v[0], dict):
            out = []
            for w in v:
                txt = w.get("text") or w.get("word") or ""
                s, e = w.get("start", w.get("start_time")), w.get("end", w.get("end_time"))
                if isinstance(w.get("timestamp"), (list, tuple)) and len(w["timestamp"]) == 2:
                    s, e = w["timestamp"]
                if txt.strip() and s is not None and e is not None:
                    out.append({"w": txt.strip(), "s": float(s), "e": float(e)})
            if out:
                return out
    al = res.get("alignment") or res.get("normalized_alignment") or (res.get("timestamps") if isinstance(res.get("timestamps"), dict) else None)
    if isinstance(al, dict) and al.get("characters"):
        chars, ss, es = al["characters"], al.get("character_start_times_seconds", []), al.get("character_end_times_seconds", [])
        out, cur, s0, e0 = [], "", None, None
        for c, s, e in zip(chars, ss, es, strict=False):
            if c.isspace():
                if cur:
                    out.append({"w": cur, "s": float(s0), "e": float(e0)})
                cur, s0 = "", None
                continue
            if s0 is None:
                s0 = s
            cur += c
            e0 = e
        if cur:
            out.append({"w": cur, "s": float(s0), "e": float(e0)})
        return out
    return []
