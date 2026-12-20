"""Vision-layer taste checks: a vision model looks at one frame, beside photos of the real product, against the rules.

    from luigi.judge.vision import VisionJudge
    judge = VisionJudge(cache_dir)                      # Grok (xAI), the default
    judge = VisionJudge(cache_dir, provider="claude")   # Claude Opus 5.5
    judge = VisionJudge(cache_dir, provider="local")    # qwen3-vl:8b on the local Ollama server, free
    findings = judge.check("board.png", refs=["pump.jpg", "hero.jpg"], product="a 100 ml dark amber glass bottle ...")

Results are cached by content (frame bytes, reference bytes, product text, prompt version, provider, model), so a re-run
is free. Spend is appended to <cache_dir>/spend.jsonl. Keys: XAI_API_KEY for Grok, ANTHROPIC_API_KEY for Claude, from the
environment, the keychain or the workspace .env (luigi.keys). Local needs no key; LUIGI_OLLAMA_URL moves the server.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import keys
from ..safety import open_image
from .rules import VISION_FRAME_RULES, Rule
from .spec_lint import Finding

PROVIDERS = {"grok": ("grok-4.7", "XAI_API_KEY"), "claude": ("claude-opus-5-5", "ANTHROPIC_API_KEY"),
             "local": ("qwen3-vl:8b", None)}
DEFAULT_PROVIDER = "grok"
PRICES = {"grok-4.7": (2.0 / 1e6, 6.0 / 1e6), "claude-opus-5-5": (4.0 / 1e6, 20.0 / 1e6)}
XAI_HOST = "api.x.ai"
OLLAMA_URL = os.environ.get("LUIGI_OLLAMA_URL", "http://127.0.0.1:11434")
LOCAL_CTX = 8192
LOCAL_FRAME_SIDE = 1024
LOCAL_REF_SIDE = 640


class OllamaClient:
    """Plain JSON POST to a local Ollama server (no key; brand images stay on this machine)."""

    def __init__(self, base: str = OLLAMA_URL, timeout: float = 900.0):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), method="POST",  # noqa: S310
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310  # nosec B310: local Ollama
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama HTTP {e.code}: {e.read(600).decode('utf-8', 'replace')}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama is not reachable at {self.base} ({e.reason}); start the Ollama app") from None
PROMPT_VERSION = 2
FRAME_SIDE = 1400
REF_SIDE = 900

SYSTEM = """You are the final quality reviewer for a skincare and wellness brand's paid social video ads.
You check one frame (a storyboard board or a still from a film) against the house rules you are given.
These rules come from the creative director's own rejections, so apply them as written.

How to judge:
- Report a rule only when the frame clearly breaks it and you can name the visible evidence. When unsure, do not report.
- Product rules (PF1 to PF4) apply only when the brand's product appears in the frame. Compare it with the reference
  photos of the real product detail by detail: closure type and height, collar, glass colour, label artwork and
  position, the secondary tube or carton.
- A storyboard may be a pencil sketch. Judge what it depicts: a drawn product must still be the right product.
  Do not report a sketch for being a sketch.
- Review interface chrome is not part of the ad: ignore thin caption bars at the very bottom edge that name the board,
  beat and timing.
- Evidence is one short sentence naming where in the frame and what is wrong."""


def _jpeg(path: Path, side: int) -> tuple[str, bytes]:
    raw = path.read_bytes()
    with open_image(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii"), raw


def schema(rules: tuple[Rule, ...]) -> dict:
    return {
        "type": "object",
        "properties": {
            "product_visible": {"type": "boolean"},
            "findings": {"type": "array", "items": {
                "type": "object",
                "properties": {"rule": {"type": "string", "enum": [r.id for r in rules]}, "evidence": {"type": "string"}},
                "required": ["rule", "evidence"], "additionalProperties": False}},
        },
        "required": ["product_visible", "findings"],
        "additionalProperties": False,
    }


def rules_text(rules: tuple[Rule, ...]) -> str:
    return "\n".join(f"{r.id} {r.title}: {r.test}" for r in rules)


class VisionJudge:
    def __init__(self, cache_dir: str | Path, provider: str = DEFAULT_PROVIDER, client=None, model: str | None = None,
                 effort: str = "high", env_file: Path | None = None, think: bool = False, log=print):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown vision provider {provider!r} (known: {', '.join(PROVIDERS)})")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model or PROVIDERS[provider][0]
        self.key_name = PROVIDERS[provider][1]
        self.effort = effort
        self.think = think
        self.env_file = env_file
        self._client = client
        self._lock = threading.Lock()
        self.log = log
        self.spent = 0.0
        self.calls = 0

    @property
    def client(self):
        if self._client is None and self.provider == "local":
            self._client = OllamaClient()
        if self._client is None:
            key = keys.get(self.key_name, self.env_file)
            if self.provider == "grok":
                if not key:
                    raise RuntimeError("the Grok judge needs XAI_API_KEY")
                from ..net import Client
                self._client = Client(XAI_HOST, f"Bearer {key}", timeout=300.0)
            else:
                import anthropic
                self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        return self._client

    def check(self, image: str | Path, refs: list[str | Path] = (), product: str = "",
              rules: tuple[Rule, ...] = VISION_FRAME_RULES) -> list[Finding]:
        image = Path(image)
        local = self.provider == "local"
        frame, frame_raw = _jpeg(image, LOCAL_FRAME_SIDE if local else FRAME_SIDE)
        ref_imgs, h = [], hashlib.sha256()
        for r in refs:
            b64, raw = _jpeg(Path(r), LOCAL_REF_SIDE if local else REF_SIDE)
            ref_imgs.append(b64)
            h.update(hashlib.sha256(raw).digest())
        h.update(hashlib.sha256(frame_raw).digest())
        mode = f"think={self.think}" if local else self.effort
        h.update(f"{PROMPT_VERSION}|{self.provider}|{self.model}|{mode}|{product}|{rules_text(rules)}".encode())
        cache = self.cache_dir / f"{h.hexdigest()[:32]}.json"
        if cache.is_file():
            result = json.loads(cache.read_text(encoding="utf-8"))
        else:
            parts = self._parts(frame, ref_imgs, product, rules)
            t0 = time.time()
            ask = {"grok": self._ask_grok, "claude": self._ask_claude, "local": self._ask_local}[self.provider]
            result, tin, tout = ask(parts, rules)
            self._log_spend(t0, tin, tout)
            cache.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        return [Finding(f["rule"], image.name, f["evidence"], layer="vision") for f in result.get("findings", [])]

    @staticmethod
    def _parts(frame: str, refs: list[str], product: str, rules: tuple[Rule, ...]) -> list[tuple[str, str]]:
        parts: list[tuple[str, str]] = []
        if refs:
            parts.append(("text", "Reference photos of the real product:"))
            parts += [("image", b) for b in refs]
        parts += [("text", "The frame to review:"), ("image", frame)]
        brief = f"The product: {product}\n\n" if product else ""
        parts.append(("text", f"{brief}House rules:\n{rules_text(rules)}\n\n"
                              "Return every rule this frame clearly breaks (none is a valid answer)."))
        return parts

    def _ask_grok(self, parts: list[tuple[str, str]], rules: tuple[Rule, ...]) -> tuple[dict, int, int]:
        content = [{"type": "text", "text": v} if k == "text" else
                   {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{v}", "detail": "high"}}
                   for k, v in parts]
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "taste_findings", "schema": schema(rules), "strict": True}},
        }
        resp = self.client.post(self.client.url("/v1/chat/completions"), body)
        u = resp.get("usage") or {}
        tin = int(u.get("prompt_tokens") or 0)
        tout = int(u.get("total_tokens") or 0) - tin if u.get("total_tokens") else int(u.get("completion_tokens") or 0)
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        if msg.get("refusal"):
            return {"product_visible": False, "findings": [], "refused": True}, tin, tout
        return json.loads(msg.get("content") or "{}"), tin, tout

    def _ask_local(self, parts: list[tuple[str, str]], rules: tuple[Rule, ...]) -> tuple[dict, int, int]:
        images = [v for k, v in parts if k == "image"]
        n_refs = len(images) - 1
        order = (f"Images 1 to {n_refs} are reference photos of the real product. Image {n_refs + 1} is the frame to "
                 "review.\n\n" if n_refs else "The image is the frame to review.\n\n")
        text = order + "\n\n".join(v for k, v in parts if k == "text" and not v.endswith(":"))
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text, "images": images}],
            "format": schema(rules),
            "think": self.think,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": LOCAL_CTX},
            "keep_alive": "15m",
        }
        resp = self.client.post("/api/chat", body)
        msg = resp.get("message") or {}
        return json.loads(msg.get("content") or "{}"), int(resp.get("prompt_eval_count") or 0), \
            int(resp.get("eval_count") or 0)

    def _ask_claude(self, parts: list[tuple[str, str]], rules: tuple[Rule, ...]) -> tuple[dict, int, int]:
        content = [{"type": "text", "text": v} if k == "text" else
                   {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": v}}
                   for k, v in parts]
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema(rules)}},
            messages=[{"role": "user", "content": content}],
            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
            extra_body={"fallbacks": "default"},
        )
        u = resp.usage
        if resp.stop_reason == "refusal":
            return {"product_visible": False, "findings": [], "refused": True}, u.input_tokens, u.output_tokens
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        return json.loads(text), u.input_tokens, u.output_tokens

    def _log_spend(self, t0: float, tin: int, tout: int) -> None:
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        cost = tin * pin + tout * pout
        with self._lock:
            self.spent += cost
            self.calls += 1
            with (self.cache_dir / "spend.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": round(t0), "provider": self.provider, "model": self.model, "in": tin,
                                     "out": tout, "usd": round(cost, 5), "s": round(time.time() - t0, 1)}) + "\n")
