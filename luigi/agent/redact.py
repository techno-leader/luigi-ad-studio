"""Keep credentials out of tool logs, results, conversation history and bundles (B4.6), without touching ad copy.

Two strengths (review 2, item 2):
- `secrets_only()` / `deep()` remove only what is certainly a credential: values `luigi.keys` has looked up this process
  (safety.register_secret) and known key shapes (Anthropic, OpenAI, GitHub, Hugging Face, AWS, fal). Used on tool
  results. Words like "secret ingredient", "Key differentiators" or "token appreciation" pass untouched.
- `text()` adds the heuristics for credential-like assignments and `Bearer`/`Key` values. Used only on log lines and
  error text, never on project content.
Project content is never rewritten: `has_secret()` lets the API refuse an operation that carries a real key instead.
"""
from __future__ import annotations

import re

from .. import safety

SHAPES = [
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{16,}"),            # Anthropic
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),      # OpenAI
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),            # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),                   # Hugging Face
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                    # AWS access key id
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:[0-9a-f]{32}\b"),  # fal id:secret
    re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe secret and restricted keys
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),             # Google API keys
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),         # Slack tokens
    re.compile(r"\br8_[A-Za-z0-9]{30,}"),                   # Replicate
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),  # JWTs
    re.compile(r"\bya29\.[A-Za-z0-9_\-]{20,}"),             # Google OAuth access tokens
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),        # PEM private keys
]
# Only for refusing writes: credential forms that would be too eager to scrub from results.
REFUSE_ALSO = [re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{16,}"), re.compile(r"(?i)\b(?:password|passwd|pwd)\s*[=:]\s*\S{6,}")]


def _registered() -> list[str]:
    return sorted(getattr(safety, "_SECRETS", set()), key=len, reverse=True)


def secrets_only(s: object) -> str:
    out = str(s)
    for sec in _registered():
        out = out.replace(sec, "[redacted]")
    for rx in SHAPES:
        out = rx.sub("[redacted]", out)
    return out


def text(s: object) -> str:
    """For log lines and error text: secrets, key shapes and the credential heuristics."""
    return secrets_only(safety.redact(s))


def has_secret(v) -> bool:
    if isinstance(v, str):
        return any(sec in v for sec in _registered()) or any(rx.search(v) for rx in SHAPES + REFUSE_ALSO)
    if isinstance(v, dict):
        return any(has_secret(k) or has_secret(x) for k, x in v.items())
    if isinstance(v, list | tuple):
        return any(has_secret(x) for x in v)
    return False


def deep(v, heuristics: bool = False):
    """A JSON value with credentials removed. Results use the default (certain credentials only)."""
    f = text if heuristics else secrets_only
    if isinstance(v, str):
        return f(v)
    if isinstance(v, dict):
        return {k: deep(x, heuristics) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [deep(x, heuristics) for x in v]
    return v
