"""Input hygiene shared by every module: safe paths, slugs, URL checks, secret redaction and copy lint.

Everything that turns outside data (a film spec, a provider response, a web request) into a file path, a URL or a
log line goes through here, so the rules live in one place and the tests can pin them down.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SECRETS: set[str] = set()


class UnsafeInput(ValueError):
    """Raised when outside data fails a safety check (bad slug, path escape, private URL, ...)."""


# ------------------------------------------------------------------ names and paths
def slugify(text: str, max_len: int = 48) -> str:
    """Lowercase ASCII slug: letters, digits, '_' and '-'. Never empty, never starts with '-' or '.'."""
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-zA-Z0-9]+", "_", t).strip("_-").lower()[:max_len].strip("_-")
    return t or "item"


def check_slug(value: str, what: str = "name") -> str:
    if not isinstance(value, str) or not SLUG_RE.match(value):
        raise UnsafeInput(f"{what} must match {SLUG_RE.pattern} (got {value!r})")
    return value


def safe_join(base: str | os.PathLike, *parts: str) -> Path:
    """Join parts under base and refuse anything that resolves outside it (../, absolute parts, symlink escapes)."""
    root = Path(base).resolve()
    for p in parts:
        if p is None or str(p) == "":
            raise UnsafeInput("empty path component")
        if os.path.isabs(str(p)) or Path(str(p)).drive:
            raise UnsafeInput(f"absolute path not allowed here: {p!r}")
        if "\x00" in str(p):
            raise UnsafeInput("NUL byte in path")
    target = root.joinpath(*[str(p) for p in parts]).resolve()
    if target != root and root not in target.parents:
        raise UnsafeInput(f"path escapes {root}: {'/'.join(map(str, parts))!r}")
    return target


def media_arg(path: str | os.PathLike) -> str:
    """An absolute path for a subprocess argument: never starts with '-', so ffmpeg cannot read it as an option."""
    p = os.path.abspath(os.fspath(path))
    if "\x00" in p:
        raise UnsafeInput("NUL byte in path")
    return p


IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".m4v"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"}


SAFE_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")


def open_image(path: str | os.PathLike):
    """Open an image with only the PNG, JPEG and WebP decoders enabled. Product photos and references come from users;
    Pillow's rarer decoders (PSD, FITS, PCF and BDF fonts, GD...) have had memory-corruption bugs, so a crafted file
    renamed to .jpg must never reach them. Raises PIL.UnidentifiedImageError for anything else."""
    from PIL import Image

    return Image.open(path, formats=SAFE_IMAGE_FORMATS)


def check_media_file(path: str | os.PathLike, kinds: set[str]) -> Path:
    p = Path(path)
    if p.suffix.lower() not in kinds:
        raise UnsafeInput(f"unexpected file type {p.suffix!r} for {p.name}")
    if not p.is_file():
        raise UnsafeInput(f"file not found: {p}")
    return p


# ------------------------------------------------------------------ URLs
def _is_public_ip(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    return not (a.is_private or a.is_loopback or a.is_link_local or a.is_multicast or a.is_reserved or a.is_unspecified)


def check_public_https(url: str, resolve: bool = True) -> str:
    """SSRF guard for URLs that came from outside (provider responses): https only, no credentials in the URL,
    and (when resolve) every address the host resolves to must be public."""
    if not isinstance(url, str) or len(url) > 4096:
        raise UnsafeInput("URL missing or too long")
    u = urlsplit(url)
    if u.scheme != "https":
        raise UnsafeInput(f"only https URLs are allowed (got {u.scheme or 'none'}://)")
    if not u.hostname or u.username or u.password:
        raise UnsafeInput("URL must have a host and no embedded credentials")
    host = u.hostname
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal and not _is_public_ip(host):
        raise UnsafeInput(f"URL points at a non-public address: {host}")
    if host in ("localhost",) or host.endswith((".local", ".internal", ".localhost")):
        raise UnsafeInput(f"URL points at a local host: {host}")
    if resolve and not literal:
        try:
            infos = socket.getaddrinfo(host, u.port or 443, proto=socket.IPPROTO_TCP)
        except socket.gaierror as e:
            raise UnsafeInput(f"cannot resolve {host}: {e}") from None
        for info in infos:
            if not _is_public_ip(info[4][0]):
                raise UnsafeInput(f"{host} resolves to a non-public address")
    return url


def same_host(url: str, expected_host: str) -> bool:
    u = urlsplit(url)
    return u.scheme == "https" and (u.hostname or "").lower() == expected_host.lower()


# ------------------------------------------------------------------ secrets
def register_secret(value: str | None) -> None:
    """Remember a secret so redact() can scrub it from any message, log line or exception text."""
    if value and len(value) >= 6:
        _SECRETS.add(value)
        for part in re.split(r"[:]", value):
            if len(part) >= 6:
                _SECRETS.add(part)


_KEYLIKE = re.compile(r"(?i)(authorization|api[_-]?key|secret|token|hf_key|fal_key)([\"'\s:=]+)(key\s+)?([A-Za-z0-9._:\-]{8,})")


_SCHEME = re.compile(r"\b(Key|Bearer|Basic)(\s+)[A-Za-z0-9._:+/=\-]{12,}")


def redact(text: object) -> str:
    """Scrub registered secrets, credential-like assignments and `Key/Bearer <token>` values from any text."""
    s = str(text)
    for sec in sorted(_SECRETS, key=len, reverse=True):
        s = s.replace(sec, "[redacted]")
    s = _SCHEME.sub(lambda m: m.group(1) + m.group(2) + "[redacted]", s)
    return _KEYLIKE.sub(lambda m: m.group(1) + m.group(2) + (m.group(3) or "") + "[redacted]", s)


def mask(value: str | None) -> str:
    if not value:
        return "missing"
    return "set (" + str(len(value)) + " chars)"


# ------------------------------------------------------------------ copy lint
DASHES = {"—": "em dash", "–": "en dash"}


def lint_copy(text: str, forbidden: list[str] | None = None, allow_en_dash: bool = False) -> list[str]:
    """Problems with a line of on-screen or delivered copy: em dashes (house rule) and forbidden claim phrases."""
    probs = []
    for ch, name in DASHES.items():
        if ch in text and not (allow_en_dash and ch == "–"):
            probs.append(f"{name} in copy: {text[:60]!r}")
    low = text.lower()
    for phrase in forbidden or []:
        if phrase and phrase.lower() in low:
            probs.append(f"forbidden phrase {phrase!r} in: {text[:60]!r}")
    return probs


def clean_dashes(text: str) -> str:
    """Replace em and en dashes with a comma or a plain hyphen (for quotes we must not reword)."""
    t = re.sub(r"\s*—\s*", ", ", text)
    return t.replace("–", "-")
