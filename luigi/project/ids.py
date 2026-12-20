"""Stable, prefixed, time-sortable ids: `itm_` + 16 Crockford base32 characters (10 of milliseconds, 6 random).

An id never changes once issued: replacing a shot keeps the item's id and changes its source."""
from __future__ import annotations

import re
import secrets
import time

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
PREFIXES = ("prj", "ast", "itm", "cap", "ttl", "mot", "con", "evd", "bat", "job", "chk", "dlv", "eff", "sfx", "dec", "spd", "lse", "egr", "tcl", "apr", "cnv", "nte", "prp", "run", "qst", "prf", "esp", "erq", "pln", "lok", "tqu")
ID_RE = re.compile(r"^(" + "|".join(PREFIXES) + r")_[0-9A-HJKMNP-TV-Z]{16}$")


def _b32(n: int, width: int) -> str:
    out = []
    for _ in range(width):
        out.append(ALPHABET[n & 31])
        n >>= 5
    return "".join(reversed(out))


def new_id(prefix: str) -> str:
    if prefix not in PREFIXES:
        raise ValueError(f"unknown id prefix {prefix!r}")
    return f"{prefix}_{_b32(int(time.time() * 1000), 10)}{_b32(secrets.randbits(30), 6)}"


def is_id(value, prefix: str | None = None) -> bool:
    return isinstance(value, str) and bool(ID_RE.match(value)) and (prefix is None or value.startswith(prefix + "_"))
