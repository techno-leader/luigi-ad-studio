"""Language data: the words and patterns the editor reads a transcript with, one file per language (`<code>.json`).

Nothing language-specific is written in code: the role word lists, the opening and closing lines, how a sentence ends,
the generic product and container words, and the dictionary that keeps an ordinary word from being "corrected" into a
brand name. A language with no file of its own gets `und.json`: sentence ends from punctuation in any script, no word
lists and no matching of names by similarity (only a brand pack's known mishearings are corrected). A language is
added by adding a file.

    lang.get("en")["closing"]        # a list of regular expressions
    lang.code_of(brief, doc)         # brief.language, then the project's language, then "en"
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent


def _code(code: str | None) -> str:
    return str(code or "en").lower().replace("_", "-").split("-")[0]


@lru_cache(maxsize=16)
def get(code: str | None = None) -> dict:
    """The language's data over the fallback; `code` is "und" when the language has no file (and `asked` says which)."""
    c = _code(code)
    base = json.loads((HERE / "und.json").read_text(encoding="utf-8"))
    f = HERE / f"{c}.json"
    if re.fullmatch(r"[a-z]{2,3}", c) and c != "und" and f.is_file():
        base.update(json.loads(f.read_text(encoding="utf-8")))
        base["code"] = c
    else:
        base.update(code="und", asked=c)
    return base


def code_of(brief: dict | None = None, doc: dict | None = None) -> str:
    return _code((brief or {}).get("language") or (doc or {}).get("language") or "en")


@lru_cache(maxsize=64)
def pattern(code: str | None, key: str) -> re.Pattern:
    """The language's patterns for `key` (intro, closing) as one expression; one that matches nothing when it has none."""
    parts = get(code).get(key) or []
    return re.compile("|".join(f"(?:{p})" for p in parts) if parts else r"(?!x)x", re.I)


@lru_cache(maxsize=16)
def sentence_end(code: str | None) -> re.Pattern:
    return re.compile(get(code)["sentence_end"])


def words(code: str | None, key: str) -> tuple[str, ...]:
    """A word list of the language (product_words), or one of its role lists (roles.hook, roles.cta...)."""
    d = get(code)
    v = d["roles"].get(key.split(".", 1)[1]) if key.startswith("roles.") else d.get(key)
    return tuple(v or ())


@lru_cache(maxsize=16)
def dictionary(code: str | None) -> frozenset:
    """The language's ordinary words in lower case, from the word list its data names (shipped in this folder, plain or
    gzipped); empty when it names none. A named list that is missing is an error, never an empty list: without it,
    every ordinary word that looks like a brand name would be "corrected" into one."""
    import gzip

    src = get(code).get("dictionary")
    if not src:
        return frozenset()
    p = Path(src) if Path(src).is_absolute() else HERE / src
    if not p.is_file():
        raise FileNotFoundError(f"luigi.lang: the {get(code)['code']} word list {p} is missing (it ships with luigi/lang; reinstall Luigi)")
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    out = frozenset(w.strip().lower() for w in raw.decode("utf-8", errors="ignore").splitlines() if w.strip())
    if len(out) < 1000:
        raise ValueError(f"luigi.lang: the {get(code)['code']} word list {p} has only {len(out)} words")
    return out
