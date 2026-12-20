"""Brand packs: everything that belongs to one brand, its products or its markets, kept as data files, never in code.

A pack is a folder `<id>/` in one of the brand folders, read in this order (the first that has a file wins, file by
file, so a workspace can override one file of a shipped pack):

  1. each folder in the LUIGI_BRANDS environment variable (os.pathsep separated)
  2. `<workspace>/brand_packs/` (the caller's workspace: a project's policy carries it as `brands_root`, and the
     editor passes it on; edit capabilities, which have no workspace, read LUIGI_WORKSPACE. `<workspace>/brands/`
     holds the older brand bibles, a different format)
  3. the repository's `brands/` (a source checkout; an installed copy has none, so its packs come from 1 or 2)

When a project names a brand and no pack is found, the critic says so in yellow: its names, claims and markets were
not checked.

Files in a pack (all optional; see brands/README.md for the fields):

  brand.json     name, parent brand, languages, logo rules, the policy (duration, CTA, forbidden words...)
  names.json     how the brand's and products' names are written, and how speech recognition mishears them, per language
  products.json  each product: sizes, facts (100% natural, vegan, usage), the claims it may and may not make, status
  claims.json    the claim rules the critic applies (patterns per language, the products and markets they cover)
  markets.json   per market: its store(s), currency, public address, languages

A new brand, product or market is a new or changed file here, not a code change. Source documents (claims workbooks)
are turned into these files by `scripts/brand_ingest.py`, which keeps a pointer to the source.
"""
from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path

REPO_BRANDS = Path(__file__).resolve().parent.parent / "brands"
FILES = ("brand", "names", "products", "claims", "markets")
ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_.-]{0,39}[a-z0-9_-])?$")   # never ends in a dot: on Windows "x." is the folder "x"


WORKSPACE_DIR = "brand_packs"


def dirs(root: Path | str | None = None) -> list[Path]:
    """The brand folders for a workspace `root` (passed by the caller: a project's policy carries it as brands_root, so
    two workspaces in one process never see each other's packs); LUIGI_WORKSPACE when no root is given."""
    env = [Path(p).expanduser() for p in os.environ.get("LUIGI_BRANDS", "").split(os.pathsep) if p.strip()]
    ws = root or os.environ.get("LUIGI_WORKSPACE")
    shipped_ok = REPO_BRANDS.is_dir() and not (ws and (Path(ws).expanduser() / WORKSPACE_DIR / NO_SHIPPED).exists())   # setup said no
    return [*env, *([Path(ws).expanduser() / WORKSPACE_DIR] if ws else []), *([REPO_BRANDS] if shipped_ok else [])]


NO_SHIPPED = ".no_shipped_packs"   # in <workspace>/brand_packs/: setup was answered "no", so the shipped packs are not read


def declined(root: Path | str | None = None) -> bool:
    ws = root or os.environ.get("LUIGI_WORKSPACE")
    return bool(ws) and (Path(ws).expanduser() / WORKSPACE_DIR / NO_SHIPPED).exists()


def decline(root: Path | str) -> Path:
    """Setup's "no": the workspace reads only its own packs (and LUIGI_BRANDS), not the ones that ship with Luigi."""
    d = Path(root).expanduser() / WORKSPACE_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / NO_SHIPPED).write_text("Setup was answered no: Luigi's shipped brand packs are not read here. `luigi brand fetch` copies them in.\n",
                                encoding="utf-8")
    clear()
    return d


def shipped(source: Path | str | None = None) -> list[str]:
    """The pack ids in a folder of packs (default: the packs that ship with Luigi, the repository's `brands/`)."""
    src = Path(source).expanduser() if source else REPO_BRANDS
    if not src.is_dir():
        return []
    return sorted(d.name for d in src.iterdir() if d.is_dir() and ID_RE.match(d.name))


BACKUP_DIR = "brand_packs_backups"    # beside brand_packs/, so a backup is never read as a pack


def _inside(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def fetch(root: Path | str, source: Path | str | None = None, only: list[str] | None = None, update: bool = False) -> dict:
    """Copy brand packs into `<root>/brand_packs/` (setup asks whether to; `luigi brand fetch` does it later). The
    source is a folder of packs, by default the ones that ship with Luigi; the shared `_common/` comes along. A pack
    already in the workspace is kept as it is unless `update`, which first copies it to
    `<root>/brand_packs_backups/<id>-<time>/` and then writes the source's files over it (files only the workspace has
    stay). `only` limits it to some packs (and their parents). Every id, a parent's too, must be a plain pack id, and
    nothing is written outside brand_packs/ (a pack from another folder is not trusted). Symbolic links in a pack are
    not copied. Returns {"added", "updated", "kept", "backups", "warnings", "source", "dest"}."""
    import shutil
    import time

    src = Path(source).expanduser() if source else REPO_BRANDS
    if not src.is_dir():
        raise FileNotFoundError(f"no brand packs at {src}: an installed Luigi has none of its own, so give a folder of packs (--from)")
    dest = Path(root).expanduser() / WORKSPACE_DIR

    def ok_id(i: str, common: bool = False) -> bool:
        name = i[1:] if common and i.startswith("_") else i
        return (isinstance(i, str) and bool(ID_RE.match(name)) and ".." not in i and (src / i).is_dir() and not (src / i).is_symlink()
                and _inside(src, src / i) and _inside(dest, dest / i))

    want = [str(i).lower() for i in only] if only else shipped(src)   # "x " or "x." is refused, not read as "x"
    bad = [i for i in want if not ok_id(i)]
    if bad or not want:
        raise ValueError(f"no such pack in {src}: {', '.join(map(repr, bad)) or '(the folder has none)'}")
    for i in list(want):                               # a house brand needs its parent's pack (names, claims, logo rule)
        seen = set()
        while i and i not in seen:
            seen.add(i)
            try:
                i = str(json.loads((src / i / "brand.json").read_text(encoding="utf-8")).get("parent") or "").lower()
            except (OSError, ValueError):
                break
            if not i:
                break
            if not ok_id(i):
                raise ValueError(f"a pack in {src} names the parent {i!r}, which is not a pack id there: nothing was copied")
            if i not in want:
                want.append(i)
    common = sorted(d.name for d in src.iterdir() if d.is_dir() and d.name.startswith("_") and ok_id(d.name, common=True))
    dest.mkdir(parents=True, exist_ok=True)
    out: dict = {"added": [], "updated": [], "kept": [], "backups": {}, "warnings": [], "source": str(src), "dest": str(dest)}
    for i in want:                                     # the pack's own id should be its folder's name
        try:
            own = json.loads((src / i / "brand.json").read_text(encoding="utf-8")).get("id")
        except (OSError, ValueError, AttributeError):
            own = None
        if own is not None and str(own).strip().lower() != i:
            out["warnings"].append(f"the pack in {src / i} says its id is {own!r}, not {i!r}: it is read as {i!r}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    no_links = lambda d, names: [n for n in names if (Path(d) / n).is_symlink()]  # noqa: E731
    for i in [*want, *common]:
        there = dest / i
        if not _inside(dest, there):                   # checked again where it is written
            raise ValueError(f"{i!r} would be written outside {dest}")
        if there.exists() and not update:
            out["kept"].append(i)
            continue
        if there.exists():
            keep = Path(root).expanduser() / BACKUP_DIR / f"{i}-{stamp}"
            n = 1
            while keep.exists():                       # two updates in the same second: each keeps its own copy
                n += 1
                keep = Path(root).expanduser() / BACKUP_DIR / f"{i}-{stamp}-{n}"
            shutil.copytree(there, keep, symlinks=True)
            out["backups"][i] = str(keep)
        out["updated" if there.exists() else "added"].append(i)
        shutil.copytree(src / i, there, dirs_exist_ok=True, ignore=no_links)
    if not only:                                       # all of them now: the shipped packs may be read again
        (dest / NO_SHIPPED).unlink(missing_ok=True)
    clear()
    return out


def ids(root: Path | str | None = None) -> list[str]:
    return sorted({d.name for b in dirs(root) if b.is_dir() for d in b.iterdir() if d.is_dir() and ID_RE.match(d.name) and not d.name.startswith("_")})


@lru_cache(maxsize=64)
def _pack(bid: str, key: tuple[str, ...]) -> dict:
    out: dict = {"id": bid, "files": {}}
    for name in FILES:
        for b in key:
            f = Path(b) / bid / f"{name}.json"
            if f.is_file():
                try:
                    out[name] = json.loads(f.read_text(encoding="utf-8"))
                    out["files"][name] = str(f)
                except ValueError as e:
                    out.setdefault("errors", []).append(f"{f}: {e}")
                break
    return out


def pack(brand: str | None, root: Path | str | None = None) -> dict | None:
    """The brand's pack ({id, files, brand, names, products, claims, markets}), or None when no folder has it."""
    bid = str(brand or "").strip().lower()
    if not bid or not ID_RE.match(bid) or bid not in ids(root):
        return None
    return copy.deepcopy(_pack(bid, tuple(str(d) for d in dirs(root))))


def clear() -> None:
    _pack.cache_clear()
    _countries.cache_clear()


def family(brand: str | None, root: Path | str | None = None) -> list[dict]:
    """The brand's pack and its parent's (a house brand under a parent company), nearest first."""
    out, seen, b = [], set(), (find(brand, root) or brand) if brand else None
    while b and b not in seen:
        seen.add(b)
        p = pack(b, root)
        if p is None:
            break
        out.append(p)
        b = (p.get("brand") or {}).get("parent")
    return out


def find(name: str | None, root: Path | str | None = None) -> str | None:
    """The pack id for a brand given by id or by its name as written ("The Brand", "the brand")."""
    n = str(name or "").strip().lower()
    if not n:
        return None
    if n in ids(root):
        return n
    flat = lambda x: re.sub(r"[^0-9a-z]+", "", str(x).lower())  # noqa: E731  # "A.Name Two" and "A Name Two" are one brand
    for bid in ids(root):
        if flat(((pack(bid, root) or {}).get("brand") or {}).get("name") or "") == flat(n):
            return bid
    return None


def known(brand: str | None, root: Path | str | None = None) -> bool:
    return pack(brand, root) is not None


def names(brand: str | None = None, root: Path | str | None = None) -> list[dict]:
    """The name entries of the brand and its parent; none when the brand is not given or has no pack (another
    brand's names would turn ordinary words into its product names)."""
    packs = family(brand, root)
    out = []
    for p in packs:
        for e in (p.get("names") or {}).get("names") or []:
            out.append({**e, "brand": p["id"]})
    return out


def products(brand: str | None, root: Path | str | None = None) -> list[dict]:
    return [{**e, "brand": p["id"]} for p in family(brand, root) for e in (p.get("products") or {}).get("products") or []]


def product(brand: str | None, text: str, root: Path | str | None = None) -> dict | None:
    """The product the text names (the longest product name found in it), or None."""
    low = " " + re.sub(r"\s+", " ", str(text or "").lower()) + " "
    best = None
    for e in products(brand, root):
        for n in [e.get("name"), *(e.get("aka") or [])]:
            n = re.sub(r"\s+", " ", str(n or "").lower()).strip()
            if n and f" {n} " in low.replace(",", " ").replace(".", " ") and (best is None or len(n) > best[0]):
                best = (len(n), e)
    return best[1] if best else None


def markets(brand: str | None, root: Path | str | None = None) -> dict:
    """The brand's own markets. A house brand sells through its own stores: its parent's markets apply only when its
    brand.json says `"markets_from_parent": true`."""
    fam = family(brand, root)
    out: dict = {}
    if fam and (fam[0].get("brand") or {}).get("markets_from_parent"):
        for p in reversed(fam[1:]):
            out.update((p.get("markets") or {}).get("markets") or {})
    if fam:
        out.update((fam[0].get("markets") or {}).get("markets") or {})
    return out


@lru_cache(maxsize=1)
def _countries() -> dict:
    """Market aliases (GB for UK, the country names) from `_common/countries.json` in the brand folders."""
    for b in dirs():
        f = Path(b) / "_common" / "countries.json"
        if f.is_file():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                return {}
    return {}


def market_code(code: str | None) -> str:
    """The market code for what a brief says ("GB", "United Kingdom", "uk" are all "uk"); lower case. Anything but one
    name (a list, a number) names no market."""
    c = code.strip().lower() if isinstance(code, str) else ""
    if not c:
        return ""
    for k, names in (_countries().get("countries") or {}).items():
        if c == str(k).lower() or c in [str(n).lower() for n in names or []]:
            return str(k).lower()
    return c


def market(brand: str | None, code: str | None, root: Path | str | None = None) -> dict | None:
    """The market entry for a market code or country name; a country with no entry of its own is served by the
    brand's "global" market when it has one."""
    c = market_code(code)
    mk = markets(brand, root)
    return (mk.get(c) or mk.get("global")) if c else None


def claims(brand: str | None, root: Path | str | None = None) -> dict:
    """The claim rules of the brand and its parent, with where they come from."""
    rules, facts, src = [], [], []
    for p in family(brand, root):
        c = p.get("claims") or {}
        rules += [{**r, "brand": p["id"]} for r in c.get("rules") or []]
        facts += [{**r, "brand": p["id"]} for r in c.get("facts") or []]
        src += [s for s in c.get("sources") or []]
    return {"rules": rules, "facts": facts, "sources": src}


def policy(brand: str | None, root: Path | str | None = None) -> dict | None:
    p = pack(brand, root)
    pol = ((p or {}).get("brand") or {}).get("policy")
    return copy.deepcopy(pol) if isinstance(pol, dict) else None
