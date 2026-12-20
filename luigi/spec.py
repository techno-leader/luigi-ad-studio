"""Brand packs and film specs: loading, defaults and validation.

A brand pack (brands/<slug>/brand.json) holds what is true about a brand: products and their real photos,
palette, fonts, the claims it may and may not make, and customer quotes with their sources.
A film spec (projects/<slug>/films/<id>.json) holds one film: stills to generate, clips to animate, the shot
order, the type, the sound. Validation runs before anything is spent:

- ids are slugs, references resolve, numbers are in range, sizes are not under 40 px
- every line of copy is free of em dashes and of the brand's forbidden claim phrases
- a line that cites a quote (source "quote:<id>") must be that customer's own words, verbatim; any other line of
  copy must be marked written (the house rule: hooks come from customers, written lines are labelled)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import genprompt, safety
from .media.timeline import TRANSITIONS

MAX_TEXT = 400
TYPE_KINDS = {"hook", "quote", "line", "label", "card", "step", "title", "endcard", "cta", "sticker", "caption", "counter"}
COPY_KEYS = ("text", "who", "name", "claim", "sub")


class SpecError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems[:12]) + (f" (+{len(problems) - 12} more)" if len(problems) > 12 else ""))
        self.problems = problems


def read_json(path: Path, max_bytes: int = 2_000_000) -> dict:
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise SpecError([f"{path.name} is larger than {max_bytes} bytes"])
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SpecError([f"{path.name}: invalid JSON at line {e.lineno}: {e.msg}"]) from None
    if not isinstance(d, dict):
        raise SpecError([f"{path.name}: top level must be an object"])
    return d


def hex_rgb(v) -> tuple[int, int, int]:
    if isinstance(v, (list, tuple)) and len(v) == 3:
        return tuple(max(0, min(255, int(x))) for x in v)
    if isinstance(v, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", v.strip()):
        s = v.strip().lstrip("#")
        return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
    raise ValueError(f"bad colour {v!r}")


DEFAULT_PALETTE = {"ink": "#18120e", "accent": "#e5891a", "paper": "#f6ebd9", "deep": "#1a5129", "light": "#ffffff", "muted": "#64748b"}


@dataclass
class Brand:
    root: Path
    data: dict
    slug: str = ""
    name: str = ""
    palette: dict = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path) -> Brand:
        root = Path(root)
        d = read_json(root / "brand.json")
        b = cls(root=root, data=d)
        b.slug = safety.check_slug(d.get("slug", root.name), "brand slug")
        b.name = str(d.get("name") or b.slug)
        pal = dict(DEFAULT_PALETTE)
        pal.update(d.get("palette") or {})
        b.palette = {k: hex_rgb(v) for k, v in pal.items()}
        b.validate()
        return b

    # ---------------- accessors
    def products(self) -> dict:
        return self.data.get("products") or {}

    def product(self, pid: str) -> dict:
        p = self.products().get(pid)
        if not p:
            raise SpecError([f"brand {self.slug} has no product {pid!r}"])
        return p

    def asset(self, rel: str) -> Path:
        """A brand file: relative paths stay inside the brand folder; absolute paths are allowed (local packs)."""
        p = Path(rel)
        if p.is_absolute():
            return p
        return safety.safe_join(self.root, rel)

    def product_image(self, pid: str, key: str = "hero") -> Path:
        imgs = self.product(pid).get("images") or {}
        if key not in imgs:
            raise SpecError([f"product {pid} has no image {key!r} (has: {', '.join(imgs)})"])
        return self.asset(imgs[key])

    def quotes(self) -> dict:
        return self.data.get("quotes") or {}

    def forbidden(self) -> list[str]:
        return [str(x) for x in ((self.data.get("claims") or {}).get("forbidden") or [])]

    def fonts(self) -> dict[str, str]:
        out = {}
        for role, rel in (self.data.get("fonts") or {}).items():
            try:
                p = self.asset(rel)
            except safety.UnsafeInput:
                continue
            if p.is_file():
                out[role] = str(p)
        return out

    def validate(self) -> None:
        probs = []
        for pid, p in self.products().items():
            try:
                safety.check_slug(pid, "product id")
            except safety.UnsafeInput as e:
                probs.append(str(e))
            for k, rel in (p.get("images") or {}).items():
                try:
                    f = self.asset(rel)
                    if f.suffix.lower() not in safety.IMAGE_EXT:
                        probs.append(f"product {pid} image {k}: not an image file ({f.suffix})")
                except safety.UnsafeInput as e:
                    probs.append(f"product {pid} image {k}: {e}")
        for qid, q in self.quotes().items():
            if not isinstance(q, dict) or not q.get("text") or not q.get("source"):
                probs.append(f"quote {qid}: needs text and source")
        if probs:
            raise SpecError(probs)


# ------------------------------------------------------------------ quotes
def _norm(s: str) -> str:
    s = safety.clean_dashes(str(s)).lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9']+", " ", s).strip()


def is_verbatim(line: str, quote_text: str) -> bool:
    """True when every word of `line` appears, in order and contiguous, in the quote (punctuation, case, dashes and
    ellipses ignored; '...' in the line marks an allowed cut between two verbatim pieces)."""
    q = " " + _norm(quote_text) + " "
    pieces = [p for p in re.split(r"\.\.\.|…", line) if _norm(p)]
    pos = 0
    for p in pieces:
        i = q.find(" " + _norm(p) + " ", pos)
        if i < 0:
            return False
        pos = i + len(_norm(p))
    return bool(pieces)


# ------------------------------------------------------------------ film
@dataclass
class Film:
    path: Path
    data: dict
    id: str = ""

    @classmethod
    def load(cls, path: Path) -> Film:
        d = read_json(path)
        f = cls(path=Path(path), data=d)
        f.id = safety.check_slug(d.get("id") or Path(path).stem, "film id")
        return f

    def get(self, k, default=None):
        return self.data.get(k, default)

    @property
    def shots(self) -> list[dict]:
        return self.data.get("shots") or []

    def timed_shots(self) -> list[dict]:
        """Shots with tl_in/tl_out filled in (shots run back to back)."""
        t, out = 0.0, []
        for s in self.shots:
            d = float(s.get("dur", 0))
            out.append(dict(s, tl_in=round(t, 4), tl_out=round(t + d, 4)))
            t += d
        return out

    def duration(self) -> float:
        return round(sum(float(s.get("dur", 0)) for s in self.shots), 4)

    def copy_lines(self) -> list[tuple[str, dict]]:
        out = []
        for item in self.data.get("type") or []:
            for k in COPY_KEYS:
                if item.get(k):
                    out.append((str(item[k]), item))
        for v in self.data.get("voice") or []:
            if v.get("text"):
                out.append((str(v["text"]), v))
        return out


def validate_film(film: Film, brand: Brand, styles: set[str] | None = None, template: dict | None = None) -> list[str]:
    """Problems with a film spec. `template` is the style's starter for this film: a prompt still equal to one of its
    examples is not the agent's own, whatever its written_by says (the prompt rule)."""
    d = film.data
    starter = _template_texts(template)
    probs: list[str] = []
    if d.get("schema", "luigi.film/1") != "luigi.film/1":
        probs.append(f"unknown schema {d.get('schema')!r}")
    if styles is not None and d.get("style") not in styles:
        probs.append(f"unknown style {d.get('style')!r} (known: {', '.join(sorted(styles))})")
    if d.get("brand") and d.get("brand") != brand.slug:
        probs.append(f"film is for brand {d.get('brand')!r}, not {brand.slug!r}")
    pid = d.get("product")
    if pid and pid not in brand.products():
        probs.append(f"unknown product {pid!r}")
    fps = d.get("fps", 30)
    if not isinstance(fps, int) or not 12 <= fps <= 60:
        probs.append("fps must be an integer 12..60")

    stills = d.get("stills") or {}
    clips = d.get("clips") or {}
    if len(stills) > 60 or len(clips) > 40:
        probs.append("too many stills (60 max) or clips (40 max) in one film")
    for sid, s in stills.items():
        try:
            safety.check_slug(sid, "still id")
        except safety.UnsafeInput as e:
            probs.append(str(e))
        if not isinstance(s, dict) or not str(s.get("prompt", "")).strip():
            probs.append(f"still {sid}: needs a prompt")
            continue
        if len(s["prompt"]) > 4000:
            probs.append(f"still {sid}: prompt over 4000 characters")
        probs += _prompt_rule(f"still {sid}", s["prompt"], s, starter=starter)
        for r in s.get("refs") or []:
            probs += _check_ref(r, stills, clips, brand, pid, f"still {sid}", allow={"product", "still", "file", "lastframe"})
        if not any(str(r).startswith("product:") for r in s.get("refs") or []) and genprompt.names_product(s["prompt"], _product_names(brand, pid)):
            probs.append(f"still {sid}: the prompt puts the product in the picture but has no product reference (labels are never generated); "
                         f"add it yourself, Luigi never attaches one: {_product_hint(brand, pid)}")
    for cid, c in clips.items():
        try:
            safety.check_slug(cid, "clip id")
        except safety.UnsafeInput as e:
            probs.append(str(e))
        if not isinstance(c, dict) or not c.get("start"):
            probs.append(f"clip {cid}: needs a start frame")
            continue
        probs += _check_ref(c["start"], stills, clips, brand, pid, f"clip {cid} start", allow={"still", "product", "file", "lastframe"})
        if c.get("end"):
            probs += _check_ref(c["end"], stills, clips, brand, pid, f"clip {cid} end", allow={"still", "product", "file"})
        sec = c.get("seconds", 5)
        if not isinstance(sec, (int, float)) or not 3 <= sec <= 15:
            probs.append(f"clip {cid}: seconds must be 3..15")
        if not str(c.get("move", "")).strip():
            probs.append(f"clip {cid}: needs a move prompt")
        else:
            probs += _prompt_rule(f"clip {cid}", c["move"], c, "the move prompt", starter=starter)
        if c.get("negative"):
            probs += _prompt_rule(f"clip {cid}", c["negative"], c, "the negative prompt", min_chars=1, starter=starter)

    if not film.shots:
        probs.append("no shots")
    for i, s in enumerate(film.shots):
        tag = f"shot {i + 1}"
        if not s.get("src"):
            probs.append(f"{tag}: needs src")
        else:
            probs += _check_ref(s["src"], stills, clips, brand, pid, tag, allow={"clip", "still", "product", "packshot", "file", "color"})
        dur = s.get("dur")
        if not isinstance(dur, (int, float)) or not 0.2 <= dur <= 30:
            probs.append(f"{tag}: dur must be 0.2..30 s")
        cut = s.get("cut", "cut")
        if cut not in TRANSITIONS:
            probs.append(f"{tag}: unknown transition {cut!r}")
        sp = s.get("speed", 1.0)
        sps = sp if isinstance(sp, list) else [sp]
        if not all(isinstance(x, (int, float)) and 0.05 <= x <= 8 for x in sps):
            probs.append(f"{tag}: speed must be 0.05..8")
    total = film.duration()
    if total and not 3 <= total <= 180:
        probs.append(f"film runs {total:.1f}s; keep it 3..180 s")

    quotes = brand.quotes()
    forbidden = brand.forbidden()
    for item in d.get("type") or []:
        k = item.get("kind")
        if k not in TYPE_KINDS:
            probs.append(f"type: unknown kind {k!r}")
        a, b = item.get("at", 0), item.get("until", total)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a < 0 or b <= a or (total and a > total):
            probs.append(f"type {k} {str(item.get('text', ''))[:30]!r}: bad timing at={a} until={b}")
        size = item.get("size")
        if size is not None and (not isinstance(size, (int, float)) or size < 40):
            probs.append(f"type {k}: size {size} is under the 40 px minimum")
        txt = str(item.get("text") or "")
        if len(txt) > MAX_TEXT:
            probs.append(f"type {k}: text longer than {MAX_TEXT} characters")
        src = str(item.get("source") or "")
        if src.startswith("quote:"):
            q = quotes.get(src[6:])
            if not q:
                probs.append(f"type {k}: cites unknown quote {src!r}")
            elif txt and not is_verbatim(txt, q["text"]):
                probs.append(f"type {k}: {txt[:50]!r} is not verbatim from {src} (customer words cannot be reworded)")
        elif k in ("hook", "quote", "card") and txt and not item.get("written"):
            probs.append(f"type {k}: {txt[:50]!r} needs source 'quote:<id>' or written: true")
    for line, _ in film.copy_lines():
        probs += safety.lint_copy(line, forbidden)
    for line in d.get("written") or []:
        probs += safety.lint_copy(str(line), forbidden)
    for v in d.get("voice") or []:
        if len(str(v.get("text", ""))) > 1200:
            probs.append("voice line longer than 1200 characters")
    m = d.get("music") or {}
    if m.get("prompt") and not m.get("file"):            # sound prompts follow the same rule as pictures
        probs += _prompt_rule("music", m["prompt"], m, starter=starter)
    for k in ("sfx", "ambience"):
        for i, e in enumerate(d.get(k) or [], 1):
            probs += _prompt_rule(f"{k} {i}", (e or {}).get("prompt", ""), e or {}, min_chars=3, starter=starter)
    return probs


def _template_texts(template: dict | None) -> set[str]:
    t = template or {}
    out = [s.get("prompt") for s in (t.get("stills") or {}).values()] + [c.get(k) for c in (t.get("clips") or {}).values() for k in ("move", "negative")]
    out += [(t.get("music") or {}).get("prompt")] + [e.get("prompt") for k in ("sfx", "ambience") for e in t.get(k) or []]
    return {genprompt.norm(x) for x in out if x}


def _prompt_rule(tag: str, prompt: str, item: dict, what: str = "the prompt", min_chars: int = genprompt.MIN_CHARS,
                 starter: set[str] | None = None) -> list[str]:
    """The prompt rule (luigi.genprompt) on a film spec: the agent writes every prompt; a person's words are `suggestion`."""
    if item.get("written_by") == "template" or (starter and genprompt.norm(prompt) in starter):
        return [f"{tag}: {what} is the starter template's example, not yours: write it yourself for this film (with the style's guidance, "
                "`luigi styles --guidance`) and set written_by to who wrote it"]
    bad = genprompt.problem(str(prompt), str(item.get("suggestion") or ""), what, min_chars=min_chars)
    return [f"{tag}: {bad}"] if bad else []


def _product_names(brand: Brand, pid: str | None) -> list[str]:
    p = (brand.products().get(pid) or {}) if pid else {}
    return [str(p[k]) for k in ("name",) if p.get(k)]


def _product_hint(brand: Brand, pid: str | None) -> str:
    if not pid:
        return "the film names no product: set product, then add refs: [\"product:hero\"]"
    imgs = (brand.products().get(pid) or {}).get("images") or {}
    names = ", ".join(f"product:{k} ({v})" for k, v in list(imgs.items())[:4]) or "none: add the product photo to the brand pack first"
    return f"refs: [\"product:<image>\"] from the brand pack ({names})"


def _check_ref(ref: str, stills: dict, clips: dict, brand: Brand, pid: str | None, tag: str, allow: set[str]) -> list[str]:
    if not isinstance(ref, str) or ":" not in ref:
        return [f"{tag}: reference {ref!r} must look like kind:name"]
    kind, name = ref.split(":", 1)
    if kind not in allow:
        return [f"{tag}: {kind!r} references are not allowed here (allowed: {', '.join(sorted(allow))})"]
    if kind == "still" and name not in stills:
        return [f"{tag}: unknown still {name!r}"]
    if kind in ("clip", "lastframe") and name not in clips:
        return [f"{tag}: unknown clip {name!r}"]
    if kind in ("product", "packshot"):
        if not pid:
            return [f"{tag}: product reference but the film names no product"]
        imgs = (brand.products().get(pid) or {}).get("images") or {}
        if name not in imgs:
            return [f"{tag}: product image {name!r} not in brand pack"]
    if kind == "file":
        try:
            safety.safe_join(brand.root, name)
        except safety.UnsafeInput as e:
            return [f"{tag}: {e}"]
    if kind == "color":
        try:
            hex_rgb(name if name.startswith("#") else brand.data.get("palette", {}).get(name, DEFAULT_PALETTE.get(name, name)))
        except ValueError:
            return [f"{tag}: bad colour {name!r}"]
    return []
