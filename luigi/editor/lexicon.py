"""Brand and product names spelled one way only (B6 pilot review, 7 Dec 2026: misspelt names in captions were the most
common reason a cut was not accepted).

Two uses:
- `fix_words` corrects a transcript before anything is made from it: every word sequence that is, or sounds and reads
  close to, a name becomes the name as its brand pack writes it (a known mishearing always; anything else close in
  spelling or sound when it is not an ordinary word of the language). The corrected words carry `name: True`, so
  caption casing leaves them as written.
- `misspelt` reads text that will be on screen (caption pages, titles) and returns each place where a name is written
  another way. The critic fails a cut on it.

The names come from the brand packs (`brands/<id>/names.json`: the project's brand and its parent; when the brief
sets no brand, every pack is read and those the brief points at by its policy, brand or product names are used) and from the brief (offer, products, lead_product and brief.lexicon). The language
(`brief.language`) picks the mishearings and the dictionary of ordinary words (luigi/lang/). Nothing here names a brand
or a product: only how a name is matched.
"""
from __future__ import annotations

import difflib
import re

from .. import brandpack, lang

WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
FUZZY_RATIO = 0.82           # reads close: at least this similar (difflib ratio) to the name, spaces ignored
SOUND_RATIO = 0.6            # sounds close: the same consonant skeleton and at least this similar
MIN_FUZZY_CHARS = 5          # shorter words are only corrected from the list of known mishearings


def _ordinary(code: str) -> frozenset:
    """The language's ordinary words, so a real word is never turned into a name by similarity alone."""
    return lang.dictionary(code)


def _plain(tok: str, code: str | None) -> bool:
    """An ordinary word of the language, plurals included ("years")."""
    o, t = _ordinary(code), tok.lower()
    return t in o or (t.endswith("s") and t[:-1] in o) or (t.endswith("es") and t[:-2] in o)


def _as_name(raw: list[str], i: int, n: int, e: dict, shout: bool) -> bool:
    """Whether the words at i are the name. A name made only of ordinary words ("Silver Dawn"), said as its own
    words, is the name only where it is written as one, with a capital not owed to the start of a sentence: "the
    silver dawn over the hills" is speech, "my silver Dawn" is the name. In a line of capitals that cannot be told:
    speech. A mishearing the pack lists is the name: the pack keeps ordinary word pairs out of its mishearings."""
    if not e.get("common") or [_key(re.sub(r"[^\w']+", "", str(t).lower())) for t in raw[i:i + n]] != e["toks"]:
        return True                                    # a known mishearing in the pack ("black lentel"), or a name with a word of its own
    if shout:
        return False
    for k in range(i, i + n):
        w = re.sub(r"^[^\w]+", "", str(raw[k]))
        starts = k == 0 or bool(re.search(r"[.!?]['\"]?$", str(raw[k - 1]).strip()))
        if w[:1].isupper() and not starts or any(ch.isupper() for ch in w[1:]):
            return True
    return False


def _key(tok: str) -> str:
    t = tok.lower()
    return t[:-2] if t.endswith("'s") else t


def sound(s: str) -> str:
    """A consonant skeleton of a word in Latin script: how it sounds, near enough to tell two spellings of one name
    apart from a different word. Other scripts have no skeleton and are matched by spelling only."""
    s = re.sub(r"[^a-z]", "", s.lower())
    if not s:
        return ""
    s = s.replace("ph", "f").replace("ck", "k").replace("q", "k").replace("x", "ks")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("z", "s")
    s = s.replace("d", "t").replace("b", "p").replace("g", "k").replace("v", "f").replace("w", "f")
    head, rest = s[0], re.sub(r"[aeiouyh]", "", s[1:])
    return head + re.sub(r"(.)\1+", r"\1", rest) if head not in "aeiouyh" else re.sub(r"(.)\1+", r"\1", rest)


def _entry(name: str, heard=(), match: str | None = None, the: bool = False, source: str = "", also=()) -> dict:
    m = match or name
    return {"name": name, "toks": [_key(t) for t in WORD.findall(m.lower())], "write": m.split() if match else name.split(),
            "heard": [[_key(t) for t in WORD.findall(h.lower())] for h in heard], "the": the, "source": source,
            "also": [str(a).split() for a in also if str(a).strip()]}


def _bare(t: str) -> str:
    return re.sub(r"[^\w'-]+$", "", re.sub(r"^[^\w]+", "", re.sub(r"'s$", "", str(t))))


def _official(raw: list[str], i: int, e: dict) -> list[str] | None:
    """The official form of the name (its full product name, say) that the text at i is written as, if any."""
    for f in sorted(e["also"], key=len, reverse=True):
        got = [_bare(t) for t in raw[i:i + len(f)]]
        if len(got) == len(f) and (got == f or [g.casefold() for g in got] == [x.casefold() for x in f]):
            return f
    return None


def _case_only(written: list[str], want: list[str]) -> bool:
    """A difference of case only, written the ordinary way (each word capitalised: "Name Pro" for "Name PRO"). A
    name whose own casing is unusual ("xNAME": a word that does not start with a capital) is never matched this way."""
    if [w.casefold() for w in written] != [x.casefold() for x in want] or not all(x[:1].isupper() for x in want):
        return False
    return all(w[:1].isupper() and (w[1:].islower() or w == x or not w[1:].isalpha()) for w, x in zip(written, want, strict=True))


def _caps(ws: list[str]) -> bool:
    """Whether the words are set in capitals (a shouted line, a title in caps): a name in them is checked without case."""
    letters = "".join(ch for w in ws for ch in w if ch.isalpha())
    return len(letters) > 1 and letters.isupper()


def _heard(e: dict, code: str) -> list[str]:
    h = e.get("heard") or {}
    return list(h) if isinstance(h, list) else list(h.get(code) or [])


def _also(e: dict, products: list[dict]) -> list[str]:
    """The official forms of a name: the pack's own `also`, and every product whose full name starts with it."""
    toks = [_key(t) for t in WORD.findall(str(e.get("match") or e["name"]).lower())]
    out = [str(a) for a in e.get("also") or []]
    for p in products:
        n = str(p.get("name") or "")
        pt = [_key(t) for t in WORD.findall(n.lower())]
        if len(pt) > len(toks) and pt[:len(toks)] == toks:
            out.append(n)
    return out


def _ctx(brief: dict | None) -> tuple[str | None, str]:
    b = brief or {}
    return b.get("brand"), lang.code_of(b)


def names_from_brief(brief: dict | None) -> list[str]:
    """Distinctive words of the product names the brief gives (the language's generic product words such as "lotion"
    are left out: only the name is one spelling only). An offer lists products with commas, "+", "/", "&" or the
    language's "and"; a joiner splits a name only when every part is a name of its own, so "Johnson and Johnson Baby
    Oil" and "Zentaro Day and Night Cream" stay whole. brief.lexicon entries are names already and are never split."""
    b = brief or {}
    code = lang.code_of(b)
    generic = {w.lower() for w in lang.words(code, "product_words")}
    ordinary = _ordinary(code)
    out = []

    def name(part: str) -> str | None:                 # generic words go from the ends; inside a name they stay ("Johnson and Johnson")
        ws = part.split()
        cut = lambda w: w.lower().strip(".") in generic or len(w) <= 2  # noqa: E731
        while ws and cut(ws[0]):
            ws = ws[1:]
        while ws and cut(ws[-1]):
            ws = ws[:-1]
        if not ws:
            return None
        if any(not cut(w) and w.lower() not in ordinary for w in ws):
            return " ".join(ws)
        titled = [w for w in ws if not cut(w)]
        return " ".join(ws) if len(titled) >= 2 and all(w[:1].isupper() for w in titled) else None   # ordinary words written as a name ("Silver Dawn")
    lists = r"\s*(?:,|\+|/)\s*"
    joins = r"\s*(?:" + "|".join(["&", *(rf"\b{re.escape(w)}\b" for w in lang.words(code, "list_and"))]) + r")\s*"
    for v in [b.get("offer"), b.get("lead_product"), *(b.get("products") or [])]:
        for piece in re.split(lists, str(v or "")):
            parts = [x for x in re.split(joins, piece, flags=re.I) if x.strip()]
            names = [name(x) for x in parts]
            # "A and B" is two products when each part is a name of its own and none is one word repeated in another
            # ("Johnson and Johnson Baby Oil" is one name)
            single = [x.strip().lower() for x in parts if len(x.split()) == 1]
            repeated = any(w in y.lower().split() for w in single for y in parts if y.strip().lower() != w)
            if len(parts) > 1 and all(names) and not repeated:
                out += [n for n in dict.fromkeys(names) if n not in out]
            elif name(piece) and name(piece) not in out:
                out.append(name(piece))
    out += [n for n in (name(str(x or "")) for x in b.get("lexicon") or []) if n]
    return out


def _brief_packs(brief: dict | None, root) -> list[str]:
    """The packs a brief with no brand points at: every pack is read, and one counts when the brief's policy is its id
    or the brief names its brand or one of its products (an offer of two sister brands' products points at both)."""
    b = brief or {}
    text = " ".join(str(x or "") for x in [b.get("offer"), b.get("lead_product"), b.get("text"), *(b.get("products") or [])])
    flat = lambda x: " " + re.sub(r"[^\w]+", " ", str(x).lower()).strip() + " "  # noqa: E731
    low = flat(text)
    out = []
    for bid in brandpack.ids(root):
        p = brandpack.pack(bid, root) or {}
        own = [str((p.get("brand") or {}).get("name") or "")] + [str(e.get("name") or "") for e in (p.get("names") or {}).get("names") or []]
        named = any(n.strip() and flat(n) in low for n in own)
        if str(b.get("policy") or "").lower() == bid or named or brandpack.product(bid, text, root):
            out.append(bid)
    return out


def _pack_names(brand: str | None, brief: dict | None, root) -> tuple[list[dict], list[dict]]:
    """(names, products) of the brand and its parent. With no brand, those of every pack the brief points at (see
    _brief_packs) and their parents, so a brief that names only its products still has their spelling checked; a brief
    that points at no pack gets no pack's names (another company's names would turn ordinary words into them)."""
    if brand:
        return brandpack.names(brand, root), brandpack.products(brand, root)
    names, prods, seen = [], [], set()
    for bid in _brief_packs(brief, root):
        for e in brandpack.names(bid, root):
            k = (e.get("brand"), e["name"])
            if k not in seen:
                seen.add(k)
                names.append(e)
        prods += [p for p in brandpack.products(bid, root) if p not in prods]
    return names, prods


def _parts(name: str, code: str) -> list[str]:
    """The distinctive single words of a brief's name of several words ("Zentaro" of "Zentaro Rosa"): a caption that
    says only part of the name is still checked for it."""
    ordinary, generic = _ordinary(code), {w.lower() for w in lang.words(code, "product_words")}
    ws = name.split()
    if len(ws) < 2:
        return []
    return [w for w in ws if len(w) >= MIN_FUZZY_CHARS and w.lower() not in ordinary and not _plain(w, code) and w.lower() not in generic]


def entries(brief: dict | None = None) -> list[dict]:
    """The names for a project: its brand packs' (with no brand, the packs the brief points at), then the brief's own,
    whole and by their distinctive words (a brief's name that is already listed adds nothing)."""
    want, code = _ctx(brief)
    root = (brief or {}).get("brands_root")
    brand = brandpack.find(want, root) if want else None     # by id or by its name as written
    pnames, prods = _pack_names(brand, brief, root)
    base = [_entry(e["name"], _heard(e, code), e.get("match"), bool(e.get("the")), f"brand:{e.get('brand')}", _also(e, prods))
            for e in pnames]
    have = {tuple(e["toks"]) for e in base}
    extra = []
    for whole in names_from_brief(brief):
        for n in [whole, *_parts(whole, code)]:
            e = _entry(n, source="brief")
            if tuple(e["toks"]) not in have and not any(set(e["toks"]) <= set(x["toks"]) for x in base):
                extra.append(e)
                have.add(tuple(e["toks"]))
    out = sorted([*base, *extra], key=lambda e: -len(e["toks"]))
    for e in out:
        e["lang"] = code
        e["common"] = all(_plain(t, code) for t in e["toks"])
    return out


def _close(heard: list[str], e: dict) -> bool:
    """Whether these tokens are the name: one of its known mishearings, or close to it in spelling or in sound when the
    tokens are not ordinary English words."""
    if heard == e["toks"] or heard in e["heard"]:
        return True
    if len(heard) != len(e["toks"]):                  # by similarity only word for word: never swallow a neighbour
        return False
    a, b = "".join(heard), "".join(e["toks"])
    if len(a) < MIN_FUZZY_CHARS or a[:1] != b[:1] and sound(a)[:1] != sound(b)[:1]:
        return False
    if not lang.get(e.get("lang")).get("fuzzy_names"):
        return False                                  # a language with no dictionary: known mishearings only
    eng = _ordinary(e.get("lang"))
    if all(t in eng for t in heard) and heard not in e["heard"]:
        return False
    for x, y in zip(heard, e["toks"], strict=True):   # word by word as well as in all: a store address is not the brand name
        if x != y and difflib.SequenceMatcher(None, x, y).ratio() < SOUND_RATIO and sound(x) != sound(y):
            return False
    r = difflib.SequenceMatcher(None, a, b).ratio()
    return r >= FUZZY_RATIO or (r >= SOUND_RATIO and sound(a) == sound(b))


def _span(toks: list[str], i: int, ents: list[dict]) -> tuple[int, dict] | None:
    """The name that starts at token i, and how many tokens it takes."""
    for e in ents:
        for n in sorted({len(e["toks"]), *(len(h) for h in e["heard"])}, reverse=True):
            if i + n <= len(toks) and _close(toks[i:i + n], e):
                return n, e
    return None


def fix_words(words: list[dict], brief: dict | None = None) -> list[dict]:
    """The transcript with every name written as the lexicon writes it. A name heard as several words, or written as
    several words where fewer were heard, takes the time of the words it replaces, shared evenly."""
    ents = entries(brief)
    toks = [_key(re.sub(r"[^\w']+", "", str(w.get("word", "")))) for w in words]
    shout = _caps([str(w.get("word", "")) for w in words])
    out, i = [], 0
    while i < len(words):
        hit = _span(toks, i, ents) if toks[i] else None
        if hit is not None and not _as_name([str(w.get("word", "")) for w in words], i, hit[0], hit[1], shout):
            hit = None
        if hit is None:
            out.append(dict(words[i]))
            i += 1
            continue
        n, e = hit
        f = _official([str(w.get("word", "")) for w in words], i, e)
        if f is not None:                             # its official full name: written that way, word for word
            n = len(f)
        src = words[i:i + n]
        new = list(f) if f is not None else list(e["write"])
        if shout:
            new = [w.upper() for w in new]            # a line in capitals keeps its capitals
        tail = re.search(r"[^\w']+$", str(src[-1].get("word", "")).strip())
        poss = "'s" if toks[i + n - 1].endswith("'s") or str(src[-1].get("word", "")).rstrip(".,!?;:").endswith("'s") else ""
        a, b = float(src[0]["start"]), float(src[-1]["end"])
        art = e["name"].split()[0] if e["the"] and len(e["name"].split()) > len(e["write"]) else None   # the name's own first word ("The")
        if art and out and _key(str(out[-1].get("word", ""))) == art.lower():
            out[-1] = dict(out[-1], word=art + str(out[-1]["word"]).strip()[len(art):], name=True)
        heard = " ".join(str(w.get("word", "")).strip() for w in src)
        if len(new) == n:
            parts = [dict(w) for w in src]
        else:
            step = (b - a) / len(new)
            parts = [{**{k: v for k, v in src[0].items() if k not in ("word", "start", "end")}, "start": round(a + k * step, 3), "end": round(a + (k + 1) * step, 3)}
                     for k in range(len(new))]
        for k, w in enumerate(new):
            parts[k]["word"] = w + (poss + (tail.group(0) if tail else "") if k == len(new) - 1 else "")
            parts[k]["name"] = True
            if " ".join(new) != heard.strip(".,!?;: "):
                parts[k]["heard"] = heard
        out += parts
        i += n
    return out


def misspelt(text: str, brief: dict | None = None) -> list[dict]:
    """Each place in on-screen text where a name is written another way: [{written, name}]."""
    ents = entries(brief)
    raw = re.findall(r"\S+", str(text))
    toks = [_key(re.sub(r"[^\w']+", "", t.lower())) for t in raw]
    shout = _caps(raw)                                 # a line set in capitals: names in it are checked without case
    out, i = [], 0
    while i < len(raw):
        hit = _span(toks, i, ents) if toks[i] else None
        if hit is not None and not _as_name(raw, i, hit[0], hit[1], shout):
            hit = None
        if hit is None:
            i += 1
            continue
        n, e = hit
        f = _official(raw, i, e)
        if f is not None:                             # its official full name: as written, in a line of capitals, or else reported whole
            got = [_bare(t) for t in raw[i:i + len(f)]]
            if not (got == f or shout or _case_only(got, f)):
                out.append({"written": " ".join(got), "name": " ".join(f)})
            i += len(f)
            continue
        got = [_bare(t) for t in raw[i:i + n]]
        written, want = " ".join(got), " ".join(e["write"])
        if written != want and not (shout and written.casefold() == want.casefold()) and not (len(got) == len(e["write"]) and _case_only(got, e["write"])):
            out.append({"written": written, "name": want})
        i += n
    return out


def fix_text(text: str, brief: dict | None = None) -> str:
    """The text with every name written as the lexicon writes it (for a repair of a title or a caption page)."""
    words = [{"word": t, "start": 0.0, "end": 0.0} for t in re.findall(r"\S+", str(text))]
    return " ".join(str(w["word"]) for w in fix_words(words, brief))
