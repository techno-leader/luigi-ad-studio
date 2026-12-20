"""The brand guide a cut is checked against (B6 pilot review, 7 Dec 2026): the claims the brand makes and does not
make, what each product may be said to be, and the store address per market. Nothing here is about what is sold out or bundled where (Ravindra, 8 Dec 2026);
scarcity wording is covered by the claims rules only, as an allowed or forbidden claim.

It is data the brand team owns, read from the project's brand pack (brands/<id>/claims.json, products.json,
markets.json; see luigi/brandpack.py), plus an optional `guide` in a workspace policy file. Nothing here names a brand,
a product, a market or a claim. The guidance documents behind the packs say what may be claimed; the check flags a
line that goes beyond or against them and never asks for their wording on screen.

- A rule applies to a line when one of its patterns for the brief's language matches and, if it names products, one
  of them is in the cut or the brief; `markets` limits it to those markets.
- A fact rule ("100% natural", "vegan") applies to the product the cut is about: true where its claims sheet says so,
  a stop where it says not, a watch where the sheet gives no answer or the answer differs by market and the brief names
  no market.
- A country with no market entry of its own is served by the brand's "global" market when it has one.
- A store address on screen (one of the brand's store domains, or a domain carrying the brand's name; not any web
  address, so a social handle is left alone) must be the brief's market's `public_url`. With no market in the brief,
  or no address on file for it, the address is shown in yellow for the person rather than guessed. The brief's market
  may be written as a code or a country name ("GB", "United Kingdom": uk).

Severity `watch` shows the line in yellow for a person to decide; `stop` fails it.
"""
from __future__ import annotations

import re

from .. import brandpack, lang

URL = re.compile(r"\b(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+[a-z]{2,}(?:\.[a-z]{2})?)\b(?:/\S*)?", re.I)


def of(policy: dict | None, brief: dict | None = None) -> dict:
    """The guide for a cut: the workspace policy's own `guide`, with the brand pack's claims, products and markets."""
    pol = policy or {}
    g = dict(pol.get("guide") or {}) if isinstance(pol.get("guide"), dict) else {}
    root = pol.get("brands_root") or (brief or {}).get("brands_root")
    want = pol.get("brand") or (brief or {}).get("brand")
    brand = brandpack.find(want, root) if want else None
    if brand:
        c = brandpack.claims(brand, root)
        g.update(brand=brand, rules=[*(g.get("rules") or []), *c["rules"]], facts=[*(g.get("facts") or []), *c["facts"]],
                 products=brandpack.products(brand, root), markets={**brandpack.markets(brand, root), **(g.get("markets") or {})},
                 sources=c["sources"],
                 brand_keys=[x for p in brandpack.family(brand, root) for x in (p["id"], (p.get("brand") or {}).get("name"))
                             if x])
    keys = ("rules", "facts", "markets", "store_urls")
    return g if any(g.get(k) for k in keys) else {}


def _patterns(rule: dict, code: str) -> list[str]:
    m = rule.get("match")
    if isinstance(m, str):                             # a single pattern, written for the workspace's own language
        return [m]
    if isinstance(m, dict):
        return [str(x) for x in (m.get(code) or [])]
    return []


def _says(text: str, rule: dict, code: str) -> bool:
    for pat in _patterns(rule, code):
        try:
            if re.search(pat, text, re.I):
                return True
        except re.error:
            continue
    return False


def _about(b: dict, products_in_cut: list[str] | None, text: str) -> str:
    return " ".join([str(b.get("offer") or ""), str(b.get("lead_product") or ""), *map(str, b.get("products") or []), *(products_in_cut or []),
                     str(text)]).lower()


def _product(g: dict, about: str) -> dict | None:
    low = " " + re.sub(r"[\s,.]+", " ", about) + " "
    best = None
    for e in g.get("products") or []:
        n = re.sub(r"\s+", " ", str(e.get("name") or "").lower()).strip()
        if n and f" {n} " in low and (best is None or len(n) > best[0]):
            best = (len(n), e)
    if best is None:                                   # the brief may give the product by its first words only
        for e in g.get("products") or []:
            n = str(e.get("name") or "").lower().split()
            if len(n) >= 2 and f" {' '.join(n[:2])} " in low:
                return e
    return best[1] if best else None


def market_key(markets: dict, code: str) -> str:
    """The market entry for a brief's market: its own, else the brand's "global" store (a brand that sells one store
    everywhere), else none."""
    if not code:
        return ""
    return code if code in markets else ("global" if "global" in markets else "")


def _domain(u: str) -> str:
    u = re.sub(r"^(?:https?://)?(?:www\.)?", "", str(u or "").strip().lower())
    return u.split("/")[0]


SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "ne", "or"}   # endings such as co.uk, com.au: part of the suffix


def _name(dom: str) -> str:
    """A domain's registrable name, without subdomains or ending: theshop for sg.theshop.com and for theshop.co.uk."""
    labels = [x for x in dom.split(".") if x]
    if len(labels) < 2:
        return ""
    cut = 2 if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2 else 1
    return labels[-cut - 1]


def _store_like(dom: str, g: dict) -> bool:
    """Whether a domain on screen is a store address of the brand (then it must be the market's own). It is when it is
    one of its stores' domains; when its registrable name is a store's (theshop.ca for theshop.eu, jp.theshop.com,
    the India store's short name too); or when a store's full domain, a store's name of four letters or more, or a brand
    name sits anywhere in it (theshop.com.evil.io). A subdomain label alone never counts: sg.gov is not sg.theshop.com."""
    public, shops = set(), set()
    for m in (g.get("markets") or {}).values():
        public.add(_domain(m.get("public_url") or ""))
        public |= {_domain(u) for u in m.get("also_urls") or []}
        shops |= {_domain(st.get("shop_domain") or "") for st in m.get("stores") or []}
    public |= {_domain(u) for u in (g.get("store_urls") or {}).values()}
    public.discard("")
    shops.discard("")
    if dom in public | shops:
        return True
    names = {_name(k) for k in public} - {""}
    if _name(dom) in names:                            # the pack's own store names, however short
        return True
    labels = [x for x in dom.split(".") if x]
    if any(f".{k}." in f".{dom}." for k in public):    # a store's whole domain inside another one
        return True
    if any(x in names and len(x) >= 4 for x in labels):
        return True
    keys = {re.sub(r"[^a-z0-9]", "", str(k).lower()) for k in g.get("brand_keys") or []}
    flat = [re.sub(r"[^a-z0-9]", "", x) for x in labels[:-1] or labels]
    return any(k and len(k) >= 4 and k in f for k in keys for f in flat)


def findings(text: str, policy: dict | None, brief: dict | None, products_in_cut: list[str] | None = None) -> list[dict]:
    """Each place the text goes against the brand guide: [{rule, severity, why}]."""
    b = brief or {}
    g = of(policy, b)
    if not g or not str(text).strip():
        return []
    code = lang.code_of(b)
    market = brandpack.market_code(b.get("market"))
    about = _about(b, products_in_cut, text)
    out = []
    for r in g.get("rules") or []:
        if not _says(str(text), r, code):
            continue
        prods = [str(p).lower() for p in r.get("products") or []]
        if prods and not any(p in about for p in prods):
            continue
        mk = [str(x).lower() for x in r.get("markets") or []]
        if mk and market and market not in mk:
            continue
        sev = "stop" if r.get("severity") == "stop" else "watch"
        why = str(r.get("why") or "the brand guide does not allow this line")
        if mk and not market:
            sev, why = "watch", f"{why} (in {', '.join(m.upper() for m in mk)}; the brief names no market)"
        out.append({"rule": str(r.get("id") or "rule"), "severity": sev, "why": why})
    prod = _product(g, about) if g.get("facts") else None
    for f in g.get("facts") or []:
        if not _says(str(text), f, code):
            continue
        rid, name = str(f.get("id") or f.get("fact")), (prod or {}).get("name", "")
        if prod is None:
            out.append({"rule": rid, "severity": "watch", "why": f"{f.get('why')}; the cut's product is not in the claims sheet, so a person checks it"})
            continue
        fact = (prod.get("facts") or {}).get(str(f.get("fact"))) or {}
        per = fact.get("markets") or {}
        val = per.get(market) if market and per else fact.get("value")
        if per and not market:
            out.append({"rule": rid, "severity": "watch", "why": f"{name}: the claims sheet answers this per market ({fact.get('source_text', '').strip()}), and the brief names no market"})
        elif val == "no":
            out.append({"rule": rid, "severity": "stop" if f.get("severity") == "stop" else "watch", "why": f"{name}: {f.get('why')}; its claims sheet says no"})
        elif val != "yes":
            out.append({"rule": rid, "severity": "watch", "why": f"{name}: the claims sheet gives no clear answer ({fact.get('source_text', 'nothing on file')})"})
    markets = g.get("markets") or {}
    legacy = g.get("store_urls") or {}
    mkey = market_key(markets, market) or market    # the store that serves the market (a country with no store of its own: global)
    for m in URL.finditer(str(text).replace(" .", ".")):
        dom = _domain(m.group(1))
        if not _store_like(dom, g):
            continue                                   # not the brand's store (a social handle, a source): not checked here
        if not market:
            if markets or legacy:
                out.append({"rule": "store_url", "severity": "watch", "why": f"{dom} on screen, and the brief names no market to check the address against"})
            continue
        want = _domain((markets.get(mkey) or {}).get("public_url") or legacy.get(market) or "")
        also = {_domain(u) for u in (markets.get(mkey) or {}).get("also_urls") or []}
        if not want:
            out.append({"rule": "store_url", "severity": "watch", "why": f"{dom} on screen; no store address is on file for {market.upper()}"})
        elif dom != want and dom not in also:
            out.append({"rule": "store_url", "severity": "stop", "why": f"the store address for {market.upper()} is {want}, not {dom}"})
    return out


def market_note(policy: dict | None, brief: dict | None) -> str | None:
    """Why the market-only checks did not run, when they could not: the brief names no market, or the market has no
    entry in the brand pack."""
    b = brief or {}
    g = of(policy, b)
    markets = g.get("markets") or {}
    if not markets:
        return None
    m = brandpack.market_code(b.get("market"))
    if not m:
        return "The brief names no market, so the store address and what is sold where were not checked"
    if not market_key(markets, m):
        return f"The brand pack has no market {m.upper()} (it has {', '.join(sorted(markets)).upper()}), so the store address and availability were not checked"
    return None
