"""Turn a brand's source documents into brand pack data (brands/<id>/...), keeping a pointer to each source.

    python scripts/brand_ingest.py products --brand <id> --xlsx "<claims workbook>.xlsx" [--sheet "Product Level Claims"]
    python scripts/brand_ingest.py stores --csv <store registry export>.csv

products: reads the sheet whose header row has a "Product Name" column and writes brands/<id>/products.json: each
product's sizes, its facts (100% natural, natural origin index, vegan), usage, and the marketing claims it may and may
not make, word for word. Columns are found by their header words, not by position or brand. A fact that differs by
country ("US: Y / Canada: N") is kept per market. The workbook is read as data only.

stores: reads a store registry export (store_id, store_name, shopify_domain, billing_country, currency) and writes
brands/<id>/markets.json for every brand whose brand.json `store_match` matches the store's name. The market id is the
brand's `store_markets` mapping of the store id, else the store id. The public address is left empty: the registry has
only the shop platform's own domain.

The xlsx reader is zip + XML (defusedxml, in the dev environment; the script is a tool, not part of the runtime).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

from defusedxml import ElementTree as ET  # the workbook is someone else's file: no entity expansion

ROOT = Path(__file__).resolve().parent.parent
BRANDS = ROOT / "brands"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}

COLUMNS = {                                   # header words -> field (the first header that contains the words)
    "name": ["product name"], "range": ["range"], "category": ["product category"], "sizes": ["sku size"],
    "natural_100": ["100% natural"], "natural_origin": ["noi"], "vegan": ["vegan"], "usage": ["usage instruction"],
    "lasts": ["how long"], "can": ["marketing claims that can be made"], "cannot": ["cannot be made", "key watchouts"],
    "attributes": ["attributes that can be claimed"], "powered_by": ["powered by"],
}


def sheets(path: Path):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    for s in wb.find("m:sheets", NS):
        tgt = rels[s.get(f"{{{NS['r']}}}id")].lstrip("/")
        tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
        rows = []
        for row in ET.fromstring(z.read(tgt)).iter(f"{{{NS['m']}}}row"):
            vals = {}
            for c in row.findall("m:c", NS):
                col = re.match(r"[A-Z]+", c.get("r")).group(0)
                v, t = c.find("m:v", NS), c.get("t")
                if t == "s" and v is not None:
                    vals[col] = ss[int(v.text)]
                elif t == "inlineStr":
                    vals[col] = "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
                else:
                    vals[col] = v.text if v is not None and v.text is not None else ""
            rows.append(vals)
        yield s.get("name"), rows


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def countries() -> dict[str, str]:
    d = json.loads((BRANDS / "_common" / "countries.json").read_text(encoding="utf-8"))["countries"]
    return {alias.lower(): code for code, aliases in d.items() for alias in [code, *aliases]}


def yes_no(v: str) -> str | None:
    s = str(v or "").strip().lower()
    if not s or s in ("-", "na", "n/a"):
        return None
    head = re.split(r"[\s(]", s, maxsplit=1)[0].strip(".:")
    return "yes" if head in ("yes", "y") else "no" if head in ("no", "n") else None


def fact(v: str) -> dict:
    """A yes/no fact, per market when the cell lists countries ("US: Y / Canada: N"); the cell's own words kept."""
    raw = str(v or "").strip()
    out: dict = {"value": yes_no(raw), "source_text": raw} if raw else {"value": None}
    per = {}
    cmap = countries()
    for m in re.finditer(r"([A-Za-z][A-Za-z .]+?)\s*:\s*(yes|no|y|n)\b", raw, re.I):
        code = cmap.get(m.group(1).strip().lower())
        if code:
            per[code] = yes_no(m.group(2))
    if per:
        out["markets"] = per
        out["value"] = None if len(set(per.values())) > 1 else next(iter(per.values()))
    return out


def origin(v: str) -> dict:
    raw = str(v or "").strip()
    try:
        x = float(raw)
        return {"value": round(x if x <= 1 else x / 100, 4), "source_text": raw}
    except ValueError:
        m = re.match(r"(\d+(?:\.\d+)?)\s*%\s*(\+)?", raw)
        return {"value": float(m.group(1)) / 100, "at_least": bool(m.group(2)), "source_text": raw} if m else {"value": None, "source_text": raw}


def lines(v: str) -> list[str]:
    return [re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", x).strip() for x in str(v or "").splitlines() if x.strip(" -•*") and x.strip() not in ("-", "NA")]


def products(args) -> int:
    src = Path(args.xlsx).expanduser()
    want = args.sheet
    for name, rows in sheets(src):
        if want and name.strip() != want.strip():
            continue
        head_i = next((i for i, r in enumerate(rows) if any(str(v).strip().lower() == "product name" for v in r.values())), None)
        if head_i is None:
            continue
        head = {col: str(v).strip().lower() for col, v in rows[head_i].items() if str(v).strip()}
        cols = {}
        for field, keys in COLUMNS.items():
            col = next((c for c, h in head.items() for k in keys if k in h), None)
            if col:
                cols[field] = col
        out = []
        for i, r in enumerate(rows[head_i + 1:], start=head_i + 2):
            nm = re.sub(r"\s+", " ", str(r.get(cols["name"], ""))).strip()
            nm = re.sub(r"\s*\((?:with|for all other)[^)]*\)$", "", nm)
            if not nm:
                continue
            e = {"name": nm, "source_row": i}
            for f in ("range", "category"):
                if cols.get(f) and str(r.get(cols[f], "")).strip():
                    e[f] = str(r[cols[f]]).strip()
            if cols.get("sizes"):
                e["sizes"] = [x.strip() for x in str(r.get(cols["sizes"], "")).splitlines() if x.strip()]
            facts = {}
            for f in ("natural_100", "vegan"):
                if cols.get(f):
                    facts[f] = fact(r.get(cols[f], ""))
            if cols.get("natural_origin"):
                facts["natural_origin"] = origin(r.get(cols["natural_origin"], ""))
            e["facts"] = facts
            for f in ("usage", "lasts"):
                if cols.get(f) and str(r.get(cols[f], "")).strip():
                    e[f] = str(r[cols[f]]).strip()
            for f in ("can", "cannot", "attributes", "powered_by"):
                if cols.get(f):
                    e[f] = lines(r.get(cols[f], ""))
            prev = next((p for p in out if p["name"] == nm), None)
            if prev:                                   # the same product on two rows (one with study numbers): keep the fuller facts
                for k, v in e.items():
                    if v and not prev.get(k):
                        prev[k] = v
                continue
            out.append(e)
        dest = BRANDS / args.brand / "products.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        doc = {"_about": "Made by scripts/brand_ingest.py from the source below; do not edit by hand, edit the source and ingest again. "
                         "These are guideline facts (what may be claimed), not copy to put on screen.",
               "source": {"file": src.name, "sheet": name, "sha256": sha(src), "ingested": dt.date.today().isoformat()},
               "products": out}
        dest.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{dest.relative_to(ROOT)}: {len(out)} products from {src.name} / {name}")
        return 0
    print(f"no sheet with a Product Name header in {src}", file=sys.stderr)
    return 1


def stores(args) -> int:
    src = Path(args.csv).expanduser()
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    brands = {}
    for d in sorted(BRANDS.iterdir()):
        f = d / "brand.json"
        if f.is_file():
            b = json.loads(f.read_text(encoding="utf-8"))
            if b.get("store_match"):
                brands[d.name] = b
    got: dict[str, dict] = {}
    for r in rows:
        hits = [(bid, b) for bid, b in brands.items() if re.search(b["store_match"], r["store_name"])]
        if not hits:
            print(f"no brand for store {r['store_id']} ({r['store_name']})", file=sys.stderr)
            continue
        bid, b = max(hits, key=lambda h: len(h[1]["store_match"]))
        mid = (b.get("store_markets") or {}).get(r["store_id"], r["store_id"]).lower()
        prev = json.loads((BRANDS / bid / "markets.json").read_text(encoding="utf-8")).get("markets", {}) if (BRANDS / bid / "markets.json").is_file() else {}
        keep = {k: v for k, v in (prev.get(mid) or {}).items() if k not in ("stores",)}
        m = got.setdefault(bid, {}).setdefault(mid, {"public_url": "", "languages": [], **keep, "stores": []})
        m["stores"].append({"store_id": r["store_id"], "name": r["store_name"], "shop_domain": r["shopify_domain"],
                            "billing_country": r["billing_country"], "currency": r["currency"]})
    for bid, mk in got.items():
        dest = BRANDS / bid / "markets.json"
        doc = {"_about": "Made by scripts/brand_ingest.py stores from the store registry export below, then filled in by hand: public_url (the "
                         "address shown on screen; empty where not known yet), languages. A new ingest keeps the hand-filled "
                         "fields and replaces the stores. billing_country is the billing entity, not the market.",
               "source": {"file": src.name, "sha256": sha(src), "ingested": dt.date.today().isoformat()},
               "markets": dict(sorted(mk.items()))}
        dest.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{dest.relative_to(ROOT)}: {len(mk)} markets")
    return 0


def sites(args) -> int:
    """The public store address of each market, from a CSV of store_id,public_domain (Ravindra, 8 Dec 2026: the domain
    only, never a sales page path). The first store of a market gives its public_url; another store's domain is kept
    in also_urls. A store with no domain leaves the market's address empty (shown in yellow)."""
    src = Path(args.csv).expanduser()
    want = {}
    for r in csv.DictReader(src.open(encoding="utf-8")):
        dom = re.sub(r"^(?:https?://)?(?:www\.)?", "", (r.get("public_domain") or "").strip().lower())
        if "/" in dom.rstrip("/"):
            raise SystemExit(f"{r['store_id']}: {dom} is a page, not a domain (the domain only)")
        want[r["store_id"].strip()] = dom.rstrip("/")
    for d in sorted(BRANDS.iterdir()):
        f = d / "markets.json"
        if not f.is_file():
            continue
        doc = json.loads(f.read_text(encoding="utf-8"))
        n = 0
        for m in doc.get("markets", {}).values():
            doms = [want[st["store_id"]] for st in m.get("stores") or [] if want.get(st["store_id"])]
            if any(st["store_id"] in want for st in m.get("stores") or []):
                m["public_url"] = doms[0] if doms else ""
                m["also_urls"] = doms[1:]
                if not m["also_urls"]:
                    m.pop("also_urls")
                n += bool(doms)
        doc["sites_source"] = {"file": src.name, "sha256": sha(src), "ingested": dt.date.today().isoformat(),
                               "rule": "domain only, never a sales page link (Ravindra, 8 Dec 2026)"}
        f.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{f.relative_to(ROOT)}: {n} markets with a store address")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("products")
    p.add_argument("--brand", required=True)
    p.add_argument("--xlsx", required=True)
    p.add_argument("--sheet", default="Product Level Claims")
    s = sub.add_parser("stores")
    s.add_argument("--csv", required=True)
    w = sub.add_parser("sites")
    w.add_argument("--csv", required=True)
    a = ap.parse_args(argv)
    return {"products": products, "stores": stores, "sites": sites}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
