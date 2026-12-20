"""Guard: no brand, product or market specifics in Luigi's code (Ravindra, 7 Dec 2026: brand things "should not be hard
coded into the app code"). They live in brand packs (brands/<id>/) and language data (luigi/lang/).

The names checked are read from the brand packs themselves, so a new pack extends the guard: every brand id, the
distinctive words of brand and product names (4 letters or more, not an ordinary English word), every multi-word name
and product name as a phrase ("Black Lentil", a product's first two words), and the stores' domains. A hit is one of them
in a code or data file of the luigi package. DATA_KNOWN lists the package data files that still hold brand data, each
with its reason (docs/BRAND_DATA_AUDIT.md); the word lists in luigi/lang are not read. Claim wording is not checked:
claim patterns are ordinary language ("100% natural") that code may rightly contain. Scripts under scripts/ are the
gate harnesses of past rounds, each written for a named job: they are scanned as a report (SCRIPTS_REPORTED, listed in
docs/BRAND_DATA_AUDIT.md), and a new script that names a brand fails until it is listed there too.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = (".py", ".js", ".mjs", ".ts", ".html", ".css", ".glsl", ".frag", ".vert", ".sh", ".json")
SCANNED = ("luigi",)
SKIP = ("luigi/lang",)
DATA_KNOWN = {
    "luigi/edit/golden.json": "source paths of the regression clips (fixture data)",
    "luigi/edit/licences.json": "the licence register: who owns each asset",
}


# gate and demo harnesses of past rounds that name a brand or product (records of those jobs, not engine code); a new
# script that names one fails test_scripts_are_reported until it is added here and to the audit
SCRIPTS_REPORTED = {
    "scripts/b2_qualify.py", "scripts/b4_acceptance.py", "scripts/b4_plan_review.html", "scripts/b5_demo.py",
    "scripts/b5_plan_review.html", "scripts/b5_review_src/mocks.js", "scripts/b6_demo.py", "scripts/b6_seed_runs.py",
    "scripts/p5_gate.py", "scripts/p6_catalogue.py", "scripts/p7_gate.py", "scripts/p82_gate.py", "scripts/p82_review_page.py",
    "scripts/p84_gate.py", "scripts/p84_review_page.html", "scripts/p84_review_page.py", "scripts/p8_3_footage.py",
    "scripts/p8_3_gate.py", "scripts/p8_3_gate_r2.py", "scripts/p8_3_gate_r3.py", "scripts/p8_3_gate_r4.py",
    "scripts/p8_3_review_page.py", "scripts/p8_gate.py", "scripts/p8_review_page.html", "scripts/p9_gate.py",
    "scripts/p9_plates.py", "scripts/p9_report.py",
}


def _terms() -> set[str]:
    """Distinctive words of every brand and product name in the packs (not ordinary words such as "body" or "oil"),
    every brand id, and the brands' store domains. A product's name is represented by its first word (its own name:
    "Teranya" of "Teranya Pure Black Seed Potent Hair Potion"); the rest are ordinary words."""
    from luigi import lang

    words = lang.dictionary("en") | set(lang.words("en", "product_words"))

    def ordinary(w: str) -> bool:
        w = w.lower()
        return len(w) < 4 or w in words or (w.endswith("s") and w[:-1] in words) or (w.endswith(("es", "ed")) and w[:-2] in words)
    out: set[str] = set()
    for d in (ROOT / "brands").iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        out.add(d.name.lower())
        names = []
        p = d / "names.json"
        if p.is_file():
            names += [e.get("name", "") for e in json.loads(p.read_text(encoding="utf-8")).get("names", [])]
        b = d / "brand.json"
        if b.is_file():
            names.append(json.loads(b.read_text(encoding="utf-8")).get("name", ""))
        p = d / "products.json"
        if p.is_file():
            for e in json.loads(p.read_text(encoding="utf-8")).get("products", []):
                ws = re.findall(r"[A-Za-z]+", e.get("name", ""))
                names.append(ws[0] if ws else "")
                if len(ws) >= 2:
                    out.add(" ".join(ws[:2]).lower())          # "Silver Days", "Shade Fade": two ordinary words, one name
        for n in names:
            ws = re.findall(r"[A-Za-z]+", n)
            if len(ws) >= 2:
                out.add(" ".join(w.lower() for w in ws))
            for w in ws:
                if not ordinary(w) or w.lower() in ("botanica",):
                    out.add(w.lower())
        p = d / "markets.json"
        if p.is_file():
            for m in json.loads(p.read_text(encoding="utf-8")).get("markets", {}).values():
                for u in [m.get("public_url"), *(st.get("shop_domain") for st in m.get("stores") or [])]:
                    u = str(u or "").lower().strip()
                    if u:
                        out.add(u)
                        label = u.split(".")[0]
                        if len(label) >= 5:
                            out.add(label)
        out.add("thenovaexperience")
    return {t for t in out if t}


def _hits(scanned=SCANNED) -> list[str]:
    terms = _terms()
    alt = "|".join(re.escape(t).replace(r"\ ", r"[\s_-]+") for t in sorted(terms, key=len, reverse=True))
    rx = re.compile(r"(?<![A-Za-z])(" + alt + r")(?![A-Za-z])", re.I)
    out = []
    for top in scanned:
        for f in sorted((ROOT / top).rglob("*")):
            rel = f.relative_to(ROOT).as_posix()
            if not f.is_file() or f.suffix not in CODE or "__pycache__" in f.parts or rel in DATA_KNOWN or rel.startswith(SKIP):
                continue
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                for m in rx.finditer(line):
                    out.append(f"{f.relative_to(ROOT)}:{i}: {m.group(0)}")
    return out


def test_brand_names_stay_out_of_code():
    hits = _hits()
    assert not hits, "brand or product specifics in code (move them to brands/<id>/ or luigi/lang/):\n" + "\n".join(hits[:60])


def test_the_guard_finds_a_name(tmp_path, monkeypatch):
    terms = _terms()
    assert {"vyora", "nova", "mirasadi", "solaaya", "dermabuild"} <= terms, "the guard reads its names from the brand packs"
    assert not {"body", "golden", "years", "glow", "daily"} & terms, "ordinary words are not brand names"
    assert {"black lentil", "silver days", "shade fade"} <= terms, "a name of ordinary words is checked as a phrase"
    assert any(t.endswith("myshopify.com") for t in terms), "the stores' domains"
    assert all((ROOT / f).is_file() for f in DATA_KNOWN), "a data file that left the package comes off the list"


def test_scripts_are_reported():
    """scripts/ as a report: which harnesses name a brand, how often. None is imported by the luigi package."""
    hits = _hits(("scripts",))
    per: dict[str, int] = {}
    for h in hits:
        per[h.split(":")[0]] = per.get(h.split(":")[0], 0) + 1
    new = sorted(set(per) - SCRIPTS_REPORTED)
    assert not new, "a script names a brand or product; list it in SCRIPTS_REPORTED and docs/BRAND_DATA_AUDIT.md, or move the names to a pack: " + ", ".join(new)
    assert all((ROOT / f).is_file() for f in SCRIPTS_REPORTED), "a reported script that is gone comes off the list"
    audit = (ROOT / "docs" / "BRAND_DATA_AUDIT.md").read_text(encoding="utf-8")
    assert all(Path(f).name in audit for f in per), "every reported script is named in the audit"
    imports = [f for f in (ROOT / "luigi").rglob("*.py") if re.search(r"^\s*(?:from|import)\s+scripts\b", f.read_text(encoding="utf-8"), re.M)]
    assert not imports, f"the luigi package imports a harness: {imports}"
