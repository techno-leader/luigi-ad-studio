"""Brand packs and language data (PR C, 7 Dec 2026): brand, product and market specifics live in brands/<id>/, words
and patterns per language in luigi/lang/; a new brand or language is a file, not a code change."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from luigi import brandpack, lang
from luigi.editor import guide, lexicon, policy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def words(text):
    return [{"word": w, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, w in enumerate(text.split())]


def said(ws):
    return " ".join(w["word"] for w in ws)


@pytest.fixture(autouse=True)
def _fresh():
    brandpack.clear()
    yield
    brandpack.clear()


def test_the_shipped_packs_and_their_family():
    assert {"nova", "vyora", "novantica"} <= set(brandpack.ids())
    assert [p["id"] for p in brandpack.family("vyora")] == ["vyora", "nova"], "a house brand inherits its parent's pack"
    assert {"Solaaya", "The Nova Experience"} <= {e["name"] for e in brandpack.names("vyora")}
    assert "Dermabuild" not in {e["name"] for e in brandpack.names("vyora")}, "a sister brand's names are not the brand's"
    assert brandpack.names(None) == [] and brandpack.names("acme") == [], "no brand, or one with no pack: no brand's names"
    assert brandpack.find("Vyora") == "vyora" and brandpack.find("The Nova Experience") == "nova" and brandpack.find("Nobody") is None
    assert brandpack.market("nova", "us")["stores"][0]["currency"] == "USD"
    assert set(brandpack.markets("vyora")) == {"global"}, "a house brand sells through its own stores: the parent's markets only when its brand.json says so"
    assert brandpack.market("vyora", "us")["stores"][0]["store_id"] == "nova-vyora", "a country with no store of its own: the global store"
    assert brandpack.market_code("GB") == "uk" and brandpack.market_code("United Kingdom") == "uk" and brandpack.market_code("de") == "de"
    assert brandpack.market("nova", "GB")["stores"][0]["currency"] == "GBP"


def test_another_brands_names_never_correct_ordinary_words():
    acme = {"brand": "acme"}
    assert said(lexicon.fix_words(words("on black ground with mirasi"), acme)) == "on black ground with mirasi"
    assert said(lexicon.fix_words(words("on black ground with mirasi"), {})) == "on black ground with mirasi"
    assert said(lexicon.fix_words(words("on black ground with mirasi"), {"brand": "vyora"})) == "on Black Lentil with Mirasadi"
    assert lexicon.misspelt("Serolia Pro Periorbital Eyemulsion", {"brand": "novantica"}) == [], "a product's full name from products.json"


def test_the_word_list_ships_with_luigi_and_its_absence_is_an_error(tmp_path, monkeypatch):
    words_ = lang.dictionary("en")
    assert len(words_) > 100000 and {"golden", "smooth", "black", "shade", "ground"} <= words_
    assert not str(lang.get("en")["dictionary"]).startswith("/"), "inside luigi/lang, not a system file"
    lang.dictionary.cache_clear()
    monkeypatch.setattr(lang, "HERE", tmp_path)
    try:
        with pytest.raises(FileNotFoundError, match="word list"):
            lang.dictionary("en")
    finally:
        lang.dictionary.cache_clear()


def test_the_workspace_brand_packs_override_the_shipped_ones_per_workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    for ws, name in (("ws1", "Zentaroo"), ("ws2", "Quillamo")):
        d = tmp_path / ws / "brand_packs" / "vyora"
        d.mkdir(parents=True)
        (d / "names.json").write_text(json.dumps({"names": [{"name": name, "heard": {"en": ["send taro"]}}]}))
    brandpack.clear()
    p1, p2 = policy.load("vyora", tmp_path / "ws1"), policy.load("vyora", tmp_path / "ws2")
    assert p1["brands_root"] == str(tmp_path / "ws1"), "the policy carries its workspace"
    b1, b2 = {"brand": "vyora", "brands_root": p1["brands_root"]}, {"brand": "vyora", "brands_root": p2["brands_root"]}
    assert said(lexicon.fix_words(words("try send taro"), b1)) == "try Zentaroo"
    assert said(lexicon.fix_words(words("try send taro"), b2)) == "try Quillamo", "two workspaces in one process never mix"
    assert said(lexicon.fix_words(words("try send taro"), {"brand": "Vyora", "brands_root": p1["brands_root"]})) == "try Zentaroo", "a brand by its display name"
    assert "Zentaroo" not in {e["name"] for e in brandpack.names("vyora")}, "no workspace given: the shipped pack"


def test_a_new_brand_is_a_folder_in_the_workspace(tmp_path, monkeypatch):
    d = tmp_path / "brands" / "fixture_brand"
    d.mkdir(parents=True)
    (d / "brand.json").write_text(json.dumps({"name": "Fixture Brand", "policy": {"cta": {"text": "Buy the fixture"}}}))
    (d / "names.json").write_text(json.dumps({"names": [{"name": "Zentaroo", "heard": {"en": ["send taro"], "de": ["zentaru"]}}]}))
    monkeypatch.setenv("LUIGI_BRANDS", str(tmp_path / "brands"))
    brandpack.clear()
    b = {"brand": "fixture_brand"}
    assert said(lexicon.fix_words(words("try send taro today"), b)) == "try Zentaroo today", "a known mishearing from the pack"
    assert said(lexicon.fix_words(words("try zentarro today"), b)) == "try Zentaroo today", "close in spelling, in English"
    assert said(lexicon.fix_words(words("probier zentaru heute"), {**b, "language": "de"})) == "probier Zentaroo heute", "the German mishearing"
    assert said(lexicon.fix_words(words("probier zentarro heute"), {**b, "language": "de"})) == "probier zentarro heute", \
        "a language with no dictionary corrects only known mishearings, never by similarity"
    assert policy.load("fixture_brand")["cta"]["text"] == "Buy the fixture" and "fixture_brand" in policy.available()


def test_language_data_and_its_fallback():
    assert lang.get("en")["code"] == "en" and lang.get("en-GB")["code"] == "en"
    und = lang.get("xx")
    assert und["code"] == "und" and und["asked"] == "xx" and not und["fuzzy_names"] and und["intro"] == []
    assert lang.sentence_end("xx").search("fertig。") and lang.sentence_end("en").search("done.")
    assert lang.pattern("xx", "closing").search("link below") is None, "no English patterns for another language"
    assert lang.pattern("en", "closing").search("link below")
    from luigi.editor import material

    assert material.line_kind("link below", "en") == "closing" and material.line_kind("link below", "xx") is None


def test_the_claims_rules_come_from_the_workbooks():
    pol = policy.load("vyora")
    assert pol["brand"] == "vyora"
    f = lambda text, brief: [(x["rule"], x["severity"]) for x in guide.findings(text, pol, brief)]  # noqa: E731
    velvari = {"offer": "Velvari Amplified Youth Spring", "market": "us"}
    assert f("it is 100% natural", velvari) == [], "Ravindra, 8 Dec 2026: allowed (the workbook disagreed with itself)"
    yv = next(x for x in brandpack.pack("vyora")["products"]["products"] if "Velvari" in str(x.get("name")))
    assert "US and Canada" in yv["facts"]["natural_100"]["source_note"], "the sheet's own note stays in the pack"
    kes = {"offer": "Mirasadi Daily Glow", "market": "us"}
    assert f("it is 100% natural", kes) == [], "and yes for this one"
    assert ("vegan", "stop") in f("and it's vegan", kes)
    assert ("dark_spots", "stop") in f("it faded my dark spots", kes)
    assert f("I use it morning and night", kes) == [], "the sheet says morning and evening: no rule against night"
    bal = {"offer": "Solaaya Black Lentil Body Booster", "market": "us"}
    assert f("100% natural oil", bal) == [], "Ravindra, 8 Dec 2026: 100% natural is allowed for Solaaya, no longer yellow"
    assert ("all_day_moisture", "stop") in f("all-day moisture", bal)
    assert f("all-day moisture", kes) == [], "a product rule applies only to its products"
    dyu = {"offer": "Lumati Brilliant Face and Body Dew - The Awakened Soul Blend"}
    assert f("100% natural", dyu) == [("natural_100", "watch")], "answered per market, and no market in the brief"
    assert f("100% natural", {**dyu, "market": "ca"}) == [("natural_100", "stop")]
    assert f("100% natural", {**dyu, "market": "us"}) == []
    mod = policy.load("novantica")
    assert [(x["rule"], x["severity"]) for x in guide.findings("100% natural", mod, {"offer": "Dermabuild Face & Neck Cream"})] == [("natural_product", "stop")], \
        "Novantica says over 90% natural origin"


def test_the_store_address_comes_from_the_market(tmp_path, monkeypatch):
    pol = policy.load("nova")
    url = lambda brief: [(x["rule"], x["severity"]) for x in guide.findings("shop at thenovaexperience.ca today", pol, brief)]  # noqa: E731
    assert url({"offer": "Mirasadi Daily Glow"}) == [("store_url", "watch")], "no market in the brief: a person checks the address"
    assert url({"offer": "Mirasadi Daily Glow", "market": "eu"}) == [("store_url", "stop")], "the pilot's case: a .ca address for the EU market"
    assert url({"offer": "Mirasadi Daily Glow", "market": "pt"}) == [("store_url", "watch")], "no address on file for the market yet"
    assert guide.findings("follow me on instagram.com/someone", pol, {"market": "eu"}) == [], "only the brand's store addresses are checked"
    assert guide.market_note(pol, {"offer": "x"}).startswith("The brief names no market")
    assert guide.market_note(pol, {"market": "zz"}).startswith("The brand pack has no market ZZ")
    assert guide.market_note(pol, {"market": "eu"}) is None and guide.market_note(pol, {"market": "GB"}) is None
    assert guide.market_note(policy.load("vyora"), {"market": "us"}) is None, "Vyora's global store serves the US"
    assert [(x["rule"], x["severity"]) for x in guide.findings("at vyora.com", policy.load("vyora"), {"market": "us"})] == [("store_url", "watch")], \
        "checked against the global store (no public address on file yet)"
    assert guide.market_note(policy.load("novantica"), {"market": "us"}) is None, "a brand with no markets: nothing to note"
    # the pilot's case: a .ca address on screen for an EU audience, once the EU address is on file
    d = tmp_path / "brands" / "nova"
    d.mkdir(parents=True)
    mk = json.loads((ROOT / "brands" / "nova" / "markets.json").read_text())
    mk["markets"]["eu"]["public_url"] = "shop.example.eu"
    (d / "markets.json").write_text(json.dumps(mk))
    monkeypatch.setenv("LUIGI_BRANDS", str(tmp_path / "brands"))
    brandpack.clear()
    assert url({"offer": "Mirasadi Daily Glow", "market": "eu"}) == [("store_url", "stop")]
    assert guide.findings("shop at www.shop.example.eu", pol, {"market": "eu"}) == []
    # sold-out, scarcity and bundle data are not part of a pack (Ravindra, 8 Dec 2026): scarcity is a claims matter only
    for bid in ("nova", "vyora", "novantica"):
        for m in brandpack.markets(bid).values():
            assert not {"not_sold", "bundles", "scarcity"} & set(m), bid


def test_the_detector_word_comes_from_data():
    from luigi.jobs.render import product_prompt

    assert product_prompt({"brief": {"offer": "Some Eye Cream"}}) == "tube"
    assert product_prompt({"brief": {"offer": "Some Face Oil"}}) == "bottle"
    assert product_prompt({"brief": {"offer": "Some Night Cream"}}) == "jar"
    assert product_prompt({"brief": {"offer": "Etwas", "language": "xx"}}) == "product"
    assert product_prompt({"brief": {"offer": "Oil Free Mattifying Crème"}}) == "jar", "whole words, and the last one names the product"
    assert product_prompt({"brief": {"offer": "Boiled Sweets"}}) == "bottle", "no word matches inside another (the default)"


def test_ingest_reads_facts_per_market_and_the_store_registry(tmp_path, monkeypatch):
    import brand_ingest as BI

    assert BI.fact("US: Y\nAustralia: Y\nCanada: N") == {"value": None, "source_text": "US: Y\nAustralia: Y\nCanada: N", "markets": {"us": "yes", "au": "yes", "ca": "no"}}
    assert BI.fact("N \n(stock note)")["value"] == "no" and BI.fact("Yes ")["value"] == "yes" and BI.fact("")["value"] is None
    assert BI.origin("0.96")["value"] == 0.96 and BI.origin("90%+\n(exact will be updated)") == {"value": 0.9, "at_least": True, "source_text": "90%+\n(exact will be updated)"}
    brands = tmp_path / "brands"
    (brands / "_common").mkdir(parents=True)
    (brands / "_common" / "countries.json").write_text((ROOT / "brands" / "_common" / "countries.json").read_text())
    (brands / "fx").mkdir()
    (brands / "fx" / "brand.json").write_text(json.dumps({"name": "FX", "store_match": "^FX", "store_markets": {"fx-japan": "jp"}}))
    src = tmp_path / "stores.csv"
    with src.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["store_id", "store_name", "shopify_domain", "billing_country", "currency"])
        w.writerow(["fx-japan", "FX JP", "fx-jp.example", "SG", "JPY"])
        w.writerow(["uk", "FX UK", "fx-uk.example", "GB", "GBP"])
        w.writerow(["zz", "Other", "o.example", "US", "USD"])
    monkeypatch.setattr(BI, "BRANDS", brands)
    monkeypatch.setattr(BI, "ROOT", tmp_path)
    assert BI.main(["stores", "--csv", str(src)]) == 0
    m = json.loads((brands / "fx" / "markets.json").read_text())["markets"]
    assert set(m) == {"jp", "uk"} and m["jp"]["stores"][0]["currency"] == "JPY" and m["jp"]["public_url"] == ""


def test_dermabuild_is_a_novantica_model_and_its_end_card_follows(monkeypatch):
    """Ravindra, 8 Dec 2026: Dermabuild is a Novantica product. The registry's brand resolves to the Novantica pack, whose
    logo is placed by its parent's rule until it has one of its own."""
    from luigi.edit import brand as BR
    from luigi.edit.caps.product import brand_of

    assert brandpack.find("A.Novantica Botanica") == brandpack.find("a novantica botanica") == "novantica"
    assert brand_of("dermabuild_jar", {}) == brand_of("serolia_pro_15g", {}) == "novantica" and brand_of("mirasadi_50ml", {}) == "vyora"
    assert BR.logo_position("novantica", None) == BR.logo_position("nova", None)
    assert BR.logo_box("novantica", None, 1440, 2560) == BR.logo_box("nova", None, 1440, 2560)
    with pytest.raises(Exception, match="no logo rule"):
        BR.rule("acme")


def test_setup_asks_for_the_shipped_packs_and_fetch_brings_them_later(tmp_path, monkeypatch, capsys):
    """Ravindra, 8 Dec 2026: setup asks whether to include the brand packs; they can be fetched later."""
    from luigi.cli import main

    monkeypatch.delenv("LUIGI_BRANDS", raising=False)
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    shipped = set(brandpack.shipped())
    assert {"nova", "vyora", "novantica"} <= shipped and not any(i.startswith("_") for i in shipped)

    yes = tmp_path / "yes"
    assert main(["-w", str(yes), "init", "--brand-packs", "yes"]) == 0
    assert {d.name for d in (yes / "brand_packs").iterdir()} == shipped | {"_common"}

    no = tmp_path / "no"
    assert main(["-w", str(no), "init", "--brand-packs", "no"]) == 0
    brandpack.clear()
    assert brandpack.declined(no) and brandpack.ids(no) == [] and brandpack.find("vyora", no) is None, "no: the shipped packs are not read"
    assert main(["-w", str(no), "brand", "fetch", "--only", "vyora"]) == 0
    assert {d.name for d in (no / "brand_packs").iterdir() if not d.name.startswith(".")} == {"vyora", "nova", "_common"}, "a house brand comes with its parent"
    assert brandpack.ids(no) == ["vyora", "nova"] and brandpack.declined(no), "only some: the rest stay out"
    (no / "brand_packs" / "vyora" / "names.json").write_text("{}")
    assert main(["-w", str(no), "brand", "fetch"]) == 0
    assert (no / "brand_packs" / "vyora" / "names.json").read_text() == "{}", "a pack already there is kept without --update"
    assert not brandpack.declined(no)
    assert main(["-w", str(no), "brand", "fetch", "--update"]) == 0
    assert (no / "brand_packs" / "vyora" / "names.json").read_text() != "{}"
    assert main(["-w", str(no), "brand", "fetch", "--from", str(tmp_path / "nowhere")]) == 2
    assert main(["-w", str(no), "brand", "fetch", "--only", "acme"]) == 2
    brandpack.clear()


def test_fetch_refuses_ids_and_parents_that_leave_the_workspace(tmp_path):
    """Review of 8 Dec 2026: a pack from another folder is not trusted; nothing is written outside brand_packs/."""
    src = tmp_path / "packs"
    (src / "evil").mkdir(parents=True)
    (src / "evil" / "brand.json").write_text(json.dumps({"id": "evil", "parent": "../../outside"}))
    (tmp_path / "outside").mkdir()
    ws = tmp_path / "ws"
    with pytest.raises(ValueError, match="parent '../../outside'"):
        brandpack.fetch(ws, src, ["evil"])
    assert not (ws / "brand_packs" / "evil").exists() and not (tmp_path / "x").exists()
    for bad in ("../outside", "/etc", "a/../../b", ".."):
        with pytest.raises(ValueError):
            brandpack.fetch(ws, src, [bad])
    (src / "linked").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        brandpack.fetch(ws, src, ["linked"])
    (src / "ok").mkdir()
    (src / "ok" / "brand.json").write_text("{}")
    (src / "ok" / "secret.json").symlink_to(tmp_path / "outside")
    brandpack.fetch(ws, src, ["ok"])
    assert (ws / "brand_packs" / "ok" / "brand.json").exists() and not (ws / "brand_packs" / "ok" / "secret.json").exists(), "links are not copied"


def test_update_keeps_a_copy_of_the_workspace_pack_first(tmp_path):
    ws = tmp_path / "ws"
    brandpack.fetch(ws, None, ["vyora"])
    edited = ws / "brand_packs" / "vyora" / "names.json"
    edited.write_text('{"edited": true}')
    r = brandpack.fetch(ws, None, ["vyora"], update=True)
    keep = Path(r["backups"]["vyora"])
    assert keep.parent == ws / "brand_packs_backups" and (keep / "names.json").read_text() == '{"edited": true}'
    assert edited.read_text() != '{"edited": true}'
    assert "brand_packs_backups" not in {d.name for d in (ws / "brand_packs").iterdir()}, "a backup is never read as a pack"


def test_a_workspace_that_said_no_reads_no_shipped_logo_rule(tmp_path, monkeypatch):
    """Review of 8 Dec 2026: init with no terminal writes the no, and the logo rule and end card read the workspace."""
    from luigi.cli import main
    from luigi.edit import brand as BR
    from luigi.edit.caps.product import brand_of
    from luigi.edit.contract import CapabilityError

    monkeypatch.delenv("LUIGI_BRANDS", raising=False)
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    ws = tmp_path / "quiet"
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["-w", str(ws), "init"]) == 0
    brandpack.clear()
    assert brandpack.declined(ws) and brandpack.ids(ws) == []
    with pytest.raises(CapabilityError):
        BR.logo_box("vyora", None, 1440, 2560, ws)
    with pytest.raises(CapabilityError):
        brand_of("mirasadi_50ml", {}, ws)
    assert brand_of("mirasadi_50ml", {}) == "vyora", "with no workspace given, the shipped packs (a source checkout)"
    assert main(["-w", str(ws), "init"]) == 0 and brandpack.declined(ws), "a second init leaves the answer as it was"


def test_a_workspace_that_said_no_gets_no_shipped_data_on_any_path(tmp_path, monkeypatch):
    """Review of 8 Dec 2026: the project's workspace reaches every reader of packs (logo, end card, transition stripes,
    the render's product shape, the policy, names, guide and the change diff's claim marks)."""
    from luigi.edit import brand as BR
    from luigi.edit.caps import transition as TR
    from luigi.editor import guide, lexicon, plan, policy
    from luigi.jobs.render import product_prompt

    monkeypatch.delenv("LUIGI_BRANDS", raising=False)
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    ws = tmp_path / "no"
    brandpack.decline(ws)
    brandpack.clear()
    doc = {"brand": "vyora", "brief": {"offer": "Mirasadi Daily Glow Oil"}}
    # the motion capabilities, given the workspace by the render job (with_workspace) or by their caller
    for cap in ("sting", "product", "transition"):
        assert BR.with_workspace(cap, {"brand": "vyora"}, ws)["brands_root"] == str(ws)
    assert BR.with_workspace("colour", {"strength": 1}, ws) == {"strength": 1}, "a capability that reads no pack is left alone"
    assert BR.with_workspace("sting", {"brands_root": "/elsewhere"}, ws)["brands_root"] == "/elsewhere"
    assert TR.block({"brand": "vyora", "brands_root": str(ws)}, "stripes")["colors"] == TR.NEUTRAL_STRIPES
    assert TR.block({"brand": "vyora"}, "stripes")["colors"] != TR.NEUTRAL_STRIPES, "a source checkout with no workspace reads the shipped pack"
    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert "with_workspace(e[\"cap\"], e.get(\"params\") or {}, getattr(ctx.store, \"root\", None))" in src
    # the editor's readers
    pol = policy.for_project(doc, ws)
    assert pol.get("brand") is None and policy.for_project(doc).get("brand") == "vyora"
    b = {**doc["brief"], "brand": "vyora", "brands_root": pol["brands_root"]}
    assert not any(str(e.get("source", "")).startswith("brand:") for e in lexicon.entries(b))
    assert not (guide.of(pol, b).get("products") or [])
    shipped = {**b, "brands_root": None}
    assert any(str(e.get("source", "")).startswith("brand:") for e in lexicon.entries(shipped)), "the same readers do see packs elsewhere"
    assert guide.of(policy.for_project(doc), shipped).get("products")
    assert product_prompt(doc, ws) == product_prompt({"brief": doc["brief"]}), "the product's shape from its words, not the pack"
    assert plan.claim_mark(["100% natural"], doc, ws) == plan.claim_mark(["100% natural"], {"brief": doc["brief"]}, ws)


def test_fetch_refuses_ids_windows_would_read_as_another_and_warns_on_a_wrong_id(tmp_path, monkeypatch):
    src = tmp_path / "packs"
    for name, own in (("good", "good"), ("named", "other")):
        (src / name).mkdir(parents=True)
        (src / name / "brand.json").write_text(json.dumps({"id": own}))
    ws = tmp_path / "ws"
    for bad in ("good.", "good ", "x."):
        with pytest.raises(ValueError):
            brandpack.fetch(ws, src, [bad])
    (src / "trail").mkdir()
    (src / "trail" / "brand.json").write_text(json.dumps({"parent": "good."}))
    with pytest.raises(ValueError, match="parent 'good.'"):
        brandpack.fetch(ws, src, ["trail"])
    r = brandpack.fetch(ws, src, ["named"])
    assert r["warnings"] and "'other'" in r["warnings"][0] and brandpack.fetch(ws, src, ["good"])["warnings"] == []
    # two updates in the same second: two copies, no FileExistsError
    monkeypatch.setattr("time.strftime", lambda *a: "20261208-120000")
    k1 = brandpack.fetch(ws, src, ["good"], update=True)["backups"]["good"]
    k2 = brandpack.fetch(ws, src, ["good"], update=True)["backups"]["good"]
    assert k1 != k2 and Path(k1).is_dir() and Path(k2).is_dir()


def test_store_addresses_are_on_file_and_a_wrong_one_fails(monkeypatch):
    """Ravindra, 8 Dec 2026: the public store address of each market, the domain only. The pilot showed a .ca or .com
    address to an EU market: that is now a fail on the real data."""
    from luigi.editor import guide, policy

    monkeypatch.delenv("LUIGI_BRANDS", raising=False)
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    brandpack.clear()
    m = brandpack.markets("nova")
    assert m["de"]["public_url"] == "thenovaexperience.de" and m["uk"]["public_url"] == "thenovaexperience.co.uk"
    assert all("/" not in (x.get("public_url") or "") for x in m.values()), "a domain, never a sales page path"
    assert {k for k, x in m.items() if not x.get("public_url")} == {"ar", "br", "co", "pt", "za"}
    pol = policy.load("nova")
    f = lambda text, market: [(x["rule"], x["severity"]) for x in guide.findings(text, pol, {"offer": "Kumkumadi", "market": market})]  # noqa: E731
    for wrong in ("thenovaexperience.ca", "thenovaexperience.com"):
        assert ("store_url", "stop") in f(f"shop at {wrong}", "de"), wrong
        assert ("store_url", "stop") in f(f"shop at {wrong}", "eu"), wrong
    assert f("shop at thenovaexperience.de", "de") == [] and f("shop at thenovaexperience.eu", "eu") == []
    assert f("shop at shop.thenovaexperience.com", "us") == [], "the US shop subdomain is one of its addresses"
    assert f("shop at thenovaexperience.com", "br") == [("store_url", "watch")], "no address on file: yellow"
    for other in ("sg.gov", "ar.example.com", "jp.example.co.uk", "uk.gov.uk"):   # a store's subdomain label on someone else's domain
        assert f(f"see {other}", "de") == [], other
    for store in ("jp.novaexperience.com", "novaexperience.com", "thenovaexperience.co.uk"):
        assert ("store_url", "stop") in f(f"shop at {store}", "de"), store
    assert f("shop at kr.novaexperience.com", "kr") == []
    assert guide._name("sg.thenovaexperience.com") == guide._name("thenovaexperience.co.uk") == "thenovaexperience"
    # re-review of b7b6b30: the India store's short name, and a store domain hidden inside another
    assert f("shop at nova.in", "in") == [] and ("store_url", "stop") in f("shop at nova.com", "in"), "nova.com for India fails"
    assert ("store_url", "stop") in f("shop at NOVA.com", "de")
    for evil in ("thenovaexperience.com.evil.io", "thenovaexperience.de.example.com", "novaexperience.evil.io"):
        assert ("store_url", "stop") in f(f"shop at {evil}", "de"), evil
    assert f("follow us on instagram.com", "de") == [] and f("see sg.gov", "sg") == []
    for shown, market in (("WWW.thenovaexperience.de/", "de"), ("thenovaexperience.de/pages/offer", "de"),
                          ("sg.thenovaexperience.com", "sg"), ("jp.novaexperience.com", "jp"), ("thenovaexperience.au", "au"),
                          ("thenovaexperience.co.uk", "uk")):
        assert f(f"shop at {shown}", market) == [], (shown, market)
    for shown, market in (("thenovaexperience.com", "sg"), ("sg.thenovaexperience.com", "us"), ("thenovaexperience.ae", "sa"),
                          ("jp.novaexperience.com", "kr"), ("thenovaexperience.com.au", "au"), ("thenovaexperience.co", "uk")):
        assert ("store_url", "stop") in f(f"shop at {shown}", market), (shown, market)


def test_novantica_ads_carry_the_parent_logo(monkeypatch):
    from luigi.edit import brand as BR
    from luigi.edit.contract import CapabilityError

    monkeypatch.delenv("LUIGI_BRANDS", raising=False)
    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    brandpack.clear()
    b = brandpack.pack("novantica")["brand"]
    assert b["logo_in_ads"]["own"] is False and b["logo_in_ads"]["use"] == "parent" and "logo" not in b
    assert "No logo rule given yet" not in b["_about"]
    assert BR.logo_position("novantica", None) == BR.logo_position("nova", None), "on the parent's rule"
    # the flag does something: a Novantica end card or sting never places a Novantica logo; a normal one goes through
    assert BR.logo_owner("novantica") == "nova" and BR.logo_owner("vyora") == "vyora" and BR.logo_owner("nova") == "nova"
    assert BR.check_logo("novantica", None) == BR.check_logo("novantica", "nova") == "nova"
    assert BR.check_logo("A Novantica Botanica", "The Nova Experience") == "nova"
    assert BR.check_logo("novantica", None, file="/x/nova_logo_dark.png") == "nova"
    for bad in ({"logo_brand": "novantica"}, {"file": "/x/Novantica_Logo.png"}, {"file": "/x/botanica-white.png"}):
        with pytest.raises(CapabilityError):
            BR.check_logo("novantica", bad.get("logo_brand"), file=bad.get("file"))
    assert BR.check_logo("vyora", None, file="/x/vyora_logo.png") == "vyora" and BR.check_logo("nova", None) == "nova"
    from luigi.edit.registry import get

    sting = get("sting")
    sting.check(sting.validate({"brand": "novantica"}))               # the render path sets nothing extra: no stop
    with pytest.raises(CapabilityError):
        sting.check(sting.validate({"brand": "novantica", "logo_brand": "novantica"}))
    prod = get("product")
    ec = {"headline": "x", "logo": "i1", "brand": "novantica"}
    prod.check(prod.validate({"sku": "serolia_pro_15g", "mode": "packshot", "endcard": ec}))
    with pytest.raises(CapabilityError):
        prod.check(prod.validate({"sku": "serolia_pro_15g", "mode": "packshot", "endcard": {**ec, "logo_brand": "novantica"}}))
    with pytest.raises(CapabilityError):                              # the file itself, before anything renders
        prod.execute({"i1": "/x/novantica_logo.png"}, prod.validate({"sku": "serolia_pro_15g", "mode": "packshot", "endcard": ec}), None, None)


def test_luigi_edit_run_reads_the_workspace_packs(tmp_path, monkeypatch):
    """Review of 8 Dec 2026: `luigi -w <ws> edit run sting ...` passes the workspace, so a setup "no" holds there too."""
    import argparse

    from luigi.edit import cli as ECLI

    monkeypatch.delenv("LUIGI_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    seen = {}

    class R:
        qc: dict = {}

        def to_json(self):
            return {}

    def fake_run(cap, inputs, params, **kw):
        seen[cap] = params
        return R()

    monkeypatch.setattr(ECLI, "run", fake_run)
    ws = tmp_path / "no"
    brandpack.decline(ws)
    args = argparse.Namespace(workspace=str(ws), inputs=[], params='{"brand": "vyora"}', backend="auto", mode="client", force=False, ledger=None, budget="10", capability="sting")
    assert ECLI.cmd_run(args) == 0 and seen["sting"]["brands_root"] == str(ws.resolve())
    args.capability, args.params = "colour", "{}"
    assert ECLI.cmd_run(args) == 0 and "brands_root" not in seen["colour"]
    args.workspace = None
    from luigi import cli as MAIN

    assert ECLI.workspace_of(args) == tmp_path.resolve() == MAIN._ws(args).root.resolve(), "no ./workspace: the current folder, as luigi"
    monkeypatch.setenv("LUIGI_WORKSPACE", str(ws))
    assert ECLI.workspace_of(args) == ws.resolve() == MAIN._ws(args).root.resolve()
    monkeypatch.delenv("LUIGI_WORKSPACE")
    monkeypatch.chdir(ws)                              # run inside a workspace whose setup said no: no shipped pack is read
    args.capability, args.params = "sting", '{"brand": "vyora"}'
    assert ECLI.cmd_run(args) == 0 and seen["sting"]["brands_root"] == str(ws.resolve())
    assert brandpack.declined(ws) and all(brandpack.REPO_BRANDS != d for d in brandpack.dirs(ws))
