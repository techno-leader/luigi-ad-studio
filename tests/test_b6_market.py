"""B6 round three, live job (tess): the brief's market reaches the checks. interpret() kept no market, so no brief
could pass the store-address or per-market claim checks by its market (10 Dec 2026)."""
import pytest

from luigi.editor import brief as B
from luigi.editor import guide
from luigi.editor import policy as P


def _brief(market, offer="Mirasadi", brand=None, policy="nova"):
    doc = {"brief": {"text": f"Creator ad for {offer}. 30 to 60 seconds.", "offer": offer, **({"policy": policy} if policy else {}),
                     **({"market": market} if market else {})}, "assets": {}, "items": {}, "aspects": ["9:16"], **({"brand": brand} if brand else {})}
    pol = P.for_project(doc)
    return pol, {**B.interpret(doc, pol)["brief"], **({"brand": brand} if brand else {})}


def test_the_brief_keeps_its_market():
    assert _brief("ca")[1]["market"] == "ca" and _brief(None)[1]["market"] is None


@pytest.mark.parametrize("market, want", [("ca", []), ("us", ["stop"]), (None, ["watch"])])
def test_the_store_address_is_checked_against_the_briefs_market(market, want):
    pol, b = _brief(market)
    got = [f["severity"] for f in guide.findings("find both at thenovaexperience.ca", pol, b) if f["rule"] == "store_url"]
    assert got == want
    assert (guide.market_note(pol, b) is None) == (market is not None), "the critic's market note reads the same field"


@pytest.mark.parametrize("market, want", [("us", []), ("ca", ["stop"]), (None, ["watch"])])
def test_a_claim_answered_per_market_is_checked_against_the_briefs_market(market, want):
    prod = "Lumati Brilliant Face and Body Dew"
    pol, b = _brief(market, prod, brand="vyora", policy=None)
    got = [f["severity"] for f in guide.findings("it's 100% natural", pol, b, [prod]) if f["rule"] == "natural_100"]
    assert got == want


@pytest.mark.parametrize("market, want", [("ca", "OK"), ("us", "STOP"), (None, "WATCH")])
def test_the_plan_page_reads_the_same_market(market, want):
    """The plan's claims table (what the person signs off) and the critic agree: on a Canada brief the store line
    needs no sign-off."""
    from luigi.editor import plan

    pol, b = _brief(market)
    bp = {"beats": [{"id": "b1", "role": "cta", "text": "So you can find both at thenovaexperience.ca.", "origin": "source"}], "titles": []}
    rows = [r for r in plan.claims_table(bp, b, pol) if "thenovaexperience" in r["text"]]
    assert rows and rows[0]["status"] == want


def test_a_market_that_is_not_one_name_reads_as_none_everywhere():
    from luigi import brandpack

    for bad in (["CA"], {"ca": 1}, 7, None, "  "):
        assert brandpack.market_code(bad) == ""
    pol, b = _brief(["CA"])
    assert b["market"] is None and guide.market_note(pol, b) == guide.market_note(pol, _brief(None)[1])
