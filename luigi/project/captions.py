"""Caption pages from transcript words, with the `type` capability's own pagination (B1 design D5).

The pages stored in the project are the pages the render draws: the render passes every page start to `type` as a
hard break and the page text as set (case as is, punctuation kept), so an edit in Luigi is what appears on screen.
"""
from __future__ import annotations

from .ids import new_id
from .schema import rate_of


def source_words_on_timeline(doc: dict, transcripts: dict[str, list[dict]]) -> list[dict]:
    """Map each V1 item's dialogue words (source seconds, per asset) onto the timeline (seconds). The same rule as
    deliver's shot_words: a word is kept when most of it lies inside the shot, and is clipped to the shot."""
    from ..edit.caps.deliver import shot_words
    from .ops import asset_rate

    r = rate_of(doc)
    out = []
    for _, it in sorted(((k, v) for k, v in doc["items"].items() if v["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"]):
        au = (it.get("audio") or {}).get("from", "self")
        src = it["asset"] if au == "self" else au
        if au == "none" or src not in transcripts:
            continue
        ar = asset_rate(doc, it["asset"])
        a_in, a_out = float(ar.seconds(it["src"]["in"])), float(ar.seconds(it["src"]["out"]))
        out += shot_words(transcripts[src], a_in, a_out, float(r.seconds(it["tl"]["in"])))
    return out


def pages_from_words(doc: dict, words: list[dict], evidence: str | None = None) -> dict:
    """Caption items ({cap_id: item}) from timeline words [{word, start, end}] in seconds, paged the way `type` pages
    them for the project's first deliverable (its placement decides the line width)."""
    from ..edit.caps import typeset as T
    from ..edit.registry import get

    r = rate_of(doc)
    dl = doc["deliverables"][0]
    placement = dl.get("placement") or "all_916"
    p = get("type").validate({"placement": placement, "fps": float(r.fps), "page_case": "sentence"})
    w, h = T.zones()[placement]["size"]
    rect = T.scaled_rect(placement, w, h)
    rend = T.Renderer(p, w, h, rect)
    breaks = sorted({float(r.seconds(it["tl"]["in"])) for it in doc["items"].values() if it["track"] == "V1" and it["tl"]["in"] > 0})
    p["breaks"] = breaks
    pages = T.paginate(words, p, rend.face, rend.maxw())
    out = {}
    prev_end = 0
    for pg in pages:
        ws = []
        for x in pg["words"]:
            a, b = r.frames(x["start"]), r.frames(x["end"])
            a = max(a, prev_end)
            b = max(b, a + 1)
            ws.append({"w": x["text"], "in": a, "out": b})
            prev_end = b
        t_in = ws[0]["in"]
        t_out = max(r.frames(pg["end"]), ws[-1]["out"])
        prev_end = t_out
        out[new_id("cap")] = {"tl": {"in": t_in, "out": t_out}, "text": " ".join(x["w"] for x in ws), "words": ws,
                              "from": evidence, "edited": False}
    return out
