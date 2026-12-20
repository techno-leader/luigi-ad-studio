"""B6 pilot, round three fixes (Ravindra's scoring of round two, 10 Dec 2026).

1. Names: a brief that sets no brand still has its names checked, from the packs its policy and product names point
   at; a name said in part ("solaya" for Solaaya Black Lentil) and offers joined by the language's "and" are matched.
2. Flash captions: the repair for a caption over a face or the label splits a page only where both halves are pages
   the pager would make (two words or more, on screen long enough, not ending on a weak word); a page with no such
   split is left as it is.
8. Blank band: a shot whose source shows a letterbox strip gets a clean cutaway over the banded part as its repair
   (picture only, so the line keeps its sound) when the footage has a shot with no band, text or words; once covered,
   it is no longer a finding. A shot's sound is decoded to the sample from any start, so the master's dialogue and
   the package's per-shot clips match (the mila agent cut failed the package's dialogue check by a 2.4 ms seek).
3. The end card: it tries the placement's reach band first (data in luigi/edit/safezones.json); over a caption page
   it is a defect whose repair starts it when the words under it end; out of reach it is a soft finding.
4. A held picture: a soft finding; a cutaway ends where its picture stops moving, a held stretch in a talking shot
   gets a clean cutaway.
5. The story: a shot that opens by following on ("also", "the second one") placed before what it follows, and
   products first named in another order than the creator names them, are findings for the editor; the hook is free.
6. A jump within one take inside a sentence (material skipped, the speaker jumps in the frame while the sentence runs
   on) is a finding for the editor; its repair is a clean cutaway over the join when the footage has one.
7. A line that says it shows the product ("let me show you"), left out of the cut, is a finding for the editor; the
   silent footage just after it is offered as a cutaway.
Findings 3 to 7 that are the editor's are marked editor_choice: never applied by the repair pass, dismissed with a
reason, never put to the person; a clean cut of whole lines in the speaker's order has none.
"""
import numpy as np
import pytest

from luigi.edit import synth
from luigi.editor import critic, lexicon
from luigi.media import ffmpeg

# the round-two pilot briefs: a policy and an offer, no brand
RAE = {"offer": "Clarava Body Lotion, Velvari Amplified Youth Spring and Serolia Pro", "policy": "nova"}
MARSH = {"offer": "Solaaya Black Lentil Body Booster Oil", "policy": "nova"}
TESS = {"offer": "Mirasadi Daily Glow Oil and Clarava Body Lotion", "policy": "nova"}


def words(s: str) -> list[dict]:
    return [{"word": t, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, t in enumerate(s.split())]


@pytest.mark.parametrize("brief, text, name", [
    (RAE, "Meet the Novah Experience", "Nova Experience"),
    (RAE, "Enriched with black lentel", "Black Lentil"),
    (RAE, "And finally the Claravva", "Clarava"),
    (MARSH, "this solaya black ground", "Solaaya"),
    (MARSH, "Oil from Solaya", "Solaaya"),
    (TESS, "the Mirasati oil", "Mirasadi"),
])
def test_a_brief_with_no_brand_is_checked_against_the_packs_it_points_at(brief, text, name):
    assert name in [m["name"] for m in lexicon.misspelt(text, brief)]


def test_the_transcript_is_corrected_too_and_a_brief_that_points_at_no_pack_gets_none():
    assert " ".join(w["word"] for w in lexicon.fix_words(words("this solaya black ground oil"), MARSH)) == "this Solaaya Black Lentil oil"
    plain = "on black ground with mirasi"
    assert " ".join(w["word"] for w in lexicon.fix_words(words(plain), {"offer": "Zentaro Hair Oil"})) == plain


def test_offers_joined_by_and_are_two_products_and_a_name_said_in_part_is_matched():
    assert lexicon.names_from_brief(RAE) == ["Clarava", "Velvari", "Serolia"]
    assert lexicon.names_from_brief({"offer": "Dermabuild Face and Neck Cream"}) == ["Dermabuild"]
    b = {"offer": "Zentaro Rosa Glow Oil", "brands_root": None, "brand": "nobody"}
    assert [m["name"] for m in lexicon.misspelt("my zentarro is great", b)] == ["Zentaro"]
    assert lexicon.misspelt("Zentaro Rosa", b) == [] and lexicon.misspelt("Zentaro", b) == []


COLE = {"text": "Sadie Cole, 9:16 creator ad for Silver Days Serum.", "offer": "Silver Days Serum", "policy": "nova"}
CORA = {"text": "Cora Dale, 9:16 creator ad for Serolia Pro, the CC eye cream.", "offer": "Serolia Pro", "policy": "nova"}


@pytest.mark.parametrize("brief, text, fixed", [
    (RAE, "the Ute Spring is great", "the Youth Spring is great"),
    (COLE, "in my silver Days", "in my Silver Days"),
])
def test_the_names_round_two_still_found_misspelt_are_corrected(brief, text, fixed):
    assert lexicon.misspelt(text, brief) and lexicon.fix_text(text, brief) == fixed


VYORA = {"offer": "Mirasadi Daily Glow Oil", "policy": "nova"}
NOVANTICA = {"offer": "Clarava Body Lotion", "policy": "nova"}


@pytest.mark.parametrize("brief, text", [
    (VYORA, "I use spring water on my face"), (VYORA, "if you spring out of bed"), (VYORA, "when you use spring onions"),
    (RAE, "the fountain of youth spring break"), (NOVANTICA, "these are the silver days of my life"),
    (COLE, "these are the silver days of my life"), (COLE, "I am 50 years old"), (NOVANTICA, "a sea cream from Korea"),
    (NOVANTICA, "I can see see cream on my arm"), (NOVANTICA, "my IT Cosmetics cc cream"), (CORA, "this ec Cream is"),
    (MARSH, "black lentil lentils"),
])
def test_ordinary_speech_is_never_rewritten_into_a_name(brief, text):
    """A name made of ordinary words is corrected only where it is written as a name; the packs list no ordinary word
    pair as a mishearing; "CC Cream" is no product name until the brand team says so (B6 round three review)."""
    assert lexicon.fix_text(text, brief) == text and lexicon.misspelt(text, brief) == []


@pytest.mark.parametrize("offer, names", [
    ("Johnson and Johnson Baby Oil", ["Johnson and Johnson Baby"]),
    ("Mirasadi Oil and Mirasadi Serum", ["Mirasadi"]),
    ("Black Lentil Oil and Clarava Lotion", ["Black Lentil", "Clarava"]),
    ("Johnson & Johnson Baby Oil", ["Johnson & Johnson Baby"]),
    ("Zentaro Day and Night Cream", ["Zentaro Day and Night"]),
    ("Mirasadi Daily Glow Oil and Clarava Body Lotion", ["Mirasadi", "Clarava"]),
])
def test_and_splits_an_offer_only_where_each_part_is_a_name_of_its_own(offer, names):
    assert lexicon.names_from_brief({"offer": offer}) == names
    assert lexicon.names_from_brief({"lexicon": ["Day and Night Zentaro"]}) == ["Day and Night Zentaro"], "a lexicon entry is never split"


# ---------------------------------------------------------------- 2. the caption split repair
def page(text, start=0, step=8):
    ws = [{"w": w, "in": start + i * step, "out": start + i * step + step - 2} for i, w in enumerate(text.split())]
    return {"captions": {"c": {"tl": {"in": ws[0]["in"], "out": ws[-1]["out"] + 2}, "text": text, "words": ws}}, "titles": {},
            "sequence": {"rate": "30/1", "duration": 900}, "brief": {}}


def halves(doc, min_page=0.3):
    return [op["text"] for op in critic._unclutter(doc, "c", min_page) if op["op"] == "caption.add"]


def test_a_page_is_split_into_two_pages_the_pager_would_make_and_never_below_them():
    assert halves(page("a brand rooted in time-tested")) == ["a brand", "rooted in time-tested"]
    assert halves(page("and my skin feels so soft")) == ["and my skin", "feels so soft"]
    assert halves(page("leaves my skin so soft")) == ["leaves my skin", "so soft"], "no half ends on a weak word (my)"
    assert halves(page("a brand rooted")) == [] and halves(page("rooted in")) == [], "three words or fewer: nothing to try"
    assert halves(page("a brand rooted in", step=4)) == [], "a half would be on screen under the readable minimum"
    assert halves(page("a brand rooted in", step=4), min_page=0.2) == ["a brand", "rooted in"]


# ---------------------------------------------------------------- 8. the blank band
def band_doc():
    doc = {"sequence": {"rate": "30/1", "duration": 300}, "assets": {"ast_a": {"rate": "30/1", "name": "a.mov"}},
           "items": {"itm_1": {"track": "V1", "asset": "ast_a", "src": {"in": 0, "out": 150}, "tl": {"in": 0, "out": 150}, "label": "hook"}},
           "captions": {}, "titles": {}}
    obs = {"step_s": 0.5, "band": [0.0] * 2 + [0.23] * 6 + [0.0] * 32, "luma": [0.5] * 40, "motion": [0.01] * 40,
           "sharp": [0.05] * 40}
    words = [{"word": "hi", "start": 0.2 + 0.4 * k, "end": 0.5 + 0.4 * k} for k in range(12)]          # speech in 0 to 5 s only
    mat = {"observe": {"ast_a": {"obs": obs}}, "transcript": {"ast_a": {"words": words}},
           "shots": {"ast_a": {"shots": [{"start_s": 0, "end_s": 5}, {"start_s": 10, "end_s": 16}]}}}
    return doc, mat


def test_a_blank_band_is_covered_by_a_clean_cutaway_and_then_no_longer_found():
    doc, mat = band_doc()
    it = doc["items"]["itm_1"]
    span = critic._band_span(doc, it, mat["observe"]["ast_a"]["obs"], critic.asset_rate(doc, "ast_a"))
    assert span == (30, 120), "1.0 to 4.0 s of the shot"
    fix = critic._band_cutaway(doc, mat, "itm_1", it, span, {})
    op = fix["ops"][0]
    assert op["track"] == "V2" and op["tl"] == {"in": 30, "out": 120} and op["src"]["in"] == 300 and op["audio"]["from"] == "none"
    assert not critic._covered(doc, *span)
    doc["items"]["itm_2"] = {"track": "V2", "asset": "ast_a", "src": op["src"], "tl": op["tl"]}
    assert critic._covered(doc, *span)
    mat["shots"]["ast_a"]["shots"] = [{"start_s": 0, "end_s": 5}]
    assert critic._band_cutaway(doc, mat, "itm_1", it, span, {}) is None, "no clean shot: the agent picks another take"


def test_a_sound_decoded_from_a_start_matches_the_whole_decode_to_the_sample(tmp_path):
    f = tmp_path / "tone.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "anoisesrc=d=6:c=pink:r=48000:a=0.3", "-c:a", "aac", "-b:a", "192k", str(f)])
    whole = synth.decode(f)
    for frame in (8, 131, 661 % 150, 149):
        seg = synth.decode(f, start=frame / 30, dur=1.0)[:48000]
        a = int(round(frame / 30 * 48000))
        assert np.abs(whole[a:a + len(seg)] - seg).max() < 1e-6, frame


# ---------------------------------------------------------------- 3 and 4. the end card and a held picture
def cta_doc():
    return {"sequence": {"rate": "30/1", "duration": 300}, "assets": {"ast_a": {"rate": "30/1"}},
            "items": {"itm_1": {"track": "V1", "asset": "ast_a", "src": {"in": 0, "out": 300}, "tl": {"in": 0, "out": 300}},
                      "itm_2": {"track": "V2", "asset": "ast_a", "src": {"in": 400, "out": 490}, "tl": {"in": 60, "out": 150}}},
            "captions": {"cap_1": {"tl": {"in": 200, "out": 240}, "text": "get yours", "words": []}},
            "titles": {"ttl_1": {"tl": {"in": 225, "out": 300}, "text": "Shop now", "role": "cta"}}}


def test_an_end_card_over_a_caption_starts_when_the_words_end_and_one_out_of_reach_is_reported():
    doc = cta_doc()
    lay = {"titles": [{"text": "Shop now", "role": "cta", "start": 7.5, "end": 10.0, "covers": ["caption"], "y": 0.22, "reach": [0.55, 1.0]}]}
    sec = lambda f: f / 30  # noqa: E731
    d = {x["code"]: x for x in critic._cta_defects(doc, lay, sec, 1.0)}
    assert d["cta_over_captions"]["severity"] == "hard"
    assert d["cta_over_captions"]["repair"]["ops"] == [{"op": "title.set", "id": "ttl_1", "tl": {"in": 240, "out": 300}}]
    assert d["cta_out_of_reach"]["severity"] == "soft" and d["cta_out_of_reach"]["repair"] is None
    assert not [x for x in critic._cta_defects(doc, lay, sec, 2.5) if x["code"] == "cta_over_captions" and x["repair"]], "too little left: the editor chooses"
    lay["titles"][0].update(covers=[], y=0.8)
    assert critic._cta_defects(doc, lay, sec, 1.0) == []


def test_the_reach_band_is_placement_data():
    from luigi.edit.caps.typeset import zones
    for name, z in zones().items():
        assert 0 <= z["reach"]["band"][0] < z["reach"]["home"] <= z["reach"]["band"][1] <= 1, name


def test_a_held_picture_trims_its_cutaway_or_covers_a_talking_shot():
    doc = cta_doc()
    fix = critic._unfreeze(doc, {}, {}, ["itm_2", "itm_1"], 120, 150)
    assert fix["ops"] == [{"op": "item.trim", "id": "itm_2", "src": {"in": 400, "out": 460}}]
    assert critic._unfreeze(doc, {}, {}, ["itm_2"], 70, 150)["ops"] == [{"op": "item.remove", "id": "itm_2"}]
    assert critic._merge_spans([(17.9, 18.4), (18.43, 18.93), (19.27, 19.8), (19.8, 20.33)]) == [(17.9, 18.93), (19.27, 20.33)]


# ---------------------------------------------------------------- 5. the story's order
LINES = {"a": "this is the Clarava lotion and I love it", "b": "also the Serolia Pro is great for my hair", "c": "and the Velvari spray wakes me up"}


def story_case(order, lines=LINES):
    words, t = [], 0.0
    spans = {}
    for k in "abc":
        s0 = t
        for w in lines[k].split():
            words.append({"word": w, "start": t, "end": t + 0.3})
            t += 0.35
        spans[k] = (s0, t)
        t += 0.5
    items, at = {}, 0
    for n, k in enumerate(order):
        a, b = round(spans[k][0] * 30), round(spans[k][1] * 30)
        items[f"itm_{n}"] = {"track": "V1", "asset": "ast_a", "src": {"in": a, "out": b}, "tl": {"in": at, "out": at + b - a}, "label": k}
        at += b - a
    doc = {"sequence": {"rate": "30/1", "duration": at}, "assets": {"ast_a": {"rate": "30/1"}}, "items": items, "captions": {}, "titles": {}}
    mat = {"transcript": {"ast_a": {"words": words}}, "shots": {}, "observe": {}}
    brief = {"offer": "Clarava Body Lotion, Velvari Spring and Serolia Pro"}
    v1 = sorted(items.items(), key=lambda kv: kv[1]["tl"]["in"])
    return {d["code"]: d for d in critic.story_defects(doc, mat, brief, v1, lambda f: f / 30)}


def test_the_story_order_findings_are_the_editors_and_leave_the_hook_alone():
    assert story_case("abc") == {}
    assert set(story_case("acb")) == {"product_order"}, "no line follows on out of place, but the products are reordered"
    d = story_case("cba")                              # the hook (c) is free; "also" (b) then comes before what it follows (a)
    assert d["story_order"]["severity"] == "soft" and d["story_order"]["evidence"]["opens"] == "also" and d["story_order"]["editor_choice"] is True
    assert d["product_order"]["evidence"] == {"cut": ["Serolia", "Clarava"], "reference": ["Clarava", "Serolia"]} and d["product_order"]["editor_choice"]
    assert story_case("bac") == {} or "story_order" not in story_case("bac"), "a hook may open with anything"
    hook = {**LINES, "c": "finally the second day of using it the Serolia Pro"}
    assert "story_order" not in story_case("cab", hook) and "product_order" not in story_case("cab", hook), \
        "a hook that opens with 'finally' or names the second product is not out of order"
    second = {**LINES, "b": "second day of using the Serolia Pro on my hair"}
    assert "story_order" not in story_case("cba", second), "'second day' does not follow on from anything"


# ---------------------------------------------------------------- 6 and 7. a jump in one take, unused demo footage
def take_doc():
    doc, mat = band_doc()
    mat["observe"]["ast_a"]["obs"]["band"] = [0.0] * 40
    doc["sequence"]["duration"] = 120
    doc["items"] = {"itm_1": {"track": "V1", "asset": "ast_a", "src": {"in": 0, "out": 60}, "tl": {"in": 0, "out": 60}, "label": "hook"},
                    "itm_2": {"track": "V1", "asset": "ast_a", "src": {"in": 90, "out": 150}, "tl": {"in": 60, "out": 120}, "label": "product"}}
    return doc, mat


def v1_of(doc):
    return sorted(((k, x) for k, x in doc["items"].items() if x["track"] == "V1"), key=lambda kv: kv[1]["tl"]["in"])


def test_a_jump_inside_a_sentence_is_reported_with_a_cutaway_over_the_join():
    doc, mat = take_doc()                              # one sentence with no ending: the cut skips 1 s of it
    d = critic.jump_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30)
    assert len(d) == 1 and d[0]["severity"] == "soft" and d[0]["evidence"]["skip_s"] == 1.0
    assert d[0]["editor_choice"] is True, "offered to the editor, never applied by the repair pass on its own"
    op = d[0]["repair"]["ops"][0]
    assert op["track"] == "V2" and op["tl"] == {"in": 48, "out": 78} and op["audio"]["from"] == "none"
    doc["items"]["itm_2"]["src"] = {"in": 60, "out": 120}
    assert critic.jump_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30) == [], "the take runs on: no jump"


def test_a_join_a_cutaway_covers_even_in_part_is_not_a_jump_and_repairs_never_reuse_footage():
    doc, mat = take_doc()
    doc["items"]["itm_9"] = {"track": "V2", "asset": "ast_a", "src": {"in": 300, "out": 327}, "tl": {"in": 45, "out": 72}}   # -0.5 to +0.4 s
    assert critic.jump_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30) == []
    doc, mat = take_doc()                              # three parts of one take, two jumps: two different cutaways
    doc["sequence"]["duration"] = 150
    doc["items"]["itm_2"].update(src={"in": 90, "out": 120}, tl={"in": 60, "out": 90})
    doc["items"]["itm_3"] = {"track": "V1", "asset": "ast_a", "src": {"in": 150, "out": 210}, "tl": {"in": 90, "out": 150}}
    mat["transcript"]["ast_a"]["words"] = [{"word": "hi", "start": 0.2 + 0.4 * k, "end": 0.5 + 0.4 * k} for k in range(17)]
    mat["shots"]["ast_a"]["shots"] += [{"start_s": 17, "end_s": 22}]
    d = critic.jump_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30)
    assert len(d) == 2 and d[0]["repair"]["ops"][0]["src"]["in"] != d[1]["repair"]["ops"][0]["src"]["in"]


def clean_cut():
    """A good testimonial cut: four whole sentences of one take in the speaker's order, 2 s left out between the first
    lines and a 0.6 s breath between the last two, nothing said about showing the product."""
    text = ["I struggled with dry skin for years.", "Then I found the Clarava lotion.", "It feels light and it lasts all day.",
            "Honestly my skin has never been softer."]
    words, spans, t = [], [], 0.0
    for k, line in enumerate(text):
        s0 = t
        for w in line.split():
            words.append({"word": w, "start": round(t, 2), "end": round(t + 0.3, 2)})
            t += 0.35
        spans.append((s0, t - 0.05))
        t += 2.0 if k < 2 else 0.6
    items, at = {}, 0
    for k, (a, b) in enumerate(spans):
        fa, fb = round(a * 30), round(b * 30)
        items[f"itm_{k}"] = {"track": "V1", "asset": "ast_a", "src": {"in": fa, "out": fb}, "tl": {"in": at, "out": at + fb - fa}}
        at += fb - fa
    doc = {"sequence": {"rate": "30/1", "duration": at}, "assets": {"ast_a": {"rate": "30/1", "name": "a.mov"}}, "items": items, "captions": {}, "titles": {}}
    n = int(t / 0.5) + 4
    obs = {"step_s": 0.5, "band": [0.0] * n, "luma": [0.5] * n, "motion": [0.01] * n, "sharp": [0.05] * n}
    mat = {"transcript": {"ast_a": {"words": words}}, "observe": {"ast_a": {"obs": obs}},
           "shots": {"ast_a": {"shots": [{"start_s": round(t + 1, 2), "end_s": round(t + 6, 2)}]}}}     # silent b-roll left out: the editor's choice
    return doc, mat


def test_a_clean_in_order_testimonial_cut_has_no_editorial_findings():
    doc, mat = clean_cut()
    brief = {"offer": "Clarava Body Lotion"}
    v1, sec = v1_of(doc), (lambda f: f / 30)
    assert critic.jump_defects(doc, mat, brief, v1, sec) == []
    assert critic.story_defects(doc, mat, brief, v1, sec) == []
    assert critic.unused_demo_defects(doc, mat, brief, v1, sec) == []
    assert critic.story_defects({**doc, "items": {}}, mat, {"offer": "Clarava Lotion and Serolia Pro"}, [], sec) == [], "an empty cut has no story"


def test_an_unpunctuated_take_is_read_by_its_lines():
    doc, mat = clean_cut()
    for w in mat["transcript"]["ast_a"]["words"]:
        w["word"] = w["word"].rstrip(".")
    v1 = v1_of(doc)
    assert critic.jump_defects(doc, mat, {}, v1, lambda f: f / 30) == [], "joins between whole lines, read by the pauses"


def demo_case(cue, at=8.0):
    doc, mat = take_doc()
    mat["transcript"]["ast_a"]["words"] += [{"word": w, "start": at + 0.3 * k, "end": at + 0.2 + 0.3 * k} for k, w in enumerate(cue.split())]
    return doc, mat, critic.unused_demo_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30)


def test_a_line_that_says_it_shows_the_product_left_out_is_reported_with_the_footage_after_it():
    doc, mat, d = demo_case("let me show you the texture")
    assert len(d) == 1 and d[0]["code"] == "unused_demo" and d[0]["severity"] == "soft" and d[0]["editor_choice"] is True
    assert d[0]["evidence"]["silent"] == [["ast_a", 10.0, 16.0]] and d[0]["evidence"]["said"][0][1] == 8.0
    op = d[0]["repair"]["ops"][0]
    assert op["track"] == "V2" and op["src"]["in"] == 300 and op["audio"]["from"] == "none"


@pytest.mark.parametrize("said", ["this is rubbish honestly", "pumpkin spice latte season", "I was applying for jobs", "look at my face",
                                  "the texture is lovely", "it has drops of oil", "I apply it every morning", "watch me fail at this",
                                  "I'll show you my dog later", "two drops of rain"])
def test_a_cue_is_matched_word_for_word_and_ordinary_lines_are_not_cues(said):
    assert demo_case(said)[2] == []


def test_silent_footage_with_no_line_about_showing_it_is_not_a_finding():
    doc, mat = take_doc()
    doc["items"]["itm_2"].update(tl={"in": 60, "out": 150}, src={"in": 60, "out": 150})
    assert critic.unused_demo_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30) == []


# ---------------------------------------------------------------- the review settings, the reach order, the title role
def test_the_review_settings_are_policy_data_and_a_policy_may_change_them():
    from luigi.editor import policy
    rv = policy.review({"review": {"jump_min_skip_s": 5.0}})
    assert rv["jump_min_skip_s"] == 5.0 and rv["cover_before_s"] == policy.DEFAULT["review"]["cover_before_s"]
    doc, mat = take_doc()
    assert critic.jump_defects(doc, mat, {}, v1_of(doc), lambda f: f / 30, rv) == [], "a 1 s skip is under this policy's threshold"


def test_an_end_card_tries_the_places_within_reach_first_and_the_render_passes_its_role():
    from luigi.edit.caps.typeset import CLEAR_PLACES, place_order
    from luigi.jobs.render import type_titles
    from luigi.project.timebase import Rate
    order = place_order(0.8, [0.55, 1.0])
    inside = [c for c in order[1:] if 0.55 <= c <= 1.0]
    assert order[0] == 0.8 and order[1:len(inside) + 1] == inside and sorted(order[1:]) == sorted(CLEAR_PLACES)
    assert place_order(0.5) == [0.5, *(c for c in CLEAR_PLACES if c != 0.5)]
    doc = {"titles": {"t1": {"text": "Shop now", "role": "cta", "tl": {"in": 30, "out": 90}}, "t2": {"text": "Clarava", "tl": {"in": 0, "out": 30}}}}
    got = type_titles(doc, Rate.parse("30/1"))
    assert got[0] == {"text": "Clarava", "start": 0.0, "end": 1.0} and got[1]["role"] == "cta"
