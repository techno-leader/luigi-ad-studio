"""B6 pilot fixes (blind review of 7 Dec 2026), part A: what is on screen.

1. Brand and product names: the transcript is corrected from a lexicon, captions keep the names as written, and the
   critic fails a caption or title that spells a name another way.
2. Placement: captions and the end card in the standard look move off faces and the product; what cannot move is
   recorded, and the critic fails it.
3. Double captions: text burned into a take is found, flagged on its lines, and the critic fails Luigi's captions over it.
"""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF  # noqa: E402
from test_b6_editor import draft, make_job, ok  # noqa: E402

from luigi.editor import critic, lexicon, material, observe, policy  # noqa: E402

B = {"offer": "Solaaya Black Lentil Body Booster Oil", "brand": "vyora"}
M = {"brand": "novantica"}  # the sister brand's names come only with its own brand (review of #38)


def words(s: str) -> list[dict]:
    return [{"word": t, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, t in enumerate(s.split())]


def said(ws) -> str:
    return " ".join(w["word"] for w in ws)


# ---------------------------------------------------------------- 1. names
@pytest.mark.parametrize("heard, written", [
    ("this solaya black ground body booster body oil", "this Solaaya Black Lentil body booster body oil"),
    ("The secret, Solea Black Lentel Body Oil Booster.", "The secret, Solaaya Black Lentil Body Oil Booster."),
    ("Meet the Novah Experience, a brand rooted in time", "Meet The Nova Experience, a brand rooted in time"),
    ("Next is the Vyura Mirasati Daily Glow Oil.", "Next is the Vyora Mirasadi Daily Glow Oil."),
    ("Dermabilt Face and Neck Cream.", "Dermabuild Face and Neck Cream."),
    ("And finally, the Claravva Body Lotion.", "And finally, the Clarava Body Lotion."),
    ("its star ingredient is black lentel", "its star ingredient is Black Lentil"),
    ("serolia pro eye contour cream", "Serolia PRO eye contour cream"),
    ("I love Mirasati's glow.", "I love Mirasadi's glow."),
])
def test_names_heard_wrong_are_written_as_the_brand_writes_them(heard, written):
    out = lexicon.fix_words(words(heard), M if any(n in written for n in ("Dermabuild", "Clarava", "Serolia")) else B)
    assert said(out) == written
    assert all(w.get("name") for w in out if w["word"].strip(".,'s") in written.split() and w.get("heard"))


@pytest.mark.parametrize("plain", ["the door was ajar and the ground was black", "a balanced routine for my silver days",
                                   "the ballet was lovely", "see it at thenovaexperience.ca today", "graham crackers are fine"])
def test_ordinary_words_are_never_turned_into_names(plain):
    assert said(lexicon.fix_words(words(plain), B)) == plain


def test_a_name_heard_as_more_words_takes_their_time_and_the_brief_adds_its_own_names():
    out = lexicon.fix_words(words("try cera build tonight"), {**M, "offer": "Dermabuild Face and Neck Cream"})
    assert said(out) == "try Dermabuild tonight" and out[1]["start"] == 0.3 and out[1]["end"] == 0.85 and out[1]["heard"] == "cera build"
    assert "Zentaro" in [e["name"] for e in lexicon.entries({"offer": "Zentaro Hair Oil"})]
    assert said(lexicon.fix_words(words("my zentarro oil"), {"offer": "Zentaro Hair Oil"})) == "my Zentaro oil"


def test_on_screen_text_is_checked_for_the_way_a_name_is_written():
    assert lexicon.misspelt("Solea Black Lentel is great, try Serolia Pro and vyora", B) == [
        {"written": "Solea Black Lentel", "name": "Solaaya Black Lentil"}, {"written": "vyora", "name": "Vyora"}], "Serolia is the sister brand's"
    assert lexicon.misspelt("try Serolia Pro", M) == [], "a difference of case only, each word capitalised"
    assert lexicon.misspelt("Solaaya Black Lentil and Serolia PRO from Vyora, by The Nova Experience", B) == []
    assert lexicon.fix_text("Shop Solea now", B) == "Shop Solaaya now"


def test_split_marks_are_put_back_together():
    out = material.join_marks(words("a three -in -one multi -tasking serum, 90 % natural at thenovaexperience .ca Money -back"))
    assert said(out) == "a three-in-one multi-tasking serum, 90% natural at thenovaexperience.ca Money-back"


def test_caption_pages_keep_names_as_written_and_a_page_starts_with_a_capital_only_at_a_sentence():
    from luigi.edit.caps import typeset as T
    from luigi.edit.registry import get

    p = get("type").validate({"placement": "all_916", "fps": 30.0, "page_case": "sentence"})
    w, h = T.zones()["all_916"]["size"]
    rend = T.Renderer(p, w, h, T.scaled_rect("all_916", w, h))
    ws = lexicon.fix_words(words("lately i've been using this solaya black lentil body booster from vyora and it's been such a beautiful addition to my "
                                 "routine. the texture is rich but absorbs so nicely"), B)
    pages = [" ".join(x["text"] for x in pg["words"]) for pg in T.paginate(ws, p, rend.face, rend.maxw())]
    text = " ".join(pages)
    assert "Solaaya Black Lentil" in text and "Vyora" in text
    starts = [pg.split()[0] for pg in pages]
    assert starts[0][0].isupper() and any(s[0].islower() for s in starts[1:]), pages
    assert next(pg for pg in pages if pg.lower().startswith("the texture"))[0] == "T", "a page that starts a sentence keeps its capital"
    p_old = get("type").validate({"placement": "all_916", "fps": 30.0})
    assert all(pg["words"][0]["text"][0].isupper() or pg["words"][0].get("name") for pg in T.paginate(ws, p_old, rend.face, rend.maxw())), \
        "the default look still capitalises every page (except a name that is written in lower case, such as Vyora)"


def test_a_name_is_never_split_across_two_caption_pages():
    from luigi.edit.caps import typeset as T
    from luigi.edit.registry import get

    w, h = T.zones()["all_916"]["size"]
    ws = lexicon.fix_words(words("meet the novah experience a brand rooted in time tested natural ingredients"), B)
    for sentences in ("timing", "punctuation"):
        p = get("type").validate({"placement": "all_916", "fps": 30.0, "sentences": sentences})
        rend = T.Renderer(p, w, h, T.scaled_rect("all_916", w, h))
        pages = [" ".join(x["text"] for x in pg["words"]) for pg in T.paginate(ws, p, rend.face, rend.maxw())]
        assert any("The Nova Experience" in pg for pg in pages), (sentences, pages)


def test_a_long_word_pops_inside_the_safe_zone():
    from PIL import Image

    T, r, w, h = _renderer()
    pg = _page(T, r, "thenovaexperience.com", 1.0, 3.0)
    x0, _, x1, _ = r.rect
    for t in (1.0, 1.03, 1.07, 1.1):
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        box = r.page(im, pg, t)                      # the type box the safe-zone check measures
        assert box and box[0] >= x0 and box[2] <= x1, (t, box, r.rect)


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_={**BRIEF, "offer": "Solaaya Black Lentil Body Booster Oil", "cta": "Shop now"})
    yield j
    j["store"].close()


def _doc_mat(job):
    store = job["store"]
    pid = store.project("job")["id"]
    doc = store.revision(pid)["doc"]
    return pid, doc, material.load(store, pid, doc)


def test_the_critic_fails_a_name_written_another_way_and_repairs_it(job):
    api = job["api"]
    run, d, w = draft(job)
    pid, doc, mat = _doc_mat(job)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    doc["brand"] = "vyora"                              # the project's brand: its pack's names
    bad = copy.deepcopy(doc)
    cap = min(bad["captions"], key=lambda k: bad["captions"][k]["tl"]["in"])
    bad["captions"][cap]["text"] = "My Solaya oil"
    tid = next(iter(bad["titles"]))
    bad["titles"][tid]["text"] = "Shop Solea Black Lentel"
    found = [x for x in critic.inspect(bad, mat, b, policy.load("default"))["defects"] if x["code"] == "name_spelling"]
    assert {x["severity"] for x in found} == {"hard"} and len(found) == 2
    ops = [o for x in found for o in x["repair"]["ops"]]
    assert {(o["op"], o["text"]) for o in ops} == {("caption.set_text", "My Solaaya oil"), ("title.set", "Shop Solaaya Black Lentil")}
    assert [x for x in critic.inspect(doc, mat, b, policy.load("default"))["defects"] if x["code"] == "name_spelling"] == []


# ---------------------------------------------------------------- 2. placement
class _Scene:
    """A face in the upper middle for the whole cut, and a product box from 2 to 3 s across the lower half."""
    def __init__(self, w, h, product=True, face=(0.2, 0.1, 0.8, 0.62)):
        self.w, self.h, self.product = w, h, product
        self.face = (face[0] * w, face[1] * h, face[2] * w, face[3] * h)

    def face_boxes(self, t0, t1):
        return [self.face]

    def object_boxes(self, name, t0, t1):
        return [(0.25 * self.w, 0.5 * self.h, 0.75 * self.w, 0.95 * self.h)] if self.product and t0 < 3 and t1 > 2 else []


def _renderer():
    from luigi.edit.caps import typeset as T
    from luigi.edit.registry import get

    p = get("type").validate({"placement": "all_916", "fps": 30.0})
    w, h = T.zones()["all_916"]["size"]
    return T, T.Renderer(p, w, h, T.scaled_rect("all_916", w, h)), w, h


def _page(T, r, text, a, b):
    ws = [{"word": x, "start": a + i * 0.2, "end": a + i * 0.2 + 0.15} for i, x in enumerate(text.split())]
    pg = T.paginate(ws, r.p, r.face, r.maxw())[0]
    pg["start"], pg["end"] = a, b
    return pg


def test_captions_and_the_end_card_move_off_the_face_and_the_product():
    from luigi.edit.text.scene import overlap

    T, r, w, h = _renderer()
    pages = [_page(T, r, "this oil is so good", 0.0, 1.5), _page(T, r, "look at my skin", 2.0, 2.9)]
    titles = [{"text": "Shop now", "start": 0.5, "end": 1.4}]
    sc = _Scene(w, h, face=(0.25, 0.15, 0.75, 0.42))
    notes = T.keep_clear(r, pages, titles, sc, ["product"], 0.78)
    for it in [*pages, *titles]:
        assert overlap(tuple(it["box"]), sc.face) == 0 and not it.get("covers"), (it, notes)
    assert overlap(tuple(pages[1]["box"]), sc.object_boxes("product", 2.0, 2.9)[0]) == 0
    assert overlap(tuple(titles[0]["box"]), tuple(pages[0]["box"])) == 0, "the end card never sits on a caption"


def test_a_close_up_moves_the_caption_aside_before_it_covers_the_face():
    """Second review of 8 Dec 2026: a block with no clear height goes left or right of the face, in narrower lines."""
    from luigi.edit.text.scene import overlap

    T, r, w, h = _renderer()
    pages = [_page(T, r, "this oil is so good for my skin", 0.0, 1.5)]
    titles = [{"text": "Shop now", "start": 0.2, "end": 1.4}]
    face = (0.36, 0.0, 0.64, 1.0)                      # a face in a tall middle strip: no height is clear
    sc = _Scene(w, h, product=False, face=face)
    T.keep_clear(r, pages, titles, sc, [], 0.78)
    for it in (pages[0], titles[0]):
        assert not it.get("covers") and it["x"] in (0.0, 1.0), it
        assert overlap(tuple(it["box"]), sc.face) == 0
    assert len(pages[0]["lines"]) >= 2, "the page is broken into narrower lines to fit beside the face"
    from PIL import Image

    im = Image.new("RGBA", (w, h))
    r.page(im, pages[0], 0.5)
    ys, xs = __import__("numpy").where(__import__("numpy").asarray(im)[:, :, 3] > 40)
    drawn = (xs.min(), ys.min(), xs.max(), ys.max())
    assert overlap(drawn, (sc.face[0] + 20, sc.face[1], sc.face[2] - 20, sc.face[3])) == 0, "drawn beside the face, where it was placed"


def tried_batches(ids):
    return [{"new_rev": 3, "ops": [{"op": "title.set", "id": "ttl_1", "repairs": i} for i in ids]}, {"new_rev": 9, "ops": [{"op": "x", "repairs": "later"}]}]


def test_text_that_cannot_move_is_marked_and_the_repair_pass_tries_first(tmp_path):
    T, r, w, h = _renderer()
    pages = [_page(T, r, "this oil is so good for my skin", 0.0, 1.5)]
    notes = T.keep_clear(r, pages, [], _Scene(w, h, product=False, face=(0.0, 0.0, 1.0, 1.0)), [], 0.78)
    assert pages[0]["covers"] == ["face"] and "covers the face" in notes[0]
    master = tmp_path / "cut_9x16_h264.mp4"
    master.write_bytes(b"")
    (tmp_path / "cut_9x16_caption_layout.json").write_text(json.dumps({"pages": [{"start": 0.0, "end": 1.5, "lines": ["this oil is so good"], "covers": ["face"]}],
                                                                       "titles": [{"text": "Shop now", "start": 9.0, "end": 11.0, "covers": ["product"]}]}))
    ws = [{"w": t, "in": 9 * k, "out": 9 * k + 8} for k, t in enumerate("this oil is so good".split())]
    doc = {"captions": {"cap_1": {"tl": {"in": 0, "out": 45}, "text": "this oil is so good", "words": ws}},
           "titles": {"ttl_1": {"tl": {"in": 270, "out": 330}, "text": "Shop now"}}}
    found = critic.placement_defects(doc, master, lambda fr: fr / 30)
    # Ravindra, 8 Dec 2026: a defect the repair pass must try to fix first (shorter pages, a smaller title)
    assert [(x["code"], x["severity"], x["objects"]) for x in found] == [("text_over_face", "hard", ["cap_1"]), ("text_over_product", "hard", ["ttl_1"])]
    split = found[0]["repair"]["ops"]
    assert [o["op"] for o in split] == ["caption.remove", "caption.add", "caption.add"]
    assert [o["text"] for o in split[1:]] == ["this oil", "is so good"] and split[1]["tl"]["out"] == split[2]["tl"]["in"] == 18
    assert found[1]["repair"]["ops"] == [{"op": "title.set", "id": "ttl_1", "style": {"size": 48},
                                          "repairs": {"defect": found[1]["id"], "code": "text_over_product", "range_s": [9.0, 11.0], "objects": ["ttl_1"]}}]
    assert all(o["repairs"]["defect"] == found[0]["id"] for o in split), "the attempt is recorded with the change itself"
    # tried with no edit run open: known from the project's history up to the revision inspected
    assert critic.tried_in_history(tried_batches([found[0]["id"]]), 5) == {found[0]["id"]}
    # it survived its repair: soft from then on, for the person
    rep = {"defects": found, "counts": {}}
    critic.after_repair(rep, {found[0]["id"]})
    assert [(x["code"], x["severity"], bool(x["repair"])) for x in rep["defects"]] == [("text_over_face", "soft", False), ("text_over_product", "hard", True)]
    assert rep["counts"]["soft"] == 1 and rep["counts"]["hard"] == 1 and "soft_after_repair" not in rep["defects"][0]
    # a one-word page has nothing shorter to try: soft at once
    doc["captions"]["cap_1"]["words"] = ws[:1]
    assert critic.placement_defects(doc, master, lambda fr: fr / 30)[0]["severity"] == "soft"



def test_a_repair_counts_only_for_its_own_caption_and_not_once_undone(tmp_path):
    """Review of 8 Dec 2026: tried per caption (code and time range), per revision, and cleared by an undo."""
    master = tmp_path / "cut_9x16_h264.mp4"
    master.write_bytes(b"")
    lay = {"pages": [{"start": 0.0, "end": 1.5, "lines": ["this oil is so good"], "covers": ["face"]},
                     {"start": 6.0, "end": 7.5, "lines": ["it really works for me"], "covers": ["face"]}], "titles": []}
    (tmp_path / "cut_9x16_caption_layout.json").write_text(json.dumps(lay))
    wa = [{"w": t, "in": 9 * k, "out": 9 * k + 8} for k, t in enumerate("this oil is so good".split())]
    wb = [{"w": t, "in": 180 + 9 * k, "out": 180 + 9 * k + 8} for k, t in enumerate("it really works for me".split())]
    doc = {"captions": {"cap_1": {"tl": {"in": 0, "out": 45}, "text": "this oil is so good", "words": wa},
                        "cap_2": {"tl": {"in": 180, "out": 225}, "text": "it really works for me", "words": wb}}, "titles": {}}
    found = critic.placement_defects(doc, master, lambda fr: fr / 30)
    assert [x["objects"] for x in found] == [["cap_1"], ["cap_2"]] and found[0]["id"] != found[1]["id"], "one defect per page"
    repair = {"id": "b1", "new_rev": 4, "ops": found[0]["repair"]["ops"]}
    # after the repair, the first page (now split: the first half still on the face) and the second page, never tried
    lay["pages"][0] = {"start": 0.0, "end": 0.6, "lines": ["this oil"], "covers": ["face"]}
    (tmp_path / "cut_9x16_caption_layout.json").write_text(json.dumps(lay))
    doc["captions"] = {"cap_3": {"tl": {"in": 0, "out": 18}, "text": "this oil", "words": wa[:2]}, "cap_2": doc["captions"]["cap_2"]}
    again = critic.placement_defects(doc, master, lambda fr: fr / 30)
    tried = critic.tried_in_history([repair], 4, again)
    assert tried == {again[0]["id"]}, "the split page was tried; the other page was not"
    assert critic.tried_in_history([repair], 3, again) == set(), "per revision: not before the repair"
    rep = critic.after_repair({"defects": again}, tried)
    assert [x["severity"] for x in rep["defects"]] == ["soft", "hard"], "the untried page still gets its repair"
    undo = {"id": "b2", "new_rev": 5, "undo_of": "b1", "ops": []}
    assert critic.tried_in_history([repair, undo], 5, again) == set(), "an undone repair is not counted"
    assert critic.tried_in_history([repair, undo], 4, again) == {again[0]["id"]}
    # by block, wherever a later edit moved it: the repair made cap_3 (its applied add carries the id), now 5 s later
    mark = repair["ops"][0]["repairs"]
    repair["ops"] = [{"op": "caption.remove", "id": "cap_1", "repairs": mark}, {"op": "caption.add", "id": "cap_3", "repairs": mark},
                     {"op": "caption.add", "id": "cap_4", "repairs": mark},
                     {"op": "caption.add", "id": "cap_7", "tl": {"in": 300, "out": 330}, "text": "another"}]   # same change, not the repair
    repair["inverse"] = [{"op": "caption.remove", "id": "cap_7"}, {"op": "caption.remove", "id": "cap_4"}, {"op": "caption.remove", "id": "cap_3"},
                         {"op": "caption.restore", "id": "cap_1"}]
    same_change = {"id": "z", "code": "text_over_face", "objects": ["cap_7"], "range_s": [10.0, 11.0]}
    assert critic.tried_in_history([repair], 4, [same_change], {"captions": {"cap_3": {}, "cap_7": {}}, "titles": {}}) == set(), \
        "a caption another op of the same change made was not tried"
    moved = {"id": "x", "code": "text_over_face", "objects": ["cap_3"], "range_s": [5.0, 5.6]}
    other = {"id": "y", "code": "text_over_face", "objects": ["cap_9"], "range_s": [0.0, 0.6]}
    doc_now = {"captions": {"cap_3": {}, "cap_9": {}}, "titles": {}}
    assert critic.tried_in_history([repair], 4, [moved, other], doc_now) == {"x"}, \
        "the moved page is the one tried; a new page at the old time is not"
    rebuilt = {"captions": {"cap_9": {}}, "titles": {}}
    assert critic.tried_in_history([repair], 4, [other], rebuilt) == {"y"}, "captions rebuilt: the time range is all there is"


def test_the_project_render_asks_the_caption_pass_to_keep_clear_of_faces_and_the_product():
    from luigi.jobs.render import product_prompt

    assert product_prompt({"brief": {"offer": "Clarava Body Lotion"}}) == "bottle"
    assert product_prompt({"brief": {"offer": "Dermabuild Face and Neck Cream"}}) == "jar"
    assert product_prompt({"brief": {"offer": "Serolia PRO eye cream"}}) == "tube"
    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert 'params["type"]["keep_clear"] = "face_product"' in src and '"detect": True' in src


# ---------------------------------------------------------------- 3. double captions
DET = {"size": [1080, 1920], "frames": [
    *({"t": 2.0 * k, "boxes": [{"box": [200, 1480, 880, 1570], "score": 0.6}]} for k in range(5)),          # a strip of words low in the frame
    {"t": 10.0, "boxes": [{"box": [0, 0, 1080, 1920], "score": 0.7}]},                                       # the whole frame: not a caption
    {"t": 12.0, "boxes": [{"box": [300, 500, 500, 1400], "score": 0.6}]},                                    # a bottle: tall, not a strip
    {"t": 14.0, "boxes": [{"box": [100, 300, 980, 380], "score": 0.6}]}]}                                    # one strip alone: not captions


def test_burned_in_captions_are_strips_of_text_that_come_back():
    tx = observe.bands_from(DET)
    assert [b["t"] for b in tx["bands"]] == [0.0, 2.0, 4.0, 6.0, 8.0] and tx["samples"] == 8
    obs = {"step_s": 0.5, "luma": [], "text": tx}
    assert observe.text_share(obs, 0.0, 8.0) == 1.0 and observe.text_share(obs, 10.0, 14.0) == 0.0
    assert observe.text_share({"step_s": 0.5}, 0.0, 8.0) is None, "not looked for is not the same as none found"


def test_a_take_with_burned_in_captions_is_flagged_avoided_and_fails_under_our_captions(job):
    api = job["api"]
    run, d, w = draft(job)
    pid, doc, mat = _doc_mat(job)
    aid = next(it["asset"] for it in doc["items"].values() if it["track"] == "V1")
    mat["observe"].setdefault(aid, {"evidence": "evd_x", "obs": {"step_s": 0.5, "luma": [0.5] * 40, "motion": [0.01] * 40, "sharp": [0.05] * 40, "audio": None}})
    mat["observe"][aid]["obs"]["text"] = {"step_s": 2.0, "samples": 8, "bands": [{"t": 2.0 * k, "box": [0.2, 0.77, 0.8, 0.82]} for k in range(8)]}
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    found = [x for x in critic.inspect(doc, mat, b, policy.load("default"))["defects"] if x["code"] == "double_captions"]
    assert found and found[0]["severity"] == "hard" and found[0]["repair"] is None
    cands = material.candidates(job["store"], pid, doc, b, mat)
    assert all("burned text" in ln["flags"] for ln in cands["lines"] if ln["asset"] == aid)
    from luigi.editor import blueprint
    chk = blueprint.check(d["blueprint"], doc, b, policy.load("default"), mat)
    assert any("burned into the picture" in x for x in chk["warnings"])


# ================================================================ part B: the shape of the cut, colour, the brand guide
def _w(text, start=0.0, step=0.3):
    return [{"word": t, "start": round(start + i * step, 3), "end": round(start + i * step + 0.25, 3)} for i, t in enumerate(text.split())]


def test_openers_closers_and_repeats_are_recognised():
    assert material.line_kind("so today i'm sharing two botanical gems") == "intro"
    assert material.line_kind("Hi everyone, welcome back") == "intro"
    assert material.line_kind("get this cream, don't blame me if it sells out") == "closing"
    assert material.line_kind("check out my neck and jaw") is None, "a creator showing her skin is not a call to action"
    assert material.line_kind("So get this, it looks like a concealer") is None, "\"get this\" is \"listen to this\", not a call to action"
    assert material.line_kind("let me tell you why this is a total hit") is None
    assert material.near_repeat("especially when it's feeling dry or a little dull", "and helps nourish the skin, especially when it's feeling dry or a little dull.")
    assert not material.near_repeat("It keeps my arms and my legs", "put it all over my arms and my legs, rub it in, give it a few minutes")


def test_sentence_boundaries_are_read_from_punctuation_or_pauses():
    ws = _w("Hello there. I love this oil it works. And then")
    assert material.boundary(ws, 0.55, 2.2) == (True, False)
    assert material.boundary(ws, 2.3, 3.0) == (True, True)
    loose = _w("so i love it", 0.0) + _w("and it is great", 3.0)          # no punctuation: a long pause ends a sentence
    assert material.boundary(loose, 0.0, 1.2) == (True, True)


def _shape_case(texts, brief=None, starts=None, ends=None):
    """Beats one per text, each its own take, with words that end in a full stop unless `ends` says otherwise."""
    doc = {"sequence": {"rate": "30"}, "assets": {}}
    mat = {"transcript": {}}
    beats, said = [], {}
    for k, t in enumerate(texts):
        aid = f"a{k}"
        body = t if (ends is None or ends[k]) else t.rstrip(".")
        prefix = "" if (starts is None or starts[k]) else "and "
        words = _w((prefix + body).strip())
        if ends is not None and not ends[k]:
            words += _w("more words", words[-1]["end"] + 0.05)
        doc["assets"][aid] = {"rate": "30", "frames": 9999}
        mat["transcript"][aid] = {"evidence": "e", "words": words}
        a = round((0.3 * len(prefix.split())) * 30)
        b = round((words[len((prefix + body).split()) - 1]["end"] + 0.02) * 30)
        beats.append({"id": f"b{k + 1}", "asset": aid, "src": {"in": a, "out": b}})
        said[f"b{k + 1}"] = body
    from luigi.editor import blueprint

    return blueprint.shape_problems(beats, said, mat, brief or {}, doc)


def test_the_shape_of_a_creator_ad_is_checked():
    from luigi.editor import blueprint  # noqa: F401

    good = _shape_case(["I found a cream I love.", "Mirasadi is my daily glow oil.", "It sinks in fast.", "Grab yours before it sells out."], {"lead_product": "Mirasadi"})
    assert good == []
    codes = lambda out: sorted(x["code"] for x in out)  # noqa: E731
    assert codes(_shape_case(["I found a cream I love.", "So today I'm sharing my routine.", "It works."])) == ["intro_mid_cut"]
    assert codes(_shape_case(["Grab yours before it sells out.", "I found a cream I love.", "It works."])) == ["closing_early"]
    assert codes(_shape_case(["I found a cream I love.", "It sinks in fast and smells great.", "Honestly it sinks in fast and smells great."])) == ["repeated_line"]
    assert codes(_shape_case(["I found a cream I love.", "It works.", "Nice.", "Truly.", "Mirasadi is the name."], {"lead_product": "Mirasadi"})) == ["product_late"]
    sev = {c: [x.get("severity") for x in _shape_case(t, b)] for c, t, b in (
        ("intro_mid_cut", ["I found a cream I love.", "So today I'm sharing my routine.", "It works."], None),
        ("product_late", ["I found a cream I love.", "It works.", "Nice.", "Truly.", "Mirasadi is the name."], {"lead_product": "Mirasadi"}))}
    assert sev == {"intro_mid_cut": ["warning"], "product_late": ["warning"]}, "where lines go and what is named early are the editor's call (8 Dec 2026)"
    cut = _shape_case(["I found a cream I love.", "It works."], ends=[True, False])
    assert [(x["code"], x.get("severity")) for x in cut] == [("mid_sentence_end", None)], "a sentence cut off is still a problem"


def _line(i, aid, a, b, text, starts=True, ends=True, roles=None, kind=None):
    r = {"hook": 0.1, "problem": 0.0, "proof": 0.3, "product": 0.1, "cta": 0.0, "step": 0.0, **(roles or {})}
    return {"id": f"ln_{aid}_{i:03d}", "kind": "line", "asset": aid, "evidence": ["e"], "src": {"in": int(a * 30), "out": int(b * 30), "in_s": a, "out_s": b},
            "seconds": round(b - a, 3), "text": text, "words": len(text.split()), "roles": r, "confidence": 0.9, "flags": [], "starts_sentence": starts,
            "ends_sentence": ends, "opens_or_closes": kind}


def test_the_rule_based_draft_keeps_one_take_in_order_and_names_the_product_early():
    from luigi.editor import blueprint

    take = [_line(0, "A", 0, 3, "hi everyone so today i'm sharing my two favourites", kind="intro", roles={"hook": 0.6}),
            _line(1, "A", 3.2, 9, "first up is a body lotion for very dry skin that I use every day", kind="intro"),
            _line(2, "A", 9.2, 15, "it sinks in fast and leaves my skin so soft all day long"),
            _line(3, "A", 15.2, 21, "Next is the Mirasadi daily glow oil with saffron and rose", roles={"product": 0.8}),
            _line(4, "A", 21.2, 27, "two or three drops in the morning and my skin looks so bright"),
            _line(5, "A", 27.2, 33, "it is light and natural and I love how it smells every time"),
            _line(6, "A", 33.2, 39, "you can find both of them at the Nova Experience website"),
            _line(7, "A", 39.2, 42, "they are so worth trying for yourself", kind="closing", roles={"cta": 0.6})]
    other = [_line(k, "B", 2 + 6 * k, 7 + 6 * k, f"another take line number {k} about the lotion") for k in range(6)]
    cands = {"lines": take + other, "shots": [], "assets": {"A": {"kind": "video", "spoken_words": 90}, "B": {"kind": "video", "spoken_words": 60}}}
    brief = {"recipe": "testimonial_ad", "duration_s": {"min": 25, "max": 45}, "lead_product": "Mirasadi", "cta": "Shop now", "source": {"cta": "stated"}}
    bp = blueprint.draft(cands, brief, {})["blueprint"]
    used = [b["line"] for b in bp["beats"]]
    assert {b["asset"] for b in bp["beats"]} == {"A"}, "one take"
    assert used == sorted(used), "in the order it was said"
    assert used[0] == "ln_A_000" and used[1] == "ln_A_003", "the opener, then straight to the product"
    assert bp["beats"][-1]["role"] == "cta" and used[-1] == "ln_A_007", "the closer closes"
    assert "ln_A_001" not in used, "an opener said later is not used"
    assert bp["titles"] and not [c for c in bp["choices"] if c["id"] == "end_card"], "a stated end line is built"
    # B6 round three: in a one-take draft too, the policy's default end card is the editor's choice after a spoken call to action
    take[7] = _line(7, "A", 39.2, 42, "go get yours, the link is in my bio", kind="closing", roles={"cta": 1.0})
    by_policy = blueprint.draft({**cands, "lines": take + other}, {**brief, "source": {"cta": "policy"}}, {})["blueprint"]
    assert by_policy["beats"][-1]["role"] == "cta" and by_policy["titles"] == [] and [c for c in by_policy["choices"] if c["id"] == "end_card"]


def test_a_blank_strip_in_the_picture_is_measured():
    import numpy as np

    f = np.full((64, 64), 0.5, np.float32)
    f[:, ::2] = 0.3                                        # a picture with detail in every row
    band = f.copy()
    band[48:, :] = 0.97                                    # the bottom quarter a flat white strip
    wall = f.copy()
    wall[:16, :] = 0.55                                    # a plain mid-grey wall at the top: not a strip
    assert observe.blank_band(band) == 0.25 and observe.blank_band(wall) == 0.0 and observe.blank_band(f) == 0.0
    obs = {"step_s": 0.25, "luma": [0.5] * 8, "motion": [0.01] * 8, "sharp": [0.05] * 8, "band": [0.25] * 4 + [0.0] * 4}
    assert observe.window(obs, 0.0, 1.0)["blank_band_share"] == 1.0 and observe.window(obs, 1.0, 2.0)["blank_band_share"] == 0.0


def test_every_delivery_is_sdr_rec709(monkeypatch, tmp_path):
    from luigi.edit.caps import deliver, probe

    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "arib-std-b67", "primaries": "bt2020", "matrix": "bt2020nc", "range": "tv"})
    assert deliver.to_sdr("x.mov").startswith("zscale=tin=arib-std-b67") and "tonemap=" in deliver.to_sdr("x.mov")
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "smpte170m", "primaries": "bt470bg", "matrix": "bt470bg", "range": "tv"})
    assert deliver.to_sdr("x.mov").startswith("scale=in_color_matrix=bt601:out_color_matrix=bt709")
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "bt709", "primaries": "bt709", "matrix": "bt709", "range": "tv"})
    assert deliver.to_sdr("x.mov") == ""
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "bt2020-10", "primaries": "bt2020", "matrix": "bt2020nc", "range": "tv"})
    f = deliver.to_sdr("x.mov")
    assert f.startswith("zscale=tin=bt2020-10") and "zscale=p=bt709" in f and "tonemap" not in f, "BT.2020 SDR: a gamut conversion, no tone map"
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "unknown", "primaries": "unknown", "matrix": "bt2020nc", "range": "tv"})
    f = deliver.to_sdr("x.mov")
    assert "pin=bt2020" in f and "unknown" not in f, "primaries that probe as unknown: the matrix says BT.2020"
    from luigi.edit.caps import ingest
    from luigi.edit.contract import CapabilityError

    monkeypatch.setattr(ingest, "has_filter", lambda name: False)
    for hdr in ({"transfer": "arib-std-b67", "primaries": "bt2020", "matrix": "bt2020nc"}, {"transfer": "bt709", "primaries": "bt2020", "matrix": "bt2020nc"}):
        monkeypatch.setattr(probe, "read", lambda p, hdr=hdr: hdr)
        with pytest.raises(CapabilityError, match="zscale"):
            deliver.to_sdr("x.mov")
    src = (Path(__file__).resolve().parents[1] / "luigi" / "edit" / "caps" / "deliver.py").read_text()
    assert src.count("{SDR_TAGS},format=yuv4") >= 4, "the conform, both masters and the review copy all tag their frames"
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "arib-std-b67", "primaries": "bt2020", "matrix": "bt709"})
    assert [x["code"] for x in critic.colour_defects(tmp_path / "m.mp4")] == ["not_sdr"]
    monkeypatch.setattr(probe, "read", lambda p: {"transfer": "bt709", "primaries": "bt709", "matrix": "bt709"})
    assert critic.colour_defects(tmp_path / "m.mp4") == []


def test_the_cut_ends_on_a_fade():
    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert 'sound.setdefault("tail_fade", 0.35)' in src and 'sound["tail_from"]' in src, "after the last word, and a sound plan may set its own"
    from luigi.edit.registry import get
    from luigi.project import sounddesign as SD

    assert get("sound").validate({"tail_fade": 0.35, "tail_from": 9.8})["tail_from"] == 9.8
    assert SD.sound_params({"end_fade": 0}, False, False, False)["tail_fade"] == 0.0 and "tail_fade" not in SD.sound_params({}, False, False, False)


@pytest.mark.slow
def test_the_end_fade_never_touches_the_last_word(tmp_path):
    import numpy as np

    from luigi.edit import run
    from luigi.edit import synth as S
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    sr, n = 48000, 48000 * 2
    t = np.arange(n) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    v, src = tmp_path / "v.mp4", tmp_path / "talk.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=96x160:r=10:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", media_arg(v)])
    w = S.write_wav(tmp_path / "v.wav", np.stack([tone, tone], 1))
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(v), "-i", media_arg(w), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le",
                "-shortest", media_arg(src.with_suffix(".mov"))])
    r = run("sound", {"src": src.with_suffix(".mov")}, {"tail_fade": 0.35, "tail_from": 1.86, "bed": None, "sfx": {"cuts": ""}}, cache_root=tmp_path / "c")
    raw = tmp_path / "mix.f32"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(r.files["mix"]), "-ac", "1", "-ar", str(sr), "-f", "f32le", media_arg(raw)])
    y = np.abs(np.fromfile(raw, dtype=np.float32))
    before, word_end, after = y[int(1.6 * sr):int(1.7 * sr)].mean(), y[int(1.80 * sr):int(1.85 * sr)].mean(), y[int(1.97 * sr):int(1.99 * sr)].mean()
    assert word_end > 0.85 * before, "the last word (to 1.86 s) plays at full level; the fade starts after it"
    assert after < 0.5 * before, "and the cut still ends on a fade"
    r2 = run("sound", {"src": src.with_suffix(".mov")}, {"tail_fade": 0.35, "tail_from": 1.9999, "bed": None, "sfx": {"cuts": ""}}, cache_root=tmp_path / "c2")
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(r2.files["mix"]), "-ac", "1", "-ar", str(sr), "-f", "f32le", media_arg(raw)])
    y2 = np.abs(np.fromfile(raw, dtype=np.float32))
    assert y2[-48:].mean() < 0.5 * y2[int(1.9 * sr):int(1.95 * sr)].mean(), "a word to the last sample still gets a short fade, never an abrupt stop"
    assert y2[int(1.95 * sr):int(1.97 * sr)].mean() > 0.85 * before, "and only the last ~25 ms"


def test_with_no_word_times_the_end_fade_is_short():
    from types import SimpleNamespace

    from luigi.jobs import render

    assert render._last_word_end(SimpleNamespace(), {}, [{"end": 9.5}, {"end": 9.8}], None) == 9.8
    assert render._last_word_end(SimpleNamespace(), {"assets": {}}, [], None) is None, "no captions and no transcript store"
    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert 'sound["tail_fade"] = min(float(sound["tail_fade"]), SHORT_FADE_S)' in src and render.SHORT_FADE_S <= 0.06


GUIDE = {"guide": {"source": "test data", "rules": [
    {"id": "mirasadi_day", "match": r"\b(night|evening)\b", "products": ["Mirasadi"], "severity": "stop", "why": "Mirasadi is a day oil"},
    {"id": "natural_100", "match": r"100\s*%\s*natural", "severity": "watch", "why": "the guide says 90%+ natural origin"}],
    "store_urls": {"eu": "thenovaexperience.eu"}}}


def test_lines_are_checked_against_the_brand_guide():
    from luigi.editor import guide

    k = {"lead_product": "Mirasadi", "market": "eu"}
    assert [f["rule"] for f in guide.findings("two drops in the morning or night", GUIDE, k)] == ["mirasadi_day"]
    assert guide.findings("two drops in the morning or night", GUIDE, {"lead_product": "Clarava"}) == [], "a rule about a product applies only when it is there"
    assert [(f["rule"], f["severity"]) for f in guide.findings("vegan and 100 % natural", GUIDE, k)] == [("natural_100", "watch")]
    assert [f["rule"] for f in guide.findings("find it at thenovaexperience.ca", GUIDE, k)] == ["store_url"]
    assert guide.findings("find it at thenovaexperience.eu", GUIDE, k) == []
    from luigi.edit.product import models as MR
    assert MR.entries()["dermabuild_jar"]["brand"] == MR.entries()["serolia_pro_15g"]["brand"] == "A.Novantica Botanica", "Dermabuild is a Novantica product"
    assert guide.findings("anything at all", {}, k) == [], "no guide on file: nothing is found"
    from luigi.editor.plan import claims_table
    rows = claims_table({"beats": [{"id": "b1", "role": "proof", "text": "two drops in the morning or night", "text_origin": "source"},
                                   {"id": "b2", "role": "proof", "text": "vegan and 100% natural", "text_origin": "source"}]}, k, GUIDE)
    assert [r["status"] for r in rows] == ["STOP", "WATCH"] and "Mirasadi is a day oil" in rows[0]["why"]


def test_the_product_name_title_is_the_editors_choice_not_a_rule():
    """Ravindra, 8 Dec 2026: no length or position rule adds the name title. The draft offers it in `choices`."""
    from luigi.editor import blueprint

    take = [_line(0, "A", 0, 6, "I found a cream that changed everything for me"),
            _line(1, "A", 6.2, 12, "it sinks in fast and leaves my skin so soft all day long"),
            _line(2, "A", 12.2, 18, "my neck and jaw look firmer and smoother every single day"),
            _line(3, "A", 18.2, 24, "the texture is divine, almost like liquid silk on my skin"),
            _line(4, "A", 24.2, 30, "honestly the best thing I have used in a really long time"),
            _line(5, "A", 30.2, 36, "it is called Dermabuild and you should try it today", kind="closing", roles={"cta": 0.6})]
    cands = {"lines": take, "shots": [], "assets": {"A": {"kind": "video", "spoken_words": 60}}}
    brief = {"recipe": "testimonial_ad", "duration_s": {"min": 25, "max": 45}, "lead_product": "Dermabuild", "cta": "Shop now", "source": {"cta": "stated"}}
    bp = blueprint.draft(cands, brief, {})["blueprint"]
    assert not [t for t in bp["titles"] if t["role"] == "label"], "the draft adds no name title by itself"
    ch = {c["id"]: c for c in bp["choices"]}["name_title"]
    assert ch["facts"]["first_named_s"] is not None and ch["facts"]["first_named_s"] > ch["facts"]["cut_s"] / 3
    t = ch["title"]
    assert t["text"] == "Dermabuild" and t["origin"] == "brief" and t["beat"] in [b["id"] for b in bp["beats"][:2]]
    import inspect
    assert "NAME_TITLE_MIN_S" not in inspect.getsource(blueprint)



def test_a_caption_style_keeps_clear_of_the_whole_face_too(tmp_path, monkeypatch):
    """Review of #37: the project render always sets a caption style, and that path kept off the eyes only."""
    from test_edit_p5 import clip, words

    from luigi.edit import run
    from luigi.edit.caps import typeset as T
    from luigi.edit.text import scene as SC

    src = clip(tmp_path / "v.mp4", 2.0, 270, 480)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("My", 0.1, 0.3), ("skin", 0.3, 0.6), ("just", 0.6, 0.8), ("glows", 0.8, 1.2), ("now.", 1.2, 1.6)])}))
    boxes = {}

    def scene(src, inputs, p, work, w, h, fps, dur, info, notes, has_text):
        face = (0.15 * w, 0.45 * h, 0.85 * w, 0.9 * h)
        boxes["face"] = face
        return SC.Scene(w, h, faces=[(t / 4, [face]) for t in range(9)], eyes=[(t / 4, [(0.2 * w, 0.5 * h, 0.8 * w, 0.56 * h)]) for t in range(9)])

    monkeypatch.setattr(T.Type, "_scene", staticmethod(scene))
    from luigi.edit.text import place as TP

    real, got = TP.place_caption, []

    def spy(*a, **k):
        el, why = real(*a, **k)
        if el is not None:
            got.append(el.type_box())
        return el, why

    monkeypatch.setattr(TP, "place_caption", spy)
    out = {}
    for kc in ("off", "face_product"):
        got.clear()
        run("type", {"src": src, "transcript": tr}, {"preset": "karaoke.dim_to_white", "width": 540, "keep_clear": kc}, cache_root=tmp_path / f"c_{kc}")
        out[kc] = list(got)
    core = T._core(boxes["face"])
    assert any(SC.overlap(tuple(b), core) > 0 for b in out["off"]), "the test's face is where a styled caption sits by default"
    assert out["face_product"] and all(SC.overlap(tuple(b), core) == 0 for b in out["face_product"]), out


def test_a_full_official_name_and_a_line_in_capitals_are_not_misspellings():
    from luigi.editor import lexicon

    assert lexicon.misspelt("Serolia Pro Periorbital Eyemulsion is here", M) == [], "the product's full official name (products.json)"
    assert lexicon.misspelt("SHOP MIRASADI NOW", B) == [] and lexicon.fix_text("SHOP MIRASADI NOW", B) == "SHOP MIRASADI NOW"
    assert lexicon.misspelt("SHOP MIRASATI NOW", B) == [{"written": "MIRASATI", "name": "Mirasadi"}]
    assert lexicon.fix_text("SHOP MIRASATI NOW", B) == "SHOP MIRASADI NOW", "the fix keeps the capitals"
    assert lexicon.misspelt("Serolia Pro eye cream", M) == [], "a difference of case only, each word capitalised"
    assert lexicon.misspelt("Shop MIRASADI now", B) == [{"written": "MIRASADI", "name": "Mirasadi"}], "capitals inside a mixed line are checked"
    assert lexicon.misspelt("serolia pro periorbital eyemulsion", M) == [{"written": "serolia pro periorbital eyemulsion", "name": "Serolia Pro Periorbital Eyemulsion"}]
    assert lexicon.misspelt("love vyora", B) == [{"written": "vyora", "name": "Vyora"}] and lexicon.misspelt("love Vyora", B) == [{"written": "Vyora", "name": "Vyora"}], \
        "a name with its own casing is written only its way"
    w = [{"word": x, "start": 0.0, "end": 0.0} for x in "serolia pro periorbital eyemulsion works".split()]
    assert " ".join(x["word"] for x in lexicon.fix_words(w, M)) == "Serolia Pro Periorbital Eyemulsion works"


def test_the_editor_dismisses_advice_with_a_reason_and_the_draft_rules_are_defaults(job, monkeypatch):
    """Second review of 8 Dec 2026: the draft's line rules are its defaults; the check's advice never fails a
    blueprint, and the agent may dismiss it with a reason."""
    from luigi.editor import blueprint

    run, d, w = draft(job)
    pid, doc, mat = _doc_mat(job)
    b = ok(job["api"].call("get_edit_run", {"project": "job"}))["brief"]
    bp = dict(d["blueprint"], recipe="testimonial_ad")
    beat = bp["beats"][-1]["id"]
    monkeypatch.setattr(blueprint, "shape_problems", lambda *a, **k: [{"code": "repeated_line", "beat": beat, "message": "says it again", "severity": "warning"}])
    base = blueprint.check(bp, doc, b, policy.load("default"), mat)
    assert "says it again" in base["warnings"] and base["dismissed"] == []
    no_why = blueprint.check({**bp, "dismissed": [{"code": "repeated_line"}]}, doc, b, policy.load("default"), mat)
    assert "dismissing repeated_line needs a reason (`why`)" in no_why["problems"]
    ok_ = blueprint.check({**bp, "dismissed": [{"code": "repeated_line", "beat": beat, "why": "she says it better the second time"}]}, doc, b, policy.load("default"), mat)
    assert "says it again" not in ok_["warnings"] and ok_["dismissed"][0]["why"] == "she says it better the second time"
    assert ok_["valid"] == base["valid"], "advice never decides whether a blueprint is valid"
    # the draft's rules are defaults a brief can change
    assert blueprint.DRAFT_DEFAULTS["repeat_keeps"] == "later" and blueprint.DRAFT_DEFAULTS["closer_ends_cut"] is True
    take = [_line(0, "A", 0, 6, "I found a cream that changed everything for me"),
            _line(1, "A", 6.2, 12, "it sinks in fast and leaves my skin so soft all day"),
            _line(2, "A", 12.2, 18, "grab yours before it sells out today, link below", kind="closing", roles={"cta": 0.6}),
            _line(3, "A", 18.2, 24, "my neck and jaw look firmer and smoother every single day"),
            _line(4, "A", 24.2, 30, "honestly the best thing I have used in a really long time")]
    cands = {"lines": take, "shots": [], "assets": {"A": {"kind": "video", "spoken_words": 60}}}
    br = {"recipe": "testimonial_ad", "duration_s": {"min": 15, "max": 35}}
    ends = lambda brief: blueprint.draft(cands, brief, {})["blueprint"]["beats"][-1]["text"]  # noqa: E731
    assert "sells out" in ends(br), "default: the closing line ends the cut"
    assert "long time" in ends({**br, "draft_defaults": {"closer_ends_cut": False}}), "changed for this brief: the take runs on"


def test_a_dismissed_default_reaches_the_critic_and_does_not_escalate(job, monkeypatch):
    """Review of 8 Dec 2026: the editor's dismissals, with their reasons, are carried to the critic and the inspect
    step; a dismissed warning is not put to the person again. A problem cannot be dismissed."""
    from luigi.editor import blueprint, loop

    run, d, w = draft(job)
    store, api = job["store"], job["api"]
    pid, doc, mat = _doc_mat(job)
    b = ok(api.call("get_edit_run", {"project": "job"}))["brief"]
    r = loop.latest(store, pid)
    beat = d["blueprint"]["beats"][-1]["id"]
    item = r["blueprint"]["items"][beat]
    monkeypatch.setattr(blueprint, "shape_problems", lambda *a, **k: [
        {"code": "repeated_line", "beat": item, "message": f"beat {item}: says it again", "severity": "warning"},
        {"code": "mid_sentence_end", "beat": item, "message": f"beat {item}: ends mid-sentence"}])
    pol = policy.load("default")
    why = "she says it better the second time"
    rec = {"code": "repeated_line", "item": item, "why": why}
    rep = critic.inspect(doc, mat, {**b, "recipe": "testimonial_ad"}, pol, None, None,
                         [rec, {"code": "mid_sentence_end", "item": item, "why": "no"}])
    codes = {x["code"] for x in rep["defects"]}
    assert "repeated_line" not in codes and rep["dismissed"] == [{"code": "repeated_line", "objects": [item], "message": f"beat {item}: says it again", "why": why}]
    assert "mid_sentence_end" in codes, "a problem stays, whatever the dismissal"
    plain = critic.inspect(doc, mat, {**b, "recipe": "testimonial_ad"}, pol, None, None, [{**rec, "why": " "}])
    assert "repeated_line" in {x["code"] for x in plain["defects"]}, "no reason, no dismissal"
    other = critic.inspect(doc, mat, {**b, "recipe": "testimonial_ad"}, pol, None, None, [{**rec, "item": "itm_other"}])
    assert "repeated_line" in {x["code"] for x in other["defects"]}, "a dismissal for another line does not cover this one"
    # through the edit tools: the run's blueprint holds the dismissal against the blueprint's beat
    monkeypatch.setattr(blueprint, "shape_problems", lambda *a, **k: [{"code": "repeated_line", "beat": item, "message": "says it again", "severity": "warning"}])
    loop.update(store, r["id"], blueprint={**r["blueprint"], "dismissed": [{"code": "repeated_line", "beat": beat, "why": why}]})
    out = ok(api.call("inspect_revision", {"project": "job"}))
    assert out["dismissed"] and out["dismissed"][0]["why"] == why and "repeated_line" not in {x["code"] for x in out["defects"]}
    assert all(x["id"] for x in out["unresolved"]) and "repeated_line" not in {x["message"] for x in out["unresolved"]}


def test_words_per_caption_page_is_a_default_the_editor_or_the_style_overrides():
    """Review of 8 Dec 2026: 12 words a page is the render's default; the caption style's own count, or the editor's
    (captions.set_style max_words), wins. The measured fit in the safe zone stays the technical floor."""
    from luigi.edit.text import captions as TC
    from luigi.jobs.render import CAPTION_MAX_WORDS, caption_max_words
    from luigi.project.ops import OpError, apply_one

    who = {"kind": "agent", "name": "t"}
    doc = {"brief": {"caption_preset": "karaoke.dim_to_white"}}
    assert caption_max_words(doc) == CAPTION_MAX_WORDS == 12
    undo = apply_one(doc, {"op": "captions.set_style", "max_words": 6}, who)
    assert doc["brief"] == {"caption_preset": "karaoke.dim_to_white", "caption_max_words": 6} and caption_max_words(doc) == 6
    assert undo == [{"op": "captions.set_style", "max_words": 0}]
    apply_one(doc, undo[0], who)
    assert doc["brief"] == {"caption_preset": "karaoke.dim_to_white"}, "undo clears it back to the default"
    with pytest.raises(OpError):
        apply_one(doc, {"op": "captions.set_style", "max_words": 99}, who)
    assert TC.preset("karaoke.dim_to_white", {"max_words": 6})["max_words"] == 6, "the render passes it over the style's own"
    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert '"max_words": caption_max_words(doc)' in src and 'params["type"]["caption"] = {"max_words": caption_max_words(doc)}' in src


def test_captions_follow_the_briefs_language():
    """Review of PR 41: the render passes the brief's language to the caption pass, and a language with no luigi/lang file
    gets no word rules (never the English ones)."""
    from luigi.edit.caps import typeset
    from luigi.edit.registry import get

    src = (Path(__file__).resolve().parents[1] / "luigi" / "jobs" / "render.py").read_text()
    assert '"lang": lang.code_of(doc.get("brief"), doc)' in src
    cap = get("type")
    for code in ("en", "de", "he", "cs"):
        assert cap.validate({"lang": code})["lang"] == code
    with pytest.raises(Exception):
        cap.check(cap.validate({"lang": "English"}))
    assert typeset._words({"lang": "en"}, "caption_weak_end") and not typeset._words({"lang": "de"}, "caption_weak_end")
