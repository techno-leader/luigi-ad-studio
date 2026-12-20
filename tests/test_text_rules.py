"""The text rules from Ravindra's text page (27 Nov 2026): sizes inside each role's range, global floors, faces,
weights and case, legal in the bottom 20%."""
import pytest

from luigi.edit.text import rules
from luigi.edit.text.fonts import Library
from luigi.edit.text.place import place, split_fine
from luigi.edit.text.render import Element, TextItem
from luigi.edit.text.runs import Typesetter

K = 1440 / 1080  # a 1440-wide export


def px_of(style, text="Word", k=K, canvas_k=None):
    ts = Typesetter(Library(), k, base=style, canvas_k=canvas_k)
    return ts.layout(text, 4000, "start").words[0]


def test_rules_file_loads_with_every_role():
    r = rules.rules()
    assert len(r["roles"]) == 36 and r["global"]["minAny"] == 48


@pytest.mark.parametrize("role,size,lo,hi", [("caption", 20, 80, 120), ("caption", 400, 80, 120), ("hook", 10, 112, 128), ("footnote", 10, 44, 48)])
def test_sizes_land_inside_the_role_range_at_1440(role, size, lo, hi):
    w = px_of({"family": "Open Sans", "weight": 600, "size": size, "role": role})
    assert lo <= w.px <= hi


def test_ranges_scale_with_the_canvas():
    w = px_of({"family": "Open Sans", "weight": 600, "size": 1, "role": "caption"}, k=1.0)  # 1080 wide
    assert w.px == round(80 * 1080 / 1440)


def test_a_shrink_step_stops_at_the_role_minimum():
    w = px_of({"family": "Open Sans", "weight": 600, "size": 60, "role": "hook"}, k=K * 0.72, canvas_k=K)
    assert w.px == 112


def test_text_role_names_the_page_role_for_a_shared_engine_role():
    price = px_of({"family": "Inter", "weight": 800, "size": 10, "role": "number", "text_role": "price"})
    offer = px_of({"family": "Inter", "weight": 800, "size": 10, "role": "number"})
    assert price.px == 190 and offer.px == 320


def test_faces_weights_and_case_follow_the_role():
    w = px_of({"family": "Newsreader", "weight": 300, "size": 80, "role": "cta", "case": "upper"}, "buy now")
    assert w.spec.family == "Open Sans" and w.spec.weight in (500, 700) and w.style["case"] == "sentence" and w.text == "Buy"


def test_weight_does_not_change_with_size():
    st = rules.govern({"family": "Open Sans", "weight": 600, "size": 40, "role": "caption"}, Library().has)
    assert st["legible"] is False and st["weight"] == 600


def test_larken_stays_within_400_to_600():
    st = rules.govern({"family": "Larken", "weight": 800, "role": "number", "text_role": "price"}, lambda f: True)
    assert st["family"] == "Larken" and st["weight"] == 600
    hook = rules.govern({"family": "Larken", "weight": 700, "role": "hook"}, lambda f: True)
    assert hook["weight"] == 500


def test_an_uninstalled_role_face_is_skipped():
    st = rules.govern({"family": "Comic", "weight": 600, "role": "hook"}, Library().has)
    assert st["family"] == "Open Sans"  # Larken is the hook's first face but not installed here


def test_hebrew_keeps_its_face():
    st = rules.govern({"family": "Assistant", "weight": 600, "role": "cta"}, Library().has, rtl=True)
    assert st["family"] == "Assistant"


def test_the_italic_voice_word_keeps_its_serif():
    ts = Typesetter(Library(), 1.0, styles={"voice": {"family": "Newsreader", "italic": True}}, base={"family": "Open Sans", "size": 64})
    b = ts.layout("Promises without [proof]{voice}", 900)
    assert b.words[2].spec.family == "Newsreader"


def test_small_two_tier_words_keep_only_the_global_floor():
    w = px_of({"family": "Open Sans", "weight": 600, "size": 60, "scale": 0.45, "role": "caption"})
    assert w.px == 48


def test_legal_goes_to_the_bottom_20_percent_and_stays_there():
    ts = Typesetter(Library(), K)
    main = TextItem(ts.layout("Clinically shown", 1200), 100, 900, name="claim")
    fine = TextItem(ts.layout("#ad. Results vary.", 1200), 100, 1000, name="fine")
    el = Element(start=0, end=3, items=[main, fine], ts=ts, mi={}, mo={}, kind="claim", role="statement", name="c")
    H = 2560
    rect = (87, 359, 1440 - 253, H - 896)
    fe = split_fine(el, rect, K, H)
    assert fe.info["legal_bottom"]
    top = fe.type_box()[1]
    assert top >= 0.8 * H and fe.type_box()[3] <= H
    assert place(fe, None, [], rect, K, []) is None and fe.type_box()[1] == top


def test_rules_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("LUIGI_TEXT_RULES", "off")
    w = px_of({"family": "Open Sans", "weight": 600, "size": 20, "role": "caption"})
    assert w.px == round(20 * K)


def test_sentence_case_raises_only_the_first_word():
    ts = Typesetter(Library(), K, base={"family": "Open Sans", "weight": 500, "size": 80, "role": "cta", "case": "upper"})
    assert [w.text for w in ts.layout("shop the oil", 4000).words] == ["Shop", "the", "oil"]


def test_alignment_is_left_to_the_layout():
    st = rules.govern({"family": "Open Sans", "weight": 500, "role": "label", "text_role": "reviewer_name", "align": "center"}, Library().has)
    assert st["align"] == "center"  # the page has reviewer_name left, but alignment follows the use, not the role
