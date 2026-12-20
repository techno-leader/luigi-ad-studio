"""P9 of the editing engine: type and layout. The text kit is tested directly (cmap, bidi, mixed runs, motion,
marks, blocks, presets, lints, catalogue); `type` 1.2 runs end to end on a synthetic clip. The real-footage gate is
scripts/p9_gate.py."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import CapabilityError, licences, run
from luigi.edit.caps import typeset as T
from luigi.edit.registry import get
from luigi.edit.text import bidi, lints
from luigi.edit.text import blocks as TB
from luigi.edit.text import captions as TC
from luigi.edit.text import motion as M
from luigi.edit.text.fonts import BUNDLED, Library, Spec, cmap, coverage
from luigi.edit.text.render import Element, TextItem
from luigi.edit.text.runs import Typesetter, ink_box, metrics
from luigi.media.typekit import builtin_dir


def ctx(w=1080, h=1920, mi="cut", mo="cut"):
    lib = Library()
    roles = TC.roles()
    ts = Typesetter(lib, w / 1080, styles=roles, base=roles["statement"])
    return TB.Ctx(ts, w, h, T.scaled_rect("all_916", w, h), M.resolve(mi), M.resolve(mo, "out"), roles, "#E8B04B", "#FFFFFF")


# ---------------------------------------------------------------- fonts
def test_bundled_fonts_have_licences_and_ofl_texts():
    reg = licences.registry()
    for fam, b in BUNDLED.items():
        assert reg[b["licence"]]["status"] == "ok", fam
        assert (builtin_dir() / b["upright"]).is_file()
    assert reg["font:Larken"]["status"] == "agreement"  # commercial: never bundled, never client work until checked
    assert reg["luigi/type-motion"]["status"] == "ok"


def test_cmap_coverage_matches_the_measured_gaps():
    d = builtin_dir()
    assert coverage(str(d / "OpenSans[wdth,wght].ttf"))["ro"] == [] and coverage(str(d / "OpenSans[wdth,wght].ttf"))["cs"] == []
    fred = coverage(str(d / "Fredoka[wdth,wght].ttf"))
    assert "Ř" in fred["cs"] and "ł" not in fred["pl"] and "ś" in fred["pl"]
    assert coverage(str(d / "Assistant[wght].ttf"))["he"] == []
    assert 0x2605 not in cmap(str(d / "Montserrat[wght].ttf"))  # no star glyph: stars are drawn as shapes


def test_glyph_check_fails_the_render_with_the_characters_named():
    lib = Library()
    with pytest.raises(CapabilityError, match="'ř' U\\+0159"):
        lib.require("Přírodní péče", Spec("Fredoka", 500))
    lib.require("Přírodní péče, ș ț", Spec("Open Sans", 600))
    lib.require("4.8 ★★★★★", Spec("Montserrat", 600))  # the star is never looked up


def test_brand_font_needs_files_and_a_licence(tmp_path):
    with pytest.raises(CapabilityError, match="licence"):
        Library({"Larken": {"files": {"400": str(tmp_path / "x.otf")}}})
    with pytest.raises(CapabilityError, match="not found"):
        Library({"Larken": {"files": {"400": str(tmp_path / "x.otf")}, "licence": "font:Larken"}})
    src = builtin_dir() / "Newsreader[opsz,wght].ttf"
    lib = Library({"House": {"files": {"400": str(src), "400i": str(builtin_dir() / "Newsreader-Italic[opsz,wght].ttf")}, "licence": "font:Newsreader"}})
    assert lib.path(Spec("House", 700, True))[0].endswith("Italic[opsz,wght].ttf")
    assert lib.licence("House") == "font:Newsreader"


# ---------------------------------------------------------------- bidi
def test_bidi_hebrew_with_numbers_prices_and_latin():
    assert bidi.visual("שמן גוף 50% הנחה") == "החנה 50% ףוג ןמש"
    assert bidi.visual("ב-50% הנחה") == "החנה 50%-ב"  # a prefix before a number stays on the right
    assert bidi.visual("(מבצע) עכשיו") == "וישכע (עצבמ)"  # brackets mirrored
    vw = bidi.visual_words("שמן Solaaya Black Lentil לגוף".split())
    assert [w for _, w in vw] == ["ףוגל", "Solaaya", "Black", "Lentil", "ןמש"]
    assert bidi.visual("hello world") == "hello world"


# ---------------------------------------------------------------- runs
def test_mixed_runs_share_a_baseline_and_differ_per_word():
    ts = Typesetter(Library(), 1.0, styles={"voice": {"family": "Newsreader", "italic": True, "weight": 400, "scale": 1.08}},
                    base={"family": "Open Sans", "weight": 600, "size": 64})
    b = ts.layout("Promises without [proof]{voice}", 900, "center")
    assert [w.spec.family for w in b.words] == ["Open Sans", "Open Sans", "Newsreader"] and b.words[2].spec.italic
    assert len({round(w.base, 3) for w in b.words}) == 1 and b.words[2].px > b.words[0].px
    assert b.words[0].x < b.words[1].x < b.words[2].x


def test_rtl_line_is_right_aligned_and_read_right_to_left():
    ts = Typesetter(Library(), 1.0, base={"family": "Assistant", "weight": 700, "size": 64})
    b = ts.layout("שמן גוף 50% הנחה", 900, "start")
    assert b.rtl and abs(b.lines[0]["x1"] - 900) < 1
    first = next(w for w in b.words if w.index == 0)
    assert first.x == max(w.x for w in b.words)  # the first word sits rightmost


def test_no_break_space_keeps_number_and_unit_together():
    ts = Typesetter(Library(), 1.0, base={"family": "Open Sans", "size": 64})
    b = ts.layout("-30 % a 1299 Kč", 900)
    assert [w.text for w in b.words] == ["-30 %", "a", "1299 Kč"]


def test_strike_sits_through_the_x_height_middle():
    ts = Typesetter(Library(), 1.0, base={"family": "Open Sans", "weight": 400, "size": 100})
    b = ts.layout("price", 900, "left")
    xh, cap, stem = metrics(b.words[0])
    assert 50 < xh < 60 and 68 < cap < 75 and 6 <= stem <= 14  # Open Sans: x-height .535, cap .714, regular stem ~9% x-height


# ---------------------------------------------------------------- motion
def test_motion_presets_and_easing():
    m = M.resolve("premium_settle")
    assert m["from"]["scale"] == 1.04 and m["from"]["blur"] == 20 and 0.35 <= m["dur"] <= 0.5
    f = M.ease_fn("out_expo")
    assert f(0) == 0 and f(1) == 1 and f(0.2) > 0.6  # steep ease-out
    s0, s1 = M.state_in(m, 0.0, 0.0), M.state_in(m, 0.5, 0.0)
    assert s0["opacity"] == 0 and s0["blur"] == 20 and abs(s1["scale"] - 1) < 1e-6 and s1["blur"] < 1e-6
    with pytest.raises(CapabilityError):
        M.resolve("spin")
    with pytest.raises(CapabilityError):
        M.resolve({"unit": "word", "from": {"rotate": 10}})
    assert M.total(M.resolve("word_cascade"), 5) == pytest.approx(0.4 + 4 * 0.08)


def _draw(el, t, w=1080, h=1920):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    box = el.draw(im, t)
    return np.asarray(im)[..., 3], box


def test_word_stagger_reveals_words_in_reading_order():
    c = ctx(mi="word_cascade")
    el = TB.build(c, {"kind": "line", "text": "one two three", "start": 0, "end": 3})
    words = sorted(el.items[0].block.words, key=lambda w: w.index)
    a, _ = _draw(el, 0.12)
    ink = [a[:, int(el.items[0].ox + w.x):int(el.items[0].ox + w.x + w.w)].max() for w in words]
    assert ink[0] > 60 and ink[2] < ink[0]
    a, box = _draw(el, 2.0)
    assert box is not None and a.max() > 200


def test_hebrew_wipe_reveals_from_the_right():
    c = ctx(mi="wipe")
    el = TB.build(c, {"kind": "line", "text": "שמן גוף 50% הנחה", "lang": "he", "start": 0, "end": 3, "shadow": 0})
    a, _ = _draw(el, 0.05)
    cols = np.where(a.max(axis=0) > 100)[0]
    full, _ = _draw(el, 2.0)
    fcols = np.where(full.max(axis=0) > 100)[0]
    assert cols.max() >= fcols.max() - 4 and cols.min() > fcols.min() + 50  # right part shown first


# ---------------------------------------------------------------- marks
@pytest.mark.usefixtures("rules_off")
def test_strike_replace_and_highlight_marks():
    c = ctx()
    el = TB.build(c, {"kind": "line", "text": "Was $68 now", "start": 0, "end": 3, "shadow": 0,
                      "marks": [{"kind": "replace", "text": "$68", "at": 0.3, "with": "$34"}, {"kind": "highlight", "text": "now", "at": 0.3}]})
    mk = el.marks[0]
    assert mk["dur"] == 0.22 and mk["_new"].style["weight"] == 700  # one weight heavier
    assert el.marks[1]["dur"] >= 0.25  # wiped at ~12 characters a second
    a0, _ = _draw(el, 0.29)
    a1, _ = _draw(el, 1.0)
    it, w = el.find("$68")[0]
    x0, y0, x1, y1 = ink_box(w)
    above = a1[int(it.oy + y0 - w.px * 1.1):int(it.oy + y0), int(it.ox + x0):int(it.ox + x1)]
    assert above.max() > 200 and a0[int(it.oy + y0 - w.px * 1.1):int(it.oy + y0), int(it.ox + x0):int(it.ox + x1)].max() == 0
    with pytest.raises(CapabilityError, match="not in the element"):
        TB.build(c, {"kind": "line", "text": "abc", "start": 0, "end": 1, "marks": [{"kind": "strike", "text": "zzz"}]})


# ---------------------------------------------------------------- blocks
def test_rating_hierarchy_quote_leads_stars_at_cap_height():
    c = ctx()
    el = TB.build(c, {"kind": "rating", "quote": "My skin drinks it in.", "stars": 4.5, "reviews": 12400, "name": "Sarah K.", "start": 0, "end": 3})
    info = el.info
    assert abs(info["star_h_px"] - info["quote_cap_px"]) < 1.5
    assert 0.68 <= info["count_px"] / info["quote_px"] <= 0.76
    stars = [s for s in el.shapes if s.kind == "star"]
    assert len(stars) == 5 and stars[4].fill == pytest.approx(0.5) and stars[0].fill == 1.0
    quote, count = el.items[0], next(i for i in el.items if i.name == "count")
    assert quote.oy < count.oy and abs((quote.ox + quote.block.lines[0]["x0"]) - stars[0].geom[0] + stars[0].geom[2]) < 2  # one left edge
    assert "12,400" in " ".join(w.text for w in count.block.words)


@pytest.mark.usefixtures("rules_off")
def test_offer_variants_number_is_the_hero():
    c = ctx()
    loud = TB.build(c, {"kind": "offer", "variant": "loud", "upto": "up to", "percent": 50, "price": 34, "was": 68, "start": 0, "end": 3})
    num = next(i for i in loud.items if i.name == "number")
    assert num.block.words[0].px == max(w.px for _, w in loud.words())
    up = next(i for i in loud.items if i.name == "kicker")
    nb = num.oy + num.block.lines[0]["base"]
    cap = -num.block.words[0].font.getbbox("8", anchor="ls")[1]
    ub = up.oy + up.block.lines[0]["base"]
    assert nb - cap - 0.4 * cap < ub < nb - cap and up.block.words[0].px < 0.3 * num.block.words[0].px  # small, attached just above
    assert any(m["kind"] == "strike" for m in loud.marks)
    eu = TB.build(c, {"kind": "offer", "variant": "eu_mid", "upto": "až", "percent": 30, "lang": "cs", "start": 0, "end": 3, "width": 1.0})
    assert any("30 %" in w.text for _, w in eu.words())
    x0, _, x1, _ = eu.type_box()
    assert x1 <= c.rect[2] + 2
    q = TB.build(c, {"kind": "offer", "variant": "quiet", "sentence": "A gift: [20% off]{number} the set", "line": "Ends Sunday", "start": 0, "end": 3})
    assert any(w.spec.family == "Newsreader" for _, w in q.words())


def test_locale_formats():
    assert TB.fmt_number(12400, "en") == "12,400" and TB.fmt_number(12400, "cs") == "12 400" and TB.fmt_number(1299, "cs") == "1299"
    assert TB.fmt_price(24.99, "pl") == "24,99 zł" and TB.fmt_price(129, "he") == "₪129" and TB.fmt_price(100000, "ro") == "100.000 lei"
    assert TB.fmt_percent(-30, "cs") == "-30 %" and TB.fmt_percent(-30, "pl") == "-30%"


@pytest.mark.usefixtures("rules_off")
def test_claim_tiers_and_footnote_lint():
    c = ctx()
    el = TB.build(c, {"kind": "claim", "claim": "Visibly firmer skin", "qualifier": "in the look of firmness", "fine": "Study of 52 women.", "start": 0, "end": 3})
    px = [it.block.words[0].px for it in el.items]
    assert px[0] > px[1] > px[2] * 0.99
    assert not [x for x in lints.run([el], [], [], 1920, c.rect) if x["lint"] == "footnote_min"]
    small = TB.build(c, {"kind": "claim", "claim": "Firmer", "fine": "tiny", "fine_cap": 0.015, "start": 0, "end": 3})
    small.items[-1].block.words[0].style["role"] = "footnote"
    small.items[-1].block.words[0].px = 10
    w = small.items[-1].block.words[0]
    w.font = c.ts.lib.face(w.spec, 12)
    assert [x for x in lints.run([small], [], [], 1920, c.rect) if x["lint"] == "footnote_min"]


def test_counter_digits_do_not_wobble_and_calendar_fills():
    c = ctx()
    el = TB.build(c, {"kind": "counter", "variant": "number", "from": 0, "to": 12400, "count_dur": 1.0, "start": 0, "end": 3, "anchor": "right"})
    rights = []
    for t in (0.5, 0.8, 1.2, 2.0):
        items = el.info["build"](t)
        ws = items[0].block.words
        rights.append(round(items[0].ox + ws[-1].x + ws[-1].w))
    assert len(set(rights)) <= 2
    assert "12,400" in "".join(w.text for w in el.info["build"](2.9)[0].block.words)
    cal = TB.build(c, {"kind": "counter", "variant": "calendar", "from": 0, "to": 28, "count_dur": 2.0, "start": 0, "end": 4})
    cells = [s for s in cal.shapes if s.kind == "cell"]
    assert len(cells) == 28 and cells[0].at < cells[27].at


def test_callout_draws_ring_line_and_tablet():
    c = ctx()
    el = TB.build(c, {"kind": "callout", "point": [0.3, 0.5], "kicker": "Meet", "label": "Black Lentil", "latin": "Vigna mungo", "start": 0, "end": 3})
    kinds = [s.kind for s in el.shapes]
    assert kinds.count("ring") == 1 and "line" in kinds and "round_rect" in kinds
    a, _ = _draw(el, 0.1)
    b, _ = _draw(el, 2.0)
    assert (a > 40).sum() < (b > 40).sum()


# ---------------------------------------------------------------- captions
def test_presets_have_fit_tags_and_no_default():
    assert T.Type.defaults["preset"] == ""
    for pid, pr in TC.PRESETS.items():
        assert set(pr["fit"]) == {"premium_skincare", "wellness", "offer_led", "ugc"}, pid
        assert pr["params"]["mode"] in TC.MODES
    with pytest.raises(CapabilityError, match="do not use for the house look"):
        TC.preset("neon")
    cat = TC.catalogue()
    assert len(cat["captions"]) == len(TC.PRESETS) and cat["blocks"] and "premium_drift" in cat["entrances"]
    json.dumps(cat)


def test_caption_handoff_and_quiet_ranges():
    c = ctx()
    hero = TB.build(c, {"kind": "hook", "text": "It just melts in", "start": 0, "end": 1.5})
    pages = [{"words": [{"text": t} for t in "It just melts in".split()], "start": 0.1, "end": 1.2},
             {"words": [{"text": t} for t in "so soft".split()], "start": 1.4, "end": 1.9},
             {"words": [{"text": "amazing"}], "start": 2.5, "end": 3.0}]
    s = TC.suppress(pages, [hero], [{"start": 2.4, "end": 3.2, "reason": "result shot"}], "auto")
    assert [x["page"] for x in s] == [0, 2] and "handoff" in s[0]["reason"]
    assert TC.suppress(pages, [hero], [], "on") == []


def test_type_params_are_checked():
    v = get("type").validate
    with pytest.raises(CapabilityError):
        v({"preset": "glow"})
    with pytest.raises(CapabilityError):
        v({"caption": {"y": 0.5}})
    with pytest.raises(CapabilityError):
        v({"elements": [{"kind": "banner", "start": 0, "end": 1}]})
    with pytest.raises(CapabilityError):
        v({"elements": [{"kind": "line", "text": "x", "start": 0, "end": 1, "style": {"family": "Comic Sans"}}]})
    with pytest.raises(CapabilityError):
        v({"width": 1441})
    with pytest.raises(CapabilityError):
        v({"motion": {"in": "spin"}})
    p = v({"preset": "karaoke.dim_to_white", "lang": "he", "elements": [{"kind": "line", "text": "x", "start": 0, "end": 1}]})
    models = get("type").models(None, p)
    assert {"font:Open Sans", "font:Newsreader", "font:Assistant", "luigi/type-motion"} <= set(models)


# ---------------------------------------------------------------- end to end
@pytest.mark.slow
def test_type_p9_end_to_end(tmp_path):
    from test_edit_p5 import clip, words

    src = clip(tmp_path / "v.mp4", 3.0, 270, 480)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("It", 0.1, 0.3), ("just", 0.3, 0.5), ("melts", 0.5, 0.9), ("in.", 0.9, 1.2), ("So", 1.4, 1.6),
                                               ("soft", 1.6, 1.9), ("and", 2.0, 2.2), ("light", 2.2, 2.6)])}))
    els = [{"kind": "hook", "text": "It just melts [in]{voice}", "start": 0, "end": 1.3},
           {"kind": "rating", "quote": "Softer in a week.", "stars": 4.8, "reviews": 900, "start": 1.4, "end": 3.0, "y": 0.35}]
    r = run("type", {"src": src, "transcript": tr}, {"preset": "karaoke.dim_to_white", "elements": els, "captions": "auto", "width": 540,
                                                     "motion": {"in": "premium_drift", "out": "fade"}}, cache_root=tmp_path / "c")
    assert r.metrics["size"] == [540, 960] and r.metrics["elements"] == 2 and r.metrics["suppressed_pages"] >= 1
    assert r.qc["ok"], r.qc
    cj = json.loads(Path(r.files["captions"]).read_text())
    assert cj["preset"] == "karaoke.dim_to_white" and "handoff" in cj["suppressed"][0]["reason"]
    assert set(cj["fonts"]) <= {"Open Sans", "Newsreader"} and "font:Newsreader" in r.models
    with pytest.raises(CapabilityError, match="no glyph"):
        run("type", {"src": src}, {"elements": [{"kind": "line", "text": "Přírodní", "start": 0, "end": 1, "style": {"family": "Fredoka"}}]},
            cache_root=tmp_path / "c")


def test_element_alone_needs_no_transcript_and_unknown_unit_is_refused():
    with pytest.raises(CapabilityError):
        M.resolve({"unit": "page"})
    el = Element(start=0, end=1, items=[], ts=ctx().ts)
    assert el.bounds() == (0, 0, 0, 0)
    assert TextItem  # exported for blocks


def test_a_word_longer_than_the_page_limit_does_not_merge_the_run():
    p = T.Type().validate({"max_chars": 8, "max_lines": 1, "max_words": 3})
    ws = [{"word": w, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, w in enumerate("next is the Botanica-Mirasadi daily glow oil".split())]
    r = T.Renderer(p, 1080, 1920, T.scaled_rect("all_916", 1080, 1920))
    pages = T.paginate(ws, p, lambda s: r.face(s), r.maxw())
    assert len(pages) >= 3 and max(len(pg["words"]) for pg in pages) <= 3


def test_caption_page_moves_clear_of_an_element():
    c = ctx()
    offer = TB.build(c, {"kind": "claim", "claim": "Visibly firmer", "qualifier": "in the look of firmness", "start": 0, "end": 3, "y": 0.9})
    cp = TC.preset("minimal.native")
    ts = Typesetter(c.ts.lib, 1.0)
    pg = {"words": [{"text": "so", "start": 0.1, "end": 0.3}, {"text": "soft", "start": 0.3, "end": 0.6}], "start": 0.1, "end": 1.0, "lines": None}
    el = TC.page_element(pg, cp, ts, c.rect, 1.0, "Newsreader", TC.roles()["voice"], 1920)
    assert TC.avoid(el, [offer], c.rect, 1.0) is None
    a, b = el.type_box(), offer.type_box()
    assert a[3] <= b[1] or a[1] >= b[3]


# ---------------------------------------------------------------- rework round 1 (review of the P9 gate)
from luigi.edit.text import place as TP  # noqa: E402
from luigi.edit.text import scene as SC  # noqa: E402
from luigi.edit.text.render import Picture, extent  # noqa: E402
from luigi.edit.text.runs import stem_ratio  # noqa: E402


@pytest.mark.usefixtures("rules_off")
def test_weights_are_kept_readable_for_their_size():
    lib = Library()
    ts = Typesetter(lib, 1440 / 1080)
    he_light = ts.word("שלום", {"family": "Assistant", "weight": 300, "size": TB.size_for_cap(0.03)})
    he_bold = ts.word("שלום", {"family": "Assistant", "weight": 800, "size": TB.size_for_cap(0.032)})
    fine = ts.word("fine", {"family": "Open Sans", "weight": 300, "size": TB.size_for_cap(0.015)})
    num = ts.word("-50%", {"family": "Open Sans", "weight": 800, "size": TB.size_for_cap(0.11), "role": "number"})
    path = lib.path(Spec("Assistant"))[0]
    assert 0.14 <= stem_ratio(path, he_light.style["weight"], 100, True) <= 0.21 + 0.01
    assert he_bold.style["weight"] < 800 and he_light.style["weight"] > 300
    assert fine.style["weight"] > 300 and num.style["weight"] == 800
    keep = ts.word("x", {"family": "Open Sans", "weight": 200, "size": 40, "legible": False})
    assert keep.style["weight"] == 200


def test_highlight_covers_ascenders_and_descenders():
    c = ctx()
    el = TB.build(c, {"kind": "line", "text": "glowing daily", "start": 0, "end": 2, "marks": [{"kind": "highlight", "text": "glowing", "at": 0, "dur": 0.01}]})
    w = el.find("glowing")[0][1]
    asc, desc = extent(w)
    xh, cap, _ = metrics(w)
    assert asc > xh * 1.25 and desc > 0.15 * w.px
    a, _ = _draw(el, 1.0)
    it = el.items[0]
    col = np.asarray(Image.new("RGBA", (1, 1)))  # noqa: F841
    ys = np.where(a[:, int(it.ox + w.x + w.w / 2)] > 20)[0]
    assert ys.max() - ys.min() >= asc + desc  # the bar spans the full height of the word


def test_tabular_figures_have_equal_digit_cells():
    ts = Typesetter(Library(), 1.0)
    st = {"family": "Montserrat", "weight": 600, "size": 80, "figures": "tabular"}  # Montserrat's default figures are proportional
    a, b = ts.word("1111", st), ts.word("8888", st)
    assert a.w == pytest.approx(b.w, abs=0.01)
    pa, pb = ts.word("1111", dict(st, figures="auto")), ts.word("8888", dict(st, figures="auto"))
    assert pa.w < pb.w - 5


def test_scene_free_bands_and_clear_shift():
    rect = (65, 269, 890, 1248)
    faces = [(t / 10, [(200, 300, 700, 900)]) for t in range(20)]
    fb = SC.free_bands(faces, rect, 300)
    assert fb[0]["room"] == pytest.approx(348) and fb[0]["ok"]
    d = SC.clear_shift((100, 500, 800, 650), [(200, 300, 700, 900)], rect, 8)
    assert d is not None and (650 + d <= 300 or 500 + d >= 900)
    assert SC.clear_shift((100, 300, 800, 1200), [(200, 300, 700, 900)], rect, 8) is None
    assert SC.best_window(faces, rect, 300, 1.0)[1] == pytest.approx(348)


def test_text_never_lands_on_a_face_and_fine_print_goes_low():
    c = ctx()
    sc = SC.Scene(1080, 1920, faces=[(t / 5, [(250, 250, 830, 820)]) for t in range(30)])
    el = TB.build(c, {"kind": "claim", "claim": "Visibly firmer in 28 days", "qualifier": "self-assessed", "fine": "Consumer study, 52 women.",
                      "start": 0, "end": 4, "y": 0.2})
    fe = TP.split_fine(el, c.rect, 1.0)
    assert fe is not None and fe.type_box()[3] > c.rect[3] - 80 and all(it.name != "fine" for it in el.items)
    assert TP.place(el, sc, [], c.rect, 1.0, []) is None
    assert not SC.blocked(el.type_box(), sc.face_boxes(0, 4))
    big = SC.Scene(1080, 1920, faces=[(0.0, [(0, 0, 1080, 1920)])])
    el2 = TB.build(c, {"kind": "line", "text": "Covers it all", "start": 0, "end": 2})
    why = TP.place(el2, big, [], c.rect, 1.0, [])
    assert "face" in why and el2.info["blocked"] == "a face"


def test_reading_hold_extends_a_quote():
    c = ctx()
    el = TB.build(c, {"kind": "rating", "quote": "My skin finally feels like mine again.", "stars": 5, "reviews": 900, "start": 1, "end": 2.5})
    note = TP.hold(el, 20.0)
    assert "held" in note and el.end - el.start >= TP.reading_time(el) - 1e-6
    short = TB.build(c, {"kind": "line", "text": "One two three four five six", "start": 0, "end": 1})
    assert "only" in TP.hold(short, 1.5)


@pytest.mark.usefixtures("rules_off")
def test_shadow_only_for_light_text_that_needs_it_soft_and_tinted():
    c = ctx()
    bright = np.full((4, 96, 54, 3), (235, 225, 210), np.uint8)
    dark = np.full((4, 96, 54, 3), 25, np.uint8)
    light = {"weight": 400, "size": 60}
    el = TB.build(c, {"kind": "line", "text": "glow", "start": 0, "end": 1, "style": light})
    assert TP.shade(el, SC.Scene(1080, 1920, luma=([0, 0.2, 0.4, 0.6], dark)), 1.0, 1.0, 1920)["treatment"] == "none" and el.shadow == 0.0
    mid = np.full((4, 96, 54, 3), (125, 125, 125), np.uint8)
    sh = TP.shade(el, SC.Scene(1080, 1920, luma=([0, 0.2, 0.4, 0.6], mid)), 1.0, 1.0, 1920)
    assert sh["treatment"].startswith("soft tinted shadow") and 0 < el.shadow <= 0.4 and el.shadow_rgb != (0, 0, 0)
    assert not any(s.kind == "scrim" for s in el.shapes)  # never a dark box
    bold = TB.build(c, {"kind": "line", "text": "GLOW", "start": 0, "end": 1, "style": {"weight": 800}})
    bsh = TP.shade(bold, SC.Scene(1080, 1920, luma=([0, 0.2, 0.4, 0.6], bright)), 1.0, 1.0, 1920)
    assert bsh["treatment"].startswith("no shadow (bold)") and bold.shadow == 0.0 and bold.items[0].block.words[0].style["colour"] == TP.INK  # dark ink, not a shadow
    plain = TB.build(c, {"kind": "line", "text": "glow", "start": 0, "end": 1})
    assert plain.shadow == 0.0  # no block has a default shadow


def test_callout_follows_a_tracked_object():
    c = ctx()
    track = [(i / 10, (300 + 30 * i, 600, 500 + 30 * i, 900)) for i in range(31)]
    c.scene = SC.Scene(1080, 1920, objects={"jar": track})
    el = TB.build(c, {"kind": "callout", "follow": "jar", "label": "Ashwagandha resin", "start": 0, "end": 3, "side": "right"})
    ring = el.shapes[0]
    el.draw(Image.new("RGBA", (1080, 1920)), 0.5)
    x_early = ring.geom[0]
    el.draw(Image.new("RGBA", (1080, 1920)), 2.5)
    assert ring.geom[0] - x_early == pytest.approx(600, abs=40)  # the ring moved with the jar
    b = c.scene.box_at("jar", 2.5)
    assert abs(ring.geom[0] - (b[0] + b[2]) / 2) < 1 and abs(ring.geom[1] - 750) < 1
    tab = el.shapes[2].geom
    assert c.rect[0] - 1 <= tab[0] and tab[2] <= c.rect[2] + 1
    with pytest.raises(CapabilityError, match="tracked object"):
        TB.build(ctx(), {"kind": "callout", "follow": "jar", "label": "x", "start": 0, "end": 1})


def test_behind_text_is_cut_by_the_person_and_pictures_fill_the_frame(tmp_path):
    c = ctx(540, 960)
    alpha = np.zeros((960, 540), np.float32)
    alpha[:, :270] = 1.0  # the person fills the left half
    sc = SC.Scene(540, 960, alpha=lambda t: alpha)
    el = TB.build(c, {"kind": "line", "text": "GLOW GLOW", "start": 0, "end": 2, "style": {"size": 200}})
    im = Image.new("RGBA", (540, 960), (0, 0, 0, 0))
    T.draw_behind(el, im, 1.0, sc)
    a = np.asarray(im)[..., 3]
    assert a[:, :260].max() == 0 and a[:, 280:].max() > 200
    p = tmp_path / "rose.png"
    Image.new("RGB", (300, 200), (200, 30, 60)).save(p)
    spec = T.at_word({"kind": "image", "src": str(p), "at_word": "rose", "dur": 2}, [{"word": "rose,", "start": 3.0, "end": 3.3}])
    assert spec["start"] == pytest.approx(2.85) and spec["end"] == pytest.approx(4.85)
    pic = Picture.build(spec, c.ts, 540, 960, M.resolve("cut"), M.resolve("cut", "out"))
    fr = Image.new("RGBA", (540, 960), (0, 0, 0, 0))
    pic.draw(fr, 3.8)
    assert np.asarray(fr)[480, 270, 0] > 150 and np.asarray(fr)[..., 3].min() > 200
    with pytest.raises(CapabilityError, match="not in the transcript"):
        T.at_word({"at_word": "tulip"}, [{"word": "rose", "start": 0, "end": 1}])


def test_caption_shrinks_before_it_hands_off():
    c = ctx()
    cp = TC.preset("karaoke.colour_swap")
    ts = Typesetter(c.ts.lib, 1.0)
    pg = {"words": [{"text": w, "start": 0.1 * i, "end": 0.1 * i + 0.1} for i, w in enumerate("this oil is so good".split())],
          "start": 0.0, "end": 1.0, "lines": None, "size": TC.caption_style(cp, "Newsreader", c.ts.lib)["size"]}

    def make(p2):
        return TC.page_element(p2, cp, ts, c.rect, 1.0, "Newsreader", TC.roles()["voice"], 1920)

    full = make(pg).type_box()
    # a block that leaves a band just under the full caption height
    h = full[3] - full[1]
    block = TB.build(c, {"kind": "line", "text": "X", "start": 0, "end": 1})
    block.type_box = lambda: (c.rect[0], c.rect[1], c.rect[2], c.rect[3] - (h * 0.9 + 81))
    el, why = TP.place_caption(make, pg, None, [block], c.rect, 1.0, [], 1920)
    assert el is not None and why and "shrunk" in why


def test_picker_shows_serif_editorial_first_for_premium_skincare():
    cat = TC.catalogue()
    assert cat["first"]["premium_skincare"] == "serif.editorial"
    assert all(pid in TC.PRESETS for pid in cat["first"].values())


def test_rider_waits_while_its_object_is_lost_and_label_clears_it():
    c = ctx()
    track = [(i / 10, (200, 700, 400, 900) if i < 10 or i > 20 else None) for i in range(31)]
    c.scene = SC.Scene(1080, 1920, objects={"jar": track})
    assert c.scene.box_at("jar", 1.5) is None and c.scene.box_at("jar", 0.5) is not None
    el = TB.build(c, {"kind": "callout", "follow": "jar", "label": "Ashwagandha resin", "start": 0, "end": 3})
    assert el.draw(Image.new("RGBA", (1080, 1920)), 1.5) is None  # waits, does not drift across the gap
    big = [(i / 10, (60, 300, 1020, 460)) for i in range(31)]  # the object fills the zone's width: no room beside it
    c.scene = SC.Scene(1080, 1920, objects={"jar": big})
    el = TB.build(c, {"kind": "callout", "follow": "jar", "label": "Ashwagandha resin", "start": 0, "end": 3})
    el.draw(Image.new("RGBA", (1080, 1920)), 1.0)
    assert el.info["side_now"] == "below" and el.shapes[2].geom[1] >= 460
    assert el.shapes[0].geom[2] >= 0.5 * 960  # the ring goes round the object


def test_hebrew_offer_percent_and_eye_band_for_captions():
    c = ctx()
    el = TB.build(c, {"kind": "offer", "variant": "eu_mid", "upto": "עד", "percent": 50, "benefit": "על כל סדרת הגוף", "lang": "he", "start": 0, "end": 3})
    texts = [" ".join(w.text for w in it.block.words) for it in el.items]
    assert "50%" in texts and any(t.startswith("הנחה") for t in texts)
    lone = TB.build(c, {"kind": "offer", "variant": "eu_mid", "percent": 50, "lang": "he", "start": 0, "end": 3})
    assert lone.items[0].block.words[0].text == "\u221250%"  # a true minus directly before the number, never 50%-
    doc = {"frames": [{"t": 0.0, "faces": [{"box": [0.3, 0.2, 0.4, 0.3], "landmarks": [[0.4, 0.3], [0.6, 0.3], [0.5, 0.36], [0.42, 0.42], [0.58, 0.42]]}]}]}
    eyes = SC.eyes_from(doc, 1080, 1920, 1080, 1920)[0][1][0]
    face = SC.faces_from(doc, 1080, 1920, 1080, 1920)[0][1][0]
    assert eyes[1] > face[1] and eyes[3] < face[3] and eyes[3] - eyes[1] < 0.5 * (face[3] - face[1])  # a band, not the whole face


def test_compact_rating_is_one_line_with_drawn_stars():
    c = ctx()
    el = TB.build(c, {"kind": "rating", "variant": "compact", "stars": 4.8, "reviews": 12400, "start": 0, "end": 3})
    stars = [s for s in el.shapes if s.kind == "star"]
    assert len(stars) == 5 and stars[4].fill == pytest.approx(0.8) and len(el.items) == 1
    assert abs(el.info["star_h_px"] - el.info["cap_px"]) < 1.5
    assert "12,400" in " ".join(w.text for w in el.items[0].block.words)
