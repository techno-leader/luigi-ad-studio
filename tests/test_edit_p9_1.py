"""P9.1: HarfBuzz shaping and colour emoji in the type engine (luigi/edit/text/shaping.py).

Shaping: ligatures, GPOS kerning, the font's tabular figures, Hebrew runs right to left, CEE diacritics drawn from
glyph outlines. Emoji: the bundled Noto Color Emoji (a real CBDT font, not the saved web page main had), clusters
(skin tones, ZWJ sequences, flags, keycaps), scaled to the text, in words, captions and the Pillow fallback.
Golden values (widths, glyph counts, ink boxes) are in tests/golden_shaping.json; LUIGI_WRITE_GOLDEN=1 rewrites them.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import CapabilityError, licences, run
from luigi.edit.caps import typeset as T
from luigi.edit.text import shaping
from luigi.edit.text.fonts import Library
from luigi.edit.text.render import Element, TextItem
from luigi.edit.text.runs import Typesetter, ink_box
from luigi.media.typekit import builtin_dir

needs_hb = pytest.mark.skipif(not shaping.available(), reason="uharfbuzz not installed")
GOLDEN = Path(__file__).with_name("golden_shaping.json")
CASES = {  # name: (text, style)
    "ligature_serif": ("office", {"family": "Newsreader", "weight": 700}),
    "kern_serif": ("AVATAR", {"family": "Newsreader", "weight": 700}),
    "czech": ("Žluťoučký", {"family": "Open Sans", "weight": 600}),
    "polish": ("Zażółć", {"family": "Open Sans", "weight": 600}),
    "romanian": ("Frumusețe", {"family": "Open Sans", "weight": 600}),
    "hebrew": ("הנחה", {"family": "Assistant", "weight": 600}),
    "hebrew_price": ("₪199", {"family": "Assistant", "weight": 600}),
    "emoji_word": ("glow✨", {"family": "Open Sans", "weight": 700}),
    "emoji_zwj_flag": ("👩🏽‍💻🇮🇳", {"family": "Open Sans", "weight": 700}),
    "tabular": ("1299", {"family": "Montserrat", "weight": 600, "figures": "tabular"}),
}


def ts(k=1.0):
    return Typesetter(Library(), k)


def fallback(monkeypatch):
    """Run without uharfbuzz: the engine's Pillow path."""
    monkeypatch.setattr(shaping, "HB", None)
    shaping.shape.cache_clear()
    shaping.mask.cache_clear()
    shaping.stroked.cache_clear()
    shaping.emoji_image.cache_clear()


def canvas_word(text, style, k=1.0, size=(1080, 400)):
    t = ts(k)
    blk = t.layout([{"text": text, "style": style}], size[0] - 40)
    el = Element(0.0, 1.0, [TextItem(blk, 20, 120)], t)
    frame = Image.new("RGBA", size, (30, 30, 30, 255))
    el.draw(frame, 0.5)
    return frame, blk


# ---------------------------------------------------------------- the font and its licence
def test_emoji_font_is_the_real_noto_colour_font_with_its_licence():
    p = Path(builtin_dir()) / shaping.EMOJI_FILE
    head = p.read_bytes()[:4]
    assert head == b"\x00\x01\x00\x00", "NotoColorEmoji.ttf must be a TrueType font, not a saved web page"
    assert p.stat().st_size > 5_000_000
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    e = licences.lookup("font:Noto Color Emoji")
    assert e and e["status"] == "ok" and sha in e["licence"] and "Open Font License" in e["licence"]
    assert (Path(builtin_dir()) / "OFL-notocoloremoji.txt").read_text().startswith("This Font Software is licensed under the SIL Open Font License")
    assert shaping.emoji_path() == str(p)
    assert licences.lookup("harfbuzz/uharfbuzz")["status"] == "ok"


@needs_hb
def test_emoji_font_has_colour_bitmaps():
    face = shaping._hb_face(shaping.emoji_path())
    assert "CBDT" in face.table_tags and face.has_color_png
    assert shaping.EMOJI_BOX[3] == shaping._hb_font(shaping.emoji_path(), 400, 100, 0.0).get_glyph_h_advance(156)


# ---------------------------------------------------------------- emoji clusters
@pytest.mark.parametrize("text,spans", [
    ("glow✨", [(0, 4, False), (4, 5, True)]),
    ("👩🏽‍💻", [(0, 4, True)]),  # woman, skin tone, ZWJ, laptop: one cluster
    ("🇮🇳🇮🇱", [(0, 2, True), (2, 4, True)]),  # two flags
    ("1️⃣x", [(0, 3, True), (3, 4, False)]),  # keycap
    ("❤️", [(0, 2, True)]),  # heart with VS16
    ("©2026", [(0, 5, False)]),  # (c) without VS16 stays text
    ("★4.8", [(0, 4, False)]),  # the rating star is drawn as a shape, never an emoji
    ("50%", [(0, 3, False)]),
])
def test_emoji_clusters(text, spans):
    assert shaping.segments(text) == spans


# ---------------------------------------------------------------- shaping
@needs_hb
@pytest.mark.usefixtures("rules_off")
def test_ligatures_kerning_and_features():
    t = ts()
    lig = t.word("office", {"family": "Newsreader", "weight": 700})
    assert len(lig.run.glyphs) == 4 and [g.cluster for g in lig.run.glyphs] == [0, 1, 4, 5]  # o, ffi, c, e
    nolig = t.word("office", {"family": "Newsreader", "weight": 700, "features": {"liga": False}})
    assert len(nolig.run.glyphs) == 6
    st = {"family": "Newsreader", "weight": 700}
    kern, off = t.word("To", st), t.word("To", dict(st, shaping="off"))
    assert off.run is None and kern.w < off.w - 4  # GPOS kerning: Pillow's basic layout reads only the old kern table
    assert kern.w < t.word("T", st).w + t.word("o", st).w - 4


@needs_hb
def test_hebrew_runs_are_shaped_right_to_left_with_numbers_and_emoji():
    t = ts()
    w = t.word("שלום", {"family": "Assistant"})
    assert [g.cluster for g in w.run.glyphs] == [3, 2, 1, 0]  # visual order: the last letter is leftmost
    p = t.word("₪199", {"family": "Assistant"})
    assert [g.cluster for g in p.run.glyphs] == [0, 1, 2, 3]  # the number stays left to right
    e = t.word("שלום🔥", {"family": "Assistant"})
    assert e.run.glyphs[0].emoji and [g.cluster for g in e.run.glyphs[1:]] == [3, 2, 1, 0]  # the emoji ends the word: leftmost


@needs_hb
def test_cee_diacritics_have_glyphs_and_marks_above_the_caps():
    t = ts()
    for text in ("Žluťoučký kůň", "Zażółć gęślą jaźń", "Frumusețe și"):
        for word in text.split():
            w = t.word(word, {"family": "Open Sans", "weight": 600, "size": 100})
            assert all(g.gid != 0 for g in w.run.glyphs), word  # no .notdef boxes
    z = t.word("Ž", {"family": "Open Sans", "weight": 600, "size": 100})
    h = t.word("Z", {"family": "Open Sans", "weight": 600, "size": 100})
    assert ink_box(z)[1] < ink_box(h)[1] - 10  # the caron sits above the cap height


@needs_hb
def test_tabular_figures_use_equal_cells_when_shaped():
    t = ts()
    st = {"family": "Montserrat", "weight": 600, "size": 80, "figures": "tabular"}
    assert t.word("1111", st).w == pytest.approx(t.word("8888", st).w, abs=0.01)


@needs_hb
@pytest.mark.usefixtures("rules_off")
def test_tracking_is_added_between_clusters_not_inside_a_ligature():
    t = ts()
    st = {"family": "Newsreader", "weight": 700, "size": 64}
    plain, tracked = t.word("office", st), t.word("office", dict(st, tracking=100))
    assert tracked.w - plain.w == pytest.approx(3 * 6.4, abs=0.05)  # 4 clusters, 3 gaps of 0.1 em


# ---------------------------------------------------------------- drawing
@needs_hb
def test_shaped_text_draws_like_pillow_did():
    """The outline rasterizer and Pillow put the same word in the same place (ink within a pixel or two)."""
    on, _ = canvas_word("Glow", {"family": "Open Sans", "weight": 700, "size": 90})
    off, _ = canvas_word("Glow", {"family": "Open Sans", "weight": 700, "size": 90, "shaping": "off"})
    a, b = np.asarray(on)[..., 0] > 128, np.asarray(off)[..., 0] > 128
    ya, xa = np.where(a)
    yb, xb = np.where(b)
    assert abs(xa.min() - xb.min()) <= 2 and abs(xa.max() - xb.max()) <= 2 and abs(ya.min() - yb.min()) <= 2 and abs(ya.max() - yb.max()) <= 2
    assert abs(int(a.sum()) - int(b.sum())) / b.sum() < 0.05


@needs_hb
def test_emoji_draw_in_colour_at_the_text_size():
    frame, blk = canvas_word("glow ✨🔥", {"family": "Open Sans", "weight": 700, "size": 100})
    w = [x for x in blk.words if "🔥" in x.text][0]
    x0, y0, x1, y1 = ink_box(w)
    crop = np.asarray(frame.convert("RGB"))[int(120 + y0):int(120 + y1), int(20 + x0):int(20 + x1)].astype(int)
    sat = crop.max(axis=2) - crop.min(axis=2)
    assert (sat > 80).mean() > 0.2  # coloured pixels, not a grey box or nothing
    assert 0.9 < (y1 - y0) / (w.px * shaping.EMOJI_EM * 2405 / 2048) < 1.1


def test_emoji_need_no_glyph_in_the_text_font():
    t = ts()
    lib = t.lib
    t.word("ahoj👋", {"family": "Fredoka"})  # Fredoka has no emoji; the colour font draws them
    assert "Noto Color Emoji" in lib.used
    with pytest.raises(CapabilityError, match="no glyph"):
        t.word("Přírodní", {"family": "Fredoka"})


@needs_hb
def test_stroke_grows_the_shaped_mask_and_letters_draw_alone():
    t = ts()
    w = t.word("Soft", {"family": "Open Sans", "weight": 800, "size": 80, "stroke": 6})
    m, _, _ = shaping.mask(w.run, 0.0)
    s, _, _ = shaping.stroked(w.run, 0.0, None, 6)
    assert s.size[0] == m.size[0] + 12 and np.asarray(s).astype(bool).sum() > np.asarray(m).astype(bool).sum() * 1.3
    one, _, _ = shaping.mask(w.run, 0.0, 0)
    assert one.size[0] < m.size[0] / 2


@pytest.mark.usefixtures("rules_off")
def test_fallback_without_harfbuzz_still_draws_text_and_emoji(monkeypatch):
    fallback(monkeypatch)
    try:
        t = ts()
        plain = t.word("office", {"family": "Newsreader", "weight": 700})
        assert plain.run is None  # Pillow draws it as one string, as before
        emo = t.word("glow✨", {"family": "Open Sans", "weight": 700, "size": 100})
        assert emo.run is not None and not emo.run.shaped
        assert [g.emoji for g in emo.run.glyphs] == [False, True] and emo.run.glyphs[0].text == "glow"
        frame, blk = canvas_word("glow ✨", {"family": "Open Sans", "weight": 700, "size": 100})
        rgb = np.asarray(frame.convert("RGB")).astype(int)
        assert ((rgb.max(axis=2) - rgb.min(axis=2)) > 80).sum() > 500  # the sparkles are drawn in colour
    finally:
        monkeypatch.undo()
        shaping.shape.cache_clear()
        shaping.mask.cache_clear()
        shaping.emoji_image.cache_clear()


# ---------------------------------------------------------------- captions
def test_caption_emoji_option_is_checked():
    base = dict(get_type().defaults, preset="karaoke.dim_to_white")
    T.p9_check(dict(base, emoji={"glow": "✨", "love": "❤️"}))
    with pytest.raises(CapabilityError, match="emoji only"):
        T.p9_check(dict(base, emoji={"glow": "shine"}))
    with pytest.raises(CapabilityError, match="preset"):
        T.p9_check(dict(base, preset="", emoji={"glow": "✨"}))
    assert T.emoji_for("Glow,", {"glow": "✨"}) == "✨" and T.emoji_for("grow", {"glow": "✨"}) == ""


def get_type():
    from luigi.edit.registry import get

    return get("type")


def test_caption_words_carry_their_emoji_on_a_no_break_space(tmp_path):
    from test_edit_p5 import clip, words

    src = clip(tmp_path / "v.mp4", 2.0, 270, 480)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("My", 0.1, 0.3), ("skin", 0.3, 0.6), ("just", 0.6, 0.8), ("glows", 0.8, 1.2), ("now.", 1.2, 1.6)])}))
    r = run("type", {"src": src, "transcript": tr}, {"preset": "karaoke.dim_to_white", "width": 540, "emoji": {"glows": "✨", "skin": "🌸"}},
            cache_root=tmp_path / "c")
    assert r.qc["ok"], r.qc
    cj = json.loads(Path(r.files["captions"]).read_text())
    texts = [w["text"] for pg in cj["pages"] for w in pg["words"]]
    nbsp = "\u00a0"
    assert f"glows{nbsp}✨" in texts and f"skin{nbsp}🌸" in texts and "now" in texts
    assert "Noto Color Emoji" in cj["fonts"] and "font:Noto Color Emoji" in r.models
    assert "✨" in Path(r.files["srt"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------- golden values
def measure() -> dict:
    t = ts(1440 / 1080)
    out = {}
    for name, (text, st) in CASES.items():
        w = t.word(text, dict(st, size=80))
        out[name] = {"width": round(w.w, 1), "glyphs": len(w.run.glyphs), "clusters": [g.cluster for g in w.run.glyphs],
                     "emoji": sum(g.emoji for g in w.run.glyphs), "ink": [round(v) for v in ink_box(w)]}
    return out


@needs_hb
@pytest.mark.usefixtures("rules_off")
def test_golden_shaping_values():
    got = measure()
    if os.environ.get("LUIGI_WRITE_GOLDEN"):
        rows = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in got.items())
        GOLDEN.write_text('{\n "_about": "P9.1 shaping goldens at 1440 wide, size 80 (uharfbuzz 0.57.0, HarfBuzz 15.0.0); '
                          'LUIGI_WRITE_GOLDEN=1 rewrites them",\n "cases": {\n' + rows + "\n }\n}\n", encoding="utf-8")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]
    assert set(want) == set(got)
    for name, g in got.items():
        w = want[name]
        assert g["glyphs"] == w["glyphs"] and g["clusters"] == w["clusters"] and g["emoji"] == w["emoji"], name
        assert g["width"] == pytest.approx(w["width"], abs=0.6), name
        assert all(abs(a - b) <= 1 for a, b in zip(g["ink"], w["ink"])), name
