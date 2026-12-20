"""B7.2 (PR 5): title templates. The builder's After Effects script, the fill plan, the rows a template title relies on
and its fallback to the rendered title, the store of built templates, the runner's refusals, the Premiere placement
script, and deliver's package with templates (slow). Nothing here starts After Effects or Premiere; the live tests at
the end are skipped unless LUIGI_AE=1 (After Effects, with its scripting setting on) or LUIGI_PREMIERE=1."""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_edit_p5 import clip, speechy, words  # noqa: I001  (a sibling test module)

from luigi.edit import run
from luigi.edit.caps import typeset as TS
from luigi.export import fcp7 as X
from luigi.export import handoff as HO
from luigi.export.adobe import aftereffects as AE
from luigi.export.adobe import capability as C
from luigi.export.adobe import jsx as J
from luigi.export.adobe import titles as TT

SID = "end_card_cta_pill"
REPO_TABLES = C.DIR  # the recorded tables, kept before any test points C.DIR elsewhere


@pytest.fixture
def style():
    return TT.styles()["styles"][SID]


# ---------------------------------------------------------------- decision 6 and the styles data
def test_decision_6_is_data_and_names_an_approved_style():
    doc = TT.styles()
    d = doc["decision"]
    assert TT.check_styles(doc) == [] and d["number"] == 6 and d["by"] == "chosen by the coordinator under delegation, 14 Dec 2026"
    assert d["chosen"] == [SID] and doc["styles"][SID]["approved"] and "offer" in d["not_chosen"]
    for f in (TT.STYLES_FILE, Path("docs/B7_TITLES.md")):
        text = f.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text and "/Users/" not in text and "Ravindra" not in text, f


def test_style_for_matches_on_the_engines_defaults():
    doc = TT.styles()
    assert TT.style_for({"text": "Shop now", "role": "cta"}, doc) == SID           # no style fields: the engine's default pill
    assert TT.style_for({"text": "x", "style": "pill", "font": "body_bold", "fill": "#00FF00", "size": 80}, doc) == SID  # colour and size are controls
    assert TT.style_for({"text": "x", "style": "plain"}, doc) is None and TT.style_for({"text": "x", "font": "serif"}, doc) is None
    off = json.loads(json.dumps(doc))
    off["styles"][SID]["approved"] = False
    assert TT.style_for({"text": "x"}, off) is None


def test_a_title_the_template_cannot_draw_stays_rendered(style):
    assert TT.unfit({"text": "Shop now"}, style) is None and TT.unfit({"text": "Crème brûlée à 50 %"}, style) is None
    for text in ("קנו עכשיו", "اشتر الآن", "अभी खरीदें", "Shop 🎉"):
        why = TT.unfit({"text": text}, style)
        assert why and "no glyph" in why and "Montserrat" in why, text
    assert "stroke" in TT.unfit({"text": "x"}, style, {"stroke": 9})
    assert "shadow" in TT.unfit({"text": "x"}, style, {"shadow": 0.0})
    assert TT.unfit({"text": "x"}, style, {"highlight": "#00A86B", "box_text": "#FFFFFF"}) is None  # colours are controls


def test_bad_styles_are_refused():
    assert TT.check_styles({"styles": {"Bad Id": {}}})
    doc = TT.styles()
    two = json.loads(json.dumps(doc))
    two["styles"][SID]["controls"]["fill"]["name"] = two["styles"][SID]["controls"]["size"]["name"]
    assert any("share a name" in x for x in TT.check_styles(two))
    nocol = json.loads(json.dumps(doc))
    nocol["styles"][SID]["look"]["fill"] = "yellow"
    assert any("#RRGGBB" in x for x in TT.check_styles(nocol))
    ghost = json.loads(json.dumps(doc))
    ghost["decision"]["chosen"] = ["nope"]
    assert any("not a style" in x for x in TT.check_styles(ghost))
    for bad in ("Size')(1);app.quit();('", "Size\u2028", "", " lead", "x" * 41, "Größe"):
        inj = json.loads(json.dumps(doc))
        inj["styles"][SID]["controls"]["size"]["name"] = bad
        assert TT.check_styles(inj), bad  # a control name goes into expressions: only safe characters
    nostroke = json.loads(json.dumps(doc))
    del nostroke["styles"][SID]["look"]["stroke"]
    assert any("stroke" in x for x in TT.check_styles(nostroke))


# ---------------------------------------------------------------- the builder's script
def _cfg(js: str) -> dict:
    return json.loads(js[len("var CFG = "):js.index(";\n")])


def test_builder_script_is_made_from_the_style_data(style):
    js = TT.builder_jsx(SID, style, w=1080, h=1920, fps=30, seconds=30, out_dir="/w/store/s", result="/w/r.json")
    cfg = _cfg(js)
    lk = style["look"]
    assert cfg["font"] == lk["postscript"] == "Montserrat-Bold" and cfg["size_px"] == 60 and cfg["base"] == 60
    assert cfg["fill"] == pytest.approx([1.0, 0xD8 / 255, 0x4D / 255]) and cfg["text_colour"] == pytest.approx([0x14 / 255] * 3)
    m = TT.metrics(style)
    assert m["stroke"] == lk["stroke"] == 7
    assert cfg["padx"] == pytest.approx(40 + m["stroke"]) and cfg["pady"] == pytest.approx(22 + m["stroke"]) and cfg["heights"] == TT.pill_heights(style, 1.0) and cfg["size_min"] == 20
    assert cfg["enter_s"] == 0.18 and cfg["scale_from"] == 0.9 and cfg["shadow_opacity"] == round(0.55 * 255)
    assert cfg["aep"] == "/w/store/s/end_card_cta_pill.aep" and cfg["mogrt"] == "/w/store/s/end_card_cta_pill.mogrt"
    assert cfg["names"] == {k: c["name"] for k, c in style["controls"].items()}
    # the calls it makes: one comp, every control exposed under its own name, the project saved and the template exported,
    # each judged by the file; its own project closed without a prompt; never a quit, never a JSON object (ExtendScript has none)
    for call in ("app.project.items.addComp(", "addToMotionGraphicsTemplateAs(comp,name)", "exportAsMotionGraphicsTemplate(true,CFG.out)",
                 "app.project.save(aep)", "new File(CFG.mogrt).exists", "new File(CFG.aep).exists", "CloseOptions.DO_NOT_SAVE_CHANGES",
                 "sourceRectAtTime(time,false)", "canAddToMotionGraphicsTemplate(comp)", "R.font_ok=(got===CFG.font)&&sub!==true", "fontObject", "isSubstitute",
                 "var H=[\"+CFG.heights.join(','", "var h=H[i];"):
        assert call in js, call
    assert js.count("expose(") == 6 and "app.quit" not in js and "JSON." not in js and "app.newProject()" in js
    # it works only in an empty untitled project: one with a file or any item is refused before anything is made
    assert js.index("app.project.file!==null || app.project.numItems>0") < js.index("addComp(")
    # the same builder with other data makes another script: nothing about the look is in the script text itself
    other = json.loads(json.dumps(style))
    other["look"].update(fill="#112233", size=80, postscript="Inter-Bold")
    cfg2 = _cfg(TT.builder_jsx(SID, other, w=1080, h=1920, fps=30, seconds=30, out_dir="/o", result="/o/r.json"))
    assert cfg2["fill"] == pytest.approx([0x11 / 255, 0x22 / 255, 0x33 / 255]) and cfg2["size_px"] == 80 and cfg2["font"] == "Inter-Bold"
    assert TT.builder_jsx(SID, style, w=1080, h=1920, fps=30, seconds=30, out_dir="/w", result="/w/r.json").split(";\n", 1)[1] == \
        TT.builder_jsx(SID, other, w=1080, h=1920, fps=30, seconds=30, out_dir="/o", result="/o/r.json").split(";\n", 1)[1]
    # ASCII only: a folder with accents or a line separator cannot end the script's string early
    odd = TT.builder_jsx(SID, style, w=1080, h=1920, fps=30, seconds=30, out_dir="/w/caf\u00e9 \u2028x", result="/w/r\u2029.json")
    assert all(ord(c) < 128 for c in odd) and _cfg(odd)["out"] == "/w/caf\u00e9 \u2028x"


def test_builder_script_scales_to_the_frame(style):
    cfg = _cfg(TT.builder_jsx(SID, style, w=1440, h=2560, fps=30, seconds=30, out_dir="/w", result="/w/r.json"))
    assert cfg["k"] == pytest.approx(1440 / 1080) and cfg["size_px"] == pytest.approx(80) and cfg["pady"] == pytest.approx(22 * 1440 / 1080 + 9, abs=1e-3)


@pytest.mark.parametrize("w,h", [(1080, 1920), (1440, 2560), (1080, 1350)])
def test_pill_height_matches_the_engine_at_every_size(style, w, h):
    """The stroke does not grow with the size and hinting steps the glyph box unevenly: the template looks its pill
    height up in the engine's own table, so it is the engine's height at every whole size the Size control spans."""
    r = TS.Renderer(dict(TS.Type.defaults), w, h, TS.scaled_rect("all_916", w, h))
    lo, hi = TT.size_range(style)
    assert (lo, hi) == (20, 240)
    for size in range(lo, hi + 1):
        x0, y0, x1, y1 = r.title_extent({"text": "Shop now", "size": size}, 0.8)
        assert TT.pill_height(style, w / 1080, size) == pytest.approx(y1 - y0, abs=0.01), size
    assert TT.pill_height(style, w / 1080, 500) == TT.pill_height(style, w / 1080, hi)  # held inside the control's range


def _node(tmp_path, code: str):
    f = tmp_path / "t.js"
    f.write_text(code, encoding="utf-8")
    r = subprocess.run(["node", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


NASTY = ["\u2028", "\u2029", "a\tb", "C:\\new", "\\u0041", 'say "hi" and \'bye\'', "קנו עכשיו", "اشتر الآن", "अभी खरीदें", "Shop 🎉 now",
         "\x01ctl\x1f", "line\nbreak\r", "back\\slash\\", "</script>"]


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the scripts' own string helpers")
def test_strings_survive_the_scripts_round_trip(tmp_path):
    """Every string helper the scripts use, run as written: _q (Premiere's quoting) gives JSON that parses back to the
    same text; _unq reads Premiere's escaped text back exactly (C:\\new stays a backslash and n; a literal \\u0041 stays
    six characters); _withWords then _words returns the words; the builder's own _json parses back."""
    helpers = TT._PLACE[:TT._PLACE.index("var P=")]
    build_json = TT._BUILDER[TT._BUILDER.index("function _json"):TT._BUILDER.index("try{")]
    code = J.SHIM + helpers + build_json + "var C=" + json.dumps(NASTY, ensure_ascii=True) + ";var out=[];" + r"""
for(var i=0;i<C.length;i++){var s=C[i];
 var tev='{"textEditValue":"old","fontEditValue":["Montserrat-Bold"]}';
 out.push({q:JSON.parse(_q(s))===s, j:JSON.parse(_json(s))===s, unq:_unq(JSON.stringify(s).slice(1,-1))===s,
           words:_words(_withWords(tev,s))===s, font:_unq(_withWords(tev,s).match(_FEV)[1])==='Montserrat-Bold'});}
console.log(JSON.stringify(out));"""
    got = _node(tmp_path, code)
    for s, g in zip(NASTY, got, strict=True):
        assert all(g.values()), (s, g)


@pytest.mark.skipif(not shutil.which("node"), reason="node checks the script's syntax")
def test_builder_and_placement_scripts_parse(style, tmp_path):
    plan = _plan(style)
    plan["set"][0]["value"] = "".join(NASTY)
    plan["reference"]["name"] = "title: " + "".join(NASTY)[:40]
    for name, code in (("build", TT.builder_jsx(SID, style, w=1080, h=1920, fps=30, seconds=30, out_dir="/w", result="/w/r.json")),
                       ("place", TT.place_jsx(plan, "ad_9x16 \u2028", "/p/templates/s.mogrt", 30))):
        assert all(ord(c) < 128 for c in code), name
        f = tmp_path / f"{name}.js"
        f.write_text(code, encoding="utf-8")
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    js = TT.place_jsx(plan, "s", "/m", 30)
    got = json.loads(js[js.index("var P=") + 6:js.index(";var s=_seq(")])
    assert got == plan  # the plan arrives as it was sent, every character


# ---------------------------------------------------------------- geometry and the fill plan
def test_placed_centre_is_where_the_engine_draws_the_pill(style):
    """The fill plan's position is the rendered title's own centre: drawn by the type engine, measured on its pixels."""
    for ti in ({"text": "Shop now", "y": 0.8}, {"text": "A much longer end line here", "y": 0.3, "size": 48}, {"text": "Go", "x": 0.2, "y": 0.6}):
        p = dict(TS.Type.defaults, shadow=0.0)
        r = TS.Renderer(p, 1080, 1920, TS.scaled_rect("all_916", 1080, 1920))
        im = TS.Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        box = r.title(im, dict(ti, start=0.0, end=2.0), 1.0)
        got = TT.placed_centre(ti, style, 1080, 1920, "all_916", {"shadow": 0.0})
        assert got["centre"] == pytest.approx([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], abs=2.0), ti
        assert got["box"] == pytest.approx([box[2] - box[0], box[3] - box[1]], abs=3.0)


def _plan(style, tp=None, unit="fraction", **title):
    t = {"text": "Shop now", "start": 1.5, "end": 2.6, "role": "cta", "y": 0.8, **title}
    placed = TT.placed_centre(t, style, 1080, 1920, "all_916", tp)
    return TT.fill_plan(t, title_id="title-1", style_id=SID, style=style, template={"mogrt": "templates/s/s.mogrt", "sha256": "a" * 64}, w=1080, h=1920,
                        fps=30, tl_in=45, tl_out=78, placed=placed, reference={"name": "title: Shop now", "track": 2, "start": 45}, track=3, font=False,
                        tp=tp, unit=unit)


def test_fill_plan_sets_each_control_from_the_titles_definition(style):
    p = _plan(style)
    by = {s["control"]: s for s in p["set"]}
    assert set(by) == {c["name"] for c in style["controls"].values()} and p["set"][0]["kind"] == "text"
    assert by["Title text"]["value"] == "Shop now"
    assert by["Text colour"]["value"] == [255, 0x14, 0x14, 0x14] and by["Pill colour"]["value"] == [255, 0xFF, 0xD8, 0x4D]  # the engine's defaults
    assert by["Size"]["value"] == 60.0
    c = TT.placed_centre({"text": "Shop now", "y": 0.8}, style, 1080, 1920, "all_916")["centre"]
    assert by["Position"]["value"] == pytest.approx([c[0] / 1080, c[1] / 1920], abs=1e-6) and by["Position"]["pixels"] == c and by["Position"]["unit"] == "fraction"
    assert p["place"] == {"at": 45, "frames": 33, "fps": 30.0, "rate": "30"} and p["track"] == 3
    assert p["reference"] == {"name": "title: Shop now", "track": 2, "start": 45, "switch_off": True}
    assert p["font"] is None and "not a recorded pass" in p["font_note"] and p["template"]["sha256"] == "a" * 64
    q = _plan(style, colour="#FFFFFF", fill="#102030", size=72)
    qb = {s["control"]: s["value"] for s in q["set"]}
    assert qb["Text colour"] == [255, 255, 255, 255] and qb["Pill colour"] == [255, 0x10, 0x20, 0x30] and qb["Size"] == 72.0
    px = {s["control"]: s["value"] for s in _plan(style, unit="pixels")["set"]}
    assert px["Position"] == c  # the unit the probe recorded for this template
    with pytest.raises(ValueError):
        _plan(style, unit=None)
    f = TT.fill_plan({"text": "x"}, title_id="t", style_id=SID, style=style, template={"mogrt": "m", "sha256": "b" * 64}, w=1080, h=1920, fps=30,
                     tl_in=0, tl_out=10, placed={"centre": [540, 960], "size": 60}, reference={"name": "r", "track": 2, "start": 0}, track=3, font=True)
    assert f["font"] == {"family": "Montserrat", "postscript": "Montserrat-Bold"} and f["font_note"] is None


def test_fill_plan_takes_the_jobs_type_params_as_the_engine_draws_them(style):
    """The job's own highlight and box text, not the engine's defaults: the plan's colours are the colours of the
    rendered pill and its text."""
    tp = {"highlight": "#00A86B", "box_text": "#FFFFFF"}
    by = {s["control"]: s["value"] for s in _plan(style, tp)["set"]}
    assert by["Pill colour"] == [255, 0x00, 0xA8, 0x6B] and by["Text colour"] == [255, 255, 255, 255]
    p = dict(TS.Type.defaults, shadow=0.0, **tp)
    r = TS.Renderer(p, 1080, 1920, TS.scaled_rect("all_916", 1080, 1920))
    im = TS.Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    x0, y0, x1, y1 = r.title(im, {"text": "Shop now", "y": 0.8, "start": 0.0, "end": 2.0}, 1.0)
    px = np.asarray(im)
    assert list(px[(y0 + y1) // 2, x0 + 12][:3]) == by["Pill colour"][1:]  # inside the pad, left of the words
    inside = px[y0:y1, x0:x1].reshape(-1, 4)
    assert ((inside[:, :3] == by["Text colour"][1:]).all(axis=1) & (inside[:, 3] == 255)).sum() > 200  # the words


# ---------------------------------------------------------------- the rows and the fallback
def _table(folder: Path, sha: str, tpl_rows: list[str], prem_rows: tuple = ("clip.disable",), status="pass", unit="fraction", font="Montserrat-Bold",
           build="7") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for f in REPO_TABLES.glob("*.json"):
        shutil.copy(f, folder / f.name)
    f = next(folder.glob("premiere-*.json"))
    doc = json.loads(f.read_text(encoding="utf-8"))
    when = (datetime.datetime.now().astimezone() - datetime.timedelta(minutes=5)).isoformat(timespec="seconds")
    for op in prem_rows:
        doc["operations"][op] = {"status": status, "detail": "test", "source": "probe", "probed_at": when}
    extra = {"mogrt.param.point.write": {"unit": unit} if unit else {}, "mogrt.text.font.write": {"font": font}}
    doc["templates"][sha] = {"name": "t.mogrt", "operations": {op: {"status": status, "detail": "test", "source": "probe", "probed_at": when, **extra.get(op, {})}
                                                               for op in tpl_rows}}
    assert C.check(doc) == []
    f.write_text(json.dumps(doc), encoding="utf-8")
    assert doc["build"] == build


def test_rows_a_template_title_relies_on(style):
    prem, tpl = TT.rows(style, "Shop now")
    assert prem == ["xml.import", "clip.disable"]
    assert set(tpl) == {"mogrt.place", "mogrt.params.list", "mogrt.duration.set", "mogrt.text.write", "mogrt.text.survives_reopen",
                        "mogrt.param.colour.write", "mogrt.param.number.write", "mogrt.param.point.write"}
    assert "mogrt.text.write_unicode" in TT.rows(style, "Jetzt kaufen für 5 €")[1] and "mogrt.text.font.write" in TT.rows(style, "x", font=True)[1]
    assert set(prem + tpl) <= set(C.ops_for("premiere")) and set(tpl) <= set(C.TEMPLATE_OPS)


def test_unproven_is_judged_per_template_file(style, tmp_path):
    prem, tpl = TT.rows(style, "Shop now")
    assert TT.unproven(prem, tpl, "a" * 64, REPO_TABLES) == tpl  # the recorded table proves clip.disable (probe of 14 Dec, second run) but has no rows for this file
    _table(tmp_path / "t", "a" * 64, tpl)
    assert TT.unproven(prem, tpl, "a" * 64, tmp_path / "t") == [] and TT.point_unit("a" * 64, tmp_path / "t") == "fraction"
    assert TT.unproven(prem, tpl, "b" * 64, tmp_path / "t") == tpl  # another file is not proven by these rows
    _table(tmp_path / "u", "a" * 64, [r for r in tpl if r != "mogrt.param.point.write"])
    assert TT.unproven(prem, tpl, "a" * 64, tmp_path / "u") == ["mogrt.param.point.write"]
    _table(tmp_path / "nu", "a" * 64, tpl, unit=None)  # a point pass with no unit recorded is not proven
    assert TT.unproven(prem, tpl, "a" * 64, tmp_path / "nu") == ["mogrt.param.point.write"] and TT.point_unit("a" * 64, tmp_path / "nu") is None
    _table(tmp_path / "px", "a" * 64, tpl, unit="pixels")
    assert TT.point_unit("a" * 64, tmp_path / "px") == "pixels"
    _table(tmp_path / "v", "a" * 64, tpl, status="fail")
    assert set(TT.unproven(prem, tpl, "a" * 64, tmp_path / "v")) == set(prem[1:] + tpl)
    assert not TT.font_proven("a" * 64, "Montserrat-Bold", tmp_path / "t")
    _table(tmp_path / "w", "a" * 64, tpl + ["mogrt.text.font.write"])
    assert TT.font_proven("a" * 64, "Montserrat-Bold", tmp_path / "w") and not TT.font_proven("b" * 64, "Montserrat-Bold", tmp_path / "w")
    _table(tmp_path / "h", "a" * 64, tpl + ["mogrt.text.font.write"], font="Helvetica-Bold")
    assert not TT.font_proven("a" * 64, "Montserrat-Bold", tmp_path / "h")  # a pass with another font proves nothing about this one


# ---------------------------------------------------------------- the store
def _store(root: Path, style: dict, size=(1080, 1920), builder=TT.BUILDER, body=b"template") -> Path:
    d = TT.build_dir(SID, *size, root)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{SID}.mogrt").write_bytes(body + b" " + str(size).encode())
    (d / f"{SID}.aep").write_bytes(b"project")
    rec = {"style": SID, "style_sha256": TT.style_sha(style), "builder": builder, "mogrt": f"{SID}.mogrt", "aep": f"{SID}.aep",
           "mogrt_sha256": C.sha256_file(d / f"{SID}.mogrt"), "aep_sha256": C.sha256_file(d / f"{SID}.aep"),
           "aftereffects": {"version": "27.0", "build": "78"}, "size": list(size), "fps": 30}
    (d / "build.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


def test_store_serves_only_an_intact_template_of_the_current_style(style, tmp_path):
    rec, why = TT.built(SID, style, 1080, 1920, tmp_path)
    assert rec is None and "no template is built" in why and "1080x1920" in why
    d = _store(tmp_path, style)
    assert d == tmp_path / SID / "1080x1920"
    rec, why = TT.built(SID, style, 1080, 1920, tmp_path)
    assert why == "" and Path(rec["mogrt"]) == d / f"{SID}.mogrt" and rec["mogrt_sha256"] == C.sha256_file(d / f"{SID}.mogrt")
    assert TT.built(SID, style, 1440, 2560, tmp_path)[0] is None and TT.built(SID, style, 1080, 1350, tmp_path)[0] is None  # each frame size its own build
    _store(tmp_path, style, size=(1440, 2560))
    assert TT.built(SID, style, 1440, 2560, tmp_path)[0]["mogrt_sha256"] != rec["mogrt_sha256"]
    changed = json.loads(json.dumps(style))
    changed["look"]["fill"] = "#000000"
    assert "has changed since" in TT.built(SID, changed, 1080, 1920, tmp_path)[1]
    (d / f"{SID}.mogrt").write_bytes(b"edited by hand")
    assert "sha256 differs" in TT.built(SID, style, 1080, 1920, tmp_path)[1]
    _store(tmp_path, style, builder="luigi.title-template/0")
    assert "another builder" in TT.built(SID, style, 1080, 1920, tmp_path)[1]


def test_store_digest_moves_with_a_build_and_its_bytes(style, tmp_path):
    a = TT.store_digest(tmp_path)
    d = _store(tmp_path, style)
    b = TT.store_digest(tmp_path)
    (d / f"{SID}.mogrt").write_bytes(b"changed in place, record untouched")
    c = TT.store_digest(tmp_path)
    _store(tmp_path, style, size=(1080, 1350))
    assert len({a, b, c, TT.store_digest(tmp_path)}) == 4
    assert TT.font_for_template(C.sha256_file(tmp_path / SID / "1080x1350" / f"{SID}.mogrt"), tmp_path) == "Montserrat-Bold"
    assert TT.font_for_template("f" * 64, tmp_path) is None


def test_store_digest_follows_the_licences(tmp_path, monkeypatch):
    from luigi.edit import licences as L
    lic = tmp_path / "licences.json"
    lic.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(L, "PATH", lic, raising=False)
    a = TT.store_digest(tmp_path)
    lic.write_text('{"x": 1}', encoding="utf-8")
    assert TT.store_digest(tmp_path) != a


# ---------------------------------------------------------------- After Effects: the runner and the rows
def test_runner_refuses_without_the_flag_the_setting_or_a_running_app(tmp_path, monkeypatch):
    assert AE.ready({})[0] is None and "LUIGI_AE=1" in AE.ready({})[1]
    with pytest.raises(AE.Refused):
        AE.run("alert(1)", tmp_path, "x", tmp_path / "r.json", env={})
    assert not (tmp_path / "x.jsx").exists()  # refused before anything was written or sent
    on, off = tmp_path / "on.txt", tmp_path / "off.txt"
    on.write_text('["Main Pref Section v2"]\r\t"Pref_SCRIPTING_FILE_NETWORK_SECURITY" = 01\r', encoding="utf-8")
    off.write_text('\t"Pref_SCRIPTING_FILE_NETWORK_SECURITY" = "0"\r', encoding="utf-8")
    assert AE.scripting_allowed(files=[on]) is True and AE.scripting_allowed(files=[off]) is False and AE.scripting_allowed(files=[tmp_path / "none"]) is None
    monkeypatch.setattr(AE.APPS, "installed", lambda app: [{"app": app, "version": "27.0", "build": "78", "os": "mac", "path": "/Applications/AE/AE.app"}])
    monkeypatch.setattr(AE, "scripting_allowed", lambda v=None, files=None: False)
    if AE.sys.platform == "darwin":
        assert "is off" in AE.ready({"LUIGI_AE": "1"})[1] and "Luigi does not" in AE.ready({"LUIGI_AE": "1"})[1]
        monkeypatch.setattr(AE, "scripting_allowed", lambda v=None, files=None: True)
        monkeypatch.setattr(AE, "running", lambda p: False)
        assert "not running" in AE.ready({"LUIGI_AE": "1"})[1]
    cmd = AE.applescript("/Applications/AE/AE.app", Path('/w/a "b".jsx'))
    assert cmd[0] == "/usr/bin/osascript" and 'DoScriptFile "/w/a \\"b\\".jsx"' in cmd[2]


def test_build_refused_records_nothing_as_a_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_TITLE_TEMPLATES", str(tmp_path / "store"))
    r = TT.build(SID, w=1080, h=1920, fps=30, work=tmp_path / "w", env={})
    assert not r["ok"] and r["refused"] and r["record"] is None and all(v["status"] == "not_run" for v in r["rows"].values())
    assert not (tmp_path / "store" / SID / "build.json").exists()
    with pytest.raises(ValueError):
        TT.build("no_such_style", w=1080, h=1920, fps=30, work=tmp_path / "w", env={})


def test_ae_rows_are_judged_on_what_came_back():
    good = {"ok": True, "app": "27.0", "build": "78", "font_ok": True, "errors": [],
            "steps": {"script": True, "build": True, "font": "Montserrat-Bold", "controls": {"added": 5, "wanted": 5, "count": 5}, "aep": True, "mogrt": True, "export_returned": None}}
    rows = TT.ae_rows(good)
    assert {k: v["status"] for k, v in rows.items()} == {op: "pass" for op in C.AE_OPS if op not in C.NOT_AVAILABLE}
    bad = json.loads(json.dumps(good))
    bad.update(font_ok=False)
    bad["steps"].update(font="ArialMT", mogrt=False, export_returned=True, controls={"added": 4, "wanted": 5, "count": 4})
    r = TT.ae_rows(bad)
    assert (r["ae.font.resolve"]["status"], r["ae.mogrt.export"]["status"], r["ae.template.controls"]["status"]) == ("fail", "fail", "fail")
    assert "returned True" in r["ae.mogrt.export"]["detail"]  # a call that says yes with no file is a fail
    refused = {"ok": False, "app": "27.0", "errors": ["After Effects has a project open (mine.aep)"], "steps": {"script": True}}
    r = TT.ae_rows(refused)
    assert r["ae.template.build"]["status"] == "error" and r["ae.mogrt.export"]["status"] == "not_run"
    assert TT.ae_rows(None)["ae.script.run"]["status"] == "error"
    d = C.record("aftereffects", "27.0", "78", rows, bridge="applescript-extendscript")
    assert C.check(d) == []


# ---------------------------------------------------------------- Premiere: the placement script
def test_placement_script_switches_the_reference_off_only_after_every_step_reads_back(style):
    p = _plan(style)
    js = TT.place_jsx(p, "ad_9x16", "/pkg/templates/s/s.mogrt", 30)
    tick = J.TICKS // 30
    assert js.startswith(J.SHIM) and f"var at={45 * tick},end={78 * tick}" in js and '"/pkg/templates/s/s.mogrt"' in js and '_seq("ad_9x16")' in js
    assert json.dumps(p, ensure_ascii=True) in js and "JSON." not in js and "importMGT(" in js
    assert js.index("if(all){") < js.index("ref.disabled=true") and "ref.name===P.reference.name" in js and f"_at(s.videoTracks[P.reference.track],{45 * tick})" in js
    assert "k.end=_t(end)" in js and "setColorValue(v[0],v[1],v[2],v[3],true)" in js
    assert "fontEditValue" in js and "if(P.font)" in js  # the font only when the plan carries one
    # before anything is placed: the track is there, and empty over the title's frames; a second run finds its own clip
    assert js.index("P.track>=s.videoTracks.numTracks") < js.index("importMGT(") and js.index("_over(tr,at,end)") < js.index("importMGT(")
    assert "out.already=true" in js and "the rendered reference is still on" in js


def _second_run(tmp_path, style, ref_disabled: bool) -> dict:
    """The placement script run in node against a fake Premiere whose title templates track already holds this
    title's template (an earlier run's)."""
    p = _plan(style)
    tick = J.TICKS // 30
    js = TT.place_jsx(p, "s", "/m.mogrt", 30)
    assert js.rstrip().endswith("_j(out);")
    fake = f"""
function Time(){{this.ticks='0';}}
function clip(name,a,b,off){{return {{name:name,start:{{ticks:String(a)}},end:{{ticks:String(b)}},disabled:off}};}}
function track(cs){{var t={{clips:{{numItems:cs.length}}}};for(var i=0;i<cs.length;i++)t.clips[i]=cs[i];return t;}}
var REF=clip('title: Shop now',{45 * tick},{78 * tick},{str(ref_disabled).lower()});
var TPL=clip('title template: title-1',{45 * tick},{78 * tick},false);
var SEQ={{name:'s',videoTracks:{{numTracks:4,0:track([]),1:track([]),2:track([REF]),3:track([TPL])}},importMGT:function(){{throw new Error('imported again');}}}};
var app={{project:{{sequences:{{numSequences:1,0:SEQ}}}}}};
"""
    return _node(tmp_path, fake + js.rstrip()[:-len("_j(out);")] + "console.log(_j(out));")


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the placement script against a fake Premiere")
def test_a_second_run_reports_what_the_first_left(style, tmp_path):
    done = _second_run(tmp_path, style, ref_disabled=True)
    assert done["already"] and done["reference_off"] and done["error"] is None and "switched the reference off" in done["reference_why"]
    left = _second_run(tmp_path, style, ref_disabled=False)
    assert left["already"] and not left["reference_off"] and left["error"] is None and "still on" in left["reference_why"]


def test_titles_command_exit_codes(monkeypatch, capsys):
    from luigi.export import cli
    from luigi.export.adobe import premiere as P
    args = type("A", (), {"package": "p", "seq": "s", "aspect": "9:16"})()

    def gives(*titles):
        monkeypatch.setattr(P, "place_titles", lambda *a, **k: {"titles": list(titles), "saved": None})
    gives({"id": "a", "already": True, "reference_off": True, "reference_why": "already placed by an earlier run, which switched the reference off"})
    assert cli.cmd_titles(args) == 0
    gives({"id": "a", "already": True, "reference_off": False, "reference_why": "already placed by an earlier run, and the rendered reference is still on"})
    assert cli.cmd_titles(args) == 1 and "still on for: a" in capsys.readouterr().out

    def refuse(*a, **k):
        raise P.NotOurs("the active project x was not made by Luigi")
    monkeypatch.setattr(P, "place_titles", refuse)
    assert cli.cmd_titles(args) == 2 and "refused, nothing placed: the active project x" in capsys.readouterr().out


@pytest.mark.parametrize("fps,want", [(30, Fraction(30)), ("30/1", Fraction(30)), (29.97, Fraction(30000, 1001)), ("30000/1001", Fraction(30000, 1001)),
                                      (23.976, Fraction(24000, 1001)), (25.0, Fraction(25)), (12.5, Fraction(25, 2)), (59.94, Fraction(60000, 1001))])
def test_fractional_frame_rates_place_on_exact_ticks(style, fps, want):
    assert TT.rate(fps) == want
    js = TT.place_jsx(_plan(style), "s", "/m", fps)  # no crash on 29.97 or 23.976
    at = Fraction(45) * J.TICKS / want
    assert at.denominator == 1 and f"var at={int(at)}," in js  # Premiere's ticks per frame are whole at these rates


def _fake_premiere(sent: list, active: str, build="7", placed=True):
    from luigi.export.adobe import probe as PR

    def send(code):
        sent.append(code)
        if code == PR.OPEN:
            return {"active": active, "open": [active], "count": 1, "error": None}
        if code == PR.APP:
            return {"version": "27.0.1", "build": build}
        if "importMGT(" in code:
            return {"id": "t", "placed": placed, "reference_off": placed, "steps": []}
        return {"ok": True}
    return send


def test_place_titles_refuses_a_project_luigi_did_not_make(tmp_path, monkeypatch):
    from luigi.export.adobe import premiere as P
    from luigi.export.adobe import probe as PR
    (tmp_path / "handoff.json").write_text(json.dumps({"rate": "30/1", "elements": []}), encoding="utf-8")
    sent = []
    monkeypatch.delenv("LUIGI_PREMIERE_OWNED", raising=False)
    with pytest.raises(P.NotOurs):
        P.place_titles(tmp_path, "ad_9x16", "9:16", send=_fake_premiere(sent, "/Users/someone/Documents/theirs.prproj"))
    assert sent == [PR.OPEN]  # only the read of what is open was sent


# ---------------------------------------------------------------- deliver with templates (slow)
def _deliver(d: Path, params: dict):
    src = d / "src"
    src.mkdir(parents=True, exist_ok=True)
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    edl = d / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}], "cutaways": []}))
    tr = d / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    return run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr},
               {"name": "t", "aspects": ["9:16"], "type": {"titles": [{"text": "Shop now", "start": 1.5, "end": 2.6, "role": "cta"}]}, **params},
               cache_root=d / "cache")


def _doc(pkg: Path) -> dict:
    return json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def proven(tmp_path_factory):
    """A deliver with a built template in the store and a table that proves every row for that file."""
    mp = pytest.MonkeyPatch()
    d = tmp_path_factory.mktemp("b7t")
    st = TT.styles()["styles"][SID]
    sd = _store(d / "store", st)
    sha = C.sha256_file(sd / f"{SID}.mogrt")
    _table(d / "tables", sha, TT.rows(st, "Shop now")[1])
    mp.setenv("LUIGI_TITLE_TEMPLATES", str(d / "store"))
    mp.setattr(C, "DIR", d / "tables")
    r = _deliver(d / "run", {"package": {"titles": "template"}})
    yield {"pkg": Path(r.files["package"]), "result": r, "dir": d, "sha": sha}
    mp.undo()


@pytest.mark.slow
def test_title_template_package(proven):
    """The contract (docs/B7_TITLES.md): the placed template is its own element; the rendered reference keeps its
    own, rendered, and names the template element that switches it off."""
    pkg, sha = proven["pkg"], proven["sha"]
    doc = _doc(pkg)
    ref = next(e for e in doc["elements"] if e["kind"] == "title")
    t = next(e for e in doc["elements"] if e["kind"] == "title_template")
    assert ref["mode"] == "rendered" and ref["template_element"] == t["id"] == f"{ref['id']}-template" and ref["switch_off_when_placed"] is True
    assert ref["regen"] and ref["regen"] in doc["recipes"] and any(r["id"] == ref["id"] for r in doc["rendered_only"])  # the reference keeps its recipe
    assert t["mode"] == "template" and t["level"] == "template" and t["reference"] == ref["id"] and t["name"] == f"title template: {ref['id']}"
    assert doc["modes"]["template"] == 1 and t["tl"] == ref["tl"] and t["definition"]["text"] == "Shop now" == ref["definition"]["text"]
    assert set(t["relies_on"]) == set(sum(TT.rows(TT.styles()["styles"][SID], "Shop now"), []))
    assert t["template"]["sha256"] == sha and t["template"]["text_control"] == "Title text" and t["template"]["style"] == SID
    assert t["template"]["mogrt"] == f"templates/{SID}/1080x1920/{SID}.mogrt" and C.sha256_file(pkg / t["template"]["mogrt"]) == sha and (pkg / t["template"]["aep"]).is_file()
    assert t["fonts"] == ["Montserrat"] and (pkg / "fonts" / "Montserrat[wght].ttf").is_file() and (pkg / "fonts" / "OFL-montserrat.txt").is_file()
    by = {s["control"]: s["value"] for s in t["fill"]["set"]}
    assert by["Title text"] == "Shop now" and t["fill"]["reference"]["name"] == ref["name"] and t["fill"]["place"]["frames"] == t["tl"]["out"] - t["tl"]["in"]
    # the XML: the reference clip is on (it plays until a template is placed over it), and the templates track is there, empty
    s = doc["sequences"][0]
    assert s["tracks"]["video"][t["fill"]["track"]].endswith("title templates") and s["tracks"]["video"][t["fill"]["reference"]["track"]].endswith("titles")
    assert t["track"] == s["tracks"]["video"][t["fill"]["track"]].split(" ")[0]
    x = X.read((pkg / s["xml"][next(iter(s["xml"]))]["originals"]).read_text(encoding="utf-8"))
    xr = next(c for c in x["clips"] if c["name"] == ref["name"])
    assert xr["enabled"] and not [c for c in x["clips"] if c["kind"] == "video" and c["track"] == t["fill"]["track"]]
    assert HO.verify(pkg, deep=False)["ok"], [c for c in HO.verify(pkg, deep=False)["checks"] if not c["ok"]]
    assert "title templates" in (pkg / "IMPORT.md").read_text(encoding="utf-8").lower() and "luigi premiere titles" in (pkg / "IMPORT.md").read_text(encoding="utf-8")
    assert "luigi/title-templates" in proven["result"].models


@pytest.mark.slow
def test_title_place_runs_preflight_for_the_running_premiere(proven, tmp_path, monkeypatch):
    """place_titles places a template only where the running Premiere (its version and build, asked of the app) is
    proven for it and its font is installed: another build, or the font missing, leaves the rendered title on and
    sends no placement."""
    from luigi.export.adobe import premiere as P
    pkg, d = proven["pkg"], proven["dir"]
    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(tmp_path))
    active = str(tmp_path / "luigi_scratch" / "p.prproj")
    sent = []
    r = P.place_titles(pkg, "s", "9:16", send=_fake_premiere(sent, active), tables=d / "tables", font_search=[pkg / "fonts"])
    assert [t.get("placed") for t in r["titles"]] == [True] and sum("importMGT(" in c for c in sent) == 1 and r["fallback"] == []
    sent.clear()
    r = P.place_titles(pkg, "s", "9:16", send=_fake_premiere(sent, active, build="8"), tables=d / "tables", font_search=[pkg / "fonts"])
    assert r["titles"][0]["skipped"] and "build 8" in r["titles"][0]["error"] and not any("importMGT(" in c for c in sent) and r["saved"] is None
    sent.clear()
    r = P.place_titles(pkg, "s", "9:16", send=_fake_premiere(sent, active), tables=d / "tables", font_search=[tmp_path / "no_fonts"])
    assert r["titles"][0]["skipped"] and not any("importMGT(" in c for c in sent)
    assert r["fallback"] == [e["id"] for e in _doc(pkg)["elements"] if e["mode"] == "template"]


@pytest.mark.slow
def test_title_template_preflight_fails_on_a_missing_font_and_unproven_rows(proven, tmp_path):
    pkg, d = proven["pkg"], proven["dir"]
    ok = HO.preflight(pkg, app_version="27.0.1", build="7", os_name="mac", tables=d / "tables", font_search=[pkg / "fonts"], apps={"premiere": [], "aftereffects": []})
    assert ok["ok"] and not ok["fallback"], [c for c in ok["checks"] if not c["ok"]]
    nofont = HO.preflight(pkg, app_version="27.0.1", build="7", os_name="mac", tables=d / "tables", font_search=[tmp_path], apps={"premiere": [], "aftereffects": []})
    c = next(c for c in nofont["checks"] if c["check"].startswith("fonts needed"))
    t = next(e for e in _doc(pkg)["elements"] if e["mode"] == "template")
    assert not nofont["ok"] and not c["ok"] and "Montserrat" in c["detail"] and "fonts/" in c["detail"] and t["id"] in nofont["fallback"]
    repo = HO.preflight(pkg, app_version="27.0.1", build="7", os_name="mac", tables=REPO_TABLES, font_search=[pkg / "fonts"], apps={"premiere": [], "aftereffects": []})
    assert not repo["ok"] and t["id"] in repo["fallback"] and "mogrt.duration.set" in next(c for c in repo["checks"] if c["check"].startswith("every operation"))["detail"]


@pytest.mark.slow
def test_title_stays_rendered_when_a_row_is_unproven_and_the_cache_key_follows(proven, monkeypatch):
    from luigi.edit.caps.deliver import Deliver
    d = proven["dir"]
    monkeypatch.setenv("LUIGI_TITLE_TEMPLATES", str(d / "store"))
    monkeypatch.setattr(C, "DIR", REPO_TABLES)
    k_tables = Deliver().cache_extra({"package": {"titles": "template"}})  # the repo's own table
    monkeypatch.setattr(C, "DIR", d / "tables")
    k_proven = Deliver().cache_extra({"package": {"titles": "template"}})
    assert k_tables != k_proven and set(k_proven) == {"capability_tables", "title_templates"} and Deliver().cache_extra({"package": {}}) is None
    monkeypatch.setattr(C, "DIR", REPO_TABLES)
    r = _deliver(d / "run", {"package": {"titles": "template"}})  # same inputs and cache; the repo table lacks the template's rows
    assert not r.cached
    doc = _doc(Path(r.files["package"]))
    t = next(e for e in doc["elements"] if e["kind"] == "title")
    assert t["mode"] == "rendered" and "template_element" not in t and doc["modes"]["template"] == 0 and not (Path(r.files["package"]) / "templates").exists()
    assert not any(e["kind"] == "title_template" for e in doc["elements"])
    note = next(n for n in doc["notes"] if " stays rendered: " in n)
    assert "no recorded Premiere proves" in note and "mogrt.place" in note and "clip.disable" not in note  # clip.disable is proven (14 Dec)
    assert "Titles that stay rendered here" in (Path(r.files["package"]) / "IMPORT.md").read_text(encoding="utf-8")
    monkeypatch.setenv("LUIGI_TITLE_TEMPLATES", str(d / "empty_store"))
    r2 = _deliver(d / "run", {"package": {"titles": "template"}})
    assert any("no template is built" in n for n in _doc(Path(r2.files["package"]))["notes"])


@pytest.mark.slow
def test_titles_rendered_by_default_unchanged(tmp_path):
    r = _deliver(tmp_path, {})
    doc = _doc(Path(r.files["package"]))
    assert next(e for e in doc["elements"] if e["kind"] == "title")["mode"] == "rendered" and doc["modes"]["template"] == 0
    assert not any(v.endswith("title templates") for v in doc["sequences"][0]["tracks"]["video"]) and "luigi/title-templates" not in r.models


# ---------------------------------------------------------------- live (skipped unless asked)
@pytest.mark.aftereffects
def test_live_build_in_after_effects(tmp_path, monkeypatch):
    """After Effects, open with no project, its scripting setting on, LUIGI_AE=1: the builder makes the approved style's
    template; the result's rows are all passes and the files are on disk. Writes to a scratch store, not the repo's."""
    if os.environ.get("LUIGI_AE") != "1":
        pytest.skip("After Effects scripting: set LUIGI_AE=1 with After Effects open and its scripting setting on")
    ae, why = AE.ready()
    if ae is None:
        pytest.skip(why)
    if not os.environ.get("LUIGI_TITLE_WORK"):
        pytest.skip("LUIGI_TITLE_WORK names a scratch folder for the build (a luigi_* working folder)")
    store = Path(os.environ["LUIGI_TITLE_WORK"]).expanduser() / "store_test"
    r = TT.build(SID, w=1080, h=1920, fps=30, work=store.parent, store=store)
    assert r["ok"], r
    assert all(v["status"] == "pass" for v in r["rows"].values())
    rec, why = TT.built(SID, TT.styles()["styles"][SID], 1080, 1920, store)
    assert rec and Path(rec["mogrt"]).stat().st_size > 1000 and Path(rec["aep"]).stat().st_size > 1000


@pytest.mark.premiere
def test_live_template_probe_in_premiere():
    """Premiere with the bridge, no project open, LUIGI_PREMIERE=1, and a template built by the test above: the probe
    places it and records its rows (point, length, font, switch-off). Run as `luigi premiere probe --mogrt <it>`."""
    if os.environ.get("LUIGI_PREMIERE") != "1" or os.environ.get("LUIGI_AE") != "1":
        pytest.skip("needs a template built in After Effects (LUIGI_AE=1) and Premiere with the bridge (LUIGI_PREMIERE=1)")
    from luigi.export.adobe import bridge
    from luigi.export.adobe import probe as PR
    if not bridge.available():
        pytest.skip("the Luigi bridge is not answering")
    work = Path(os.environ.get("LUIGI_TITLE_WORK") or "/nonexistent").expanduser()
    mogrt = TT.build_dir(SID, 1080, 1920, work / "store_test") / f"{SID}.mogrt"
    if not mogrt.is_file():
        pytest.skip("no template built yet (run the aftereffects test first, with LUIGI_TITLE_WORK set)")
    doc = PR.Probe(work / "probe", mogrt=mogrt).run()
    rows = next(iter(doc["templates"].values()))["operations"]
    assert doc["stopped"] is None and all(rows[r]["status"] == "pass" for r in TT.rows(TT.styles()["styles"][SID], "Shop now")[1] if r in rows), rows
    assert doc["operations"]["clip.disable"]["status"] == "pass" and rows["mogrt.param.point.write"].get("unit") in TT.POINT_UNITS


def test_no_live_test_without_its_flag():
    """The live tests above skip themselves; nothing in this file reaches After Effects or Premiere otherwise."""
    src = Path(__file__).read_text(encoding="utf-8")
    assert src.count('os.environ.get("LUIGI_AE") != "1"') >= 2 and 'os.environ.get("LUIGI_PREMIERE") != "1"' in src
    assert re.search(r"subprocess\.run\(\[\"node\"", src) and np is not None
