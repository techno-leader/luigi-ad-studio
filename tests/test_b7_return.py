"""B7 PR 7 (B7.6): re-export and return.

Re-export adds a newer package's sequences beside the old ones in an editor's project and never touches an existing
sequence; it writes a change list by element id. `luigi premiere return` reads a sequence back and opens cuts, title
text, caption SRT and levels as a proposed change; everything else it sees is listed, never dropped. The unit tests
stand in for Premiere with read-back answers; the `premiere` tests at the end need LUIGI_PREMIERE=1 and are cleared to
run by the coordinator after review."""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

from luigi.export import changes as CH
from luigi.export.adobe import capability as C
from luigi.export.adobe import jsx as J
from luigi.export.adobe import readback as RB
from luigi.export.adobe import reexport as RX
from luigi.export.adobe import returns as RT

sys.path.insert(0, str(Path(__file__).parent))

TPF = J.TICKS // 30
ROOT = "/Volumes/edit/t_r7_abcd1234/"
APP = {"version": "27.0.1", "build": "7", "os": "mac"}


# ---------------------------------------------------------------- a package and a sequence read back from it
def el(eid, kind, track, tl, src=None, file=None, name=None, **kw):
    e = {"id": eid, "kind": kind, "aspect": "9:16", "track": track, "name": name or eid, "tl": {"in": tl[0], "out": tl[1]}, "level": "native",
         "enabled": True, "mode": "native"}
    if file:
        e["src"] = {"file": file, "in": (src or tl)[0], "out": (src or tl)[1]}
    e.update(kw)
    return e


def package_doc() -> dict:
    els = [el("itm_a", "shot", "V1", (0, 60), (10, 70), "originals/a.mov", "first", slot="v1", scale=100.0),
           el("itm_a-dialogue", "dialogue", "A1", (0, 60), (10, 70), "dialogue/a.wav", "first dialogue", audio_level=0.8),
           el("itm_b", "shot", "V1", (60, 120), (5, 65), "originals/b.mov", "second", slot="v2", scale=100.0),
           el("itm_b-dialogue", "dialogue", "A1", (60, 120), (5, 65), "dialogue/b.wav", "second dialogue"),
           el("itm_c", "cutaway", "V2", (30, 50), (0, 20), "originals/c.mov", "bottle", slot="v3", scale=100.0),
           el("music", "music", "A2", (0, 120), (0, 120), "stems/music.wav", "music (mixed, ducked)", enabled=False),
           el("music-source", "music_source", "A4", (0, 120), (15, 135), "music/song.wav", "music source (ducking as level keys)", audio_level=0.5),
           el("sfx-1", "sfx", "A3", (60, 75), (0, 15), "stems/sfx_01.wav", "sfx whoosh 1", audio_level=0.5),
           el("title-1", "title", "V3", (90, 120), (90, 120), "layers/titles_9x16.mov", "Buy now", level="rendered", mode="rendered",
              definition={"text": "Buy now"}),
           {"id": "captions-9x16", "kind": "captions", "aspect": "9:16", "track": "C1", "level": "native", "mode": "native", "src": {"file": "captions/t_9x16.srt"}}]
    return {"format": "luigi.handoff/2", "name": "t", "project": "prj_TEST", "revision": 7, "package_id": "t_r7_abcd1234", "rate": "30/1",
            "sequences": [{"aspect": "9:16", "name": "t_9x16", "size": [1080, 1920], "frames": 120, "captions_srt": "captions/t_9x16.srt",
                           "roots": {"mac": ROOT.rstrip("/")}, "xml": {"mac": {"originals": "xml/t_9x16_mac.xml"}}}],
            "assets": [{"id": "v1", "file": "originals/a.mov", "conformed": ["media/a_9x16.mp4"]}, {"id": "v2", "file": "originals/b.mov", "conformed": []},
                       {"id": "v3", "file": "originals/c.mov", "conformed": []}],
            "elements": els, "files": [{"path": "originals/a.mov", "sha256": "a" * 64, "bytes": 1}], "recipes": {}}


def lvl(db=None, keys=None):
    if keys is not None:
        return {"varying": True, "keys": [k[0] * TPF for k in keys], "values": [J.level_from_db(k[1]) for k in keys], "value": None}
    return {"varying": False, "keys": [], "values": [], "value": J.level_from_db(db)}


def clip_of(e, **over):
    """What readback.SEQUENCE returns for an element left as the package made it."""
    kind = "video" if e["track"].startswith("V") else "audio"
    tl, src = [e["tl"]["in"], e["tl"]["out"]], [e["src"]["in"], e["src"]["out"]]
    c = {"kind": kind, "track": int(e["track"][1:]) - 1, "name": e["name"], "start": tl[0] * TPF, "end": tl[1] * TPF, "inPoint": src[0] * TPF,
         "outPoint": src[1] * TPF, "media": ROOT + e["src"]["file"], "disabled": not e.get("enabled", True), "speed": 1.0, "texts": None,
         "components": ["Opacity", "Motion"] if kind == "video" else ["Volume", "Channel Volume", "Panner"], "components_error": None,
         "props": ({"Motion/Scale": {"varying": False, "value": e.get("scale", 100.0)}, "Motion/Position": {"varying": False, "value": [0.5, 0.5]},
                    "Opacity/Opacity": {"varying": False, "value": 100.0}} if kind == "video" else
                   {"Volume/Level": lvl(J.db_from_gain(e["audio_level"]) if e.get("audio_level") else 0.0)})}
    for k, v in over.items():
        if k in ("tl", "src"):
            a, b = v
            c.update({"start": a * TPF, "end": b * TPF} if k == "tl" else {"inPoint": a * TPF, "outPoint": b * TPF})
        else:
            c[k] = v
    return c


def sequence(doc, changes=None, drop=(), extra=()) -> dict:
    """A read-back of the package's sequence, with `changes` {element id: overrides} made by hand."""
    v, a = [], []
    for e in doc["elements"]:
        if e["kind"] == "captions" or e["id"] in drop:
            continue
        c = clip_of(e, **(changes or {}).get(e["id"], {}))
        (v if c["kind"] == "video" else a).append(c)
    for c in extra:
        (v if c["kind"] == "video" else a).append(c)
    return {"found": True, "name": "t_9x16_r7", "timebase": str(TPF), "video": v, "audio": a, "transitions": []}


@pytest.fixture
def tables(tmp_path):
    """The shipped table with the three read rows a pass, as the next live probe would record them."""
    src = next(C.DIR.glob("premiere-27.0.1-*-mac.json"))
    d = json.loads(src.read_text(encoding="utf-8"))
    for op in RB.ROWS:
        d["operations"][op] = {**d["operations"]["xml.import"], "detail": "read back (test)"}
    out = tmp_path / "tables"
    out.mkdir()
    (out / src.name).write_text(json.dumps(d), encoding="utf-8")
    return out


def found(doc, seq, tables, **kw):
    return RT.interpret(doc, seq, app=kw.pop("app", APP), tables=tables, **kw)


def whats(rep) -> list[str]:
    return [x["what"] for x in rep["not_carried"]]


# ---------------------------------------------------------------- the diff
def test_an_untouched_sequence_carries_nothing_and_says_the_captions_were_not_read(tables):
    doc = package_doc()
    rep = found(doc, sequence(doc), tables)
    assert rep["changes"] == []
    assert whats(rep) == ["caption words and times"] and "caption.track.read" in rep["not_carried"][0]["why"]
    assert rep["standing"] and rep["root"] == ROOT


def test_a_ripple_trim_is_carried_as_cuts_and_the_dialogue_follows_without_a_word(tables):
    doc = package_doc()
    seq = sequence(doc, {"itm_a": {"tl": (0, 50), "src": (10, 60)}, "itm_a-dialogue": {"tl": (0, 50), "src": (10, 60)},
                         "itm_b": {"tl": (50, 110)}, "itm_b-dialogue": {"tl": (50, 110)}, "itm_c": {"tl": (25, 45), "src": (2, 22)}})
    rep = found(doc, seq, tables)
    cuts = {c["element"]: c for c in rep["changes"] if c["part"] == "cuts"}
    assert set(cuts) == {"itm_a", "itm_b", "itm_c"}
    assert cuts["itm_a"]["tl"] == [0, 50] and cuts["itm_a"]["src"] == [10, 60] and cuts["itm_a"]["was"] == {"tl": [0, 60], "src": [10, 70]}
    assert cuts["itm_b"]["tl"] == [50, 110] and cuts["itm_b"]["src"] == [5, 65]
    assert cuts["itm_c"]["src"] == [2, 22]
    # the music, its stem and the sfx straddle or sit after the edit and did not move: nothing about them
    assert whats(rep) == ["caption words and times"]


def test_a_shot_taken_out_is_a_removal_and_a_replaced_one_is_not(tables):
    doc = package_doc()
    rep = found(doc, sequence(doc, drop=("itm_c",)), tables)
    assert [c for c in rep["changes"] if c["part"] == "cuts"] == [{"part": "cuts", "kind": "remove", "element": "itm_c", "track": "V2", "was": {"tl": [30, 50]}}]
    other = clip_of(doc["elements"][4], media="/Volumes/other/new_take.mov", name="new take")
    rep = found(doc, sequence(doc, drop=("itm_c",), extra=[other]), tables)
    assert not [c for c in rep["changes"] if c["part"] == "cuts"]
    assert "a shot replaced or moved" in whats(rep) and "new media" in whats(rep)


def test_a_music_level_change_on_every_key_is_carried_and_a_dialogue_level_is_listed(tables, monkeypatch):
    doc = package_doc()
    keys = [(15, J.db_from_gain(0.5)), (45, J.db_from_gain(0.25))]
    monkeypatch.setattr(RT, "_xml_clips", lambda *a: {("audio", "music source (ducking as level keys)"): {"level_keys": [(15, 0.5), (45, 0.25)]}})
    moved = [(t, db - 3.0) for t, db in keys]
    seq = sequence(doc, {"music-source": {"props": {"Volume/Level": lvl(keys=moved)}}, "sfx-1": {"props": {"Volume/Level": lvl(J.db_from_gain(0.5) + 2.0)}},
                         "itm_a-dialogue": {"props": {"Volume/Level": lvl(J.db_from_gain(0.8) - 4.0)}}})
    rep = found(doc, seq, tables)
    lv = {c["element"]: c for c in rep["changes"] if c["part"] == "levels"}
    assert lv["music-source"]["kind"] == "music" and lv["music-source"]["db"] == pytest.approx(-3.0, abs=0.01)
    assert lv["sfx-1"]["kind"] == "sfx" and lv["sfx-1"]["db"] == pytest.approx(2.0, abs=0.01)
    d = next(x for x in rep["not_carried"] if x["what"].startswith("dialogue level"))
    assert "-4.0 dB" in d["what"] and "no per-shot dialogue level" in d["why"]


def test_a_one_value_level_premiere_calls_time_varying_is_read_as_its_value(tables):
    """Premiere answers isTimeVarying() true for a Level the XML set to one value, with no keys (the second probe of
    14 Dec 2026). Keyed means having keys: the change to that value is carried, and a Level with keys still is not."""
    doc = package_doc()
    one = {"varying": True, "keys": [], "values": [], "value": J.level_from_db(J.db_from_gain(0.5) + 2.0)}
    rep = found(doc, sequence(doc, {"sfx-1": {"props": {"Volume/Level": one}}}), tables)
    lv = {c["element"]: c for c in rep["changes"] if c["part"] == "levels"}
    assert lv["sfx-1"]["db"] == pytest.approx(2.0, abs=0.01) and not any("keys added" in x["why"] for x in rep["not_carried"])
    keyed = lvl(keys=[(0, -6.0), (20, -12.0)])
    rep = found(doc, sequence(doc, {"sfx-1": {"props": {"Volume/Level": keyed}}}), tables)
    assert not [c for c in rep["changes"] if c["part"] == "levels"] and any("level keys added in Premiere" in x["why"] for x in rep["not_carried"])


def test_a_property_whose_read_threw_is_unread(tables):
    """readback's _k keeps reading after getKeys() throws and records `error`: the return takes no change from it."""
    doc = package_doc()
    bad = {"varying": None, "keys": [], "values": [], "value": J.level_from_db(J.db_from_gain(0.5) + 4.0), "error": "getKeys failed"}
    rep = found(doc, sequence(doc, {"sfx-1": {"props": {"Volume/Level": bad}}}), tables)
    assert not [c for c in rep["changes"] if c["part"] == "levels"]
    assert any(x["what"] == "sfx level" and "could not be read (getKeys failed)" in x["why"] for x in rep["not_carried"])
    sc = {"varying": False, "keys": [], "values": [], "value": 130.0, "error": "isTimeVarying failed"}
    rep = found(doc, sequence(doc, {"itm_a": {"props": {"Motion/Scale": sc, "Motion/Position": {"varying": False, "value": [0.5, 0.5]},
                                                         "Opacity/Opacity": {"varying": False, "value": 100.0}}}}), tables)
    assert any(x["what"] == "Scale unread" for x in rep["not_carried"]) and "Scale changed" not in whats(rep)


def _sped_doc():
    """itm_b at the package's speed 0.5: 60 frames on the timeline from source 5 to 35, and no dialogue."""
    doc = package_doc()
    doc["elements"] = [e for e in doc["elements"] if e["id"] != "itm_b-dialogue"]
    b = next(e for e in doc["elements"] if e["id"] == "itm_b")
    b.update(speed=0.5, src={"file": "originals/b.mov", "in": 5, "out": 35})
    return doc


def test_a_clip_at_the_packages_own_speed_is_not_a_change(tables):
    """Premiere's scripting in and out of a sped clip count its scaled frames (source 5 at 0.5 is 10): times the
    package's speed they are the element's source frames, and its speed is the package's, so nothing changed."""
    doc = _sped_doc()
    seq = sequence(doc, {"itm_b": {"inPoint": 10 * TPF, "outPoint": 70 * TPF, "speed": 0.5}})
    rep = found(doc, seq, tables)
    assert rep["changes"] == [] and "a speed change" not in whats(rep)
    seq = sequence(doc, {"itm_b": {"inPoint": 20 * TPF, "outPoint": 80 * TPF, "speed": 0.25}})
    rep = found(doc, seq, tables)
    assert any(x["what"] == "a speed change" and "speed 0.25 where the package has 0.5" in x["why"] for x in rep["not_carried"])
    seq = sequence(doc, {"itm_b": {"inPoint": 14 * TPF, "outPoint": 74 * TPF, "speed": 0.5}})  # slipped 2 source frames
    rep = found(doc, seq, tables)
    assert not [c for c in rep["changes"] if c["part"] == "cuts"] and any("a trim or move of a clip at speed 0.5 is not carried" in x["why"] for x in rep["not_carried"])


def test_the_level_read_and_change_treat_a_level_with_no_keys_as_one_value():
    """The read script takes the one value whenever there are no keys, and the scripted level change multiplies that
    value (not an empty key list) when Premiere calls it time-varying with no keys."""
    assert "if(!o.keys.length)o.value=pr.getValue();" in RB.SEQUENCE
    sc = J.scale_level_keys("s", 0, 0, 0.5)
    assert "out.keyed=!!(ks&&ks.length)" in sc and "pr.setValue(b*0.5,true)" in sc


def test_captions_from_the_editors_srt(tables, tmp_path):
    doc = package_doc()
    (tmp_path / "captions").mkdir()
    (tmp_path / "captions" / "t_9x16.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nMy skin felt like paper\n\n2\n00:00:01,000 --> 00:00:02,000\nNow soft\n\n",
                                                      encoding="utf-8")
    new = "﻿1\r\n00:00:00,000 --> 00:00:01,000\r\nMy skin felt like silk\r\n\r\n2\r\n00:00:01,100 --> 00:00:02,000\r\nNow soft\r\n"
    rep = found(doc, sequence(doc), tables, pkg=tmp_path, srt_text=new)
    caps = [c for c in rep["changes"] if c["part"] == "captions"]
    assert [(c["cue"], c["words"], c["times"], c["text"], c["tl"]) for c in caps] == [(1, True, False, "My skin felt like silk", [0, 30]), (2, False, True, "Now soft", [33, 60])]
    assert "caption words and times" not in whats(rep)
    rep = found(doc, sequence(doc), tables, pkg=tmp_path, srt_text="1\n00:00:00,000 --> 00:00:02,000\nAll one\n")
    assert "captions added or removed" in whats(rep) and not [c for c in rep["changes"] if c["part"] == "captions"]


def test_the_change_list_between_two_packages_is_by_element_id():
    a = package_doc()
    b = copy.deepcopy(a)
    b.update(revision=8, package_id="t_r8_feedbeef")
    b["elements"] = [e for e in b["elements"] if e["id"] != "itm_c"] + [el("itm_d", "cutaway", "V2", (70, 80), (0, 10), "originals/d.mov")]
    nb = next(e for e in b["elements"] if e["id"] == "itm_b")
    nb["tl"] = {"in": 60, "out": 110}
    next(e for e in b["elements"] if e["id"] == "sfx-1")["audio_level"] = 0.7
    b["files"] = [{"path": "originals/a.mov", "sha256": "b" * 64, "bytes": 1}]
    rep = CH.changes(a, b)
    d = rep["aspects"]["9:16"]
    assert [x["id"] for x in d["added"]] == ["itm_d"] and [x["id"] for x in d["removed"]] == ["itm_c"]
    ch = {x["id"]: x["fields"] for x in d["changed"]}
    assert ch["itm_b"] == {"tl": [[60, 120], [60, 110]]} and ch["sfx-1"] == {"audio_level": [0.5, 0.7]} and set(ch["itm_a"]) == {"content"}
    assert rep["counts"] == {"added": 1, "removed": 1, "changed": 3, "unchanged": len(a["elements"]) - 4}
    assert rep["from"]["package_id"] == "t_r7_abcd1234" and rep["to"]["revision"] == 8
    t = CH.text(rep)
    assert "+ itm_d" in t and "- itm_c" in t and "~ itm_b (shot): tl [60, 120] to [60, 110]" in t


# ---------------------------------------------------------------- refusing what cannot be carried
def test_what_cannot_be_carried_is_listed_never_dropped(tables, monkeypatch):
    doc = package_doc()
    monkeypatch.setattr(RT, "_xml_clips", lambda *a: {("audio", "music source (ducking as level keys)"): {"level_keys": [(15, 0.5), (45, 0.25)]}})
    keys = [(15, J.db_from_gain(0.5) - 1.0), (45, J.db_from_gain(0.25) - 5.0)]   # keys moved by different amounts: a new ducking shape
    seq = sequence(doc, {
        "itm_a": {"tl": (0, 60), "src": (10, 40)},                                          # 60 frames of picture from 30 of source: a speed change
        "itm_b": {"components": ["Opacity", "Motion", "Gaussian Blur"]},                     # an effect
        "itm_c": {"props": {"Motion/Scale": {"varying": False, "value": 130.0}, "Motion/Position": {"varying": False, "value": [0.5, 0.5]},
                            "Opacity/Opacity": {"varying": False, "value": 100.0}}},         # a reframe
        "itm_b-dialogue": {"tl": (64, 124), "src": (9, 69)},                                 # sound slipped from its picture
        "music-source": {"props": {"Volume/Level": lvl(keys=keys)}},
        "title-1": {"tl": (80, 110)},                                                       # title timing
        "music": {"disabled": False},                                                        # the reference stem switched on
    }, extra=[{**clip_of(doc["elements"][0], name="first"), "track": 4, "start": 0, "end": 30 * TPF},  # a copy of a shot on another track
              {**clip_of(doc["elements"][4]), "name": "logo", "media": "/Volumes/stock/logo.png", "track": 5}])   # new media
    seq["transitions"] = [{"kind": "video", "track": 0, "name": "Cross Dissolve", "start": 55 * TPF, "end": 65 * TPF}]
    rep = found(doc, seq, tables)
    w = whats(rep)
    for what in ("a speed change", "effect: Gaussian Blur", "Scale changed", "dialogue moved apart from its picture", "music_source level",
                 "title timing", "a clip switched on", "transition: Cross Dissolve", "a clip added in Premiere", "new media"):
        assert what in w, (what, w)
    assert not [c for c in rep["changes"] if c.get("element") in ("itm_a", "music-source", "title-1")]   # none of them is carried
    assert all(x["why"] and x["where"] for x in rep["not_carried"])


def test_nothing_is_carried_on_a_premiere_the_table_does_not_prove(tables):
    doc = package_doc()
    seq = sequence(doc, {"itm_a": {"tl": (0, 50), "src": (10, 60)}, "itm_a-dialogue": {"tl": (0, 50), "src": (10, 60)}, "sfx-1": {"props": {"Volume/Level": lvl(0.0)}}})
    for app in (None, {"version": "27.0.2", "build": "1", "os": "mac"}):
        rep = found(doc, seq, tables, app=app)
        assert rep["changes"] == []
        assert {"a cut", "sfx level +6.0 dB", "effects, Motion and Opacity"} <= set(whats(rep))
        assert any("read.clip.times" in x["why"] for x in rep["not_carried"] if x["what"] == "a cut")
    rep = found(doc, seq, C.DIR)   # the shipped table (second probe of 14 Dec): read.clip.times passed, read.volume.level failed
    assert [c["element"] for c in rep["changes"]] == ["itm_a"] and rep["gates"]["cuts"]["ok"]
    assert rep["gates"]["levels"]["missing"] == ["read.volume.level"] and "sfx level +6.0 dB" in whats(rep)


def template_doc():
    """PR 5's contract (PR 53): the placed template has its own element on the title templates track, its clip named
    `title template: <id>`; the rendered reference keeps its element, linked to it, and is off once the template is placed."""
    doc = package_doc()
    ref = next(e for e in doc["elements"] if e["id"] == "title-1")
    ref["template_element"] = "title-1-template"
    doc["elements"].append(el("title-1-template", "title", "title templates", (90, 120), name="title template: title-1", mode="template",
                              template={"sha256": "c" * 64, "text_control": "Source Text"}, definition={"text": "Buy now"}))
    return doc


def placed(words="Buy now", **over) -> dict:
    """The placed template clip as readback.SEQUENCE returns it: on the title templates track, matched by name only."""
    c = {"kind": "video", "track": 3, "track_name": "title templates", "name": "title template: title-1", "start": 90 * TPF, "end": 120 * TPF,
         "inPoint": 0, "outPoint": 30 * TPF, "media": None, "disabled": False, "speed": 1.0, "components": ["Opacity", "Motion", "Graphic Parameters"],
         "components_error": None, "texts": [{"name": "Source Text", "index": 0, "value": json.dumps({"textEditValue": words})}],
         "props": {"Motion/Scale": {"varying": False, "value": 100.0}, "Motion/Position": {"varying": False, "value": [0.5, 0.5]},
                   "Opacity/Opacity": {"varying": False, "value": 100.0}}}
    c.update(over)
    return c


def test_a_template_title_carries_its_words_only_when_the_template_is_proven(tables):
    doc = template_doc()
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("title-1-template",), extra=(placed("Shop today"),))
    rep = found(doc, seq, tables)
    assert not [c for c in rep["changes"] if c["part"] == "title_text"] and "title text" in whats(rep)
    assert "a clip switched off" not in whats(rep) and "new media" not in whats(rep)          # the reference is off as expected
    d = json.loads((tables / next(tables.glob("*.json")).name).read_text())
    d["templates"] = {"c" * 64: {"name": "Offer.mogrt", "operations": {op: {"status": "pass", "source": "probe", "probed_at": d["probed_at"], "detail": "t"}
                                                                       for op in ("mogrt.text.read", "mogrt.text.survives_reopen")}}}
    (tables / next(tables.glob("*.json")).name).write_text(json.dumps(d))
    rep = found(doc, seq, tables)
    assert [(c["element"], c["text"], c["was"]) for c in rep["changes"] if c["part"] == "title_text"] == [("title-1-template", "Shop today", "Buy now")]
    assert whats(rep) == ["caption words and times"]          # nothing else: no new media, no switched-off clip


def test_pr53s_title_template_element_carries_its_text_back(tables):
    """Exactly PR 53's shape: kind title_template, mode template, track label V5 (Premiere reports "Video 5"), the
    clip name `title template: <title id>`, `reference` naming the rendered title, which is then expected off."""
    doc = package_doc()
    doc["elements"].append(el("tpl-title-1", "title_template", "V5", (90, 120), name="title template: title-1", mode="template", reference="title-1",
                              template={"sha256": "d" * 64, "text_control": "Source Text"}, definition={"text": "Buy now"}))
    d = json.loads((tables / next(tables.glob("*.json")).name).read_text())
    d["templates"] = {"d" * 64: {"name": "Offer.mogrt", "operations": {op: {"status": "pass", "source": "probe", "probed_at": d["probed_at"], "detail": "t"}
                                                                       for op in ("mogrt.text.read", "mogrt.text.survives_reopen")}}}
    (tables / next(tables.glob("*.json")).name).write_text(json.dumps(d))
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("tpl-title-1",), extra=(placed("Shop today", track=4, track_name="Video 5"),))
    rep = found(doc, seq, tables)
    assert [(c["element"], c["text"], c["was"]) for c in rep["changes"] if c["part"] == "title_text"] == [("tpl-title-1", "Shop today", "Buy now")]
    assert whats(rep) == ["caption words and times"]                  # the reference being off is expected, not a change
    assert "standing" not in rep
    # switched back on while its template is placed: listed
    seq = sequence(doc, drop=("tpl-title-1",), extra=(placed("Shop today", track=4, track_name="Video 5"),))
    assert "a clip switched on" in whats(found(doc, seq, tables))


def test_a_template_is_matched_by_track_and_clip_name_and_its_reference_judged_by_placement(tables):
    doc = template_doc()
    # not placed yet: the reference plays, as the package made it, and the template is listed as not placed
    seq = sequence(doc, drop=("title-1-template",))
    rep = found(doc, seq, tables)
    assert whats(rep) == ["title template not placed", "caption words and times"] and "luigi premiere titles" in rep["not_carried"][0]["why"]
    # placed, but the reference switched back on: that is a change, listed
    seq = sequence(doc, drop=("title-1-template",), extra=(placed(),))
    assert "a clip switched on" in whats(found(doc, seq, tables))
    # Premiere names the imported track "Video 4" (the XML names no track): the unique clip name is enough
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("title-1-template",), extra=(placed("Shop today", track_name="Video 4"),))
    rep = found(doc, seq, tables)
    assert "title template not placed" not in whats(rep) and "a clip switched off" not in whats(rep) and "new media" not in whats(rep)
    # two clips of that name: the track name breaks the tie; with no way to tell them apart, none is guessed
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("title-1-template",),
                   extra=(placed(track_name="Video 4"), placed("Shop today", track=4, track_name="title templates")))
    assert "title template not placed" not in whats(found(doc, seq, tables))
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("title-1-template",), extra=(placed(track_name="Video 4"), placed(track=4, track_name="Video 5")))
    assert "title template not placed" in whats(found(doc, seq, tables))
    # a template clip renamed in Premiere is not guessed from its file
    seq = sequence(doc, {"title-1": {"disabled": True}}, drop=("title-1-template",), extra=(placed(name="Graphic"),))
    assert "title template not placed" in whats(found(doc, seq, tables))


def test_a_sequence_that_is_not_the_packages_is_refused(tables):
    doc = package_doc()
    seq = sequence(doc)
    seq["name"] = "someone_elses_cut"
    with pytest.raises(LookupError, match="not one of this package's sequences"):
        found(doc, seq, tables)


# ---------------------------------------------------------------- into project operations, and the proposal
def project_doc() -> dict:
    return {"sequence": {"rate": "30/1", "audio_rate": 48000, "duration": 120}, "assets": {"ast_a": {"rate": "60/1"}, "ast_b": {"rate": "30/1"}},
            "items": {"itm_a": {"track": "V1", "asset": "ast_a", "src": {"in": 20, "out": 140}, "tl": {"in": 0, "out": 60}},
                      "itm_b": {"track": "V1", "asset": "ast_b", "src": {"in": 5, "out": 65}, "tl": {"in": 60, "out": 120}}},
            "sound": {"music": {"asset": "ast_m", "start_sample": 24000, "gain_db": -16.0},
                      "sfx": [{"id": "sfx_x", "at_sample": 96000, "kind": "whoosh", "gain_db": -14.0}]},
            "titles": {"ttl_1": {"tl": {"in": 90, "out": 120}, "text": "Buy now"}},
            "captions": {"cap_1": {"tl": {"in": 0, "out": 30}, "text": "My skin felt like paper"}}}


def test_carried_changes_become_project_operations_and_a_change_in_luigi_since_wins_a_listing():
    """A music level, and an sfx level with no sound design, are listed: the render does not use them yet, so an accepted
    level would be lost on the next render."""
    f = {"revision": 7, "rate": "30/1", "changes": [
        {"part": "cuts", "kind": "trim", "element": "itm_a", "tl": [0, 50], "src": [10, 60], "was": {"tl": [0, 60], "src": [10, 70]}},
        {"part": "cuts", "kind": "trim", "element": "itm_b", "tl": [50, 110], "src": [5, 65], "was": {"tl": [60, 120], "src": [5, 65]}},
        {"part": "levels", "kind": "music", "element": "music-source", "db": -3.0, "frame": 0},
        {"part": "levels", "kind": "sfx", "element": "sfx-1", "db": 2.0, "frame": 60},
        {"part": "title_text", "element": "title-1", "text": "Shop today", "was": "Buy now", "tl": [90, 120]},
        {"part": "captions", "cue": 1, "tl": [0, 33], "text": "My skin felt like silk", "was": {"tl": [0, 30], "text": "My skin felt like paper"}, "words": True, "times": True},
        {"part": "cuts", "kind": "remove", "element": "itm_zz", "was": {"tl": [0, 1]}}]}
    rev = project_doc()
    rev["sound"]["design"] = {"plan": "designed mix"}
    plan = RT.to_ops(rev, copy.deepcopy(rev), f)
    assert plan["ops"] == [
        {"op": "item.trim", "id": "itm_a", "tl": {"in": 0, "out": 50}, "src": {"in": 20, "out": 120}},   # 10 frames at 30 are 20 at 60
        {"op": "item.trim", "id": "itm_b", "tl": {"in": 50, "out": 110}, "src": {"in": 5, "out": 65}},
        {"op": "sfx.set", "id": "sfx_x", "gain_db": -12.0},
        {"op": "title.set", "id": "ttl_1", "text": "Shop today"},
        {"op": "caption.set_text", "id": "cap_1", "text": "My skin felt like silk"},
        {"op": "caption.retime", "id": "cap_1", "tl": {"in": 0, "out": 33}}]
    assert plan["owner"] == [0, 1, 2, 3, 4, 4]          # the caption's words and times are one change
    assert [x["where"] for x in plan["not_carried"]] == ["music-source", "itm_zz"]
    assert "the render does not use it yet" in plan["not_carried"][0]["why"]
    head = copy.deepcopy(rev)
    head["items"]["itm_b"]["label"] = "renamed in Luigi"
    plan = RT.to_ops(rev, head, f)
    assert {o["op"] for o in plan["ops"]} == {"item.trim", "sfx.set", "title.set", "caption.set_text", "caption.retime"}
    assert {x["where"] for x in plan["not_carried"]} == {"itm_b", "music-source", "itm_zz"}
    assert "changed in Luigi since r7" in next(x["why"] for x in plan["not_carried"] if x["where"] == "itm_b")
    del rev["sound"]["design"]
    plan = RT.to_ops(rev, copy.deepcopy(rev), f)
    assert "sfx.set" not in {o["op"] for o in plan["ops"]}
    assert "the render does not use it yet" in next(x["why"] for x in plan["not_carried"] if x["where"] == "sfx-1")


def test_a_return_opens_one_proposal_in_the_review_app_that_matches_the_edits(tables, tmp_path):
    """A real project store: the edits read from Premiere become the review app's one open change; a second return
    while it waits proposes nothing."""
    from b1_fixtures import make_project

    from luigi.editor import proposals as PR
    from luigi.project import Store
    from luigi.project.service import Service

    svc = Service(Store(tmp_path / "ws"))
    media = tmp_path / "footage"
    media.mkdir()
    r, ids, _ = make_project(svc, media)
    o = svc.open("demo")
    it = o.doc["items"]
    doc = package_doc()
    doc.update(project=o.id, revision=r["revision"])
    doc["elements"] = [el(ids["hook"], "shot", "V1", (0, 45), (it[ids["hook"]]["src"]["in"], it[ids["hook"]]["src"]["out"]), "originals/a.mov", "hook", slot="v1"),
                       el(ids["claim"], "shot", "V1", (45, 81), (it[ids["claim"]]["src"]["in"], it[ids["claim"]]["src"]["out"]), "originals/b.mov", "claim", slot="v2"),
                       el(ids["cut"], "cutaway", "V2", (60, 72), (30, 42), "originals/c.mov", "bottle", slot="v3")]
    seq = sequence(doc, {ids["hook"]: {"tl": (0, 39), "src": (3, 42)}, ids["claim"]: {"tl": (39, 75)}, ids["cut"]: {"tl": (54, 66)}})
    f = RT.interpret(doc, seq, app=APP, tables=tables)
    plan = RT.to_ops(svc.open("demo", r["revision"]).doc, svc.open("demo").doc, f)
    got = RT.propose(svc.store, o.id, f, plan, {"kind": "cli", "name": "luigi premiere return"})
    assert got["proposed"] and got["base_revision"] == r["revision"]
    p = PR.open_proposal(svc.store, o.id)
    assert p["id"] == got["proposal"] and p["new_rev"] == got["revision"] and p["summary"].startswith("From Premiere (t_9x16_r7")
    new = svc.open("demo").doc["items"]
    assert new[ids["hook"]]["tl"] == {"in": 0, "out": 39} and new[ids["hook"]]["src"] == {"in": 3, "out": 42}
    assert new[ids["claim"]]["tl"] == {"in": 39, "out": 75} and new[ids["cut"]]["tl"] == {"in": 54, "out": 66}
    again = RT.propose(svc.store, o.id, f, plan, {"kind": "cli", "name": "luigi premiere return"})
    assert again["proposed"] is False and "already waiting" in again["why"]


def _store_and_package(tmp_path):
    from b1_fixtures import make_project

    from luigi.project import Store
    from luigi.project.service import Service

    svc = Service(Store(tmp_path / "ws"))
    media = tmp_path / "footage"
    media.mkdir()
    r, ids, _ = make_project(svc, media)
    o = svc.open("demo")
    it = o.doc["items"]
    doc = package_doc()
    doc.update(project=o.id, revision=r["revision"])
    doc["elements"] = [el(ids["hook"], "shot", "V1", (0, 45), (it[ids["hook"]]["src"]["in"], it[ids["hook"]]["src"]["out"]), "originals/a.mov", "hook", slot="v1"),
                       el(ids["claim"], "shot", "V1", (45, 81), (it[ids["claim"]]["src"]["in"], it[ids["claim"]]["src"]["out"]), "originals/b.mov", "claim", slot="v2"),
                       el(ids["cut"], "cutaway", "V2", (60, 72), (30, 42), "originals/c.mov", "bottle", slot="v3")]
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "handoff.json").write_text(json.dumps(doc), encoding="utf-8")
    return svc, o, r, ids, doc, pkg


@pytest.mark.parametrize("edit", ["trim", "slide", "lift"])
def test_an_edit_that_does_not_ripple_is_listed_and_the_rest_is_still_proposed(edit, tables, tmp_path, monkeypatch):
    """Premiere's default trim, a slide of the second shot and a lift of the first leave V1 with a gap or overlap, which
    the project refuses. That change is listed with the project's reason, the cutaway's move is still proposed, and the
    report is written."""
    from luigi.editor import proposals as PR

    svc, o, r, ids, doc, pkg = _store_and_package(tmp_path)
    hand = {"trim": ({ids["hook"]: {"tl": (0, 39), "src": (3, 42)}}, ()), "slide": ({ids["claim"]: {"tl": (50, 86)}}, ()),
            "lift": ({}, (ids["hook"],))}[edit]
    changes, drop = hand
    seq = sequence(doc, {**changes, ids["cut"]: {"tl": (54, 66)}}, drop=drop)
    monkeypatch.setattr(C, "DIR", tables)
    monkeypatch.setattr(RT.RB, "read_sequence", lambda name, s: seq)
    rep = RT.run(pkg, "t_9x16_r7", work=tmp_path / "work", store=svc.store, send=lambda code: None, app=APP)
    left = [x for x in rep["plan"]["not_carried"] if x["where"] in (ids["hook"], ids["claim"])]
    assert len(left) == 1 and left[0]["where"] == (ids["claim"] if edit == "slide" else ids["hook"])
    assert left[0]["why"].startswith("Luigi's project would not take it: ") and "V1" in left[0]["why"]
    assert [c["element"] for c in rep["plan"]["carried"]] == [ids["cut"]]
    assert rep["proposal"]["proposed"], rep["proposal"]
    new = svc.open("demo").doc["items"]
    assert new[ids["cut"]]["tl"] == {"in": 54, "out": 66} and new[ids["hook"]]["tl"] == {"in": 0, "out": 45} and ids["hook"] in new
    assert PR.open_proposal(svc.store, o.id)["id"] == rep["proposal"]["proposal"]
    saved = json.loads(Path(rep["report"]).read_text(encoding="utf-8"))
    assert saved["proposal"]["proposed"] and any(x["where"] == left[0]["where"] for x in saved["plan"]["not_carried"])


def test_the_report_is_written_when_the_project_refuses_the_change(tables, tmp_path, monkeypatch):
    """A refusal that slips past vet (the head moved in between) is a reason in the report, never a lost return."""
    from luigi.project.ops import OpError

    svc, o, r, ids, doc, pkg = _store_and_package(tmp_path)
    seq = sequence(doc, {ids["cut"]: {"tl": (54, 66)}})
    monkeypatch.setattr(C, "DIR", tables)
    monkeypatch.setattr(RT.RB, "read_sequence", lambda name, s: seq)

    def refuse(*a, **k):
        raise OpError(["V1 has a gap or overlap between a and b"])
    monkeypatch.setattr("luigi.editor.proposals.propose", refuse)
    rep = RT.run(pkg, "t_9x16_r7", work=tmp_path / "work", store=svc.store, send=lambda code: None, app=APP)
    assert rep["proposal"]["proposed"] is False and "would not take the change" in rep["proposal"]["why"]
    assert json.loads(Path(rep["report"]).read_text(encoding="utf-8"))["plan"]["carried"]


# ---------------------------------------------------------------- re-export never touches an existing sequence
def made_package(tmp_path, rev=8) -> Path:
    pkg = tmp_path / f"t_r{rev}_feedbeef"
    (pkg / "xml").mkdir(parents=True)
    (pkg / "captions").mkdir()
    doc = package_doc()
    doc.update(revision=rev, package_id=f"t_r{rev}_feedbeef")
    doc["sequences"][0]["roots"] = {"mac": "/somewhere/else/t_r8_feedbeef"}
    doc["assets"][0].update(hdr=True, proxy="proxies/a_proxy.mov")
    (pkg / "handoff.json").write_text(json.dumps(doc), encoding="utf-8")
    (pkg / "xml" / "t_9x16_mac.xml").write_text('<?xml version="1.0"?>\n<!DOCTYPE xmeml>\n<xmeml version="4"><sequence id="s"><name>t_9x16</name>'
                                                '<media><video><track><clipitem id="c"><name>first</name><file id="f"><pathurl>'
                                                'file:///somewhere/else/t_r8_feedbeef/originals/a.mov</pathurl></file></clipitem></track></video></media>'
                                                '</sequence></xmeml>\n', encoding="utf-8")
    (pkg / "captions" / "t_9x16.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    return pkg


def test_a_reexport_plan_only_adds_and_never_names_an_existing_sequence(tmp_path):
    pkg = made_package(tmp_path)
    existing = ["t_9x16_r7", "t_9x16", "editor's own cut"]
    p = RX.plan(pkg, existing, "/Volumes/edit/job.prproj", tmp_path / "luigi_work")
    assert p["adds"] == ["t_9x16_r8"] and RX.check(p, existing) == []
    assert [s["op"] for s in p["steps"]] == ["import_xml", "caption_track", "colour_space", "attach_proxy"]
    assert all(s["op"] in RX.STEP_OPS for s in p["steps"])
    assert not {s.get("sequence") for s in p["steps"]} & set(existing)
    named = json.dumps(p["steps"])
    assert all(x not in named for x in existing if x != "t_9x16")   # no step even mentions an existing sequence
    assert all(str(pkg.resolve()) in s.get("media", s.get("srt", str(pkg.resolve()))) for s in p["steps"] if s["op"] != "import_xml")
    # the same revision again: refused, never replaced
    assert any("already in the project" in b for b in RX.check(p, existing + ["t_9x16_r8"]))
    # a plan someone widened is refused, step by step
    bad = copy.deepcopy(p)
    bad["steps"] += [{"op": "remove_clip", "sequence": "t_9x16_r7"}, {"op": "caption_track", "sequence": "t_9x16_r7", "srt": str(pkg / "captions/t_9x16.srt")},
                     {"op": "attach_proxy", "media": "/Volumes/edit/t_r7_abcd1234/originals/a.mov", "proxy": str(pkg / "p.mov")},
                     {"op": "import_xml", "xml": str(pkg / "xml" / "t_9x16_mac.xml"), "sequence": "t_9x16_r8"}]
    probs = " | ".join(RX.check(bad, existing))
    assert "remove_clip is not one of the steps" in probs and "aimed at t_9x16_r7" in probs and "outside the new package" in probs \
        and "not Luigi's copy in the work folder" in probs


def test_prepare_writes_a_renamed_rebased_copy_and_the_change_list_never_into_the_package(tmp_path):
    old = made_package(tmp_path / "old", rev=7)
    pkg = made_package(tmp_path)
    before = {p: p.read_bytes() for p in pkg.rglob("*") if p.is_file()}
    p = RX.plan(pkg, ["t_9x16_r7"], "/Volumes/edit/job.prproj", tmp_path / "luigi_work")
    files = RX.prepare(p, old)
    x = Path(files["xml"][0]).read_text(encoding="utf-8")
    assert "<name>t_9x16_r8</name>" in x and "<name>first</name>" in x and "/somewhere/else" not in x and pkg.resolve().as_posix().split("/")[-1] in x
    assert Path(files["changes"]).is_file() and Path(files["changes"]).parent == tmp_path / "luigi_work"
    assert {p: p.read_bytes() for p in pkg.rglob("*") if p.is_file()} == before


class FakeProject:
    """Premiere with the editor's project open: two existing sequences; it adds what is imported and changes nothing else."""

    def __init__(self, project, pkg, wrong_active=False, meddle=False, meddle_items=False, fail=None, no_items=False):
        self.project, self.pkg, self.sent = project, pkg, []
        self.active = "/elsewhere/other.prproj" if wrong_active else project
        self.meddle, self.meddle_items, self.fail, self.no_items = meddle, meddle_items, fail, no_items
        media = RX.norm(str(Path(pkg).resolve() / "originals" / "a.mov"))
        # the editor's project was first made from this same package: its master clip of a.mov is already there
        self.items = [{"id": "1001", "media": media, "cs": "Rec. 2100 HLG", "proxy": False},
                      {"id": "1002", "media": "/Volumes/stock/logo.png", "cs": "Rec. 709", "proxy": False}]
        self.media = media
        self.seqs = [{"name": "t_9x16_r7", "id": "s1", "w": 1080, "h": 1920, "timebase": str(TPF), "end": 1, "vtracks": 3, "atracks": 4, "markers": [],
                      "video": [{"name": "first", "start": 0, "end": 50 * TPF, "inPoint": 0, "outPoint": 50 * TPF, "media": ROOT + "originals/a.mov"}], "audio": []},
                     {"name": "editor's own cut", "id": "s2", "w": 1080, "h": 1920, "timebase": str(TPF), "end": 1, "vtracks": 1, "atracks": 1, "markers": [],
                      "video": [], "audio": []}]

    def __call__(self, code):
        guarded = "LUIGI_NOT_THE_NAMED_PROJECT" in code
        self.sent.append(code)
        if guarded and self.active != self.project:
            raise RX.B.BridgeError("LUIGI_NOT_THE_NAMED_PROJECT")
        if code == J.PROJECTS:
            return {"active": self.active, "open": [self.active]}
        if code == J.INSPECT:
            return {"project": self.active, "sequences": copy.deepcopy(self.seqs)}
        if code.endswith(RX.ITEMS):
            return {"items": [] if self.no_items else copy.deepcopy(self.items)}
        if self.fail and self.fail in code:
            return {"ok": False, "made": False}
        if "setOverrideColorSpace" in code or "attachProxy" in code:
            known = set(json.loads(code.split("})(", 1)[1].split(");", 1)[0]))
            for it in self.items:
                if it["media"] == self.media and (self.meddle_items or it["id"] not in known):
                    it.update(cs="Rec. 709") if "setOverrideColorSpace" in code else it.update(proxy=True)
            return {"ok": True, "found": True}
        if "importFiles" in code and ".xml" in code and "createCaptionTrack" not in code:
            self.items.append({"id": "2001", "media": self.media, "cs": "Rec. 2100 HLG", "proxy": False})
            self.seqs.append({"name": "t_9x16_r8", "id": "s3", "video": [], "audio": []})
            if self.meddle:   # a broken step that also trimmed the editor's cut
                self.seqs[0]["video"][0]["end"] -= TPF
            return {"ok": True, "new_sequences": 1, "sequences": [s["name"] for s in self.seqs]}
        if "createCaptionTrack" in code:
            return {"made": True}
        return {"ok": True, "found": True}


def test_apply_adds_the_new_sequence_and_proves_the_others_untouched(tmp_path):
    pkg = made_package(tmp_path)
    proj = "/Volumes/edit/job.prproj"
    f = FakeProject(proj, pkg)
    p = RX.plan(pkg, ["t_9x16_r7", "editor's own cut"], proj, tmp_path / "luigi_work")
    RX.prepare(p, None)
    rep = RX.apply(p, send=f)
    assert rep["ok"] and rep["added"] == ["t_9x16_r8"] and rep["saved"] is False
    assert rep["untouched"] == {"ok": True, "checked": 2, "changed": [], "gone": [], "items_checked": 2, "items_changed": []}
    steps = [c for c in f.sent if c not in (J.PROJECTS, J.INSPECT)]
    assert len(steps) == 6 and all(c.startswith("if(!app.project||") for c in steps)    # 4 steps and 2 item reads, each with the guard
    # the editor's own master clip of the same file keeps its colour space and has no proxy; only the new one changed
    assert f.items[0] == {"id": "1001", "media": f.media, "cs": "Rec. 2100 HLG", "proxy": False}
    assert f.items[2] == {"id": "2001", "media": f.media, "cs": "Rec. 709", "proxy": True}
    assert not any(w in c for c in f.sent for w in ("save()", "closeDocument", "changeMediaPath", ".remove(", "openDocument", "newProject"))
    meddled = FakeProject(proj, pkg, meddle=True)
    rep = RX.apply(p, send=meddled)
    assert not rep["ok"] and rep["untouched"]["changed"] == ["t_9x16_r7"]
    with pytest.raises(RX.Refused, match="not /Volumes/edit/job.prproj"):
        RX.apply(p, send=FakeProject(proj, pkg, wrong_active=True))


def test_an_empty_item_list_in_a_project_with_sequences_is_refused_before_any_step(tmp_path):
    pkg = made_package(tmp_path)
    proj = "/Volumes/edit/job.prproj"
    p = RX.plan(pkg, ["t_9x16_r7"], proj, tmp_path / "luigi_work")
    RX.prepare(p, None)
    f = FakeProject(proj, pkg, no_items=True)
    with pytest.raises(RX.Refused, match="empty while the project holds 2 sequences"):
        RX.apply(p, send=f)
    assert not any("importFiles" in c or "setOverrideColorSpace" in c or "attachProxy" in c for c in f.sent)


def test_the_reexport_command_reports_a_guard_failure_without_a_traceback(tmp_path, monkeypatch, capsys):
    from luigi.export import cli

    pkg = made_package(tmp_path)
    proj = "/Volumes/edit/job.prproj"
    monkeypatch.setattr(RX, "existing_names", lambda send=None: (proj, ["t_9x16_r7"]))

    def threw(p, send=None):
        raise RX.B.BridgeError("LUIGI_NOT_THE_NAMED_PROJECT")
    monkeypatch.setattr(RX, "apply", threw)

    class A:
        package, previous, project, work, aspect, root, conformed, plan_only, existing = str(pkg), None, proj, str(tmp_path / "w"), None, None, False, False, None
    assert cli.cmd_reexport(A) == 1
    out = capsys.readouterr().out
    assert "stopped: LUIGI_NOT_THE_NAMED_PROJECT" in out and "nothing was saved" in out and "Traceback" not in out


def test_colour_and_proxy_never_reach_the_editors_items_and_a_failed_step_stops_the_run(tmp_path):
    """Re-exporting into a project made from this same package: the colour-space and proxy steps are sent with the ids
    of the items that were there before and leave them alone; a step that reaches them anyway is caught by the item
    read after. A step that returns ok false stops the run."""
    pkg = made_package(tmp_path)
    proj = "/Volumes/edit/job.prproj"
    p = RX.plan(pkg, ["t_9x16_r7"], proj, tmp_path / "luigi_work")
    RX.prepare(p, None)
    with pytest.raises(RX.Refused, match="needs the project items"):
        RX.script(next(s for s in p["steps"] if s["op"] == "colour_space"))
    js = RX.script(next(s for s in p["steps"] if s["op"] == "attach_proxy"), ["1001", "1002"])
    assert '["1001", "1002"]' in js and "_known[String(a[i].nodeId)]" in js
    rep = RX.apply(p, send=FakeProject(proj, pkg, meddle_items=True))
    assert not rep["ok"] and rep["untouched"]["changed"] == [] and rep["untouched"]["items_changed"] == ["a.mov (colour space)"]
    stop = FakeProject(proj, pkg, fail="createCaptionTrack")
    rep = RX.apply(p, send=stop)
    assert not rep["ok"] and [d["op"] for d in rep["steps"]] == ["import_xml", "caption_track"]
    assert not any("setOverrideColorSpace" in c or "attachProxy" in c for c in stop.sent)


def test_the_read_rows_are_judged_from_the_reads_before_and_after_the_scripted_edits():
    def s(a, b, music_db):
        return {"video": [{"name": "probe a", "start": a[0], "end": a[1], "inPoint": a[2], "outPoint": a[3], "media": "/x/a.mp4", "disabled": False,
                           "components": ["Opacity", "Motion"], "props": {"Motion/Scale": {"varying": False, "value": 100}}},
                          {"name": "probe b", "start": b[0], "end": b[1], "inPoint": b[2], "outPoint": b[3], "media": "/x/b.mp4", "disabled": False}],
                "audio": [{"components": ["Volume"], "props": {"Volume/Level": {"varying": False, "value": J.level_from_db(music_db)}}}]}
    before = s((0, 90 * TPF, 30 * TPF, 120 * TPF), (90 * TPF, 180 * TPF, 30 * TPF, 120 * TPF), -6.02)
    good = s((0, 80 * TPF, 30 * TPF, 110 * TPF), (96 * TPF, 186 * TPF, 30 * TPF, 120 * TPF), -9.02)
    v = RB.judge(before, good, TPF, -6.02)
    assert {k: x["status"] for k, x in v.items()} == {"read.clip.times": "pass", "read.clip.components": "pass", "read.volume.level": "pass"}
    lazy = s((0, 90 * TPF, 30 * TPF, 120 * TPF), (90 * TPF, 180 * TPF, 30 * TPF, 120 * TPF), -6.02)   # the reads did not follow the edits
    v = RB.judge(before, lazy, TPF, -6.02)
    assert v["read.clip.times"]["status"] == "fail" and v["read.volume.level"]["status"] == "fail"
    # the live answer of 14 Dec: time-varying, no keys, one value read: -6.02 dB lowered 3 dB reads -9.02 (a pass now)
    varying = s((0, 80 * TPF, 30 * TPF, 110 * TPF), (96 * TPF, 186 * TPF, 30 * TPF, 120 * TPF), -9.02)
    varying["audio"][0]["props"]["Volume/Level"].update(varying=True, keys=[])
    assert RB.judge(before, varying, TPF, -6.02)["read.volume.level"]["status"] == "pass"
    varying["audio"][0]["props"]["Volume/Level"].update(keys=[0, 30 * TPF], values=[0.1, 0.1])  # keyed: one value does not describe it
    assert RB.judge(before, varying, TPF, -6.02)["read.volume.level"]["status"] == "fail"
    varying["audio"][0]["props"]["Volume/Level"].update(keys=[], values=[], error="getKeys failed")  # the keys threw: the value is no reading
    r = RB.judge(before, varying, TPF, -6.02)["read.volume.level"]
    assert r["status"] == "fail" and "the read threw: getKeys failed" in r["detail"]
    assert set(RB.ROWS) <= set(C.OPERATIONS) and "caption.track.read" in C.NOT_AVAILABLE


def test_the_return_command_reports_without_a_store(tables, tmp_path, monkeypatch, capsys):
    from luigi.export import cli

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    doc = package_doc()
    (pkg / "handoff.json").write_text(json.dumps(doc), encoding="utf-8")
    seq = sequence(doc, {"itm_c": {"tl": (25, 45), "src": (2, 22)}})
    monkeypatch.setattr(C, "DIR", tables)
    def send(code):
        return {"version": "27.0.1", "build": "7"} if code == RT.APP else seq
    monkeypatch.setattr(RT.RB, "read_sequence", lambda name, s: seq)
    monkeypatch.setattr("luigi.export.adobe.bridge.jsx", lambda code, timeout=None: send(code))

    class A:
        package, sequence, srt, work, dry_run, no_project = str(pkg), "t_9x16_r7", None, str(tmp_path / "work"), True, True
    assert cli.cmd_return(A) == 0
    out = capsys.readouterr().out
    assert "carried: 1" in out and "cuts: itm_c" in out and "caption words and times" in out and "report:" in out
    assert len(list((tmp_path / "work").glob("return_t_9x16_r7_*.json"))) == 1


# ---------------------------------------------------------------- in Premiere (LUIGI_PREMIERE=1; cleared by the coordinator)
def _live():
    from luigi.export.adobe import bridge as B

    if os.environ.get("LUIGI_PREMIERE") != "1" or not B.available():
        pytest.skip("Premiere with the Luigi bridge: set LUIGI_PREMIERE=1 with Premiere open and no project open")


def _live_packages(base: Path, svc=None):
    """Two revisions of one small cut, as deliver makes them (r7, and r8 with the second shot shorter). With a project
    service, the EDL's ids and ranges come from its project, so a return can propose against it."""
    from test_edit_p5 import clip, speechy, words  # noqa: I001

    from luigi.edit import run

    src = base / "src"
    src.mkdir(parents=True, exist_ok=True)
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    tr = base / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    out = {}
    for rev, second_out in ((7, 1.4), (8, 1.2)):
        edl = base / f"edl_{rev}.json"
        edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first", "id": "itm_live1"},
                                                         {"clip": "v2", "in": 0.2, "out": second_out, "label": "second", "id": "itm_live2"}], "cutaways": []}))
        r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr}, {"name": "t", "aspects": ["9:16"], "handoff": {"project_id": "prj_LIVE", "revision": rev}},
                cache_root=base / "cache")
        out[rev] = Path(r.files["package"])
    return out


class _Live:
    """keyed-check's guards for a live test: the probe's precheck (a Luigi folder, Premiere's version read, and NO
    project open, fail-closed), a new project of its own, then every script through Probe.call with the guard that the
    active project is still that one, in the same evaluation. At the end it closes only its own project
    (probe.close_exact: exactly that one open, and active)."""

    def __init__(self, base: Path, stem: str, send=None):
        from luigi.export.adobe import premiere as P
        from luigi.export.adobe import probe as PB

        self.PB, self.P = PB, P
        base.mkdir(parents=True, exist_ok=True)
        self.pr = PB.Probe(base, timeout=120, send=send)
        self.st = self.pr.precheck()            # Refused, and nothing made, unless no project is open
        self.project = P.fresh_project(self.pr.work, stem)
        r = self.pr.call(J.new_project(str(self.project)))
        assert isinstance(r, dict) and r.get("ok") and PB.norm(r.get("path")) == PB.norm(self.project), r
        self.pr.guard_path = r["path"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pr.guard_path and not self.pr.stopped_at:
            self.closed = self.PB.close_exact(self.project, self.pr.send, "the live test's project")
        return False

    def call(self, code: str):
        return self.pr.call(code)

    def open_package(self, pkg: Path) -> str:
        doc = json.loads((pkg / "handoff.json").read_text())
        s = doc["sequences"][0]
        rn = next(iter(s["roots"]))
        xml = self.P.rebased_xml(pkg, s["xml"][rn]["originals"], s["roots"][rn], self.project.parent / "xml" / Path(s["xml"][rn]["originals"]).name)
        assert s["name"] in (self.call(J.import_files([str(xml)])).get("sequences") or [])
        return s["name"]

    def seq(self, name: str) -> dict:
        return next(q for q in self.call(J.INSPECT)["sequences"] if q["name"] == name)

    def ripple(self, name: str, shot: str, delta: int) -> None:
        from luigi.export.adobe import edits as E

        s = self.seq(name)
        cl = self.P.clips(s)
        partners = [shot] + [c["name"] for c in cl if c["name"] == f"{shot} dialogue"]
        plan = E.ripple_plan(cl, partners, int(delta), self.P.tick_of(s), {})
        assert not self.call(J.apply_ops(name, plan["ops"])).get("error")

    def set_level(self, name: str, clip: str, db: float) -> None:
        au = self.seq(name)["audio"]
        c = next(c for c in au if c["name"] == clip)
        self.call(J.set_level(name, c["track"], [x for x in au if x["track"] == c["track"]].index(c), J.gain_from_db(db)))

    def save(self) -> None:
        assert self.call(J.SAVE).get("ok")


def test_the_live_tests_guard_every_script_and_close_only_their_own_project(tmp_path, monkeypatch):
    """No Premiere: a stand-in shows the live tests' session refuses with a project open, sends every script after
    its new project with the guard, and closes that project only."""
    from luigi.export.adobe import probe as PB

    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(tmp_path))
    with pytest.raises(PB.Refused, match="open"):
        _Live(tmp_path / "a", "luigi_x", send=lambda code: {"version": "27.0.1"} if code == PB.APP else {"count": 1, "open": ["/x/editor.prproj"], "active": "/x/editor.prproj"})
    state = {"open": []}
    sent = []

    def send(code):
        sent.append(code)
        if code == PB.APP:
            return {"version": "27.0.1", "build": "7"}
        if code == PB.OPEN:
            return {"count": len(state["open"]), "open": list(state["open"]), "active": state["open"][-1] if state["open"] else None}
        if "app.newProject(" in code:
            state["open"].append(PB.norm(json.loads(code.split("app.newProject(", 1)[1].split(");", 1)[0])))
            return {"ok": True, "path": state["open"][-1]}
        if code.endswith(J.CLOSE):
            state["open"].pop()
            return {"ok": True}
        return {"ok": True}
    with _Live(tmp_path / "b", "luigi_x", send=send) as lv:
        lv.save()
        made = len(sent)
    after_new = sent[sent.index(next(c for c in sent if "app.newProject(" in c)) + 1:]
    assert all(c.startswith(PB.guard_js(PB.norm(lv.project))) for c in after_new if c != PB.OPEN)
    assert lv.closed["closed"] is True and state["open"] == [] and made < len(sent)


@pytest.mark.premiere
def test_hand_edits_survive_a_reexport_in_premiere():
    """LIVE. With no project open, Luigi makes a project of its own from r7 under ~/Claude code/luigi_b7_work, makes
    two hand-style edits in it (a ripple trim and a level change), saves it, then re-exports r8 into it: r8's sequence
    is added, r7's sequence still holds the edits exactly. Every script is guarded; at the end it closes its own
    project and nothing else."""
    import datetime

    _live()
    base = Path.home() / "Claude code" / "luigi_b7_work" / "reexport_live" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    pk = _live_packages(base)
    with _Live(base, "luigi_b7_reexport") as lv:
        seq7 = lv.open_package(pk[7])
        lv.ripple(seq7, "first", -6)
        lv.set_level(seq7, "first dialogue", -4.0)
        lv.save()
        before = lv.seq(seq7)
        names = [s["name"] for s in lv.call(J.INSPECT)["sequences"]]
        p = RX.plan(pk[8], names, str(lv.project), base / "work")
        assert RX.check(p, names) == []
        RX.prepare(p, pk[7])
        rep = RX.apply(p, send=lv.call)
        assert rep["ok"], rep
        assert lv.seq(seq7) == before and rep["added"] == [seq7 + "_r8"]
        lv.save()


@pytest.mark.premiere
def test_a_return_opens_a_proposal_matching_the_edits_in_premiere(tmp_path):
    """LIVE. A project in a scratch store, a package made from its revision, opened in a Premiere project of Luigi's
    own (made with no project open); a ripple trim made there comes back as the review app's open change with the same
    cut points. Needs the read rows recorded by `luigi premiere probe --record` first. Every script is guarded; at the
    end it closes its own project and nothing else."""
    import datetime

    from b1_fixtures import make_project

    from luigi.edit import run
    from luigi.editor import proposals as PR
    from luigi.export.adobe import bridge as B
    from luigi.project import Store
    from luigi.project.service import Service

    _live()
    st = B.jsx(RT.APP)                               # a read: no project is touched
    app = {"version": str(st["version"]), "build": str(st.get("build") or "") or None, "os": C.os_name()}
    missing = [op for op in ("xml.import", *RB.ROWS) if not C.tested(op, app="premiere", version=app["version"], build=app["build"], os=app["os"])]
    if missing:
        pytest.skip(f"record the read rows first (luigi premiere probe --record): {missing} not a recorded pass")
    base = Path.home() / "Claude code" / "luigi_b7_work" / "return_live" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base.mkdir(parents=True)
    svc = Service(Store(base / "ws"))
    (base / "footage").mkdir()
    r, ids, files = make_project(svc, base / "footage")
    o = svc.open("demo")
    it = o.doc["items"]
    edl = base / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": it[ids["hook"]]["src"]["in"] / 30, "out": it[ids["hook"]]["src"]["out"] / 30, "label": "hook", "id": ids["hook"]},
                                                     {"clip": "v2", "in": it[ids["claim"]]["src"]["in"] / 30, "out": it[ids["claim"]]["src"]["out"] / 30, "label": "claim", "id": ids["claim"]}],
                               "cutaways": []}))
    tr = base / "tr.json"
    tr.write_text(json.dumps({"words": [{"word": "hook", "start": 0.2, "end": 0.8}, {"word": "claim", "start": 1.7, "end": 2.2}]}))
    res = run("deliver", {"edl": edl, "v1": files["a"], "v2": files["b"], "transcript": tr}, {"name": "t", "aspects": ["9:16"],
                                                                         "handoff": {"project_id": o.id, "revision": r["revision"]}}, cache_root=base / "cache")
    pkg = Path(res.files["package"])
    with _Live(base / "premiere", "luigi_b7_return") as lv:
        seq = lv.open_package(pkg)
        lv.ripple(seq, "hook", -6)
        lv.save()
        rep = RT.run(pkg, seq, work=base / "reports", store=svc.store, app=app, send=lv.call)
        assert rep["proposal"]["proposed"], RT.lines(rep)
        pr = PR.open_proposal(svc.store, o.id)
        new = svc.open("demo").doc["items"]
        assert pr["id"] == rep["proposal"]["proposal"]
        assert new[ids["hook"]]["tl"]["out"] == it[ids["hook"]]["tl"]["out"] - 6 and new[ids["claim"]]["tl"]["in"] == it[ids["claim"]]["tl"]["in"] - 6
