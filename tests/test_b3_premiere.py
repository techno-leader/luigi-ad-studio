"""B3: the editable Premiere assembly (E1). The FCP7 writer, ripple plans, relink audio layouts, handoff.json and
`luigi package verify` (with relocation: spaces, Hebrew and Devanagari names, another folder, a Windows root) run
everywhere on synthetic clips. Tests marked `premiere` drive the real Premiere Pro through the Luigi bridge and skip
unless LUIGI_PREMIERE=1 and the bridge answers (the full acceptance is scripts/b3_premiere_acceptance.py)."""
import json
import os
import shutil
from pathlib import Path

import pytest
from test_edit_p5 import clip, speechy, words  # noqa: I001  (a sibling test module: pytest puts tests/ on the path)

from luigi.edit import run
from luigi.export import fcp7 as X
from luigi.export import handoff as HO
from luigi.export import mediainfo as MI
from luigi.export.adobe import edits as E
from luigi.export.adobe import jsx as J
from luigi.export.adobe import premiere as P
from luigi.export.regen import edit_words
from luigi.media import ffmpeg
from luigi.safety import media_arg

T30 = J.TICKS // 30


# ---------------------------------------------------------------- media info
def test_parse_reads_rotation_mono_and_ntsc():
    err = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mov':
  Duration: 00:00:28.93, start: 0.000000, bitrate: 15000 kb/s
  Stream #0:0[0x1](und): Video: hevc (Main) (hvc1 / 0x31637668), yuv420p(tv, bt709), 1920x1080, 14000 kb/s, 29.97 fps, 29.97 tbr, 600 tbn (default)
      Side data:
        displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, mono, fltp, 96 kb/s (default)"""
    i = MI.parse(err)
    assert i["vcodec"] == "hevc" and i["rotation"] == 270 and i["display"] == [1080, 1920] and i["rate"] == "30000/1001"
    assert i["channels"] == 1 and i["sample_rate"] == 44100 and i["long_gop"] and MI.heavy(i)
    assert MI.parse("Stream #0:0: Video: prores (HQ) (apch / 0x68637061), yuv422p10le, 1080x1920, 30 fps\n")["channels"] == 0
    assert not MI.heavy({"display": [1080, 1920], "vcodec": "h264"}) and MI.heavy({"display": [1440, 2560], "vcodec": "h264"})
    h = MI.parse("Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67), 1080x1920, "
                 "16773 kb/s, 52.49 fps, 60 tbr\n    DOVI configuration record: version: 1.0, profile: 8")
    assert h["hdr"] == "HLG" and h["dolby_vision"] and h["colour"]["transfer"] == "arib-std-b67"
    assert MI.parse("Stream #0:0: Video: h264 (High), yuv420p(tv, bt709, progressive), 720x1280, 30 fps\n")["hdr"] is None
    assert MI.rate_of(23.98) == "24000/1001" and MI.rate_of(30) == "30/1" and MI.rate_of(30.15) == "603/20"


# ---------------------------------------------------------------- FCP7 writer
def test_fcp7_urls_round_trip_windows_mac_and_non_latin():
    for p in ("D:/One Drive/pkg/originals/שמפו מבחן #1.mov", "/Volumes/Luigi Media Ñ/pkg/originals/body oil & तेल.mov", "/Users/x/a%b.mov"):
        u = X.fcp7_url(p)
        assert " " not in u and X.url_path(u) == p
    assert X.fcp7_url("D:\\Media\\a b.mov") == "file://localhost/D%3a/Media/a%20b.mov"
    assert X.timebase("30000/1001") == (30, True) and X.timebase("25/1") == (25, False)


def _seq() -> X.Sequence:
    s = X.Sequence("t_9x16", 1080, 1920, "30/1", 300, video_tracks=["V1 shots", "V2 cutaways"], audio_tracks=["A1 dialogue"])
    s.add_file(X.File("o1", "originals/שמפו.mov", 900, "30000/1001", 1440, 2560, has_audio=True))
    s.add_file(X.File("d1", "dialogue/v1.wav", 900, has_video=False, has_audio=True))
    s.add(X.Clip("shot-1", "hook", "o1", "video", 0, 0, 150, 30, scale=75.0, link="g1"))
    s.add(X.Clip("shot-1-dialogue", "hook dialogue", "d1", "audio", 0, 0, 150, 30, level=0.5, link="g1"))
    s.add(X.Clip("shot-2", "claim", "o1", "video", 0, 150, 300, 400))
    s.add(X.Clip("off", "ref", "o1", "video", 1, 30, 60, 0, enabled=False))
    s.markers = [(0, "hook", ""), (150, "claim", "shot 2")]
    return s


def test_fcp7_writes_scale_levels_links_markers_and_reads_back():
    x = X.to_xml(_seq(), "D:/Media Drive/pkg")
    r = X.read(x)
    assert r["audio_layout"] == "pair" and [c["channels"] for c in r["clips"] if c["kind"] == "audio"] == [["1", "2"]]  # B7: Premiere's own stereo pair
    assert (r["width"], r["height"], r["frames"]) == (1080, 1920, 300) and r["markers"] == [(0, "hook"), (150, "claim")]
    v = {c["name"]: c for c in r["clips"]}
    # counted per clip, as Premiere folds the pair: a shot and its dialogue (in the XML, the picture and both halves) are 2
    assert v["hook"]["scale"] == 75.0 and v["hook"]["links"] == 2 and v["hook dialogue"]["level"] == 0.5 and v["hook dialogue"]["links"] == 2
    assert (v["claim"]["start"], v["claim"]["end"], v["claim"]["in"], v["claim"]["out"]) == (150, 300, 400, 550)
    assert v["ref"]["enabled"] is False and v["hook"]["pathurl"] == "file://localhost/D%3a/Media%20Drive/pkg/originals/%D7%A9%D7%9E%D7%A4%D7%95.mov"
    assert x.count('<file id="o1">') == 1  # defined once, referenced after


def test_fcp7_writes_audio_as_premieres_own_stereo_pair():
    """B7 (live probe, 14 Dec 2026): one clipitem per stereo file plays its left channel only; Premiere's own form, a
    track pair, plays stereo. Every audio track is written as that pair, every audio clip as two linked clipitems."""
    import xml.etree.ElementTree as ET

    s = _seq()
    s.add_file(X.File("m1", "stems/m.wav", 600, has_video=False, has_audio=True, channels=1))
    s.add(X.Clip("music", "music", "m1", "audio", 1, 0, 300, 0, level=0.25))
    x = X.to_xml(s, "/pkg")
    au = ET.fromstring(x.split("<!DOCTYPE xmeml>", 1)[1]).find("sequence/media/audio")
    assert [(g.findtext("index"), g.findtext("numchannels"), g.findtext("downmix"), g.findtext("channel/index")) for g in au.findall("outputs/group")] == [
        ("1", "1", "0", "1"), ("2", "1", "0", "2")]
    tracks = au.findall("track")
    assert len(tracks) == 4 and [t.get("currentExplodedTrackIndex") for t in tracks] == ["0", "1", "0", "1"]
    assert all(t.get("premiereTrackType") == "Stereo" and t.get("totalExplodedTrackCount") == "2" for t in tracks)
    assert [t.findtext("outputchannelindex") for t in tracks] == ["1", "2", "1", "2"]
    assert not any(k.startswith(("TL.", "MZ.")) for t in tracks for k in t.attrib)  # the timeline-view attributes are left out
    d1, d2, m1, m2 = (t.find("clipitem") for t in tracks)
    assert [c.findtext("sourcetrack/trackindex") for c in (d1, d2, m1, m2)] == ["1", "2", "1", "1"]  # a one-channel file: channel 1 on both sides
    assert all(c.get("premiereChannelType") == "stereo" for c in (d1, d2, m1, m2))
    assert [c.find(".//parameter/value").text for c in (d1, d2, m1, m2)] == ["0.500000", "0.500000", "0.250000", "0.250000"]  # the level on both
    refs = {c.get("id"): (c.findtext("name"), i) for i, t in enumerate(tracks) for c in t.findall("clipitem")}
    links = [(k.findtext("linkclipref"), k.findtext("mediatype"), k.findtext("trackindex")) for k in d2.findall("link")]
    assert links == [("clipitem-1", "video", "1"), (d1.get("id"), "audio", "1"), (d2.get("id"), "audio", "2")]
    assert [k.findtext("linkclipref") for k in m1.findall("link")] == [m1.get("id"), m2.get("id")] and len(refs) == 4
    assert len(m2.find("file")) == 0 and len(d2.find("file")) == 0  # each file written once
    # read back: one clip per clip, as Premiere folds the pair
    r = X.read(x)
    assert [(c["name"], c["track"], c["channels"]) for c in r["clips"] if c["kind"] == "audio"] == [("hook dialogue", 0, ["1", "2"]), ("music", 1, ["1", "1"])]
    assert [(c["name"], c["links"]) for c in r["clips"]] == [(c["name"], c["links"]) for c in X.read(X.to_xml(s, "/pkg", audio_layout="single"))["clips"]] == [
        ("hook", 2), ("claim", 0), ("ref", 0), ("hook dialogue", 2), ("music", 0)]  # the same links in either layout: a pair is one clip
    # the older layout: kept only for the probe; what the writer wrote before B7
    old = X.to_xml(s, "/pkg", audio_layout="single")
    assert "<sourcetrack>" not in old and "premiereTrackType" not in old and "<outputs>" not in old and X.read(old)["audio_layout"] == "single"
    assert [c["name"] for c in X.read(old)["clips"]] == [c["name"] for c in r["clips"]]
    with pytest.raises(ValueError):
        X.to_xml(s, "/pkg", audio_layout="mono")


def test_verify_names_an_xml_written_before_the_stereo_fix(pkg, tmp_path):
    assert all(c["ok"] for c in HO.verify(pkg["pkg"], deep=False)["checks"] if "stereo" in c["check"])  # as deliver makes it
    pkg = Path(shutil.copytree(pkg["pkg"], tmp_path / "pkg"))
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rel = next(v for s in doc["sequences"] for k, vs in s["xml"].items() if k == "mac" for v in vs.values())
    p = pkg / rel
    import re as _re
    text = p.read_text(encoding="utf-8")
    text = _re.sub(r' currentExplodedTrackIndex="\d" ', " ", text).replace('totalExplodedTrackCount="2"', "")
    p.write_text(text, encoding="utf-8")
    r = HO.verify(pkg, deep=False)
    st = next(c for c in r["checks"] if c["check"] == f"xml {rel}: stereo audio as a track pair")
    assert not st["ok"] and "left channel only" in st["detail"] and "Regenerate the XML" in st["detail"]
    assert all(c["ok"] for c in r["checks"] if "stereo" in c["check"] and rel not in c["check"])  # only that XML
    # an old XML whose audio tracks are named but empty holds nothing that plays left only: not flagged
    import xml.etree.ElementTree as ET
    head, body = text.split("<!DOCTYPE xmeml>", 1)
    x = ET.fromstring(body)
    audio = x.find("sequence/media/audio")
    for tr in audio.findall("track"):
        for ci in tr.findall("clipitem"):
            tr.remove(ci)
    p.write_text(head + "<!DOCTYPE xmeml>" + ET.tostring(x, encoding="unicode"), encoding="utf-8")
    r = HO.verify(pkg, deep=False)
    assert next(c for c in r["checks"] if c["check"] == f"xml {rel}: stereo audio as a track pair")["ok"]


def test_fcp7_refuses_overlaps_and_ranges_past_the_media():
    s = _seq()
    s.add(X.Clip("bad", "overlap", "o1", "video", 0, 140, 160, 0))
    with pytest.raises(ValueError, match="overlaps"):
        X.to_xml(s, "/x")
    with pytest.raises(ValueError, match="past the end"):
        _seq().add(X.Clip("long", "long", "o1", "video", 0, 300, 400, 850))


# ---------------------------------------------------------------- ripple plans
def _clips():
    def c(kind, track, name, s, e, i):
        return {"kind": kind, "track": track, "name": name, "start": s * T30, "end": e * T30, "inPoint": i * T30, "outPoint": (i + e - s) * T30}
    return [c("video", 0, "hook", 0, 150, 30), c("video", 0, "claim", 150, 300, 60), c("video", 1, "bottle", 200, 260, 0),
            c("video", 2, "cap 1", 100, 160, 100), c("video", 2, "cap 2", 160, 240, 160), c("audio", 0, "hook dialogue", 0, 150, 30),
            c("audio", 0, "claim dialogue", 150, 300, 60), c("audio", 1, "music (mixed, ducked)", 0, 300, 0), c("audio", 2, "sfx whoosh", 140, 160, 0)]


def test_ripple_extend_moves_everything_after_on_every_track_last_first():
    cl = _clips()
    plan = E.ripple_plan(cl, ["hook", "hook dialogue"], 15, T30, {"hook": 600, "hook dialogue": 600})
    assert sorted(plan["moved"]) == ["bottle", "cap 2", "claim", "claim dialogue"]
    assert sorted(plan["straddling"]) == ["cap 1", "music (mixed, ducked)", "sfx whoosh"]
    ops = plan["ops"]
    assert [o["op"] for o in ops][-2:] == ["extend", "extend"] and ops[0]["name"] == "bottle"  # room first, the latest clip first
    after = {c["name"]: c for c in E.expected_after(cl, plan)}
    assert after["hook"]["end"] == 165 * T30 and after["hook"]["outPoint"] == 195 * T30 and after["claim"]["start"] == 165 * T30
    assert after["claim dialogue"]["end"] == 315 * T30 and after["music (mixed, ducked)"]["end"] == 300 * T30


def test_ripple_trim_trims_first_and_refuses_past_the_handle():
    cl = _clips()
    plan = E.ripple_plan(cl, ["hook", "hook dialogue"], -10, T30)
    assert [o["op"] for o in plan["ops"]][:2] == ["extend", "extend"] and plan["ops"][2]["name"] == "claim"  # earliest first
    with pytest.raises(E.EditRefused, match="12 frames of handle"):
        E.ripple_plan(cl, ["hook"], 15, T30, {"hook": 12})
    with pytest.raises(E.EditRefused, match="no clip named"):
        E.ripple_plan(cl, ["nope"], 5, T30)
    with pytest.raises(E.EditRefused, match="entirely"):
        E.ripple_plan(cl, ["hook"], -150, T30)


def test_expected_positions_match_by_place_when_names_repeat():
    cl = _clips() + [dict(_clips()[-1], start=200 * T30, end=220 * T30)]  # a second "sfx whoosh", after the edit point
    plan = E.ripple_plan(cl, ["hook", "hook dialogue"], 15, T30)
    after = E.expected_after(cl, plan)
    whoosh = [(c["start"] // T30, c["end"] // T30) for c in after if c["name"] == "sfx whoosh"]
    assert whoosh == [(140, 160), (215, 235)]  # the straddling one stays, the later one moves


def test_apply_ops_sends_only_the_op_fields():
    code = J.apply_ops("s", E.ripple_plan(_clips(), ["hook"], 5, T30)["ops"])
    assert '"name"' not in code.split("var ops=")[1].split(";")[0] and "k.move(_t(o.by))" in code
    assert J.ticks(15, "30/1") == 15 * T30 and J.ticks(1, "30000/1001") == 254016000000 * 1001 // 30000
    assert "\\u05e9" in J.lit("ש")  # non-Latin paths cross the bridge escaped


# ---------------------------------------------------------------- relink audio layout
def _mono_clip(path: Path, seconds=1.0) -> Path:
    v = clip(path.with_name("v_" + path.name), seconds)
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(v), "-f", "lavfi", "-i", "sine=f=440:r=44100", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                "-c:a", "aac", "-ac", "1", "-shortest", media_arg(path)])
    return path


def test_relink_rewraps_a_mismatched_layout_and_keeps_the_picture(tmp_path):
    mono = _mono_clip(tmp_path / "mono take.mp4")
    stereo = E.rewrap(mono, tmp_path / "originals" / "stereo.mov", 2)
    assert E.layout(mono)[0] == 1 and E.layout(stereo) == (2, 48000)
    assert not E.audio_layout_ok(stereo, mono)
    target, rewrapped = E.safe_relink_target(stereo, mono, tmp_path / "work")
    assert rewrapped and E.layout(target)[0] == 2 and MI.info(target)["vcodec"] == MI.info(mono)["vcodec"]
    same, again = E.safe_relink_target(stereo, target, tmp_path / "work")
    assert not again and same == target
    silent = E.rewrap(clip(tmp_path / "silent.mp4", 1.0), tmp_path / "s2.mov", 2)
    assert E.layout(silent)[0] == 2  # a silent source gets a silent stereo track, so it relinks like the rest



def test_relink_is_refused_when_the_frame_rate_differs(tmp_path):
    a = E.rewrap(clip(tmp_path / "a.mp4", 1.0, fps=10), tmp_path / "a.mov", 2)
    b = E.rewrap(clip(tmp_path / "b.mp4", 1.0, fps=10), tmp_path / "b.mov", 2)
    c = E.rewrap(clip(tmp_path / "c.mp4", 1.0, fps=12), tmp_path / "c.mov", 2)
    assert E.relink_mismatches(a, b) == []
    assert E.relink_mismatches(a, c) == ["frame rate 10/1 vs 12/1"]
    mono = _mono_clip(tmp_path / "m.mp4")
    assert any(m.startswith("audio channels") for m in E.relink_mismatches(a, mono))


def test_replace_swaps_on_the_timeline_instead_of_relinking_when_files_differ(tmp_path, monkeypatch):
    from luigi.export.adobe import premiere as P
    old = E.rewrap(clip(tmp_path / "old.mp4", 2.0, fps=10), tmp_path / "old.mov", 2)
    new = E.rewrap(clip(tmp_path / "new.mp4", 2.0, fps=12), tmp_path / "new.mov", 2)
    t = 254016000000
    k = {"name": "product B", "media": str(old), "track": 1, "start": 5 * t // 10, "end": 15 * t // 10, "inPoint": 2 * t // 10, "outPoint": 12 * t // 10}
    state = {"swapped": False}

    def ins():
        kk = dict(k, media=str(new)) if state["swapped"] else k
        return {"sequences": [{"name": "ad_9x16", "w": 180, "h": 320, "timebase": t // 30, "video": [kk], "audio": []}]}
    sent = []

    def jsx(code, timeout=600):
        sent.append(code)
        if "changeMediaPath" in code:
            raise AssertionError("relinked a mismatched file")
        if "overwriteClip" in code:
            state["swapped"] = True
            return {"ok": True}
        if "remove(false,false)" in code:
            return {"removed": 1}
        if "Motion" in code:
            return {"after": 100}
        return {}
    monkeypatch.setattr(P, "inspect", ins)
    monkeypatch.setattr(P.B, "jsx", jsx)
    r = P.replace("ad_9x16", "product B", new, tmp_path / "work")
    assert r["mode"] == "swap" and r["ok"] and r["mismatches"] == ["frame rate 10/1 vs 12/1"]
    assert r["swaps"][0]["name"] == "product B" and '"product B"' in next(c for c in sent if "overwriteClip" in c)

# ---------------------------------------------------------------- the package from deliver
@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("b3")
    src = d / "src"
    src.mkdir()
    a = clip(src / "שמפו מבחן #1.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "body oil & तेल.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    edl = d / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first", "id": "itm_hook"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}],
                               "cutaways": [{"clip": "v2", "in": 2.0, "at": 0.6, "dur": 0.4, "label": "insert"}]}))
    tr = d / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    root = d / "Media Drive Ñ" / "pkg"
    r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr},
            {"name": "t", "aspects": ["9:16", "4:5"], "xml_roots": {"mac": str(root), "win": "D:/Luigi Media/pkg"},
             "type": {"titles": [{"text": "Buy", "start": 2.0, "end": 2.7}]}, "sound": {"sfx": {"events": [{"at": 0.4, "kind": "hit"}]}},
             "handoff": {"project_id": "prj_TEST", "revision": 7}},
            cache_root=d / "cache")
    shutil.copytree(r.files["package"], root)
    return {"result": r, "pkg": root, "dir": d}


def test_package_has_originals_dialogue_sfx_pages_and_a_manifest(pkg):
    p, r = pkg["pkg"], pkg["result"]
    ver = json.loads(Path(r.files["verification"]).read_text())
    assert [c["check"] for c in ver["checks"] if not c["ok"]] == []
    doc = json.loads((p / "handoff.json").read_text())
    assert doc["format"] == "luigi.handoff/2" and doc["project"] == "prj_TEST" and doc["revision"] == 7  # B1's shape
    assert doc["captions"]["form"] == "native caption track, editable by hand in Premiere (E1)" and "E3" in doc["captions"]["return_path"]
    assert {"masters", "package_files", "assets", "items", "rendered_layers", "limitations", "aspects", "rate"} <= set(doc)
    it = next(i for i in doc["items"] if i["id"] == "itm_hook")
    assert it["slot"] == "v1" and it["timeline_frames"] == [0, 45] and it["source_frames"] == [3, 48] and it["form"] == "native clip"
    assert doc["assets"][0]["original"].endswith(".mp4") and doc["assets"][0]["slots"] and doc["rendered_layers"]["titles"] == ["Buy"]
    assert sorted(x.name for x in (p / "originals").iterdir()) == ["body oil & तेल.mov", "שמפו מבחן #1.mov"]
    assert all(E.layout(p / a["file"])[0] == 2 for a in doc["assets"])
    kinds = {e["kind"] for e in doc["elements"]}
    assert {"shot", "cutaway", "dialogue", "music", "sfx", "caption_page", "title", "captions"} <= kinds
    shot = next(e for e in doc["elements"] if e["id"] == "itm_hook" and e["aspect"] == "9:16")
    assert shot["level"] == "native" and shot["handles"]["head"] == 3 and shot["handles"]["tail"] >= 40 and shot["scale"] == pytest.approx(600.0)
    assert next(e for e in doc["elements"] if e["kind"] == "title")["definition"]["text"] == "Buy"
    cap = next(e for e in doc["elements"] if e["kind"] == "captions")
    assert cap["level"] == "native" and "editable by hand" in cap["note"]
    assert doc["levels"]["rendered"] > 0 and doc["levels"]["missing"] == 0 and any("caption" in x for x in doc["limitations"])
    assert any(c["check"].startswith("per-shot dialogue") and c["ok"] for c in ver["checks"])
    sfx = [c for c in X.read((p / "xml" / "t_9x16_mac.xml").read_text())["clips"] if c["name"].startswith("sfx")]
    assert sfx and all(c["kind"] == "audio" for c in sfx)
    epr = p / doc["export_preset"] if doc["export_preset"] else None
    assert epr is None or "<DoCaptions>false</DoCaptions>" in epr.read_text()
    assert "## What is on the timeline" in (p / "IMPORT.md").read_text() and doc["regenerate"]["captions"]["9:16"]["type"]["titles"] == []


def test_verify_passes_in_place_and_after_a_move(pkg, tmp_path):
    p = pkg["pkg"]
    r = HO.verify(p)
    assert r["ok"], [c for c in r["checks"] if not c["ok"]]
    moved = tmp_path / "another folder" / "तेल pkg"
    shutil.copytree(p, moved)
    r2 = HO.verify(moved, root="mac")
    assert r2["ok"] and any("re-based" in c["check"] for c in r2["checks"])
    win = X.read((p / "xml" / "t_4x5_win.xml").read_text())
    assert all(X.url_path(c["pathurl"]).startswith("D:/Luigi Media/pkg/") for c in win["clips"])
    assert any(X.url_path(c["pathurl"]).endswith("originals/שמפו מבחן #1.mov") for c in win["clips"])


def test_verify_finds_missing_changed_files_and_warns_on_fonts(pkg, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(pkg["pkg"], bad)
    (bad / "originals" / "body oil & तेल.mov").unlink()
    with open(bad / "stems" / "t_music.wav", "ab") as f:
        f.write(b"\0\0")
    r = HO.verify(bad, font_search=[tmp_path / "no fonts"])
    assert not r["ok"] and r["problems"]["originals/body oil & तेल.mov"] == "missing" and r["problems"]["stems/t_music.wav"] == "relink"
    assert r["levels"]["missing"] >= 1 and any("Montserrat" in w for w in r["warnings"])


def test_rebased_xml_points_at_where_the_package_is_now(pkg, tmp_path):
    p = pkg["pkg"]
    doc = json.loads((p / "handoff.json").read_text())
    s = doc["sequences"][0]
    out = P.rebased_xml(p, s["xml"]["win"]["originals"], s["roots"]["win"], tmp_path / "x.xml")
    r = X.read(out.read_text())
    assert all(Path(X.url_path(c["pathurl"])).is_file() for c in r["clips"])


def test_caption_words_edit_one_for_one():
    w, n = edit_words(words([("Glowing,", 0, 1), ("skin", 1, 2), ("glowing", 2, 3)]), {"glowing": "radiant"})
    assert n == 2 and [x["word"] for x in w] == ["radiant,", "skin", "radiant"] and w[0]["start"] == 0


def test_premiere_refuses_to_replace_a_project_it_did_not_make(monkeypatch):
    assert P.ours(None) and P.ours(str(Path.home() / "Claude code/luigi_b3_run/a.prproj"))
    assert not P.ours(str(Path.home() / "Documents/Client cut.prproj"))
    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(Path.home() / "Documents"))
    assert P.ours(str(Path.home() / "Documents/Client cut.prproj"))



def test_preflight_saves_luigis_projects_and_never_reuses_a_project_path(monkeypatch, tmp_path):
    run = Path.home() / "Claude code" / "luigi_b3_run" / "premiere"
    mine, theirs = str(run / "old.prproj"), str(Path.home() / "Documents/Client cut.prproj")
    sent = []

    def jsx(code, timeout=600):
        sent.append(code)
        if "numProjects;i++)a.push" in code:
            return {"active": mine, "open": [mine, theirs]}
        if "pr.save()" in code:
            return {"saved": [mine]}
        return {"ok": True, "path": "x"}
    monkeypatch.setattr(P.B, "jsx", jsx)
    pf = P.preflight(run / "fresh.prproj")
    assert pf["saved"] == [mine] and theirs not in next(c for c in sent if "pr.save()" in c)
    with pytest.raises(P.E.EditRefused):
        P.preflight(mine)  # open in Premiere: a new project never goes there
    f = P.fresh_project(tmp_path, "b3_acceptance")
    f.write_text("x")
    assert P.fresh_project(tmp_path, "b3_acceptance") != f
    r = P.reopen(mine)
    assert r["closed"] is not None and "closeDocument(1,0)" in sent[-2] and "openDocument" in sent[-1]
    monkeypatch.setattr(P.B, "jsx", lambda code, timeout=600: {"active": theirs, "open": [theirs]})
    with pytest.raises(P.NotOurs):
        P.preflight(run / "new.prproj")

# ---------------------------------------------------------------- live Premiere (opt in)
def _premiere():
    from luigi.export.adobe import bridge

    if os.environ.get("LUIGI_PREMIERE") != "1" or not bridge.available():
        pytest.skip("Premiere with the Luigi bridge: set LUIGI_PREMIERE=1 with Premiere open")


@pytest.mark.premiere
def test_live_open_package_ripple_and_level(pkg, tmp_path):
    _premiere()
    proj = Path.home() / "Claude code/luigi_b3_tests" / "live_test.prproj"
    r = P.open_package(pkg["pkg"], proj, aspects=["9:16"])
    s = P.seq_of("t_9x16", r["inspect"])
    assert (s["w"], s["h"]) == (1080, 1920) and not any(c["offline"] for c in s["video"] + s["audio"])
    rp = P.ripple("t_9x16", "first", 6, pkg["pkg"])
    assert rp["ok"], rp
    lv = P.set_level("t_9x16", "music (mixed, ducked)", -6.0)
    assert lv["after"] == pytest.approx(lv["before"] * 10 ** (-6 / 20), rel=1e-3)
    P.save()


def test_premiere_marker_is_registered(pytestconfig):
    assert any(m.startswith("premiere") for m in pytestconfig.getini("markers"))

