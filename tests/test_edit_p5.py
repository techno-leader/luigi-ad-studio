"""P5 of the editing engine: type, sound and deliver. Layout, pagination, the synthesised sounds, ducking, the limiter
and the EDL are tested directly; all three capabilities run end to end on synthetic clips on the local backend (no
model: the transcript is given). The golden-clip gate is scripts/p5_gate.py."""
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from luigi.edit import CapabilityError, licences, run
from luigi.edit import synth as S
from luigi.edit.caps import deliver as D
from luigi.edit.caps import sound as SO
from luigi.edit.caps import typeset as T
from luigi.edit.registry import all_caps, get
from luigi.edit.videoio import Writer, decode
from luigi.media import audio as A
from luigi.media import ffmpeg
from luigi.safety import media_arg

SR = S.SR


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def speechy(seconds: float, bursts: list[tuple[float, float]]) -> np.ndarray:
    """A voice stand-in: a 180 Hz buzz with harmonics, on only inside the bursts."""
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * math.pi * 180 * k * t) / k for k in range(1, 6)) * 0.2
    gate = np.zeros_like(t)
    for a, b in bursts:
        gate[(t >= a) & (t < b)] = 1.0
    x = x * gate + np.random.default_rng(0).normal(0, 0.0005, len(t))
    return np.stack([x, x], axis=1).astype(np.float32)


def clip(path: Path, seconds: float, w: int = 180, h: int = 320, fps: int = 10, colour=(90, 120, 160), sound: np.ndarray | None = None) -> Path:
    silent = path.with_name(path.stem + "_v.mp4")
    yy, xx = np.mgrid[0:h, 0:w]
    with Writer(silent, w, h, fps) as wr:
        for i in range(int(seconds * fps)):
            f = np.zeros((h, w, 3), np.uint8)
            f[...] = colour
            f[(xx - (20 + 5 * i) % w) ** 2 + (yy - h // 2) ** 2 < 400] = (240, 220, 200)  # a moving disc: never frozen
            wr.write(f)
    if sound is None:
        silent.rename(path)
        return path
    wav = S.write_wav(path.with_suffix(".wav"), sound)
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(silent), "-i", media_arg(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                "-shortest", media_arg(path)])
    return path


def words(spec: list[tuple[str, float, float]]) -> list[dict]:
    return [{"word": w, "start": a, "end": b} for w, a, b in spec]


# ---------------------------------------------------------------- registry, licences, zones
def test_p5_caps_registered_with_clean_models():
    caps = all_caps()
    for name in ("type", "sound", "deliver"):
        assert name in caps
        cap = get(name)
        for be in cap.backends:
            licences.check(cap.models(be, cap.validate({})), "client")
    assert get("type").optional == ("transcript", "faces")  # P9 rework: faces for the placement rule
    assert get("sound").optional == ("music", "transcript", "beats", "voice", "product", "ambience")  # P7 source stems
    assert "edl" in get("deliver").inputs and "v12" in get("deliver").optional and "music" in get("deliver").optional


def test_p5_licence_entries():
    reg = licences.registry()
    for fam in ("Montserrat", "Inter", "Playfair Display", "Bebas Neue", "Fredoka", "Caveat"):
        e = reg[f"font:{fam}"]
        assert e["status"] == "ok" and "Open Font License" in e["licence"] and e["kind"] == "asset"
    for k in ("luigi/captions", "luigi/mixer", "luigi/vad", "luigi/synth-sfx", "luigi/synth-music", "luigi/conform", "asset:client-footage",
              "AcademySoftwareFoundation/OpenTimelineIO", "OpenTimelineIO/otio-fcp-adapter", "OpenTimelineIO/otio-fcpx-xml-adapter"):
        assert reg[k]["status"] == "ok"
    assert "Apache-2.0" in reg["AcademySoftwareFoundation/OpenTimelineIO"]["licence"]
    fonts = Path(T.builtin_dir())
    assert len(list(fonts.glob("OFL-*.txt"))) == 10  # every bundled family ships with its OFL text (P9: Open Sans, Assistant, Newsreader; P9.1: Noto Color Emoji)
    for role in T.BUILTIN:
        assert f"font:{T.family(role)}" in reg


def test_safe_zones_intersection_and_scaling():
    z = T.zones()
    nine = [k for k, v in z.items() if v["aspect"] == "9:16" and k != "all_916"]
    for k in nine:
        for side in ("top", "bottom", "left", "right"):
            assert z["all_916"][side] >= z[k][side], (k, side)
    assert z["meta_feed_45"]["size"] == [1080, 1350]
    assert T.scaled_rect("all_916", 540, 960) == (32, 134, 445, 624)  # half size, rounded
    W, H, x0, y0, x1, y1 = T.safe_rect("all_916")
    assert (W, H) == (1080, 1920) and x0 < x1 and y0 < y1


def test_params_are_checked():
    with pytest.raises(CapabilityError, match="placement"):
        get("type").validate({"placement": "snapchat"})
    with pytest.raises(CapabilityError, match="style"):
        get("type").validate({"style": "glow"})
    with pytest.raises(CapabilityError, match="colour"):
        get("type").validate({"highlight": "yellow"})
    with pytest.raises(CapabilityError, match="title"):
        get("type").validate({"titles": [{"text": "x", "start": 2, "end": 1}]})
    with pytest.raises(CapabilityError, match="sizes"):
        get("type").validate({"size": 30})
    with pytest.raises(CapabilityError, match="music_licence"):
        get("sound").validate({"music_licence": "someone/random-track"})
    with pytest.raises(CapabilityError, match="sfx"):
        get("sound").validate({"sfx": {"cuts": "airhorn"}})
    with pytest.raises(CapabilityError, match="true_peak"):
        get("sound").validate({"true_peak": 0.0})
    with pytest.raises(CapabilityError, match="aspects"):
        get("deliver").validate({"aspects": ["2:1"]})
    with pytest.raises(CapabilityError, match="cuts"):
        get("deliver").validate({"sound": {"cuts": [1.0]}})
    with pytest.raises(CapabilityError, match="upstream"):
        get("deliver").validate({"upstream": ["not/registered"]})


def test_unregistered_music_is_refused():
    with pytest.raises(CapabilityError, match="not in licences.json"):
        get("sound").validate({"music_licence": "pixabay/some-song"})


# ---------------------------------------------------------------- pagination and layout
def face_for(size):
    return T.Face("display", size, 7)


def p_type(**kw):
    p = get("type").validate({})
    p.update(kw)
    return p


def test_best_lines_balances_two_lines():
    assert T.best_lines([100, 100, 100], 20, 400, 2) == [[0, 1, 2]]
    two = T.best_lines([200, 60, 60, 200], 20, 400, 2)
    assert two == [[0, 1], [2, 3]]
    assert T.best_lines([500], 20, 400, 2) is None
    assert T.best_lines([150, 150, 150, 150, 150], 20, 340, 3) is not None


def test_paginate_breaks_on_sentences_pauses_and_cuts():
    ws = words([("I", 0.0, 0.1), ("like", 0.1, 0.3), ("it.", 0.3, 0.6), ("It", 0.7, 0.8), ("melts", 0.8, 1.0), ("in", 1.0, 1.1),
                ("then", 2.0, 2.2), ("soft", 2.2, 2.5), ("skin", 2.5, 2.8)])
    p = p_type(breaks=[2.4], sentences="punctuation", case="as_is")
    pages = T.paginate(ws, p, face_for, 800)
    texts = [[w["text"] for w in pg["words"]] for pg in pages]
    assert texts == [["I", "like", "it"], ["It", "melts", "in"], ["then", "soft"], ["skin"]]  # sentence, pause, cut
    for a, b in zip(pages, pages[1:]):
        assert a["end"] <= b["start"] + 1e-9
    assert pages[-1]["end"] == pytest.approx(2.8 + p["hold"])


def test_paginate_limits_words_and_width():
    ws = words([(f"word{i}", i * 0.2, i * 0.2 + 0.18) for i in range(12)])
    pages = T.paginate(ws, p_type(max_words=4), face_for, 900)
    assert all(len(pg["words"]) <= 4 for pg in pages)
    narrow = T.paginate(ws, p_type(max_words=8, max_chars=40), face_for, 400)
    f = face_for(74)
    for pg in narrow:
        for ln in pg["lines"]:
            assert sum(f.width(pg["words"][i]["text"]) for i in ln) <= 400 + 1e-6 or pg["size"] < 74
    long = T.paginate(words([("Antidisestablishmentarianism", 0, 1)]), p_type(), face_for, 500)
    assert long[0]["size"] < 74 and long[0]["size"] >= 48


def test_case_punctuation_and_emphasis():
    pages = T.paginate(words([("Soft,", 0, 0.3), ("skin.", 0.3, 0.6)]), p_type(case="upper", emphasis=["soft"]), face_for, 900)
    w = pages[0]["words"]
    assert [x["text"] for x in w] == ["SOFT", "SKIN"] and w[0]["emph"] and not w[1]["emph"]


def test_srt_format():
    pages = [{"start": 0.0, "end": 1.2345, "words": [{"text": "a"}, {"text": "b"}], "lines": [[0], [1]]},
             {"start": 61.5, "end": 3725.001, "words": [{"text": "c"}], "lines": [[0]]}]
    s = T.srt(pages)
    assert "1\n00:00:00,000 --> 00:00:01,234\na\nb\n" in s
    assert "2\n00:01:01,500 --> 01:02:05,001\nc\n" in s


# ---------------------------------------------------------------- synthesised sounds
def test_sfx_are_shaped_and_normalised():
    for k in S.SFX:
        x = S.sfx(k)
        assert x.shape[1] == 2 and x.dtype == np.float32
        assert 20 * np.log10(np.abs(x).max()) == pytest.approx(-1.0, abs=0.05)
    w = np.abs(S.sfx("whoosh", 0.6)).max(axis=1)
    env = np.convolve(w, np.ones(480) / 480, mode="same")
    assert 0.55 < env.argmax() / len(env) < 0.8  # the whoosh peaks on the cut, 70% in
    with pytest.raises(ValueError):
        S.sfx("airhorn")


def test_music_bed_grid_and_determinism():
    a, beats, downs = S.music_bed(6.0, bpm=100, seed=3)
    b, _, _ = S.music_bed(6.0, bpm=100, seed=3)
    assert np.array_equal(a, b)
    assert np.allclose(np.diff(beats), 0.6) and np.allclose(np.diff(downs), 2.4)
    assert len(a) / SR >= 6.0 and 20 * np.log10(np.abs(a).max()) == pytest.approx(-3.0, abs=0.05)
    kick = np.abs(a[int(beats[2] * SR): int(beats[2] * SR) + 2400]).mean()
    off = np.abs(a[int((beats[2] + 0.3) * SR) - 2400: int((beats[2] + 0.3) * SR)]).mean()
    assert kick > off  # energy lands on the beat


def test_wav_round_trip(tmp_path):
    x = (np.sin(np.linspace(0, 200, 4800)) * 0.5).astype(np.float32)
    for bits in (16, 24):
        p = S.write_wav(tmp_path / f"t{bits}.wav", np.stack([x, -x], 1), bits=bits)
        y = S.decode(p)
        assert y.shape == (4800, 2) and np.abs(y[:, 0] - x).max() < 2e-3 and np.abs(y[:, 1] + x).max() < 2e-3


# ---------------------------------------------------------------- mixing pieces
def test_vad_finds_the_bursts():
    x = speechy(4.0, [(0.5, 1.5), (2.5, 3.2)])
    iv = SO.vad(x)
    assert len(iv) == 2
    assert iv[0][0] == pytest.approx(0.5, abs=0.05) and iv[1][1] == pytest.approx(3.2 + 0.2, abs=0.08)


def test_duck_gain_reaches_its_depth_and_recovers():
    g = SO.duck_gain(SR * 4, [[1.0, 2.0]], -10.0, 0.05, 0.3)
    assert g[int(0.5 * SR)] == pytest.approx(1.0, abs=1e-3)
    assert 20 * np.log10(g[int(1.8 * SR)]) == pytest.approx(-10.0, abs=0.3)
    assert g[int(3.9 * SR)] > 0.98 and g[int(2.1 * SR)] < 0.7  # release, not a jump


def test_limiter_holds_the_true_peak_ceiling():
    t = np.arange(SR) / SR
    x = np.stack([np.sin(2 * math.pi * 1000 * t), np.sin(2 * math.pi * 1000 * t + 0.3)], 1).astype(np.float32) * 1.4
    y, gr = SO.limit(x, -2.0)
    assert SO.true_peak_env(y).max() <= 10 ** (-2.0 / 20) * 1.01
    assert gr > 4.0
    quiet = x * 0.1
    q, gr0 = SO.limit(quiet, -2.0)
    assert gr0 == 0.0 and np.allclose(q, quiet)


def test_event_times_resolve_and_snap():
    beats, downs, cuts = [0.0, 0.6, 1.2, 1.8], [0.0, 2.4], [1.75]
    assert SO.resolve_at("beat:3", beats, downs, cuts) == pytest.approx(1.2)
    assert SO.resolve_at("downbeat:2", beats, downs, cuts) == pytest.approx(2.4)
    assert SO.resolve_at("cut:1", beats, downs, cuts) == pytest.approx(1.75)
    assert SO.resolve_at(3, beats, downs, cuts) == 3.0
    assert SO.snap(1.75, beats, 0.1) == pytest.approx(1.8) and SO.snap(1.5, beats, 0.1) == 1.5
    with pytest.raises(CapabilityError):
        SO.resolve_at("beat:9", beats, downs, cuts)
    with pytest.raises(CapabilityError):
        SO.resolve_at("bar:1", beats, downs, cuts)


def test_speech_from_words_merges_close_words():
    r = SO.speech_from_words(words([("a", 1.0, 1.2), ("b", 1.3, 1.5), ("c", 3.0, 3.4)]), 0.1, 0.1)
    assert r == [[0.9, 1.6], [2.9, 3.5]]


# ---------------------------------------------------------------- timeline pieces
def test_edl_snaps_to_frames_and_refuses_bad_events(tmp_path):
    a = clip(tmp_path / "a.mp4", 2.0)
    b = clip(tmp_path / "b.mp4", 2.0)
    slots = {"v1": a, "v2": b}
    e = D.parse_edl({"events": [{"clip": "v1", "in": 0.11, "out": 1.0}, {"clip": {"9:16": "v2", "4:5": "v1"}, "in": 0.5, "out": 1.5, "audio": None}],
                     "cutaways": [{"clip": "v2", "in": 0, "at": 0.5, "dur": 0.4}]}, slots, ["9:16", "4:5"], 30)
    assert e["frames"] == (30 - 3) + 30 and e["events"][1]["tl_f"] == 27 and e["events"][0]["audio"] == "v1"
    assert D.clip_for(e["events"][1], "4:5") == "v1" and D.clip_for(e["events"][1], "9:16") == "v2"
    with pytest.raises(CapabilityError, match="v3"):
        D.parse_edl({"events": [{"clip": "v3", "in": 0, "out": 1}]}, slots, ["9:16"], 30)
    with pytest.raises(CapabilityError, match="past the end"):
        D.parse_edl({"events": [{"clip": "v1", "in": 0, "out": 5}]}, slots, ["9:16"], 30)
    with pytest.raises(CapabilityError, match="inside the timeline"):
        D.parse_edl({"events": [{"clip": "v1", "in": 0, "out": 1}], "cutaways": [{"clip": "v2", "in": 0, "at": 0.8, "dur": 0.5}]}, slots, ["9:16"], 30)
    with pytest.raises(CapabilityError, match="no events"):
        D.parse_edl({"events": []}, slots, ["9:16"], 30)


def test_sized_xml_puts_the_frame_size_in():
    fcp7 = "<sequence><media><video><format/><track><file><media>\n <video/>\n <audio/>\n </media></file></track></video></media></sequence>"
    out = D.sized_xml(fcp7, "fcp_xml", 1080, 1350, 30)
    assert out.count("<width>1080</width>") == 2 and "<height>1350</height>" in out and "<samplerate>48000</samplerate>" in out
    fx = '<format id="r1" frameDuration="100/3000s" name=""/>'
    assert 'width="1080" height="1920"' in D.sized_xml(fx, "fcpx_xml", 1080, 1920, 30)


def test_fcp7_url_windows_and_mac():
    assert D.fcp7_url("D:/OneDrive - TV Pvt. Ltd/P5/media/v1.mov") == "file://localhost/D%3a/OneDrive%20-%20TV%20Pvt.%20Ltd/P5/media/v1.mov"
    assert D.fcp7_url("d:\\a b\\x#1 & y%.mov") == "file://localhost/d%3a/a%20b/x%231%20%26%20y%25.mov"
    assert D.fcp7_url("/Users/me/One Drive/é.mov") == "file:///Users/me/One%20Drive/%C3%A9.mov"


def test_sized_xml_drops_audio_from_video_only_files():
    blk = '<file id="file-{i}"><pathurl>{u}</pathurl><media>\n <video/>\n <audio/>\n </media></file>'
    a, b = "file://localhost/D%3a/p/media/v1.mov", "file://localhost/D%3a/p/layers/cap.mov"
    fcp7 = "<sequence><media><video><format/><track>" + blk.format(i=1, u=a) + blk.format(i=2, u=b) + '<file id="file-1"/></track></video></media></sequence>'
    out = D.sized_xml(fcp7, "fcp_xml", 1080, 1920, 30, {b})
    f1, f2 = re.findall(r'<file id="[^"]+">.*?</file>', out, flags=re.S)
    assert "<audio><samplecharacteristics>" in f1 and "<audio" not in f2 and "<width>1080</width>" in f2
    assert D.sized_xml(fcp7, "fcp_xml", 1080, 1920, 30).count("<audio><samplecharacteristics>") == 2


# ---------------------------------------------------------------- end to end on synthetic clips
@pytest.mark.slow
def test_type_end_to_end(tmp_path, cache):
    src = clip(tmp_path / "v.mp4", 2.0, 270, 480)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("It", 0.1, 0.3), ("just", 0.3, 0.5), ("melts", 0.5, 0.9), ("in.", 0.9, 1.2), ("So", 1.4, 1.6), ("soft", 1.6, 1.9)])}))
    r = run("type", {"src": src, "transcript": tr}, {"emphasis": ["soft"], "titles": [{"text": "Shop now", "start": 1.0, "end": 2.0}]}, cache_root=cache)
    assert r.qc["ok"] and r.metrics["pages"] == 2 and r.metrics["safe_ok"] and "all_916" in r.metrics["safe_on"]
    assert "font:Montserrat" in r.models and "OFL" in r.licence
    ov = decode(r.files["overlay"], 270, 480, pix="rgba")
    assert ov.shape[0] == 20 and ov[..., 3].max() > 200 and ov[0, ..., 3].max() == 0  # nothing before the first word
    srt = Path(r.files["srt"]).read_text()
    assert "It just melts in" in srt.replace("\n", " ") and "--> 00:00:01,400" in srt
    assert Path(r.files["burned"]).is_file() and Path(r.files["strip"]).is_file()
    x0, y0, x1, y1 = T.scaled_rect("all_916", 270, 480)
    ys, xs = np.where(ov[..., 3].max(axis=0) > 40)
    assert ys.min() >= y0 - 12 and ys.max() <= y1 + 12  # shadow aside, the type stays in the zone
    r45 = run("type", {"src": src, "transcript": tr}, {"placement": "meta_feed_45"}, cache_root=cache)
    assert r45.metrics["size"] == [1080, 1350] and any("cover-cropped" in n for n in r45.qc["notes"])


@pytest.mark.slow
def test_sound_end_to_end(tmp_path, cache):
    v = speechy(4.0, [(0.3, 1.6), (2.2, 3.4)])
    src = clip(tmp_path / "talk.mp4", 4.0, sound=v)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("one", 0.3, 0.9), ("two", 0.9, 1.6), ("three", 2.2, 3.4)])}))
    r = run("sound", {"src": src, "transcript": tr}, {"cuts": [2.0], "duck": {"db": -9.0, "floor_lufs": None, "max_below_lu": None},  # P7: no floor, so the set depth is measured (1.2 default is -6)
                                                      "sfx": {"cuts": "whoosh", "events": [{"at": "downbeat:2", "kind": "hit"}]}}, cache_root=cache)
    assert r.qc["ok"], r.qc
    assert abs(r.metrics["lufs"] + 14) <= 0.5 and r.metrics["true_peak"] <= -1.0
    assert abs(r.metrics["muxed_lufs"] + 14) <= 0.5 and r.metrics["muxed_tp"] <= -1.0
    assert r.metrics["speech_source"] == "transcript" and r.metrics["sfx"] == 2 and r.metrics["beats_source"] == "synth bed grid"
    assert "luigi/synth-music" in r.models and "luigi/synth-sfx" in r.models
    m = A.measure(r.files["mix"])
    assert abs(m["I"] + 14) <= 0.5 and m["TP"] <= -1.0
    stems = [S.decode(r.files[f"stem_{k}"]) for k in ("dialogue", "music", "sfx")]
    assert all(len(s) == len(stems[0]) for s in stems)
    rep = json.loads(Path(r.files["report"]).read_text())
    assert rep["stems_null_db"] < -20 and rep["speech"][0][0] == pytest.approx(0.18, abs=0.01)
    flat = run("sound", {"src": src, "transcript": tr}, {"cuts": [2.0], "duck": {"source": "none", "db": -9.0, "attack": 0.08, "release": 0.4, "pre": 0.12, "hold": 0.15},
                                                       "sfx": {"cuts": "whoosh", "events": [{"at": "downbeat:2", "kind": "hit"}]}}, cache_root=cache)
    ducked, open_ = S.decode(r.files["stem_music"]).mean(axis=1), S.decode(flat.files["stem_music"]).mean(axis=1)

    def ratio(a, b):
        sl = slice(int(a * SR), int(b * SR))
        return 20 * np.log10(np.sqrt(np.mean(ducked[sl] ** 2)) / np.sqrt(np.mean(open_[sl] ** 2)))
    # the masters differ by their own gains; compare the duck depth relative to the start (before any speech)
    assert ratio(0.9, 1.4) - ratio(0.0, 0.1) == pytest.approx(-9.0, abs=1.0)
    vr = run("sound", {"src": src}, {"bed": None, "sfx": {"cuts": ""}}, cache_root=cache)
    assert vr.metrics["speech_source"] == "vad" and vr.metrics["speech_regions"] == 2 and "luigi/synth-music" not in vr.models
    with pytest.raises(CapabilityError, match="music_licence"):
        run("sound", {"src": src, "music": r.files["stem_music"]}, {}, cache_root=cache)


@pytest.mark.slow
@pytest.mark.parametrize("titles", [[], [{"text": "Buy", "start": 1.6, "end": 2.4}]])
def test_deliver_review_picture_is_the_cut_without_captions(tmp_path, cache, titles):
    """`review_picture` (B5 round 8): beside the masters, the same picture and sound with no captions burned in, and
    the caption pages as they were set, for the review page to draw captions over live. Off by default."""
    a = clip(tmp_path / "a.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(tmp_path / "b.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"}, {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}]}))
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    params = {"name": "t", "aspects": ["9:16"], "prores": False, "type": {"titles": titles}}
    plain = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr}, params, cache_root=cache)
    assert not [k for k in plain.files if k.startswith("review_")]                 # not asked for: nothing extra
    r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr}, dict(params, review_picture=True), cache_root=cache)
    clean, layout = Path(r.files["review_picture_9x16"]), Path(r.files["review_layout_9x16"])
    master = Path(r.files["master_9x16_h264"])
    cs, ms = D.streams(clean), D.streams(master)
    assert (cs["width"], cs["height"]) == (ms["width"], ms["height"]) == (1080, 1920)
    assert cs["duration"] == pytest.approx(ms["duration"], abs=0.05) and cs.get("acodec")
    lay = json.loads(layout.read_text())
    assert [" ".join(pg["lines"]) for pg in lay["pages"]] and lay["size"] == [1080, 1920]
    # never a master, never in the package or its manifest
    assert clean.parent.name == "review" and "package" not in clean.parts and "masters" not in clean.parts
    ver = json.loads(Path(r.files["verification"]).read_text())
    assert len(ver["masters"]) == 1 and "nocaptions" not in Path(r.files["handoff"]).read_text()
    # where a caption is burned into the master, the review picture shows the picture itself
    from PIL import Image

    def frame(src, t, out):
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t}", "-i", media_arg(src), "-frames:v", "1", media_arg(out)])
        return np.asarray(Image.open(out).convert("L"), dtype=np.float32)
    t = lay["pages"][0]["start"] + 0.3
    burned, bare = frame(master, t, tmp_path / "m.png"), frame(clean, t, tmp_path / "c.png")
    assert np.abs(burned - bare).max() > 60 and bare.std() + 3 < burned.std()         # type in the master, the bare clip in the review picture


@pytest.mark.slow
def test_deliver_end_to_end(tmp_path, cache):
    a = clip(tmp_path / "a.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(tmp_path / "b.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"}, {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}],
                               "cutaways": [{"clip": "v2", "in": 2.0, "at": 0.6, "dur": 0.4, "label": "insert"}]}))
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr},
            {"name": "t", "aspects": ["9:16", "4:5"], "xml_roots": {"mac": "/Volumes/X/pkg", "win": "D:/One Drive/pkg"}, "type": {"titles": [{"text": "Buy", "start": 2.0, "end": 2.7}]}},
            cache_root=cache)
    ver = json.loads(Path(r.files["verification"]).read_text())
    failed = [c["check"] for c in ver["checks"] if not c["ok"]]
    assert failed == [], failed
    assert ver["timeline"]["frames"] == 45 + 36 and len(ver["masters"]) == 4
    for m in ver["masters"]:
        assert abs(m["loudness"]["I"] + 14) <= 0.5 and m["loudness"]["TP"] <= -1.0
        assert m["duration"] == pytest.approx(81 / 30, abs=0.05)
    sizes = {(m["aspect"], m["kind"]): m["size"] for m in ver["masters"]}
    assert sizes[("9:16", "h264")] == [1080, 1920] and sizes[("4:5", "prores")] == [1080, 1350]
    assert "prores" in [m for m in ver["masters"] if m["kind"] == "prores"][0]["video"]
    ids = {x["id"]: x for x in ver["licences"]}
    assert all(x["status"] in ("ok", "api") for x in ids.values())
    assert {"font:Montserrat", "luigi/captions", "luigi/mixer", "luigi/synth-music", "luigi/synth-sfx", "luigi/conform", "ffmpeg"} <= set(ids)
    pkg = Path(r.files["package"])
    for f in ("layers/t_captions_9x16_4444.mov", "layers/t_captions_4x5_4444.mov", "stems/t_dialogue.wav", "stems/t_music.wav", "stems/t_sfx.wav",
              "stems/t_mix.wav", "t.srt", "IMPORT.md", "verification.json"):
        assert (pkg / f).is_file(), f
    lay = D.streams(pkg / "layers/t_captions_9x16_4444.mov")
    assert "prores" in lay["vcodec"] and lay["pix_fmt"].startswith("yuva")
    assert len(list((pkg / "media").glob("*.mov"))) == 4  # two clips x two aspects
    # B3: the E1 Premiere XML (our own writer, no OpenTimelineIO needed), on the originals and on the conformed copies
    from luigi.export import fcp7 as X

    x = (pkg / "xml" / "t_9x16_win.xml").read_text()
    assert "file://localhost/D%3a/One%20Drive/pkg/originals/a.mov" in x and "<width>1080</width>" in x and "<height>1920</height>" in x
    assert "file://localhost/D%3a/One%20Drive/pkg/media/v1_first_9x16.mov" in (pkg / "xml" / "t_9x16_win_conformed.xml").read_text()
    assert "file:///Volumes/X/pkg/originals/a.mov" in (pkg / "xml" / "t_9x16_mac.xml").read_text()
    r9 = X.read(x)
    shots = [c for c in r9["clips"] if c["kind"] == "video" and c["track"] == 0]
    assert [c["name"] for c in shots] == ["first", "second"] and shots[0]["scale"] == pytest.approx(600.0)  # 180 x 320 covered to 1080 x 1920
    dlg = [c for c in r9["clips"] if c["kind"] == "audio" and c["track"] == 0]
    assert [(c["start"], c["end"], c["in"]) for c in dlg] == [(0, 45, 3), (45, 81, 6)] and all(c["links"] == 2 for c in dlg)
    assert [c["name"] for c in r9["clips"] if c["kind"] == "video" and c["track"] == 2] == ["title: Buy"]
    assert any(c["name"].startswith("caption:") for c in r9["clips"]) and r9["markers"][:2] == [(0, "first"), (45, "second")]
    assert (pkg / "originals" / "a.mov").is_file() and (pkg / "handoff.json").is_file() and (pkg / "captions" / "t_9x16.srt").is_file()
    if D.otio_available():
        assert (pkg / "xml" / "t_4x5_mac.fcpxml").is_file() and (pkg / "xml" / "t_9x16.otio").is_file()
        import opentimelineio as otio

        tl = otio.adapters.read_from_file(str(pkg / "xml" / "t_9x16.otio"))
        assert tl.duration().to_frames() == 81 and [t.name for t in tl.tracks][:3] == ["V1 picture", "V2 cutaways", "V3 captions"]
    else:
        assert any("OpenTimelineIO" in n for n in r.qc["notes"])


def test_one_word_pages_join_the_page_before():
    ws = words([("that", 0.0, 0.2), ("makes", 0.2, 0.4), ("my", 0.4, 0.5), ("body", 0.5, 0.7), ("and", 0.7, 0.8), ("skin", 0.8, 1.0)])
    pages = T.paginate(ws, p_type(max_words=5, sentences="punctuation"), face_for, 900)
    assert len(pages) == 1 and len(pages[0]["words"]) == 6
    kept = T.paginate(ws, p_type(max_words=5, breaks=[0.8], sentences="punctuation"), face_for, 900)  # a cut before the last word keeps it apart
    assert [len(pg["words"]) for pg in kept] == [5, 1]


def test_audio_only_music_gets_a_picture_for_ingest(tmp_path):
    wav = S.write_wav(tmp_path / "m.wav", S.music_bed(2.0, seed=2)[0])
    c = SO.carrier(wav, tmp_path)
    info = ffmpeg.probe(c)
    assert info["width"] == 64 and info["has_audio"] and abs(info["duration"] - ffmpeg.duration(wav)) < 0.15
    assert SO.carrier(c, tmp_path) == c


# ---------------------------------------------------------------- laptop check fixes (24 Nov 2026)
CLEO = [("I", 0.141, 0.161), ("like", 0.241, 0.381), ("to", 0.441, 0.501), ("apply", 0.541, 0.762), ("it", 0.842, 0.902),
          ("right", 0.962, 1.103), ("after", 1.183, 1.363), ("I", 1.464, 1.484), ("shower,", 1.604, 1.925), ("especially", 2.145, 2.586),
          ("at", 2.666, 2.707), ("night.", 2.787, 2.987), ("It", 3.148, 3.188), ("just", 3.248, 3.388), ("melts", 3.508, 3.769),
          ("in", 3.869, 3.909), ("and", 4.070, 4.130), ("leaves", 4.190, 4.390), ("my", 4.471, 4.551), ("skin", 4.631, 4.791),
          ("feeling", 4.892, 5.132), ("so", 5.252, 5.393), ("soft", 5.533, 5.700)]


def test_unpunctuated_transcript_pages_and_cases_like_the_punctuated_one():
    """Whisper on CUDA returned Cleo's line with no capitals and no full stops; the pages must not change."""
    import re

    plain = [(re.sub(r"[.,!?]", "", w).lower(), a, b) for w, a, b in CLEO]
    p = p_type(breaks=[5.7])
    ours = [[x["text"] for x in pg["words"]] for pg in T.paginate(words(CLEO), p, face_for, 793)]
    theirs = [[x["text"] for x in pg["words"]] for pg in T.paginate(words(plain), p, face_for, 793)]
    assert ours == theirs
    assert [" ".join(g) for g in ours] == ["I like to apply it", "Right after I shower", "Especially at night", "It just melts in",
                                          "And leaves my skin", "Feeling so soft"]


def test_auto_case_keeps_names_and_I():
    pages = T.paginate(words([("my", 0, 0.2), ("Solaaya", 0.2, 0.6), ("oil", 0.6, 0.8), ("i'm", 0.8, 1.0), ("IN", 1.0, 1.2), ("love", 1.2, 1.4)]),
                       p_type(max_words=6), face_for, 1200)
    flat = [x["text"] for pg in pages for x in pg["words"]]
    assert flat[:4] == ["My", "Solaaya", "oil", "I'm"] and flat[5] == "love"
    assert flat[4] == "in" or (flat[4] == "In" and pages[-1]["words"][0]["text"] == "In")  # a shouted word is lowered unless it starts a page


def test_timing_pages_break_at_the_longest_pause_and_avoid_weak_ends():
    ws = words([("one", 0.0, 0.2), ("two", 0.25, 0.45), ("and", 0.5, 0.6), ("three", 0.65, 0.85), ("four", 1.15, 1.3), ("five", 1.35, 1.5),
                ("six", 1.55, 1.7), ("seven", 1.75, 1.9)])
    pages = T.paginate(ws, p_type(), face_for, 1200)
    assert [[x["text"].lower() for x in pg["words"]] for pg in pages] == [["one", "two", "and", "three"], ["four", "five", "six", "seven"]]


def test_shot_words_keep_a_word_mostly_inside_and_clip_it():
    ws = words([("so", 5.25, 5.39), ("soft", 5.633, 5.894), ("and", 5.9, 6.0), ("early", 0.05, 0.3)])
    got = D.shot_words(ws, 0.1, 5.8, 10.0)
    assert [w["word"] for w in got] == ["soft", "early"] or [w["word"] for w in got] == ["so", "soft", "early"]
    soft = next(w for w in got if w["word"] == "soft")
    assert soft["end"] == pytest.approx(10.0 + 5.8 - 0.1) and soft["start"] == pytest.approx(10.0 + 5.633 - 0.1)
    early = next(w for w in got if w["word"] == "early")
    assert early["start"] == pytest.approx(10.0)  # clipped to the shot's in point
    assert "and" not in [w["word"] for w in got]
    assert D.shot_words(words([("half", 5.7, 5.95)]), 0.0, 5.8, 0.0) == []  # mostly outside: dropped


def test_cache_rename_retries_on_permission_error(monkeypatch, tmp_path):
    import os

    from luigi.edit import contract

    real, calls = os.replace, {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(contract.os, "replace", flaky)
    monkeypatch.setattr(contract.time, "sleep", lambda s: None)
    src = clip(tmp_path / "v.mp4", 1.0)
    r = run("probe", {"src": src}, {}, cache_root=tmp_path / "cache")
    assert calls["n"] == 3 and Path(r.files["probe"]).is_file()

    def denied(a, b):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(contract.os, "replace", denied)
    with pytest.raises(PermissionError):
        run("probe", {"src": src}, {}, cache_root=tmp_path / "cache2")
    assert not list((tmp_path / "cache2" / "edit" / "probe").glob(".*partial*"))  # the half result is cleaned up


def test_subject_matte_is_read_interpolated(tmp_path):
    from luigi.edit.caps import colour as C

    n, w, h = 4, 32, 32
    with Writer(tmp_path / "m.mp4", w, h, 2, kind="gray") as wr:
        for i in range(n):
            wr.write(np.full((h, w, 3), [0, 85, 170, 255][i], np.uint8))
    rd = C.MaskReader({"path": tmp_path / "m.mp4", "offset": 1.0, "fps": 2.0}, 16, 16)
    try:
        vals = [float(rd.at(t).mean()) for t in (1.0, 1.25, 1.5, 2.25, 3.0, 9.0)]
    finally:
        rd.close()
    assert vals[0] == pytest.approx(0.0, abs=0.03) and vals[1] == pytest.approx(1 / 6, abs=0.03) and vals[2] == pytest.approx(1 / 3, abs=0.03)
    assert vals[3] == pytest.approx(5 / 6, abs=0.03) and vals[4] == pytest.approx(1.0, abs=0.03) and vals[5] == pytest.approx(1.0, abs=0.03)
    p = get("colour").validate({})
    assert p["matte_fps"] == 12 and p["matte_scale"] == 0.5
    with pytest.raises(CapabilityError, match="matte_fps"):
        get("colour").validate({"matte_fps": 0})


def test_deliver_renders_only_9x16_unless_asked():
    from luigi.edit.caps.deliver import Deliver

    assert Deliver.defaults["aspects"] == ["9:16"]  # other aspect ratios only when asked (Ravindra, 27 Nov 2026)
