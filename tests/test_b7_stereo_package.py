"""B7: an audio file that is not two-channel reaches the Premiere package as a two-channel copy (live probe of 14 Dec
2026: Premiere plays a one-channel file placed by FCP7 XML on the left only). The original stays as given."""
from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest
from test_edit_p5 import clip, speechy, words  # noqa: I001  (a sibling test module: pytest puts tests/ on the path)

from luigi.edit import run
from luigi.export import fcp7 as X
from luigi.export import handoff as HO

MAC = {"app_version": "27.0.1", "build": "7", "os_name": "mac"}
NO_APPS = {"premiere": [], "aftereffects": []}


def _music(path: Path, channels: int, secs: float = 4.0, sr: int = 44100) -> Path:
    t = np.arange(int(secs * sr)) / sr
    x = np.stack([0.2 * np.sin(2 * np.pi * (220 + 110 * c) * t) for c in range(channels)], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def _deliver(d: Path, channels: int) -> dict:
    src = d / "src"
    src.mkdir()
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    m = _music(src / f"bed_{channels}ch.wav", channels)
    edl = d / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}], "cutaways": []}))
    tr = d / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr, "music": m},
            {"name": "t", "aspects": ["9:16"], "sound": {"music_licence": "luigi/synth-music", "sfx": {"events": [{"at": 0.4, "kind": "hit"}]}},
             "handoff": {"project_id": "prj_TEST", "revision": 1}}, cache_root=d / "cache")
    return {"pkg": Path(r.files["package"]), "music": m}


@pytest.fixture(scope="module")
def mono(tmp_path_factory):
    return _deliver(tmp_path_factory.mktemp("mono"), 1)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _wav(p: Path) -> tuple:
    with wave.open(str(p)) as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes(), w.readframes(w.getnframes())


def _as_rendered(src: Path, copy: Path) -> None:
    """The copy is, sample for sample, what Luigi's render hears from the original (synth.decode: ffmpeg -ac 2 to float)."""
    from luigi.edit import synth as S
    from luigi.export import mediainfo as MI

    i = MI.info(copy)
    assert (HO.audio_channels(copy), i["acodec"], i["sample_rate"], i.get("audio_streams"), i.get("has_video", False)) == (2, "pcm_f32le", 44100, 1, False)
    heard, copied = S.decode(src, sr=44100), S.decode(copy, sr=44100)
    assert len(heard) == len(copied) and np.array_equal(heard, copied)


def test_a_one_channel_music_source_gets_a_two_channel_copy_the_xml_places(mono):
    pkg = mono["pkg"]
    orig, copy = pkg / "music" / "bed_1ch.wav", pkg / "music" / "derived" / "bed_1ch_2ch.wav"
    assert _sha(orig) == _sha(mono["music"]) and _wav(orig)[0] == 1  # the original, as given
    _as_rendered(orig, copy)  # on both sides, 3 dB down each, as the render (and so the master) has it
    n0, _w, _r, f0, b0 = _wav(orig)
    from luigi.edit import synth as S

    c = S.decode(copy, sr=44100)
    a = np.frombuffer(b0, "<i2") / 32768.0
    assert len(c) == f0 and np.array_equal(c[:, 0], c[:, 1]) and np.allclose(c[:, 0], a / np.sqrt(2), atol=1e-6)
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    x = X.read((pkg / next(v["originals"] for s in doc["sequences"] for v in s["xml"].values())).read_text(encoding="utf-8"))
    src_clip = next(c for c in x["clips"] if c["name"].startswith("music source"))
    assert X.url_path(src_clip["pathurl"]).endswith("/music/derived/bed_1ch_2ch.wav") and src_clip["channels"] == ["1", "2"]
    assert not any(X.url_path(c["pathurl"]).endswith("/music/bed_1ch.wav") for c in x["clips"])
    rec = doc["recipes"]["audio:music/derived/bed_1ch_2ch.wav"]
    assert HO.recipe_ok(rec) and rec["inputs"]["src"]["sha256"] == _sha(orig) and rec["params"]["how"] == "ffmpeg -ac 2 to 32-bit float, as Luigi's render reads the file" and rec["params"]["why"] == "1 channel"
    assert next(f for f in doc["files"] if f["path"] == "music/derived/bed_1ch_2ch.wav")["sha256"] == _sha(copy)  # verify covers it
    el = next(e for e in doc["elements"] if e["kind"] == "music_source")
    assert el["relies_on"] == ["xml.import", "xml.audio.stereo.writer"] and el["src"]["file"] == "music/derived/bed_1ch_2ch.wav"
    # every audio file the XML places is two-channel: the SFX clips are made two-channel by Luigi whatever they came from
    assert all(HO.audio_channels(pkg / m) == 2 for m in HO.audio_media(x, X.url_path(x["clips"][0]["pathurl"]).split("/originals/")[0]
                                                                         if "/originals/" in x["clips"][0]["pathurl"] else str(pkg.resolve()), pkg))
    assert any(m.startswith("stems/") and "_sfx_" in m for m in HO.audio_media(x, str(pkg.resolve()), pkg))


def test_the_package_with_a_copy_verifies_and_passes_preflight_on_the_recorded_table(mono):
    rep = HO.verify(mono["pkg"])
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    r = HO.preflight(mono["pkg"], **MAC, apps=NO_APPS)
    assert r["ok"] and r["fallback"] == [], [c for c in r["checks"] if not c["ok"]]


def test_verify_fails_an_xml_that_places_a_one_channel_file(mono, tmp_path):
    import shutil

    pkg = Path(shutil.copytree(mono["pkg"], tmp_path / "pkg"))
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rel = next(v["originals"] for s in doc["sequences"] for v in s["xml"].values())
    p = pkg / rel
    p.write_text(p.read_text(encoding="utf-8").replace("music/derived/bed_1ch_2ch.wav", "music/bed_1ch.wav"), encoding="utf-8")
    c = next(c for c in HO.verify(pkg, deep=False)["checks"] if c["check"] == f"xml {rel}: every audio file it places is two-channel")
    assert not c["ok"] and "music/bed_1ch.wav" in c["detail"] and "left only" in c["detail"]


def test_a_two_channel_music_source_is_placed_as_it_is(tmp_path):
    made = _deliver(tmp_path, 2)
    pkg = made["pkg"]
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    assert not (pkg / "music" / "derived").exists() and not any(k.startswith("audio:") for k in doc["recipes"])
    el = next(e for e in doc["elements"] if e["kind"] == "music_source")
    assert el["src"]["file"] == "music/bed_2ch.wav" and el["relies_on"] == ["xml.import", "xml.audio.stereo.writer"]


def test_audio_channels_walks_the_wav_chunks(tmp_path):
    p = _music(tmp_path / "plain.wav", 1, secs=0.1)
    raw = p.read_bytes()
    fmt = raw.index(b"fmt ")
    junk = b"JUNK" + (24).to_bytes(4, "little") + b"fmt \x10\x00\x00\x00\x01\x00\x06\x00" + bytes(12)  # a decoy "fmt " saying 6 channels
    body = raw[12:fmt] + junk + raw[fmt:]
    q = tmp_path / "decoy.wav"
    q.write_bytes(b"RIFF" + (len(body) + 4).to_bytes(4, "little") + b"WAVE" + body)
    assert HO.audio_channels(p) == 1 and HO.audio_channels(q) == 1
    assert HO.audio_channels(tmp_path / "none.wav") is None
    (tmp_path / "cut.wav").write_bytes(raw[:fmt])
    assert HO.audio_channels(tmp_path / "cut.wav") is None


@pytest.mark.slow
def test_music_with_other_streams_is_copied_from_the_sound_the_render_reads(tmp_path):
    """A music file with a picture and two sound streams (one channel, then two): which sound Premiere would take is
    Premiere's, which the render takes is ffmpeg's; the copy is made from ffmpeg's pick, so the timeline's music is
    the master's whichever stream that is."""
    from luigi.media import ffmpeg as F
    from luigi.safety import media_arg

    d = tmp_path / "m"
    d.mkdir()
    one, two = _music(d / "a.wav", 1), _music(d / "b.wav", 2)
    mov = d / "song.mov"
    F.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=4", "-i", media_arg(one), "-i", media_arg(two),
           "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "mjpeg", "-c:a", "pcm_s16le", "-shortest", media_arg(mov)])
    from luigi.export import e1 as E1
    from luigi.export import mediainfo as MI

    assert E1.needs_two_channel(MI.info(mov)) == "1 channel"  # the first stream is the one-channel one
    i = MI.info(two)
    assert E1.needs_two_channel(i) is None and E1.needs_two_channel({**i, "audio_streams": 2}) == "2 sound streams"
    assert E1.needs_two_channel({**i, "has_video": True}) == "a picture beside its sound"
    copy = d / "copy.wav"
    E1.two_channel(mov, copy, MI.info(mov))
    _as_rendered(mov, copy)


@pytest.mark.slow
def test_more_than_two_channels_are_mixed_down_as_the_render_reads_them(tmp_path):

    made = _deliver(tmp_path, 4)
    pkg = made["pkg"]
    copy = pkg / "music" / "derived" / "bed_4ch_2ch.wav"
    assert _wav(pkg / "music" / "bed_4ch.wav")[0] == 4
    _as_rendered(made["music"], copy)
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    assert doc["recipes"]["audio:music/derived/bed_4ch_2ch.wav"]["params"]["why"] == "4 channels"
    assert HO.verify(pkg)["ok"]
