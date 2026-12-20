"""P1 of the editing engine: ingest and analysis (transcript, shots, beats, faces and skin, flow, saliency, tags, analyse).

Unit tests run everywhere without models (the workers' pure functions import only numpy). `-m golden` needs the golden
clips; `LUIGI_ML=1 -m ml` runs the models in the ML environment.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import CapabilityError, Result, golden, run
from luigi.edit import backends as B
from luigi.edit import workers as W
from luigi.edit.caps import analyse as AN
from luigi.edit.caps import beats as BT
from luigi.edit.caps import flow as FL
from luigi.edit.caps import ingest as IN
from luigi.edit.caps import saliency as SA
from luigi.edit.caps import shots as SH
from luigi.edit.caps import tags as TG
from luigi.edit.ml import faces_yunet as FY
from luigi.edit.ml import transcript_whisper as TW
from luigi.edit.registry import all_caps, get
from luigi.media import ffmpeg

P1 = ("ingest", "transcript", "shots", "beats", "faces", "flow", "saliency", "tags", "analyse")


def ml_on():
    return os.environ.get("LUIGI_ML") == "1"


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def make_clip(path: Path, setparams: str = "", pix: str = "yuv420p", audio: bool = True, dur: float = 1.0, src: str = "testsrc2") -> Path:
    args = ["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{src}=size=360x640:rate=25:duration={dur}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
    if setparams:
        args += ["-vf", f"setparams={setparams}"]
    args += ["-c:v", "libx264", "-pix_fmt", pix]
    if audio:
        args += ["-c:a", "aac", "-shortest"]
    ffmpeg.run(args + [str(path)])
    return path


# ---------------------------------------------------------------- registry and licences
def test_p1_capabilities_registered_with_cuda_and_mps():
    caps = all_caps()
    for name in P1:
        assert name in caps, name
    for name in P1[1:]:
        names = [b.name for b in caps[name].backends]
        assert "local-cuda" in names and "local-mps" in names, name


def test_analyse_models_cover_every_part():
    cap = get("analyse")
    ms = cap.models(B.LOCAL_MPS, cap.validate({}))
    for m in ("openai/whisper-large-v3-turbo", "facebook/wav2vec2-base-960h", "soCzech/TransNetV2", "CPJKU/beat_this", "opencv/face_detection_yunet",
              "torchvision/raft_large_C_T_V2", "Qwen/Qwen3-VL-2B-Instruct", "luigi/saliency-fusion"):
        assert m in ms
    assert cap.models(B.LOCAL_MPS, cap.validate({"parts": ["shots"]})) == ["ffmpeg", "soCzech/TransNetV2"]
    for bad in ({"parts": []}, {"parts": ["colour"]}, {"params": {"colour": {}}}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


def test_noncommercial_vlm_is_blocked_in_client_mode():
    from luigi.edit import LicenceBlocked, licences

    with pytest.raises(LicenceBlocked):
        licences.check(["Qwen/Qwen2.5-VL-3B-Instruct"], "client")
    with pytest.raises(LicenceBlocked):
        licences.check(["pyannote/speaker-diarization-3.1"], "client")


# ---------------------------------------------------------------- ingest: transform choice and colour maths
@pytest.mark.parametrize("info,want", [
    ({"transfer": "arib-std-b67", "primaries": "bt2020", "range": "tv"}, "hlg"),
    ({"transfer": "smpte2084", "primaries": "bt2020", "range": "tv"}, "pq"),
    ({"transfer": "unknown", "primaries": "bt2020", "range": "tv"}, "apple_log"),
    ({"transfer": "bt709", "primaries": "bt709", "range": "pc", "pix_fmt": "yuvj420p"}, "range"),
    ({"transfer": "bt709", "primaries": "bt709", "range": "tv"}, "none"),
    ({"range": "tv"}, "none"),
    ({"transfer": "bt2020-10", "primaries": "bt2020", "range": "tv"}, "none"),
])
def test_choose_transform(info, want):
    assert IN.choose_transform(info)[0] == want
    assert IN.choose_transform(info, "range") == ("range", "asked for")


def test_apple_log_curve():
    r = np.array([-0.05, 0.0, 0.005, 0.01, 0.18, 1.0, 8.0])
    p = IN.linear_to_apple_log(r)
    assert np.all(np.diff(p) > 0)
    assert abs(float(IN.linear_to_apple_log(np.array([0.18]))[0]) - 0.4883) < 0.002  # 18% grey per Apple's curve
    assert np.allclose(IN.apple_log_to_linear(p), r, atol=1e-6)


def test_tone_map_and_lut(tmp_path):
    assert abs(float(IN.tone_map(np.array([0.18]))[0]) - 0.20) < 1e-3
    assert np.all(np.diff(IN.tone_map(np.linspace(0, 20, 50))) >= 0) and IN.tone_map(np.array([100.0]))[0] <= 1.0
    lut = IN.apple_log_lut(tmp_path / "x.cube", size=9)
    lines = lut.read_text().splitlines()
    assert "LUT_3D_SIZE 9" in lines and len([ln for ln in lines if ln[:1].isdigit()]) == 9 ** 3
    grey = IN.linear_to_apple_log(np.array([0.18]))[0]
    out = IN.bt709_oetf(IN.tone_map(IN.apple_log_to_linear(np.array([grey]))))[0]
    assert 0.35 < out < 0.5


def test_filter_path_escapes_windows_paths(tmp_path):
    w = IN.filter_path(Path("C:\\Users\\x.cube"))
    assert "C\\:/Users/x.cube'" in w and w.startswith("'") and "\\U" not in w
    # a real file through ffmpeg: quote and colon survive both parsing levels (Windows forbids ':' in a folder name,
    # but there the drive letter, C:, already puts a colon in the path)
    odd = tmp_path / ("it's a dir" if os.name == "nt" else "it's a:dir")
    odd.mkdir()
    lut = IN.apple_log_lut(odd / "x.cube", size=5)
    src = make_clip(tmp_path / "s.mp4", audio=False, dur=0.2)
    ffmpeg.run(["-y", "-loglevel", "error", "-i", str(src), "-vf", f"format=rgb48le,lut3d=file={IN.filter_path(lut)}", "-f", "null", "-"])


def test_proxy_size_respects_rotation():
    assert IN.proxy_size({"width": 3840, "height": 2160, "rotation": -90}, 1920) == (1080, 1920)
    assert IN.proxy_size({"width": 1080, "height": 1920}, 3840) == (1080, 1920)
    with pytest.raises(CapabilityError):
        IN.proxy_size({}, 1920)


def test_ingest_params():
    cap = get("ingest")
    for bad in ({"transform": "aces"}, {"frames_fps": 0}, {"proxy_long": 10}, {"proxy_crf": 60}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


# ---------------------------------------------------------------- ingest: real ffmpeg runs (no models)
def test_ingest_full_range_clip_lands_in_tv_range(tmp_path, cache):
    src = make_clip(tmp_path / "full.mp4", "color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=pc", pix="yuvj420p")
    r = run("ingest", {"src": src}, cache_root=cache)
    m = r.metrics
    assert m["transform"] == "range" and m["source_range"] == "pc" and m["tv_legal"] and r.qc["ok"]
    assert m["levels"]["ymin_min"] >= 14 and m["levels"]["ymax_max"] <= 237
    assert m["frames"] == 10 and m["has_audio"] and r.files["audio16k"].is_file() and r.files["audio22k"].is_file()
    meta = json.loads(r.files["ingest"].read_text())
    assert meta["times"][:3] == [0.0, 0.1, 0.2] and len(meta["frames"]) == 10
    assert Image.open(r.files["frames"] / meta["frames"][0]).size == (360, 640)
    from luigi.edit.caps.probe import read

    p = read(r.files["proxy"])
    assert p["range"] == "tv" and p["primaries"] == "bt709" and p["transfer"] == "bt709"


def test_ingest_tv_clip_without_audio(tmp_path, cache):
    src = make_clip(tmp_path / "tv.mp4", audio=False)
    r = run("ingest", {"src": src}, {"frames_fps": 5, "frames_long": 320}, cache_root=cache)
    assert r.metrics["transform"] == "none" and not r.metrics["has_audio"] and "audio16k" not in r.files
    assert Image.open(next(Path(r.files["frames"]).glob("*.jpg"))).size == (180, 320) and r.metrics["frames"] == 5


@pytest.mark.parametrize("name,sp", [("hlg", "color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc:range=tv"),
                                     ("pq", "color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv"),
                                     ("apple_log", "color_primaries=bt2020:colorspace=bt2020nc:range=tv")])
def test_ingest_hdr_and_log_paths(tmp_path, cache, name, sp):
    if name in ("hlg", "pq") and not IN.has_filter("zscale"):
        pytest.skip("this ffmpeg build has no zscale")
    src = make_clip(tmp_path / f"{name}.mov", sp, pix="yuv420p10le", audio=False)
    r = run("ingest", {"src": src}, cache_root=cache)
    assert r.metrics["transform"] == name and r.metrics["tv_legal"], r.metrics["levels"]
    assert 60 < r.metrics["levels"]["yavg_mean"] < 200, r.metrics["levels"]
    if name == "apple_log":
        assert r.files["lut"].is_file() and any("Apple Log" in n for n in r.qc["notes"])


def test_ingest_is_shared_through_the_cache(tmp_path, cache):
    src = make_clip(tmp_path / "c.mp4", audio=False)
    work = cache / "edit" / "shots" / ".abc.partial-1"
    work.mkdir(parents=True)
    assert W.cache_root_of(work) == cache
    a = W.ingested(src, work)
    b = run("ingest", {"src": src}, cache_root=cache)
    assert b.cached and a.key == b.key
    frames, times = W.frame_list(b)
    assert len(frames) == len(times) == 10 and frames[0].is_file()
    assert W.rel(frames[0], work) == str(frames[0].resolve())
    assert W.rel(work / "x.npy", work) == "x.npy"


# ---------------------------------------------------------------- worker plumbing
def test_worker_call_runs_a_script_and_reads_stats(tmp_path, monkeypatch):
    mldir = tmp_path / "ml"
    mldir.mkdir()
    (mldir / "echo.py").write_text(
        "import json, os, sys\n"
        "job = json.load(open(sys.argv[1]))\n"
        "base = os.path.dirname(sys.argv[1])\n"
        "json.dump({'offline': os.environ.get('HF_HUB_OFFLINE', ''), 'n': job['n']}, open(os.path.join(base, job['stats']), 'w'))\n")
    (mldir / "boom.py").write_text("import sys\nsys.stderr.write('bad things\\n')\nsys.exit(3)\n")
    monkeypatch.setattr(W, "ML_DIR", mldir)
    monkeypatch.setattr(W.devices, "ml_python", lambda: Path(sys.executable))
    work = tmp_path / "w"
    work.mkdir()
    st = W.call("t", "echo.py", {"n": 7}, work, {})
    assert st == {"offline": "1", "n": 7} and (work / "worker.log").is_file() and json.loads((work / "job.json").read_text())["stats"] == "stats.json"
    st = W.call("t", "echo.py", {"n": 1}, work, {"some/model": "deadbeef"})
    assert st["offline"] == os.environ.get("HF_HUB_OFFLINE", "")  # weights not on disk: the network stays allowed
    with pytest.raises(CapabilityError, match="bad things"):
        W.call("t", "boom.py", {}, work, {})
    monkeypatch.setattr(W.devices, "ml_python", lambda: None)
    with pytest.raises(CapabilityError, match="no ML environment"):
        W.call("t", "echo.py", {}, work, {})


# ---------------------------------------------------------------- transcript: alignment maths
def test_ctc_align_finds_token_frames():
    T, C = 12, 5
    em = np.full((T, C), np.log(0.01))
    em[:, 0] = np.log(0.9)  # blank everywhere
    for t, tok in ((2, 3), (6, 1), (9, 4)):
        em[t] = np.log(0.01)
        em[t, tok] = np.log(0.95)
    frames, probs = TW.ctc_align(em, [3, 1, 4])
    assert frames == [2, 6, 9] and np.all(probs > 0.9)
    assert TW.ctc_align(em[:2], [3, 1, 4]) is None and TW.ctc_align(em, []) is None


def test_word_tokens_and_align_words():
    vocab = {"<pad>": 0, "|": 1, "A": 2, "B": 3, "C": 4, "'": 5}
    ids, spans = TW.word_tokens(["ab", "50%", "c'"], vocab)
    assert ids == [2, 3, 1, 4, 5] and spans == [(0, 2), None, (3, 5)]
    em = np.full((20, 6), np.log(0.02))
    em[:, 0] = np.log(0.9)
    for t, tok in ((2, 2), (3, 3), (5, 1), (10, 4), (11, 5)):
        em[t] = np.log(0.01)
        em[t, tok] = np.log(0.95)
    out = TW.align_words(["ab", "50%", "c'"], em, vocab, offset_s=1.0, frame_s=0.02)
    assert out[1] is None and out[0][:2] == (1.04, 1.08) and out[2][:2] == (1.2, 1.24) and out[0][2] > 0.9


def test_fill_gaps_and_segments():
    words = [{"word": "a", "start": 0.0, "end": 0.2, "aligned": True}, {"word": "50%", "start": 0.1, "end": 0.9, "aligned": False},
             {"word": "b", "start": 0.5, "end": 0.7, "aligned": True}, {"word": "c", "start": 3.0, "end": 3.2, "aligned": True}]
    TW.fill_gaps(words)
    assert words[1]["start"] == 0.2 and words[1]["end"] == 0.5
    segs = TW.segments_of(words)
    assert len(segs) == 2 and segs[0]["text"] == "a 50% b" and segs[1]["start"] == 3.0


def test_voice_activity():
    sr = 16000
    assert TW.voice_activity(np.zeros(sr, np.float32), sr)[0] == 0.0
    tone = (0.1 * np.sin(np.linspace(0, 2000, sr))).astype(np.float32)
    share, p95 = TW.voice_activity(tone, sr)
    assert share > 0.95 and -30 < p95 < -15


def test_transcript_without_audio_skips_the_model(tmp_path, cache, monkeypatch):
    src = make_clip(tmp_path / "mute.mp4", audio=False)
    monkeypatch.setattr(B, "available", lambda b: (True, "test"))
    r = run("transcript", {"src": src}, backend="local-cpu", cache_root=cache)
    assert r.metrics["words"] == 0 and r.qc["notes"] == ["no audio track"]
    r = run("beats", {"src": src}, backend="local-cpu", cache_root=cache)
    assert r.metrics["beats"] == 0 and not r.metrics["music"]


# ---------------------------------------------------------------- shots, beats, flow helpers
def test_to_shots():
    single = np.zeros(100)
    many = np.zeros(100)
    single[[30, 31, 32]] = [0.6, 0.9, 0.7]
    single[34] = 0.8  # too close to 31: merged
    single[70] = 0.55
    many[50:56] = 0.8
    d = SH.to_shots(single, many, fps=25.0)
    assert [c["frame"] for c in d["cuts"]] == [31, 70]
    assert [(s["start"], s["end"]) for s in d["shots"]] == [(0, 30), (31, 69), (70, 99)]
    assert d["shots"][1]["start_s"] == 1.24 and d["transitions"] == [[50, 55]]
    one = SH.to_shots(np.zeros(10), np.zeros(10), 30.0)
    assert one["cuts"] == [] and len(one["shots"]) == 1


def test_thumbs_shape(tmp_path):
    src = make_clip(tmp_path / "t.mp4", audio=False)
    a = SH.thumbs(src)
    assert a.shape == (25, 27, 48, 3) and a.dtype == np.uint8


def test_tempo():
    beats = list(np.arange(0, 8, 0.5))
    downs = list(np.arange(0, 8, 2.0))
    t = BT.tempo(beats, downs)
    assert t["bpm"] == 120.0 and t["beats_per_bar"] == 4 and t["music"] and t["interval_cv"] < 0.01
    assert not BT.tempo([0.1, 0.9], [])["music"]
    jitter = BT.tempo(list(np.cumsum(np.random.default_rng(0).uniform(0.1, 1.5, 20))), [])
    assert not jitter["music"]


def test_flow_sizes_and_frames(tmp_path):
    assert FL.analysis_size(1080, 1920, 512) == (288, 512)
    w, h = FL.analysis_size(1920, 1080, 500)
    assert w % 8 == 0 and h % 8 == 0
    src = make_clip(tmp_path / "f.mp4", audio=False)
    fr = FL.frames_rgb(src, 64, 112, fps=10)
    assert fr.shape == (10, 112, 64, 3)
    for bad in ({"long": 10}, {"fps": -1}, {"iters": 0}, {"field_scale": 2}):
        with pytest.raises(CapabilityError):
            get("flow").validate(bad)


# ---------------------------------------------------------------- faces and skin (numpy part of the worker)
def test_skin_model_follows_the_face():
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[:] = (40, 90, 160)  # blue background
    rgb[10:50, 10:50] = (205, 150, 125)  # a skin-toned square
    face = {"box": [10, 10, 40, 40], "landmarks": [[20, 20], [40, 20], [30, 30], [22, 42], [38, 42]]}
    samples = FY.cheek_samples(rgb, face)
    assert len(samples) > 20
    model = FY.skin_model(samples)
    m = FY.skin_mask(rgb, model)
    assert m[30, 30] and not m[2, 2] and 0.4 < m.mean() < 0.5
    prior = FY.skin_model(np.zeros((3, 2)))
    assert np.allclose(prior[0], FY.PRIOR_MEAN)
    blended = FY.skin_model(samples, prev=prior)
    assert not np.allclose(blended[0], model[0])


def test_faces_summary():
    from luigi.edit.caps.faces import summarise

    doc = {"frames": [{"faces": [{"box": [0.4, 0.1, 0.2, 0.1], "score": 0.9}], "skin": 0.1, "seeded": True},
                      {"faces": [], "skin": 0.0, "seeded": True}]}
    s = summarise(doc)
    assert s["face_frames"] == 1 and s["face_share"] == 0.5 and s["main_face_centre"] == [0.5, 0.15] and s["skin_seeded"]


# ---------------------------------------------------------------- saliency
def test_spectral_residual_finds_the_odd_one_out():
    g = np.random.default_rng(0).normal(120, 20, (36, 64))
    g[20:24, 40:44] = 255
    s = SA.spectral_residual(g)
    iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)
    assert 16 <= iy <= 28 and 36 <= ix <= 48 and s.max() == 1.0


def test_face_cue_wins_and_focus_lands_on_the_eyes():
    gw, gh = 36, 64
    faces = [{"box": [0.5, 0.1, 0.3, 0.2], "score": 0.95}]
    cues = {"faces": SA.face_map(faces, gw, gh), "motion": None, "contrast": np.zeros((gh, gw)), "centre": SA.centre_map(gw, gh)}
    s, lead = SA.fuse(cues)
    x, y, conf = SA.focus(s)
    assert lead == "faces" and abs(x - 0.65) < 0.06 and abs(y - 0.18) < 0.06 and conf > 0.5
    assert SA.face_map([], gw, gh) is None


def test_motion_cue_ignores_camera_moves():
    mag = np.full((20, 10), 3.0)
    assert SA.motion_map(mag, np.array([3.0, 0.0]), 10, 20) is None  # everything moves with the camera
    mag[5:8, 2:4] = 9.0
    m = SA.motion_map(mag, np.array([3.0, 0.0]), 10, 20)
    assert m is not None and m[6, 3] == 1.0


def test_smooth_resets_at_cuts():
    pts = [(0.0, 0.0), (1.0, 1.0), (1.0, 1.0), (0.0, 0.0)]
    out = SA.smooth(pts, resets={3}, alpha=0.5)
    assert out[1] == (0.5, 0.5) and out[2] == (0.75, 0.75) and out[3] == (0.0, 0.0)


def test_saliency_params():
    cap = get("saliency")
    with pytest.raises(CapabilityError):
        cap.validate({"cues": ["gaze"]})
    assert "torchvision/raft_large_C_T_V2" not in cap.models(B.LOCAL_MPS, cap.validate({"cues": ["faces", "contrast"]}))


# ---------------------------------------------------------------- tags
def test_tags_parse():
    raw = '```json\n{"summary": "A woman holds a bottle.", "tags": "Hair Product, woman, closet, woman", "shot_type": "Close-up shot", ' \
          '"camera": "handheld", "people": "1", "text_on_screen": 0}\n```'
    d = TG.parse(raw)
    assert d["tags"] == ["hair product", "woman", "closet"] and d["shot_type"] == "close-up" and d["people"] == 1
    assert d["text_on_screen"] is False and d["subjects"] == [] and d["summary"] == "A woman holds a bottle."
    assert TG.parse("no json here") is None and TG.parse("{broken") is None
    assert "Qwen/Qwen3-VL-2B-Instruct" in get("tags").models(B.LOCAL_MPS, get("tags").validate({}))
    with pytest.raises(CapabilityError):
        get("tags").validate({"model": "qwen2.5-vl-3b"})


# ---------------------------------------------------------------- analyse: merge and timeline
def _fake(tmp_path, name, files, metrics=None):
    paths = {}
    for k, v in files.items():
        p = tmp_path / f"{name}_{k}.json"
        p.write_text(json.dumps(v))
        paths[k] = p
    return Result(capability=name, key="k", backend="local-cpu", models=[], licence="", files=paths, metrics=metrics or {})


def test_merge_and_timeline(tmp_path):
    frames = []
    for i in range(10):
        p = tmp_path / f"f{i}.jpg"
        Image.new("RGB", (36, 64), (i * 20, 100, 100)).save(p)
        frames.append(p)
    times = [i * 0.1 for i in range(10)]
    res = {
        "shots": _fake(tmp_path, "shots", {"shots": {"cuts": [{"frame": 12, "time": 0.48, "p": 0.9}], "fps": 25.0, "transitions": [],
                                                     "shots": [{"start": 0, "end": 11, "start_s": 0.0, "end_s": 0.48}, {"start": 12, "end": 24, "start_s": 0.48, "end_s": 1.0}]}}),
        "beats": _fake(tmp_path, "beats", {"beats": {"beats": [0.1, 0.6], "downbeats": [0.1], "bpm": 120.0, "music": True}}),
        "transcript": _fake(tmp_path, "transcript", {"transcript": {"language": "en", "speech": True, "aligned": True, "text": "hi there",
                                                                    "words": [{"word": "hi", "start": 0.1, "end": 0.3, "aligned": True},
                                                                              {"word": "there", "start": 0.4, "end": 0.7, "aligned": False}], "segments": []}}),
        "faces": _fake(tmp_path, "faces", {"faces": {"frames": [{"t": 0.0, "faces": [{"box": [0.1, 0.1, 0.2, 0.1]}], "skin": 0.1}]}},
                       {"face_share": 1.0, "device": "cpu"}),
        "flow": _fake(tmp_path, "flow", {"summary": {"fps": 25.0, "size": [64, 112], "times": [0.02, 0.06, 0.1], "mean": [0.1, 2.0, 0.3],
                                                     "residual": [0.1, 1.0, 0.2], "camera": [[0, 0]] * 3}},
                      {"motion_mean": 0.1, "motion_peak": 0.5, "camera_share": 0.2}),
        "saliency": _fake(tmp_path, "saliency", {"saliency": {"frames": [{"t": t, "x": 0.5, "y": 0.3, "confidence": 0.7, "lead": "faces"} for t in times]}},
                          {"travel_per_s": 0.0, "confidence_mean": 0.7, "lead_share": {"faces": 1.0}}),
        "tags": _fake(tmp_path, "tags", {"tags": {"summary": "s", "tags": ["a"], "shot_type": "close-up"}}),
    }
    doc = AN.merge({"name": "c.mp4", "duration": 1.0}, res)
    assert doc["shots"]["cuts"][0]["time"] == 0.48 and doc["beats"]["bpm"] == 120.0 and doc["transcript"]["text"] == "hi there"
    assert doc["faces"]["main_face"][0]["count"] == 1 and doc["flow"]["motion_peak"] == 0.5 and len(doc["saliency"]["points"]) == 10
    assert doc["tags"]["tags"] == ["a"] and "shots" in doc["files"]
    out = AN.timeline(doc, frames, times, tmp_path / "t.png", width=600)
    im = Image.open(out)
    assert im.width == 600 and im.height > 200
    only = AN.timeline(AN.merge({"name": "c", "duration": 1.0}, {}), frames, times, tmp_path / "t2.png", width=400)
    assert only.is_file()


# ---------------------------------------------------------------- golden clips (no models)
@pytest.mark.golden
def test_golden_mixed_phone_pair_lands_in_the_same_range(cache):
    ava, bea = golden.path("ava_hair_bottle"), golden.path("bea_closet_bottle")
    if ava is None or bea is None:
        pytest.skip("golden clips not fetched (luigi edit golden fetch)")
    a = run("ingest", {"src": ava}, cache_root=cache)
    b = run("ingest", {"src": bea}, cache_root=cache)
    assert a.metrics["transform"] == "range" and a.metrics["source_range"] == "pc"
    assert b.metrics["transform"] == "none" and b.metrics["source_range"] == "tv"
    for r in (a, b):
        lv = r.metrics["levels"]
        assert r.metrics["tv_legal"] and 12 <= lv["ymin_min"] and lv["ymax_max"] <= 240 and r.metrics["frames"] == 50


@pytest.mark.golden
@pytest.mark.parametrize("cid", ["pump_macro", "application_split", "ai_kling_s3"])
def test_golden_ingest(cid, cache):
    p = golden.path(cid)
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("ingest", {"src": p}, cache_root=cache)
    assert r.metrics["tv_legal"] and r.metrics["proxy_size"] == [1080, 1920] and Path(r.files["proxy"]).is_file()


# ---------------------------------------------------------------- models (LUIGI_ML=1)
@pytest.mark.ml
def test_beats_on_a_click_track(tmp_path, cache):
    if not ml_on():
        pytest.skip("set LUIGI_ML=1 to run models")
    src = tmp_path / "clicks.mp4"
    click = "aevalsrc='0.8*sin(2*PI*1500*t)*exp(-60*mod(t,0.5))*(1+0.6*lt(mod(t,2),0.5))':s=44100:d=8"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=180x320:rate=25:duration=8", "-f", "lavfi", "-i", click,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)])
    r = run("beats", {"src": src}, cache_root=cache)
    assert r.metrics["music"] and abs(r.metrics["bpm"] - 120) < 4 and r.metrics["beats"] >= 12


@pytest.mark.ml
def test_flow_sees_a_pan(tmp_path, cache):
    if not ml_on():
        pytest.skip("set LUIGI_ML=1 to run models")
    src = make_clip(tmp_path / "pan.mp4", audio=False, dur=1.0, src="testsrc2")
    pan = tmp_path / "pan2.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", str(src), "-vf", "scale=720:1280,crop=360:640:'t*100':0", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(pan)])
    r = run("flow", {"src": pan}, {"long": 256}, cache_root=cache)
    z = np.load(r.files["flow"])
    assert z["flow"].shape[1] == 2 and r.metrics["pairs"] == 24
    assert r.metrics["camera_share"] > 0.8 and float(np.median(z["camera"][:, 0])) < -0.5  # the picture moves left


@pytest.mark.ml
@pytest.mark.golden
def test_analyse_on_golden_speech_clip(cache):
    if not ml_on():
        pytest.skip("set LUIGI_ML=1 to run models")
    p = golden.path("bea_closet_bottle")
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("analyse", {"src": p}, cache_root=cache)
    doc = json.loads(Path(r.files["analysis"]).read_text())
    assert not r.metrics["failed"] and r.metrics["words"] >= 10 and doc["transcript"]["language"] == "en" and doc["transcript"]["aligned"]
    assert r.metrics["face_share"] > 0.9 and len(doc["saliency"]["points"]) == 50 and doc["tags"]["tags"]
    assert r.metrics["cuts"] >= 1 and Path(r.files["timeline"]).is_file() and Path(r.files["saliency_strip"]).is_file()
    pts = doc["saliency"]["points"]
    assert np.mean([p["y"] for p in pts]) < 0.35  # the eye line, high in a vertical selfie frame


@pytest.mark.ml
@pytest.mark.golden
def test_analyse_on_golden_silent_clip(cache):
    if not ml_on():
        pytest.skip("set LUIGI_ML=1 to run models")
    p = golden.path("pump_macro")
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("analyse", {"src": p}, {"parts": ["transcript", "shots", "beats", "faces", "flow", "saliency"]}, cache_root=cache)
    assert not r.metrics["failed"] and r.metrics["words"] == 0 and r.metrics["bpm"] == 0.0 and r.metrics["shots"] >= 1


# ---------------------------------------------------------------- pinned weights
def test_fetch_weights_checks_hashes(tmp_path, monkeypatch):
    from luigi.edit import weights

    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "mlhome"))
    left = weights.missing()
    assert len(left) == 9 and "big-lama.pt" in left and "rife-v4.25-flownet.pkl" in left and "beat_this-final0.ckpt" in left and any(x.startswith("depth-anything/") for x in left)
    assert any(x.startswith("openai/whisper-large-v3-turbo@") for x in left)
    hf, ck = weights.plan()
    for m in hf:  # pretend the snapshots are there; only the checkpoints remain
        (tmp_path / "mlhome" / "hf_home" / "hub" / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["rev"]).mkdir(parents=True)

    def fake_download(url, out, **k):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"not the real weights")
        return Path(out)

    monkeypatch.setattr(weights.net, "download", fake_download)
    with pytest.raises(RuntimeError, match="sha256"):
        weights.fetch(log=lambda *_: None)
    assert not list((tmp_path / "mlhome" / "torch_home" / "hub" / "checkpoints").glob("*.pth"))
