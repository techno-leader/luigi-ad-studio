"""B7 PR 3 (B7.4): the music's ducking as Volume keyframes on the music file (opt in), made on the frame grid and
measured against the mix's own gain curve; the colour and sound records in the manifest; `luigi premiere compare`,
an export against the reference master with every limit from a data file; and the guarded live check, driven here by
a stand-in for the bridge."""
import datetime
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_edit_p5 import clip, speechy, words  # noqa: I001  (a sibling test module: pytest puts tests/ on the path)

from luigi.cli import main as cli
from luigi.edit import run
from luigi.edit import synth as S
from luigi.edit.caps import sound as SND
from luigi.edit.contract import CapabilityError
from luigi.export import fcp7 as X
from luigi.export import handoff as HO
from luigi.export import levelkeys as LK
from luigi.export.adobe import bridge as B
from luigi.export.adobe import compare as C
from luigi.export.adobe import jsx as J
from luigi.export.adobe import livecheck as LC
from luigi.export.adobe import probe as PR
from luigi.media import ffmpeg
from luigi.safety import media_arg

SR = 48000
STEP = SND.GAIN_STEP
MAC = {"app_version": "27.0.1", "build": "7", "os_name": "mac"}


def doc_of(p: Path) -> dict:
    return json.loads((p / "handoff.json").read_text(encoding="utf-8"))


def put(p: Path, doc: dict) -> None:
    (p / "handoff.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


def failed(r):
    return [c["check"] for c in r["checks"] if not c["ok"]]


# ---------------------------------------------------------------- key maths
def curve(dur=12.0, regions=((1.0, 3.2), (3.6, 5.0), (7.0, 9.5)), db=-6.0, attack=0.08, release=0.4, fade_in=0.25, fade_out=0.8, tail=0.0, level=0.3):
    """The music's gain as the sound capability makes it: level, fades, the duck, the end fade; one value per STEP."""
    n = int(dur * SR)
    env = np.ones(n, np.float32)
    fi, fo = int(fade_in * SR), int(fade_out * SR)
    if fi > 1:
        env[:fi] = np.linspace(0, 1, fi)
    if fo > 1:
        env[-fo:] *= np.linspace(1, 0, fo)
    g = level * env * SND.duck_gain(n, [list(r) for r in regions], db, attack, release)
    tf = int(tail * SR)
    if tf > 1:
        g[-tf:] *= np.linspace(1, 0, tf, dtype=np.float32) ** 1.5
    return g[::int(STEP * SR)]


def worst_points(keys, g, fps, rules):
    """Measured here, apart from the code under test: at every step of the curve, how many dB the keyed level (straight
    lines between keys on frames) is from the real one, both first raised to the floor. Returns the stretches over the
    tolerance as (seconds, ms, worst dB)."""
    t = np.arange(len(g)) * STEP
    kf, kg = zip(*keys, strict=True)
    keyed = np.interp(t, np.array(kf) / fps, kg)
    usual = float(np.median([v for v in g if v > 0]))
    half = int(round(rules["floor_window_ms"] / 2000 / STEP))
    err = []
    for i, (a, b) in enumerate(zip(keyed, g, strict=True)):  # the floor: under the usual level, or under the loudest nearby level when that is lower
        floor = min(usual, float(max(g[max(0, i - half): i + half + 1]))) * 10 ** (-rules["floor_below_music_db"] / 20)
        a, b = max(float(a), floor), max(float(b), floor)
        err.append(abs(20 * math.log10(a / b)) if a > 0 and b > 0 else (0.0 if a == b else 99.0))
    runs, i = [], 0
    while i < len(err):
        if err[i] <= rules["tolerance_db"] + 1e-6:
            i += 1
            continue
        j = i
        while j + 1 < len(err) and err[j + 1] > rules["tolerance_db"] + 1e-6:
            j += 1
        runs.append((t[i], (j - i + 1) * STEP * 1000, max(err[i:j + 1])))
        i = j + 1
    return runs


def holds(keys, g, fps, frames, rules):
    assert [f for f, _ in keys] == sorted({f for f, _ in keys}) and keys[0][0] == 0 and keys[-1][0] == frames
    assert all(isinstance(f, int) and 0 <= f <= frames for f, _ in keys)
    runs = worst_points(keys, g, fps, rules)
    assert all(ms <= rules["brief_ms"] + 1e-6 and db <= rules["brief_tolerance_db"] + 0.01 for _t, ms, db in runs), runs
    assert sum(ms for _t, ms, _db in runs) <= max(rules["brief_ms"], rules["brief_share"] * frames / fps * 1000) + 1e-6
    return runs


@pytest.mark.parametrize("fps", [24, 25, 30, 60])
def test_keys_on_frames_hold_the_tolerance_at_every_point(fps):
    r = LK.rules()
    g = curve()
    frames = int(12 * fps)
    f = LK.fit(g, STEP, fps, frames)
    assert f["ok"] and 6 <= len(f["keys"]) <= 80 and f["keys"][0] == (0, 0.0)  # the fade in starts from silence: the first key is 0
    runs = holds(f["keys"], g, fps, frames, r)
    assert len(runs) == len(f["brief"]) and f["worst_db"] == pytest.approx(max([db for *_x, db in runs] + [f["worst_db"]]), abs=0.02)
    # a short fade in and a 0.1 s end fade: within the rules, or refused; never over them silently
    for kw in ({"fade_in": 0.03}, {"fade_out": 0.0001, "tail": 0.1}):
        g2 = curve(**kw)
        f2 = LK.fit(g2, STEP, fps, frames)
        if f2["ok"]:
            holds(f2["keys"], g2, fps, frames, r)
        else:
            assert "faster than keys on frames can follow" in f2["why"]


@pytest.mark.parametrize("fps", [24, 25, 30, 60])
def test_a_duck_too_fast_for_frames_is_refused_not_approximated(fps):
    r = LK.rules()
    g = curve(regions=((1.0, 1.4), (1.5, 1.9), (2.0, 2.6), (5.0, 5.3), (5.4, 6.0)), db=-18.0, attack=0.01, release=0.1)
    frames = int(12 * fps)
    f = LK.fit(g, STEP, fps, frames)
    if fps <= 30:
        assert not f["ok"] and "faster than keys on frames can follow" in f["why"] and f["over"]
        assert worst_points(f["keys"], g, fps, r)  # and the measure here agrees: there is a stretch over the rules
        assert any(ms > r["brief_ms"] or db > r["brief_tolerance_db"] for _t, ms, db in worst_points(f["keys"], g, fps, r))
    if f["ok"]:
        holds(f["keys"], g, fps, frames, r)
    # an end fade shorter than a frame (the 25 ms no-click fade) cannot sit on frames either
    short = LK.fit(curve(fade_out=0.0001, tail=0.025), STEP, fps, frames)
    assert not short["ok"] and "faster than keys on frames can follow" in short["why"]


def test_key_rules_come_from_the_data_file(tmp_path):
    r = LK.rules()
    assert (r["tolerance_db"], r["floor_below_music_db"], r["floor_window_ms"], r["brief_ms"], r["brief_tolerance_db"], r["brief_share"]) == (0.5, 20.0, 500.0, 45.0, 3.0, 0.01)
    assert "—" not in LK.RULES.read_text()
    one = LK.fit(curve(fade_in=0.03), STEP, 30, 360)
    assert one["ok"] and len(one["brief"]) == 1
    assert LK.fit(curve(fade_in=0.03), STEP, 30, 360, {**r, "brief_share": 0.0})["ok"]  # the budget is never under one brief stretch
    g = curve()
    assert len(LK.fit(g, STEP, 30, 360, {**r, "tolerance_db": 0.1})["keys"]) > len(LK.fit(g, STEP, 30, 360)["keys"])
    assert not LK.fit(curve(fade_in=0.03), STEP, 24, 288, {**r, "brief_tolerance_db": 0.6})["ok"]  # the same keys, a stricter file
    for bad in ({**r, "schema": "x"}, {k: v for k, v in r.items() if k != "brief_ms"}, {**r, "tolerance_db": 0}, {**r, "fit_share": 2}, {**r, "brief_ms": True}, []):
        f = tmp_path / "bad.json"
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="level key rules"):
            LK.rules(f)


def test_the_brief_allowance_is_a_time_budget_that_grows_with_the_film():
    """Six 20 ms stretches 1 dB off: 120 ms in all. A 10 s film lets through 1% of itself (100 ms), a 20 s film 200 ms."""
    r = LK.rules()
    per = int(round(0.02 / STEP))

    def dips(secs):
        g = np.full(int(round(secs / STEP)) + 1, 0.3)
        for i in range(6):
            a = int(round((1.0 + i) / STEP))
            g[a:a + per] = 0.3 * 10 ** (-1 / 20)
        return g
    short = LK.measure([(0, 0.3), (300, 0.3)], dips(10), STEP, 30, 300, r)
    assert not short["ok"] and not short["over"] and "120 ms in all" in short["why"] and "up to 100 ms" in short["why"]
    assert LK.measure([(0, 0.3), (600, 0.3)], dips(20), STEP, 30, 600, r)["ok"]


@pytest.mark.parametrize("fps", [24, 25, 30, 60])
def test_a_deep_duck_that_is_held_is_judged_against_its_own_level(fps):
    """A -24 dB duck held for a second sits under a floor set from the music's usual level. The floor follows the
    level nearby, so the held level counts: the keys hold it within the tolerance, or there are no keys."""
    r = LK.rules()
    frames = int(12 * fps)
    for kw in ({"regions": ((2.0, 3.0),), "db": -24.0}, {"regions": ((2.0, 3.0), (6.0, 7.0)), "db": -24.0, "attack": 0.02, "release": 0.2}):
        g = curve(**kw)
        f = LK.fit(g, STEP, fps, frames)
        t = np.arange(len(g)) * STEP
        keyed = np.interp(t, np.array([k[0] for k in f["keys"]]) / fps, [k[1] for k in f["keys"]])
        held = (t > 2.4) & (t < 2.95)  # well inside the duck: nothing but the held level
        raw = np.abs(20 * np.log10(keyed[held] / g[held]))  # no floor at all
        if f["ok"]:
            assert raw.max() <= r["tolerance_db"] + 0.01, raw.max()
            holds(f["keys"], g, fps, frames, r)
        else:
            assert f["why"]
    # with the old floor (the usual level only: a window as long as the film) the same duck's held level went uncounted
    slow = curve(regions=((2.0, 3.0),), db=-24.0)
    assert LK.fit(slow, STEP, fps, frames)["ok"]


def test_flat_silent_and_empty_curves():
    assert LK.fit(np.full(400, 0.5), STEP, 30, 60)["keys"] == [(0, 0.5), (60, 0.5)]
    z = LK.fit(np.zeros(400), STEP, 30, 60)
    assert z["ok"] and [g for _f, g in z["keys"]] == [0.0, 0.0]
    assert not LK.fit([], STEP, 30, 60)["ok"] and not LK.measure([], [0.5, 0.5], STEP, 30, 60)["ok"]


def test_xml_level_keyframes_round_trip():
    s = X.Sequence("t_9x16", 1080, 1920, "30/1", 300, video_tracks=["V1"], audio_tracks=["A1 music"])
    s.add_file(X.File("m1", "music/song.wav", 900, has_video=False, has_audio=True))
    s.add(X.Clip(id="music-source", name="music source", file="m1", kind="audio", track=0, tl_in=0, tl_out=300, src_in=30,
                 level=0.25, level_keys=[(30, 0.25), (90, 0.1), (330, 0.0)]))
    x = X.to_xml(s, "/pkg")
    assert x.count("<keyframe>") == 6 and "<when>90</when>" in x  # the same three keys on both halves of the stereo pair (B7) and f"<valuemax>{X.LEVEL_MAX:g}</valuemax>" in x  # one constant
    c = X.read(x)["clips"][0]
    assert c["level"] == 0.25 and c["level_keys"] == [(30, 0.25), (90, 0.1), (330, 0.0)]
    assert X.LEVEL_MAX == 3.98109 and X.LEVEL_MAX_DB == pytest.approx(12.0, abs=0.01) and J.db_from_gain(X.LEVEL_MAX) == pytest.approx(X.LEVEL_MAX_DB, abs=0.01)


# ---------------------------------------------------------------- the package
def _deliver(d: Path, params: dict, music_s: float = 6.0, sound: dict | None = None, music_gain: float = 1.0):
    src = d / "src"
    src.mkdir(parents=True, exist_ok=True)
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    bed, _b, _d = S.music_bed(music_s, seed=3)
    mus = S.write_wav(src / "bed song.wav", bed[: int(music_s * SR)] * music_gain)
    edl = d / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}], "cutaways": []}))
    tr = d / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    return run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr, "music": mus},
               {"name": "t", "aspects": ["9:16"], "sound": {"music_licence": "luigi/synth-music", "music_start": 0.5, **(sound or {})}, **params}, cache_root=d / "cache")


LOUD = {"music_lufs": -15.0, "duck": {"db": -3.0, "floor_lufs": -17.0, "max_below_lu": 3.0}}  # music whose presence the loudness cannot miss


@pytest.fixture(scope="module")
def keyed(tmp_path_factory):
    d = tmp_path_factory.mktemp("b7k")
    r = _deliver(d, {"package": {"music": "keys"}}, sound=LOUD)
    return {"pkg": Path(r.files["package"]), "result": r, "dir": d}


@pytest.fixture
def pkg(keyed, tmp_path):
    p = tmp_path / "pkg"
    shutil.copytree(keyed["pkg"], p)
    return p


def _clips(p: Path) -> dict:
    return {c["name"]: c for c in X.read((p / "xml" / "t_9x16_local.xml").read_text())["clips"]}


def test_keys_are_opt_in_and_the_stem_stays_the_default(tmp_path):
    r = _deliver(tmp_path, {})
    p = Path(r.files["package"])
    doc = doc_of(p)
    assert doc["sound"]["music"] == {**doc["sound"]["music"], "mode": "stem", "asked": "stem", "on": "music", "reference_off": "music-source", "keys": 0, "why_stem": None}
    by = _clips(p)
    assert "<keyframe>" not in (p / "xml" / "t_9x16_local.xml").read_text() and by["music (mixed, ducked)"]["enabled"] and not by["music source (unducked, off)"]["enabled"]
    src = next(e for e in doc["elements"] if e["kind"] == "music_source")
    assert src["relies_on"] == ["xml.import", "xml.audio.stereo.writer"] and "level_keys" not in src and HO.verify(p)["ok"]


def test_keyed_music_is_on_with_the_stem_off_as_reference(keyed, tmp_path):
    p = keyed["pkg"]
    ver = json.loads(Path(keyed["result"].files["verification"]).read_text())
    assert [c["check"] for c in ver["checks"] if not c["ok"]] == []
    doc = doc_of(p)
    m = doc["sound"]["music"]
    assert (m["mode"], m["asked"], m["on"], m["reference_off"], m["why_stem"]) == ("keys", "keys", "music-source", "music", None) and m["keys"] >= 2
    assert m["fit"]["rules"]["tolerance_db"] == 0.5 and m["start_offset_ms"] == 0.0
    by = _clips(p)
    stem, src = by["music (mixed, ducked) reference, off"], by["music source (ducking as level keys)"]
    assert not stem["enabled"] and src["enabled"] and src["in"] == 15 and len(src["level_keys"]) == m["keys"]
    assert all(isinstance(w, int) and 15 <= w <= 15 + doc["frames"] and 0 <= v <= X.LEVEL_MAX for w, v in src["level_keys"])
    el = next(e for e in doc["elements"] if e["kind"] == "music_source")
    assert el["mode"] == "native" and el["relies_on"] == ["xml.import", "xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.keyframes.level", "xml.keyframes.level.in_point"] and el["level_keys"] == m["keys"]
    assert "Volume keyframes" in (p / "IMPORT.md").read_text() and "—" not in (p / "IMPORT.md").read_text()
    assert HO.verify(p)["ok"]
    assert next(c for c in HO.verify(p)["checks"] if c["check"] == "the sound record matches the music clips in the XML")["ok"]
    # level keys on a clip with an in point: its own row, a pass on the stereo pair since the probe run of 14 Dec 2026.
    # Opened on a Premiere whose table lacks it, preflight fails closed and flags the keyed music clip, alone
    assert HO.preflight(p, **MAC, apps={})["ok"]
    from luigi.export.adobe import capability as CAP
    folder = tmp_path / "tables"
    shutil.copytree(CAP.DIR, folder)
    for tf in folder.glob("*.json"):
        t = json.loads(tf.read_text())
        assert t["operations"].pop("xml.keyframes.level.in_point")["status"] == "pass"
        tf.write_text(json.dumps(t))
    pf = HO.preflight(p, **MAC, apps={}, tables=folder)
    op = next(c for c in pf["checks"] if c["check"].startswith("every operation"))
    assert not op["ok"] and "xml.keyframes.level.in_point" in op["detail"] and pf["fallback"] == [el["id"]]


@pytest.mark.parametrize("row", ["xml.audio.stereo.writer.level_keys", "xml.keyframes.level.in_point"])
def test_keyed_music_keeps_the_stem_when_no_recorded_premiere_proves_its_rows(row, tmp_path, monkeypatch):
    """Keys are written only where a recorded Premiere proves every row they rely on. Otherwise the package opens with
    the stem on (A2) and the music file off and unkeyed (A4), and the manifest says why."""
    from luigi.export.adobe import capability as CAP
    folder = tmp_path / "tables"
    shutil.copytree(CAP.DIR, folder)
    for tf in folder.glob("*.json"):
        t = json.loads(tf.read_text())
        t["operations"][row] = {**t["operations"][row], "status": "unverified"}
        tf.write_text(json.dumps(t))
    monkeypatch.setattr(CAP, "DIR", folder)
    r = _deliver(tmp_path / "d", {"package": {"music": "keys"}}, sound=LOUD)
    p = Path(r.files["package"])
    doc = doc_of(p)
    m = doc["sound"]["music"]
    assert (m["mode"], m["asked"], m["on"], m["keys"]) == ("stem", "keys", "music", 0) and row in m["why_stem"] and "no recorded Premiere proves" in m["why_stem"]
    by = _clips(p)
    assert by["music (mixed, ducked)"]["enabled"] and not by["music source (unducked, off)"]["enabled"] and not by["music source (unducked, off)"].get("level_keys")
    assert "<keyframe>" not in (p / "xml" / "t_9x16_local.xml").read_text()
    el = next(e for e in doc["elements"] if e["kind"] == "music_source")
    assert "level_keys" not in el and el["relies_on"] == ["xml.import", "xml.audio.stereo.writer"]
    assert not any(row in e.get("relies_on", []) for e in doc["elements"])  # nothing rests on the unproven row
    pf = HO.preflight(p, **MAC, apps={}, tables=folder)
    assert pf["ok"] and pf["fallback"] == [] and HO.verify(p)["ok"]


def test_a_changed_capability_table_is_not_served_a_package_cached_under_the_old_one(tmp_path, monkeypatch):
    """The review's case: deliver with keys, take writer.level_keys out of the table, deliver again with the same
    inputs and cache. The second package is made anew, with the stem; the first table brings the keyed one back."""
    from luigi.edit.caps.deliver import Deliver
    from luigi.export.adobe import capability as CAP
    d = tmp_path / "d"
    first = _deliver(d, {"package": {"music": "keys"}}, sound=LOUD)
    assert doc_of(Path(first.files["package"]))["sound"]["music"]["mode"] == "keys" and not first.cached
    assert _deliver(d, {"package": {"music": "keys"}}, sound=LOUD).cached  # the same table: the cache serves it
    folder = tmp_path / "tables"
    shutil.copytree(CAP.DIR, folder)
    for tf in folder.glob("*.json"):
        t = json.loads(tf.read_text())
        t["operations"].pop("xml.audio.stereo.writer.level_keys")
        tf.write_text(json.dumps(t))
    old = Deliver().cache_extra({"package": {"music": "keys"}})
    monkeypatch.setattr(CAP, "DIR", folder)
    assert Deliver().cache_extra({"package": {"music": "keys"}}) != old and Deliver().cache_extra({"package": {"music": "stem"}}) is None
    second = _deliver(d, {"package": {"music": "keys"}}, sound=LOUD)
    m = doc_of(Path(second.files["package"]))["sound"]["music"]
    assert not second.cached and m["mode"] == "stem" and "xml.audio.stereo.writer.level_keys" in m["why_stem"]
    monkeypatch.undo()
    back = _deliver(d, {"package": {"music": "keys"}}, sound=LOUD)
    assert back.cached and doc_of(Path(back.files["package"]))["sound"]["music"]["mode"] == "keys"


def test_keyed_music_from_the_files_start_relies_only_on_what_is_tested(tmp_path):
    r = _deliver(tmp_path, {"package": {"music": "keys"}}, sound={"music_start": 0.0})
    p = Path(r.files["package"])
    el = next(e for e in doc_of(p)["elements"] if e["kind"] == "music_source")
    assert el["relies_on"] == ["xml.import", "xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.keyframes.level"] and _clips(p)["music source (ducking as level keys)"]["in"] == 0
    assert next(c for c in HO.preflight(p, **MAC, apps={})["checks"] if c["check"].startswith("every operation"))["ok"]
    # keys on the stereo pair are their own row: opened on a Premiere whose table lacks it, preflight flags the keyed clip
    from luigi.export.adobe import capability as CAP
    folder = tmp_path / "tables"
    shutil.copytree(CAP.DIR, folder)
    for tf in folder.glob("*.json"):
        t = json.loads(tf.read_text())
        t["operations"].pop("xml.audio.stereo.writer.level_keys")
        tf.write_text(json.dumps(t))
    pf = HO.preflight(p, **MAC, apps={}, tables=folder)
    assert not pf["ok"] and pf["fallback"] == [el["id"]], pf["fallback"]


def test_the_keyed_source_plays_what_the_stem_plays_at_every_point(keyed):
    """The point of the keys, checked on the sound itself in 10 ms windows: the music file from its in point, times
    the keyed level, against the ducked stem. No window is further off than the rules allow, and the only windows over
    the tolerance are the brief stretches the manifest itself reports."""
    p = keyed["pkg"]
    doc = doc_of(p)
    rules, fit = LK.rules(), doc["sound"]["music"]["fit"]
    src = _clips(p)["music source (ducking as level keys)"]
    stem = S.decode(p / "stems" / "t_music.wav").mean(axis=1)
    n = len(stem)
    raw = S.fit_len(S.decode(p / "music" / "bed song.wav", start=src["in"] / 30), n).mean(axis=1)
    kf, kg = np.array(src["level_keys"]).T
    played = raw * np.interp(np.arange(n) / SR, (kf - src["in"]) / 30, kg)
    assert n == round(doc["frames"] / 30 * SR)
    win = SR // 100
    a = np.sqrt((played[: n // win * win].reshape(-1, win) ** 2).mean(axis=1))
    b = np.sqrt((stem[: n // win * win].reshape(-1, win) ** 2).mean(axis=1))
    floor = float(np.median(b[b > 0])) * 10 ** (-rules["floor_below_music_db"] / 20)
    err = np.abs(20 * np.log10(np.maximum(a, floor) / np.maximum(b, floor)))
    over = [i * 0.01 for i in np.flatnonzero(err > rules["tolerance_db"] + 0.1)]
    brief = [(x["at_s"] - 0.011, x["at_s"] + x["ms"] / 1000 + 0.011) for x in fit["brief"]]
    assert err.max() <= rules["brief_tolerance_db"] + 0.1
    assert all(any(lo <= t <= hi for lo, hi in brief) for t in over), (over, fit["brief"])


def test_fallbacks_keep_the_stem_and_say_why_in_the_manifest_and_the_guide(tmp_path):
    for sub, kw, word in (("loop", {"music_s": 2.0}, "looped"), ("quiet", {"music_gain": 0.01, "sound": {"music_lufs": -16.0}}, "more than a clip's level holds")):
        r = _deliver(tmp_path / sub, {"package": {"music": "keys"}}, **kw)
        p = Path(r.files["package"])
        doc = doc_of(p)
        m = doc["sound"]["music"]
        assert (m["mode"], m["asked"], m["keys"]) == ("stem", "keys", 0) and word in m["why_stem"], m
        assert any("ducked stem is used" in n and word in n for n in doc["notes"])
        guide = (p / "IMPORT.md").read_text()
        assert "Music as level keys was asked for and is not in this package" in guide and word in guide
        assert "<keyframe>" not in (p / "xml" / "t_9x16_local.xml").read_text() and HO.verify(p)["ok"]
        assert next(c for c in HO.preflight(p, **MAC, apps={})["checks"] if c["check"].startswith("every operation"))["ok"]


def test_a_music_start_off_the_frame_grid_is_said(tmp_path):
    r = _deliver(tmp_path, {"package": {"music": "keys"}}, sound={"music_start": 0.51})
    doc = doc_of(Path(r.files["package"]))
    assert doc["sound"]["music"]["start_offset_ms"] == pytest.approx(-10.0, abs=0.01)
    assert any("10.0 ms off a frame" in n and "earlier in the song" in n for n in doc["notes"])


def test_verify_holds_the_sound_and_colour_records_to_the_package(pkg):
    def after(change):
        d = doc_of(pkg)
        change(d)
        put(pkg, d)
        r = HO.verify(pkg)
        return failed(r)
    base = doc_of(pkg)
    assert after(lambda d: d["sound"]["music"].update(mode="stem", keys=0)) == ["the sound record matches the music clips in the XML"]
    put(pkg, base)
    assert after(lambda d: d["sound"]["music"].update(keys=d["sound"]["music"]["keys"] + 1)) == ["the sound record matches the music clips in the XML"]
    put(pkg, base)
    for change in (lambda d: d["sound"].update(music="keys"), lambda d: d["sound"]["music"].update(mode="both"), lambda d: d.update(colour=[]),
                   lambda d: d["colour"].update(applied_by_script=True), lambda d: d["colour"].update(grades=[{"asset": "v1"}]),
                   lambda d: d["elements"][0]["tl"].pop("out")):
        assert after(change) == ["handoff.json well formed"]
        put(pkg, base)
    assert HO.verify(pkg)["ok"]


def test_grade_files_and_interpretation_are_recorded(tmp_path):
    cube = tmp_path / "look.cube"
    cube.write_text("LUT_3D_SIZE 2\n" + "".join(f"{r} {g} {b}\n" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    r = _deliver(tmp_path, {"package": {"grades": {"v1": {"cube": str(cube), "state": "baked", "note": f"warm, from {Path.home()}/Desktop/looks/warm v2.cube"}}}})
    p = Path(r.files["package"])
    col = doc_of(p)["colour"]
    assert col["applied_by_script"] is False and col["why_by_hand"] and col["check"].startswith("luigi premiere compare")
    g = col["grades"][0]
    assert {k: g[k] for k in ("asset", "cube", "sha256", "state", "apply")} == {"asset": "v1", "cube": "grade/v1.cube", "sha256": HO.sha256(p / "grade" / "v1.cube"), "state": "baked",
                                                                              "apply": "already in this slot's picture: do not apply it again"}
    assert g["note"].startswith("warm, from <path>/") and str(Path.home()) not in json.dumps(col) and Path.home().name not in json.dumps(col)
    assert {i["asset"] for i in col["interpretation"]} == {"v1", "v2"} and all(i["transfer"] == "SDR" and i["premiere"] == "as it is: no override" for i in col["interpretation"])
    assert HO.verify(p)["ok"] and str(tmp_path) not in json.dumps(col)
    with open(p / "grade" / "v1.cube", "a") as f:
        f.write("0 0 0\n")
    assert "every grade file is the one recorded" in failed(HO.verify(p))
    for bad in ({"music": "loud"}, {"grades": {"v1": {"cube": str(cube), "state": "maybe"}}}, {"grades": {"v1": {"cube": str(tmp_path / "none.cube"), "state": "baked"}}},
                {"grades": {"m1": {"cube": str(cube), "state": "baked"}}}, {"grades": ["v1"]}, {"other": 1}):
        with pytest.raises(CapabilityError, match="package"):
            _deliver(tmp_path, {"package": bad})


# ---------------------------------------------------------------- compare
BASE_V = "testsrc2=size=180x320:rate=30"
BASE_A = "sine=frequency=330:sample_rate=48000,tremolo=f=3:d=0.9,aformat=channel_layouts=stereo,volume=0.3"


def _film(path: Path, *, vf: str = "", af: str = "", seconds: float = 4.0, video: bool = True, audio: bool = True) -> Path:
    args = ["-y", "-loglevel", "error"]
    if video:
        args += ["-f", "lavfi", "-i", BASE_V + (f",{vf}" if vf else "")]
    if audio:
        args += ["-f", "lavfi", "-i", BASE_A + (f",{af}" if af else "")]
    args += ["-t", f"{seconds}"] + (["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"] if video else []) + (["-c:a", "pcm_s16le"] if audio else [])
    ffmpeg.run(args + [media_arg(path)])
    return path


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    d = tmp_path_factory.mktemp("b7c")
    box = "drawbox=x=70:y=150:w=34:h=34:color=white:t=fill"  # 2% of the frame
    junk = d / "junk.mov"
    junk.write_bytes(b"not a film at all" * 50)
    return {"ref": _film(d / "ref.mov"), "same": _film(d / "same.mov"), "dark": _film(d / "dark.mov", vf="eq=brightness=-0.15"),
            "quiet": _film(d / "quiet.mov", af="volume=-6dB"), "late": _film(d / "late.mov", af="adelay=120:all=1"),
            "wide": _film(d / "wide.mov", vf="scale=320:320"),
            "box": _film(d / "box.mov", vf=box), "caption": _film(d / "caption.mov", vf="drawbox=x=20:y=250:w=140:h=24:color=white:t=fill:enable='between(t,1,2)'"),
            "gamma": _film(d / "gamma.mov", vf="eq=gamma=1.1"), "both_late": _film(d / "both_late.mov", vf="tpad=start=3:start_mode=clone", af="adelay=100:all=1"),
            "flipped": _film(d / "flipped.mov", af="aeval=-val(0)|-val(1)"),
            "mute": _film(d / "mute.mov", audio=False), "blind": _film(d / "blind.mov", video=False), "junk": junk, "dir": d}


CHECKS = ["frame size", "frame rate", "length", "sound layout", "colour difference (mean delta E)", "colour difference (worst frame)",
          "colour difference (worst part of the picture)", "lightness shift", "loudness matches the reference", "sound polarity", "A/V offset",
          "starts with the reference", "stereo: each side follows the reference's"]


def test_compare_passes_an_untouched_export(films):
    r = C.compare(films["same"], films["ref"])
    assert r["ok"] and failed(r) == [] and r["picture_lag"] == {**r["picture_lag"], "frames": 0, "measurable": True}
    assert r["colour"]["mean"] < 0.5 and r["colour"]["worst_block"] < 1 and abs(r["loudness"]["difference_lu"]) < 0.1 and abs(r["sound_lag_ms"]) < 1
    assert [c["check"] for c in r["checks"]] == CHECKS and all("limit" in c and "value" in c for c in r["checks"])


def test_compare_names_what_changed(films):
    assert {"colour difference (mean delta E)", "colour difference (worst frame)", "lightness shift"} <= set(failed(C.compare(films["dark"], films["ref"])))
    q = C.compare(films["quiet"], films["ref"])
    assert failed(q) == ["loudness matches the reference"] and q["loudness"]["difference_lu"] == pytest.approx(-6.0, abs=0.2)
    late = C.compare(films["late"], films["ref"])
    assert failed(late) == ["A/V offset", "starts with the reference"] and late["sound_lag_ms"] == pytest.approx(120, abs=2)
    assert next(c for c in late["checks"] if c["check"] == "A/V offset")["value"] == pytest.approx(120, abs=2)  # ms, at any frame rate
    assert "frame size" in failed(C.compare(films["wide"], films["ref"]))


def test_compare_catches_what_a_whole_frame_mean_lets_through(films):
    """Each of these passed the first version: the difference is small on average and plain to the eye or ear."""
    box = C.compare(films["box"], films["ref"])
    assert failed(box) == ["colour difference (worst part of the picture)"] and box["colour"]["mean"] < C.limits()["colour"]["mean_delta_e"]
    cap = C.compare(films["caption"], films["ref"])  # a caption-sized bar for one second of four
    assert "colour difference (worst part of the picture)" in failed(cap) and cap["colour"]["worst_block_at"][1] > 0.7
    assert "lightness shift" in failed(C.compare(films["gamma"], films["ref"]))
    bl = C.compare(films["both_late"], films["ref"])  # picture and sound late together: in sync with each other, not with the reference
    assert "starts with the reference" in failed(bl) and bl["picture_lag"]["frames"] == 3 and "A/V offset" not in failed(bl)
    fl = C.compare(films["flipped"], films["ref"])
    assert failed(fl) == ["sound polarity"] and fl["correlation"] < -0.9


def _premiere_style(src: Path, dst: Path) -> Path:
    """An AAC file whose sound track's edit list no longer skips the encoder priming, as Premiere's exports play
    (live, 11 Dec 2026: the sound 21.3 ms late): ffmpeg's own MP4 with the audio `elst` media time set to 0."""
    b = bytearray(src.read_bytes())

    def walk(s, e):
        for k, a, z in C._atoms(b, s, e):
            yield k, a, z
            if k in (b"moov", b"trak", b"edts", b"mdia"):
                yield from walk(a, z)
    done = 0
    for k, a, z in walk(0, len(b)):
        if k != b"trak":
            continue
        sub = {k2: (x, y) for k2, x, y in walk(a, z)}
        h = sub[b"hdlr"][0]
        if bytes(b[h + 8:h + 12]) == b"soun":
            el = sub[b"elst"][0]
            w = 8 if b[el] == 1 else 4
            assert int.from_bytes(b[el + 8 + w:el + 8 + 2 * w], "big", signed=True) == 1024
            b[el + 8 + w:el + 8 + 2 * w] = (0).to_bytes(w, "big")
            done += 1
    assert done == 1
    dst.write_bytes(bytes(b))
    return dst


def test_an_aac_exports_priming_is_taken_off_the_av_offset_only_when_it_plays(films):
    d = films["dir"]
    trimmed = d / "aac_trimmed.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(films["ref"]), "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", media_arg(trimmed)])
    prem = _premiere_style(trimmed, d / "aac_premiere.mp4")
    assert (C.priming_left(trimmed, 1024), C.priming_left(prem, 1024), C.priming_left(films["ref"], 1024)) == (0, 1024, 1024)
    t = C.compare(trimmed, films["ref"])  # ffmpeg's edit list skips the priming: nothing to take off
    assert t["ok"] and t["aac_priming_ms"] == 0.0 and abs(t["sound_lag_ms"]) < 1, failed(t)
    p = C.compare(prem, films["ref"])  # the priming plays: about 21 ms late, taken off, in sync
    av = next(c for c in p["checks"] if c["check"] == "A/V offset")
    assert p["ok"] and p["aac_priming_ms"] == pytest.approx(21.33, abs=0.01) and p["sound_lag_ms"] > 20 and abs(av["value"]) < 5, failed(p)
    assert "less 21.3 ms AAC priming" in av["detail"]
    assert C.compare(films["same"], films["ref"])["aac_priming_ms"] == 0.0  # PCM: no priming
    lim = C.limits()
    assert lim["av"]["offset_ms"] < 21.3  # an export whose priming was not taken off would fail


ST_A = ("sine=frequency=330:sample_rate=48000,tremolo=f=3:d=0.9[a];sine=frequency=550:sample_rate=48000,tremolo=f=2:d=0.8[b];"
        "[a][b]amerge=inputs=2,volume=0.3[out0]")


def _stereo_film(path: Path, af: str = "") -> Path:
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", BASE_V, "-f", "lavfi", "-i", ST_A, "-t", "4"]
               + (["-af", af] if af else []) + ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", media_arg(path)])
    return path


def test_compare_holds_each_side_of_the_sound_to_the_same_side_of_the_reference(films):
    d = films["dir"]
    ref = _stereo_film(d / "st_ref.mov")
    assert C.compare(_stereo_film(d / "st_same.mov"), ref)["ok"]
    for name, af, why in (("swapped", "pan=stereo|c0=c1|c1=c0", "does not follow the reference's left"),
                          ("mono", "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1", "does not follow"),
                          ("left_only", "pan=stereo|c0=c0|c1=c0", "right"),
                          ("louder_left", "pan=stereo|c0=2*c0|c1=c1", "the balance moved")):
        r = C.compare(_stereo_film(d / f"st_{name}.mov", af), ref)
        st = next(c for c in r["checks"] if c["check"] == "stereo: each side follows the reference's")
        assert not st["ok"] and why in st["detail"], (name, st)
    late = C.compare(films["late"], films["ref"])  # 120 ms late: called out once, by the A/V checks; the stereo image is judged after lining up
    assert "stereo: each side follows the reference's" not in failed(late)
    assert "stereo: each side follows the reference's" not in failed(C.compare(films["flipped"], films["ref"]))


def test_compare_holds_an_edit_to_the_expected_change(films):
    assert C.compare(films["quiet"], films["ref"], expect_lu=-6.0)["ok"]
    r = C.compare(films["same"], films["ref"], expect_lu=-6.0)  # the edit was asked for and is not in the export
    assert failed(r) == ["loudness moved by the expected amount"]
    assert failed(C.compare(films["quiet"], films["ref"], expect_lu=-3.0)) == ["loudness moved by the expected amount"]


def test_every_limit_comes_from_the_data_file(films, tmp_path):
    lim = json.loads(C.LIMITS.read_text())
    assert lim["schema"] == C.SCHEMA and C.limits()["loudness"]["integrated_lu"] == 1.0 and "—" not in C.LIMITS.read_text()
    loose = json.loads(json.dumps(lim))
    loose["colour"].update(mean_delta_e=60.0, worst_frame_delta_e=60.0, worst_block_delta_e=90.0, mean_lightness_shift=60.0)
    lf = tmp_path / "loose.json"
    lf.write_text(json.dumps(loose))
    assert C.compare(films["dark"], films["ref"], limits_path=lf)["ok"]  # the same pair, another file: the code holds no limit
    assert C.compare(films["quiet"], films["ref"], limits_path=lf)["ok"] is False
    for bad in ({**lim, "schema": "x"}, {**lim, "colour": {"mean_delta_e": 4.0}}, {**lim, "av": {**lim["av"], "offset_ms": 0}}, {**lim, "av": {k: v for k, v in lim["av"].items() if k != "aac_priming_samples"}},
                {**lim, "loudness": {**lim["loudness"], "integrated_lu": True}}, {**lim, "picture": {k: v for k, v in lim["picture"].items() if k != "block_frames"}}, [1]):
        bf = tmp_path / "bad.json"
        bf.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="compare limits"):
            C.limits(bf)
    with pytest.raises(ValueError, match="cannot be read"):
        C.limits(tmp_path / "none.json")


def test_lab_and_picture_lag():
    assert C.lab(np.array([1.0, 1.0, 1.0])) == pytest.approx([100, 0, 0], abs=0.01) and C.lab(np.zeros(3)) == pytest.approx([0, 0, 0], abs=1e-6)
    assert C.lab(np.array([1.0, 0.0, 0.0])) == pytest.approx([53.24, 80.09, 67.20], abs=0.05)
    rng = np.random.default_rng(1)
    ref = rng.random((40, 16, 8, 3)).astype(np.float32)
    got = np.concatenate([ref[:2], ref[:-2]])  # two frames late
    assert C.picture_lag(got, ref, 4, 0.5)["frames"] == 2 and C.picture_lag(ref, got, 4, 0.5)["frames"] == -2
    flat = np.full((40, 16, 8, 3), 0.3, np.float32)
    lag = C.picture_lag(flat, flat, 4, 0.5)
    assert lag["frames"] == 0 and lag["measurable"] is False and "barely changes" in lag["why"]
    assert C.colour_difference(ref, ref)["mean"] == 0 and C.colour_difference(got, ref, 2)["mean"] == 0 and C.colour_difference(got, ref)["mean"] > 5
    patch = flat.copy()
    patch[10:20, 12:16, 4:8] = 1.0  # one corner block, ten frames of forty
    cd = C.colour_difference(patch, flat, 0, blocks_across=2, block_frames=8)
    assert cd["worst_block"] > 40 and cd["worst_block_at"] == [0.75, 0.875] and cd["mean"] < 3 and cd["lightness_shift"] > 0


def test_sound_lag_sign_polarity_and_silence():
    rng = np.random.default_rng(2)
    ref = rng.normal(0, 0.1, 16000).astype(np.float32)
    late = np.concatenate([np.zeros(80, np.float32), ref[:-80]])
    assert C.sound_lag(late, ref, 8000, 0.25)[0] == pytest.approx(0.01) and C.sound_lag(ref, late, 8000, 0.25)[0] == pytest.approx(-0.01)
    assert C.sound_lag(-ref, ref, 8000, 0.25) == (0.0, pytest.approx(-1.0, abs=1e-6))
    assert C.sound_lag(np.zeros(16000, np.float32), ref, 8000, 0.25) == (0.0, 0.0)


def test_expected_change_comes_from_the_packages_stems(keyed, tmp_path):
    e = C.expected_change(keyed["pkg"], {"music": -6.0})
    assert e["change_lu"] <= -1.0 and e["changed_lufs"] < e["as_is_lufs"] and e["levels_db"] == {"music": -6.0}  # loud enough to be unmistakable
    assert C.expected_change(keyed["pkg"], {"dialogue": -6.0, "music": -6.0, "sfx": -6.0})["change_lu"] == pytest.approx(-6.0, abs=0.15)
    for bad, word in (({"drums": -6.0}, "dialogue, music or sfx"), ({"music": float("nan")}, "number of dB")):
        with pytest.raises(ValueError, match=word):
            C.expected_change(keyed["pkg"], bad)
    with pytest.raises(ValueError, match="not a package"):
        C.expected_change(tmp_path, {"music": -6.0})


def test_compare_refuses_cleanly_what_it_cannot_read(films, tmp_path):
    for a, b, word in ((films["mute"], films["ref"], "no sound"), (films["blind"], films["ref"], "no picture"), (films["junk"], films["ref"], "cannot be read|no picture"),
                       (films["ref"], films["junk"], "cannot be read|no picture"), (films["dir"] / "none.mov", films["ref"], "no such file")):
        with pytest.raises(ValueError, match=word):
            C.compare(a, b)
    for v in (float("nan"), float("inf"), True, "6"):
        with pytest.raises(ValueError, match="number of LU"):
            C.compare(films["same"], films["ref"], expect_lu=v)


def test_compare_cli(films, keyed, capsys, tmp_path):
    same, ref = str(films["same"]), str(films["ref"])
    assert cli(["premiere", "compare", same, ref]) == 0
    assert "export matches the reference" in capsys.readouterr().out
    assert cli(["premiere", "compare", str(films["quiet"]), ref]) == 1
    out = capsys.readouterr().out
    assert "FAIL  loudness matches the reference" in out and "export differs from the reference" in out
    assert cli(["premiere", "compare", str(films["quiet"]), ref, "--expect-lu", "-6", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["loudness"]["expected_lu"] == -6.0
    assert cli(["premiere", "compare", same, ref, "--package", str(keyed["pkg"]), "--level", "music=-6"]) == 1  # the change is not in it
    capsys.readouterr()
    # cannot run: exit 2 and one line, never a traceback
    for args in ([same, ref, "--level", "music=-6"], [str(films["dir"] / "none.mov"), ref], [str(films["mute"]), ref], [str(films["blind"]), ref],
                 [str(films["junk"]), ref], [same, ref, "--package", str(tmp_path), "--level", "music=-6"], [same, ref, "--expect-lu", "nan"],
                 [same, ref, "--package", str(keyed["pkg"]), "--level", "music=loud"], [same, ref, "--package", str(keyed["pkg"]), "--level", "music=-6", "--expect-lu", "-1"],
                 [same, ref, "--limits", str(films["junk"])]):
        assert cli(["premiere", "compare", *args]) == 2, args
        out = capsys.readouterr().out
        assert out.startswith("compare: ") and out.count("\n") == 1 and "Traceback" not in out


# ---------------------------------------------------------------- the live check, with a stand-in for the bridge
class FakePremiere:
    """What livecheck sends, answered as a Premiere that does what it is told; each fault is a switch."""

    def __init__(self, pkg: Path, work: Path, *, open_first=(), keys="file", scale=True, switch_at=None, lose_stem_off=False):
        self.pkg, self.work, self.doc = pkg, work, doc_of(pkg)
        self.open, self.active, self.project = list(open_first), (open_first[-1] if open_first else None), None
        self.keys_mode, self.scale_works, self.switch_at, self.lose_stem_off = keys, scale, switch_at, lose_stem_off
        self.factor, self.sent, self.unguarded, self.exports, self.xml = 1.0, [], [], [], None
        self.T = J.TICKS // 30

    def _clip(self):
        return next(c for c in X.read(Path(self.xml).read_text())["clips"] if c["name"].startswith("music source"))

    def __call__(self, code: str):
        name = next(n for mark, n in (("app.newProject(", "new"), ("importFiles", "import"), ("exportAsMediaDirect", "export"), ("setValueAtKey(ks[j]", "scale"),
                                      ("transitions:[]", "detail"), ("function clips(", "inspect"), ("open:a,count:n", "open"),
                                      ("app.project.save()", "save"), ("v=app.version", "app")) if mark in code)
        self.sent.append(name)
        if self.switch_at == name:  # a person brings their own project to the front just before this script
            self.open.append("/Users/someone/Documents/Client cut.prproj")
            self.active = self.open[-1]
        if self.project and name != "new":
            guard = PR.guard_js(self.project)
            if not code.startswith(guard):
                if name != "open":  # the one read the probe's plumbing sends bare: which project is active, after a guard refused
                    self.unguarded.append(name)
            elif self.active != self.project:
                raise B.BridgeError("LUIGI_NOT_THE_PROBE_PROJECT")
        return getattr(self, "_" + name)(code)

    def _app(self, c): return {"version": "27.0.1", "build": "7"}
    def _open(self, c): return {"active": self.active, "open": list(self.open), "count": len(self.open), "error": None}
    def _save(self, c): return {"ok": True, "path": self.project}

    def _new(self, c):
        self.project = json.loads(c.split("app.newProject(", 1)[1].split(")", 1)[0])
        self.open.append(self.project)
        self.active = self.project
        return {"ok": True, "path": self.project}

    def _import(self, c):
        self.xml = json.loads(c.split("importFiles(", 1)[1].split(",true", 1)[0])[0]
        return {"ok": True, "sequences": ["t_9x16"]}

    def _inspect(self, c):
        a = [{"name": "music (mixed, ducked) reference, off", "track": 1, "start": 0, "disabled": not self.lose_stem_off, "offline": False},
             {"name": "music source (ducking as level keys)", "track": 3, "start": 0, "disabled": False, "offline": False}]
        return {"sequences": [{"name": "t_9x16", "video": [], "audio": a}]}

    def _detail(self, c):
        k = self._clip()
        shift = {"file": 0, "clip": -k["in"], "none": None}[self.keys_mode]
        lv = {"varying": False, "keys": [], "values": []} if shift is None else \
            {"varying": True, "keys": [(w + shift) * self.T for w, _g in k["level_keys"]], "values": [g * self.factor * J.level_from_db(0.0) for _w, g in k["level_keys"]]}
        return {"video": [], "transitions": [], "audio": [{"name": "music source (ducking as level keys)", "track": 3, "start": 0, "inPoint": k["in"] * self.T, "level": lv}]}

    def _scale(self, c):
        f = float(c.split("v*", 1)[1].split(",", 1)[0])
        before = [g * self.factor * J.level_from_db(0.0) for _w, g in self._clip()["level_keys"]]
        if self.scale_works:
            self.factor *= f
        return {"clip": "music source (ducking as level keys)", "keyed": True, "error": None, "before": before,
                "after": [g * self.factor * J.level_from_db(0.0) for _w, g in self._clip()["level_keys"]]}

    def _export(self, c):
        out = Path(json.loads(c.split("exportAsMediaDirect(", 1)[1].split(",", 1)[0]))
        master = (self.pkg / self.doc["colour"]["reference"]["master_9x16_h264"]).resolve()
        self.exports.append(out)
        if self.factor == 1.0:
            shutil.copy(master, out)
        else:  # the film with its music at the level the keys now hold
            st = {k: S.decode(self.pkg / "stems" / f"t_{k}.wav") for k in ("dialogue", "music", "sfx")}
            mix = S.write_wav(out.with_suffix(".wav"), (st["dialogue"] + st["music"] * self.factor + st["sfx"]).astype(np.float32))
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(master), "-i", media_arg(mix), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                        media_arg(out)])
        return {"ok": True, "error": None}


@pytest.fixture
def owned(tmp_path, monkeypatch):
    w = tmp_path / "luigi_work"
    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(w))
    return w


def test_live_check_reads_the_keys_back_exports_and_proves_the_change(keyed, owned):
    f = FakePremiere(keyed["pkg"], owned)
    rep = LC.keyed_music(keyed["pkg"], owned, send=f)
    assert rep["ok"] and rep["saved"] is True and [s["ok"] for s in rep["steps"]] == [True] * 7, rep["steps"]
    assert f.sent[:3] == ["app", "open", "new"] and f.unguarded == [] and "save" == f.sent[-1]
    assert rep["keys"]["wanted"] == rep["keys"]["found"] >= 2 and rep["keys"]["worst_db"] <= PR.DB_TOL and rep["keys"]["worst_frames"] == 0
    assert rep["music_minus_6"]["loudness"]["difference_lu"] == pytest.approx(rep["expected_change"]["change_lu"], abs=0.5) and rep["expected_change"]["change_lu"] <= -1.0
    # what it leaves: the project, open (said in the report); timestamped exports; nothing in the package
    assert rep["left_open"] == rep["project"] and Path(rep["project"]).name.startswith("luigi_b7_compare_") and Path(rep["project"]).parent == owned.resolve()
    assert len(f.exports) == 2 and all(e.parent == owned.resolve() / "exports" and e.name[:8].isdigit() for e in f.exports)
    assert "caption" not in " ".join(f.sent) and not any("createCaptionTrack" in s or "attachProxy" in s for s in f.sent)
    assert HO.verify(keyed["pkg"])["ok"]


@pytest.mark.parametrize("kw, word, sent_export", [
    ({"keys": "none"}, "did not arrive as written", False),          # the XML imported and the keys were ignored
    ({"keys": "clip"}, "did not arrive as written", False),          # keys taken as clip time: moved by the in point
    ({"lose_stem_off": True}, "after import", False),                # both music clips on: the music would play twice
    ({"scale": False}, "not all lowered", True),                     # the level change did nothing
])
def test_live_check_fails_on_what_loudness_alone_would_miss(keyed, owned, kw, word, sent_export):
    f = FakePremiere(keyed["pkg"], owned, **kw)
    with pytest.raises(LC.Failed, match=word) as e:
        LC.keyed_music(keyed["pkg"], owned, send=f)
    assert ("export" in f.sent) is sent_export and f.sent.count("export") <= 1 and "save" not in f.sent and f.unguarded == []
    assert e.value.report["ok"] is False and e.value.report["left_open"] and e.value.report["saved"] is False


def test_live_check_starts_only_with_no_project_open_and_stops_when_the_project_changes(keyed, owned, tmp_path):
    mine = str(Path.home() / "Claude code" / "luigi_b3_run" / "premiere" / "old.prproj")
    for first in ([mine], ["/Users/someone/Documents/Client cut.prproj"]):  # even one of Luigi's own: nothing is saved for anyone
        f = FakePremiere(keyed["pkg"], owned, open_first=first)
        with pytest.raises(PR.Refused, match="open"):
            LC.keyed_music(keyed["pkg"], owned, send=f)
        assert f.sent == ["app", "open"] and f.project is None
    for at in ("import", "export", "scale", "save"):
        f = FakePremiere(keyed["pkg"], owned, switch_at=at)
        with pytest.raises(PR.Stopped):
            LC.keyed_music(keyed["pkg"], owned, send=f)
        assert f.sent[-1] == "open" and f.sent[-2] == at and f.unguarded == []  # the script was refused by its guard, one read, then nothing
    with pytest.raises(PR.Refused, match="not one of Luigi's folders"):
        LC.keyed_music(keyed["pkg"], tmp_path / "elsewhere", send=FakePremiere(keyed["pkg"], owned))


def test_live_check_refuses_a_package_that_cannot_prove_anything(keyed, owned, tmp_path):
    lim = json.loads(C.LIMITS.read_text())
    lim["loudness"]["expected_change_lu"] = 5.0
    lf = tmp_path / "lim.json"
    lf.write_text(json.dumps(lim))
    f = FakePremiere(keyed["pkg"], owned)
    with pytest.raises(PR.Refused, match="too little to tell"):
        LC.keyed_music(keyed["pkg"], owned, send=f, limits_path=lf)
    stem = tmp_path / "stem_pkg"
    shutil.copytree(keyed["pkg"], stem)
    d = doc_of(stem)
    d["sound"]["music"]["mode"] = "stem"
    put(stem, d)
    with pytest.raises(PR.Refused, match="does not verify"):  # a manifest that says stem over an XML with keys: caught before the mode is even read
        LC.keyed_music(stem, owned, send=f)
    assert f.sent == []


def test_live_check_verifies_the_package_before_anything_is_sent(keyed, owned, tmp_path):
    bad = tmp_path / "pkg"
    shutil.copytree(keyed["pkg"], bad)
    (bad / "music" / "bed song.wav").unlink()  # in Premiere this would be a Link Media dialog and a timeout
    f = FakePremiere(bad, owned)
    rep = {}
    with pytest.raises(PR.Refused, match="does not verify"):
        LC.keyed_music(bad, owned, send=f, report=rep)
    assert f.sent == [] and rep["left_open"] is None and rep["ok"] is False
    with pytest.raises(PR.Refused, match="does not verify|not a package"):
        LC.keyed_music(tmp_path / "nothing", owned, send=f)
    assert f.sent == []


class Closer:
    def __init__(self, open_, active, after=None, stall=False):
        self.open, self.active, self.after, self.stall, self.sent = list(open_), active, after, stall, []

    def __call__(self, code):
        self.sent.append(code)
        if "closeDocument" in code:
            if self.stall:
                raise B.BridgeTimeout("no answer")
            assert code.startswith(PR.guard_js(self.active)) and code.endswith(J.CLOSE)  # the check and the close in one evaluation
            self.open = [x for x in self.open if x != self.active] if self.after is None else self.after
            self.active = self.open[-1] if self.open else None
            return {"ok": True}
        return {"active": self.active, "open": list(self.open), "count": len(self.open), "error": None}


def test_keyed_close_closes_only_the_runs_own_project(owned, tmp_path):
    owned.mkdir()
    proj = owned.resolve() / "luigi_b7_compare_20261211-161015.prproj"
    proj.write_text("x")
    (owned / "last_keyed_check.json").write_text(json.dumps({"project": str(proj), "left_open": str(proj)}))
    assert LC.last_project(owned) == proj
    c = Closer([str(proj)], str(proj))
    r = LC.close_project(owned, c)
    assert r["closed"] is True and len(c.sent) == 3 and sum("closeDocument" in x for x in c.sent) == 1
    other = "/Users/someone/Documents/Client cut.prproj"
    for open_, active in (([str(proj), other], str(proj)), ([other], other), ([], None), ([str(proj)], None)):
        c = Closer(open_, active)
        with pytest.raises(PR.Refused, match="Nothing was closed"):
            LC.close_project(owned, c)
        assert len(c.sent) == 1 and "closeDocument" not in c.sent[0]
    with pytest.raises(B.BridgeTimeout):
        LC.close_project(owned, Closer([str(proj)], str(proj), stall=True))
    assert LC.close_project(owned, Closer([str(proj)], str(proj), after=[str(proj)]))["closed"] is False
    # the record must name this run's own project, by its exact pattern, directly in the folder, on disk
    for named, word in ((str(owned.resolve() / "client_cut.prproj"), "not a keyed-check project name"), (str(owned.resolve() / "luigi_probe_20261211-120711.prproj"), "not a keyed-check project name"),
                        (str(tmp_path / "luigi_b7_compare_20261211-161015.prproj"), "not directly inside"), (str(owned.resolve() / "luigi_b7_compare_20991231-000000.prproj"), "not on disk"),
                        (None, "names no project")):
        (owned / "last_keyed_check.json").write_text(json.dumps({"project": named}))
        with pytest.raises(PR.Refused, match=word):
            LC.last_project(owned)
    (owned / "last_keyed_check.json").write_text("not json")
    with pytest.raises(PR.Refused, match="no readable last_keyed_check.json"):
        LC.last_project(owned)
    with pytest.raises(PR.Refused, match="not one of Luigi's folders"):
        LC.last_project(tmp_path / "elsewhere")


def test_keyed_check_cli_says_what_is_left_whatever_stops_it(owned, monkeypatch, capsys):
    proj = str(owned / "luigi_b7_compare_20261211-161015.prproj")

    def run_with(exc, made=True):
        def fake(pkg, work, **kw):
            if made:
                kw["report"].update(project=proj, left_open=proj, saved=False, steps=[{"step": "new project", "ok": True}], ok=False)
            raise exc
        monkeypatch.setattr(LC, "keyed_music", fake)
        monkeypatch.setattr(B, "available", lambda: True)
        code = cli(["premiere", "keyed-check", "/some/package", "--work", str(owned)])
        return code, capsys.readouterr().out
    for exc, word in ((B.BridgeTimeout("90 s"), "Premiere did not answer"), (PR.Stopped("the active project changed"), "the active project changed"),
                      (B.BridgeError("EvalScript error"), "the bridge failed"), (B.BridgeUnavailable("gone"), "the bridge failed"),
                      (LC.Failed("the keys did not arrive", {}), "the keys did not arrive")):
        code, out = run_with(exc)
        assert code == 1 and word in out and "Traceback" not in out, out
        assert f"left open in Premiere, not saved since it was made: {proj}" in out and "luigi premiere keyed-close" in out
        rec = json.loads((owned / "last_keyed_check.json").read_text())
        assert rec["project"] == proj and rec["saved"] is False and word in rec["stopped"]
    # a later run that stops before making a project (here: Premiere did not answer the first read) keeps that record
    code, out = run_with(B.BridgeTimeout("90 s"), made=False)
    assert code == 1 and "no project was made" in out and "the earlier record is kept" in out, out
    assert json.loads((owned / "last_keyed_check.json").read_text())["left_open"] == proj
    assert "Premiere did not answer" in json.loads((owned / "last_keyed_check_no_project.json").read_text())["stopped"]
    (owned / "last_keyed_check.json").write_text(json.dumps({"project": proj, "left_open": None, "saved": True}))  # closed and saved: may be replaced
    run_with(B.BridgeTimeout("90 s"), made=False)
    assert "project" not in json.loads((owned / "last_keyed_check.json").read_text())
    (owned / "last_keyed_check.json").unlink()
    code, out = run_with(PR.Refused("Premiere has a project open"), made=False)
    assert code == 2 and out == "refused: Premiere has a project open\n" and not (owned / "last_keyed_check.json").exists()
    monkeypatch.setattr(B, "available", lambda: False)
    assert cli(["premiere", "keyed-check", "/some/package", "--work", str(owned)]) == 2


def test_keys_arrived_judges_count_value_and_place():
    T = J.TICKS / 30
    clipx = {"in": 15, "level_keys": [(15, 0.0), (22, 0.3), (60, 0.1)]}
    def seen(ticks, gains, inp=15):
        return {"inPoint": inp * T, "level": {"varying": True, "keys": [t * T for t in ticks], "values": [g * J.level_from_db(0.0) for g in gains]}}
    assert LC.keys_arrived(clipx, seen([15, 22, 60], [0.0, 0.3, 0.1]), 30)["ok"]
    assert not LC.keys_arrived(clipx, seen([15, 22], [0.0, 0.3]), 30)["ok"]                      # a key short
    assert not LC.keys_arrived(clipx, seen([15, 22, 60], [0.0, 0.3, 0.2]), 30)["ok"]             # 6 dB out
    assert not LC.keys_arrived(clipx, seen([15, 22, 60], [0.05, 0.3, 0.1]), 30)["ok"]            # silence that is not silent
    assert not LC.keys_arrived(clipx, seen([15, 23, 60], [0.0, 0.3, 0.1]), 30)["ok"]             # a frame out
    lost = LC.keys_arrived(clipx, seen([15, 22, 60], [0.0, 0.3, 0.1], inp=0), 30)                # the in point lost
    assert not lost["ok"] and "in point is frame 0.00; the XML says frame 15" in lost["detail"]
    assert not LC.keys_arrived(clipx, {"inPoint": 15 * T, "level": {"varying": True, "keys": [1, 2, 3], "values": ["a", 1, 2]}}, 30)["ok"]
    assert not LC.keys_arrived(clipx, {"inPoint": 15 * T, "level": {"error": "boom", "varying": True, "keys": [], "values": []}}, 30)["ok"]


def test_scale_level_keys_script_scales_every_key():
    js = J.scale_level_keys("t_9x16", 3, 0, J.gain_from_db(-6.0))
    assert "getKeys()" in js and "setValueAtKey(ks[j],v*0.5011872336272722,true)" in js and "audioTracks[3]" in js and "getValue();" in js


# ---------------------------------------------------------------- live Premiere (opt in)
@pytest.mark.premiere
def test_live_keyed_music_in_premiere():
    """B7.4's proof, through the reviewed check (`luigi premiere keyed-check`, livecheck.keyed_music): it starts only
    when Premiere has no project open, guards every script on its own new project, makes no caption track and attaches
    no proxy. The package is built under ~/Claude code/luigi_b7_work so its media stays online.
    LEFT BEHIND: the project luigi_b7_compare_<time>.prproj, open in Premiere and saved; two exports; the package."""
    if os.environ.get("LUIGI_PREMIERE") != "1" or not B.available():
        pytest.skip("Premiere with the Luigi bridge: set LUIGI_PREMIERE=1 with Premiere open and no project open")
    base = Path.home() / "Claude code" / "luigi_b7_work"
    d = base / "keyed_pkg" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    r = _deliver(d, {"package": {"music": "keys"}}, sound=LOUD)
    rep = LC.keyed_music(Path(r.files["package"]), base / "compare")
    assert rep["ok"], rep["steps"]


def test_the_project_is_named_before_premiere_is_asked_to_make_it(keyed, owned):
    """If newProject is sent and Premiere does not answer, the record still names the project, marked unconfirmed,
    so keyed-close can find it (and close it only when it is the one project open)."""
    f = FakePremiere(keyed["pkg"], owned)

    def send(code):
        if "app.newProject(" in code:
            raise B.BridgeTimeout("90 s")
        return f(code)
    rep = {}
    with pytest.raises(B.BridgeTimeout):
        LC.keyed_music(keyed["pkg"], owned, send=send, report=rep)
    assert rep["project"] and rep["left_open"] == rep["project"] and rep["project_confirmed"] is False and rep["saved"] is False
    assert LC.PROJECT_NAME.fullmatch(Path(rep["project"]).name)
    rep2 = LC.keyed_music(keyed["pkg"], owned, send=FakePremiere(keyed["pkg"], owned))
    assert rep2["project_confirmed"] is True
