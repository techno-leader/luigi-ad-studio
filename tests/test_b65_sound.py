"""B6.5 sound: the plan per beat, the layers built from the footage (room tone, the b-roll's own sound), the designed mix
through the engine, and the critic's sound rules."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b1_fixtures import clip, speechy  # noqa: E402
from b6_fixtures import finish_render  # noqa: E402
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401

from luigi.edit import soundlayers as SL  # noqa: E402
from luigi.edit import synth as S  # noqa: E402
from luigi.editor import critic, material, sound  # noqa: E402
from luigi.editor import policy as policy_mod  # noqa: E402
from luigi.project import sounddesign as SD  # noqa: E402
from luigi.project.schema import rate_of  # noqa: E402
from luigi.project.timebase import AUDIO_RATE  # noqa: E402

SR = S.SR


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12)


def talk(seconds=8.0, bursts=((0.5, 2.0), (3.0, 4.5), (5.5, 7.0)), floor_db=-52.0, seed=3):
    """A take: speech-like bursts over a steady room (noise at floor_db)."""
    r = np.random.default_rng(seed)
    room = r.standard_normal((int(seconds * SR), 2)).astype(np.float32) * 10 ** (floor_db / 20)
    return (speechy(seconds, bursts) + room).astype(np.float32)


# ---------------------------------------------------------------- the layers
def test_room_tone_is_made_from_the_quiet_between_words_and_normalised():
    x = talk()
    spans = SL.quiet_spans(x)
    assert spans and all(b - a >= 0.3 for a, b in spans)
    for a, b in spans:                                 # never inside a burst of speech
        assert not any(a < e and b > s for s, e in ((0.5, 2.0), (3.0, 4.5), (5.5, 7.0)))
    bed, rep = SL.room_tone(x, 12.0)
    assert bed is not None and len(bed) == 12 * SR
    assert rms_db(bed) == pytest.approx(SL.TONE_RMS_DB, abs=0.2) and rep["normalised_rms_db"] == SL.TONE_RMS_DB and rep["windows"] >= 6
    step = int(0.5 * SR)                               # steady: no half second of it stands out
    lv = [rms_db(bed[i:i + step]) for i in range(0, len(bed) - step, step)]
    assert max(lv) - min(lv) < 1.5
    assert abs(float(np.corrcoef(bed[:, 0], bed[:, 1])[0, 1])) < 0.2          # two channels, made apart


def test_the_bed_has_the_rooms_own_spectrum_and_none_of_its_one_off_sounds():
    r = np.random.default_rng(5)
    n = 8 * SR
    t = np.arange(n) / SR
    hum = (0.004 * np.sin(2 * np.pi * 120 * t))[:, None] + r.standard_normal((n, 2)) * 0.0004        # a fridge at 120 Hz over a little hiss
    x = (speechy(8.0, ((0.5, 2.0), (3.0, 4.5), (5.5, 7.0))) + hum).astype(np.float32)
    x[int(2.6 * SR):int(2.6 * SR) + 200] += 0.2        # one click in a pause
    bed, rep = SL.room_tone(x, 6.0)
    assert bed is not None
    spec = np.abs(np.fft.rfft(bed[:, 0]))
    f = np.fft.rfftfreq(len(bed), 1 / SR)
    band = lambda lo, hi: float(np.sqrt((spec[(f >= lo) & (f < hi)] ** 2).mean()))  # noqa: E731
    assert band(110, 130) > 8 * band(1000, 4000), "the hum is in the bed"
    frames = np.abs(bed[: len(bed) // 480 * 480, 0]).reshape(-1, 480).max(axis=1)
    assert frames.max() < 6 * np.median(frames), "the click is not"


def test_no_room_tone_from_digital_silence_wall_to_wall_speech_or_a_gated_recording():
    silent = np.zeros((4 * SR, 2), np.float32)
    assert SL.room_tone(silent, 3.0)[0] is None
    busy = speechy(4.0, ((0.0, 4.0),))
    bed, rep = SL.room_tone(busy, 3.0)
    assert bed is None and "why" in rep
    gated = talk(floor_db=-75.0)                       # a phone's noise gate leaves nothing between the words
    bed, rep = SL.room_tone(gated, 3.0)
    assert bed is None and "noise gate" in rep["why"]


def test_ambience_stem_crossfades_locations_and_borrows_when_a_take_has_no_quiet(tmp_path):
    a = S.write_wav(tmp_path / "a.wav", talk(seed=1))
    b = S.write_wav(tmp_path / "b.wav", talk(floor_db=-40.0, seed=2))
    c = S.write_wav(tmp_path / "c.wav", talk(floor_db=-75.0, seed=4))    # gated: nothing between the words to match
    out = tmp_path / "amb.wav"
    rep = SL.ambience_stem([{"path": a, "start": 0.0, "end": 4.0, "label": "kitchen"}, {"path": b, "start": 4.0, "end": 8.0, "label": "bathroom"},
                            {"path": c, "start": 8.0, "end": 10.0, "label": "car"}], 10.0, out)
    assert rep["made"] == 3 and rep["spans"][2]["borrowed_from"] == "bathroom" and not rep["spans"][2]["made"]
    x = S.decode(out)
    assert len(x) == 10 * SR
    # the two rooms were recorded 12 dB apart; both beds sit at the same level, and the join has no hole and no bump
    assert rms_db(x[SR:3 * SR]) == pytest.approx(SL.TONE_RMS_DB, abs=1.0) and rms_db(x[5 * SR:7 * SR]) == pytest.approx(SL.TONE_RMS_DB, abs=1.0)
    join = rms_db(x[int(3.8 * SR):int(4.2 * SR)])
    assert SL.TONE_RMS_DB - 2.5 < join < SL.TONE_RMS_DB + 2.5
    assert rms_db(x[int(9.95 * SR):]) < SL.TONE_RMS_DB - 3          # it fades out with the film


def test_foley_is_peak_normalised_placed_and_a_silent_piece_is_left_out(tmp_path):
    loud = clip(tmp_path / "pump.mp4", 3.0, (60, 60, 140), bursts=((0.5, 0.8), (1.6, 1.9)))
    quiet = clip(tmp_path / "still.mp4", 3.0, (60, 60, 140), bursts=())
    out = tmp_path / "foley.wav"
    rep = SL.foley_stem([{"path": loud, "src_in": 0.3, "at": 2.0, "dur": 2.0, "label": "pump"}, {"path": quiet, "src_in": 0.0, "at": 5.0, "dur": 2.0, "label": "still"}], 8.0, out)
    assert rep["placed"] == 1 and rep["pieces"][0]["placed"] and rep["pieces"][0]["normalised_peak_db"] == SL.FOLEY_PEAK_DB
    assert not rep["pieces"][1]["placed"] and "silent" in rep["pieces"][1]["why"]
    x = S.decode(out)
    assert len(x) == 8 * SR and 20 * np.log10(np.abs(x).max()) == pytest.approx(SL.FOLEY_PEAK_DB, abs=0.5)
    assert np.abs(x[: int(1.9 * SR)]).max() < 1e-4 and np.abs(x[int(4.2 * SR):]).max() < 1e-4      # only where the cutaway plays


# ---------------------------------------------------------------- the design
def test_design_defaults_limits_and_mix_parameters():
    d = SD.normalise({"bed": {"duck_db": -60}, "room_tone": {"on": False}, "foley": {"under_voice_lu": 1}})
    assert d["bed"]["duck_db"] == -24.0 and d["bed"]["lufs"] == -22.0 and d["room_tone"]["on"] is False and d["foley"]["under_voice_lu"] == 6.0
    p = SD.sound_params(SD.DEFAULT, has_music=False, has_ambience=True, has_product=True)
    assert p["bed"] is None                            # no music in the project: never the synthesised placeholder
    assert p["duck"]["db"] == -8.0 and p["ambience_lufs"] == -40.0 and p["product_lufs"] == -30.0
    assert p["licences"] == {"ambience": "asset:client-footage", "product": "asset:client-footage"}
    assert "bed" not in SD.sound_params(SD.DEFAULT, has_music=True, has_ambience=False, has_product=False)
    assert SD.sound_params({"bed": {"placeholder": True}}, False, False, False).get("bed", "kept") == "kept"


def test_the_sound_plan_says_per_beat_what_is_heard_and_why(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    doc = store.revision(store.project("job")["id"])["doc"]
    des = doc["sound"]["design"]
    assert des["version"] == 1 and des["room_tone"]["on"] and des["cut_whoosh"] is False and des["bed"]["duck_db"] == -8.0
    rows = des["beats"]
    assert [r["beat"] for r in rows] == [b["id"] for b in d["blueprint"]["beats"]]
    for r in rows:
        layers = [h["layer"] for h in r["heard"]]
        assert layers[0] == "voice" and "room_tone" in layers and all(h["why"] and h["level"] for h in r["heard"])
        assert "bed" not in layers                     # the project has no music
    assert any("No music in the project" in n for n in des["notes"])
    # the silent bottle clip is b-roll: its sound is left out and the plan says why
    fol = [h for r in rows for h in r["heard"] if h["layer"] == "foley"]
    assert fol and all(not h["on"] and "left out" in h["why"] for h in fol)
    assert all((it.get("audio") or {}).get("from") == "none" for it in doc["items"].values() if it["track"] == "V2")
    # the end line enters with a soft tick, at the level the plan gives it
    r_ = rate_of(doc)
    title = next(iter(doc["titles"].values()))
    sfx = doc["sound"]["sfx"]
    assert len(sfx) == 1 and sfx[0]["kind"] == "tick" and sfx[0]["gain_db"] == -20.0 and sfx[0]["label"].startswith("type entrance")
    assert abs(sfx[0]["at_sample"] - r_.samples(title["tl"]["in"])) <= AUDIO_RATE // 30
    acc = [h for r in rows for h in r["heard"] if h["layer"] == "accent"]
    assert len(acc) == 1 and acc[0]["on"]
    from luigi.editor import proposals
    assert "sound: voice, room tone, type accents" in proposals.open_proposal(store, store.project("job")["id"])["summary"]


def test_a_cutaway_with_a_sound_of_its_own_keeps_it_and_a_person_can_switch_layers_off(tmp_path, monkeypatch):
    from b6_fixtures import words_for

    j = make_job(tmp_path, monkeypatch)
    try:
        api, store = j["api"], j["store"]
        run = ok(api.call("start_edit_run", {"project": "job"}))
        j["key"] = run["run_key"]
        bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
        p = store.project("job")
        doc = store.revision(p["id"])["doc"]
        mat = material.load(store, p["id"], doc)
        cut = next(b for b in bp["beats"] if b.get("cutaway"))
        aid = cut["cutaway"]["asset"]
        # the bottle clip as analysed is silent
        assert sound.cutaway_sound(mat, aid, 0.0, 2.0)["use"] is False
        # the same clip with a measured sound of its own (a pump at -20 dB for most of it) and nobody talking
        loud = copy.deepcopy(mat)
        n = len(loud["observe"][aid]["obs"]["audio"]["rms_db"])
        loud["observe"][aid]["obs"]["audio"]["rms_db"] = [-20.0] * n
        loud["observe"][aid]["obs"]["audio"]["peaks_db"] = [-8.0] * n
        pl = sound.plan(bp, doc, loud)
        assert pl["cutaway_audio"][cut["id"]] is True and "b-roll sound" in pl["summary"]
        row = next(h for r in pl["rows"] if r["beat"] == cut["id"] for h in r["heard"] if h["layer"] == "foley")
        assert row["on"] and row["can_change"] and "12 dB under the voice" in row["level"]
        # with someone talking in it, it is left out
        talky = copy.deepcopy(loud)
        talky["transcript"][aid] = {"evidence": "x", "words": words_for([(0.2, "welcome back to my channel")])}
        assert "talking" in sound.cutaway_sound(talky, aid, 0.0, 2.0)["why"]
        # the person's changes: this beat's b-roll sound off, no accent on the end line, room tone lower, a deeper dip
        last = bp["beats"][-1]["id"]
        ch = {"off": {"foley": [cut["id"]], "accent": [last]}, "room_tone": {"under_voice_lu": 28}, "bed": {"duck_db": -12}, "junk": 1, "foley": {"hack": 1}}
        pl2 = sound.plan(bp, doc, loud, ch)
        assert pl2["cutaway_audio"][cut["id"]] is False and pl2["sfx"] == [] and pl2["design"]["room_tone"]["under_voice_lu"] == 28.0
        assert pl2["design"]["bed"]["duck_db"] == -12.0 and pl2["design"]["off"] == {"accent": [last], "foley": [cut["id"]]} and "junk" not in pl2["design"]
        assert sound.clean_changes(ch)["foley"] == {}
        # a blueprint carries the changes with it, and the assembly builds from them
        bp["sound"]["changes"] = ch
        from luigi.editor import assemble
        built = assemble.build(bp, doc, loud)
        names = [o["op"] for o in built["ops"]]
        assert names.count("sound.set_design") == 1 and "sfx.add" not in names
        v2 = {o["id"]: o for o in built["ops"] if o["op"] == "item.insert" and o["track"] == "V2"}
        assert v2[built["cutaways"][cut["id"]]]["audio"] == {"from": "none", "role": "none"}
        del bp["sound"]["changes"]
        built = assemble.build(bp, doc, loud)
        v2 = {o["id"]: o for o in built["ops"] if o["op"] == "item.insert" and o["track"] == "V2"}
        assert v2[built["cutaways"][cut["id"]]]["audio"] == {"from": "self", "role": "product"}
    finally:
        j["store"].close()


def test_location_spans_and_foley_pieces_come_from_the_timeline(job):  # noqa: F811
    store = job["store"]
    draft(job)
    doc = store.revision(store.project("job")["id"])["doc"]
    spans = SD.location_spans(doc)
    total = float(rate_of(doc).seconds(doc["sequence"]["duration"]))
    assert len(spans) == 1 and spans[0]["start"] == 0.0 and spans[0]["end"] == pytest.approx(total) and spans[0]["label"] == "take1.mp4"
    assert SD.foley_pieces(doc) == []
    cut = next(i for i, it in doc["items"].items() if it["track"] == "V2")
    doc["items"][cut]["audio"] = {"from": "self", "role": "product"}
    (piece,) = SD.foley_pieces(doc)
    assert piece["item"] == cut and piece["dur"] > 1.0 and piece["at"] > 0


def test_sound_design_is_an_undoable_operation_inside_the_routine_approval(job):  # noqa: F811
    from luigi.agent import approvals
    from luigi.project.diff import changes, describe
    from luigi.project.ops import apply_one
    from luigi.project.schema import validate

    store = job["store"]
    draft(job)
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    before = copy.deepcopy(doc["sound"]["design"])
    assert any(o == "sound.*" for o in approvals.ROUTINE_OPS)
    work = copy.deepcopy(doc)
    undo = apply_one(work, {"op": "sound.set_design", "design": {**before, "room_tone": {"on": False, "under_voice_lu": 22.0}}}, {"kind": "agent", "name": "t"})
    assert work["sound"]["design"]["room_tone"]["on"] is False and not validate(work)
    assert any("Sound plan: room tone" in x and "-> b-roll sound, type accents" in x for x in describe(doc, work, changes(doc, work)))
    for u in undo:
        apply_one(work, u, {"kind": "agent", "name": "t"})
    assert work["sound"]["design"] == before
    apply_one(work, {"op": "sound.set_design", "design": None}, {"kind": "agent", "name": "t"})
    assert "design" not in work["sound"] and not validate(work)
    work["sound"]["design"] = {"version": 7}
    assert any("sound.design" in x for x in validate(work))


# ---------------------------------------------------------------- the critic's sound rules
def _report(tmp: Path, master: Path, **sound_rep) -> None:
    base = {"music": "", "sfx": [], "stems": ["ambience", "dialogue", "mix", "music", "sfx"], "audibility": {}}
    (master.parent / "job_verification.json").write_text(json.dumps({"sound": {**base, **sound_rep}}))


def _inspect(j, master):
    store = j["store"]
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    mat = material.load(store, p["id"], doc)
    from luigi.editor import brief as brief_mod
    pol = policy_mod.for_project(doc)
    b = brief_mod.interpret(doc, pol)["brief"]
    return critic.inspect(doc, mat, b, pol, master), doc


def test_a_cut_built_before_sound_plans_is_left_alone_and_a_policy_can_switch_the_sound_rules_off(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    master = finish_render(store, w["render"]["job"], job["tmp"])
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    # a B6-era or hand-built cut: no plan, and the render's report shows the mix's own defaults. It is not nagged.
    old = copy.deepcopy(doc)
    old["sound"].pop("design")
    old["sound"]["sfx"] = []
    _report(job["tmp"], master, music="luigi synth bed (placeholder)", sfx=[{"at": 2.0, "kind": "whoosh", "why": "cut 1"}, {"at": 5.0, "kind": "whoosh", "why": "cut 2"}])
    assert critic.sound_defects(old, rate_of(old), master, None, True) == []
    # the planned cut, with a report that matches its plan, has no sound defect
    _report(job["tmp"], master)
    rep, _ = _inspect(job, master)
    assert not [x for x in rep["defects"] if x["code"].startswith("sound_")], rep["defects"]
    # a brand policy that switches the sound rules off is obeyed
    _report(job["tmp"], master, stems=["dialogue", "mix"])
    assert [x["code"] for x in critic.sound_defects(doc, rate_of(doc), master, {"lufs": -20.0}, True)] == ["sound_stems", "sound_room_tone", "sound_master_loudness"]
    assert critic.sound_defects(doc, rate_of(doc), master, {"lufs": -20.0}, True, {"rules": {"sound_designed": False, "loudness_on_master": False}}) == []
    assert [x["code"] for x in critic.sound_defects(doc, rate_of(doc), master, {"lufs": -20.0}, True, {"rules": {"loudness_on_master": False}})] == ["sound_stems", "sound_room_tone"]


def test_the_critic_checks_each_sound_rule_against_the_render(job):  # noqa: F811
    store = job["store"]
    run, d, w = draft(job)
    master = finish_render(store, w["render"]["job"], job["tmp"])
    p = store.project("job")
    doc = store.revision(p["id"])["doc"]
    r = rate_of(doc)
    codes = lambda D: sorted(x["code"] for x in D)  # noqa: E731

    # a title with no accent, unless the person switched that accent off
    quiet = copy.deepcopy(doc)
    quiet["sound"]["sfx"] = []
    _report(job["tmp"], master)
    D = critic.sound_defects(quiet, r, master, None, True)
    assert codes(D) == ["sound_type_accent"] and D[0]["repair"]["ops"][0]["kind"] == "tick"
    off = copy.deepcopy(quiet)
    last = off["sound"]["design"]["beats"][-1]["beat"]
    off["sound"]["design"]["off"] = {"accent": [last]}
    assert critic.sound_defects(off, r, master, None, True) == []

    # an effect louder than an accent under a voice
    loud = copy.deepcopy(doc)
    loud["sound"]["sfx"][0]["gain_db"] = -3.0
    D = critic.sound_defects(loud, r, master, None, True)
    assert codes(D) == ["sound_fx_level"] and D[0]["repair"]["ops"] == [{"op": "sfx.set", "id": loud["sound"]["sfx"][0]["id"], "gain_db": -14.0}]

    # what the render's own report shows
    _report(job["tmp"], master, music="luigi synth bed (placeholder)", sfx=[{"at": 1.0, "kind": "whoosh", "why": "cut 1"}], stems=["dialogue", "mix", "sfx"],
            audibility={"speech_lufs": -14.0, "product_lufs": -17.0, "music_below_speech_lu": 3.0})
    withmusic = copy.deepcopy(doc)
    withmusic["sound"]["music"] = {"asset": next(iter(doc["assets"])), "start_sample": 0, "gain_db": -18.0}
    D = critic.sound_defects(withmusic, r, master, {"lufs": -19.5}, True)
    assert codes(D) == ["sound_bed_level", "sound_cut_whoosh", "sound_foley_level", "sound_master_loudness", "sound_placeholder_bed", "sound_room_tone", "sound_stems"]
    by = {x["code"]: x for x in D}
    assert by["sound_stems"]["severity"] == "hard" and "music" in by["sound_stems"]["message"]
    assert by["sound_bed_level"]["repair"]["ops"][0]["design"]["bed"]["lufs"] < doc["sound"]["design"]["bed"]["lufs"]
    assert by["sound_room_tone"]["alternatives"] and by["sound_room_tone"]["repair"] is None
    assert by["sound_foley_level"]["repair"]["ops"][0]["design"]["foley"]["under_voice_lu"] == 18.0
    # a plan that asks for the whoosh and the placeholder is not told off for them
    asked = copy.deepcopy(doc)
    asked["sound"]["design"]["cut_whoosh"] = True
    asked["sound"]["design"]["bed"]["placeholder"] = True
    _report(job["tmp"], master, music="luigi synth bed (placeholder)", sfx=[{"at": 1.0, "kind": "whoosh", "why": "cut 1"}])
    assert critic.sound_defects(asked, r, master, {"lufs": -14.2}, True) == []


def test_the_repair_of_a_missing_accent_goes_through_the_loop_as_any_repair_does(job):  # noqa: F811
    api, store = job["api"], job["store"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    job["key"] = run["run_key"]
    bp = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    bp["sound"]["changes"] = {"type_accent": {"on": False}}
    ok(pc(job, blueprint=bp))
    doc = store.revision(store.project("job")["id"])["doc"]
    assert doc["sound"]["sfx"] == [] and doc["sound"]["design"]["type_accent"]["on"] is False
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    assert not [x for x in rep["defects"] if x["code"].startswith("sound_")]            # switched off in the plan: not a defect
    # an agent's blueprint that places the plan but loses the accent (its own sfx list is empty and the title moved):
    # the critic offers the accent, and the repair is proposed like any other, against the critic's report
    bp2 = ok(api.call("draft_blueprint", {"project": "job"}))["blueprint"]
    ok(pc(job, blueprint=bp2))
    doc = store.revision(store.project("job")["id"])["doc"]
    (acc,) = doc["sound"]["sfx"]
    from luigi.project.service import Service
    Service(store).apply("job", store.project("job")["head"], [{"op": "sfx.remove", "id": acc["id"]}], actor={"kind": "system", "name": "test"}, reason="accent lost")
    rep = ok(api.call("inspect_revision", {"project": "job"}))
    (miss,) = [x for x in rep["defects"] if x["code"] == "sound_type_accent"]
    assert miss["repair"]["ops"][0]["op"] == "sfx.add" and miss["repair"]["ops"][0]["gain_db"] == -20.0


# ---------------------------------------------------------------- the mix itself
@pytest.mark.slow
def test_a_designed_mix_has_no_placeholder_sounds_and_sets_each_layer_against_the_voice(tmp_path):
    from luigi.edit.contract import run

    cache = tmp_path / "cache"
    bursts = ((0.4, 2.2), (3.0, 4.6), (5.6, 7.4))
    S.write_wav(tmp_path / "v.wav", talk(8.0, bursts))
    src = clip(tmp_path / "talk.mp4", 8.0, (150, 110, 90), bursts=bursts)
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": [{"word": f"w{i}", "start": a, "end": b} for i, (a, b) in enumerate(bursts)]}))
    amb = SL.ambience_stem([{"path": tmp_path / "v.wav", "start": 0.0, "end": 8.0}], 8.0, tmp_path / "amb.wav")
    assert amb["made"] == 1
    pump = clip(tmp_path / "pump.mp4", 3.0, (60, 60, 140), bursts=((0.2, 0.5), (1.2, 1.5)))
    fol = SL.foley_stem([{"path": pump, "src_in": 0.0, "at": 2.3, "dur": 0.6}], 8.0, tmp_path / "foley.wav")
    assert fol["placed"] == 1
    params = {**SD.sound_params(SD.DEFAULT, has_music=False, has_ambience=True, has_product=True), "cuts": [2.6, 5.0],
              "sfx": {"cuts": "", "events": [{"at": 5.5, "kind": "tick", "db": -20.0}]}}
    r = run("sound", {"src": src, "transcript": tr, "ambience": tmp_path / "amb.wav", "product": tmp_path / "foley.wav"}, params, cache_root=cache)
    rep = json.loads(Path(r.files["report"]).read_text())
    assert rep["music"] == "" and "luigi/synth-music" not in r.models          # no placeholder bed
    assert [e["kind"] for e in rep["sfx"]] == ["tick"]                          # the accent, and no whoosh on the two cuts
    assert abs(r.metrics["muxed_lufs"] + 14) <= 0.5 and r.metrics["muxed_tp"] <= -1.0   # loudness on the muxed file
    assert {"stem_dialogue", "stem_music", "stem_sfx", "stem_ambience", "stem_product"} <= set(r.files)
    assert rep["stems_null_db"] < -20, "dialogue + music + sfx is the mix: the room tone and b-roll sound are inside the sfx stem, not extra"
    rest = S.decode(r.files["stem_sfx"]) - S.decode(r.files["stem_ambience"]) - S.decode(r.files["stem_product"])     # what is left is the accent alone
    tick_at = int(5.5 * SR)
    assert rms_db(rest[: tick_at - SR // 10]) < -90 and rms_db(rest[tick_at: tick_at + SR // 20]) > -60
    lv = rep["roles"]["levels"]
    assert lv["ambience"]["target"] == -40.0 and lv["product"]["target"] == -30.0 and lv["dialogue"]["target"] == -18.0
    dlg, amb_s = S.decode(r.files["stem_dialogue"]), S.decode(r.files["stem_ambience"])
    from luigi.media import audio as A
    gap = A.measure(r.files["stem_dialogue"])["I"] - A.measure(r.files["stem_ambience"])["I"]
    assert 18.0 <= gap <= 26.0, gap                                             # the room tone sits about 22 LU under the voice
    assert len(dlg) == len(amb_s)
    # the default mix of the same cut, for contrast: a placeholder bed and a whoosh per cut
    d = run("sound", {"src": src, "transcript": tr}, {"cuts": [2.6, 5.0]}, cache_root=cache)
    drep = json.loads(Path(d.files["report"]).read_text())
    assert drep["music"].startswith("luigi synth bed") and [e["kind"] for e in drep["sfx"]] == ["whoosh", "whoosh"]
