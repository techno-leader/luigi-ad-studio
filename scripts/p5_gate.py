"""P5 gate: one short ad from the golden clips, end to end through the engine (P1 transcript and beats, P4 colour and
reframe, P5 type, sound and deliver), staged on this machine's disk. Copy the staged folder to OneDrive afterwards
(ditto --noclone) and write its MANIFEST.tsv there.

    python scripts/p5_gate.py ~/Claude\\ code/luigi_p5_gate/Luigi_Editing_Engine_P5_20Nov26
    python scripts/p5_gate.py <stage> Luigi_Editing_Engine_P5_20Nov26/v2_24Nov26    # a subfolder of an existing pack

Needs the golden clips (luigi edit golden fetch) and the ML environment (transcript, beats, saliency). No paid calls.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from luigi.edit import golden, run
from luigi.edit import synth as S

OD_MAC = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
OD_WIN = "D:/OneDrive - Transformative Ventures Pvt. Ltd"


def main(stage: Path, od_rel: str | None = None) -> None:
    t0 = time.time()
    G = golden.folder()
    clip = {k: G / f"{k}.mp4" for k in ("cleo_bathroom_window", "bea_closet_bottle", "pump_macro", "application_split")}
    stage.mkdir(parents=True, exist_ok=True)
    steps = stage / "05_steps"
    steps.mkdir(exist_ok=True)
    log = {}

    # P4 colour: Cleo on the skin line (she is the hero), Bea and the application close-up matched to her
    graded = {}
    for k, hero in (("cleo_bathroom_window", None), ("bea_closet_bottle", "cleo_bathroom_window"), ("application_split", "cleo_bathroom_window")):
        ins = {"src": clip[k]}
        if hero:
            ins["hero"] = clip[hero]
        r = run("colour", ins, {})
        graded[k] = r.files["graded"]
        log[f"colour {k}"] = {"seconds": r.seconds, "cached": r.cached, "metrics": {m: r.metrics.get(m) for m in ("skin_hue_before", "skin_hue_after", "skin_de_before", "skin_de_after", "lighting") if m in r.metrics}}
        d = steps / f"colour_{k}"
        d.mkdir(exist_ok=True)
        for f in ("compare", "match"):
            if f in r.files:
                shutil.copy(r.files[f], d / Path(r.files[f]).name)
    graded["pump_macro"] = clip["pump_macro"]  # the product macro is studio-lit and graded already: left as shot

    # P4 time: a 4:5 reframe of every graded clip (face-led, else the most interesting window), for the feed master
    framed = {}
    for k, g in graded.items():
        r = run("time", {"src": g}, {"aspect": "4:5", "interp": "blend", "audio": "none"})
        framed[k] = r.files["video"]
        log[f"reframe 4:5 {k}"] = {"seconds": r.seconds, "cached": r.cached}
        if "strip" in r.files:
            shutil.copy(r.files["strip"], steps / f"reframe_4x5_{k}.jpg")

    # music: our synthesised placeholder bed, beats found by P1 beats inside sound
    work = Path.home() / "Claude code/luigi_p5_gate/_work"
    work.mkdir(parents=True, exist_ok=True)
    bed, _, _ = S.music_bed(16.0, bpm=100, seed=5)
    music = S.write_wav(work / "placeholder_bed_100bpm.wav", bed)

    # V1 picture from the graded files; dialogue from the original clips (v9, v10), same time base
    slots = {"v1": graded["cleo_bathroom_window"], "v2": graded["bea_closet_bottle"], "v3": graded["pump_macro"], "v4": graded["application_split"],
             "v5": framed["cleo_bathroom_window"], "v6": framed["bea_closet_bottle"], "v7": framed["pump_macro"], "v8": framed["application_split"],
             "v9": clip["cleo_bathroom_window"], "v10": clip["bea_closet_bottle"]}
    edl = {"fps": 30, "events": [
        {"clip": {"9:16": "v1", "4:5": "v5"}, "in": 0.1, "out": 5.8, "audio": "v9", "label": "cleo hook"},
        {"clip": {"9:16": "v2", "4:5": "v6"}, "in": 0.2, "out": 3.45, "audio": "v10", "label": "bea proof"},
        {"clip": {"9:16": "v3", "4:5": "v7"}, "in": 0.0, "out": 2.4, "audio": None, "label": "pump end card"}],
        "cutaways": [{"clip": {"9:16": "v4", "4:5": "v8"}, "in": 0.6, "at": 3.3, "dur": 1.4, "label": "application"}]}
    edl_path = work / "edl.json"
    edl_path.write_text(json.dumps(edl, indent=1), encoding="utf-8")

    pkg_root = (od_rel or stage.name) + "/02_premiere_package"  # where the pack will sit under OneDrive
    params = {"name": "solaaya_p5", "aspects": ["9:16", "4:5"],
              "type": {"emphasis": ["soft", "melts", "amazing"], "titles": [{"text": "Shop Solaaya", "start": 9.0, "end": 11.35, "y": 0.42}]},
              "sound": {"music_licence": "luigi/synth-music", "sfx": {"cuts": "whoosh", "events": [{"at": "cut:4", "kind": "hit", "db": -11, "snap": 0.15}]}},
              "xml_roots": {"mac": str(OD_MAC / pkg_root), "win": f"{OD_WIN}/{pkg_root}"}}
    ups = set()
    for k in ("cleo_bathroom_window", "bea_closet_bottle", "application_split"):
        ups |= set(run("colour", {"src": clip[k], **({"hero": clip["cleo_bathroom_window"]} if k != "cleo_bathroom_window" else {})}, {}).models)
    for g in graded.values():
        ups |= set(run("time", {"src": g}, {"aspect": "4:5", "interp": "blend", "audio": "none"}).models)
    params["upstream"] = sorted(ups)
    ins = {"edl": edl_path, "music": music, **slots}
    r = run("deliver", ins, params)
    log["deliver"] = {"seconds": r.seconds, "cached": r.cached, "metrics": r.metrics, "qc": r.qc}

    # stage the pack
    m = stage / "01_masters"
    m.mkdir(exist_ok=True)
    for f in Path(r.files["masters"]).iterdir():
        shutil.copy(f, m / f.name)
    for k in ("strip_9x16", "strip_4x5"):
        shutil.copy(r.files[k], m / f"solaaya_p5_{k}.jpg")
    shutil.copy(r.files["srt"], m / Path(r.files["srt"]).name)
    pk = stage / "02_premiere_package"
    if pk.exists():
        shutil.rmtree(pk)
    shutil.copytree(r.files["package"], pk)
    shutil.copy(r.files["verification"], stage / "verification.json")
    snd = stage / "04_sound"
    snd.mkdir(exist_ok=True)
    shutil.copy(r.files["mix_plot"], snd / "mix.png")
    shutil.copy(music, snd / music.name)
    ver = json.loads(Path(r.files["verification"]).read_text(encoding="utf-8"))
    ty = stage / "03_type"
    ty.mkdir(exist_ok=True)
    cache = Path(r.files["verification"]).parent.parent.parent
    for sr in ver["subruns"]:
        if sr["capability"].startswith("type"):
            tag = sr["capability"].split()[1].replace(":", "x")
            src = cache / "type" / sr["key"]
            for f in ("strip.jpg", "safe.json", "captions.json"):
                if (src / f).exists():
                    shutil.copy(src / f, ty / f"{tag}_{f}")
        if sr["capability"] == "sound":
            shutil.copy(cache / "sound" / sr["key"] / "sound.json", snd / "sound.json")
    log["total_seconds"] = round(time.time() - t0, 1)
    (stage / "gate_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"ok": ver["ok"], "failed": [c["check"] for c in ver["checks"] if not c["ok"]], "seconds": log["total_seconds"]}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), sys.argv[2] if len(sys.argv) > 2 else None)
