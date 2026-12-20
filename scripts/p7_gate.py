"""P7 gate (Part 1.5, product-safe foundations): matte, colour, reframe, sound and the freeze check on footage without a
person, run on today's main and on this branch with the same inputs, staged on this machine's disk.

    python scripts/p7_gate.py prep                 # sound sources from the generated film's stems, transcripts
    PYTHONPATH=<main checkout> LUIGI_CACHE=<cache_main> python scripts/p7_gate.py run main
    PYTHONPATH=<this checkout> LUIGI_CACHE=<cache_p7>   python scripts/p7_gate.py run p7
    python scripts/p7_gate.py report               # comparisons, sheets, reel cards, README, MANIFEST

Stage: LUIGI_P7_STAGE (default ~/Claude code/luigi_p7_gate). Needs the golden clips and the ML environment. No paid
calls. Clips tex_k_11 and lv_0 have unconfirmed rights: internal gate only, never a client-facing demo.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
GEN = OD / "Video_Studio/projects/2026-09_solaaya_generated"
GEN_EXP = GEN / "EXPORTS/V1_third_bottle"
MUSIC = GEN / "01_story/music/g1_1_acoustic_guitar_preview30.m4a"
LOOK = Path.home() / "Claude code/luigi_look_refs/warm_soft_ad_ritual.png"
STAGE = Path(os.environ.get("LUIGI_P7_STAGE") or Path.home() / "Claude code/luigi_p7_gate")

BROLL = ["solaaya_rosh_hashannah_video_bal_mirasa_1e64e1", "tex_k_11_759904", "lv_0_20251120093526_770461", "solaaya_pump_vertical_acc964",
         "full_shot_6b_5fe4e6", "without_text_on_the_final_frame_e2be9c", "pump_macro", "application_split", "ai_kling_s3", "working_cut_16x9"]
SHORT = {"solaaya_rosh_hashannah_video_bal_mirasa_1e64e1": "rosh_grid", "tex_k_11_759904": "tex_k_oil", "lv_0_20251120093526_770461": "lv0_shoulder",
         "solaaya_pump_vertical_acc964": "pump_hands", "full_shot_6b_5fe4e6": "packshot_6b", "without_text_on_the_final_frame_e2be9c": "nora_dropper",
         "pump_macro": "pump_macro", "application_split": "application_split", "ai_kling_s3": "ai_kling_s3", "working_cut_16x9": "working_cut_16x9",
         "ava_hair_bottle": "ava_bottle", "bea_closet_bottle": "bea_bottle"}
PROMPT = {"solaaya_rosh_hashannah_video_bal_mirasa_1e64e1": "bottle", "tex_k_11_759904": "oil drop", "lv_0_20251120093526_770461": "person",
          "solaaya_pump_vertical_acc964": "hand", "full_shot_6b_5fe4e6": "bottle", "without_text_on_the_final_frame_e2be9c": "hand",
          "pump_macro": "bottle", "application_split": "hand", "ai_kling_s3": "arm", "working_cut_16x9": "bottle"}
SEED = {"without_text_on_the_final_frame_e2be9c": 18, "working_cut_16x9": 100}  # the hand enters at about 1.2 s: seed the prompt on a frame where it is seen (12 fps)
WINDOWS = {"asmr": (4.7, 10.9), "ducking": (0.0, 10.0), "layered": (3.0, 12.0)}  # the generated film's timeline (s)


MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "luigi/edit/golden.json").read_text(encoding="utf-8"))["clips"]  # this branch's (main lacks P7's clips)


def clip(cid: str) -> Path:
    p = Path(os.environ.get("LUIGI_GOLDEN") or Path.home() / "Claude code" / "luigi_golden") / f"{cid}.mp4"
    if not p.is_file():
        raise SystemExit(f"golden clip {cid} missing: luigi edit golden fetch")
    return p


def size_of(cid: str) -> tuple[int, int]:
    c = next(x for x in MANIFEST if x["id"] == cid)
    return tuple(c.get("size", [1080, 1920]))


# ---------------------------------------------------------------- prep: sound sources
def prep() -> None:
    from luigi.edit import run
    from luigi.media import ffmpeg
    from luigi.safety import media_arg

    src = STAGE / "sources"
    src.mkdir(parents=True, exist_ok=True)
    master = GEN_EXP / "V1_G1_master_9x16.mp4"
    stems = {k: GEN_EXP / "AUDIO" / f"V1_G1_{k}.wav" for k in ("narrator", "sfx", "ambience")}
    out: dict = {"music": str(MUSIC)}
    for name, (a, b) in WINDOWS.items():
        d = b - a
        pic = src / f"{name}_picture.mp4"
        ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{a}", "-t", f"{d}", "-i", media_arg(master), "-an", "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", media_arg(pic)])
        wav = {}
        for k, p in stems.items():
            wav[k] = src / f"{name}_{k}.wav"
            ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{a}", "-t", f"{d}", "-i", media_arg(p), "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le", media_arg(wav[k])])

        def mux(audio: Path, tag: str) -> Path:
            o = src / f"{name}_{tag}.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(pic), "-i", media_arg(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s24le",
                        "-shortest", media_arg(o.with_suffix(".mov"))])
            return o.with_suffix(".mov")
        premix = src / f"{name}_premix.wav"
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(wav["narrator"]), "-i", media_arg(wav["sfx"]), "-i", media_arg(wav["ambience"]),
                    "-filter_complex", "[0:a][1:a][2:a]amix=inputs=3:normalize=0[a]", "-map", "[a]", "-c:a", "pcm_s24le", media_arg(premix)])
        out[name] = {"picture": str(pic), **{k: str(v) for k, v in wav.items()}, "premix": str(premix),
                     "with_sfx": str(mux(wav["sfx"], "with_sfx")), "with_narrator": str(mux(wav["narrator"], "with_narrator")),
                     "with_premix": str(mux(premix, "with_premix"))}
        tr = run("transcript", {"src": Path(out[name]["with_narrator"])}, {})
        out[name]["transcript"] = str(tr.files["transcript"]) if "transcript" in tr.files else str(next(iter(tr.files.values())))
        print(name, "words", len(json.loads(Path(out[name]["transcript"]).read_text()).get("words", [])), flush=True)
    (src / "sources.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- jobs (the same on both codebases; p7-only keys dropped on main)
def jobs(code: str) -> list[dict]:
    s = json.loads((STAGE / "sources" / "sources.json").read_text())
    p7 = code == "p7"
    J: list[dict] = []
    if p7:
        for cid in BROLL:
            w, h = size_of(cid)
            sc = 960 / max(w, h)
            J.append({"cap": "matte", "name": f"matte_{SHORT[cid]}", "inputs": {"src": str(clip(cid))},
                      "params": {"objects": [{"prompt": PROMPT[cid], **({"frame": SEED[cid]} if cid in SEED else {})}], "fps": 12, "width": int(w * sc) // 2 * 2, "height": int(h * sc) // 2 * 2,
                                 "cutout": False, "strip": 4}})
    # colour: a reference look on every b-roll clip (skin_protect only matters there), product colours measured in report
    for cid in BROLL:
        J.append({"cap": "colour", "name": f"look_{SHORT[cid]}", "inputs": {"src": str(clip(cid)), "hero": str(LOOK)},
                  "params": {"method": "look", "samples": 8}})
    if p7:  # a look that holds the declared product colour (the amber of the working cut's bottle and oil) on its neutral match
        J.append({"cap": "colour", "name": "look_working_cut_16x9_protect", "inputs": {"src": str(clip("working_cut_16x9")), "hero": str(LOOK)},
                  "params": {"method": "look", "samples": 8, "product_colours": [{"name": "amber", "hex": "#765834"}], "product_protect": 1.0}})
    # colour: matches where white balance can chase the product (no neutrals) and skin-line rotation near a label
    for cid, hero in (("tex_k_11_759904", "ava_hair_bottle"), ("application_split", "cleo_bathroom_window"), ("pump_macro", "bea_closet_bottle")):
        J.append({"cap": "colour", "name": f"match_{SHORT[cid]}", "inputs": {"src": str(clip(cid)), "hero": str(clip(hero))}, "params": {"samples": 8}})
    for cid in ("ava_hair_bottle", "bea_closet_bottle"):
        J.append({"cap": "colour", "name": f"skinline_{SHORT[cid]}", "inputs": {"src": str(clip(cid))}, "params": {"samples": 8}})
    # time: a reframe of every b-roll clip (16:9 to 9:16, the rest to 4:5), the grid also to 1:1, and controls
    for cid in BROLL:
        asp = "9:16" if cid == "working_cut_16x9" else "4:5"
        J.append({"cap": "time", "name": f"reframe_{SHORT[cid]}", "inputs": {"src": str(clip(cid))}, "params": {"aspect": asp, "interp": "nearest", "audio": "none"}})
    J.append({"cap": "time", "name": "reframe_rosh_grid_1x1", "inputs": {"src": str(clip(BROLL[0]))}, "params": {"aspect": "1:1", "interp": "nearest", "audio": "none"}})
    J.append({"cap": "time", "name": "control_working_cut_centre", "inputs": {"src": str(clip("working_cut_16x9"))},
              "params": {"aspect": "9:16", "interp": "nearest", "audio": "none", "follow": "faces", "camera": "lock"}})
    if p7:
        J.append({"cap": "time", "name": "control_rosh_grid_panes_off", "inputs": {"src": str(clip(BROLL[0]))},
                  "params": {"aspect": "1:1", "interp": "nearest", "audio": "none", "panes": "off"}})
        J.append({"cap": "time", "name": "target_pump_hand_then_bottle", "inputs": {"src": str(clip("solaaya_pump_vertical_acc964"))},
                  "params": {"aspect": "1:1", "interp": "nearest", "target": [{"prompt": "hand", "from": 0.0, "to": 2.8}, {"prompt": "bottle", "from": 2.8, "land": True}]}})
    # sound: b-roll with product sound only, narrator over music, the layered mix, and a finished film's own music
    lic = "asset:pixabay-music" if p7 else "asset:client-footage"  # main's registry has no entry for the Pixabay track: a stand-in name only
    base = {"music_licence": lic, "sfx": {"cuts": ""}}
    a, d, ly = s["asmr"], s["ducking"], s["layered"]
    J.append({"cap": "sound", "name": "sound_asmr", "inputs": {"src": a["with_sfx"], "music": s["music"]}, "params": dict(base)})
    J.append({"cap": "sound", "name": "sound_ducking", "inputs": {"src": d["with_narrator"], "music": s["music"], "transcript": d["transcript"]}, "params": dict(base)})
    if p7:
        J.append({"cap": "sound", "name": "sound_layered", "inputs": {"src": ly["picture"], "music": s["music"], "transcript": ly["transcript"], "voice": ly["narrator"],
                                                                     "product": ly["sfx"], "ambience": ly["ambience"]},
                  "params": dict(base, licences={"voice": "asset:fal-elevenlabs-voice", "product": "asset:fal-elevenlabs-sfx", "ambience": "asset:fal-elevenlabs-sfx"})})
    else:
        J.append({"cap": "sound", "name": "sound_layered", "inputs": {"src": ly["with_premix"], "music": s["music"], "transcript": ly["transcript"]}, "params": dict(base)})
    J.append({"cap": "sound", "name": "sound_rosh_film_music", "inputs": {"src": str(clip(BROLL[0]))}, "params": {"sfx": {"cuts": ""}}})
    # deliver: the packshot, then a 3 s still of its last frame (a held packshot), with and without the hold declared
    still = STAGE / "sources" / "packshot_still.mp4"
    if not still.is_file():
        from luigi.media import ffmpeg
        from luigi.safety import media_arg

        png = still.with_suffix(".png")
        ffmpeg.frame_at(clip("full_shot_6b_5fe4e6"), 5.0, png, 1080)
        ffmpeg.run(["-y", "-loglevel", "error", "-loop", "1", "-i", media_arg(png), "-t", "3", "-r", "24", "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", media_arg(still)])
    for hold in ((False, True) if p7 else (False,)):
        edl = STAGE / code / f"edl_still_{'hold' if hold else 'plain'}.json"
        edl.parent.mkdir(parents=True, exist_ok=True)
        edl.write_text(json.dumps({"fps": 24, "events": [{"clip": "v1", "in": 0.0, "out": 3.0, "label": "packshot"},
                                                         {"clip": "v2", "in": 0.0, "out": 3.0, "label": "held packshot", **({"hold": True} if hold else {})}]}))
        J.append({"cap": "deliver", "name": f"deliver_still_{'hold' if hold else 'plain'}", "inputs": {"edl": str(edl), "v1": str(clip("full_shot_6b_5fe4e6")), "v2": str(still)},
                  "params": {"name": f"still_{'hold' if hold else 'plain'}", "aspects": ["9:16"], "fps": 24, "prores": False}})
    return J


def run_code(code: str) -> None:
    from luigi.edit import run

    out_dir = STAGE / code
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "results.json"
    res = json.loads(res_p.read_text()) if res_p.is_file() else {}
    force = {x for x in os.environ.get("LUIGI_P7_FORCE", "").split(",") if x}  # jobs to run again with --force (after a code change)
    for j in jobs(code):
        if j["name"] in res and not res[j["name"]].get("error") and j["name"] not in force:
            continue
        t0 = time.time()
        ins = {k: Path(v) for k, v in j["inputs"].items()}
        try:
            r = run(j["cap"], ins, j["params"], force=j["name"] in force)
            res[j["name"]] = {"cap": j["cap"], "params": j["params"], "inputs": j["inputs"], "files": {k: str(v) for k, v in r.files.items()},
                              "metrics": r.metrics, "qc": r.qc, "seconds": round(time.time() - t0, 1), "cached": r.cached, "models": r.models}
            print(f"{code} {j['name']}: ok={r.qc.get('ok')} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001  a failed job is recorded and the gate goes on
            res[j["name"]] = {"cap": j["cap"], "params": j["params"], "inputs": j["inputs"], "error": f"{type(e).__name__}: {e}",
                              "trace": traceback.format_exc()[-1500:]}
            print(f"{code} {j['name']}: ERROR {e}", flush=True)
        res_p.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prep":
        prep()
    elif cmd == "run":
        run_code(sys.argv[2])
    elif cmd == "report":
        from p7_report import report  # scripts/p7_report.py

        report(STAGE)
    else:
        raise SystemExit(__doc__)
