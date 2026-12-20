"""Build the taste benchmark cases: evals/taste/cases.jsonl, products.json, and derived media under evals/taste/media.

Real cases are review-page files the creative director rejected (with the note) or approved. Synthetic cases mutate an
approved master with one known defect (freeze, frozen ending, dead air, letterbox) to test the frame layer.
Paths in cases.jsonl are relative to the OneDrive root (the folder that holds Luigi_Video_Studio_2).

Usage: python evals/build/make_cases.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
sys.path.insert(0, str(REPO))
from luigi.media import ffmpeg  # noqa: E402
from luigi.safety import media_arg  # noqa: E402

VS = "Video_Studio/projects"
AV = f"{VS}/2026-09_solaaya_avatar/01_story/boards"
GE = f"{VS}/2026-09_solaaya_generated/01_story/boards"
S26 = "NOVA_Video_Ads_Sep26"
BAL = "solaaya:body_booster"

PRODUCTS = {
    BAL: {"refs": ["Luigi_Video_Studio_2/workspace/brands/solaaya/assets/pump.jpg",
                   "Luigi_Video_Studio_2/workspace/brands/solaaya/assets/hero.jpg"],
          "describe": "Solaaya Black Lentil Body Booster: a 100 ml dark amber glass bottle, about 14 cm tall, with a short "
                      "black treatment pump (ribbed black collar, short black actuator; not a tall lotion pump, not a "
                      "spray) and a black label printed with a large orange and yellow sunflower illustration. It ships "
                      "in a black cylindrical tube with the same sunflower artwork. It is a body oil: a few drops of "
                      "clear golden oil, absorbed into skin."},
}

REJECTED = [
    ("av_A1_3_v1", f"{AV}/A1_3_v1.png", "PF2", "place the label on the bottle correctly"),
    ("av_A1_5_v1", f"{AV}/A1_5_v1.png", "PF1", "the bottle pump is not right"),
    ("av_A1_6_v1", f"{AV}/A1_6_v1.png", "PF1", "the bottle pump is not right"),
    ("av_A1_3_v2", f"{AV}/A1_3_v2.png", "PF1", "bottle pump is not correct"),
    ("av_A1_2_v4", f"{AV}/A1_2_v4.png", "RE3", "the same person touching her arm won't look like this"),
    ("av_A1_4_v4", f"{AV}/A1_4_v4.png", "PF1", "make the storyboard visual properly with proper solaaya pump"),
    ("av_A1_5_v4", f"{AV}/A1_5_v4.png", "PF3", "the size of the bottle is not correct"),
    ("ge_G1_1", f"{GE}/G1_1.png", "PF1,PF5,TY3", "the solaaya bottle pump is different; the face wash tube shouldn't have "
                                                 "solaaya packaging design; the text on the image is very light"),
    ("ge_G1_2", f"{GE}/G1_2.png", "PF1", "the pump should be correct like solaaya's actual image"),
    ("ge_G1_3", f"{GE}/G1_3.png", "TY2", "position the captions in a better way, right now its overlapping"),
    ("ge_G1_4", f"{GE}/G1_4.png", "PF1", "the bottle pump is incorrect"),
    ("ge_G1_5A", f"{GE}/G1_5A.png", "PF1,PF2", "Solaaya bottle also has secondary cylindrical pack; the bottle pump is wrong"),
    ("ge_G1_2_v2", f"{GE}/G1_2_v2.png", "PF2", "make sure the cylinder design is right"),
] + [(f"s26v1_{b}", f"{S26}/STORYBOARDS/V1/{f}", "TY6,TY7", "captions very bad like a child: cream plates, 10 to 15 word "
      "sentences, banded layouts") for b, f in (("B1", "B1_000.0s.png"), ("B2", "B2_002.5s.png"), ("B3", "B3_006.0s.png"),
                                                ("B5", "B5_013.0s.png"), ("B6", "B6_016.5s.png"))
] + [("s26v1_B7", f"{S26}/STORYBOARDS/V1/B7_021.5s.png", "TY6,TY7,ED4", "captions very bad like a child: cream plates, "
      "10 to 15 word sentences, banded layouts")] + [(f"s26v3_{b}", f"{S26}/STORYBOARDS_v3/V1/{b}_peak.png", "TY5", "why is there small small text? no persistent lockup, "
      "no footnotes, nothing under 40 px") for b in ("B1", "B2", "B3")]

APPROVED = [(f"av_{n}_v5", f"{AV}/{n}_v5.png") for n in ("A1_1", "A1_2", "A1_3", "A1_4", "A1_5", "A1_6", "A1_7")] + \
           [(f"ge_{n}_v2", f"{GE}/{n}_v2.png") for n in ("G1_1", "G1_3", "G1_5A", "G1_6")]

APPROVED_VIDEOS = {
    "pilot_IG": f"{VS}/2026-09_solaaya_pilot/EXPORTS/V1_IG_lotion_sits_on_top/V1_IG_master_9x16.mp4",
    "pilot_TT": f"{VS}/2026-09_solaaya_pilot/EXPORTS/V2_TT_sleeveless_dress/V2_TT_master_9x16.mp4",
    "gen_G1": f"{VS}/2026-09_solaaya_generated/EXPORTS/V1_third_bottle/V1_G1_master_9x16.mp4",
}
FRAME_AT = (0.15, 0.4, 0.65, 0.9)


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT.resolve()).as_posix()


def main() -> None:
    taste = REPO / "evals" / "taste"
    media = taste / "media"
    media.mkdir(parents=True, exist_ok=True)
    cases = []
    for cid, path, rules, note in REJECTED:
        if not (ROOT / path).is_file():
            raise SystemExit(f"missing {path}")
        cases.append({"id": cid, "kind": "image", "path": path, "verdict": "reject", "expect": rules.split(","),
                      "note": note, "product": BAL, "real": True})
    for cid, path in APPROVED:
        cases.append({"id": cid, "kind": "image", "path": path, "verdict": "approve", "expect": [],
                      "note": "approved on the review page", "product": BAL, "real": True})
    for vid, path in APPROVED_VIDEOS.items():
        src = ROOT / path
        if not src.is_file():
            raise SystemExit(f"missing {path}")
        dur = ffmpeg.duration(src)
        for f in FRAME_AT:
            out = media / f"{vid}_{int(f * 100):02d}.jpg"
            if not out.is_file():
                ffmpeg.frame_at(src, round(dur * f, 2), out)
            cases.append({"id": f"{vid}_f{int(f * 100):02d}", "kind": "image", "path": rel(out), "verdict": "approve",
                          "expect": [], "note": "frame of an approved final", "product": BAL, "real": True})
        cases.append({"id": f"{vid}_video", "kind": "video", "path": path, "verdict": "approve", "expect": [],
                      "note": "approved final master", "product": BAL, "real": True})
    base = ROOT / APPROVED_VIDEOS["pilot_IG"]
    mutations = {
        "syn_base.mp4": (["-t", "10"], [], "approve", [], "first 10 s of an approved master"),
        "syn_freeze.mp4": (["-t", "10"], ["-vf", "loop=loop=60:size=1:start=120,setpts=N/30/TB"], "reject", ["ED2"],
                           "2 s frozen picture at 4 s"),
        "syn_frozen_end.mp4": (["-t", "10"], ["-vf", "tpad=stop_mode=clone:stop_duration=1.5", "-af", "apad=pad_dur=1.5"],
                               "reject", ["ED2"], "film ends on a 1.5 s held frame"),
        "syn_dead_air.mp4": (["-t", "10"], ["-af", "volume=enable='between(t,5,6.4)':volume=0"], "reject", ["ED3"],
                             "1.4 s of silence at 5 s"),
    }
    for name, (pre, filt, verdict, expect, note) in mutations.items():
        out = media / name
        if not out.is_file():
            ffmpeg.run(["-y", "-loglevel", "error", *pre, "-i", media_arg(base), *filt, "-c:v", "libx264", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", media_arg(out)])
        cases.append({"id": name[:-4], "kind": "video", "path": rel(out), "verdict": verdict, "expect": expect,
                      "note": note, "product": BAL, "real": False})
    frame = media / "pilot_IG_40.jpg"
    box = media / "syn_letterbox.jpg"
    if not box.is_file():
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(frame), "-vf",
                    "scale=1080:1080,pad=1080:1920:0:420:color=0x1a1410", media_arg(box)])
    cases.append({"id": "syn_letterbox", "kind": "image", "path": rel(box), "verdict": "reject", "expect": ["ED4"],
                  "note": "square footage letterboxed into 9:16 with flat bands", "product": BAL, "real": False})
    with (taste / "cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (taste / "products.json").write_text(json.dumps(PRODUCTS, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(cases)} cases ({sum(c['real'] for c in cases)} real) -> {taste / 'cases.jsonl'}")


if __name__ == "__main__":
    main()
