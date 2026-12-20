"""Label every harvested review note with the taste rule it maps to, a decision topic, or process.

Writes evals/taste/notes_labeled.jsonl from notes_raw.jsonl (run harvest_notes.py first). Labels are by row index of
notes_raw.jsonl; the script stops if a row's text no longer starts as recorded, so a re-harvest cannot shift them silently.
The memory notes at the bottom are the creative director's chat feedback from Sep 2026, kept verbatim in memory.

Usage: python evals/build/label_notes.py
"""
import json
from pathlib import Path

D = "decision:"
LABELS = {
    2: ("use the actual COA", "PF6"), 3: ("it should be resin", "PF4"), 4: ("resin doesn't dissolve", "PF4"),
    5: ("make the spoon smaller", "PF3,PF4"), 6: ("we do not need product", D + "scene"), 11: ("is should look like", "PF4"),
    18: ("added comments", "process"), 20: ("don't keep everything", D + "casting"), 26: ("use A alternate", D + "format"),
    28: ("place the label", "PF2"), 29: ("the bottle pump is not", "PF1"), 30: ("the bottle pump is not", "PF1"),
    31: ("i don't like how the cap", "TY6"), 32: ("ok for now", "process"), 34: ("don't worry about that", "process"),
    36: ("presenter (written)", D + "script"), 37: ("bottle pump is not", "PF1"), 38: ("presenter (written, cl", D + "script"),
    39: ("presenter (written lead", D + "script"), 40: ("extend the background", D + "composition"),
    41: ("added comments, also", D + "voice"), 42: ("ok for now", "process"), 44: ("don't worry about that", "process"),
    46: ("the sketch doesn't", "RE3"), 47: ("presenter (written)", D + "script"), 48: ("make the storybaord", "PF1"),
    49: ("the size of the bottle", "PF3"), 50: ("Rae", D + "voice"), 51: ("the voice needs", D + "voice"),
    52: ("ElevenLabs Matilda", D + "voice"), 53: ("ElevenLabs Matilda", D + "voice"), 57: ("ok for now", "process"),
    58: ("don't worry about that", "process"), 63: ("a lot of issues", "ED2"), 64: ("why is the word", "TY4"),
    65: ("this scene is very off", D + "scene"), 66: ("show this with her hand", "TY11"), 67: ("do not annotate", "TY11"),
    68: ("before this clip ends", "ED3"), 69: ("the bottle pump is not", "PF1"), 70: ("this visual needs to be", D + "scene"),
    71: ("do no annotate", "TY11,PF2"), 72: ("the visual is excellent", "PF1"), 73: ("this visual is not", D + "scene"),
    74: ("show the thighs", D + "scene"), 75: ("show it from the side", D + "scene"), 76: ("move the carolyn", D + "script"),
    77: ("remove this, covered", D + "scene"), 78: ("a lot of silence", "ED3"), 79: ("the voice doesn't match", D + "voice"),
    80: ("the cards should pop", "ED3"), 82: ("I feel the AI", "process"), 83: ("notice the difference", "process"),
    84: ("okay just generate", "process"), 86: ("remove this scene", D + "scene"), 87: ("remove this scene", D + "scene"),
    88: ("make it a realistic", "RE1"), 89: ("change this visual", D + "scene"), 90: ("I want the video with", D + "format"),
    92: ("there is no solaaya", "PF2"), 94: ("verified review", D + "concept"), 95: ("Voiceover- I didn't", D + "script"),
    96: ("Voiceover- something", D + "script"), 97: ("Voice over-Made", D + "script"), 98: ("Voice over- On second", D + "script"),
    99: ("voiceover- Anddd", D + "script"), 100: ("voice over- Tap", D + "script"), 101: ("the solaaya bottle pump", "PF1,PF5,TY3"),
    102: ("the bottle should be in", "PF1"), 103: ("position the captions", "TY2"), 104: ("the bottle pump is incor", "PF1"),
    105: ("Solaaya bottle also", "PF1,PF2"), 106: ("remove the product name", D + "composition"),
    107: ("put the comments", D + "voice"), 108: ("make sure the cylinder", "PF2"), 109: ("need not show", D + "scene"),
    110: ("commented. also this", D + "sound"), 111: ("put subtle drop", "TY3"), 112: ("in voice over it should", D + "script"),
    113: ("while showing himalayan", D + "scene"), 114: ("the bottle design is", "PF2"), 115: ("need to increased", "TY3"),
    116: ("don't crop the image", D + "composition"), 117: ("added comments, it is", "process"), 118: ("approved the keyframes", "process"),
    119: ("commented / check", "process"), 121: ("don't worry about agree", "process"), 124: ("I was okay with", D + "hook"),
    125: ("The user already knows", "process"), 126: ("Reads more like a doc", "process"), 127: ("okay let's try", "process"),
    128: ("weak hook?", D + "hook"), 129: ("good idea", D + "concept"), 130: ("how are we trying", D + "concept"),
    131: ("this is not a good one", D + "concept"), 132: ("these is not UI", "process"), 133: ("I am clicking", "process"),
    134: ("These boards need", "process"), 135: ("rather than describing", "process"), 137: ("why did we have", D + "sound"),
    138: ("the music needs", D + "music"), 139: ("in this is the text", D + "script"), 140: ("remove \"one arm\"", "TY11"),
    141: ("use some other footage", D + "scene"), 142: ("there was no need", D + "effects"), 143: ("change the first shot", D + "scene"),
    144: ("this clip is with a comp", "RE2"), 145: ("change the review", "RE2"), 146: ("the CTA place", D + "composition"),
    147: ("no oil appears twice", "TY11"), 148: ("write the text in larger", "TY5"), 149: ("gave the feedback", "process"),
    150: ("A (confirmed", D + "hook"), 151: ("tt_1_airy", D + "music"), 152: ("keep the voiceover", D + "voice"),
    153: ("the caption text style", "TY12"), 154: ("\"Solaaya on the left\"", "TY11"), 155: ("Improve the graphics", D + "effects"),
    156: ("the first screen is", "ED1"), 157: ("we do not need product", "TY11"), 158: ("remove the product name", "TY11"),
    159: ("we need a collage", D + "composition"), 160: ("freezing on the last", "ED2"), 161: ("Give me alternate", D + "hook"),
    162: ("the captions are in wrong", "TY1"), 163: ("voiceover is not needed", D + "voice"), 164: ("the voice over should", D + "script"),
    165: ("the voice over should", D + "script"), 166: ("giving velvet matte", D + "script"), 167: ("No active over", D + "voice"),
    168: ("The CTA is not needed", D + "composition"), 174: ("use her in 2 scenes", D + "casting"), 180: ("Go with A1", "process"),
    181: ("Use the recommended", "process"), 182: ("the teranya bottle", "PF4"), 183: ("the teranya bottle", "PF4"),
    184: ("oil cannot stay", "PF4,TY4"), 185: ("oil cannot stay", "PF4,TY4"), 186: ("in the last scene the", "TY3"),
}
MEMORY_NOTES = [
    ("NOVA_Video_Ads_Sep26", "2026-09-06", "the way of putting captions is very bad like a child, act like a professional video editor", "TY6"),
    ("NOVA_Video_Ads_Sep26", "2026-09-06", "the text is too small to be readable", "TY5"),
    ("NOVA_Video_Ads_Sep26", "2026-09-06", "comment covers face", "TY1"),
    ("NOVA_Video_Ads_Sep26", "2026-09-06", "why is there small small text?", "TY5"),
    ("NOVA_Video_Ads_Sep26", "2026-09-06", "typography should have some style, good font, good animation", D + "effects"),
]


def main() -> None:
    taste = Path(__file__).resolve().parents[1] / "taste"
    rows = [json.loads(line) for line in (taste / "notes_raw.jsonl").read_text(encoding="utf-8").splitlines()]
    out = []
    for i, r in enumerate(rows):
        if r["kind"] != "note":
            continue
        if i not in LABELS:
            raise SystemExit(f"row {i} has no label: {r['text'][:60]!r}")
        prefix, label = LABELS[i]
        if not r["text"].startswith(prefix):
            raise SystemExit(f"row {i} drifted: expected {prefix!r}, got {r['text'][:40]!r}")
        out.append(dict(r, row=i, label=label))
    for project, date, text, label in MEMORY_NOTES:
        out.append({"project": project, "file": "memory/feedback-video-edit-quality-bar.md", "path": date, "kind": "note",
                    "text": text, "row": None, "label": label})
    with (taste / "notes_labeled.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} labeled notes -> {taste / 'notes_labeled.jsonl'}")


if __name__ == "__main__":
    main()
