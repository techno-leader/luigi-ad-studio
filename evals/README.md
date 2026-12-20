# Luigi evals

Two benchmarks score Luigi's judge against ground truth that already exists, because there is no user panel:

- **Taste:** your own review notes. Does the judge flag what the creative director flagged, and stay quiet on what they
  approved?
- **Market:** the Meta warehouse. Can a judge pick, before or just after launch, the media assets that went on to spend
  $3,000 or more in a day?

```bash
python -m luigi eval all                  # spec and frame layers plus market, free
python -m luigi eval taste --vision       # adds the vision judge: Grok 4.7 (XAI_API_KEY), about USD 1.60 for 46 images, cached
python -m luigi eval taste --vision --judge claude   # the same with Claude Opus 5.5 (ANTHROPIC_API_KEY)
python -m luigi lint <project> <film>     # spec checks on one film; --frames checks the master, --vision samples frames
```

Each run writes `results/<date>/REPORT.md` plus `taste.json` and `market.json`.

## What is here

| Path | What it holds | Built by |
|---|---|---|
| `taste/notes_raw.jsonl` | Every review note from `Video_Studio/projects/*/REVIEW/comments*.json` | `build/harvest_notes.py` |
| `taste/notes_labeled.jsonl` | Each note mapped to a rule in `luigi/judge/rules.py`, a decision topic, or process | `build/label_notes.py` |
| `taste/cases.jsonl` | 53 cases. 22 are real rejected boards, each with your note. 26 are real approved boards, frames and masters. 5 are synthetic defects | `build/make_cases.py` |
| `taste/products.json` | Reference photos and the true description of each product | `build/make_cases.py` |
| `taste/media/` | Frames of approved finals, plus the synthetic freeze, dead-air and letterbox clips | `build/make_cases.py` |
| `market/assets.csv` | One row per media asset: peak day, lifetime spend and revenue, and the first 3 and first 7 days | an export from the ads warehouse (not in this repository) |
| `market/attributes.jsonl` | Hawk attributes of Solaaya and Mirasadi statics from the Ad Similarity Lab | `build/pull_attributes.py` |

Rebuild everything in this order:

```bash
python evals/build/harvest_notes.py "<OneDrive>/Video_Studio/projects"
python evals/build/label_notes.py
python evals/build/make_cases.py
python evals/build/pull_attributes.py "<OneDrive>/Ad_Similarity_Lab"
```

To rebuild the market labels, export them from the ads warehouse as CSV and save the result as `market/assets.csv`.

Everything except this README and `build/` is git-ignored. The data is private, and OneDrive syncs it between the
laptop and the Mac.

## Rules for adding cases

- Only add a rejected case when its file is the exact version the note was written on. A versioned board name
  (`A1_5_v1.png`) is the right file. An unversioned keyframe that was later re-rendered in place is not.
- Approved cases are files from a round that was signed off with no rework.
- Label a case from the note, before running the judge on it. One correction was made after a run: `s26v1_B7` gained
  `ED4`. The v1 note names "banded layouts", and B7 is the only banded board; the frame layer found it before the label
  did.
- Synthetic cases test the frame layer only. They are marked `"real": false` and reported apart from real cases.
