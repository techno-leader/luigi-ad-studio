"""Copy the Ad Similarity Lab's hawk attributes into one compact fixture: evals/market/attributes.jsonl,
plus the format families into evals/market/format_families.json.

Usage: python evals/build/pull_attributes.py <Ad_Similarity_Lab dir>
"""
import json
import sys
from pathlib import Path

FIELDS = ("visual_format", "hook_tactic", "mechanic", "awareness_stage", "enhancer_ids", "psychological_trigger", "cta",
          "voice_pattern")
CORPORA = {"solaaya": "attributes", "mirasadi": "products/mirasadi/attributes"}


def main(lab: Path) -> None:
    out_dir = Path(__file__).resolve().parents[1] / "market"
    n = 0
    with (out_dir / "attributes.jsonl").open("w", encoding="utf-8") as fh:
        for product, rel in CORPORA.items():
            for f in sorted((lab / rel).glob("*.json")):
                if f.name.startswith("_"):
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                row = {"media_key": f.stem.replace("-", " "), "product": product}
                row.update({k: d.get(k) for k in FIELDS})
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    fam = json.loads((lab / "data" / "format_families.json").read_text(encoding="utf-8"))
    (out_dir / "format_families.json").write_text(json.dumps(fam, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{n} attributed assets -> {out_dir / 'attributes.jsonl'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
