"""Build scripts/b5_plan_review.html (the B5 review page) from scripts/b5_review_src/.

Run: python scripts/b5_review_build.py
The page is a claude.ai artifact; it is not served by Luigi.
"""
import json
from pathlib import Path

SRC = Path(__file__).parent / "b5_review_src"
OUT = Path(__file__).parent / "b5_plan_review.html"


def main() -> None:
    frames = json.loads((SRC / "frames.json").read_text())
    frames_css = "\n".join(
        f".f{int(k[1:])}{{background-image:url(data:image/jpeg;base64,{v})}}" for k, v in sorted(frames.items())
    )
    icons = (SRC / "icons.json").read_text().replace("</", "<\\/")
    parts = [
        "<title>B5 Review Workspace Plan</title>",
        '<meta name="claude:viewport-fit-sides" content="cover">',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Onest:wght@400..600&display=swap">',
        "<style>",
        (SRC / "style.css").read_text(),
        frames_css,
        "</style>",
        (SRC / "body.html").read_text(),
        "<script>",
        f"const ICONS={icons};",
        (SRC / "mocks.js").read_text(),
        (SRC / "cards.js").read_text(),
        (SRC / "main.js").read_text(),
        "</script>",
    ]
    OUT.write_text("\n".join(parts))
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
