"""Collect every review note from Video Studio projects into evals/taste/notes_raw.jsonl.

Usage: python evals/build/harvest_notes.py <Video_Studio/projects dir>
"""
import json
import re
import sys
from pathlib import Path

USER_KEYS = {"comment", "notes", "note", "chat", "verbatim", "reviews", "picks", "hooks", "decisions", "approvals",
             "keyframes", "lines", "chat_23oct", "chat_23oct_signoff", "decisions_recorded"}
CLAUDE_KEYS = {"action", "status", "reading", "read", "resolution", "fix", "cause", "incident", "what", "recoverable",
               "open_conflicts", "final", "doc", "artifact", "url", "page", "pulled", "pulled_at", "updatedAt", "source",
               "refs", "version", "round", "step", "id", "where", "location", "sent_to_claude", "applied", "answered",
               "lock", "defaults_applied", "unresolved", "published", "next", "picked", "boards", "sheets"}


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (str(i),))
    elif isinstance(x, str):
        yield path, x


def is_user(path):
    if any(p in CLAUDE_KEYS or p.startswith("actions") for p in path):
        return False
    return any(p in USER_KEYS or p.startswith(("kf:", "animatic:", "round")) or re.fullmatch(r"R\d+", p) for p in path)


def main(root: Path) -> None:
    out = Path(__file__).resolve().parents[1] / "taste" / "notes_raw.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for f in sorted(root.glob("*/REVIEW/comments*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            for path, s in leaves(d):
                s = s.strip()
                if len(s) < 12 or not is_user(path) or re.fullmatch(r"[\w\-:./]+", s):
                    continue
                kind = "pick" if path[-1] == "choice" or "decisions" in path and path[-1] != "text" else "note"
                fh.write(json.dumps({"project": f.parts[-3], "file": f.name, "path": "/".join(path), "kind": kind, "text": s},
                                    ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} notes -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
