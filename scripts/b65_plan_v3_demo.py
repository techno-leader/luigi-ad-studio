"""Build the B6.5 plan v3 design demo: docs/b65_ui/plan_v3/src.html -> docs/b65_ui/plan_v3/index.html.

It inlines the app's Onest font and only the Phosphor icons the page uses (from luigi/review/static/icons.js), so
the page opens from disk with no server and no network. Frames sit next to it in plan_v3/frames.
"""
import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "luigi" / "review" / "static"
DEMO = ROOT / "docs" / "b65_ui" / "plan_v3"


def icons() -> dict:
    src = (STATIC / "icons.js").read_text(encoding="utf-8")
    return {k: json.loads(f'"{v}"') for k, v in re.findall(r'^"([a-z0-9-]+)": "((?:[^"\\]|\\.)*)",?$', src, flags=re.M)}


def ldrs() -> str:
    """The app's vendored ldrs grid (luigi/review/static/ldrs-base.js and ldrs-grid.js) as two plain scripts."""
    base = (STATIC / "ldrs-base.js").read_text(encoding="utf-8")
    grid = (STATIC / "ldrs-grid.js").read_text(encoding="utf-8")
    assert base.count("export{t as default};") == 1 and grid.count('import i from"./ldrs-base.js";') == 1 and grid.count("export{a as default};") == 1
    base = base.replace("export{t as default};", "return t;")
    grid = grid.replace('import i from"./ldrs-base.js";', "const i = LdrsBase;").replace("export{a as default};", "return a;")
    strip = lambda js: "\n".join(ln for ln in js.splitlines() if not ln.startswith("//# sourceMappingURL"))
    return f"const LdrsBase = (() => {{\n{strip(base)}\n}})();\nconst ldrsGrid = (() => {{\n{strip(grid)}\n}})();"


def build() -> Path:
    page = (DEMO / "src.html").read_text(encoding="utf-8")
    have = icons()
    named = set(re.findall(r'ic\("([a-z0-9-]+)"', page))
    assert named <= set(have), f"icons not in icons.js: {sorted(named - set(have))}"
    used = sorted(n for n in have if f'"{n}"' in page)                  # also the ones picked by a ternary
    font = base64.b64encode((STATIC / "onest-latin.woff2").read_bytes()).decode()
    assert page.count("/*@FONT@*/") == 1 and page.count("/*@ICONS@*/") == 1
    assert page.count("/*@LDRS@*/") == 1
    page = page.replace("/*@LDRS@*/", ldrs())
    page = page.replace("/*@FONT@*/", font).replace("/*@ICONS@*/", json.dumps({n: have[n] for n in used}))
    out = DEMO / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
