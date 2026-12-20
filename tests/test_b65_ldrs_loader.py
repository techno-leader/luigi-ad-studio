"""The vendored ldrs grid loader: the files match the published ldrs 1.1.9 package byte for byte (below a provenance
header), the MIT licence ships with them, the server serves them, and every loading state uses it."""
import hashlib
import re
from pathlib import Path

from luigi.review import server

STATIC = Path(__file__).resolve().parent.parent / "luigi" / "review" / "static"
BASE_SHA = "6ccc4d01321e1255ec70090372764a41e8c2cb8f03d24e55c4cd464d943a93ae"     # package/dist/lib/LdrsBaseElement.js
GRID_SHA = "12760e121f29ce3e375448dc4849f707674cef56d4b125d1e8e978e3c12883ec"     # package/dist/elements/grid.js


def body(name: str) -> bytes:
    lines = (STATIC / name).read_bytes().split(b"\n")
    while lines[0].startswith(b"//"):
        lines.pop(0)
    return b"\n".join(lines)


def test_the_vendored_files_are_the_published_ones():
    assert hashlib.sha256(body("ldrs-base.js")).hexdigest() == BASE_SHA
    grid = body("ldrs-grid.js").replace(b'from"./ldrs-base.js"', b'from"../lib/LdrsBaseElement.js"')
    assert hashlib.sha256(grid).hexdigest() == GRID_SHA
    for name, sha in (("ldrs-base.js", BASE_SHA), ("ldrs-grid.js", GRID_SHA)):
        head = (STATIC / name).read_text(encoding="utf-8").split("\n", 4)
        assert "ldrs 1.1.9" in head[0] and sha in "".join(head[:4])


def test_the_licence_ships_and_the_server_serves_them():
    assert "MIT License" in (STATIC / "ldrs-licence.txt").read_text(encoding="utf-8")
    for name in ("ldrs-base.js", "ldrs-grid.js", "ldrs-licence.txt", "loader.js"):
        assert server.STATIC_NAME.match(name), name


def test_every_loading_state_uses_the_grid_in_the_theme_colour_and_quiet_under_reduced_motion():
    loader = (STATIC / "loader.js").read_text(encoding="utf-8")
    assert "!this.drawing" in loader, "the element sets its own attributes while it draws: no redraw from inside a draw"
    assert "adoptedStyleSheets" in loader, "the page's CSP allows no inline <style>: the grid's CSS goes in as a constructed sheet"
    assert '"currentColor"' in loader and "prefers-reduced-motion:reduce" in loader and "animation:none" in loader
    for name in ("app.js", "views.js", "plan.js"):
        src = (STATIC / name).read_text(encoding="utf-8")
        assert 'class: "spinner' not in src, name
        if "loader(" in src:
            assert 'import { loader } from "/static/loader.js";' in src, name
    assert re.search(r"l-grid\.ldr\{color:var\(--ink-3\)", (STATIC / "app.css").read_text(encoding="utf-8"))


def test_the_loader_is_decorative_beside_words_and_labelled_only_alone():
    loader = (STATIC / "loader.js").read_text(encoding="utf-8")
    assert 'export function loader(size = 20, label = "")' in loader and '"aria-hidden", "true"' in loader
    labelled = []
    for name in ("app.js", "views.js", "plan.js"):
        labelled += [(name, m) for m in re.findall(r"loader\(\d+, [^)]*\)", (STATIC / name).read_text(encoding="utf-8"))]
    assert labelled == [], labelled      # every loader has words beside it (the plan's skeleton says "Loading the plan" in its chip, plan v3)
    plan = (STATIC / "plan.js").read_text(encoding="utf-8")
    assert "[loader(12), CHIP[st]]" in plan, "a chip is 20 px high: a 12 px grid, like its icons"
    views = (STATIC / "views.js").read_text(encoding="utf-8")
    assert ": loader(16))" in views, "the step list's mark column is 16 px"


def test_a_loader_is_drawn_once_shares_its_sheet_and_fails_quietly():
    loader = (STATIC / "loader.js").read_text(encoding="utf-8")
    assert "connectedCallback() { if (!this.drawn) this.draw(); }" in loader, "moving a loader in the page does not redraw it"
    assert "SHEETS.get(css)" in loader, "one constructed sheet per distinct CSS, shared"
    assert "catch (e)" in loader and "this.drawn = true" in loader.split("finally")[1], "no constructed sheets: no throw out of connectedCallback"
    views = (STATIC / "views.js").read_text(encoding="utf-8")
    assert "const badgeLdr = loader(12);" in views and "kids = [badgeLdr," in views, "the status badge reuses one loader across polls"
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    assert ".spinner" not in css, "the old CSS spinner is gone"


def test_the_csp_still_allows_the_loader_modules_and_its_constructed_sheet():
    csp = dict(part.strip().split(" ", 1) for part in server.CSP.split(";") if part.strip())
    assert csp["script-src"] == "'self'" and csp["style-src"] == "'self'", csp
    for name in ("app.js", "views.js", "plan.js"):
        assert 'from "/static/loader.js"' in (STATIC / name).read_text(encoding="utf-8")
    assert 'from "/static/ldrs-grid.js"' in (STATIC / "loader.js").read_text(encoding="utf-8")
    assert 'from"./ldrs-base.js"' in (STATIC / "ldrs-grid.js").read_text(encoding="utf-8")
