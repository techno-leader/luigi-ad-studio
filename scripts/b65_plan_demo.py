"""DEMO ONLY, not shipped UI. Builds docs/b65_ui/plan_demo.html: the plan page (B6.5 plan v2) running from a file,
with the page's real core.js, icons.js, plan.js and app.css inlined, the ava demo plan as fixture data and a small
stand-in for the review server in the page, so every control works without Luigi running.

  python scripts/b65_plan_demo.py capture <review url with ?t=key>   # fixture.json and small frames from a running review server
  python scripts/b65_plan_demo.py build                              # docs/b65_ui/plan_demo.html from the fixture and the static files

The page makes no network calls: the font is embedded, frames are JPEG files in docs/b65_ui/plan_demo/frames."""
import base64
import io
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "luigi" / "review" / "static"
OUT = ROOT / "docs" / "b65_ui"
DIR = OUT / "plan_demo"
FRAMES = DIR / "frames"
FIXTURE = DIR / "fixture.json"
MEDIA_LINE = "export const media = (url) => `${url}?t=${encodeURIComponent(TOKEN)}`;"
DEMO_MEDIA = 'export const media = (url) => url.replace(/^\\/thumb\\/([^/]+)\\/([^/]+)\\.jpg$/, "plan_demo/frames/$1_$2.jpg");   // DEMO ONLY: frames beside the page'


def _get(base, token, path):
    req = urllib.request.Request(base + path, headers={"X-Luigi-Token": token})  # noqa: S310 (a local review server)
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 (a local review server)
        return r.read()


def capture(url):
    from PIL import Image

    u = urllib.parse.urlparse(url)
    base, token = f"{u.scheme}://{u.netloc}", urllib.parse.parse_qs(u.query)["t"][0]
    plan = json.loads(_get(base, token, "/api/plan"))
    state = json.loads(_get(base, token, "/api/state"))
    p = state["project"]
    FRAMES.mkdir(parents=True, exist_ok=True)
    for old in FRAMES.glob("*.jpg"):
        old.unlink()
    seen = set()

    def walk(x):
        if isinstance(x, dict):
            if "asset" in x and "frame" in x and isinstance(x["asset"], str):
                seen.add((x["asset"], str(x["frame"])))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(plan)
    for asset, frame in sorted(seen):
        raw = _get(base, token, f"/thumb/{asset}/{frame}.jpg?t={urllib.parse.quote(token)}")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((240, 427), Image.LANCZOS)
        im.save(FRAMES / f"{asset}_{frame}.jpg", "JPEG", quality=72, optimize=True, progressive=True)
    FIXTURE.write_text(json.dumps({"project": {"name": p["name"], "aspects": p["aspects"]}, "plan": plan}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"fixture: {FIXTURE.relative_to(ROOT)}; frames: {len(seen)}")


def module(var, src):
    """An ES module as a block: its imports read from the modules before it, its exports returned as one object."""
    src, n = re.subn(r'^import \{([^}]*)\} from "/static/(\w+)\.js";', lambda m: f"const {{{m.group(1)}}} = M_{m.group(2).upper()};", src, flags=re.M)
    names = re.findall(r"^export (?:async )?(?:const|let|function) (\w+)", src, flags=re.M)
    src = re.sub(r"^export ", "", src, flags=re.M)
    assert not re.search(r"^\s*(import|export)\b", src, flags=re.M), f"{var}: a module form this build does not handle"
    return f"const {var} = (() => {{\n{src}\nreturn {{ {', '.join(names)} }};\n}})();\n"


def build():
    fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
    core = (STATIC / "core.js").read_text(encoding="utf-8")
    assert core.count(MEDIA_LINE) == 1, "core.js media() changed: update the demo build"
    core = core.replace(MEDIA_LINE, DEMO_MEDIA)
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    font = base64.b64encode((STATIC / "onest-latin.woff2").read_bytes()).decode()
    assert css.count("url(/static/onest-latin.woff2)") == 1
    css = css.replace("url(/static/onest-latin.woff2)", f"url(data:font/woff2;base64,{font})")
    from b65_plan_v3_demo import ldrs  # the vendored ldrs grid as plain scripts
    loader = (STATIC / "loader.js").read_text(encoding="utf-8")
    assert loader.count('import grid from "/static/ldrs-grid.js";') == 1
    loader = loader.replace('import grid from "/static/ldrs-grid.js";', "const grid = ldrsGrid;")
    js = ldrs() + "\n" + module("M_LOADER", loader) + module("M_ICONS", (STATIC / "icons.js").read_text(encoding="utf-8")) + module("M_CORE", core) + module("M_PLAN", (STATIC / "plan.js").read_text(encoding="utf-8"))
    html = (PAGE.replace("__CSS__", css).replace("__DEMO_CSS__", DEMO_CSS)
            .replace("__FIXTURE__", json.dumps(fx, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__MODULES__", js).replace("__SHELL__", SHELL))
    assert chr(0x2014) not in html.replace(css, ""), "no em dashes in the demo's own words"
    (OUT / "plan_demo.html").write_text(html, encoding="utf-8")
    size = (OUT / "plan_demo.html").stat().st_size + sum(f.stat().st_size for f in DIR.rglob("*") if f.is_file())
    print(f"docs/b65_ui/plan_demo.html {(OUT / 'plan_demo.html').stat().st_size / 1e6:.2f} MB; total {size / 1e6:.2f} MB")


PAGE = """<!doctype html>
<!-- DEMO ONLY, not shipped UI. The Luigi plan page (B6.5 plan v2) with a stand-in for the review server, built by
     scripts/b65_plan_demo.py from luigi/review/static. The shipped page is luigi/review/static/index.html. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="luigi-token" content="demo">
<title>Luigi plan demo</title>
<style>
__CSS__
</style>
<style>
/* DEMO ONLY: the state switcher strip, not part of the shipped page */
__DEMO_CSS__
</style>
</head>
<body>
<div id="app" class="lg app" data-view="plan" data-only="true"></div>
<script type="module">
// DEMO ONLY, not shipped UI. The real modules follow, each wrapped as a block; then the stand-in server and the page.
const FIXTURE = __FIXTURE__;
__MODULES__
__SHELL__
</script>
</body>
</html>
"""

DEMO_CSS = """.app{grid-template-columns:minmax(0,1fr)}
.demo{display:flex;align-items:center;gap:8px;padding:8px 16px;border-bottom:1px solid var(--line);background:var(--paper);overflow-x:auto;scrollbar-width:none}
.demo::-webkit-scrollbar{display:none}
.demo .demo-tag{flex:none;display:inline-flex;align-items:center;height:22px;padding:0 8px;border-radius:var(--r-pill);background:var(--wait-bg);box-shadow:inset 0 0 0 1px var(--wait-line);color:var(--ink);font-size:var(--t-label);font-weight:500}
.demo .demo-l{flex:none;color:var(--ink-3);font-size:var(--t-label);margin-right:4px}
.demo .b{flex:none}
@media (max-width:759px){.demo{padding:8px 12px}.demo .demo-l{display:none}}"""

SHELL = r"""
// ---------------- DEMO ONLY: a stand-in for the review server ----------------
const { S, R, h, iconBtn, isDark, toggleTheme } = M_CORE;
const { renderPlan } = M_PLAN;
const STATES = [["open", "Waiting"], ["approved", "Approved"], ["building", "Building"], ["question", "Needs an answer"], ["spend", "Over limit"], ["stopped", "Stopped"], ["failed", "Failed"], ["sent", "Sent back"], ["stale", "Out of date"], ["built", "Built"], ["none", "No plan"]];
const NOTE = "Open on the before and after.";
const ERROR = "The cut came out at 41 s, over the 35 s the brief allows";
const demo = { st: "open", data: null, sig: 1, timer: 0, n: 0 };
const fresh = () => JSON.parse(JSON.stringify(FIXTURE.plan));
const sample = () => { const b = FIXTURE.plan.plan.plan.beats; return { drop_beats: b.length > 3 ? [b[b.length - 2].id] : [] }; };
function decided(p, st, words, ch) { p.state = st; p.words = words; p.can_decide = false; p.changes = ch; }
function stage(st, ch, keepId) {
  clearTimeout(demo.timer);
  const d = fresh(), p = d.plan, id = demo.data && demo.data.plan ? demo.data.plan.id : p.id;
  if (p) p.id = keepId ? id : `${FIXTURE.plan.plan.id}-${++demo.n}`;      // a new id starts the page's edits afresh
  ch = ch || sample();
  if (["approved", "building", "question", "spend", "stopped", "failed", "built"].includes(st)) decided(p, "approved", "Approved", ch);
  if (st === "building") { d.building = true; demo.timer = setTimeout(() => { stage("built", ch, true); }, 5000); }    // the page polls every 2 s while it builds
  if (st === "failed") d.build = { kind: "error", message: ERROR };
  if (st === "stopped") d.build = { kind: "stopped", message: "The run has used its 30 minutes" };
  if (st === "question") d.build = { kind: "question", questions: [{ id: "qst_demo", question: "Which end line should the cut use?", options: ["Shop now", "Try it today"] }] };
  if (st === "spend") { d.build = { kind: "spend" }; d.spend = { limit_usd: 0.10, spent_usd: 0 }; }
  if (st === "built") p.built_as = p.built_as || "rev_demo";
  if (st === "sent") decided(p, "rejected", "Sent back", ch.note !== undefined ? ch : { ...ch, note: NOTE });
  if (st === "stale") p.current = false;
  if (st === "none") d.plan = null;
  demo.st = st; demo.data = d; demo.sig++;
  strip();
}
const appState = () => ({ sig: demo.sig, asks: 0, project: FIXTURE.project, timeline: { duration: 0 }, proposal: null, plan: demo.data.plan ? { id: demo.data.plan.id, state: demo.data.plan.state } : null });
const reply = (x, status = 200) => new Response(JSON.stringify(x), { status, headers: { "Content-Type": "application/json" } });
window.fetch = async (path, opts = {}) => {                 // no request leaves the page
  const body = opts.body ? JSON.parse(opts.body) : null;
  await new Promise((r) => setTimeout(r, 300));
  if (path === "/api/plan") return reply(demo.data);
  if (path === "/api/plan/decide") {
    if (body.action === "approve") stage("building", body.changes, true); else stage("sent", { ...body.changes, note: body.changes.note || "" }, true);
    return reply({ result: { building: body.action === "approve" }, state: appState() });
  }
  if (path === "/api/plan/build") { stage("building", demo.data.plan.changes, true); return reply({ building: true, why: null }); }
  if (path === "/api/question") return reply({ ok: true });
  return reply({ error: "Not in the demo" }, 404);
};

// ---------------- DEMO ONLY: the page around the real plan view ----------------
const app = document.getElementById("app");
const header = h("header", { class: "tb" }), bar = h("div", { class: "banners" }), main = h("main", { class: "main" });
app.append(header, bar, main);
const shown = (n) => (/\s/.test(n || "") ? n : String(n || "").replace(/_+/g, " "));
function head() {
  const dark = isDark();
  header.replaceChildren(h("span", { class: "wm", text: "Luigi" }), h("span", { class: "sep" }),
    h("div", { class: "crumb" }, h("b", { text: shown(FIXTURE.project.name) })), h("span", { class: "meta", text: FIXTURE.project.aspects.join(" + ") }),
    h("span", { class: "sp" }),
    iconBtn(dark ? "sun" : "moon", dark ? "Switch to the light theme" : "Switch to the dark theme", () => toggleTheme(head), { "aria-pressed": String(dark), "aria-label": "Dark theme" }));
}
function strip() {
  bar.replaceChildren(h("div", { class: "demo", role: "toolbar", "aria-label": "Demo states" }, h("span", { class: "demo-tag", text: "Demo" }), h("span", { class: "demo-l", text: "Show the page as" }),
    STATES.map(([k, label]) => h("button", { type: "button", class: "b b-g", "aria-pressed": String(demo.st === k), on: { click: () => go(k) } }, label))));
}
function go(st) { stage(st); S.data = appState(); renderPlan(main); }
R.setData = (st) => { S.data = st; };
R.all = () => { head(); renderPlan(main); };
R.header = head;
S.view = "plan";
stage("open");
S.data = appState();
head();
renderPlan(main);
"""

if __name__ == "__main__":
    if sys.argv[1:2] == ["capture"]:
        capture(sys.argv[2])
    else:
        build()
