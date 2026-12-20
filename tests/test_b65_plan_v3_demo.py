"""B6.5 plan v3 design demo: it builds, opens with no network, names itself a demo and keeps the copy rules."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import b65_plan_v3_demo as demo  # noqa: E402

DIR = ROOT / "docs" / "b65_ui" / "plan_v3"


def test_the_demo_builds_with_every_icon_and_the_font_inlined():
    out = demo.build().read_text(encoding="utf-8")
    assert "/*@FONT@*/" not in out and "/*@ICONS@*/" not in out and "data:font/woff2;base64," in out
    for name in set(re.findall(r'ic\("([a-z0-9-]+)"', out)):
        assert f'"{name}":' in out, name


def test_no_network_and_marked_demo_only():
    src = (DIR / "src.html").read_text(encoding="utf-8")
    assert "DEMO ONLY" in src
    assert not re.search(r'(src|href)="https?://', src) and "fetch(" not in src and "@import" not in src
    for f in set(re.findall(r'F\((?:A \+ )?"([^"]+)"\)', src)):
        name = f if f.startswith("m") else "ast_01M8VGT85T" + f
        assert (DIR / "frames" / f"{name}.jpg").exists() or (DIR / "frames" / f"{f}.jpg").exists(), f


def test_copy_rules():
    src = (DIR / "src.html").read_text(encoding="utf-8") + (DIR / "README.md").read_text(encoding="utf-8")
    assert "—" not in src, "no em dashes"
    page = (DIR / "src.html").read_text(encoding="utf-8")
    for old in ("Struck", "Sent back", "Strike", '"Built"', "Waiting for you"):
        assert old not in page, old


def test_one_button_answers_the_plan():
    """Approve while nothing is changed; Request changes (which sends them) once anything is; never both side by side."""
    page = (DIR / "src.html").read_text(encoding="utf-8")
    review = re.search(r'if \(st === "review"\) return (\[[^\n]+\]);', page).group(1)
    assert review == "[primary(forBar)]", review
    assert 'const primaryMode = () => (CH().length ? "send" : "approve");' in page
    assert 'if (primaryMode() === "send") send(); else approve();' in page
    assert "primaryAct(); }" in page.split("/* ---------------------------------------------------------------- keys */")[1], "Cmd Enter presses the label shown"
    assert 'grid-template-areas:"l"' in page and "prefers-reduced-motion:reduce){.btn.swap" in page, "same width, calm under reduced motion"
