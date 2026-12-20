"""Screenshot the live review page at a moment of the B6 demo (viewing only: nothing is clicked except tabs).

    uv run --project . --with playwright python scripts/b6_shots.py "<review url without the c= code>" out.jpg [--tab Agents] [--wait 2]
"""
from __future__ import annotations

import argparse


def main() -> int:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--tab", help="a tab of the right pane to open first: Transcript, Changes or Agents")
    ap.add_argument("--wait", type=float, default=1.5)
    args = ap.parse_args()
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", headless=True)
        page = br.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page.goto(args.url)
        page.wait_for_timeout(int(args.wait * 1000))
        if args.tab:
            page.get_by_role("tab", name=args.tab).first.click()
            page.wait_for_timeout(700)
        page.screenshot(path=args.out, type="jpeg", quality=80)
        br.close()
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
