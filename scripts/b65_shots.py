"""Screenshots of the plan step on the live review page (B6.5), in light and dark.

Viewing only by default. With --act it also plays the person, and the file names say so: it starts a look test, waits
for it, picks treatment B, switches one beat's b-roll off, writes a note, and approves the plan. Run it on a demo
project (scripts/b65_demo.py), never on someone's real job.

    uv run --with playwright python scripts/b65_shots.py "<review url>" <out folder> [--act]
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--act", action="store_true")
    ap.add_argument("--look-wait", type=float, default=420.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def shot(page, name, scroll=None):
        if scroll is not None:
            page.evaluate("(y) => { const s = document.querySelector('.pl'); if (s) s.scrollTop = y < 0 ? s.scrollHeight : y; }", scroll)
            page.wait_for_timeout(500)
        page.screenshot(path=str(out / f"{name}.png"))
        print(out / f"{name}.png")

    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", headless=True)
        for scheme in ("light", "dark"):
            ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme=scheme)
            page = ctx.new_page()
            page.goto(args.url)
            page.wait_for_timeout(2000)
            shot(page, f"01_review_banner_{scheme}")
            page.get_by_role("button", name="Plan").first.click()
            page.wait_for_selector(".pl-beat")
            page.wait_for_timeout(2500)                 # the frames load
            shot(page, f"02_plan_board_{scheme}", 0)
            shot(page, f"03_plan_beats_{scheme}", 620)
            page.evaluate("() => { const s = document.querySelector('.pl'); const el = [...s.querySelectorAll('.pl-sec')][0]; s.scrollTop = el.offsetTop - 80; }")
            page.wait_for_timeout(400)
            shot(page, f"04_plan_sound_claims_{scheme}")
            shot(page, f"05_plan_look_settings_{scheme}", -1)
            if args.act and scheme == "light":
                page.get_by_role("button", name="Make a look test").click()
                page.wait_for_selector(".pl-vid", timeout=int(args.look_wait * 1000))
                page.wait_for_timeout(2500)
                shot(page, "06_look_test_ready_light_harness_as_person", -1)
                page.locator(".pl-tile").nth(1).get_by_role("button", name="Pick").click()
                page.wait_for_timeout(1500)
                shot(page, "07_look_picked_light_harness_as_person", -1)
                page.evaluate("() => { document.querySelector('.pl').scrollTop = 0; }")
                beat = page.locator(".pl-beat").nth(1)
                beat.get_by_role("switch", name="B-roll on the").click()
                beat.get_by_placeholder("A note on this beat").fill("The b-roll here is too dark; the line carries it")
                page.wait_for_timeout(600)
                shot(page, "08_plan_changed_light_harness_as_person", 0)
            ctx.close()
        if args.act:
            ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2, color_scheme="dark")
            page = ctx.new_page()
            page.goto(args.url)
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="Plan").first.click()
            page.wait_for_selector(".pl-vid")
            page.wait_for_timeout(2500)
            shot(page, "09_look_test_dark", -1)
            ctx.close()
        br.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
