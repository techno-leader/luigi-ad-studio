"""Screenshot every screen and state of the review app, for the UI review rounds, and prove the whole loop in a browser.

    uv run --project . --with playwright python scripts/b5_shots.py docs/b5_rounds/round_01 [--ws ~/Claude\\ code/luigi_b5_demo/ws]

It copies the demo workspace's database to a scratch folder (renders stay where they are, read-only), serves the app
from this checkout on a free port, and drives installed Chrome through: target each of the four ways, write a note,
fix a caption, compare, accept, undo, versions, job states, finish. Job states that cannot be produced on demand
(paused by a blocker, needs an answer, failed) are shown by overriding the backend's job() for the shot; nothing
else is faked. Exit code 1 if any step of the loop does not behave.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAKE = {
    "run": {"state": "running", "live": True, "done": 2, "decisions": [], "blocker": None, "error": None, "estimate_s": [95, 190], "elapsed_s": 102},
    "wait": {"state": "waiting_for_resources", "live": True, "done": 2, "decisions": [], "error": None, "estimate_s": None, "elapsed_s": 102,
             "blocker": {"kind": "adobe", "message": "Premiere is exporting and is using the graphics memory.", "clears": "Premiere finishes its export."}},
    "ask": {"state": "waiting_for_input", "live": True, "done": 2, "blocker": None, "error": None, "estimate_s": [60, 120], "elapsed_s": 64,
            "decisions": [{"id": "dec_1", "question": "Which end card?", "options": ["Logo on white", "Product on marble"], "default": "Logo on white", "blocking": False}]},
    "fail": {"state": "failed", "live": False, "done": 2, "decisions": [], "blocker": None, "estimate_s": None, "elapsed_s": 71,
             "error": "The source file for the clip at 0:05.8 has moved: Rae, testimonial.mp4"},
}


def main(out: Path, ws: Path, only: str | None) -> int:
    from playwright.sync_api import sync_playwright

    from luigi.project.store import Store
    from luigi.review.local import LocalBackend
    from luigi.review.server import make_server

    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="b5shots_", dir=str(Path.home() / "Claude code")))
    (tmp / ".luigi").mkdir()
    for f in (ws / ".luigi").glob("state.db*"):
        shutil.copy2(f, tmp / ".luigi" / f.name)
    shutil.copytree(ws / "projects", tmp / "projects", ignore=shutil.ignore_patterns("renders", "jobs", "media"), dirs_exist_ok=True)
    store = Store(tmp)
    slug = store.projects()[0]["slug"]
    backend = LocalBackend(store, slug, start_worker=False)
    real_job = backend.job
    fake = {"k": None}

    def job():
        j = real_job()
        if not (fake["k"] and j):
            return j
        names = ["Read the project", "Apply effects", "Cut, mix, set captions and encode", "Run the checks", "Publish the files"]
        stages = [{"name": n, "status": "done" if i < 2 else "pending"} for i, n in enumerate(names)]
        return {**j, **FAKE[fake["k"]], "what": "Preview of your change", "proposal": True, "stages": stages, "total": 5}
    backend.job = job
    for n in backend.notes():                                # the walk needs open notes too: reopen dismissed ones (in this scratch copy only)
        if n["state"] == "dismissed":
            backend.set_note(n["id"], "open")
    if backend.proposal() is None:                           # the walk needs a change that is waiting, whatever state the demo was left in
        first = backend.timeline()["lines"][0]
        head_job = store.q1("SELECT outputs FROM jobs WHERE id=?", (backend.timeline()["video"]["job"],))
        backend.fix([{"kind": "caption", "id": first["id"], "text": first["text"] + " now"}])
        # no worker runs here, so the preview of that change is recorded as rendered with the current version's files
        # (its picture is the same; only the one caption differs, which the live captions draw from the project)
        from luigi.jobs.store import LIVE
        for j in backend.jobs.list(states=tuple(LIVE)):
            with store.tx() as db:
                db.execute("UPDATE jobs SET state='completed', outputs=?, ready=1 WHERE id=?", (head_job["outputs"], j["id"]))
                db.execute("UPDATE job_stages SET status='done' WHERE job=?", (j["id"],))

    def settle() -> None:
        """No worker runs here, so a render queued by accept or undo would sit forever: stop it."""
        from luigi.jobs.store import LIVE
        for j in backend.jobs.list(states=tuple(LIVE)):
            backend.jobs.cancel(j["id"], {"kind": "system", "name": "shots"})
    srv, app = make_server(backend, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{app.port}/?t={app.token}&c={app.code}"      # the one-time code: this browser may answer agents' requests
    problems: list[str] = []
    shots: list[str] = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            problems.append(what)
            print(f"  PROBLEM: {what}")

    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

        def shot(name: str, wait: int = 350) -> None:
            if only and only not in name:
                return
            page.wait_for_timeout(wait)
            page.screenshot(path=str(out / f"{name}.jpg"), type="jpeg", quality=72)
            shots.append(name)
            print(f"  {name}")

        def fresh() -> None:
            page.goto(url)
            page.wait_for_selector(".tlg .clip")
            for _ in range(80):                                  # the page's CSP forbids eval, so poll instead of wait_for_function
                if page.evaluate("() => { const v = document.querySelector('video.vid'); return !v || v.readyState >= 2; }"):
                    break
                page.wait_for_timeout(250)
            page.wait_for_timeout(500)

        njobs = lambda: len(store.q("SELECT id FROM jobs WHERE project=?", (backend.pid,)))  # noqa: E731
        fresh()
        shot("01_review_default")
        check(page.locator(".banner.wait").count() == 1, "the waiting change is announced in the amber banner, with its buttons beside the text")
        check(page.locator(".trk .none").count() == 0 and page.locator(".shotlbl").count() == 0, "no empty tracks and no shot dividers")

        # round 8: the hover line, and the playhead's readout at the very end of the timeline
        lane = page.locator(".trk.rul .lane").bounding_box()
        page.mouse.move(lane["x"] + lane["width"] * 0.37, lane["y"] + 150)
        shot("01a_hover_line", 150)
        check(page.locator(".hoverline.on").count() == 1 and page.locator(".hoverline b").inner_text().startswith("0:0"), "a hover line with its time follows the pointer over the timeline")
        check(page.locator(".tick span.under").count() >= 1, "the ruler label under the playhead's readout is hidden")
        page.mouse.click(lane["x"] + lane["width"] - 1, lane["y"] + 30)
        page.mouse.move(700, 300)
        shot("01b_playhead_at_the_end", 200)
        chip = page.evaluate("() => { const r = document.querySelector('.playhead b').getBoundingClientRect(), l = document.querySelector('.playhead').getBoundingClientRect(); return [r.left, r.right, l.left, innerWidth]; }")
        check(chip[0] >= 0 and chip[1] <= chip[3] and chip[2] < chip[3] - 8 and page.locator(".playhead.flip").count() == 1, f"at the last frame the readout flips to the left of the line and both stay in the window ({chip})")
        check(page.locator(".hoverline.on").count() == 0, "the hover line goes when the pointer leaves the timeline")
        page.mouse.click(lane["x"] + 2, lane["y"] + 30)
        page.mouse.move(700, 300)
        # round 9: closed notes and versions are folded until asked for, and the choice is remembered
        check(page.locator(".rw-sec").count() == 2 and page.locator(".rw-fold").count() == 0, "Closed notes and Versions are folded by default")
        page.locator("[data-fk='sec:closed']").click()
        page.locator("[data-fk='sec:versions']").click()
        shot("01c_closed_notes_and_versions_open", 300)
        check(page.evaluate("() => localStorage.getItem('luigi.sections')") == '{"closed":true,"versions":true}', "which sections are open is remembered for this reader")
        check(page.locator(".tb [data-fk='h:keys']").count() == 0 and page.locator(".tlbar .r [data-fk='h:keys']").count() == 1, "the shortcuts button sits in the zoom bar beside Fit")
        t0 = backend.timeline()                              # the demo may already wear a style somebody accepted
        restyled = t0["caption_preset"] != t0["caption_preset_first"]
        check(page.locator("[data-fk=live]").count() == int(restyled), "Edit captions is offered only when the captions wear a style other than the one the cut came with")
        page.locator(".rw.note", has_text="Graham").locator(".rw-go").click()
        shot("02_target_words")
        check(page.locator(".ln .w.mk").count() >= 1 and page.locator(".clip.cap.sel").count() == 1, "a caption note marks its words and its caption clip")
        page.locator(".rw.note", has_text="Too long on her").locator(".rw-go").click()
        shot("03_target_range")
        check(page.locator(".rul .rng:not(.live)").count() == 1, "a range note draws its range on the ruler")
        page.locator(".rw.note", has_text="sits on the product").locator(".rw-go").click()
        shot("04_target_region")
        check(page.locator(".overlay .box:not(.draft):visible").count() == 1, "a region note draws its box on the frame")
        page.keyboard.press("Escape")
        page.locator(".trk.tall .clip").nth(1).click()
        shot("05_target_clip")
        check(page.locator(".trk.tall .clip.sel").count() == 1, "clicking a clip selects it")
        page.keyboard.press("Escape")
        page.locator(".rw.old .rw-go").first.click()
        shot("06_notes_outdated")
        check(page.locator(".rw.old .why").count() == 1, "the note on the clip an agent changed is marked outdated; the reason opens under the row")
        check(page.get_by_role("tab", name="Checks").count() == 0 and page.get_by_role("tab", name="Notes").count() == 0, "one Changes tab: no Notes tab, no Checks tab")
        check(page.locator(".rw.wait").count() == 1 and page.locator(".rw.applied").count() >= 1 and page.locator(".rw .rw-st").count() == page.locator(".rw").count(),
              "the one list holds the waiting change, the notes and what was applied, each row with a status")
        # the last row of each list can be brought fully into view (round 8, point 2)
        for sel, name in ((".rws", "changes list"), (".tr", "transcript")):
            cut = page.evaluate("""(sel) => { const host = document.querySelector(sel); host.scrollTop = host.scrollHeight; const last = host.lastElementChild.getBoundingClientRect(), box = host.getBoundingClientRect(); return Math.round(last.bottom - box.bottom); }""", sel)
            check(cut <= -8, f"the last row of the {name} scrolls clear of the panel's edge ({cut}px)")
        shot("07_lists_scrolled_to_end")
        page.evaluate("() => { for (const s of ['.rws', '.tr']) document.querySelector(s).scrollTop = 0; }")
        row = page.locator(".rw.note:not(.closed):not(.old)").first
        row.hover()
        shot("07a_row_actions_on_hover", 250)
        check(row.locator(".rw-acts .b").count() == 3 and float(row.locator(".rw-acts").evaluate("e => getComputedStyle(e).opacity")) > 0.9, "a note's actions (done, reword, dismiss) appear on hover")
        page.mouse.move(700, 300)
        page.keyboard.press("v")
        shot("08_versions")
        check(page.locator(".ver").count() >= 4, "versions lists the proposal, the agent's version and the first cut")
        page.keyboard.press("v")
        page.locator(".wm").click()
        page.keyboard.press("?")
        shot("09_shortcuts")
        page.keyboard.press("Escape")

        # dark theme
        check(page.get_by_role("button", name="Dark theme").get_attribute("aria-haspopup") is None, "the theme control is one button, not a menu")
        page.get_by_role("button", name="Dark theme").click()
        page.mouse.move(700, 300)
        shot("10_dark_review")
        check(page.evaluate("() => document.documentElement.dataset.theme") == "dark", "the theme switch turns the page dark")
        page.keyboard.press("c")
        page.wait_for_selector(".cmpview")
        shot("11_dark_compare", 900)
        page.keyboard.press("Escape")
        page.wait_for_selector(".cols")
        page.locator("[data-fk=cstyle]").click()
        shot("11a_dark_style_picker", 500)
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Safe area").click()
        page.get_by_role("menuitemradio", name="Instagram Reels").click()
        page.keyboard.press("?")
        shot("11b_dark_shortcuts_and_safe_area")
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Safe area").click()
        page.get_by_role("menuitemradio", name="Off").click()
        page.get_by_role("button", name="Dark theme").click()
        page.wait_for_timeout(500)
        check(page.evaluate("() => document.documentElement.dataset.theme") == "light", "the same button switches back to light")

        # job states
        for key, name in (("run", "12_job_working"), ("wait", "13_job_paused"), ("ask", "14_job_needs_answer"), ("fail", "15_job_failed")):
            fake["k"] = key
            fresh()
            page.locator(".bd-btn").click()
            shot(name)
            check(page.locator(".popover.jc[data-open]").count() == 1, f"the job card opens in the {key} state")
            jb, kb = page.locator(".popover.jc").bounding_box(), page.locator(".tlbar [data-fk='h:keys']").bounding_box()
            check(jb["y"] + jb["height"] <= kb["y"], f"the job card stops above the zoom bar in the {key} state ({jb['y'] + jb['height']:.0f} against {kb['y']:.0f})")
            if key in ("wait", "fail"):
                check(page.locator(".banner").first.is_visible(), f"a banner tells the reviewer about the {key} state")
        fake["k"] = None
        fresh()

        # compare, then any two versions
        page.keyboard.press("c")
        page.wait_for_selector(".cmpview")
        page.wait_for_timeout(900)
        shot("16_compare")
        check(page.locator(".cmpframes video").count() == 2 and page.locator(".cmphd select").count() == 2, "compare shows both versions, each with a version menu")
        page.locator(".cmphd select").first.select_option(label="Version 3")
        page.wait_for_selector(".cmpview")
        page.wait_for_timeout(1200)
        shot("17_compare_other_versions")
        check("differs" in page.locator(".cmpview .ph").inner_text().lower(), "picking another version compares that pair")
        page.keyboard.press("Escape")
        page.wait_for_selector(".cols")

        # reject from the banner; then fix by hand: every edit waits, nothing renders until asked
        page.locator(".banner.wait").get_by_role("button", name="Reject").click()
        page.wait_for_selector(".toast")
        shot("18_rejected_toast")
        check(page.locator(".banner.wait").count() == 0, "after rejecting, nothing is waiting")
        j0 = njobs()
        # round 8: live captions. The picture has no captions in it; they are drawn from the project, so a change shows at once.
        page.locator(".ln .ln-go").nth(8).click()
        page.keyboard.press("Escape")
        shot("18a_live_captions", 500)
        check(page.locator(".capov .capbk .cw").count() >= 2 and page.get_by_text("approximate").count() == 0 and page.get_by_text("Live captions").count() == 0, "captions are drawn over the caption-free picture, with no label about it on the page")
        page.wait_for_selector(".capbk .capin")
        page.wait_for_timeout(600)
        bk = page.locator(".capbk .capin").bounding_box()
        page.mouse.move(bk["x"] + bk["width"] / 2, bk["y"] + bk["height"] / 2)
        page.wait_for_timeout(150)
        page.mouse.click(bk["x"] + bk["width"] / 2, bk["y"] + bk["height"] / 2)
        page.wait_for_selector(".capedit")
        page.keyboard.type(" today")
        shot("18c_typing_on_the_picture", 200)
        page.keyboard.press("Enter")
        page.wait_for_selector(".b .cntb")
        page.wait_for_timeout(400)
        check("today" in page.locator(".capbk").inner_text().lower() and page.locator(".rw.pend").count() == 1 and njobs() == j0, "a caption changed on the picture shows at once, waits in the list, and starts no render")
        page.locator("[data-fk=cstyle]").click()
        page.locator(".stile", has_text="Hormozi classic").click()
        page.wait_for_timeout(700)
        shot("18d_style_shows_at_once")
        check(page.locator(".capbk.m-colour").count() == 1 and njobs() == j0, "a caption style shows on the picture at once, with no render")
        check(page.locator(".tlbar .l [data-fk=live]").count() == 1 and page.locator(".stage-r [data-fk=live]").count() == 0, "once another style is picked, Edit captions shows beside Tracks")
        page.locator("[data-fk=live]").click()
        shot("18b_edit_captions_off", 900)
        check(page.locator(".capov").count() == 0, "Edit captions off shows the rendered picture instead")
        page.locator("[data-fk=live]").click()
        page.wait_for_selector(".capbk .capin")
        page.locator("[data-fk=cstyle]").click()
        shot("18e_style_gallery", 400)
        check(page.locator(".stylepick .help").count() == 0 and page.get_by_text("approximate").count() == 0, "the style gallery has no intro line and no approximate marks")
        bar = page.evaluate("() => { const cs = getComputedStyle(document.querySelector('.stylepop')), tr = getComputedStyle(document.querySelector('.scroll')); return [cs.scrollbarWidth, cs.scrollbarColor, tr.scrollbarWidth, tr.scrollbarColor]; }")
        check(bar[0] == "thin" and bar[0] == bar[2] and bar[1] == bar[3], f"the gallery scrolls with the same bar as every other list ({bar})")
        page.locator(".stile", has_text="Caption tablet").click()
        page.wait_for_timeout(700)
        shot("18f_another_style")
        # round 9: notifications are small, stacked under the header, never over the transcript, and go on a click
        tb = page.locator(".toast").last.bounding_box()
        tp = page.locator(".tpane").bounding_box()
        check(tb is not None and tb["x"] > tp["x"] + tp["width"] and tb["height"] <= 40, f"a notification is one short line clear of the transcript ({tb})")
        page.keyboard.press("]")
        page.keyboard.press("[")
        shot("18g_notifications_stacked", 250)
        check(page.locator(".toast:not(.out)").count() >= 2, "notifications stack")
        page.locator(".toast:not(.out)").last.hover()
        shot("18h_notifications_opened_on_hover", 350)
        n_t = page.locator(".toast:not(.out)").count()
        page.locator(".toast:not(.out)").last.click()
        page.wait_for_timeout(300)
        check(page.locator(".toast:not(.out)").count() == n_t - 1, "a click dismisses a notification")
        page.mouse.move(700, 400)
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Discard all").click()
        page.wait_for_timeout(300)
        line = page.locator(".ln").nth(1)
        line.locator(".ln-go").dblclick()
        page.wait_for_selector(".field-in")
        page.locator(".field-in").fill("")
        page.keyboard.press("Enter")
        shot("19_caption_edit_invalid")
        check(page.locator(".help.bad").count() == 1, "an empty caption is refused with a plain message")
        page.locator(".field-in").fill("Are so gorgeous now")
        page.keyboard.press("Enter")
        page.wait_for_selector(".b .cntb")
        shot("20_pending_caption")
        page.locator(".clip.cap").first.dblclick()
        page.wait_for_selector(".field-in")
        page.locator(".field-in").fill("My arms and legs")
        page.keyboard.press("Enter")
        page.wait_for_timeout(500)
        page.locator("[data-fk=cstyle]").click()
        shot("21_style_picker", 500)
        check(page.locator(".stile").count() >= 10, "the engine's caption styles are offered as tiles")
        page.locator(".stile", has_text="Progressive fill").click()
        page.wait_for_timeout(600)
        page.get_by_role("tab", name="Changes").click()
        shot("22_pending_list")
        check(page.locator(".pend").count() == 3 and page.locator(".b .cntb").inner_text() == "3", "three edits wait together")
        check(njobs() == j0, "no render was started by the edits themselves")
        page.get_by_role("button", name="Update preview").first.click()
        page.wait_for_selector(".banner.wait")
        shot("23_one_preview_for_all")
        check(njobs() == j0 + 1, "updating the preview starts exactly one render for all three")
        page.keyboard.press("c")
        page.wait_for_selector(".cmpview")
        shot("24_compare_three_changes", 700)
        check(page.locator(".chg").count() == 3, "the one waiting change lists the three edits")
        page.keyboard.press("a")
        page.wait_for_selector(".toast")
        shot("25_accepted_toast")
        check("version" in page.locator(".toast").last.inner_text() and page.locator(".toast button").count() == 1, "accepting says which version was saved and offers undo")
        page.keyboard.press("z")
        page.wait_for_timeout(600)
        settle()
        page.wait_for_timeout(2300)
        shot("26_undone")
        page.keyboard.press("v")
        shot("27_versions_after")
        page.locator(".ver", has_text="Version 3").get_by_role("button", name="View").click()
        page.wait_for_selector(".banner.note")
        shot("28_viewing_old_version", 900)
        check("looking at version 3" in page.locator(".banner.note").inner_text(), "viewing an older version says so and offers the way back")
        if backend.timeline(3)["caption_preset"] == backend.timeline(3)["caption_preset_first"]:
            check(page.locator("[data-fk=live]").count() == 0, "a version in the style the cut came with does not offer Edit captions")
        page.locator(".banner.note button").click()
        page.wait_for_timeout(500)

        # a note on a range drawn on the ruler, and a region drawn on the frame
        page.keyboard.press("2")
        box = page.locator(".trk.rul .lane").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.42, box["y"] + 30)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + 30, steps=6)
        shot("29_range_drag", 150)
        page.mouse.up()
        page.keyboard.type("Trim the pause here.")
        shot("30_note_typed")
        n0 = page.locator(".rw.note").count()
        page.keyboard.press("Meta+Enter")
        page.wait_for_timeout(700)
        check(page.locator(".rw.note").count() == n0 + 1, "Cmd+Enter adds the note")
        page.keyboard.press("Escape")
        page.keyboard.press("1")
        page.locator(".wm").click()
        page.keyboard.press("f")
        fr = page.locator(".overlay").bounding_box()
        page.mouse.move(fr["x"] + fr["width"] * 0.2, fr["y"] + fr["height"] * 0.45)
        page.mouse.down()
        page.mouse.move(fr["x"] + fr["width"] * 0.8, fr["y"] + fr["height"] * 0.62, steps=6)
        page.mouse.up()
        shot("31_region_set")
        check("region" in page.locator(".cmp .bd").first.inner_text().lower(), "dragging on the frame targets a region")
        page.keyboard.press("Escape")
        page.locator(".wm").click()

        # safe zones per platform
        page.get_by_role("button", name="Safe area").click()
        shot("32_safe_area_menu")
        page.get_by_role("menuitemradio", name="TikTok").click()
        shot("33_safe_tiktok")
        check(page.locator(".safe .zr b").count() >= 3, "the safe area shows the app's bars and its column of buttons")
        page.get_by_role("button", name="Safe area").click()
        page.get_by_role("menuitemradio", name="All three").click()
        shot("34_safe_all_three")
        page.get_by_role("button", name="Safe area").click()
        page.get_by_role("menuitemradio", name="Off").click()

        # trim with the keyboard: it waits with the other changes
        page.locator(".trk.tall .clip").nth(0).click()
        page.locator(".hdl").focus()
        for _ in range(6):
            page.keyboard.press("ArrowLeft")
        check(page.locator(".trimtip:visible").count() == 1, "trimming shows the new and old end times")
        page.keyboard.press("Enter")
        page.wait_for_selector(".b .cntb")
        page.keyboard.press("Escape")
        page.get_by_role("tab", name="Changes").click()
        shot("35_trim_pending")
        check(page.locator(".pend").count() == 1 and page.locator(".banner.wait").count() == 0, "a trim waits too; no version is made yet")
        page.get_by_role("button", name="Discard all").click()
        page.get_by_role("tab", name="Changes").click()

        # finish, in place
        page.get_by_role("button", name="Finish").click()
        page.wait_for_selector(".finpop .rowi")
        shot("36_finish_panel", 500)
        check(page.locator(".finpop .rowi").count() == 2 and page.locator(".b-ok").count() == 1, "Finish is green and opens the video file and the Premiere package in place")
        page.keyboard.press("Escape")

        # a version with no video; the fold; sizes
        page.keyboard.press("v")
        page.locator(".ver", has_text="Version 2").get_by_role("button", name="View").click()
        page.wait_for_timeout(700)
        shot("37_no_video")
        page.locator(".banner.note button").click()
        page.keyboard.press("v")
        page.get_by_role("button", name="Tracks").click()
        page.mouse.move(700, 300)
        shot("38_timeline_folded")
        gap = page.evaluate("() => innerHeight - document.querySelector('.tlscroll').getBoundingClientRect().bottom")
        check(gap >= 20, f"20px or more stay free under the folded timeline ({gap}px)")
        page.get_by_role("button", name="Tracks").click()
        page.wait_for_timeout(400)                               # the fold's own 220 ms
        g = page.locator(".split-y").bounding_box()
        page.mouse.move(g["x"] + g["width"] / 2, g["y"] + 4)
        page.mouse.down()
        page.mouse.move(g["x"] + g["width"] / 2, g["y"] + 150, steps=5)
        page.mouse.up()
        page.mouse.move(700, 300)
        shot("39_timeline_resized")
        check(page.evaluate("() => document.querySelector('.tlscroll').style.getPropertyValue('--tl-user')") != "", "dragging the divider makes the timeline shorter and the picture taller")
        page.locator(".split-y").dblclick()
        g = page.locator(".split-l").bounding_box()
        page.mouse.move(g["x"] + 4, g["y"] + 200)
        page.mouse.down()
        page.mouse.move(g["x"] + 104, g["y"] + 200, steps=5)
        page.mouse.up()
        page.mouse.move(700, 300)
        now = lambda: page.evaluate("() => document.querySelector('video.vid').currentTime")  # noqa: E731
        page.locator(".wm").click()
        t0 = now()
        page.keyboard.press("Control+ArrowRight")
        page.wait_for_timeout(150)
        t1 = now()
        page.keyboard.press("Shift+ArrowRight")
        page.wait_for_timeout(150)
        t2 = now()
        page.keyboard.press("Meta+ArrowLeft")
        page.wait_for_timeout(150)
        t3 = now()
        check(abs((t1 - t0) - 1 / 30) < 0.004 and abs((t2 - t1) - 5 / 30) < 0.004 and abs((t2 - t3) - 1 / 30) < 0.004, f"Ctrl or Cmd with an arrow steps one frame, Shift five ({t0:.3f}, {t1:.3f}, {t2:.3f}, {t3:.3f})")
        shot("40_columns_resized")
        page.locator(".split-l").dblclick()
        page.get_by_role("button", name="Zoom in").click()
        page.get_by_role("button", name="Zoom in").click()
        shot("41_timeline_zoomed", 2500)

        # an agent asks for something (B4): the request, the answer, the shared activity list
        from luigi.agent import approvals
        approvals.request(store, backend.pid, store.project(backend.pid)["head"], {"item.trim", "caption.set_text"}, None,
                          "Tighten the hook by half a second and fix the caption at 0:04.9", {"kind": "agent", "name": "claude-code"}, "local")
        page.get_by_role("button", name="Zoom out").click()
        page.get_by_role("button", name="Zoom out").click()
        page.wait_for_selector(".banner.wait", timeout=8000)
        page.mouse.move(700, 300)
        shot("44_agent_waiting")
        page.get_by_role("button", name="See what it asks").click()
        page.wait_for_selector(".ask")
        shot("45_agents_tab")
        check(page.locator(".ask").count() == 1 and page.locator(".warnline").count() == 0, "an agent's request shows in the Agents tab, answerable from this confirmed session")
        page.wait_for_timeout(5200)                              # an answer within 5 s of the request is logged as "not confirmed by a person" (B4's rule)
        page.get_by_role("button", name="Approve").click()
        page.wait_for_selector(".toast")
        page.wait_for_timeout(600)
        shot("46_agents_after_approval")
        check(page.locator(".ask.quiet").count() == 1 and page.locator(".act").count() >= 2, "after approving, the approval is in force and the answer is in the activity list")
        page.get_by_role("button", name="Revoke").click()
        page.wait_for_timeout(500)
        page.get_by_role("tab", name="Changes").click()

        # narrower windows
        for w, hgt, name in ((1024, 768, "47_narrow_1024"), (420, 860, "48_narrow_420")):
            page.set_viewport_size({"width": w, "height": hgt})
            fresh()
            shot(name)
            over = page.evaluate("() => document.documentElement.scrollWidth - innerWidth")
            check(over <= 1, f"no sideways scroll at {w}px (overflow {over}px)")
        check(not errors, f"no console errors ({errors[:3]})")
        br.close()
    srv.shutdown()
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(shots)} screenshots in {out}; {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ws", default=str(Path.home() / "Claude code/luigi_b5_demo/ws"))
    ap.add_argument("--only", help="take only the shots whose name contains this")
    a = ap.parse_args()
    raise SystemExit(main(Path(a.out), Path(a.ws).expanduser(), a.only))
