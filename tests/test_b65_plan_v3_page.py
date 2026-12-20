"""B6.5 plan v3 shipped into the review page (8 Dec 2026): the design agreed in docs/b65_ui/plan_v3 runs on the real plan.
One button (Approve until any change, then Request changes, which sends them); a note on the whole plan; notes, removals
and sound changes per beat reach the agent through get_plan, the same contract the agent already reads; no prompt is
ever on the page; the sequence strip, the loader and the yellow warnings are the design's."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_b6_editor import draft, job, make_job, ok, pc  # noqa: E402, F401
from test_b65_plan import ASK  # noqa: E402
from test_b65_plan_v2 import _waiting  # noqa: E402

from luigi.editor import plan as plans  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "luigi" / "review" / "static"
JS = (STATIC / "plan.js").read_text(encoding="utf-8")
CSS = (STATIC / "app.css").read_text(encoding="utf-8")
PLAN_CSS = CSS[CSS.index("the plan step (B6.5, plan v3"):CSS.index("/* loading mark: the vendored ldrs grid")]


def fn(name: str) -> str:
    m = re.search(rf"^(?:export )?(?:async )?(?:function {name}\b|const {name} = ).*?(?=^(?:export |function |const |let |document\.|//))", JS, flags=re.M | re.S)
    assert m, name
    return m.group(0)


def test_one_button_approve_until_any_change_then_request_changes():
    assert 'const primaryMode = () => (nChanges() ? "send" : "approve");' in JS
    act = fn("primaryAct")
    assert 'decide("reject")' in act and 'decide("approve")' in act and "blocked(" in act, "a blocked claim never approves"
    assert "Send back" not in JS and fn("actions").count("primary()") == 1, "no separate Request changes button"
    p = fn("primary") + fn("syncPrimary")
    assert '"Approve"' in p and '"Request changes"' in p and "data: { mode: P.was || primaryMode() }" in p and "requestAnimationFrame" in p
    assert 'grid-template-areas:"l"' in PLAN_CSS and ".pl-lab{grid-area:l" in PLAN_CSS, "both labels in one cell: the width never changes"
    assert "translateY(6px)" in PLAN_CSS and "blur(2px)" in PLAN_CSS and ".pl-lab{transition:opacity 120ms linear;transform:none!important" in PLAN_CSS
    key = fn("approveKey")
    assert "primaryAct()" in key and "blocked(" in key, "Cmd+Enter presses the label shown"


def test_every_kind_of_change_counts_and_can_be_undone():
    lst = fn("changeList")
    for kind in ("c.drop_beats", "c.drop_cutaways", "c.hook", "c.texts", "c.notes", "c.note", "c.sound"):
        assert kind in lst, kind
    assert "nChanges = () => changeList(" in JS and "undo" in lst
    b = fn("body")
    for key in ("out.drop_beats", "out.drop_cutaways", "out.hook", "out.texts", "out.notes", "out.note", "out.sound"):
        assert key in b, key


def test_a_note_on_the_whole_plan_has_its_own_entry():
    note = fn("noteBlock")
    assert '"Add a note"' in note and '"What should change?"' in note and "c.note = ta.value" in note
    assert "footer()" in note, "writing the first letter turns Approve into Request changes"


def test_the_v3_parts_are_on_the_page():
    for part in ("seqStrip", "beatRow", "detail", "titleRow", "swapMenu", "notePop", "soundPanel", "costBlock", "changesSec", "callout"):
        fn(part)
    for words in ("Needs your eye", "Sound", "Cost", "Your changes", "Swap take", "Removed from the cut", "Put back", "Check claim", "Blocked",
                  "Written", "Making the cut", "Changes requested", "Cut ready", "Out of date", "Try again", "Ask for a new plan"):
        assert words in JS, words
    assert 'import { loader } from "/static/loader.js";' in JS and "pl-sk" in JS


def test_no_prompt_or_source_file_name_is_shown():
    assert "prompt" not in JS.lower().replace("prompts are never shown", ""), "the page never reads a prompt field"
    assert "line.name" not in JS and "g.what" in JS, "a generated item is named by what it makes"


def test_warnings_are_yellow_and_text_on_yellow_is_ink():
    assert "var(--warn)" not in PLAN_CSS and PLAN_CSS.count("var(--wait-bg)") >= 4
    assert ".pl-tag.is-warn{background:var(--wait-bg);color:var(--ink)}" in PLAN_CSS
    assert ".pl-line.is-luigi{background:linear-gradient(transparent 62%,var(--wait-bg) 62%)" in PLAN_CSS
    assert "font-family:serif" not in PLAN_CSS and "Georgia" not in PLAN_CSS


@ASK
def test_request_changes_reaches_the_agent_through_get_plan(job):  # noqa: F811
    store, pid, bp = _waiting(job)
    beats = bp["beats"]
    review = LocalBackend(store, "job", start_worker=False)
    changes = {"drop_beats": [beats[1]["id"]], "notes": {beats[0]["id"]: "Open on the glow", f"{beats[0]['id']}.broll": "Too dark"},
               "note": "Keep it under 20 seconds", "sound": {"room_tone": {"on": False}}}
    review.decide_plan({"id": pid, "action": "reject", "changes": changes})
    assert plans.get(store, pid)["state"] == "rejected"
    got = ok(job["api"].call("get_plan", {"project": "job"}))
    assert got["state"] == "rejected" and got["note_for_you"] == "Keep it under 20 seconds"
    assert got["notes_for_you"] == {beats[0]["id"]: "Open on the glow", f"{beats[0]['id']}.broll": "Too dark"}
    said = " | ".join(got["persons_changes"])
    assert "dropped the" in said and "switched room tone off" in said and "note on the b-roll of the" in said and ": Too dark" in said
    assert "Read their changes and notes, then propose a new plan" in got["next"] and "take_for_you" not in got


def test_a_role_used_twice_is_named_by_its_place():
    pl = {"beats": [{"id": "b1", "role": "hook"}, {"id": "b2", "role": "proof"}, {"id": "b3", "role": "proof"}]}
    assert plans.describe_changes({"drop_beats": ["b3"], "notes": {"b1": "x", "b2.broll": "y"}}, pl) == [
        "dropped the proof 3 beat", "note on the hook beat: x", "note on the b-roll of the proof 2 beat: y"]


def test_the_plan_card_contract_is_unchanged():
    """The Desktop card links to this page; the page posts to the same /api/plan/decide the v2 page used."""
    assert '"/api/plan/decide", { id: cur.id, action, changes: body(), seen: P.shown }' in JS and "P.shown = cur.version;" in JS
    assert json.dumps(sorted(plans.CHANGE_KEYS)) == json.dumps(sorted(("drop_beats", "drop_cutaways", "hook", "texts", "titles", "sound", "notes", "note", "caption_preset")))


# ---------------------------------------------------------------- the review of PR 40 (8 Dec 2026)
def _offer(store, pid, alts):
    row = plans.get(store, pid)
    pl = {**row["plan"], "alternatives": {"hook": alts}}
    with store.tx() as db:
        db.execute("UPDATE editor_plans SET plan=? WHERE id=?", (json.dumps(pl), pid))


@ASK
def test_a_swapped_take_reaches_the_agent_with_its_line_and_words(job):  # noqa: F811
    store, pid, bp = _waiting(job)
    _offer(store, pid, [{"line": "ln_two", "text": "I found the one lotion that works", "score": 0.7}])
    review = LocalBackend(store, "job", start_worker=False)
    import pytest

    from luigi.review.backend import ReviewError
    with pytest.raises(ReviewError, match="not one this plan offered"):
        review.decide_plan({"id": pid, "action": "reject", "changes": {"hook": "ln_elsewhere"}})
    review.decide_plan({"id": pid, "action": "reject", "changes": {"hook": "ln_two"}})
    got = ok(job["api"].call("get_plan", {"project": "job"}))
    assert got["take_for_you"] == {"line": "ln_two", "text": "I found the one lotion that works"}
    assert 'picked another take for the hook: "I found the one lotion that works" (line ln_two)' in got["persons_changes"]
    assert "opens on the take they picked" in got["next"]


@ASK
def test_notes_only_on_this_plans_beats_and_not_too_many(job):  # noqa: F811
    store, pid, bp = _waiting(job)
    b0 = bp["beats"][0]["id"]
    notes = {b0: "keep", f"{b0}.broll": "keep too", f"{b0}.prompt": "no", "nope": "no", **{f"x{n}": "flood" for n in range(100)}}
    LocalBackend(store, "job", start_worker=False).decide_plan({"id": pid, "action": "reject", "changes": {"notes": notes}})
    assert plans.get(store, pid)["changes"]["notes"] == {b0: "keep", f"{b0}.broll": "keep too"}
    assert len(plans.clean_person_changes({"notes": {f"k{n}": "v" for n in range(100)}})["notes"]) == plans.MAX_NOTES


@ASK
def test_a_decision_on_a_plan_the_page_never_showed_is_refused(job):  # noqa: F811
    import pytest

    from luigi.review.backend import ReviewError
    store, pid, bp = _waiting(job)
    review = LocalBackend(store, "job", start_worker=False)
    seen = review.plan()["plan"]["version"]
    row = plans.get(store, pid)                          # the agent sends more: the waiting plan is rewritten under the same id
    with store.tx() as db:
        db.execute("UPDATE editor_plans SET plan=? WHERE id=?", (json.dumps({**row["plan"], "estimate_usd": 9.0}), pid))
    with pytest.raises(ReviewError) as e:
        review.decide_plan({"id": pid, "action": "reject", "changes": {"note": "x"}, "seen": seen})
    assert e.value.code == "plan_changed" and e.value.status == 409 and plans.get(store, pid)["state"] == "waiting"
    now = review.plan()["plan"]["version"]
    assert now != seen
    review.decide_plan({"id": pid, "action": "reject", "changes": {"note": "x"}, "seen": now})
    assert plans.get(store, pid)["state"] == "rejected" and review.plan()["plan"]["words"] == "Changes requested"


def test_the_page_never_redraws_under_a_press_or_a_draft():
    assert "syncPrimary(keepBtn)" in fn("footer"), "the button is updated in place"
    assert 'side.querySelector(".pl-foot")' in fn("panel") and "foot.before(" in fn("panel")
    assert '"blur"' not in JS and '"change"' not in JS, "no redraw when a field loses focus"
    assert "busyHere()" in fn("draw") and "later()" in fn("draw"), "a poll waits while a field is being written"
    assert "main.firstElementChild === P.host" in fn("renderPlan")
    assert "commitDrafts()" in fn("approveKey") and "commitDrafts()" in fn("primaryAct"), "an open note is kept before anything is sent"
    assert 'closest(".pl-wrap, .pl-notep")' in JS, "Cmd+Enter works from the plan's own fields"
    assert 'save(); approveKey();' in fn("notePop")
    d = fn("decide")
    assert "finally { P.sending = false; }" in d and d.count("loadPlan(true)") == 2, "no second send; a refused send reads the plan again"
    assert "if (x.status === 409) draw(true);" in d and "draw(true);" in d
    assert '"Ctrl ↵"' in JS and 'kbd("⌘↵")' not in JS
    assert "if (!all.length" in fn("seqStrip")
    assert "remove its words or the beat first" not in JS and "Luigi plans again" in JS


# ---------------------------------------------------------------- the re-review of PR 40 (8 Dec 2026)
def test_a_note_key_is_matched_whole_so_beat_ids_may_hold_dots():
    pl = {"beats": [{"id": "b.1", "role": "hook"}, {"id": "b2", "role": "proof"}]}
    notes = {"b.1": "a", "b.1.broll": "b", "b2.broll": "c", "b": "no", "b.1.other": "no", "b2.x": "no"}
    assert plans.own_notes(notes, pl) == {"b.1": "a", "b.1.broll": "b", "b2.broll": "c"}
    assert plans.describe_changes({"notes": {"b.1": "a", "b.1.broll": "b"}}, pl) == ["note on the hook beat: a", "note on the b-roll of the hook beat: b"]
    assert 'replace(/\\.broll$/, "")' in fn("beatOf")


@ASK
def test_the_version_covers_the_spend_on_the_page(job):  # noqa: F811
    import pytest

    from luigi.editor import spend
    from luigi.review.backend import ReviewError
    store, pid, bp = _waiting(job)
    review = LocalBackend(store, "job", start_worker=False)
    seen = review.plan()["plan"]["version"]
    spend.set_limit(store, store.project("job")["id"], 25.0, "human:test")        # "Over limit" may read differently now
    assert review.plan()["plan"]["version"] != seen
    with pytest.raises(ReviewError) as e:
        review.decide_plan({"id": pid, "action": "reject", "changes": {"note": "x"}, "seen": seen})
    assert e.value.code == "plan_changed"


def test_a_forced_read_waits_for_the_one_in_flight_and_the_popover_shows_the_shortcut():
    load = fn("loadPlan")
    assert "await P.busy" in load and "P.busy = new Promise" in load and "if (!force) return;" in load
    assert '"Save and request changes"' in fn("notePop") and "kbd(KEY)" in fn("notePop")
