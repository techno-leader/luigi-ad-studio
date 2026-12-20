"""B6, first independent review (2 Dec 2026): one test per finding, each failing on the code as reviewed (fcb46d7).

1. a protection a person set cannot be overwritten, and a rejected or folded agent change takes back only its own;
2. a run's limits cannot be reset by the agent they bind;
3. the kind of write is decided by Luigi, and open questions and limits hold for every kind;
4. a relayed answer stays visible until confirmed, and a preference cannot be laundered or reach other projects;
5 to 7 and the minor findings: exact feedback scope, notes of a replaced draft, one writer per run, a read that reads."""
import copy
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF, api_for, grant  # noqa: E402
from test_b6_editor import draft, make_job, next_run, ok, pc  # noqa: E402

from luigi.agent import Api, Scope  # noqa: E402
from luigi.editor import cli as ecli  # noqa: E402
from luigi.editor import loop, proposals  # noqa: E402
from luigi.project.ops import OpError  # noqa: E402
from luigi.project.service import Service  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

PERSON = {"kind": "human", "name": "ravi"}
TWO = {**BRIEF, "offer": "Clarava body lotion and Barrier Booster"}


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch)
    yield j
    j["store"].close()


def caps_of(store):
    doc = Service(store).open("job").doc
    return doc, sorted(doc["captions"], key=lambda k: doc["captions"][k]["tl"]["in"])


def protect(store, target, text="set by the person"):
    svc = Service(store)
    r = svc.apply("job", store.project("job")["head"], [{"op": "constraint.add", "target": target, "property": "*", "instruction": text}], PERSON, "protect")
    doc = svc.open("job").doc
    return next(k for k, v in doc["constraints"].items() if v["instruction"] == text), r["revision"]


def granted(store, call):
    out = call()
    if not out["ok"] and out["error"]["code"] == "approval_required":
        grant(store, out)
        out = call()
    return out


# ---------------------------------------------------------------- 1. protections
def test_an_agent_cannot_overwrite_a_persons_protection_and_reject_cannot_delete_it(job):
    store, api, svc = job["store"], job["api"], Service(job["store"])
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    victim = sorted(svc.open("job").doc["items"])[0]
    cid, _ = protect(store, {"id": victim})
    mine = svc.open("job").doc["constraints"][cid]
    assert mine["by_kind"] == "human"
    note = review.add_note({"kind": "shot", "item": victim}, "tighten this")
    over = [{"op": "constraint.add", "id": cid, "target": {"id": "itm_0000000000000000"}, "property": "text", "instruction": "x"}]
    out = granted(store, lambda: pc(job, notes=[note["id"]], ops=over))
    assert out["error"]["code"] == "protected" and "not a new con_ id" in out["error"]["message"]
    both = granted(store, lambda: pc(job, notes=[note["id"]], ops=[*over, {"op": "item.remove", "id": victim}]))
    assert not both["ok"] and svc.open("job").doc["constraints"][cid] == mine and victim in svc.open("job").doc["items"]
    # the same through the B4 tool that is on main
    head = store.project("job")["head"]
    b4 = granted(store, lambda: api.call("apply_edit_batch", {"project": "job", "expected_revision": head, "ops": [*over, {"op": "item.remove", "id": victim}]}))
    assert b4["error"]["code"] == "protected" and "not a new con_ id" in b4["error"]["message"] and store.project("job")["head"] == head
    alone = granted(store, lambda: pc(job, notes=[note["id"]], ops=[{"op": "item.remove", "id": victim}]))
    assert alone["error"]["code"] == "protected"


def test_undoing_an_agents_change_takes_back_only_the_protections_that_change_made(job):
    store, svc = job["store"], Service(job["store"])
    job["key"] = ok(job["api"].call("start_edit_run", {"project": "job"}))["run_key"]
    d = ok(job["api"].call("draft_blueprint", {"project": "job"}))
    cid, _ = protect(store, {"track": "A3"}, "person: nothing goes on this track")
    w = granted(store, lambda: pc(job, blueprint=d["blueprint"]))
    assert w["ok"], w
    doc = svc.open("job").doc
    agents = [k for k, v in doc["constraints"].items() if v.get("by_kind") == "agent"]
    assert agents and cid in doc["constraints"]
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    w2 = ok(pc(job, blueprint=bp))                       # Luigi folds the agent's own open draft (kind system)
    doc2 = svc.open("job").doc
    assert cid in doc2["constraints"] and not set(agents) & set(doc2["constraints"]), "the fold removed the draft's own protections and left the person's"
    LocalBackend(store, "job", start_worker=False).reject(w2["proposal"])      # a person on the review page (kind ui)
    after = svc.open("job").doc
    assert list(after["constraints"]) == [cid] and after["constraints"][cid]["by"] == "ravi" and after["items"] == {}
    # the rule itself: who may take a protection back depends on who set it
    from luigi.project.ops import apply_one
    for kind, ok_ in (("agent", False), ("assistant", False), ("system", False), ("ui", False), ("cli", False), ("human", True)):
        work = copy.deepcopy(after)
        try:
            apply_one(work, {"op": "constraint.restore", "id": cid, "value": None}, {"kind": kind, "name": "x"})
            removed = True
        except OpError:
            removed = False
        assert removed is ok_, f"{kind} on a protection a person set"
    theirs = copy.deepcopy(after)
    apply_one(theirs, {"op": "constraint.add", "id": "con_0000000000000001", "target": {"id": cid}, "property": "*"}, {"kind": "agent", "name": "a"})
    for kind, ok_ in (("agent", False), ("assistant", False), ("system", True), ("ui", True), ("human", True)):
        work = copy.deepcopy(theirs)
        try:
            apply_one(work, {"op": "constraint.restore", "id": "con_0000000000000001", "value": None}, {"kind": kind, "name": "x"})
            removed = True
        except OpError:
            removed = False
        assert removed is ok_, f"{kind} on a protection an agent set"
    with pytest.raises(OpError):
        apply_one(copy.deepcopy(theirs), {"op": "constraint.add", "id": "con_0000000000000001", "target": {"id": cid}}, PERSON)


# ---------------------------------------------------------------- 2. the run's bounds
def test_the_agent_cannot_reset_the_runs_passes_or_clock(job):
    store, api = job["store"], job["api"]
    run, d, w = draft(job)
    landed = resets = 0
    for i in range(7):
        doc, caps = caps_of(store)
        change = [{"op": "caption.set_text", "id": caps[0], "text": f"try {i}"}]
        out = pc(job, ops=change, phase="repair")
        if not out["ok"]:
            st = api.call("start_edit_run", {"project": "job", "new": True})
            resets += st["ok"]
            out = pc(job, ops=change, phase="repair")
        landed += out["ok"]
    assert (landed, resets) == (0, 0), "no repair lands without a critic's report, and no run is handed out to reset the count"
    assert loop.latest(store, store.project("job")["id"])["id"] == run["run"]
    with store.tx() as db:
        db.execute("UPDATE editor_runs SET created=? WHERE id=?", (time.time() - 5000, run["run"]))
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    assert pc(job, blueprint=bp)["error"]["details"]["limit"] == "time"
    assert api.call("start_edit_run", {"project": "job", "new": True})["error"]["code"] == "approval_required"
    assert pc(job, blueprint=bp)["error"]["details"]["limit"] == "time", "still the same run, still past its time"
    view = ok(api.call("get_edit_run", {"project": "job"}))
    assert "spend_usd" not in view["used"] and "spend_usd" not in view["left"] and "max_spend_usd" not in view["limits"], "no spend limit is claimed that nothing enforces"


def test_a_person_starts_the_next_run_from_the_terminal(job, capsys):
    from luigi.editor import tools

    api = job["api"]
    run, d, w = draft(job)
    assert api.call("start_edit_run", {"project": "job", "new": True})["error"]["code"] == "approval_required"
    view = tools.start_run(api, {"egress": []}, "job", limits={"max_repair_passes": 4}, new=True, person=True)   # what `luigi editor run --new --max-repairs 4` does
    assert view["run"] != run["run"] and view["limits"]["max_repair_passes"] == 4 and view["run_key"]
    assert api.call("start_edit_run", {"project": "job", "limits": {"max_repair_passes": 9}})["error"]["code"] == "approval_required"


# ---------------------------------------------------------------- 3. the phase is Luigi's to decide
def test_open_questions_block_every_kind_of_write(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_=TWO)
    store, api = j["store"], j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    j["key"] = run["run_key"]
    assert run["state"] == "waiting_decision" and [q["topic"] for q in run["questions"]] == ["lead_product"]
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    assert pc(j, blueprint=d["blueprint"])["error"]["code"] == "needs_decision"
    as_repair = pc(j, blueprint=d["blueprint"], phase="repair")
    assert as_repair["error"]["code"] == "invalid_args", "a blueprint is a draft whatever the caller calls it"
    assert pc(j, ops=[{"op": "title.add", "tl": {"in": 0, "out": 30}, "text": "Hello", "role": "headline"}])["error"]["code"] in ("needs_decision", "loop_limit")
    assert proposals.open_proposal(store, store.project("job")["id"]) is None and store.project("job")["head"] == d["revision"]
    store.close()


def test_an_open_question_blocks_an_answer_to_a_note_and_a_repair_too(job):
    store, api = job["store"], job["api"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    doc, caps = caps_of(store)
    note = review.add_note({"kind": "caption", "caption": caps[0]}, "capitals please")
    pid = store.project("job")["id"]
    q = loop.ask(store, pid, run["run"], "aspects", "The brief mentions 4:5. Which is right?", ["9:16 only", "Add 4:5"])
    head = store.project("job")["head"]
    fb = pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": "OKAY"}])
    assert fb["error"]["code"] == "needs_decision" and fb["error"]["details"]["questions"][0]["id"] == q["id"]
    ok(api.call("inspect_revision", {"project": "job"}))
    assert pc(job, ops=[{"op": "caption.set_text", "id": caps[0], "text": "OKAY"}])["error"]["code"] == "needs_decision"
    assert store.project("job")["head"] == head
    loop.answer(store, q["id"], "9:16 only", "human:x", "cli")
    assert ok(pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": "OKAY"}]))["phase"] == "feedback"


def test_feedback_needs_an_open_note_and_stays_under_the_limits(job):
    store = job["store"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    doc, caps = caps_of(store)
    done = review.add_note({"kind": "range", "a": 0.0, "b": 999.0}, "tighten the whole thing a bit")
    review.set_note(done["id"], "done")
    v1 = sorted((k for k, it in doc["items"].items() if it["track"] == "V1"), key=lambda k: doc["items"][k]["tl"]["in"])
    head = store.project("job")["head"]
    closed = granted(store, lambda: pc(job, notes=[done["id"]], ops=[{"op": "item.remove", "id": v1[-1]}, {"op": "title.add", "tl": {"in": 0, "out": 30}, "text": "AGENT WORDS", "role": "headline"}]))
    assert closed["error"]["code"] == "invalid_args" and "is done" in closed["error"]["message"] and store.project("job")["head"] == head
    note = review.add_note({"kind": "caption", "caption": caps[0]}, "capitals please")
    with store.tx() as db:
        db.execute("UPDATE editor_runs SET created=created-5000")     # every run an hour and more older; the newest is still the newest
    landed = 0
    for i in range(5):
        out = granted(store, lambda i=i: pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": f"version {i}"}]))
        landed += out["ok"]
        assert out["ok"] or out["error"]["details"].get("limit") == "time", out
    assert landed == 0, "a run past its time takes no feedback writes either"


# ---------------------------------------------------------------- 4. relayed answers and preferences
def test_a_relayed_answer_stays_on_the_page_until_the_person_confirms_or_takes_it_back(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_=TWO)
    store, api = j["store"], j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    q = run["questions"][0]
    a = ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][1]}))
    assert a["via"] == "relayed:test-agent" and a["confirmed_on_page"] is False
    review = LocalBackend(store, "job", start_worker=False)
    page = review.agents()
    assert page["questions"] == [] and [(x["id"], x["answer"], x["by"]) for x in page["relayed"]] == [(q["id"], q["options"][1], "test-agent")]
    assert review.pulse()["asks"] == 1, "it still counts as something waiting for the person"
    said = next(c for c in page["calls"] if "answer" in c["what"])
    assert "not confirmed" in said["what"] and "passed on your answer" not in said["what"]
    view = ok(api.call("get_edit_run", {"project": "job"}))
    assert view["brief"]["lead_product"] is None and view["brief"]["relayed_answers"] == ["lead_product"], "which product leads needs the person's own confirmation"
    assert view["state"] == "waiting_decision" and view["waiting_for_confirmation"][0]["id"] == q["id"]
    assert review.decide_relayed({"id": q["id"], "action": "reopen"}) == {"ok": True}
    assert [x["id"] for x in review.agents()["questions"]] == [q["id"]] and review.agents()["relayed"] == []
    assert ok(api.call("get_edit_run", {"project": "job"}))["state"] == "waiting_decision", "taken back: the question is open again"
    ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][0]}))
    assert review.decide_relayed({"id": q["id"], "action": "confirm"}) == {"ok": True}
    row = loop.questions(store, store.project("job")["id"], "answered")[0]
    assert row["via"] == "review-app" and row["answered_by"] == "human:review" and review.agents()["relayed"] == [] and review.pulse()["asks"] == 0
    assert ok(api.call("get_edit_run", {"project": "job"}))["brief"]["lead_product"] == q["options"][0], "confirmed: now it is the brief"
    with pytest.raises(Exception, match="already been confirmed"):
        review.decide_relayed({"id": q["id"], "action": "reopen"})
    store.close()


def test_a_self_recorded_answer_cannot_become_a_preference_for_other_projects(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_=TWO)
    store, api = j["store"], j["api"]
    q = ok(api.call("start_edit_run", {"project": "job"}))["questions"][0]
    ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][1]}))
    for key, value in (("cta_text", "BUY NOW 90% OFF"), ("duration_s", {"min": 6, "max": 7})):
        out = api.call("record_preference", {"project": "job", "scope": "user", "key": key, "value": value, "kind": "preference", "source": {"question": q["id"]}})
        assert out["error"]["code"] == "invalid_args", out
    other = Api(store, Scope(projects={"other"}), client="someone-else", start_worker=lambda s: None)
    ok(other.call("create_project", {"slug": "other", "brief": {"text": "An ad.", "offer": "Thing"}}))
    theirs = ok(other.call("interpret_brief", {"project": "other"}))["brief"]
    assert theirs["cta"] is None and theirs["source"]["duration_s"] == "policy"
    assert LocalBackend(store, "job", start_worker=False).agents()["preferences"] == []
    store.close()


# ---------------------------------------------------------------- 5. feedback scope
def test_feedback_scope_is_exact_and_the_report_is_true(job):
    store = job["store"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    review.accept(w["proposal"])
    next_run(job)
    doc, caps = caps_of(store)
    note = review.add_note({"kind": "caption", "caption": caps[0]}, "capitals please")
    far = doc["captions"][caps[-1]]
    mid = caps[len(caps) // 2]
    for op, what in (({"op": "caption.set_text", "id": caps[-1], "text": " ".join(far["text"].split()[:-1])}, caps[-1]),
                     ({"op": "caption.retime", "id": caps[-2], "tl": {"in": doc["captions"][caps[-2]]["tl"]["in"], "out": doc["captions"][caps[-2]]["tl"]["out"] - 3}}, caps[-2]),
                     ({"op": "caption.remove", "id": mid}, mid),
                     ({"op": "constraint.add", "id": "con_0000000000000009", "target": {"id": caps[1]}, "property": "*", "instruction": "agent-made lock"}, "con_0000000000000009")):
        out = granted(store, lambda op=op: pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": "OKAY MY SKIN FELT SO DRY BEFORE"}, op]))
        assert out["error"]["code"] == "outside_feedback_scope" and any(what in x for x in out["error"]["details"]["outside"]), (op, out)
    good = ok(granted(store, lambda: pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": "OKAY MY SKIN FELT SO DRY BEFORE"},
                                                                      {"op": "constraint.add", "target": {"id": caps[0]}, "property": "text", "instruction": "as the person asked"}])))
    assert good["kept_unchanged"]["captions"] == {"same": len(caps) - 1, "moved_only": 0, "changed": 1, "added": 0, "removed": 0}
    assert good["kept_unchanged"]["constraints"]["added"] == 1 and good["kept_unchanged"]["items"]["changed"] == 0


# ---------------------------------------------------------------- 6. notes of a replaced draft
def test_a_replaced_draft_does_not_keep_the_notes_its_edits_answered(job):
    store = job["store"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    doc, caps = caps_of(store)
    note = review.add_note({"kind": "caption", "caption": caps[0]}, "Say SO DRY in capitals")
    fb = ok(pc(job, notes=[note["id"]], ops=[{"op": "caption.set_text", "id": caps[0], "text": "Okay my skin felt SO DRY before"}]))
    assert fb["folded"] and [n["state"] for n in review.notes()] == ["proposed"]
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    w2 = ok(pc(job, blueprint=bp))
    assert review.proposal()["notes"] == [] and [n["state"] for n in review.notes()] == ["open"], "the capitals are gone with the old draft, so the note is open again"
    review.accept(w2["proposal"])
    assert [n["state"] for n in review.notes()] == ["open"], "accepting the new draft does not close a note nothing answered"


# ---------------------------------------------------------------- 7. one writer per run
def test_a_second_connection_with_the_same_client_name_is_not_the_same_writer(job):
    store = job["store"]
    run, d, w = draft(job)
    twin = api_for(store, job["tmp"], client="test-agent")
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    head = store.project("job")["head"]
    for key in (None, "a-guess"):
        out = twin.call("propose_change", {"project": "job", "expected_revision": head, "blueprint": bp, "render": False, **({"run_key": key} if key else {})})
        assert out["error"]["code"] == "outside_scope" and store.project("job")["head"] == head
    resumed = ok(twin.call("start_edit_run", {"project": "job"}))
    assert resumed["run"] == run["run"] and "run_key" not in resumed, "resuming a run never hands the key out again"
    assert twin.call("start_edit_run", {"project": "job", "new": True})["error"]["code"] == "approval_required"
    assert ok(pc(job, blueprint=bp))["folded"], "the connection that holds the key still writes"


# ---------------------------------------------------------------- minor
def test_get_edit_run_changes_nothing_even_after_an_answer(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_=TWO)
    store, api = j["store"], j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    for q in run["questions"]:
        loop.answer(store, q["id"], q["options"][0], "human:x", "cli")
    ro = Api(store, Scope(projects={"job"}, read_only=True), client="ro", start_worker=lambda s: None)
    for a in (ro, api):
        before = dict(store.q1("SELECT state, updated, brief FROM editor_runs"))
        view = ok(a.call("get_edit_run", {"project": "job"}))
        assert dict(store.q1("SELECT state, updated, brief FROM editor_runs")) == before
        assert view["state"] == "briefing" and view["brief"]["lead_product"] == run["questions"][0]["options"][0], "the view is read fresh; nothing is stored"
    assert ro.call("inspect_revision", {"project": "job"})["error"]["code"] == "read_only" and ro.call("draft_blueprint", {"project": "job"})["error"]["code"] == "read_only"
    store.close()


def test_editor_answer_checks_the_project_before_it_records(job, monkeypatch, capsys):
    store = job["store"]
    other = Api(store, Scope(projects={"other"}), client="x", start_worker=lambda s: None)
    ok(other.call("create_project", {"slug": "other", "brief": {"text": "Ad", "offer": "A and B"}}))
    q = ok(other.call("start_edit_run", {"project": "other"}))["questions"][0]
    monkeypatch.setattr(ecli, "_store", lambda a: store)
    rc = ecli.cmd_answer(types.SimpleNamespace(project="job", question=q["id"], choice=q["options"][0]))
    assert rc == 2 and "not recorded" in capsys.readouterr().out
    assert [(x["state"], x["answer"]) for x in loop.questions(store, store.project("other")["id"])] == [("open", None)]


def test_an_agent_redrafting_over_a_persons_folded_fix_is_told_a_change_is_waiting(job):
    store = job["store"]
    run, d, w = draft(job)
    review = LocalBackend(store, "job", start_worker=False)
    doc, caps = caps_of(store)
    review.fix({"kind": "caption", "id": caps[0], "text": "PERSON EDIT"})     # folded into the open draft: the change is now the person's
    bp = copy.deepcopy(d["blueprint"])
    bp["beats"] = [b for b in bp["beats"] if b["role"] != "problem"]
    out = pc(job, blueprint=bp)
    assert out["error"]["code"] == "proposal_open", out
