"""B6 after the second independent review (2 Dec 2026). Each test failed before its fix.

N1 a small fix cannot retime or restyle captions beyond its limits;  N2 a person's hand edit of a caption cannot be
stripped;  N3 runs started back to back do not multiply the small-fix limit;  N4 a run is changed only with its key;
N5 a spend request the person saw cannot change under them;  N6 one run-state check for every write in a run.
Then: a relayed answer is plain on the open change and does not settle a question that needs the person; and the
minor findings (single-use approvals for frames and the paid step, no sheet on disk before approval, no secret in a
stored error, a duration preference close to the length shown)."""
import copy
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from b6_fixtures import BRIEF, api_for, finish_render  # noqa: E402
from test_b6_decisions import accepted, approve, call, caps_of  # noqa: E402
from test_b6_editor import draft, make_job, ok, pc  # noqa: E402

from luigi.agent import TOOLS  # noqa: E402
from luigi.editor import loop, spend, watch  # noqa: E402
from luigi.project.ids import new_id  # noqa: E402
from luigi.review.local import LocalBackend, ReviewError  # noqa: E402


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch)
    yield j
    j["store"].close()


@pytest.fixture
def fake(monkeypatch):
    f = watch.Fake(usd=0.02, text="ok")
    monkeypatch.setitem(watch.ADAPTERS, "fake", lambda model=None: f)
    monkeypatch.setitem(TOOLS["watch_revision"].schema["properties"]["provider"], "enum", ["anthropic", "fake"])
    return f


def sf(j, ops, **kw):
    """A small fix with the person's approval given when it is asked for (the reusable per-run one)."""
    head = j["store"].project("job")["head"]
    out = call(j, "apply_small_fix", expected_revision=head, ops=ops, **kw)
    if not out["ok"] and out["error"]["code"] == "approval_required":
        approve(j["store"], out, exact=False)
        out = call(j, "apply_small_fix", expected_revision=head, ops=ops, **kw)
    return out


def shifted(doc, caps, by, text=lambda s: s, ids=False):
    new = {}
    for k in caps:
        c = copy.deepcopy(doc["captions"][k])
        c["tl"] = {"in": c["tl"]["in"] + by, "out": c["tl"]["out"] + by}
        c["words"] = [dict(w, **{"in": w["in"] + by, "out": w["out"] + by}) for w in c["words"]]
        c["text"] = text(c["text"])
        c["words"] = [dict(w, w=text(w["w"])) for w in c["words"]]
        new[new_id("cap") if ids else k] = c
    return new


def problems(out):
    assert not out["ok"] and out["error"]["code"] == "invalid_ops", out
    return " | ".join(out["error"]["details"]["problems"])


# ---------------------------------------------------------------- N1
def test_a_small_fix_cannot_retime_or_restyle_the_captions(job):
    store = job["store"]
    accepted(job)
    doc, caps = caps_of(store)
    head = store.project("job")["head"]
    # every caption under a new id, 40 frames later, in capitals
    assert "frames" in problems(sf(job, [{"op": "captions.replace", "captions": shifted(doc, caps, 40, str.upper, ids=True)}]))
    # the same ids, 30 frames later, in lower case
    assert "frames" in problems(sf(job, [{"op": "captions.replace", "captions": shifted(doc, caps, 30, str.lower)}]))
    # case alone is a restyle, not a caption put back to what was said
    assert "restyle" in problems(sf(job, [{"op": "captions.replace", "captions": shifted(doc, caps, 0, str.upper)}]))
    # a field that is not part of a caption
    styled = copy.deepcopy(doc["captions"])
    for k in caps:
        styled[k]["style"] = {"preset": "huge_yellow", "pos": "top"}
    assert "style" in problems(sf(job, [{"op": "captions.replace", "captions": styled}]))
    # a new page with a time far from its words
    far = copy.deepcopy(doc["captions"])
    c = far.pop(caps[1])
    far[new_id("cap")] = {**c, "tl": {"in": c["tl"]["in"] + 20, "out": c["tl"]["out"] + 20}, "words": [dict(w, **{"in": w["in"] + 20, "out": w["out"] + 20}) for w in c["words"]]}
    assert "frames" in problems(sf(job, [{"op": "captions.replace", "captions": far}]))
    assert store.project("job")["head"] == head
    # what is allowed still is: the same pages, each within 3 frames
    ok(sf(job, [{"op": "captions.replace", "captions": shifted(doc, caps[:1], -2) | {k: doc["captions"][k] for k in caps[1:]}}]))


# ---------------------------------------------------------------- N2
def test_a_persons_hand_edit_of_a_caption_cannot_be_stripped_by_small_fixes(job):
    store = job["store"]
    review = accepted(job)
    doc, caps = caps_of(store)
    review.fix({"kind": "caption", "id": caps[0], "text": "Okay my skin felt SO very dry before"})
    if review.proposal():
        review.accept(review.proposal()["id"])
    doc, caps = caps_of(store)
    mine = doc["captions"][caps[0]]
    assert mine["edited"] and mine["edited_by"] == "human"
    cleared = copy.deepcopy(doc["captions"])
    cleared[caps[0]]["edited"] = False
    assert "edited by a person" in problems(sf(job, [{"op": "captions.replace", "captions": cleared}]))
    relabelled = copy.deepcopy(doc["captions"])
    relabelled[caps[0]]["edited_by"] = "agent"
    assert "edited by a person" in problems(sf(job, [{"op": "captions.replace", "captions": relabelled}]))
    assert "edited by a person" in problems(sf(job, [{"op": "caption.set_text", "id": caps[0], "text": "Okay my skin felt so dry before"}]))
    moved = copy.deepcopy(doc["captions"])
    moved[new_id("cap")] = moved.pop(caps[0])                # the same page under a new id is still not the agent's to replace
    assert "edited by a person" in problems(sf(job, [{"op": "captions.replace", "captions": moved}]))
    assert caps_of(store)[0]["captions"][caps[0]] == mine
    # an agent's own text change is marked as the agent's
    out = pc(job, ops=[{"op": "caption.set_text", "id": caps[1], "text": doc["captions"][caps[1]]["text"] + " x"}], notes=[review.add_note({"kind": "caption", "caption": caps[1]}, "add x")["id"]])
    if not out["ok"] and out["error"]["code"] == "approval_required":
        from b6_fixtures import grant
        grant(store, out)
        out = pc(job, ops=[{"op": "caption.set_text", "id": caps[1], "text": doc["captions"][caps[1]]["text"] + " x"}], notes=[n["id"] for n in review.notes() if n["state"] == "open"])
    ok(out)
    assert caps_of(store)[0]["captions"][caps[1]]["edited_by"] == "agent"


# ---------------------------------------------------------------- N3
def test_runs_started_back_to_back_do_not_multiply_the_small_fix_limit(job):
    store, api = job["store"], job["api"]
    accepted(job)
    runs = [(o["run"], o["run_key"]) for o in (ok(api.call("start_edit_run", {"project": "job", "new": True})) for _ in range(4))]
    landed, refused = 0, []
    for rid, key in reversed(runs):
        for n in range(3):
            doc, caps = caps_of(store)
            head = store.project("job")["head"]
            c = doc["captions"][caps[n]]
            args = {"project": "job", "expected_revision": head, "run": rid, "run_key": key,
                    "ops": [{"op": "caption.retime", "id": caps[n], "tl": {"in": c["tl"]["in"], "out": c["tl"]["out"] + (1 if n % 2 else -1)}}]}
            out = api.call("apply_small_fix", args)
            if not out["ok"] and out["error"]["code"] == "approval_required":
                approve(store, out, exact=False)
                out = api.call("apply_small_fix", args)
            landed += out["ok"]
            if not out["ok"]:
                refused.append((out["error"]["code"], out["error"]["details"].get("limit")))
    assert landed == 2, (landed, refused)
    assert ("loop_limit", "run_closed") in refused and ("loop_limit", "repair_passes") in refused
    # the same holds for a proposal in a run that a newer run replaced
    old = pc({**job, "key": runs[0][1]}, run=runs[0][0], ops=[{"op": "caption.remove", "id": caps_of(store)[1][0]}])
    assert old["error"]["code"] == "loop_limit" and old["error"]["details"]["limit"] == "run_closed"


# ---------------------------------------------------------------- N4
def test_an_existing_run_is_changed_only_by_whoever_holds_its_key(job):
    store, api = job["store"], job["api"]
    run = ok(api.call("start_edit_run", {"project": "job", "fields": {"goal": "the first goal"}}))
    twin = api_for(store, job["tmp"], client="test-agent")           # the same client name on another connection, with no key
    for args in ({"fields": {"goal": "TWIN GOAL", "duration_s": {"min": 1, "max": 90}}}, {"limits": {"max_repair_passes": 0}}):
        out = twin.call("start_edit_run", {"project": "job", **args})
        assert out["error"]["code"] == "outside_scope", out
    now = loop.get(store, run["run"])
    assert now["brief"]["agent_fields"] == {"goal": "the first goal"} and now["limits"]["max_repair_passes"] == 2
    assert ok(twin.call("start_edit_run", {"project": "job"}))["run"] == run["run"]          # reading it back is still fine
    mine = ok(api.call("start_edit_run", {"project": "job", "run_key": run["run_key"], "limits": {"max_repair_passes": 1}, "fields": {"goal": "a better goal"}}))
    assert mine["limits"]["max_repair_passes"] == 1 and mine["brief"]["agent_fields"] == {"goal": "a better goal"}


# ---------------------------------------------------------------- N5
def test_a_spend_request_cannot_change_after_the_person_has_seen_it(job):
    store, api = job["store"], job["api"]
    pid = store.project("job")["id"]
    first = ok(api.call("request_spend", {"project": "job", "amount_usd": 1.0, "reason": "one picture check"}))
    review = LocalBackend(store, "job", start_worker=False)
    seen = review.agents()["spend"]["pending_request"]
    other = api_for(store, job["tmp"], client="other-agent")
    second = ok(other.call("request_spend", {"project": "job", "amount_usd": 100.0, "reason": "needed"}))
    assert second["request"] != first["request"], "a changed request is a new request"
    with pytest.raises(ReviewError):
        review.decide_spend({"id": seen["id"], "action": "grant", "amount_usd": seen["amount_usd"]})
    assert spend.limit(store, pid) == 0.0
    now = review.agents()["spend"]["pending_request"]
    assert (now["id"], now["amount_usd"]) == (second["request"], 100.0)
    with pytest.raises(ReviewError):                                  # the page says what it showed; a different amount is not what was granted
        review.decide_spend({"id": now["id"], "action": "grant", "amount_usd": 1.0})
    with pytest.raises(ReviewError):
        review.decide_spend({"id": now["id"], "action": "grant"})
    assert spend.limit(store, pid) == 0.0
    same = ok(other.call("request_spend", {"project": "job", "amount_usd": 100.0, "reason": "needed"}))
    assert same["request"] == second["request"], "asking again for the same thing is the same request"
    review.decide_spend({"id": now["id"], "action": "grant", "amount_usd": 100.0})
    assert spend.limit(store, pid) == 100.0


# ---------------------------------------------------------------- N6
def nudge(store, n=1, by=-2):
    doc, caps = caps_of(store)
    c = doc["captions"][caps[n]]
    return [{"op": "caption.retime", "id": caps[n], "tl": {"in": c["tl"]["in"], "out": c["tl"]["out"] + by}}]


def test_a_stopped_or_decided_run_takes_no_small_fix(job):
    store = job["store"]
    accepted(job)
    pid = store.project("job")["id"]
    q = loop.ask(store, pid, loop.latest(store, pid)["id"], "material", "not enough footage", ["Make the 6 s cut", "Stop: I will add footage"])
    loop.answer(store, q["id"], "Stop: I will add footage", "human:review", "review-app")
    out = sf(job, nudge(store))
    assert out["error"]["code"] == "loop_limit" and out["error"]["details"]["limit"] == "stopped", out
    assert pc(job, ops=nudge(store))["error"]["details"]["limit"] == "stopped"


def test_a_run_whose_change_was_decided_takes_no_small_fix_frames_or_paid_step(job, fake):
    store = job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    LocalBackend(store, "job", start_worker=False).accept(w["proposal"])
    for tool, args in (("apply_small_fix", {"expected_revision": store.project("job")["head"], "ops": nudge(store)}), ("get_frames", {}), ("watch_revision", {"provider": "fake"})):
        out = call(job, tool, **args)
        assert out["error"]["code"] == "loop_limit" and out["error"]["details"]["limit"] == "run_closed", (tool, out)


def test_frames_and_the_paid_step_are_under_the_runs_time_limit(job, fake):
    store = job["store"]
    run, d, w = draft(job)
    finish_render(store, w["render"]["job"], job["tmp"])
    with store.tx() as db:
        db.execute("UPDATE editor_runs SET created=? WHERE id=?", (time.time() - 99999, run["run"]))
    for tool, args in (("get_frames", {}), ("watch_revision", {"provider": "fake"})):
        out = call(job, tool, **args)
        assert out["error"]["code"] == "loop_limit" and out["error"]["details"]["limit"] == "time", (tool, out)


# ---------------------------------------------------------------- finding 4: relayed answers
def test_a_relayed_answer_does_not_settle_a_question_that_needs_the_person(tmp_path, monkeypatch):
    j = make_job(tmp_path, monkeypatch, brief_={**BRIEF, "offer": "Clarava body lotion and Barrier Booster"})
    store, api = j["store"], j["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    j["key"] = run["run_key"]
    q = next(x for x in run["questions"] if x["topic"] == "lead_product")
    a = ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": q["options"][1]}))
    assert a["needs_confirmation"] is True and "confirm" in a["next"]
    view = ok(api.call("get_edit_run", {"project": "job"}))
    assert view["state"] == "waiting_decision" and view["brief"]["lead_product"] is None and view["waiting_for_confirmation"][0]["topic"] == "lead_product"
    d = api.call("draft_blueprint", {"project": "job"})
    w = pc(j, blueprint=d["data"]["blueprint"]) if d["ok"] else d
    assert w["error"]["code"] == "needs_decision" and "confirm" in w["error"]["message"], w
    review = LocalBackend(store, "job", start_worker=False)
    assert review.decide_relayed({"id": q["id"], "action": "confirm"}) == {"ok": True}
    assert ok(api.call("get_edit_run", {"project": "job"}))["brief"]["lead_product"] == q["options"][1]
    d2 = ok(api.call("draft_blueprint", {"project": "job"}))
    assert ok(pc(j, blueprint=d2["blueprint"]))["proposal"]
    store.close()


def test_an_unconfirmed_relayed_answer_is_plain_on_the_open_change(job):
    store, api = job["store"], job["api"]
    run = ok(api.call("start_edit_run", {"project": "job"}))
    job["key"] = run["run_key"]
    q = loop.ask(store, store.project("job")["id"], run["run"], "aspects", "The brief mentions 4:5, but this project renders 9:16 only. Which is right?", ["9:16 only", "Add 4:5"])
    a = ok(api.call("answer_question", {"project": "job", "question": q["id"], "choice": "9:16 only"}))
    assert a["needs_confirmation"] is False                       # a format is not a claim, an offer or a choice of product: it counts, and it shows
    d = ok(api.call("draft_blueprint", {"project": "job"}))
    ok(pc(job, blueprint=d["blueprint"]))
    review = LocalBackend(store, "job", start_worker=False)
    built_on = review.proposal()["relayed_answers"]
    assert [(x["topic"], x["answer"], x["by"], x["needs_you"]) for x in built_on] == [("aspects", "9:16 only", "test-agent", False)]
    assert "not confirmed" in ok(api.call("get_edit_run", {"project": "job"}))["proposal"]["built_on_relayed_answers"]
    review.decide_relayed({"id": q["id"], "action": "confirm"})
    assert review.proposal()["relayed_answers"] == []
    assert ok(api.call("get_edit_run", {"project": "job"}))["proposal"]["built_on_relayed_answers"] is None


# ---------------------------------------------------------------- minor findings
def rendered(j):
    run, d, w = draft(j)
    finish_render(j["store"], w["render"]["job"], j["tmp"])
    return w


def test_an_approval_for_frames_or_the_paid_step_is_used_once_however_it_was_granted(job, fake):
    store = job["store"]
    rendered(job)
    spend.set_limit(store, store.project("job")["id"], 1.0, "human:t")
    spend.turn_on(store, store.project("job")["id"], "fake", "human:t")
    for tool, args in (("watch_revision", {"provider": "fake"}), ("get_frames", {})):
        approve(store, call(job, tool, **args), exact=False)          # the person did not tick "only this, once"
        ok(call(job, tool, **args))
        again = call(job, tool, **args)
        assert again["error"]["code"] == "approval_required", (tool, again)
    assert len(fake.seen) == 1


def test_no_contact_sheet_is_left_on_disk_before_the_person_approves(job):
    store = job["store"]
    rendered(job)
    ask = call(job, "get_frames", ranges=[[0, 6]], frames=3)
    assert ask["error"]["code"] == "approval_required"
    assert not list((store.project_dir("job") / "derived").rglob("*.jpg")) and "sheet_" not in json.dumps(ask)
    approve(store, ask)
    got = ok(call(job, "get_frames", ranges=[[0, 6]], frames=3))
    assert all(Path(s["path"]).is_file() for s in got["sheets"])


def test_a_failed_paid_step_stores_no_secret(job, fake, monkeypatch):
    from luigi import safety

    store = job["store"]
    rendered(job)
    spend.set_limit(store, store.project("job")["id"], 1.0, "human:t")
    spend.turn_on(store, store.project("job")["id"], "fake", "human:t")
    secret = "sk-ant-api03-SECRETSECRETSECRETSECRET"
    safety.register_secret(secret)
    monkeypatch.setattr(fake, "look", lambda i, q: (_ for _ in ()).throw(OSError(f"boom key={secret}")))
    approve(store, call(job, "watch_revision", provider="fake"))
    assert call(job, "watch_revision", provider="fake")["error"]["code"] == "unsupported"
    stored = json.dumps([dict(r) for r in store.q("SELECT * FROM editor_spend")])
    assert secret not in stored and "SECRET" not in stored and "boom" in stored


def test_a_step_whose_outcome_is_unknown_keeps_its_hold(job, fake, monkeypatch):
    store = job["store"]
    rendered(job)
    pid = store.project("job")["id"]
    spend.set_limit(store, pid, 1.0, "human:t")
    spend.turn_on(store, pid, "fake", "human:t")
    monkeypatch.setattr(fake, "look", lambda i, q: (_ for _ in ()).throw(watch.Unknown("timed out after the request was sent")))
    approve(store, call(job, "watch_revision", provider="fake"))
    out = call(job, "watch_revision", provider="fake")
    assert out["error"]["code"] == "unsupported" and "may have been billed" in out["error"]["message"]
    e = spend.entries(store, pid)[-1]
    assert e["state"] == "settled" and e["usd"] == e["estimate_usd"] and spend.spent(store, pid) == e["estimate_usd"]


def test_the_claude_adapter_sends_one_request_and_never_retries_it():
    import inspect

    src = inspect.getsource(watch.Claude.look)
    assert "max_retries=0" in src and "Unknown" in src


def test_a_duration_preference_must_be_close_to_the_length_the_person_accepted(job):
    store, api = job["store"], job["api"]
    run, d, w = draft(job)
    LocalBackend(store, "job", start_worker=False).accept(w["proposal"])
    from luigi.project.schema import rate_of
    from luigi.project.service import Service

    doc = Service(store).open("job").doc
    secs = float(rate_of(doc).seconds(doc["sequence"]["duration"]))
    rec = lambda v: api.call("record_preference", {"project": "job", "scope": "project", "key": "duration_s", "value": v, "kind": "preference", "source": {"proposal": w["proposal"]}})  # noqa: E731
    assert rec({"min": 1, "max": 600})["error"]["code"] == "invalid_args"
    ok(rec({"min": round(secs * 0.9), "max": round(secs * 1.1) + 1}))


def test_the_agent_harness_reads_the_pilot_jobs_file_only_when_the_run_is_called(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"tess": {"eval": "tess_hale_mirasadi", "folder": "x", "brief": {"text": "t"}}}))
    run = lambda *a: subprocess.run([sys.executable, str(root / "scripts" / "b6_agent_runs.py"), *a], capture_output=True, text=True, timeout=120)  # noqa: E731
    no = run("--jobs-file", str(jobs), "jobs")
    assert no.returncode != 0 and "held-out" in (no.stderr + no.stdout)
    yes = run("--jobs-file", str(jobs), "--held-out-run-called", "jobs")
    assert yes.returncode == 0 and "tess" in yes.stdout, yes.stderr
