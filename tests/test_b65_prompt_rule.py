"""The prompt rule (B6.5, 4 Dec 2026): the agent writes every generation prompt, a person's words are only a suggestion,
Luigi never adds to a prompt, and no surface a person sees carries the prompt text. No paid call: fakes only."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_b6_editor import draft, job, ok  # noqa: E402, F401
from test_b65_plan import FakeGen, call  # noqa: E402

from luigi import genprompt, spec, styles  # noqa: E402
from luigi.agent import activity, approvals, inchat  # noqa: E402
from luigi.editor import looks, spend  # noqa: E402
from luigi.pipeline import Builder  # noqa: E402
from luigi.providers import Router  # noqa: E402
from luigi.review import lookview  # noqa: E402
from luigi.review.local import LocalBackend  # noqa: E402

NOTE = "make her look older and kinder"
PROMPT = "A woman of about sixty with a kind face in a linen kurta, front and back views, plain background, soft daylight"
SHEET = {"kind": "character", "name": "Meera", "prompt": PROMPT, "suggestion": NOTE}


@pytest.fixture
def gen(job, monkeypatch):  # noqa: F811
    f = FakeGen()
    monkeypatch.setitem(looks.PROVIDERS, "fakegen", lambda: f)
    draft(job)
    store, pid = job["store"], job["store"].project("job")["id"]
    spend.turn_on(store, pid, "fakegen", "human:tester")
    spend.set_limit(store, pid, 1.00, "human:tester")
    return f


def test_the_check_itself():
    assert genprompt.problem("", None) and genprompt.problem("a cat", None)
    assert "copied as is" in genprompt.problem("  Make her look OLDER, and kinder! ", NOTE)
    assert genprompt.problem(PROMPT, NOTE) is None
    assert genprompt.names_product("a hand holding the bottle") and genprompt.names_product("Northwind Body Oil on a shelf", ["Northwind Body Oil"])
    assert not genprompt.names_product("a calm room in morning light")
    assert genprompt.written_by({"kind": "agent", "name": "claude-ai"}) == "claude" and genprompt.written_by({"name": "ChatGPT desktop"}) == "chatgpt"


def test_a_suggestion_copied_as_the_prompt_or_an_empty_prompt_is_refused_before_anything_is_asked(job, gen):  # noqa: F811
    store, pid = job["store"], job["store"].project("job")["id"]
    for bad, words in (({**SHEET, "prompt": NOTE}, "copied as is"), ({**SHEET, "prompt": "  "}, "empty or too short")):
        out = call(job, "make_asset_sheets", provider="fakegen", sheets=[bad])
        assert out["error"]["code"] == "invalid_args" and words in out["error"]["message"], out
    long = call(job, "make_asset_sheets", provider="fakegen", sheets=[{**SHEET, "prompt": PROMPT * 20}])
    assert "Luigi never cuts it" in long["error"]["message"]
    assert gen.calls == [] and approvals.listing(store, pid, "pending") == []


def test_a_product_without_its_photo_is_refused_with_the_project_photos_named_never_attached(job, gen):  # noqa: F811
    for sheet in ({"kind": "asset", "name": "The bottle", "prompt": "The amber bottle on a white sweep, label to camera"},
                  {"kind": "character", "name": "Meera", "prompt": "A woman of about sixty holding the amber bottle up to the camera"}):
        out = call(job, "make_asset_sheets", provider="fakegen", sheets=[sheet])
        msg = out["error"]["message"]
        assert out["error"]["code"] == "invalid_args" and ("words alone" in msg or "no product photo" in msg), msg
        assert "photos" in msg and ("ingest_assets" in msg or "refs" in msg)
    assert gen.calls == []


DOC = {"assets": {"img_meera": {"kind": "image", "name": "meera portrait.jpg"}, "img_bottle": {"kind": "image", "name": "northwind bottle hero.png"},
                  "img_mood": {"kind": "image", "name": "mood board.png"}}}


def plan(sheets, **kw):
    return looks.sheet_plan(sheets, DOC, FakeGen(), **{"products": ["Northwind Body Oil"], "product_ids": ["img_bottle"], "cast": ["Meera, the presenter"], **kw})


def refused(sheets, **kw):
    with pytest.raises(ValueError) as e:
        plan(sheets, **kw)
    return str(e.value)


def test_references_are_checked_by_role():
    lineup = {"kind": "lineup", "name": "Counter", "prompt": "Meera at a wooden kitchen counter in soft daylight, full figure"}
    # product: any photo is not enough, it must be a product photo; the brief's product name counts as the product
    msg = refused([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up to the window light", "refs": {"cast": ["img_meera"]}}])
    assert "no product photo" in msg and msg.index("img_bottle") < msg.index("img_meera"), "the likely photo is named first"
    assert "no product photo" in refused([{"kind": "lineup", "name": "Hold", "prompt": "A woman with Northwind Body Oil in soft daylight, calm"}])
    assert plan([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up to the window light", "refs": ["img_bottle"]}])[0][0]["roles"] == {"product": ["img_bottle"]}
    # cast: a person with an earlier character sheet needs their photo
    msg = refused([lineup])
    assert "shows Meera but gives no photo of them" in msg and "img_meera" in msg
    assert plan([{**lineup, "refs": {"cast": ["img_meera"]}}])
    assert plan([lineup], cast=[]), "no earlier sheet of her: nothing to attach"
    assert plan([{"kind": "character", "name": "Meera, again", "prompt": "Meera of about sixty, front and back, plain background"}, lineup]), \
        "her character sheet is made in the same call: no photo of her can exist yet"
    # look
    msg = refused([{"kind": "lineup", "name": "Set", "prompt": "The kitchen set in the same look as the reference, soft light"}])
    assert "refs.look" in msg and "img_mood" in msg
    assert plan([{"kind": "lineup", "name": "Set", "prompt": "The kitchen set in the same look as the reference, soft light", "refs": {"look": ["img_mood"]}}])
    assert "grouped by role" in refused([{**lineup, "refs": {"face": ["img_meera"]}}])


def test_negated_mentions_and_the_styles_own_guidance_are_not_refused():
    assert plan([{"kind": "lineup", "name": "Set", "prompt": "An empty marble counter, no product in frame, no labels on props"}], cast=[])
    assert not genprompt.names_product("without the bottle, never a label")
    for name in styles.STYLES:
        g = styles.get(name).guidance()
        assert not genprompt.names_product(g["stills"]), (name, g["stills"])


def test_near_copies_of_the_suggestion_are_refused_real_prompts_are_not():
    assert "copied as is" in genprompt.problem("Please make her look older and kinder", NOTE)
    assert genprompt.problem(PROMPT, "older and kinder") is None


def test_the_prompt_is_sent_as_written_recorded_and_never_shown(job, gen):  # noqa: F811
    store = job["store"]
    ask = call(job, "make_asset_sheets", provider="fakegen", sheets=[SHEET])
    assert ask["error"]["code"] == "approval_required"
    req = approvals.get(store, ask["error"]["details"]["request"])
    # every surface the person sees: the tool's answer (the Desktop card draws it), the request, the chat form, the Agents page
    shown = [ask, req["actions"], req["summary"], approvals.describe(req), approvals.facts(req), inchat.form_text(req), activity.snapshot(store)]
    for s in shown:
        text = json.dumps(s, default=str).lower()
        assert PROMPT.lower() not in text and NOTE not in text and "kurta" not in text, s
    assert ask["error"]["details"]["plan"]["asset_sheets"] == [{"kind": "character", "name": "Meera", "aspect": "9:16", "references": [], "model": "fake/image-1"}]
    assert "9:16" in req["summary"] and "USD 0.15" in req["summary"]
    # sealed to the full request: a different prompt for the same picture is a different call
    approvals.grant(store, req["id"], "human:tester", "test", exact=True)
    other = call(job, "make_asset_sheets", provider="fakegen", sheets=[{**SHEET, "prompt": PROMPT + ", smiling"}])
    assert other["error"]["code"] == "approval_required" and gen.calls == []
    out = ok(call(job, "make_asset_sheets", provider="fakegen", sheets=[SHEET]))
    assert gen.calls[0][1] == PROMPT, "Luigi sends the agent's prompt as written"
    # the record keeps it for audit; what is read out and the review page do not carry it
    row = looks.get(store, out["look"])
    s0 = row["spec"]["sheets"][0]
    assert s0["prompt"] == PROMPT and s0["suggestion"] == NOTE and s0["refs"] == [] and s0["written_by"]
    looks_out = ok(job["api"].call("get_looks", {"project": "job"}))
    review = LocalBackend(store, "job", start_worker=False)
    for s in (out, looks_out, lookview.listing(review)):
        text = json.dumps(s, default=str)
        assert PROMPT not in text and NOTE not in text, s


def test_style_text_no_longer_changes_the_prompt_sent(ws):
    from luigi.pipeline import _legacy_move, _legacy_still

    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    d = b.film.data
    assert b.style.name == "claymation"
    sent, move = b._still_req("bottle")["prompt"], b._clip_req("dry")["move"]
    assert sent == d["stills"]["bottle"]["prompt"] and move == d["clips"]["dry"]["move"]
    # what the old code sent for the same spec: the style's text appended, which is gone now
    old = _legacy_still(b.style, d["stills"]["bottle"]["prompt"], True)
    assert old != sent and "Claymation stop-motion miniature set" in old and "NOT made of clay" in old
    assert "Claymation" not in sent and "NOT made of clay" not in sent and _legacy_move(b.style, move) != move


def test_media_made_under_the_old_rule_is_kept_and_never_made_again(ws):
    import luigi.pipeline as P

    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    new, s = b._still_req("bottle"), b.film.data["stills"]["bottle"]
    assert "before_rule" not in new
    # a still where the old rule's key named it (the style's text was in the hashed prompt then)
    base = {"cap": new["cap"], "prov": new["prov"].name, "model": new["prov"].model_for(new["cap"]),
            "refs": [P.file_sha256(b.ref_path(x)) for x in s["refs"]], "aspect": s.get("aspect", "9:16"), "res": s.get("resolution", "2K"),
            "seed": s.get("seed", b.film.get("seed"))}
    key_old = P._h({**base, "prompt": P._legacy_still(b.style, s["prompt"], True)})
    assert key_old != new["key"]
    path = b._at("stills", "bottle", key_old, ".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"old still")
    r = b._still_req("bottle")
    assert r["key"] == key_old and r["before_rule"] and b.still_path("bottle") == path
    plan = b.plan()
    assert plan["todo"]["cached_stills"] == 1 and any("made before the prompt rule" in n for n in plan["notes"]), plan["notes"]


def test_sound_files_and_labels_carry_no_prompt_words(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    out = b._sound_file("sfx", {"prompt": "soft clay thud", "seconds": 0.6, "influence": 0.7})
    assert "clay" not in out.name and out.name.startswith("sfx-")
    src = (Path(__file__).resolve().parent.parent / "luigi" / "pipeline.py").read_text(encoding="utf-8")
    assert 'label=e.get("prompt"' not in src and 'label=str(e.get("label") or f"sfx {i}")' in src


def test_film_spec_checks_follow_the_rule(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    brand, d = b.brand, b.film.data

    def probs(mut):
        import copy
        data = copy.deepcopy(d)
        mut(data)
        return spec.validate_film(spec.Film(path=b.film.path, data=data, id=data["id"]), brand, set(styles.STYLES))

    assert probs(lambda x: None) == []
    assert any(p.startswith("music:") and "copied as is" in p for p in probs(lambda x: x["music"].update(suggestion=x["music"]["prompt"])))
    assert any(p.startswith("sfx 1:") for p in probs(lambda x: x["sfx"][0].update(prompt="")))
    assert any("negative prompt" in p for p in probs(lambda x: x["clips"]["dry"].update(negative="no blur", suggestion="no blur")))
    assert any(p.startswith("ambience 1:") for p in probs(lambda x: x.update(ambience=[{"prompt": "room tone", "written_by": "template"}])))
    assert any("copied as is" in p for p in probs(lambda x: x["stills"]["dry"].update(suggestion=x["stills"]["dry"]["prompt"])))
    assert any("move prompt is the person's suggestion" in p for p in probs(lambda x: x["clips"]["dry"].update(suggestion=x["clips"]["dry"]["move"])))
    missing = probs(lambda x: x["stills"]["bottle"].pop("refs"))
    assert any("no product reference" in p and "product:hero" in p for p in missing), missing


def test_the_starter_text_is_refused_even_without_its_marker(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    t = b.style.template(b.brand, "body_oil")
    d = dict(b.film.data)
    d["stills"] = {**d["stills"], "bottle": {**t["stills"]["product"], "written_by": "claude"}}
    d["music"] = {"prompt": t["music"]["prompt"]}
    probs = spec.validate_film(spec.Film(path=b.film.path, data=d, id=d["id"]), b.brand, set(styles.STYLES), template=t)
    assert any(p.startswith("still bottle:") and "starter template" in p for p in probs), probs
    assert any(p.startswith("music:") and "starter template" in p for p in probs), probs
    st = b.style.starter(b.brand, "body_oil")
    assert st["music"]["written_by"] == "template"


def test_the_activity_log_keeps_only_a_hash_of_prompts(job, gen):  # noqa: F811
    call(job, "make_asset_sheets", provider="fakegen", sheets=[SHEET])
    rows = job["store"].q("SELECT args FROM tool_calls WHERE tool='make_asset_sheets'")
    assert rows and all(PROMPT not in r["args"] and NOTE not in r["args"] and "<prompt, sha" in r["args"] for r in rows)


def test_a_plan_item_carries_no_prompt(job):  # noqa: F811
    from luigi.agent.errors import AgentError
    from luigi.editor import plantools

    with pytest.raises(AgentError) as e:
        plantools.cost_items([{"what": "2 product shots, 9:16", "kind": "image", "count": 2, "prompt": PROMPT}])
    assert "carries no prompt" in e.value.message
    assert plantools.cost_items([{"what": "2 product shots, 9:16", "kind": "image", "count": 2}])


def test_capabilities_give_the_rule_and_each_style_guidance(job):  # noqa: F811
    caps = ok(job["api"].call("list_capabilities", {}))
    assert "suggestion" in caps["prompt_rule"] and "Never show" in caps["prompt_rule"]
    assert caps["prompt_guidance"]["claymation"]["with_product"].startswith("The product bottle is NOT made of clay")


def test_the_demo_has_no_prompt_box():
    src = (Path(__file__).resolve().parent.parent / "docs" / "b65_ui" / "plan_v3" / "src.html").read_text(encoding="utf-8")
    assert "What should change?" in src and '"Prompt"' not in src and "c.prompt" not in src and "gp.prompt" not in src


def test_a_film_made_before_the_rule_still_builds_from_its_media(ws):
    """A film written by `luigi film new` before the rule: the starter's prompts, no written_by. Its made media is kept
    and it builds; only something new to generate from a starter prompt is refused."""
    p = ws.project("demo")
    st = styles.get("claymation")
    d = st.template(p.brand(), "body_oil")          # the starter as it was written then: no markers
    d["id"] = "f_old"
    p.films_dir.mkdir(parents=True, exist_ok=True)
    (p.films_dir / "f_old.json").write_text(json.dumps(d), encoding="utf-8")
    b = Builder(p, "f_old", router=Router(only="mock"))
    assert any("starter template's example" in x for x in b.plan()["problems"]), "nothing made yet: new paid media from Luigi's words is refused"
    b.stills(), b.clips(), b.sound()                 # its media, as made before (mock: no cost)
    plan = Builder(p, "f_old", router=Router(only="mock")).plan()
    assert not any("starter template's example" in x for x in plan["problems"]), plan["problems"]
    assert plan["todo"]["stills"] == 0 and plan["todo"]["clips"] == 0


def test_negation_stops_at_its_own_phrase():
    for t in ("Soft daylight, no harsh shadows, bottle centred on marble", "Photo not blurry, Northwind Body Oil on a shelf",
              "no harsh shadows and the bottle centred"):
        assert genprompt.names_product(t, ["Northwind Body Oil"]), t
    for t in ("An empty marble counter, no product in frame, no labels on props", "without the bottle", "no amber bottle here"):
        assert not genprompt.names_product(t, ["Northwind Body Oil"]), t


def test_a_photo_under_refs_product_that_luigi_does_not_know_is_flagged_for_the_person_not_refused():
    # a wrong confirmation earlier must not lock the real photo out: another photo is asked about, never refused (4 Dec 2026)
    items, _ = plan([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up to the window light", "refs": {"product": ["img_meera"]}}], cast=[])
    assert items[0]["confirm_product"] == ["img_meera"] and items[0]["roles"]["product"] == ["img_meera"]
    items, _ = plan([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up to the window light", "refs": {"product": ["img_bottle"]}}], cast=[])
    assert items[0]["confirm_product"] == []


def test_old_sound_files_are_renamed_without_prompt_words(ws):
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"))
    req = {"prompt": "soft clay thud", "seconds": 0.6, "influence": 0.7}
    new, _ = b._sound_cached("sfx", req)
    from luigi import safety
    old = new.with_name(new.name.replace("sfx-", f"sfx-{safety.slugify(req['prompt'])[:24]}-"))
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"made before")
    assert b._sound_cached("sfx", req) == (old, True) and old.exists(), "planning only reads: no file changes on disk"
    path, made = b._sound_cached("sfx", req, rename=True)
    assert made and path == new and path.read_bytes() == b"made before" and not old.exists()
    assert b._sound_file("sfx", req) == new


def test_an_unrecognised_product_photo_is_accepted_shown_for_the_person_to_confirm_and_remembered(job, gen):  # noqa: F811
    store, pid = job["store"], job["store"].project("job")["id"]
    doc = {"assets": {"img_0001": {"kind": "image", "name": "IMG_0001.jpg"}}}
    # nothing is known as the product: a plain list is "other", refs.product is accepted and flagged
    items, _ = looks.sheet_plan([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up to the window light",
                                  "refs": {"product": ["img_0001"]}}], doc, FakeGen())
    assert items[0]["confirm_product"] == ["img_0001"]
    with pytest.raises(ValueError) as e:
        looks.sheet_plan([{"kind": "lineup", "name": "Hold", "prompt": "A woman holding the bottle up", "refs": ["img_0001"]}], doc, FakeGen())
    assert "the person confirms it on the approval" in str(e.value) and "img_0001 (IMG_0001.jpg)" in str(e.value)
    # through the tool, with a real photo of the project named IMG_0001.jpg
    from b6_fixtures import grant
    from PIL import Image

    from luigi.jobs import Worker

    job["foot"].mkdir(parents=True, exist_ok=True)
    for n, rgb in (("IMG_0001.jpg", (200, 120, 40)), ("IMG_0002.jpg", (40, 120, 200))):
        Image.new("RGB", (64, 64), rgb).save(job["foot"] / n)
    files = {"project": "job", "files": [{"path": str(job["foot"] / n)} for n in ("IMG_0001.jpg", "IMG_0002.jpg")]}
    got = job["api"].call("ingest_assets", files)
    if not got["ok"]:
        grant(store, got)
        got = job["api"].call("ingest_assets", files)
    ok(got)
    for _ in range(6):                    # other queued work (the drafted run's) may go first
        st = job["api"].call("get_job", {"job": got["data"]["job"]})["data"]
        if st["state"] in ("completed", "failed"):
            break
        Worker(store).run_once()
    st = job["api"].call("get_job", {"job": got["data"]["job"]})["data"]
    assert st["state"] == "completed", (st["state"], st.get("error"), st.get("story"))
    ids = {x.get("name"): a for a, x in job["api"].svc.open(pid).doc["assets"].items()}
    aid, aid2 = ids["IMG_0001.jpg"], ids["IMG_0002.jpg"]

    def sheet(name, a):
        return {"kind": "lineup", "name": name, "prompt": "A woman holding the bottle up to the window light, soft daylight", "refs": {"product": [a]}}

    def run(s, origin):
        """Ask, answer the way `origin` says (activity.record_answer, as the panel and the chat card do), then run."""
        ask = call(job, "make_asset_sheets", provider="fakegen", sheets=[s])
        assert ask.get("error", {}).get("code") == "approval_required", ask
        req = approvals.get(store, ask["error"]["details"]["request"])
        approvals.grant(store, req["id"], "human:tester", "test", exact=True)
        activity.record_answer(store, approvals.get(store, req["id"]), "approve", origin, req["created"])
        ok(call(job, "make_asset_sheets", provider="fakegen", sheets=[s]))
        return ask

    ask = call(job, "make_asset_sheets", provider="fakegen", sheets=[sheet("Hold", aid)])
    req = approvals.get(store, ask["error"]["details"]["request"])
    check = approvals.facts(req)["check"]
    assert check.startswith("Product photo: is IMG_0001.jpg the product?") and "Check: Product photo" in inchat.form_text(req)
    assert ask["error"]["details"]["plan"]["confirm"] and "window light" not in json.dumps(ask)
    page = next(a for a in activity.pending(store) if a["id"] == req["id"])
    assert page["plan"]["confirm"] == [check] and page["plan"]["confirm_assets"] == [aid]
    # answered without a person's confirmation (the raw token, at once): it runs, but teaches Luigi nothing
    run(sheet("Hold", aid), {"auth": "token"})
    assert looks.confirmed_products(store, pid) == [], "an answer not confirmed by a person never makes a photo the product"
    person = {"auth": "chat card", "latency_s": 6.0}
    run(sheet("Hold again", aid), person)
    assert looks.confirmed_products(store, pid) == [aid], "a person approved it: remembered as the product photo"
    # the person approved the wrong photo: the real one is asked about the same way, never refused, and joins the set
    ask = run(sheet("Hold real", aid2), person)
    assert ask["error"]["details"]["plan"]["confirm"][0].startswith("Product photo: is IMG_0002.jpg the product?")
    assert looks.confirmed_products(store, pid) == sorted([aid, aid2])
