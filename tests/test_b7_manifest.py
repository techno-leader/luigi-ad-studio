"""B7 PR 2: handoff manifest 2. Every element has a mode and says which tested operations it relies on; every rendered
layer has a recipe that carries its own sha256; the package has an id made from its files; `luigi package verify`
reads manifests 1 and 2; `luigi package preflight` fails on a Premiere version that is not on the tested list."""
import json
import plistlib
import re
import shutil
from pathlib import Path

import pytest
from test_edit_p5 import clip, speechy, words  # noqa: I001  (a sibling test module: pytest puts tests/ on the path)

from luigi.edit import run
from luigi.export import handoff as HO
from luigi.export.adobe import apps as APPS

MAC = {"app_version": "27.0.1", "build": "7", "os_name": "mac"}  # the version recorded in the shipped table


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("b7m")
    src = d / "src"
    src.mkdir()
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    m = clip(src / "badge.mp4", 1.0, colour=(200, 200, 40))
    edl = d / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first", "id": "itm_hook"},
                                                     {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}], "cutaways": []}))
    tr = d / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    r = run("deliver", {"edl": edl, "v1": a, "v2": b, "transcript": tr, "m1": m},
            {"name": "t", "aspects": ["9:16"], "type": {"titles": [{"text": "Buy", "start": 2.0, "end": 2.7}]},
             "motion": [{"slot": "m1", "at": 0.5, "label": "badge"}], "handoff": {"project_id": "prj_TEST", "revision": 7}},
            cache_root=d / "cache")
    return {"pkg": Path(r.files["package"]), "result": r}


@pytest.fixture
def pkg(made, tmp_path):
    """A copy to change freely."""
    p = tmp_path / "pkg"
    shutil.copytree(made["pkg"], p)
    return p


def doc_of(p: Path) -> dict:
    return json.loads((p / "handoff.json").read_text(encoding="utf-8"))


def put(p: Path, doc: dict) -> None:
    (p / "handoff.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")


def settle(doc: dict) -> dict:
    """After a test changes elements on purpose: bring the counts and the rendered-only list back in step, so the
    test sees only the check it is about."""
    doc["modes"] = {m: sum(1 for e in doc["elements"] if e.get("mode") == m) for m in HO.MODES}
    doc["rendered_only"] = HO.rendered_only(doc)
    return doc


def as_1(doc: dict) -> dict:
    old = {k: v for k, v in doc.items() if k not in HO.KEYS2}
    old["format"] = "luigi.handoff/1"
    old["elements"] = [{k: v for k, v in e.items() if k not in HO.ELEMENT_KEYS2} for e in doc["elements"]]
    return old


def failed(r: dict) -> list[str]:
    return [c["check"] for c in r["checks"] if not c["ok"]]


# ---------------------------------------------------------------- the manifest
def test_every_element_has_a_mode_and_every_rendered_one_a_recipe(made):
    p = made["pkg"]
    ver = json.loads(Path(made["result"].files["verification"]).read_text())
    assert [c["check"] for c in ver["checks"] if not c["ok"]] == []
    doc = doc_of(p)
    assert doc["format"] == "luigi.handoff/2" and re.fullmatch(r"t_r7_[0-9a-f]{8}", doc["package_id"])
    assert doc["package_id"] == HO.package_id("t", 7, doc["files"])
    assert all(e["mode"] in ("native", "rendered") and isinstance(e["relies_on"], list) for e in doc["elements"])  # nothing claimed as template yet
    rendered = [e for e in doc["elements"] if e["mode"] == "rendered"]
    assert {e["kind"] for e in rendered} == {"caption_page", "title", "motion"}
    assert all(e["regen"] in doc["recipes"] and HO.recipe_ok(doc["recipes"][e["regen"]]) for e in rendered)
    assert doc["modes"] == {"native": len(doc["elements"]) - len(rendered), "template": 0, "ae_comp": 0, "rendered": len(rendered)}
    by_kind = {e["kind"]: doc["recipes"][e["regen"]] for e in rendered}
    cap, title, motion = by_kind["caption_page"], by_kind["title"], by_kind["motion"]
    assert cap["capability"] == "type" and cap["replay"] == "luigi package regen" and cap["params"]["titles"] == []  # B7.7: replayable
    assert cap["inputs"]["transcript"] == {"file": "words.json", "sha256": HO.sha256(p / "words.json")} and len(cap["inputs"]["src"]["sha256"]) == 64
    assert title["replay"] == "luigi package regen" and title["params"]["titles"][0]["text"] == "Buy"
    assert motion["capability"] == "deliver" and motion["replay"] == "luigi package regen" and len(motion["inputs"]["m1"]["sha256"]) == 64
    assert all((p / r["output"]).is_file() and r["version"] for r in doc["recipes"].values())
    assert cap["inputs"]["src"]["role"] == "what a replay reads" and cap["inputs"]["src_at_build"]["kept"] is False
    assert len(cap["inputs"]["src_at_build"]["sha256"]) == 64 and cap["inputs"]["src_at_build"]["sha256"] != cap["inputs"]["src"]["sha256"]
    assert "seed" not in cap and "upstream" not in cap
    # the list in the manifest is the one made from the finished manifest (it was made before the recipes were in)
    assert doc["rendered_only"] == HO.rendered_only(doc)
    ro = {r["id"]: r for r in doc["rendered_only"]}
    page = next(e for e in rendered if e["kind"] == "caption_page")
    assert ro[page["id"]]["replay"] == "luigi package regen" and ro[page["id"]]["change"] == f"through Luigi: luigi package regen <package> --element {page['id']}"
    assert all(r["recipe"] in doc["recipes"] for r in ro.values())
    shot = next(e for e in doc["elements"] if e["id"] == "itm_hook")
    assert shot["mode"] == "native" and shot["relies_on"] == ["xml.import"] and shot["level"] == "native"  # /1's level is still there
    track = next(e for e in doc["elements"] if e["kind"] == "captions")
    assert track["relies_on"] == [] and "by eye" in track["proof"]
    # B7: every audio element rests on the writer's stereo row (the probe's `writer` form is the writer's own XML)
    audio = [e for e in doc["elements"] if e["kind"] in ("dialogue", "music", "music_source", "sfx", "audio")]
    assert audio and all(e["relies_on"][:2] == ["xml.import", "xml.audio.stereo.writer"] for e in audio)
    assert not any("xml.audio.stereo.writer" in e["relies_on"] for e in doc["elements"] if e not in audio)


def test_the_guide_lists_every_rendered_only_element(made):
    doc, text = doc_of(made["pkg"]), (made["pkg"] / "IMPORT.md").read_text(encoding="utf-8")
    part = text.split("## Rendered only")[1]
    rendered = [e for e in doc["elements"] if e["mode"] == "rendered"]
    assert rendered and all(f"`{e['id']}`" in part for e in rendered)
    assert [r["id"] for r in doc["rendered_only"]] == [e["id"] for e in rendered]
    assert "through Luigi: luigi package regen <package> --element " in part and "not yet: " not in part and "luigi package preflight" in text
    assert "—" not in text


def test_verify_passes_on_2_and_still_on_1(pkg):
    assert HO.verify(pkg)["ok"], failed(HO.verify(pkg))
    doc = doc_of(pkg)
    old = as_1(doc)
    put(pkg, old)
    r = HO.verify(pkg)
    assert r["ok"] and not any("recipe" in c["check"] for c in r["checks"])
    put(pkg, dict(old, format="luigi.handoff/9"))
    assert failed(HO.verify(pkg)) == ["handoff.json format"]


@pytest.mark.parametrize("change, check", [
    (lambda d: next(iter(d["recipes"].values()))["params"].update(fps=24), "every recipe unchanged (its own sha256)"),
    (lambda d: next(r for r in d["recipes"].values() if r["replay"]).update(replay="rm -rf"), "every recipe unchanged (its own sha256)"),
    (lambda d: d["files"][0].update(sha256="0" * 64), "package id matches the files it names"),
    (lambda d: d.update(package_id="t_r8_" + d["package_id"][-8:]), "package id matches the files it names"),
    (lambda d: next(e for e in d["elements"] if e["mode"] == "rendered").update(regen="layer:gone.mov"), "every rendered element has a recipe, or says why it has none"),
    (lambda d: next(e for e in d["elements"] if e["mode"] == "rendered").update(regen=None), "every rendered element has a recipe, or says why it has none"),
    (lambda d: d["elements"][0].update(mode="live"), "every element has a mode and says what it relies on"),
    (lambda d: d["elements"][0].pop("relies_on"), "every element has a mode and says what it relies on"),
    (lambda d: d.pop("recipes"), "recipes present"),
    # edits that leave everything else as it was (the second review's list)
    (lambda d: ([e.update(mode="native") for e in d["elements"]], settle(d)), "each mode agrees with the element's level and kind"),
    (lambda d: (next(e for e in d["elements"] if e["mode"] == "rendered").update(mode="native"), settle(d)), "each mode agrees with the element's level and kind"),
    (lambda d: (next(e for e in d["elements"] if e["kind"] == "shot").update(mode="rendered", regen_why="x"), settle(d)), "each mode agrees with the element's level and kind"),
    (lambda d: (next(e for e in d["elements"] if e["kind"] == "shot").update(mode="template"), settle(d)), "each mode agrees with the element's level and kind"),
    (lambda d: (d["elements"].pop(0), settle(d)), "every clip in the XML has its element"),
    (lambda d: (d["elements"].clear(), settle(d)), "every clip in the XML has its element"),
    (lambda d: (d["elements"].remove(next(e for e in d["elements"] if e["kind"] == "captions")), settle(d)), "every clip in the XML has its element"),
    (lambda d: d.update(rendered_only=[]), "the rendered-only list matches the elements"),
    (lambda d: d["rendered_only"][0].update(change="through Luigi: anything"), "the rendered-only list matches the elements"),
    (lambda d: d["modes"].update(native=0), "the mode counts match the elements"),
    (lambda d: [e.update(relies_on=[]) for e in d["elements"]], "every element has a mode and says what it relies on"),
    (lambda d: next(e for e in d["elements"] if e["kind"] == "shot").update(relies_on=[{"op": "xml.import"}]), "every element has a mode and says what it relies on"),
    (lambda d: next(e for e in d["elements"] if e["kind"] == "captions").pop("proof"), "every element has a mode and says what it relies on"),
    (lambda d: next(e for e in d["elements"] if e["kind"] == "captions").update(proof=""), "every element has a mode and says what it relies on"),
    (lambda d: d.update(format="luigi.handoff/1"), "a luigi.handoff/1 manifest carries no luigi.handoff/2 keys"),
    (lambda d: (d.update(format="luigi.handoff/1"), [d.pop(k) for k in HO.KEYS2]), "a luigi.handoff/1 manifest carries no luigi.handoff/2 keys"),
])
def test_a_changed_manifest_fails(pkg, change, check):
    doc = doc_of(pkg)
    change(doc)
    put(pkg, doc)
    r = HO.verify(pkg, deep=False)
    assert not r["ok"] and check in failed(r)


def test_a_rendered_template_title_is_a_consistent_manifest(pkg):
    """A title as a template (B7.2): the template clip is its own element (mode template, not in the XML), naming its
    template file (in the package, with the sha256 its rows were proven on), its text control, a fill plan for that
    file, its font and definition.text, and its rendered reference, which names it back and stays rendered. A bare
    template element fails; so does a reference that does not name it, or a changed template file."""
    doc = doc_of(pkg)
    t = next(e for e in doc["elements"] if e["kind"] == "title")
    tpl = {"id": f"{t['id']}-template", "kind": "title_template", "aspect": t["aspect"], "name": f"title template: {t['id']}", "track": "V9",
           "tl": dict(t["tl"]), "level": "template", "mode": "template", "enabled": True, "relies_on": ["mogrt.place", "mogrt.text.write"],
           "reference": t["id"], "regen": None, "regen_why": "a template"}
    doc["elements"].append(tpl)
    put(pkg, settle(doc))
    assert "every template element has its template file and fill plan" in failed(HO.verify(pkg, deep=False))
    (pkg / "templates" / "s").mkdir(parents=True)
    (pkg / "templates" / "s" / "s.mogrt").write_bytes(b"a template")
    sha = HO.sha256(pkg / "templates" / "s" / "s.mogrt")
    doc = doc_of(pkg)
    doc["files"].append({"path": "templates/s/s.mogrt", "sha256": sha, "bytes": 10})
    doc["package_id"] = HO.package_id(doc["name"], doc.get("revision"), doc["files"])
    e = next(e for e in doc["elements"] if e["id"] == tpl["id"])
    e.update(template={"mogrt": "templates/s/s.mogrt", "sha256": sha, "style": "s", "text_control": "Title text"}, fonts=["Montserrat"],
             definition={"text": "x"}, fill={"template": {"sha256": sha}, "set": [{"control": "Title text", "kind": "text", "value": "x"}]})
    put(pkg, settle(doc))
    assert "every template element has its template file and fill plan" in failed(HO.verify(pkg, deep=False))  # the reference does not name it yet
    doc = doc_of(pkg)
    next(r for r in doc["elements"] if r["id"] == t["id"]).update(template_element=tpl["id"], switch_off_when_placed=True)
    put(pkg, settle(doc))
    assert HO.verify(pkg, deep=False)["ok"], failed(HO.verify(pkg, deep=False))
    doc = doc_of(pkg)
    del next(e for e in doc["elements"] if e["id"] == tpl["id"])["template"]["text_control"]
    put(pkg, settle(doc))
    assert "every template element has its template file and fill plan" in failed(HO.verify(pkg, deep=False))
    doc = doc_of(pkg)
    next(e for e in doc["elements"] if e["id"] == tpl["id"])["template"]["text_control"] = "Title text"
    put(pkg, settle(doc))
    (pkg / "templates" / "s" / "s.mogrt").write_bytes(b"another template")
    assert "every template element has its template file and fill plan" in failed(HO.verify(pkg, deep=False))


@pytest.mark.parametrize("change", [
    lambda d: [],
    lambda d: "text",
    lambda d: {k: v for k, v in d.items() if k != "files"},
    lambda d: dict(d, files=[{"path": "IMPORT.md"}]),
    lambda d: dict(d, files=["IMPORT.md"]),
    lambda d: dict(d, elements=["itm_hook"]),
    lambda d: dict(d, elements=[{"id": "x"}]),
    lambda d: dict(d, elements={"a": 1}),
    lambda d: dict(d, sequences=[{"aspect": "9:16"}]),
    lambda d: dict(d, assets=None),
    lambda d: {k: v for k, v in d.items() if k != "rate"},
    lambda d: dict(d, rate="fast"),
    lambda d: dict(d, rate="30/0"),
    lambda d: dict(d, sequences=[dict(d["sequences"][0], roots={})]),
    lambda d: dict(d, sequences=[dict(d["sequences"][0], xml={"local": {"originals": 5}})]),
    lambda d: dict(d, elements=[dict(d["elements"][0], src={"file": 7, "in": 0, "out": 5})] + d["elements"][1:]),
    lambda d: dict(d, elements=[dict(d["elements"][0], src={"file": "a.mov", "in": "0", "out": 5})] + d["elements"][1:]),
    lambda d: dict(d, elements=[dict(d["elements"][0], tl=[0, 5])] + d["elements"][1:]),
    lambda d: dict(d, assets=[dict(d["assets"][0], conformed="media/a.mov")] + d["assets"][1:]),
    lambda d: dict(d, fonts=["Montserrat"]),
    lambda d: dict(d, fonts={"family": "Montserrat"}),
    lambda d: dict(d, levels=[1, 2]),
])
def test_a_manifest_of_the_wrong_shape_is_refused_without_a_traceback(pkg, change):
    put(pkg, change(doc_of(pkg)))
    assert failed(HO.verify(pkg, deep=False)) == ["handoff.json well formed"]
    r = HO.preflight(pkg, **MAC, apps={"premiere": [], "aftereffects": []})
    assert not r["ok"] and failed(r) == ["handoff.json well formed"]
    (pkg / "handoff.json").write_text("{not json", encoding="utf-8")
    assert failed(HO.verify(pkg)) == ["handoff.json well formed"]


def test_a_file_the_manifest_does_not_name_is_reported(pkg):
    assert not any("not named by the manifest" in w for w in HO.verify(pkg, deep=False)["warnings"])
    (pkg / "layers" / "extra.mov").write_bytes(b"x")
    (pkg / ".DS_Store").write_bytes(b"x")
    r = HO.verify(pkg, deep=False)
    assert r["ok"] and [w for w in r["warnings"] if "not named by the manifest" in w] == ["1 files in the folder are not named by the manifest: layers/extra.mov"]


def test_a_recipe_output_must_be_a_package_file(pkg):
    doc = doc_of(pkg)
    k = next(iter(doc["recipes"]))
    doc["recipes"][k] = HO.recipe(**{**{x: doc["recipes"][k][x] for x in ("capability", "version", "params", "inputs", "replay", "why")}, "output": "layers/other.mov"})
    put(pkg, doc)
    assert "every recipe's output is a file of the package" in failed(HO.verify(pkg, deep=False))


def test_recipe_and_id_rules():
    with pytest.raises(ValueError):
        HO.recipe(capability="type", version="1", params={}, inputs={}, output="a.mov", replay=None)
    r = HO.recipe(capability="type", version="1", params={"a": 1, "b": "ü"}, inputs={}, output="a.mov", replay="x")
    assert HO.recipe_ok(r) and not HO.recipe_ok(dict(r, version="2")) and not HO.recipe_ok({}) and not HO.recipe_ok(None)
    f = [{"path": "a", "sha256": "1"}, {"path": "b", "sha256": "2"}]
    assert HO.package_id("my ad/שם", 3, f) == HO.package_id("my ad/שם", 3, f[::-1])  # order does not matter
    assert HO.package_id("n", 3, f) != HO.package_id("n", 3, [f[0], {"path": "b", "sha256": "3"}])
    assert HO.package_id("n", None, f).startswith("n_r0_") and re.fullmatch(r"[0-9A-Za-z._-]+", HO.package_id("my ad/שם", 3, f))
    els = HO.with_modes([{"id": "x", "kind": "title", "level": "rendered", "src": {"file": "layers/x.mov"}}, {"id": "y", "kind": "shot", "level": "native"},
                         {"id": "z", "kind": "title", "level": "native", "mode": "template", "relies_on": ["mogrt.import"]}], {})
    assert els[0]["mode"] == "rendered" and els[0]["regen"] is None and els[0]["regen_why"] and els[1]["mode"] == "native"
    assert els[2]["mode"] == "template" and els[2]["relies_on"] == ["mogrt.import"]  # a mode already set is kept


# ---------------------------------------------------------------- preflight
NO_APPS = {"premiere": [], "aftereffects": []}


@pytest.fixture
def proven(monkeypatch, tmp_path_factory):
    """The shipped tables, with the writer's stereo rows a pass (see stereo_proven), as the tables preflight reads."""
    from luigi.export.adobe import capability as C

    monkeypatch.setattr(C, "DIR", stereo_proven(tmp_path_factory.mktemp("tables")))


def stereo_proven(tmp_path) -> Path:
    """The shipped table with the writer's stereo rows a pass, as the next live probe would record them."""
    from luigi.export.adobe import capability as C

    src = next(p for p in C.DIR.glob("premiere-27.0.1-*-mac.json"))
    d = json.loads(src.read_text(encoding="utf-8"))
    for op in ("xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.audio.stereo.writer.mono_file"):
        d["operations"][op] = {**d["operations"]["xml.audio.stereo.track_pair"], "detail": "stereo (test)"}
    (tmp_path / "tables").mkdir()
    for other in C.DIR.glob("*.json"):
        (tmp_path / "tables" / other.name).write_text(other.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "tables" / src.name).write_text(json.dumps(d), encoding="utf-8")
    return tmp_path / "tables"


def test_preflight_passes_on_the_recorded_version_once_the_writer_is_proven(made, tmp_path):
    r = HO.preflight(made["pkg"], **MAC, apps=NO_APPS, tables=stereo_proven(tmp_path))
    assert r["ok"], failed(r)
    assert r["app"]["version"] == "27.0.1" and r["fallback"] == [] and r["modes"]["rendered"] == len(r["rendered_only"]) > 0


def test_preflight_passes_on_the_recorded_table_and_falls_back_without_the_writers_stereo_row(made, tmp_path):
    """The table of 14 Dec 2026 holds the writer's row as a pass. Without it, every audio element falls back, nothing else."""
    from luigi.export.adobe import capability as C

    assert HO.preflight(made["pkg"], **MAC, apps=NO_APPS)["ok"]
    src = next(p for p in C.DIR.glob("premiere-27.0.1-*-mac.json"))
    d = json.loads(src.read_text(encoding="utf-8"))
    d["operations"].pop("xml.audio.stereo.writer")
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / src.name).write_text(json.dumps(d), encoding="utf-8")
    r = HO.preflight(made["pkg"], **MAC, apps=NO_APPS, tables=tmp_path / "t")
    assert not r["ok"] and failed(r) == ["every operation the package relies on is tested on this Premiere version"]
    doc = doc_of(made["pkg"])
    assert set(r["fallback"]) == {e["id"] for e in doc["elements"] if "xml.audio.stereo.writer" in e["relies_on"]} != set()


@pytest.mark.parametrize("key", [{"app_version": "27.0.0", "build": "7", "os_name": "mac"}, {"app_version": "27.0.1", "build": "8", "os_name": "mac"},
                                 {"app_version": "27.0.1", "build": None, "os_name": "mac"}, {"app_version": "27.0.1", "build": "7", "os_name": "win"},
                                 {"app_version": "99.0", "build": "1", "os_name": "mac"}])
def test_preflight_fails_on_a_version_not_in_the_table(made, key):
    r = HO.preflight(made["pkg"], **key, apps=NO_APPS)
    assert not r["ok"] and failed(r) == ["every operation the package relies on is tested on this Premiere version"]
    doc = doc_of(made["pkg"])
    assert set(r["fallback"]) == {e["id"] for e in doc["elements"] if e["relies_on"]}


def test_preflight_reads_the_installed_version_and_fails_when_it_cannot(proven, made):
    here = {"premiere": [{"app": "premiere", "version": "27.0.1", "build": "7", "os": "mac", "path": "x"}], "aftereffects": []}
    r = HO.preflight(made["pkg"], os_name="mac", apps=here)
    assert r["ok"] and r["app"]["source"] == "installed here"
    assert failed(HO.preflight(made["pkg"], os_name="mac", apps=NO_APPS)) == ["Premiere Pro version known"]
    two = {"premiere": here["premiere"] + [dict(here["premiere"][0], version="26.0")], "aftereffects": []}
    r2 = HO.preflight(made["pkg"], os_name="mac", apps=two)
    assert failed(r2) == ["Premiere Pro version known"] and "2 versions" in r2["checks"][2]["detail"]


def test_preflight_an_operation_that_is_not_a_pass_or_not_known_fails(proven, pkg):
    doc = doc_of(pkg)
    from luigi.export.adobe import capability as C

    assert "caption.track.create" in C.OPERATIONS and not C.tested("caption.track.create", app="premiere", version="27.0.1", build="7", os="mac")
    doc["elements"][0]["relies_on"] = ["caption.track.create"]  # a known operation, recorded as unverified on 27.0.1: not a pass
    put(pkg, doc)
    r = HO.preflight(pkg, **MAC, apps=NO_APPS)
    assert not r["ok"] and r["fallback"] == [doc["elements"][0]["id"]] and "caption.track.create" in r["checks"][3]["detail"]
    doc["elements"][1]["relies_on"] = ["no.such.operation"]
    doc["elements"][2]["relies_on"] = [{"op": "xml.import"}]  # not a name: reported, no TypeError
    put(pkg, doc)
    r = HO.preflight(pkg, **MAC, apps=NO_APPS)
    assert not r["ok"] and set(r["fallback"]) == {doc["elements"][k]["id"] for k in (0, 1, 2)}
    assert "no.such.operation" in r["checks"][3]["detail"] and "not an operation name" in r["checks"][3]["detail"]


def test_preflight_fonts_after_effects_and_media(proven, pkg, tmp_path):
    doc = doc_of(pkg)
    title = next(e for e in doc["elements"] if e["kind"] == "title")
    title.update(mode="template", fonts=["No Such Font 123"])
    put(pkg, settle(doc))
    empty = tmp_path / "fonts"
    empty.mkdir()
    r = HO.preflight(pkg, **MAC, apps=NO_APPS, font_search=[empty])
    assert "fonts needed by template elements are installed" in failed(r)
    title.update(mode="ae_comp", fonts=[])
    put(pkg, settle(doc))
    r = HO.preflight(pkg, **MAC, apps=NO_APPS, font_search=[empty])
    assert failed(r) == ["After Effects"]
    ae = {"premiere": [], "aftereffects": [{"app": "aftereffects", "version": "27.0.0", "build": "78", "os": "mac", "path": "x"}]}
    assert HO.preflight(pkg, **MAC, apps=ae, font_search=[empty])["ok"]
    next(f for f in pkg.rglob("*.srt")).unlink()
    assert "no media missing or changed (sizes)" in failed(HO.preflight(pkg, **MAC, apps=ae, font_search=[empty]))


def test_preflight_on_a_manifest_1_package_and_on_no_package(proven, pkg, tmp_path):
    doc = doc_of(pkg)
    put(pkg, as_1(doc))
    r = HO.preflight(pkg, **MAC, apps=NO_APPS)
    assert r["ok"] and any("luigi.handoff/1" in w for w in r["warnings"]) and r["fallback"] == []
    assert failed(HO.preflight(pkg, **MAC, apps=NO_APPS, need_modes=True)) == ["the manifest states modes (luigi.handoff/2)"]
    assert not HO.preflight(tmp_path / "nothing", **MAC, apps=NO_APPS)["ok"]


def test_preflight_command(proven, made, capsys):
    from luigi.cli import main

    assert main(["package", "preflight", str(made["pkg"]), "--app-version", "27.0.1", "--build", "7", "--os", "mac"]) == 0
    out = capsys.readouterr().out
    assert "preflight OK" in out and "rendered only (" in out and "elements by mode: native" in out
    assert main(["package", "preflight", str(made["pkg"]), "--app-version", "27.0.0", "--build", "7", "--os", "mac"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  every operation the package relies on" in out and "preflight found problems" in out


def test_preflight_names_the_cause(pkg):
    doc = doc_of(pkg)
    doc["modes"]["native"] = 0
    put(pkg, doc)
    r = HO.preflight(pkg, **MAC, apps=NO_APPS)
    assert failed(r) == ["the manifest checks out (luigi package verify)"] and "the mode counts match the elements" in r["checks"][1]["detail"]
    assert HO.preflight(pkg, **MAC, apps=NO_APPS, need_modes=True)["checks"][0]["ok"]


# ---------------------------------------------------------------- installed apps
def test_installed_reads_the_plist_and_launches_nothing(tmp_path):
    def app(folder, name, short, full):
        c = tmp_path / folder / f"{name}.app" / "Contents"
        c.mkdir(parents=True)
        with open(c / "Info.plist", "wb") as f:
            plistlib.dump({"CFBundleShortVersionString": short, "CFBundleVersion": full}, f)

    app("Adobe Premiere Pro 2027", "Adobe Premiere Pro 2027", "27.0.1", "27.0.1.7")
    app("Adobe After Effects 2027", "Adobe After Effects 2027", "27.0.0", "27.0.0.78")
    app("Adobe After Effects 2027", "Adobe After Effects Render Engine 2027", "27.0.0", "27.0.0.78")
    (tmp_path / "Adobe Premiere Pro 2026" / "Adobe Premiere Pro 2026.app" / "Contents").mkdir(parents=True)
    (tmp_path / "Adobe Premiere Pro 2026" / "Adobe Premiere Pro 2026.app" / "Contents" / "Info.plist").write_text("not a plist")
    pr = APPS.installed("premiere", [tmp_path, tmp_path / "missing"])
    assert [(x["version"], x["build"]) for x in pr] == [("27.0.1", "7")]
    assert [(x["version"], x["build"]) for x in APPS.installed("aftereffects", [tmp_path])] == [("27.0.0", "78")]
    with pytest.raises(ValueError):
        APPS.installed("photoshop", [tmp_path])
