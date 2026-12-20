"""B7 PR 6: bounded regeneration (B7.7). One rendered element made again from its recipe: the same recipe gives the
same bytes (and the package's own bytes), a changed recipe a new clip and a new hash, each in a revision beside the
package that never touches it. Refused, with the reason, for no recipe, native, template and a tampered recipe. The
swap into Premiere is guarded by project identity, changes only that element's clips, checks everything else before
and after, saves only that project, and is refused until bridge.clip.replace_media is recorded."""
from __future__ import annotations

import datetime
import json
import os
import shutil
from pathlib import Path

import pytest
from test_b7_manifest import made  # noqa: F401  (the module-scoped package with a title, caption pages and a motion layer)
from test_b7_motion import MOTION_EDL, _motion_deliver

from luigi.export import handoff as HO
from luigi.export import regen_element as RE
from luigi.export.adobe import bridge as B
from luigi.export.adobe import probe as PR
from luigi.export.adobe import swap as SW


def tree(p: Path) -> dict:
    return {f.relative_to(p).as_posix(): HO.sha256(f) for f in sorted(p.rglob("*")) if f.is_file()}


@pytest.fixture(scope="module")
def moved(tmp_path_factory):
    d = tmp_path_factory.mktemp("b7r")
    return Path(_motion_deliver(d, MOTION_EDL).files["package"])


@pytest.fixture
def copy_of(tmp_path):
    def go(src: Path) -> Path:
        p = tmp_path / "pk" / src.name
        shutil.copytree(src, p)
        if (src.parent / "masters").is_dir():  # the masters sit beside the package, and a type replay reads one
            shutil.copytree(src.parent / "masters", p.parent / "masters")
        return p
    return go


# ---------------------------------------------------------------- refusals (no media needed)
def _doc(**recipe_kw):
    r = HO.recipe(**{"capability": "type", "version": "1", "params": {"titles": [{"text": "Buy"}]}, "inputs": {}, "output": "layers/x.mov",
                     "replay": RE.REPLAY, **recipe_kw})
    return {"format": HO.SCHEMA2, "recipes": {"layer:layers/x.mov": r}, "elements": [
        {"id": "t", "aspect": "9:16", "mode": "rendered", "regen": "layer:layers/x.mov"},
        {"id": "n", "aspect": "9:16", "mode": "native"},
        {"id": "g", "aspect": "9:16", "mode": "template"},
        {"id": "f", "aspect": "9:16", "mode": "rendered", "regen": None, "regen_why": "deliver again to change it"}]}


@pytest.mark.parametrize("eid, word", [("n", "is native"), ("g", "is a template"), ("f", "has no recipe: deliver again to change it"), ("zz", "no element zz")])
def test_regen_refuses_what_it_cannot_replay(eid, word):
    with pytest.raises(RE.Refused, match=word):
        RE.recipe_for(_doc(), RE.find(_doc(), eid))


def test_regen_refuses_a_tampered_recipe_and_one_luigi_does_not_replay():
    d = _doc()
    d["recipes"]["layer:layers/x.mov"]["params"]["titles"][0]["text"] = "Free cure"  # changed after the package was made
    with pytest.raises(RE.Refused, match="does not match its own sha256"):
        RE.recipe_for(d, RE.find(d, "t"))
    d = _doc(replay=None, why="made once")
    with pytest.raises(RE.Refused, match="made once"):
        RE.recipe_for(d, RE.find(d, "t"))
    d = _doc(capability="deliver", params={"step": "audio copy"})
    with pytest.raises(RE.Refused, match="not one Luigi replays"):
        RE.recipe_for(d, RE.find(d, "t"))
    with pytest.raises(RE.Refused, match="luigi.handoff/2"):
        RE.recipe_for(dict(_doc(), format="luigi.handoff/1"), RE.find(_doc(), "t"))


def test_a_changed_parameter_is_a_new_recipe_with_its_own_sha256():
    r = _doc()["recipes"]["layer:layers/x.mov"]
    same, changed, _ = RE.changed_recipe(r, {}, {})
    assert same is r and not changed
    new, changed, _ = RE.changed_recipe(r, {"titles.0.text": "Shop"}, {})
    assert changed and HO.recipe_ok(new) and new["sha256"] != r["sha256"] and new["params"]["titles"][0]["text"] == "Shop" and r["params"]["titles"][0]["text"] == "Buy"
    for bad, word in (({"titles.3.text": "x"}, "outside the list"), ({"nope.a": 1}, "has no nope"), ({"titles.0.text.x": 1}, "holds no fields")):
        with pytest.raises(RE.Refused, match=word):
            RE.changed_recipe(r, bad, {})
    with pytest.raises(RE.Refused, match="has no input m9"):
        RE.changed_recipe(r, {}, {"m9": __file__})


# ---------------------------------------------------------------- the revision (replay stood in)
def test_each_regeneration_is_a_new_revision_beside_the_package_that_never_touches_it(made, copy_of, monkeypatch):  # noqa: F811
    p = copy_of(made["pkg"])
    before = tree(p)
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(json.dumps(r["params"], sort_keys=True).encode()) or out)
    a = RE.regenerate(p, "title-1")
    b = RE.regenerate(p, "title-1", set_params={"titles.0.text": "Shop"})
    assert tree(p) == before  # nothing in the package changed
    ra, rb = Path(a["dir"]), Path(b["dir"])
    assert (ra.name, rb.name, ra.parent, a["previous"]) == ("r1", "r2", p.parent / f"{p.name}.revisions", None)
    assert b["previous"] == {"revision": 1, "sha256": HO.sha256(ra / "revision.json")} and b["builds_on"]["revision"] == 1
    ca, cb = a["changes"][0], b["changes"][0]
    assert ca["replaces"] == "layers/t_titles_9x16_4444.mov" and ca["file"] == "layers/t_titles_9x16_4444_r1.mov" and (ra / ca["file"]).is_file()
    assert cb["recipe_changed"] and not ca["recipe_changed"] and ca["sha256"] != cb["sha256"] and HO.recipe_ok(cb["recipe"])
    assert ca["elements"] == ["title-1"] and ca["package_sha256"] == HO.sha256(p / ca["replaces"])
    on_disk = json.loads((rb / "revision.json").read_text())
    assert on_disk["format"] == RE.SCHEMA and on_disk["package_id"] == json.loads((p / "handoff.json").read_text())["package_id"] and "dir" not in on_disk
    c = RE.regenerate(p, "title-1")["changes"][0]  # builds on r2: its new words are kept
    assert c["recipe"]["params"]["titles"][0]["text"] == "Shop" and not c["recipe_changed"] and c["recipe_changed_from_package"]
    c = RE.regenerate(p, "title-1", from_package=True)["changes"][0]
    assert c["recipe"]["params"]["titles"][0]["text"] == "Buy" and not c["recipe_changed_from_package"]
    for boom in (RuntimeError("render failed"), KeyboardInterrupt()):
        monkeypatch.setattr(RE, "replay", lambda *a, _b=boom, **k: (_ for _ in ()).throw(_b))
        with pytest.raises(type(boom)):
            RE.regenerate(p, "title-1")
        assert sorted(x.name for x in ra.parent.iterdir()) == ["r1", "r2", "r3", "r4"]  # an interrupted run leaves no folder, hidden or not
    (ra.parent / "r7").mkdir()  # a folder left by something else: counted, never reused
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"x") or out)
    assert Path(RE.regenerate(p, "title-1")["dir"]).name == "r8"


# ---------------------------------------------------------------- the real replays
@pytest.mark.slow
def test_the_same_recipe_gives_the_same_bytes_as_the_package(made, copy_of):  # noqa: F811
    """Title, caption page and motion layer: replayed from the recipe alone, byte for byte the package's file; a
    changed title text is a new clip and a new hash; a motion layer needs its motion file, and another file is a new
    recipe."""
    p = copy_of(made["pkg"])
    src = Path(made["pkg"]).parents[4] / "src" / "badge.mp4"
    for eid, kw in (("title-1", {}), ("cap-1", {}), ("motion-badge", {"inputs": {"m1": str(src)}})):
        c = RE.regenerate(p, eid, **kw)["changes"][0]
        assert c["same_as_package"] and not c["recipe_changed"], (eid, c)
    c2 = RE.regenerate(p, "title-1", set_params={"titles.0.text": "Shop"})["changes"][0]
    assert c2["recipe_changed"] and not c2["same_as_package"] and c2["recipe"]["sha256"] != c2["base_recipe_sha256"]
    with pytest.raises(RE.Refused, match="--input m1"):
        RE.regenerate(p, "motion-badge")  # the package does not carry the motion file
    other = Path(p.parent / "other.mp4")
    shutil.copyfile(Path(made["pkg"]).parents[4] / "src" / "one.mp4", other)
    c3 = RE.regenerate(p, "motion-badge", inputs={"m1": str(other)})["changes"][0]
    assert c3["recipe_changed"] and not c3["same_as_package"] and c3["recipe"]["inputs"]["m1"]["file"] == "other.mp4"
    assert HO.verify(p)["ok"]


@pytest.mark.slow
def test_a_fallback_clip_replays_to_the_same_bytes_and_a_changed_speed_to_new_ones(moved, copy_of):
    p = copy_of(moved)
    doc = json.loads((p / "handoff.json").read_text())
    for eid in ("shot-4", "cutaway-1", "transition-shot-3"):
        el = RE.find(doc, eid)
        assert el["regen"] and doc["recipes"][el["regen"]]["params"]["step"] == "move render" and HO.recipe_ok(doc["recipes"][el["regen"]])
        c = RE.regenerate(p, eid)["changes"][0]
        assert c["same_as_package"], eid
    s, e = doc["recipes"][RE.find(doc, "shot-4")["regen"]]["params"]["range"]
    with pytest.raises(RE.Refused, match="size, length, rate or place"):
        RE.regenerate(p, "shot-4", set_params={"range": [s, e - 3]})
    c = RE.regenerate(p, "shot-4", set_params={"edl.events.3.speed": 0.25})["changes"][0]
    assert c["recipe_changed"] and not c["same_as_package"] and c["bytes"] > 0
    with pytest.raises(RE.Refused, match="is native"):
        RE.regenerate(p, "shot-1")
    tampered = p / "media" / next(f.name for f in (p / "media").iterdir() if f.suffix == ".mov")
    tampered.write_bytes(tampered.read_bytes()[:-10] + b"0123456789")
    with pytest.raises(RE.Refused, match="sha256 differs"):
        RE.regenerate(p, "shot-4")


# ---------------------------------------------------------------- the swap, against a stand-in Premiere
PROJECT = "/Users/x/Claude code/luigi_b7_work/compare/luigi_b7_compare_1.prproj"


class FakePremiere:
    """Answers the swap's scripts from a model: sequences of clips, each playing a file; Replace Footage changes the
    file of every clip that plays it (as a project item does)."""

    def __init__(self, pkg: Path, active=PROJECT, opened=(PROJECT,), also=(), moves_other=False, replace_ok=True):
        root = str(pkg)
        self.active, self.opened, self.moves_other, self.replace_ok = active, list(opened), moves_other, replace_ok
        self.seqs = {"t_9x16": [{"kind": "video", "track": 3, "index": 0, "name": "title: Buy", "start": 60, "end": 81, "inPoint": 60, "outPoint": 81,
                                 "path": f"{root}/layers/t_titles_9x16_4444.mov"},
                                {"kind": "video", "track": 2, "index": 0, "name": "badge (rendered)", "start": 15, "end": 45, "inPoint": 0, "outPoint": 30,
                                 "path": f"{root}/layers/t_badge_9x16_4444.mov"},
                                {"kind": "video", "track": 0, "index": 0, "name": "first", "start": 0, "end": 45, "inPoint": 3, "outPoint": 48,
                                 "path": f"{root}/originals/one.mov"}],
                     "his_edit": [dict(c, name=c["name"]) for c in also]}
        self.sent: list[str] = []
        self.saved: list[str] = []
        self.ids: dict = {}
        self.last_old = self.last_new = None
        self.error_after_change = False  # Replace Footage changes the item, then the script reports an error and no path
        self.disable_other = False  # Replace Footage also switches another clip off (only reexport's read shows it)
        self.replaced = False
        self.wrong_path = False  # Replace Footage lands the item on a path other than the one asked for
        self.version = "27.0.1"

    def __call__(self, code, timeout=None):
        if code.startswith("if(!app.project||"):
            if not code.startswith(PR.guard_js(self.active or "")):
                self.sent.append("refused")
                raise B.BridgeError("LUIGI_NOT_THE_PROBE_PROJECT")
        name = next(n for m, n in (("changeMediaPath", "replace"), ("numSequences;q++", "snapshot"), ("app.project.save()", "save"),
                                    ("app.projects.numProjects", "open"), ("app.version", "app"), ("function markers(s)", "inspect"),
                                    ("media:mp,cs:cs", "items")) if m in code)
        self.sent.append(name)
        if name == "inspect":  # reexport's read: the same clips, with the fields it compares
            return {"sequences": [{"name": n.split("#")[0], "id": str(i), "w": 1080, "h": 1920, "markers": [], "vtracks": 5, "atracks": 4,
                                   "video": [dict(kind="video", track=c["track"], name=c["name"], start=c["start"], end=c["end"], media=c["path"],
                                                  disabled=self.disable_other and self.replaced and c["name"] == "first")
                                             for c in cs], "audio": []} for i, (n, cs) in enumerate(self.seqs.items())]}
        if name == "items":  # a project item keeps its node id when its media changes
            for c in (c for cs in self.seqs.values() for c in cs):
                self.ids.setdefault(c["path"], str(len(self.ids)))
            return {"items": [{"id": i, "media": m, "cs": None, "proxy": False} for m, i in self.ids.items()]}
        if name == "app":
            return {"version": self.version, "build": "7"}
        if name == "open":
            return {"active": self.active, "open": list(self.opened), "count": len(self.opened), "error": None}
        if name == "snapshot":
            return {"sequences": [{"index": i, "name": n.split("#")[0], "clips": [dict(c) for c in cs]} for i, (n, cs) in enumerate(self.seqs.items())], "error": None}
        if name == "replace":
            old, new = json.loads(code.split("var old=")[1].split(",nw=")[0]), json.loads(code.split(",nw=")[1].split(",hits=")[0])
            hits = [c for cs in self.seqs.values() for c in cs if c["path"] == old]
            back = old.endswith(".x") or (old, new) == (self.last_new, self.last_old)  # the swap putting the media back
            self.replaced = not back
            if not back:
                self.last_old, self.last_new = old, new
            if self.wrong_path and not back:
                new = new + ".x"
            if self.replace_ok:
                for c in hits:
                    c["path"] = new
                if old in self.ids:
                    self.ids[new] = self.ids.pop(old)
            if back:
                return {"found": 1 if hits else 0, "changed": True, "path": new, "error": None}
            if self.error_after_change:
                return {"found": 1, "changed": None, "path": None, "error": "getMediaPath failed"}
            if self.moves_other:
                self.seqs["t_9x16"][2]["start"] += 1
            return {"found": 1 if hits else 0, "changed": self.replace_ok, "path": new if self.replace_ok else old, "error": None}
        self.saved.append(self.active)
        return {"ok": True, "path": self.active}


@pytest.fixture
def revised(made, copy_of, monkeypatch):  # noqa: F811
    p = copy_of(made["pkg"])
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"new title") or out)
    rv = RE.regenerate(p, "title-1", set_params={"titles.0.text": "Shop"})
    monkeypatch.setattr(SW, "proven", lambda folder=None: True)
    monkeypatch.setattr(SW, "proven_for", lambda *a, **k: True)
    return p, Path(rv["dir"])


def test_the_swap_changes_only_that_elements_clips_and_saves_only_that_project(revised):
    p, rdir = revised
    f = FakePremiere(p)
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert r["ok"] and r["saved"] and f.saved == [PROJECT] and [s["step"] for s in r["steps"]] == ["read before", "replace media", "everything else untouched", "save"]
    assert f.seqs["t_9x16"][0]["path"] == str(rdir / "layers/t_titles_9x16_4444_r1.mov") and f.seqs["t_9x16"][1]["path"].endswith("t_badge_9x16_4444.mov")
    assert f.sent == ["app", "open", "snapshot", "inspect", "items", "replace", "snapshot", "inspect", "items", "save"]  # read first, every change guarded, never a close


def test_the_swap_is_refused_before_anything_changes(revised, monkeypatch):
    p, rdir = revised
    for kw, word in (({"active": "/Users/x/Documents/client.prproj", "opened": ("/Users/x/Documents/client.prproj",)}, "not .*luigi_b7_compare_1"),
                     ({"active": None, "opened": ()}, "active project is none"),
                     ({"also": [{"kind": "video", "track": 0, "index": 0, "name": "his", "start": 0, "end": 9, "inPoint": 0, "outPoint": 9,
                                 "path": f"{p}/layers/t_titles_9x16_4444.mov"}]}, "other clip")):
        f = FakePremiere(p, **kw)
        with pytest.raises(SW.Refused, match=word):
            SW.swap(p, rdir, project=PROJECT, send=f)
        assert "replace" not in f.sent and not f.saved
    monkeypatch.setattr(SW, "proven", lambda folder=None: False)
    f = FakePremiere(p)
    with pytest.raises(SW.Refused, match="Replace Footage") as e:
        SW.swap(p, rdir, project=PROJECT, send=f)
    assert f.sent == [] and "t_titles_9x16_4444_r1.mov" in str(e.value) and "title: Buy" in str(e.value)


@pytest.mark.parametrize("kw, step", [({"moves_other": True}, "everything else untouched"), ({"replace_ok": False}, "replace media")])
def test_a_swap_that_changed_more_or_nothing_is_left_unsaved(revised, kw, step):
    p, rdir = revised
    f = FakePremiere(p, **kw)
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert not r["ok"] and not r["saved"] and not f.saved and "save" not in f.sent and "left unsaved" in r["detail"]
    assert not next(s for s in r["steps"] if s["step"] == step)["ok"]
    if kw.get("moves_other"):  # the media went back, but the other clip that moved did not: said, not hidden
        assert r["reverted"] is False and f.seqs["t_9x16"][0]["path"].endswith("layers/t_titles_9x16_4444.mov") and "did not hold" in r["detail"]


def test_a_swap_that_landed_on_the_wrong_file_is_put_back(revised):
    p, rdir = revised
    f = FakePremiere(p)
    f.wrong_path = True
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert not r["ok"] and r["reverted"] is True and not f.saved and f.sent.count("replace") == 2
    assert f.seqs["t_9x16"][0]["path"] == f"{p}/layers/t_titles_9x16_4444.mov" and "put back" in r["detail"]


def test_the_swap_row_is_not_recorded_yet_so_the_cli_refuses_and_prints_the_steps(revised, monkeypatch, capsys):
    from luigi.export import cli

    p, _ = revised
    monkeypatch.undo()  # the shipped tables: bridge.clip.replace_media is not on any of them
    assert not SW.proven()
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"x") or out)
    monkeypatch.setattr(B, "jsx", lambda *a, **k: pytest.fail("nothing is sent to Premiere"))
    a = type("A", (), dict(package=str(p), element="title-1", aspect=None, set=["titles.0.text=\"Sale\""], input=[], cache=None, swap=True,
                           project=PROJECT, timeout=5))
    monkeypatch.setattr(B, "available", lambda: True)
    assert cli.cmd_regen(a) == 2
    out = capsys.readouterr().out
    assert "revision r2" in out and "a new clip (changed recipe)" in out and "swap refused" in out and "Replace Footage" in out


# ---------------------------------------------------------------- live
@pytest.mark.premiere
def test_live_regenerate_and_swap_a_motion_layer_and_a_title():
    """In the open Premiere, through the Luigi bridge (LUIGI_PREMIERE=1, Premiere open with no project open, and
    bridge.clip.replace_media recorded by a probe run). keyed-check's guards: it starts only with no project open,
    makes a guarded project of its own, never quits, never answers a dialog. The package is built under
    ~/Claude code/luigi_b7_work so its media stays online.
    LEFT BEHIND: luigi_b7_compare_<time>.prproj, open and saved (keyed-close closes it); the package and its revisions."""
    if os.environ.get("LUIGI_PREMIERE") != "1" or not B.available():
        pytest.skip("Premiere with the Luigi bridge: set LUIGI_PREMIERE=1 with Premiere open and no project open")
    if not SW.proven():
        pytest.skip(f"{SW.ROW} is not on a recorded table yet: run the probe first")
    from test_b7_manifest import clip, speechy, words

    from luigi.edit import run
    from luigi.export.adobe import livecheck as LC

    base = Path.home() / "Claude code" / "luigi_b7_work"
    d = base / "regen_pkg" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    src = d / "src"
    src.mkdir(parents=True)
    a = clip(src / "one.mp4", 3.0, colour=(150, 110, 90), sound=speechy(3.0, [(0.2, 1.4)]))
    b = clip(src / "two.mp4", 3.0, colour=(70, 120, 90), sound=speechy(3.0, [(0.3, 1.2)]))
    m = clip(src / "badge.mp4", 1.0, colour=(200, 200, 40))
    m2 = clip(src / "badge2.mp4", 1.0, colour=(40, 200, 200))
    (d / "edl.json").write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"}, {"clip": "v2", "in": 0.2, "out": 1.4, "label": "second"}],
                                            "cutaways": []}))
    (d / "tr.json").write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3), ("second", 1.6, 2.4)])}))
    r = run("deliver", {"edl": d / "edl.json", "v1": a, "v2": b, "transcript": d / "tr.json", "m1": m},
            {"name": "t", "aspects": ["9:16"], "type": {"titles": [{"text": "Buy", "start": 2.0, "end": 2.7}]}, "motion": [{"slot": "m1", "at": 0.5, "label": "badge"}],
             "package": {"titles": "rendered"}},  # a rendered title: a template title is changed in Essential Graphics, and regen refuses it
            cache_root=d / "cache")
    rep = LC.regen_swap(Path(r.files["package"]), base / "compare", [("motion-badge", {"inputs": {"m1": str(m2)}}), ("title-1", {"set_params": {"titles.0.text": "Shop"}})])
    assert rep["ok"] and rep["saved"], rep["steps"]


def test_a_same_named_file_from_another_package_is_neither_matched_nor_changed(revised):
    p, rdir = revised
    elsewhere = {"kind": "video", "track": 0, "index": 0, "name": "title: Buy", "start": 0, "end": 9, "inPoint": 0, "outPoint": 9,
                 "path": "/Users/x/old_ads/pkg/layers/t_titles_9x16_4444.mov"}
    f = FakePremiere(p, also=[elsewhere])
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert r["ok"] and f.seqs["his_edit"][0]["path"] == elsewhere["path"] and f.seqs["t_9x16"][0]["path"].endswith("_r1.mov")


def test_the_swap_trusts_no_revision_it_cannot_check(revised):
    p, rdir = revised
    rec = json.loads((rdir / "revision.json").read_text())
    good = json.dumps(rec)
    for change, word in ((lambda r: r["changes"][0].update(file="../../../../../../etc/hosts"), "leaves the package|not a file inside"),
                         (lambda r: r["changes"][0].update(file="/etc/hosts"), "not a path inside"),
                         (lambda r: r["changes"][0].update(sha256="0" * 64), "size or sha256 differs"),
                         (lambda r: r.update(package_id="other_r1_x"), "not made from this package")):
        r = json.loads(good)
        change(r)
        (rdir / "revision.json").write_text(json.dumps(r))
        f = FakePremiere(p)
        with pytest.raises(SW.Refused, match=word):
            SW.swap(p, rdir, project=PROJECT, send=f)
        assert f.sent == []
    (rdir / "revision.json").write_text(good)
    (p / "handoff.json").write_text((p / "handoff.json").read_text() + " ")
    with pytest.raises(SW.Refused, match="handoff.json changed"):
        SW.swap(p, rdir, project=PROJECT, send=FakePremiere(p))
    with pytest.raises(SW.Refused, match="not a revision folder"):
        SW.swap(p, p / "layers", project=PROJECT, send=FakePremiere(p))


def test_the_swap_needs_the_row_for_this_premiere_version(revised, monkeypatch):
    from luigi.export.adobe import capability as CAPS

    p, rdir = revised
    monkeypatch.undo()
    table = {"app": "premiere", "version": "27.0.1", "build": "7", "os": SW.os_name(), "operations": {SW.ROW: {"status": "pass"}}}
    monkeypatch.setattr(CAPS, "all_tables", lambda folder=None: [table])
    f = FakePremiere(p)
    f.version = "26.0"
    with pytest.raises(SW.Refused, match="not recorded for this Premiere") as e:
        SW.swap(p, rdir, project=PROJECT, send=f)
    assert f.sent == ["app"] and "Replace Footage" in str(e.value)
    assert SW.swap(p, rdir, project=PROJECT, send=FakePremiere(p))["ok"]


def test_the_swap_refuses_when_luigis_sequence_name_repeats(revised):
    p, rdir = revised
    f = FakePremiere(p)
    f.seqs["t_9x16#2"] = [dict(c) for c in f.seqs["t_9x16"]]
    with pytest.raises(SW.Refused, match="more than one sequence named"):
        SW.swap(p, rdir, project=PROJECT, send=f)
    assert "replace" not in f.sent


def test_an_element_can_be_swapped_again_from_a_later_revision(revised, monkeypatch):
    p, r1 = revised
    f = FakePremiere(p)
    assert SW.swap(p, r1, project=PROJECT, send=f)["ok"]
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"newer title") or out)
    r2 = Path(RE.regenerate(p, "title-1", set_params={"titles.0.text": "Sale"})["dir"])
    r = SW.swap(p, r2, project=PROJECT, send=f)
    assert r["ok"] and f.seqs["t_9x16"][0]["path"] == str(r2 / "layers/t_titles_9x16_4444_r2.mov")


def test_regen_keeps_outputs_and_inputs_inside_their_folders(made, copy_of, monkeypatch, tmp_path):  # noqa: F811
    p = copy_of(made["pkg"])
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"x") or out)
    doc = json.loads((p / "handoff.json").read_text())
    key = RE.find(doc, "title-1")["regen"]
    for bad in ("../../escaped.mov", "/tmp/escaped.mov", "C:\\escaped.mov", "layers/../../escaped.mov"):
        d = json.loads((p / "handoff.json").read_text())
        r = d["recipes"][key]
        d["recipes"][key] = HO.recipe(**{k: r[k] for k in ("capability", "version", "params", "inputs", "replay", "frames", "size")}, output=bad)
        (p / "handoff.json").write_text(json.dumps(d))
        with pytest.raises(RE.Refused, match="inside the package|leaves the package"):
            RE.regenerate(p, "title-1")
    assert not list(p.parent.rglob("escaped.mov")) and not (tmp_path / "escaped.mov").exists()
    sib = p.parent / (p.name + "2")
    sib.mkdir()
    (sib / "x.mov").write_bytes(b"x")
    with pytest.raises(RE.Refused, match="outside the package"):
        RE._input_file(p, "s", {"file": f"../{sib.name}/x.mov", "in_package": True})
    with pytest.raises(RE.Refused, match="--input s="):
        RE._input_file(p, "s", {"file": str(sib / "x.mov"), "in_package": False})
    with pytest.raises(RE.Refused, match="--input s="):
        RE._input_file(p, "s", {"file": f"../{sib.name}/x.mov"})


MOVE = {"capability": "deliver", "params": {"step": "move render", "range": [0, 9], "size": [1080, 1920], "fps": 30,
                                             "edl": {"frames": 90, "events": [{"tl_f": 0, "dur_f": 9, "speed": 0.5}]}}}


@pytest.mark.parametrize("kind, path", [("move", "range"), ("move", "size.0"), ("move", "edl.events.0.dur_f"), ("move", "edl"), ("move", "edl.frames"),
                                        ("type", "titles.0.start"), ("type", "fps"), ("type", "titles")])
def test_regen_refuses_a_change_to_size_length_rate_or_place(kind, path):
    r = _doc(**MOVE)["recipes"]["layer:layers/x.mov"] if kind == "move" else _doc(params={"titles": [{"text": "Buy", "start": 1.0, "end": 2.0}], "fps": 30})["recipes"]["layer:layers/x.mov"]
    with pytest.raises(RE.Refused, match="size, length, rate or place"):
        RE.changed_recipe(r, {path: 1}, {})


def test_locks_are_by_path_so_a_titles_font_size_and_a_shots_speed_may_change():
    r = _doc(params={"titles": [{"text": "Buy", "start": 1.0, "end": 2.0, "size": 60}], "fps": 30})["recipes"]["layer:layers/x.mov"]
    assert RE.changed_recipe(r, {"titles.0.size": 80}, {})[1]
    assert RE.changed_recipe(_doc(**MOVE)["recipes"]["layer:layers/x.mov"], {"edl.events.0.speed": 0.25}, {})[1]


def test_the_cli_says_a_failed_render_plainly(made, copy_of, monkeypatch, capsys):  # noqa: F811
    from luigi.edit.contract import CapabilityError
    from luigi.export import cli

    p = copy_of(made["pkg"])
    monkeypatch.setattr(RE, "replay", lambda *a, **k: (_ for _ in ()).throw(CapabilityError("type: font missing")))
    a = type("A", (), dict(package=str(p), element="title-1", aspect=None, set=[], input=[], cache=None, swap=False, project=None, timeout=5))
    assert cli.cmd_regen(a) == 2
    out = capsys.readouterr().out
    assert "failed: CapabilityError: type: font missing" in out and "Traceback" not in out and not RE.revisions_dir(p).joinpath("r1").exists()


def test_reexports_check_catches_what_the_clip_read_does_not(revised):
    """B7.6's before and after check is part of the swap: a clip switched off by the change is a failed check, and the
    media goes back."""
    p, rdir = revised
    f = FakePremiere(p)
    f.disable_other = True
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert not r["ok"] and not f.saved and "reexport's check" in next(s for s in r["steps"] if s["step"] == "everything else untouched")["detail"]


def test_regen_refuses_a_title_that_plays_as_its_template(made, copy_of, monkeypatch):  # noqa: F811
    """B7.2 (PR 5): a title placed as its Motion Graphics template is changed in Essential Graphics. Its template
    element, its rendered reference and a --set on its words are all refused."""
    p = copy_of(made["pkg"])
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"x") or out)
    doc = json.loads((p / "handoff.json").read_text())
    t1 = RE.find(doc, "title-1")
    t1["template_element"] = "title-1-template"
    doc["elements"].append({"id": "title-1-template", "kind": "title_template", "aspect": t1["aspect"], "mode": "template", "regen": None})
    doc["elements"].append(dict(t1, id="title-2", template_element=None, definition={"text": "Later", "start": 2.8, "end": 3.0}))
    (p / "handoff.json").write_text(json.dumps(doc))
    for eid, word in (("title-1-template", "is a template"), ("title-1", "is a title template")):
        with pytest.raises(RE.Refused, match=word):
            RE.regenerate(p, eid)
    with pytest.raises(RE.Refused, match="Motion Graphics template"):
        RE.regenerate(p, "title-2", set_params={"titles.0.text": "Shop"})
    assert RE.regenerate(p, "title-2")["changes"][0]["file"]  # a rendered title beside it is still regenerated


@pytest.mark.parametrize("answer", [None, "garbled", {"version": None, "build": "7"}, {"version": "", "build": "7"}, B.BridgeError("EvalScript error.")])
def test_the_swap_refuses_when_premieres_version_cannot_be_read(revised, monkeypatch, answer):
    from luigi.export.adobe import capability as CAPS

    p, rdir = revised
    monkeypatch.undo()
    monkeypatch.setattr(CAPS, "all_tables", lambda folder=None: [{"app": "premiere", "version": "27.0.1", "build": "7", "os": SW.os_name(),
                                                                  "operations": {SW.ROW: {"status": "pass"}}}])
    f = FakePremiere(p)
    real = f.__call__

    def send(code, timeout=None):
        if "app.version" in code:
            f.sent.append("app")
            if isinstance(answer, Exception):
                raise answer
            return answer
        return real(code)
    with pytest.raises(SW.Refused, match="version"):
        SW.swap(p, rdir, project=PROJECT, send=send)
    assert f.sent == ["app"] and not f.saved
    assert not SW.proven_for(None, "7", SW.os_name()) and not SW.proven_for("27.0.1", None, SW.os_name()) and SW.proven_for("27.0.1", "7", SW.os_name())


def test_a_put_back_follows_what_the_clips_play_when_the_script_says_nothing(revised):
    p, rdir = revised
    f = FakePremiere(p)
    f.error_after_change = True
    r = SW.swap(p, rdir, project=PROJECT, send=f)
    assert not r["ok"] and r["reverted"] is True and f.sent.count("replace") == 2 and not f.saved
    assert f.seqs["t_9x16"][0]["path"] == f"{p}/layers/t_titles_9x16_4444.mov"


def test_an_element_can_be_swapped_back_to_an_earlier_revision(revised, monkeypatch):
    p, r1 = revised
    f = FakePremiere(p)
    assert SW.swap(p, r1, project=PROJECT, send=f)["ok"]
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(b"newer title") or out)
    r2 = Path(RE.regenerate(p, "title-1", set_params={"titles.0.text": "Sale"})["dir"])
    assert SW.swap(p, r2, project=PROJECT, send=f)["ok"]
    assert SW.swap(p, r1, project=PROJECT, send=f)["ok"] and f.seqs["t_9x16"][0]["path"] == str(r1 / "layers/t_titles_9x16_4444_r1.mov")


def test_a_hand_edited_revision_is_not_built_on_and_a_broken_one_of_another_element_is_skipped(made, copy_of, monkeypatch):  # noqa: F811
    p = copy_of(made["pkg"])
    monkeypatch.setattr(RE, "replay", lambda pkg, r, out, cache, where=None: out.write_bytes(json.dumps(r["params"], sort_keys=True).encode()) or out)
    r1 = Path(RE.regenerate(p, "title-1", set_params={"titles.0.text": "Shop"})["dir"])
    r2 = Path(RE.regenerate(p, "cap-1")["dir"])
    (r2 / RE.read_revision(r2, json.loads((p / "handoff.json").read_text()))["changes"][0]["file"]).write_bytes(b"broken")
    c = RE.regenerate(p, "title-1")["changes"][0]  # r2 (another element, broken) is skipped; r1 is built on
    assert c["recipe"]["params"]["titles"][0]["text"] == "Shop"
    rec = json.loads((r1 / "revision.json").read_text())
    old = rec["changes"][0]["recipe"]
    rec["changes"][0]["recipe"] = HO.recipe(**{k: old[k] for k in ("capability", "version", "inputs", "output", "replay", "frames", "size")},
                                            params=dict(old["params"], fps=60))  # rehashed by hand: a locked value changed
    (r1 / "revision.json").write_text(json.dumps(rec))
    shutil.rmtree(Path(c and RE.revisions_dir(p) / "r3"))
    with pytest.raises(RE.Refused, match="cannot be built on: it changes a locked parameter"):
        RE.regenerate(p, "title-1")
    assert RE.regenerate(p, "title-1", from_package=True)["changes"][0]["recipe"]["params"]["fps"] != 60
