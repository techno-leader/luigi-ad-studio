"""B7.1: the tested-capabilities table and the capability probe. Everything here runs without Premiere: the table's
rules (exact key, fail closed, merge), the XML fixtures the probe imports, the text forms, and the probe's run against
a stand-in for the bridge: what it refuses to start on, what it does when Premiere stops answering, when someone
switches project, when a close does nothing. The live run is `luigi premiere probe`, and the test marked `premiere`
at the end, which needs LUIGI_PREMIERE=1 and Premiere open with no project open."""
import gzip
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from luigi.export import cli
from luigi.export import fcp7 as X
from luigi.export.adobe import bridge as B
from luigi.export.adobe import capability as C
from luigi.export.adobe import jsx as J
from luigi.export.adobe import mapping as MAP
from luigi.export.adobe import premiere as P
from luigi.export.adobe import probe as PR
from luigi.export.adobe import prproj as PJ
from luigi.export.adobe import stereo as ST

T = PR.TICK
SRC_IN = PR.SRC_IN
KEY = {"app": "premiere", "version": "27.0.1", "build": "7", "os": "mac"}
SHA_A, SHA_B = "a" * 64, "b" * 64


# ---------------------------------------------------------------- the table
@pytest.fixture
def tdir(tmp_path):
    """A folder with nothing else in it (conftest puts a file of its own in tmp_path)."""
    d = tmp_path / "tables"
    d.mkdir()
    return d

def _doc(ops=None, version="27.0.1", build="7", template=None, **kw):
    return C.record("premiere", version, build, {k: {"status": v, "detail": "x"} for k, v in (ops or {}).items()}, os="mac", template=template, **kw)


def test_only_a_recorded_pass_for_the_exact_key_counts(tdir):
    C.save(_doc({"xml.import": "pass", "xml.speed": "fail", "keyframes.opacity": "error", "aecomp.import": "not_run", "caption.track.create": "unverified"}), tdir)
    assert C.tested("xml.import", **KEY, folder=tdir)
    for op in ("xml.speed", "keyframes.opacity", "aecomp.import", "caption.track.create", "xml.keyframes.scale", "caption.text.edit"):
        assert not C.tested(op, **KEY, folder=tdir)
    for other in ({"version": "27.0.0"}, {"version": "27.0.2"}, {"build": "8"}, {"build": None}, {"os": "win"}, {"app": "aftereffects"}):
        assert not C.tested("xml.import", **{**KEY, **other}, folder=tdir), other
    assert C.untested(["xml.import", "xml.speed"], **KEY, folder=tdir) == ["xml.speed"]
    with pytest.raises(ValueError):
        C.tested("mogrt.fly", **KEY, folder=tdir)


def test_no_file_means_nothing_is_tested(tdir):
    assert C.load("premiere", "27.0.1", "7", "mac", tdir) is None and C.all_tables(tdir) == [] and C.invalid_tables(tdir) == []
    assert not C.tested("xml.import", **KEY, folder=tdir)


def test_a_renamed_copy_does_not_make_another_version_tested(tdir):
    p = C.save(_doc({"xml.import": "pass"}), tdir)
    shutil.copy(p, tdir / C.file_name("premiere", "27.0.2", "7", "mac"))
    shutil.copy(p, tdir / C.file_name("premiere", "27.0.1", "9", "mac"))
    assert C.tested("xml.import", **KEY, folder=tdir)
    assert not C.tested("xml.import", **{**KEY, "version": "27.0.2"}, folder=tdir) and not C.tested("xml.import", **{**KEY, "build": "9"}, folder=tdir)
    assert len(C.all_tables(tdir)) == 1 and len(C.invalid_tables(tdir)) == 2 and "named for another" in C.invalid_tables(tdir)[0][1][0]


def test_two_versions_that_share_a_file_name_never_share_a_table(tdir):
    a, b = "27.0.1 (Beta)", "27.0.1_Beta_"
    assert C.file_name("premiere", a, "7", "mac") == C.file_name("premiere", b, "7", "mac")
    C.save(_doc({"xml.import": "pass"}, version=a), tdir)
    assert C.tested("xml.import", **{**KEY, "version": a}, folder=tdir) and not C.tested("xml.import", **{**KEY, "version": b}, folder=tdir)
    with pytest.raises(ValueError, match="holds premiere 27.0.1 \\(Beta\\)"):
        C.save(_doc({"xml.import": "fail"}, version=b), tdir)
    assert C.tested("xml.import", **{**KEY, "version": a}, folder=tdir)  # the first table is untouched
    assert C.file_name("premiere", "27.0.1", "7", "mac") != C.file_name("premiere", "27.0.1", None, "mac")  # the build is in the key


@pytest.mark.parametrize("text", ['{"schema": "luigi.adobe.capabilities/2", "app": "prem', "[]", "null", '"x"',
                                  json.dumps({**_doc({"xml.import": "pass"}), "operations": ["xml.import"]}),
                                  json.dumps({**_doc({"xml.import": "pass"}), "templates": []}),
                                  json.dumps({**_doc({"xml.import": "pass"}), "operations": {"xml.import": "pass"}}),
                                  json.dumps({**_doc({"xml.import": "pass"}), "version": None})])
def test_a_corrupt_table_fails_closed_and_never_raises(tdir, text, capsys, monkeypatch):
    (tdir / C.file_name("premiere", "27.0.1", "7", "mac")).write_text(text, encoding="utf-8")
    assert not C.tested("xml.import", **KEY, folder=tdir) and C.load("premiere", "27.0.1", "7", "mac", tdir) is None
    assert C.all_tables(tdir) == [] and len(C.invalid_tables(tdir)) == 1
    with pytest.raises(ValueError, match="not a valid table"):
        C.save(_doc({"xml.import": "pass"}), tdir)  # a broken file is not silently replaced either
    monkeypatch.setattr(C, "DIR", tdir)
    assert cli.cmd_capabilities(SimpleNamespace()) == 1
    out = capsys.readouterr().out
    assert "not believed" in out and "Nothing in it counts as tested" in out


def test_a_table_cannot_claim_what_it_did_not_probe_or_an_unknown_version(tdir):
    d = _doc({"xml.import": "pass"})
    assert d["operations"]["caption.text.edit"] == {"status": "not_available", "detail": C.NOT_AVAILABLE["caption.text.edit"], "source": "reference"}
    assert C.check(d) == []
    d["operations"]["caption.text.edit"]["status"] = "pass"  # typed by hand: a pass with no probe behind it
    assert any("must come from a probe" in p for p in C.check(d))
    with pytest.raises(ValueError):
        C.save(d, tdir)
    for v in (None, "", "None", "undefined"):
        with pytest.raises(ValueError, match="did not report its version"):
            _doc({"xml.import": "pass"}, version=v)
    assert not list(tdir.iterdir())
    with pytest.raises(ValueError):
        C.record("premiere", "27.0.1", None, {"xml.import": {"status": "probably"}})
    with pytest.raises(ValueError):
        C.record("premiere", "27.0.1", None, {"made.up": {"status": "pass"}})
    with pytest.raises(ValueError, match="sha256"):
        _doc({"mogrt.place": "pass"})  # a template row with no template to key it by


def test_a_stopped_run_is_not_recorded_and_not_run_never_replaces_an_observation(tdir):
    C.save(_doc({"xml.import": "pass", "xml.speed": "pass", "keyframes.opacity": "fail"}), tdir)
    with pytest.raises(ValueError, match="did not finish"):
        C.save(_doc({"xml.import": "not_run"}, stopped="mogrt.place"), tdir)
    C.save(_doc({"xml.import": "not_run", "xml.speed": "fail", "keyframes.opacity": "not_run", "xml.transition.dissolve": "not_run"}), tdir)
    ops = C.load("premiere", "27.0.1", "7", "mac", tdir)["operations"]
    assert ops["xml.import"]["status"] == "pass"            # not run this time: what was seen stays
    assert ops["xml.speed"]["status"] == "fail"             # seen to fail this time: the pass is gone
    assert ops["keyframes.opacity"]["status"] == "fail" and ops["xml.transition.dissolve"]["status"] == "not_run"
    assert C.tested("xml.import", **KEY, folder=tdir) and not C.tested("xml.speed", **KEY, folder=tdir)


def _at(doc, when):
    """The same run, seen at another time."""
    d = json.loads(json.dumps(doc).replace(doc["probed_at"], when))
    assert d["probed_at"] == when
    return d


def test_an_old_pass_does_not_outlive_a_newer_failure_underneath_it(tdir):
    t = {"sha256": SHA_A, "name": "Basic Title.mogrt"}
    first = _at(_doc({"project.new_save_reopen": "pass", "xml.import": "pass", "xml.speed": "pass", "id.clip_name": "pass", "keyframes.opacity": "fail",
                      "caption.track.create": "unverified", "mogrt.place": "pass", "mogrt.text.write": "pass"}, template=t), "2026-11-11T10:00:00+05:30")
    C.save(first, tdir)
    assert all(r.get("probed_at") == "2026-11-11T10:00:00+05:30" for r in first["operations"].values() if r["source"] == "probe")
    later = _at(_doc({"project.new_save_reopen": "pass", "xml.import": "fail", "xml.speed": "not_run", "id.clip_name": "not_run", "keyframes.opacity": "not_run",
                      "caption.track.create": "not_run"}), "2026-11-12T10:00:00+05:30")
    C.save(later, tdir)
    d = C.load("premiere", "27.0.1", "7", "mac", tdir)
    o = d["operations"]
    assert o["xml.import"]["status"] == "fail" and o["project.new_save_reopen"]["status"] == "pass"
    for op in ("xml.speed", "id.clip_name", "caption.track.create"):
        assert o[op]["status"] == "not_run" and o[op]["detail"].startswith("stale: was ") and "xml.import" in o[op]["detail"], o[op]
        assert not C.tested(op, **KEY, folder=tdir)
    assert o["keyframes.opacity"]["status"] == "fail" and o["keyframes.opacity"]["probed_at"].startswith("2026-11-11")  # a failure is not made stale
    tr = d["templates"][SHA_A]["operations"]
    assert tr["mogrt.place"]["status"] == tr["mogrt.text.write"]["status"] == "not_run" and not C.tested("mogrt.text.write", **KEY, template=SHA_A, folder=tdir)
    assert C.check(d) == []
    again = _at(_doc({"project.new_save_reopen": "pass", "xml.import": "pass", "xml.speed": "pass"}), "2026-11-13T10:00:00+05:30")
    C.save(again, tdir)
    assert C.tested("xml.speed", **KEY, folder=tdir) and not C.tested("id.clip_name", **KEY, folder=tdir)  # only what was seen again comes back


def test_a_failed_template_placement_makes_that_templates_older_rows_stale_only(tdir):
    a, b = {"sha256": SHA_A, "name": "a.mogrt"}, {"sha256": SHA_B, "name": "b.mogrt"}
    for t in (a, b):
        C.save(_at(_doc({"xml.import": "pass", "mogrt.place": "pass", "mogrt.text.write": "pass"}, template=t), "2026-11-11T10:00:00+05:30"), tdir)
    C.save(_at(_doc({"xml.import": "pass", "mogrt.place": "fail", "mogrt.text.write": "not_run"}, template=a), "2026-11-12T10:00:00+05:30"), tdir)
    assert not C.tested("mogrt.text.write", **KEY, template=SHA_A, folder=tdir) and C.tested("mogrt.text.write", **KEY, template=SHA_B, folder=tdir)
    assert C.requires("project.new_save_reopen") == [] and C.requires("mogrt.text.survives_reopen") == ["xml.import", "mogrt.place", "mogrt.params.list", "mogrt.text.read", "mogrt.text.write", "project.new_save_reopen"]
    assert set(C.requires("id.node_id")) == {"xml.import", "project.new_save_reopen"} and all(set(C.requires(op)) <= set(C.OPERATIONS) for op in C.OPERATIONS)


@pytest.mark.parametrize("drop", ["build", "bridge", "os", "app", "probed_at", "operations", "schema"])
@pytest.mark.parametrize("name", ["right", "other.json"])
def test_a_table_with_a_field_missing_is_not_believed_and_nothing_raises(tdir, drop, name, monkeypatch, capsys):
    d = _doc({"xml.import": "pass"})
    del d[drop]
    (tdir / (C.file_name("premiere", "27.0.1", "7", "mac") if name == "right" else name)).write_text(json.dumps(d), encoding="utf-8")
    assert not C.tested("xml.import", **KEY, folder=tdir) and C.all_tables(tdir) == [] and len(C.invalid_tables(tdir)) == 1
    assert isinstance(C.table(d), str)  # even handed straight to the printer
    monkeypatch.setattr(C, "DIR", tdir)
    assert cli.cmd_capabilities(SimpleNamespace()) == 1 and "not believed" in capsys.readouterr().out
    row = _doc({"xml.import": "pass"})
    del row["operations"]["xml.import"]["probed_at"]
    assert any("no probed_at" in x for x in C.check(row))


def test_a_later_failed_first_write_makes_the_second_write_stale(tdir):
    t = {"sha256": SHA_A, "name": "a.mogrt"}
    ok = {"xml.import": "pass", "mogrt.place": "pass", "mogrt.params.list": "pass", "mogrt.text.read": "pass", "mogrt.text.write": "pass", "mogrt.text.write_twice": "pass",
          "mogrt.text.write_unicode": "pass", "mogrt.text.survives_reopen": "pass", "mogrt.param.number.write": "pass"}
    C.save(_at(_doc(ok, template=t), "2026-11-11T10:00:00+05:30"), tdir)
    C.save(_at(_doc({**ok, "mogrt.text.write": "fail", "mogrt.text.write_twice": "not_run", "mogrt.text.write_unicode": "not_run", "mogrt.text.survives_reopen": "not_run"}, template=t),
               "2026-11-12T10:00:00+05:30"), tdir)
    for op in ("mogrt.text.write", "mogrt.text.write_twice", "mogrt.text.write_unicode", "mogrt.text.survives_reopen"):
        assert not C.tested(op, **KEY, template=SHA_A, folder=tdir), op
    assert C.tested("mogrt.param.number.write", **KEY, template=SHA_A, folder=tdir) and C.tested("mogrt.text.read", **KEY, template=SHA_A, folder=tdir)


def test_a_row_time_without_a_zone_does_not_break_the_record(tdir):
    C.save(_at(_doc({"xml.import": "pass", "xml.speed": "pass"}), "2026-11-11T10:00:00"), tdir)          # no zone, as a hand-fixed or older file might have
    C.save(_at(_doc({"xml.import": "fail", "xml.speed": "not_run"}), "2026-11-12T10:00:00+05:30"), tdir)  # compared without a TypeError
    assert not C.tested("xml.speed", **KEY, folder=tdir)
    C.save(_at(_doc({"xml.import": "pass", "xml.speed": "pass"}), "2026-11-13T10:00:00"), tdir)
    assert C.tested("xml.speed", **KEY, folder=tdir)


def test_the_table_printer_takes_anything():
    d = _doc({"xml.import": "pass"}, template={"sha256": SHA_A, "name": "a"}) | {}
    d["operations"]["xml.speed"] = "pass"
    d["operations"]["xml.import"] = None
    d["templates"] = {SHA_A: "x", 5: {"operations": ["a"]}}
    assert "not a row" in C.table(d)
    for bad in ({"operations": [], "templates": []}, {"operations": "x", "templates": "y"}, {}):
        assert isinstance(C.table(bad), str)


def test_template_rows_are_kept_per_template_and_a_second_template_fills_in(tdir):
    C.save(_doc({"xml.import": "pass", "mogrt.place": "pass", "mogrt.text.write": "pass", "mogrt.param.colour.write": "not_run"}, template={"sha256": SHA_A, "name": "Basic Title.mogrt"}), tdir)
    C.save(_doc({"xml.import": "not_run", "mogrt.place": "pass", "mogrt.text.write": "fail", "mogrt.param.colour.write": "pass"}, template={"sha256": SHA_B, "name": "luigi_cta.mogrt"}), tdir)
    d = C.load("premiere", "27.0.1", "7", "mac", tdir)
    assert set(d["templates"]) == {SHA_A, SHA_B} and "mogrt.place" not in d["operations"] and d["operations"]["xml.import"]["status"] == "pass"
    assert C.tested("mogrt.text.write", **KEY, template=SHA_A, folder=tdir) and not C.tested("mogrt.text.write", **KEY, template=SHA_B, folder=tdir)
    assert C.tested("mogrt.param.colour.write", **KEY, template=SHA_B, folder=tdir) and not C.tested("mogrt.param.colour.write", **KEY, template=SHA_A, folder=tdir)
    assert not C.tested("mogrt.text.write", **KEY, folder=tdir) and not C.tested("mogrt.text.write", **KEY, template="c" * 64, folder=tdir)  # no template, no claim
    t = C.table(d)
    assert "Template Basic Title.mogrt (sha256 aaaaaaaaaaaa)" in t and "Template luigi_cta.mogrt" in t


def test_table_text_and_names():
    t = C.table(_doc({"xml.import": "pass", "xml.speed": "not_run", "caption.track.create": "unverified"}))
    assert "Premiere 27.0.1 (build 7) on mac" in t and "`xml.import`) | pass |" in t and "| not run |" in t and "not available" in t and "| unverified |" in t
    assert "STOPPED: x" in C.table(_doc({}, stopped="x")) and "build not reported" in C.table(_doc({}, build=None))
    assert "—" not in t + json.dumps(C.OPERATIONS, ensure_ascii=False) + json.dumps(C.NOT_AVAILABLE, ensure_ascii=False)
    assert set(C.NOT_AVAILABLE) <= set(C.OPERATIONS) and C.luigi_version()


def test_repo_tables_are_well_formed_and_carry_nothing_of_the_machine_that_made_them():
    assert C.invalid_tables() == []
    for p in C.DIR.glob("*.json"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"/Users/|/home/|[A-Za-z]:\\\\Users|~/", text) and Path.home().name not in text, p.name
        d = json.loads(text)
        assert d["probe_commit"] and all(not C._has_local(n) for n in d["notes"])


def test_a_recorded_table_drops_local_paths_and_user_names(tdir, monkeypatch):
    home = "/Users/somebody"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path(home)))
    d = _doc({"xml.import": "pass", "xml.speed": "fail"}, notes=[f"scratch project: {home}/Claude code/luigi_b7_work/probe/luigi_probe_1.prproj", "no template at ~/x/y.mogrt",
                                                               "made by somebody", r"at C:\Users\other\work\a.prproj", "at /home/elsewhere/p.prproj",
                                                               "Premiere did not answer within 90 s at mogrt.place", "the active project changed"])
    d["operations"]["xml.speed"]["detail"] = f"newProject returned {{'path': '{home}/Claude code/luigi_w/a b.prproj'}}; speed 0.5/0.25, ratio 1/2"
    d["operations"]["xml.import"]["detail"] = "1080x1920, video [('probe a', 0, 90)], offline none"
    assert C.public(d)["notes"] == ["Premiere did not answer within 90 s at mogrt.place", "the active project changed"] and d["notes"][0].startswith("scratch project: /Users")  # the run's own copy is untouched
    text = C.save(d, tdir).read_text(encoding="utf-8")
    assert "/Users" not in text and "somebody" not in text and "/home" not in text and "Users" not in text and "Claude code" not in text
    o = json.loads(text)["operations"]
    assert o["xml.import"]["detail"] == "1080x1920, video [('probe a', 0, 90)], offline none"  # an ordinary detail is not rewritten
    assert "0.5/0.25, ratio 1/2" in o["xml.speed"]["detail"] and "b.prproj" in o["xml.speed"]["detail"] and C.check(json.loads(text)) == []
    again = _doc({"xml.import": "pass"}, notes=[f"scratch project: {home}/x/y.prproj"])
    assert "somebody" not in C.save(again, tdir).read_text(encoding="utf-8")  # the merge path too


def test_only_free_text_is_scrubbed_and_an_invalid_result_is_never_written(tdir, monkeypatch):
    import getpass
    for name in ("mac", "pass", "probe", "premiere"):  # a user whose name is also a word the table is built from
        monkeypatch.setattr(Path, "home", classmethod(lambda cls, name=name: Path("/Users") / name))
        monkeypatch.setattr(getpass, "getuser", lambda name=name: name)
        d = _doc({"xml.import": "pass", "xml.speed": "fail"}, notes=[f"made by {name}", "nothing local here"])
        d["operations"]["xml.speed"]["detail"] = f"seen by {name}, not by {name}s"
        out = json.loads(C.save(d, tdir / name).read_text(encoding="utf-8"))
        assert (out["os"], out["app"], out["operations"]["xml.import"]["status"], out["operations"]["xml.import"]["source"]) == ("mac", "premiere", "pass", "probe")
        assert out["operations"]["xml.speed"]["detail"] == f"seen by <user>, not by {name}s" and C.check(out) == [] and C.tested("xml.import", **KEY, folder=tdir / name)
        assert out["notes"] == ["nothing local here"]
    d = _doc({"xml.import": "pass"}, template=None)
    d["operations"]["xml.import"]["control"] = "/Users/x/y/z.mogrt"  # a path where no free text is expected: not rewritten, and not written
    with pytest.raises(ValueError, match="a local path is still in the table"):
        C.save(d, tdir / "leak")
    assert not (tdir / "leak").exists() or not list((tdir / "leak").iterdir())
    k = _doc({"xml.import": "pass"})
    k["operations"]["xml.import"]["extra"] = {"/Users/x/y/z": 1}  # in a key
    assert C.leaks(k) and not C.leaks(_doc({"xml.import": "pass"}))


def test_path_shapes():
    for t, want in ((r"at \\server\share\job\a.prproj", "at <path>/a.prproj"), ("see file://localhost/Users/x/y/a.prproj", "see <path>/a.prproj"),
                    (r"at \\?\C:\Users\x\a.prproj", "at <path>/a.prproj"), (r"at \\?\UNC\srv\share\a.prproj", "at <path>/a.prproj"),
                    ("x='/a b/c d/e.mogrt'; more", "x='<path>/e.mogrt'; more"), ("at ~/x/y.mogrt", "at <path>/y.mogrt"), (r"C:\work\a.prproj", "<path>/a.prproj")):
        assert C._has_path(t) and C._scrub(t) == want, (t, C._scrub(t))
    for t in ("a / b / c", "0.5/0.25, ratio 1/2", "keys/values", "and/or", "1080x1920, video [('probe a', 0, 90)]", "-6.02 and -12.04 dB", "http://example.com",
              "see https://example.com/a/x.html now", "the /Motion/Scale control", "Graphics/Text and Motion/Position", "no /data here", "a /tmp file",
              "/v1/api/2.0", "the /Text/Font.size control", "HTTPS://Example.com/A/B.html"):
        assert not C._has_path(t) and C._scrub(t) == t, t
    for t, want in (("at ~/file", "at <path>/file"), ("from ../name/x y/z", "from <path>/z"), ("in $HOME/x/y.mogrt", "in <path>/y.mogrt"),
                    ("in ${HOME}/x/y.mogrt", "in <path>/y.mogrt"), (r"in %USERPROFILE%\x\y.mogrt", "in <path>/y.mogrt"), ("at /Volumes/Media", "at <path>/Media"),
                    ("docs at https://example.com/a.html, file at /tmp/q/r.json", "docs at https://example.com/a.html, file at <path>/r.json"),
                    ("at /Users/jsmith", "at <home>"), ("at /home/jsmith/", "at <home>"), (r"at C:\Users\jsmith", "at <home>"), ("in ~bob/x/y", "in <path>/y"),
                    ("in ./name/x.mogrt", "in <path>/x.mogrt"), ("smb://server/share/a.prproj", "<path>/a.prproj"), ("ftp://host/a/b.txt", "<path>/b.txt"),
                    ("at /tmp/x", "at <path>/x")):
        assert C._has_path(t) and C._scrub(t) == want, (t, C._scrub(t))


def test_a_web_address_survives_and_a_bare_user_name_is_not_written(tdir, monkeypatch):
    import getpass
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/Users/zofia")))
    monkeypatch.setattr(getpass, "getuser", lambda: "zofia")
    d = _doc({"xml.import": "pass"}, notes=["see https://example.com/premiere/notes.html", "made by zofia"])
    d["operations"]["xml.import"]["detail"] = "per https://example.com/a/b.html, the /Motion/Scale control"
    out = json.loads(C.save(d, tdir / "ok").read_text(encoding="utf-8"))
    assert out["notes"] == ["see https://example.com/premiere/notes.html"]
    assert out["operations"]["xml.import"]["detail"] == "per https://example.com/a/b.html, the /Motion/Scale control"
    d = _doc({"xml.import": "pass"})
    d["operations"]["xml.import"]["by"] = "zofia"  # the user's name where no free text is expected: not rewritten, and not written
    with pytest.raises(ValueError, match="still in the table: zofia"):
        C.save(d, tdir / "leak")
    for bad in ({"by": "ZOFIA"}, {"Zofia": 1}, {"more": {"zofia": 1}}):  # upper case, and as a key
        d = _doc({"xml.import": "pass"})
        d["operations"]["xml.import"].update(bad)
        assert C.leaks(d), bad
    assert C._scrub("seen by ZOFIA") == "seen by <user>" and not C.leaks(_doc({"xml.import": "pass"}))


def test_a_run_dated_after_now_is_not_recorded(tdir):
    import datetime as dt
    C.save(_at(_doc({"xml.import": "pass"}), "2026-11-11T10:00:00+05:30"), tdir)
    late = (dt.datetime.now(dt.UTC) + dt.timedelta(days=2)).isoformat(timespec="seconds")
    with pytest.raises(ValueError, match="later than now"):
        C.save(_at(_doc({"xml.import": "fail"}), late), tdir)
    row = _doc({"xml.import": "fail"})
    row["operations"]["xml.import"]["probed_at"] = late  # one row ahead of the clock is enough
    with pytest.raises(ValueError, match="later than now"):
        C.save(row, tdir)
    assert C.tested("xml.import", **KEY, folder=tdir)
    C.save(_doc({"xml.speed": "pass"}), tdir)  # a run stamped now is fine
    # a table that already holds a row ahead of the clock is not believed, and nothing is merged into it
    f = next(tdir.glob("*.json"))
    held = json.loads(f.read_text(encoding="utf-8"))
    held["operations"]["xml.import"]["probed_at"] = late
    f.write_text(json.dumps(held), encoding="utf-8")
    assert not C.tested("xml.import", **KEY, folder=tdir) and not C.tested("xml.speed", **KEY, folder=tdir)
    assert any("later than now" in w for _n, why in C.invalid_tables(tdir) for w in why)
    with pytest.raises(ValueError, match="not a valid table"):
        C.save(_doc({"xml.import": "pass"}), tdir)


def test_an_older_run_never_overwrites_a_newer_result(tdir):
    t = {"sha256": SHA_A, "name": "a.mogrt"}
    C.save(_at(_doc({"xml.import": "pass", "xml.speed": "fail", "keyframes.opacity": "pass", "mogrt.place": "fail"}, template=t, commit="b" * 7), "2026-11-14T10:00:00+05:30"), tdir)
    old = _at(_doc({"xml.import": "pass", "xml.speed": "pass", "keyframes.opacity": "fail", "xml.transition.dissolve": "pass", "mogrt.place": "pass"}, template=t, commit="a" * 7),
              "2026-11-12T10:00:00+05:30")
    C.save(old, tdir)  # as `probe-record` of an old last_probe.json would
    d = C.load("premiere", "27.0.1", "7", "mac", tdir)
    o = d["operations"]
    assert o["xml.speed"]["status"] == "fail" and o["keyframes.opacity"]["status"] == "pass" and d["templates"][SHA_A]["operations"]["mogrt.place"]["status"] == "fail"
    assert o["xml.transition.dissolve"]["status"] == "pass" and o["xml.transition.dissolve"]["probed_at"].startswith("2026-11-12")  # what the newer run did not see is filled in
    assert d["probed_at"].startswith("2026-11-14") and d["probe_commit"] == "b" * 7  # and the header stays the newer run's
    assert not C.tested("xml.speed", **KEY, folder=tdir) and C.tested("xml.transition.dissolve", **KEY, folder=tdir)


def test_the_producing_commit_is_in_the_table(tmp_path):
    d = _doc({"xml.import": "pass"}, commit="f639c7e")
    assert d["probe_commit"] == "f639c7e" and "by the probe at commit f639c7e" in C.table(d) and C.check(d) == []
    assert any("probe_commit" in x for x in C.check({**d, "probe_commit": "main"}))
    here = C.source_commit()
    assert here is None or re.fullmatch(r"[0-9a-f]{40}", here)
    assert _doc({"xml.import": "pass"})["probe_commit"] == here
    # read from the .git files alone: a plain checkout on a branch, a detached head, a packed ref, a worktree, and no checkout
    g = tmp_path / "repo" / ".git"
    (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")
    (g / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert C.source_commit(tmp_path / "repo" / "pkg" / "x.py") == "a" * 40
    (g / "refs" / "heads" / "main").unlink()
    (g / "packed-refs").write_text("# pack-refs\n" + "b" * 40 + " refs/heads/main\n")
    assert C.source_commit(tmp_path / "repo") == "b" * 40
    (g / "HEAD").write_text("c" * 40 + "\n")
    assert C.source_commit(tmp_path / "repo") == "c" * 40
    wt = g / "worktrees" / "w"
    wt.mkdir(parents=True)
    (wt / "HEAD").write_text("ref: refs/heads/main\n")
    (wt / "commondir").write_text("../..\n")
    (tmp_path / "wt").mkdir()
    (tmp_path / "wt" / ".git").write_text(f"gitdir: {wt}\n")
    assert C.source_commit(tmp_path / "wt") == "b" * 40
    (g / "HEAD").write_text("garbage")
    assert C.source_commit(tmp_path / "repo") is None and C.source_commit(tmp_path / "nowhere") is None


# ---------------------------------------------------------------- fixtures and pure helpers
def _x(text):
    return ET.fromstring(text.split("<!DOCTYPE xmeml>", 1)[1])  # noqa: S314


def test_xml_variants(tmp_path):
    xs = PR.write_xmls(tmp_path)
    assert set(xs) == {"base", "keys", "keys_in", "dissolve", "speed", "motion", "bezier", "dip_black", "dip_white", "speed_0_4", "speed_0_5", "speed_2"}
    ki = X.read(xs["keys_in"].read_text(encoding="utf-8"))
    mus = next(c for c in ki["clips"] if c["name"] == "probe music")
    assert (mus["in"], mus["out"], mus["level_keys"]) == (30, 210, [(30, 0.5), (90, 0.25)])  # the keys are counted in the file's frames
    base = X.read(xs["base"].read_text(encoding="utf-8"))
    assert base["name"] == "luigi_probe_base" and [(c["name"], c["start"], c["end"], c["in"]) for c in base["clips"] if c["kind"] == "video"] == \
        [("probe a", 0, 90, 30), ("probe b", 90, 180, 30)]
    k = _x(xs["keys"].read_text(encoding="utf-8"))
    by = {p.findtext("parameterid"): [(kf.findtext("when"), kf.findtext("value")) for kf in p.findall("keyframe")] for p in k.iter("parameter") if p.findall("keyframe")}
    assert by == {"scale": [("30", "100"), ("90", "120")], "level": [("0", "0.5"), ("60", "0.25")]}  # only the first shot and the music
    music = [ci for ci in k.iter("clipitem") if ci.findtext("name") == "probe music"]
    assert len(music) == 2 and all([(kf.findtext("when"), kf.findtext("value")) for kf in ci.iter("keyframe")] == [("0", "0.5"), ("60", "0.25")]
                                   for ci in music)  # both halves of the stereo pair keyed alike (B7): never one keyed and one not
    d = _x(xs["dissolve"].read_text(encoding="utf-8"))
    tr = d.find("sequence/media/video").findall("track")[0]
    assert [e.tag for e in tr] == ["clipitem", "transitionitem", "clipitem"]
    a, ti, b = list(tr)
    assert (a.findtext("end"), a.findtext("out"), b.findtext("start"), b.findtext("in")) == ("-1", "135", "-1", "15")
    assert (ti.findtext("start"), ti.findtext("end"), ti.findtext("effect/name")) == ("75", "105", "Cross Dissolve")
    assert int(a.findtext("out")) <= PR.MEDIA_FRAMES and int(b.findtext("in")) >= 0  # the dissolve stays inside the handles
    s = _x(xs["speed"].read_text(encoding="utf-8"))
    sp = {p.findtext("parameterid"): p.findtext("value") for p in s.iter("parameter")}
    assert sp["speed"] == "50" and sp["variablespeed"] == "0"



def test_the_b7_3_variants_are_the_package_writers_own_forms(tmp_path):
    """Position, rotation and opacity keys, bezier keys and the dips are written by fcp7 itself (not by hand-made XML),
    so what the probe proves is exactly what a package carries."""
    xs = PR.write_xmls(tmp_path)
    mo = X.read(xs["motion"].read_text(encoding="utf-8"))
    a = next(c for c in mo["clips"] if c["name"] == "probe a")
    assert a["keys"]["center"] == [(30, (0.0, 0.0), False), (90, (0.1, -0.1), False)]  # frame: x 0.6 is horiz 0.1; y 0.4 is vert -0.1 (y down)
    assert a["keys"]["rotation"] == [(30, 0.0, False), (90, 10.0, False)] and a["keys"]["opacity"] == [(30, 100.0, False), (90, 40.0, False)]
    assert "keys" not in next(c for c in mo["clips"] if c["name"] == "probe b")  # only the first shot
    bz = _x(xs["bezier"].read_text(encoding="utf-8"))
    sc = next(p for ci in bz.iter("clipitem") if ci.findtext("name") == "probe a" for p in ci.iter("parameter") if p.findtext("parameterid") == "scale")
    k0, k1 = sc.findall("keyframe")
    assert (k0.findtext("interpolation/name"), k1.findtext("interpolation/name")) == ("FCPCurve", "FCPCurve")
    assert k0.find("inbhd") is None and k1.find("outbhd") is None  # a handle only on the side that has a stretch
    assert (float(k0.findtext("outbhd/horiz")), float(k0.findtext("outbhd/vert"))) == pytest.approx((0.33 * 60, 1.0 * 20))  # out_cubic (0.33, 1, 0.68, 1)
    assert (float(k1.findtext("inbhd/horiz")), float(k1.findtext("inbhd/vert"))) == pytest.approx(((0.68 - 1) * 60, 0.0))
    for which, name, rgb in (("dip_black", "Dip to Black", [0, 0, 0]), ("dip_white", "Dip to White", [255, 255, 255])):
        d = X.read(xs[which].read_text(encoding="utf-8"))  # FCP7's own dip with its colour; Premiere's name for it from mapping.json
        (t,) = d["transitions"]
        assert (t["name"], t["color"], t["cut"]) == ("Dip to Color Dissolve", rgb, 90) and MAP.premiere_name(t["name"], t["color"]) == name
    dis = X.read(xs["dissolve"].read_text(encoding="utf-8"))["transitions"]
    assert dis == [{"track": 0, "cut": 90, "frames": 30, "name": "Cross Dissolve"}] and MAP.premiere_name("Cross Dissolve") == "Cross Dissolve"


def test_the_b7_3_judges():
    K = [30 * PR.TICK, 90 * PR.TICK]  # the keys at the file frames the XML wrote
    good = PR.judge_position({"varying": True, "keys": K, "values": [[0.5, 0.5], [0.6, 0.4]]})
    assert good["status"] == "pass"
    half = PR.judge_position({"varying": True, "keys": K, "values": [[0.5, 0.5], [0.55, 0.45]]})
    assert half["status"] == "fail" and "one unit of horiz is 0.5000 of the frame (mapping.json says frame)" in half["detail"]  # read as half_frame
    assert PR.judge_position({"varying": False, "keys": [], "values": []})["status"] == "fail"
    assert PR.judge_values({"varying": True, "keys": K, "values": [0, 10]}, 0, 10, 0.05)["status"] == "pass"
    assert PR.judge_values({"varying": True, "keys": K, "values": [0, -10]}, 0, 10, 0.05)["status"] == "fail"  # turned the other way
    on = {str(u): PR.bezier_expected(u) for u in PR.BEZIER_AT}
    line = {str(u): 100 + 20 * u for u in PR.BEZIER_AT}
    k = {"varying": True, "keys": K, "values": [100.0, 120.0]}
    assert PR.judge_bezier(k, on)["status"] == "pass"
    r = PR.judge_bezier(k, line)
    assert r["status"] == "fail" and "straight" in r["detail"]  # keys that arrived linear are not bezier keys
    assert PR.judge_bezier(k, {})["status"] == "fail"
    assert PR.judge_transition([{"name": "Dip to Black", "start": 0, "end": 30 * PR.TICK}], "Dip to Black")["status"] == "pass"
    assert PR.judge_transition([{"name": "Cross Dissolve", "start": 0, "end": 1}], "Dip to Black")["status"] == "fail"
    late = PR.judge_values({"varying": True, "keys": [0, 60 * PR.TICK], "values": [0, 10]}, 0, 10, 0.05)
    assert late["status"] == "fail" and "keys at frames 0 and 60 of the file (meant 30 and 90)" in late["detail"]  # right values, wrong times
    assert PR.judge_position({"varying": True, "keys": [0, 60 * PR.TICK], "values": [[0.5, 0.5], [0.6, 0.4]]})["status"] == "fail"


def test_the_speed_judge_takes_the_source_frames_from_the_saved_project():
    T = PR.TICK

    def clip(sp, in_f, out_f, end_f=90):  # Premiere's scripting answer: in and out echo the XML's scaled frames
        return {"speed": sp, "start": 0, "end": end_f * T, "inPoint": in_f * T, "outPoint": round(out_f * T)}
    # the scripting answer can fail a row (speed, timeline length, times missing) but never pass one: its in and out
    # only echo the XML, so a right one and a wrong one read the same
    assert PR.judge_speed(clip(2.0, 15, 105), 2.0)["status"] == "unverified"
    assert PR.judge_speed(clip(40.0, 75, 165), 0.4)["status"] == "unverified"  # Premiere may give speed as a percent
    assert PR.judge_speed(clip(0.4, 30, 120), 0.4)["status"] == "unverified"   # the echo of 14 Dec: says nothing either way
    assert PR.judge_speed(clip(0.5, 60, 150, end_f=180), 0.5)["status"] == "fail"  # the timeline length changed
    assert PR.judge_speed(clip(0.25, 60, 150), 0.5)["status"] == "fail"            # another speed
    assert PR.judge_speed({"speed": 0.5}, 0.5)["status"] == "fail"                 # times not read back

    def stored(sp, i, o, end_f=90):  # what the saved project holds: source frames in media ticks
        return {"name": "probe a", "start": 0, "end": end_f * T, "in": round(i * T), "out": round(o * T), "speed": sp}
    assert PR.judge_speed_project(stored(0.4, 30, 66), 0.4)["status"] == "pass"
    assert PR.judge_speed_project(stored(2.0, 30, 210), 2.0)["status"] == "pass"
    r = PR.judge_speed_project(stored(0.4, 12, 48), 0.4, echo="scripting in and out 30 to 120")  # the second probe's project
    assert r["status"] == "fail" and "source frames 12 to 48 (meant 30 to 66)" in r["detail"] and "scripting in and out 30 to 120" in r["detail"]
    assert PR.judge_speed_project(stored(0.5, 33, 78), 0.5)["status"] == "fail"           # a frame and more late
    assert PR.judge_speed_project(stored(0.5, 30, 75, end_f=91), 0.5)["status"] == "fail"  # another length on the timeline
    assert PR.judge_speed_project(stored(1.0, 30, 75), 0.5)["status"] == "fail"            # no speed stored
    assert PR.judge_speed_project(None, 0.5)["status"] == "fail" and PR.judge_speed_project({"in": None}, 0.5)["status"] == "fail"


def test_the_project_reader_on_the_second_probes_own_project():
    """An excerpt of the project Premiere 27.0.1 saved in the second probe of 14 Dec 2026 (the objects the speed rows
    read, structure and ticks only; no paths). The XML wrote in 30 at every speed: Premiere stored source 12 to 48 at
    0.4 and 60 to 240 at 2, the failure that run recorded, and the judge sees it."""
    p = Path(__file__).parent / "fixtures" / "b7" / "probe2_speed_excerpt.prproj"
    T = PR.TICK
    got = {s: [(c["name"], c["start"] / T, c["end"] / T, c["in"] / T, c["out"] / T, c["speed"]) for c in PJ.video_clips(p, s)]
           for s in ("luigi_probe_speed_0_4", "luigi_probe_speed_2")}
    assert got["luigi_probe_speed_0_4"] == [("probe a", 0, 90, 12.0, 48.0, 0.4), ("probe b", 90, 180, 30.0, 120.0, 1.0)]
    assert got["luigi_probe_speed_2"] == [("probe a", 0, 90, 60.0, 240.0, 2.0), ("probe b", 90, 180, 30.0, 120.0, 1.0)]
    a = PJ.video_clips(p, "luigi_probe_speed_0_4")[0]
    r = PR.judge_speed_project(a, 0.4)
    assert r["status"] == "fail" and "source frames 12 to 48 (meant 30 to 66)" in r["detail"]


def test_the_project_reader_follows_one_sequence_to_its_clips_source_frames(tmp_path):
    T = PR.TICK
    f = Fake()
    f.xml_paths = {"luigi_probe_speed_0_4": None}
    x = tmp_path / "luigi_probe_speed_0_4.xml"
    x.write_text("<xmeml><sequence><clipitem><name>probe a</name><in>75</in><out>165</out></clipitem></sequence></xmeml>")
    f.xml_paths = {"luigi_probe_speed_0_4": x, "luigi_probe_speed_2": x}
    p = tmp_path / "a.prproj"
    p.write_bytes(gzip.compress(f._prproj().encode()))
    (c,) = PJ.video_clips(p, "luigi_probe_speed_0_4")
    assert (c["name"], c["start"], c["end"], c["in"] / T, c["out"] / T, c["speed"]) == ("probe a", 0, 90 * T, 30.0, 66.0, 0.4)
    (c2,) = PJ.video_clips(p, "luigi_probe_speed_2")  # its own sequence's clip only
    assert (c2["in"] / T, c2["speed"]) == (150.0, 2.0)
    with pytest.raises(LookupError):
        PJ.video_clips(p, "luigi_probe_speed_0_5")
    p.write_bytes(gzip.compress(b'<!DOCTYPE x [<!ENTITY a "b">]><PremiereData/>'))
    with pytest.raises(ValueError):
        PJ.video_clips(p, "luigi_probe_speed_0_4")
    p.write_bytes(b"not gzip")
    with pytest.raises(OSError):
        PJ.video_clips(p, "luigi_probe_speed_0_4")
    p.write_bytes(gzip.compress(b"<PremiereData><Sequence>"))  # cut off: a ValueError, not a ParseError the callers miss
    with pytest.raises(ValueError, match="not well-formed"):
        PJ.video_clips(p, "luigi_probe_speed_0_4")
    p.write_bytes(gzip.compress(b"<PremiereData>" + b" " * 8192 + b'<!DOCTYPE x [<!ENTITY a "b">]></PremiereData>'))  # past the first 4 KB
    with pytest.raises(ValueError, match="DOCTYPE"):
        PJ.video_clips(p, "luigi_probe_speed_0_4")
    p.write_bytes(gzip.compress(b"<PremiereData/>")[:-6])  # a gzip cut off part way
    with pytest.raises(ValueError):
        PJ.video_clips(p, "luigi_probe_speed_0_4")


def test_speed_rows_pass_only_on_the_source_frames_premiere_stored(work):
    """Premiere stores a sped clip's source in at the XML's in times the speed (the second probe's project): the rows
    pass. A Premiere that took the XML's in as a source frame answers the scripting call the same way (an echo), and
    only the saved project shows it: the rows fail."""
    st = {k: v["status"] for k, v in _rows(_run(work)[2]).items()}
    assert (st["xml.speed.2"], st["xml.speed.0_4"], st["xml.speed.0_5"], st["xml.speed"]) == ("pass",) * 4
    f, pr, doc = _run(work, stores="as_written")
    rows = _rows(doc)
    assert {rows[op]["status"] for op in ("xml.speed.2", "xml.speed.0_4", "xml.speed.0_5", "xml.speed")} == {"fail"}
    assert "source frames 75 to 111 (meant 30 to 66)" in rows["xml.speed.0_4"]["detail"] and C.check(doc) == []


def test_a_saved_project_that_cannot_be_read_leaves_the_speed_rows_unverified(work, monkeypatch):
    def broken(path, seq):
        raise ValueError("not one to read")
    monkeypatch.setattr(PR.PJ, "video_clips", broken)
    rows = _rows(_run(work)[2])
    for op in ("xml.speed.2", "xml.speed.0_4", "xml.speed.0_5", "xml.speed"):
        assert rows[op]["status"] == "unverified" and "could not be read (ValueError: not one to read)" in rows[op]["detail"]


@pytest.mark.parametrize("how", ["elsewhere", "unwritten", "refused"])
def test_a_save_that_cannot_be_trusted_leaves_the_speed_rows_unverified(work, how):
    """The speed rows read the save made right after the B7.3 rows: it must report success, name the scratch project,
    and change the file on disk; otherwise the rows stay unverified, never a pass on an older file."""
    class F(Fake):
        def save(self, c):
            if "luigi_probe_motion" in self.xml_paths and not getattr(self, "odd_done", False):
                self.odd_done = True
                self.saved.append(self.active)
                return {"elsewhere": {"ok": True, "path": "/Volumes/other/his.prproj"}, "unwritten": {"ok": True, "path": self.active},
                        "refused": {"ok": False, "path": self.active}}[how]
            return super().save(c)
    f = F()
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f)
    rows = _rows(pr.run())
    why = {"elsewhere": "saved /Volumes/other/his.prproj, not the scratch project", "unwritten": "did not change on disk",
           "refused": "did not report success"}[how]
    for op in ("xml.speed.2", "xml.speed.0_4", "xml.speed.0_5", "xml.speed"):
        assert rows[op]["status"] == "unverified" and why in rows[op]["detail"], (op, rows[op])


def test_speed_rows_fail_for_a_writer_that_writes_the_source_frame_as_the_in_point(work, monkeypatch):
    """The writer before the second probe of 14 Dec: in = the source frame, unscaled. Premiere starts the clip at in x
    speed, so every speed row fails, as it did live; only the saved project shows it."""
    monkeypatch.setattr(PR.X, "scaled_frame", lambda src, speed: src)
    f, pr, doc = _run(work)
    rows = _rows(doc)
    st = {k: v["status"] for k, v in rows.items()}
    assert (st["xml.speed.2"], st["xml.speed.0_4"], st["xml.speed.0_5"], st["xml.speed"]) == ("fail",) * 4
    assert "source frames 12 to 48 (meant 30 to 66)" in rows["xml.speed.0_4"]["detail"]
    assert st["xml.keyframes.scale"] == "pass" and C.check(doc) == []


def test_a_dialog_on_a_b7_3_import_keeps_every_earlier_row(work):
    """Premiere stops answering while the B7.3 XMLs import: the run stops there, and every row judged before it
    (the older XML rows, the template, the reopen, the stereo forms) is kept."""
    f = Fake()
    real = f.import_

    def import_(c):
        if "luigi_probe_motion.xml" in c:
            raise B.BridgeTimeout("no answer")
        return real(c)
    f.import_ = import_
    doc = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f).run()
    o = _rows(doc)
    assert doc["stopped"] == "xml.keyframes.position" and o["xml.keyframes.position"]["status"] == "error"
    for op in ("xml.keyframes.scale", "xml.transition.dissolve", "mogrt.place", "project.new_save_reopen", "xml.audio.stereo.writer"):
        assert o[op]["status"] == "pass", op
    assert o["xml.speed"]["status"] == "unverified"  # its source frames are read from the project saved after the B7.3 rows, which never came
    assert o["xml.speed.2"]["status"] == "not_run" and C.check(doc) == []


def test_text_forms():
    assert PR.text_of("Your Title Here") == "Your Title Here" and PR.with_text("Your Title Here", "New") == "New"
    j = json.dumps({"textEditValue": "Your Title Here", "fontEditValue": ["Montserrat-Bold"], "fontSizeEditValue": [80], "fontTextRunLength": [15]})
    assert PR.text_of(j) == "Your Title Here"
    assert json.loads(PR.with_text(j, "Shop now")) == {"textEditValue": "Shop now", "fontEditValue": ["Montserrat-Bold"], "fontSizeEditValue": [80], "fontTextRunLength": [8]}
    assert PR.text_of(PR.with_text(j, "עכשיו")) == "עכשיו"
    assert PR.text_of(12) is None and PR.text_of("[1, 2]") == "[1, 2]" and PR.with_text(None, "x") == "x"
    multi = json.dumps({"textEditValue": "ab cd", "fontTextRunLength": [2, 3]})
    assert json.loads(PR.with_text(multi, "xyz"))["fontTextRunLength"] == [2, 3]  # several runs: left for Premiere to refuse, not guessed


def test_pick_text_and_judge_keys():
    ps = [{"name": "Fill", "type": "number", "value": 1, "colour": [255, 0, 0, 0]}, {"name": "Note", "type": "string", "value": "n", "colour": None},
          {"name": "Source Text", "type": "string", "value": "t", "colour": None}]
    assert PR.pick_text(ps)["name"] == "Source Text" and PR.pick_text(ps[:2])["name"] == "Note" and PR.pick_text(ps[:1]) is None
    ok = {"found": True, "supported": True, "varying": True, "keys": [0, J.TICKS], "values": [100, 120.00001]}
    assert PR.judge_keys(ok, 100.0, 120.0)["status"] == "pass"
    assert PR.judge_keys(dict(ok, values=[[0.5, 0.5], [0.4, 0.6]]), [0.5, 0.5], [0.4, 0.6])["status"] == "pass"
    assert PR.judge_keys(dict(ok, values=[100, 100]), 100.0, 120.0)["status"] == "fail"
    assert PR.judge_keys(dict(ok, keys=[0], values=[100]), 100.0, 120.0)["status"] == "fail"
    assert PR.judge_keys(dict(ok, varying=False), 100.0, 120.0)["status"] == "fail"
    assert PR.judge_keys({"found": False}, 1, 2)["status"] == "fail" and PR.judge_keys({"error": "Unknown error"}, 1, 2)["status"] == "error"


def test_fill_never_rewrites_a_value_that_looks_like_a_place():
    path = "/Users/x/Claude code/luigi_w/@track@ and @at@/t.mogrt"
    code = PR._fill(PR.MOGRT_PLACE, seq="s", path=path, at=0, track=1)
    assert json.dumps(path) in code and "@seq@" not in code and code.count("@track@") == 1 and "importMGT(" in code
    with pytest.raises(KeyError):
        PR._fill(PR.MOGRT_PLACE, seq="s", path=path, at=0)  # a place left unfilled is an error, not a script with a hole in it


def test_own_folder_and_norm(tmp_path, monkeypatch):
    monkeypatch.delenv("LUIGI_PREMIERE_OWNED", raising=False)
    home = tmp_path / "home"
    (home / "Claude code" / "luigi_b7_work" / "probe").mkdir(parents=True)
    (home / "Claude code" / "client_x" / "luigi_refs").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    cc = home / "Claude code"
    assert PR.own_folder(cc / "luigi_b7_work") and PR.own_folder(cc / "luigi_b7_work" / "probe") and PR.own_folder(cc / "luigi_new" / "not_made_yet")
    assert not PR.own_folder(cc / "client_x" / "luigi_refs")  # a luigi_ folder inside someone else's is not Luigi's
    assert not PR.own_folder(cc) and not PR.own_folder(home / "Documents") and not PR.own_folder(cc / "luigi-ad-studio")
    link = tmp_path / "link"
    link.symlink_to(cc / "client_x")
    assert not PR.own_folder(link / "luigi_refs")
    inside = tmp_path / "into"
    inside.symlink_to(cc / "luigi_b7_work")
    assert PR.own_folder(inside / "probe")  # judged by where it really is
    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(tmp_path / "owned"))
    assert PR.own_folder(tmp_path / "owned" / "a") and not PR.own_folder(tmp_path / "owned2")
    assert PR.norm(str(inside / "probe" / "x.prproj")) == PR.norm(cc / "luigi_b7_work" / "probe" / "x.prproj")
    assert PR.norm("\\\\?\\" + str(cc / "a.prproj").replace("/", "\\")) == PR.norm(cc / "a.prproj")


# ---------------------------------------------------------------- the run, against a stand-in for Premiere
HIS = "/Users/x/Documents/client.prproj"


class Fake:
    """Answers each ExtendScript snippet the way Premiere would, from a small model of what is open."""

    def __init__(self, stall_on=None, text_json=True, second_write_fails=False, speed=0.5, transitions=1, xml_keys=(100, 120), open_first=(),
                 xml_level=(0.5 * 0.17782794, 0.25 * 0.17782794), level_gain=1.0, number_clamps=False, garble=None, in_point_keys=30, in_point_halves=(30, 30),
                 version="27.0.1", close_works=True, new_becomes_active=True, save_returns=True, save_writes=True, open_answer=None,
                 stereo=None, native_xml=True, drops=(), keyed_clips=2, folded=False, native_item="found", unlinked=(),
                 motion_pos=((0.5, 0.5), (0.6, 0.4)), rotation=(0.0, 10.0), opacity=(100.0, 40.0), bezier=True, dips=("Dip to Black", "Dip to White"),
                 speed_out="source", key_frames=(30, 90), point=False, font=False, end_ignored=False, disable_ignored=False, stores="scaled", swap="works"):
        self.calls: list[str] = []
        # B7.7: what Replace Footage does to the probe's swap clip: "works", "nothing" (the media stays), "moves" (the
        # clip also moves, so the after-read differs in more than the media), "lost" (the change is gone after reopen)
        self.swap, self.swap_work, self.swap_path, self.reverted = swap, None, None, False
        # B7.3: what Premiere reads back from the motion, bezier and dip variants
        self.motion_pos, self.rotation, self.opacity, self.bezier, self.dips = motion_pos, rotation, opacity, bezier, dips
        # how the stand-in reads a speed clip's out point: "source" (in the file, as Luigi means it) or "timeline"
        # (the written out as is, as if Premiere took in/out as speed-adjusted time); and where keys land (file frames)
        self.speed_out, self.key_frames = speed_out, key_frames
        self.xml_paths: dict = {}  # sequence name -> the XML imported for it (a sped clip's in and out are read from it)
        # where a save puts a sped clip's source frames in the project: "scaled" (the XML's in and out times the speed,
        # as the second probe's project showed) or "as_written" (the XML's in taken as a source frame, as a Premiere
        # that ignored the speed there would): the scripting answer is the same echo either way
        self.stores = stores
        self.point, self.font, self.end_ignored, self.disable_ignored = point, font, end_ignored, disable_ignored  # B7.2 rows
        self.pos = [0.5, 0.5]
        self.unlinked = set(unlinked)       # writer forms whose shot and left/right clip Premiere shows unlinked
        self.stall_on, self.second_write_fails, self.speed, self.transitions, self.xml_keys = stall_on, second_write_fails, speed, transitions, xml_keys
        self.ver, self.close_works, self.new_becomes_active = version, close_works, new_becomes_active
        self.save_returns, self.save_writes, self.open_answer = save_returns, save_writes, open_answer
        self.xml_level, self.level_gain, self.number_clamps, self.garble = xml_level, level_gain, number_clamps, garble
        self.in_point_keys = in_point_keys
        self.in_point_halves = in_point_halves  # where each half of the music pair holds its first key (None: no keys)
        self.numbers = {(0, 0): 100.0, (2, 1): 100.0}  # the clip's own Opacity (tops out at 100) and the template's Text > Opacity
        self.sets: list[tuple] = []
        raw = "Your Title Here"
        self.text = json.dumps({"textEditValue": raw, "fontTextRunLength": [len(raw)], **({"fontEditValue": ["SourceSansPro-Bold"]} if font else {})}) if text_json else raw
        self.writes = 0
        self.ids = {}
        self.project = None                 # the scratch project's path, once made
        self.open_list = list(open_first)   # what Premiere has open
        self.active = self.open_list[-1] if self.open_list else None
        self.saved: list[str] = []          # every project a save reached
        self.closed: list[str] = []
        self.switch_before: str | None = None   # a person opens their own project just before this snippet
        self.unguarded: list[str] = []      # scripts sent without the guard after the scratch project was made
        # the stereo forms: what Premiere "plays" for each (the default is what the live check of 11 Dec 2026 showed for
        # today's form: left only, both sides), which forms lose their clips, and whether it writes its own XML
        self.stereo = {"single": "left", "sourcetrack": "none", "tracktype": "none", "pair": "stereo", "monopair": "stereo", "writer": "stereo", "writer_mono": "stereo",
                       "native": "stereo", "roundtrip": "stereo", **(stereo or {})}
        self.native_xml, self.drops, self.keyed_clips, self.folded, self.native_item = native_xml, set(drops), keyed_clips, folded, native_item
        self.seq_names: list[str] = [f"luigi_probe_{v}" for v in list(PR.VARIANTS) + list(PR.SEQ_VARIANTS)]
        self.exports: list[str] = []
        self.wrote: list[str] = []          # every path Premiere was asked to write a file at

    def _name(self, code):
        for mark, name in (("changeMediaPath", "replace"), ("media:mp,cs:cs", "items"), ("app.project.sequences.numSequences;q++", "snapshot"), ("getValueAtTime", "values_at"), ("k.end=_t(", "mogrt_end"), ("k.disabled=true", "clip_disable"), ("getAudioChannelMapping", "layout"), ("createNewSequenceFromClips", "native"), ("exportAsFinalCutProXML", "xml_out"),
                           ("exportAsMediaDirect", "export"), ("importMGT", "mogrt_place"), ("setColorValue", "mogrt_set"), ("out.via=r.via", "mogrt_list"), ("createMarker", "ids_write"),
                           ("getNextMarker(m);n++;}}catch(e){out.errors", "ids_read"), ("transitions_error", "seq_detail"), ("setTimeVarying", "keyframes"),
                           ("createCaptionTrack", "caption"), ("function markers(s)", "inspect"), ("importFiles", "import_"), ("app.newProject", "new"),
                           ("closeDocument", "close"), ("openDocument", "open"), ("app.project.save()", "save"), ("app.version", "version"),
                           ("app.projects.numProjects", "projects")):
            if mark in code:
                return name
        raise AssertionError("unknown snippet")

    def __call__(self, code, timeout=None):
        name = self._name(code)
        if name == self.switch_before:
            self.open_list.append(HIS)
            self.active = HIS
        guarded = code.startswith("if(!app.project||")
        if guarded and not code.startswith(PR.guard_js(self.active or "")):
            self.calls.append("refused")
            raise B.BridgeError("EvalScript error.")
        if not guarded and self.project:
            self.unguarded.append(name)
        self.calls.append(name)
        if name == self.stall_on:
            raise B.BridgeTimeout("Premiere did not answer within 90 s: it may be showing a dialog. Luigi does not answer Premiere's dialogs; look at Premiere")
        return getattr(self, name)(code)

    def version(self, c):
        return {"version": self.ver, "build": "7"}

    def projects(self, c):
        if self.open_answer is not None and not self.project:  # what Premiere says before the probe has made anything
            return self.open_answer() if callable(self.open_answer) else self.open_answer
        return {"active": self.active, "open": list(self.open_list), "count": len(self.open_list), "error": None}

    def new(self, c):
        self.project = json.loads(c[c.index("app.newProject(") + 15:c.index(");_j(")])
        self.open_list.append(self.project)
        if self.new_becomes_active:
            self.active = self.project
        return {"ok": True, "path": self.active}

    def save(self, c):
        self.saved.append(self.active)
        if self.save_writes:
            if self.active == self.project:
                Path(self.active).write_bytes(gzip.compress(self._prproj().encode()))
            else:
                with open(self.active, "ab") as fh:
                    fh.write(b"saved ")
        return {"ok": self.save_returns, "path": self.active}

    def _sp(self, seq):
        m = re.fullmatch(r"luigi_probe_speed(?:_(\d+(?:_\d+)?))?", seq)
        return (self.speed if not m.group(1) else (self.speed if self.speed != 0.5 else float(m.group(1).replace("_", ".")))) if m else 1

    def _prproj(self):
        """The scratch project as Premiere saves it (gzipped XML), for each imported sequence with a clip 'probe a':
        a Sequence reaching a VideoClipTrackItem, its SubClip and its Clip's source in and out in media ticks."""
        T, parts, n = PR.TICK, [f"<PremiereData><Saves>{len(self.saved)}</Saves>"], 0
        for seq, path in self.xml_paths.items():
            a = next((ci for ci in ET.parse(path).iter("clipitem") if ci.findtext("name") == "probe a"), None)
            if a is None:
                continue
            sp, i, o, n = self._sp(seq), int(a.findtext("in")), int(a.findtext("out")), n + 3
            src_i, src_o = (i * sp, o * sp) if self.stores == "scaled" else (i, i + 90 * sp)
            parts.append(f'<Sequence ObjectUID="s{n}"><Name>{seq}</Name><Tracks><T ObjectRef="{n}"/></Tracks></Sequence>'
                         f'<VideoClipTrackItem ObjectID="{n}"><ClipTrackItem><TrackItem><End>{90 * T}</End></TrackItem><SubClip ObjectRef="{n + 1}"/></ClipTrackItem></VideoClipTrackItem>'
                         f'<SubClip ObjectID="{n + 1}"><Clip ObjectRef="{n + 2}"/><Name>probe a</Name></SubClip>'
                         f'<VideoClip ObjectID="{n + 2}"><Clip><InPoint>{round(src_i * T)}</InPoint><OutPoint>{round(src_o * T)}</OutPoint>'
                         + (f"<PlaybackSpeed>{sp:g}</PlaybackSpeed>" if sp != 1 else "") + "</Clip></VideoClip>")
        return "".join(parts) + "</PremiereData>"

    def close(self, c):
        if self.close_works:
            self.closed.append(self.active)
            self.open_list.remove(self.active)
            self.active = self.open_list[-1] if self.open_list else None
        return {"ok": True}

    def open(self, c):
        if self.swap == "lost":
            self.swap_path = None
        self.open_list.append(self.project)
        self.active = self.project
        return {"ok": True, "sequences": 4, "path": self.active}

    def caption(self, c): return {"made": True, "error": None}
    def mogrt_place(self, c): return {"placed": True, "returned": True, "name": "Basic Title", "start": 0, "end": 150 * T}
    def items(self, c):  # reexport's list of project items (the swap's before and after check reads it)
        return {"items": [{"id": "1", "media": self.swap_path or f"{self.swap_work}/media/{PR.SWAP_FILE}", "cs": None, "proxy": False}]}

    def snapshot(self, c):
        seqs = [{"name": n, "clips": []} for n in self.seq_names]
        if self.swap_work:
            path = self.swap_path or f"{self.swap_work}/media/{PR.SWAP_FILE}"
            moved = 3 * T if self.swap == "moves" and self.swap_path else 0
            seqs.append({"name": "luigi_probe_swap", "clips": [{"kind": "video", "track": 1, "index": 0, "name": "probe swap", "start": moved, "end": 90 * T + moved,
                                                               "inPoint": SRC_IN * T, "outPoint": (SRC_IN + 90) * T, "path": path}]})
        return {"sequences": seqs, "error": None}

    def replace(self, c):
        old, new = json.loads(re.search(r"var old=(\"[^\"]*\")", c).group(1)), json.loads(re.search(r"nw=(\"[^\"]*\")", c).group(1))
        assert "changeMediaPath(nw,true)" in c
        if old.endswith(PR.SWAP_NEW):  # the swap putting the media back after a failed check
            assert new == f"{self.swap_work}/media/{PR.SWAP_FILE}"
            self.swap_path, self.reverted = None, True
            return {"found": 1, "changed": True, "path": new, "error": None}
        assert old == f"{self.swap_work}/media/{PR.SWAP_FILE}" and new.endswith(PR.SWAP_NEW)
        if self.swap != "nothing":
            self.swap_path = new
        return {"found": 1, "changed": self.swap != "nothing", "path": self.swap_path or old, "error": None}

    def import_(self, c):
        for path, n in re.findall(r'"([^"]*xml/(luigi_probe_\w+)\.xml)"', c):
            self.xml_paths[n] = path
        m = re.search(r'"([^"]+)/xml/luigi_probe_swap\.xml"', c)
        if m:
            self.swap_work = m.group(1)
            return {"ok": True, "sequences": list(self.seq_names) + ["luigi_probe_swap"]}
        for n in re.findall(r"xml/(luigi_probe_st_\w+)\.xml", c):
            if n.replace("luigi_probe_st_", "") not in self.drops and n not in self.seq_names:
                self.seq_names.append(n)
        return {"ok": True, "sequences": list(self.seq_names)}

    def _seq_of(self, c): return re.search(r'_seq\("(luigi_probe_st_\w+)"\)', c).group(1).replace("luigi_probe_st_", "")

    def layout(self, c):
        form = self._seq_of(c)
        n = 2 if form in ("pair", "monopair", "native", "roundtrip") else 1
        linked = (0 if form in self.unlinked else 2) if form in ST.WRITER else n
        return {"found": True, "tracks": [{"name": f"A{t + 1}", "clips": [{"name": "probe lr", "start": 0, "end": 90 * T, "type": 1, "channels": 1, "linked": linked}]}
                                          for t in range(n)]}

    def native(self, c):
        assert '"/media/probe_lr.wav"' in c and "getMediaPath" in c and "c.name===" not in c  # found by its media path, never by a name
        # the import branch: only when no item has the path, and only the probe's own copy of the test file
        assert "if(!it){try{imported=app.project.importFiles([" in c and re.search(r'importFiles\(\["[^"]*/media/probe_lr\.wav"\]', c)
        if self.native_item == "missing":  # not found, and the import did not bring it either
            return {"item": False, "imported": False, "made": False, "name": None, "error": None}
        self.seq_names.append("luigi_probe_st_native")
        return {"item": True, "imported": self.native_item == "imported", "made": True, "name": "luigi_probe_st_native", "error": None}

    def xml_out(self, c):
        out = re.search(r'exportAsFinalCutProXML\("([^"]+)"', c).group(1)
        self.wrote.append(out)
        if self.native_xml:
            Path(out).write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n<xmeml version="4"><sequence id="s"><name>luigi_probe_st_native</name><media><audio>'
                                 '<numOutputChannels>2</numOutputChannels><outputs><group><index>1</index><numchannels>1</numchannels><downmix>0</downmix><channel><index>1</index></channel></group>'
                                 '<group><index>2</index><numchannels>1</numchannels><downmix>0</downmix><channel><index>2</index></channel></group></outputs>' + "".join(
                                     f'<track premiereTrackType="Stereo" currentExplodedTrackIndex="{i}" totalExplodedTrackCount="2"><clipitem id="c{i}" premiereChannelType="stereo">'
                                     f'<name>probe_lr.wav</name><file id="f"/><sourcetrack><mediatype>audio</mediatype><trackindex>{i + 1}</trackindex></sourcetrack>'
                                     f'<link><linkclipref>c0</linkclipref></link><link><linkclipref>c1</linkclipref></link></clipitem><outputchannelindex>{i + 1}</outputchannelindex></track>'
                                     for i in (0, 1)) + '</audio></media></sequence></xmeml>\n', encoding="utf-8")
        return {"found": True, "ok": bool(self.native_xml), "error": None}

    def export(self, c):
        out = re.search(r'exportAsMediaDirect\("([^"]+)"', c).group(1)
        self.wrote.append(out)
        Path(out).write_bytes(b"film:" + self.stereo[self._seq_of(c)].encode())  # what the stand-in "plays"; the test's decoder makes the sound
        self.exports.append(self._seq_of(c))
        return {"ok": True, "error": None}

    def inspect(self, c):
        v = [{"name": "probe a", "start": 0, "end": 90 * T, "inPoint": 30 * T, "offline": False}, {"name": "probe b", "start": 90 * T, "end": 180 * T, "inPoint": 30 * T, "offline": False}]
        return {"sequences": [{"name": "luigi_probe_base", "w": 1080, "h": 1920, "video": v, "audio": [{"name": "probe music", "offline": False}]}]}

    def seq_detail(self, c):
        if "luigi_probe_st_" in c:  # a keyed stereo form: two clips of the left/right file (one when Premiere folds the pair), `keyed_clips` with the keys
            lv = [{"varying": True, "keys": [0, 60 * T], "values": list(self.xml_level)}] * self.keyed_clips + [{"varying": False, "keys": [], "values": []}] * (2 - self.keyed_clips)
            lv = lv[:1] if self.folded else lv
            return {"video": [], "audio": [{"name": "probe lr", "level": v} for v in lv] + [{"name": "probe lonly", "level": lv[-1]}], "transitions": []}
        on = self.xml_keys and "luigi_probe_keys" in c
        sc = {"varying": True, "keys": [f * T for f in self.key_frames], "values": list(self.xml_keys)} if on else {"varying": False, "keys": [], "values": []}
        k0 = self.in_point_keys if "luigi_probe_keys_in" in c else 0
        lv = {"varying": True, "keys": [k0 * T, (k0 + 60) * T], "values": list(self.xml_level)} if on else {"varying": False, "keys": [], "values": []}
        music = [{"name": "probe music", "inPoint": (30 if "luigi_probe_keys_in" in c else 0) * T, "level": lv}]
        if "luigi_probe_keys_in" in c and on:  # the pair's halves, each as the stand-in was told
            music = [{"name": "probe music", "inPoint": 30 * T,
                      "level": {"varying": True, "keys": [h * T, (h + 60) * T], "values": list(self.xml_level)} if h is not None else {"varying": False, "keys": [], "values": []}}
                     for h in (self.in_point_halves if self.in_point_keys == 30 else (self.in_point_keys,))]
        def keys(vals):
            return {"varying": True, "keys": [f * T for f in self.key_frames], "values": [list(v) if isinstance(v, tuple) else v for v in vals]}
        still = {"varying": False, "keys": [], "values": []}
        mo = '"luigi_probe_motion"' in c
        if '"luigi_probe_bezier"' in c:
            sc = keys((100.0, 120.0))
        m = re.search(r'"luigi_probe_speed(?:_(\d+(?:_\d+)?))?"', c)
        sp = self._sp(m.group(0).strip('"')) if m else 1
        in_f, out_f = 30, 120
        if m and self.speed_out == "source":  # as Premiere answered on 14 Dec: a sped clip's in and out as the XML wrote them (its scaled frames)
            a = next(ci for ci in ET.parse(self.xml_paths[m.group(0).strip('"')]).iter("clipitem") if ci.findtext("name") == "probe a")
            in_f, out_f = int(a.findtext("in")), int(a.findtext("out"))
        video = {"name": "probe a", "start": 0, "end": 90 * T, "inPoint": in_f * T, "outPoint": round(out_f * T), "speed": sp, "scale": sc,
                 "position": keys(self.motion_pos) if mo and self.motion_pos else still, "rotation": keys(self.rotation) if mo and self.rotation else still,
                 "opacity": keys(self.opacity) if mo and self.opacity else still}
        dips = [{"track": 0, "name": n, "start": 75 * T, "end": 105 * T} for w, n in (("dip_black", self.dips[0]), ("dip_white", self.dips[1])) if f'"luigi_probe_{w}"' in c]
        return {"video": [video],
                "audio": music,
                "transitions": [{"track": 0, "name": "Cross Dissolve", "start": 75 * T, "end": 105 * T}] * (self.transitions if "luigi_probe_dissolve" in c else 0) + dips}

    def values_at(self, c):
        at = json.loads(re.search(r"var at=(\[[^;]*\]);", c).group(1))
        return {"found": True, "prop": True, "error": None,
                "values": {str(u): (PR.bezier_expected(u) if self.bezier else 100.0 + 20.0 * u) for u, _t in at}}

    def keyframes(self, c):
        if '"Position"' in c:
            return {"found": True, "supported": True, "error": "Unknown error"}
        if '"Level"' in c:  # holds what it was sent, as Premiere does
            sent = [float(x) for x in re.findall(r"setValueAtKey\(t[01],([0-9.eE+-]+),true\)", c)]
            return {"found": True, "supported": True, "varying": True, "keys": [0, 30 * T], "values": [x * self.level_gain for x in sent], "error": None}
        v = [100.0, 120.0] if '"Scale"' in c else [100.0, 40.0]
        return {"found": True, "supported": True, "varying": True, "keys": [30 * T, 60 * T], "values": v, "error": None}

    def mogrt_list(self, c):
        t = self.text
        return {"found": True, "via": "components", "params": [
            {"comp": 0, "comp_name": "Opacity", "index": 0, "name": "Opacity", "type": "number", "value": self.numbers[(0, 0)], "colour": None},
            {"comp": 2, "comp_name": "Text", "index": 0, "name": "Source Text", "type": "string", "value": t, "len": len(t), "codes": [ord(ch) for ch in t[:24]], "colour": None},
            {"comp": 2, "comp_name": "Text", "index": 1, "name": "Opacity", "type": "number", "value": self.numbers[(2, 1)], "colour": None},
            {"comp": 2, "comp_name": "Text", "index": 2, "name": " ", "type": "number", "value": 0, "colour": None}]
            + ([{"comp": 2, "comp_name": "Text", "index": 3, "name": "Position", "type": "array", "value": list(self.pos), "colour": None}] if self.point else [])}

    def mogrt_set(self, c):
        comp, index = (int(x) for x in re.search(r"_mgprop\(k,(-?\d+),(\d+)\)", c).groups())
        value = json.loads(c[c.index("pr.setValue(") + 12:c.index(",true);out.after=_short(pr.getValue())")])
        self.sets.append((comp, index, value))
        if (comp, index) == (2, 3):  # the point control holds what it is sent
            self.pos = list(value)
            return {"before": [0.5, 0.5], "after": self.pos, "ret": True, "error": None}
        if (comp, index) in self.numbers:
            before = self.numbers[(comp, index)]
            self.numbers[(comp, index)] = before if self.number_clamps else min(float(value), 100.0)
            return {"before": before, "after": self.numbers[(comp, index)], "ret": True, "error": None}
        self.writes += 1
        if self.second_write_fails and self.writes == 2:
            return {"before": self.text, "after": self.text, "ret": 0, "error": None}
        self.text = self.garble(value) if self.garble else value
        return {"before": "x", "after": self.text, "ret": 0, "error": None}

    def mogrt_end(self, c):
        want = int(re.search(r"Number\(k\.start\.ticks\)\+(\d+)\)", c).group(1))
        return {"found": True, "before": 147 * T, "after": want if not self.end_ignored else 147 * T, "error": None}

    def clip_disable(self, c):
        return {"found": True, "before": False, "off": not self.disable_ignored, "back": False, "error": None}

    def ids_write(self, c):
        self.ids = {"name": f"probe a [{PR.LUIGI_ID}]", "node": "n-1"}
        return {"found": True, **self.ids, "marker": PR.LUIGI_ID, "errors": []}

    def ids_read(self, c): return {"found": True, "name": self.ids["name"], "node": "n-2", "markers": [PR.LUIGI_ID], "errors": []}


@pytest.fixture
def work(monkeypatch, tmp_path):
    """A scratch folder of Luigi's own, a template file, no ffmpeg, and no subprocess of any kind allowed."""
    monkeypatch.setattr(PR, "make_media", lambda w: (w / "media").mkdir(parents=True, exist_ok=True) or {})
    monkeypatch.setenv("LUIGI_PREMIERE_OWNED", str(tmp_path / "owned"))

    from luigi.export import e1
    monkeypatch.setattr(e1, "find_preset", lambda: Path("/presets/match.epr"))
    monkeypatch.setattr(ST, "decode", lambda p: played(Path(p).read_bytes().decode().split(":")[1], lonly="native" not in Path(p).name and "roundtrip" not in Path(p).name,
                                                       second="mono" if "writer_mono" in Path(p).name else "lonly"))
    # the stereo test files are written for real (small, pure Python); only ffmpeg is stood in for
    def no_process(*a, **k):
        raise AssertionError("the probe started a process")
    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    (tmp_path / "Basic Title.mogrt").write_bytes(b"not a real template")
    return tmp_path / "owned" / "probe"


def played(mode, lonly=True, secs=6.0, second="lonly"):
    """What an export sounds like for one way of playing the stereo test files: (n, 2) at 48 kHz. `second`: the
    second half holds the left-only file, or ("mono") the one-channel file, which a right playing puts on both sides."""
    t = np.arange(int(secs * ST.SR)) / ST.SR
    a, b = ST.L_GAIN * np.sin(2 * np.pi * ST.L_HZ * t), ST.R_GAIN * np.sin(2 * np.pi * ST.R_HZ * t)
    c = ST.L_GAIN * np.sin(2 * np.pi * (ST.MONO_HZ if second == "mono" else ST.LONLY_HZ) * t)
    first = t < 3.0 if lonly else t < 1e9
    le, ri = np.where(first, a, c), np.where(first, b, c if second == "mono" else 0.0)
    pan = 10 ** (-3 / 20)
    x = {"stereo": (le, ri), "left": (le * pan, le * pan), "right": (ri * pan, ri * pan), "sum": ((le + ri) / 2, (le + ri) / 2), "none": (le * 0, le * 0),
         "swapped": (ri, le), "quiet": (le * 0.5, ri * 0.5), "noright": (le, le * 0), "noleft": (le * 0, ri), "mix": (le + ri * 0.25, ri),
         "mush": (le * 0.3 + ri, ri * 0.3 + le), "leak": (le, np.where(first, ri, c * 10 ** (-10 / 20)))}[mode]
    return np.stack(x, axis=1).astype(np.float32)


def _run(work, allow=False, **kw):
    f = Fake(**kw)
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f, allow_open_projects=allow)
    return f, pr, pr.run()


def _rows(doc):
    out = {k: v for k, v in doc["operations"].items()}
    for t in doc["templates"].values():
        out.update(t["operations"])
    return out


@pytest.mark.parametrize("swap,why", [("nothing", "replace media: FAIL"), ("moves", "times or name changed"), ("lost", "after save, close and reopen")])
def test_the_swap_row_fails_unless_only_the_media_changed_and_it_survives_a_reopen(work, swap, why):
    """bridge.clip.replace_media (B7.7): run by swap.apply itself after the B7.3 rows; Replace Footage that changed
    nothing, that also moved the clip (then put back), or whose change is gone after a reopen is a failed row, and the
    detail keeps no local path, user folder or scratch name."""
    f, pr, doc = _run(work, swap=swap)
    row = _rows(doc)["bridge.clip.replace_media"]
    assert row["status"] == "fail" and why in row["detail"] and str(work) not in row["detail"] and "luigi_probe_" not in row["detail"]
    assert "/Users/" + Path.home().name not in row["detail"] and C.check(doc) == [] and not doc["stopped"]
    assert f.reverted is (swap == "moves")  # a check that failed after the media moved sends it back


def test_the_probe_detail_hides_user_folders_in_any_spelling(work):
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=Fake())
    t = pr._plain("at /Users/someone/x.mov and C:\\Users\\someone\\y.mov and C:/Users/someone/z and luigi_probe_swap")
    assert "someone" not in t and "luigi_probe_" not in t and "<user>" in t


def test_the_swap_row_runs_after_the_b7_3_rows_and_before_the_last_save(work):
    f, pr, doc = _run(work)
    assert _rows(doc)["bridge.clip.replace_media"]["status"] == "pass"
    i_motion = max(i for i, c in enumerate(f.calls) if c == "import_" and i < f.calls.index("replace"))
    after = f.calls[f.calls.index("replace"):]
    assert f.calls.index("replace") > i_motion and after.count("save") == 2 and f.calls[-1] in ("save", "projects")  # the reopen's save, then the last
    assert after.count("close") == 1 and after.index("open") > after.index("close") and "snapshot" in after[after.index("open"):]  # read back after reopen
    assert f.unguarded.count("snapshot") == f.unguarded.count("replace") == 0


def test_a_timeout_in_the_b7_3_rows_leaves_the_swap_row_not_run(work):
    f = Fake()
    real = f.import_

    def import_(c):
        if "luigi_probe_motion.xml" in c:
            raise B.BridgeTimeout("no answer")
        return real(c)
    f.import_ = import_
    doc = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f).run()
    assert _rows(doc)["bridge.clip.replace_media"]["status"] == "not_run" and "replace" not in f.calls


def test_the_b7_3_rows_fail_on_what_premiere_did_not_do(work):
    """Position read at the wrong place, bezier keys that arrived straight, a dip that came out as a dissolve and no
    rotation keys: each its own failed row, and the rest of the run still stands."""
    f, pr, doc = _run(work, motion_pos=((0.5, 0.5), (0.55, 0.45)), bezier=False, dips=("Dip to Black", "Cross Dissolve"), rotation=None)
    st = {k: v["status"] for k, v in _rows(doc).items()}
    assert (st["xml.keyframes.position"], st["xml.keyframes.bezier"], st["xml.transition.dip_white"], st["xml.keyframes.rotation"]) == ("fail",) * 4
    assert (st["xml.keyframes.opacity"], st["xml.transition.dip_black"], st["xml.speed"], st["xml.transition.dissolve"]) == ("pass",) * 4
    assert "mapping.json says frame" in doc["operations"]["xml.keyframes.position"]["detail"] and C.check(doc) == []


def test_probe_run_records_what_the_app_did(work):
    f, pr, doc = _run(work)
    o = _rows(doc)
    st = {k: v["status"] for k, v in o.items()}
    assert C.check(doc) == [] and (doc["version"], doc["build"], doc["bridge"], doc["stopped"]) == ("27.0.1", "7", "cep-extendscript", None)
    for op in ("project.new_save_reopen", "xml.import", "xml.keyframes.scale", "xml.keyframes.level", "xml.keyframes.level.in_point", "xml.transition.dissolve", "xml.speed",
               "xml.keyframes.position", "xml.keyframes.rotation", "xml.keyframes.opacity", "xml.keyframes.bezier", "xml.transition.dip_black", "xml.transition.dip_white",
               "xml.speed.0_5", "xml.speed.2", "xml.speed.0_4", "bridge.clip.replace_media",
               "keyframes.motion.scale", "keyframes.opacity", "keyframes.volume.level", "mogrt.place", "mogrt.params.list",
               "mogrt.text.read", "mogrt.text.write", "mogrt.text.write_twice", "mogrt.text.write_unicode", "mogrt.text.survives_reopen",
               "mogrt.param.number.write", "id.clip_name", "id.sequence_marker"):
        assert st[op] == "pass", (op, o[op])
    assert st["caption.track.create"] == "unverified"  # the call said yes; nothing can read a caption track back
    assert st["keyframes.motion.position"] == "error" and "Unknown error" in o["keyframes.motion.position"]["detail"]
    assert st["id.node_id"] == "fail"  # what the stand-in loses on reopen is reported, not smoothed over
    assert st["mogrt.param.colour.write"] == st["aecomp.import"] == st["id.project_metadata"] == st["project.new_leaves_others_open"] == "not_run"
    assert st["caption.text.edit"] == st["text.native.create"] == st["lumetri.lut.apply"] == "not_available"
    assert set(st) == set(C.ops_for("premiere"))
    # B7.2 rows: the length is set and read back, a clip goes off and on again; this template has no point and no font a script can set
    assert (st["mogrt.duration.set"], st["clip.disable"], st["mogrt.param.point.write"], st["mogrt.text.font.write"]) == ("pass", "pass", "not_run", "not_run")
    assert "147 frames" in o["mogrt.duration.set"]["detail"] and "fontEditValue" in o["mogrt.text.font.write"]["detail"]
    (sha, t), = doc["templates"].items()
    assert sha == C.sha256_file(pr.mogrt) and t["name"] == "Basic Title.mogrt" and set(t["operations"]) == set(C.TEMPLATE_OPS)
    r = o["mogrt.text.read"]
    assert (r["form"], r["raw_type"], r["raw_length"]) == ("JSON with textEditValue", "string", 63) and r["raw_codes"][0] == "007b" and "63 characters" in r["detail"]
    assert PR.text_of(f.text) == "अभी खरीदें" and "wanted 'अभी खरीदें'" in o["mogrt.text.survives_reopen"]["detail"]  # the last words set, non-Latin, after reopen
    assert o["mogrt.text.write_unicode"]["scripts"] == {"accented Latin": "pass", "Devanagari": "pass"}
    n = o["mogrt.param.number.write"]
    assert (n["control"], n["before"], n["set"], n["after"]) == ("Text > Opacity", 100.0, 60.0, 60.0) and f.numbers[(0, 0)] == 100.0  # the clip's own Opacity is left alone
    lv, xl = o["keyframes.volume.level"], o["xml.keyframes.level"]
    assert lv["wanted_db"] == [-6.0, -12.0] and lv["db"] == [-6.0, -12.0] and abs(lv["raw"][0] - 0.089125) < 1e-6 and "-6.00 and -12.00 dB" in lv["detail"]
    assert xl["db"] == [-6.021, -12.041] and abs(xl["raw"][0] - 0.08891397) < 1e-7 and xl["wanted_db"] == [-6.021, -12.041]
    assert f.calls.count("close") == 2 and f.calls.index("close") > f.calls.index("ids_write")  # one reopen after everything is written, one for the swap row's read-back
    assert f.saved == [f.project] * 5 and f.closed == [f.project] * 2  # the only project saved or closed is the probe's own: before the reopen, after the stereo forms, after the B7.3 rows (the speed rows read it), the swap row's reopen, the last
    assert pr.project.parent == Path(os.path.realpath(work)) and pr.project.name.startswith("luigi_probe_")


def test_every_script_after_the_project_is_made_is_guarded_to_it(work):
    f, pr, doc = _run(work)
    assert f.unguarded == ["projects", "open"] * 2  # sent while the scratch project is closed (the reopen, then the swap row's): read the open list, then reopen it
    assert "refused" not in f.calls
    g = PR.guard_js("/a/b c/שלום.prproj")
    assert g.startswith("if(!app.project||") and "throw new Error" in g and g.isascii()


@pytest.mark.parametrize("his", [HIS, str(Path.home() / "Claude code/luigi_b3_run/edit.prproj"), str(Path.home() / "Claude code/client_x/luigi_refs/client.prproj")])
def test_probe_does_not_start_while_any_project_is_open_and_saves_nothing(work, his):
    f = Fake(open_first=[his])
    with pytest.raises(PR.Refused) as e:
        PR.Probe(work, send=f).run()
    assert f.calls == ["version", "projects"] and f.saved == [] and f.closed == [] and f.open_list == [his]
    assert his in str(e.value) and "yourself" in str(e.value) and "Luigi saved nothing" in str(e.value) and not work.exists()


def test_probe_with_other_projects_allowed_never_saves_or_closes_them(work):
    f, pr, doc = _run(work, allow=True, open_first=[HIS])
    assert f.saved == [f.project] * 5 and f.closed == [f.project] * 2 and HIS in f.open_list
    o = _rows(doc)
    assert o["project.new_leaves_others_open"]["status"] == "pass" and o["project.new_save_reopen"]["status"] == "pass"


def test_probe_refuses_an_unknown_version_and_a_folder_that_is_not_luigis(work, tmp_path):
    f = Fake(version=None)
    with pytest.raises(PR.Refused, match="did not report its version"):
        PR.Probe(work, send=f).run()
    assert f.calls == ["version"]
    f = Fake()
    with pytest.raises(PR.Refused, match="not one of Luigi's folders"):
        PR.Probe(tmp_path / "somewhere", send=f).run()
    assert f.calls == [] and not (tmp_path / "somewhere").exists()


def test_probe_through_a_symlinked_work_folder(work, tmp_path):
    work.mkdir(parents=True)
    link = tmp_path / "owned" / "via"
    link.symlink_to(work)
    f, pr, doc = _run(link)
    assert doc["stopped"] is None and _rows(doc)["project.new_save_reopen"]["status"] == "pass" and Path(f.project).parent == Path(os.path.realpath(work))


def test_a_close_that_does_nothing_is_not_a_pass(work):
    f, pr, doc = _run(work, close_works=False)
    o = _rows(doc)
    assert o["project.new_save_reopen"]["status"] == "fail" and "still lists the scratch project as open" in o["project.new_save_reopen"]["detail"]
    assert "open" not in f.calls and doc["stopped"] == "project.new_save_reopen"  # never reopened over itself
    for op in ("id.clip_name", "id.node_id", "id.sequence_marker", "mogrt.text.survives_reopen"):
        assert o[op]["status"] == "not_run"
    with pytest.raises(ValueError, match="did not finish"):
        C.save(doc, work)


def test_probe_reports_a_text_that_cannot_be_set_twice(work):
    _, _, doc = _run(work, second_write_fails=True, text_json=False)
    o = _rows(doc)
    assert o["mogrt.text.read"]["form"] == "plain string" and o["mogrt.text.write"]["status"] == "pass" and o["mogrt.text.write_twice"]["status"] == "fail"
    assert o["mogrt.text.write_unicode"]["status"] == "pass" and o["mogrt.text.survives_reopen"]["status"] == "pass" and "अभी" in o["mogrt.text.survives_reopen"]["detail"]


def test_probe_reports_xml_features_premiere_drops_or_changes(work):
    _, _, doc = _run(work, speed=1, transitions=0, xml_keys=None)
    o = _rows(doc)
    assert [o[k]["status"] for k in ("xml.keyframes.scale", "xml.keyframes.level", "xml.transition.dissolve", "xml.speed")] == ["fail"] * 4
    assert o["xml.import"]["status"] == "pass"
    _, _, doc = _run(work, xml_keys=(100, 100))  # two keys arrive, with the wrong values
    o = _rows(doc)
    assert o["xml.keyframes.scale"]["status"] == "fail" and "the XML says 100 and 120" in o["xml.keyframes.scale"]["detail"] and o["xml.keyframes.level"]["status"] == "pass"


def test_probe_stops_when_premiere_stops_answering(work):
    f, pr, doc = _run(work, stall_on="mogrt_place")
    o = _rows(doc)
    assert doc["stopped"] == "mogrt.place" and o["mogrt.place"]["status"] == "error" and "did not answer" in o["mogrt.place"]["detail"]
    assert f.calls[-1] == "mogrt_place" and f.saved == [] and f.closed == []  # nothing more was sent: no save, no close, no reopen behind a dialog
    for op in ("mogrt.text.write", "id.clip_name", "mogrt.text.survives_reopen", "project.new_save_reopen"):
        assert o[op]["status"] == "not_run"
    assert o["xml.import"]["status"] == "pass" and any("may be showing a dialog" in n for n in doc["notes"]) and C.check(doc) == []


@pytest.mark.parametrize("at", ["import_", "mogrt_place", "ids_write", "save", "close"])
def test_probe_touches_nothing_when_someone_switches_project(work, at):
    f = Fake()
    f.switch_before = at
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f)
    doc = pr.run()
    i = f.calls.index("refused")
    assert f.calls[i:] == ["refused", "projects"]  # the script threw before doing anything; one read to say why; then nothing
    assert HIS not in f.saved and HIS not in f.closed and f.closed == [] and "open" not in f.calls
    assert doc["stopped"] == "the active project changed" and any("client.prproj" in n and "nothing was sent to it" in n for n in doc["notes"])
    assert _rows(doc)["project.new_save_reopen"]["status"] != "pass" and C.check(doc) == []


def test_a_project_opened_while_the_scratch_project_is_closed_is_not_opened_over(work):
    f = Fake()
    real_close = f.close

    def close_then_he_opens(c):
        r = real_close(c)
        f.open_list.append(HIS)
        f.active = HIS
        return r
    f.close = close_then_he_opens
    doc = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f).run()
    assert "open" not in f.calls and doc["stopped"] == "project.new_save_reopen" and HIS not in f.saved and f.closed == [f.project]


def test_probe_stops_when_new_project_does_not_become_active(work):
    f = Fake(open_first=[HIS], new_becomes_active=False)
    doc = PR.Probe(work, send=f, allow_open_projects=True).run()
    assert f.calls == ["version", "projects", "new"] and _rows(doc)["project.new_save_reopen"]["status"] == "fail" and doc["stopped"]
    assert not any(r["status"] == "pass" for r in _rows(doc).values()) and f.saved == []


BAD_OPEN = [
    {"active": HIS, "open": [], "count": 0, "error": None},                       # the list is empty but a project is active
    {"active": None, "open": [], "count": None, "error": None},                   # no count
    {"active": None, "open": [], "count": 0, "error": "open list: Error: boom"},  # the read threw inside Premiere
    {"active": None, "open": [HIS], "count": 0, "error": None},                   # the numbers do not add up
    {"active": None, "open": [], "count": "0", "error": None},
    {"active": None, "open": [], "count": True, "error": None},
    {"open": []}, {}, None, "EvalScript error.", 0, [],
]


@pytest.mark.parametrize("answer", BAD_OPEN)
@pytest.mark.parametrize("allow", [False, True])
def test_an_open_list_that_cannot_be_trusted_is_a_refusal(work, answer, allow, capsys, monkeypatch):
    if allow and isinstance(answer, dict) and answer.get("active") == HIS:
        pytest.skip("with the flag, an open project is allowed; an untrustworthy answer is still not")
    f = Fake(open_answer=lambda: answer)
    with pytest.raises(PR.Refused):
        PR.Probe(work, send=f, allow_open_projects=allow).run()
    assert f.calls == ["version", "projects"] and f.saved == [] and not work.exists()  # newProject was never sent
    f = Fake(open_answer=lambda: answer)
    monkeypatch.setattr(B, "available", lambda timeout=3: True)
    monkeypatch.setattr(B, "jsx", f)
    assert cli.cmd_probe(_args(work, allow_open_projects=allow)) == 2 and "new" not in f.calls  # and the command says so, it does not crash
    assert "refused" in capsys.readouterr().out


def test_read_open():
    assert PR.read_open({"active": None, "open": [], "count": 0, "error": None}) == ([], None, None)
    assert PR.read_open({"active": "/a.prproj", "open": ["/b.prproj", "/a.prproj"], "count": 2, "error": None}) == (["/b.prproj", "/a.prproj"], "/a.prproj", None)
    for odd in ({"active": "/a.prproj", "open": ["/a.prproj", ""], "count": 2}, {"active": None, "open": ["undefined"], "count": 1}, {"active": None, "open": [None], "count": 1},
                {"active": "/c.prproj", "open": ["/a.prproj"], "count": 1}, {"active": "undefined", "open": ["/a.prproj"], "count": 1}, {"active": "/a.prproj", "open": [], "count": 0}):
        assert PR.read_open({"error": None, **odd})[2], odd  # with or without --allow-open-projects: an answer like this is never trusted
    for bad in BAD_OPEN[1:]:
        assert PR.read_open(bad)[2], bad
    body = PR.OPEN[len(J.SHIM):]
    assert "catch(e){}" not in body and "error:err" in body and "n=null" in body  # a failed read is reported, and the count starts unknown, not 0
    assert "app.project" not in PR.APP[len(J.SHIM):]  # the version is asked without needing a project


def test_an_unreadable_open_list_after_close_stops_without_reopening(work):
    f = Fake()
    real = f.projects
    f.projects = lambda c: {"active": None, "open": [], "count": 0, "error": "open list: Error"} if f.closed else real(c)
    doc = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f).run()
    o = _rows(doc)
    assert "open" not in f.calls and doc["stopped"] == "project.new_save_reopen" and o["project.new_save_reopen"]["status"] == "fail"
    assert o["id.clip_name"]["status"] == o["mogrt.text.survives_reopen"]["status"] == "not_run"


def test_a_stall_while_writing_the_ids_stops_the_run_cleanly(work):
    f, pr, doc = _run(work, stall_on="ids_write")
    o = _rows(doc)
    assert doc["stopped"] == "writing the ids" and any("writing the ids" in n and "may be showing a dialog" in n for n in doc["notes"])
    assert f.calls[-1] == "ids_write" and f.saved == [] and f.closed == [] and C.check(doc) == []
    assert o["project.new_save_reopen"]["status"] == o["id.clip_name"]["status"] == "not_run" and o["xml.import"]["status"] == "pass"
    with pytest.raises(ValueError, match="did not finish"):
        C.save(doc, work)


@pytest.mark.parametrize("stall", ["version", "projects", "new", "import_", "inspect", "seq_detail", "keyframes", "caption", "mogrt_place", "mogrt_list", "mogrt_set",
                                   "ids_write", "save", "close", "open", "ids_read"])
def test_a_stall_anywhere_never_crashes_and_sends_nothing_more(work, stall):
    f = Fake(stall_on=stall)
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f)
    if stall in ("version", "projects"):
        with pytest.raises(B.BridgeTimeout):  # before anything is made: the command reports "did not start"
            pr.run()
        return
    doc = pr.run()
    assert doc["stopped"] and f.calls[-1] == stall and f.calls.count(stall) == 1 + f.calls[:-1].count(stall) and C.check(doc) == []


@pytest.mark.parametrize("ret", [True, 0, None, False, "undefined"])
def test_the_save_is_judged_by_the_file_not_by_what_the_call_returns(work, ret):
    _, _, doc = _run(work, save_returns=ret)
    o = _rows(doc)
    assert o["project.new_save_reopen"]["status"] == "pass" and o["id.clip_name"]["status"] == "pass" and doc["stopped"] is None


def test_a_save_that_writes_nothing_is_a_fail_and_the_project_is_not_closed(work):
    f, _, doc = _run(work, save_writes=False)
    o = _rows(doc)
    assert o["project.new_save_reopen"]["status"] == "fail" and "is not on disk" in o["project.new_save_reopen"]["detail"]
    assert "close" not in f.calls and "open" not in f.calls and o["id.clip_name"]["status"] == "not_run"


def test_levels_are_judged_in_db(work):
    for kw, op in (({"xml_level": (0.5, 0.25)}, "xml.keyframes.level"),              # gain passed through unscaled: about +9 dB, not -6
                   ({"xml_level": (0.08891397, 0.08891397)}, "xml.keyframes.level"),  # second key wrong
                   ({"level_gain": 1.03}, "keyframes.volume.level")):                 # a quarter of a dB out
        _, _, doc = _run(work, **kw)
        o = _rows(doc)
        assert o[op]["status"] == "fail" and "within 0.1 dB: no" in o[op]["detail"] and len(o[op]["raw"]) == len(o[op]["db"]) == 2, (kw, o[op])
    _, _, doc = _run(work, level_gain=1.005)  # 0.04 dB: inside the tolerance
    assert _rows(doc)["keyframes.volume.level"]["status"] == "pass"
    assert PR.judge_level({"found": True, "varying": True, "keys": [0, 1], "values": [0, "x"]}, -6, -12)["status"] == "fail"
    assert PR.judge_level({"found": True, "varying": True, "keys": [0, 1], "values": [0, 0.04]}, -6, -12)["status"] == "fail"  # silence is -inf dB, not a crash
    assert PR.judge_level({"error": "boom"}, -6, -12)["status"] == "error" and PR.judge_level({"found": True, "varying": False}, -6, -12)["status"] == "fail"


def test_the_level_conversion_lives_in_one_place():
    assert abs(J.level_from_db(0) - 0.17782794) < 1e-8 and J.level_from_db(15) == 1.0 and abs(J.level_from_db(-6) - 0.08912509) < 1e-8
    for db in (-60, -12, -6, 0, 3.5, 15):
        assert abs(J.db_from_level(J.level_from_db(db)) - db) < 1e-9
    assert abs(J.db_from_gain(0.5) + 6.0206) < 1e-4 and J.db_from_gain(1) == 0 and J.db_from_gain(0) == float("-inf") and J.db_from_level(0) == float("-inf")
    assert abs(J.db_from_level(0.08891399949789) - J.db_from_gain(0.5)) < 0.001  # what Premiere 27.0.1 held for an XML gain of 0.5 on 11 Dec 2026
    assert abs(J.db_from_level(0.5) - 8.98) < 0.01                                # and why a raw 0.5 was never -6 dB


def test_a_number_control_is_the_templates_own_and_set_inside_its_range(work):
    f, _, doc = _run(work)
    assert [x for x in f.sets if x[:2] in f.numbers] == [(2, 1, 60.0)]
    _, _, doc = _run(work, number_clamps=True)  # a control that really does not take the value is a real fail
    n = _rows(doc)["mogrt.param.number.write"]
    assert n["status"] == "fail" and n["after"] == 100.0
    own = {"comp": 2, "comp_name": "Text", "index": 5, "colour": None, "type": "number"}
    text = {"comp": 2, "index": 0}
    clip_level = [{**own, "comp": 0, "comp_name": "Opacity", "name": "Opacity", "value": 100}, {**own, "comp": 1, "comp_name": "Motion", "name": "Scale", "value": 100},
                  {**own, "comp": 5, "comp_name": "Time Remapping", "name": "Speed", "value": 100}, {**own, "comp": 6, "comp_name": "Anything New", "name": "Amount", "value": 50}]
    assert PR.pick_number(clip_level, text) is None  # allowed by where it sits, not by a list of names to avoid
    assert PR.pick_number(clip_level + [{**own, "name": "Size", "value": 80}], text)[0]["name"] == "Size"
    assert PR.pick_number([{**own, "name": "Opacity", "value": 100}], None) is None  # no text control: nothing says which component is the template's
    assert PR.pick_number([{**own, "name": " ", "value": 50}, {**own, "name": "start", "value": 0}, {**own, "name": "Uniform", "type": "boolean", "value": True}], text) is None
    assert PR.pick_number([{**own, "name": "Scale", "value": 100}], text)[1] == 60.0 and PR.pick_number([{**own, "name": "Rotation", "value": 0}], text)[1] == 15.0
    assert PR.pick_number([{**own, "name": "Scale", "value": 1.0}], text)[1] == 0.6  # a control that runs 0 to 1 is not sent to 60
    assert PR.pick_number([{**own, "name": "Size", "value": 80}], text)[1] == 48.0 and PR.pick_number([{**own, "name": "Size", "value": "x"}], text) is None
    assert PR.pick_number([{**own, "comp": -1, "comp_name": "Opacity", "name": "Tint Amount", "value": 30}])[1] == 18.0  # via getMGTComponent every control is the template's
    _, _, doc = _run(work, text_json=False)
    f2 = Fake()
    f2.mogrt_list = lambda c: {"found": True, "via": "components", "params": [p for p in Fake.mogrt_list(f2, c)["params"] if p["type"] == "string" or p["comp"] == 0]}
    doc = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f2).run()
    assert _rows(doc)["mogrt.param.number.write"]["status"] == "not_run" and f2.numbers[(0, 0)] == 100.0


def test_survives_reopen_never_passes_on_nothing(work):
    f = Fake()
    pr = PR.Probe(work, mogrt=work.parent.parent / "Basic Title.mogrt", send=f)
    real_reopen = pr.p_reopen

    def reopen_with_nothing_read_before():
        pr.mg_now = None  # as if the last write's read-back had come back empty
        real = f.mogrt_list
        f.mogrt_list = lambda c: {"found": True, "via": "components", "params": [{**p, "value": 7} if p["type"] == "string" else p for p in real(c)["params"]]}
        real_reopen()
    pr.p_reopen = reopen_with_nothing_read_before
    o = _rows(pr.run())
    assert o["mogrt.text.write"]["status"] == "pass" and o["mogrt.text.survives_reopen"]["status"] == "fail" and "was not read back" in o["mogrt.text.survives_reopen"]["detail"]


def test_keys_that_arrive_with_no_values_are_a_fail_not_a_crash():
    k = {"found": True, "varying": True, "keys": [0, 1], "values": []}
    assert PR.judge_level(k, -6, -12)["status"] == "fail" and "0 values" in PR.judge_level(k, -6, -12)["detail"] and PR.judge_keys(k, 1, 2)["status"] == "fail"
    assert abs(J.gain_from_db(-6) - 0.5012) < 1e-4 and abs(J.db_from_gain(J.gain_from_db(3.5)) - 3.5) < 1e-9 and "gain_from_db" in P.set_level.__code__.co_names


def test_text_raw_form_and_non_latin_writes(work):
    assert PR.raw_text({"type": "string", "value": "\u017c", "len": 1, "codes": [0x17C]}) == {"form": "plain string", "raw_type": "string", "raw_length": 1, "raw_codes": ["017c"]}
    assert PR.raw_text({"type": "string", "value": "[1]"})["form"] == "JSON list" and PR.raw_text({"type": "null", "value": None})["form"] == "not a string"
    f, _, doc = _run(work, garble=lambda v: v.encode("utf-8").decode("latin-1") if not v.isascii() else v)  # Premiere hands back mojibake for non-ASCII
    o = _rows(doc)
    assert o["mogrt.text.write"]["status"] == o["mogrt.text.write_twice"]["status"] == "pass" and o["mogrt.text.write_unicode"]["status"] == "fail"
    assert o["mogrt.text.write_unicode"]["scripts"] == {"accented Latin": "fail", "Devanagari": "fail"} and "accented Latin: set 'Crème" in o["mogrt.text.write_unicode"]["detail"]
    assert o["mogrt.text.survives_reopen"]["status"] == "pass"  # judged against what the control held before the close, whatever that was
    f, _, doc = _run(work, second_write_fails=True)
    o = _rows(doc)
    assert o["mogrt.text.write_twice"]["status"] == "fail" and o["mogrt.text.write_unicode"]["status"] == "pass"  # still probed: the first write worked
    assert all(json.dumps(PR._fill(PR.MOGRT_SET, seq="s", track=1, at=0, comp=2, index=0, mode="value", value=w)).isascii() for _, w in PR.UNICODE_TEXTS)


# ---------------------------------------------------------------- closing the scratch project a run left open
@pytest.fixture
def left_open(work):
    """A finished probe run: its scratch project open and active in the stand-in, its last_probe.json on disk."""
    f, pr, doc = _run(work)
    (work / "last_probe.json").write_text(json.dumps(doc), encoding="utf-8")
    assert f.open_list == [f.project] and f.active == f.project
    f.calls.clear(), f.saved.clear(), f.closed.clear()
    return f, work


def test_close_scratch_closes_exactly_the_probes_project(left_open, capsys, monkeypatch):
    f, work = left_open
    mine = f.project
    assert PR.last_scratch(work) == Path(mine)
    r = PR.close_scratch(work, f)
    assert r["closed"] is True and f.calls == ["projects", "close", "projects"] and f.closed == [mine] and f.open_list == [] and "refused" not in f.calls
    with pytest.raises(PR.Refused, match="no project"):  # a second time there is nothing to close
        PR.close_scratch(work, f)
    assert f.closed == [mine]
    f.open(None)
    f.calls.clear()
    monkeypatch.setattr(B, "available", lambda timeout=3: True)
    monkeypatch.setattr(B, "jsx", f)
    assert cli.cmd_probe_close(SimpleNamespace(work=str(work), timeout=5)) == 0 and "closed: luigi_probe_" in capsys.readouterr().out
    assert cli.cmd_probe_close(SimpleNamespace(work=str(work), timeout=5)) == 2 and "refused" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["his_also_open", "his_active", "his_only", "another_probe_file", "nothing_open"])
def test_close_scratch_refuses_unless_it_is_the_one_project_open_and_active(left_open, case):
    f, work = left_open
    mine = f.project
    other = str(Path(mine).with_name("luigi_probe_20200101-000000.prproj"))
    Path(other).write_bytes(b"x")
    f.open_list, f.active = {"his_also_open": ([HIS, mine], mine), "his_active": ([mine, HIS], HIS), "his_only": ([HIS], HIS),
                             "another_probe_file": ([other], other), "nothing_open": ([], None)}[case]
    before = list(f.open_list)
    with pytest.raises(PR.Refused, match="Nothing was closed"):
        PR.close_scratch(work, f)
    assert f.calls == ["projects"] and f.closed == [] and f.saved == [] and f.open_list == before


@pytest.mark.parametrize("answer", BAD_OPEN + [{"active": "MINE", "open": ["MINE", None], "count": 2, "error": None}, {"active": HIS, "open": ["MINE"], "count": 1, "error": None}])
def test_close_scratch_refuses_on_an_answer_it_cannot_trust(left_open, answer):
    f, work = left_open
    if isinstance(answer, dict):
        answer = json.loads(json.dumps(answer).replace("MINE", f.project))
    f.projects = lambda c: answer
    with pytest.raises(PR.Refused):
        PR.close_scratch(work, f)
    assert "close" not in f.calls and f.closed == []


def test_close_scratch_refuses_what_is_not_the_probes(left_open, tmp_path, monkeypatch, capsys):
    f, work = left_open
    doc = json.loads((work / "last_probe.json").read_text(encoding="utf-8"))

    def refused(notes, match, folder=work):
        (work / "last_probe.json").write_text(json.dumps({**doc, "notes": notes}), encoding="utf-8")
        f.calls.clear()
        with pytest.raises(PR.Refused, match=match):
            PR.close_scratch(folder, f)
        assert f.calls == [] and f.closed == []  # nothing at all was sent
    outside = tmp_path / "elsewhere" / "luigi_probe_20261211-115534.prproj"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    client = work / "client.prproj"
    client.write_bytes(b"x")
    sub_ = work / "deeper" / "luigi_probe_20261211-115534.prproj"
    sub_.parent.mkdir()
    sub_.write_bytes(b"x")
    refused([f"scratch project: {outside}"], "not directly inside")
    refused([f"scratch project: {sub_}"], "not directly inside")
    refused([f"scratch project: {client}"], "not a probe scratch project name")
    refused([f"scratch project: {HIS}"], "not a probe scratch project name")
    refused([f"scratch project: {work / 'luigi_probe_20990101-000000.prproj'}"], "not on disk")
    refused([f"scratch project: {work / '../probe/luigi_probe_x.prproj'}"], "not a probe scratch project name")
    refused([], "names 0 scratch projects")
    refused([f"scratch project: {f.project}"] * 2, "names 2 scratch projects")
    (work / "last_probe.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(PR.Refused, match="no readable last_probe.json"):
        PR.close_scratch(work, f)
    with pytest.raises(PR.Refused, match="not one of Luigi's folders"):
        PR.close_scratch(tmp_path / "elsewhere", f)
    assert f.calls == []
    monkeypatch.setattr(B, "available", lambda timeout=3: True)
    monkeypatch.setattr(B, "jsx", f)
    assert cli.cmd_probe_close(SimpleNamespace(work=str(tmp_path / "elsewhere"), timeout=5)) == 2 and f.calls == []


def test_close_scratch_when_the_close_does_nothing_times_out_or_he_switches(left_open, capsys, monkeypatch):
    f, work = left_open
    f.close_works = False
    r = PR.close_scratch(work, f)
    assert r["closed"] is False and "still lists" in r["detail"] and f.calls == ["projects", "close", "projects"]
    f.close_works, f.stall_on = True, "close"
    f.calls.clear()
    with pytest.raises(B.BridgeTimeout):
        PR.close_scratch(work, f)
    assert f.calls == ["projects", "close"] and f.closed == []  # nothing after the timeout
    monkeypatch.setattr(B, "available", lambda timeout=3: True)
    monkeypatch.setattr(B, "jsx", f)
    f.calls.clear()
    assert cli.cmd_probe_close(SimpleNamespace(work=str(work), timeout=5)) == 1 and f.calls == ["projects", "close"] and "sent nothing more" in capsys.readouterr().out
    f.stall_on, f.switch_before = None, "close"  # he opens his own project between the check and the close
    f.calls.clear()
    r = PR.close_scratch(work, f)
    assert r["closed"] is False and f.calls == ["projects", "refused", "projects"] and f.closed == [] and HIS in f.open_list and f.saved == []
    assert "the close script threw" in r["detail"] and "still lists" in r["detail"] and "client.prproj" in r["detail"]  # the list was read again before reporting
    f.switch_before = None
    f.open_list, f.active = [f.project], f.project
    real = f.projects
    f.projects = lambda c: real(c) if not f.closed else {"active": None, "open": [], "count": None, "error": "open list: Error"}
    assert PR.close_scratch(work, f)["closed"] is None
    # the read after the close fails outright (a script error, a dropped bridge, a timeout): the close was sent, so the answer is "not known", exit 1
    for err in (B.BridgeError("EvalScript error."), B.BridgeUnavailable("connection refused"), B.BridgeTimeout("Premiere did not answer within 5 s")):
        f.open_list, f.active = [f.project], f.project
        f.closed.clear(), f.calls.clear()

        def after_close_fails(c, err=err):
            if f.closed:
                raise err
            return real(c)
        f.projects = after_close_fails
        assert cli.cmd_probe_close(SimpleNamespace(work=str(work), timeout=5)) == 1
        out = capsys.readouterr().out
        assert out.startswith("not known: ") and "Nothing more was sent" in out and f.calls == ["projects", "close", "projects"]
    (work / "last_probe.json").unlink()
    monkeypatch.setattr(B, "available", lambda timeout=3: pytest.fail("Premiere was asked before the run's record was checked"))
    assert cli.cmd_probe_close(SimpleNamespace(work=str(work), timeout=5)) == 2


# ---------------------------------------------------------------- the commands
@pytest.fixture
def live(work, monkeypatch, tmp_path):
    """`luigi premiere probe` wired to the stand-in, recording into a folder of the test's own."""
    f = Fake()
    monkeypatch.setattr(B, "available", lambda timeout=3: True)
    monkeypatch.setattr(B, "jsx", f)
    monkeypatch.setattr(C, "DIR", tmp_path / "tables")
    return f


def _args(work, **kw):
    return SimpleNamespace(**{"work": str(work), "mogrt": str(work.parent.parent / "Basic Title.mogrt"), "timeout": 5, "record": False, "allow_open_projects": False, **kw})


def test_cli_exit_codes_and_what_is_written(work, live, capsys, tmp_path):
    assert cli.cmd_probe(_args(work)) == 1  # ran to the end, one operation errored (Position)
    out = capsys.readouterr().out
    assert "not recorded in the repo" in out and (work / "last_probe.json").is_file() and not (tmp_path / "tables").exists()
    live.__init__()
    assert cli.cmd_probe(_args(work, record=True)) == 1
    assert "recorded:" in capsys.readouterr().out and C.tested("xml.import", **KEY, folder=tmp_path / "tables")
    assert cli.cmd_capabilities(SimpleNamespace()) == 0 and "Template Basic Title.mogrt" in capsys.readouterr().out


def test_cli_does_not_record_a_stopped_run_over_a_good_table(work, live, capsys, tmp_path):
    assert cli.cmd_probe(_args(work, record=True)) == 1
    before = (tmp_path / "tables" / C.file_name("premiere", "27.0.1", "7", "mac")).read_text(encoding="utf-8")
    live.__init__(stall_on="import_")
    assert cli.cmd_probe(_args(work, record=True)) == 1
    assert "nothing is recorded" in capsys.readouterr().out
    assert (tmp_path / "tables" / C.file_name("premiere", "27.0.1", "7", "mac")).read_text(encoding="utf-8") == before


def test_cli_second_template_fills_in(work, live, tmp_path):
    cli.cmd_probe(_args(work, record=True))
    other = tmp_path / "luigi_cta.mogrt"
    other.write_bytes(b"another template")
    live.__init__(second_write_fails=True)
    cli.cmd_probe(_args(work, record=True, mogrt=str(other)))
    d = C.load("premiere", "27.0.1", "7", "mac", tmp_path / "tables")
    a, b = C.sha256_file(tmp_path / "Basic Title.mogrt"), C.sha256_file(other)
    assert set(d["templates"]) == {a, b}
    assert C.tested("mogrt.text.write_twice", **KEY, template=a, folder=tmp_path / "tables") and not C.tested("mogrt.text.write_twice", **KEY, template=b, folder=tmp_path / "tables")


def test_cli_refusals_exit_2_and_write_nothing(work, live, capsys, tmp_path, monkeypatch):
    outside = tmp_path / "somewhere"
    assert cli.cmd_probe(_args(outside)) == 2 and not outside.exists() and live.calls == []
    assert "refused" in capsys.readouterr().out
    live.__init__(open_first=[HIS])
    assert cli.cmd_probe(_args(work, record=True)) == 2 and not work.exists() and not (tmp_path / "tables").exists() and live.saved == []
    assert HIS in capsys.readouterr().out
    monkeypatch.setattr(B, "available", lambda timeout=3: False)
    live.__init__()
    assert cli.cmd_probe(_args(work)) == 2 and live.calls == [] and not work.exists()
    out = capsys.readouterr().out
    assert "not running" in out and "Luigi does not launch it" in out


def test_cli_record_writes_nothing_local_into_the_repo_table(work, live, tmp_path):
    cli.cmd_probe(_args(work, record=True))
    last = json.loads((work / "last_probe.json").read_text(encoding="utf-8"))
    assert any(n.startswith("scratch project: ") for n in last["notes"])  # the run's own file keeps where its project is
    text = (tmp_path / "tables" / C.file_name("premiere", "27.0.1", "7", "mac")).read_text(encoding="utf-8")
    assert str(tmp_path) not in text and str(Path.home()) not in text and Path.home().name not in text and "luigi_probe_" not in text and json.loads(text)["notes"] == []


def test_probe_record_from_a_finished_runs_file(work, live, tmp_path, capsys):
    cli.cmd_probe(_args(work))  # not recorded
    src = work / "last_probe.json"
    assert not (tmp_path / "tables").exists()
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc["probe_commit"] = None
    src.write_text(json.dumps(doc), encoding="utf-8")
    assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit="f639c7e")) == 0 and live.calls.count("version") == 1  # Premiere was not asked anything more
    d = C.load("premiere", "27.0.1", "7", "mac", tmp_path / "tables")
    assert d["probe_commit"] == "f639c7e" and d["notes"] == [] and C.tested("xml.import", **KEY, folder=tmp_path / "tables")
    capsys.readouterr()
    doc["probe_commit"] = "a" * 40
    src.write_text(json.dumps(doc), encoding="utf-8")
    assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit="f639c7e")) == 2 and "not f639c7e" in capsys.readouterr().out
    for bad in ({**doc, "stopped": "x"}, {**doc, "version": None}, []):
        src.write_text(json.dumps(bad), encoding="utf-8")
        assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit=None)) == 2
    src.write_text("{", encoding="utf-8")
    assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit=None)) == 2
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "last_probe.json").write_text(json.dumps(doc), encoding="utf-8")
    (work / "copy.json").write_text(json.dumps(doc), encoding="utf-8")
    assert cli.cmd_probe_record(SimpleNamespace(source=str(other / "last_probe.json"), commit=None)) == 2
    assert cli.cmd_probe_record(SimpleNamespace(source=str(work / "copy.json"), commit=None)) == 2
    src.unlink()
    src.symlink_to(other / "last_probe.json")  # a link in Luigi's folder to a file outside it
    assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit=None)) == 2
    src.unlink()
    src.mkdir()  # not a file at all
    assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit=None)) == 2
    src.rmdir()
    src.write_text(json.dumps(doc), encoding="utf-8")
    src.chmod(0)
    try:
        assert cli.cmd_probe_record(SimpleNamespace(source=str(src), commit=None)) == 2 and "cannot be read" in capsys.readouterr().out.splitlines()[-1]
    finally:
        src.chmod(0o644)


def test_capabilities_command_with_nothing_recorded(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(C, "DIR", tmp_path / "none")
    assert cli.cmd_capabilities(SimpleNamespace()) == 0 and "no app version has been probed yet" in capsys.readouterr().out


# ---------------------------------------------------------------- live Premiere (opt in)
@pytest.mark.premiere
def test_live_probe():
    if os.environ.get("LUIGI_PREMIERE") != "1" or not B.available():
        pytest.skip("Premiere with the Luigi bridge: set LUIGI_PREMIERE=1 with Premiere open and no project open")
    doc = PR.Probe(Path.home() / "Claude code/luigi_b7_work/probe_test").run()  # Refused when a project is open
    assert C.check(doc) == [] and doc["operations"]["project.new_save_reopen"]["status"] == "pass" and doc["operations"]["xml.import"]["status"] == "pass"


# ---------------------------------------------------------------- stereo: the forms, the measure, the step
def _st_xml(form):
    return ST.form_xml(form, PR.SEQ_FRAMES, PR.FPS, PR.MEDIA_FRAMES, "/root")


def _audio_of(xml):
    return ST._audio(ET.fromstring(xml.split("<!DOCTYPE xmeml>", 1)[1]))


def test_stereo_forms_differ_only_in_what_they_claim_to():
    one = _audio_of(_st_xml("single"))
    (tr,) = one.findall("track")
    assert tr.attrib == {} and [c.findtext("name") for c in tr.findall("clipitem")] == ["probe lr", "probe lonly"]
    assert not list(one.iter("sourcetrack")) and not list(one.iter("link")) and one.findtext("numOutputChannels") == "2"  # what Luigi writes today
    src = _audio_of(_st_xml("sourcetrack"))
    assert [c.findtext("sourcetrack/trackindex") for c in src.iter("clipitem")] == ["1", "1"] and src.find("track").attrib == {} and len(src.findall("track")) == 1
    typ = _audio_of(_st_xml("tracktype"))
    assert typ.find("track").attrib == {"premiereTrackType": "Stereo"} and not list(typ.iter("sourcetrack")) and len(typ.findall("track")) == 1
    for form, typed in (("pair", True), ("monopair", False)):
        au = _audio_of(_st_xml(form))
        t1, t2 = au.findall("track")
        assert [t.findtext("outputchannelindex") for t in (t1, t2)] == ["1", "2"]
        assert (t1.get("premiereTrackType"), t1.get("currentExplodedTrackIndex"), t2.get("currentExplodedTrackIndex"), t1.get("totalExplodedTrackCount")) == (
            ("Stereo", "0", "1", "2") if typed else (None, None, None, None))
        for n, t in enumerate((t1, t2)):
            cs = t.findall("clipitem")
            assert [c.findtext("name") for c in cs] == ["probe lr", "probe lonly"] and [c.findtext("sourcetrack/trackindex") for c in cs] == [str(n + 1)] * 2
            assert [c.get("premiereChannelType") for c in cs] == (["stereo"] * 2 if typed else [None] * 2)
            assert [[f.findtext("effect/parameter/value") for f in c.findall("filter") if f.findtext("effect/effectid") == "audiopan"] for c in cs] == (
                [[], []] if typed else [[str((-1, 1)[n])]] * 2)
            for j, c in enumerate(cs):  # each clip links to both clips of its pair, by id, track and place
                assert [(k.findtext("linkclipref"), k.findtext("trackindex"), k.findtext("clipindex")) for k in c.findall("link")] == [
                    (c.get("id")[:-1] + "L", "1", str(j + 1)), (c.get("id")[:-1] + "R", "2", str(j + 1))]
        ids = [c.get("id") for c in au.iter("clipitem")]
        assert len(set(ids)) == 4 and len(t1.find("clipitem/file")) > 0 and len(t2.find("clipitem/file")) == 0  # the file written once, referred to once
        assert t1.find("clipitem/file").get("id") == t2.find("clipitem/file").get("id")
    for form in ST.KEYED:
        au = _audio_of(_st_xml(form))
        keys = [[(k.findtext("when"), k.findtext("value")) for k in c.iter("keyframe")] for c in au.iter("clipitem")]
        assert keys == [[("0", "0.5"), ("60", "0.25")], [], [("0", "0.5"), ("60", "0.25")], []]  # on both clips of the left/right file, on no other
    assert set(ST.BUILD) == set(ST.FORMS) | set(ST.KEYED) | set(ST.MONO) and set(ST.ROWS) <= set(C.OPERATIONS) and len(ST.ROWS) == 11
    # the writer's forms are the writer's own XML, as it ships
    seq = ST.sequence(ST.seq_name("writer"), PR.SEQ_FRAMES, PR.FPS, PR.MEDIA_FRAMES)
    assert _st_xml("writer") != X.to_xml(seq, "/root")  # the writer's forms link the left/right clip to its shot, as packages do
    seq = ST.sequence(ST.seq_name("writer"), PR.SEQ_FRAMES, PR.FPS, PR.MEDIA_FRAMES, linked=True)
    assert _st_xml("writer") == X.to_xml(seq, "/root") and _audio_of(_st_xml("writer")).find("outputs") is not None
    for form in ST.WRITER:
        x = ET.fromstring(_st_xml(form).split("<!DOCTYPE xmeml>", 1)[1])
        shot = next(c for c in x.iter("clipitem") if c.findtext("name") == "probe a")
        lr = [c for c in x.iter("clipitem") if c.findtext("name") == "probe lr"]
        ids = [shot.get("id")] + [c.get("id") for c in lr]
        assert len(lr) == 2 and all([k.findtext("linkclipref") for k in c.findall("link")] == ids for c in [shot] + lr)  # picture and both halves, linked
    assert not list(next(c for c in ET.fromstring(_st_xml("pair").split("<!DOCTYPE xmeml>", 1)[1]).iter("clipitem") if c.findtext("name") == "probe a").iter("link"))
    mono = _audio_of(_st_xml("writer_mono"))
    assert [(c.findtext("name"), c.findtext("sourcetrack/trackindex")) for c in mono.iter("clipitem")] == [
        ("probe lr", "1"), ("probe mono", "1"), ("probe lr", "2"), ("probe mono", "1")]  # the one-channel file: channel 1 on both sides


def test_stereo_test_files_hold_a_different_sound_on_each_side(tmp_path):
    import wave
    m = ST.make_media(tmp_path, PR.MEDIA_FRAMES, PR.FPS)
    got = {}
    for k, p in m.items():
        with wave.open(str(p)) as w:
            n = 1 if k == "mono" else 2
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (n, 3, 48000, 8 * 48000)
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = (raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16))
        v = np.where(v >= 2 ** 23, v - 2 ** 24, v).reshape(-1, n) / (2 ** 23 - 1)
        got[k] = v[:48000 * 2]
    lr, lo = got["lr"], got["lonly"]
    assert abs(ST.tone_db(lr[:, 0], ST.L_HZ) + 6.02) < 0.01 and abs(ST.tone_db(lr[:, 1], ST.R_HZ) + 12.04) < 0.01
    assert ST.tone_db(lr[:, 0], ST.R_HZ) < -90 and ST.tone_db(lr[:, 1], ST.L_HZ) < -90
    assert abs(ST.tone_db(lo[:, 0], ST.LONLY_HZ) + 6.02) < 0.01 and not lo[:, 1].any()
    assert abs(ST.tone_db(got["mono"][:, 0], ST.MONO_HZ) + 6.02) < 0.01
    assert not {ST.L_HZ, ST.R_HZ, ST.LONLY_HZ, ST.MONO_HZ} & {440, 660, 220}  # none of the tones the probe's other media carry


def M(x):
    return ST.measure(x, ST.windows(PR.SEQ_FRAMES, PR.FPS))


@pytest.mark.parametrize(("mode", "status", "heard"), [
    ("stereo", "pass", "stereo"), ("left", "fail", "the file's left channel only, on both sides"), ("right", "fail", "the file's right channel only, on both sides"),
    ("sum", "fail", "both channels summed to mono"), ("none", "fail", "nothing"), ("swapped", "fail", "left and right swapped"),
    ("quiet", "fail", "stereo, at the wrong level (left -6.0 dB, right -6.0 dB from the file)"), ("noright", "fail", "the right channel missing"),
    ("noleft", "fail", "the left channel missing"), ("mix", "fail", "stereo with crosstalk -12 dB"), ("mush", "fail", "other"),
    ("leak", "fail", "stereo for the left/right file, but the left-only file leaks to the right (-10.0 dB)")])
def test_stereo_is_judged_from_what_each_side_of_the_export_holds(mode, status, heard):
    j = ST.judge(M(played(mode)))
    assert (j["status"], j["heard"]) == (status, heard), j
    if mode == "left":  # the finding of 11 Dec 2026, in numbers: the left tone 3 dB down on both sides, the right tone gone
        lr = j["measured"]["lr"]
        lt, rt = str(ST.L_HZ), str(ST.R_HZ)
        assert abs(lr["left"][lt] + 9.02) < 0.05 and abs(lr["right"][lt] + 9.02) < 0.05 and lr["left"][rt] < -90
    assert len(j["detail"]) < 290 and "—" not in j["detail"]


def test_stereo_judging_edges():
    ok = M(played("stereo"))
    assert ST.judge(M(played("stereo", lonly=False)), lonly=False)["status"] == "pass"
    short = ST.judge(M(played("stereo", secs=3.2)))  # the left/right clip is there, the left-only clip is not
    assert short["status"] == "fail" and "ends before the left-only clip" in short["detail"]
    assert ST.judge(M(played("stereo", secs=0.4)))["status"] == "fail"
    leak = json.loads(json.dumps(ok))
    lo = str(ST.LONLY_HZ)
    leak["lonly"]["right"][lo] = leak["lonly"]["left"][lo] - 10  # the left-only file leaking into the right
    assert ST.judge(leak)["status"] == "fail"
    cross = json.loads(json.dumps(ok))
    cross["lr"]["right"][str(ST.L_HZ)] = cross["lr"]["left"][str(ST.L_HZ)] - 20      # not 30 dB apart
    assert ST.judge(cross)["status"] == "fail"
    assert ST.tone_db(np.zeros(0), ST.L_HZ) == -99.0
    assert ST.windows(180, 30) == {"lr": (0.5, 2.5), "lonly": (3.5, 5.5)} and ST.windows(300, 25) == {"lr": (0.5, 5.5), "lonly": (6.5, 11.5)}


def test_what_premieres_own_xml_says_is_read_without_trusting_it():
    d = ST.describe_audio(_st_xml("pair"))
    assert d["numOutputChannels"] == "2" and [t["attributes"].get("premiereTrackType") for t in d["tracks"]] == ["Stereo", "Stereo"]
    assert [[c["sourcetrack"] for c in t["clips"]] for t in d["tracks"]] == [["1", "1"], ["2", "2"]] and d["tracks"][0]["clips"][0]["links"] == 2
    assert "id" not in d["tracks"][0]["clips"][0]["attributes"]
    for junk in ("", "not xml", "<xmeml><sequence/></xmeml>", "<!DOCTYPE xmeml><a>"):
        assert "error" in ST.describe_audio(junk)
    x = "<x><name>luigi_probe_st_native</name><name>probe_lr.wav</name></x>"
    assert ST.renamed(x, "luigi_probe_st_native", "luigi_probe_st_roundtrip") == "<x><name>luigi_probe_st_roundtrip</name><name>probe_lr.wav</name></x>"
    assert ST.renamed(x + x, "luigi_probe_st_native", "b") is None and ST.renamed("<x/>", "luigi_probe_st_native", "b") is None


def test_probe_records_a_row_for_every_stereo_form(work):
    f, pr, doc = _run(work)
    o = _rows(doc)
    st = {k: o[k]["status"] for k in ST.ROWS}
    assert st == {"xml.audio.stereo.single_clip": "fail", "xml.audio.stereo.sourcetrack_only": "fail", "xml.audio.stereo.track_type_only": "fail",
                  "xml.audio.stereo.track_pair": "pass", "xml.audio.stereo.mono_pair_panned": "pass", "xml.audio.stereo.premiere_form": "pass",
                  "xml.audio.stereo.track_pair.level_keys": "pass", "xml.audio.stereo.mono_pair_panned.level_keys": "pass",
                  "xml.audio.stereo.writer": "pass", "xml.audio.stereo.writer.level_keys": "pass", "xml.audio.stereo.writer.mono_file": "pass"}
    assert o["xml.audio.stereo.writer.mono_file"]["heard"] == "both sides at the file's level"
    one = o["xml.audio.stereo.single_clip"]
    assert one["heard"] == "the file's left channel only, on both sides" and "Premiere made 1 audio clips on 1 tracks" in one["detail"]
    assert o["xml.audio.stereo.sourcetrack_only"]["heard"] == "nothing" and "did not arrive" in o["xml.audio.stereo.sourcetrack_only"]["detail"]
    n = o["xml.audio.stereo.premiere_form"]
    assert n["control"] == "stereo" and n["premiere_xml"]["tracks"][1]["clips"][0]["sourcetrack"] == "2" and "premiereTrackType" in n["detail"]
    assert [c["tag"] for c in n["premiere_xml"]["audio_children"]] == ["numOutputChannels", "outputs"] and "'outputs'" in n["detail"]
    assert all(len(r["detail"]) <= 300 for r in o.values()) and n["said"].startswith("stereo.")
    k = o["xml.audio.stereo.track_pair.level_keys"]
    assert "the pair arrived as two clips; both carry the keys" in k["detail"] and (k["clips"], k["came"]) == (2, "as two clips")
    assert C.check(doc) == [] and doc["stopped"] is None
    # in order, after the reopen; every one guarded; the last thing sent is a save of the probe's own project
    assert f.calls.index("layout") > f.calls.index("open") and f.calls[-1] == "save" and f.unguarded == ["projects", "open"] * 2
    b73 = [i for i, c in enumerate(f.calls) if c == "import_"][-len(PR.B73_VARIANTS):]
    assert min(b73) > max(i for i, c in enumerate(f.calls) if c == "export")  # B7.3's XMLs are imported after every older row, the stereo forms too
    assert f.exports == ["native", "single", "sourcetrack", "tracktype", "pair", "monopair", "writer", "writer_mono", "roundtrip"] and f.calls.count("native") == 1  # the control first
    # everything Premiere was asked to write is inside the probe's own folder, under stereo/ or from_premiere/
    root = Path(os.path.realpath(work))
    assert len(f.wrote) == 10 and all(Path(w).parent in (root / "stereo", root / "from_premiere") for w in f.wrote)
    assert (root / "xml" / "luigi_probe_st_roundtrip.xml").read_text().count("<name>luigi_probe_st_roundtrip</name>") == 1
    assert f.saved == [f.project] * 5 and f.closed == [f.project] * 2


def test_stereo_rows_say_what_went_wrong(work):
    f, pr, doc = _run(work, stereo={"pair": "sum", "roundtrip": "left"}, drops=("monopair", "monopair_keys"), keyed_clips=1)
    o = _rows(doc)
    assert o["xml.audio.stereo.track_pair"]["status"] == "fail" and o["xml.audio.stereo.track_pair"]["heard"] == "both channels summed to mono"
    assert o["xml.audio.stereo.mono_pair_panned"] == {**o["xml.audio.stereo.mono_pair_panned"], "status": "fail", "detail": "the XML did not import as a sequence"}
    assert o["xml.audio.stereo.mono_pair_panned.level_keys"]["detail"] == "the XML did not import as a sequence"
    k = o["xml.audio.stereo.track_pair.level_keys"]
    assert k["status"] == "fail" and "the pair arrived as two clips; 1 of 2 without the keys" in k["detail"]
    n = o["xml.audio.stereo.premiere_form"]
    assert n["status"] == "fail" and n["heard"] == "the file's left channel only, on both sides" and n["control"] == "stereo"
    f, pr, doc = _run(work, folded=True)  # Premiere folds each pair back into one stereo clip: as good, when it carries the keys
    k = _rows(doc)["xml.audio.stereo.track_pair.level_keys"]
    assert k["status"] == "pass" and (k["clips"], k["came"]) == (1, "folded into one stereo clip") and "it carries the keys" in k["detail"]
    f, pr, doc = _run(work, folded=True, keyed_clips=0)
    assert _rows(doc)["xml.audio.stereo.track_pair.level_keys"]["status"] == "fail"
    f, pr, doc = _run(work, native_xml=False)
    n = _rows(doc)["xml.audio.stereo.premiere_form"]
    assert n["status"] == "error" and "wrote no FCP7 XML" in n["detail"] and "native" in f.exports and "roundtrip" not in f.exports


@pytest.mark.parametrize("stall", ["layout", "export", "native", "xml_out"])
def test_a_stereo_step_that_does_not_answer_stops_the_run(work, stall):
    f, pr, doc = _run(work, stall_on=stall)
    assert doc["stopped"] and f.calls[-1] == stall and f.calls.count(stall) == 1  # nothing more was sent: not even the save
    o = _rows(doc)
    assert o["project.new_save_reopen"]["status"] == "pass" and o["xml.keyframes.level"]["status"] == "pass"  # the earlier rows stand
    if stall != "xml_out":  # the control runs first: its row holds the timeout, every other stereo row was not run
        assert o[ST.NATIVE_ROW]["status"] == "error" and {o[r]["status"] for r in ST.ROWS if r != ST.NATIVE_ROW} == {"not_run"}
    else:                   # the forms were measured; Premiere's own form holds the timeout
        assert o[ST.NATIVE_ROW]["status"] == "error" and o["xml.audio.stereo.track_pair"]["status"] == "pass"
    assert cli.cmd_probe is not None and "may be showing a dialog" in " ".join(doc["notes"])


def test_without_the_export_preset_the_stereo_forms_are_not_run(work, monkeypatch):
    from luigi.export import e1
    monkeypatch.setattr(e1, "find_preset", lambda: None)
    f, pr, doc = _run(work)
    o = _rows(doc)
    assert o["xml.audio.stereo.single_clip"]["status"] == "not_run" and "preset was not found" in o["xml.audio.stereo.single_clip"]["detail"] and f.exports == []
    assert o["xml.audio.stereo.track_pair.level_keys"]["status"] == "pass"  # read from the project, needs no export


def test_when_the_control_is_not_stereo_no_form_is_a_fail_or_a_pass(work):
    f, pr, doc = _run(work, stereo={"native": "left"})
    o = _rows(doc)
    for row in ("xml.audio.stereo.single_clip", "xml.audio.stereo.track_pair", "xml.audio.stereo.premiere_form"):
        assert o[row]["status"] == "error", (row, o[row])
    assert "the control (Premiere's own stereo sequence) came out as the file's left channel only" in o["xml.audio.stereo.single_clip"]["detail"]
    assert o["xml.audio.stereo.premiere_form"]["detail"].startswith("control not stereo; control: the file's left channel only")
    assert o["xml.audio.stereo.track_pair.level_keys"]["status"] == "pass"  # read from the project: the export's measure does not touch it
    f, pr, doc = _run(work, stereo={"native": "none"}, folded=False)
    assert _rows(doc)["xml.audio.stereo.track_pair"]["status"] == "error"


def test_a_failed_stereo_setup_is_recorded_on_its_rows_and_the_earlier_rows_stand(work, monkeypatch):
    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(ST, "write_xmls", full)
    f, pr, doc = _run(work)
    o = _rows(doc)
    assert {o[r]["status"] for r in ST.ROWS} == {"error"} and all("No space left" in o[r]["detail"] for r in ST.ROWS)
    assert o["xml.keyframes.level"]["status"] == "pass" and o["project.new_save_reopen"]["status"] == "pass" and doc["stopped"] is None
    assert "layout" not in f.calls and "native" not in f.calls and C.check(doc) == []
    assert pr.project and f"scratch project: {pr.project}" in doc["notes"]  # probe-close can still find it


def test_a_stereo_setup_failure_through_the_cli_still_writes_the_runs_record(work, monkeypatch, capsys):
    monkeypatch.setattr(ST, "make_media", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    monkeypatch.setattr(B, "available", lambda: True)
    f = Fake()
    monkeypatch.setattr(PR.B, "jsx", lambda code, timeout=None: f(code))
    monkeypatch.setattr(C, "save", lambda doc: (_ for _ in ()).throw(AssertionError("not with --record off")))
    code = cli.cmd_probe(SimpleNamespace(work=str(work), mogrt=str(work.parent.parent / "Basic Title.mogrt"), timeout=90, allow_open_projects=False, record=False))
    out = capsys.readouterr().out
    assert "did not start" not in out and (Path(os.path.realpath(work)) / "last_probe.json").is_file() and code == 1


@pytest.mark.parametrize("stall", ["layout", "export"])
def test_a_control_that_stalls_keeps_its_own_cause_on_premiere_form(work, stall):
    f, pr, doc = _run(work, stall_on=stall)
    n = _rows(doc)[ST.NATIVE_ROW]
    assert n["status"] == "error" and "KeyError" not in n["detail"] and "did not answer" in n["detail"] and doc["stopped"]


def test_a_control_that_exports_but_cannot_be_read_says_so_everywhere(work, monkeypatch):
    real = ST.decode

    def decode(p):
        if "native" in Path(p).name:
            raise ValueError("ffmpeg could not read the file")
        return real(p)
    monkeypatch.setattr(ST, "decode", decode)
    f, pr, doc = _run(work)
    o = _rows(doc)
    assert doc["stopped"] is None and not any("KeyError" in r["detail"] for r in o.values())
    n = o[ST.NATIVE_ROW]
    assert n["status"] == "error" and "control: exported but could not be measured" in n["detail"] and "ffmpeg could not read" in n["control_why"]
    for row in ("xml.audio.stereo.single_clip", "xml.audio.stereo.track_pair"):
        assert o[row]["status"] == "error" and "came out as exported but could not be measured" in o[row]["detail"]
    assert "roundtrip" in f.exports  # Premiere's own form was still written out and recorded
    assert [c["tag"] for c in n["premiere_xml"]["audio_children"]] == ["numOutputChannels", "outputs"]


def test_the_control_imports_the_test_file_only_when_no_item_has_its_path(work):
    f, pr, doc = _run(work, native_item="imported")
    assert _rows(doc)[ST.NATIVE_ROW]["status"] == "pass" and _rows(doc)[ST.NATIVE_ROW]["imported"] is True
    f, pr, doc = _run(work, native_item="missing")
    o = _rows(doc)
    assert o[ST.NATIVE_ROW]["status"] == "error" and "item found: False, imported: False" in o[ST.NATIVE_ROW]["detail"] and "native" not in f.exports
    assert o["xml.audio.stereo.single_clip"]["status"] == "error" and "came out as no sequence" in o["xml.audio.stereo.single_clip"]["detail"]


def test_a_sequence_too_short_to_read_is_refused():
    with pytest.raises(ValueError, match="too short to read"):
        ST.windows(60, 30)
    assert ST.windows(120, 30) == {"lr": (0.5, 1.5), "lonly": (2.5, 3.5)}


def test_a_sequence_too_short_to_read_is_recorded_on_the_stereo_rows_not_raised(work, monkeypatch):
    def short(*a, **k):
        raise ValueError("a 2 s sequence is too short to read")
    monkeypatch.setattr(ST, "windows", short)
    f, pr, doc = _run(work)
    o = _rows(doc)
    assert {o[r]["status"] for r in ST.ROWS} == {"error"} and all("too short to read" in o[r]["detail"] for r in ST.ROWS)
    assert o["xml.import"]["status"] == "pass" and doc["stopped"] is None  # the earlier rows are kept


# ---------------------------------------------------------------- B7 step two: the writer's one-channel row and the stereo check
@pytest.mark.parametrize("mode,status,heard", [
    ("stereo", "pass", "both sides at the file's level"), ("left", "fail", "both sides, -3.0 dB from the file's level"),
    ("noright", "fail", "on the left only"), ("none", "fail", "nothing")])
def test_the_one_channel_file_is_judged_by_what_comes_out(mode, status, heard):
    j = ST.judge_mono(ST.measure(played(mode, second="mono"), ST.windows(PR.SEQ_FRAMES, PR.FPS, second="mono")))
    assert (j["status"], j["heard"]) == (status, heard)
    assert ST.judge_mono(ST.measure(played("stereo", secs=3.2), ST.windows(PR.SEQ_FRAMES, PR.FPS, second="mono")))["status"] == "fail"


def test_the_writers_rows_fail_when_premiere_plays_them_wrong(work):
    f, pr, doc = _run(work, stereo={"writer": "left", "writer_mono": "left"})
    o = _rows(doc)
    assert o["xml.audio.stereo.writer"]["status"] == "fail" and o["xml.audio.stereo.writer"]["heard"] == "the file's left channel only, on both sides"
    assert o["xml.audio.stereo.writer.mono_file"]["status"] == "fail" and "-3.0 dB" in o["xml.audio.stereo.writer.mono_file"]["heard"]
    assert o["xml.audio.stereo.track_pair"]["status"] == "pass" and C.check(doc) == []


def _sig(le, ri):
    return np.stack([le, ri], axis=1)


def _mix(width=0.5, seed=7, n=48000 * 2):
    """A stereo mix: a shared part and a part of each side's own (`width` of it)."""
    rng = np.random.default_rng(seed)
    common, a, b = (rng.standard_normal(n) * 0.1 for _ in range(3))
    return _sig(common + width * a, common + width * b)


def test_stereocheck_matches_each_channel_against_the_reference():
    from luigi.export.adobe import stereocheck as SC

    lim = SC.limits()
    assert lim == {"max_lag_ms": 50.0, "mono_corr": 0.98, "own_min": 0.9, "own_ratio": 2.0, "balance_tol_db": 1.0}
    assert set(json.loads(SC.LIMITS.read_text(encoding="utf-8"))["sources"]) == set(lim)  # every limit says why it is what it is
    ref = _mix()
    le, ri = ref[:, 0], ref[:, 1]
    rng = np.random.default_rng(1)
    noisy = ref + rng.standard_normal(ref.shape) * 0.002     # an encoder's small errors
    assert SC.check(ref, noisy, lim)["ok"] and SC.check(ref, ref * 0.5, lim)["ok"]  # the same change on both sides is loudness's to judge
    for name, out, words in (("dual mono (the 11 Dec export)", _sig(le * 0.7, le * 0.7), "does not follow the reference's right"),
                             ("swapped", _sig(ri, le), "does not follow"), ("summed", _sig((le + ri) / 2, (le + ri) / 2), "does not follow"),
                             ("left +6 dB", _sig(le * 2, ri), "the balance moved: left +6.0 dB"), ("right -2 dB", _sig(le, ri * 0.79), "the balance moved"),
                             ("right silent", _sig(le, ri * 0), "silent")):
        r = SC.check(ref, out, lim)
        assert not r["ok"] and words in r["detail"], (name, r["detail"])
    late = np.vstack([np.zeros((1024, 2)), noisy])[:len(ref)]  # AAC's priming frame
    r = SC.check(ref, late, lim)
    assert r["ok"] and r["lag"] == 1024
    mono = _sig(le, le)                                         # a dual-mono dialogue file: no sides to tell apart, only the balance
    assert SC.check(mono, mono * 0.9, lim)["ok"] and "nearly mono" in SC.check(mono, mono, lim)["detail"]
    unrelated = SC.check(mono, _mix(seed=99), lim)             # sound, but not the reference's: fails on a mono reference too
    assert not unrelated["ok"] and "does not follow the reference's left (correlation" in unrelated["detail"]
    assert not SC.check(mono, _sig(le * 2, le), lim)["ok"]
    assert SC.check(np.zeros((480, 2)), ref, lim)["ok"] and not SC.check(ref, np.zeros((480, 2)), lim)["ok"]
    with pytest.raises(ValueError):
        SC.check(np.zeros(10), ref, lim)


def test_the_writers_rows_fail_when_premiere_unlinks_the_shot_and_its_sound(work):
    f, pr, doc = _run(work)
    o = _rows(doc)
    assert all(o[r]["status"] == "pass" and "linked" not in o[r] for r in ("xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.audio.stereo.writer.mono_file"))
    f, pr, doc = _run(work, unlinked=ST.WRITER)
    o = _rows(doc)
    for r in ("xml.audio.stereo.writer", "xml.audio.stereo.writer.level_keys", "xml.audio.stereo.writer.mono_file"):
        assert o[r]["status"] == "fail" and o[r]["linked"] is False and o[r]["detail"].startswith("the left/right clip is not linked to its shot"), (r, o[r]["detail"])
    assert o["xml.audio.stereo.writer"]["heard"] == "stereo"  # the sound was right; the link was not
    assert o["xml.audio.stereo.track_pair"]["status"] == "pass" and C.check(doc) == []  # forms without a linked shot are not judged on it
    assert ST.shot_link({"tracks": []}).startswith("Premiere shows no clip") and ST.shot_link({"tracks": [{"clips": [{"name": "probe lr", "linked": None}]}]})


def test_the_in_point_xml_keys_both_halves_of_the_pair_alike():
    x = ET.fromstring(PR.with_keyframes_in(X.to_xml(PR.base_sequence("luigi_probe_keys_in"), "/root")).split("<!DOCTYPE xmeml>", 1)[1])
    halves = [c for c in x.iter("clipitem") if c.findtext("name") == "probe music"]
    got = [(c.findtext("in"), c.findtext("out"), [(k.findtext("when"), k.findtext("value")) for k in c.iter("keyframe")]) for c in halves]
    want = (str(PR.SRC_IN), str(PR.SRC_IN + PR.SEQ_FRAMES), [(str(PR.SRC_IN), "0.5"), (str(PR.SRC_IN + 60), "0.25")])
    assert len(halves) == 2 and got == [want, want]


def test_the_in_point_row_needs_every_music_clip_premiere_shows(work):
    T = PR.TICK
    lv = {"varying": True, "keys": [30 * T, 90 * T], "values": [0.5 * 0.17782794, 0.25 * 0.17782794]}
    one = {"name": "probe music", "inPoint": 30 * T, "level": lv}
    assert PR.judge_level_in_point_all([one, one])["status"] == "pass" and PR.judge_level_in_point_all([one])["status"] == "pass"  # folded: one clip
    bare = {**one, "level": {"varying": False, "keys": [], "values": []}}
    r = PR.judge_level_in_point_all([one, bare])
    assert r["status"] == "fail" and r["detail"].startswith("2 music clips, clip 2 fails") and PR.judge_level_in_point_all([])["status"] == "fail"
    f, pr, doc = _run(work)
    assert _rows(doc)["xml.keyframes.level.in_point"]["status"] == "pass"
    f, pr, doc = _run(work, in_point_halves=(30, None))  # the right half without its keys
    assert _rows(doc)["xml.keyframes.level.in_point"]["status"] == "fail"


def test_level_keys_on_a_clip_with_an_in_point_must_land_on_the_files_frames():
    """B7.4 writes the music's keys in frames of the file on a clip that starts inside it. The row passes only when
    Premiere holds the keys at those frames; keys moved by the in point (read as clip time) fail it."""
    T = PR.TICK
    lv = {"varying": True, "keys": [30 * T, 90 * T], "values": [0.5 * 0.17782794, 0.25 * 0.17782794]}
    ok = PR.judge_level_in_point({"inPoint": 30 * T, "level": lv})
    assert ok["status"] == "pass" and "frames [30.0, 90.0] of the file" in ok["detail"]
    assert PR.judge_level_in_point({"inPoint": 30 * T, "level": {**lv, "keys": [0, 60 * T]}})["status"] == "fail"       # taken as clip time
    assert PR.judge_level_in_point({"inPoint": 30 * T, "level": {**lv, "keys": [60 * T, 120 * T]}})["status"] == "fail"  # moved twice
    assert PR.judge_level_in_point({"inPoint": 0, "level": lv})["status"] == "fail"                                      # the in point was lost
    assert PR.judge_level_in_point({"inPoint": 30 * T, "level": {**lv, "values": [0.5, 0.25]}})["status"] == "fail"      # values wrong: judged first
    assert PR.judge_level_in_point({"inPoint": 30 * T, "level": {"varying": False, "keys": [], "values": []}})["status"] == "fail"
    assert "xml.keyframes.level.in_point" in C.OPERATIONS


def test_probe_template_rows_for_title_templates(work):
    """B7.2 (PR 5): a template with a point control and a font in its text gets those rows judged on what reads back;
    a length or a switch-off Premiere ignores is a fail, never a pass."""
    f, pr, doc = _run(work, point=True, font=True)
    o = _rows(doc)
    st = {k: v["status"] for k, v in o.items()}
    assert (st["mogrt.param.point.write"], st["mogrt.text.font.write"], st["mogrt.duration.set"], st["clip.disable"]) == ("pass", "pass", "pass", "pass")
    assert o["mogrt.param.point.write"]["set"] == [0.25, 0.75] and PR.font_of(f.text) == PR.PROBE_FONT
    assert o["mogrt.param.point.write"]["unit"] == "fraction" and o["mogrt.text.font.write"]["font"] == PR.PROBE_FONT  # what the fill plan relies on
    assert st["mogrt.text.survives_reopen"] == "pass"  # the words after the font write are what the reopen is held to
    assert C.check(doc) == [] and "clip.disable" in doc["operations"] and "mogrt.duration.set" in next(iter(doc["templates"].values()))["operations"]
    f2, _pr2, doc2 = _run(work.parent / "probe2", end_ignored=True, disable_ignored=True)
    st2 = {k: v["status"] for k, v in _rows(doc2).items()}
    assert (st2["mogrt.duration.set"], st2["clip.disable"]) == ("fail", "fail")


def test_probe_sets_a_built_templates_own_font(work, monkeypatch):
    """The font row on a template Luigi built is proven with that style's own font, not a system font."""
    from luigi.export.adobe import titles as TT
    monkeypatch.setattr(TT, "font_for_template", lambda sha, store=None: "Montserrat-Bold")
    f, _pr, doc = _run(work, point=True, font=True)
    o = _rows(doc)
    assert o["mogrt.text.font.write"]["status"] == "pass" and o["mogrt.text.font.write"]["font"] == "Montserrat-Bold" and PR.font_of(f.text) == "Montserrat-Bold"


def test_probe_font_helpers():
    v = json.dumps({"textEditValue": "Hi", "fontEditValue": ["A-Bold", "A-Bold"]})
    assert json.loads(PR.with_font(v, "B-Regular"))["fontEditValue"] == ["B-Regular", "B-Regular"] and PR.font_of(PR.with_font(v, "B-Regular")) == "B-Regular"
    assert PR.with_font("plain words", "B") is None and PR.with_font(json.dumps({"textEditValue": "x"}), "B") is None and PR.font_of(None) is None
    own = {"comp": 2, "colour": None, "name": "Position", "value": [0.5, 0.5]}
    assert PR.pick_point([{**own, "comp": 0, "name": "Position"}], {"comp": 2}) is None  # the clip's own Motion > Position is never picked
    assert PR.pick_point([own], {"comp": 2}) == own and PR.pick_point([{**own, "value": [1, 2, 3]}], {"comp": 2}) is None


def test_ae_rows_are_their_own_table():
    """After Effects rows live in an aftereffects table only, and a Premiere table may not hold them."""
    assert set(C.AE_OPS) and not set(C.AE_OPS) & set(C.ops_for("premiere")) and C.app_of("ae.mogrt.export") == "aftereffects"
    with pytest.raises(ValueError):
        C.record("premiere", "27.0.1", "7", {"ae.script.run": {"status": "pass", "detail": "x"}})
    d = C.record("aftereffects", "27.0.0", "78", {"ae.script.run": {"status": "pass", "detail": "ran"}}, bridge="applescript-extendscript")
    assert C.check(d) == [] and set(d["operations"]) == {"ae.script.run", "ae.template.font_editable"} and d["operations"]["ae.template.font_editable"]["status"] == "not_available"
    assert "caption.text.edit" not in d["operations"]
    bad = dict(d, operations={**d["operations"], "xml.import": {"status": "pass", "detail": "x", "source": "probe", "probed_at": d["probed_at"]}})
    assert any("xml.import does not belong here" in x for x in C.check(bad))
    assert C.requires("ae.mogrt.export") == ["ae.script.run", "ae.template.build", "ae.template.controls", "ae.project.save"]
    assert C.requires("mogrt.text.font.write")[-2:] == ["mogrt.text.read", "mogrt.text.write"]
