"""B0 (27 Nov 2026): the four audit findings and the caption-case policy, as regression tests of the fixed behaviour."""
import json
import multiprocessing as mp
import zipfile
from pathlib import Path

import pytest

from luigi.ledger import BudgetExceeded, Ledger

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- F3: one budget across ledgers and processes
def test_two_ledger_objects_share_one_budget(tmp_path):
    a = Ledger(tmp_path / "l.jsonl", 1.0, margin_usd=0.0)
    b = Ledger(tmp_path / "l.jsonl", 1.0, margin_usd=0.0)
    a.reserve(0.75, "a")
    with pytest.raises(BudgetExceeded):
        b.reserve(0.75, "b")  # was accepted before: each object only saw its own holds
    assert b.remaining() == 0.25


def _reserve_in_child(path, q):
    led = Ledger(path, 1.0, margin_usd=0.0)
    try:
        led.reserve(0.75, "child")
        q.put("ok")
    except BudgetExceeded:
        q.put("refused")


def test_a_second_process_cannot_overspend(tmp_path):
    path = tmp_path / "l.jsonl"
    Ledger(path, 1.0, margin_usd=0.0).reserve(0.75, "parent")
    q = mp.get_context("spawn").Queue()
    p = mp.get_context("spawn").Process(target=_reserve_in_child, args=(path, q))
    p.start()
    p.join(30)
    assert q.get(timeout=5) == "refused"


def test_settle_records_and_drops_the_hold_together(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", 1.0, margin_usd=0.0)
    rid = led.reserve(0.5, "call")
    led.settle(rid, "call", 0.2, "fal", "m")
    assert led.spent() == 0.2 and led.reserved() == 0.0 and led.remaining() == 0.8


def test_a_hold_from_an_ended_process_stays_until_reconciled(tmp_path):
    path = tmp_path / "l.jsonl"
    led = Ledger(path, 1.0, margin_usd=0.0)
    led.reserve(0.6, "lost")
    holds = json.loads(led.holds_path.read_text())
    for h in holds.values():
        h["pid"] = 999999  # a process that is not running
    led.holds_path.write_text(json.dumps(holds))
    with pytest.raises(BudgetExceeded, match="ended processes"):
        Ledger(path, 1.0, margin_usd=0.0).reserve(0.6, "next")
    assert [h["item"] for h in Ledger(path, 1.0).reconcile()] == ["lost"]
    Ledger(path, 1.0, margin_usd=0.0).reserve(0.6, "next")


def test_release_by_amount_still_works_for_older_callers(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", 1.0, margin_usd=0.0)
    led.reserve(0.4, "x")
    led.release(0.4)
    assert led.reserved() == 0.0


# ---------------------------------------------------------------- F4: the text rules ship in the package
def test_package_data_lists_the_text_rules():
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["luigi"]
    assert "edit/text/text_rules.json" in data
    assert (ROOT / "luigi" / "edit" / "text" / "text_rules.json").is_file()


SKIP_DIRS = {".git", ".venv", "venv", "build", "dist", "__pycache__", ".pytest_cache", ".ruff_cache", ".claude", "node_modules"}


def source_files(root: Path) -> list[str]:
    """The files a wheel is built from: `git ls-files` in a git checkout; in an exported tree (no .git, where the reviewer
    ran it) every file except build output, caches and virtualenvs (PR 29 follow-up: the test needed a git checkout)."""
    import subprocess

    if (root / ".git").exists():
        r = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.split()
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if p.is_file() and not any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            out.append(str(rel))
    return sorted(out)


def test_source_files_work_without_git(tmp_path):
    (tmp_path / "luigi").mkdir()
    (tmp_path / "luigi" / "a.py").write_text("x = 1\n")
    (tmp_path / "pyproject.toml").write_text("")
    for junk in ("build/lib/x.py", "luigi.egg-info/PKG-INFO", ".venv/bin/python", "luigi/__pycache__/a.pyc"):
        (tmp_path / junk).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / junk).write_text("")
    got = source_files(tmp_path)
    assert {"luigi/a.py", "pyproject.toml"} <= set(got)
    assert not any(f.startswith(("build/", ".venv/", "luigi.egg-info/")) or "__pycache__" in f for f in got)


@pytest.mark.slow
def test_built_wheel_loads_the_rules_outside_the_checkout(tmp_path):
    """Build the wheel, unpack it away from the checkout and load the text rules from the unpacked copy: what an
    installed Luigi actually sees (the audit's F4 was a FileNotFoundError here)."""
    import subprocess
    import sys

    pytest.importorskip("setuptools", reason="setuptools is not installed in this environment")
    import shutil

    # build from a clean copy of the tracked files: an in-tree build/ or egg-info left by an earlier build would
    # carry files the package list no longer names and hide exactly the miss this test is for
    files = source_files(ROOT)
    src = tmp_path / "src"
    for f in files:
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / f).is_file():
            shutil.copy2(ROOT / f, src / f)
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(tmp_path / "dist"), str(src)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    whl = next((tmp_path / "dist").glob("*.whl"))
    site = tmp_path / "site"
    with zipfile.ZipFile(whl) as z:
        assert "luigi/edit/text/text_rules.json" in z.namelist()
        z.extractall(site)
    probe = ("import sys; sys.path.insert(0, sys.argv[1]); from luigi.edit.text import rules; "
             "r = rules.rules(); assert len(r['roles']) == 36, len(r['roles']); print(rules.__file__)")
    out = subprocess.run([sys.executable, "-I", "-c", probe, str(site)], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-800:]
    assert str(site) in out.stdout  # the unpacked copy was used, not the checkout


# ---------------------------------------------------------------- POLICY-01: caption case follows the text rules
def test_lower_case_caption_passes_under_the_text_rules():
    from luigi.judge.spec_lint import caption_case_ok

    assert caption_case_ok("just melts in")


def test_title_case_rule_holds_with_the_rules_off(monkeypatch):
    from luigi.judge.spec_lint import caption_case_ok

    monkeypatch.setenv("LUIGI_TEXT_RULES", "off")
    assert not caption_case_ok("just melts in") and caption_case_ok("Just Melts In")


# ---------------------------------------------------------------- F1: a failed sub-run fails the delivery
@pytest.mark.slow
def test_deliver_fails_when_its_type_subrun_fails(tmp_path, monkeypatch):
    import dataclasses

    from test_edit_p5 import clip, speechy, words

    from luigi.edit import contract

    real = contract.run

    def run_with_failed_type(name, *a, **k):
        r = real(name, *a, **k)
        if name == "type":
            r = dataclasses.replace(r, qc={"ok": False, "notes": ["injected: caption check failed"]})
        return r

    monkeypatch.setattr(contract, "run", run_with_failed_type)
    a = clip(tmp_path / "a.mp4", 3.0, sound=speechy(3.0, [(0.2, 1.4)]))
    edl = tmp_path / "edl.json"
    edl.write_text(json.dumps({"fps": 30, "events": [{"clip": "v1", "in": 0.1, "out": 1.6, "label": "first"}]}))
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"words": words([("first", 0.1, 0.7), ("words", 0.7, 1.3)])}))
    r = real("deliver", {"edl": edl, "v1": a, "transcript": tr}, {"name": "t"}, cache_root=tmp_path / "c")
    ver = json.loads(Path(r.files["verification"]).read_text())
    failed = [c["check"] for c in ver["checks"] if not c["ok"]]
    assert not r.qc["ok"] and not ver["ok"]
    assert any(f.startswith("type ") and f.endswith("sub-run QC") for f in failed), failed


# ---------------------------------------------------------------- F2: the legacy master counts black frames and the crop
@pytest.mark.slow
def test_legacy_master_fails_on_unexpected_black(ws, monkeypatch):
    from luigi.media import verify as V
    from luigi.pipeline import Builder
    from luigi.providers import Router

    monkeypatch.setattr(V, "blacks", lambda path, min_s=0.3: [1.0])
    b = Builder(ws.project("demo"), "paper_skin", router=Router(only="mock"), log=lambda m: None)
    ver = b.make(["stills", "clips", "sound", "master"])["master"]["verify"]
    assert not ver["pass"] and "no_black" in ver["failed"] and "loudness_4x5" in ver["checks"]
