import json
import time

import pytest

from luigi import cli
from luigi.ledger import BudgetExceeded
from luigi.pipeline import Builder, in_cloud_folder, write_srt
from luigi.providers import Router
from luigi.providers.base import Result
from luigi.providers.local import MockProvider
from luigi.report import build_report


def mock_builder(ws, fid="paper_skin"):
    return Builder(ws.project("demo"), fid, router=Router(only="mock"), log=lambda m: None)


def test_plan_is_clean_and_free_with_mock(ws):
    plan = mock_builder(ws).plan()
    assert plan["problems"] == [] and plan["estimate_total"] == 0
    assert plan["todo"]["stills"] == 2 and plan["todo"]["clips"] == 2


def test_plan_flags_missing_providers(ws):
    plan = Builder(ws.project("demo"), "paper_skin", router=Router(order=["local"]), log=lambda m: None).plan()
    assert any("image_edit" in p or "image" in p for p in plan["problems"])


@pytest.mark.slow
def test_make_all_then_cached_rerun(ws):
    b = mock_builder(ws)
    out = b.make(["stills", "clips", "sound", "sheet", "master"])
    ver = out["master"]["verify"]
    assert ver["pass"], ver
    files = {p.split("/")[-1] for p in out["master"]["files"]}
    for suffix in ("_9x16.mp4", "_4x5.mp4", ".srt", "_meta.json", "_verify.json", "_strip.jpg", "_web.mp4"):
        assert "paper_skin" + suffix in files
    stills = sorted((ws.project("demo").build_dir / "assets" / "stills").glob("*.png"))
    mtimes = [p.stat().st_mtime for p in stills]
    time.sleep(0.05)
    b2 = mock_builder(ws)
    b2.stills()
    b2.clips()
    assert [p.stat().st_mtime for p in stills] == mtimes  # content-addressed: nothing regenerated
    meta = json.loads((ws.project("demo").exports_dir / "paper_skin" / "paper_skin_meta.json").read_text())
    assert meta["quotes"][0]["source"].startswith("Invented example")
    report = build_report(ws.project("demo"))
    assert "paper_skin" in report.read_text()


def test_changed_prompt_gets_a_new_file(ws):
    b = mock_builder(ws)
    before = b.still_path("dry")
    f = ws.project("demo").films_dir / "paper_skin.json"
    d = json.loads(f.read_text())
    d["stills"]["dry"]["prompt"] += " at dusk"
    f.write_text(json.dumps(d))
    assert mock_builder(ws).still_path("dry") != before


class PricedMock(MockProvider):
    name = "mock"

    def image(self, *a, **k):
        r = super().image(*a, **k)
        return Result(r.path, "mock", "priced", 1.0)

    def estimate(self, cap, **k):
        return 1.0 if cap in ("image", "image_edit") else 0.0


def test_budget_guard_stops_spending(ws):
    p = ws.project("demo")
    p.ledger.budget = 1.2  # one 1.0 still fits under the 0.5 margin? no: 1.0 > 0.7
    b = Builder(p, "paper_skin", router=Router(only="mock", instances={"mock": PricedMock()}), log=lambda m: None)
    with pytest.raises(BudgetExceeded):
        b.stills()
    assert p.ledger.spent() == 0


def test_srt_writer_cleans_dashes(tmp_path):
    out = write_srt([(0.0, 1.5, "dry — flaky"), (1.0, 9.0, "late")], 2.0, tmp_path / "a.srt")
    txt = out.read_text()
    assert "00:00:00,000 --> 00:00:01,500" in txt and "—" not in txt and "00:00:02,000" in txt


def test_cloud_folder_detection(tmp_path):
    assert in_cloud_folder(tmp_path / "OneDrive - Org" / "x")
    assert not in_cloud_folder(tmp_path / "plain")


def test_report_escapes_untrusted_text(ws):
    p = ws.project("demo")
    d = p.exports_dir / "evil"
    d.mkdir(parents=True)
    (d / "evil_verify.json").write_text(json.dumps({"pass": True, "duration_s": 1, "loudness_9x16": {"I": -14, "TP": -2}, "safe_zone": {"ok": True}}))
    (d / "evil_meta.json").write_text(json.dumps({"title": "<script>alert(1)</script>", "quotes": [{"on_screen": "<img src=x onerror=alert(1)>", "who": "x", "source": "y"}]}))
    html = build_report(p).read_text()
    assert "<script>alert(1)" not in html and "<img src=x" not in html and "&lt;script&gt;" in html


# ------------------------------------------------------------------ CLI
def run(ws, *args):
    return cli.main(["-w", str(ws.root), *args])


def test_cli_brand_project_film_plan(ws, capsys):
    assert run(ws, "brand", "new", "acme", "--name", "Acme") == 0
    assert run(ws, "brand", "new", "acme") == 1
    assert run(ws, "brand", "new", "../evil") == 1
    assert run(ws, "project", "new", "p2", "--brand", "northwind", "--budget", "3") == 0
    for st in ("claymation", "oner", "recipe"):
        assert run(ws, "film", "new", "p2", f"f_{st}", "--style", st) == 0
    capsys.readouterr()
    # the starter's prompts are examples of the shape, not the agent's: the film does not plan until each is written
    assert run(ws, "--provider", "mock", "plan", "p2", "f_oner") == 1
    said = capsys.readouterr()
    assert "starter template's example" in said.out + said.err
    f = ws.project("p2").films_dir / "f_oner.json"
    d = json.loads(f.read_text())
    for item in d["stills"].values():               # the agent writes its own prompts
        item.update(prompt=item["prompt"] + ", seen at dusk from a low angle", written_by="claude")
    for item in d["clips"].values():
        item.update(move=item["move"] + " The light warms slowly.", written_by="claude")
    d["music"].update(prompt="Slow warm piano with a soft pulse, 80 bpm, no vocals", written_by="claude")
    f.write_text(json.dumps(d))
    assert run(ws, "--provider", "mock", "plan", "p2", "f_oner") == 0
    capsys.readouterr()
    assert run(ws, "styles") == 0
    assert "claymation" in capsys.readouterr().out
    assert run(ws, "styles", "--guidance") == 0
    assert "moves: Stop-motion claymation" in capsys.readouterr().out


def test_cli_make_refuses_to_spend_without_yes(ws, monkeypatch, capsys):
    class Paid(MockProvider):
        def estimate(self, cap, **k):
            return 0.5
    monkeypatch.setattr("luigi.pipeline.Workspace.router", lambda self, provider=None: Router(only="mock", instances={"mock": Paid()}))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert run(ws, "make", "demo", "paper_skin", "--stages", "stills") == 3
    assert "--yes" in capsys.readouterr().err
    assert ws.project("demo").ledger.spent() == 0


def test_cli_rejects_unknown_stage(ws):
    assert run(ws, "make", "demo", "paper_skin", "--stages", "stills,teleport") == 2


def test_cli_doctor_never_prints_keys(ws, monkeypatch, capsys):
    monkeypatch.setenv("FAL_KEY", "fal-very-secret-key-987654")
    run(ws, "doctor")
    out = capsys.readouterr().out
    assert "fal-very-secret-key-987654" not in out and "FAL_KEY" in out and "set (" in out
