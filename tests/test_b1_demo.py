"""B1 done means this passes: open from the CLI, replace a shot, edit a caption, undo it, kill the worker mid-render,
resume, and get a final that matches that exact project version (scripts/b1_demo.py, through the CLI only)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_b1_demo(tmp_path):
    spec = importlib.util.spec_from_file_location("b1_demo", ROOT / "scripts" / "b1_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    lines = []
    rep = demo.main(tmp_path / "demo", say=lines.append)
    assert rep["ok"], "\n".join(lines)
    steps = {s["step"].split(".")[0]: s for s in rep["steps"] if s["step"][0].isdigit()}
    assert set(steps) == {"1", "2", "3", "4", "5", "6", "7"}
    assert steps["5"]["state"] == "running" and steps["5"]["done_stages"] == 2  # killed inside deliver
    assert steps["6"]["stage_starts"].count("started deliver") == 2 and steps["6"]["stage_starts"].count("started effects") == 1
    assert steps["7"]["masters_ok"] and rep["revision"] == steps["4"]["revision"]
