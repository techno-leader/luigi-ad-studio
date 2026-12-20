import json
import shutil
from pathlib import Path

import pytest

from luigi import keys
from luigi.pipeline import Workspace

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def _isolate_keys(monkeypatch, tmp_path):
    """No test ever sees a real key: env cleared, keychain and keyring lookups disabled, cache isolated."""
    for k in ("FAL_KEY", "HF_KEY", "HF_API_KEY", "HF_API_SECRET", "HF_API_KEY_ID", "HF_API_KEY_SECRET", "ANTHROPIC_API_KEY", "XAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(keys, "_keychain", lambda name: None)
    monkeypatch.setattr(keys, "_keyring", lambda name: None)
    monkeypatch.setenv("LUIGI_CACHE", str(tmp_path / "cache"))
    # B2: the scheduler reads memory, disk and Adobe. Tests get steady readings, so a busy machine (Premiere open, a
    # dip in free memory) never pauses a test's job; the B2 tests set their own readings.
    res = tmp_path / "resources_fake.json"
    res.write_text('{"mem_gb": 16.0, "disk_gb": 200.0, "adobe": ""}')
    monkeypatch.setenv("LUIGI_RES_FAKE_FILE", str(res))
    # the picture models (faces, products, text burned into a clip) are not run by tests unless a test turns them on
    monkeypatch.setenv("LUIGI_PICTURE_ML", "off")
    keys.clear_cache()
    yield
    keys.clear_cache()


@pytest.fixture
def rules_off(monkeypatch):
    """For tests of the type mechanics written before the text rules (sizes, legible weights, shaping values): the
    rules clamp sizes and fix weights, so these run with them off. tests/test_text_rules.py covers the rules."""
    monkeypatch.setenv("LUIGI_TEXT_RULES", "off")


@pytest.fixture
def ws(tmp_path) -> Workspace:
    w = Workspace(tmp_path / "ws")
    w.root.mkdir(parents=True)
    w.init()
    shutil.copytree(EXAMPLES / "brands" / "northwind", w.brands_dir / "northwind")
    p = w.project("demo")
    p.create("northwind", "Demo", 5.0)
    shutil.copy2(EXAMPLES / "films" / "paper_skin.json", p.films_dir / "paper_skin.json")
    return Workspace(w.root)


@pytest.fixture
def film_data():
    return json.loads((EXAMPLES / "films" / "paper_skin.json").read_text(encoding="utf-8"))
