import os
import threading

import pytest

from luigi import keys, safety
from luigi.ledger import BudgetExceeded, Ledger


def test_env_key_found_and_registered_for_redaction(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "fal-test-key-0123456789")
    assert keys.get("FAL_KEY") == "fal-test-key-0123456789"
    assert "fal-test-key-0123456789" not in safety.redact("boom fal-test-key-0123456789")


def test_missing_key_is_none():
    assert keys.get("FAL_KEY") is None
    assert not keys.has("FAL_KEY")


def test_bad_key_name_rejected():
    with pytest.raises(ValueError):
        keys.get("fal key; rm -rf /")


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_dotenv_must_be_private(tmp_path):
    env = tmp_path / ".env"
    env.write_text("export HF_KEY='id:secret'\n")
    os.chmod(env, 0o644)
    with pytest.raises(PermissionError):
        keys.get("HF_KEY", env)
    keys.clear_cache()
    os.chmod(env, 0o600)
    assert keys.get("HF_KEY", env) == "id:secret"


def test_keychain_used_when_env_missing(monkeypatch):
    monkeypatch.setattr(keys, "_keychain", lambda name: "from-keychain-123456" if name == "FAL_KEY" else None)
    assert keys.get("FAL_KEY") == "from-keychain-123456"


def test_ledger_reserve_record_release(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", budget_usd=1.0, margin_usd=0.1)
    led.reserve(0.5, "a")
    led.record("a", 0.5, "fal", "m")
    led.release(0.5)
    assert led.spent() == 0.5
    with pytest.raises(BudgetExceeded):
        led.reserve(0.5, "b")  # 0.5 + 0.5 > 1.0 - 0.1
    assert led.by_provider() == {"fal": 0.5}


def test_ledger_concurrent_reservations_cannot_overspend(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", budget_usd=1.0, margin_usd=0.0)
    ok, refused = [], []

    def go():
        try:
            led.reserve(0.3, "x")
            ok.append(1)
        except BudgetExceeded:
            refused.append(1)
    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(ok) == 3 and len(refused) == 5


def test_ledger_ignores_corrupt_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"usd": 0.2}\nnot json\n{"usd": 0.3}\n')
    assert Ledger(p, 10).spent() == 0.5
