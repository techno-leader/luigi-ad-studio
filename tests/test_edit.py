"""The editing engine (luigi.edit): contract, cache, ledger, licence gate, backend choice, probe, golden clips, matte."""
import json
import os
from pathlib import Path

import pytest

from luigi.edit import Capability, CapabilityError, LicenceBlocked, Output, devices, golden, licences, run
from luigi.edit import backends as B
from luigi.edit.registry import all_caps, register, unregister
from luigi.ledger import BudgetExceeded, Ledger
from luigi.media import ffmpeg

CALLS = {"n": 0}


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "in.bin"
    p.write_bytes(b"clip bytes")
    return p


@pytest.fixture
def echo():
    @register
    class Echo(Capability):
        name = "echo_test"
        version = "1"
        defaults = {"word": "hi", "times": 1}

        def check(self, p):
            if p["times"] < 1:
                raise CapabilityError("times must be 1 or more")

        def models(self, backend, params):
            return ["ffmpeg"]

        def execute(self, inputs, params, backend, work):
            CALLS["n"] += 1
            out = work / "out.txt"
            out.write_text(params["word"] * params["times"])
            return Output(files={"text": out}, metrics={"len": len(params["word"]) * params["times"]})

    CALLS["n"] = 0
    yield "echo_test"
    unregister("echo_test")


# ---------------------------------------------------------------- contract and cache
def test_run_writes_result_and_caches(echo, src, cache):
    r1 = run(echo, {"src": src}, {"word": "ab", "times": 2}, cache_root=cache)
    assert not r1.cached and r1.files["text"].read_text() == "abab" and r1.metrics == {"len": 4}
    assert r1.backend == "local" and r1.models == ["ffmpeg"] and "ffmpeg" in r1.licence
    r2 = run(echo, {"src": src}, {"times": 2, "word": "ab"}, cache_root=cache)
    assert r2.cached and r2.key == r1.key and CALLS["n"] == 1
    r3 = run(echo, {"src": src}, {"word": "ab", "times": 3}, cache_root=cache)
    assert r3.key != r1.key and CALLS["n"] == 2
    r4 = run(echo, {"src": src}, {"word": "ab", "times": 2}, cache_root=cache, force=True)
    assert not r4.cached and CALLS["n"] == 3


def test_changed_input_bytes_change_the_key(echo, src, cache):
    k1 = run(echo, {"src": src}, cache_root=cache).key
    src.write_bytes(b"other bytes")
    assert run(echo, {"src": src}, cache_root=cache).key != k1


def test_params_are_checked(echo, src, cache):
    with pytest.raises(CapabilityError, match="unknown parameter"):
        run(echo, {"src": src}, {"colour": "red"}, cache_root=cache)
    with pytest.raises(CapabilityError, match="1 or more"):
        run(echo, {"src": src}, {"times": 0}, cache_root=cache)
    with pytest.raises(CapabilityError, match="plain JSON"):
        run(echo, {"src": src}, {"word": {1, 2}}, cache_root=cache)


def test_inputs_are_checked(echo, src, cache, tmp_path):
    with pytest.raises(CapabilityError, match="exactly"):
        run(echo, {}, cache_root=cache)
    with pytest.raises(CapabilityError, match="exactly"):
        run(echo, {"src": src, "extra": src}, cache_root=cache)
    with pytest.raises(CapabilityError, match="not found"):
        run(echo, {"src": tmp_path / "nope.mov"}, cache_root=cache)


def test_failed_run_leaves_no_result(src, cache):
    @register
    class Boom(Capability):
        name = "boom_test"

        def models(self, backend, params):
            return ["ffmpeg"]

        def execute(self, inputs, params, backend, work):
            (work / "half.txt").write_text("partial")
            raise RuntimeError("killed mid-run")

    try:
        with pytest.raises(RuntimeError):
            run("boom_test", {"src": src}, cache_root=cache)
        folder = cache / "edit" / "boom_test"
        assert not any((p / "result.json").exists() for p in folder.iterdir()) if folder.exists() else True
        assert not any(p.name.startswith(".") for p in folder.iterdir()) if folder.exists() else True
    finally:
        unregister("boom_test")


def test_cache_refuses_cloud_folder(echo, src, tmp_path):
    with pytest.raises(CapabilityError, match="cloud-synced"):
        run(echo, {"src": src}, cache_root=tmp_path / "OneDrive - Co" / "cache")


def test_paid_call_needs_a_ledger_and_is_recorded(src, cache, tmp_path):
    @register
    class Paid(Capability):
        name = "paid_test"
        defaults = {"usd": 0.2}

        def models(self, backend, params):
            return ["fal-ai/sam-3-1/video"]

        def estimate(self, inputs, params, backend):
            return params["usd"]

        def execute(self, inputs, params, backend, work):
            (work / "o.txt").write_text("x")
            return Output(files={"o": work / "o.txt"}, usd=params["usd"])

    try:
        with pytest.raises(CapabilityError, match="ledger"):
            run("paid_test", {"src": src}, cache_root=cache)
        led = Ledger(tmp_path / "ledger.jsonl", budget_usd=1.0, margin_usd=0.1)
        r = run("paid_test", {"src": src}, cache_root=cache, ledger=led)
        assert r.usd == 0.2 and led.spent() == 0.2 and led.entries()[0]["item"] == "edit:paid_test"
        run("paid_test", {"src": src}, cache_root=cache, ledger=led)  # cached: no second charge
        assert led.spent() == 0.2
        with pytest.raises(BudgetExceeded):
            run("paid_test", {"src": src}, {"usd": 0.9}, cache_root=cache, ledger=led)
    finally:
        unregister("paid_test")


# ---------------------------------------------------------------- licences
def test_licence_gate():
    assert "Apache-2.0" in licences.check(["facebook/sam2.1-hiera-large"])
    assert licences.check(["fal-ai/sam-3-1/video"])
    with pytest.raises(LicenceBlocked, match="not in the licence registry"):
        licences.check(["someone/new-model"])
    for m in ("pq-yang/MatAnyone2", "sczhou/ProPainter", "PeterL1n/RobustVideoMatting", "briaai/RMBG-2.0"):
        with pytest.raises(LicenceBlocked):
            licences.check([m], "client")
        assert licences.check([m], "rd").startswith("R&D ONLY")


def test_licence_registry_is_well_formed():
    reg = licences.registry()
    assert len(reg) >= 25
    assert all(v["url"].startswith("https://") and v["licence"] for v in reg.values())


def test_every_capability_model_is_registered():
    for cap in all_caps().values():
        try:
            params = cap.validate({})
        except CapabilityError:  # a capability whose call needs content (track's region, composite's layers): its defaults
            params = json.loads(json.dumps(cap.defaults))
        for be in cap.backends:
            for m in cap.models(be, params):
                assert licences.lookup(m), f"{cap.name} uses {m}, which is not in licences.json"


# ---------------------------------------------------------------- backends
class _Cap:
    name = "x"
    backends = (B.LOCAL_CUDA, B.LOCAL_MPS, B.LOCAL_CPU)


def _fake_devices(monkeypatch, **have):
    monkeypatch.setattr(devices, "has", lambda d: bool(have.get(d)))


def test_backend_auto_order(monkeypatch):
    monkeypatch.delenv("LUIGI_EDIT_BACKEND", raising=False)
    _fake_devices(monkeypatch, cuda=True, mps=False, cpu=True)
    assert B.choose(_Cap).name == "local-cuda"
    _fake_devices(monkeypatch, cuda=False, mps=True, cpu=True)
    assert B.choose(_Cap).name == "local-mps"
    _fake_devices(monkeypatch, cpu=True)
    assert B.choose(_Cap).name == "local-cpu"
    _fake_devices(monkeypatch)
    with pytest.raises(B.BackendError, match="no backend available"):
        B.choose(_Cap)


def test_backend_named_and_pinned(monkeypatch):
    _fake_devices(monkeypatch, mps=True, cpu=True)
    monkeypatch.delenv("LUIGI_EDIT_BACKEND", raising=False)
    assert B.choose(_Cap, "local-cpu").name == "local-cpu"
    with pytest.raises(B.BackendError, match="not available"):
        B.choose(_Cap, "local-cuda")
    with pytest.raises(B.BackendError, match="no backend"):
        B.choose(_Cap, "fal")
    monkeypatch.setenv("LUIGI_EDIT_BACKEND", "local-cpu")
    assert B.choose(_Cap).name == "local-cpu"


def test_device_probe_without_ml_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LUIGI_ML_PY", str(tmp_path / "missing-python"))
    devices.probe.cache_clear()
    try:
        p = devices.probe()
        assert p["python"] == "" and not p["mps"] and not p["cuda"]
    finally:
        devices.probe.cache_clear()


# ---------------------------------------------------------------- probe
@pytest.fixture(scope="module")
def synthetic_clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("clip") / "bars.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=25:duration=1.2",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)])
    return out


def test_probe_reads_a_clip(synthetic_clip, cache):
    r = run("probe", {"src": synthetic_clip}, cache_root=cache)
    m = r.metrics
    assert (m["width"], m["height"], m["fps"], m["codec"]) == (360, 640, 25.0, "h264")
    assert m["vertical"] and m["has_audio"] and m["range"] == "tv" and not m["hdr"]
    assert 1.0 < m["duration"] < 1.4 and r.qc["ok"]
    assert json.loads(r.files["probe"].read_text())["width"] == 360


def test_probe_flags_hdr(monkeypatch, tmp_path, cache):
    from luigi.edit.caps import probe as P

    class R:
        stderr = (b"  Duration: 00:00:03.00, start: 0.0\n  Stream #0:0: Video: hevc (Main 10), yuv420p10le(tv, bt2020nc/bt2020/arib-std-b67), "
                  b"1080x1920, 30 fps\n    side data: displaymatrix: rotation of -90.00 degrees\n")
    monkeypatch.setattr(P.ffmpeg, "run", lambda *a, **k: R)
    info = P.read(tmp_path / "x.mov")
    assert info["hdr"] and info["transfer"] == "arib-std-b67" and info["primaries"] == "bt2020" and info["rotation"] == -90


# ---------------------------------------------------------------- golden clips
def test_golden_manifest():
    ids = golden.ids()
    assert len(ids) == 14 and len(set(ids)) == 14  # P4 colour 1.1 added two mixed-light clips, P7 six b-roll clips
    for c in golden.manifest():
        assert c["root"] in golden.roots() and c["dur"] > 0 and c["tests"]
        assert len(c.get("size", [1080, 1920])) == 2  # P4: a 16:9 clip names its own size
    with pytest.raises(KeyError):
        golden.path("nope")
    # P7: clips whose rights are unconfirmed are internal-test only
    assert golden.internal_only("tex_k_11_759904") and golden.internal_only("lv_0_20251120093526_770461")
    assert not golden.internal_only("full_shot_6b_5fe4e6")


def test_golden_folder_never_in_onedrive(monkeypatch, tmp_path):
    monkeypatch.setenv("LUIGI_GOLDEN", str(tmp_path / "OneDrive - X" / "g"))
    with pytest.raises(RuntimeError, match="inside OneDrive"):
        golden.fetch(log=lambda *_: None)


@pytest.mark.golden
@pytest.mark.parametrize("cid", ["ava_hair_bottle", "bea_closet_bottle", "pump_macro", "application_split", "ai_kling_s3"])
def test_golden_clips_probe(cid, cache):
    p = golden.path(cid)
    if p is None:
        pytest.skip("golden clips not fetched (luigi edit golden fetch)")
    m = run("probe", {"src": p}, cache_root=cache).metrics
    assert (m["width"], m["height"]) == (1080, 1920) and m["fps"] >= 24


# ---------------------------------------------------------------- matte
def test_matte_params_and_models():
    from luigi.edit.registry import get

    cap = get("matte")
    p = cap.validate({"objects": [{"prompt": "woman"}, {"box": [1, 2, 3, 4]}]})
    assert cap.models(B.LOCAL_MPS, p)[:2] == ["facebook/sam2.1-hiera-large", "IDEA-Research/grounding-dino-base"]
    p0 = {"objects": [{"box": [1, 2, 3, 4]}], "model": "tiny", "reprompt_every": 0, "hair": "off", "matting": "guided", "flow": "off"}
    assert cap.models(B.LOCAL_MPS, cap.validate(p0)) == ["facebook/sam2.1-hiera-tiny"]
    for bad in ({"objects": []}, {"objects": [{"colour": "red"}]}, {"objects": [{"box": [1, 2]}]}, {"model": "huge"}, {"fps": 0},
                {"start": 5, "end": 2}, {"precision": "fp8"}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)


def test_matte_metrics_flags_jumps(tmp_path):
    import numpy as np
    from PIL import Image

    from luigi.edit.caps.matte import matte_metrics

    paths = []
    for i, frac in enumerate([0.5, 0.5, 0.0, 0.5]):
        a = np.zeros((40, 20), np.uint8)
        a[: int(40 * frac)] = 255
        p = tmp_path / f"m{i}.png"
        Image.fromarray(a).save(p)
        paths.append(p)
    m = matte_metrics(paths)
    assert m["empty_frames"] == [2] and 2 in m["coverage_jumps"] and m["coverage_mean"] == 0.375


@pytest.mark.ml
@pytest.mark.golden
def test_matte_on_golden_clip(cache):
    if os.environ.get("LUIGI_ML") != "1":
        pytest.skip("set LUIGI_ML=1 to run models")
    p = golden.path("pump_macro")
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("matte", {"src": p}, {"objects": [{"prompt": "hand"}], "end": 1.0, "fps": 10, "model": "tiny", "cutout": False},
            cache_root=cache)
    assert r.metrics["frames"] == 10 and r.metrics["coverage_mean"] > 0.01
    assert Path(r.files["strip"]).is_file() and len(list(Path(r.files["mattes"]).glob("*.png"))) == 10
