"""B2: machine profile, packs, execution policy and egress, scheduler and fallback, storage and cleanup, proxies, preflight."""
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest

from luigi import net
from luigi.edit import devices, licences
from luigi.jobs import Jobs, Worker
from luigi.project import Store
from luigi.project.service import Service
from luigi.resources import fallback, packs, policy, preflight, profile, scheduler, storage, sysinfo

sys.path.insert(0, str(Path(__file__).parent))
import b2_engines as E  # noqa: E402

GB = 1024 ** 3
STANDINS = ("b2gpu", "matte_b2", "b2hosted", "b2local", "b2nest")


@pytest.fixture(scope="module", autouse=True)
def _standins():
    """The stand-in capabilities exist only while this module runs (the reference tests list every registered one)."""
    from luigi.edit.registry import register

    for cls in (E.GpuCap, E.HeavyCap, E.HostedCap, E.LocalCap, E.NestCap):
        register(cls)
    yield
    from luigi.edit.registry import unregister

    for n in STANDINS:
        unregister(n)


# ------------------------------------------------------------------ fixtures
@pytest.fixture
def fake_res(tmp_path, monkeypatch):
    """Memory, disk and Adobe readings from a file the test edits while a job runs."""
    f = tmp_path / "res.json"

    def set_(**kw):
        cur = json.loads(f.read_text()) if f.exists() else {}
        cur.update(kw)
        f.write_text(json.dumps(cur))

    set_(mem_gb=16.0, disk_gb=200.0, adobe="")
    monkeypatch.setenv("LUIGI_RES_FAKE_FILE", str(f))
    return set_


@pytest.fixture
def machine(monkeypatch):
    """A fake Apple GPU machine with 10 GB usable for models."""
    d = {"machine": "m_test", "tier": "apple-gpu", "gpu": {"mps": True, "cuda": False, "forced_cpu": False}, "ram_gb": 24.0, "accel_gb": 10.0,
         "codecs": {"encoders": ["libx264", "prores_ks"]}}
    monkeypatch.setattr(profile, "current", lambda refresh=False: d)
    monkeypatch.setattr(profile, "accel_gb", lambda dd: dd["accel_gb"])
    monkeypatch.setattr(devices, "has", lambda dev: dev != "cuda")
    return d


@pytest.fixture
def ws(tmp_path, monkeypatch, fake_res, machine):
    monkeypatch.setenv("LUIGI_JOB_ENGINES", E.engines())
    monkeypatch.setenv("PYTHONPATH", E.pythonpath())
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "mlhome"))
    s = Store(tmp_path / "ws")
    Service(s).create("demo", "Demo")
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 100)
    s.src = src
    return s


def submit(store, calls, **opts):
    return Jobs(store).submit("demo", "test.res", options={"src": str(store.src), "calls": calls, **opts})


# ------------------------------------------------------------------ B2.1 profile
def test_profile_detects_this_machine_and_force_cpu_hides_the_gpu(monkeypatch):
    profile._MEMO["key"] = None
    d = profile.detect()
    assert d["format"] == "luigi.machine/1" and d["machine"].startswith("m_") and d["ram_gb"] > 0
    assert d["tier"] in profile.TIERS and "encoders" in d["codecs"] and set(d["disks"]) == {"ml_home", "cache"}
    monkeypatch.setenv("LUIGI_FORCE_CPU", "1")
    d2 = profile.detect()
    assert d2["tier"] == "cpu-only" and d2["gpu"]["forced_cpu"] and d2["accel_gb"] == 0
    assert devices.has("mps") is False and devices.has("cuda") is False


def test_profile_summary_and_accel_estimates():
    base = {"machine": "m_x", "os": "Darwin", "platform": "Darwin arm64", "cpu": {"name": "M", "cores": 8}, "ram_gb": 24.0, "available_gb": 9.0,
            "gpu": {"mps": True, "cuda": False, "forced_cpu": False}, "disks": {}, "codecs": {"encoders": []},
            "runtimes": {"ml_env": {"torch": "2.15"}, "motion": "", "blender": ""}, "adobe": {"installed": {}, "running": []}, "tier": "apple-gpu"}
    assert profile.accel_gb(base) == pytest.approx(24 * 0.66)
    base["measured"] = {"mps": {"recommended_gb": 16.0}}
    assert profile.accel_gb(base) == 16.0
    cuda = {**base, "tier": "cuda-gpu", "gpu": {"cuda": True, "cuda_mem_gb": 6.0}, "measured": {"cuda": {"usable_gb": 4.5}}}
    assert profile.accel_gb(cuda) == 4.5
    assert any("tier apple-gpu" in line for line in profile.summary({**base, "accel_gb": 16.0}))


def test_fake_readings_and_adobe_flags(fake_res):
    fake_res(mem_gb=2.5, disk_gb=7.0, adobe="premiere,mediaencoder:exporting")
    assert sysinfo.mem_available_gb() == 2.5 and sysinfo.disk_free_gb("/") == 7.0
    run = sysinfo.adobe_running()
    assert run["mediaencoder"]["exporting"] and not run["premiere"]["exporting"]


# ------------------------------------------------------------------ B2.2 packs
def test_shipped_packs_keep_todays_pins_and_pass_the_licence_registry():
    from luigi.edit.caps import beats, depth, faces, flow, lift, matte, retime, tags, transcript

    code = {**transcript.REVISIONS, **tags.REVISIONS, **depth.REVISIONS, **faces.REVISIONS, **matte.REVISIONS}
    cks = {c["name"]: c["sha256"] for c in (beats.CHECKPOINT, flow.CHECKPOINT, lift.CHECKPOINT, retime.CHECKPOINT)}
    seen = set()
    for name in packs.ORDER:
        m = packs.manifest(name)
        assert m["pack"] == name and m["version"] == "1.0.0"
        for f in m["files"]:
            if f["kind"] == "runtime":
                continue
            assert len(f["sha256"]) == 64 and f["bytes"] > 0
            e = licences.lookup(f["licence"])
            assert e is not None and e["status"] in licences.CLIENT_OK, f["licence"]
            if f["kind"] == "hf":
                assert code[f["model"]] == f["rev"], f["model"]
                seen.add(f["model"])
            else:
                if f["name"] in cks:
                    assert cks[f["name"]] == f["sha256"]
    assert {"openai/whisper-large-v3-turbo", "Qwen/Qwen3-VL-2B-Instruct", "facebook/sam3"} <= seen
    starter = sum(packs.size_gb(packs.manifest(n)) for n in packs.STARTER)
    assert 4.0 < starter < 5.0  # Decision D1: the 4.5 GB starter
    assert packs.model_pack("facebook/sam3") == "compositing" and packs.model_pack("ffmpeg") is None


def _fake_pack(tmp_path, version, payload: bytes, name="testpack"):
    sha = hashlib.sha256(payload).hexdigest()
    return {"pack": name, "version": version, "files": [{"kind": "url", "name": "w.bin", "url": "https://example.org/w.bin", "sha256": sha,
                                                         "bytes": len(payload), "licence": "ffmpeg", "v1": version == "1.0.0"},
                                                        {"kind": "hf", "model": "org/model", "rev": "r" + version.replace(".", ""), "path": "model.safetensors",
                                                         "sha256": sha, "bytes": len(payload), "licence": "ffmpeg"}],
            "needs": {}, "capabilities": []}


def _fetchers(payload: bytes, fail_first: list):
    def url(files, log):
        for f in files:
            dst = packs.file_path(f)
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + ".part")
            have = part.read_bytes() if part.exists() else b""
            if fail_first and not have:  # the first attempt breaks off at 40 percent
                part.write_bytes(payload[: int(len(payload) * 0.4)])
                fail_first.pop()
                raise packs.PackError("connection reset")
            part.write_bytes(have + payload[len(have):])  # resume from the partial file
            part.replace(dst)

    def hf(files, log):
        for f in files:
            p = packs.file_path(f)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
    return {"url": url, "hf": hf}


def test_pack_install_resumes_verifies_and_rolls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "ml"))
    v1, v2 = b"A" * 5000, b"B" * 6000
    m1, m2 = _fake_pack(tmp_path, "1.0.0", v1), _fake_pack(tmp_path, "1.0.1", v2)
    broken = [True]
    with pytest.raises(packs.PackError, match="reset"):
        packs.install("testpack", m1, log=lambda s: None, fetchers=_fetchers(v1, broken))
    assert packs.active("testpack") is None  # nothing active after a break
    part = packs.file_path(m1["files"][0]).with_name("w.bin.part")
    assert part.stat().st_size == 2000
    packs.install("testpack", m1, log=lambda s: None, fetchers=_fetchers(v1, []))
    assert packs.active("testpack")["version"] == "1.0.0"
    assert packs.pins({"org/model": "code"})["org/model"] == "r100"
    ck = packs.checkpoint({"name": "w.bin", "url": "u", "sha256": m1["files"][0]["sha256"]})
    assert Path(ck["path"]).read_bytes() == v1
    packs.install("testpack", m2, log=lambda s: None, fetchers=_fetchers(v2, []))
    assert packs.pins({"org/model": "code"})["org/model"] == "r101"
    assert Path(packs.checkpoint({"name": "w.bin", "url": "u", "sha256": "x"})["path"]).read_bytes() == v2
    assert packs.file_path(m1["files"][0]).read_bytes() == v1  # the previous version stays on disk
    assert packs.rollback("testpack") == "1.0.0"
    assert packs.pins({"org/model": "code"})["org/model"] == "r100"
    assert Path(packs.checkpoint({"name": "w.bin", "url": "u", "sha256": "x"})["path"]).read_bytes() == v1


def test_a_flipped_byte_fails_verification_and_is_not_activated(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "ml"))
    payload = b"C" * 4096
    m = _fake_pack(tmp_path, "1.0.0", payload)
    bad = {"url": _fetchers(payload, [])["url"], "hf": lambda files, log: [(packs.file_path(f).parent.mkdir(parents=True, exist_ok=True),
                                                                            packs.file_path(f).write_bytes(b"D" + payload[1:])) for f in files]}
    with pytest.raises(packs.PackError, match="did not verify"):
        packs.install("testpack", m, log=lambda s: None, fetchers=bad)
    assert packs.active("testpack") is None
    assert "sha256 mismatch" in packs.verify("testpack", deep=True, m=m)["org/model/model.safetensors"]


def test_a_pack_naming_a_blocked_model_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "ml"))
    m = _fake_pack(tmp_path, "1.0.0", b"x")
    m["files"][0]["licence"] = "sczhou/ProPainter"  # nc in the registry
    with pytest.raises(packs.PackError, match="blocks in client work"):
        packs.install("testpack", m, log=lambda s: None, fetchers=_fetchers(b"x", []))


class _Resp:
    def __init__(self, data, status):
        self.data, self.status, self.headers = data, status, {}

    def read(self, n=-1):
        out, self.data = self.data[:n], self.data[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_resumes_with_a_range_request(tmp_path, monkeypatch):
    body = bytes(range(256)) * 40
    seen = []

    class Opener:
        def open(self, req, timeout=None):
            rng = req.headers.get("Range")
            seen.append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            return _Resp(body[start:], 206 if rng else 200)
    monkeypatch.setattr(net, "_opener", lambda follow: Opener())
    monkeypatch.setattr(net.safety, "check_public_https", lambda url: None)
    out = tmp_path / "w.bin"
    (tmp_path / "w.bin.part").write_bytes(body[:4000])
    net.download("https://example.org/w.bin", out, resume=True)
    assert out.read_bytes() == body and seen == ["bytes=4000-"]


# ------------------------------------------------------------------ B2.4 policy and egress
def test_policy_resolution_and_the_reasoning_rule(tmp_path):
    assert policy.workspace_default(tmp_path) == "local_preferred"  # D2
    policy.set_workspace_default(tmp_path, "local_only")
    assert policy.resolve(tmp_path, {"policy": {}}, {}) == "local_only"
    assert policy.resolve(tmp_path, {"policy": {"execution": "fastest"}}, {}) == "fastest"
    assert policy.resolve(tmp_path, {"policy": {"execution": "fastest"}}, {"execution_policy": "local_preferred"}) == "local_preferred"
    with pytest.raises(policy.PolicyError):
        policy.check("cloud")
    r = policy.reasoning_rule("local_only")  # D3: text and small labelled thumbnails
    assert r["text"] and r["thumbnails"] and r["thumbnail_max_px"] == 384 and not r["full_frames"] and not r["media"]


def test_share_for_reasoning_records_text_and_thumbnails_and_refuses_media(tmp_path):
    from PIL import Image

    s = Store(tmp_path / "ws")
    src = tmp_path / "f.jpg"
    Image.new("RGB", (1920, 1080), (200, 100, 50)).save(src)
    th = policy.thumbnail(src, tmp_path / "t.jpg", "shot 3, 00:04.2", "local_only")
    assert max(Image.open(th).size) <= 384
    policy.share_for_reasoning(s, "job_x", "transcript text", "text", 900, "local_only")
    policy.share_for_reasoning(s, "job_x", "shot 3 thumbnail", "thumbnail", th.stat().st_size, "local_only", px=384)
    with pytest.raises(policy.PolicyError):
        policy.share_for_reasoning(s, "job_x", "a frame", "frame", 10, "local_only")
    with pytest.raises(policy.PolicyError):
        policy.share_for_reasoning(s, "job_x", "the clip", "media", 10, "fastest")
    with pytest.raises(policy.PolicyError):
        policy.share_for_reasoning(s, "job_x", "big", "thumbnail", 10, "local_only", px=1024)
    rows = policy.egress(s, "job_x")
    assert [r["kind"] for r in rows] == ["text", "thumbnail"] and "claude" in policy.egress_summary(rows)


# ------------------------------------------------------------------ B2.3 scheduler, B2.5 fallback, through real jobs
def test_a_local_job_records_that_nothing_left_the_device(ws, monkeypatch):
    def no_network(self, addr):
        raise AssertionError(f"network connect during a local job: {addr}")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    jid = submit(ws, {"a": ["b2gpu", {"tag": "x"}], "b": ["b2local", {}]}, execution_policy="local_only")
    Worker(ws).run_once()
    st = Jobs(ws).status(jid)
    assert st["state"] == "completed" and st["left_device"]["summary"] == "Nothing left this device."
    assert Jobs(ws).job(jid)["options"]["execution_policy"] == "local_only"
    assert not scheduler.leases(ws)  # GPU and CPU leases are released


def test_low_memory_pauses_with_a_visible_blocker_and_resumes_keeping_finished_stages(ws, fake_res):
    jobs = Jobs(ws)
    jid = submit(ws, {"a": ["b2local", {}], "b": ["b2gpu", {}]})
    w = Worker(ws)
    w.run_once()
    assert jobs.status(jid)["state"] == "completed"
    jid = submit(ws, {"a": ["b2local", {"tag": "2"}], "b": ["b2gpu", {"tag": "2"}]})
    fake_res(mem_gb=2.0)  # under the 3 GB soft floor (D6)
    w.run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "memory"
    assert "2.0 GB available" in st["blocker"]["message"] and st["blocker"]["clears"]
    assert any("blocker" == e["kind"] for e in jobs.events(jid))
    assert scheduler.wake(ws) == []  # still low: stays paused, still says why
    fake_res(mem_gb=12.0)
    assert w.run_once() == jid
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["blocker"] is None
    assert E.runs(Path(jobs.job_dir(jid))) == ["a", "b", "c"]  # nothing ran twice


def test_low_disk_pauses_and_cleanup_never_touches_protected(ws, fake_res):
    jobs = Jobs(ws)
    jid = submit(ws, {"b": ["b2local", {}]})
    fake_res(disk_gb=12.0)  # under max(20, 2x2) soft floor
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "disk" and "luigi resources clean" in st["blocker"]["clears"]
    res = storage.clean(ws, apply=False)
    assert all(i["class"] != "protected" for i in res["items"])
    fake_res(disk_gb=100.0)
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed"


def test_the_hard_floor_stops_the_ml_process_and_pauses_instead_of_failing(ws, fake_res):
    import threading

    jobs = Jobs(ws)
    jid = submit(ws, {"a": ["b2local", {}], "b": ["b2gpu", {"child": True}]})
    timer = threading.Timer(2.0, lambda: fake_res(mem_gb=1.0))  # drops under 1.5 GB while stage b's child runs
    timer.start()
    t0 = time.time()
    Worker(ws).run_once()
    timer.join()
    st = jobs.status(jid)
    assert time.time() - t0 < 20, "the child process was not stopped"
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "memory" and "hard" in st["blocker"]["message"]
    assert [s["status"] for s in st["stage_list"]] == ["done", "pending", "pending"]
    fake_res(mem_gb=12.0)
    jobs.set_state(jid, "waiting_for_resources", "test: switch the stand-in to a short run")
    with ws.tx() as db:
        o = json.loads(db.execute("SELECT options FROM jobs WHERE id=?", (jid,)).fetchone()[0])
        o["calls"]["b"][1]["child"] = False
        db.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps(o), jid))
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed"
    assert E.runs(Path(jobs.job_dir(jid))).count("a") == 1


def test_media_encoder_export_holds_heavy_gpu_work_and_says_so(ws, fake_res, monkeypatch):
    monkeypatch.setattr(scheduler, "HEAVY_GPU", {"matte_b2"})
    jobs = Jobs(ws)
    fake_res(adobe="premiere,mediaencoder:exporting")
    jid = submit(ws, {"a": ["b2gpu", {"tag": "light"}], "b": ["matte_b2", {}]})
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "adobe"
    assert "Media Encoder is exporting" in st["blocker"]["message"] and "export finishes" in st["blocker"]["clears"]
    assert st["stage_list"][0]["status"] == "done"  # light GPU work still ran (Premiere open adds a reserve, not a hold)
    fake_res(adobe="premiere")
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed"


def test_one_gpu_stage_at_a_time_shows_who_holds_the_gpu(ws, monkeypatch):
    monkeypatch.setattr(scheduler, "GPU_WAIT_S", 0.5)
    jobs = Jobs(ws)
    other = scheduler.acquire(ws, "gpu", 1, 1, "job_other", "matte", "someone-else")
    assert other and scheduler.acquire(ws, "gpu", 1, 1, "job_x", "s", "h") is None  # D4: one GPU lease per machine
    jid = submit(ws, {"a": ["b2gpu", {}]})
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "gpu" and "job_other" in st["blocker"]["message"]
    scheduler.release(ws, other)
    Worker(ws).run_once()
    assert jobs.status(jid)["state"] == "completed"


def test_a_restarted_job_does_not_wait_on_the_gpu_lease_its_dead_attempt_left(ws, monkeypatch):
    monkeypatch.setattr(scheduler, "GPU_WAIT_S", 0.5)
    jobs = Jobs(ws)
    jid = submit(ws, {"a": ["b2gpu", {}]})
    jobs.claim("dead-worker", 0.01)  # a worker took the job, leased the GPU and died
    assert scheduler.acquire(ws, "gpu", 1, 1, jid, "a", f"dead-worker:{jid}")
    time.sleep(0.05)
    assert Worker(ws).run_once() == jid
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["blocker"] is None and not scheduler.leases(ws)


def test_a_capability_called_inside_gpu_work_shares_the_lease(ws):
    jid = submit(ws, {"a": ["b2nest", {}]})
    Worker(ws).run_once()
    st = Jobs(ws).status(jid)
    assert st["state"] == "completed" and st["outputs"]["a"]["inner"] == "local-mps" and st["blocker"] is None
    assert not scheduler.leases(ws)


def test_fallback_ladder_smaller_model_then_cpu_each_recorded(ws, machine, monkeypatch):
    monkeypatch.setitem(fallback.SMALLER, "b2gpu", [({"tracker": "small"}, "b2gpu:small", "small tracker instead of big: softer edges")])
    need = {"b2gpu": {"ram_gb": 2.0, "accel_gb": 12.0}, "b2gpu:small": {"ram_gb": 1.0, "accel_gb": 3.0}}
    monkeypatch.setattr(scheduler, "estimate", lambda cap, key=None: need.get(key) or need.get(cap) or {"ram_gb": 0.1, "accel_gb": 0.0})
    jobs = Jobs(ws)
    jid = submit(ws, {"a": ["b2gpu", {}]})
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["outputs"]["a"]["tracker"] == "small"
    assert any("small tracker" in f and "needs about 12.0 GB" in f for f in st["fallbacks"])
    # no smaller model fits: the CPU (b2gpu is put in the CPU subset for this test)
    machine["accel_gb"] = 1.0
    monkeypatch.setattr(fallback, "CPU_SUBSET", fallback.CPU_SUBSET | {"b2gpu"})
    jid = submit(ws, {"a": ["b2gpu", {"tag": "cpu"}]})
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["outputs"]["a"]["backend"] == "local-cpu" and any("CPU" in f for f in st["fallbacks"])


def test_preview_jobs_lower_resolution_first(ws, machine, monkeypatch):
    need = {"b2gpu": {"ram_gb": 2.0, "accel_gb": 14.0}}
    monkeypatch.setattr(scheduler, "estimate", lambda cap, key=None: need.get(cap, {"ram_gb": 0.1, "accel_gb": 0}))
    jid = submit(ws, {"a": ["b2gpu", {}]}, preview=True)
    Worker(ws).run_once()
    st = Jobs(ws).status(jid)
    assert st["outputs"]["a"]["width"] == 256 and any("preview resolution halved" in f for f in st["fallbacks"])


def test_hosted_asks_first_and_records_what_left(ws, monkeypatch):
    jobs = Jobs(ws)
    monkeypatch.setattr(sys.modules["luigi.edit.backends"], "available", lambda b: (True, "test"))
    jid = submit(ws, {"a": ["b2hosted", {"send": "https://queue.fal.run/fal-ai/x"}]})
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "waiting_for_input" and st["decisions_waiting"][0]["id"] == "hosted"  # D7: hosted always asks
    assert st["blocker"]["kind"] == "approval" and st["left_device"]["summary"] == "Nothing left this device."
    jobs.answer(jid, "hosted", "Allow hosted")
    Worker(ws).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and "queue.fal.run" in st["left_device"]["summary"]
    send = st["left_device"]["sends"][0]
    assert send["kind"] == "upload" and send["bytes"] == 1234 and send["capability"] == "b2hosted"


def test_local_only_never_sends_and_says_why(ws, monkeypatch):
    monkeypatch.setattr(sys.modules["luigi.edit.backends"], "available", lambda b: (True, "test"))
    jid = submit(ws, {"a": ["b2hosted", {"send": "https://queue.fal.run/x"}]}, execution_policy="local_only")
    Worker(ws).run_once()
    st = Jobs(ws).status(jid)
    assert st["state"] == "waiting_for_resources" and st["blocker"]["kind"] == "policy" and "Local only" in st["blocker"]["message"]
    assert st["left_device"]["sends"] == []


def test_cpu_only_tier_refuses_outside_the_subset(ws, machine, monkeypatch):
    machine["tier"] = "cpu-only"
    monkeypatch.setattr(devices, "has", lambda dev: dev == "cpu")
    jid = submit(ws, {"a": ["b2gpu", {}]}, execution_policy="local_only")
    Worker(ws).run_once()
    st = Jobs(ws).status(jid)
    assert st["state"] == "waiting_for_resources" and "not in the CPU-only subset (D10)" in st["blocker"]["message"]
    assert fallback.cpu_allowed("transcript", "cpu-only") and fallback.cpu_allowed("colour", "cpu-only") and not fallback.cpu_allowed("matte", "cpu-only")  # D10


def test_a_missing_pack_asks_to_install_and_the_job_resumes(ws, monkeypatch):
    from luigi.edit import backends as B
    from luigi.edit.contract import Capability, Output
    from luigi.edit.registry import register, unregister

    @register
    class NeedsPack(Capability):
        name = "b2pack"
        backends = (B.LOCAL_MPS,)

        def models(self, backend, params):
            return ["facebook/sam3"]

        def execute(self, inputs, params, backend, work):
            (work / "o").write_text("ok")
            return Output(files={"o": work / "o"})
    try:
        installed = []
        monkeypatch.setattr(packs, "install", lambda name, **kw: installed.append(name))
        jobs = Jobs(ws)
        jid = submit(ws, {"a": ["b2pack", {}]})
        Worker(ws).run_once()
        st = jobs.status(jid)
        assert st["state"] == "waiting_for_input" and st["decisions_waiting"][0]["id"] == "install:compositing"
        assert "GB to download" in st["decisions_waiting"][0]["question"]
        jobs.answer(jid, "install:compositing", "Install")
        Worker(ws).run_once()
        assert installed == ["compositing"]
    finally:
        unregister("b2pack")


def test_a_worker_restart_resumes_offline_under_local_only(ws, monkeypatch):
    jobs = Jobs(ws)
    jid = submit(ws, {"a": ["b2local", {}], "b": ["b2gpu", {"sleep": 0}]}, execution_policy="local_only")
    w = Worker(ws)
    job = jobs.claim("dead-worker", 0.01)  # a worker took the job and died
    jobs.stage_start(jid, "a")
    time.sleep(0.05)
    assert job["id"] == jid

    def no_network(self, addr):
        raise AssertionError(f"network connect while offline: {addr}")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert w.run_once() == jid
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["left_device"]["summary"] == "Nothing left this device."


# ------------------------------------------------------------------ B2.7 storage and cleanup
def _entry(root: Path, cap: str, key: str, src: Path | None, age_days: float, size=1000):
    e = root / "edit" / cap / key
    e.mkdir(parents=True)
    (e / "result.json").write_text("{}")
    (e / "data.bin").write_bytes(b"z" * size)
    if src is not None:
        (e / "sources.json").write_text(json.dumps({"src": {"path": str(src), "sha256": "x", "bytes": src.stat().st_size if src.exists() else 5}}))
    t = time.time() - age_days * 86400
    os.utime(e, (t, t))
    return e


def test_cleanup_offers_only_old_rebuildable_entries_whose_originals_exist(tmp_path, monkeypatch):
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "ml"))
    cache = tmp_path / "cache"
    s = Store(tmp_path / "ws")
    Service(s).create("demo", "Demo")
    media = s.project_dir("demo") / "media"
    media.mkdir(parents=True, exist_ok=True)
    (media / "orig.mov").write_bytes(b"o" * 500)
    src = tmp_path / "take.mov"
    src.write_bytes(b"t" * 300)
    gone = tmp_path / "gone.mov"
    old = _entry(cache, "ingest", "k1", src, 40)
    fresh = _entry(cache, "ingest", "k2", src, 3)
    orphan = _entry(cache, "ingest", "k3", gone, 40)  # its original is gone: the proxy may be the only copy
    unknown = _entry(cache, "faces", "k4", None, 40)  # made before B2 recorded sources
    partial = cache / "edit" / "faces" / ".k5.partial-1-2"
    partial.mkdir(parents=True)
    failed = cache / "edit" / "_failed"
    failed.mkdir(parents=True)
    items = {Path(i["path"]): i for i in storage.scan(s, cache)}
    assert items[old]["offer"] and not items[fresh]["offer"] and "30 days" in items[fresh]["keep_reason"]
    assert not items[orphan]["offer"] and "only copy" in items[orphan]["keep_reason"]
    assert not items[unknown]["offer"] and "cannot be confirmed" in items[unknown]["keep_reason"]
    assert items[partial]["offer"] and items[failed]["offer"]
    assert items[media]["class"] == "protected" and not items[media]["offer"]
    dry = storage.clean(s, cache, apply=False)
    assert old.exists() and dry["freed_bytes"] >= 1000
    done = storage.clean(s, cache, apply=True)
    assert not old.exists() and fresh.exists() and orphan.exists() and unknown.exists() and (media / "orig.mov").exists() and src.exists()
    log = [json.loads(x) for x in (s.dir / "cleanup.log").read_text().splitlines()]
    assert {Path(x["removed"]) for x in log} == {Path(i["path"]) for i in done["items"]}


def test_cache_entries_record_their_sources(tmp_path):
    from luigi.edit.contract import run

    src = tmp_path / "a.mov"
    src.write_bytes(b"abc")
    r = run("b2local", {"src": src}, {}, cache_root=tmp_path / "c")
    sj = json.loads((Path(r.files["out"]).parent / "sources.json").read_text())
    assert sj["src"]["path"] == str(src.resolve()) and sj["src"]["bytes"] == 3


# ------------------------------------------------------------------ B2.8 preflight
def test_preflight_reports_protection_that_will_not_run(tmp_path, monkeypatch, machine):
    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "empty_ml"))
    s = Store(tmp_path / "ws")
    svc = Service(s)
    svc.create("demo", "Demo")
    doc = s.revision("demo")["doc"]
    rep = preflight.run(s, {**doc, "slug": "demo"}, "local_preferred", {"require_checks": ["faces", "product"]})
    by = {r["message"].split(":")[0]: r for r in rep["rows"] if r["area"] == "protection"}
    assert by["face check"]["status"] == "blocking" and "WILL NOT RUN" in by["face check"]["message"]
    assert by["product check"]["status"] == "ready"
    assert rep["protection_missing"] == ["faces"] and "will NOT run: faces" in preflight.one_line(rep)
    rep2 = preflight.run(s, {**doc, "slug": "demo"}, "local_preferred")
    assert any("no protection checks required" in r["message"] for r in rep2["rows"])


def test_render_job_runs_preflight_first_and_is_not_ready_without_its_face_check(tmp_path, monkeypatch):
    from b1_fixtures import make_project

    monkeypatch.setenv("LUIGI_ML_HOME", str(tmp_path / "empty_ml"))
    profile._MEMO["key"] = None
    s = Store(tmp_path / "ws")
    svc, jobs = Service(s), Jobs(s)
    make_project(svc, tmp_path)
    jid = jobs.submit("demo", "render", options={"require_checks": ["faces"]})
    Worker(s).run_once()
    st = jobs.status(jid)
    assert st["state"] == "completed" and st["ready"] is False
    msgs = [e["message"] for e in jobs.events(jid, "state")]
    assert any(m.startswith("preflight:") for m in msgs) and "did not run here (faces)" in msgs[-1]
    pre = [c for c in jobs.checks(jid) if c["requirement"].startswith("preflight")]
    assert pre and any(c["requirement"] == "preflight protection" and c["status"] == "fail" for c in pre)
    assert st["left_device"]["summary"] == "Nothing left this device."


# ------------------------------------------------------------------ B2.6 proxies
def test_proxy_mapping_is_measured_and_recorded_on_the_project(tmp_path):
    from b1_fixtures import clip

    from luigi.project.assets import describe_file
    from luigi.project.ids import new_id
    from luigi.resources import proxies

    s = Store(tmp_path / "ws")
    svc = Service(s)
    svc.create("demo", "Demo")
    src = clip(tmp_path / "take.mp4", 2.0, (120, 90, 60), bursts=((0.2, 0.6), (1.0, 1.5)))
    aid = new_id("ast")
    svc.apply("demo", 1, [{"op": "asset.add", "id": aid, "asset": describe_file(src)}])
    rows = proxies.make(s, "demo", apply=True, log=lambda m: None)
    assert rows[0]["verified"], rows[0]["problems"]
    m = rows[0]["mapping"]
    assert m["source_frames"] == m["proxy_frames"] == 60 and m["aspect_ok"] and abs(m["audio_offset_ms"]) <= 1.0
    doc = s.revision("demo")["doc"]
    assert doc["assets"][aid]["proxy"]["verified"] and doc["assets"][aid]["proxy"]["made_by"].startswith("ingest:")
    assert proxies.render_source(doc["assets"][aid]) == doc["assets"][aid]["original"]  # renders use the original
