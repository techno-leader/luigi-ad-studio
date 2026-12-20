"""P2 of the editing engine: matte v1 (trimap, matting, temporal filter, QC) and cleanplate. No model runs here
except the `ml` + `golden` test at the end; the hosted engines are faked."""
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from luigi.edit import CapabilityError, LicenceBlocked, licences, qc, run
from luigi.edit import backends as B
from luigi.edit.registry import get
from luigi.ledger import Ledger
from luigi.media import ffmpeg

WORKER = Path(__file__).resolve().parent.parent / "luigi" / "edit" / "ml" / "matte_v1.py"


@pytest.fixture(scope="module")
def worker():
    spec = importlib.util.spec_from_file_location("matte_v1_under_test", WORKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


def frames_dir(tmp_path, n=6, w=64, h=96, moving=True):
    """n small RGB frames with a square that moves right, and its alpha."""
    d = tmp_path / "frames"
    d.mkdir()
    fr, al = [], []
    for i in range(n):
        a = np.zeros((h, w), np.uint8)
        x = 10 + (3 * i if moving else 0)
        a[30:60, x:x + 24] = 255
        im = np.full((h, w, 3), 90, np.uint8)
        im[a > 0] = (200, 160, 120)
        p, q = d / f"f{i + 1:05d}.png", d / f"m{i + 1:05d}.png"
        Image.fromarray(im).save(p)
        Image.fromarray(a).save(q)
        fr.append(p)
        al.append(q)
    return fr, al


# ---------------------------------------------------------------- matte v1: parameters, models, licences
def test_matte_v1_models_default_are_client_clean():
    cap = get("matte")
    p = cap.validate({"objects": [{"prompt": "woman"}, {"prompt": "bottle", "frame": 120}]})
    m = cap.models(B.LOCAL_MPS, p)
    assert m == ["facebook/sam2.1-hiera-large", "IDEA-Research/grounding-dino-base", "hustvl/vitmatte-base-distinctions-646", "torchvision/raft_large_C_T_V2"]
    assert "R&D" not in licences.check(m, "client")
    assert cap.version == "1.1"  # P7: presence QC (subjects may enter and leave the frame)


def test_matte_v1_models_per_option():
    cap = get("matte")
    box = {"objects": [{"box": [1, 2, 3, 4]}], "reprompt_every": 0, "hair": "off"}
    assert cap.models(B.LOCAL_CUDA, cap.validate(box | {"matting": "guided", "flow": "off", "model": "tiny"})) == ["facebook/sam2.1-hiera-tiny"]
    assert cap.models(B.LOCAL_MPS, cap.validate(box | {"tracker": "edgetam", "matting": "birefnet", "flow": "raft_small"})) == [
        "yonigozlan/EdgeTAM-hf", "ZhengPeng7/BiRefNet_HR-matting", "torchvision/raft_small_C_T_V2"]
    assert cap.models(B.LOCAL_CUDA, cap.validate({"objects": [{"prompt": "woman"}], "tracker": "sam3", "hair": "off"}))[0] == "facebook/sam3"
    fal = cap.models(B.FAL, cap.validate({"objects": [{"prompt": "woman"}], "hair": "off"}))
    assert fal[0] == "fal-ai/sam-3-1/video" and "IDEA-Research/grounding-dino-base" not in fal
    for models in (cap.models(b, cap.validate({})) for b in cap.backends):
        licences.check(models, "client")  # every default chain is cleared for client work


def test_matte_v1_rejects_bad_values():
    cap = get("matte")
    for bad in ({"tracker": "sam4"}, {"matting": "matanyone2"}, {"flow": "farneback"}, {"hair": "maybe"}, {"reprompt_iou": 1.5},
                {"hole_max": -0.1}, {"matting_tile": 100}, {"despill": 2}, {"tracker": "sam3", "objects": [{"box": [1, 2, 3, 4]}]}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)
    # every P0 parameter still works
    cap.validate({"objects": [{"prompt": "woman"}], "model": "tiny", "precision": "bf16", "edge_band": 8, "edge_radius": 4, "temporal": False,
                  "cutout": False, "strip": 0})


def test_rd_only_models_never_pass_client_mode():
    for m in ("pq-yang/MatAnyone2", "sczhou/ProPainter", "zibojia/minimax-remover", "nikopueringer/CorridorKey", "cvlab-kaist/VideoMaMa"):
        with pytest.raises(LicenceBlocked):
            licences.check([m], "client")
        assert licences.check([m], "rd").startswith("R&D ONLY")
    for m in ("fal-ai/ltx-2.3-quality/inpaint", "bria/bria_video_eraser", "fal-ai/sam-3-1/video", "Wan-AI/Wan2.1-VACE-1.3B"):
        licences.check([m], "client")


def test_matte_fal_estimate():
    cap = get("matte")
    p = cap.validate({"objects": [{"prompt": "woman"}], "start": 0, "end": 5, "fps": 30})
    assert cap.estimate({}, p, B.FAL) == 0.1  # 150 frames = 10 x 16-frame blocks at USD 0.01
    assert cap.estimate({}, p, B.LOCAL_MPS) == 0.0


# ---------------------------------------------------------------- worker helpers (numpy; OpenCV ones skip without it)
def test_bucket_span_gives_few_crop_sizes(worker):
    # matting crops grow to 256 px steps inside the frame, so MPS sees few shapes
    assert worker.bucket_span(100, 300, 1080) == (72, 328)
    assert worker.bucket_span(0, 10, 1080) == (0, 256)
    assert worker.bucket_span(1000, 1080, 1080) == (824, 1080)
    assert worker.bucket_span(5, 1070, 1080) == (0, 1080)
    sizes = {worker.bucket_span(a, a + n, 1920)[1] - worker.bucket_span(a, a + n, 1920)[0]
             for a in range(0, 900, 37) for n in range(300, 1000, 13)}
    assert sizes <= {256, 512, 768, 1024}


def test_box_iou_and_bbox(worker):
    assert worker.box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert worker.box_iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(worker.box_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9
    assert worker.box_iou(None, [0, 0, 1, 1]) == 0.0
    m = np.zeros((20, 30), bool)
    m[5:8, 10:13] = True
    assert worker.bbox(m) == [10, 5, 13, 8] and worker.bbox(np.zeros((4, 4), bool)) is None


def test_nearest_pass(worker):
    assert worker.nearest_choice(10, [0]) == "fwd"
    assert worker.nearest_choice(10, [120]) == "bwd"
    assert worker.nearest_choice(60, [0, 120]) == "both"
    assert worker.nearest_choice(100, [0, 120]) == "bwd"


def test_merge_corrections_takes_nearest_seed(worker):
    objs = [{"prompts": [{"frame": 0}]}, {"prompts": [{"frame": 12}], "parent": 0}]
    a, b = np.zeros((2, 2), np.uint8), np.full((2, 2), 255, np.uint8)
    probs = [[a] * 20, [b] * 20]
    pres = [[1.0] * 20, [0.5] * 20]
    p, s = worker.merge_corrections(objs, probs, pres, 1, 20)
    assert len(p) == 1 and p[0][5] is a and p[0][7] is b and p[0][19] is b and s[0][12] == 0.5


def test_fill_holes_enclosed_and_moving_pockets(worker):
    pytest.importorskip("cv2")
    m = np.zeros((200, 200), bool)
    m[20:200, 40:160] = True
    m[60:110, 70:130] = False  # enclosed: a held product the tracker left out
    m[150:200, 60:100] = False  # touches the bottom edge
    still = np.zeros((200, 200), np.float32)
    out, n = worker.fill_holes(m, 0.25, motion=still)
    assert not out[80, 90] and not out[180, 80] and n < 1000  # still pockets are background seen through
    out0, n0 = worker.fill_holes(m, 0.25)
    assert out0[80, 90] and not out0[180, 80] and n0 >= 50 * 60  # no flow: enclosed filled, edge pocket left
    moving = still.copy()
    moving[60:110, 70:130] = 40.0
    moving[150:200, 60:100] = 40.0
    out2, _ = worker.fill_holes(m, 0.25, motion=moving)
    assert out2[80, 90] and out2[180, 80]  # they move against the background: held objects
    specks = m.copy()
    specks[30:40, 120:130] = False
    assert worker.fill_holes(specks, 0.25, motion=still)[0][35, 125]  # a speck hole always closes
    big = np.zeros((100, 100), bool)
    big[10:90, 10:90] = True
    big[20:80, 20:80] = False  # larger than hole_max x area: a real gap
    assert not worker.fill_holes(big, 0.25)[0][50, 50]


def test_clean_object_drops_specks(worker):
    pytest.importorskip("cv2")
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True
    m[80:82, 80:82] = True
    m[70:90, 10:30] = True
    out = worker.clean_object(m, 0.02)
    assert out[20, 20] and out[75, 15] and not out[81, 81]
    assert not worker.clean_object(m, 1.0)[75, 15]  # 1.0 keeps the largest only


def test_trimap_band_grows_with_motion_and_hair(worker):
    pytest.importorskip("cv2")
    hard = np.zeros((200, 200), bool)
    hard[50:150, 50:150] = True
    p = {"edge_band": 10, "flow_gain": 0.5, "hair_band": 30, "band_max": 80}
    still = worker.trimap(hard, np.zeros((200, 200), np.float32), [], p)
    fast = worker.trimap(hard, np.full((200, 200), 60.0, np.float32), [], p)
    hair = worker.trimap(hard, None, [[0, 0, 200, 100]], p)
    assert set(np.unique(still)) == {0, 128, 255}
    unk = [(t == 128).sum() for t in (still, fast)]
    assert unk[1] > 2 * unk[0]
    assert (hair[:100] == 128).sum() > (still[:100] == 128).sum()
    assert still[100, 100] == 255 and still[5, 5] == 0


# ---------------------------------------------------------------- QC module
def test_qc_views():
    fr = np.full((4, 4, 3), 100, np.uint8)
    a = np.zeros((4, 4), np.uint8)
    a[:2] = 255
    ov = qc.overlay(fr, a)
    assert (ov[0] == 100).all() and ov[3, 0, 0] > 100 and ov[3, 0, 1] < 100  # background tinted magenta
    gc = qc.grey_comp(np.full((4, 4, 3), 250, np.uint8), a)
    assert (gc[0] == 250).all() and (gc[3] == 128).all()
    assert qc.matte_view(a).shape == (4, 4, 3)


def test_pick_frames_includes_worst_chatter():
    ch = [0.0] * 50
    ch[30] = 0.9
    f = qc.pick_frames(50, ch, 4)
    assert 0 in f and 49 in f and 30 in f and len(f) == 4 and f == sorted(f)
    assert qc.pick_frames(1, [0.0]) == [0]


def test_edge_box_finds_soft_edge():
    a = np.zeros((200, 200), np.float32)
    a[150:180, 20:50] = 0.5
    x0, y0, x1, y1 = qc.edge_box(a, 60)
    assert x0 <= 20 and x1 >= 50 - 10 and y0 <= 150 and y1 >= 170


def test_qc_and_compare_sheets(tmp_path):
    fr, al = frames_dir(tmp_path)
    out = qc.qc_sheet(fr, al, None, [0.0, 0.01, 0.05, 0.0, 0.0, 0.02], tmp_path / "s.jpg", tw=64, title="t")
    assert Image.open(out).size[0] == 4 * 64 + 18
    cmp = qc.compare_sheet(fr, al, al, None, [0, 5], tmp_path / "c.jpg", tw=64, curves={"a": ([0.1, 0.2], (255, 0, 0))})
    assert Image.open(cmp).size[0] == 6 * 64 + 30


def test_qc_video_and_mask_video(tmp_path):
    from luigi.edit.caps.matte import is_binary_mask, mask_video
    fr, al = frames_dir(tmp_path)
    v = qc.qc_video(fr, al, None, tmp_path / "qc.mp4", 30, scale=1.0)
    assert ffmpeg.duration(v) > 0.1
    m = mask_video(al, tmp_path / "mask.mp4", 30)
    d = tmp_path / "dec"
    d.mkdir()
    ffmpeg.run(["-y", "-loglevel", "error", "-i", str(m), "-vf", "format=gray", str(d / "k%03d.png")])
    dec = sorted(d.glob("*.png"))
    assert len(dec) == 6 and is_binary_mask(dec) and not is_binary_mask(fr)


def test_chatter_summary_skips_first_frame():
    from luigi.edit.caps.matte import chatter_summary
    s = chatter_summary([0.0, 0.1, 0.3])
    assert s["chatter_mean"] == 0.2 and s["chatter_max"] == 0.3


# ---------------------------------------------------------------- hosted paths, faked
class FakeFal:
    """Stands in for FalProvider: records bodies, returns a video the test prepared."""
    bodies: list = []
    reply: Path | None = None

    def __init__(self, *a, **k):
        pass

    def upload(self, path, max_side=2048):
        return "https://fal.example/" + Path(path).name

    def run(self, model, body):
        FakeFal.bodies.append((model, body))
        return {"video": {"url": "https://fal.example/out.mp4"}, "seed": 7}


@pytest.fixture
def fake_fal(monkeypatch):
    import luigi.net
    import luigi.providers.fal

    FakeFal.bodies = []
    monkeypatch.setattr(luigi.providers.fal, "FalProvider", FakeFal)
    monkeypatch.setattr(luigi.net, "download", lambda url, out, *a, **k: shutil.copy(FakeFal.reply, out))
    real = B.available
    monkeypatch.setattr(B, "available", lambda b: (True, "test") if b.hosted else real(b))
    return FakeFal


def make_clip(tmp_path, name="clip.mp4", secs=1.0, colour="red", fps=30):
    p = tmp_path / name
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={colour}:s=64x96:r={fps}:d={secs}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p)])
    return p


def test_cleanplate_params_and_estimate(tmp_path):
    from luigi.edit.caps.cleanplate import grow_filter, ltx_frames, ltx_size, ltx_usd
    cap = get("cleanplate")
    assert cap.inputs == ("src", "mask")
    with pytest.raises(CapabilityError, match="prompt"):
        cap.validate({"engine": "ltx", "prompt": " "})
    with pytest.raises(CapabilityError, match="retired VOID"):
        cap.validate({"engine": "void", "prompt": "wall"})
    for bad in ({"engine": "propainter"}, {"prompt": "x", "grow": 99}, {"prompt": "x", "start": 2, "end": 1}):
        with pytest.raises(CapabilityError):
            cap.validate(bad)
    clip = make_clip(tmp_path, secs=2.0)
    assert cap.estimate({"src": clip}, cap.validate({"engine": "bria"}), B.FAL) == pytest.approx(0.28, abs=0.01)
    assert cap.estimate({"src": clip}, cap.validate({"engine": "ltx", "prompt": "wall"}), B.FAL) == pytest.approx(0.0024)  # 64x96x49 rounds up to 1 MP
    assert ltx_frames(118) == 121 and ltx_frames(1) == 9 and ltx_frames(1000) == 481 and (ltx_frames(147) - 1) % 8 == 0
    assert ltx_size(1080, 1920) == (720, 1280) and ltx_size(64, 96) == (64, 96)
    assert ltx_usd(720, 1280, 121) == pytest.approx(0.2696, abs=1e-4)  # fal's own example: 112 MP
    assert grow_filter(2, True).endswith("negate") and grow_filter(0, False).count("dilation") == 0


def test_cleanplate_runs_on_the_ledger(tmp_path, cache, fake_fal):
    src = make_clip(tmp_path, "src.mp4")
    mask = make_clip(tmp_path, "mask.mp4", colour="white")
    fake_fal.reply = make_clip(tmp_path, "reply.mp4", colour="blue")
    led = Ledger(tmp_path / "spend.jsonl", 2.0, margin_usd=0.1)
    with pytest.raises(CapabilityError, match="ledger"):
        run("cleanplate", {"src": src, "mask": mask}, {"engine": "ltx", "prompt": "an empty wall"}, backend="fal", cache_root=cache)
    r = run("cleanplate", {"src": src, "mask": mask}, {"engine": "ltx", "prompt": "an empty wall"}, backend="fal", cache_root=cache, ledger=led)
    assert r.usd == pytest.approx(0.0024) and led.spent() == pytest.approx(0.0024) and Path(r.files["cleanplate"]).is_file()
    model, body = fake_fal.bodies[0]
    assert model == "fal-ai/ltx-2.3-quality/inpaint" and body["num_frames"] == 25 and body["frames_per_second"] == 24
    assert body["prompt"] == "an empty wall" and body["enable_prompt_expansion"] is False and "mask_video_url" in body
    assert r.metrics["engine"] == "ltx" and round(float(ffmpeg.probe(r.files["cleanplate"])["fps"])) == 30  # back at the source rate
    again = run("cleanplate", {"src": src, "mask": mask}, {"engine": "ltx", "prompt": "an empty wall"}, backend="fal", cache_root=cache, ledger=led)
    assert again.cached and led.spent() == pytest.approx(0.0024)  # a repeat never pays twice
    r2 = run("cleanplate", {"src": src, "mask": mask}, {"engine": "bria"}, backend="fal", cache_root=cache, ledger=led)
    assert fake_fal.bodies[-1][0] == "bria/bria_video_eraser/erase/mask" and r2.usd == pytest.approx(0.14, abs=0.01)


def test_cleanplate_bria_gets_30_fps(tmp_path, cache, fake_fal):
    """Bria refuses over 30 fps: a 60 fps take is sent at 30 fps (clip and mask) and the plate comes back at 60."""
    src = make_clip(tmp_path, "src.mp4", fps=60)
    mask = make_clip(tmp_path, "mask.mp4", colour="white", fps=30)
    fake_fal.reply = make_clip(tmp_path, "reply.mp4", colour="blue", fps=30)
    led = Ledger(tmp_path / "spend.jsonl", 2.0, margin_usd=0.1)
    r = run("cleanplate", {"src": src, "mask": mask}, {"engine": "bria"}, backend="fal", cache_root=cache, ledger=led)
    work = Path(r.files["cleanplate"]).parent
    assert round(float(ffmpeg.probe(work / "src_clip.mp4")["fps"])) == 30
    assert round(float(ffmpeg.probe(r.files["mask_sent"])["fps"])) == 30
    assert round(float(ffmpeg.probe(r.files["cleanplate"])["fps"])) == 60 and r.metrics["frames_in"] == 30
    # a mask a frame short of the clip is padded: both go out with the same frame count
    src2 = make_clip(tmp_path, "src2.mp4", secs=4.9, fps=60)
    short = make_clip(tmp_path, "short.mp4", secs=4.85, colour="white")
    r2 = run("cleanplate", {"src": src2, "mask": short}, {"engine": "bria"}, backend="fal", cache_root=cache, ledger=led)
    def count(f):
        err = ffmpeg.run(["-hide_banner", "-i", str(f), "-map", "0:v", "-f", "null", "-"]).stderr
        err = err.decode() if isinstance(err, bytes) else (err or "")
        return int(err.rsplit("frame=", 1)[1].split()[0])

    w2 = Path(r2.files["cleanplate"]).parent
    assert r2.metrics["frames_in"] == 147 and count(w2 / "src_clip.mp4") == count(r2.files["mask_sent"])


def test_cleanplate_ltx_sends_720p_and_refuses_long_clips(tmp_path, cache, fake_fal):
    src = tmp_path / "big.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=1080x1920:r=60:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)])
    mask = make_clip(tmp_path, "mask.mp4", colour="white")
    fake_fal.reply = make_clip(tmp_path, "reply.mp4", colour="blue")
    led = Ledger(tmp_path / "spend.jsonl", 2.0, margin_usd=0.1)
    r = run("cleanplate", {"src": src, "mask": mask}, {"engine": "ltx", "prompt": "wall"}, backend="fal", cache_root=cache, ledger=led)
    sent = ffmpeg.probe(r.files["mask_sent"])
    assert (sent["width"], sent["height"]) == (720, 1280) and fake_fal.bodies[-1][1]["num_frames"] == 25
    out = ffmpeg.probe(r.files["cleanplate"])
    assert (out["width"], out["height"]) == (1080, 1920) and r.usd == pytest.approx(math.ceil(720 * 1280 * 25 / 1e6) * 0.0024075, abs=1e-4)
    long_src = make_clip(tmp_path, "long.mp4", secs=7.0)
    with pytest.raises(CapabilityError, match="up to 6 s"):
        run("cleanplate", {"src": long_src, "mask": mask}, {"engine": "ltx", "prompt": "wall"}, backend="fal", cache_root=cache, ledger=led)


def test_cleanplate_bria_refuses_long_clips(tmp_path, cache, fake_fal):
    src = make_clip(tmp_path, "src.mp4", secs=6.0)
    mask = make_clip(tmp_path, "mask.mp4", secs=6.0, colour="white")
    led = Ledger(tmp_path / "spend.jsonl", 5.0, margin_usd=0.1)
    with pytest.raises(CapabilityError, match="under 5 s"):
        run("cleanplate", {"src": src, "mask": mask}, {"engine": "bria"}, backend="fal", cache_root=cache, ledger=led)
    assert led.spent() == 0.0


def test_cleanplate_defaults_to_bria_and_validates_remove():
    """LTX painted a new person into a person-shaped mask on its first live run (24 Nov 2026): Bria is the default."""
    from luigi.edit.caps.matte import DETECTOR
    cap = get("cleanplate")
    p = cap.validate({})
    assert p["engine"] == "bria" and p["remove"] is None and cap.version == "1.2"
    assert cap.models(B.FAL, p) == ["bria/bria_video_eraser"]
    assert cap.models(B.FAL, cap.validate({"remove": "person"})) == ["bria/bria_video_eraser", DETECTOR]
    for bad in (" ", 3):
        with pytest.raises(CapabilityError, match="remove"):
            cap.validate({"remove": bad})


def test_cleanplate_removal_verdict():
    from luigi.edit.caps.cleanplate import removal_verdict
    # the live LTX failure: a confident person box almost wholly inside the mask on every frame
    ltx = [{"frame": i, "boxes": [{"box": [120, 410, 720, 1915], "score": 0.88, "inside": 0.95}]} for i in range(4)]
    assert removal_verdict(ltx) == {"still_there": 0.88, "frames_still_there": 4, "frames_checked": 4}
    # a person elsewhere in the shot (box mostly outside the mask) or a weak box does not count
    other = [{"frame": 0, "boxes": [{"box": [0, 0, 10, 10], "score": 0.9, "inside": 0.1}, {"box": [0, 0, 10, 10], "score": 0.2, "inside": 1.0}]},
             {"frame": 1, "boxes": []}]
    assert removal_verdict(other) == {"still_there": 0.0, "frames_still_there": 0, "frames_checked": 2}


def test_detect_worker_inside_fraction():
    from luigi.edit.ml.detect_gdino import inside_fraction
    m = np.zeros((100, 100), bool)
    m[:, :50] = True
    assert inside_fraction(m, [0, 0, 50, 100]) == 1.0 and inside_fraction(m, [0, 0, 100, 100]) == 0.5
    assert inside_fraction(m, [60, 0, 100, 100]) == 0.0 and inside_fraction(m, [200, 200, 300, 300]) == 0.0


def test_cleanplate_removal_check_fails_qc(tmp_path, cache, fake_fal, monkeypatch):
    """With remove set, a detection inside the mask fails QC; without an ML environment the check is skipped, said so."""
    import json as _json

    from luigi.edit import devices, workers
    src = make_clip(tmp_path, "src.mp4")
    mask = make_clip(tmp_path, "mask.mp4", colour="white")
    fake_fal.reply = make_clip(tmp_path, "reply.mp4", colour="blue")
    led = Ledger(tmp_path / "spend.jsonl", 2.0, margin_usd=0.1)
    monkeypatch.setattr(devices, "ml_python", lambda: None)
    r = run("cleanplate", {"src": src, "mask": mask}, {"remove": "person"}, backend="fal", cache_root=cache, ledger=led)
    assert r.metrics["removal_checked"] is False and "ML environment" in r.metrics["removal_skipped"]
    monkeypatch.setattr(devices, "ml_python", lambda: Path("/usr/bin/false"))
    seen = {}

    def fake_call(cap, script, job, work, pins=None, timeout=0):
        seen.update(job, script=script)
        hit = {"box": [0, 0, 64, 96], "score": 0.8, "inside": 1.0}
        (work / job["out"]).write_text(_json.dumps([{"frame": i, "boxes": [hit]} for i in range(len(job["frames"]))]), encoding="utf-8")
        return {}

    monkeypatch.setattr(workers, "call", fake_call)
    r2 = run("cleanplate", {"src": src, "mask": mask}, {"remove": "bottle"}, backend="fal", cache_root=cache, ledger=led)
    assert seen["script"] == "detect_gdino.py" and seen["phrase"] == "bottle" and len(seen["frames"]) == 4 == len(seen["masks"])
    assert r2.metrics["removal_checked"] and r2.metrics["frames_still_there"] == 4 and not r2.qc["ok"]
    assert any("bottle is still in the masked area" in n for n in r2.qc["notes"])


def test_matte_fal_track_decodes_mask(tmp_path, fake_fal):
    from luigi.edit.caps.matte import Matte, extract
    src = make_clip(tmp_path, "src.mp4", secs=0.5)
    work = tmp_path / "work"
    work.mkdir()
    frames = extract(src, 0.0, None, 30, 64, 96, work / "frames")
    fake_fal.reply = make_clip(tmp_path, "reply.mp4", secs=0.5, colour="white")
    cap = Matte()
    p = cap.validate({"objects": [{"prompt": "woman"}, {"prompt": "bottle"}]})
    masks, usd = cap.fal_track(frames, p, work, 30)
    assert len(masks) == len(frames) and usd == 0.01
    body = fake_fal.bodies[0][1]
    assert body["prompt"] == "woman, bottle" and body["apply_mask"] is False
    fake_fal.reply = make_clip(tmp_path, "overlay.mp4", secs=0.5, colour="gray")  # a picture, not a mask
    work2 = tmp_path / "work2"
    work2.mkdir()
    shutil.copytree(work / "frames", work2 / "frames")
    with pytest.raises(CapabilityError, match="not a mask"):
        cap.fal_track(sorted((work2 / "frames").glob("*.jpg")), p, work2, 30)
    with pytest.raises(CapabilityError, match="frame 0"):
        cap.fal_track(frames, cap.validate({"objects": [{"box": [1, 2, 3, 4], "frame": 5}]}), work, 30)


def test_failed_paid_call_is_still_recorded(tmp_path, cache):
    from luigi.edit import Capability
    from luigi.edit.registry import register, unregister

    @register
    class Paid(Capability):
        name = "paid_test"
        defaults = {}
        backends = (B.LOCAL,)

        def estimate(self, inputs, params, backend):
            return 0.2

        def execute(self, inputs, params, backend, work):
            (work / "reply.bin").write_bytes(b"what the provider sent")
            raise CapabilityError("provider sent a picture, not a mask", usd=0.1)

    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    led = Ledger(tmp_path / "spend.jsonl", 1.0, margin_usd=0.1)
    try:
        with pytest.raises(CapabilityError):
            run("paid_test", {"src": src}, ledger=led, cache_root=cache)
        assert led.spent() == 0.1 and led.remaining() == 0.9  # recorded, and the reservation released
        kept = list((cache / "edit" / "_failed").glob("*/reply.bin"))
        assert len(kept) == 1
    finally:
        unregister("paid_test")


# ---------------------------------------------------------------- the real chain on a golden clip
@pytest.mark.ml
@pytest.mark.golden
def test_matte_v1_on_golden_clip(cache):
    from luigi.edit import golden
    if os.environ.get("LUIGI_ML") != "1":
        pytest.skip("set LUIGI_ML=1 to run models")
    p = golden.path("ava_hair_bottle")
    if p is None:
        pytest.skip("golden clips not fetched")
    r = run("matte", {"src": p}, {"objects": [{"prompt": "woman"}], "end": 0.5, "fps": 10, "model": "tiny", "matting": "vitmatte-small",
                                  "flow": "raft_small", "reprompt_every": 2}, cache_root=cache)
    m = r.metrics
    assert m["frames"] == 5 and m["coverage_mean"] > 0.2 and "chatter_mean" in m
    for k in ("mattes", "fg", "cutout", "mask", "qc_sheet", "qc_video", "strip"):
        assert Path(r.files[k]).exists(), k
    stats = json.loads(Path(r.files["stats"]).read_text())
    assert len(stats["chatter"]) == 5 and stats["matting"] == "vitmatte-small"
