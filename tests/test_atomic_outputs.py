"""A run killed or failing mid-encode must never leave a truncated file under its final name: the content-addressed
cache treats an existing file as finished. On 16 Oct 2026 an interrupted batch left five half-written clips that a
re-run would have trusted."""
import numpy as np
import pytest

from luigi.media import ffmpeg
from luigi.providers import local
from luigi.providers.local import MockProvider, write_wav


def leftovers(d):
    return sorted(p.name for p in d.iterdir() if ".partial-" in p.name)


def test_atomic_output_failure_leaves_nothing(tmp_path):
    dst = tmp_path / "clip.mp4"
    with pytest.raises(RuntimeError):
        with ffmpeg.atomic_output(dst) as tmp:
            assert tmp.suffix == ".mp4" and tmp.parent == tmp_path
            tmp.write_bytes(b"half an encode")
            raise RuntimeError("killed mid-encode")
    assert not dst.exists() and leftovers(tmp_path) == []


def test_atomic_output_success_replaces_existing(tmp_path):
    dst = tmp_path / "a.wav"
    dst.write_bytes(b"old")
    with ffmpeg.atomic_output(dst) as tmp:
        tmp.write_bytes(b"new")
    assert dst.read_bytes() == b"new" and leftovers(tmp_path) == []


def test_normalise_clip_failure_keeps_final_name_free(tmp_path, monkeypatch):
    def dying_run(args, **k):
        open(args[-1], "wb").write(b"\x00" * 4096)  # ffmpeg got this far, then the process died
        raise ffmpeg.FFmpegError("encode interrupted")
    monkeypatch.setattr(ffmpeg, "run", dying_run)
    dst = tmp_path / "m3-9f21f1890601.mp4"
    with pytest.raises(ffmpeg.FFmpegError):
        ffmpeg.normalise_clip(tmp_path / "raw.mp4", dst)
    assert not dst.exists() and leftovers(tmp_path) == []


def test_to_wav_and_last_frame_write_through_a_temp_file(tmp_path, monkeypatch):
    seen = []

    def fake_run(args, **k):
        seen.append(args[-1])
        open(args[-1], "wb").write(b"ok")
    monkeypatch.setattr(ffmpeg, "run", fake_run)
    ffmpeg.to_wav(tmp_path / "in.mp3", tmp_path / "out.wav")
    ffmpeg.last_frame(tmp_path / "in.mp4", tmp_path / "last.png")
    assert all(".partial-" in s for s in seen)
    assert (tmp_path / "out.wav").read_bytes() == b"ok" and (tmp_path / "last.png").is_file()


def test_write_wav_failure_leaves_nothing(tmp_path, monkeypatch):
    class Boom(Exception):
        pass

    def broken_open(*a, **k):
        raise Boom()
    monkeypatch.setattr(local.wave, "open", broken_open)
    with pytest.raises(Boom):
        write_wav(tmp_path / "bed.wav", np.zeros(100))
    assert not (tmp_path / "bed.wav").exists() and leftovers(tmp_path) == []


@pytest.mark.slow
def test_real_clip_normalises_to_a_complete_file(tmp_path):
    src = tmp_path / "src.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=24:duration=1", "-pix_fmt", "yuv420p", str(src)])
    out = ffmpeg.normalise_clip(src, tmp_path / "clip.mp4")
    pr = ffmpeg.probe(out)
    assert (pr["width"], pr["height"]) == (1080, 1920) and pr["duration"] > 0.9
    assert leftovers(tmp_path) == []
    MockProvider().image("a still", tmp_path / "still.png")
    m = MockProvider().video("x", tmp_path / "still.png", tmp_path / "m.mp4", seconds=1)
    assert ffmpeg.probe(m.path)["duration"] > 0.5 and leftovers(tmp_path) == []  # a complete, decodable file


def test_retry_on_transient_permission_error(tmp_path, monkeypatch):
    calls = {"n": 0}
    real = ffmpeg.os.replace

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("held by a sync client")
        real(a, b)
    monkeypatch.setattr(ffmpeg.os, "replace", flaky)
    monkeypatch.setattr(ffmpeg.time, "sleep", lambda s: None)
    (tmp_path / "a").write_bytes(b"x")
    ffmpeg.replace_file(tmp_path / "a", tmp_path / "b")
    assert (tmp_path / "b").read_bytes() == b"x" and calls["n"] == 3
