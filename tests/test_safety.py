import os
import socket

import pytest

from luigi import safety
from luigi.safety import UnsafeInput


def test_slugify_is_safe_and_never_empty():
    assert safety.slugify("Hello, World!") == "hello_world"
    assert safety.slugify("../../etc/passwd") == "etc_passwd"
    assert safety.slugify("") == "item"
    assert safety.slugify("—") == "item"
    assert not safety.slugify("-x-").startswith("-")


@pytest.mark.parametrize("bad", ["../x", "a/b", "A", "-x", "", "x" * 70, "a b", "a.b", None])
def test_check_slug_rejects(bad):
    with pytest.raises(UnsafeInput):
        safety.check_slug(bad)


def test_check_slug_accepts():
    assert safety.check_slug("v1_desert-clay") == "v1_desert-clay"


def test_safe_join_blocks_traversal(tmp_path):
    (tmp_path / "a").mkdir()
    assert safety.safe_join(tmp_path, "a", "b.txt") == (tmp_path / "a" / "b.txt").resolve()
    for bad in ("../x", "a/../../x", "/etc/passwd", "a\x00b"):
        with pytest.raises(UnsafeInput):
            safety.safe_join(tmp_path, bad)


def test_safe_join_blocks_symlink_escape(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    try:
        os.symlink(outside, base / "link")
    except OSError:  # Windows without Developer Mode refuses symlinks to non-admins
        pytest.skip("symlinks need a privilege this account does not hold")
    with pytest.raises(UnsafeInput):
        safety.safe_join(base, "link", "secret.txt")


def test_media_arg_is_absolute_and_never_an_option():
    arg = safety.media_arg("-i")
    assert os.path.isabs(arg) and not arg.startswith("-")   # "C:\..." on Windows, "/..." elsewhere
    with pytest.raises(UnsafeInput):
        safety.media_arg("a\x00b")


@pytest.mark.parametrize("url", ["http://example.com/a.png", "ftp://x/y", "https://user:pw@example.com/x", "https://127.0.0.1/x",
                                 "https://10.0.0.5/x", "https://169.254.169.254/latest", "https://localhost/x", "https://printer.local/x",
                                 "https://[::1]/x", "", "javascript:alert(1)"])
def test_public_https_rejects(url):
    with pytest.raises(UnsafeInput):
        safety.check_public_https(url, resolve=False)


def test_public_https_resolves_to_private_is_rejected(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("192.168.1.10", 443))])
    with pytest.raises(UnsafeInput):
        safety.check_public_https("https://evil.example.com/x.png")


def test_public_https_accepts_public(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))])
    assert safety.check_public_https("https://v3.fal.media/files/x.png")


def test_same_host():
    assert safety.same_host("https://queue.fal.run/x/requests/1", "queue.fal.run")
    assert not safety.same_host("https://evil.com/queue.fal.run", "queue.fal.run")
    assert not safety.same_host("http://queue.fal.run/x", "queue.fal.run")


def test_redact_scrubs_registered_secret_and_key_patterns():
    safety.register_secret("supersecretvalue123:anotherpart456")
    msg = "error with supersecretvalue123 and anotherpart456; Authorization: Key abcdefghijkl"
    out = safety.redact(msg)
    assert "supersecretvalue123" not in out and "anotherpart456" not in out and "abcdefghijkl" not in out


def test_mask_never_shows_value():
    assert safety.mask("abcdef") == "set (6 chars)"
    assert safety.mask(None) == "missing"


def test_lint_copy_em_dash_and_forbidden():
    assert safety.lint_copy("Soft skin — always")
    assert safety.lint_copy("It deeply nourishes", ["deeply nourish"])
    assert safety.lint_copy("Soft skin, always", ["deeply nourish"]) == []


def test_clean_dashes():
    assert safety.clean_dashes("like the desert — dry and flaky") == "like the desert, dry and flaky"


def test_check_media_file(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"x")
    assert safety.check_media_file(p, safety.AUDIO_EXT) == p
    with pytest.raises(UnsafeInput):
        safety.check_media_file(tmp_path / "a.exe", safety.AUDIO_EXT)


def test_open_image_allows_only_png_jpeg_webp(tmp_path):
    from PIL import Image, UnidentifiedImageError

    Image.new("RGB", (8, 8)).save(tmp_path / "ok.png")
    Image.new("RGB", (8, 8)).save(tmp_path / "ok.webp")
    assert safety.open_image(tmp_path / "ok.png").size == (8, 8)
    assert safety.open_image(tmp_path / "ok.webp").size == (8, 8)
    for fmt in ("BMP", "TIFF", "GIF"):
        disguised = tmp_path / f"product_{fmt}.jpg"   # another format renamed to .jpg never reaches its decoder
        Image.new("RGB", (8, 8)).save(disguised, format=fmt)
        with pytest.raises(UnidentifiedImageError):
            safety.open_image(disguised)
