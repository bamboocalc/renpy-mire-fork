# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Tests for ZipPackage streaming and compression selection in launcher/game/package_formats.rpy."""

import builtins
import os
import pathlib
import subprocess
import textwrap
import types
import zipfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE_FORMATS_RPY = REPO_ROOT / "launcher" / "game" / "package_formats.rpy"


def load_distribute_namespace():
    """Exec the `init python in distribute:` block in an isolated namespace."""
    source = PACKAGE_FORMATS_RPY.read_text(encoding="utf-8")
    marker = "init python in distribute:\n"
    start = source.index(marker) + len(marker)
    block = textwrap.dedent(source[start:])
    namespace = {
        "os": os,
        "subprocess": subprocess,
        "renpy": types.SimpleNamespace(windows=os.name == "nt"),
    }
    exec(compile(block, str(PACKAGE_FORMATS_RPY), "exec"), namespace)  # noqa: S102
    return namespace


def test_zip_package_preserves_content_attrs_and_directories(tmp_path):
    """ZipPackage writes files and directories with intact bytes, Unix modes, and mtime."""
    ns = load_distribute_namespace()
    exec_file = tmp_path / "run.sh"
    exec_file.write_bytes(b"#!/bin/sh\necho hello\n")
    os.utime(exec_file, (1700000000, 1700000000))

    text_file = tmp_path / "script.rpy"
    text_file.write_bytes(b"label start:\n    'hi'\n" * 20)
    os.utime(text_file, (1700000000, 1700000000))

    out_zip = tmp_path / "out.zip"
    pkg = ns["ZipPackage"](str(out_zip))
    pkg.add_directory("game", str(tmp_path))
    pkg.add_file("run.sh", str(exec_file), True)
    pkg.add_file("game/script.rpy", str(text_file), False)
    pkg.close()

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.testzip() is None
        dir_info = zf.getinfo("game/")
        assert dir_info.compress_type == zipfile.ZIP_STORED
        assert dir_info.external_attr == ((0o040755 << 16) | 0x10)

        exec_info = zf.getinfo("run.sh")
        assert exec_info.external_attr == (0o100755 << 16)
        assert exec_info.date_time == (2023, 11, 14, 22, 13, 20)
        assert zf.read("run.sh") == exec_file.read_bytes()

        script_info = zf.getinfo("game/script.rpy")
        assert script_info.external_attr == (0o100644 << 16)
        assert script_info.compress_type == zipfile.ZIP_DEFLATED
        assert zf.read("game/script.rpy") == text_file.read_bytes()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("game/images.rpa", zipfile.ZIP_STORED),
        ("game/IMAGES.RPA", zipfile.ZIP_STORED),
        ("game/video.webm", zipfile.ZIP_STORED),
        ("game/music.ogg", zipfile.ZIP_STORED),
        ("game/music.opus", zipfile.ZIP_STORED),
        ("game/music.flac", zipfile.ZIP_STORED),
        ("game/bg.png", zipfile.ZIP_STORED),
        ("game/bg.WEBP", zipfile.ZIP_STORED),
        ("game/script.rpy", zipfile.ZIP_DEFLATED),
        ("README.txt", zipfile.ZIP_DEFLATED),
        ("lib/helper.py", zipfile.ZIP_DEFLATED),
    ],
)
def test_zip_package_selects_store_for_compressed_extensions(tmp_path, name, expected):
    """Pre-compressed archives and media are stored without deflate; text/code stay deflated."""
    ns = load_distribute_namespace()
    src = tmp_path / "payload.bin"
    src.write_bytes(b"payload data" * 16)

    out_zip = tmp_path / "pkg.zip"
    pkg = ns["ZipPackage"](str(out_zip))
    pkg.add_file(name, str(src), False)
    pkg.close()

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.testzip() is None
        info = zf.getinfo(name)
        assert info.compress_type == expected
        assert zf.read(name) == src.read_bytes()


def test_zip_package_streams_large_files_in_chunks(tmp_path, monkeypatch):
    """write_with_info streams files in bounded chunks instead of calling read() on the whole file."""
    ns = load_distribute_namespace()
    payload = os.urandom(2 * 1024 * 1024 + 123)
    src = tmp_path / "images.rpa"
    src.write_bytes(payload)

    read_sizes = []
    real_open = builtins.open

    class SpyReader:
        def __init__(self, f):
            self._f = f

        def read(self, size=-1):
            read_sizes.append(size)
            return self._f.read(size)

        def __getattr__(self, name):
            return getattr(self._f, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._f.__exit__(*args)

    def spy_open(file, mode="r", *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        if pathlib.Path(file) == src and "b" in mode and "r" in mode:
            return SpyReader(f)
        return f

    monkeypatch.setattr(builtins, "open", spy_open)

    out_zip = tmp_path / "streamed.zip"
    pkg = ns["ZipPackage"](str(out_zip))
    pkg.add_file("game/images.rpa", str(src), False)
    pkg.close()

    assert len(read_sizes) >= 3
    assert all(0 < size <= 1024 * 1024 for size in read_sizes)

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.testzip() is None
        assert zf.read("game/images.rpa") == payload
