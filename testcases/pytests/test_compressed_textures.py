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


import io
import struct
from types import SimpleNamespace

import pytest

import renpy
from renpy.display import im


def make_ktx2(levels=(b"\x01" * 32, b"\x02" * 16), vk_format=145, premultiplied=True, scheme=0, width=8, height=4):
    """
    Returns a KTX2 file with the given level data, largest first, and a BC7 data format descriptor.
    """

    block = struct.pack("<IHHBBBB4B8B", 0, 2, 40, 134, 1, 1, int(premultiplied), 3, 3, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0)
    sample = struct.pack("<HBB4BII", 0, 127, 0, 0, 0, 0, 0, 0, 0xFFFFFFFF)
    dfd = struct.pack("<I", 4 + len(block) + len(sample)) + block + sample

    dfd_offset = 80 + 24 * len(levels)
    offset = dfd_offset + len(dfd)
    index = b""
    data = b""

    for level in levels:
        index += struct.pack("<3Q", offset + len(data), len(level), len(level))
        data += level

    header = im.KTX2_IDENTIFIER + struct.pack("<9I", vk_format, 1, width, height, 0, 0, 1, len(levels), scheme)
    header += struct.pack("<4I2Q", dfd_offset, len(dfd), 0, 0, 0, 0)

    return header + index + dfd + data


@pytest.fixture
def gpu(mocker):
    """A renderer that can upload BC7, and a loader holding one texture with a KTX2 sibling."""

    files = {"tex.ktx2": make_ktx2()}
    loader = SimpleNamespace(compressed_formats={145, 146})
    mocker.patch.object(renpy.display, "draw", SimpleNamespace(texture_loader=loader, info={"max_texture_size": 4096}))
    mocker.patch.object(renpy.config, "compressed_textures", True)
    mocker.patch.object(renpy.loader, "loadable", side_effect=lambda fn, **kwargs: fn in files)
    mocker.patch.object(renpy.loader, "load", side_effect=lambda fn, **kwargs: io.BytesIO(files[fn]))
    mocker.patch.object(im.Image, "load", return_value="decoded png")
    return SimpleNamespace(files=files, loader=loader)


def test_ktx2_levels_and_premultiplied_flag():
    """Levels are read through the level index, and bit 0 of the descriptor flags marks premultiplied alpha."""

    rv = im.load_ktx2(make_ktx2(premultiplied=False), "tex.ktx2")

    assert (rv.vk_format, rv.get_size(), rv.premultiplied) == (145, (8, 4), False)
    assert [rv.data[offset : offset + length] for offset, length in rv.levels] == [b"\x01" * 32, b"\x02" * 16]
    assert rv.compressed_size == 48


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"PNG" + make_ktx2()[3:], "not a KTX2 file"),
        (make_ktx2(scheme=1), "unsupported KTX2 supercompression"),
        (make_ktx2()[:-1], "truncated"),
        (make_ktx2()[:60], "truncated"),
        (make_ktx2()[:100], "truncated"),
        (make_ktx2(height=0), "2D"),
    ],
    ids=["identifier", "supercompression", "truncated", "short_header", "short_index", "one_dimensional"],
)
def test_ktx2_rejects_unsupported_files(data, message):
    with pytest.raises(Exception, match=message):
        im.load_ktx2(data, "tex.ktx2")


def test_bc1_opaque_sibling_requires_driver_support_and_eight_byte_blocks(gpu):
    """A BC1 level occupies half the bytes of BC7 and needs its own capability."""
    texture = im.UnoptimizedTexture(im.Image("tex.png"))
    gpu.files["tex.ktx2"] = make_ktx2(levels=[b"x" * 16, b"y" * 8], vk_format=131)
    assert texture.load() == "decoded png"
    gpu.loader.compressed_formats.add(131)
    assert texture.load().compressed_size == 24
    gpu.files["tex.ktx2"] = make_ktx2(vk_format=131)
    with pytest.raises(ValueError, match="level size"):
        texture.load()


def test_raw_texture_uses_supported_sibling(gpu):
    """The compressed sibling replaces the image file only while the setting is on."""

    texture = im.UnoptimizedTexture(im.Image("tex.png"))

    assert isinstance(texture.load(), im.CompressedImage)
    renpy.config.compressed_textures = False
    assert texture.load() == "decoded png"


@pytest.mark.parametrize("scheme", [0, 2])
def test_mip_limit_preserves_logical_size_and_omits_unused_blocks(gpu, mocker, scheme):
    """A capped texture keeps its layout and skips even a corrupt, unused Zstd frame."""
    levels = [b"a" * 32, b"b" * 16]
    if scheme:
        zstd = pytest.importorskip("zstandard")
        levels = [b"x" * 32, zstd.ZstdCompressor().compress(levels[1])]
    data = bytearray(make_ktx2(levels=levels, scheme=scheme))
    struct.pack_into("<Q", data, 80 + 24 + 16, 16)
    gpu.files["tex.ktx2"] = bytes(data)
    mocker.patch.object(renpy.config, "compressed_texture_max_size", 4)
    image = im.UnoptimizedTexture(im.Image("tex.qoi")).load()
    assert image.get_size() == (8, 4)
    assert (image.width, image.height, image.compressed_size) == (4, 2, 16)
    assert image.data == b"b" * 16
    assert image.levels == [(0, 16)]


def test_mip_limit_never_reads_the_skipped_level():
    """The unused top level can be the majority of the file, even when uncompressed."""
    data = make_ktx2()
    start, length = struct.unpack_from("<2Q", data, 80)

    class CheckedStream(io.BytesIO):
        def read(self, size=-1):
            assert size >= 0
            assert self.tell() >= start + length or self.tell() + size <= start
            return super().read(size)

    image = im.load_ktx2(CheckedStream(data), "tex.ktx2", max_size=4)
    assert image.premultiplied and image.data == b"\x02" * 16


def test_zstd_missing_uses_original_texture(gpu, mocker):
    """An SDK without the optional decoder still loads the fallback image."""
    mocker.patch.object(im, "_ktx2_zstd_decoder", side_effect=ImportError)
    gpu.files["tex.ktx2"] = make_ktx2(scheme=2)
    assert im.UnoptimizedTexture(im.Image("tex.png")).load() == "decoded png"


def test_zstd_rejects_excessive_output():
    """A frame must match the BC7 block count before the decoder allocates its output."""
    zstd = pytest.importorskip("zstandard")
    data = bytearray(make_ktx2(levels=[zstd.ZstdCompressor().compress(b"x" * 65536)], scheme=2))
    struct.pack_into("<Q", data, 80 + 16, 32)
    with pytest.raises(ValueError, match="frame size"):
        im.load_ktx2(bytes(data), "tex.ktx2")


@pytest.mark.parametrize("case", ["no-sibling", "no-bc7", "other-format", "too-large"])
def test_raw_texture_falls_back_to_the_image_file(gpu, case):
    """Platforms and files the GPU can't use keep loading the image file."""

    if case == "no-sibling":
        gpu.files.clear()
    elif case == "no-bc7":
        gpu.loader.compressed_formats = set()
    elif case == "other-format":
        gpu.files["tex.ktx2"] = make_ktx2(vk_format=152)
    else:
        renpy.display.draw.info["max_texture_size"] = 4

    assert im.UnoptimizedTexture(im.Image("tex.png")).load() == "decoded png"


def test_raw_texture_rejects_mismatched_alpha(gpu):
    """A straight-alpha texture can't use a file whose colors were premultiplied."""

    with pytest.raises(Exception, match="premultiplied alpha"):
        im.UnoptimizedTexture(im.Image("tex.png"), premultiply=False).load()


def test_cache_counts_compressed_bytes(gpu, mocker):
    """The image cache counts compressed data in its four-byte pixel units, not the decoded size."""

    mocker.patch.object(renpy.config, "cache_surfaces", False)
    image = im.load_ktx2(make_ktx2(), "tex.ktx2")

    assert im.CacheEntry(None, image, (0, 0, 8, 4)).size() == 48 // 4
