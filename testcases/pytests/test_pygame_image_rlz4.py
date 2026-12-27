"""
Tests for the RLZ4 decoder in renpy.pygame.image.

RLZ4 is a 16-byte header followed by one LZ4 block of RGBA pixels (see src/pygame/rlz4_decode.h). The LZ4 blocks
here are written by hand from the LZ4 block format, so the tests need no encoder.
"""

import io
import struct

import pytest

from renpy import pygame

pytestmark = pytest.mark.usefixtures("surface_deallocation")


def header(width, height, channels=3, magic=b"RLZ4"):
    return magic + struct.pack("<IIB", width, height, channels) + bytes(3)


def length_bytes(extra):
    """The LZ4 continuation bytes for a length nibble of 15."""

    return bytes([255] * (extra // 255) + [extra % 255])


def literals_block(data):
    """An LZ4 block holding `data` as one literal run."""

    if len(data) < 15:
        return bytes([len(data) << 4]) + data

    return bytes([0xF0]) + length_bytes(len(data) - 15) + data


def load(data):
    return pygame.image.load(io.BytesIO(data), "texture.rlz4")


@pytest.mark.parametrize("filename", ["room.qoi", "overlay.png", "battle.webp", "texture.rlz4"])
def test_rlz4_under_logical_name(filename):
    """Renamed images in an archive retain their original extension and start at the current stream offset."""
    from renpy.display import pgrender

    pixels = bytes((13, 42, 73, 0, 99, 51, 0, 255))
    data = b"prefix" + header(2, 1, 4) + literals_block(pixels)
    stream = io.BufferedReader(pygame.iostream.IOBuffer(data))
    stream.seek(6)
    surface = pgrender.load_image(stream, filename, copy=False)
    assert bytes(surface.get_buffer()) == pixels
    assert not surface.opaque


def test_literal_pixels_load_exactly():
    """Pixels stored as LZ4 literals come back byte for byte as RGBA32, at the header's size."""

    pixels = bytes(range(4 * 6))
    surface = load(header(3, 2, channels=4) + literals_block(pixels))

    assert surface.get_size() == (3, 2)
    assert bytes(surface.get_buffer()) == pixels


def test_back_reference_repeats_a_pixel():
    """An LZ4 match copies earlier output, which is how runs of one color compress."""

    pixel = bytes((12, 34, 56, 255))
    # 4 literal bytes, then a 48-byte match at offset 4, then the 12 literal bytes LZ4 requires at the end.
    block = bytes([0x4F]) + pixel + struct.pack("<H", 4) + length_bytes(48 - 4 - 15) + bytes([0xC0]) + pixel * 3
    surface = load(header(16, 1) + block)

    assert bytes(surface.get_buffer()) == pixel * 16


@pytest.mark.parametrize("channels, opaque", [(3, True), (4, False)])
def test_opaque_flag_comes_from_the_header(channels, opaque):
    """Channels 3 promises alpha 255 everywhere, which lets uploads skip premultiplication; 4 never does."""

    surface = load(header(1, 1, channels) + literals_block(bytes((1, 2, 3, 255))))

    assert surface.opaque is opaque


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="empty"),
        pytest.param(header(1, 1)[:15], id="short-header"),
        pytest.param(header(1, 1, magic=b"RLZ5") + literals_block(bytes(4)), id="magic"),
        pytest.param(header(0, 1) + literals_block(b""), id="zero-width"),
        pytest.param(header(1, 0) + literals_block(b""), id="zero-height"),
        pytest.param(header(1, 1, channels=1) + literals_block(bytes(2)), id="channels-1"),
        pytest.param(header(1, 1, channels=5) + literals_block(bytes(4)), id="channels"),
        pytest.param(header(2, 1) + literals_block(bytes(4)), id="too-few-pixels"),
        pytest.param(header(1, 1) + literals_block(bytes(8)), id="too-many-pixels"),
        pytest.param(header(2, 1, channels=2) + literals_block(bytes(2)), id="rg8-too-few-pixels"),
        pytest.param(header(1, 1, channels=2) + literals_block(bytes(4)), id="rg8-too-many-pixels"),
        pytest.param(header(1, 1, channels=2) + literals_block(bytes(2))[:-1], id="rg8-truncated-block"),
        pytest.param(header(1, 1) + literals_block(bytes(4))[:-1], id="truncated-block"),
        pytest.param(header(1, 1) + bytes((0x4F, 1, 2, 3, 4, 9, 0, 0)), id="match-before-start"),
        pytest.param(header(65536, 8192) + literals_block(bytes(4)), id="larger-than-int"),
    ],
)
def test_malformed_files_fail(data):
    """Bad headers and blocks raise pygame.error instead of returning partial pixels or reading out of bounds."""

    with pytest.raises(pygame.error):
        load(data)


@pytest.mark.parametrize("w, h", [(1, 1), (2, 1), (3, 5), (7, 3)])
def test_rg8_channels_2_direct_and_rgba_fallback(w, h):
    """channels=2 decodes directly to RG8Image when allow_rg8=True and expands to (R,G,0,255) otherwise."""
    from renpy.display import pgrender

    rg = bytes(((i * 37) % 256) for i in range(w * h * 2))
    data = header(w, h, channels=2) + literals_block(rg)

    rg8 = pygame.image.load(io.BytesIO(data), "map.rlz4", allow_rg8=True)
    assert isinstance(rg8, pygame.surface.RG8Image)
    assert rg8.get_size() == (w, h)
    assert rg8.opaque is True
    assert bytes(memoryview(rg8)) == rg

    expanded = pygame.image.load(io.BytesIO(data), "map.rlz4")
    assert isinstance(expanded, pygame.Surface)
    assert expanded.get_size() == (w, h)
    assert expanded.opaque is True
    expected_rgba = bytes(v for i in range(w * h) for v in (rg[i * 2], rg[i * 2 + 1], 0, 255))
    assert bytes(expanded.get_buffer()) == expected_rgba

    # pgrender.load_image preserves RG8Image when copy=False and expands when copy=True.
    direct = pgrender.load_image(io.BytesIO(data), "renamed.png", copy=False, allow_rg8=True)
    assert isinstance(direct, pygame.surface.RG8Image)
    copied = pgrender.load_image(io.BytesIO(data), "renamed.png", copy=True, allow_rg8=True)
    assert isinstance(copied, pygame.Surface)
    assert copied.opaque is True
    assert tuple(copied.get_at((0, 0))) == (rg[0], rg[1], 0, 255)


def test_rg8_back_reference_repeats_pair():
    """LZ4 matches decompress 2-byte RG pairs identically for direct RG8 and RGBA fallback."""
    pair = bytes((123, 234))
    # 2 literal bytes, then a 30-byte match at offset 2, then 12 literal bytes (total 44 bytes = 22 pixels).
    block = bytes([0x2F]) + pair + struct.pack("<H", 2) + length_bytes(30 - 4 - 15) + bytes([0xC0]) + pair * 6
    data = header(11, 2, channels=2) + block

    rg8 = pygame.image.load(io.BytesIO(data), "map.rlz4", allow_rg8=True)
    assert bytes(memoryview(rg8)) == pair * 22

    surf = pygame.image.load(io.BytesIO(data), "map.rlz4")
    assert bytes(surf.get_buffer()) == bytes((123, 234, 0, 255)) * 22
