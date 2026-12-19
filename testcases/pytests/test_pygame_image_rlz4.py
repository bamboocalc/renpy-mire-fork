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
        pytest.param(header(1, 1, channels=5) + literals_block(bytes(4)), id="channels"),
        pytest.param(header(2, 1) + literals_block(bytes(4)), id="too-few-pixels"),
        pytest.param(header(1, 1) + literals_block(bytes(8)), id="too-many-pixels"),
        pytest.param(header(1, 1) + literals_block(bytes(4))[:-1], id="truncated-block"),
        pytest.param(header(1, 1) + bytes((0x4F, 1, 2, 3, 4, 9, 0, 0)), id="match-before-start"),
        pytest.param(header(65536, 8192) + literals_block(bytes(4)), id="larger-than-int"),
    ],
)
def test_malformed_files_fail(data):
    """Bad headers and blocks raise pygame.error instead of returning partial pixels or reading out of bounds."""

    with pytest.raises(pygame.error):
        load(data)
