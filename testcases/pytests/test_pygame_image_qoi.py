"""
Tests for the QOI decoder in renpy.pygame.image.

A ".qoi" hint takes the engine's decoder, and no hint makes SDL_image detect the format and use its own qoi.h decoder.
Each test loads the same bytes both ways and requires the same pixels, or an error from both.
"""

import io
import random
import struct

import pytest

from renpy import pygame

pytestmark = pytest.mark.usefixtures("surface_deallocation")


def load(data, namehint):
    try:
        surface = pygame.image.load(io.BytesIO(data), namehint)
    except pygame.error:
        return None

    return surface.get_size(), bytes(surface.get_buffer())


def assert_same_as_sdl_image(data):
    fast = load(data, "texture.qoi")
    assert fast == load(data, "")
    return fast


def header(width, height, channels=4, colorspace=0):
    return b"qoif" + struct.pack(">IIBB", width, height, channels, colorspace)


def random_chunks(rng, count):
    """Mostly well-formed chunks of every kind, so long streams keep exercising the index."""

    chunks = bytearray()
    for _ in range(count):
        kind = rng.randrange(6)
        if kind == 0:
            chunks += bytes((0xFE,)) + rng.randbytes(3)
        elif kind == 1:
            chunks += bytes((0xFF,)) + rng.randbytes(4)
        elif kind == 2:
            chunks.append(rng.randrange(0x40))
        elif kind == 3:
            chunks.append(rng.randrange(0x40, 0x80))
        elif kind == 4:
            chunks += bytes((rng.randrange(0x80, 0xC0), rng.randrange(256)))
        else:
            chunks.append(rng.randrange(0xC0, 0xFE))

    return bytes(chunks)


def test_every_chunk_kind():
    chunks = bytes(
        [0xFF, 10, 20, 30, 40]  # RGBA
        + [0xFE, 200, 100, 50]  # RGB
        + [0x40 | 0x3F]  # DIFF +1 +1 +1
        + [0x80 | 40, 0x3C]  # LUMA, green +8
        + [0xC0 | 2]  # RUN of 3
        + [(10 * 3 + 20 * 5 + 30 * 7 + 40 * 11) & 63]  # INDEX of the first pixel
        + [0x00]  # INDEX into an empty slot
        + [0x40]  # DIFF -2 -2 -2, wrapping below zero
    )
    data = header(10, 1) + chunks + bytes(7) + b"\x01"

    size, pixels = assert_same_as_sdl_image(data)

    assert size == (10, 1)
    assert pixels[:16] == bytes((10, 20, 30, 40, 200, 100, 50, 40, 201, 101, 51, 40, 204, 109, 63, 40))
    assert pixels[-12:] == bytes((10, 20, 30, 40, 0, 0, 0, 0, 0xFE, 0xFE, 0xFE, 0))


def test_short_streams_repeat_the_last_pixel():
    """A stream that ends early, or a run longer than the image, still fills or stops at the image size."""
    assert_same_as_sdl_image(header(5, 3) + bytes((0xFE, 1, 2, 3)) + bytes(8))
    assert_same_as_sdl_image(header(3, 1) + bytes((0xFE, 1, 2, 3, 0xFD, 0xFE, 4, 5, 6)) + bytes(8))
    assert_same_as_sdl_image(header(2, 2) + bytes(8))


def test_chunks_may_read_into_the_padding():
    """A chunk cut off by the end of the stream reads its operands from the padding, as qoi.h does."""
    for last in (bytes((0xFF,)), bytes((0xFF, 1, 2)), bytes((0xFE, 9)), bytes((0x80,))):
        assert_same_as_sdl_image(header(4, 1) + bytes((0xFE, 1, 2, 3)) + last + bytes((5, 6, 7, 8, 9, 10, 11, 12)))


@pytest.mark.parametrize(
    "data",
    [
        header(0, 4) + bytes(9),
        header(4, 0) + bytes(9),
        header(1, 1, channels=2) + bytes(9),
        header(1, 1, channels=5) + bytes(9),
        header(1, 1, colorspace=2) + bytes(9),
        header(20000, 20000) + bytes(9),
        header(1, 1) + bytes(7),
        b"qoif",
        b"qoix" + header(1, 1)[4:] + bytes(9),
    ],
    ids=[
        "no-width",
        "no-height",
        "two-channels",
        "five-channels",
        "colorspace",
        "too-big",
        "short",
        "magic-only",
        "bad-magic",
    ],
)
def test_malformed_files_fail(data):
    assert load(data, "texture.qoi") is None
    assert load(data, "") is None


def test_hint_does_not_override_the_data():
    """A PNG renamed to .qoi loads as a PNG, as it did before the engine had its own QOI decoder."""
    surface = pygame.Surface((2, 1), pygame.SRCALPHA)
    surface.fill((1, 2, 3, 4))
    png = io.BytesIO()
    pygame.image.save(surface, png, namehint=".png")

    assert load(png.getvalue(), "texture.qoi") == ((2, 1), bytes((1, 2, 3, 4)) * 2)


@pytest.mark.parametrize("seed", range(40))
def test_random_streams_match_sdl_image(seed):
    rng = random.Random(seed)
    for _ in range(50):
        width, height = rng.randint(1, 24), rng.randint(1, 24)
        if rng.random() < 0.5:
            chunks = random_chunks(rng, rng.randint(0, width * height))
        else:
            chunks = rng.randbytes(rng.randint(0, width * height * 2))

        data = header(width, height, rng.choice((3, 4)), rng.randrange(2)) + chunks + rng.randbytes(8)
        assert assert_same_as_sdl_image(data) is not None


def test_large_image_matches_sdl_image():
    rng = random.Random(1)
    data = header(640, 360) + random_chunks(rng, 200000) + bytes(7) + b"\x01"
    assert assert_same_as_sdl_image(data)[0] == (640, 360)


def test_qoi_opaque_flag_reflects_decoded_alpha():
    """A 3-channel QOI file with transparent pixels must not be marked opaque."""
    opaque_rgb = header(2, 1, channels=3) + bytes((0xFE, 10, 20, 30, 0xC0)) + bytes(7) + b"\x01"
    trans_rgba_op = header(1, 1, channels=3) + bytes((0xFF, 200, 100, 50, 0)) + bytes(7) + b"\x01"
    trans_index_op = header(1, 1, channels=3) + bytes((0x00,)) + bytes(7) + b"\x01"

    assert pygame.image.load(io.BytesIO(opaque_rgb), "a.qoi").opaque is True
    assert pygame.image.load(io.BytesIO(trans_rgba_op), "b.qoi").opaque is False
    assert pygame.image.load(io.BytesIO(trans_index_op), "c.qoi").opaque is False
