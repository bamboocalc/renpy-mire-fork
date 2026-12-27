import io
import pickle
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import renpy
from renpy.display import im
from renpy.display.render import Render
from renpy.gl2.gl2model import GL2Model
from renpy.gl2.gl2texture import Texture, TextureLoader

pytestmark = pytest.mark.usefixtures("surface_deallocation")


@pytest.fixture(autouse=True)
def draw(mocker):
    """
    A mock draw object that reports textures as not ready and returns the surface passed to load_texture
    unchanged, so the cache can be exercised without a graphics device. It is patched into every test.
    """

    draw = mocker.Mock()
    draw.ready_one_texture.return_value = False
    draw.load_texture.side_effect = lambda surface, **kwargs: surface
    mocker.patch.object(renpy.display, "draw", draw)
    return draw


@pytest.fixture
def cache(mocker):
    """
    An image cache built with renpy.emscripten set, which skips starting the preload thread. The flag is
    restored right after construction. Teardown clears the cache so no surfaces outlive the test.
    """

    emscripten = mocker.patch.object(renpy, "emscripten", True)
    cache = im.Cache()
    mocker.stop(emscripten)

    yield cache

    cache.cache.clear()


def assert_uncached(cache):
    """Checks that the cache holds no entries and reports zero total size."""

    assert cache.cache == {}
    assert cache.get_total_size() == 0


def test_diagnostics_distinguish_reuse_decode_and_eviction(mocker, cache):
    """A residency snapshot explains a reused texture and releases its accounting after eviction."""

    mocker.patch.object(renpy.config, "debug_image_cache", True)
    cache.cache_limit = 1024
    image = im.Null()
    cache.get(image, texture=True)
    cache.get(image, texture=True)

    snapshot = cache.get_diagnostics()
    assert snapshot["hits"] == 1
    assert snapshot["decodes"] == 1
    assert snapshot["cache_bytes"] == cache.get_total_size() * 4
    assert snapshot["current_bytes"] == snapshot["cache_bytes"]
    assert snapshot["entries"][0]["texture_created"]

    cache.kill(cache.cache[image])
    after = cache.get_diagnostics()
    assert after["evictions"] == 1
    assert after["cache_bytes"] == 0
    assert after["entries"] == []
    assert snapshot["entries"]


def fill_cache(mocker, cache, draw):
    """
    Caches an old image, a recent image, a raw texture a render holds, and an idle raw texture that was only
    predicted, in that order. Returns them with the held texture, and a list that records evictions.
    """

    mocker.patch.object(renpy.config, "cache_surfaces", False)
    old, image = im.Null((1, 0, 0, 255)), im.Null((2, 0, 0, 255))
    shown, idle = (im.unoptimized_texture(im.Null((i, 0, 0, 255))) for i in (3, 4))

    cache.get(old, texture=True)
    cache.time += 1
    cache.get(image, texture=True)
    held = cache.get(shown, texture=True)
    cache.get(idle, texture=True)
    cache.time += 1

    # The mock's record of its calls holds the textures.
    draw.reset_mock()

    evicted = []
    kill = cache.kill
    mocker.patch.object(cache, "kill", side_effect=lambda ce: (evicted.append(ce.what), kill(ce)))
    return old, image, shown, idle, held, evicted


def test_cleanout_evicts_idle_raw_textures_before_wanted_images(mocker, cache, draw):
    """
    After entries nothing wants, a raw texture nothing draws is evicted before an image from the last
    interaction, which would delay a frame if prediction still wanted it. A raw texture a render holds is last.
    """

    old, image, shown, idle, _held, evicted = fill_cache(mocker, cache, draw)
    cache.cache_limit = 0

    assert cache.cleanout()
    assert evicted == [old, idle, image, shown]


def test_raw_preloads_stop_short_of_a_full_cache(mocker, cache, draw):
    """
    Preloading raw textures stops just short of the limit, and does not evict an image from the last
    interaction or a raw texture predicted in this one to make room. Ordinary images stay queued.
    """

    old, _image, _shown, idle, _held, evicted = fill_cache(mocker, cache, draw)
    cache.cache[idle].time = cache.time
    raw, ordinary = im.unoptimized_texture(im.Null((5, 0, 0, 255))), im.Null((6, 0, 0, 255))
    cache.preloads[:] = [raw, ordinary]

    # The cache is full, but not over its limit. The old images are more than their share of it.
    cache.cache_limit = 32
    mocker.patch.object(cache, "get_total_size", return_value=32)
    mocker.patch.object(im.CacheEntry, "size", return_value=8)
    cache.make_preload_room()

    assert evicted == [old]
    assert cache.preloads == [ordinary]
    assert cache.preload_dropped == {raw}


def test_cleanout_keeps_a_texture_a_model_found_ready(mocker, cache, draw):
    """A worker evicted a texture between a model finding it ready and drawing it, so the frame decoded it again."""

    _old, _image, _shown, idle, _held, evicted = fill_cache(mocker, cache, draw)
    mocker.patch.object(cache, "_texture_loaded", return_value=True)
    cache.time += 1
    assert cache.texture_ready(idle)
    cache.cache_limit = 0
    cache.cleanout()

    assert idle not in evicted and idle in cache.cache


def test_raw_textures_cannot_evict_the_image_share(mocker, cache, draw):
    """Ordinary images that fit in their share of the cache are kept, even when old, if raw textures overfill it."""

    _old, _image, shown, idle, _held, evicted = fill_cache(mocker, cache, draw)
    cache.cache_limit = 32
    mocker.patch.object(cache, "get_total_size", return_value=33)

    assert not cache.cleanout()
    assert evicted == [idle, shown]


def visible_rects(render, xo=0, yo=0):
    """
    Returns the (x, y, width, height) of every surface blitted anywhere under a render, in the render's
    own coordinates, so tests can check where an image is drawn without depending on how the render tree
    is nested.
    """

    rects = []
    for child, x, y, _focus, _main in render.children:
        if isinstance(child, Render):
            rects.extend(visible_rects(child, xo + x, yo + y))
        else:
            rects.append((xo + x, yo + y, *child.get_size()))
    return rects


@pytest.mark.parametrize("cache_surfaces", [False, True])
def test_uncached_surface_reloads(mocker, cache, draw, cache_surfaces):
    """
    An image created with cache=False is reloaded on every get, returning a new surface each time, and
    leaves nothing in the cache. This holds whether or not config.cache_surfaces is set, since
    cache=False takes precedence.
    """

    mocker.patch.object(renpy.config, "cache_surfaces", cache_surfaces)
    image = im.Null(cache=False)
    first = cache.get(image)
    second = cache.get(image)
    assert isinstance(first, renpy.pygame.Surface)
    assert isinstance(second, renpy.pygame.Surface)
    assert first is not second
    assert_uncached(cache)
    draw.load_texture.assert_not_called()


def test_surface_request_keeps_the_cached_texture(mocker, cache, draw):
    """Asking for the surface of an image cached only as a texture replaced its entry, discarding the texture."""

    mocker.patch.object(renpy.config, "cache_surfaces", False)
    image = im.Null()
    texture = cache.get(image, texture=True)

    assert isinstance(cache.get(image), renpy.pygame.Surface)
    assert cache.get(image, texture=True) is texture
    assert draw.load_texture.call_count == 1


def test_uncached_texture_render_and_prediction_retain_nothing(mocker, cache, draw):
    """
    An uncached image is loaded afresh by every request and nothing is retained in the cache. Requesting
    it as a texture returns the texture that was loaded, rendering it returns a Render of the image's
    size, and predicting it returns None. Prediction never consults ready_one_texture, which is only used
    for cached textures, so the mock's earlier calls are cleared before predicting.
    """

    image = im.Null(cache=False)
    texture = cache.get(image, texture=True)
    draw.load_texture.assert_called_once()
    assert texture is draw.load_texture.call_args.args[0]

    cache_patch = mocker.patch.object(im, "cache", cache)
    render = image.render(100, 100, 0, 0)
    mocker.stop(cache_patch)

    assert isinstance(render, Render)
    assert render.get_size() == (1, 1)
    assert draw.load_texture.call_count == 2

    draw.ready_one_texture.reset_mock()
    for _ in range(2):
        assert cache.get(image, predict=True, render=True) is None
    assert draw.load_texture.call_count == 4
    draw.ready_one_texture.assert_not_called()
    assert_uncached(cache)


def test_uncached_render_matches_cached_bounds_and_properties(mocker, cache):
    """
    With texture bounds optimization on, an uncached render and a cached render of the same image have the
    same size, draw the same visible rectangle, and have the same pixel_perfect property. The image has a
    transparent border, so the rectangle is the trimmed texture rather than the whole surface. Only the
    cached image leaves an entry in the cache. The patches are removed after the renders are built.
    """

    surface = renpy.pygame.Surface((12, 8))
    surface.fill((0, 0, 0, 0))
    surface.fill((255, 255, 255, 255), (4, 2, 4, 4))
    patches = [
        mocker.patch.object(renpy.config, "optimize_texture_bounds", True),
        mocker.patch.object(renpy.config, "expand_texture_bounds", 0),
        mocker.patch.object(im.Null, "load", return_value=surface),
        mocker.patch.object(im.Null, "pixel_perfect", True),
    ]
    renders = [
        cache.get(im.Null(cache=use_cache, mipmap=True, oversample=2), render=True) for use_cache in (False, True)
    ]
    for patched in patches:
        mocker.stop(patched)

    assert [r.get_size() for r in renders] == [(6, 4), (6, 4)]
    assert [visible_rects(r) for r in renders] == [[(2, 1, 4, 4)], [(2, 1, 4, 4)]]
    assert [r.properties for r in renders] == [{"pixel_perfect": True}] * 2
    assert len(cache.cache) == 1


def test_cached_prediction_is_reused_for_rendering(cache, draw):
    """
    Predicting a cached image loads its texture once, and later render requests reuse that texture and
    its entry instead of loading again. The cache holds one entry with a nonzero total size.
    """

    image = im.Null()
    assert cache.get(image, predict=True, render=True) is None
    first = cache.get(image, render=True)
    second = cache.get(image, render=True)
    assert isinstance(first, Render)
    assert isinstance(second, Render)
    assert first.children[0][0] is second.children[0][0]
    draw.load_texture.assert_called_once()
    assert len(cache.cache) == 1
    assert cache.get_total_size() > 0


@pytest.mark.parametrize(
    ("premultiply", "mipmap", "srgb", "properties"),
    [
        (True, None, False, {}),
        (False, None, False, {"premultiplied": True}),
        (True, False, False, {"mipmap": False}),
        (False, True, False, {"premultiplied": True, "mipmap": True}),
        (False, True, True, {"premultiplied": True, "mipmap": True, "srgb": True}),
    ],
    ids=["default", "no-premultiply", "mipmap-false", "both", "srgb"],
)
@pytest.mark.parametrize("raw", [False, True], ids=["image", "raw-texture"])
def test_texture_load_properties(cache, draw, raw, premultiply, mipmap, srgb, properties):
    """
    Loading an image as a texture passes premultiply and mipmap to load_texture as texture properties.

    premultiply=False is sent as premultiplied=True, which tells the loader the surface needs no
    premultiplication. mipmap=False must be sent explicitly rather than dropped, since leaving it out
    would fall back to config.mipmap. Runs on both a plain image and a RawTexture wrapping one.
    """

    if raw:
        image = im.UnoptimizedTexture(im.Null(), premultiply=premultiply, mipmap=mipmap, srgb=srgb)
    else:
        image = im.Null(premultiply=premultiply, mipmap=mipmap, srgb=srgb)

    cache.get(image, texture=True)
    assert draw.load_texture.call_args.kwargs == {"properties": properties}


@pytest.mark.parametrize("cache_surfaces", [False, True])
@pytest.mark.parametrize(
    "blue, alpha, srgb, supported, compact",
    [
        (0, 255, False, True, True),
        (1, 255, False, True, False),
        (0, 254, False, True, False),
        (0, 255, True, True, False),
        (0, 255, False, False, False),
    ],
)
def test_rg8_requires_lossless_linear_pixels(mocker, cache, draw, cache_surfaces, blue, alpha, srgb, supported, compact):
    """A changed last pixel in a pitched image must preserve B/A. Only GPU storage shrinks."""
    mocker.patch.object(renpy.config, "cache_surfaces", cache_surfaces)
    draw.gles = False
    draw.gl_extensions = {"GL_ARB_texture_rg"} if supported else set()
    parent = renpy.pygame.Surface((13, 10))
    parent.fill((33, 77, 255, 255))
    surf = parent.subsurface((1, 0, 10, 10))
    surf.fill((33, 77, 0, 255))
    surf.set_at((9, 9), (11, 22, blue, alpha))
    surf.opaque = True  # Even an incorrect source hint must not discard a varying alpha channel.
    image = im.UnoptimizedTexture(im.Image("light.qoi"), premultiply=not srgb, srgb=srgb)
    mocker.patch.object(image, "load", return_value=surf)
    cache.get(image, texture=True)
    assert draw.load_texture.call_args.kwargs["properties"].get("rg8", False) is compact
    assert cache.get_total_size() == (67 if compact else 134) + (100 if cache_surfaces else 0)


def test_color_space_and_sampler_keep_separate_textures(cache):
    """One image can serve as color or data, or use different samplers, without reusing incompatible GPU storage."""
    image = im.Null()
    raw = im.UnoptimizedTexture(image, premultiply=False)
    color = im.UnoptimizedTexture(image, premultiply=False, srgb=True)
    sampled = im.UnoptimizedTexture(image, premultiply=False, texture_sampler=(10497, 10497, 9728, 9728))
    raw_texture = cache.get(raw, texture=True)
    color_texture = cache.get(color, texture=True)
    sampled_texture = cache.get(sampled, texture=True)
    assert color_texture is not raw_texture
    assert sampled_texture is not raw_texture
    assert cache.get(color, texture=True) is color_texture


def test_raw_texture_keeps_legacy_image_load_override():
    """Image subclasses written before RawTexture's copy=False fast path override load(self, unscaled=False)."""
    surface = renpy.display.pgrender.surface((4, 4), True)

    class Legacy(im.Image):
        def load(self, unscaled=False):
            return surface

    assert im.UnoptimizedTexture(Legacy("legacy.png"), premultiply=False).load() is surface


def test_embedded_raw_texture_preserves_straight_alpha():
    """Embedded textures decode directly to a surface with unchanged size and RGBA data."""
    source = renpy.pygame.Surface((2, 1))
    colors = [(20, 40, 60, 128), (80, 100, 120, 255)]
    for x, color in enumerate(colors):
        source.set_at((x, 0), color)
    encoded = io.BytesIO()
    renpy.pygame.image.save(source, encoded, "texture.png")
    image = im.Data(encoded.getvalue(), "texture.png")
    for surface in (image.load(), im.UnoptimizedTexture(image, premultiply=False).load()):
        assert surface.get_size() == (2, 1)
        assert [surface.get_at((x, 0)) for x in range(2)] == colors


def test_qoi_decodes_without_the_unsafe_format_lock():
    """QOI textures decode in parallel with exact pixels; the unsafe-format lock would serialize the decode pool."""
    pixels = [(255, 0, 0, 255), (0, 255, 0, 128), (0, 0, 255, 0), (10, 20, 30, 40)]
    # A minimal QOI file: header, one QOI_OP_RGBA chunk per pixel, end marker.
    data = b"qoif" + struct.pack(">IIBB", 2, 2, 4, 0) + b"".join(bytes((0xFF,) + p) for p in pixels) + bytes(7) + b"\x01"

    pool = ThreadPoolExecutor(1)
    try:
        with renpy.display.pgrender.image_load_lock:
            future = pool.submit(renpy.display.pgrender.load_image, io.BytesIO(data), "texture.qoi", copy=False)
            surface = future.result(timeout=2)
    finally:
        pool.shutdown()

    assert surface.get_size() == (2, 2)
    assert bytes(surface.get_buffer()) == bytes(sum(pixels, ()))


@pytest.mark.parametrize("filename", ["texture.qoi", "texture.png", "texture.webp"])
@pytest.mark.parametrize(
    "channels, chunk, expected_pixels, opaque",
    [
        (3, bytes((0xFE, 10, 20, 30)), bytes((10, 20, 30, 255)), True),
        (4, bytes((0xFE, 10, 20, 30)), bytes((10, 20, 30, 255)), True),
        (3, bytes((0xFF, 10, 20, 30, 0)), bytes((10, 20, 30, 0)), False),
        (4, bytes((0xFF, 10, 20, 30, 128)), bytes((10, 20, 30, 128)), False),
    ],
    ids=["rgb-opaque", "rgba-opaque", "rgb-header-transparent-pixel", "rgba-translucent"],
)
@pytest.mark.parametrize("archived", [False, True])
def test_qoi_header_marks_images_without_alpha_opaque(filename, channels, chunk, expected_pixels, opaque, archived):
    """QOI opacity follows decoded pixel alpha, not only the header channel count, and preserves archive offsets."""
    data = b"qoif" + struct.pack(">IIBB", 1, 1, channels, 0) + chunk + bytes(7) + b"\x01"
    data = b"prefix" + data
    source = io.BufferedReader(renpy.pygame.iostream.IOBuffer(data)) if archived else io.BytesIO(data)
    source.seek(6)

    surface = renpy.display.pgrender.load_image(source, filename, copy=False)

    assert surface.opaque is opaque
    assert bytes(surface.get_buffer()) == expected_pixels


def test_load_image_handles_non_seekable_stream_and_closes_on_error(mocker):
    """Non-seekable file-likes bypass the QOI magic probe, and failed probes close the wrapped IOStream."""
    data = b"qoif" + struct.pack(">IIBB", 1, 1, 3, 0) + bytes((0xFE, 5, 6, 7)) + bytes(7) + b"\x01"

    class NonSeekableStream:
        def __init__(self, payload):
            self._buf = io.BytesIO(payload)

        def readable(self):
            return True

        def seekable(self):
            return False

        def read(self, n=-1):
            return self._buf.read(n)

    surf = renpy.display.pgrender.load_image(NonSeekableStream(data), "texture.qoi", copy=False)
    assert surf.opaque is True
    assert bytes(surf.get_buffer()) == bytes((5, 6, 7, 255))

    class FailingSeekStream(NonSeekableStream):
        def seekable(self):
            return True

        def tell(self):
            raise OSError("tell failed")

    opened = []
    real_open_io = renpy.pygame.iostream.open_io

    def track_open_io(*args, **kwargs):
        stream = real_open_io(*args, **kwargs)
        opened.append(stream)
        return stream

    mocker.patch.object(renpy.pygame.iostream, "open_io", side_effect=track_open_io)
    with pytest.raises(Exception, match="Could not load image"):
        renpy.display.pgrender.load_image(FailingSeekStream(data), "texture.png", copy=False)
    assert len(opened) == 1 and opened[0].closed is True


def test_srgb_requires_straight_alpha():
    """Premultiplying encoded color before sRGB decoding would corrupt both filtering and material calculations."""
    with pytest.raises(ValueError, match="premultiply=False"):
        im.UnoptimizedTexture(im.Null(), srgb=True)


@pytest.mark.parametrize("old_save", [False, True], ids=["new-images", "old-save"])
def test_constant_texture_colors_do_not_collide(cache, old_save):
    """Different constant colors, including pre-color-identity saves, retain their own pixel data in the cache."""
    images = [im.Null("#fff"), im.Null("#808080")]
    if old_save:
        for image in images:
            image.identity = ("Null",)
    textures = [im.UnoptimizedTexture(image, premultiply=False) for image in images]
    if old_save:
        textures = pickle.loads(pickle.dumps(textures))
    white, gray = [cache.get(texture, texture=True) for texture in textures]
    assert white.get_at((0, 0)) == (255, 255, 255, 255)
    assert gray.get_at((0, 0)) == (128, 128, 128, 255)


def test_premultiply_setting_gets_separate_cache_entry(cache, draw):
    """
    RawTextures of the same image that differ only in premultiply are cached as separate entries with
    separate texture loads, so one never reuses a texture loaded with the other's setting.
    """

    premultiplied = im.UnoptimizedTexture(im.Null())
    raw = im.UnoptimizedTexture(im.Null(), premultiply=False)
    assert premultiplied.identity != raw.identity

    cache.get(premultiplied, texture=True)
    cache.get(raw, texture=True)
    assert len(cache.cache) == 2
    assert [call.kwargs for call in draw.load_texture.call_args_list] == [
        {"properties": {}},
        {"properties": {"premultiplied": True}},
    ]


def slow_loader(mocker, image):
    """
    Replaces image.load with one that signals `started`, then waits for `release` before decoding, and records
    each call's thread.
    """

    started, release = threading.Event(), threading.Event()
    original = image.load
    calls = []

    def load():
        calls.append(threading.current_thread().name)
        started.set()
        assert release.wait(5)
        return original()

    mocker.patch.object(image, "load", side_effect=load)
    return started, release, calls


def test_concurrent_requests_share_one_decode(mocker, cache, draw):
    """A thread that needs an image another thread is decoding waits for that decode instead of repeating it."""

    image = im.Null()
    started, release, calls = slow_loader(mocker, image)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get, image, texture=True)
        assert started.wait(5)
        second = pool.submit(cache.get, image, texture=True)
        time.sleep(0.1)
        assert not second.done()
        release.set()
        assert first.result(5) is second.result(5)

    assert len(calls) == 1
    assert cache.loading == {}


def test_request_during_an_upload_waits_for_its_texture(cache, draw):
    """A decoded surface whose texture another thread is still creating is not a cache hit."""

    image = im.Null()
    started, release = threading.Event(), threading.Event()

    def load_texture(surface, **kwargs):
        started.set()
        assert release.wait(5)
        return surface

    draw.load_texture.side_effect = load_texture

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get, image, texture=True)
        assert started.wait(5)
        second = pool.submit(cache.get, image, texture=True)
        time.sleep(0.1)
        release.set()
        assert first.result(5) is second.result(5)

    assert draw.load_texture.call_count == 1
    assert cache.loading == {}


def test_failed_decode_releases_waiters(mocker, cache, draw):
    """When the decoding thread fails, a waiting thread decodes the image itself and reports its own error."""

    image = im.Null()
    started, release, calls = slow_loader(mocker, image)

    def failing():
        calls.append(threading.current_thread().name)
        started.set()
        assert release.wait(5)
        raise ValueError("bad image")

    image.load.side_effect = failing

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get, image, texture=True)
        assert started.wait(5)
        second = pool.submit(cache.get, image, texture=True)
        time.sleep(0.1)
        release.set()

        for future in (first, second):
            with pytest.raises(ValueError, match="bad image"):
                future.result(5)

    assert len(calls) == 2
    assert cache.loading == {}


def test_get_textures_decodes_on_the_pool_and_uploads(mocker, cache, draw):
    """Uncached images are decoded on the decode pool and uploaded on the calling thread; others are skipped."""

    pool = ThreadPoolExecutor(max_workers=2)
    mocker.patch.object(cache, "get_decode_pool", return_value=pool)
    images = [im.Null(mipmap=True), im.Null(mipmap=False)]
    textures = []

    def load_texture(surface, **kwargs):
        texture = RecordingTexture()
        textures.append(texture)
        return texture

    draw.load_texture.side_effect = load_texture

    try:
        cache.get_textures(images + images + [Render(1, 1)])
    finally:
        pool.shutdown()

    assert all(cache.cache[i].texture is not None for i in images)
    assert len(textures) == 2
    assert all(t.upload_threads == [threading.current_thread()] for t in textures)
    draw.ready_one_texture.assert_not_called()


def test_get_textures_finishes_pending_and_single_missing_textures(mocker, cache, draw):
    """Queued unloaded textures and a single remaining uncached image both finish synchronously in get_textures()."""
    from renpy.gl2.gl2draw import GL2Draw

    loader = TextureLoader(GL2Draw.__new__(GL2Draw))
    pending_tex = Texture((4, 4), loader)
    pending_tex.from_surface(renpy.display.pgrender.surface((4, 4), True), {"mipmap": False})
    ready_threads = []
    mocker.patch.object(
        pending_tex,
        "load",
        side_effect=lambda **kwargs: (ready_threads.append(threading.current_thread()), setattr(pending_tex, "loaded", True)),
    )

    single_tex = RecordingTexture()
    pending_img = im.Null((11, 12, 13, 255))
    single_img = im.Null((21, 22, 23, 255))

    draw.load_texture.side_effect = [pending_tex, single_tex]
    cache.get(pending_img, predict=True, texture=True)
    assert not cache.texture_ready(pending_img)

    mocker.patch.object(cache, "get_decode_pool", return_value=None)
    cache.get_textures([pending_img, single_img])

    assert cache.texture_ready(pending_img)
    assert ready_threads == [threading.current_thread()]
    assert single_tex.upload_threads == [threading.current_thread()]
    draw.ready_one_texture.assert_not_called()


class RecordingTexture(GL2Model):
    """Records upload requests without needing a GPU or a live graphics context."""

    def __init__(self):
        super().__init__((1, 1), None, ())
        self.upload_threads = []

    def load(self):
        self.upload_threads.append(threading.current_thread())


def test_demand_does_not_drain_unrelated_predicted_uploads(cache, draw):
    """An immediately needed image must not wait for the next scene's queued GPU uploads."""

    requested = RecordingTexture()
    draw.load_texture.side_effect = lambda *args, **kwargs: requested
    draw.ready_one_texture.side_effect = AssertionError("Unrelated prediction queue was drained")

    assert cache.get(im.Null(), texture=True) is requested
    assert requested.upload_threads == [threading.current_thread()]
    draw.ready_one_texture.assert_not_called()


def test_parallel_texture_loading_preserves_control_flow(mocker, cache):
    """A control-flow exception from a worker must reach the caller instead of being treated as a failed decode."""

    mocker.patch.object(cache, "preload_texture", side_effect=renpy.game.JumpException("target"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        mocker.patch.object(cache, "get_decode_pool", return_value=pool)
        with pytest.raises(renpy.game.JumpException, match="target"):
            cache.get_textures([im.Null(mipmap=True), im.Null(mipmap=False)])


def test_demand_finishes_each_tile_of_a_large_image(cache, draw):
    """A texture split by the GPU size limit finishes all its tiles on the requesting thread."""

    first, second = RecordingTexture(), RecordingTexture()
    tiled = Render(2, 1)
    tiled.blit(first, (0, 0))
    tiled.blit(second, (1, 0))
    draw.load_texture.side_effect = lambda *args, **kwargs: tiled

    assert cache.get(im.Null(), texture=True) is tiled
    assert first.upload_threads == second.upload_threads == [threading.current_thread()]
    draw.ready_one_texture.assert_not_called()


@pytest.mark.parametrize("decode_fails", [False, True])
def test_prediction_refills_workers_while_a_slow_image_finishes(mocker, cache, decode_fails):
    """A held decode must not leave another worker idle with predicted images still queued.

    Events hold one real image load until the last queued image starts, making the scheduling order independent
    of decode speed. The other images use the normal cache and mocked GPU boundary from this module's fixtures.
    """

    images = [im.Null((i, 0, 0, 255)) for i in range(5)]
    started, release, _calls = slow_loader(mocker, images[0])
    tail_started = threading.Event()
    original = images[-1].load

    def load_tail():
        tail_started.set()
        return original()

    mocker.patch.object(images[-1], "load", side_effect=load_tail)
    if decode_fails:
        mocker.patch.object(images[1], "load", side_effect=ValueError("bad image"))
    mocker.patch("renpy.gl2.assimp.preload")
    cache.cache_limit = 1024
    cache.decode_pool_workers = 2
    for image in images:
        cache.preload_image(image)

    with ThreadPoolExecutor(max_workers=2) as pool, ThreadPoolExecutor(max_workers=1) as caller:
        mocker.patch.object(cache, "get_decode_pool", return_value=pool)
        future = caller.submit(lambda: list(cache.preload_thread_pass()))
        try:
            assert started.wait(5)
            refilled_before_release = tail_started.wait(2)
        finally:
            release.set()
        future.result(5)

    assert refilled_before_release


def test_prediction_preserves_worker_control_flow(mocker, cache):
    """A script control-flow exception is propagated rather than blacklisted as a corrupt image."""

    cache.decode_pool_workers = 2
    cache.preload_image(im.Null())
    mocker.patch.object(cache, "preload_texture", side_effect=renpy.game.JumpException("target"))
    with ThreadPoolExecutor(max_workers=2) as pool, pytest.raises(renpy.game.JumpException, match="target"):
        cache._preload_thread_pass_parallel(pool)


def test_prediction_waits_for_the_last_decode_batch_and_new_requests(mocker, cache):
    """An empty input queue is not completion while its last batch or a newer prediction request is pending."""

    image = im.Null()
    started, release, _calls = slow_loader(mocker, image)
    mocker.patch("renpy.gl2.assimp.preload")
    cache.cache_limit = 1024
    cache.decode_pool_workers = 1
    cache.preload_image(image)

    with ThreadPoolExecutor(max_workers=2) as pool:
        mocker.patch.object(cache, "get_decode_pool", return_value=pool)
        future = pool.submit(lambda: list(cache.preload_thread_pass()))
        try:
            assert started.wait(5)
            assert not cache.preloads
            assert not cache.done()
            cache.start_prediction()
        finally:
            release.set()
        future.result(5)

    assert not cache.done()
    list(cache.preload_thread_pass())
    assert cache.done()


def test_prediction_waits_for_pending_gpu_uploads(cache, draw):
    """A queued texture is CPU-ready but must not end prediction until its GPU work is finished or discarded."""

    loader = TextureLoader(None)
    draw.texture_loader = loader
    texture = Texture((1, 1), loader)
    surface = renpy.pygame.Surface((1, 1))
    texture.from_surface(surface, {"mipmap": False})

    assert not cache.done()
    del texture
    assert cache.done()


def test_texture_ready_tracks_gpu_upload_and_fallbacks(cache, draw):
    """Progressive callers wait only for cached textures still uploading, never for uncacheable or dropped images."""

    loader = TextureLoader(None)
    image = im.Null((1, 2, 3, 255))
    assert not cache.texture_ready(image)

    # An un-uploaded GLTexture in cache is decoded on CPU but not yet GPU-ready.
    tex = Texture((4, 4), loader)
    tex.from_surface(renpy.pygame.Surface((4, 4)), {"mipmap": False})
    draw.load_texture.side_effect = lambda *args, **kwargs: tex
    cache.get(image, predict=True, texture=True)
    assert not cache.texture_ready(image)

    tex.loaded = True
    assert cache.texture_ready(image)

    # A tiled Render texture is ready only after every tile finishes uploading.
    first, second = Texture((2, 2), loader), Texture((2, 2), loader)
    first.loaded = True
    tiled = Render(4, 2)
    tiled.blit(first, (0, 0))
    tiled.blit(second, (2, 0))
    tiled_image = im.Null((4, 5, 6, 255))
    draw.load_texture.side_effect = lambda *args, **kwargs: tiled
    cache.get(tiled_image, predict=True, texture=True)
    assert not cache.texture_ready(tiled_image)
    second.loaded = True
    assert cache.texture_ready(tiled_image)

    # Uncacheable and blacklisted images fall back to demand load instead of stalling forever.
    assert cache.texture_ready(im.Null(cache=False))
    failed = im.Null((7, 8, 9, 255))
    cache.preload_blacklist.add(failed)
    assert cache.texture_ready(failed)

    dropped = im.Null((10, 11, 12, 255))
    cache.cache_limit = 1
    cache.get(im.Null((13, 14, 15, 255)), texture=True)
    cache.preload_image(dropped)
    cache._preload_thread_pass_serial()
    assert dropped in cache.preload_dropped

    # A model asking for an image the full cache dropped gets it from a worker, not by blocking the frame.
    draw.load_texture.side_effect = lambda *args, **kwargs: tex
    assert not cache.texture_ready(dropped)
    cache.preload_image(dropped)
    cache._preload_thread_pass_serial()
    assert cache.texture_ready(dropped)


@pytest.mark.parametrize("slot", range(5), ids=["tex0", "tex1", "tex2", "tex3", "uniform"])
@pytest.mark.parametrize("requeue", ["resize", "prediction"])
def test_model_texture_readiness_and_requeue(cache, draw, mocker, slot, requeue):
    """Cached model textures stay uploadable after resize or prediction, including nested renders and uniforms."""
    from renpy.gl2.gl2draw import GL2Draw

    loader = TextureLoader(GL2Draw.__new__(GL2Draw))
    tex = Texture((4, 4), loader)
    tex.from_surface(renpy.display.pgrender.surface((4, 4), True), {"mipmap": False})
    mocker.patch.object(tex, "load", side_effect=lambda **kwargs: setattr(tex, "loaded", True))
    model = GL2Model((4, 4), None, ())
    model.set_texture(slot, tex)
    nested = GL2Model((4, 4), None, ())
    nested.set_texture(0, model)
    tiled = Render(4, 4)
    tiled.blit(nested, (0, 0))
    draw.load_texture.side_effect = lambda *args, **kwargs: tiled
    image = im.Null((41, 42, 43, 255))
    cache.get(image, predict=True, texture=True)
    loader.dequeue_textures()

    assert not cache.texture_ready(image)
    assert loader.ready_one_texture() is False
    if requeue == "resize":
        cache.requeue_unloaded_textures()
    else:
        cache.preload_image(image)
    assert loader.ready_one_texture() is True
    assert cache.texture_ready(image)


def test_decode_pool_auto_size_without_cpu_count(mocker, cache):
    """
    With preload_threads set to 0 (auto), get_decode_pool must not raise when os.cpu_count() returns None, which the
    platform may do when the CPU count cannot be determined. It falls back to a single thread, so no pool is created.
    """

    mocker.patch.object(renpy.config, "preload_threads", 0)
    mocker.patch.object(im.os, "cpu_count", return_value=None)

    assert cache.get_decode_pool() is None


def test_new_thread_starts_from_config(mocker) -> None:
    """A new thread sees the current config value of raise_image_load_exceptions as its thread-local default."""
    values = []

    mocker.patch.object(renpy.config, "raise_image_load_exceptions", True)
    thread = threading.Thread(target=lambda: values.append(renpy.display.im.thread_local.raise_image_load_exceptions))
    thread.start()
    thread.join()

    assert values == [True]


################################################################################
# Preload pass
################################################################################


class TestPreloadPass:
    """Tests for when the image preload pass yields to the event loop, which only happens on the web."""

    @pytest.fixture
    def cache(self) -> im.Cache:
        """Provide a Cache without running its constructor, with no preloads and no decode pool."""
        cache = im.Cache.__new__(im.Cache)
        cache.preloads = []
        cache.preload_lock = threading.Condition()
        cache.preload_generation = 0
        cache.preload_completed = 0
        cache.keep_preloading = False
        cache.get_decode_pool = lambda: None
        cache.cleanout = lambda: True
        return cache

    @pytest.fixture
    def pauses(self, mocker) -> list[bool]:
        """Replace the predict sleep with a generator that records each pause, and return the record list."""
        pauses: list[bool] = []

        def pause():
            pauses.append(True)
            yield

        mocker.patch.object(renpy.display.predict, "predict_sleep", pause)
        return pauses

    def test_preload_yields_on_web(self, cache, pauses, mocker) -> None:
        """On the web, the preload pass pauses at least once so the browser's event loop keeps running."""
        mocker.patch.object(renpy, "emscripten", True)
        renpy.asynctask.run_sync(cache.preload_thread_pass())

        assert pauses

    def test_preload_does_not_yield_off_web(self, cache, pauses, mocker) -> None:
        """Off the web, the preload pass runs to completion without pausing."""
        mocker.patch.object(renpy, "emscripten", False)
        renpy.asynctask.run_sync(cache.preload_thread_pass())

        assert not pauses


def test_requeue_unloaded_textures_and_kill_resets_added(cache, draw, mocker):
    """Unloaded cached textures are re-queued after kill_textures(), and kill() allows re-preloading."""
    from renpy.gl2.gl2draw import GL2Draw
    from renpy.gl2.gl2texture import Texture, TextureLoader

    loader = TextureLoader(GL2Draw.__new__(GL2Draw))
    tex = Texture((4, 4), loader)
    tex.from_surface(renpy.display.pgrender.surface((4, 4), True), {"mipmap": False})
    mocker.patch.object(tex, "load")
    draw.load_texture.side_effect = lambda *args, **kwargs: tex

    image = im.Null((21, 22, 23, 255))
    cache.preload_image(image)
    cache.get(image, predict=True, texture=True)
    loader.dequeue_textures()
    assert loader.ready_one_texture() is False

    cache.requeue_unloaded_textures()
    assert loader.ready_one_texture() is True

    loader.dequeue_textures()
    cache.preload_image(image)
    assert loader.ready_one_texture() is True

    cache.kill(cache.cache[image])
    assert image not in cache.added


def test_cache_quit_shuts_down_decode_pool_and_emscripten_ready(mocker, cache):
    """Cache.quit() closes decode_pool even without a live preload thread; Emscripten ready falls back off-pass."""
    mocker.patch.object(renpy.config, "preload_threads", 2)
    pool = cache.get_decode_pool()
    assert pool is not None
    cache.quit()
    assert cache.decode_pool is None
    assert pool._shutdown

    mocker.patch.object(renpy, "emscripten", True)
    cache.in_preload_pass = False
    assert cache.texture_ready(im.Null((31, 32, 33, 255))) is True


def test_get_textures_without_decode_pool_loads_all_missing(mocker, cache):
    """When preload_threads == 0 (no decode pool), get_textures still decodes every missing image."""
    mocker.patch.object(cache, "get_decode_pool", return_value=None)
    ready = mocker.patch.object(cache, "_ready_texture")
    first = im.Null((1, 1, 1, 255), width=8, height=8)
    second = im.Null((2, 2, 2, 255), width=12, height=12)

    cache.get_textures([first, second])

    assert first in cache.cache and cache.cache[first].texture is not None
    assert second in cache.cache and cache.cache[second].texture is not None
    assert ready.call_count == 2


def test_pop_preloads_prioritizes_shown_fifo(cache):
    """Shown images pop first while remaining preloads stay FIFO so 3D textures aren't starved by 2D assets."""
    raw1 = im.unoptimized_texture(im.Null((10, 0, 0, 255)))
    img1 = im.Null((20, 0, 0, 255))
    shown1 = im.unoptimized_texture(im.Null((30, 0, 0, 255)))
    raw2 = im.unoptimized_texture(im.Null((40, 0, 0, 255)))
    img2 = im.Null((50, 0, 0, 255))
    cache.shown.add(shown1)
    cache.preloads[:] = [raw1, img1, shown1, raw2, img2]

    first_batch = cache._pop_preloads(3)
    assert first_batch == [shown1, raw1, img1]
    assert cache.preloads == [raw2, img2]
    cache.added.update(cache.preloads)
    assert not cache.texture_ready(img2)
    assert cache._pop_preloads(5) == [img2, raw2]
    assert cache.preloads == []


def test_parallel_preload_backpressure_caps_queued_upload_bytes(cache, draw, mocker):
    """Parallel preloading pauses submitting new decodes when pending GPU upload bytes reach the cap."""
    cache.upload_backpressure_bytes = 1024
    cache.decode_pool_workers = 2
    pending = {"bytes": 2048}
    draw.texture_loader = mocker.Mock(pending_upload_bytes=lambda: pending["bytes"])
    mocker.patch.object(renpy, "emscripten", False)
    mocker.patch.object(cache, "make_preload_room")

    decoded = []
    decode_event = threading.Event()

    def fake_preload(image):
        decoded.append(image)
        decode_event.set()

    mocker.patch.object(cache, "preload_texture", side_effect=fake_preload)

    images = [im.Null((i, 0, 0, 255)) for i in range(4)]
    cache.preloads[:] = images

    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = threading.Thread(target=cache._preload_thread_pass_parallel, args=(pool,))
        worker.start()

        # While over the byte cap, no decode should start.
        assert not decode_event.wait(timeout=0.06)
        assert decoded == []

        # Releasing upload bytes and notifying wakes the preload thread immediately.
        pending["bytes"] = 0
        cache.notify_upload_progress()
        worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert set(decoded) == set(images)
    assert cache.preloads == []


def test_preload_backpressure_wakes_on_clear_or_stop(cache, draw, mocker):
    """Stopping preloading or clearing the queue wakes a backpressured worker without hanging."""
    cache.upload_backpressure_bytes = 1024
    cache.decode_pool_workers = 2
    draw.texture_loader = mocker.Mock(pending_upload_bytes=lambda: 4096)
    mocker.patch.object(renpy, "emscripten", False)
    mocker.patch.object(cache, "make_preload_room")
    mocker.patch.object(cache, "preload_texture")

    cache.preloads[:] = [im.Null((9, 9, 9, 255))]

    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = threading.Thread(target=cache._preload_thread_pass_parallel, args=(pool,))
        worker.start()
        time.sleep(0.04)
        assert worker.is_alive()

        cache.clear()
        worker.join(timeout=2.0)

    assert not worker.is_alive()


def test_parallel_preload_throttles_inflight_to_workers_and_upload_headroom(cache, draw, mocker):
    """Parallel preloading caps concurrency at decode_pool_workers and to 1 near the backpressure limit."""
    mb = 1024 * 1024
    cache.upload_backpressure_bytes = 256 * mb
    cache.decode_pool_workers = 3
    mocker.patch.object(renpy, "emscripten", False)
    mocker.patch.object(cache, "make_preload_room")

    def run_pass(pending_bytes):
        draw.texture_loader = mocker.Mock(pending_upload_bytes=lambda: pending_bytes)
        lock = threading.Lock()
        active = 0
        peak = 0
        all_started = threading.Event()
        release = threading.Event()
        started_count = 0
        target_peak = 1 if pending_bytes >= 224 * mb else cache.decode_pool_workers

        def fake_preload(_image):
            nonlocal active, peak, started_count
            with lock:
                active += 1
                started_count += 1
                peak = max(peak, active)
                if started_count >= target_peak:
                    all_started.set()
            if pending_bytes >= 224 * mb:
                time.sleep(0.03)
            else:
                release.wait(timeout=1.0)
            with lock:
                active -= 1

        mocker.patch.object(cache, "preload_texture", side_effect=fake_preload)
        cache.preloads[:] = [im.Null((i, 0, 0, 255)) for i in range(6)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            worker = threading.Thread(target=cache._preload_thread_pass_parallel, args=(pool,))
            worker.start()
            all_started.wait(timeout=2.0)
            time.sleep(0.04)
            release.set()
            worker.join(timeout=2.0)
        assert not worker.is_alive()
        return peak

    assert run_pass(240 * mb) == 1
    assert run_pass(0) == 3


def _make_rlz4_bytes(w, h, channels, payload):
    magic = b"RLZ4" + struct.pack("<IIB", w, h, channels) + bytes(3)
    if len(payload) < 15:
        block = bytes([len(payload) << 4]) + payload
    else:
        extra = len(payload) - 15
        block = bytes([0xF0]) + bytes([255] * (extra // 255) + [extra % 255]) + payload
    return magic + block


@pytest.mark.parametrize("cache_surfaces", [False, True])
@pytest.mark.parametrize("use_swdraw", [False, True])
@pytest.mark.parametrize("texture", [False, True])
def test_2d_image_skips_border_copy_only_for_direct_gpu_textures(mocker, cache, draw, cache_surfaces, use_swdraw, texture):
    """Image/Data skip the 2px bordered copy iff loading directly for a non-SWDraw GPU texture."""
    mocker.patch.object(renpy.config, "cache_surfaces", cache_surfaces)
    mocker.patch.object(renpy.config, "optimize_texture_bounds", True)
    mocker.patch.object(renpy.config, "expand_texture_bounds", 1)
    if use_swdraw:
        swdraw = mocker.Mock(spec=renpy.display.swdraw.SWDraw)
        swdraw.load_texture.side_effect = lambda surface, **kwargs: surface
        mocker.patch.object(renpy.display, "draw", swdraw)
        active_draw = swdraw
    else:
        active_draw = draw

    src = renpy.pygame.Surface((6, 5), renpy.pygame.SRCALPHA, 32)
    src.fill((0, 0, 0, 0))
    src.fill((40, 80, 120, 255), (2, 1, 2, 2))
    buf = io.BytesIO()
    renpy.pygame.image.save(src, buf, "sprite.png")
    data_im = im.Data(buf.getvalue(), "sprite.png")

    result = cache.get(data_im, texture=texture)
    expect_unbordered = texture and not cache_surfaces and not use_swdraw

    if texture:
        tex_arg = active_draw.load_texture.call_args.args[0]
        assert tex_arg.get_size() == (4, 4)
        assert (tex_arg.get_parent().get_parent() is None) if expect_unbordered else (tex_arg.get_parent().get_parent() is not None)
    else:
        assert result.get_size() == (6, 5)
        assert result.get_parent() is not None


def test_raw_texture_rlz4_channels2_direct_rg8_and_fallbacks(mocker, cache, draw):
    """UnoptimizedTexture streams channels=2 RLZ4 as RG8Image on GL 3.0+ / ES 3.0+ and falls back otherwise."""
    RG8Image = renpy.pygame.surface.RG8Image
    rg = bytes((10, 20, 30, 40, 50, 60, 70, 80))
    rlz = _make_rlz4_bytes(2, 2, 2, rg)
    base = im.Data(rlz, "normal.rlz4")

    # GLES 3.2 without ARB string enables RG8.
    draw.gles = True
    draw.gl_extensions = set()
    draw.info = {"gpu_driver_version": "OpenGL ES 3.2"}
    mocker.patch.object(renpy.config, "cache_surfaces", False)
    raw = im.UnoptimizedTexture(base, premultiply=False)
    cache.get(raw, texture=True)
    tex_arg = draw.load_texture.call_args.args[0]
    assert isinstance(tex_arg, RG8Image)
    assert bytes(memoryview(tex_arg)) == rg
    assert draw.load_texture.call_args.kwargs["properties"]["rg8"] is True
    assert cache.cache[raw].rg8_image is None

    # GLES 2.0 falls back to RGBA Surface.
    cache.clear()
    draw.reset_mock()
    draw.info = {"gpu_driver_version": "OpenGL ES 2.0"}
    cache.get(raw, texture=True)
    tex_arg = draw.load_texture.call_args.args[0]
    assert isinstance(tex_arg, renpy.pygame.Surface)
    assert draw.load_texture.call_args.kwargs["properties"].get("rg8", False) is False
    assert tuple(tex_arg.get_at((0, 0))) == (10, 20, 0, 255)


def test_decode_thread_premultiplies_only_direct_linear_non_opaque_gl2_textures(mocker, cache):
    """Non-opaque linear GL2 textures premultiply on decode when cache_surfaces=False, else defer."""
    gl_draw = mocker.Mock(spec=renpy.gl2.gl2draw.GL2Draw)
    gl_draw.load_texture.side_effect = lambda surface, **kwargs: surface
    gl_draw.gles = False
    gl_draw.gl_extensions = set()
    gl_draw.info = {"gpu_driver_version": "4.6"}
    mocker.patch.object(renpy.display, "draw", gl_draw)

    src = renpy.pygame.Surface((2, 2), renpy.pygame.SRCALPHA, 32)
    src.fill((200, 100, 50, 128))
    buf = io.BytesIO()
    renpy.pygame.image.save(src, buf, "alpha.png")
    img = im.Data(buf.getvalue(), "alpha.png")

    mocker.patch.object(renpy.config, "cache_surfaces", False)
    cache.get(img, texture=True)
    assert gl_draw.load_texture.call_args.kwargs["properties"].get("premultiplied", False) is True
    uploaded = gl_draw.load_texture.call_args.args[0]
    r, g, b, a = uploaded.get_at((0, 0))
    assert a == 128 and r < 200 and g < 100 and b < 50

    # cache_surfaces=True must NOT premultiply the cached surface.
    cache.clear()
    gl_draw.reset_mock()
    mocker.patch.object(renpy.config, "cache_surfaces", True)
    cache.get(img, texture=True)
    assert gl_draw.load_texture.call_args.kwargs["properties"].get("premultiplied", False) is False
    assert tuple(gl_draw.load_texture.call_args.args[0].get_at((0, 0))) == (200, 100, 50, 128)

    # sRGB must NOT premultiply.
    cache.clear()
    gl_draw.reset_mock()
    mocker.patch.object(renpy.config, "cache_surfaces", False)
    srgb_img = im.Data(buf.getvalue(), "alpha.png", premultiply=False, srgb=True)
    cache.get(srgb_img, texture=True)
    assert gl_draw.load_texture.call_args.kwargs["properties"]["premultiplied"] is True
    assert tuple(gl_draw.load_texture.call_args.args[0].get_at((0, 0))) == (200, 100, 50, 128)
