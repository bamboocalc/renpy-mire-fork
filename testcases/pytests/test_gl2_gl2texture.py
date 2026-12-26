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

import pytest

import renpy
from renpy.gl2.gl2draw import GL2Draw
from renpy.gl2.gl2texture import Texture, TextureLoader, rtt_storage_bytes


@pytest.fixture
def loader():
    """Returns a TextureLoader that hasn't touched OpenGL, as freeing a texture only queues its number."""

    return TextureLoader(GL2Draw.__new__(GL2Draw))


def make_loaded_texture(loader, number):
    """
    Returns a 10x10 texture that is loaded as texture `number` in the loader's current generation, as loading it
    for real would create the texture in OpenGL.
    """

    rv = Texture((10, 10), loader)
    rv.number = number
    rv.generation = loader.generation
    rv.loaded = True
    rv.properties = {"mipmap": False}
    loader.allocated.add(number)

    return rv


def test_freed_texture_is_queued_for_deletion(loader):
    """
    A texture from the current context that is freed is queued to be deleted, and stops counting toward the size.
    The helper doesn't add the texture's size, so the total goes negative by it.
    """

    texture = make_loaded_texture(loader, 7)
    del texture

    assert [number for number, _storage, _size in loader.free_list] == [7]
    assert loader.total_texture_size == -10 * 10 * 4


def test_freed_texture_records_its_size(loader):
    """Each queued texture carries the size it stopped counting toward, so cleanup can delete a bounded amount."""

    plain = make_loaded_texture(loader, 7)
    mipmapped = make_loaded_texture(loader, 8)
    mipmapped.properties = {"mipmap": True}
    del plain, mipmapped

    assert [(number, size) for number, _storage, size in loader.free_list] == [
        (7, 10 * 10 * 4), (8, int(10 * 10 * 4 * 1.34))]
    assert loader.total_texture_size == -sum(size for _number, _storage, size in loader.free_list)


def test_texture_from_old_context_is_never_deleted(loader):
    """
    A texture that outlives a context reset isn't queued when it's freed, since its number may name a texture in the
    new context. Deleting it would make an unrelated image vanish.
    """

    old = make_loaded_texture(loader, 7)

    loader.new_context()
    new = make_loaded_texture(loader, 7)

    del old

    assert loader.free_list == []
    assert loader.allocated == {7}
    assert loader.total_texture_size == 0

    del new

    assert [number for number, _storage, _size in loader.free_list] == [7]


def test_cleanup_without_context_keeps_queue(loader):
    """
    With no OpenGL context current, as when a reset starts after the context was lost, cleanup can't delete textures,
    so it keeps them queued for when the context is current again. Dropping them would leak them if the same context
    then came back. The engine under pytest has no context, which is the case being tested.
    """

    texture = make_loaded_texture(loader, 7)
    del texture

    loader.cleanup()

    assert [number for number, _storage, _size in loader.free_list] == [7]
    assert loader.allocated == {7}

    loader.new_context()

    assert loader.free_list == []


@pytest.mark.parametrize("reset", ["new_context", "kill_textures"])
def test_reset_dequeues_textures(loader, reset):
    """
    A replaced context, or emptying the texture caches, stops textures queued to load ahead of time from being
    loaded. A texture still waiting is loaded when it's drawn instead. ready_one_texture would load a queued texture,
    which needs OpenGL, so returning False shows nothing was left to load.
    """

    texture = Texture((10, 10), loader)
    texture.from_surface(renpy.display.pgrender.surface((10, 10), True), {"mipmap": False})

    if reset == "new_context":
        loader.new_context()
    else:
        draw = GL2Draw.__new__(GL2Draw)
        draw.texture_loader = loader
        draw.kill_textures()

    assert loader.ready_one_texture() is False
    assert not texture.loaded


def test_ready_one_texture_orders_smallest_transfer_first(loader, mocker):
    """Upload steps pick the cheapest GPU transfer first across compressed, plain, and mipmapped textures."""

    order = []

    def make_pending(name, width, height, mipmap=False, compressed_bytes=None):
        tex = Texture((width, height), loader)
        if compressed_bytes is not None:
            image = renpy.display.im.CompressedImage(
                width, height, 145, b"\0" * compressed_bytes, ((0, compressed_bytes),), False)
            tex.from_compressed(image, {"mipmap": False})
        else:
            tex.from_surface(renpy.display.pgrender.surface((width, height), True), {"mipmap": mipmap})

        def fake_load(partial=False):
            order.append(name)
            tex.loaded = True

        mocker.patch.object(tex, "load", side_effect=fake_load)
        return tex

    large = make_pending("large", 512, 512, mipmap=True)
    compressed = make_pending("compressed", 256, 256, compressed_bytes=65536)
    small = make_pending("small", 64, 64)
    medium = make_pending("medium", 256, 256)

    while loader.ready_one_texture():
        pass

    assert order == ["small", "compressed", "medium", "large"]
    assert all(t.loaded for t in (large, compressed, small, medium))


def test_texture_loader_init_es32_hdr_and_anisotropy_guards():
    """Core ES 3.2 without color-buffer float extension must not claim hdr_targets or query anisotropy."""
    from types import SimpleNamespace

    draw = GL2Draw.__new__(GL2Draw)
    draw.gles = True
    draw.gl_extensions = set()
    draw.info = {"gpu_driver_version": "OpenGL ES 3.2"}
    draw.shader_cache = SimpleNamespace(get=lambda *a: None)
    loader = TextureLoader(draw)

    loader.init()

    assert loader.hdr_targets is False
    assert loader.srgb_textures is True
    assert loader.max_anisotropy == 1.0
    assert loader.max_samples == 0

    draw.gl_extensions = {"GL_EXT_color_buffer_half_float"}
    loader.init()
    assert loader.hdr_targets is True


def test_recyclable_rtt_reuse_and_pending_free_bytes(loader):
    """Recyclable RTTs reuse O(1) buckets and keep pending_free_bytes accurate."""
    storage = ("rgba", 256, 256, 0)
    rtt = make_loaded_texture(loader, 11)
    rtt.storage = storage
    del rtt

    assert loader.free_list == []
    assert loader.pending_free_bytes > 0
    diag = loader.get_diagnostics()
    assert diag["pending_free_bytes"] == loader.pending_free_bytes
    assert diag["pending_free_textures"] == 1

    assert loader.take_freed(storage) == 11
    assert loader.pending_free_bytes == 0
    assert loader.take_freed(storage) == 0


@pytest.mark.parametrize("storage", [("hdr", 10, 10, 0), ("depth", 10, 10), ("srgb", 10, 10, 0)])
def test_render_target_reuses_only_matching_pooled_storage(loader, storage):
    """A same-frame target takes priority over matching storage from earlier frames."""
    size = rtt_storage_bytes(storage)
    loader.rtt_pool[storage] = [(7, size, 1)]
    loader.allocated.add(7)
    texture = make_loaded_texture(loader, 11)
    texture.storage = storage
    del texture

    assert loader.take_freed(("hdr", 10, 10, 1)) == 0
    assert loader.take_freed(storage) == 11
    assert loader.take_freed(storage) == 7
    assert loader.take_freed(storage) == 0
    assert loader.rtt_pool == {}
    # As with make_loaded_texture, the synthetic pool entry starts with zero bytes accounted.
    assert loader.rtt_pool_bytes == -size
    assert loader.pending_free_bytes == 0


def test_im_cleanout_does_not_drop_preloads_for_pending_free_bytes(mocker):
    """High pending_free_bytes must not poison preload_dropped by failing cleanout()."""
    cache = renpy.display.im.Cache()
    mocker.patch.object(cache, "get_total_size", return_value=100)
    mocker.patch.object(cache, "cache_limit", 1000)
    mocker.patch.object(
        renpy.display,
        "draw",
        mocker.Mock(texture_loader=mocker.Mock(pending_free_bytes=4000)),
        create=True,
    )
    assert cache.cleanout() is True


def test_ready_one_texture_defers_large_sync_upload_when_not_expensive(loader, mocker):
    """During non-expensive frames, >=256 KiP synchronous uploads are deferred while small ones proceed."""
    from types import SimpleNamespace

    mocker.patch.object(renpy.game, "interface", SimpleNamespace(tasks_expensive=False))

    large = Texture((512, 512), loader)
    large.from_surface(renpy.display.pgrender.surface((512, 512), True), {"mipmap": False})
    mocker.patch.object(large, "load")
    assert loader.ready_one_texture() is False
    large.load.assert_not_called()

    small = Texture((64, 64), loader)
    small.from_surface(renpy.display.pgrender.surface((64, 64), True), {"mipmap": False})
    mocker.patch.object(small, "load", side_effect=lambda partial=False: setattr(small, "loaded", True))
    assert loader.ready_one_texture() is True
    small.load.assert_called_once()


def test_msaa_cache_clears_on_new_context(loader):
    """Multi-slot MSAA FBO cache is cleared on context replacement."""
    loader.msaa_cache[(4, 0x8058, 1280, 720, True)] = (1, 2, 3)
    loader.new_context()
    assert len(loader.msaa_cache) == 0


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        pytest.param((4, 4, 0), 4 * 4 * 4, id="no-mipmaps"),
        pytest.param((4, 4, 1), (16 + 4) * 4, id="one-level"),
        pytest.param((4, 4, 1000), (16 + 4 + 1) * 4, id="full-chain"),
        pytest.param((8, 2, 1000), (16 + 4 + 2 + 1) * 4, id="elongated"),
        pytest.param((1, 1, 1000), 4, id="one-pixel"),
        pytest.param(("hdr", 8, 2, 1000), (16 + 4 + 2 + 1) * 8, id="rgba16f"),
        pytest.param(("depth", 8, 2), 16 * 4, id="depth24"),
        pytest.param(("srgb", 8, 2, 0), 16 * 4, id="srgb"),
    ],
)
def test_rtt_storage_bytes_counts_each_allocated_level(key, expected):
    """
    The render-to-texture pool is capped by the storage its textures use, so each mipmap level counts at its real
    size. An elongated texture keeps halving its longer side after the shorter one reaches 1, which a flat
    multiplier would undercount.
    """

    assert rtt_storage_bytes(key) == expected


def test_freed_render_target_waits_for_pool(loader):
    """
    A freed render-to-texture texture is kept for reuse rather than queued for deletion, so it stays allocated until
    cleanup pools or deletes it. With no context current, cleanup keeps it. A replaced context forgets it, as the
    old context's textures are gone and the number may be reused.
    """

    texture = make_loaded_texture(loader, 7)
    texture.rtt_pool_key = (10, 10, 0)
    del texture

    loader.cleanup()

    assert loader.free_list == []
    assert loader.rtt_free_list == [(7, (10, 10, 0), 10 * 10 * 4)]
    assert loader.allocated == {7}

    loader.new_context()

    assert loader.rtt_free_list == []


def test_texture_loader_quit_clears_rtt_pool_state(loader):
    """quit() resets RTT pool tracking alongside free lists and allocated size."""
    tex = make_loaded_texture(loader, 7)
    del tex
    loader.allocated.clear()  # Keep allocated empty so quit() skips GL calls without a context.
    loader.rtt_pool[(16, 16, 0)] = [(1, 16 * 16 * 4, 1)]
    loader.rtt_free_list.append((2, (8, 8, 0), 8 * 8 * 4))

    loader.quit()

    assert loader.rtt_pool == {}
    assert loader.rtt_free_list == []
    assert loader.rtt_pool_bytes == 0
    assert loader.get_texture_size() == (0, 0)


def test_cleanup_expire_pool_and_ready_one_texture(loader):
    """expire_pool=False keeps cleanup_count unchanged; ready_one_texture passes expire_pool=False."""
    loader.cleanup(expire_pool=False)
    assert loader.cleanup_count == 0

    loader.cleanup()
    assert loader.cleanup_count == 1

    calls = []

    class _RecordingLoader(TextureLoader):
        def cleanup(self, limit=0, flush=False, expire_pool=True):
            calls.append((limit, flush, expire_pool))

    rec_loader = _RecordingLoader(GL2Draw.__new__(GL2Draw))
    tex = make_loaded_texture(rec_loader, 9)
    del tex
    assert rec_loader.ready_one_texture() is False
    assert calls == [(renpy.config.texture_free_chunk_size, False, False)]


def test_ready_one_texture_uploads_urgent_texture_when_not_expensive(loader, mocker):
    """Urgent visible textures upload even when tasks_expensive=False and chunk_size=0, ahead of non-urgent."""
    from types import SimpleNamespace

    mocker.patch.object(renpy.game, "interface", SimpleNamespace(tasks_expensive=False))
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 0)

    non_urgent = Texture((512, 512), loader)
    non_urgent.from_surface(renpy.display.pgrender.surface((512, 512), True), {"mipmap": False})
    mocker.patch.object(non_urgent, "load")

    urgent = Texture((512, 512), loader)
    urgent.from_surface(renpy.display.pgrender.surface((512, 512), True), {"mipmap": False})
    urgent.urgent = True
    mocker.patch.object(urgent, "load", side_effect=lambda partial=False: setattr(urgent, "loaded", True))

    assert loader.ready_one_texture() is True
    urgent.load.assert_called_once()
    non_urgent.load.assert_not_called()

    assert loader.ready_one_texture() is False
    non_urgent.load.assert_not_called()


@pytest.mark.parametrize("elapsed, expected", [(0.001, ["s1", "s2", "worker"]), (0.003, ["s1"])])
def test_ready_one_texture_pumps_small_uploads_before_worker(loader, mocker, elapsed, expected):
    from concurrent.futures import Future
    from types import SimpleNamespace

    order = []
    mocker.patch.object(renpy, "linux", True)
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 0)
    module = renpy.gl2.gl2texture
    mocker.patch.object(module, "time", SimpleNamespace(perf_counter=lambda: elapsed if order else 0.0))
    worker = SimpleNamespace(submit=lambda tex: (order.append("worker"), Future())[1])
    mocker.patch.object(module, "_SurfaceUploadWorker", return_value=worker)

    for i in (1, 2):
        small = Texture((64, 64), loader)
        small.from_surface(renpy.display.pgrender.surface((64, 64), True), {"mipmap": False})
        mocker.patch.object(
            small, "load",
            side_effect=lambda partial=False, n=i, t=small: (order.append(f"s{n}"), setattr(t, "loaded", True)),
        )

    big = Texture((1024, 1024), loader)
    big.from_surface(renpy.display.pgrender.surface((1024, 1024), True), {"mipmap": False})
    mocker.patch.object(big, "load", side_effect=lambda partial=False: order.append("sync"))

    assert loader.ready_one_texture() is True
    assert order == expected


def test_upload_queue_reorders_without_retaining_or_rescanning_textures(loader, mocker):
    import gc
    import weakref

    queue = renpy.gl2.gl2texture._TextureUploadQueue()
    textures = [Texture((i, i), loader) for i in range(1, 10)]
    for tex in textures:
        mocker.spy(tex, "_upload_priority")
        queue.add(tex)
    queue.discard(textures[0])
    abandoned = Texture((1, 1), loader)
    queue.add(abandoned)
    ref = weakref.ref(abandoned)
    del abandoned
    gc.collect()
    assert ref() is None
    assert [queue.pop_next() for _ in range(8)] == textures[1:]
    assert queue.pop_next() is None
    assert all(tex._upload_priority.call_count == 1 for tex in textures)
