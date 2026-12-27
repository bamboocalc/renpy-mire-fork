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


def test_worker_threshold_uses_pixels_when_chunk_size_set(loader, mocker):
    """Setting texture_upload_chunk_size must not kick 1K/2K textures off the background upload worker."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    submitted = []
    synced = []
    mocker.patch.object(renpy, "linux", True)
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 8 * 1024 * 1024)
    worker = SimpleNamespace(submit=lambda tex: (submitted.append((tex.width, tex.height)), Future())[1])
    mocker.patch.object(renpy.gl2.gl2texture, "_SurfaceUploadWorker", return_value=worker)

    for size in ((256, 256), (1024, 1024), (2048, 2048)):
        tex = Texture(size, loader)
        tex.from_surface(renpy.display.pgrender.surface(size, True), {"mipmap": False})
        mocker.patch.object(
            tex, "load",
            side_effect=lambda partial=False, s=size, t=tex: (synced.append(s), setattr(t, "loaded", True)),
        )

    assert loader.ready_one_texture() is True
    assert synced == [(256, 256)]
    assert submitted == [(1024, 1024), (2048, 2048)]


def test_multi_item_upload_queue_fills_drains_and_cancels_urgent(loader, mocker):
    """Worker queue fills up to 4 in-flight, drains completed items together, and cancels unstarted demand loads."""
    from concurrent.futures import Future

    mocker.patch.object(renpy, "linux", True)
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 0)
    mocker.patch.object(renpy.display.im, "notify_upload_progress")

    futures = []

    class _FakeWorker:
        context_failed = False

        def submit(self, tex):
            f = Future()
            futures.append((tex, f))
            return f

        def has_oversized_pbos(self):
            return False

    mocker.patch.object(renpy.gl2.gl2texture, "_SurfaceUploadWorker", return_value=_FakeWorker())

    textures = []
    for i in range(6):
        tex = Texture((512, 512), loader)
        tex.from_surface(renpy.display.pgrender.surface((512, 512), True), {"mipmap": False})
        textures.append(tex)

    assert loader.ready_one_texture() is True
    assert len(futures) == 4
    diag = loader.get_diagnostics()
    assert diag["pending_textures"] == 6
    assert diag["pending_upload_bytes"] == 6 * 512 * 512 * 4

    # Calling ready_one_texture while none are done does not exceed the 4-item cap.
    assert loader.ready_one_texture() is False
    assert len(futures) == 4

    # Demand-loading the 4th queued (unstarted) texture cancels its future instead of blocking behind earlier ones.
    t_demand, f_demand = futures[3]
    loader.finish_upload(wait=True, target=t_demand)
    assert f_demand.cancelled()
    assert loader.get_diagnostics()["pending_textures"] == 5

    # Complete the first two futures (failed uploads recover back onto the queue and refill the 3 free slots).
    for _t, f in futures[:2]:
        f.set_result(False)
    assert loader.ready_one_texture() is True
    assert loader.upload_stats["background_uploads"] == 0
    assert len(futures) == 7
    assert loader.pending_upload_bytes() == 5 * 512 * 512 * 4


@pytest.mark.parametrize(
    ("expensive", "expected_steps"),
    [
        (False, 3),  # 2.5 ms budget during animation (steps at t=0, 1ms, 2ms -> stops at 3ms)
        (True, 6),   # 6.0 ms budget when idle (steps at t=0..5ms -> stops at 6ms)
    ],
)
def test_chunked_upload_respects_per_frame_time_budget(loader, mocker, expensive, expected_steps):
    """Cooperative chunked uploads run multiple steps inside ready_one_texture() up to the frame time budget."""
    from types import SimpleNamespace

    mocker.patch.object(renpy.game, "interface", SimpleNamespace(tasks_expensive=expensive))
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 1024)

    clock = {"now": 0.0}
    mocker.patch.object(renpy.gl2.gl2texture, "time", SimpleNamespace(perf_counter=lambda: clock["now"]))

    tex = Texture((64, 64), loader)
    tex.from_surface(renpy.display.pgrender.surface((64, 64), True), {"mipmap": False})
    steps = []

    def fake_load(partial=False):
        steps.append(len(steps))
        tex.uploading = True
        tex.upload_y += 1
        clock["now"] += 0.001

    mocker.patch.object(tex, "load", side_effect=fake_load)

    assert loader.ready_one_texture() is True
    assert len(steps) == expected_steps
    assert not tex.loaded


@pytest.mark.parametrize(
    ("gles", "major", "minor", "extensions", "expected"),
    [
        (True, 2, 0, set(), (False, False)),
        (True, 3, 0, set(), (True, True)),
        (True, 3, 2, set(), (True, True)),
        (False, 2, 1, set(), (False, False)),
        (False, 3, 2, set(), (False, True)),
        (False, 4, 2, set(), (True, True)),
        (False, 2, 1, {"GL_ARB_texture_storage", "GL_ARB_sync"}, (True, True)),
    ],
)
def test_es3_unlocks_texture_storage_and_sync(gles, major, minor, extensions, expected):
    """OpenGL ES 3.0+ enables glTexStorage2D and fence sync support without gating them off as desktop-only."""
    assert renpy.gl2.gl2texture._gl_storage_and_sync_support(gles, major, minor, extensions) == expected


@pytest.mark.parametrize(
    ("gles", "major", "minor", "extensions", "expected"),
    [
        (False, 2, 1, set(), False),
        (False, 2, 1, {"GL_ARB_texture_rg"}, True),
        (False, 3, 0, set(), True),
        (False, 4, 6, set(), True),
        (True, 2, 0, set(), False),
        (True, 2, 0, {"GL_ARB_texture_rg"}, False),
        (True, 3, 0, set(), True),
        (True, 3, 2, set(), True),
    ],
)
def test_rg8_support_versions(gles, major, minor, extensions, expected):
    """RG8 is enabled on Desktop GL 3.0+ (or ARB_texture_rg) and OpenGL ES 3.0+."""
    from types import SimpleNamespace

    assert renpy.gl2.gl2texture._gl_rg8_support(gles, major, minor, extensions) is expected

    draw = GL2Draw.__new__(GL2Draw)
    draw.gles = gles
    draw.gl_extensions = extensions
    draw.info = {"gpu_driver_version": f"{'OpenGL ES ' if gles else ''}{major}.{minor}"}
    draw.shader_cache = SimpleNamespace(get=lambda *a: None)
    loader = TextureLoader(draw)
    loader.init()
    assert loader.rg8_textures is expected


def test_pack_rg8_and_rg8image_round_trip():
    """pack_rg8 fuses validation and 2 B/px packing, handles pitched subsurfaces, and rejects non-RG pixels."""
    RG8Image = renpy.pygame.surface.RG8Image
    pack_rg8 = renpy.gl2.gl2texture.pack_rg8

    parent = renpy.pygame.Surface((7, 5), renpy.pygame.SRCALPHA, 32)
    parent.fill((11, 22, 255, 255))
    sub = parent.subsurface((1, 1, 5, 3))
    for y in range(3):
        for x in range(5):
            sub.set_at((x, y), (x * 40, y * 70, 0, 255))

    packed = pack_rg8(sub)
    assert isinstance(packed, RG8Image)
    assert packed.get_size() == (5, 3)
    assert packed.opaque is True
    assert len(memoryview(packed)) == 5 * 3 * 2
    assert packed.__sizeof__() == 5 * 3 * 2

    expected_rg = bytes(v for y in range(3) for x in range(5) for v in (x * 40, y * 70))
    assert bytes(memoryview(packed)) == expected_rg

    expanded = packed.to_surface()
    assert expanded.opaque is True
    assert expanded.get_size() == (5, 3)
    assert [tuple(expanded.get_at((x, y))) for y in range(3) for x in range(5)] == [
        (x * 40, y * 70, 0, 255) for y in range(3) for x in range(5)
    ]

    # Sample-row rejection (first row) and full-scan rejection (interior row with bad blue or alpha).
    for bx, by, bad in [(0, 0, (1, 2, 1, 255)), (2, 1, (1, 2, 0, 254)), (4, 2, (1, 2, 3, 255))]:
        bad_surf = sub.copy()
        bad_surf.set_at((bx, by), bad)
        assert pack_rg8(bad_surf) is None


def test_rg8_texture_pending_bytes_priority_and_worker_routing(loader, mocker):
    """RG8 textures report 2 B/px staging bytes and route cleanly to the background upload worker."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    RG8Image = renpy.pygame.surface.RG8Image
    rg8 = RG8Image((512, 512), bytes(512 * 512 * 2))
    rgba = renpy.display.pgrender.surface((512, 512), True)

    t_rg8 = Texture((512, 512), loader)
    t_rg8.from_rg8(rg8, {"mipmap": False})
    assert t_rg8.properties["rg8"] is True
    assert t_rg8.properties["premultiplied"] is True
    assert t_rg8._upload_priority()[2] == 512 * 512 * 2
    assert loader.pending_upload_bytes() == 512 * 512 * 2

    t_rgba = Texture((512, 512), loader)
    t_rgba.from_surface(rgba, {"mipmap": False})
    assert t_rgba._upload_priority()[2] == 512 * 512 * 4
    assert loader.pending_upload_bytes() == 512 * 512 * 6

    mocker.patch.object(renpy, "linux", True)
    mocker.patch.object(renpy.config, "texture_upload_chunk_size", 0)
    submitted = []
    worker = SimpleNamespace(
        context_failed=False,
        has_oversized_pbos=lambda: False,
        submit=lambda tex: (submitted.append(tex), Future())[1],
    )
    mocker.patch.object(renpy.gl2.gl2texture, "_SurfaceUploadWorker", return_value=worker)

    assert loader.ready_one_texture() is True
    assert submitted == [t_rg8, t_rgba]
    assert loader.pending_upload_bytes() == 512 * 512 * 6
    assert t_rg8.requeue() is True


def test_load_surface_rg8_fallback_when_unsupported_srgb_or_tiled():
    """RG8Image falls back to an RGBA Surface when GL_RG8 is unavailable, sRGB is requested, or tiling applies."""
    from types import SimpleNamespace

    RG8Image = renpy.pygame.surface.RG8Image
    rg8 = RG8Image((16, 16), bytes((12, 34)) * (16 * 16))
    draw = GL2Draw.__new__(GL2Draw)
    draw.gles = True
    draw.gl_extensions = set()
    draw.info = {"gpu_driver_version": "OpenGL ES 3.2"}
    draw.shader_cache = SimpleNamespace(get=lambda *a: None)
    loader = TextureLoader(draw)
    loader.max_texture_width = 64
    loader.max_texture_height = 64

    loader.init()
    tex = loader.load_surface(rg8, {"mipmap": False})
    assert isinstance(tex, Texture)
    assert tex.properties["rg8"] is True
    assert tex._upload_priority()[2] == 16 * 16 * 2
    assert loader.pending_upload_bytes() == 16 * 16 * 2

    loader.dequeue_textures()
    draw.info = {"gpu_driver_version": "OpenGL ES 2.0"}
    loader.init()
    fallback = loader.load_surface(rg8, {"mipmap": False, "rg8": True})
    assert isinstance(fallback, Texture)
    assert fallback.properties.get("rg8", False) is False
    assert fallback._upload_priority()[2] == 16 * 16 * 4
    assert loader.pending_upload_bytes() == 16 * 16 * 4

    loader.dequeue_textures()
    draw.info = {"gpu_driver_version": "OpenGL ES 3.2"}
    loader.init()
    srgb_fb = loader.load_surface(rg8, {"mipmap": False, "srgb": True, "premultiplied": True})
    assert srgb_fb.properties.get("rg8", False) is False
    assert srgb_fb._upload_priority()[2] == 16 * 16 * 4
    assert loader.pending_upload_bytes() == 16 * 16 * 4

    loader.max_texture_width = 8
    tiled = loader.load_surface(rg8, {"mipmap": False})
    assert isinstance(tiled, renpy.display.render.Render)


def test_premultiply_surface_matches_exact_rounding_and_isolates_subsurface():
    """premultiply_surface matches SDL_PremultiplyAlpha in-place and leaves parent pixels untouched."""
    premultiply_surface = renpy.gl2.gl2texture.premultiply_surface

    # Exhaustive 256x256 (r, a) grid inside a larger parent surface to test pitch isolation.
    parent = renpy.pygame.Surface((260, 260), renpy.pygame.SRCALPHA, 32)
    parent.fill((9, 8, 7, 128))
    sub = parent.subsurface((2, 2, 256, 256))
    buf = bytearray(256 * 256 * 4)
    for a in range(256):
        for r in range(256):
            i = (a * 256 + r) * 4
            buf[i] = r
            buf[i + 1] = r
            buf[i + 2] = 255 - r
            buf[i + 3] = a
    mv = sub.get_buffer()
    pitch = sub.get_pitch()
    for y in range(256):
        mv[y * pitch : y * pitch + 256 * 4] = buf[y * 1024 : (y + 1) * 1024]
    mv.release()

    assert premultiply_surface(sub) is True

    # Verify parent border pixels are untouched.
    assert tuple(parent.get_at((0, 0))) == (9, 8, 7, 128)
    assert tuple(parent.get_at((259, 259))) == (9, 8, 7, 128)

    # Check premultiplied alpha stays exact at endpoints and within 1 LSB everywhere.
    mv = sub.get_buffer()
    max_diff_round = 0
    max_diff_floor = 0
    diff_round = 0
    diff_floor = 0
    for a in range(256):
        row = bytes(mv[a * pitch : a * pitch + 256 * 4])
        for r in range(256):
            got_r, got_g, got_b, got_a = row[r * 4 : r * 4 + 4]
            assert got_a == a
            assert got_r == got_g
            if a == 0:
                assert got_r == 0 and got_b == 0
            elif a == 255:
                assert got_r == r and got_b == 255 - r
            er = (r * a + 127) // 255
            ef = (r * a) // 255
            if got_r != er:
                diff_round += 1
                max_diff_round = max(max_diff_round, abs(got_r - er))
            if got_r != ef:
                diff_floor += 1
                max_diff_floor = max(max_diff_floor, abs(got_r - ef))
    mv.release()
    assert diff_round == 0
    assert max_diff_round == 0

    # Zero-sized surface returns True safely.
    assert premultiply_surface(renpy.pygame.Surface((0, 0), renpy.pygame.SRCALPHA, 32)) is True


def _make_static_mesh3(points=64, triangles=32, tracked=True):
    from renpy.gl2.gl2mesh import SOLID_LAYOUT
    from renpy.gl2.gl2mesh3 import Mesh3

    mesh = Mesh3(SOLID_LAYOUT, points, triangles)
    mesh.set_geometry_data([0.0] * (points * 3))
    mesh.set_triangle_data([0, 1, 2] * triangles)
    if not tracked:
        mesh.point_version = 0
        mesh.triangle_version = 0
    return mesh


def test_mesh3_preupload_eligibility_and_commit_guards():
    """Static Mesh3 pre-upload validates size, version==1, generation, and never overwrites live buffers."""
    from renpy.gl2.gl2statecache import GLStateCache

    cache = GLStateCache()
    gen = 0

    small = _make_static_mesh3(points=16, triangles=8)
    assert small.can_preupload(gen) is False

    untracked = _make_static_mesh3(points=64, triangles=32, tracked=False)
    assert untracked.can_preupload(gen) is False

    mesh = _make_static_mesh3(points=64, triangles=32)
    assert mesh.can_preupload(gen) is True

    # Stale generation rejected.
    assert mesh.commit_preuploaded_buffers(cache, gen + 1, 10, 768, 0, 0, 11, 384, 64, 32) is False
    # Changed point count rejected.
    assert mesh.commit_preuploaded_buffers(cache, gen, 10, 768, 0, 0, 11, 384, 63, 32) is False
    # Valid commit succeeds and marks mesh no longer needing pre-upload.
    assert mesh.commit_preuploaded_buffers(cache, gen, 10, 768, 0, 0, 11, 384, 64, 32) is True
    assert mesh.can_preupload(gen) is False
    # Refuses to overwrite existing buffers in the same generation.
    assert mesh.commit_preuploaded_buffers(cache, gen, 20, 768, 0, 0, 21, 384, 64, 32) is False


def test_queue_mesh_submits_to_worker_and_drains_cleanly(mocker, monkeypatch):
    """Queued static meshes route to the upload worker and honor RENPY_GL_PREUPLOAD_MESHES=0."""
    from concurrent.futures import Future

    from renpy.gl2.gl2statecache import GLStateCache

    draw = GL2Draw.__new__(GL2Draw)
    draw.gles = False
    draw.state_cache = GLStateCache()
    loader = TextureLoader(draw)
    gen = 0

    mesh = _make_static_mesh3(points=64, triangles=32)
    mocker.patch.object(renpy, "linux", True)
    monkeypatch.delenv("RENPY_GL_PREUPLOAD_MESHES", raising=False)

    submitted = []

    class _FakeWorker:
        context_failed = False

        def submit_mesh(self, job, ldr):
            f = Future()
            submitted.append((job, f))
            return f

        def has_oversized_pbos(self):
            return False

    mocker.patch.object(renpy.gl2.gl2texture, "_SurfaceUploadWorker", return_value=_FakeWorker())

    assert loader.queue_mesh(mesh) is True
    assert loader.queue_mesh(mesh) is False  # Deduplicated.
    assert loader.ready_one_texture() is True
    assert len(submitted) == 1

    job, fut = submitted[0]
    job.vbo, job.vbo_size = 101, 64 * 12
    job.ibo, job.ibo_size = 102, 32 * 12
    job.points, job.triangles = 64, 32
    job.ok = True
    fut.set_result(True)

    assert loader.drain_mesh_uploads() is True
    assert mesh.can_preupload(gen) is False

    # Disabled via env var.
    monkeypatch.setenv("RENPY_GL_PREUPLOAD_MESHES", "0")
    mesh2 = _make_static_mesh3(points=64, triangles=32)
    assert loader.queue_mesh(mesh2) is False


def test_rtt_pool_retention_constant_and_budget():
    """RTT pool retention is 60 cleanups and keeps room for 4K HDR+depth pairs within the 4-screen budget."""
    draw = GL2Draw.__new__(GL2Draw)
    draw.drawable_size = (3840, 2160)
    loader = TextureLoader(draw)

    assert renpy.gl2.gl2texture.RTT_POOL_FRAMES_RETENTION == 60
    hdr_4k = rtt_storage_bytes(("hdr", 4224, 2376, 0))
    depth_4k = rtt_storage_bytes(("depth", 4224, 2376))
    assert hdr_4k + depth_4k <= loader.rtt_pool_limit()
    assert hdr_4k + depth_4k == 4224 * 2376 * 12

    # Without a GL context, cleanup preserves pooled entries and records flush_pending on flush=True.
    loader.rtt_pool[("hdr", 100, 100, 0)] = [(1, 80000, 1)]
    loader.allocated.add(1)
    loader.cleanup(expire_pool=True)
    assert ("hdr", 100, 100, 0) in loader.rtt_pool
    loader.cleanup(flush=True)
    assert ("hdr", 100, 100, 0) in loader.rtt_pool
    loader.new_context()
    assert loader.rtt_pool == {}
