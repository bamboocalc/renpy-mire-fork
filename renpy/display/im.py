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

# This file contains the new image code, which includes provisions for
# size-based caching and constructing images from operations (like
# cropping and scaling).


from typing import Any, BinaryIO, Literal

import math
import struct
import zipfile
import threading
import time
import io
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait

import renpy

type Surface = renpy.pygame.Surface


# This is an entry in the image cache.
class CacheEntry:
    hdr_texture_size = None

    def __init__(self, what: "ImageBase", surf: Surface, bounds: tuple[int, int, int, int]):
        # The object that is being cached (which needs to be
        # hashable and comparable).
        self.what = what

        # The pygame surface corresponding to the cached object. This may be
        # None if we've tossed the surface.
        self.surf: Surface | None = surf

        # The sizes of surf.
        self.width, self.height = surf.get_size()

        # The texture corresponding to the visible area of the cached object.
        # This may be None if no texture has been loaded.
        self.texture: Any | None = None

        # The bounds of the texture within the width and height.
        self.bounds = bounds

        # The time when this cache entry was last used.
        self.time = 0

        # The bytes of GPU-ready pixel/block data, or None for a surface.
        self.compressed_size: int | None = getattr(surf, "compressed_size", None)
        draw = renpy.display.draw
        self.rg8_image: Any | None = None
        if isinstance(surf, renpy.pygame.surface.RG8Image):
            if (
                isinstance(what, UnoptimizedTexture)
                and not what.srgb
                and bounds == (0, 0, self.width, self.height)
                and renpy.gl2.gl2texture.supports_rg8(draw)
            ):
                self.rg8_image = surf
                self.rg8 = True
            else:
                self.rg8 = False
        elif (
            isinstance(what, UnoptimizedTexture)
            and not what.srgb
            and isinstance(surf, renpy.pygame.Surface)
            and surf.opaque
            and bounds == (0, 0, self.width, self.height)
            and renpy.gl2.gl2texture.supports_rg8(draw)
        ):
            self.rg8_image = renpy.gl2.gl2texture.pack_rg8(surf)
            self.rg8 = self.rg8_image is not None
        else:
            self.rg8 = False
        if isinstance(surf, HDRImage):
            mipmap = what.mipmap
            if mipmap is None:
                mipmap = renpy.config.mipmap
            if mipmap == "auto":
                mipmap = getattr(renpy.display.draw, "auto_mipmap", False)
            self.hdr_texture_size = surf.get_texture_size(mipmap)

    def size(self) -> int:
        if self.hdr_texture_size is not None:
            return (self.hdr_texture_size + (self.compressed_size if renpy.config.cache_surfaces else 0)) // 4
        if self.compressed_size is not None:
            # The cache counts four-byte pixels.
            return self.compressed_size * (2 if renpy.config.cache_surfaces else 1) // 4

        if renpy.config.cache_surfaces:
            multiplier = 2.34  # 1 for the texture, 1 for the surface, .34 for mipmaps.
        else:
            multiplier = 1.34  # 1 for the texture, .34 for mipmaps.

        if self.rg8:
            multiplier -= 0.67  # Half the GPU texture and mipmaps. Any cached surface remains RGBA.
        return int(self.bounds[2] * self.bounds[3] * multiplier)


# This is the singleton image cache.
class Cache:
    # Cap decoded surface bytes waiting on GPU upload so fast decoders don't exhaust unified RAM.
    upload_backpressure_bytes = 256 * 1024 * 1024

    def __init__(self):
        # The current arbitrary time. (Increments by one for each
        # interaction.)
        self.time = 0

        # A map from Image object to CacheEntry.
        self.cache: dict[ImageBase, CacheEntry] = {}

        # The size of all entries in the cache, in pixels.
        self.cache_size: int = 0
        self.diagnostics = { "hits": 0, "decodes": 0, "evictions": 0, "decode_seconds": 0.0 }

        # A list of Image objects that we want to preload.
        self.preloads: list[ImageBase] = []
        self._preload_order_dirty = True

        # False if this is not the first preload in this tick.
        self.first_preload_in_tick = True

        # A lock that must be held when updating the cache.
        self.lock = threading.Condition()

        # Images some thread is decoding, mapped to an event that is set when that decode finishes.
        self.loading: dict[ImageBase, threading.Event] = {}

        # A lock that must be held to notify the preload thread.
        self.preload_lock = threading.Condition()
        self.preload_generation = 0
        self.preload_completed = 0

        # Signaled when GPU uploads drain, shutdown starts, or the cache clears/ticks.
        self.upload_condition = threading.Condition()

        # Is the preload_thread alive?
        self.keep_preloading = True

        # Images that we tried, and failed, to preload.
        self.preload_blacklist: set[ImageBase] = set()

        # Images dropped from preloading this tick because the cache was full.
        self.preload_dropped: set[ImageBase] = set()

        # Images used by a model on the screen this tick. These are loaded and kept even if the cache is full.
        self.shown: set[ImageBase] = set()

        # Incremented on full cache clear so in-flight decodes from before a reset aren't inserted.
        self.clear_generation: int = 0

        # The size of the cache, in pixels.
        self.cache_limit = 0

        # True if we're in a preload pass, but outside of the preload thread. The code that calls the
        # preload pass is responsible for setting this to True and False.
        self.in_preload_pass: bool = False

        # The preload thread.
        if not renpy.emscripten:
            self.preload_thread = threading.Thread(target=self.preload_thread_main, name="preloader")
            self.preload_thread.daemon = True
            self.preload_thread.start()
        else:
            self.preload_thread = None

        # Thread pool for parallel image decoding
        self.decode_pool: ThreadPoolExecutor | None = None
        self.decode_pool_workers: int = 0

        # Have we been added this tick?
        self.added: set[ImageBase] = set()

        # A list of (time, filename, preload) tuples. This is updated when
        # config.developer is True and an image is loaded. Preload is a
        # flag that is true if the image was loaded from the preload
        # thread. The log is limited to 100 entries, and the newest entry
        # is first.
        #
        # This is only updated when config.developer is True.
        self.load_log: list[tuple[float, str, bool]] = []

    def done(self) -> bool:
        """
        Returns true when requested preload passes and queued GPU uploads have finished.
        """

        with self.preload_lock:
            if self.preloads or self.preload_generation != self.preload_completed:
                return False

        loader = getattr(renpy.display.draw, "texture_loader", None)
        return not isinstance(loader, renpy.gl2.gl2texture.TextureLoader) or not loader.get_diagnostics()["pending_textures"]

    def get_total_size(self) -> int:
        """
        Returns the total size of the surfaces and textures that make up the
        cache, in pixels.
        """

        return self.cache_size

    def get_current_size(self, generations: int) -> int:
        """
        Returns the size of the most recent `generation` generations of
        the cache. (1 is the current, 2 is the current and one before).
        """

        start = self.time - generations

        with self.lock:
            rv = sum(i.size() for i in self.cache.values() if i.time > start)

        return rv

    def get_diagnostics(self) -> dict:
        """Snapshots cache accounting and residency; timings require debug_image_cache."""

        with self.lock:
            entries = [
                { "files": list(ce.what.predict_files()), "bytes": ce.size() * 4,
                  "current": ce.time == self.time, "texture_created": ce.texture is not None,
                  "gpu_loaded": getattr(ce.texture, "loaded", None) }
                for ce in self.cache.values()
            ]
            return dict(self.diagnostics, cache_bytes=self.cache_size * 4, limit_bytes=self.cache_limit * 4,
                current_bytes=sum(e["bytes"] for e in entries if e["current"]), entries=entries,
                pending_decodes=len(self.loading), queued_images=len(self.preloads))

    def init(self):
        """
        Updates the cache object to make use of settings that might be provided
        by the game-maker.
        """

        if renpy.config.image_cache_size is not None:
            self.cache_limit = (
                2 * renpy.config.image_cache_size * renpy.config.screen_width * renpy.config.screen_height
            )
        else:
            self.cache_limit = int(renpy.config.image_cache_size_mb * 1024 * 1024 // 4)

    def quit(self):
        """
        Stops the preload thread and empties the cache. This is safe to call when
        no renderer was ever created, as happens when Ren'Py exits before the
        display is initialized.
        """

        if self.preload_thread and self.preload_thread.is_alive():
            with self.preload_lock:
                self.keep_preloading = False
                self.preload_lock.notify()
            self.notify_upload_progress()

            self.preload_thread.join()

        with self.lock:
            pool = self.decode_pool
            self.decode_pool = None
            self.decode_pool_workers = 0

        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

        self.clear()

    # Clears out the cache.
    def clear(self):
        with self.lock:
            self.clear_generation += 1

            for ce in list(self.cache.values()):
                self.kill(ce)

            self.preloads.clear()

            self.cache.clear()
            self.cache_size = 0

            self.first_preload_in_tick = True

            self.added.clear()
            self.preload_dropped.clear()
        self.notify_upload_progress()

    def clear_variable_size(self):
        """
        Clears out cache entries that are variable size.
        """

        with self.lock:
            for ce in list(self.cache.values()):
                if not ce.what.const_size:
                    self.kill(ce)

    def get_renders(self) -> list["renpy.display.render.Render"]:
        """
        Get a list of Renders in the image cache, where ce.texture is a Render.
        """

        Render = renpy.display.render.Render

        with self.lock:
            return [ce.texture for ce in self.cache.values() if isinstance(ce.texture, Render)]

    # Increments time, and clears the list of images to be
    # preloaded.
    def tick(self):
        with self.lock:
            self.time += 1
            self.preloads.clear()
            self.first_preload_in_tick = True
            self.added.clear()
            self.preload_dropped.clear()
            self.shown.clear()
        self.notify_upload_progress()

        if renpy.config.debug_image_cache:
            renpy.display.ic_log.write("----")
            filename, line = renpy.exports.get_filename_line()
            renpy.display.ic_log.write("%s %d", filename, line)

    def end_tick(self):
        with self.lock:
            self.preloads.clear()
            self.added.clear()

    @staticmethod
    def _make_render(ce: "CacheEntry") -> "renpy.display.render.Render":
        bounds = ce.bounds[:2]

        oversample = ce.what.get_oversample() or 0.001

        if oversample != 1:
            inv_oversample = 1.0 / oversample

            rv = renpy.display.render.Render(ce.width * inv_oversample, ce.height * inv_oversample)
            rv.forward = renpy.display.matrix.Matrix2D(oversample, 0, 0, oversample)
            rv.reverse = renpy.display.matrix.Matrix2D(inv_oversample, 0, 0, inv_oversample)

            bounds = tuple(round(el / oversample) for el in bounds)
        else:
            rv = renpy.display.render.Render(ce.width, ce.height)

        rv.blit(ce.texture, bounds)

        if ce.what.pixel_perfect:
            rv.add_property("pixel_perfect", True)

        if ce.bounds == (0, 0, ce.width, ce.height):
            rv.cached_texture = ce.texture

        return rv

    # This returns the pygame surface corresponding to the provided
    # image. It also takes care of updating the age of images in the
    # cache to be current, and maintaining the size of the current
    # generation of images.
    def get(self, image: "ImageBase", predict: bool = False, texture: bool = False, render: bool = False) -> Any:
        if not isinstance(image, ImageBase) or not image.cache:
            return self._get(image, predict, texture, render)

        while True:
            ce = self.cache.get(image)

            # A surface alone may belong to a decode another thread is still uploading and clearing.
            if ce is not None and (texture or render) and ce.texture is not None:
                return self._get(image, predict, texture, render)

            with self.lock:
                loading = self.loading.get(image)

                if loading is None:
                    loading = self.loading[image] = threading.Event()
                    break

            # Another thread is decoding this image, so use its result instead of decoding it again.
            loading.wait()

        try:
            return self._get(image, predict, texture, render)
        finally:
            with self.lock:
                del self.loading[image]

            loading.set()

    def get_textures(self, images: list[Any]):
        """
        Decodes the uncached images among `images` in parallel on the decode pool, and uploads each texture as it
        finishes (including already-cached unloaded textures), so a render waits for the slowest one instead of their sum.
        """

        missing = []
        pending = []

        with self.lock:
            for image in dict.fromkeys(images):
                if not isinstance(image, ImageBase):
                    continue
                ce = self.cache.get(image)
                if ce is None or ce.texture is None:
                    missing.append(image)
                elif not self._texture_loaded(ce.texture):
                    pending.append(ce.texture)

        if missing:
            pool = self.get_decode_pool()

            if pool is not None and len(missing) >= 2:
                futures = {pool.submit(self.preload_texture, i): i for i in missing}
                for future in as_completed(futures):
                    try:
                        future.result()
                    except renpy.game.CONTROL_EXCEPTIONS:
                        raise
                    except Exception:
                        # The render loads the image again on this thread, which reports the error.
                        continue

                    ce = self.cache.get(futures[future])
                    if ce is not None and ce.texture is not None:
                        self._ready_texture(ce.texture)
            else:
                for image in missing:
                    try:
                        self.preload_texture(image)
                    except renpy.game.CONTROL_EXCEPTIONS:
                        raise
                    except Exception:
                        pass
                    else:
                        ce = self.cache.get(image)
                        if ce is not None and ce.texture is not None:
                            self._ready_texture(ce.texture)

        for texture in pending:
            self._ready_texture(texture)

    def _ready_texture(self, texture):
        """Finishes demanded textures without draining unrelated prediction uploads."""

        if isinstance(texture, renpy.gl2.gl2model.GL2Model):
            texture.load()
        elif isinstance(texture, renpy.display.render.Render):
            for child, _x, _y, _focus, _main in texture.children:
                self._ready_texture(child)

    @classmethod
    def _texture_loaded(cls, texture) -> bool:
        """Returns True once every GPU texture inside `texture` has finished uploading."""

        if isinstance(texture, renpy.gl2.gl2texture.GLTexture):
            return bool(texture.loaded)
        if isinstance(texture, renpy.gl2.gl2model.GL2Model):
            for i in range(4):
                child = texture.get_texture(i)
                if child is not None and not cls._texture_loaded(child):
                    return False
            if texture.uniforms:
                for value in texture.uniforms.values():
                    if isinstance(value, renpy.gl2.gl2texture.GLTexture) and not value.loaded:
                        return False
            return True
        if isinstance(texture, renpy.display.render.Render):
            return all(cls._texture_loaded(child) for child, _x, _y, _focus, _main in texture.children)
        return True

    @classmethod
    def _requeue_unloaded(cls, texture) -> bool:
        """Re-adds any unloaded GLTexture inside `texture` to its TextureLoader upload queue."""

        queued = False
        if isinstance(texture, renpy.gl2.gl2texture.GLTexture):
            return texture.requeue()
        if isinstance(texture, renpy.gl2.gl2model.GL2Model):
            for i in range(4):
                child = texture.get_texture(i)
                if child is not None:
                    queued |= cls._requeue_unloaded(child)
            if texture.uniforms:
                for value in texture.uniforms.values():
                    if isinstance(value, renpy.gl2.gl2texture.GLTexture):
                        queued |= value.requeue()
            return queued
        if isinstance(texture, renpy.display.render.Render):
            for child, _x, _y, _focus, _main in texture.children:
                queued |= cls._requeue_unloaded(child)
        return queued

    def requeue_unloaded_textures(self):
        """Re-enqueues kept unloaded textures after a non-reset resize empties the upload queue."""

        queued = False
        with self.lock:
            for ce in self.cache.values():
                if ce.texture is not None and not self._texture_loaded(ce.texture):
                    queued |= self._requeue_unloaded(ce.texture)
        if queued:
            wake_texture_upload()

    @classmethod
    def _mark_urgent(cls, texture):
        """Marks any unloaded GLTexture inside `texture` as urgently needed by a visible render."""

        if isinstance(texture, renpy.gl2.gl2texture.GLTexture):
            if not texture.loaded:
                texture.urgent = True
            return
        if isinstance(texture, renpy.gl2.gl2model.GL2Model):
            for i in range(4):
                child = texture.get_texture(i)
                if child is not None:
                    cls._mark_urgent(child)
            if texture.uniforms:
                for value in texture.uniforms.values():
                    if isinstance(value, renpy.gl2.gl2texture.GLTexture):
                        cls._mark_urgent(value)
            return
        if isinstance(texture, renpy.display.render.Render):
            for child, _x, _y, _focus, _main in texture.children:
                cls._mark_urgent(child)

    def texture_ready(self, image: Any) -> bool:
        """
        Returns True when `image` can be bound without blocking on a decode or GPU upload.
        Uncacheable or failed images return True so callers fall back to demand load. This marks the
        image as shown, so it is not evicted this tick, and preload_image queues it again if it was dropped.
        """

        if not isinstance(image, ImageBase) or not image.cache:
            return True

        # Web has no background preload thread, so late renders outside a prediction pass must demand-load.
        if renpy.emscripten and not self.in_preload_pass:
            return True

        with self.lock:
            # This also keeps a worker from evicting a ready texture before the caller draws it.
            if image not in self.shown and image in self.added:
                self._preload_order_dirty = True
            self.shown.add(image)

            ce = self.cache.get(image)
            if ce is not None and ce.texture is not None:
                if self._texture_loaded(ce.texture):
                    return True
                self._mark_urgent(ce.texture)
                return False

            if image in self.preload_blacklist:
                return True

            if image in self.preload_dropped:
                self.preload_dropped.discard(image)
                self.added.discard(image)

            return False

    def _get(self, image: "ImageBase", predict: bool = False, texture: bool = False, render: bool = False) -> Any:
        if render:
            texture = True

        optimize_bounds = renpy.config.optimize_texture_bounds and image.optimize_bounds

        if not isinstance(image, ImageBase):
            raise Exception(f"Expected an image of some sort, but got {image!r}.")

        # First try to grab the image out of the cache without locking it.
        ce = self.cache.get(image) if image.cache else None
        if ce is not None:
            ce.time = self.time

            if renpy.config.debug_image_cache and (ce.surf is not None or (texture and ce.texture is not None)):
                self.diagnostics["hits"] += 1

            if texture and (ce.texture is not None):
                if predict:
                    return None

                if render:
                    return self._make_render(ce)
                else:
                    return ce.texture

            if ce.surf is None:
                ce = None

        # Otherwise, we load the image ourselves.
        clear_gen = self.clear_generation
        loaded_here = False
        direct_texture = (
            texture
            and not renpy.config.cache_surfaces
            and not isinstance(renpy.display.draw, renpy.display.swdraw.SWDraw)
        )
        if ce is None:
            loaded_here = True
            started = time.perf_counter() if renpy.config.debug_image_cache else 0.0
            if direct_texture and "load" not in image.__dict__:
                if type(image).load in (Image.load, Data.load):
                    if not predict:
                        with renpy.game.ExceptionInfo(f"While loading {image!r}:"):
                            surf = image.load(copy=False)
                    else:
                        surf = image.load(copy=False)
                elif (
                    type(image).load is UnoptimizedTexture.load
                    and not image.srgb
                    and renpy.gl2.gl2texture.supports_rg8(renpy.display.draw)
                ):
                    if not predict:
                        with renpy.game.ExceptionInfo(f"While loading {image!r}:"):
                            surf = image.load(allow_rg8=True)
                    else:
                        surf = image.load(allow_rg8=True)
                else:
                    if not predict:
                        with renpy.game.ExceptionInfo(f"While loading {image!r}:"):
                            surf = image.load()
                    else:
                        surf = image.load()
            else:
                if not predict:
                    with renpy.game.ExceptionInfo(f"While loading {image!r}:"):
                        surf = image.load()
                else:
                    surf = image.load()

            if started:
                self.diagnostics["decodes"] += 1
                self.diagnostics["decode_seconds"] += time.perf_counter() - started

            w, h = size = surf.get_size()

            if optimize_bounds and isinstance(surf, renpy.pygame.Surface):
                bounds = tuple(surf.get_bounding_rect())
                bounds = expand_bounds(bounds, size, renpy.config.expand_texture_bounds)

                if (os := image.get_oversample()) > 1:
                    bounds = ensure_bounds_divide_evenly(bounds, os)

                w = bounds[2]
                h = bounds[3]
            else:
                bounds = (0, 0, w, h)

            ce = CacheEntry(image, surf, bounds)

            if image.cache:
                with self.lock:
                    if predict and self.clear_generation != clear_gen:
                        return None

                    if old_ce := self.cache.get(image):
                        self.cache_size -= old_ce.size()

                        # Reloading the surface of a texture-only entry keeps its texture.
                        ce.texture = old_ce.texture

                    self.cache[image] = ce
                    self.cache_size += ce.size()

            if image.cache and renpy.config.debug_image_cache:
                if predict:
                    cache_filled = self.get_total_size() / self.cache_limit
                    renpy.display.ic_log.write(f"Added {ce.what!r} ({cache_filled:.2%})")
                else:
                    renpy.display.ic_log.write(f"Total Miss {ce.what!r}")

            renpy.display.render.mutated_surface(ce.surf)

        # Move it into the current generation.
        ce.time = self.time

        # Load the texture.
        if texture:
            if ce.texture is None:
                if ce.rg8_image is not None:
                    texsurf = ce.rg8_image
                else:
                    texsurf = ce.surf
                    if isinstance(texsurf, renpy.pygame.surface.RG8Image):
                        texsurf = texsurf.to_surface()
                    if ce.bounds != (0, 0, ce.width, ce.height):
                        texsurf = texsurf.subsurface(ce.bounds)
                        renpy.display.render.mutated_surface(texsurf)

                properties = {}

                if not image.premultiply:
                    properties["premultiplied"] = True

                if image.srgb:
                    properties["srgb"] = True
                if ce.rg8:
                    properties["rg8"] = True

                if image.mipmap is not None:
                    properties["mipmap"] = image.mipmap

                if (
                    loaded_here
                    and not renpy.config.cache_surfaces
                    and image.premultiply
                    and not image.srgb
                    and isinstance(texsurf, renpy.pygame.Surface)
                    and not texsurf.opaque
                    and isinstance(renpy.display.draw, renpy.gl2.gl2draw.GL2Draw)
                    and renpy.gl2.gl2texture.premultiply_surface(texsurf)
                ):
                    properties["premultiplied"] = True

                ce.texture = renpy.display.draw.load_texture(texsurf, properties=properties)
                ce.rg8_image = None

                if predict and self.clear_generation != clear_gen:
                    self.kill(ce)
                    return None

                # This was loaded while predicting images for immediate use,
                # so get it onto the GPU.
                if not predict and renpy.display.draw is not None:
                    self._ready_texture(ce.texture)

                if predict:
                    if image in self.shown:
                        self._mark_urgent(ce.texture)
                    wake_texture_upload()

            if not predict:
                rv = ce.texture
            else:
                rv = None
        else:
            rv = ce.surf.to_surface() if isinstance(ce.surf, renpy.pygame.surface.RG8Image) else ce.surf

        if not renpy.config.cache_surfaces:
            if ce.surf is not None:
                renpy.display.draw.mutated_surface(ce.surf)

            ce.surf = None

        if texture and render and not predict:
            return self._make_render(ce)

        if image.cache and (ce.surf is None) and (ce.texture is None):
            self.kill(ce)

        return rv

    # This kills off a given cache entry.
    def kill(self, ce: CacheEntry):
        # Let the texture cache know we're not needed. Without a renderer, there
        # is no texture cache to tell.
        if ce.surf is not None and renpy.display.draw is not None:
            renpy.display.draw.mutated_surface(ce.surf)

        with self.lock:
            if self.cache.get(ce.what) is ce:
                del self.cache[ce.what]
                self.cache_size -= ce.size()
                self.added.discard(ce.what)
                if renpy.config.debug_image_cache:
                    self.diagnostics["evictions"] += 1

        if renpy.config.debug_image_cache:
            renpy.display.ic_log.write(f"Removed {ce.what!r}")

    def eviction_order(self, ce: CacheEntry) -> tuple[int, int]:
        """
        Returns a key that sorts the entries to be evicted first to the front. The first item is 0 for entries
        nothing has asked for since the last interaction, 1 for recent raw textures no render holds, 2 for other
        entries from the last interaction, and 3 for entries that must be kept.
        """

        if ce.what in self.shown:
            return 3, ce.time

        if ce.time < self.time - 1:
            return 0, ce.time

        if isinstance(ce.what, UnoptimizedTexture) and sys.getrefcount(ce.texture) <= 2:
            return 1, ce.time

        # Prediction may not have reached an entry from the last interaction that is still wanted.
        return (3 if ce.time == self.time else 2), ce.time

    def cleanout(self, raw: bool = False) -> bool:
        """
        Cleans out the cache, if it's gotten too large. Returns True
        if the cache is smaller than the size limit, or False if it's
        bigger and we don't want to continue preloading.

        `raw`
            If True, makes room to preload raw textures, without evicting entries that may still be wanted.
        """

        # Stopping short of the limit keeps each interaction from loading a raw texture only to evict another.
        limit = self.cache_limit - (self.cache_limit // 32 if raw else 0)

        # If we're within the limit, return.
        if self.get_total_size() <= limit:
            return True

        # If we're outside the cache limit, we need to go and start
        # killing off some of the entries until we're back inside it.

        with self.lock:
            cache_values = [(self.eviction_order(ce), ce) for ce in self.cache.values()]

        cache_values.sort(key=lambda a: a[0])

        # The size of the ordinary images. Raw textures reload without delaying a frame, so they can't use this share.
        image_size = sum(ce.size() for _, ce in cache_values if not isinstance(ce.what, UnoptimizedTexture))
        image_share = self.cache_limit // 16

        for (group, ce_time), ce in cache_values:
            if group == 3 or (raw and (group == 2 or ce_time == self.time)):
                # If we're bigger than the limit, and there's nothing
                # to remove, we should stop the preloading right away.
                return False

            if not isinstance(ce.what, UnoptimizedTexture):
                if image_size <= image_share:
                    continue

                image_size -= ce.size()

            # Otherwise, kill off the given cache entry.
            self.kill(ce)

            # If we're in the limit, we're done.
            if self.get_total_size() <= limit:
                return True

        return False

    def drop_preloads(self, raw: bool = False):
        """
        Drops queued images the cache has no room for, or only the raw textures if `raw` is True. Images that
        are being shown stay queued, and move to the front.
        """

        with self.lock:
            dropped = [
                i for i in self.preloads if i not in self.shown and (not raw or isinstance(i, UnoptimizedTexture))
            ]

            if renpy.config.debug_image_cache:
                for i in dropped:
                    renpy.display.ic_log.write(f"Overfull {i!r}")

            self.preload_dropped.update(dropped)
            self.preloads[:] = [i for i in self.preloads if i not in self.preload_dropped]
            self.preloads.sort(key=lambda i: i not in self.shown)

    def make_preload_room(self):
        """
        Evicts entries to make room for the queued images, and drops the ones that do not fit.
        """

        if not self.cleanout():
            self.drop_preloads()
        elif (
            self.get_total_size() > self.cache_limit - self.cache_limit // 32
            and any(isinstance(i, UnoptimizedTexture) for i in self.preloads)
            and not self.cleanout(raw=True)
        ):
            self.drop_preloads(raw=True)

    def flush_file(self, fn: str):
        """
        This flushes all cache entries that refer to `fn` from the cache.
        """

        to_flush = []

        with self.lock:
            values = list(self.cache.values())

        for ce in values:
            if fn in ce.what.predict_files():
                to_flush.append(ce)

        for ce in to_flush:
            self.kill(ce)

        if to_flush:
            renpy.display.render.free_memory()

    def preload_texture(self, im: "ImageBase"):
        """
        Preloads `im` into the cache, and loads the corresponding texture
        into the GPU.
        """

        self.get(im, predict=True, texture=True)

    def get_texture(self, im: "ImageBase"):
        """
        Gets `im` as a texture. Used when prediction is being used to load
        the actual image.
        """

        self.get(im, texture=True)

    # Called to report that a given image would like to be preloaded.
    def preload_image(self, im: "ImageBase"):
        if not isinstance(im, ImageBase):
            return

        requeued = False
        with self.lock:
            ce = self.cache.get(im, None)

            if ce and ce.texture is not None:
                ce.time = self.time
                in_cache = True
                if not self._texture_loaded(ce.texture):
                    requeued = self._requeue_unloaded(ce.texture)
            elif im in self.added:
                return
            else:
                self.added.add(im)
                if im in self.shown:
                    self._preload_order_dirty = True
                self.preloads.append(im)
                in_cache = False

        if requeued:
            wake_texture_upload()

        if not in_cache:
            with self.preload_lock:
                self.preload_generation += 1
                self.preload_lock.notify()

        if in_cache and renpy.config.debug_image_cache:
            renpy.display.ic_log.write(f"Kept {im!r}")

    def start_prediction(self):
        """
        Called at the start of prediction, to ensure the thread runs
        at least once to clean out the cache.
        """

        with self.preload_lock:
            self.preload_generation += 1
            self.preload_lock.notify()

    def get_decode_pool(self) -> ThreadPoolExecutor | None:
        """
        Returns the thread pool for parallel image decoding.
        Creates it lazily if needed. Returns None if parallel decoding is disabled.
        """

        # Multithreading is not supported on Web
        if renpy.emscripten:
            return None

        if self.decode_pool is not None:
            return self.decode_pool

        with self.lock:
            if self.decode_pool is not None:
                return self.decode_pool

            num_threads = renpy.config.preload_threads

            # 0 means auto (use the CPU count minus 2, capped by config.preload_thread_autocap, and at least 1 thread).
            # An unknown CPU count is treated as 1.
            if num_threads == 0:
                num_threads = min(((os.cpu_count() or 1) - 2), renpy.config.preload_thread_autocap)
                num_threads = max(1, num_threads)

            # 1 means disabled
            if num_threads <= 1:
                return None

            self.decode_pool_workers = num_threads
            self.decode_pool = ThreadPoolExecutor(max_workers=num_threads, thread_name_prefix="preload_decode")

            return self.decode_pool

    def preload_thread_main(self):
        while True:
            with self.preload_lock:
                self.preload_lock.wait_for(
                    lambda: not self.keep_preloading or self.preload_generation != self.preload_completed)
                if not self.keep_preloading:
                    return

            renpy.asynctask.run_sync(self.preload_thread_pass())

    def preload_thread_pass(self):
        with self.preload_lock:
            generation = self.preload_generation

        try:
            renpy.gl2.assimp.preload()
            if renpy.emscripten:
                yield from renpy.display.predict.predict_sleep()

            pool = self.get_decode_pool()

            while self.preloads and self.keep_preloading:

                if pool is None:
                    self._preload_thread_pass_serial()  # Serial decoding
                else:
                    self._preload_thread_pass_parallel(pool)  # Parallel decoding

                if renpy.emscripten:
                    yield from renpy.display.predict.predict_sleep()

            self.cleanout()
            if renpy.emscripten:
                yield from renpy.display.predict.predict_sleep()
        finally:
            with self.preload_lock:
                self.preload_completed = generation
            wake_texture_upload()

    def _pop_preloads(self, count: int) -> list["ImageBase"]:
        """Pop up to `count` preloads: shown first, then FIFO so newly requested 3D textures aren't starved."""
        if count <= 0 or not self.preloads:
            return []
        if self._preload_order_dirty:
            self.preloads.sort(key=lambda i: i not in self.shown)
            self._preload_order_dirty = False
        batch = self.preloads[:count]
        del self.preloads[:count]
        return batch

    def notify_upload_progress(self):
        with self.upload_condition:
            self.upload_condition.notify_all()

    def _pending_upload_bytes(self) -> int:
        loader = getattr(renpy.display.draw, "texture_loader", None)
        fn = getattr(loader, "pending_upload_bytes", None)
        if callable(fn):
            val = fn()
            if isinstance(val, int):
                return val
        return 0

    def _wait_for_upload_room(self) -> bool:
        if (renpy.emscripten or threading.current_thread() is threading.main_thread()
                or self.upload_backpressure_bytes <= 0):
            return True

        while self.keep_preloading and self._pending_upload_bytes() >= self.upload_backpressure_bytes:
            with self.lock:
                if not self.preloads:
                    return False
            wake_texture_upload()
            with self.upload_condition:
                if self.keep_preloading and self._pending_upload_bytes() >= self.upload_backpressure_bytes:
                    self.upload_condition.wait(timeout=0.02)

        return self.keep_preloading

    def _preload_thread_pass_serial(self):
        """
        Serial preloading - processes images one at a time. If `deadline` is
        given, stops once time.perf_counter() passes it, leaving the rest of
        the queue for a later pass.
        """

        if not self._wait_for_upload_room():
            return

        self.make_preload_room()

        with self.lock:
            batch = self._pop_preloads(1)
            if not batch:
                return
            image = batch[0]

        try:
            if image not in self.preload_blacklist:
                try:
                    self.preload_texture(image)
                except Exception:
                    self.preload_blacklist.add(image)
        except Exception:
            pass

    def _preload_thread_pass_parallel(self, pool: ThreadPoolExecutor):
        """Parallel preloading - decodes multiple images concurrently."""

        futures = {}
        while self.keep_preloading:
            batch = None
            with self.lock:
                has_work = bool(self.preloads)
                slots = self.decode_pool_workers - len(futures)

            if not has_work and not futures:
                break

            if has_work and slots > 0:
                limit = 0 if renpy.emscripten else self.upload_backpressure_bytes
                pending = self._pending_upload_bytes() if limit > 0 else 0
                if limit > 0 and pending >= limit:
                    if not futures:
                        self._wait_for_upload_room()
                        continue
                else:
                    if limit > 0:
                        budget_inflight = max(1, (limit - pending + 32 * 1024 * 1024 - 1) // (32 * 1024 * 1024))
                        slots = min(slots, budget_inflight - len(futures))
                    if slots > 0:
                        self.make_preload_room()

                        with self.lock:
                            batch = self._pop_preloads(slots)

            if batch:
                for image in batch:
                    if image not in self.preload_blacklist:
                        futures[pool.submit(self.preload_texture, image)] = image

            if not futures:
                continue

            # Refill freed slots without waiting for the slowest image in a batch.
            completed, _pending = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                image = futures.pop(future)
                try:
                    future.result()
                except renpy.game.CONTROL_EXCEPTIONS:
                    raise
                except Exception:
                    self.preload_blacklist.add(image)

        for future in futures:
            future.cancel()

    def add_load_log(self, filename: str):
        if not renpy.config.developer:
            return

        current_thread = threading.current_thread()

        preload = (current_thread.name.startswith("preload_decode")) or (current_thread is self.preload_thread) or (self.in_preload_pass)

        self.load_log.insert(0, (time.time(), filename, preload))

        while len(self.load_log) > 100:
            self.load_log.pop()


def wake_texture_upload():
    """
    Called when a preload thread queues a texture, so an idle interaction draws a frame and runs the task that
    uploads it, instead of waiting for its next periodic redraw.
    """

    interface = renpy.display.interface

    if interface is None or threading.current_thread() is threading.main_thread():
        return

    interface.force_redraw = True

    try:
        renpy.pygame.event.post(interface.redraw_event)
    except Exception:
        pass


def notify_upload_progress():
    """Wakes preload threads waiting on decode-to-upload backpressure."""
    cache.notify_upload_progress()


# The cache object.
cache = Cache()


def free_memory():
    """
    Frees some memory.
    """

    cache.clear()


class ImageBase(renpy.display.displayable.Displayable):
    """
    This is the base class for all of the various kinds of images that
    we can possibly have.
    """

    __version__ = 1

    optimize_bounds = False

    oversample: int | None = None
    "How much to oversample the image by. None if not set."

    pixel_perfect = False
    obsolete = True

    obsolete_list: list[tuple[str, int, str]] = []
    mipmap: Literal["auto", True, False, None] = None

    # If the image failed to load, a placeholder used to report the error.
    fail = None

    # True if the size of the im does not depend on anything other than the image manipulator,
    # False otherwise.
    const_size = False

    # True if the image should be premultiplied, False otherwise.
    premultiply = True
    srgb = False
    texture_sampler = None

    def after_upgrade(self, version):
        if version < 1:
            self.cache = True

    def __init__(self, *args, **properties):
        flat_properties = tuple(j for i in properties.items() for j in i)

        self.rle = properties.pop("rle", None)
        self.cache = properties.pop("cache", True)
        self.optimize_bounds = properties.pop("optimize_bounds", True)
        self.oversample = properties.pop("oversample", None)
        self.mipmap = properties.pop("mipmap", None)
        self.premultiply = properties.pop("premultiply", True)
        self.srgb = properties.pop("srgb", False)
        self.texture_sampler = properties.pop("texture_sampler", None)

        if self.srgb and self.premultiply:
            raise ValueError("sRGB textures require premultiply=False.")

        if self.oversample is not None and self.oversample <= 0:
            raise Exception("Image's oversample parameter must be greater than 0.")

        properties.setdefault("style", "image")

        super().__init__(**properties)
        self.identity = (type(self).__name__,) + args + flat_properties

        if self.obsolete and renpy.game.context().init_phase:
            frame = sys._getframe()
            current_filename = frame.f_code.co_filename
            while frame.f_code.co_filename == current_filename and frame.f_back:
                frame = frame.f_back
            filename = frame.f_code.co_filename
            line = frame.f_lineno
            classname = type(self).__name__

            self.obsolete_list.append((filename, line, classname))

    def __hash__(self):
        return hash(self.identity)

    def __eq__(self, other):
        if not isinstance(other, ImageBase):
            return False

        return self.identity == other.identity

    def load(self) -> Surface:
        """
        This function is called by the image cache code to cause this
        image to be loaded. It's expected that children of this class
        would override this.
        """

        raise Exception("load method not implemented.")

    def render(self, w, h, st, at) -> "renpy.display.render.Render":
        try:
            d = self.get_oversampled_image()
            return cache.get(d, render=True)
        except Exception as e:
            if thread_local.raise_image_load_exceptions:
                raise

            self.fail = renpy.text.text.Text(str(e), style="_image_error")
            return self.fail.render(w, h, st, at)

    def get_placement(self):
        if self.fail is not None:
            return self.fail.get_placement()
        else:
            return super().get_placement()

    def predict_one(self):
        renpy.display.predict.image(self.get_oversampled_image())

    def predict_files(self) -> list[str]:
        """
        Returns a list of files that will be accessed when this image
        operation is performed.
        """

        return []

    def get_hash(self) -> int:
        """
        Returns a hash of the image that will change when the file on disk
        changes.
        """

        return 0

    def get_oversample(self) -> int:
        """
        Returns the oversample value for this image.
        """

        if self.oversample is None:
            return 1
        else:
            return self.oversample

    def get_oversampled_image(self) -> "ImageBase":
        """
        Returns another image that contains an image that is the oversampled version of this image.
        """

        return self


ignored_images: set[str] = set()
images_to_ignore: set[str] = set()


class ThreadLocal(threading.local):
    """
    Per-thread image state that engine code may change at runtime, as config
    variables must not be changed after the init phase.
    """

    raise_image_load_exceptions: bool
    """
    If true, ImageBase.render raises exceptions that occur while loading an
    image, rather than displaying them as text. This is initialized from
    :var:`config.raise_image_load_exceptions` at the end of the init phase,
    set to False when the player ignores an exception, and temporarily set
    to True while rendering focus masks.
    """

    def __init__(self):
        self.raise_image_load_exceptions = bool(renpy.config.raise_image_load_exceptions)


thread_local = ThreadLocal()


class Image(ImageBase):
    """
    This image manipulator loads an image from a file.
    """

    obsolete = False

    is_svg = False
    dpi = 96

    def __init__(self, filename: str, dpi: int = 96, **properties):
        """
        @param filename: The filename that the image will be loaded from.
        """

        if "@" in filename:
            base = filename.rpartition(".")[0]
            extras = base.rpartition("@")[2].partition("/")[0].split(",")

            for i in extras:
                try:
                    oversample = float(i)
                    properties.setdefault("oversample", oversample)
                except Exception:
                    raise Exception(f"Unknown image modifier {i!r} in {filename!r}.")

        super().__init__(filename, **properties)
        self.filename = filename
        self.dpi = dpi

        self.is_svg = filename.lower().endswith(".svg")
        self.pixel_perfect = self.is_svg

        self.const_size = not self.is_svg

    def get_oversampled_image(self):
        if renpy.config.automatic_oversampling is None:
            return self

        if self.is_svg or self.oversample is not None:
            return self

        if renpy.display.draw is None:
            return self

        draw_per_virt = renpy.display.draw.draw_per_virt  # type: ignore

        if draw_per_virt <= 1.0:
            return self

        max_oversample = 2 ** int(math.ceil(math.log2(draw_per_virt)))
        max_oversample = min(max_oversample, renpy.config.automatic_oversampling)

        base, _, ext = self.filename.rpartition(".")
        base, _, extras = base.partition("@")

        if extras:
            extras = "," + extras

        for i in range(max_oversample, 1, -1):
            filename = f"{base}@{i}{extras}.{ext}"

            if renpy.loader.loadable(filename, directory="images"):
                return Image(filename)

        return self

    def _repr_info(self):
        return repr(self.filename)

    def get_hash(self):
        return renpy.loader.get_hash(self.filename)

    def get_oversample(self):
        oversample = self.oversample or 1

        if self.is_svg:
            return oversample * renpy.display.draw.draw_per_virt  # type: ignore
        else:
            return oversample

    def load(self, unscaled=False, copy=True, *, allow_rg8=False):
        # Unscaled is no longer used. A copy of False skips the bordered copy, for images used only as textures.

        cache.add_load_log(self.filename)

        try:
            try:
                filelike = renpy.loader.load(self.filename, directory="images")
                filename = self.filename
                force_size = None
            except renpy.webloader.DownloadNeeded as e:
                renpy.webloader.enqueue(e.relpath, "image", self.filename)
                # temporary placeholder:
                filelike = open(os.path.join("_placeholders", e.relpath), "rb")
                filename = "use_png_format.png"
                force_size = e.size

            with filelike as f:
                surf = renpy.display.pgrender.load_image(f, filename, copy=copy, allow_rg8=allow_rg8 and not self.is_svg)

            if force_size is not None:
                if isinstance(surf, renpy.pygame.surface.RG8Image):
                    surf = surf.to_surface()
                # avoid size-related exceptions (e.g. Crop on a smaller placeholder)
                surf = renpy.display.pgrender.transform_scale(surf, force_size)

            if self.is_svg:
                width, height = surf.get_size()

                width = int(width * renpy.display.draw.draw_per_virt * self.dpi / 96)  # type: ignore
                height = int(height * renpy.display.draw.draw_per_virt * self.dpi / 96)  # type: ignore

                if filename != self.filename:
                    # This should only run for placeholder images.
                    surf = renpy.display.pgrender.transform_scale(surf, (width, height))

                else:
                    filelike = renpy.loader.load(self.filename, directory="images")

                    with filelike as f:
                        surf = renpy.display.pgrender.load_image(filelike, filename, size=(width, height), copy=copy)

            return surf

        except Exception as e:
            if renpy.config.missing_image_callback:
                im = renpy.config.missing_image_callback(self.filename)
                if im is None:
                    raise e

                return im.load()

            else:
                if self.filename not in ignored_images:
                    images_to_ignore.add(self.filename)
                    raise e
                else:
                    return Image("_missing_image.png").load()

    def predict_files(self):
        if renpy.loader.loadable(self.filename, directory="images"):
            return [self.filename]
        else:
            if renpy.config.missing_image_callback:
                im = renpy.config.missing_image_callback(self.filename)
                if im is not None:
                    return im.predict_files()

            return [self.filename]


class Data(ImageBase):
    """
    :doc: im_im

    This image manipulator loads an image from binary data.

    `data`
        A string of bytes, giving the compressed image data in a standard
        file format.

    `filename`
        A "filename" associated with the image. This is used to provide a
        hint to Ren'Py about the format of `data`. (It's not actually
        loaded from disk.)
    """

    obsolete = False

    def __init__(self, data: bytes, filename: str, **properties):
        super().__init__(data, filename, **properties)
        self.data = data
        self.filename = filename
        self.const_size = True

    def _repr_info(self):
        return repr(self.filename)

    def load(self, *, copy=True, allow_rg8=False):
        with renpy.pygame.iostream.IOBuffer(self.data, name=self.filename) as stream:
            return renpy.display.pgrender.load_image(stream, self.filename, copy=copy, allow_rg8=allow_rg8)


class ZipFileImage(ImageBase):
    obsolete = False

    def __init__(self, zipfilename: str, filename: str, mtime=0, **properties):
        super().__init__(zipfilename, filename, mtime, **properties)

        self.zipfilename = zipfilename
        self.filename = filename
        self.const_size = True

    def load(self):
        try:
            with zipfile.ZipFile(self.zipfilename, "r") as zf:
                data = zf.read(self.filename)
                sio = io.BytesIO(data)
                rv = renpy.display.pgrender.load_image(sio, self.filename)
            return rv
        except Exception:
            return renpy.display.pgrender.surface((2, 2), True)

    def predict_files(self):
        return []


class Null(ImageBase):
    """
    :undocumented:

    An image manipulator that returns a 1x1 surface. This can be used as a missing texture,
    if needed.

    `color`
        The color of the surface.
    """

    obsolete = False
    color = (0, 0, 0, 0)

    def __init__(self, color=(0, 0, 0, 0), **properties):
        r, g, b, a = renpy.color.Color(color)
        self.color: tuple[int, int, int, int] = (r, g, b, a)
        super().__init__(self.color, **properties)
        self.const_size = True

    def after_setstate(self):
        if len(self.identity) == 1 or self.identity[1] != self.color:
            self.identity = (self.identity[0], self.color) + self.identity[1:]

    def get_hash(self):
        return hash(self.color)

    def load(self):
        rv = renpy.display.pgrender.surface((1, 1), True)
        rv.fill(self.color)
        return rv

    def predict_files(self):
        return []


class UnoptimizedTexture(ImageBase):
    """
    :doc: im_image
    :name: RawTexture

    Loads an image as a texture, without optimizing its bounds.

    `premultiply`
        If False, alpha premultiplication is not applied when the image is loaded as a texture, so the
        color channels reach the shader unchanged. This is useful for textures that contain data, like
        normal maps, where the color channels should not be scaled by alpha.

    `srgb`
        If True, stores the texture as sRGB, so the GPU decodes RGB to linear
        values before filtering and sampling. Alpha remains linear. This requires
        ``premultiply=False`` and sRGB texture support. The default False preserves
        the existing texture interpretation.

    Radiance ``.hdr`` files load as linear half-float textures when both
    ``premultiply`` and ``srgb`` are False. Their RGB values are preserved up
    to 65504; brighter inputs raise an error. These textures can be used as
    ``GLTFScene`` environments and do not support surface-based manipulators.
    """

    obsolete = False

    def __init__(self, im, premultiply=True, **properties):
        im = image(im)
        super().__init__(im.identity, optimize_bounds=False, premultiply=premultiply, **properties)
        self.image = im

        self.const_size = im.const_size

    def _repr_info(self):
        return repr(self.image)

    def after_setstate(self):
        self.identity = (self.identity[0], self.image.identity) + self.identity[2:]

    def get_hash(self):
        return self.image.get_hash()

    def load(self, *, allow_rg8=False):
        if isinstance(self.image, Image) and self.image.filename.lower().endswith(".hdr"):
            if self.premultiply or self.srgb:
                raise ValueError("Radiance HDR textures require premultiply=False and srgb=False.")
            with renpy.loader.load(self.image.filename, directory="images") as f:
                return load_radiance(f.read(), self.image.filename)

        if renpy.config.compressed_textures and isinstance(self.image, Image):
            rv = load_compressed_texture(self.image.filename, self.premultiply)

            if rv is not None:
                return rv

        # A RawTexture goes straight to the GPU, which never reads the border of a copied surface.
        # Subclasses that override load predate the copy argument.
        if type(self.image).load in (Image.load, Data.load) and "load" not in self.image.__dict__:
            return self.image.load(copy=False, allow_rg8=allow_rg8)

        return self.image.load()

    def predict_files(self):
        return self.image.predict_files()


# The identifier that starts every KTX2 file.
KTX2_IDENTIFIER = b"\xabKTX 20\xbb\r\n\x1a\n"


class CompressedImage:
    """
    The block-compressed mipmap levels of a KTX2 file, which load_texture uploads without decoding.
    """

    def __init__(
        self, data: bytes, vk_format: int, width: int, height: int, levels: list[tuple[int, int]], premultiplied: bool
    ):
        self.data = data

        # The Vulkan format number of the blocks.
        self.vk_format = vk_format

        self.logical_size = (width, height)
        self.width = width
        self.height = height

        # (offset, length) pairs into data, largest level first.
        self.levels = levels

        self.premultiplied = premultiplied

        self.compressed_size = sum(length for _offset, length in levels)

    def get_size(self) -> tuple[int, int]:
        return self.logical_size


class HDRImage(CompressedImage):
    """Linear RGBA16F pixels, using the same cache and deferred-upload path as GPU-ready KTX2 data."""

    def __init__(self, data: bytes, width: int, height: int):
        super().__init__(data, 97, width, height, [(0, len(data))], False)

    def get_texture_size(self, mipmap: bool) -> int:
        """Count the uploaded half-float pixels, including the mip levels the GPU will generate."""
        width, height = self.width, self.height
        size = width * height * 8
        if mipmap:
            for _ in range(renpy.config.max_mipmap_level):
                if width == height == 1:
                    break
                width, height = max(width // 2, 1), max(height // 2, 1)
                size += width * height * 8
        return size


def load_radiance(data: bytes, filename: str) -> HDRImage:
    """Decode Radiance RGBE scanlines to linear half floats, normalizing the file's axis order and orientation."""
    stream = io.BytesIO(data)

    def invalid(reason):
        raise ValueError(f"Invalid Radiance HDR image {filename!r}: {reason}.")

    if stream.readline().strip() not in (b"#?RADIANCE", b"#?RGBE"):
        invalid("missing Radiance signature")
    format_found = False
    while True:
        line = stream.readline()
        if not line:
            invalid("truncated header")
        line = line.strip()
        if not line:
            break
        if line.startswith(b"FORMAT="):
            if line != b"FORMAT=32-bit_rle_rgbe":
                invalid("only RGBE encoding is supported")
            format_found = True
    if not format_found:
        invalid("missing RGBE format")
    resolution = stream.readline().split()
    if (len(resolution) != 4 or resolution[0] not in (b"-Y", b"+Y", b"-X", b"+X")
            or resolution[2] not in (b"-Y", b"+Y", b"-X", b"+X") or resolution[0][1:] == resolution[2][1:]):
        invalid("invalid resolution axes")
    try:
        major, minor = int(resolution[1]), int(resolution[3])
    except ValueError:
        invalid("invalid resolution dimensions")
    # Bound allocation before trusting the dimensions of a compressed scanline stream.
    if min(major, minor) <= 0 or max(major, minor) > 32767 or major * minor > 64 * 1024 * 1024:
        invalid("resolution exceeds the supported dimensions")
    y_first = resolution[0][1:] == b"Y"
    width, height = (minor, major) if y_first else (major, minor)
    loader = getattr(renpy.display.draw, "texture_loader", None)
    if (isinstance(loader, renpy.gl2.gl2texture.TextureLoader)
            and (width > loader.max_texture_width or height > loader.max_texture_height)):
        invalid("resolution exceeds the renderer's maximum texture dimensions")
    if len(data) - stream.tell() < major * 4:
        invalid("truncated pixel data")
    x_axis = resolution[2] if y_first else resolution[0]
    y_axis = resolution[0] if y_first else resolution[2]
    pixels, reason = renpy.display.accelerator.decode_radiance(
        data, stream.tell(), major, minor, y_first, x_axis == b"-X", y_axis == b"+Y")
    if reason is not None:
        invalid(reason)
    return HDRImage(pixels, width, height)


def _ktx2_zstd_decoder():
    # The Linux SDK's embedded Python cannot always load extension wheels.
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            decompress = ctypes.CDLL("libzstd.so.1").ZSTD_decompress
        except (ImportError, OSError, AttributeError):
            pass
        else:
            decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
            decompress.restype = ctypes.c_size_t

            def decode_native(frame, expected):
                output = ctypes.create_string_buffer(expected)
                if decompress(output, expected, frame, len(frame)) != expected:
                    raise ValueError("Invalid Zstandard frame size or data.")
                return output.raw

            return decode_native

    import zstandard

    decoder = zstandard.ZstdDecompressor()

    def decode(frame, expected):
        if zstandard.frame_content_size(frame) not in (-1, expected):
            raise ValueError("Invalid Zstandard frame size.")
        return decoder.decompress(frame, max_output_size=expected, allow_extra_data=False)

    return decode


def load_ktx2(data: bytes | BinaryIO, filename: str, max_size: int | None = None) -> CompressedImage:
    """
    Parses a 2D KTX2 file, inflating only the BC1 or BC7 levels the GPU will use.
    """

    stream = None
    if not isinstance(data, bytes):
        if max_size is not None and getattr(data, "seekable", lambda: False)():
            stream = data
            size = stream.seek(0, io.SEEK_END)
            stream.seek(0)
            data = stream.read(80)
        else:
            data = data.read()
    if stream is None:
        size = len(data)

    if data[:12] != KTX2_IDENTIFIER:
        raise Exception(f"{filename!r} is not a KTX2 file.")

    if len(data) < 80:
        raise Exception(f"{filename!r} is truncated.")

    header = struct.unpack_from("<9I", data, 12)
    vk_format, _type_size, width, height, depth, layers, faces, level_count, scheme = header
    dfd_offset, dfd_length = struct.unpack_from("<2I", data, 48)

    if depth or layers or faces != 1 or not width or not height:
        raise Exception(f"{filename!r} must be a 2D KTX2 texture with one face and no layers.")

    if scheme not in (0, 2) or (scheme == 2 and vk_format not in (131, 145, 146)):
        raise ValueError(f"{filename!r} uses unsupported KTX2 supercompression.")

    index_size = 24 * max(level_count, 1)
    if 80 + index_size > size or dfd_offset + dfd_length > size:
        raise Exception(f"{filename!r} is truncated.")

    if level_count > max(width, height).bit_length():
        raise ValueError(f"{filename!r} has too many mipmap levels.")

    if stream is not None:
        data += stream.read(index_size)
        if len(data) != 80 + index_size:
            raise ValueError(f"{filename!r} has a truncated level index.")

    first = 0
    if max_size is not None:
        if type(max_size) is not int or max_size < 1:
            raise ValueError("compressed_texture_max_size must be a positive integer or None.")
        while first + 1 < level_count and (max(width, height) >> first) > max_size:
            first += 1

    if scheme == 2:
        decode = _ktx2_zstd_decoder()

    levels = []
    blocks = bytearray()

    for i in range(max(level_count, 1)):
        offset, length, uncompressed = struct.unpack_from("<3Q", data, 80 + 24 * i)

        if offset + length > size:
            raise Exception(f"{filename!r} is truncated.")

        if i < first:
            continue

        if vk_format in (131, 145, 146):
            w, h = max(1, width >> i), max(1, height >> i)
            expected = ((w + 3) // 4) * ((h + 3) // 4) * (8 if vk_format == 131 else 16)
            if uncompressed != expected or (not scheme and length != expected) or expected > 256 * 1024**2:
                raise ValueError(f"{filename!r} has an invalid compressed level size.")

        if stream is not None:
            stream.seek(offset)
            block = stream.read(length)
            if len(block) != length:
                raise ValueError(f"{filename!r} has a truncated mipmap level.")
        elif scheme or first:
            block = data[offset : offset + length]
        else:
            levels.append((offset, length))
            continue

        if scheme == 2:
            block = decode(block, expected)
            if len(block) != expected:
                raise ValueError(f"{filename!r} has a truncated compressed level.")

        offset, length = len(blocks), len(block)
        blocks.extend(block)
        levels.append((offset, length))

    # The flags byte of the basic data format descriptor, where bit 0 marks premultiplied alpha.
    if stream is not None and dfd_length >= 16:
        stream.seek(dfd_offset + 15)
        flags = stream.read(1)[0]
    else:
        flags = data[dfd_offset + 15] if dfd_length >= 16 else 0

    payload = bytes(blocks) if stream is not None or first or scheme else data
    rv = CompressedImage(payload, vk_format, width, height, levels, bool(flags & 1))
    rv.width, rv.height = max(1, width >> first), max(1, height >> first)
    return rv


def load_compressed_texture(filename: str, premultiply: bool) -> CompressedImage | None:
    """
    Returns the KTX2 file named like `filename` with a .ktx2 extension, or None if there isn't one or the GPU
    can't use its format.
    """

    formats = getattr(getattr(renpy.display.draw, "texture_loader", None), "compressed_formats", None)

    if not formats:
        return None

    fn = filename.rpartition(".")[0] + ".ktx2"

    if not renpy.loader.loadable(fn, directory="images"):
        return None

    with renpy.loader.load(fn, directory="images") as f:
        try:
            rv = load_ktx2(f, fn, renpy.config.compressed_texture_max_size)
        except ImportError:
            # SDKs without the optional Zstandard decoder keep the original image.
            return None

    if rv.vk_format not in formats:
        return None

    if max(rv.width, rv.height) > renpy.display.draw.info["max_texture_size"]:
        return None

    if rv.premultiplied != premultiply:
        alpha = "premultiplied" if rv.premultiplied else "straight"
        raise Exception(f"{fn!r} has {alpha} alpha, which does not match the premultiply setting of its texture.")

    return rv


def image(arg, loose=False, **properties):
    """
    :doc: im_image
    :name: Image
    :args: (filename, *, optimize_bounds=True, oversample=1, dpi=96, mipmap=None, **properties)

    Loads an image from a file. `filename` is a
    string giving the name of the file.

    `filename`
        This should be an image filename, including the extension.

    `optimize_bounds`
        If true, only the portion of the image that
        inside the bounding box of non-transparent pixels is loaded into
        GPU memory. (The only reason to set this to False is when using an
        image as input to a shader.)

    `oversample`
        If this is greater than 1, the image is considered to be oversampled,
        with more pixels than its logical size would imply. For example, if
        an image file is 2048x2048 and oversample is 2, then the image will
        be treated as a 1024x1024 image for the purpose of layout.

    `dpi`
        The DPI of an SVG image. This defaults to 96, but that can be
        increased to render the SVG larger, and decreased to render
        it smaller.

    `mipmap`
        If this is "auto", then mipmaps are generated for the image only if the game is scaled down to less than
        75% of its default size. If this is True, mipmaps are always generated. If this is False, mipmaps are never
        generated. If this is None, then the default is taken from config.mipmap.
    """

    """
    (Actually, the user documentation is a bit misleading, as
     this tries for compatibility with several older forms of
     image specification.)

    If the loose argument is False, then this will report an error if an
    arbitrary argument is given. If it's True, then the argument is passed
    through unchanged.
    """

    if isinstance(arg, ImageBase):
        return arg

    elif isinstance(arg, str):
        return Image(arg, **properties)

    elif isinstance(arg, renpy.display.image.ImageReference):
        arg.find_target()
        return image(arg.target, loose=loose, **properties)

    elif isinstance(arg, tuple):
        params = []

        for i in arg:
            params.append((0, 0))
            params.append(i)

        return Composite(None, *params)

    elif loose:
        return arg

    if isinstance(arg, renpy.display.displayable.Displayable):
        raise Exception("Expected an image, but got a general displayable.")
    else:
        raise Exception("Could not construct image from argument.")


def expand_bounds(
    bounds: tuple[int, int, int, int],
    size: tuple[int, int],
    amount: int,
) -> tuple[int, int, int, int]:
    """
    This expands the rectangle bounds by amount, while ensure it fits inside size.
    """

    x, y, w, h = bounds
    sx, sy = size

    x0 = max(0, x - amount)
    y0 = max(0, y - amount)
    x1 = min(sx, x + w + amount)
    y1 = min(sy, y + h + amount)

    return (x0, y0, x1 - x0, y1 - y0)


def ensure_bounds_divide_evenly(bounds: tuple[int, int, int, int], n: int) -> tuple[int, int, int, int]:
    """
    This ensures that the bounds is divisible by n, by expanding the bounds
    if necessary.
    """

    x, y, w, h = bounds

    xmodulo = x % n
    ymodulo = y % n

    if xmodulo:
        x -= xmodulo
        w += xmodulo

    if ymodulo:
        y -= ymodulo
        h += ymodulo

    return (x, y, w, h)


def load_image(im) -> "renpy.display.render.Render":
    """
    :name: renpy.load_image
    :doc: udd_utility

    Loads the image manipulator `im` using the image cache, and returns a render.
    """

    return cache.get(image(im), render=True)


def load_surface(im) -> Surface:
    """
    :name: renpy.load_surface
    :doc: udd_utility

    Loads the image manipulator `im` using the image cache, and returns a pygame Surface.
    """

    return cache.get(image(im))


def load_rgba(data: bytes, size: tuple[int, int]) -> Any:
    """
    :name: renpy.load_rgba
    :doc: udd_utility

    Loads the image data `bytes` into a texture of size `size`, and return it.

    `data`
        Should be a bytes object containing the image data in RGBA8888 order.
    """

    surf = renpy.display.pgrender.surface(size, True)
    surf.from_data(data)
    return renpy.display.draw.load_texture(surf)


def unoptimized_texture(d, premultiply=True):
    """
    :undocumented:

    If `d` is an image manipulator, return an image manipulator that loads
    the image without optimizing the bounds. Otherwise, return `d`.
    """

    if isinstance(d, UnoptimizedTexture) and d.premultiply == premultiply:
        return d
    elif isinstance(d, ImageBase):
        return UnoptimizedTexture(d, mipmap=True, premultiply=premultiply)
    else:
        return d


def render_for_texture(d, width, height, st, at):
    """
    :undocumented:

    Attempts to render `d` for the purpose of getting the underlying texture,
    rather than a Render. A render may be returned if `d` is not an UnoptimizedTexture
    returned by unoptimized_texture.
    """

    if isinstance(d, UnoptimizedTexture):
        return renpy.display.im.cache.get(d, texture=True)
    else:
        return renpy.display.render.render(d, width, height, st, at)


def reset_module():
    """
    :undocumented:
    """

    print("Resetting cache.")

    global cache
    cache = Cache()


### Obsolete image manipulators and functions.
class Composite(ImageBase):
    """
    :undocumented:

    This image manipulator composites multiple images together to
    form a single image.

    The `size` should be a (width, height) tuple giving the size
    of the composed image.

    The remaining positional arguments are interpreted as groups of
    two. The first argument in a group should be an (x, y) tuple,
    while the second should be an image manipulator. The image
    produced by the image manipulator is composited at the location
    given by the tuple.

    ::

        image girl clothed happy = im.Composite(
            (300, 600),
            (0, 0), "girl_body.png",
            (0, 0), "girl_clothes.png",
            (100, 100), "girl_happy.png"
            )

    """

    def __init__(self, size, *args, **properties):
        super().__init__(size, *args, **properties)

        if len(args) % 2 != 0:
            raise Exception("Composite requires an odd number of arguments.")

        self.size = size
        self.positions = args[0::2]
        self.images = [image(i) for i in args[1::2]]

        # Only supports all the images having the same oversample factor
        self.oversample = self.images[0].get_oversample() if self.images else 1

        self.const_size = all(i.const_size for i in self.images)

    def get_hash(self):
        rv = 0

        for i in self.images:
            rv += i.get_hash()

        return rv

    def load(self):
        if self.size:
            size = self.size
        else:
            size = cache.get(self.images[0]).get_size()

        os = self.oversample
        size = [s * os for s in size]

        rv = renpy.display.pgrender.surface(size, True)

        for pos, im in zip(self.positions, self.images):
            rv.blit(cache.get(im), [p * os for p in pos])

        return rv

    def predict_files(self):
        rv = []

        for i in self.images:
            rv.extend(i.predict_files())

        return rv


class Scale(ImageBase):
    """
    :undocumented:

    An image manipulator that scales `im` (an image manipulator) to
    `width` and `height`.

    If `bilinear` is true, then bilinear interpolation is used for
    the scaling. Otherwise, nearest neighbor interpolation is used.

    ::

        image logo scale = im.Scale("logo.png", 100, 150)
    """

    def __init__(self, im, width, height, bilinear=True, **properties):
        im = image(im)
        super().__init__(im, width, height, bilinear, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.width = int(width)
        self.height = int(height)
        self.bilinear = bilinear

        self.const_size = True

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        child = cache.get(self.image)
        os = self.oversample

        if self.bilinear:
            try:
                renpy.display.render.blit_lock.acquire()
                size = (self.width * os, self.height * os)  # type: ignore
                rv = renpy.display.scale.smoothscale(child, size)
            finally:
                renpy.display.render.blit_lock.release()
        else:
            try:
                renpy.display.render.blit_lock.acquire()
                size = (self.width * os, self.height * os)  # type: ignore
                rv = renpy.display.pgrender.transform_scale(child, size)
            finally:
                renpy.display.render.blit_lock.release()

        return rv

    def predict_files(self):
        return self.image.predict_files()


class FactorScale(ImageBase):
    """
    :doc: im_im

    An image manipulator that scales `im` (a second image manipulator)
    to `width` times its original `width`, and `height` times its
    original height. If `height` is omitted, it defaults to `width`.

    If `bilinear` is true, then bilinear interpolation is used for
    the scaling. Otherwise, nearest neighbor interpolation is used.

    ::

        image logo doubled = im.FactorScale("logo.png", 1.5)

    .. deprecated:: 7.4.0
        Use the :tpref:`zoom`, or the
        :tpref:`xzoom` and :tpref:`yzoom` transform properties.
    """

    def __init__(self, im, width, height=None, bilinear=True, **properties):
        if height is None:
            height = width

        im = image(im)
        super().__init__(im, width, height, bilinear, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.width = width
        self.height = height
        self.bilinear = bilinear

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)
        width, height = surf.get_size()

        width = int(width * self.width)
        height = int(height * self.height)

        if self.bilinear:
            try:
                renpy.display.render.blit_lock.acquire()
                rv = renpy.display.scale.smoothscale(surf, (width, height))
            finally:
                renpy.display.render.blit_lock.release()

        else:
            try:
                renpy.display.render.blit_lock.acquire()
                rv = renpy.display.pgrender.transform_scale(surf, (width, height))
            finally:
                renpy.display.render.blit_lock.release()

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Flip(ImageBase):
    """
    :doc: im_im

    An image manipulator that flips `im` (an image manipulator)
    vertically or horizontally.  `vertical` and `horizontal` control
    the directions in which the image is flipped.

    ::

        image eileen flip = im.Flip("eileen_happy.png", vertical=True)

    .. deprecated:: 7.4.0
        Set :tpref:`xzoom` (for horizontal flip)
        or :tpref:`yzoom` (for vertical flip) to a negative value.
    """

    def __init__(self, im, horizontal=False, vertical=False, **properties):
        if not (horizontal or vertical):
            raise Exception("im.Flip must be called with a true value for horizontal or vertical.")

        im = image(im)
        super().__init__(im, horizontal, vertical, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.horizontal = horizontal
        self.vertical = vertical

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        child = cache.get(self.image)

        try:
            renpy.display.render.blit_lock.acquire()
            rv = renpy.display.pgrender.flip(child, self.horizontal, self.vertical)
        finally:
            renpy.display.render.blit_lock.release()

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Rotozoom(ImageBase):
    """
    This is an image manipulator that is a smooth rotation and zoom of another image manipulator.
    """

    def __init__(self, im, angle, zoom, **properties):
        """
        @param im: The image to be rotozoomed.

        @param angle: The number of degrees counterclockwise the image is
        to be rotated.

        @param zoom: The zoom factor. Numbers that are greater than 1.0
        lead to the image becoming larger.
        """

        im = image(im)
        super().__init__(im, angle, zoom, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.angle = angle
        self.zoom = zoom

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        child = cache.get(self.image)

        try:
            renpy.display.render.blit_lock.acquire()
            rv = renpy.display.pgrender.rotozoom(child, self.angle, self.zoom)
        finally:
            renpy.display.render.blit_lock.release()

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Crop(ImageBase):
    """
    :doc: im_im
    :args: (im, rect)

    An image manipulator that crops `rect`, a (x, y, width, height) tuple,
    out of `im`, an image manipulator.

    ::

        image logo crop = im.Crop("logo.png", (0, 0, 100, 307))

    .. deprecated:: 7.4.0
        Use the :tpref:`crop` transform property.
    """

    def __init__(self, im, x, y=None, w=None, h=None, **properties):
        im = image(im)

        if y is None:
            (x, y, w, h) = x

        super().__init__(im, x, y, w, h, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.x = x
        self.y = y
        self.w = w
        self.h = h

        self.const_size = True

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        os = self.oversample
        return cache.get(self.image).subsurface((self.x * os, self.y * os, self.w * os, self.h * os))  # type: ignore

    def predict_files(self):
        return self.image.predict_files()


ramp_cache = {}


def ramp(start, end):
    """
    Returns a 256 character linear ramp, where the first character has
    the value start and the last character has the value end. Such a
    ramp can be used as a map argument of im.Map.
    """

    rv = ramp_cache.get((start, end), None)
    if rv is None:
        chars: list[int] = []

        for i in range(0, 256):
            i = i / 255.0
            i = end * i + start * (1.0 - i)
            chars.append(int(i))

        rv = bytes(chars)
        ramp_cache[start, end] = rv

    return rv


identity = ramp(0, 255)


class Map(ImageBase):
    """
    This adjusts the colors of the image that is its child. It takes
    as arguments 4 256 character strings. If a pixel channel has a
    value of 192, then the value of the 192nd character in the string
    is used for the mapped pixel component.
    """

    def __init__(self, im, rmap=identity, gmap=identity, bmap=identity, amap=identity, force_alpha=False, **properties):
        im = image(im)

        super().__init__(im, rmap, gmap, bmap, amap, force_alpha, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.rmap = rmap
        self.gmap = gmap
        self.bmap = bmap
        self.amap = amap

        self.force_alpha = force_alpha

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)

        rv = renpy.display.pgrender.surface(surf.get_size(), True)

        renpy.display.module.map(surf, rv, self.rmap, self.gmap, self.bmap, self.amap)

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Twocolor(ImageBase):
    """
    This takes as arguments two colors, white and black. The image is
    mapped such that pixels in white have the white color, pixels in
    black have the black color, and shades of gray are linearly
    interpolated inbetween.  The alpha channel is mapped linearly
    between 0 and the alpha found in the white color, the black
    color's alpha is ignored.
    """

    def __init__(self, im, white, black, force_alpha=False, **properties):
        white = renpy.color.Color(white)
        black = renpy.color.Color(black)

        im = image(im)

        super().__init__(im, white, black, force_alpha, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.white = white
        self.black = black

        self.force_alpha = force_alpha

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)

        rv = renpy.display.pgrender.surface(surf.get_size(), True)

        renpy.display.module.twomap(surf, rv, self.white, self.black)

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Recolor(ImageBase):
    """
    This adjusts the colors of the image that is its child. It takes as an
    argument 4 numbers between 0 and 255, and maps each channel of the image
    linearly between 0 and the supplied color.
    """

    def __init__(self, im, rmul=255, gmul=255, bmul=255, amul=255, force_alpha=False, **properties):
        im = image(im)

        super().__init__(im, rmul, gmul, bmul, amul, force_alpha, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.rmul = rmul + 1
        self.gmul = gmul + 1
        self.bmul = bmul + 1
        self.amul = amul + 1

        self.force_alpha = force_alpha

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)

        rv = renpy.display.pgrender.surface(surf.get_size(), True)

        renpy.display.module.linmap(surf, rv, self.rmul, self.gmul, self.bmul, self.amul)

        return rv

    def predict_files(self):
        return self.image.predict_files()


class Blur(ImageBase):
    """
    :doc: im_im

    An image manipulator that blurs the image manipulator `im` using
    an elliptical kernel described by `xrad` and optionally `yrad`.

    If `yrad` is None, it will take the value of `xrad` resulting in
    a circular kernel being used.

    ::

        image logo blurred = im.Blur("logo.png", 1.5)

    .. deprecated:: 7.4.0
        Use the :tpref:`blur` transform property.
    """

    def __init__(self, im, xrad, yrad=None, **properties):
        im = image(im)

        super().__init__(im, xrad, yrad, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.rx = xrad
        self.ry = xrad if yrad is None else yrad

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)

        ws = renpy.display.pgrender.surface(surf.get_size(), True)
        rv = renpy.display.pgrender.surface(surf.get_size(), True)

        renpy.display.module.blur(surf, ws, rv, self.rx * self.oversample, self.ry * self.oversample)

        return rv

    def predict_files(self):
        return self.image.predict_files()


class MatrixColor(ImageBase):
    """
    :doc: im_matrixcolor

    An image operator that uses `matrix` to linearly transform the
    image manipulator `im`.

    `Matrix` should be a list, tuple, or :func:`im.matrix` that is 20
    or 25 elements long. If the object has 25 elements, then elements
    past the 20th are ignored.

    When the four components of the source color are R, G, B, and A,
    which range from 0.0 to 1.0; the four components of the transformed
    color are R', G', B', and A', with the same range; and the elements
    of the matrix are named::

        [ a, b, c, d, e,
          f, g, h, i, j,
          k, l, m, n, o,
          p, q, r, s, t ]

    the transformed colors can be computed with the formula::

        R' = (a * R) + (b * G) + (c * B) + (d * A) + e
        G' = (f * R) + (g * G) + (h * B) + (i * A) + j
        B' = (k * R) + (l * G) + (m * B) + (n * A) + o
        A' = (p * R) + (q * G) + (r * B) + (s * A) + t

    The components of the transformed color are clamped to the
    range [0.0, 1.0].

    .. deprecated:: 7.4.0
        Use ``Transform(im, matrixcolor=matrix, **properties)``.
        See :func:`Transform` and :tpref:`matrixcolor`.
    """

    def __init__(self, im, matrix, **properties):
        im = image(im)

        if len(matrix) != 20 and len(matrix) != 25:
            raise Exception("ColorMatrix expects a 20 or 25 element matrix, got %d elements." % len(matrix))

        matrix = tuple(matrix)
        super().__init__(im, matrix, **properties)

        self.image = im
        self.oversample = im.get_oversample()
        self.matrix = matrix

        self.const_size = self.image.const_size

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        surf = cache.get(self.image)

        rv = renpy.display.pgrender.surface(surf.get_size(), True)

        renpy.display.module.colormatrix(surf, rv, self.matrix)

        return rv

    def predict_files(self):
        return self.image.predict_files()


class matrix(tuple):
    """
    :doc: im_matrix

    Constructs an im.matrix object from `matrix`. im.matrix objects
    support The operations supported are matrix multiplication, scalar
    multiplication, element-wise addition, and element-wise
    subtraction. These operations are invoked using the standard
    mathematical operators (\\*, \\*, +, and -, respectively). If two
    im.matrix objects are multiplied, matrix multiplication is
    performed, otherwise scalar multiplication is used.

    `matrix` is a 20 or 25 element list or tuple. If it is 20 elements
    long, it is padded with (0, 0, 0, 0, 1) to make a 5x5 matrix,
    suitable for multiplication.

    .. deprecated:: 7.4.0
        Use :class:`Matrix`.
    """

    def __new__(cls, *args):
        if len(args) == 1:
            args = tuple(args[0])

        if len(args) == 20:
            args = args + (0, 0, 0, 0, 1)

        if len(args) != 25:
            raise Exception("Matrix expects to be given 20 or 25 entries, not %d." % len(args))

        return tuple.__new__(cls, args)

    def mul(self, a, b):
        if not isinstance(a, matrix):
            a = matrix(a)

        if not isinstance(b, matrix):
            b = matrix(b)

        result = [0] * 25
        for y in range(0, 5):
            for x in range(0, 5):
                for i in range(0, 5):
                    result[x + y * 5] += a[x + i * 5] * b[i + y * 5]

        return matrix(result)

    def scalar_mul(self, other):
        other = float(other)
        return matrix([i * other for i in self])

    def vector_mul(self, o):
        return (
            o[0] * self[0] + o[1] * self[1] + o[2] * self[2] + o[3] * self[3] + self[4],
            o[0] * self[5] + o[1] * self[6] + o[2] * self[7] + o[3] * self[8] + self[9],
            o[0] * self[10] + o[1] * self[11] + o[2] * self[12] + o[3] * self[13] + self[14],
            o[0] * self[15] + o[1] * self[16] + o[2] * self[17] + o[3] * self[18] + self[19],
            1,
        )

    def __add__(self, other):
        if isinstance(other, (int, float)):
            other = float(other)
            return matrix([i + other for i in self])

        other = matrix(other)
        return matrix([i + j for i, j in zip(self, other)])

    __radd__ = __add__

    def __sub__(self, other):
        return self + other * -1

    def __rsub__(self, other):
        return self * -1 + other

    def __mul__(self, other):
        if isinstance(other, renpy.color.Color):
            r, g, b, a, _ = self.vector_mul(other)
            return renpy.color.Color((int(r), int(g), int(b), int(a)))

        if isinstance(other, (int, float)):
            return self.scalar_mul(other)

        return self.mul(self, other)

    def __rmul__(self, other):
        if isinstance(other, renpy.color.Color):
            r, g, b, a, _ = self.vector_mul(other)
            return renpy.color.Color((int(r), int(g), int(b), int(a)))

        if isinstance(other, (int, float)):
            return self.scalar_mul(other)

        return self.mul(other, self)

    def __repr__(self):
        return (
            """\
im.matrix(%f, %f, %f, %f, %f.
          %f, %f, %f, %f, %f,
          %f, %f, %f, %f, %f,
          %f, %f, %f, %f, %f,
          %f, %f, %f, %f, %f)"""
            % self
        )

    @staticmethod
    def identity():
        """
        :doc: im_matrix
        :name: im.matrix.identity

        Returns an identity matrix, one that does not change color or
        alpha.

        .. deprecated:: 7.4.0
            Use :func:`IdentityMatrix() <IdentityMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix(1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0)

    @staticmethod
    def saturation(level, desat=(0.2126, 0.7152, 0.0722)):
        """
        :doc: im_matrix
        :name: im.matrix.saturation

        Returns an im.matrix that alters the saturation of an
        image. The alpha channel is untouched.

        `level`
            The amount of saturation in the resulting image. 1.0 is
            the unaltered image, while 0.0 is grayscale.

        `desat`
            This is a 3-element tuple that controls how much of the
            red, green, and blue channels will be placed into all
            three channels of a fully desaturated image. The default
            is based on the constants used for the luminance channel
            of an NTSC television signal. Since the human eye is
            mostly sensitive to green, more of the green channel is
            kept then the other two channels.

        .. deprecated:: 7.4.0
            Use :func:`SaturationMatrix(value, desat) <SaturationMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        r, g, b = desat

        def I(a, b):  # noqa: E743
            return a + (b - a) * level

        return matrix(
            I(r, 1),
            I(g, 0),
            I(b, 0),
            0,
            0,
            I(r, 0),
            I(g, 1),
            I(b, 0),
            0,
            0,
            I(r, 0),
            I(g, 0),
            I(b, 1),
            0,
            0,
            0,
            0,
            0,
            1,
            0,
        )

    @staticmethod
    def desaturate():
        """
        :doc: im_matrix
        :name: im.matrix.desaturate

        Returns an im.matrix that desaturates the image (makes it
        grayscale). This is equivalent to calling
        im.matrix.saturation(0).

        .. deprecated:: 7.4.0
            Use :func:`SaturationMatrix(0) <SaturationMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix.saturation(0.0)

    @staticmethod
    def tint(r, g, b):
        """
        :doc: im_matrix
        :name: im.matrix.tint

        Returns an im.matrix that tints an image, without changing
        the alpha channel. `r`, `g`, and `b` should be numbers between
        0 and 1, and control what fraction of the given channel is
        placed into the final image. (For example, if `r` is .5, and
        the value of the red channel is 100, the transformed color
        will have a red value of 50.)

        .. deprecated:: 7.4.0
            Use :func:`TintMatrix(Color((r, g, b))) <TintMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix(r, 0, 0, 0, 0, 0, g, 0, 0, 0, 0, 0, b, 0, 0, 0, 0, 0, 1, 0)

    @staticmethod
    def invert():
        """
        :doc: im_matrix
        :name: im.matrix.invert

        Returns an im.matrix that inverts the red, green, and blue
        channels of the image without changing the alpha channel.

        .. deprecated:: 7.4.0
            Use :func:`InvertMatrix(1.0) <InvertMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix(-1, 0, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, -1, 0, 1, 0, 0, 0, 1, 0)

    @staticmethod
    def brightness(b):
        """
        :doc: im_matrix
        :name: im.matrix.brightness

        Returns an im.matrix that alters the brightness of an image.

        `b`
            The amount of change in image brightness. This should be
            a number between -1 and 1, with -1 the darkest possible
            image and 1 the brightest.

        .. deprecated:: 7.4.0
            Use :func:`BrightnessMatrix(b) <BrightnessMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix(1, 0, 0, 0, b, 0, 1, 0, 0, b, 0, 0, 1, 0, b, 0, 0, 0, 1, 0)

    @staticmethod
    def opacity(o):
        """
        :doc: im_matrix
        :name: im.matrix.opacity

        Returns an im.matrix that alters the opacity of an image. An
        `o` of 0.0 is fully transparent, while 1.0 is fully opaque.

        .. deprecated:: 7.4.0
            Use :func:`OpacityMatrix(o) <OpacityMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix(1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, o, 0)

    @staticmethod
    def contrast(c):
        """
        :doc: im_matrix
        :name: im.matrix.contrast

        Returns an im.matrix that alters the contrast of an image. `c` should
        be greater than 0.0, with values between 0.0 and 1.0 decreasing contrast, and
        values greater than 1.0 increasing contrast.

        .. deprecated:: 7.4.0
            Use :func:`ContrastMatrix(c) <ContrastMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        return matrix.brightness(-0.5) * matrix.tint(c, c, c) * matrix.brightness(0.5)

    # from http://www.gskinner.com/blog/archives/2005/09/flash_8_source.html
    @staticmethod
    def hue(h):
        """
        :doc: im_matrix
        :name: im.matrix.hue

        Returns an im.matrix that rotates the hue by `h` degrees, while
        preserving luminosity.

        .. deprecated:: 7.4.0
            Use :func:`HueMatrix(h) <HueMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        h = h * math.pi / 180
        cosVal = math.cos(h)
        sinVal = math.sin(h)
        lumR = 0.213
        lumG = 0.715
        lumB = 0.072
        return matrix(
            lumR + cosVal * (1 - lumR) + sinVal * (-lumR),
            lumG + cosVal * (-lumG) + sinVal * (-lumG),
            lumB + cosVal * (-lumB) + sinVal * (1 - lumB),
            0,
            0,
            lumR + cosVal * (-lumR) + sinVal * (0.143),
            lumG + cosVal * (1 - lumG) + sinVal * (0.140),
            lumB + cosVal * (-lumB) + sinVal * (-0.283),
            0,
            0,
            lumR + cosVal * (-lumR) + sinVal * (-(1 - lumR)),
            lumG + cosVal * (-lumG) + sinVal * (lumG),
            lumB + cosVal * (1 - lumB) + sinVal * (lumB),
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
        )

    @staticmethod
    def colorize(black_color, white_color):
        """
        :doc: im_matrix
        :name: im.matrix.colorize

        Returns an im.matrix that colorizes a black and white image.
        `black_color` and `white_color` are Ren'Py style colors, so
        they may be specified as strings or tuples of (0-255) color
        values. ::

            # This makes black colors red, and white colors blue.
            image logo colored = im.MatrixColor(
                "bwlogo.png",
                im.matrix.colorize("#f00", "#00f"))


        .. deprecated:: 7.4.0
            Use :func:`ColorizeMatrix(black_color, white_color) <ColorizeMatrix>`
            with the :tpref:`matrixcolor` transform property.
        """

        (r0, g0, b0, _) = renpy.color.Color(black_color)
        (r1, g1, b1, _) = renpy.color.Color(white_color)

        r0 /= 255.0
        g0 /= 255.0
        b0 /= 255.0
        r1 /= 255.0
        g1 /= 255.0
        b1 /= 255.0

        return matrix((r1 - r0), 0, 0, 0, r0, 0, (g1 - g0), 0, 0, g0, 0, 0, (b1 - b0), 0, b0, 0, 0, 0, 1, 0)


def Grayscale(im, desat=(0.2126, 0.7152, 0.0722), **properties):
    """
    :doc: im_im
    :args: (im, **properties)

    An image manipulator that creates a desaturated version of the image
    manipulator `im`.

    .. deprecated:: 7.4.0
        Set the :tpref:`matrixcolor` transform property to
        :func:`SaturationMatrix(0) <SaturationMatrix>`.
    """

    return MatrixColor(im, matrix.saturation(0.0, desat), **properties)


def Sepia(im, tint=(1.0, 0.94, 0.76), desat=(0.2126, 0.7152, 0.0722), **properties):
    """
    :doc: im_im
    :args: (im, **properties)

    An image manipulator that creates a sepia-toned version of the image
    manipulator `im`.

    .. deprecated:: 7.4.0
        Set the :tpref:`matrixcolor` transform property to
        :func:`SepiaMatrix() <SepiaMatrix>`
    """

    return MatrixColor(im, matrix.saturation(0.0, desat) * matrix.tint(tint[0], tint[1], tint[2]), **properties)


def Color(im, color):
    """
    This recolors the supplied image, mapping colors such that black is
    black and white is the supplied color.
    """

    r, g, b, a = renpy.color.Color(color)

    return Recolor(im, r, g, b, a)


def Alpha(image, alpha, **properties):
    """
    Returns an alpha-mapped version of the image. Alpha is the maximum
    alpha that this image can have, a number between 0.0 (fully
    transparent) and 1.0 (opaque).

    If an image already has an alpha channel, values in that alpha
    channel are reduced as appropriate.
    """

    return Recolor(image, 255, 255, 255, int(255 * alpha), force_alpha=True, **properties)


class Tile(ImageBase):
    """
    :doc: im_im

    An image manipulator that tiles the image manipulator `im`, until
    it is `size`.

    `size`
        If not None, a (width, height) tuple. If None, this defaults to
        (:var:`config.screen_width`, :var:`config.screen_height`).

    .. deprecated:: 7.4.0
        Use :func:`Tile(im, xysize=size, **properties) <Tile>`.
    """

    def __init__(self, im, size=None, **properties):
        im = image(im)

        super().__init__(im, size, **properties)
        self.image = im
        self.oversample = im.get_oversample()
        self.size = size

        self.const_size = True

    def get_hash(self):
        return self.image.get_hash()

    def load(self):
        size = self.size

        if size is None:
            size = (renpy.config.screen_width, renpy.config.screen_height)

        os = self.oversample

        size = [round(v * os) for v in size]  # type: ignore

        surf = cache.get(self.image)

        rv = renpy.display.pgrender.surface(size, True)

        width, height = size
        sw, sh = surf.get_size()

        for y in range(0, height, sh):
            for x in range(0, width, sw):
                rv.blit(surf, (x, y))

        return rv

    def predict_files(self):
        return self.image.predict_files()


class AlphaMask(ImageBase):
    """
    :doc: im_im

    An image manipulator that takes two image manipulators, `base` and
    `mask`, as arguments. It replaces the alpha channel of `base` with
    the red channel of `mask`.

    This is used to provide an image's alpha channel in a second
    image, like having one jpeg for color data, and a second one
    for alpha. In some cases, two jpegs can be smaller than a
    single png file.

    The two images need to have the same size, and the same oversampling factor.

    Note that this takes different arguments from :func:`AlphaMask`,
    which uses the mask's alpha channel. You can convert using the
    "renpy.red_to_alpha" shader. The following is a faster equivalent
    of this image manipulator::

        AlphaMask(base, Transform(mask, shader="renpy.red_to_alpha"))
    """

    def __init__(self, base, mask, **properties):
        super().__init__(base, mask, **properties)

        self.base = image(base)
        self.mask = image(mask)

        # The two images already need to be the same size, they now also need the same oversample.
        self.oversample = self.base.get_oversample()

        self.const_size = self.base.const_size and self.mask.const_size

    def get_hash(self):
        return self.base.get_hash() + self.mask.get_hash()

    def load(self):
        basesurf = cache.get(self.base)
        masksurf = cache.get(self.mask)

        if basesurf.get_size() != masksurf.get_size():
            raise Exception("AlphaMask surfaces must be the same size.")

        # Used to copy the surface.
        rv = renpy.display.pgrender.copy_surface(basesurf)
        renpy.display.module.alpha_munge(masksurf, rv, identity)

        return rv

    def predict_files(self):
        return self.base.predict_files() + self.mask.predict_files()
