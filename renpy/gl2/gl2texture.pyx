#@PydevCodeAnalysisIgnore
#cython: profile=False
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

from __future__ import print_function

DEF ANGLE = False


from renpy.pygame.sdl cimport *
from renpy.pygame.surface cimport Surface, RG8Image
from renpy.pygame.surface import RG8Image

from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_IsValid

import os
import sys
import threading
import time
import collections
import weakref
import heapq
import math
from concurrent.futures import ThreadPoolExecutor

import renpy
from renpy.uguu.gl cimport *
from renpy.gl2.gl2draw cimport GL2Draw, clear_color_buffer

from renpy.gl2.gl2mesh cimport Mesh
from renpy.gl2.gl2mesh2 cimport Mesh2
from renpy.gl2.gl2model cimport GL2Model

from renpy.display.matrix cimport Matrix
from renpy.gl2.gl2statecache cimport GLStateCache

cdef extern from "ffmedia.h":
    ctypedef struct MediaVideoYUV:
        int width
        int height
        unsigned char *y
        unsigned char *uv
        int full_range
        int bt709

# This has different names in GL and GLES, but the same value.
cdef GLenum RGBA8 = 0x8058


def _parse_gl_version(info):
    """Safely parses (major, minor) from draw.info['gpu_driver_version']."""
    if not isinstance(info, dict):
        return (0, 0)
    raw = info.get("gpu_driver_version", "0.0")
    if not isinstance(raw, str):
        return (0, 0)
    version = raw.removeprefix("OpenGL ES ").split()[0] if raw.strip() else "0.0"
    try:
        parts = version.split(".")
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    except (ValueError, IndexError):
        return (0, 0)


def _gl_rg8_support(bint gles, int major, int minor, extensions):
    """Returns True when GL_RG8 / GL_RG is supported (Desktop GL 3.0+ / ARB_texture_rg, or GLES 3.0+)."""
    if gles:
        return (major, minor) >= (3, 0)
    return (major, minor) >= (3, 0) or "GL_ARB_texture_rg" in extensions


def supports_rg8(draw):
    """Returns True when `draw` supports lossless 2-channel GL_RG8 textures."""
    if draw is None:
        return False
    loader = getattr(draw, "texture_loader", None)
    if isinstance(loader, TextureLoader):
        return bool((<TextureLoader> loader).rg8_textures)
    gles = getattr(draw, "gles", None)
    if not isinstance(gles, bool):
        return False
    major, minor = _parse_gl_version(getattr(draw, "info", None))
    extensions = getattr(draw, "gl_extensions", ()) or ()
    return _gl_rg8_support(gles, major, minor, extensions)


def fits_rg8(Surface surface not None):
    """RG textures sample as (r, g, 0, 1). Check every pixel, including the last row of pitched surfaces."""
    cdef SDL_Surface *s = surface.sdl_surface
    cdef unsigned char *row
    cdef int x, y
    cdef bint fits = True
    if s == NULL or s.format != SDL_PIXELFORMAT_RGBA32 or s.pixels == NULL:
        return False
    with nogil:
        for y in range(s.h):
            row = <unsigned char *> s.pixels + <Py_ssize_t> y * s.pitch
            for x in range(s.w):
                if row[2] != 0 or row[3] != 255:
                    fits = False
                    break
                row += 4
            if not fits:
                break
    return fits


def pack_rg8(Surface surface not None):
    """Validates B==0 and A==255 on every pixel and returns a packed 2 B/px RG8Image, or None."""
    cdef SDL_Surface *s = surface.sdl_surface
    cdef unsigned char *row
    cdef unsigned char *out = NULL
    cdef unsigned char *dst
    cdef int x, y, i, sy
    cdef int sample_rows[3]
    cdef int sample_count = 0
    cdef bint fits = True
    cdef RG8Image rg8

    if s == NULL or s.format != SDL_PIXELFORMAT_RGBA32 or s.pixels == NULL or s.w <= 0 or s.h <= 0:
        return None

    sample_rows[sample_count] = 0
    sample_count += 1
    if s.h > 2:
        sample_rows[sample_count] = s.h // 2
        sample_count += 1
    if s.h > 1:
        sample_rows[sample_count] = s.h - 1
        sample_count += 1

    # Reject non-RG8 images before allocating the packed staging buffer.
    with nogil:
        for i in range(sample_count):
            sy = sample_rows[i]
            row = <unsigned char *> s.pixels + <Py_ssize_t> sy * s.pitch
            for x in range(s.w):
                if row[2] != 0 or row[3] != 255:
                    fits = False
                    break
                row += 4
            if not fits:
                break

    if not fits:
        return None

    out = <unsigned char *> SDL_malloc(<size_t> s.w * <size_t> s.h * 2)
    if out == NULL:
        return None

    with nogil:
        dst = out
        for y in range(s.h):
            row = <unsigned char *> s.pixels + <Py_ssize_t> y * s.pitch
            for x in range(s.w):
                if row[2] != 0 or row[3] != 255:
                    fits = False
                    break
                dst[0] = row[0]
                dst[1] = row[1]
                row += 4
                dst += 2
            if not fits:
                break

    if not fits:
        SDL_free(out)
        return None

    rg8 = RG8Image(())
    rg8.take_pixels(s.w, s.h, out)
    return rg8


cdef void _premultiply_rgba32_rounded(
        const unsigned char *src, int src_pitch,
        unsigned char *dst, int dst_pitch,
        int width, int height) noexcept nogil:
    """Premultiplies RGBA32 pixels with exact (c * a + 127) // 255 rounding (safe in-place when src == dst)."""
    cdef int x, y
    cdef unsigned int a, t
    cdef const unsigned char *sr
    cdef unsigned char *dr
    for y in range(height):
        sr = src + <Py_ssize_t> y * src_pitch
        dr = dst + <Py_ssize_t> y * dst_pitch
        for x in range(width):
            a = sr[3]
            if a == 0:
                dr[0] = 0
                dr[1] = 0
                dr[2] = 0
                dr[3] = 0
            elif a == 255:
                if sr != dr:
                    dr[0] = sr[0]
                    dr[1] = sr[1]
                    dr[2] = sr[2]
                    dr[3] = 255
            else:
                t = sr[0] * a + 128
                dr[0] = <unsigned char> ((t + (t >> 8)) >> 8)
                t = sr[1] * a + 128
                dr[1] = <unsigned char> ((t + (t >> 8)) >> 8)
                t = sr[2] * a + 128
                dr[2] = <unsigned char> ((t + (t >> 8)) >> 8)
                dr[3] = <unsigned char> a
            sr += 4
            dr += 4


def premultiply_surface(Surface surface not None):
    """Premultiplies an RGBA32 Surface in-place with exact rounded alpha (nogil)."""
    cdef SDL_Surface *s = surface.sdl_surface
    if s == NULL or s.format != SDL_PIXELFORMAT_RGBA32:
        return False
    if s.w <= 0 or s.h <= 0:
        return True
    if s.pixels == NULL:
        return False
    with nogil:
        _premultiply_rgba32_rounded(
            <const unsigned char *> s.pixels, s.pitch,
            <unsigned char *> s.pixels, s.pitch,
            s.w, s.h)
    return True


# An extension here,
cdef GLenum TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE
cdef GLenum MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF

# KTX2 Vulkan format to OpenGL internal format.
COMPRESSED_FORMATS = {
    131 : 0x83F0, # VK_FORMAT_BC1_RGB_UNORM_BLOCK, GL_COMPRESSED_RGB_S3TC_DXT1_EXT
    145 : 0x8E8C, # VK_FORMAT_BC7_UNORM_BLOCK, GL_COMPRESSED_RGBA_BPTC_UNORM
    146 : 0x8E8C, # VK_FORMAT_BC7_SRGB_BLOCK; the srgb property, not the file, picks sRGB decoding, like PNG files.
}

# Texture swizzle parameters (GL 3.3 / GLES 3.0).
cdef GLenum TEXTURE_SWIZZLE_R = 0x8E42
cdef GLenum TEXTURE_SWIZZLE_G = 0x8E43
cdef GLenum TEXTURE_SWIZZLE_B = 0x8E44
cdef GLenum TEXTURE_SWIZZLE_A = 0x8E45

# Fence sync constants (GL 3.2 / GLES 3.0 / GL_ARB_sync).
cdef GLenum SYNC_GPU_COMMANDS_COMPLETE = 0x9117
cdef GLbitfield SYNC_FLUSH_COMMANDS_BIT = 0x00000001
cdef GLuint64 TIMEOUT_IGNORED = ~(<GLuint64>0)

# glMapBufferRange bitfield constants (GL 3.0 / GLES 3.0).
cdef GLbitfield MAP_WRITE_BIT = 0x0002
cdef GLbitfield MAP_INVALIDATE_BUFFER_BIT = 0x0008

# Retain PBOs up to 16 MiB at steady state; trim larger 4K staging buffers once drained.
cdef Py_ssize_t PBO_MAX_RETAINED_BYTES = 16 * 1024 * 1024
cdef Py_ssize_t WORKER_THRESHOLD_PIXELS = 256 * 1024


def _gl_storage_and_sync_support(bint gles, int major, int minor, extensions):
    """Returns (has_tex_storage_2d, has_sync) for the active OpenGL or OpenGL ES version."""
    has_storage = ((gles and (major, minor) >= (3, 0))
        or (not gles and ((major, minor) >= (4, 2) or "GL_ARB_texture_storage" in extensions)))
    has_sync = ((gles and (major, minor) >= (3, 0))
        or (not gles and ((major, minor) >= (3, 2) or "GL_ARB_sync" in extensions)))
    return has_storage, has_sync


cdef void _pbo_ring_forget(PBORing *ring) noexcept nogil:
    cdef int i
    for i in range(PBO_RING_SIZE):
        ring.buffers[i] = 0
        ring.sizes[i] = 0
    ring.index = 0
    ring.initialized = False


cdef void _pbo_ring_delete(PBORing *ring) noexcept nogil:
    if ring.initialized:
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        glDeleteBuffers(PBO_RING_SIZE, ring.buffers)
    _pbo_ring_forget(ring)


cdef void _pbo_ring_trim(PBORing *ring, Py_ssize_t max_bytes) noexcept nogil:
    cdef int i
    cdef bint touched = False
    if not ring.initialized:
        return
    for i in range(PBO_RING_SIZE):
        if ring.buffers[i] != 0 and ring.sizes[i] > max_bytes:
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, ring.buffers[i])
            glBufferData(GL_PIXEL_UNPACK_BUFFER, 0, NULL, GL_STREAM_DRAW)
            ring.sizes[i] = 0
            touched = True
    if touched:
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)


cdef bint _pbo_ring_has_oversized(PBORing *ring, Py_ssize_t max_bytes) noexcept nogil:
    cdef int i
    if not ring.initialized:
        return False
    for i in range(PBO_RING_SIZE):
        if ring.buffers[i] != 0 and ring.sizes[i] > max_bytes:
            return True
    return False


cdef bint _pbo_ring_bind_and_upload(PBORing *ring, const void *pixels, Py_ssize_t copy_bytes) noexcept nogil:
    """Binds the next ring PBO loaded with `pixels`; caller must unbind GL_PIXEL_UNPACK_BUFFER to 0."""
    cdef int idx
    cdef int i
    cdef GLuint buf
    cdef void *mapped
    if ring == NULL or copy_bytes <= 0 or pixels == NULL:
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        return False
    if not ring.initialized:
        for i in range(PBO_RING_SIZE):
            ring.buffers[i] = 0
            ring.sizes[i] = 0
        glGenBuffers(PBO_RING_SIZE, ring.buffers)
        ring.index = 0
        ring.initialized = True
    idx = ring.index
    ring.index = (idx + 1) % PBO_RING_SIZE
    buf = ring.buffers[idx]
    if buf == 0:
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        return False
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buf)
    if glMapBufferRange != NULL and glUnmapBuffer != NULL:
        if ring.sizes[idx] < copy_bytes or (ring.sizes[idx] > PBO_MAX_RETAINED_BYTES and copy_bytes <= PBO_MAX_RETAINED_BYTES):
            glBufferData(GL_PIXEL_UNPACK_BUFFER, copy_bytes, NULL, GL_STREAM_DRAW)
            ring.sizes[idx] = copy_bytes
        mapped = glMapBufferRange(GL_PIXEL_UNPACK_BUFFER, 0, copy_bytes, MAP_WRITE_BIT | MAP_INVALIDATE_BUFFER_BIT)
        if mapped != NULL:
            memcpy(mapped, pixels, <size_t> copy_bytes)
            if glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER):
                return True
        glBufferData(GL_PIXEL_UNPACK_BUFFER, copy_bytes, pixels, GL_STREAM_DRAW)
        ring.sizes[idx] = copy_bytes
        return True
    glBufferData(GL_PIXEL_UNPACK_BUFFER, copy_bytes, pixels, GL_STREAM_DRAW)
    ring.sizes[idx] = copy_bytes
    return True

cdef enum:
    # At or below this area, switching framebuffer attachments can cost more than copying.
    RTT_COPY_THRESHOLD_PIXELS = 128 * 128

    # A pooled render-to-texture texture that hasn't been reused after this many cleanups (frames) is deleted.
    RTT_POOL_FRAMES = 60

    # The pool holds at most this many full-screen, mipmapped textures' worth of bytes.
    RTT_POOL_SCREENS = 4

RTT_POOL_FRAMES_RETENTION = RTT_POOL_FRAMES

def rtt_storage_bytes(key):
    """
    Returns the bytes of storage a render-to-texture texture with the
    rtt_pool `key` uses. Unlike the size counted in total_texture_size, which
    is the size of the texture's child in virtual pixels, this is the size of
    the texture in drawable pixels.
    """

    if key[0] == "depth":
        return key[1] * key[2] * 4

    width, height, max_level = key[1:] if len(key) == 4 else key

    rv = width * height
    level = 0

    # Count the mipmap levels as allocate_texture allocates them.
    while level < max_level and (width != 1 or height != 1):
        width = max(width >> 1, 1)
        height = max(height >> 1, 1)
        level += 1
        rv += width * height

    return rv * (8 if key[0] == "hdr" else 4)

################################################################################


class _TextureUploadQueue:
    """Weak priority queue with FIFO ties. New tickets invalidate older priorities."""

    def __init__(self):
        self.pending = weakref.WeakKeyDictionary()
        self.heap = []
        self.ticket = 0
        self.lock = threading.Lock()

    def add(self, tex, only_pending=False):
        with self.lock:
            if only_pending and tex not in self.pending:
                return
            self.ticket += 1
            entry = (tex._upload_priority(), self.ticket, weakref.ref(tex))
            self.pending[tex] = entry
            heapq.heappush(self.heap, entry)
            if len(self.heap) > 2 * len(self.pending) + 64:
                self.heap = list(self.pending.values())
                heapq.heapify(self.heap)

    def discard(self, tex):
        with self.lock:
            self.pending.pop(tex, None)

    def __len__(self):
        with self.lock:
            return len(self.pending)

    def pending_bytes(self):
        cdef Py_ssize_t total = 0
        cdef GLTexture gtex
        with self.lock:
            for tex in list(self.pending):
                gtex = <GLTexture> tex
                if not gtex.loaded:
                    total += gtex._pending_bytes()
        return total

    def pop_next(self):
        with self.lock:
            while self.heap:
                entry = heapq.heappop(self.heap)
                tex = entry[2]()
                if tex is not None and self.pending.get(tex) is entry:
                    del self.pending[tex]
                    if not tex.loaded:
                        return tex
            return None


cdef class _MeshUploadJob:
    cdef public Mesh mesh
    cdef public unsigned long long generation
    cdef public GLuint vbo
    cdef public GLsizeiptr vbo_size
    cdef public GLuint abo
    cdef public GLsizeiptr abo_size
    cdef public GLuint ibo
    cdef public GLsizeiptr ibo_size
    cdef public int points
    cdef public int triangles
    cdef void *sync
    cdef public bint ok

    def __init__(self, Mesh mesh, unsigned long long generation):
        self.mesh = mesh
        self.generation = generation
        self.vbo = 0
        self.vbo_size = 0
        self.abo = 0
        self.abo_size = 0
        self.ibo = 0
        self.ibo_size = 0
        self.points = 0
        self.triangles = 0
        self.sync = NULL
        self.ok = False


class _MeshUploadQueue:
    """Thread-safe FIFO queue of weak Mesh references awaiting static VBO/IBO pre-upload."""

    def __init__(self):
        self.pending = weakref.WeakSet()
        self.deque = collections.deque()
        self.lock = threading.Lock()

    def add(self, mesh):
        with self.lock:
            if mesh in self.pending:
                return False
            self.pending.add(mesh)
            self.deque.append(weakref.ref(mesh))
            return True

    def discard(self, mesh):
        with self.lock:
            self.pending.discard(mesh)

    def __len__(self):
        with self.lock:
            return len(self.pending)

    def __bool__(self):
        with self.lock:
            return bool(self.pending)

    def pop_next(self):
        with self.lock:
            while self.deque:
                ref = self.deque.popleft()
                mesh = ref()
                if mesh is not None and mesh in self.pending:
                    self.pending.discard(mesh)
                    return mesh
            return None


cdef class _SurfaceUploadWorker:
    cdef SDL_Window *window
    cdef SDL_GLContext context
    cdef object executor
    cdef bint bound
    cdef public bint context_failed
    cdef PBORing pbo_ring

    def __init__(self):
        cdef SDL_Window *current_window = SDL_GL_GetCurrentWindow()
        cdef SDL_GLContext current_context = SDL_GL_GetCurrentContext()
        cdef int shared = 0
        self.bound = False
        self.context_failed = False
        _pbo_ring_forget(&self.pbo_ring)
        if current_window == NULL or current_context == NULL:
            return

        SDL_GL_GetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, &shared)
        if not SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1):
            return
        try:
            self.window = SDL_CreateWindow(b"Ren'Py texture uploads", 1, 1, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN)
            if self.window != NULL:
                self.context = SDL_GL_CreateContext(self.window)
        finally:
            SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, shared)
            if not SDL_GL_MakeCurrent(current_window, current_context):
                self.close()
                raise RuntimeError("Could not restore the Ren'Py OpenGL context after creating an upload context.")

        if self.context != NULL:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Ren'Py texture upload")
        else:
            self.close()

    def __dealloc__(self):
        self.close()

    def submit(self, texture):
        if self.executor is not None:
            future = self.executor.submit(self.run, texture)
            future.add_done_callback(self.wake)
            return future

    def submit_mesh(self, job, loader):
        if self.executor is not None:
            future = self.executor.submit(self.run_mesh, job, loader)
            future.add_done_callback(self.wake)
            return future

    def wake(self, future):
        renpy.display.im.wake_texture_upload()

    def run(self, texture):
        if self.context_failed:
            return False
        if not self.bound:
            if not SDL_GL_MakeCurrent(self.window, self.context):
                self.context_failed = True
                return False
            self.bound = True
        try:
            texture.load(worker=True)
            return not (<GLTexture> texture).worker_failed and (<GLTexture> texture).worker_number != 0
        except Exception:
            return False

    def run_mesh(self, _MeshUploadJob job, TextureLoader loader):
        cdef void *sync = NULL
        if self.context_failed:
            return False
        if not self.bound:
            if not SDL_GL_MakeCurrent(self.window, self.context):
                self.context_failed = True
                return False
            self.bound = True
        try:
            result = job.mesh.upload_static_buffers_worker()
            if result is None:
                return False
            job.vbo, job.vbo_size, job.abo, job.abo_size, job.ibo, job.ibo_size, job.points, job.triangles = result
            if loader.fence_sync != NULL:
                with nogil:
                    sync = loader.fence_sync(SYNC_GPU_COMMANDS_COMPLETE, 0)
                    glFlush()
            if sync == NULL:
                with nogil:
                    glFinish()
            job.sync = sync
            job.ok = True
            return True
        except Exception:
            return False

    def has_oversized_pbos(self):
        return _pbo_ring_has_oversized(&self.pbo_ring, PBO_MAX_RETAINED_BYTES)

    def _trim_pbos(self):
        if self.bound and self.window != NULL:
            _pbo_ring_trim(&self.pbo_ring, PBO_MAX_RETAINED_BYTES)

    def trim_pbos(self):
        if self.executor is not None:
            return self.executor.submit(self._trim_pbos)

    def _unbind(self):
        if self.bound and self.window != NULL:
            _pbo_ring_delete(&self.pbo_ring)
            SDL_GL_MakeCurrent(self.window, NULL)
            self.bound = False

    def close(self):
        if self.executor is not None:
            if self.bound:
                try:
                    self.executor.submit(self._unbind).result()
                except Exception:
                    pass
            self.executor.shutdown()
            self.executor = None
        _pbo_ring_forget(&self.pbo_ring)
        self.bound = False
        if self.context != NULL:
            SDL_GL_DestroyContext(self.context)
            self.context = NULL
        if self.window != NULL:
            SDL_DestroyWindow(self.window)
            self.window = NULL


cdef class TextureLoader:

    def __init__(TextureLoader self, GL2Draw draw):
        self.allocated = set()
        self.free_list = [ ]
        self.recyclable_rtts = {}
        self.total_texture_size = 0
        self.pending_free_bytes = 0
        self.rtt_pool = { }
        self.rtt_free_list = [ ]
        self.rtt_pool_bytes = 0
        self.rtt_flush_pending = False
        self.texture_load_queue = _TextureUploadQueue()
        self.upload_inflight = collections.deque()
        self.upload_inflight_set = set()
        self.upload_inflight_bytes = 0
        self.mesh_upload_queue = _MeshUploadQueue()
        self.mesh_upload_inflight = collections.deque()
        self.mesh_upload_inflight_set = set()
        self.worker_pbo_trim_pending = False
        _pbo_ring_forget(&self.main_pbo_ring)
        self.draw = draw
        self.shadow_cache = renpy.gl2.gltf.ShadowCache(renpy.config.gltf_shadow_cache_size_mb * 1024 * 1024)
        self.environment_cache = renpy.gl2.gltf.ShadowCache(64 * 1024 * 1024)
        self.compressed_formats = set()
        self.max_samples = 0
        self.validated_fbo_formats = set()
        self.rg8_textures = False
        self.surface_storage = NULL
        self.fence_sync = NULL
        self.client_wait_sync = NULL
        self.wait_sync = NULL
        self.delete_sync = NULL
        self.flip_fences[0] = NULL
        self.flip_fences[1] = NULL
        self.flip_fence_head = 0
        self.flip_fence_count = 0
        self.msaa_fbo = 0
        self.msaa_resolve_fbo = 0
        self.msaa_cache = collections.OrderedDict()
        self.msaa_unsupported = set()
        self.rg8_textures = False
        self.upload_stats = { "steps": 0, "seconds": 0.0, "max_seconds": 0.0,
            "mipmap_seconds": 0.0, "mipmap_max_seconds": 0.0,
            "allocation_seconds": 0.0, "allocation_max_seconds": 0.0, "background_uploads": 0 }

    def init(self):
        """
        Prepares this loader to load textures into the current context. This is
        called after the context is created, and after each full reset. It
        keeps track of existing textures, which new_context forgets if the
        context was replaced.
        """

        self.shadow_cache.clear()
        self.environment_cache.clear()

        self.ftl_program = self.draw.shader_cache.get(("renpy.ftl",))

        self.max_anisotropy = 1.0

        extensions = self.draw.gl_extensions or set()
        version = self.draw.info.get("gpu_driver_version", "0.0").removeprefix("OpenGL ES ").split()[0]
        try:
            major, minor = map(int, version.split(".")[:2])
        except ValueError:
            major, minor = 0, 0
        if (("GL_EXT_texture_filter_anisotropic" in extensions or (not self.draw.gles and (major, minor) >= (4, 6)))
                and SDL_GL_GetCurrentContext() != NULL):
            glGetFloatv(MAX_TEXTURE_MAX_ANISOTROPY_EXT, &self.max_anisotropy)
            if renpy.config.gl_max_anisotropy is not None:
                self.max_anisotropy = max(1.0, min(self.max_anisotropy, float(renpy.config.gl_max_anisotropy)))
        # OpenGL ES 2.0 has no sized sRGB internal format.
        self.srgb_textures = ((major, minor) >= (3, 0) if self.draw.gles
            else "GL_EXT_texture_sRGB" in extensions or (major, minor) >= (2, 1))
        self.rg8_textures = _gl_rg8_support(self.draw.gles, major, minor, extensions)
        # Core OpenGL ES 3.2 does not guarantee renderable RGBA16F without a color-buffer float extension.
        self.hdr_targets = ((not self.draw.gles and (major, minor) >= (3, 0)) or
            bool({"GL_EXT_color_buffer_float", "GL_EXT_color_buffer_half_float"} & extensions))
        self.free_flip_fences()
        self.surface_storage = NULL
        self.fence_sync = NULL
        self.client_wait_sync = NULL
        self.wait_sync = NULL
        self.delete_sync = NULL
        has_storage, has_sync = _gl_storage_and_sync_support(self.draw.gles, major, minor, extensions)
        if SDL_GL_GetCurrentContext() != NULL:
            if has_storage:
                self.surface_storage = <TextureStorage2D> SDL_GL_GetProcAddress(b"glTexStorage2D")
            if has_sync:
                self.fence_sync = <FenceSyncFn> SDL_GL_GetProcAddress(b"glFenceSync")
                self.client_wait_sync = <ClientWaitSyncFn> SDL_GL_GetProcAddress(b"glClientWaitSync")
                self.wait_sync = <WaitSyncFn> SDL_GL_GetProcAddress(b"glWaitSync")
                self.delete_sync = <DeleteSyncFn> SDL_GL_GetProcAddress(b"glDeleteSync")
                if self.fence_sync == NULL or self.delete_sync == NULL or (
                        self.wait_sync == NULL and self.client_wait_sync == NULL):
                    self.fence_sync = NULL
                    self.client_wait_sync = NULL
                    self.wait_sync = NULL
                    self.delete_sync = NULL
        bptc = { "GL_ARB_texture_compression_bptc", "GL_EXT_texture_compression_bptc" } & extensions

        self.compressed_formats = set()
        if not renpy.uguu.gl.check_missing_functions(("glCompressedTexImage2D",)):
            if bptc:
                self.compressed_formats.update((145, 146))
            if not self.draw.gles and (major, minor) >= (2, 1) and "GL_EXT_texture_compression_s3tc" in extensions:
                self.compressed_formats.add(131)

        self.max_samples = 0
        self.msaa_unsupported = set()
        if ((major, minor) >= (3, 0) and SDL_GL_GetCurrentContext() != NULL
                and not renpy.uguu.gl.check_missing_functions(
                    ("glGetIntegerv", "glRenderbufferStorageMultisample", "glBlitFramebuffer"))):
            glGetIntegerv(GL_MAX_SAMPLES, &self.max_samples)
            if self.max_samples < 0:
                self.max_samples = 0

    def new_context(self):
        """
        Called right after the OpenGL context has been replaced, once the
        textures that could be freed have been deleted in the old context.

        Forgets the texture numbers of the old context without deleting them, as
        the old textures are gone and their numbers may name textures in the new
        context.
        """

        self.stop_uploads()
        _pbo_ring_forget(&self.main_pbo_ring)
        self.upload_inflight_bytes = 0
        self.worker_pbo_trim_pending = False

        self.generation += 1

        self.allocated = set()
        self.free_list = [ ]
        self.recyclable_rtts = {}
        self.total_texture_size = 0
        self.pending_free_bytes = 0
        self.validated_fbo_formats = set()
        self.rg8_textures = False
        self.surface_storage = NULL
        self.fence_sync = NULL
        self.client_wait_sync = NULL
        self.wait_sync = NULL
        self.delete_sync = NULL
        self.flip_fences[0] = NULL
        self.flip_fences[1] = NULL
        self.flip_fence_head = 0
        self.flip_fence_count = 0

        self.msaa_fbo = 0
        self.msaa_resolve_fbo = 0
        self.msaa_cache = collections.OrderedDict()
        self.msaa_unsupported = set()

        self.shadow_cache.clear()
        self.environment_cache.clear()
        self.rtt_pool = { }
        self.rtt_free_list = [ ]
        self.rtt_pool_bytes = 0
        self.rtt_flush_pending = False

        self.dequeue_textures()

    def free_msaa(TextureLoader self):
        """Deletes reusable multisample renderbuffers and framebuffers when a context is current."""

        if SDL_GL_GetCurrentContext() == NULL:
            return

        cdef GLuint fbo, color_rbo, depth_rbo
        for fbo, color_rbo, depth_rbo in self.msaa_cache.values():
            if fbo:
                glDeleteFramebuffers(1, &fbo)
            if color_rbo:
                glDeleteRenderbuffers(1, &color_rbo)
            if depth_rbo:
                glDeleteRenderbuffers(1, &depth_rbo)
        self.msaa_cache.clear()
        self.msaa_fbo = 0
        if self.msaa_resolve_fbo:
            glDeleteFramebuffers(1, &self.msaa_resolve_fbo)
            self.msaa_resolve_fbo = 0

    cdef bint bind_msaa_fbo(TextureLoader self, int samples, GLenum color_format, int tw, int th, bint need_depth):
        """Binds a reusable multisample framebuffer matching the target size and format, or returns False."""

        if samples > self.max_samples:
            samples = self.max_samples
        if samples <= 1:
            return False

        unsupported_key = (samples, color_format, need_depth)
        if unsupported_key in self.msaa_unsupported:
            return False

        config = (samples, color_format, tw, th, need_depth)
        entry = self.msaa_cache.get(config)
        cdef GLuint fbo = 0
        cdef GLuint color_rbo = 0
        cdef GLuint depth_rbo = 0
        cdef GLuint old_fbo, old_color, old_depth

        if entry is not None:
            self.msaa_cache.move_to_end(config)
            fbo, color_rbo, depth_rbo = entry
            self.msaa_fbo = fbo
            self.draw.change_fbo(fbo)
            return True

        glGenFramebuffers(1, &fbo)
        glGenRenderbuffers(1, &color_rbo)

        self.draw.change_fbo(fbo)
        glBindRenderbuffer(GL_RENDERBUFFER, color_rbo)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, color_format, tw, th)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color_rbo)

        if need_depth:
            glGenRenderbuffers(1, &depth_rbo)
            glBindRenderbuffer(GL_RENDERBUFFER, depth_rbo)
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, tw, th)
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rbo)

        glBindRenderbuffer(GL_RENDERBUFFER, 0)

        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            renpy.display.log.write(
                "gl_msaa: %dx MSAA framebuffer incomplete for %dx%d target; falling back to single-sample.",
                samples, tw, th)
            self.msaa_unsupported.add(unsupported_key)
            self.draw.change_fbo(self.draw.fbo)
            if depth_rbo:
                glDeleteRenderbuffers(1, &depth_rbo)
            if color_rbo:
                glDeleteRenderbuffers(1, &color_rbo)
            if fbo:
                glDeleteFramebuffers(1, &fbo)
            self.msaa_fbo = 0
            return False

        while len(self.msaa_cache) >= 4:
            _old_key, (old_fbo, old_color, old_depth) = self.msaa_cache.popitem(last=False)
            if old_fbo:
                glDeleteFramebuffers(1, &old_fbo)
            if old_color:
                glDeleteRenderbuffers(1, &old_color)
            if old_depth:
                glDeleteRenderbuffers(1, &old_depth)

        self.msaa_cache[config] = (fbo, color_rbo, depth_rbo)
        self.msaa_fbo = fbo
        return True

    def dequeue_textures(self):
        """
        Empties the queue of textures to load ahead of time. A texture still
        waiting to be loaded is loaded when it's drawn instead.
        """

        self.finish_upload()
        self.texture_load_queue = _TextureUploadQueue()
        self.mesh_upload_queue = _MeshUploadQueue()

    def stop_uploads(self):
        self.finish_upload()
        if self.upload_worker is not None:
            self.upload_worker.close()
            self.upload_worker = None
        self.upload_unavailable = False

    cdef void free_flip_fences(TextureLoader self):
        cdef int i
        cdef void *old
        if self.delete_sync != NULL and SDL_GL_GetCurrentContext() != NULL:
            for i in range(self.flip_fence_count):
                old = self.flip_fences[(self.flip_fence_head + i) & 1]
                if old != NULL:
                    self.delete_sync(old)
        self.flip_fences[0] = NULL
        self.flip_fences[1] = NULL
        self.flip_fence_head = 0
        self.flip_fence_count = 0

    def pace_frame(TextureLoader self):
        """Keep at most two frames queued on headless offscreen drivers without swapchain backpressure."""
        if (self.fence_sync == NULL or self.client_wait_sync == NULL
                or self.delete_sync == NULL or SDL_GL_GetCurrentContext() == NULL):
            return
        cdef void *fence = self.fence_sync(SYNC_GPU_COMMANDS_COMPLETE, 0)
        if fence == NULL:
            return
        cdef void *old
        cdef ClientWaitSyncFn client_wait_sync = self.client_wait_sync
        cdef DeleteSyncFn delete_sync = self.delete_sync
        if self.flip_fence_count == 2:
            old = self.flip_fences[self.flip_fence_head]
            with nogil:
                client_wait_sync(old, SYNC_FLUSH_COMMANDS_BIT, 2000000000)
                delete_sync(old)
            self.flip_fences[self.flip_fence_head] = fence
            self.flip_fence_head = (self.flip_fence_head + 1) & 1
        else:
            self.flip_fences[(self.flip_fence_head + self.flip_fence_count) & 1] = fence
            self.flip_fence_count += 1

    def quit(self):
        """
        Gets rid of this TextureLoader.
        """

        self.stop_uploads()
        if SDL_GL_GetCurrentContext() != NULL:
            _pbo_ring_delete(&self.main_pbo_ring)
        else:
            _pbo_ring_forget(&self.main_pbo_ring)
        self.upload_inflight_bytes = 0
        self.worker_pbo_trim_pending = False
        self.free_flip_fences()
        self.shadow_cache.clear()
        self.environment_cache.clear()
        self.free_msaa()
        cdef GLuint texnums[1]

        for texture_number in self.allocated:
            texnums[0] = texture_number
            glDeleteTextures(1, texnums)

        self.allocated = set()
        self.free_list = []
        self.recyclable_rtts = {}
        self.rtt_pool = { }
        self.rtt_free_list = [ ]
        self.rtt_pool_bytes = 0
        self.rtt_flush_pending = False
        self.total_texture_size = 0
        self.pending_free_bytes = 0

    def get_texture_size(self):
        """
        Returns the amount of memory locked up in textures.
        """

        return self.total_texture_size, len(self.allocated)

    def pending_upload_bytes(self):
        return self.texture_load_queue.pending_bytes() + self.upload_inflight_bytes

    def get_diagnostics(self):
        """Snapshots live GPU allocations and pending uploads without retaining their textures."""

        pending_free_textures = len(self.free_list) + len(self.rtt_free_list)
        for bucket in self.recyclable_rtts.values():
            pending_free_textures += len(bucket)
        return dict(self.upload_stats, allocated_bytes=self.total_texture_size,
            allocated_textures=len(self.allocated), pending_textures=len(self.texture_load_queue)
            + len(self.upload_inflight), pending_upload_bytes=self.pending_upload_bytes(),
            pending_free_bytes=self.pending_free_bytes, pending_free_textures=pending_free_textures)

    def load_one_surface(self, surf, bl, bt, br, bb, properties):
        """
        Converts a surface into a texture.
        """

        size = surf.get_size()

        rv = Texture(size, self)
        rv.from_surface(surf, properties)

        if bl or bt or br or bb:

            rv.bl = bl
            rv.bt = bt
            rv.br = br
            rv.bb = bb

            w, h = size

            pw = w - bl - br
            ph = h - bt - bb

            if (w and h):

                mesh = Mesh2.texture_rectangle(
                    0.0, 0.0, pw, ph,
                    1.0 * bl / w, 1.0 * bt / h, 1.0 - 1.0 * br / w, 1.0 - 1.0 * bb / h)
            else:
                mesh = Mesh2.texture_rectangle(
                    0.0, 0.0, pw, ph,
                    0.0, 0.0, 0.0, 0.0)


            old_rv = rv
            rv = GL2Model((pw, ph), mesh, ("renpy.texture",) )
            rv.set_texture(0, old_rv)

        return rv

    def texture_axis(self, length, limit, border):
        """
        Splits `length` up into multiple textures.

        This returns a series of (offset, width, left/top border, right/bottom border) tuples.
        """

        if length <= limit:
            return [ (0, length, 0, 0) ]

        elif length <= 2 * (limit - border):

            right = length // 2
            left = length - right

            return [ (0, left, 0, border), (left, right, border, 0) ]

        else:
            tiles = math.ceil(1.0 * length / (limit - 2 * border))
            tile_length = length / tiles
            tiles = int(tiles)

            rv = [ ]

            for i in range(tiles):
                start = int(i * tile_length)
                end = int((i + 1) * tile_length)

                if i > 0:
                    left = border
                else:
                    left = 0

                if i < tiles - 1:
                    right = border
                else:
                    right = 0

                rv.append((start, end - start, left, right))

        return rv


    def load_surface(self, surf, properties):
        if isinstance(surf, renpy.display.im.CompressedImage):
            rv = Texture(surf.get_size(), self)
            rv.from_compressed(surf, properties)
            return rv

        if isinstance(surf, RG8Image):
            if (self.rg8_textures and not properties.get("srgb", False)
                    and surf.width <= self.max_texture_width and surf.height <= self.max_texture_height):
                rv = Texture(surf.get_size(), self)
                rv.from_rg8(surf, properties)
                return rv
            surf = surf.to_surface()
            properties = dict(properties)
            properties.pop("rg8", None)
        elif isinstance(surf, Surface) and properties.get("rg8", False):
            w, h = surf.get_size()
            if (self.rg8_textures and not properties.get("srgb", False)
                    and w <= self.max_texture_width and h <= self.max_texture_height):
                packed = pack_rg8(surf)
                if packed is not None:
                    rv = Texture((w, h), self)
                    rv.from_rg8(packed, properties)
                    return rv
            properties = dict(properties)
            properties.pop("rg8", None)

        border = 1

        size = surf.get_size()
        w, h = size

        if (w <= self.max_texture_width) and (h <= self.max_texture_height):
            return self.load_one_surface(surf, 0, 0, 0, 0, properties)

        htiles = self.texture_axis(w, self.max_texture_width, border)
        vtiles = self.texture_axis(h, self.max_texture_height, border)

        rv = renpy.display.render.Render(w, h)

        for ty, th, bt, bb in vtiles:
            for tx, tw, bl, br in htiles:
                ss = surf.subsurface((tx - bl, ty - bt, tw + bl + br, th + bt + bb))
                t = self.load_one_surface(ss, bl, bt, br, bb, properties)
                rv.blit(t, (tx, ty))

        return rv

    def take_freed(self, storage):
        """
        Reuse matching storage freed this frame before taking it from the bounded pool.
        """

        if storage is None:
            return 0
        bucket = self.recyclable_rtts.get(storage)
        if bucket:
            number, texture_size = bucket.pop()
            if not bucket:
                del self.recyclable_rtts[storage]
            self.pending_free_bytes = max(0, self.pending_free_bytes - texture_size)
            self.allocated.discard(number)
            return number

        return self.take_pooled_texture(storage)

    def render_to_texture(self, what, properties, oversample=1.0):
        """
        Renders `what` to a texture.
        """

        rv = Texture(what.get_size(), self)
        rv.from_render(what, properties, oversample)
        return rv


    def cleanup(self, limit=0, flush=False, expire_pool=True):
        """
        This is called once per frame, to free textures that are no longer used.

        If `limit` is positive, queued deletions are bounded by `limit` bytes
        per call (with a burst valve when pending deletions accumulate), while
        `flush=True` deletes everything including the RTT reuse pool.

        Freed render-to-texture textures go into rtt_pool, to be drawn into
        again by later frames, while the pool has room. Pooled textures that
        haven't been reused for RTT_POOL_FRAMES cleanups are deleted, as is the
        whole pool if `flush` is true. When `expire_pool` is false (such as
        idle chunked cleanup), pooled textures are kept until the next frame
        cleanup.

        With no OpenGL context current, the deletions couldn't take effect, so
        the textures stay queued: they're deleted once the context is current
        again, or forgotten by new_context if it was replaced. A flush
        requested then happens at the next cleanup.
        """

        if (self.free_list or self.recyclable_rtts or self.rtt_free_list or self.rtt_pool) and SDL_GL_GetCurrentContext() == NULL:
            self.rtt_flush_pending = self.rtt_flush_pending or flush
            return

        flush = flush or self.rtt_flush_pending
        self.rtt_flush_pending = False

        if expire_pool or flush:
            self.cleanup_count += 1

            # Expire pooled textures that weren't reused.
            for key in list(self.rtt_pool):
                entries = self.rtt_pool[key]
                kept = [ ]

                for entry in entries:
                    number, size, pooled = entry

                    if flush or self.cleanup_count - pooled >= RTT_POOL_FRAMES:
                        self.delete_texture(number)
                        self.rtt_pool_bytes -= rtt_storage_bytes(key)
                        self.total_texture_size -= size
                    else:
                        kept.append(entry)

                if kept:
                    self.rtt_pool[key] = kept
                else:
                    del self.rtt_pool[key]

        if flush:
            limit = 0
        elif limit > 0 and self.pending_free_bytes > max(limit * 4, 256 * 1024 * 1024):
            limit = max(limit, self.pending_free_bytes - 128 * 1024 * 1024)

        freed = 0
        count = 0

        for texture_number, _storage, texture_size in self.free_list:
            if limit > 0 and freed >= limit:
                break

            self.delete_texture(texture_number)
            self.pending_free_bytes = max(0, self.pending_free_bytes - texture_size)
            freed += texture_size
            count += 1

        del self.free_list[:count]

        # Both kinds of render target share the pool's byte budget and expiry.
        for number, key, size in self.rtt_free_list:
            self.recyclable_rtts.setdefault(key, []).append((number, size))
        self.rtt_free_list = [ ]

        pool_limit = self.rtt_pool_limit()
        if (limit == 0 or freed < limit) and self.recyclable_rtts:
            for storage, bucket in list(self.recyclable_rtts.items()):
                rcount = 0
                storage_bytes = rtt_storage_bytes(storage)
                for texture_number, texture_size in bucket:
                    if limit > 0 and freed >= limit:
                        break
                    if not flush and storage_bytes <= pool_limit:
                        while self.rtt_pool_bytes + storage_bytes > pool_limit:
                            evict_key = None
                            evict_pooled = self.cleanup_count
                            for pkey, pentries in self.rtt_pool.items():
                                if pentries and pentries[0][2] < evict_pooled:
                                    evict_pooled = pentries[0][2]
                                    evict_key = pkey
                            if evict_key is None:
                                break
                            pentries = self.rtt_pool[evict_key]
                            evict_num, evict_size, _ = pentries.pop(0)
                            if not pentries:
                                del self.rtt_pool[evict_key]
                            self.delete_texture(evict_num)
                            self.rtt_pool_bytes -= rtt_storage_bytes(evict_key)
                            self.total_texture_size -= evict_size
                        if self.rtt_pool_bytes + storage_bytes <= pool_limit:
                            self.rtt_pool.setdefault(storage, []).append((texture_number, texture_size, self.cleanup_count))
                            self.rtt_pool_bytes += storage_bytes
                            self.total_texture_size += texture_size
                        else:
                            self.delete_texture(texture_number)
                            freed += texture_size
                    else:
                        self.delete_texture(texture_number)
                        freed += texture_size
                    self.pending_free_bytes = max(0, self.pending_free_bytes - texture_size)
                    rcount += 1
                if rcount >= len(bucket):
                    del self.recyclable_rtts[storage]
                elif rcount:
                    del bucket[:rcount]
                if limit > 0 and freed >= limit:
                    break

        if not self.free_list and not self.recyclable_rtts and not self.rtt_free_list:
            self.pending_free_bytes = 0

        if SDL_GL_GetCurrentContext() != NULL and (flush or (not self.texture_load_queue and not self.upload_inflight)):
            _pbo_ring_trim(&self.main_pbo_ring, 0 if flush else PBO_MAX_RETAINED_BYTES)

    def rtt_pool_limit(self):
        """
        Returns the most bytes of storage rtt_pool may hold: RTT_POOL_SCREENS
        mipmapped textures the size of the drawable area.
        """

        w, h = self.draw.drawable_size or (0, 0)
        return int(RTT_POOL_SCREENS * w * h * 4 * 1.34)

    cdef void delete_texture(self, GLuint number):
        """
        Deletes the texture `number`, and stops tracking it as allocated.
        """

        cdef GLuint texnums[1]

        texnums[0] = number
        glDeleteTextures(1, texnums)

        if number not in self.allocated and number:
            print("Leaking texture:", number)

        self.allocated.discard(number)

    cdef GLuint take_pooled_texture(self, object key):
        """
        Removes a texture from rtt_pool that was allocated with `key`, and
        returns its number, or 0 if there is none. Its size is removed from
        total_texture_size, as allocating it again adds it back.
        """

        entries = self.rtt_pool.get(key)

        if not entries:
            return 0

        number, size, pooled = entries.pop()

        if not entries:
            del self.rtt_pool[key]

        self.rtt_pool_bytes -= rtt_storage_bytes(key)
        self.total_texture_size -= size

        return number


    def queue_mesh(self, mesh):
        """Queues a static Mesh3 for background VBO/IBO pre-upload."""
        if os.environ.get("RENPY_GL_PREUPLOAD_MESHES") == "0":
            return False
        if self.draw is None or self.draw.state_cache is None:
            return False
        if not isinstance(mesh, Mesh):
            return False
        cdef Mesh m = <Mesh> mesh
        if not m.can_preupload(self.draw.state_cache.buffer_generation):
            return False
        if m in self.mesh_upload_inflight_set:
            return False
        return self.mesh_upload_queue.add(m)

    def drain_mesh_uploads(self):
        """Commits completed worker-uploaded mesh VBOs/IBOs on the main thread."""
        return self._drain_completed_mesh_uploads()

    def ready_one_texture(self):
        """
        Called by GL2Draw to implement ready_one_texture.
        """

        cdef bint made_progress = self._drain_completed_uploads()
        if self._drain_completed_mesh_uploads():
            made_progress = True
        cdef Py_ssize_t chunk_size = max(0, renpy.config.texture_upload_chunk_size)
        cdef Py_ssize_t worker_threshold = WORKER_THRESHOLD_PIXELS
        cdef double now = time.perf_counter()
        cdef double small_deadline = now + 0.002
        cdef bint expensive = bool(getattr(renpy.game.interface, "tasks_expensive", True))
        cdef double chunk_deadline = now + (0.006 if expensive else 0.0025)
        cdef GLTexture tex
        cdef Py_ssize_t pixels
        cdef Py_ssize_t inflight_bytes
        cdef int prev_y
        cdef bint was_uploading
        cdef bint use_worker = (
            not self.upload_unavailable
            and not self.draw.gles
            and (renpy.windows or renpy.linux)
        )
        cdef Mesh mesh
        cdef unsigned long long generation

        while True:
            tex = self.texture_load_queue.pop_next()
            if tex is None:
                # Pump static mesh VBO/IBO pre-uploads once textures are queued/done.
                if os.environ.get("RENPY_GL_PREUPLOAD_MESHES") != "0" and self.draw is not None and self.draw.state_cache is not None:
                    generation = self.draw.state_cache.buffer_generation
                    while True:
                        mesh = self.mesh_upload_queue.pop_next()
                        if mesh is None:
                            break
                        if not mesh.can_preupload(generation) or mesh in self.mesh_upload_inflight_set:
                            continue
                        if use_worker:
                            if len(self.upload_inflight) + len(self.mesh_upload_inflight) >= UPLOAD_WORKER_MAX_INFLIGHT:
                                self.mesh_upload_queue.add(mesh)
                                break
                            if self.upload_worker is None:
                                self.upload_worker = renpy.gl2.gl2texture._SurfaceUploadWorker()
                            submit_mesh = getattr(self.upload_worker, "submit_mesh", None)
                            if callable(submit_mesh):
                                job = _MeshUploadJob(mesh, generation)
                                future = submit_mesh(job, self)
                                if future is not None:
                                    self.mesh_upload_inflight.append((future, job))
                                    self.mesh_upload_inflight_set.add(mesh)
                                    made_progress = True
                                    continue
                                self.upload_unavailable = True
                                use_worker = False
                        if mesh.preupload_buffers(self.draw.state_cache):
                            made_progress = True
                        if time.perf_counter() >= small_deadline:
                            break
                if (not self.upload_inflight and not self.mesh_upload_inflight
                        and self.upload_worker is not None and not self.worker_pbo_trim_pending):
                    has_oversized = getattr(self.upload_worker, "has_oversized_pbos", None)
                    trim_pbos = getattr(self.upload_worker, "trim_pbos", None)
                    if callable(has_oversized) and callable(trim_pbos) and has_oversized():
                        self.worker_pbo_trim_pending = True
                        trim_pbos()
                if not made_progress and (self.free_list or self.recyclable_rtts):
                    self.cleanup(renpy.config.texture_free_chunk_size, expire_pool=False)
                return made_progress

            if tex.loaded or tex in self.upload_inflight_set:
                continue

            pixels = <Py_ssize_t> tex.width * <Py_ssize_t> tex.height

            if (not self.upload_unavailable and not self.draw.gles and (renpy.windows or renpy.linux)
                and (tex.surface is not None or tex.rg8_image is not None) and not tex.uploading and pixels >= worker_threshold
                and (tex.rg8_image is not None or tex.properties.get("premultiplied", False) or tex.surface.opaque
                     or not tex.properties.get("srgb", False))):
                if len(self.upload_inflight) + len(self.mesh_upload_inflight) >= UPLOAD_WORKER_MAX_INFLIGHT:
                    self.texture_load_queue.add(tex)
                    return made_progress
                if self.upload_worker is None:
                    self.upload_worker = renpy.gl2.gl2texture._SurfaceUploadWorker()
                future = self.upload_worker.submit(tex)
                if future is not None:
                    inflight_bytes = tex._pending_bytes()
                    self.upload_inflight.append((future, tex, inflight_bytes))
                    self.upload_inflight_set.add(tex)
                    self.upload_inflight_bytes += inflight_bytes
                    self.worker_pbo_trim_pending = False
                    made_progress = True
                    if len(self.upload_inflight) + len(self.mesh_upload_inflight) < UPLOAD_WORKER_MAX_INFLIGHT:
                        continue
                    return True
                self.upload_unavailable = True

            if (not expensive and not chunk_size
                    and not tex.uploading and tex.compressed is None and pixels >= 256 * 1024
                    and not tex.urgent):
                self.texture_load_queue.add(tex)
                return made_progress

            while not tex.loaded:
                prev_y = tex.upload_y
                was_uploading = tex.uploading
                tex.load(partial=True)
                made_progress = True
                if tex.loaded:
                    break
                if not tex.uploading or (was_uploading and tex.upload_y == prev_y):
                    break
                if time.perf_counter() >= chunk_deadline:
                    break

            if not tex.loaded:
                self.texture_load_queue.add(tex)
                return True
            # Keep pumping small sync uploads within 2ms so they don't leave the upload worker idle for a frame.
            if self.upload_unavailable or self.draw.gles or not (renpy.windows or renpy.linux) or pixels >= worker_threshold:
                return True
            if time.perf_counter() >= small_deadline:
                return True

    cdef bint _drain_completed_uploads(TextureLoader self):
        cdef bint drained = False
        cdef Py_ssize_t inflight_bytes
        while self.upload_inflight:
            future, texture, inflight_bytes = self.upload_inflight[0]
            if not future.done():
                break
            self.upload_inflight.popleft()
            self.upload_inflight_set.discard(texture)
            try:
                ok = bool(future.result())
            except Exception:
                ok = False
            self._commit_upload(<GLTexture> texture, ok, inflight_bytes)
            drained = True
        return drained

    def finish_upload(self, bint wait=True, object target=None):
        cdef Py_ssize_t inflight_bytes
        cdef bint found = False
        cdef int i

        if target is not None:
            if target not in self.upload_inflight_set:
                return
            for i in range(len(self.upload_inflight)):
                future, tex, inflight_bytes = self.upload_inflight[i]
                if tex is target:
                    if future.cancel():
                        del self.upload_inflight[i]
                        self.upload_inflight_set.discard(target)
                        self.upload_inflight_bytes = max(0, self.upload_inflight_bytes - inflight_bytes)
                        return
                    found = True
                    break
            if not found:
                return
            while self.upload_inflight:
                future, tex, inflight_bytes = self.upload_inflight.popleft()
                self.upload_inflight_set.discard(tex)
                try:
                    ok = bool(future.result())
                except Exception:
                    ok = False
                self._commit_upload(<GLTexture> tex, ok, inflight_bytes)
                if tex is target:
                    return
            return

        if not wait:
            self._drain_completed_uploads()
            self._drain_completed_mesh_uploads()
            return

        # Cancel queued-but-unstarted uploads from the back before draining running ones.
        while self.upload_inflight:
            future, tex, inflight_bytes = self.upload_inflight[-1]
            if future.cancel():
                self.upload_inflight.pop()
                self.upload_inflight_set.discard(tex)
                self.upload_inflight_bytes = max(0, self.upload_inflight_bytes - inflight_bytes)
            else:
                break

        while self.upload_inflight:
            future, tex, inflight_bytes = self.upload_inflight.popleft()
            self.upload_inflight_set.discard(tex)
            try:
                ok = bool(future.result())
            except Exception:
                ok = False
            self._commit_upload(<GLTexture> tex, ok, inflight_bytes)

        while self.mesh_upload_inflight:
            future, job = self.mesh_upload_inflight[-1]
            if future.cancel():
                self.mesh_upload_inflight.pop()
                self.mesh_upload_inflight_set.discard((<_MeshUploadJob> job).mesh)
            else:
                break

        while self.mesh_upload_inflight:
            future, job = self.mesh_upload_inflight.popleft()
            self.mesh_upload_inflight_set.discard((<_MeshUploadJob> job).mesh)
            try:
                ok = bool(future.result())
            except Exception:
                ok = False
            self._commit_mesh_upload(job, ok)

    cdef void _commit_upload(TextureLoader self, GLTexture texture, bint ok, Py_ssize_t inflight_bytes):
        cdef void *sync = texture.worker_sync
        texture.worker_sync = NULL
        cdef GLuint worker_number = texture.worker_number
        texture.worker_number = 0
        cdef bint has_ctx = SDL_GL_GetCurrentContext() != NULL
        cdef GLuint texnums[1]

        if sync != NULL and has_ctx:
            if ok and self.wait_sync != NULL:
                self.wait_sync(sync, 0, TIMEOUT_IGNORED)
            elif self.client_wait_sync != NULL:
                self.client_wait_sync(sync, SYNC_FLUSH_COMMANDS_BIT, 1000000000)
            self.delete_sync(sync)

        if ok and worker_number != 0 and not texture.loaded:
            texture.set_number(worker_number)
            if texture.worker_allocated_size is not None:
                self.total_texture_size += texture.worker_allocated_size
                texture.properties["allocated_size"] = texture.worker_allocated_size
            texture.loaded = True
            texture.surface = None
            texture.rg8_image = None
            self.texture_load_queue.discard(texture)
            stats = self.upload_stats
            stats["background_uploads"] += 1
            if texture.worker_alloc_seconds:
                stats["allocation_seconds"] += texture.worker_alloc_seconds
                stats["allocation_max_seconds"] = max(stats["allocation_max_seconds"], texture.worker_alloc_seconds)
            if texture.worker_mipmap_seconds:
                stats["mipmap_seconds"] += texture.worker_mipmap_seconds
                stats["mipmap_max_seconds"] = max(stats["mipmap_max_seconds"], texture.worker_mipmap_seconds)
            if texture.worker_upload_seconds:
                stats["steps"] += 1
                stats["seconds"] += texture.worker_upload_seconds
                stats["max_seconds"] = max(stats["max_seconds"], texture.worker_upload_seconds)
        else:
            if worker_number != 0 and has_ctx:
                texnums[0] = worker_number
                glDeleteTextures(1, texnums)
            if self.upload_worker is None or getattr(self.upload_worker, "context_failed", False):
                self.upload_unavailable = True
            if not texture.loaded:
                self.texture_load_queue.add(texture)

        texture.worker_allocated_size = None
        texture.worker_alloc_seconds = 0.0
        texture.worker_mipmap_seconds = 0.0
        texture.worker_upload_seconds = 0.0
        texture.worker_failed = False

        self.upload_inflight_bytes = max(0, self.upload_inflight_bytes - inflight_bytes)
        renpy.display.im.notify_upload_progress()

    cdef bint _drain_completed_mesh_uploads(TextureLoader self):
        cdef bint drained = False
        while self.mesh_upload_inflight:
            future, job = self.mesh_upload_inflight[0]
            if not future.done():
                break
            self.mesh_upload_inflight.popleft()
            self.mesh_upload_inflight_set.discard((<_MeshUploadJob> job).mesh)
            try:
                ok = bool(future.result())
            except Exception:
                ok = False
            self._commit_mesh_upload(job, ok)
            drained = True
        return drained

    cdef void _commit_mesh_upload(TextureLoader self, object job_obj, bint ok):
        cdef _MeshUploadJob job = <_MeshUploadJob> job_obj
        cdef void *sync = job.sync
        job.sync = NULL
        cdef GLuint vbo = job.vbo
        cdef GLuint abo = job.abo
        cdef GLuint ibo = job.ibo
        job.vbo = 0
        job.abo = 0
        job.ibo = 0
        cdef bint has_ctx = SDL_GL_GetCurrentContext() != NULL
        cdef GLuint bufnums[1]
        cdef bint committed = False
        cdef bint same_gen = (
            self.draw is not None
            and self.draw.state_cache is not None
            and job.generation == self.draw.state_cache.buffer_generation
        )

        if sync != NULL and has_ctx:
            if ok and self.wait_sync != NULL:
                self.wait_sync(sync, 0, TIMEOUT_IGNORED)
            elif self.client_wait_sync != NULL:
                self.client_wait_sync(sync, SYNC_FLUSH_COMMANDS_BIT, 1000000000)
            self.delete_sync(sync)

        if ok and job.ok and same_gen and job.mesh is not None:
            committed = job.mesh.commit_preuploaded_buffers(
                self.draw.state_cache,
                job.generation,
                vbo, job.vbo_size,
                abo, job.abo_size,
                ibo, job.ibo_size,
                job.points, job.triangles,
            )

        if not committed and same_gen and has_ctx:
            if vbo:
                bufnums[0] = vbo
                glDeleteBuffers(1, bufnums)
            if abo:
                bufnums[0] = abo
                glDeleteBuffers(1, bufnums)
            if ibo:
                bufnums[0] = ibo
                glDeleteBuffers(1, bufnums)

        if not ok and (self.upload_worker is None or getattr(self.upload_worker, "context_failed", False)):
            self.upload_unavailable = True

cdef class GLTexture(GL2Model):
    """
    This class represents an OpenGL texture that needs to be loaded by
    Ren'Py. It's responsible for handling deferred loading of textures,
    and using the Python reference counting system to free textures that
    are no longer required.
    """

    def __init__(GLTexture self, size, TextureLoader loader, generate=False):

        cdef unsigned char *pixels
        cdef unsigned char *data
        cdef unsigned char *p
        cdef GLuint number

        width, height = size

        GL2Model.__init__(self, size, None, ("renpy.texture",), None)

        # The number of the OpenGL texture this texture object
        # represents.
        self.number = 0
        self.generation = loader.generation

        # True if the texture has been loaded into OpenGL, False otherwise.
        self.loaded = False
        self._urgent = False

        # Used for loading surfaces.
        self.surface = None
        self.rg8_image = None

        # The oversample this was rendered at, when created by from_render.
        self.render_oversample = None

        # How to transform texture coordinates into this texture, if it was cropped.
        self.to_crop = (0.0, 0.0, 1.0, 1.0)

        # Update the loader.
        self.loader = loader

        self.depth_texture = None
        self.compressed = None
        self.storage = None
        self.rtt_pool_key = None

        # Borders.
        self.bl = 0
        self.bt = 0
        self.br = 0
        self.bb = 0

        # States used by gl2unfiorm.
        self.wrap_s = GL_CLAMP_TO_EDGE
        self.wrap_r = GL_CLAMP_TO_EDGE
        self.wrap_t = GL_CLAMP_TO_EDGE
        self.anisotropy = loader.max_anisotropy
        self.mag_filter = GL_LINEAR
        self.min_filter = GL_LINEAR
        self.default_mag_filter = GL_LINEAR
        self.default_min_filter = GL_LINEAR

        if renpy.emscripten and generate:
            # Generate a texture name to access video frames for web
            glGenTextures(1, &number)
            self.set_number(number)
            self.loaded = True
            self.mesh = Mesh2.texture_rectangle(
                0.0, 0.0, width, height,
                0.0, 0.0, 1.0, 1.0,
                )
            self.properties = {
                "mipmap" : self.should_have_mipmaps({}),
                }

    def should_have_mipmaps(GLTexture self, properties):
        """
        Returns true if this texture has mipmaps (or will have mipmaps
        when it's loaded).
        """

        rv = properties.get("mipmap", renpy.config.mipmap)

        if rv == "auto":
            rv = renpy.display.draw.auto_mipmap

        return rv

    cdef bint has_mipmaps(self):
        return self.properties["mipmap"]

    cdef Py_ssize_t _pending_bytes(GLTexture self):
        if self.loaded:
            return 0
        if self.rg8_image is not None:
            return <Py_ssize_t> self.width * <Py_ssize_t> self.height * 2
        if self.surface is not None:
            return <Py_ssize_t> self.width * <Py_ssize_t> self.height * 4
        if self.compressed is not None:
            if isinstance(self.compressed, renpy.display.im.HDRImage):
                return self.compressed.get_texture_size(False)
            return self.compressed.compressed_size
        return 0

    @property
    def urgent(self):
        return self._urgent

    @urgent.setter
    def urgent(self, value):
        if self._urgent != value:
            self._urgent = value
            self.loader.texture_load_queue.add(self, only_pending=True)

    def _upload_priority(GLTexture self):
        """Prioritize an already-started chunked upload, then the cheapest GPU transfer."""

        cdef Py_ssize_t cost
        cdef bint mipmap = self.properties.get("mipmap", False) if self.properties else False

        if self.compressed is not None:
            if isinstance(self.compressed, renpy.display.im.HDRImage):
                cost = self.compressed.get_texture_size(mipmap)
            else:
                cost = self.compressed.compressed_size
        elif self.rg8_image is not None:
            cost = <Py_ssize_t> self.width * <Py_ssize_t> self.height * (3 if mipmap else 2)
        else:
            cost = <Py_ssize_t> self.width * <Py_ssize_t> self.height * (6 if mipmap else 4)

        return (0 if self.uploading else 1, 0 if self.urgent else 1, cost)

    def get_number(GLTexture self):
        return self.number if renpy.emscripten else None

    def from_surface(GLTexture self, surface, properties):
        """
        Called to indicate this texture should be loaded from a surface.
        """

        self.surface = surface
        self.rg8_image = None
        self.properties = dict(properties)
        self.properties["mipmap"] = self.should_have_mipmaps(properties)

        self.mesh = Mesh2.texture_rectangle(
            0.0, 0.0, self.width, self.height,
            0.0, 0.0, 1.0, 1.0,
            )

        self.loader.texture_load_queue.add(self)

    def from_rg8(GLTexture self, RG8Image rg8, properties):
        """
        Called to indicate this texture should be uploaded from a packed 2-channel RG8Image.
        """

        self.rg8_image = rg8
        self.surface = None
        self.properties = dict(properties)
        self.properties["rg8"] = True
        self.properties["premultiplied"] = True
        self.properties["mipmap"] = self.should_have_mipmaps(properties)

        self.mesh = Mesh2.texture_rectangle(
            0.0, 0.0, self.width, self.height,
            0.0, 0.0, 1.0, 1.0,
            )

        self.loader.texture_load_queue.add(self)

    def from_compressed(GLTexture self, image, properties):
        """
        Called to indicate this texture should be loaded from a CompressedImage.
        """

        self.compressed = image
        self.properties = dict(properties)
        is_hdr = isinstance(image, renpy.display.im.HDRImage)
        if is_hdr:
            if not self.loader.hdr_targets:
                raise RuntimeError("Radiance HDR textures require half-float texture support on this renderer.")
            if properties.get("srgb", False):
                raise ValueError("Radiance HDR pixels are linear and cannot use sRGB storage.")
            if image.width > self.loader.max_texture_width or image.height > self.loader.max_texture_height:
                raise ValueError("Radiance HDR image exceeds the renderer's maximum texture dimensions.")
        self.properties["mipmap"] = self.should_have_mipmaps(properties) and (is_hdr or len(image.levels) > 1)
        self.properties["compressed_size"] = 0

        self.mesh = Mesh2.texture_rectangle(
            0.0, 0.0, self.width, self.height,
            0.0, 0.0, 1.0, 1.0,
            )

        self.loader.texture_load_queue.add(self)

    def load_gltexture_compressed(GLTexture self):
        """
        Uploads the compressed mipmap levels of this texture without decoding them.
        """

        cdef GLuint number
        cdef const char *data
        cdef int width
        cdef int height
        cdef int level
        cdef int max_level
        cdef Py_ssize_t offset
        cdef Py_ssize_t length

        if self.loaded:
            return

        image = self.compressed
        data = image.data
        is_hdr = isinstance(image, renpy.display.im.HDRImage)
        internal_format = GL_RGBA16F if is_hdr else COMPRESSED_FORMATS[image.vk_format]
        if not is_hdr and self.properties.get("srgb", False):
            # GL_COMPRESSED_SRGB_S3TC_DXT1_EXT or GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM.
            internal_format = 0x8C4C if image.vk_format == 131 else 0x8E8D

        max_level = min(len(image.levels) - 1, renpy.config.max_mipmap_level) if self.has_mipmaps() else 0

        glGenTextures(1, &number)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, number)

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, max_level)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        self.min_filter = GL_LINEAR_MIPMAP_NEAREST if max_level else GL_LINEAR
        self.default_min_filter = self.min_filter
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, self.min_filter)

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        if self.loader.max_anisotropy > 1.0:
            glTexParameterf(GL_TEXTURE_2D, TEXTURE_MAX_ANISOTROPY_EXT, self.loader.max_anisotropy)

        width = image.width
        height = image.height
        uploaded = 0

        for level in range(max_level + 1):
            offset, length = image.levels[level]
            if is_hdr:
                glPixelStorei(GL_UNPACK_ROW_LENGTH, 0)
                glTexImage2D(GL_TEXTURE_2D, level, internal_format, width, height, 0,
                    GL_RGBA, GL_HALF_FLOAT, <const void *> (data + offset))
            else:
                glCompressedTexImage2D(GL_TEXTURE_2D, level, internal_format, width, height, 0,
                    length, <const void *> (data + offset))
            uploaded += length

            width = max(width >> 1, 1)
            height = max(height >> 1, 1)

        self.texture_width = image.width
        self.texture_height = image.height

        if is_hdr:
            self.mipmap_texture(number, image.width, image.height, self.properties)
            if self.has_mipmaps():
                self.min_filter = GL_LINEAR_MIPMAP_NEAREST
                self.default_min_filter = self.min_filter
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, self.min_filter)
            uploaded = image.get_texture_size(self.has_mipmaps())
            self.properties["hdr_image"] = True
        self.properties["compressed_size"] = uploaded
        self.loader.total_texture_size += uploaded

        self.number = number
        self.loader.allocated.add(self.number)

        self.loaded = True
        self.compressed = None

    cdef bint from_yuv_plane_pointer(GLTexture self, const unsigned char *data, int width, int height, GLenum format, bint mipmap):
        """Uploads one tightly packed 8-bit video plane as a 2D texture."""

        cdef GLuint texture
        cdef bint two_components = (format == GL_LUMINANCE_ALPHA)

        glGenTextures(1, &texture)
        glBindTexture(GL_TEXTURE_2D, texture)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        if self.loader.draw.state_cache.core_profile:
            glTexParameteri(GL_TEXTURE_2D, TEXTURE_SWIZZLE_R, GL_RED)
            glTexParameteri(GL_TEXTURE_2D, TEXTURE_SWIZZLE_G, GL_RED)
            glTexParameteri(GL_TEXTURE_2D, TEXTURE_SWIZZLE_B, GL_RED)
            glTexParameteri(GL_TEXTURE_2D, TEXTURE_SWIZZLE_A, GL_GREEN if two_components else GL_ONE)

            format = GL_RG if two_components else GL_RED

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0)
        glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format, GL_UNSIGNED_BYTE, data)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4)

        self.set_number(texture)
        self.width = width
        self.height = height
        self.texture_width = width
        self.texture_height = height
        self.properties = {
            "mipmap": mipmap,
            "movie_yuv": True,
            "movie_yuv_components": 2 if two_components else 1,
        }
        self.mesh = Mesh2.texture_rectangle(0.0, 0.0, width, height, 0.0, 0.0, 1.0, 1.0)
        texture_size = width * height * self.properties["movie_yuv_components"]
        if mipmap:
            texture_size = int(texture_size * 1.34)
        self.loader.total_texture_size += texture_size

        self.mipmap_texture(texture, width, height, self.properties)
        if mipmap:
            self.min_filter = GL_LINEAR_MIPMAP_NEAREST
            self.default_min_filter = self.min_filter
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, self.min_filter)

        self.loaded = True
        self.surface = None
        return True

    def from_render(GLTexture self, what, properties, oversample=1.0):
        """
        This renders `what` to this texture.
        """

        self.properties = {
            "mipmap" : self.should_have_mipmaps(properties),
            "pixel_perfect" : properties.get("pixel_perfect", False),
            "hdr" : properties.get("hdr", False),
            }

        if self.properties["hdr"] and not self.loader.hdr_targets:
            raise RuntimeError("GLTFScene requires renderable half-float HDR textures on this renderer.")

        self.render_oversample = oversample

        cw, ch = size = what.get_size()

        loader = self.loader
        draw = self.loader.draw

        # The visible size of the texture.

        drawable = properties.get("drawable_resolution", True)

        if drawable:

            tw, th = draw.virt_to_draw.transform(cw * oversample, ch * oversample)

            tw = round(tw)
            th = round(th)

        else:

            tw = cw = round(cw * oversample)
            th = ch = round(ch * oversample)

        tw = min(tw, loader.max_texture_width)
        th = min(th, loader.max_texture_height)

        tw = max(tw, 1)
        th = max(th, 1)

        cw = max(cw, 1)
        ch = max(ch, 1)

        self.mesh = Mesh2.texture_rectangle(
            0.0, 0.0, cw, ch,
            0.0, 0.0, 1.0, 1.0,
            )

        cdef GLuint premultiplied = 0
        cdef GLuint previous_fbo = draw.current_fbo
        cdef GLuint depth_rb = draw.depth_renderbuffer if renpy.gl2.gl2draw.render_uses_depth(what) else 0
        cdef bint allocate
        cdef Matrix transform = Matrix.ctexture_projection(cw, ch)
        cdef int msaa_samples = properties.get("msaa", 0)
        cdef bint depth_only = (properties.get("gltf_depth_only", False)
            and properties.get("depth_texture", False) and properties.get("gltf_depth_required", False)
            and not self.properties["hdr"] and msaa_samples <= 1)
        cdef bint use_msaa = False
        cdef bint attached_color = False
        cdef GLenum msaa_format = GL_RGBA16F if self.properties["hdr"] else (
            GL_SRGB8_ALPHA8 if properties.get("srgb", False) else RGBA8)
        cdef GLbitfield blit_mask
        cdef bint use_direct_rtt
        cdef bint direct = False
        cdef object hdr_key = ("hdr", tw, th)
        cdef object color_key

        kind = "hdr" if self.properties["hdr"] else ("srgb" if properties.get("srgb", False) else "rgba")
        max_level = renpy.config.max_mipmap_level if self.has_mipmaps() else 0
        color_key = ("color", kind, tw, th)

        if depth_only:
            # Shadow samplers use only the depth attachment. The FBO already has a color renderbuffer.
            rtt_pool_key = None
            self.properties["allocated_size"] = 0
            self.texture_width = tw
            self.texture_height = th
        elif kind == "rgba":
            rtt_pool_key = (tw, th, max_level)
            self.storage = None
            premultiplied = loader.take_pooled_texture(rtt_pool_key)
        else:
            rtt_pool_key = None
            self.storage = (kind, tw, th, max_level)
            premultiplied = loader.take_freed(self.storage)

        allocate = not premultiplied and not depth_only

        if allocate:
            glGenTextures(1, &premultiplied)

        use_direct_rtt = (
            kind == "rgba"
            and not properties.get("depth_texture", False)
            and not (msaa_samples > 1 and loader.max_samples > 1)
        )
        if use_direct_rtt:
            direct = self.can_render_directly(tw, th, depth_rb)

        if not use_direct_rtt:
            # Some drivers reject a smaller color or depth texture beside the shared renderbuffer.
            (<GL2Draw> draw).ensure_fbo_size(tw, th, exact=not (<GL2Draw> draw).texture_fbo_depth_ok)

        if not depth_only:
            self.allocate_texture(premultiplied, tw, th, properties, allocate)

        depth_texture = None
        complete = False
        if use_direct_rtt:
            try:
                self.bind_render_target(premultiplied, direct, depth_rb)

                # Set up the viewport.
                glViewport(0, 0, tw, th)

                # Clear the target.
                glClearColor(0.0, 0.0, 0.0, 0.0)
                clear_color_buffer(0, 0, tw, th)

                # Set up the default modes.
                glEnable(GL_BLEND)

                renpy.gl2.gl2draw.draw_render(what, tw, th, transform, draw.state_cache, invert_front_face=True)

                (<GL2Draw> draw).invalidate_depth()

                self.finish_render_target(premultiplied, direct)
                complete = True
            finally:
                if not complete:
                    if direct and draw.current_fbo == draw.texture_fbo:
                        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0)
                    glDeleteTextures(1, &premultiplied)
                    loader.allocated.discard(premultiplied)
                    loader.total_texture_size -= self.properties.get("allocated_size", 0)
                draw.change_fbo(previous_fbo)
        else:
            draw.change_fbo(draw.fbo)
            try:
                if self.properties["hdr"]:
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, premultiplied, 0)
                    attached_color = True
                    if hdr_key not in loader.validated_fbo_formats:
                        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
                            raise RuntimeError("GLTFScene could not create a half-float HDR framebuffer.")
                        loader.validated_fbo_formats.add(hdr_key)
                if properties.get("depth_texture", False):
                    depth_texture = self.attach_depth_texture(tw, th)
                    if depth_texture is None and properties.get("gltf_depth_required", False):
                        raise RuntimeError("GLTFScene shadows and refraction require a renderable depth texture.")

                if msaa_samples > 1 and loader.max_samples > 1:
                    if not attached_color:
                        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, premultiplied, 0)
                        attached_color = True
                        if color_key not in loader.validated_fbo_formats:
                            if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
                                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, draw.color_renderbuffer)
                                attached_color = False
                            else:
                                loader.validated_fbo_formats.add(color_key)
                    if attached_color:
                        use_msaa = loader.bind_msaa_fbo(
                            msaa_samples, msaa_format, tw, th,
                            (depth_texture is not None) or bool(renpy.config.depth_size))
                        if not use_msaa and not self.properties["hdr"]:
                            draw.change_fbo(draw.fbo)
                            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, draw.color_renderbuffer)
                            attached_color = False

                glViewport(0, 0, tw, th)
                glClearColor(0.0, 0.0, 0.0, 0.0)
                clear_color_buffer(0, 0, tw, th)
                if depth_texture is not None or use_msaa:
                    glClear(GL_DEPTH_BUFFER_BIT)
                glEnable(GL_BLEND)
                renpy.gl2.gl2draw.draw_render(what, tw, th, transform, draw.state_cache, invert_front_face=True,
                                              multisampled=use_msaa)

                if use_msaa:
                    glDisable(GL_SCISSOR_TEST)
                    glBindFramebuffer(GL_READ_FRAMEBUFFER, loader.msaa_fbo)
                    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, draw.fbo)
                    blit_mask = GL_COLOR_BUFFER_BIT | (GL_DEPTH_BUFFER_BIT if depth_texture is not None else 0)
                    glBlitFramebuffer(0, 0, tw, th, 0, 0, tw, th, blit_mask, GL_NEAREST)
                    glBindFramebuffer(GL_FRAMEBUFFER, draw.fbo)
                    draw.current_fbo = draw.fbo
                elif not depth_only:
                    glBindTexture(GL_TEXTURE_2D, premultiplied)
                    if not self.properties["hdr"]:
                        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, tw, th)
                self.depth_texture = depth_texture
                complete = True
            finally:
                draw.change_fbo(draw.fbo)
                if depth_texture is not None:
                    self.detach_depth_texture()
                if attached_color:
                    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, draw.color_renderbuffer)
                if not complete and premultiplied:
                    glDeleteTextures(1, &premultiplied)
                    loader.allocated.discard(premultiplied)
                    loader.total_texture_size -= self.properties.get("allocated_size", 0)
                draw.change_fbo(previous_fbo)

        if not depth_only:
            self.mipmap_texture(premultiplied, tw, th, properties)
            self.set_number(premultiplied)
        self.rtt_pool_key = rtt_pool_key
        self.loaded = True

        publication = (what.properties or {}).get("gltf_target_store", (what.properties or {}).get("gltf_shadow_store"))
        if publication is not None:
            publication[0].store(publication[1], self)


    def capture_framebuffer(GLTexture self, mipmap=True):
        """Refresh the private refraction scratch texture from the current HDR scene, including its depth."""
        cdef GLint viewport[4]
        cdef GLTexture depth = self.depth_texture
        cdef TextureLoader loader = self.loader
        cdef GL2Draw draw = loader.draw
        cdef GLuint source_fbo = draw.current_fbo
        glGetIntegerv(GL_VIEWPORT, viewport)
        if viewport[2] != self.texture_width or viewport[3] != self.texture_height or depth is None:
            raise RuntimeError("The refraction scratch target must match the scene's drawable resolution and depth.")
        # OpenGL ES can't copy depth with glCopyTexSubImage2D, even without MSAA.
        if draw.gles or (loader.msaa_fbo and source_fbo == loader.msaa_fbo):
            if not loader.msaa_resolve_fbo:
                glGenFramebuffers(1, &loader.msaa_resolve_fbo)
            prev_scissor = renpy.gl2.gl2draw.current_scissor
            renpy.gl2.gl2draw.set_scissor(None)
            try:
                glBindFramebuffer(GL_READ_FRAMEBUFFER, source_fbo)
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, loader.msaa_resolve_fbo)
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.number, 0)
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth.number, 0)
                glBlitFramebuffer(
                    viewport[0], viewport[1], viewport[0] + viewport[2], viewport[1] + viewport[3],
                    0, 0, viewport[2], viewport[3],
                    GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST)
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0)
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0)
            finally:
                glBindFramebuffer(GL_FRAMEBUFFER, source_fbo)
                renpy.gl2.gl2draw.set_scissor(prev_scissor)
            if mipmap:
                glActiveTexture(GL_TEXTURE0)
                self.mipmap_texture(self.number, self.texture_width, self.texture_height, self.properties)
            draw.state_cache.reset()
            return
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.number)
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, viewport[0], viewport[1], viewport[2], viewport[3])
        if mipmap:
            self.mipmap_texture(self.number, self.texture_width, self.texture_height, self.properties)
        glBindTexture(GL_TEXTURE_2D, depth.number)
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, viewport[0], viewport[1], viewport[2], viewport[3])
        draw.state_cache.reset()

    def attach_depth_texture(GLTexture self, int tw, int th):
        """
        Attaches a new `tw` x `th` depth texture to the bound framebuffer in place of its depth renderbuffer, and
        returns it, or None if the framebuffer can't use it.
        """

        storage = ("depth", tw, th)
        cdef GLuint number = self.loader.take_freed(storage)
        cdef bint allocate = not number

        if allocate:
            glGenTextures(1, &number)

        glBindTexture(GL_TEXTURE_2D, number)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        if allocate:
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, tw, th, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, NULL)

        rv = Texture((self.width, self.height), self.loader)
        (<GLTexture> rv).set_number(number)
        rv.loaded = True
        rv.texture_width = tw
        rv.texture_height = th
        rv.properties = { "mipmap" : False, "allocated_size": tw * th * 4 }
        rv.mesh = self.mesh

        # Depth formats aren't filterable on OpenGL ES 3.
        rv.mag_filter = rv.min_filter = rv.default_mag_filter = rv.default_min_filter = GL_NEAREST

        self.loader.total_texture_size += tw * th * 4

        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, number, 0)

        depth_key = ("depth", "hdr" if self.properties.get("hdr", False) else "color", tw, th)
        if depth_key not in self.loader.validated_fbo_formats:
            if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
                self.detach_depth_texture()
                renpy.display.log.write("gl_depth_texture: The framebuffer can't use a %dx%d depth texture.", tw, th)
                return None
            self.loader.validated_fbo_formats.add(depth_key)

        (<GLTexture> rv).storage = storage
        return rv

    def detach_depth_texture(GLTexture self):
        """
        Puts the depth renderbuffer back on the bound framebuffer.
        """

        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.loader.draw.depth_renderbuffer)

    def __repr__(self):
        return "<GLTexture {}x{} {}>".format(self.width, self.height, self.number)

    def load_gltexture(GLTexture self):
        """
        Loads this texture. When it's loaded, number and generation are set,
        and the texture is ready to use.
        """

        cdef GL2Draw draw = self.loader.draw
        cdef GLuint previous_fbo = draw.current_fbo
        cdef GLuint tex = 0
        cdef GLuint premultiplied = 0
        cdef Program program
        cdef SDL_Surface *s
        cdef GLStateCache sc = draw.state_cache
        cdef bint direct = False
        cdef bint immutable
        cdef Py_ssize_t copy_bytes

        if self.loaded:
            return

        s = self.surface.sdl_surface
        immutable = (self.loader.surface_storage != NULL and self.has_mipmaps()
            and self.width > 0 and self.height > 0)

        glGenTextures(1, &premultiplied)

        try:
            glActiveTexture(GL_TEXTURE0)

            self.allocate_texture(premultiplied, self.width, self.height, self.properties, immutable=immutable)

            if s.w and s.h:
                direct = self.can_render_directly(self.width, self.height, 0) and not self.properties.get("srgb", False)
                self.bind_render_target(premultiplied, direct, 0)

                glGenTextures(1, &tex)
                glBindTexture(GL_TEXTURE_2D, tex)

                # Setup the non-premultiplied texture.
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

                copy_bytes = ((s.h - 1) * s.pitch + self.width * 4) if s.h > 0 else 0
                if not renpy.emscripten and not draw.angle and (renpy.mobile or renpy.config.texture_upload_use_pbo) and _pbo_ring_bind_and_upload(&self.loader.main_pbo_ring, s.pixels, copy_bytes):
                    glPixelStorei(GL_UNPACK_ROW_LENGTH, s.pitch // 4)
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.width, self.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, <void *> 0)
                    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                else:
                    glPixelStorei(GL_UNPACK_ROW_LENGTH, s.pitch // 4)
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.width, self.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, s.pixels)

                mesh = Mesh2.texture_rectangle(-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0)

                glViewport(0, 0, self.width, self.height)
                glEnable(GL_BLEND)
                sc.set_blend(GL_FUNC_ADD, GL_FUNC_ADD, GL_SRC_ALPHA, GL_ZERO, GL_ONE, GL_ZERO)

                program = self.loader.ftl_program
                program.draw_ftl(sc, tex, mesh)
                draw.invalidate_depth()
                self.finish_render_target(premultiplied, direct)

            self.mipmap_texture(premultiplied, self.width, self.height, self.properties)

            self.set_number(premultiplied)
            self.loaded = True
            self.surface = None
        finally:
            if tex:
                glDeleteTextures(1, &tex)
            if not self.loaded:
                if direct and draw.current_fbo == draw.texture_fbo:
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0)
                glDeleteTextures(1, &premultiplied)
                self.loader.total_texture_size -= self.properties.get("allocated_size", 0)
            draw.change_fbo(previous_fbo)

    def load_gltexture_premultiplied(GLTexture self, partial=False, worker=False, premultiply_cpu=False):
        """
        Loads this texture. When it's loaded, number and generation are set,
        and the texture is ready to use.
        """

        cdef GLuint premultiplied = 0
        cdef Program program
        cdef SDL_Surface *s = NULL
        cdef bint is_rg8 = self.rg8_image is not None
        cdef int rows
        cdef Py_ssize_t chunk_size = max(0, renpy.config.texture_upload_chunk_size)
        cdef unsigned char *pixels
        cdef unsigned char *premul_buf = NULL
        cdef const unsigned char *src_pixels = NULL
        cdef const void *upload_pixels
        cdef int src_pitch = 0
        cdef int src_h = 0
        cdef int bpp = 2 if is_rg8 else 4
        cdef GLenum upload_format = GL_RG if is_rg8 else GL_RGBA
        cdef int unpack_row_length
        cdef Py_ssize_t copy_bytes
        cdef cbool premul_ok = True
        cdef void *sync = NULL
        cdef PBORing *worker_pbo_ring = NULL
        cdef bint used_pbo = False
        cdef GLint internal_format = GL_SRGB8_ALPHA8 if self.properties.get("srgb", False) else GL_RGBA
        if is_rg8 or self.properties.get("rg8", False):
            internal_format = GL_RG8
        cdef bint immutable

        if self.loaded:
            return

        draw = self.loader.draw

        if is_rg8:
            src_pixels = self.rg8_image.pixels
            src_pitch = self.width * 2
            src_h = self.height
            unpack_row_length = 0
        else:
            s = self.surface.sdl_surface
            src_pixels = <const unsigned char *> s.pixels
            src_pitch = s.pitch
            src_h = s.h
            unpack_row_length = s.pitch // 4

        immutable = (self.loader.surface_storage != NULL and self.has_mipmaps()
            and self.width > 0 and self.height > 0)

        if worker:
            self.worker_number = 0
            self.worker_allocated_size = None
            self.worker_alloc_seconds = 0.0
            self.worker_mipmap_seconds = 0.0
            self.worker_sync = NULL
            self.worker_failed = False
            upload_pixels = src_pixels
            copy_bytes = ((src_h - 1) * src_pitch + self.width * bpp) if src_h > 0 else 0

            try:
                if (not is_rg8) and premultiply_cpu and s.h > 0 and self.width > 0 and self.height > 0:
                    premul_buf = <unsigned char *> malloc(<size_t> self.height * <size_t> self.width * 4)
                    if premul_buf == NULL:
                        self.worker_failed = True
                        return
                    if s.format == SDL_PIXELFORMAT_RGBA32:
                        with nogil:
                            _premultiply_rgba32_rounded(
                                <const unsigned char *> s.pixels, s.pitch,
                                premul_buf, self.width * 4,
                                self.width, self.height)
                    else:
                        with nogil:
                            premul_ok = SDL_PremultiplyAlpha(
                                self.width, self.height, s.format, s.pixels, s.pitch,
                                s.format, premul_buf, self.width * 4, False)
                    if not premul_ok:
                        self.worker_failed = True
                        return
                    upload_pixels = premul_buf
                    unpack_row_length = self.width
                    copy_bytes = <Py_ssize_t> self.height * <Py_ssize_t> self.width * 4

                glGenTextures(1, &premultiplied)
                glActiveTexture(GL_TEXTURE0)
                self.allocate_texture(premultiplied, self.width, self.height, self.properties,
                    immutable=immutable, worker=True)
                glBindTexture(GL_TEXTURE_2D, premultiplied)

                # On Linux Mesa, the shared worker stalls far less with PBOs; main-thread uploads follow config.
                if isinstance(self.loader.upload_worker, _SurfaceUploadWorker):
                    worker_pbo_ring = &(<_SurfaceUploadWorker> self.loader.upload_worker).pbo_ring
                if not renpy.emscripten and not draw.angle and (renpy.mobile or renpy.linux or renpy.config.texture_upload_use_pbo) and worker_pbo_ring != NULL:
                    with nogil:
                        used_pbo = _pbo_ring_bind_and_upload(worker_pbo_ring, upload_pixels, copy_bytes)
                        glPixelStorei(GL_UNPACK_ROW_LENGTH, unpack_row_length)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                        if used_pbo:
                            if immutable:
                                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, <void *> 0)
                            else:
                                glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                                    upload_format, GL_UNSIGNED_BYTE, <void *> 0)
                            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                        else:
                            if immutable:
                                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, upload_pixels)
                            else:
                                glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                                    upload_format, GL_UNSIGNED_BYTE, upload_pixels)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
                else:
                    with nogil:
                        glPixelStorei(GL_UNPACK_ROW_LENGTH, unpack_row_length)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                        if immutable:
                            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, upload_pixels)
                        else:
                            glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                                upload_format, GL_UNSIGNED_BYTE, upload_pixels)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 4)

                self.mipmap_texture(premultiplied, self.width, self.height, self.properties, worker=True)
                if self.loader.fence_sync != NULL:
                    with nogil:
                        sync = self.loader.fence_sync(SYNC_GPU_COMMANDS_COMPLETE, 0)
                        glFlush()
                if sync == NULL:
                    # Wait for GPU upload and mipmaps when GL fence sync is unavailable.
                    with nogil:
                        glFinish()
                self.worker_sync = sync
                self.worker_number = premultiplied
            finally:
                if self.worker_number == 0:
                    if sync != NULL and self.loader.delete_sync != NULL:
                        self.loader.delete_sync(sync)
                        sync = NULL
                    if premultiplied != 0:
                        glDeleteTextures(1, &premultiplied)
                if premul_buf != NULL:
                    free(premul_buf)
            return

        if chunk_size or self.uploading:
            if not self.uploading:
                glGenTextures(1, &premultiplied)
                glActiveTexture(GL_TEXTURE0)
                self.allocate_texture(premultiplied, self.width, self.height, self.properties, immutable=immutable)
                self.number = premultiplied
                self.loader.allocated.add(self.number)
                self.uploading = True
                self.upload_y = 0
                self.loader.texture_load_queue.add(self, only_pending=True)

            while self.upload_y < self.height:
                rows = self.height - self.upload_y
                if chunk_size and src_pitch > 0:
                    rows = min(rows, max(1, chunk_size // src_pitch))
                pixels = <unsigned char *> src_pixels + <Py_ssize_t> self.upload_y * src_pitch
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.number)
                glPixelStorei(GL_UNPACK_ROW_LENGTH, unpack_row_length)

                # Keep the Android alignment workaround and the ANGLE/web fallback.
                copy_bytes = (rows - 1) * src_pitch + self.width * bpp
                if not renpy.emscripten and not draw.angle and (renpy.mobile or renpy.config.texture_upload_use_pbo):
                    with nogil:
                        used_pbo = _pbo_ring_bind_and_upload(&self.loader.main_pbo_ring, pixels, copy_bytes)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                        if used_pbo:
                            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, self.upload_y, self.width, rows, upload_format, GL_UNSIGNED_BYTE, NULL)
                            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                        else:
                            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, self.upload_y, self.width, rows, upload_format, GL_UNSIGNED_BYTE, pixels)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
                else:
                    with nogil:
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, self.upload_y, self.width, rows, upload_format, GL_UNSIGNED_BYTE, pixels)
                        if is_rg8:
                            glPixelStorei(GL_UNPACK_ALIGNMENT, 4)

                self.upload_y += rows
                if partial:
                    return

            # Mipmap generation is a separate cooperative step after the final rows.
            self.mipmap_texture(self.number, self.width, self.height, self.properties)
            self.uploading = False
            self.loaded = True
            self.surface = None
            self.rg8_image = None
            return

        glGenTextures(1, &premultiplied)

        # Load the pixel data into tex, and set it up for drawing.
        glActiveTexture(GL_TEXTURE0)

        self.allocate_texture(premultiplied, self.width, self.height, self.properties, immutable=immutable)
        glBindTexture(GL_TEXTURE_2D, premultiplied)

        copy_bytes = ((src_h - 1) * src_pitch + self.width * bpp) if src_h > 0 else 0
        if not renpy.emscripten and not draw.angle and (renpy.mobile or renpy.config.texture_upload_use_pbo):
            with nogil:
                used_pbo = _pbo_ring_bind_and_upload(&self.loader.main_pbo_ring, src_pixels, copy_bytes)
                glPixelStorei(GL_UNPACK_ROW_LENGTH, unpack_row_length)
                if is_rg8:
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                if used_pbo:
                    if immutable:
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, <void *> 0)
                    else:
                        glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                            upload_format, GL_UNSIGNED_BYTE, <void *> 0)
                    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
                else:
                    if immutable:
                        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, src_pixels)
                    else:
                        glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                            upload_format, GL_UNSIGNED_BYTE, src_pixels)
                if is_rg8:
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 4)
        else:
            with nogil:
                glPixelStorei(GL_UNPACK_ROW_LENGTH, unpack_row_length)
                if is_rg8:
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 2)
                if immutable:
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, self.width, self.height, upload_format, GL_UNSIGNED_BYTE, src_pixels)
                else:
                    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, self.width, self.height, 0,
                        upload_format, GL_UNSIGNED_BYTE, src_pixels)
                if is_rg8:
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 4)

        self.mipmap_texture(premultiplied, self.width, self.height, self.properties)

        # Store the loaded texture.
        self.set_number(premultiplied)

        self.loaded = True
        self.surface = None
        self.rg8_image = None

    cdef bint can_render_directly(self, int width, int height, GLuint depth):
        """
        Returns true if a `width` x `height` texture should be attached to
        texture_fbo and drawn into directly, with the `depth` renderbuffer (or
        none, if zero) attached beside it. Otherwise, it should be drawn into
        fbo and copied.

        Small textures are copied, as switching attachments costs more than
        copying them. Textures drawn with depth, which only renders that enable
        the depth test need, are copied where the driver can't attach depth
        beside a smaller texture (GLES 2 and WebGL).
        """

        cdef GL2Draw draw = self.loader.draw

        if not draw.texture_fbo:
            return False

        if <size_t> width * height <= RTT_COPY_THRESHOLD_PIXELS:
            return False

        if depth and not draw.texture_fbo_depth_ok:
            return False

        return True

    cdef void bind_render_target(self, GLuint texture, bint direct, GLuint depth):
        """
        Makes the framebuffer that draws into `texture` current. `texture` must
        already be allocated, with level zero defined.

        If `direct` is true, `texture` is attached to texture_fbo, with the
        `depth` renderbuffer (or none, if zero) beside it. Otherwise, fbo is
        made current, and finish_render_target copies from it.
        """

        cdef GL2Draw draw = self.loader.draw

        if not direct or depth:
            draw.ensure_fbo_size(self.texture_width, self.texture_height)

        if direct:
            draw.change_fbo(draw.texture_fbo)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0)

            if draw.texture_fbo_depth != depth:
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth)
                draw.texture_fbo_depth = depth
        else:
            draw.change_fbo(draw.fbo)

    cdef void finish_render_target(self, GLuint texture, bint direct):
        """
        Finishes drawing into `texture`, after bind_render_target and drawing.
        `direct` must be the value given to bind_render_target.

        If `direct` is true, this detaches `texture` from texture_fbo, so its
        mipmaps can be generated. Otherwise, this copies the drawn pixels from
        fbo into level zero of `texture`, which must already be allocated.
        Either way, texture_fbo is left with no texture attached.
        """

        if direct:
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0)
        else:
            glBindTexture(GL_TEXTURE_2D, texture)
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, self.texture_width, self.texture_height)

    def allocate_texture(GLTexture self, GLuint tex, int tw, int th, properties={}, bint allocate=True,
                         bint immutable=False, bint worker=False):
        """
        Allocates the VRAM required to store `tex`, which is a `tw` x `th`
        texture, including all mipmap levels. If `allocate` is false, `tex`
        already has that storage, and only its size and sampler state are set.
        """

        started = time.perf_counter() if renpy.config.debug_image_cache else 0.0

        # It's not 100% clear why we need this function, but it does seem to
        # significantly speed things up on my GeForce GTX 1060 3GB/PCIe/SSE2.
        # Going from a single to multiple mipmap levels takes ~9ms when loading
        # each mipmap, while allocating the space first reduces that to ~1ms.

        texture_size = tw * th * (8 if properties.get("hdr", False) else 4)
        if properties.get("rg8", False):
            texture_size = tw * th * 2
        if self.has_mipmaps():
            texture_size = int(texture_size * 1.34)
        if worker:
            self.worker_allocated_size = texture_size
        else:
            self.loader.total_texture_size += texture_size
            self.properties["allocated_size"] = texture_size

        glBindTexture(GL_TEXTURE_2D, tex)

        cdef GLint max_level = renpy.config.max_mipmap_level

        if not self.has_mipmaps():
            max_level = 0

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, max_level)

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        if max_level:
            self.min_filter = GL_LINEAR_MIPMAP_NEAREST
        else:
            self.min_filter = GL_LINEAR

        self.default_min_filter = self.min_filter

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, self.min_filter)

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        if self.loader.max_anisotropy > 1.0:
            glTexParameterf(GL_TEXTURE_2D, TEXTURE_MAX_ANISOTROPY_EXT, self.loader.max_anisotropy)

        # Store the texture size that was loaded.
        self.texture_width = tw
        self.texture_height = th

        if not allocate:
            return

        cdef GLint level = 0
        cdef GLint levels
        cdef GLint internal_format = GL_SRGB8_ALPHA8 if properties.get("srgb", False) else GL_RGBA
        cdef GLint sized_format = GL_SRGB8_ALPHA8 if properties.get("srgb", False) else RGBA8
        cdef GLenum pixel_format = GL_RG if properties.get("rg8", False) else GL_RGBA
        cdef GLenum data_type = GL_UNSIGNED_BYTE
        if properties.get("rg8", False):
            internal_format = sized_format = GL_RG8
        if properties.get("hdr", False):
            internal_format = GL_RGBA16F
            sized_format = GL_RGBA16F
            data_type = GL_HALF_FLOAT

        if immutable and self.loader.surface_storage != NULL and tw > 0 and th > 0:
            # Defining mip levels one at a time can reallocate driver storage on each call.
            levels = min(max_level + 1, max(tw, th).bit_length())
            with nogil:
                self.loader.surface_storage(GL_TEXTURE_2D, levels, sized_format, tw, th)
        else:
            with nogil:
                while True:

                    glTexImage2D(GL_TEXTURE_2D, level, internal_format, tw, th, 0, pixel_format, data_type, NULL)

                    if tw == 1 and th == 1:
                        break

                    tw = max(tw >> 1, 1)
                    th = max(th >> 1, 1)
                    level += 1

                    if level > max_level:
                        break

        if started:
            elapsed = time.perf_counter() - started
            if worker:
                self.worker_alloc_seconds = elapsed
            else:
                self.loader.upload_stats["allocation_seconds"] += elapsed
                self.loader.upload_stats["allocation_max_seconds"] = max(
                    self.loader.upload_stats["allocation_max_seconds"], elapsed)

    def mipmap_texture(GLTexture self, GLuint tex, int tw, int th, properties={}, bint worker=False):
        """
        Generate the mipmaps for a texture.
        """

        cdef GLuint level = renpy.config.max_mipmap_level

        if not self.has_mipmaps():
            level = 0

        glBindTexture(GL_TEXTURE_2D, tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, level)

        if level == 0:
            return

        if tw == 0 or th == 0:
            return

        if not self.loader.draw.state_cache.core_profile:
            glHint(GL_GENERATE_MIPMAP_HINT, GL_NICEST)

        started = time.perf_counter() if renpy.config.debug_image_cache else 0.0
        with nogil:
            glGenerateMipmap(GL_TEXTURE_2D)
        if started:
            elapsed = time.perf_counter() - started
            if worker:
                self.worker_mipmap_seconds = elapsed
            else:
                self.loader.upload_stats["mipmap_seconds"] += elapsed
                self.loader.upload_stats["mipmap_max_seconds"] = max(self.loader.upload_stats["mipmap_max_seconds"], elapsed)

    def add_mipmap(self):
        """
        Adds a mipmap to this texture, if it doesn't exist.
        """

        hdr_image = self.properties.get("hdr_image", False)

        # KTX2 textures can't generate mipmaps; they keep the levels from their file.
        if self.properties["mipmap"] or ("compressed_size" in self.properties and not hdr_image):
            return

        self.properties["mipmap"] = True
        # Generating mipmaps changes the storage that a later target would expect.
        self.storage = None
        texture_size = (self.texture_width * self.texture_height * 8 if self.properties.get("hdr", False) or hdr_image
            else self.width * self.height * (2 if self.properties.get("rg8", False) else 4))
        extra_size = int(texture_size * .34)
        self.loader.total_texture_size += extra_size
        if "allocated_size" in self.properties:
            self.properties["allocated_size"] += extra_size
        elif hdr_image:
            self.properties["compressed_size"] += extra_size

        # Its storage no longer matches its pool key, so delete it when it's freed.
        self.rtt_pool_key = None

        if self.loader.draw is not None and self.loader.draw.state_cache is not None:
            self.loader.draw.state_cache.bind_texture(GL_TEXTURE0, self.number, GL_TEXTURE_2D)
        else:
            glActiveTexture(GL_TEXTURE0)

        # This leaves the texture selected.
        self.mipmap_texture(self.number, self.texture_width, self.texture_height, self.properties)

        self.min_filter = GL_LINEAR_MIPMAP_NEAREST
        self.default_min_filter = self.min_filter
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, self.min_filter)

    cdef void set_number(GLTexture self, GLuint number):
        """
        Records `number` as the OpenGL texture this object represents, created
        in the loader's current generation.
        """

        self.number = number
        self.generation = self.loader.generation
        self.loader.allocated.add(number)

    def __del__(self):
        try:
            # A texture from before a context reset has no number or size left to release.
            if self.number and (self.loaded or self.uploading) and self.generation == self.loader.generation:
                if "compressed_size" in self.properties:
                    texture_size = self.properties["compressed_size"]
                elif "allocated_size" in self.properties:
                    texture_size = self.properties["allocated_size"]
                elif self.properties.get("movie_yuv", False):
                    texture_size = self.width * self.height * self.properties["movie_yuv_components"]
                    if self.has_mipmaps():
                        texture_size = int(texture_size * 1.34)
                elif self.has_mipmaps():
                    texture_size = int(self.width * self.height * 4 * 1.34)
                else:
                    texture_size = int(self.width * self.height * 4)

                self.loader.total_texture_size -= texture_size
                self.loader.pending_free_bytes += texture_size

                if self.rtt_pool_key is not None:
                    self.loader.rtt_free_list.append((self.number, self.rtt_pool_key, texture_size))
                elif self.storage is not None:
                    self.loader.recyclable_rtts.setdefault(self.storage, []).append((self.number, texture_size))
                else:
                    self.loader.free_list.append((self.number, None, texture_size))
        except (TypeError, AttributeError):
            pass # Let's not error on shutdown.

    def load(self, partial=False, worker=False):

        # Render targets are loaded, and have no surface.
        if not worker and self in self.loader.upload_inflight_set:
            self.loader.finish_upload(wait=True, target=self)

        if self.loaded:
            return

        if not worker and self.generation != self.loader.generation:
            # A texture made before a context reset restarts any partial upload under a current number.
            self.generation = self.loader.generation
            self.uploading = False

        if self.properties.get("srgb", False) and not self.loader.srgb_textures:
            raise RuntimeError("sRGB textures require OpenGL 2.1, GL_EXT_texture_sRGB, or OpenGL ES 3.0.")

        started = time.perf_counter() if renpy.config.debug_image_cache else 0.0
        try:
            if self.compressed is not None:
                self.load_gltexture_compressed()
            elif self.rg8_image is not None or self.properties.get("premultiplied", False) or (self.surface is not None and self.surface.opaque):
                self.load_gltexture_premultiplied(partial, worker)
            elif worker and self.surface is not None and not self.properties.get("srgb", False):
                self.load_gltexture_premultiplied(partial, worker=True, premultiply_cpu=True)
            else:
                self.load_gltexture()
        finally:
            if worker:
                if started:
                    self.worker_upload_seconds = time.perf_counter() - started
            else:
                if self.loaded:
                    self.loader.texture_load_queue.discard(self)
                    renpy.display.im.notify_upload_progress()
                if started:
                    elapsed = time.perf_counter() - started
                    stats = self.loader.upload_stats
                    stats["steps"] += 1
                    stats["seconds"] += elapsed
                    stats["max_seconds"] = max(stats["max_seconds"], elapsed)

    def requeue(self):
        """Re-adds this unloaded texture to its loader's upload queue if it still has upload data."""
        if (not self.loaded) and (self.loader is not None) and (self.surface is not None or self.rg8_image is not None or self.compressed is not None):
            if self in self.loader.upload_inflight_set:
                return True
            self.loader.texture_load_queue.add(self)
            return True
        return False

    cpdef subsurface(self, rect):
        rv = GL2Model.subsurface(self, rect)
        if rv is not self:
            rv.set_texture(0, self)
        return rv

    cpdef GL2Model get_texture(self, int i):
        """
        Returns the texture at index `i`.
        """

        if i == 0:
            return self
        else:
            raise IndexError("GLTexture.get_texture: index out of range")

class Texture(GLTexture):
    """
    Use a Python class to make  sure __del__ works.
    """

    pass


yuv_rgb_uniform_cache = {}

def yuv_rgb_uniforms(bint full_range, bint bt709):
    """
    Returns (matrix, offset) mapping a raw (y, u, v) sample, chroma biased
    by +0.5, directly to rgb.
    """

    rv = yuv_rgb_uniform_cache.get((full_range, bt709))

    if rv is not None:
        return rv

    if bt709: # Rec. 709 used for high definition.
        rows = ((1.0, 0.0, 1.5748), (1.0, -0.187324, -0.468124), (1.0, 1.8556, 0.0))
    else: # Rec. 601 used for standard definition.
        rows = ((1.0, 0.0, 1.402), (1.0, -0.344136, -0.714136), (1.0, 1.772, 0.0))

    if full_range:
        luma_scale = 1.0
        chroma_scale = 1.0
        luma_offset = 0.0
    else: # Studio swing puts luma in 16-235 and chroma in 16-240, of 0-255.
        luma_scale = 255.0 / 219.0
        chroma_scale = 255.0 / 224.0
        luma_offset = -16.0 / 255.0 * luma_scale

    chroma_offset = -0.5 * chroma_scale

    elements = [ ]
    offset = [ ]

    for r in rows:
        elements.extend((r[0] * luma_scale, r[1] * chroma_scale, r[2] * chroma_scale))
        offset.append(r[0] * luma_offset + (r[1] + r[2]) * chroma_offset)

    rv = (Matrix(elements), tuple(offset))
    yuv_rgb_uniform_cache[(full_range, bt709)] = rv

    return rv


def load_yuv420_frame(frame, mipmap=False):
    """Creates a two-plane model whose fragment shader performs YUV conversion."""

    cdef MediaVideoYUV *video_frame
    cdef int width
    cdef int height
    cdef int chroma_width
    cdef int chroma_height
    cdef GLTexture y_texture
    cdef GLTexture uv_texture

    if not PyCapsule_IsValid(frame, b"renpy.videoyuv"):
        return None

    video_frame = <MediaVideoYUV *> PyCapsule_GetPointer(frame, b"renpy.videoyuv")
    if video_frame == NULL:
        return None

    width = video_frame.width
    height = video_frame.height
    chroma_width = (width + 1) // 2
    chroma_height = (height + 1) // 2

    loader = renpy.display.draw.texture_loader
    y_texture = Texture((width, height), loader)
    uv_texture = Texture((chroma_width, chroma_height), loader)

    if not y_texture.from_yuv_plane_pointer(video_frame.y, width, height, GL_LUMINANCE, mipmap):
        return None

    if not uv_texture.from_yuv_plane_pointer(video_frame.uv, chroma_width, chroma_height, GL_LUMINANCE_ALPHA, mipmap):
        return None

    matrix, offset = yuv_rgb_uniforms(video_frame.full_range, video_frame.bt709)

    mesh = Mesh2.texture_rectangle(0.0, 0.0, width, height, 0.0, 0.0, 1.0, 1.0)
    model = GL2Model(
        (width, height),
        mesh,
        ("renpy.movie_yuv",),
        {
            "u_movie_yuv_matrix": matrix,
            "u_movie_yuv_offset": offset,
        },
    )
    model.set_texture(0, y_texture)
    model.set_texture(1, uv_texture)
    return model
