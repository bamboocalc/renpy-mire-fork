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

from libc.stdlib cimport malloc, free
from libc.math cimport hypot
from libc.string cimport memcpy, strcmp

from cpython.buffer cimport PyObject_CheckBuffer, PyObject_GetBuffer, PyBuffer_Release, PyBUF_FORMAT, PyBUF_C_CONTIGUOUS
from cpython.bytes cimport PyBytes_FromStringAndSize

from renpy.gl2.gl2polygon cimport Polygon, Point2
from renpy.uguu.gl cimport *
from renpy.gl2.gl2statecache cimport SCRATCH_POSITION, SCRATCH_ATTRIBUTE, SCRATCH_INDEX


dead_buffers = []
dead_vaos = []

def drain_dead_buffers(GLStateCache cache):
    cdef GLuint name
    cdef unsigned long long generation

    for name, generation in dead_vaos:
        if generation == cache.buffer_generation and cache.core_profile:
            glDeleteVertexArrays(1, &name)
    dead_vaos.clear()

    if not dead_buffers:
        return

    # Deletion may unbind a buffer and its name may immediately be reused.
    cache.bind_array_buffer(0)
    cache.bind_element_buffer(0)

    for name, generation in dead_buffers:
        if generation == cache.buffer_generation:
            glDeleteBuffers(1, &name)

    dead_buffers.clear()


cdef GLuint upload_stream(GLStateCache cache, MeshBuffer* buffer, bint persistent, unsigned int version, int slot, GLenum target, GLsizeiptr size, const void* data) noexcept nogil:
    if buffer.generation != cache.buffer_generation:
        buffer.name = 0
        buffer.generation = cache.buffer_generation

    if not version:
        buffer.version = 0

    if version and (buffer.name or persistent):
        if not buffer.name:
            glGenBuffers(1, &buffer.name)
            buffer.version = 0

        if buffer.name:
            if buffer.version != version or buffer.size != size:
                if target == GL_ELEMENT_ARRAY_BUFFER:
                    cache.bind_element_buffer(buffer.name)
                else:
                    cache.bind_array_buffer(buffer.name)

                glBufferData(target, size, data, GL_STATIC_DRAW if version == 1 else GL_DYNAMIC_DRAW)
                buffer.version = version
                buffer.size = size

            return buffer.name

    if cache.core_profile:
        return cache.upload_scratch(slot, target, size, data)

    return 0


cdef bint acquire_buffer(object source, Py_buffer* view, const char* format, Py_ssize_t itemsize, Py_ssize_t count) except -1:
    """
    Acquires a compatible contiguous buffer, which the caller must release.
    Other sequences use the element loop.
    """

    if not count or not PyObject_CheckBuffer(source):
        return False

    try:
        PyObject_GetBuffer(source, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS)
    except (BufferError, TypeError, ValueError):
        return False

    if view.ndim != 1 or view.format == NULL or strcmp(view.format, format) != 0 or view.itemsize != itemsize or view.len != count * itemsize:
        PyBuffer_Release(view)
        return False

    return True


cdef class AttributeLayout:

    def __cinit__(self, offset={}, stride=0):
        self.offset = dict(offset)
        self.stride = stride

    def add_attribute(self, name, length):
        self.offset[name] = self.stride
        self.stride += length

    def __reduce__(self):
        return (AttributeLayout, (self.offset, self.stride))


# The layout of a mesh used in a Solid.
SOLID_LAYOUT = AttributeLayout()

# The layout of a mesh used with a texture.
TEXTURE_LAYOUT = AttributeLayout()
TEXTURE_LAYOUT.add_attribute("a_tex_coord", 2) # The texture coordinate.

# The layout of mesh with a normal.
MODEL_N_LAYOUT = AttributeLayout()
MODEL_N_LAYOUT.add_attribute("a_tex_coord", 2) # The texture coordinate.
MODEL_N_LAYOUT.add_attribute("a_normal", 3) # The normal.

# The layout of a mesh used with a texture, normal, tangent, and bitangent.
MODEL_NT_LAYOUT = AttributeLayout()
MODEL_NT_LAYOUT.add_attribute("a_tex_coord", 2) # The texture coordinate.
MODEL_NT_LAYOUT.add_attribute("a_normal", 3) # The normal.
MODEL_NT_LAYOUT.add_attribute("a_tangent", 3) # The tangent.
MODEL_NT_LAYOUT.add_attribute("a_bitangent", 3) # The bitangent.

# The standard glTF material adds a second UV set and linear vertex color.
GLTF_LAYOUT = AttributeLayout(MODEL_N_LAYOUT.offset, MODEL_N_LAYOUT.stride)
GLTF_LAYOUT.add_attribute("a_tex_coord1", 2)
GLTF_LAYOUT.add_attribute("a_color", 4)

GLTF_T_LAYOUT = AttributeLayout(MODEL_NT_LAYOUT.offset, MODEL_NT_LAYOUT.stride)
GLTF_T_LAYOUT.add_attribute("a_tex_coord1", 2)
GLTF_T_LAYOUT.add_attribute("a_color", 4)

# The layout of a mesh used with text.
TEXT_LAYOUT = AttributeLayout()
TEXT_LAYOUT.add_attribute("a_tex_coord", 2) # The texture coordinate.
TEXT_LAYOUT.add_attribute("a_text_center", 2) # Position of the vertex center.
TEXT_LAYOUT.add_attribute("a_text_time", 1) # The time this vertex should be shown.
TEXT_LAYOUT.add_attribute("a_text_min_time", 1) # The minimum time any vertex in this glyph should be shown.
TEXT_LAYOUT.add_attribute("a_text_max_time", 1) # The maximum time any vertex in this glyph should be shown.
TEXT_LAYOUT.add_attribute("a_text_index", 1) # The glyph number.
TEXT_LAYOUT.add_attribute("a_text_pos_rect", 4) # The rectangle being drawn.
TEXT_LAYOUT.add_attribute("a_text_ascent", 1) # The ascent of the font.
TEXT_LAYOUT.add_attribute("a_text_descent", 1) # The ascent of the font.
TEXT_LAYOUT.add_attribute("a_text_pseudo_glyph", 1) # 1 if this is a pseudo-glyph, 0 otherwise.

cdef class Mesh:

    def __dealloc__(self):
        cdef int i

        if dead_buffers is None:
            return

        if self.vao and dead_vaos is not None:
            dead_vaos.append((self.vao, self.vao_generation))

        for i in range(3):
            if self.buffers[i].name:
                dead_buffers.append((self.buffers[i].name, self.buffers[i].generation))

    cdef void upload_buffers(Mesh self, GLStateCache cache, GLuint* vbo, GLuint* abo, GLuint* ibo) noexcept nogil:
        cdef bint small_mesh = self.points <= 4 and self.triangles <= 2
        cdef bint large_mesh = self.points >= 64 or self.triangles >= 32
        cdef bint persistent = large_mesh or (self.draw_seen and (not small_mesh or self.draw_frame != cache.buffer_frame))

        vbo[0] = upload_stream(cache, &self.buffers[SCRATCH_POSITION], persistent,
            self.point_version, SCRATCH_POSITION, GL_ARRAY_BUFFER,
            self.points * self.point_size * sizeof(float), self.point_data)

        abo[0] = 0

        if self.layout.stride:
            abo[0] = upload_stream(cache, &self.buffers[SCRATCH_ATTRIBUTE], persistent,
                self.attribute_version, SCRATCH_ATTRIBUTE, GL_ARRAY_BUFFER,
                self.points * self.layout.stride * sizeof(float), self.attribute)

        ibo[0] = upload_stream(cache, &self.buffers[SCRATCH_INDEX], persistent,
            self.triangle_version, SCRATCH_INDEX, GL_ELEMENT_ARRAY_BUFFER,
            3 * self.triangles * sizeof(unsigned int), self.triangle)

        self.draw_seen = True
        self.draw_frame = cache.buffer_frame

    cpdef bint can_preupload(Mesh self, unsigned long long generation):
        """Returns True if this static mesh is eligible for VBO/IBO pre-upload in `generation`."""
        if self.points < 64 or self.triangles <= 0:
            return False
        if self.point_version != 1 or self.triangle_version != 1:
            return False
        if self.point_data == NULL or self.triangle == NULL:
            return False
        if self.layout.stride:
            if self.attribute_version != 1 or self.attribute == NULL:
                return False

        if not self.buffers[SCRATCH_POSITION].name or self.buffers[SCRATCH_POSITION].generation != generation:
            return True
        if self.layout.stride and (
            not self.buffers[SCRATCH_ATTRIBUTE].name or self.buffers[SCRATCH_ATTRIBUTE].generation != generation
        ):
            return True
        if not self.buffers[SCRATCH_INDEX].name or self.buffers[SCRATCH_INDEX].generation != generation:
            return True
        return False

    cpdef tuple upload_static_buffers_worker(Mesh self):
        """Uploads static VBO/ABO/IBO on the shared upload context without mutating Mesh state."""
        cdef GLuint vbo = 0
        cdef GLuint abo = 0
        cdef GLuint ibo = 0
        cdef int points = self.points
        cdef int triangles = self.triangles
        cdef int point_size = self.point_size
        cdef int stride = self.layout.stride
        cdef GLsizeiptr vbo_size = <GLsizeiptr> points * point_size * sizeof(float)
        cdef GLsizeiptr abo_size = <GLsizeiptr> points * stride * sizeof(float) if stride else 0
        cdef GLsizeiptr ibo_size = <GLsizeiptr> 3 * triangles * sizeof(unsigned int)
        cdef const void *point_ptr = self.point_data
        cdef const void *attr_ptr = self.attribute
        cdef const void *tri_ptr = self.triangle
        cdef bint ok = False

        if points < 64 or triangles <= 0 or point_ptr == NULL or tri_ptr == NULL:
            return None
        if self.point_version != 1 or self.triangle_version != 1:
            return None
        if stride and (self.attribute_version != 1 or attr_ptr == NULL):
            return None

        with nogil:
            glGenBuffers(1, &vbo)
            if vbo:
                glBindBuffer(GL_ARRAY_BUFFER, vbo)
                glBufferData(GL_ARRAY_BUFFER, vbo_size, point_ptr, GL_STATIC_DRAW)

                if stride:
                    glGenBuffers(1, &abo)
                    if abo:
                        glBindBuffer(GL_ARRAY_BUFFER, abo)
                        glBufferData(GL_ARRAY_BUFFER, abo_size, attr_ptr, GL_STATIC_DRAW)

                glGenBuffers(1, &ibo)
                if ibo:
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo)
                    glBufferData(GL_ELEMENT_ARRAY_BUFFER, ibo_size, tri_ptr, GL_STATIC_DRAW)

                glBindBuffer(GL_ARRAY_BUFFER, 0)
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

                ok = bool(vbo and ibo and (not stride or abo))

                if not ok:
                    if vbo:
                        glDeleteBuffers(1, &vbo)
                        vbo = 0
                    if abo:
                        glDeleteBuffers(1, &abo)
                        abo = 0
                    if ibo:
                        glDeleteBuffers(1, &ibo)
                        ibo = 0

        if not ok:
            return None

        return (vbo, vbo_size, abo, abo_size, ibo, ibo_size, points, triangles)

    cpdef bint commit_preuploaded_buffers(
        Mesh self,
        GLStateCache cache,
        unsigned long long generation,
        GLuint vbo,
        GLsizeiptr vbo_size,
        GLuint abo,
        GLsizeiptr abo_size,
        GLuint ibo,
        GLsizeiptr ibo_size,
        int points,
        int triangles,
    ):
        """Main-thread commit of worker-uploaded static VBO/ABO/IBO into this Mesh."""
        if generation != cache.buffer_generation:
            return False
        if not vbo or not ibo:
            return False
        if self.points != points or self.triangles != triangles:
            return False
        if self.point_version != 1 or self.triangle_version != 1:
            return False
        if self.layout.stride:
            if not abo or self.attribute_version != 1:
                return False

        # Never overwrite buffers already created for the current generation.
        if self.buffers[SCRATCH_POSITION].name and self.buffers[SCRATCH_POSITION].generation == generation:
            return False
        if self.layout.stride and (
            self.buffers[SCRATCH_ATTRIBUTE].name and self.buffers[SCRATCH_ATTRIBUTE].generation == generation
        ):
            return False
        if self.buffers[SCRATCH_INDEX].name and self.buffers[SCRATCH_INDEX].generation == generation:
            return False

        self.buffers[SCRATCH_POSITION].name = vbo
        self.buffers[SCRATCH_POSITION].generation = generation
        self.buffers[SCRATCH_POSITION].version = 1
        self.buffers[SCRATCH_POSITION].size = vbo_size

        if self.layout.stride:
            self.buffers[SCRATCH_ATTRIBUTE].name = abo
            self.buffers[SCRATCH_ATTRIBUTE].generation = generation
            self.buffers[SCRATCH_ATTRIBUTE].version = 1
            self.buffers[SCRATCH_ATTRIBUTE].size = abo_size

        self.buffers[SCRATCH_INDEX].name = ibo
        self.buffers[SCRATCH_INDEX].generation = generation
        self.buffers[SCRATCH_INDEX].version = 1
        self.buffers[SCRATCH_INDEX].size = ibo_size

        return True

    cpdef bint preupload_buffers(Mesh self, GLStateCache cache):
        """Main-thread cooperative fallback for static mesh VBO/ABO/IBO pre-upload."""
        if not self.can_preupload(cache.buffer_generation):
            return False

        upload_stream(cache, &self.buffers[SCRATCH_POSITION], True,
            self.point_version, SCRATCH_POSITION, GL_ARRAY_BUFFER,
            self.points * self.point_size * sizeof(float), self.point_data)

        if self.layout.stride:
            upload_stream(cache, &self.buffers[SCRATCH_ATTRIBUTE], True,
                self.attribute_version, SCRATCH_ATTRIBUTE, GL_ARRAY_BUFFER,
                self.points * self.layout.stride * sizeof(float), self.attribute)

        upload_stream(cache, &self.buffers[SCRATCH_INDEX], True,
            self.triangle_version, SCRATCH_INDEX, GL_ELEMENT_ARRAY_BUFFER,
            3 * self.triangles * sizeof(unsigned int), self.triangle)

        return True

    cdef Mesh get_cropped_mesh(Mesh self, Polygon p):
        if not self.point_version or not self.triangle_version or (self.layout.stride and not self.attribute_version):
            self._crop_key = None
            self._cropped_mesh = None

            return self.crop(p)

        p.ensure_winding()

        cdef tuple key = (
            self.point_version,
            self.attribute_version,
            self.triangle_version,
            self.points,
            self.point_size,
            self.triangles,
            self.layout,
            self.layout.stride,
            PyBytes_FromStringAndSize(<char *> p.point, p.points * sizeof(Point2)),
        )
        cdef Mesh cropped

        if key == self._crop_key:
            return self._cropped_mesh if self._cropped_mesh is not None else self

        self._crop_key = None
        self._cropped_mesh = None

        cropped = self.crop(p)
        
        self._cropped_mesh = cropped if cropped is not self else None
        self._crop_key = key

        return cropped

    def set_geometry_data(self, geometry):
        """
        Sets the geometry data corresponding to this mesh.

        `geometry`
            This should be a sequence of floats, which are interpreted
            as x, y for a Mesh2 or x, y, z for a Mesh3. The length of
            the sequence must be a multiple of the point size of the
            mesh, and must be less than or equal to the number of
            allocated points.

        This sets the `points` attribute of the mesh to the number of
        points in the geometry.
        """

        cdef Py_ssize_t i
        cdef Py_ssize_t len_geometry = len(geometry)
        cdef Py_buffer view

        if len_geometry > <Py_ssize_t> self.allocated_points * self.point_size:
            raise Exception("Geometry contains too much data.")

        points = len_geometry // self.point_size

        if points != self.points and self.attribute_version:
            self.attribute_version += 1

        self.points = points
        self.point_version += 1

        if acquire_buffer(geometry, &view, "f", sizeof(float), len_geometry):
            memcpy(self.point_data, view.buf, view.len)
            PyBuffer_Release(&view)
        else:
            for i in range(len_geometry):
                self.point_data[i] = geometry[i]

    def set_attribute_data(self, attributes):
        """
        Sets the attribute data corresponding to this mesh.

        `attributes`
            This should be a sequence of floats, with the first
            layout.stride floats corresponding to the first point, the
            next layout.stride floats corresponding to the second point,
            and so on. The length of the sequence must be a multiple of
            the stride of the layout, and must be less than or equal to
            the number of allocated points.
        """

        cdef Py_ssize_t i
        cdef Py_ssize_t len_attributes = len(attributes)
        cdef Py_buffer view

        if len_attributes > <Py_ssize_t> self.allocated_points * self.layout.stride:
            raise Exception("Attributes contains too much data.")

        self.attribute_version += 1

        if acquire_buffer(attributes, &view, "f", sizeof(float), len_attributes):
            memcpy(self.attribute, view.buf, view.len)
            PyBuffer_Release(&view)
        else:
            for i in range(len_attributes):
                self.attribute[i] = attributes[i]

    def set_triangle_data(self, triangles):
        """
        Sets the triangle data corresponding to this mesh.

        `triangles`
            This should be a sequence of integers, with each triple
            corresponding to a triangle. The length of the sequence
            must be a multiple of 3, and must be less than or equal to
            the number of allocated triangles.

        This sets the `triangles` attribute of the mesh to the number
        of triangles given here.
        """

        cdef Py_ssize_t i
        cdef Py_ssize_t len_triangles = len(triangles)
        cdef Py_buffer view

        if len_triangles > <Py_ssize_t> self.allocated_triangles * 3:
            raise Exception("Triangles contains too much data.")

        self.triangles = len_triangles // 3
        self.triangle_version += 1

        if acquire_buffer(triangles, &view, "I", sizeof(unsigned int), len_triangles):
            memcpy(self.triangle, view.buf, view.len)
            PyBuffer_Release(&view)
        else:
            for i in range(len_triangles):
                self.triangle[i] = triangles[i]

    def get_triangles(self):
        """
        Returns the triangles that make up this mesh as triples.
        """

        cdef int i

        rv = [ ]

        for i in range(self.triangles):
            rv.append((
                self.triangle[i * 3 + 0],
                self.triangle[i * 3 + 1],
                self.triangle[i * 3 + 2],
                ))

        return rv
