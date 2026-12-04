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

from renpy.gl2.gl2mesh cimport Mesh
from renpy.gl2.gl2polygon cimport Polygon
from renpy.display.matrix cimport Matrix

# Represents a point in three dimensional space.
cdef struct Point3:
    float x
    float y
    float z

cdef struct BVHNode:
    float minx
    float miny
    float minz
    float maxx
    float maxy
    float maxz
    int left
    int right
    int count

cdef class Mesh3(Mesh):

    # The geometry of the points.
    cdef Point3 *point

    cdef public object bounds

    # Lazily built flat-array AABB BVH for ray_hit().
    cdef BVHNode *bvh_nodes
    cdef unsigned int *bvh_tris
    cdef int bvh_node_count
    cdef unsigned int bvh_point_version
    cdef unsigned int bvh_triangle_version

    cdef bint _ensure_bvh(self) noexcept

    cpdef bint is_visible(self, Matrix transform)

    cpdef object ray_hit(self, Matrix transform, double sx, double sy, object cull_face=*, double max_z=*, bint any_hit=*)

    cpdef Mesh3 crop(Mesh3 self, Polygon p)
